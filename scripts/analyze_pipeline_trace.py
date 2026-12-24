# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from heapq import nlargest
from pathlib import Path


OPS = (
    "rmsnorm", "quant", "npu_qkv", "qkv_prep", "cpu_attn", "npu_attn",
    "npu_oproj", "npu_gate_up", "swiglu", "npu_down", "npu_lmhead",
    "dequant", "argmax", "cert_refine", "cache_clean", "cache_inv",
    "step_begin", "step_end",
)
TRACKS = ("NPU", "CPU", "DMA")
TICKS_PER_US = 24
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
RECORD = re.compile(
    r"\bTR\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"
)


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    track: int
    op: str
    layer: int
    arg: int


def read_events(path):
    with path.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            line = ANSI.sub("", line)
            match = RECORD.search(line)
            if not match:
                if re.search(r"\bTR\s+\d", line):
                    raise ValueError(f"{path}:{number}: incomplete trace record")
                continue
            ts, dur, track, op, layer, arg = match.groups()
            track, op, layer, arg = map(int, (track, op, layer, arg))
            if track >= len(TRACKS) or op >= len(OPS) or layer > 255 or arg > 0xFFFFFFFF:
                raise ValueError(f"{path}:{number}: invalid trace field")
            # Three fractional digits distinguish all 24 MHz timer ticks.
            start = round(Decimal(ts) * TICKS_PER_US)
            length = round(Decimal(dur) * TICKS_PER_US)
            yield Event(start, start + length, track, OPS[op], layer, arg)


def segments(events):
    begin = None
    body = []
    for ev in events:
        if ev.op == "step_begin":
            if body:
                yield "partial", body
            begin, body = ev, []
        elif ev.op == "step_end":
            if begin and begin.arg == ev.arg:
                yield str(begin.arg), body
            elif body:
                yield "partial", body
            begin, body = None, []
        else:
            body.append(ev)
    if body:
        yield "partial", body


def us(ticks):
    return ticks / TICKS_PER_US


def breakdown(times):
    return " ".join(f"{op}={us(t):.3f}" for op, t in times.most_common() if t)


def analyze(label, events):
    edges = []
    for i, ev in enumerate(events):
        if ev.end > ev.start:
            edges.extend(((ev.start, 1, i), (ev.end, -1, i)))

    active = overlap = bubble = 0
    tracks = [0] * len(TRACKS)
    running = Counter()
    totals = Counter()
    gaps = []
    previous = None
    prev_time = 0
    covered = Counter()

    for now, delta, i in sorted(edges):
        ev = events[i]
        dt = now - prev_time
        if tracks[0]:
            active += dt
            if tracks[1]:
                overlap += dt
        elif previous and dt:
            for op in running:
                covered[op] += dt
            if not running:
                covered["unattributed"] += dt
        if ev.track == 0 and delta == 1 and not tracks[0] and previous:
            duration = now - previous.end
            if duration:
                bubble += duration
                totals.update(covered)
                gaps.append((duration, label, previous, ev, covered))
            covered = Counter()
        tracks[ev.track] += delta
        running[ev.op] += delta
        if not running[ev.op]:
            del running[ev.op]
        if ev.track == 0 and not tracks[0]:
            previous = ev
        prev_time = now

    pct = 100 * bubble / (active + bubble) if active else 0
    print(f"step={label} npu_active_us={us(active):.3f} bubble_us={us(bubble):.3f} "
          f"bubble={pct:.2f}% cpu_overlap_us={us(overlap):.3f}")
    if totals:
        print("  gap_us", breakdown(totals))
    return gaps


def chrome_trace(events):
    lanes = defaultdict(list)
    output = []
    for ev in sorted(events, key=lambda e: e.start):
        # Concurrent workers need separate Chrome lanes for crossing spans.
        ends = lanes[ev.track]
        lane = next((i for i, end in enumerate(ends) if end <= ev.start), len(ends))
        tid = ev.track + lane * len(TRACKS)
        if lane == len(ends):
            ends.append(0)
            output.append({"ph": "M", "name": "thread_name", "pid": 1, "tid": tid,
                           "args": {"name": f"{TRACKS[ev.track]} {lane}"}})
        ends[lane] = ev.end
        item = {"name": ev.op, "cat": TRACKS[ev.track], "pid": 1, "tid": tid,
                "ts": us(ev.start), "args": {"layer": ev.layer, "arg": ev.arg}}
        if ev.start == ev.end:
            item.update(ph="i", s="t")
        else:
            item.update(ph="X", dur=us(ev.end - ev.start))
        output.append(item)
    return {"traceEvents": output, "displayTimeUnit": "us"}


def main():
    parser = argparse.ArgumentParser(description="Analyze RK3588 llm npu trace dump records")
    parser.add_argument("log", type=Path)
    parser.add_argument("--chrome-out", type=Path)
    args = parser.parse_args()
    try:
        events = list(read_events(args.log))
        if not events:
            parser.error(f"{args.log}: no TR records")
        if args.chrome_out:
            if args.chrome_out.resolve() == args.log.resolve():
                parser.error("output must differ from the input log")
            args.chrome_out.write_text(json.dumps(chrome_trace(events)) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("Pipeline bubbles (per-op gap coverage may overlap)")
    gaps = []
    for label, body in segments(events):
        gaps.extend(analyze(label, body))
    print("Critical path: top 5 inter-NPU bubbles")
    for rank, gap in enumerate(nlargest(5, gaps, key=lambda item: item[0]), 1):
        duration, label, left, right, covered = gap
        print(f"{rank}. {us(duration):.3f} us step={label} at_us={us(left.end):.3f} "
              f"{left.op}[{left.layer}] -> {right.op}[{right.layer}]")
        print("   gap_us", breakdown(covered))
    if not gaps:
        print("No inter-NPU gaps in the captured intervals.")


if __name__ == "__main__":
    main()
