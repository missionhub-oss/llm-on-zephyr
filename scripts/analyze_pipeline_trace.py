# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import sys
from collections import Counter
from heapq import nlargest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.rknpu_profile.exporters import to_chrome_trace, to_html_timeline, to_json_report
from tools.rknpu_profile.metrics import (
    _sweep_step,
    analyze_events,
    segments as _segments_with_flag,
    us,
)
from tools.rknpu_profile.parser import (
    OPS,
    TICKS_PER_US,
    TRACKS,
    Event,
    read_events,
)


def segments(events):
    for label, _partial, body in _segments_with_flag(events):
        yield label, body


def breakdown(times):
    return " ".join(f"{op}={us(t):.3f}" for op, t in times.most_common() if t)


def analyze(label, events):
    step, gap_records = _sweep_step(label, label == "partial", events)
    print(
        f"step={label} npu_active_us={step.npu_active_us:.3f} "
        f"bubble_us={step.bubble_us:.3f} bubble={step.bubble_pct:.2f}% "
        f"cpu_overlap_us={step.cpu_overlap_us:.3f}"
    )
    if step.gap_us:
        parts = " ".join(f"{op}={val:.3f}" for op, val in step.gap_us.items())
        print("  gap_us", parts)
    legacy_gaps = []
    for g in gap_records:
        left = Event(0, g.at_ticks, 0, g.left_op, g.left_layer, 0)
        right = Event(g.at_ticks + g.duration_ticks, g.at_ticks + g.duration_ticks, 0, g.right_op, g.right_layer, 0)
        legacy_gaps.append((g.duration_ticks, g.step, left, right, Counter(g.covered_ticks)))
    return legacy_gaps


def chrome_trace(events):
    return to_chrome_trace(events)


def main():
    parser = argparse.ArgumentParser(description="Analyze RK3588 zllm npu trace dump records")
    parser.add_argument("log", type=Path)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--per-layer", action="store_true")
    parser.add_argument("--chrome-out", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--html-out", type=Path)
    args = parser.parse_args()
    try:
        events = list(read_events(args.log))
        if not events:
            parser.error(f"{args.log}: no TR records")
        report = analyze_events(events, source=str(args.log), top_n=args.top)
        for out_path in (args.chrome_out, args.json_out, args.html_out):
            if out_path and out_path.resolve() == args.log.resolve():
                parser.error("output must differ from the input log")
        if args.chrome_out:
            args.chrome_out.write_text(json.dumps(chrome_trace(events)) + "\n", encoding="utf-8")
        if args.json_out:
            args.json_out.write_text(
                json.dumps(to_json_report(report), indent=2) + "\n", encoding="utf-8"
            )
        if args.html_out:
            args.html_out.write_text(to_html_timeline(events, report), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("Pipeline bubbles (per-op gap coverage may overlap)")
    gaps = []
    for label, body in segments(events):
        gaps.extend(analyze(label, body))
    if args.per_layer and report.layer_stats:
        print("Per-layer breakdown:")
        for ls in report.layer_stats:
            name = "global" if ls.layer == 255 else f"L{ls.layer}"
            print(
                f"  {name:<7} npu_us={ls.npu_us:.3f} cpu_us={ls.cpu_us:.3f} "
                f"dma_us={ls.dma_us:.3f} bubble_us={ls.bubble_us:.3f} util={ls.npu_util_pct:.2f}%"
            )
    print(f"Critical path: top {args.top} inter-NPU bubbles")
    for rank, gap in enumerate(nlargest(args.top, gaps, key=lambda item: item[0]), 1):
        duration, label, left, right, covered = gap
        print(
            f"{rank}. {us(duration):.3f} us step={label} at_us={us(left.end):.3f} "
            f"{left.op}[{left.layer}] -> {right.op}[{right.layer}]"
        )
        print("   gap_us", breakdown(covered))
    if not gaps:
        print("No inter-NPU gaps in the captured intervals.")


if __name__ == "__main__":
    main()
