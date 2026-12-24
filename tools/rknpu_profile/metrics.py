# SPDX-License-Identifier: Apache-2.0

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from heapq import nlargest
from pathlib import Path

from .parser import Event, ParsedLog, TICKS_PER_US, TRACKS, parse_log


def us(ticks: int) -> float:
    return ticks / TICKS_PER_US


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass
class GapRecord:
    duration_ticks: int
    step: str
    at_ticks: int
    left_op: str
    left_layer: int
    right_op: str
    right_layer: int
    covered_ticks: dict[str, int]

    @property
    def duration_us(self) -> float:
        return us(self.duration_ticks)

    @property
    def at_us(self) -> float:
        return us(self.at_ticks)

    @property
    def covered_us(self) -> dict[str, float]:
        return {k: us(v) for k, v in self.covered_ticks.items() if v}


@dataclass
class StepReport:
    label: str
    partial: bool
    npu_active_us: float
    bubble_us: float
    bubble_pct: float
    npu_util_pct: float
    cpu_overlap_us: float
    gap_us: dict[str, float] = field(default_factory=dict)
    event_count: int = 0


@dataclass
class OpStats:
    track: str
    op: str
    count: int
    total_us: float
    avg_us: float
    p50_us: float
    p95_us: float
    max_us: float
    share_pct: float


@dataclass
class LayerStats:
    layer: int
    npu_us: float
    cpu_us: float
    dma_us: float
    bubble_us: float
    npu_util_pct: float
    event_count: int


@dataclass
class PipelineReport:
    source: str
    mode: str
    total_events: int
    steps: list[StepReport]
    top_gaps: list[GapRecord]
    op_stats: list[OpStats]
    layer_stats: list[LayerStats]
    complete_steps: int | None = None
    overwritten_events: int | None = None
    decode_tps: float | None = None

    def aggregate_step(self) -> StepReport | None:
        if not self.steps:
            return None
        complete = [s for s in self.steps if not s.partial]
        pool = complete if complete else self.steps
        n = len(pool)
        active = sum(s.npu_active_us for s in pool) / n
        bubble = sum(s.bubble_us for s in pool) / n
        overlap = sum(s.cpu_overlap_us for s in pool) / n
        span = active + bubble
        bubble_pct = (100.0 * bubble / span) if span > 0 else 0.0
        gap_totals: Counter[str] = Counter()
        for step in pool:
            for op_name, val in step.gap_us.items():
                gap_totals[op_name] += val / n
        return StepReport(
            label=f"avg({n})",
            partial=not bool(complete),
            npu_active_us=active,
            bubble_us=bubble,
            bubble_pct=bubble_pct,
            npu_util_pct=100.0 - bubble_pct if span > 0 else 0.0,
            cpu_overlap_us=overlap,
            gap_us=dict(gap_totals.most_common()),
            event_count=sum(s.event_count for s in pool),
        )


@dataclass
class OpDelta:
    op: str
    base_us: float
    cand_us: float
    delta_us: float
    delta_pct: float | None


@dataclass
class ComparisonReport:
    baseline: str
    candidate: str
    base_avg: StepReport
    cand_avg: StepReport
    npu_active_delta_us: float
    bubble_delta_us: float
    bubble_pct_delta: float
    npu_util_pct_delta: float
    cpu_overlap_delta_us: float
    gap_deltas: list[OpDelta]
    op_deltas: list[OpDelta]


def segments(events: list[Event]):
    begin = None
    body: list[Event] = []
    for ev in events:
        if ev.op == "step_begin":
            if body:
                yield "partial", True, body
            begin, body = ev, []
        elif ev.op == "step_end":
            if begin and begin.arg == ev.arg:
                yield str(begin.arg), False, body
            elif body:
                yield str(ev.arg), True, body
            begin, body = None, []
        else:
            body.append(ev)
    if body:
        yield "partial", True, body


def _sweep_step(label: str, partial: bool, events: list[Event]) -> tuple[StepReport, list[GapRecord]]:
    edges: list[tuple[int, int, int]] = []
    for i, ev in enumerate(events):
        if ev.end > ev.start:
            edges.append((ev.start, 1, i))
            edges.append((ev.end, -1, i))

    active = overlap = bubble = 0
    tracks = [0] * len(TRACKS)
    running: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    gaps: list[GapRecord] = []
    previous: Event | None = None
    prev_time = 0
    covered: Counter[str] = Counter()

    for now, delta, i in sorted(edges):
        ev = events[i]
        dt = now - prev_time
        if tracks[0]:
            active += dt
            if tracks[1]:
                overlap += dt
        elif previous and dt:
            for op_name in running:
                covered[op_name] += dt
            if not running:
                covered["unattributed"] += dt
        if ev.track == 0 and delta == 1 and not tracks[0] and previous:
            duration = now - previous.end
            if duration > 0:
                bubble += duration
                totals.update(covered)
                gaps.append(
                    GapRecord(
                        duration_ticks=duration,
                        step=label,
                        at_ticks=previous.end,
                        left_op=previous.op,
                        left_layer=previous.layer,
                        right_op=ev.op,
                        right_layer=ev.layer,
                        covered_ticks=dict(covered),
                    )
                )
            covered = Counter()
        tracks[ev.track] += delta
        running[ev.op] += delta
        if not running[ev.op]:
            del running[ev.op]
        if ev.track == 0 and not tracks[0]:
            previous = ev
        prev_time = now

    span = active + bubble
    bubble_pct = (100.0 * bubble / span) if span else 0.0
    util_pct = (100.0 - bubble_pct) if span else 0.0
    gap_us = {op_name: us(ticks) for op_name, ticks in totals.most_common() if ticks}
    step = StepReport(
        label=label,
        partial=partial,
        npu_active_us=us(active),
        bubble_us=us(bubble),
        bubble_pct=bubble_pct,
        npu_util_pct=util_pct,
        cpu_overlap_us=us(overlap),
        gap_us=gap_us,
        event_count=len(events),
    )
    return step, gaps


def _compute_op_stats(events: list[Event]) -> list[OpStats]:
    durations: dict[tuple[str, str], list[float]] = defaultdict(list)
    grand_total = 0.0
    for ev in events:
        if ev.op in ("step_begin", "step_end"):
            continue
        dur = us(ev.end - ev.start)
        durations[(TRACKS[ev.track], ev.op)].append(dur)
        grand_total += dur

    rows: list[OpStats] = []
    for (track, op), vals in durations.items():
        tot = sum(vals)
        rows.append(
            OpStats(
                track=track,
                op=op,
                count=len(vals),
                total_us=tot,
                avg_us=tot / len(vals),
                p50_us=percentile(vals, 50.0),
                p95_us=percentile(vals, 95.0),
                max_us=max(vals),
                share_pct=(100.0 * tot / grand_total) if grand_total > 0 else 0.0,
            )
        )
    rows.sort(key=lambda r: r.total_us, reverse=True)
    return rows


def _compute_layer_stats(events: list[Event]) -> list[LayerStats]:
    by_layer: dict[int, list[Event]] = defaultdict(list)
    for ev in events:
        if ev.op in ("step_begin", "step_end"):
            continue
        by_layer[ev.layer].append(ev)

    rows: list[LayerStats] = []
    for layer in sorted(by_layer):
        evs = by_layer[layer]
        step, _ = _sweep_step(str(layer), False, evs)
        cpu_us = sum(us(e.end - e.start) for e in evs if e.track == 1)
        dma_us = sum(us(e.end - e.start) for e in evs if e.track == 2)
        rows.append(
            LayerStats(
                layer=layer,
                npu_us=step.npu_active_us,
                cpu_us=cpu_us,
                dma_us=dma_us,
                bubble_us=step.bubble_us,
                npu_util_pct=step.npu_util_pct,
                event_count=len(evs),
            )
        )
    return rows


def analyze_events(
    events: list[Event],
    source: str = "<memory>",
    top_n: int = 10,
) -> PipelineReport:
    steps: list[StepReport] = []
    all_gaps: list[GapRecord] = []
    for label, partial, body in segments(events):
        step, gaps = _sweep_step(label, partial, body)
        steps.append(step)
        all_gaps.extend(gaps)
    top_gaps = nlargest(top_n, all_gaps, key=lambda g: g.duration_ticks)
    return PipelineReport(
        source=source,
        mode="events",
        total_events=len(events),
        steps=steps,
        top_gaps=top_gaps,
        op_stats=_compute_op_stats(events),
        layer_stats=_compute_layer_stats(events),
    )


def analyze_trace_log(path: Path, top_n: int = 10) -> tuple[ParsedLog, PipelineReport]:
    parsed = parse_log(path)
    decode_tps = parsed.decode_stats[-1].decode_tps if parsed.decode_stats else None

    if parsed.events:
        report = analyze_events(parsed.events, source=str(path), top_n=top_n)
        report.complete_steps = parsed.complete_steps
        report.overwritten_events = parsed.overwritten_events
        report.decode_tps = decode_tps
        return parsed, report

    if parsed.summary_steps:
        steps = [
            StepReport(
                label=s.label,
                partial=s.partial,
                npu_active_us=s.npu_active_us,
                bubble_us=s.bubble_us,
                bubble_pct=s.bubble_pct,
                npu_util_pct=100.0 - s.bubble_pct if (s.npu_active_us + s.bubble_us) > 0 else 0.0,
                cpu_overlap_us=s.cpu_overlap_us,
                gap_us=dict(s.gap_us),
                event_count=0,
            )
            for s in parsed.summary_steps
        ]
        report = PipelineReport(
            source=str(path),
            mode="summary",
            total_events=0,
            steps=steps,
            top_gaps=[],
            op_stats=[],
            layer_stats=[],
            complete_steps=parsed.complete_steps,
            overwritten_events=parsed.overwritten_events,
            decode_tps=decode_tps,
        )
        return parsed, report

    raise ValueError(f"{path}: no TR trace records or trace summary lines found")


def _build_deltas(base_map: dict[str, float], cand_map: dict[str, float]) -> list[OpDelta]:
    keys = sorted(set(base_map) | set(cand_map))
    out: list[OpDelta] = []
    for key in keys:
        b = base_map.get(key, 0.0)
        c = cand_map.get(key, 0.0)
        delta = c - b
        pct = (100.0 * delta / b) if b > 0 else None
        out.append(OpDelta(op=key, base_us=b, cand_us=c, delta_us=delta, delta_pct=pct))
    out.sort(key=lambda d: abs(d.delta_us), reverse=True)
    return out


def compare_reports(base: PipelineReport, cand: PipelineReport) -> ComparisonReport:
    base_avg = base.aggregate_step()
    cand_avg = cand.aggregate_step()
    if base_avg is None or cand_avg is None:
        raise ValueError("both baseline and candidate reports must contain at least one step")

    base_ops = {f"{s.track}:{s.op}": s.total_us for s in base.op_stats}
    cand_ops = {f"{s.track}:{s.op}": s.total_us for s in cand.op_stats}

    return ComparisonReport(
        baseline=base.source,
        candidate=cand.source,
        base_avg=base_avg,
        cand_avg=cand_avg,
        npu_active_delta_us=cand_avg.npu_active_us - base_avg.npu_active_us,
        bubble_delta_us=cand_avg.bubble_us - base_avg.bubble_us,
        bubble_pct_delta=cand_avg.bubble_pct - base_avg.bubble_pct,
        npu_util_pct_delta=cand_avg.npu_util_pct - base_avg.npu_util_pct,
        cpu_overlap_delta_us=cand_avg.cpu_overlap_us - base_avg.cpu_overlap_us,
        gap_deltas=_build_deltas(base_avg.gap_us, cand_avg.gap_us),
        op_deltas=_build_deltas(base_ops, cand_ops),
    )
