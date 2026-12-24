# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import sys
from pathlib import Path

from .exporters import (
    compare_to_markdown,
    to_chrome_trace,
    to_html_timeline,
    to_json_report,
    to_markdown,
)
from .metrics import analyze_trace_log, compare_reports


def _ensure_distinct(src: Path, dst: Path) -> None:
    if dst.resolve() == src.resolve():
        raise ValueError(f"output path must differ from input log: {dst}")


def _print_report(report, include_layers: bool) -> None:
    print(f"Pipeline profile ({report.mode}, events={report.total_events})")
    for s in report.steps:
        prefix = "partial " if s.partial else ""
        print(
            f"{prefix}step={s.label} npu_active_us={s.npu_active_us:.3f} "
            f"bubble_us={s.bubble_us:.3f} bubble={s.bubble_pct:.2f}% "
            f"npu_util={s.npu_util_pct:.2f}% cpu_overlap_us={s.cpu_overlap_us:.3f}"
        )
        if s.gap_us:
            parts = " ".join(f"{op}={val:.3f}" for op, val in s.gap_us.items())
            print("  gap_us", parts)

    if report.op_stats:
        print("Per-operation breakdown:")
        print(
            f"  {'track':<5} {'op':<14} {'count':>6} {'total_us':>10} "
            f"{'avg_us':>9} {'p95_us':>9} {'max_us':>9} {'share':>7}"
        )
        for s in report.op_stats:
            print(
                f"  {s.track:<5} {s.op:<14} {s.count:>6} {s.total_us:>10.3f} "
                f"{s.avg_us:>9.3f} {s.p95_us:>9.3f} {s.max_us:>9.3f} {s.share_pct:>6.2f}%"
            )

    if include_layers and report.layer_stats:
        print("Per-layer breakdown:")
        print(
            f"  {'layer':<7} {'npu_us':>10} {'cpu_us':>10} {'dma_us':>9} "
            f"{'bubble_us':>10} {'util%':>7} {'events':>7}"
        )
        for ls in report.layer_stats:
            name = "global" if ls.layer == 255 else f"L{ls.layer}"
            print(
                f"  {name:<7} {ls.npu_us:>10.3f} {ls.cpu_us:>10.3f} {ls.dma_us:>9.3f} "
                f"{ls.bubble_us:>10.3f} {ls.npu_util_pct:>6.2f}% {ls.event_count:>7}"
            )

    if report.top_gaps:
        print(f"Critical path: top {len(report.top_gaps)} inter-NPU bubbles")
        for rank, g in enumerate(report.top_gaps, 1):
            print(
                f"{rank}. {g.duration_us:.3f} us step={g.step} at_us={g.at_us:.3f} "
                f"{g.left_op}[{g.left_layer}] -> {g.right_op}[{g.right_layer}]"
            )
            if g.covered_us:
                cov = " ".join(
                    f"{k}={v:.3f}"
                    for k, v in sorted(g.covered_us.items(), key=lambda kv: -kv[1])
                )
                print("   gap_us", cov)


def cmd_analyze(args: argparse.Namespace) -> int:
    parsed, report = analyze_trace_log(args.log, top_n=args.top)

    if args.chrome_out:
        if not parsed.events:
            raise ValueError("--chrome-out requires TR trace records in the log")
        _ensure_distinct(args.log, args.chrome_out)
        args.chrome_out.write_text(
            json.dumps(to_chrome_trace(parsed.events)) + "\n", encoding="utf-8"
        )
    if args.json_out:
        _ensure_distinct(args.log, args.json_out)
        args.json_out.write_text(
            json.dumps(to_json_report(report), indent=2) + "\n", encoding="utf-8"
        )
    if args.md_out:
        _ensure_distinct(args.log, args.md_out)
        args.md_out.write_text(
            to_markdown(report, include_layers=args.per_layer) + "\n", encoding="utf-8"
        )
    if args.html_out:
        _ensure_distinct(args.log, args.html_out)
        args.html_out.write_text(
            to_html_timeline(parsed.events, report), encoding="utf-8"
        )

    _print_report(report, include_layers=args.per_layer)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    _, base_report = analyze_trace_log(args.baseline, top_n=args.top)
    _, cand_report = analyze_trace_log(args.candidate, top_n=args.top)
    diff = compare_reports(base_report, cand_report)
    md = compare_to_markdown(diff)
    if args.md_out:
        _ensure_distinct(args.baseline, args.md_out)
        _ensure_distinct(args.candidate, args.md_out)
        args.md_out.write_text(md + "\n", encoding="utf-8")
    if args.json_out:
        _ensure_distinct(args.baseline, args.json_out)
        _ensure_distinct(args.candidate, args.json_out)
        payload = {
            "baseline": diff.baseline,
            "candidate": diff.candidate,
            "npu_active_delta_us": diff.npu_active_delta_us,
            "bubble_delta_us": diff.bubble_delta_us,
            "bubble_pct_delta": diff.bubble_pct_delta,
            "npu_util_pct_delta": diff.npu_util_pct_delta,
            "cpu_overlap_delta_us": diff.cpu_overlap_delta_us,
            "gap_deltas": [
                {
                    "op": d.op,
                    "base_us": d.base_us,
                    "cand_us": d.cand_us,
                    "delta_us": d.delta_us,
                    "delta_pct": d.delta_pct,
                }
                for d in diff.gap_deltas
            ],
            "op_deltas": [
                {
                    "op": d.op,
                    "base_us": d.base_us,
                    "cand_us": d.cand_us,
                    "delta_us": d.delta_us,
                    "delta_pct": d.delta_pct,
                }
                for d in diff.op_deltas
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(md)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    _, report = analyze_trace_log(args.log, top_n=5)
    avg = report.aggregate_step()
    if avg is None:
        raise ValueError(f"{args.log}: no steps available for regression gate")

    failures: list[str] = []
    if args.max_bubble_pct is not None and avg.bubble_pct > args.max_bubble_pct:
        failures.append(
            f"bubble_pct={avg.bubble_pct:.2f}% exceeds limit {args.max_bubble_pct:.2f}%"
        )
    if args.min_npu_util_pct is not None and avg.npu_util_pct < args.min_npu_util_pct:
        failures.append(
            f"npu_util_pct={avg.npu_util_pct:.2f}% below limit {args.min_npu_util_pct:.2f}%"
        )
    if args.max_unattributed_us is not None:
        unattr = avg.gap_us.get("unattributed", 0.0)
        if unattr > args.max_unattributed_us:
            failures.append(
                f"unattributed_us={unattr:.3f} exceeds limit {args.max_unattributed_us:.3f}"
            )

    if failures:
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"PASS: npu_util={avg.npu_util_pct:.2f}% bubble={avg.bubble_pct:.2f}% "
        f"npu_active_us={avg.npu_active_us:.3f} bubble_us={avg.bubble_us:.3f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rknpu_profile",
        description="RK3588 RKNPU pipeline trace profiler, A/B comparator, and exporter",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze a zllm npu trace log")
    p_an.add_argument("log", type=Path)
    p_an.add_argument("--top", type=int, default=10, help="Number of top inter-NPU bubbles")
    p_an.add_argument("--per-layer", action="store_true", help="Show per-layer breakdown")
    p_an.add_argument("--chrome-out", type=Path, help="Write Perfetto / Chrome Trace JSON")
    p_an.add_argument("--json-out", type=Path, help="Write structured JSON report")
    p_an.add_argument("--md-out", type=Path, help="Write Markdown summary report")
    p_an.add_argument("--html-out", type=Path, help="Write standalone interactive HTML timeline")
    p_an.set_defaults(func=cmd_analyze)

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate trace logs")
    p_cmp.add_argument("baseline", type=Path)
    p_cmp.add_argument("candidate", type=Path)
    p_cmp.add_argument("--top", type=int, default=10)
    p_cmp.add_argument("--md-out", type=Path, help="Write Markdown comparison report")
    p_cmp.add_argument("--json-out", type=Path, help="Write JSON comparison report")
    p_cmp.set_defaults(func=cmd_compare)

    p_gate = sub.add_parser("gate", help="Check pipeline bubble and utilization thresholds")
    p_gate.add_argument("log", type=Path)
    p_gate.add_argument("--max-bubble-pct", type=float)
    p_gate.add_argument("--min-npu-util-pct", type=float)
    p_gate.add_argument("--max-unattributed-us", type=float)
    p_gate.set_defaults(func=cmd_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2
