# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.rknpu_profile.cli import main as cli_main
from tools.rknpu_profile.exporters import (
    compare_to_markdown,
    to_chrome_trace,
    to_html_timeline,
    to_json_report,
    to_markdown,
)
from tools.rknpu_profile.metrics import analyze_trace_log, compare_reports
from tools.rknpu_profile.parser import parse_log


SAMPLE_TR_BASELINE = "\n".join(
    [
        "[stats] threads=4 prompt=25 tok (42.02 ms, 594.94 tok/s) | "
        "decode=8 tok (7 steps, 152.79 ms, 45.81 tok/s) | kv=35/2048",
        "TR 0.000 0.000 1 16 255 1",
        "TR 10.000 40.000 0 2 0 7",
        "TR 50.000 10.000 1 4 0 1",
        "TR 60.000 30.000 0 6 0 7",
        "TR 90.000 5.000 2 15 0 4096",
        "TR 95.000 20.000 0 7 1 7",
        "TR 100.000 10.000 1 8 1 1",
        "TR 115.000 0.000 1 17 255 1",
    ]
)

SAMPLE_TR_CANDIDATE = "\n".join(
    [
        "TR 0.000 0.000 1 16 255 1",
        "TR 10.000 40.000 0 2 0 7",
        "TR 50.000 4.000 1 4 0 1",
        "TR 54.000 30.000 0 6 0 7",
        "TR 84.000 2.000 2 15 0 4096",
        "TR 86.000 20.000 0 7 1 7",
        "TR 90.000 12.000 1 8 1 1",
        "TR 106.000 0.000 1 17 255 1",
    ]
)

SAMPLE_SUMMARY_ONLY = "\n".join(
    [
        "partial step=32 npu_active_us=14318.791 bubble_us=3031.875 bubble=17.47% cpu_overlap_us=0.000",
        "  cpu_attn gap_us=1260.875",
        "  swiglu gap_us=326.666",
        "step=33 npu_active_us=14534.916 bubble_us=2818.083 bubble=16.24% cpu_overlap_us=12.500",
        "  cpu_attn gap_us=1028.708",
        "  swiglu gap_us=326.083",
        "  unattributed gap_us=748.125",
        "complete_steps=1 overwritten_events=27370",
    ]
)


class TestRknpuProfiler(unittest.TestCase):
    def test_parse_and_analyze_tr_events(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "base.log"
            log.write_text(SAMPLE_TR_BASELINE, encoding="utf-8")
            parsed, report = analyze_trace_log(log, top_n=5)

            self.assertEqual(parsed.decode_stats[0].decode_tps, 45.81)
            self.assertEqual(report.mode, "events")
            self.assertEqual(report.total_events, 8)
            self.assertEqual(len(report.steps), 1)
            step = report.steps[0]
            self.assertFalse(step.partial)
            self.assertAlmostEqual(step.npu_active_us, 90.0, places=3)
            self.assertAlmostEqual(step.bubble_us, 15.0, places=3)
            self.assertAlmostEqual(step.cpu_overlap_us, 10.0, places=3)
            self.assertAlmostEqual(step.gap_us["cpu_attn"], 10.0, places=3)
            self.assertAlmostEqual(step.gap_us["cache_inv"], 5.0, places=3)
            self.assertEqual(len(report.top_gaps), 2)
            self.assertAlmostEqual(report.top_gaps[0].duration_us, 10.0, places=3)
            self.assertEqual([ls.layer for ls in report.layer_stats], [0, 1])

    def test_parse_summary_only_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "summary.log"
            log.write_text(SAMPLE_SUMMARY_ONLY, encoding="utf-8")
            parsed, report = analyze_trace_log(log)
            self.assertEqual(parsed.complete_steps, 1)
            self.assertEqual(parsed.overwritten_events, 27370)
            self.assertEqual(report.mode, "summary")
            self.assertEqual(len(report.steps), 2)
            agg = report.aggregate_step()
            self.assertIsNotNone(agg)
            # Aggregate prefers complete steps over partial steps.
            self.assertAlmostEqual(agg.npu_active_us, 14534.916, places=3)
            self.assertAlmostEqual(agg.bubble_pct, 16.24, places=2)

    def test_compare_reports_and_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / "base.log"
            cpath = Path(td) / "cand.log"
            bpath.write_text(SAMPLE_TR_BASELINE, encoding="utf-8")
            cpath.write_text(SAMPLE_TR_CANDIDATE, encoding="utf-8")
            _, base_rep = analyze_trace_log(bpath)
            _, cand_rep = analyze_trace_log(cpath)
            diff = compare_reports(base_rep, cand_rep)
            self.assertAlmostEqual(diff.bubble_delta_us, -9.0, places=3)
            self.assertGreater(diff.npu_util_pct_delta, 0.0)
            md = compare_to_markdown(diff)
            self.assertIn("Bubble Attribution Delta", md)
            self.assertIn("cpu_attn", md)

    def test_exporters_chrome_json_markdown_html(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "base.log"
            log.write_text(SAMPLE_TR_BASELINE, encoding="utf-8")
            parsed, report = analyze_trace_log(log)

            chrome = to_chrome_trace(parsed.events)
            self.assertEqual(chrome["displayTimeUnit"], "us")
            counter_events = [e for e in chrome["traceEvents"] if e.get("ph") == "C"]
            self.assertGreater(len(counter_events), 0)

            jrep = to_json_report(report)
            self.assertEqual(jrep["mode"], "events")
            self.assertEqual(len(jrep["layer_stats"]), 2)

            md = to_markdown(report, include_layers=True)
            self.assertIn("Per-Layer Breakdown", md)
            self.assertIn("`L0`", md)

            doc = to_html_timeline(parsed.events, report)
            self.assertIn("<!DOCTYPE html>", doc)
            self.assertIn("zLLM RK3588 RKNPU Pipeline Profiler", doc)
            self.assertIn("npu_qkv", doc)

    def test_cli_analyze_compare_and_gate(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bpath = tdp / "base.log"
            cpath = tdp / "cand.log"
            bpath.write_text(SAMPLE_TR_BASELINE, encoding="utf-8")
            cpath.write_text(SAMPLE_TR_CANDIDATE, encoding="utf-8")
            chrome_out = tdp / "trace.json"
            json_out = tdp / "report.json"
            md_out = tdp / "report.md"
            html_out = tdp / "timeline.html"

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        "analyze",
                        str(bpath),
                        "--per-layer",
                        "--chrome-out",
                        str(chrome_out),
                        "--json-out",
                        str(json_out),
                        "--md-out",
                        str(md_out),
                        "--html-out",
                        str(html_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(chrome_out.exists())
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())
            self.assertTrue(html_out.exists())
            loaded = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["total_events"], 8)

            cmp_out = io.StringIO()
            with redirect_stdout(cmp_out):
                rc = cli_main(["compare", str(bpath), str(cpath)])
            self.assertEqual(rc, 0)
            self.assertIn("RK3588 RKNPU Pipeline A/B Comparison", cmp_out.getvalue())

            gate_pass = io.StringIO()
            with redirect_stdout(gate_pass):
                rc = cli_main(["gate", str(cpath), "--min-npu-util-pct", "90.0", "--max-bubble-pct", "10.0"])
            self.assertEqual(rc, 0)
            self.assertIn("PASS:", gate_pass.getvalue())

            gate_fail = io.StringIO()
            with redirect_stderr(gate_fail):
                rc = cli_main(["gate", str(bpath), "--max-bubble-pct", "5.0"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", gate_fail.getvalue())

    def test_malformed_record_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.log"
            bad.write_text("TR 1.000 2.000 99 0 0 0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid trace field"):
                parse_log(bad)


if __name__ == "__main__":
    unittest.main()
