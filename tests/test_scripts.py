# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def load_module(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


check_decode = load_module("check_decode")
check_npu_profile = load_module("check_npu_profile")
analyze_pipeline_trace = load_module("analyze_pipeline_trace")
run_qemu_ci = load_module("run_qemu_ci")


class TestCheckDecode(unittest.TestCase):
    def test_matching_q8_and_spec_logs_pass(self):
        log_text = "\n".join([
            "decode=q8, context cleared",
            "PROMPT_TOKENS: 151644 872 198 100 200",
            "GEN_TOKENS: 11 22 33 44",
            "[stats] threads=4 prompt=5 tok (12.50 ms, 400.00 tok/s) | "
            "decode=4 tok (4 steps, 40.00 ms, 100.00 tok/s) | kv=9/2048 | stop=eos",
            "decode=spec, context cleared",
            "PROMPT_TOKENS: 151644 872 198 100 200",
            "GEN_TOKENS: 11 22 33 44",
            "[stats] threads=4 prompt=5 tok (12.00 ms, 416.67 tok/s) | "
            "decode=4 tok (4 steps, 25.00 ms, 160.00 tok/s) | kv=9/2048 | stop=eos",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "decode.log"
            log_path.write_text(log_text, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                check_decode.compare(log_path)
            out = buf.getvalue()
            self.assertIn("Q8 tok/s", out)
            self.assertIn("100.00", out)
            self.assertIn("160.00", out)

    def test_mismatched_tokens_raise(self):
        log_text = "\n".join([
            "decode=q8, context cleared",
            "PROMPT_TOKENS: 10 20",
            "GEN_TOKENS: 1 2 3",
            "[stats] threads=4 prompt=2 tok (5.00 ms, 400.00 tok/s) | "
            "decode=3 tok (3 steps, 30.00 ms, 100.00 tok/s) | kv=5/2048 | stop=eos",
            "decode=spec, context cleared",
            "PROMPT_TOKENS: 10 20",
            "GEN_TOKENS: 1 9 3",
            "[stats] threads=4 prompt=2 tok (5.00 ms, 400.00 tok/s) | "
            "decode=3 tok (3 steps, 20.00 ms, 150.00 tok/s) | kv=5/2048 | stop=eos",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "mismatch.log"
            log_path.write_text(log_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Output mismatch"):
                check_decode.compare(log_path)


class TestCheckNpuProfile(unittest.TestCase):
    def test_valid_npu_profile_and_uart_prompt_boundary(self):
        log_text = "\n".join([
            "[profile] round=1/1",
            "[bench pp34/tg64] threads= 4 | pp34:  180.00 tok/s (188.89 ms) | "
            "tg64:   42.50 tok/s (1505.88 ms)",
            "[profile] prefill+decode=1694.77 ms, final token=1234",
            "[rknpu] config mode=w8a8 clock_mhz=1000 core_mask=0x7",
            "[rknpu] core0 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] core1 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] core2 submissions=100 tasks=200 irq_wakes=100 wait_us=10000 "
            "max_wait_us=200 timeouts=0 dma_errors=0",
            "[rknpu] clean calls=50 bytes=102400 time_us=500 errors=0",
            "[rknpu] invalidate calls=50 bytes=102400 time_us=400 errors=0",
            "[rknpu] dense linear: mode=w8a8 submits=100 chained_tasks=600 error=0 "
            "(CPU fallback disabled)",
            "uart:~$ ",
        ])
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "npu.log"
            log_path.write_text(log_text, encoding="utf-8")
            recs = list(check_npu_profile.records(log_path))
            self.assertEqual(len(recs), 1)
            row = check_npu_profile.summarize(recs[0][1])
            self.assertEqual(row["token"], 1234)
            self.assertEqual(row["core_mask"], 0x7)
            self.assertEqual(row["submits"], 100)
            self.assertEqual(row["tasks"], 600)
            self.assertEqual(row["timeouts"], 0)
            self.assertEqual(row["dma_errors"], 0)

    def test_out_of_sequence_round_raises(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "bad_round.log"
            log_path.write_text("[profile] round=2/2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "out-of-sequence"):
                list(check_npu_profile.records(log_path))


class TestAnalyzePipelineTrace(unittest.TestCase):
    def test_trace_bubble_analysis_and_perfetto_export(self):
        trace_lines = "\n".join([
            "TR 0.000 0.000 1 16 0 1",
            "TR 10.000 20.000 0 2 0 64",
            "TR 30.000 5.000 1 0 0 1",
            "TR 35.000 15.000 0 6 0 64",
            "TR 50.000 0.000 1 17 0 1",
        ])
        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "trace.log"
            trace_path.write_text(trace_lines, encoding="utf-8")
            events = list(analyze_pipeline_trace.read_events(trace_path))
            self.assertEqual(len(events), 5)
            segs = list(analyze_pipeline_trace.segments(events))
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0][0], "1")
            buf = io.StringIO()
            with redirect_stdout(buf):
                gaps = analyze_pipeline_trace.analyze(segs[0][0], segs[0][1])
            out = buf.getvalue()
            self.assertIn("npu_active_us=35.000", out)
            self.assertIn("bubble_us=5.000", out)
            self.assertIn("rmsnorm=5.000", out)
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0][0], 5 * analyze_pipeline_trace.TICKS_PER_US)

            payload = analyze_pipeline_trace.chrome_trace(events)
            self.assertIn("traceEvents", payload)
            self.assertGreaterEqual(len(payload["traceEvents"]), 5)


class TestRunQemuCi(unittest.TestCase):
    def test_verify_output_accepts_full_npu_pass(self):
        lines = [f"[zllm-test] PASS {name}" for name in run_qemu_ci.REQUIRED_NPU_TESTS]
        lines.extend([
            "[zllm-test] SUMMARY passed=16 failed=0 skipped=0",
            "ZLLM_SELFTEST_PASS",
        ])
        run_qemu_ci.verify_output("\n".join(lines), expect_passed=16, require_npu=True)

    def test_verify_output_rejects_missing_npu_case(self):
        output = "\n".join([
            "[zllm-test] PASS cpu_rmsnorm",
            "[zllm-test] SUMMARY passed=16 failed=0 skipped=0",
            "ZLLM_SELFTEST_PASS",
        ])
        with self.assertRaisesRegex(RuntimeError, "Missing required NPU"):
            run_qemu_ci.verify_output(output, expect_passed=16, require_npu=True)

    def test_verify_output_rejects_fail_marker(self):
        output = "[zllm-test] SUMMARY passed=15 failed=1 skipped=0\nZLLM_SELFTEST_FAIL\n"
        with self.assertRaisesRegex(RuntimeError, "ZLLM_SELFTEST_FAIL"):
            run_qemu_ci.verify_output(output, expect_passed=16, require_npu=False)


if __name__ == "__main__":
    unittest.main()
