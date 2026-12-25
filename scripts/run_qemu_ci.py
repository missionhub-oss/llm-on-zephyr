# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REQUIRED_NPU_TESTS = (
    "test_rknpu_dcomp_codec",
    "test_npu_device_init_and_3core",
    "test_npu_int8_gemm_1core_poll",
    "test_npu_int8_gemm_3core_poll",
    "test_npu_int8_gemm_chained_3core",
    "test_npu_fp16_gemm_3core_fp16",
    "test_npu_fp16_attn_m1",
    "test_npu_int8_gemm_3core_irq",
    "test_npu_fp16_gemm_3core_fp32_irq",
)

REQUIRED_SUBSYSTEM_TESTS = (
    "test_multi_model_engine",
    "test_chat_effort_pretok",
    "test_ctxshift_rope",
    "test_tlog_ring",
    "test_minigpt_train_tui",
    "test_kernel_surgeon",
    "test_jev1_int8_guard",
    "test_tinyc_appfs_agent",
    "test_spec_mindgit",
)

ZTEST_CASE_PASS_RE = re.compile(r"^\s*-\s+PASS\s+-\s+\[[^\]]+\.(\S+)\]", re.MULTILINE)
ZTEST_CASE_FAIL_RE = re.compile(r"^\s*-\s+FAIL\s+-\s+\[[^\]]+\.(\S+)\]", re.MULTILINE)
ZTEST_SUITE_RE = re.compile(
    r"SUITE\s+(PASS|FAIL)\s+-\s+[\d.]+%\s+\[(\S+)\]:\s+pass\s*=\s*(\d+),\s*"
    r"fail\s*=\s*(\d+),\s*skip\s*=\s*(\d+),\s*total\s*=\s*(\d+)"
)


def build_qemu_cmd(
    qemu_bin: str,
    machine: str,
    elf: Path,
    tmp_dir: Path,
    accel: str = "tcg",
) -> list[str]:
    if machine == "rock-5b-plus":
        return [
            qemu_bin,
            "-machine", "rock-5b-plus,rknpu=on",
            "-accel", "tcg",
            "-smp", "8",
            "-m", "4G",
            "-kernel", str(elf),
            "-nographic",
            "-monitor", "none",
            "-no-reboot",
        ]
    if machine == "rock-5b":
        # NonSecure EL2 entry at 0x00200000 jumps directly to Zephyr at 0x10000000:
        #   movz w0, #0x1000, lsl #16  (0x52a20000)
        #   br   x0                    (0xd61f0000)
        stub = tmp_dir / "jump_0x10000000.bin"
        stub.write_bytes(struct.pack("<II", 0x52A20000, 0xD61F0000))
        return [
            qemu_bin,
            "-machine", "rock-5b,rknpu=on",
            "-accel", "tcg",
            "-smp", "8",
            "-m", "4G",
            "-bios", str(stub),
            "-device", f"loader,file={elf}",
            "-serial", "null",
            "-serial", "stdio",
            "-display", "none",
            "-monitor", "none",
            "-no-reboot",
        ]
    if machine == "virt":
        cpu = "host" if accel == "hvf" else "cortex-a76"
        return [
            qemu_bin,
            "-machine", "virt,gic-version=3",
            "-cpu", cpu,
            "-accel", accel,
            "-smp", "4",
            "-m", "2G",
            "-nic", "none",
            "-kernel", str(elf),
            "-nographic",
            "-monitor", "none",
            "-no-reboot",
        ]
    raise ValueError(f"Unsupported machine: {machine}")


def verify_output(
    output: str,
    expect_passed: int,
    require_npu: bool,
    require_subsystems: bool = True,
) -> None:
    if "PROJECT EXECUTION FAILED" in output:
        raise RuntimeError("Ztest reported PROJECT EXECUTION FAILED")
    if "PROJECT EXECUTION SUCCESSFUL" not in output:
        raise RuntimeError("Missing PROJECT EXECUTION SUCCESSFUL marker in QEMU output")

    suites = ZTEST_SUITE_RE.findall(output)
    if not suites:
        raise RuntimeError("Missing Ztest SUITE summary lines in QEMU output")

    total_passed = 0
    total_failed = 0
    total_skipped = 0
    for status, _name, p_s, f_s, s_s, _t_s in suites:
        if status != "PASS":
            raise RuntimeError(f"Ztest suite failed: {_name}")
        total_passed += int(p_s)
        total_failed += int(f_s)
        total_skipped += int(s_s)

    if total_failed != 0 or total_skipped != 0 or total_passed < expect_passed:
        raise RuntimeError(
            f"Unexpected Ztest summary: passed={total_passed} failed={total_failed} "
            f"skipped={total_skipped} (expected >= {expect_passed} passed, 0 failed, 0 skipped)"
        )

    failed_names = ZTEST_CASE_FAIL_RE.findall(output)
    if failed_names:
        raise RuntimeError(f"Failed Ztest cases: {', '.join(failed_names)}")

    passed_names = set(ZTEST_CASE_PASS_RE.findall(output))
    if require_npu:
        missing = [name for name in REQUIRED_NPU_TESTS if name not in passed_names]
        if missing:
            raise RuntimeError(f"Missing required NPU PASS entries: {', '.join(missing)}")
    if require_subsystems:
        missing_sub = [name for name in REQUIRED_SUBSYSTEM_TESTS if name not in passed_names]
        if missing_sub:
            raise RuntimeError(f"Missing required subsystem PASS entries: {', '.join(missing_sub)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zllm Zephyr Ztest suites in QEMU")
    parser.add_argument("--qemu", required=True, help="Path to qemu-system-aarch64")
    parser.add_argument("--machine", required=True, choices=("rock-5b-plus", "rock-5b", "virt"))
    parser.add_argument("--elf", required=True, type=Path, help="Path to zephyr.elf")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--expect-passed", type=int, default=15)
    parser.add_argument("--accel", choices=("tcg", "hvf"), default="tcg")
    parser.add_argument("--require-npu", action="store_true")
    parser.add_argument("--no-require-subsystems", action="store_true")
    args = parser.parse_args()

    if not args.elf.is_file():
        print(f"ERROR: ELF not found: {args.elf}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as td:
        cmd = build_qemu_cmd(args.qemu, args.machine, args.elf, Path(td), accel=args.accel)
        print(f"[qemu-ci] machine={args.machine} cmd={' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        raw_chunks: list[bytes] = []
        decoded_tail = ""
        deadline = time.monotonic() + float(args.timeout)
        completed = False
        timed_out = False
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                ready, _, _ = select.select([fd], [], [], min(0.5, remaining))
                if ready:
                    data = os.read(fd, 4096)
                    if not data:
                        break
                    raw_chunks.append(data)
                    text = data.decode("utf-8", errors="replace")
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    decoded_tail = (decoded_tail + text)[-512:]
                    if (
                        "PROJECT EXECUTION SUCCESSFUL" in decoded_tail
                        or "PROJECT EXECUTION FAILED" in decoded_tail
                    ):
                        completed = True
                        break
                elif proc.poll() is not None:
                    while True:
                        rest = os.read(fd, 4096)
                        if not rest:
                            break
                        raw_chunks.append(rest)
                        text = rest.decode("utf-8", errors="replace")
                        sys.stdout.write(text)
                        sys.stdout.flush()
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    output = b"".join(raw_chunks).decode("utf-8", errors="replace")
    if timed_out:
        print(f"[qemu-ci] ERROR: timed out after {args.timeout}s", file=sys.stderr)
        return 1
    if not completed and proc.returncode not in (0, None):
        print(f"[qemu-ci] ERROR: QEMU exited with code {proc.returncode}", file=sys.stderr)
        return 1

    try:
        verify_output(
            output,
            args.expect_passed,
            args.require_npu,
            require_subsystems=not args.no_require_subsystems,
        )
    except RuntimeError as exc:
        print(f"[qemu-ci] ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"[qemu-ci] OK machine={args.machine} verified", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
