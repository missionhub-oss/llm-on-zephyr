# SPDX-License-Identifier: Apache-2.0

import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_NPU_TESTS = (
    "npu_device_init",
    "npu_3core_detect",
    "npu_int8_gemm_1core_poll",
    "npu_int8_gemm_3core_poll",
    "npu_int8_gemm_chained_3core",
    "npu_fp16_gemm_3core_fp16",
    "npu_fp16_attn_m1",
    "npu_int8_gemm_3core_irq",
    "npu_fp16_gemm_3core_fp32_irq",
)

SUMMARY_RE = re.compile(r"\[zllm-test\] SUMMARY passed=(\d+) failed=(\d+) skipped=(\d+)")
PASS_RE = re.compile(r"\[zllm-test\] PASS (\S+)")


def build_qemu_cmd(qemu_bin: str, machine: str, elf: Path, tmp_dir: Path) -> list[str]:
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
        return [
            qemu_bin,
            "-machine", "virt,gic-version=3",
            "-cpu", "cortex-a76",
            "-accel", "tcg",
            "-smp", "4",
            "-m", "2G",
            "-nic", "none",
            "-kernel", str(elf),
            "-nographic",
            "-monitor", "none",
            "-no-reboot",
        ]
    raise ValueError(f"Unsupported machine: {machine}")


def verify_output(output: str, expect_passed: int, require_npu: bool) -> None:
    if "ZLLM_SELFTEST_FAIL" in output:
        raise RuntimeError("Self-test reported ZLLM_SELFTEST_FAIL")
    if "ZLLM_SELFTEST_PASS" not in output:
        raise RuntimeError("Missing ZLLM_SELFTEST_PASS marker in QEMU output")

    summary = SUMMARY_RE.search(output)
    if not summary:
        raise RuntimeError("Missing [zllm-test] SUMMARY line in QEMU output")

    passed, failed, skipped = map(int, summary.groups())
    if failed != 0 or skipped != 0 or passed < expect_passed:
        raise RuntimeError(
            f"Unexpected summary: passed={passed} failed={failed} skipped={skipped} "
            f"(expected >= {expect_passed} passed, 0 failed, 0 skipped)"
        )

    passed_names = set(PASS_RE.findall(output))
    if require_npu:
        missing = [name for name in REQUIRED_NPU_TESTS if name not in passed_names]
        if missing:
            raise RuntimeError(f"Missing required NPU PASS entries: {', '.join(missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zllm QEMU operator self-tests")
    parser.add_argument("--qemu", required=True, help="Path to qemu-system-aarch64")
    parser.add_argument("--machine", required=True, choices=("rock-5b-plus", "rock-5b", "virt"))
    parser.add_argument("--elf", required=True, type=Path, help="Path to zephyr.elf")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--expect-passed", type=int, default=6)
    parser.add_argument("--require-npu", action="store_true")
    args = parser.parse_args()

    if not args.elf.is_file():
        print(f"ERROR: ELF not found: {args.elf}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as td:
        cmd = build_qemu_cmd(args.qemu, args.machine, args.elf, Path(td))
        print(f"[qemu-ci] machine={args.machine} cmd={' '.join(cmd)}", flush=True)
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            if exc.stdout:
                print(exc.stdout, flush=True)
            print(f"[qemu-ci] ERROR: timed out after {args.timeout}s", file=sys.stderr)
            return 1

    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(f"[qemu-ci] ERROR: QEMU exited with code {proc.returncode}", file=sys.stderr)
        return 1

    try:
        verify_output(proc.stdout, args.expect_passed, args.require_npu)
    except RuntimeError as exc:
        print(f"[qemu-ci] ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"[qemu-ci] OK machine={args.machine} verified", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
