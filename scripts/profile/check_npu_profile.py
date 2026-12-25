# SPDX-License-Identifier: Apache-2.0

import argparse
import re
import sys
from pathlib import Path


ROUND = re.compile(r"\[profile\] round=(\d+)/(\d+)")
END = re.compile(r"(?:zllm|llm-zephyr|uart):~\$|\[profile\] (?:round=|serial decode=)")
BENCH = re.compile(
    r"\[bench pp(\d+)/tg(\d+)\] threads=\s*(\d+) \| pp\d+:\s*([\d.]+) tok/s .*"
    r"\| tg\d+:\s*([\d.]+) tok/s"
)
TOTAL = re.compile(r"\[profile\] prefill\+decode=([\d.]+) ms, final token=(\d+)")
VERIFY = re.compile(
    r"\[rknpu-verify\] mode=(\S+) cosine_sim=([\d.eE+-]+) max_abs_diff=([\d.eE+-]+) "
    r"top1_match=(\d+)/(\d+) final_token=(\d+) cpu_token=(\d+)"
)
VERIFY_1V3 = re.compile(
    r"\[rknpu-verify\] 1core_vs_3core: logits_bit_exact=(yes|no) "
    r"max_abs_diff=([\d.eE+-]+) token_match=(\d+)/(\d+)"
)
KNOWN_DENSE_MODES = {
    "w4a8-mix",
    "w4a8",
    "w4a8-cert",
    "w4a8-hq",
    "w8a8",
    "q8",
}


def records(path):
    text = path.read_text(errors="replace")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    prior, count = 0, 0
    for match in ROUND.finditer(text):
        index, total = map(int, match.groups())
        if index != prior + 1 or total < index or (prior and count != total):
            raise ValueError(f"{path}: out-of-sequence round {index}/{total}")
        prior, count = (0 if index == total else index), total
        end = END.search(text, match.end())
        stop = end.start() if end else len(text)
        yield f"{path.name} {index}/{total}", text[match.end():stop], text
    if prior or not count:
        raise ValueError(f"{path}: missing profile rounds")


def optional_raw_fields(block, label):
    line = re.search(r"\[rknpu\] " + label + r" ([^\n]+)", block)
    if not line:
        return None
    return dict(re.findall(r"(\w+)=([^\s()]+)", line[1]))


def fields(block, label):
    raw = optional_raw_fields(block, label)
    if raw is None:
        raise ValueError(f"missing {label} counters")
    out = {}
    for name, value in raw.items():
        if re.fullmatch(r"-?\d+", value):
            out[name] = int(value)
    return out


def parse_core_counters(block):
    cores = {}
    for c in range(3):
        raw = optional_raw_fields(block, f"core{c}")
        if raw is not None:
            cores[c] = {k: int(v) for k, v in raw.items() if re.fullmatch(r"-?\d+", v)}
    if 0 not in cores:
        raise ValueError("missing core0 counters")
    return cores


def summarize(block):
    bench, total = BENCH.search(block), TOTAL.search(block)
    if not bench or not total:
        raise ValueError("missing timing or final token")
    pp_n, tg_n, threads, pp_tps, tg_tps = bench.groups()
    total_ms, final_tok = total.groups()
    cpu = "[profile] CPU-only build" in block
    if cpu:
        return {
            "threads": threads,
            "pp": pp_tps,
            "tg": tg_tps,
            "tg_n": int(tg_n),
            "total_ms": total_ms,
            "token": int(final_tok),
            "clock_mhz": "-",
            "core_mask": None,
            "cores": {},
            "submits": 0,
            "tasks": 0,
            "avg_tasks": "-",
            "irq": "-",
            "irq_all": False,
            "wait_ms": "-",
            "clean_ms": "-",
            "inv_ms": "-",
            "timeouts": 0,
            "dma_errors": 0,
            "cache_errors": 0,
            "fallbacks": 0,
            "rc": 0,
        }

    cfg = optional_raw_fields(block, "config") or {}
    clock_mhz = cfg.get("clock_mhz", "-")
    core_mask = int(cfg["core_mask"], 0) if "core_mask" in cfg else None

    cores = parse_core_counters(block)
    clean = fields(block, "clean")
    invalidate = fields(block, "invalidate")

    core_submits_sum = sum(c["submissions"] for c in cores.values())
    core_submits_max = max(c["submissions"] for c in cores.values())
    total_tasks = sum(c.get("tasks", c["submissions"]) for c in cores.values())
    total_timeouts = sum(c.get("timeouts", 0) for c in cores.values())
    total_dma_errors = sum(c.get("dma_errors", 0) for c in cores.values())
    max_wait_us = max(c.get("wait_us", c.get("poll_us", 0)) for c in cores.values())

    irq = "-"
    irq_all = False
    if all("irq_wakes" in c for c in cores.values()):
        wakes = sum(c["irq_wakes"] for c in cores.values())
        if not 0 <= wakes <= core_submits_sum:
            raise ValueError("impossible IRQ wake count")
        if core_submits_sum:
            irq = f"{100 * wakes / core_submits_sum:.3f}%"
            irq_all = wakes == core_submits_sum

    cache_errors = clean["errors"] + invalidate["errors"]

    if "[rknpu] dense linear:" in block:
        dense_raw = optional_raw_fields(block, "dense linear:") or {}
        mode = dense_raw.get("mode", cfg.get("mode", ""))
        if mode and mode not in KNOWN_DENSE_MODES:
            raise ValueError(f"unknown dense mode: {mode}")
        rc = int(dense_raw["error"])
        if "CPU fallback disabled" not in block or (not core_submits_max and not rc):
            raise ValueError("dense round did not confirm NPU execution without fallback")
        submits = int(dense_raw.get("submits", core_submits_max))
        if "chained_tasks" in dense_raw:
            total_tasks = int(dense_raw["chained_tasks"])
        if "avg_tasks_per_submit" in dense_raw:
            avg_tasks = dense_raw["avg_tasks_per_submit"]
        else:
            avg_tasks = f"{total_tasks / submits:.2f}" if submits else "0.00"
        fallbacks = 0
    else:
        fallback = re.search(r"cpu_fallbacks=(\d+)", block)
        status = re.search(r"last rc=(-?\d+)", block)
        if not fallback or not status:
            raise ValueError("missing fallback or return code")
        submits = core_submits_max
        avg_tasks = f"{total_tasks / submits:.2f}" if submits else "0.00"
        fallbacks, rc = int(fallback[1]), int(status[1])

    return {
        "threads": threads,
        "pp": pp_tps,
        "tg": tg_tps,
        "tg_n": int(tg_n),
        "total_ms": total_ms,
        "token": int(final_tok),
        "clock_mhz": clock_mhz,
        "core_mask": core_mask,
        "cores": cores,
        "submits": submits,
        "tasks": total_tasks,
        "avg_tasks": avg_tasks,
        "irq": irq,
        "irq_all": irq_all,
        "wait_ms": f"{max_wait_us / 1000:.3f}",
        "clean_ms": f"{clean['time_us'] / 1000:.3f}",
        "inv_ms": f"{invalidate['time_us'] / 1000:.3f}",
        "timeouts": total_timeouts,
        "dma_errors": total_dma_errors,
        "cache_errors": cache_errors,
        "fallbacks": fallbacks,
        "rc": rc,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare zllm profile rounds. Exit 1 for mismatches or device errors, "
                    "2 for incomplete logs. A dash means unavailable."
    )
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--require-npu", action="store_true", help="Fail on zero submissions")
    parser.add_argument("--require-irq", action="store_true",
                        help="Require an IRQ wake for every submission")
    parser.add_argument("--expect-token", type=int, help="Default is the first round's final ID")
    parser.add_argument("--expect-core-mask", type=lambda s: int(s, 0),
                        help="Require config core_mask and active per-core submissions (e.g. 0x7)")
    parser.add_argument("--max-submits-per-tok", type=float,
                        help="Fail if submits / tg_tokens exceeds this threshold")
    parser.add_argument("--allow-w4-token", action="store_true",
                        help="Allow W4A8 final token mismatch against --expect-token; "
                             "if [rknpu-verify] is present, require cosine_sim >= 0.99")
    args = parser.parse_args()
    expected = args.expect_token
    failed = False
    print("log round threads clock_mhz core_mask pp34 tg64 total_ms token submits tasks "
          "avg_tasks IRQ_rate wait_ms clean_ms invalidate_ms timeouts DMA_errors "
          "cache_errors CPU_fallbacks rc result")
    for path in args.logs:
        checked_verify = False
        for label, block, full_text in records(path):
            if error := re.search(r"\[rknpu\] dense inference failed \((-?\d+)\)", block):
                print(f"{label} dense inference aborted rc={error[1]} FAIL")
                failed = True
                continue
            try:
                info = summarize(block)
            except (ValueError, KeyError) as error:
                print(f"{label}: {error}", file=sys.stderr)
                return 2
            if expected is None:
                expected = info["token"]
            ok = not any((
                info["timeouts"],
                info["dma_errors"],
                info["cache_errors"],
                info["fallbacks"],
                info["rc"],
            ))
            if not args.allow_w4_token:
                if info["token"] != expected:
                    print(f"{label}: expected final token {expected}, got {info['token']}",
                          file=sys.stderr)
                    ok = False
            elif not checked_verify:
                checked_verify = True
                vm = VERIFY.search(full_text)
                if vm:
                    vmode = vm[1]
                    if vmode not in KNOWN_DENSE_MODES:
                        print(f"{label}: unknown verify mode {vmode}", file=sys.stderr)
                        ok = False
                    cos = float(vm[2])
                    if cos < 0.99:
                        print(f"{label}: verify cosine_sim={cos:.6f} < 0.99", file=sys.stderr)
                        ok = False
                v13 = VERIFY_1V3.search(full_text)
                if v13 and v13[1] != "yes":
                    print(f"{label}: 1core_vs_3core logits not bit-exact (diff={v13[2]})",
                          file=sys.stderr)
                    ok = False

            if args.require_npu or args.require_irq:
                ok &= info["submits"] > 0
            if args.require_irq and info["submits"]:
                ok &= info["irq_all"]
            if args.expect_core_mask is not None:
                want = args.expect_core_mask
                if info["core_mask"] is not None and info["core_mask"] != want:
                    print(f"{label}: expected core_mask 0x{want:x}, got 0x{info['core_mask']:x}",
                          file=sys.stderr)
                    ok = False
                for c in range(3):
                    if want & (1 << c):
                        if c not in info["cores"] or info["cores"][c]["submissions"] <= 0:
                            print(f"{label}: expected active core{c} submissions for mask 0x{want:x}",
                                  file=sys.stderr)
                            ok = False
            if args.max_submits_per_tok is not None and info["tg_n"] > 0:
                spt = info["submits"] / info["tg_n"]
                if spt > args.max_submits_per_tok:
                    print(f"{label}: submits/tok={spt:.2f} > {args.max_submits_per_tok:.2f}",
                          file=sys.stderr)
                    ok = False

            mask_str = f"0x{info['core_mask']:x}" if info["core_mask"] is not None else "-"
            print(
                label, info["threads"], info["clock_mhz"], mask_str,
                info["pp"], info["tg"], info["total_ms"], info["token"],
                info["submits"], info["tasks"], info["avg_tasks"],
                info["irq"], info["wait_ms"], info["clean_ms"], info["inv_ms"],
                info["timeouts"], info["dma_errors"], info["cache_errors"],
                info["fallbacks"], info["rc"], "PASS" if ok else "FAIL",
            )
            failed |= not ok
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"Invalid capture: {error}", file=sys.stderr)
        sys.exit(2)
