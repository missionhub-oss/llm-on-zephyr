# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

OPS = (
    "rmsnorm",
    "quant",
    "npu_qkv",
    "qkv_prep",
    "cpu_attn",
    "npu_attn",
    "npu_oproj",
    "npu_gate_up",
    "swiglu",
    "npu_down",
    "npu_lmhead",
    "dequant",
    "argmax",
    "cert_refine",
    "cache_clean",
    "cache_inv",
    "step_begin",
    "step_end",
)
TRACKS = ("NPU", "CPU", "DMA")
TICKS_PER_US = 24

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TR_RECORD_RE = re.compile(
    r"\bTR\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"
)
SUMMARY_STEP_RE = re.compile(
    r"^(partial\s+)?step=(\d+)\s+npu_active_us=([\d.]+)\s+bubble_us=([\d.]+)\s+"
    r"bubble=([\d.]+)%\s+cpu_overlap_us=([\d.]+)\s*$"
)
SUMMARY_GAP_RE = re.compile(r"^\s+([a-z0-9_]+)\s+gap_us=([\d.]+)\s*$")
SUMMARY_TAIL_RE = re.compile(
    r"^complete_steps=(\d+)\s+overwritten_events=(\d+)\s*$"
)
STATS_RE = re.compile(
    r"\[stats\]\s+threads=(\d+)\s+prompt=(\d+)\s+tok\s+\(([\d.]+)\s+ms,\s+([\d.]+)\s+tok/s\)"
    r"\s*\|\s*decode=(\d+)\s+tok\s+\((\d+)\s+steps,\s+([\d.]+)\s+ms,\s+([\d.]+)\s+tok/s\)"
)


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    track: int
    op: str
    layer: int
    arg: int


@dataclass
class SummaryStep:
    label: str
    partial: bool
    npu_active_us: float
    bubble_us: float
    bubble_pct: float
    cpu_overlap_us: float
    gap_us: dict[str, float] = field(default_factory=dict)


@dataclass
class DecodeStats:
    threads: int
    prompt_tokens: int
    prompt_ms: float
    prompt_tps: float
    decode_tokens: int
    decode_steps: int
    decode_ms: float
    decode_tps: float


@dataclass
class ParsedLog:
    source: str
    events: list[Event]
    summary_steps: list[SummaryStep]
    complete_steps: int | None
    overwritten_events: int | None
    decode_stats: list[DecodeStats]


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line).rstrip("\r\n")


def read_events(path: Path):
    with path.open(errors="replace") as stream:
        for number, raw in enumerate(stream, 1):
            line = strip_ansi(raw)
            match = TR_RECORD_RE.search(line)
            if not match:
                if re.search(r"\bTR\s+\d", line):
                    raise ValueError(f"{path}:{number}: incomplete trace record")
                continue
            ts, dur, track, op, layer, arg = match.groups()
            track, op, layer, arg = map(int, (track, op, layer, arg))
            if track >= len(TRACKS) or op >= len(OPS) or layer > 255 or arg > 0xFFFFFFFF:
                raise ValueError(f"{path}:{number}: invalid trace field")
            # Three fractional digits preserve exact 24 MHz ARM arch timer ticks.
            start = round(Decimal(ts) * TICKS_PER_US)
            length = round(Decimal(dur) * TICKS_PER_US)
            yield Event(start, start + length, track, OPS[op], layer, arg)


def parse_log(path: Path) -> ParsedLog:
    events: list[Event] = []
    summary_steps: list[SummaryStep] = []
    decode_stats: list[DecodeStats] = []
    complete_steps: int | None = None
    overwritten_events: int | None = None
    current_summary: SummaryStep | None = None

    with path.open(errors="replace") as stream:
        for number, raw in enumerate(stream, 1):
            line = strip_ansi(raw)
            tr_match = TR_RECORD_RE.search(line)
            if tr_match:
                current_summary = None
                ts, dur, track, op, layer, arg = tr_match.groups()
                track, op, layer, arg = map(int, (track, op, layer, arg))
                if track >= len(TRACKS) or op >= len(OPS) or layer > 255 or arg > 0xFFFFFFFF:
                    raise ValueError(f"{path}:{number}: invalid trace field")
                start = round(Decimal(ts) * TICKS_PER_US)
                length = round(Decimal(dur) * TICKS_PER_US)
                events.append(Event(start, start + length, track, OPS[op], layer, arg))
                continue
            if re.search(r"\bTR\s+\d", line):
                raise ValueError(f"{path}:{number}: incomplete trace record")

            step_match = SUMMARY_STEP_RE.match(line)
            if step_match:
                partial_flag, step_id, active_s, bubble_s, pct_s, ov_s = step_match.groups()
                current_summary = SummaryStep(
                    label=step_id,
                    partial=bool(partial_flag),
                    npu_active_us=float(active_s),
                    bubble_us=float(bubble_s),
                    bubble_pct=float(pct_s),
                    cpu_overlap_us=float(ov_s),
                )
                summary_steps.append(current_summary)
                continue

            if current_summary is not None:
                gap_match = SUMMARY_GAP_RE.match(line)
                if gap_match:
                    op_name, gap_val = gap_match.groups()
                    current_summary.gap_us[op_name] = float(gap_val)
                    continue
                current_summary = None

            tail_match = SUMMARY_TAIL_RE.match(line)
            if tail_match:
                complete_steps = int(tail_match.group(1))
                overwritten_events = int(tail_match.group(2))
                continue

            stats_match = STATS_RE.search(line)
            if stats_match:
                decode_stats.append(
                    DecodeStats(
                        threads=int(stats_match.group(1)),
                        prompt_tokens=int(stats_match.group(2)),
                        prompt_ms=float(stats_match.group(3)),
                        prompt_tps=float(stats_match.group(4)),
                        decode_tokens=int(stats_match.group(5)),
                        decode_steps=int(stats_match.group(6)),
                        decode_ms=float(stats_match.group(7)),
                        decode_tps=float(stats_match.group(8)),
                    )
                )

    return ParsedLog(
        source=str(path),
        events=events,
        summary_steps=summary_steps,
        complete_steps=complete_steps,
        overwritten_events=overwritten_events,
        decode_stats=decode_stats,
    )
