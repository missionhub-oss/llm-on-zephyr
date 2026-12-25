# RK3588 RKNPU Pipeline Profiling Tools

`zLLM` includes an on-target 24 MHz hardware-timer ring buffer (`src/rknpu_trace.c`) and an offline Python profiling package (`tools/rknpu_profile/`) for measuring NPU active utilization, inter-task pipeline bubbles, CPU overlap, per-operation latency, and per-layer breakdowns.

## On-Target Capture

Inside the Zephyr Shell on ROCK 5B / ROCK 5B+:

```text
uart:~$ zllm npu dense w4a8
uart:~$ zllm npu trace on
uart:~$ zllm bench 8
uart:~$ zllm npu trace off
uart:~$ zllm npu trace status
uart:~$ zllm npu trace summary
uart:~$ zllm npu trace dump 1000
```

Supported `zllm npu trace` subcommands:

- `on`: clear the 4,096-event ring buffer and start recording.
- `off`: stop recording while keeping buffered events intact.
- `status`: print `enabled`, `buffered`, `written`, and `overwritten` counters.
- `clear`: reset buffered events without changing the enabled state.
- `summary`: run sweep-line bubble and CPU-overlap aggregation on target.
- `dump [max_events]`: print `TR ts_us dur_us track op layer arg` records (tracks: `0=NPU`, `1=CPU`, `2=DMA`).

## Offline Analysis

Run the profiler directly with standard-library Python 3 (no external packages required):

```bash
python3 -m tools.rknpu_profile analyze serial.log \
  --per-layer \
  --top 10 \
  --chrome-out trace.json \
  --json-out report.json \
  --md-out report.md \
  --html-out timeline.html
```

- `--chrome-out`: exports Perfetto / Chrome Trace JSON with separate concurrent worker lanes and `Pipeline Activity` counter tracks (`npu_active`, `cpu_workers`).
- `--html-out`: exports a self-contained offline interactive HTML timeline with zoom, pan, layer filter, per-operation latency table, and top inter-NPU bubbles.
- `--json-out` / `--md-out`: exports structured JSON or Markdown reports.

Logs containing only `zllm npu trace summary` output (without `dump` records) are also supported for summary analysis, A/B comparison, and regression gating.

The existing `scripts/profile/analyze_pipeline_trace.py` CLI remains available as a compatible entrypoint:

```bash
python3 scripts/profile/analyze_pipeline_trace.py serial.log --chrome-out trace.json --html-out timeline.html
```

## A/B Comparison

Compare two captures (for example, `dpu=off` vs `dpu=auto`, or `w4a8-cert` vs `w4a8`):

```bash
python3 -m tools.rknpu_profile compare baseline.log candidate.log --md-out diff.md --json-out diff.json
```

## Regression Gate

Enforce bubble or NPU utilization thresholds in automated board runs (exits `0` on pass, `1` on regression):

```bash
python3 -m tools.rknpu_profile gate serial.log \
  --min-npu-util-pct 80.0 \
  --max-bubble-pct 20.0 \
  --max-unattributed-us 1000.0
```
