# RK3588 NPU inference on Zephyr

The optional pure-C11 backend runs FP16, signed INT8 (`w8a8`), W4A8 (`w4a8`,
`w4a8-cert`, `w4a8-hq`), NPU FP16 GQA attention, and DPU hardware dequantization
and SiLU across all three RK3588 NPU cores (`core_mask=0x7`, up to `1000 MHz`
via SCMI). It uses Qwen3-0.6B Q8_0 weights and the existing Zephyr tokenizer,
KV cache, greedy decoding, and speculative batch verification path. Dense modes
run all 28 layers' linear projections and `lm_head` on the accelerator with CPU
linear fallback disabled.

## Build and boot

Use the west workspace in the [README](../README.md), Zephyr v4.5.0-rc2
and the Zephyr SDK 1.0.1 AArch64 toolchain. From the workspace root:

```sh
west build -p always -b rock_5b_plus/rk3588/smp -s llm-on-zephyr -d build/npu -- \
  -DBOARD_ROOT="$PWD/llm-on-zephyr" -DCONFIG_LLM_RKNPU=y
mkimage -A arm64 -O linux -T kernel -C none -a 0x10000000 -e 0x10000000 \
  -n 'Zephyr RK3588 NPU' -d build/npu/zephyr/zephyr.bin zephyr.img
```

The ROCK 5B+ build uses UART2 at 1,500,000 baud and the board's 128 MiB
RAM window starting at 0x10000000. Check the DDR map before loading files.
The arena occupies [0x40000000, 0x88000000) and the model window occupies
[0x90000000, 0xc0000000). Use the [model export instructions](atk-dlrk3588.md#2-模型与-ddr)
to prepare the same Q8_0 v2 file with FP16 scales.

On a board with the files on a FAT partition, adjust the MMC device,
partition and filenames to match the installation. The following commands
load into RAM and use the DTB already supplied by the lab U-Boot:

```text
fatload mmc 1:1 0x02000000 zephyr.img
fatload mmc 1:1 0x90000000 qwen3q8.bin
crc32 0x90000000 0x265a90c0
```

For the reference file check that the length is 643469504 bytes and CRC32
is `2e1495b4` before running `bootm 0x02000000 - ${fdtcontroladdr}`.
The reference SHA-256 is `14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796`.
For a different export, use its actual length and checksum. The same
addresses work with U-Boot `tftpboot` when Ethernet and the TFTP server
are reachable. The Zephyr application reads DDR directly.

## Verify hardware execution

Run the self-test even on a board without weights. It compares real NPU
output against CPU references (double precision for FP16 and exact
integer products for INT8). The driver requires the
board firmware to supply the NPU regulator and grant access to the PMU,
CRU and NPU. It owns core 0 exclusively and uses the two local IOMMUs in
bypass mode with identity-mapped DMA buffers below 4 GiB.

```text
llm npu test
llm start 4 0x265a90c0
llm bench 64
llm npu on
llm npu reset
llm bench 64
llm npu stats
llm npu all
llm bench 64
llm npu stats
llm npu q8
llm bench 64
llm npu stats
llm npu off
```

Compare the prompt and generated token IDs, the number of accepted NPU
results, validation errors and CPU fallbacks. A successful answer alone
does not establish hardware execution. Use `llm measure` for fixed
34-token prefill and 64-step decode measurements. Record the thread count
and whether the weights were already prepared.

| Command | Work sent to core 0 |
| --- | --- |
| `llm npu on` | Layer 0 Q projection in FP16 |
| `llm npu all` | All layers, Q, K and V in FP16 |
| `llm npu q8` | All layers, Q, K and V with INT8 inputs and INT32 dot products |
| `llm npu dense` | All linear layers including the vocabulary projection in prefill and decode |

The runtime starts in CPU mode. Each enable command runs the selected
kernel's self-test. Changing modes clears counters. `llm npu reset` clears
counters while retaining prepared weights. `llm npu test` tests both kernels
and leaves offload disabled.

FP16 mode uses up to 16 MiB of scratch for Qwen3-0.6B and caches packed
weights in the remaining arena (8 MiB per layer). Uncached layers stream
through scratch. INT8 mode applies the activation and weight scales after
each 32-element dot product on the CPU. This preserves Q8_0 block scaling
with 64 native submissions per full QKV projection on the reference model.

In prefill-only modes the first eight calls, the first projection of each layer in all-layer
mode and periodic samples are checked against the CPU Q8_0 path. Each
token must meet relative RMSE ≤ 0.035, peak relative error ≤ 0.05 and
cosine similarity ≥ 0.999. A rejected projection uses the CPU result.
Failure on a layer's first all-layer check stops offload. Inspect
`llm npu stats` before re-enabling it.

## Dense inference and profiling

The following build was tested on an 8 GiB ROCK 5B+ at boot clocks.
The extra overlay reserves [0x20000000, 0x88000000) for the arena.
Check that this memory is available. The 256-token context leaves space
for packed CPU and NPU weights and the optional decode experiments.

```sh
west build -p always -b rock_5b_plus/rk3588/smp -s llm-on-zephyr -d build/dense -- \
  -DBOARD_ROOT="$PWD/llm-on-zephyr" -DCONFIG_LLM_RKNPU=y \
  -DCONFIG_LLM_DEFAULT_CTX=256 -DCONFIG_LLM_RKNPU_IRQ=y \
  -DCONFIG_LLM_DECODE_EXPERIMENTS=y -DCONFIG_LLM_BLOCK_DOT=y \
  -DCONFIG_ARM64_PMUV3=y \
  -DEXTRA_DTC_OVERLAY_FILE="$PWD/zllm/boards/overlays/rock_5b_plus/decode.overlay"
```

After loading the reference model and booting, capture the serial output.

```text
llm start 4 0x265a90c0
llm npu dense
llm bench 4
llm profile 2
llm bench 64
llm npu stats
llm npu off
llm bench 64
```

Compare the prompt and generated IDs from both 64-token requests. Use
`python3 scripts/profile/check_npu_profile.py --require-irq capture.log` to check
the repeated profiles. For polling builds use `--require-npu`. The checker
compares final token IDs and detects device errors, missed IRQs and
fallbacks. A final token match alone does not verify a complete answer.
The profile command runs 1–20 rounds (default 3). It clears KV and
performance counters between rounds while retaining packed weights.

Dense mode packs each Q8_0 v2 matrix once per activation of the mode.
Adjacent 32-element blocks share one 64-byte panel. For each block,
the other half of the activation is zero. The NPU reads the packed
weights from shared DDR and returns INT32 products. A fused host loop
applies the token and weight scales while accumulating directly from
the DMA buffer. The FP16 and INT8 caches share storage, so switching
formats invalidates prepared layouts.

The device executes all four fused linear projections per layer and the
output head. Quantization, scale application, RMSNorm, RoPE, attention,
SiLU, residual updates and token selection still execute on the CPU.
An error aborts the dense request and clears its context. No linear
projection falls back to a CPU matrix kernel. The CPU workers park
during device submissions. With the IRQ option the submitter waits on
a semaphore for SPI 110. If an interrupt is missing the driver switches
to bounded polling. Wait time includes scheduling and is not CPU usage.

### ROCK 5B+ results at boot clocks

| Mode | pp34 tok/s | tg64 tok/s | Hardware submissions per round |
| --- | ---: | ---: | ---: |
| CPU in the interrupt-enabled image | 94.03 | 14.13 | 0 |
| Core 0 dense, polling | 8.69 | 1.76 | 755,808 |
| Core 0 dense, interrupts (both rounds) | 8.28 | 1.57 | 755,808 |

Each interrupt round woke the submitter 755,808 times, with no DMA
errors, timeouts or CPU projection fallback. Both rounds finished on
token 14, matching CPU. A separate greedy CPU-cache explanation generated
the same 52 IDs on CPU and NPU. This is a parity check on one request.
The interrupt path allows other threads to run while awaiting hardware
but increases latency. No CPU utilization percentage was measured.

Each serial step needs 11,360 submissions to preserve independent scales
for every 32-element dot product. In the first interrupt profile, gate/up
and SiLU took 172.52 ms per step and the output head took 149.28 ms.
The dense path is slower than CPU decoding and does not reach 100 tok/s.
For the separate prefill-only Q8 mode, the 25-token prompt improved from
10.97 to 15.89 tok/s with wider tiles in polling mode. Decode in that
mode still runs on CPU.

## Operator validation

On a ROCK 5B, the six FP16 and seven INT8 self-tests passed. A separate
board test used the first 16 normalized prompt embeddings from the
reference model and its layer 0 QKV matrix. With batches of 16, 9 and 2,
all 18 comparisons across the three modes with and without space for
packed weights passed. Worst per-token relative RMSE against CPU Q8_0
was 0.005601 for FP16 and 1.704e-7 for INT8.

## ROCK 5B+ end-to-end results

The 613.66 MiB model took 54.035 seconds to read from the FAT partition
on `mmc 1:1` at 11.4 MiB/s. CRC32 matched after readback. Loading the
same file over UART2 with YMODEM took 4927.35 seconds. Initializing the
model from DDR took 217.9 ms with CPU packing enabled.

With four Cortex-A76 workers and a 2048-token context, `llm bench 64`
processed 25 prompt tokens in two batches (16 and 9). Both all-layer
modes verified 28/28 layers, accepted all 56 projections and recorded
zero CPU fallbacks. Of those projections, 29 were compared with CPU
output per mode. Worst relative RMSE was 0.02270 for FP16 and 2.840e-7
for INT8. Greedy generation first differed from CPU at token 18 for
FP16 and token 20 for INT8 (one-based). These checks measure projection
error, not identical text generation.

Single `llm measure` runs with the same model, after the generation tests:

| Mode | Prefill, 34 tokens (tok/s) | Decode, 64 steps (tok/s) |
| --- | ---: | ---: |
| CPU | 65.60 | 14.01 |
| FP16 QKV | 27.93 | 14.01 |
| INT8 QKV | 10.47 | 14.01 |

The NPU modes are experimental and slower than CPU prefill here. The
arena held eight packed FP16 layers. The other twenty required streaming.
The original INT8 path used 57,344 small matrix submissions for the
25-token prompt. The wider native tiles reduce that count to 3,584.

## Pipeline trace

Load the model and select the dense mode before starting a capture. The
inference thread handles the following shell commands in order.

```text
zllm npu dense w4a8-mix
zllm npu trace on
zllm measure 1 1
zllm npu trace off
zllm npu trace summary
zllm npu trace dump
```

Tracing starts disabled. Each `on` starts a new capture. The ring retains
the latest 4096 events in completion order. Use `status` to inspect ring
occupancy, `clear` to reset buffered events, and `dump 256` to print only
the latest 256 records. Each record contains `TR ts_us dur_us track op layer arg`.
Fractional microseconds preserve the 24 MHz timer resolution. Tracks 0,
1 and 2 represent NPU submissions, CPU work and cache maintenance.
The argument identifies the step position, NPU core mask, cache byte
count, CPU worker or row count depending on the operation.

The summary measures NPU activity from the first core kick through
observed completion of each submission. It counts simultaneous cores
once. Bubble time covers gaps between submissions in the same step.
The percentage uses the interval from the first kick to the last
completion. CPU overlap counts the union of CPU spans during NPU
activity. Per-operation coverage can overlap when workers run in
parallel or invalidate cache lines inside a CPU operation.

Save the serial output and run the profiler from the application directory.

```sh
python3 -m tools.rknpu_profile analyze serial.log --chrome-out trace.json --html-out timeline.html
```

See [RKNPU pipeline profiling tools](rknpu-profiling.md) for A/B trace
comparison (`compare`), threshold gating (`gate`), and per-layer metrics.
Open `trace.json` in Perfetto or open `timeline.html` directly in a browser.
A `partial` label means only part of a step was captured.
This can happen during long prefill batches when events overwrite the
initial step marker.

## Three-core Pure-C11 NPU, FP16 Attention, DPU Offload & 3-Slot Sessions

Using `boards/overlays/rock_5b_plus/npu-1g.overlay` (1,920 MiB `llm_arena` + SCMI clocks),
3-core NPU (`llm npu clock scmi 1000`, `llm npu cores 3`), hardware PC task
chaining (113 submissions/token), CNA hardware DCOMP weight compression,
3-core NPU FP16 GQA attention (`llm npu attn 1`), split-half async `lm_head`,
fused `RMSNorm + quant`, DPU hardware dequantization + SiLU (`llm npu dpu auto`),
and 3-slot concurrent `M=3` batching (`llm coord bench 64`), real-hardware
measurements on `radxa-rock-5b-plus-00` (`qwen3q8.bin`, `CRC32=2e1495b4`,
`rk_clocks bench`, `timeouts=0`, `dma_errors=0`, `cpu_fallbacks=0`) are:

### 4x Cortex-A76 + 3-Core NPU (1000 MHz SCMI)

| Mode | `pp34` | `pp512` (`attn 1`) | Single `tg64` | 3-Slot `M=3` (`llm coord bench 64`) | Proofread `spec 1` | `verify cosine_sim` (`1c==3c`) |
|---|---:|---:|---:|---:|---:|---:|
| CPU Q8 baseline | 197.38 tok/s | — | 25.97 tok/s | — | — | — |
| `w8a8` (DCOMP 7.25 bpw) | 468.12 tok/s | 636.43 tok/s | 26.71 tok/s | **72.21 tok/s** (24.07/slot) | — | **0.9915** (`bit_exact`) |
| `w4a8-hq` (Attn+Edge W8, Mid FFN W4, Cert Head) | 556.84 tok/s | 719.88 tok/s | **34.05 tok/s** | **83.71 tok/s** (27.90/slot) | — | **0.9437** (`bit_exact`) |
| `w4a8-cert` (W4 + Q8_0 Certified Head) | 619.89 tok/s | 824.97 tok/s | 44.72 tok/s (IRQ 43.62) | — | **179.90 tok/s** (108/108) | 0.4443 (`bit_exact`) |
| `w4a8` (Full W4A8) | **699.33 tok/s** | **832.15 tok/s** | **44.97 tok/s** | **114.82 tok/s** (38.27/slot) | **190.04 tok/s** (108/108) | 0.4466 (`bit_exact`) |

On-target microsecond pipeline tracing (`llm npu trace on`) measured **83.83%**
3-core NPU active utilization and **16.17%** inter-task bubble (`w4a8`, `2.80 ms/step`).

### 1x Cortex-A55 + 3-Core NPU (`llm npu vm2_sim 1`) — DPU Offload A/B

Offloading `INT32->FP32` conversion, per-row `a_scale` (`REG_DPU_BS_MUL_CFG`),
per-channel `w_scale[n]` (`DPU_RDMA`/`DPU_EW_MUL`, up to 8128 channels/task),
and `Gate+Up` SiLU LUT into RK3588 DPU silicon (`llm npu dpu auto`) significantly
accelerates single-A55 virtualized inference:

| Mode (`1xA55 + 3xNPU`) | `dpu=off` `tg64` / `M=3` | `dpu=auto` `tg64` / `M=3` | `tg64` Gain | `dequant_us` Reduction |
|---|---:|---:|---:|---:|
| `w8a8` | 19.32 / 35.67 tok/s | **19.77 / 37.86 tok/s** | +2.3% / +6.1% | — |
| `w4a8-hq` | 17.49 / 27.71 tok/s | **18.93 / 29.55 tok/s** | **+8.2% / +6.6%** | 1040.4 -> 766.9 ms (-26.3%) |
| `w4a8` | 24.09 / 41.03 tok/s | **26.97 / 43.22 tok/s** | **+12.0% / +5.3%** | 928.2 -> 542.2 ms (-41.6%) |

### Additional Shell Commands

- `llm npu clock scmi 1000`, `llm npu cores 3`, `llm npu poll [0|1]`, `llm npu attn [0|1]`, `llm npu dpu [auto|on|off]`, `llm npu vm2_sim [0|1]`
- `llm npu dense [w8a8|w4a8-hq|w4a8-cert|w4a8|w4a8-mix|q8]`, `llm npu verify`, `llm npu spec [0|1]`
- `llm maxgen [0|n]` (default `0`: stream until `<|im_end|>`, clamped to slot KV capacity)
- `llm chat_b64 <b64>`, `llm bench_b64 <n> <b64>`, `llm buf clear|append <b64>|chat|bench <n>` (lossless UTF-8 over UART)
- `llm session list|attach <0|1|2>|detach`, `llm mailbox read`, `llm coord bench [steps]`
- `llm vm status|action <linux|zephyr> <op>`, `llm fault inject <linux|zephyr> <kind>`

## Block dot products

`CONFIG_LLM_BLOCK_DOT` interleaves four tokens in the NEON prefill
kernel, applies one scale per 32-element integer dot and partitions
packed rows into smaller tiles. This changes rounding and can change
greedy output. Decode retains the existing packed SDOT kernel.
The block-dot option alone reached 101.14 tok/s prefill with eight
workers, with decode at 13.21 tok/s. These are single runs.

Single-sequence dense decoding reads 633,233,408 bytes of Q8_0 matrix
data per token including the output projection. At 100 generated
tokens per second the current algorithm would need 63.32 GB/s of
weight reads alone. The measured results do not reach this target.

## Implementation references

The upstream [Rockchip SDK](https://github.com/rockchip-linux/rknpu2)
ships platform-specific runtimes. This application uses Zephyr MMIO,
cache maintenance and bounded polling directly, without a Linux kernel,
DRM device or vendor shared library. The register interface can be
cross-checked against [Linux Rocket](https://github.com/torvalds/linux/tree/master/drivers/accel/rocket).

The [open inference runtime](https://github.com/happyme531/open_rknpu2_lm_infer)
and [matrix library](https://github.com/happyme531/rknpu2_matmul_open)
are architectural references for the separation between model execution,
weight layout and device submission. The Zephyr path uses the existing
application's model format and shell.
