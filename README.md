<div align="center">

<h1>zLLM</h1>

<p><strong>A lightweight, high-performance LLM engine and runtime suite for Zephyr RTOS.</strong><br/>
Heterogeneous CPU (<code>ARM64 NEON SDOT / SME2</code> · <code>x86-64 SSE2 / AVX2+FMA</code>) and NPU (<code>RK3588 3-Core RKNPU2</code>) execution for edge models</p>

<p>
  <img src="https://img.shields.io/badge/Zephyr_RTOS-v4.5%2B-7829D2?style=flat-square&logo=zephyr&logoColor=white" alt="Zephyr RTOS" />
  <img src="https://img.shields.io/badge/Backends-ARM64_%C2%B7_x86--64_%C2%B7_RK3588_RKNPU2-0091BD?style=flat-square" alt="Backends: ARM64, x86-64, RK3588 RKNPU2" />
  <img src="https://img.shields.io/badge/Formats-.asmbin_v1--v4_%C2%B7_GGUF_v2%2Fv3-10B981?style=flat-square" alt="Formats: .asmbin v1-v4, GGUF v2/v3" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0" />
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#backends--models">Backends &amp; Models</a> ·
  <a href="#feature-demos">Feature Demos</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#documentation">Docs</a>
</p>

<br/>

<img src="assets/demo.gif" alt="Zephyr RTOS ARM64 HVF vs Debian Linux llama.cpp ARM64 HVF (4 vCPU)" width="100%" />

<sub>Real-time 1.0x capture · Identical 4 vCPU / 2 GiB QEMU ARM64 HVF · Apple M5 Pro · Full HD MP4: <a href="assets/demo_zephyr_vs_llama_4core.mp4">assets/demo_zephyr_vs_llama_4core.mp4</a></sub>

</div>

---

## Highlights

- **RTOS-Native Execution**: 1:1 CPU-pinned `K_PRIO_COOP` workers, tickless kernel, polling UART Shell (`zllm:~$`), 3-zone deterministic arena (`PERSIST`, `MODEL`, `SCRATCH`), 2 MiB block MMU regions, and zero `malloc` (~2 ms cold boot, ~68 ms model load).
- **Zephyr-Style Architecture, SoC, Driver & Board Layers (`src/arch/`, `src/socs/`, `src/drivers/`, `src/boards/`)**:
  - **ARM64 CPU** (`src/arch/arm64/`): Zephyr-kernel-style AArch64 assembly (`NEON SDOT` + `SME2 SMOPA`), runtime-dispatched ARMv8.2-A `vdotq_s32` / ARMv8.0-A fallback, inline 1-cycle hardware `FCVT`, and 8-wide NEON DeltaNet/FWHT/RMSNorm kernels.
  - **x86-64 CPU** (`src/arch/x86_64/`): SSE2 baseline with runtime `CPUID`+`XGETBV`-dispatched `AVX2+FMA` kernels across all quantized formats.
  - **SoC Support** (`src/socs/rk3588/` · `socs/`): RK3588 big.LITTLE Cortex-A76/A55 affinity (`rk3588.c`) and PMU counters (`rk_perf.c`), mirrored by top-level Zephyr SoC configs/overlays in `socs/`.
  - **Accelerator Drivers** (`src/drivers/npu/rknpu/`): Pure-C11 3-core RKNPU2 driver with hardware PC task chaining, persistent Zone-B weight packing cache, lossless direct INT8 ternary (`TQ1_0`/`TQ2_0`) packing, CNA weight compression (`DCOMP`), FP16 GQA attention, and DPU dequantization/SiLU offload.
  - **Board Hooks** (`src/boards/` · `boards/`): Target-specific C boot adaptations (such as `qemu_cortex_a53/hvf_boot.c`) mirrored 1:1 with top-level Zephyr board definitions and overlays (`boards/`).
- **Multi-Model & Quantization Coverage**: Unified `.asmbin` v1–v4 and GGUF v2/v3 loaders covering 11 model families and 18 quantization formats (`F32`, `F16`, `BF16`, `Q8_0`, `ASMBIN_Q8_V1/V2`, `Q4_0`, `ASMBIN_Q4_V4`, `Q4_K`, `V4_Q4K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`, `IQ4_NL`, `TQ1_0`, `TQ2_0`, `Q1_0`), with SMP parallel GEMV and head-parallel DeltaNet.
- **Full On-Device Runtime Suite on Zephyr**: Interactive multi-turn chat REPL with effort control, context shifting and `TLG1` telemetry (`src/runtime/`), on-device Mini-GPT trainer with ANSI TUI (`src/train/`), 3-tier AArch64/x86-64 Kernel Fault Surgeon dry-run verifier & zero-float `JEV1` INT8 guard (`src/guard/`), Tiny-C bytecode sandbox with RAM-FS, self-healing app demos and tool-calling agent (`src/sandbox/`), plus speculative Mind-Git decoding.
- **Standard Zephyr Ztest / Twister & QEMU CI**: Native Zephyr Ztest suites (`tests/zephyr/zllm/`) running on `qemu_x86_64`, `qemu_cortex_a53` (HVF/TCG), `processmission/qemu` (`rock-5b` / `rock-5b-plus` with RKNPU2 emulation), and real RK3588 boards.

## Backends & Models

### Execution Backends

| Backend | Targets | Optimizations |
| :--- | :--- | :--- |
| ARM64 CPU | QEMU `virt` (HVF/TCG), RK3588 Cortex-A76/A55 | Zephyr `.S` `NEON SDOT` + `SME2 SMOPA`, runtime `SDOT` dispatch, inline `FCVT`, SMP GEMV |
| x86-64 CPU | `qemu_x86_64` | SSE2 baseline + runtime `CPUID`/`XGETBV` `AVX2+FMA` dispatch across all quant formats |
| RK3588 RKNPU2 | Radxa ROCK 5B / ROCK 5B+, ATK-DLRK3588, `processmission/qemu` | 3-core INT8/FP16 GEMM, persistent Zone-B weight cache, `DCOMP`, `W4A8`, FP16 GQA, DPU offload |

### Model & Format Support

| Scope | Architectures / Formats | Verification Status |
| :--- | :--- | :--- |
| **End-to-End Real Weights** | `Qwen3-0.6B` (`.asmbin` v2: `Q8_0`, `W8A8`, `W4A8-hq`, `W4A8-cert`, `W4A8`) | Real RK3588 silicon + QEMU ARM64 HVF end-to-end chat, 3-slot batching (`M=3`), and decode parity |
| **Multi-Architecture Graph & Quant Engine** | `Qwen3`, `Qwen3-MoE`, `Qwen3.5` (Gated DeltaNet), `Qwen3.5-MoE`, `Qwen4` (HC + PLE + MoE), `Llama`, `Mistral`, `Gemma/Gemma2`, `MiniCPM`, `Phi-2`, `Ternary/BitNet/Bonsai` (`.asmbin` v1–v4 & GGUF v2/v3, 18 quant formats) | Verified across 15 synthetic models on real RK3588 3-core RKNPU2 silicon (`cos 0.9985–0.99999`, exact argmax), `processmission/qemu`, `qemu_cortex_a53`, and `qemu_x86_64` |

> Note: Models whose weights exceed available board RAM (for example, `Qwen4-35B` with ~32 GB PLE shards on a 16 GiB board) are validated via scaled synthetic graph tests rather than full-weight loading on 16 GiB hardware.

## Feature Demos

All zLLM capabilities are exposed through unified, general-purpose Zephyr Shell commands under `src/shell/` with `Tab` completion:

| Command | Module | Description |
| :--- | :--- | :--- |
| `model load\|info\|unload\|verify` | `src/core/` · `src/models/` | Unified loader auto-dispatching `.asmbin` v1–v4 and GGUF v2/v3 across fast Qwen3 and 11-arch graph paths, plus 15-model verification |
| `chat` (interactive) · `chat prompt\|clear\|effort\|maxgen\|b64\|buf` | `src/shell/` · `src/runtime/` | Multi-turn interactive REPL (`you> `) with `/clear`, `/effort`, `/think`, `/maxgen`, `/stats`, `/exit`, plus single-turn scripted forms |
| `device info\|threads\|decode\|npu` | `src/arch/` · `src/socs/` · `src/drivers/` | CPU ISA/thread controls, decode experiments, and RK3588 3-core RKNPU2 (`dense`, `attn`, `dpu`, `clock`, `cores`, `trace`, `test`) |
| `bench decode\|measure\|prefill\|sweep\|profile\|ops\|batch` | `src/shell/` | End-to-end throughput benchmarks, thread scaling sweeps, per-stage profiling, SIMD/NPU kernel micro-benchmarks, and `M=3` batching |
| `train [run] [steps] [tui\|plain] [cpu\|npu] [full]` | `src/train/` | On-device 1.84M-param Mini-GPT AdamW + cosine LR trainer with `.gptckpt` checkpoints and ANSI dashboard |
| `guard jev\|surgeon` | `src/guard/` | Zero-float `JEV1` INT8 (21,280 B) security guard and 3-tier AArch64/x86-64 Kernel Fault Surgeon dry-run verifier |
| `app list\|run\|heal\|theme\|tool` | `src/sandbox/` | 41-opcode Tiny-C bytecode VM, RAM-FS, pixel canvas (`sysmon`, `cube3d`, `arkanoid`), self-healing `fault_div0`, themes, and JSON tool agent |
| `session list\|attach\|detach\|log` | `src/core/` · `src/runtime/` | 3-slot concurrent KV sessions and persistent `TLG1` binary telemetry ring (`dump`, `clear`) |

## Benchmarks

### Radxa ROCK 5B+ (`RK3588`, 4x Cortex-A76 + 3-Core 1000 MHz RKNPU2, `Qwen3-0.6B`)

| Mode | `pp34` | `pp512` (`attn 1`) | Single `tg64` | 3-Slot `M=3` |
| :--- | ---: | ---: | ---: | ---: |
| CPU `Q8_0` baseline | 197.38 tok/s | — | 25.97 tok/s | — |
| NPU `w8a8` (`DCOMP`) | 468.12 tok/s | 636.43 tok/s | 26.71 tok/s | **72.21 tok/s** |
| NPU `w4a8-hq` | 556.84 tok/s | 719.88 tok/s | **34.05 tok/s** | **83.71 tok/s** |
| NPU `w4a8` | **699.33 tok/s** | **832.15 tok/s** | **44.97 tok/s** | **114.82 tok/s** |

On-target microsecond pipeline tracing measured **83.83%** 3-core NPU utilization (`16.17%` inter-task bubble). See [docs/rknpu2.md](docs/rknpu2.md) for `1xA55 + 3xNPU` DPU offload A/B results, speculative decoding, and accuracy verification.

### Real RK3588 Silicon Multi-Format Kernel Benchmarks (`bench ops npu`, `1024×1024`, Median of 15)

Measured on real RK3588 hardware (`radxa-rock-5b-02`, Cortex-A76 single-thread `NEON+SDOT` vs cached 3-core RKNPU2 with 100% Zone-B weight cache hit rate):

| Kernel / Format | CPU `NEON+SDOT` | 3-Core RKNPU2 (Cached) | Speedup |
| :--- | ---: | ---: | ---: |
| `Q8_0` (`1024×1024`) | 272.0 us (7.71 GOPS) | **93.0 us (22.55 GOPS)** | **2.92x** |
| `Q4_0` (`1024×1024`) | 356.0 us (5.89 GOPS) | **93.0 us (22.55 GOPS)** | **3.83x** |
| `Q4_K` (`1024×1024`) | 489.0 us (4.29 GOPS) | **93.0 us (22.55 GOPS)** | **5.26x** |
| `Q6_K` (`1024×1024`) | 753.0 us (2.79 GOPS) | **93.0 us (22.55 GOPS)** | **8.10x** |
| `TQ2_0` (Ternary) | 396.0 us (5.30 GOPS) | **93.0 us (22.55 GOPS)** | **4.26x** |
| `Q1_0` (1-bit Bonsai) | 1052.0 us (1.99 GOPS) | **93.0 us (22.55 GOPS)** | **11.31x** |
| `F16` (`1024×1024`) | 738.0 us (2.84 GOPS) | **180.0 us (11.65 GOPS)** | **4.10x** |
| `DeltaNet` (`128×128`) | **28.1 us/head** | — | — |
| `FWHT-1024` | **15.4 us** | — | — |

On the same RK3588 board: Mini-GPT on-device training reaches **3,698.4 tok/s** (`train 40 plain`), and zero-float `JEV1` INT8 guard runs at **11.8 us/eval** (`guard jev bench`).

### ARM64 CPU (4 vCPU QEMU ARM64 HVF, Apple M5 Pro, `Qwen3-0.6B Q8_0`)

| Engine (4 vCPU ARM64 HVF) | Cold Boot + Load | `pp34` Median / Peak | `tg64` Median / Peak | 4-Turn Chat Avg |
| :--- | ---: | ---: | ---: | ---: |
| Debian 13 Linux + `llama.cpp` (`b12843`) | ~7 s + ~1.3 s | **798.54** / 798.87 t/s | 132.31 / 211.39 t/s | 146.1 t/s |
| **zLLM on Zephyr (`NEON SDOT + SME2`)** | **~2 ms + ~68 ms** | 667.86 / 679.07 t/s | **163.60** / **229.50 t/s** | **226.2 t/s (1.55x)** |

## Quick Start

```bash
# 1. Initialize workspace with west
west init -m https://github.com/missionhub-oss/zllm --mr main zllm-ws
cd zllm-ws && west update

# 2. Export Qwen3-0.6B .asmbin v2 to models/qwen3-0.6b-q8_0.asmbin
#    (via alesha-pro/llm.asm scripts/export_weights.py --scale-dtype fp16)

# 3a. Build for QEMU ARM64 CPU (4-core interactive Shell, HVF or TCG)
west build -s zllm -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-arm64 -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=n
./zllm/scripts/qemu/run_hvf.sh build-arm64/zephyr/zephyr.elf 4 models/qwen3-0.6b-q8_0.asmbin

# 3b. Build for QEMU x86-64 CPU (SSE2 / AVX2+FMA interactive Shell)
west build -s zllm -b qemu_x86_64 -d build-x86_64 -- -DCONFIG_LLM_AUTO_BENCH=n

# 3c. Build for Radxa ROCK 5B+ with 3-Core RKNPU2
west build -s zllm -b rock_5b_plus/rk3588/smp -d build-rock5bplus -- \
  -DEXTRA_DTC_OVERLAY_FILE="$PWD/zllm/boards/overlays/rock_5b_plus/npu-1g.overlay" \
  -DCONFIG_LLM_RKNPU=y -DCONFIG_LLM_RKNPU_IRQ=y
```

Inside Zephyr Shell (`zllm:~$`):

```text
zllm:~$ model load
zllm:~$ device npu dense w4a8-hq
zllm:~$ chat
Entering interactive chat (type /help for commands, /exit or Ctrl+C to leave).
you> Explain how a CPU cache works in 3 concise sentences.
...
you> /effort high
you> Give a short example of cache locality in C.
...
you> /stats
you> /clear
you> /exit
zllm:~$ model verify npu
zllm:~$ bench ops npu
zllm:~$ train 40 plain
zllm:~$ guard jev bench
zllm:~$ guard surgeon udf
zllm:~$ app heal fault_div0
```

<details>
<summary>Shell Commands and Auto-Bench Build</summary>

- Model & chat: `model load [auto|cpu|npu] [threads]`, `model info`, `model unload`, `model verify [npu]`, `chat` (interactive REPL with `/clear`, `/effort`, `/think`, `/maxgen`, `/stats`, `/help`, `/exit`), `chat "<text>"`, `chat prompt "<text>"`, `chat clear`, `chat effort [off|low|high|xhigh]`, `chat maxgen [n]`, `chat b64 <b64>`, `chat buf clear|append|run|bench`.
- Device & RKNPU2: `device info`, `device threads [n]`, `device decode <q8|w4|exact|spec>`, `device npu dense [w8a8|w4a8-hq|w4a8-cert|w4a8|q8]`, `device npu clock scmi 1000`, `device npu cores 3`, `device npu attn [0|1]`, `device npu dpu [auto|on|off]`, `device npu trace on|off|status|clear|summary|dump`, `device npu test`.
- Benchmarks: `bench decode [tokens]`, `bench measure [pp] [tg]`, `bench prefill [n]`, `bench sweep`, `bench profile [rounds]`, `bench ops [npu]`, `bench batch [steps]`.
- On-device tools & sessions: `train [run] [steps] [tui|plain] [cpu|npu] [full]`, `guard jev [status|bench]`, `guard surgeon [udf|div0|spinlock]`, `app list|run|heal|theme|tool`, `session list|attach|detach`, `session log dump|clear`.
- Optional hypervisor guest controls (`-DCONFIG_ZLLM_HYPERVISOR_SHELL=y`): `vm status|action|fault|mailbox`.
- Auto-bench ELF (`pp34`/`tg64` sweep, per-stage cycle profiler, parity check):

```bash
west build -s zllm -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t-bench -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=y
```

</details>

## Testing

zLLM uses standard Zephyr **West + Twister + Ztest** (`tests/zephyr/zllm/`) covering CPU operators (`zllm_cpu_operators`), multi-model & runtime subsystems (`zllm_subsystems`), and 3-core RK3588 RKNPU2 hardware/QEMU operators (`zllm_rknpu_operators`):

```bash
# Run Ztest via Zephyr Twister on QEMU ARM64 and QEMU x86-64 (15/15 PASS each)
west twister -T zllm/tests/zephyr/zllm -p qemu_cortex_a53/qemu_cortex_a53/smp -p qemu_x86_64 --inline-logs

# Build Ztest image for RK3588 / processmission/qemu (24/24 PASS on rock-5b, rock-5b-plus, and real RK3588)
west build -s zllm/tests/zephyr/zllm -b rock_5b_plus/rk3588/smp -d build-ztest-rk3588
python3 zllm/scripts/qemu/run_qemu_ci.py --qemu /path/to/qemu-system-aarch64 \
  --machine rock-5b-plus --elf build-ztest-rk3588/zephyr/zephyr.elf

# Run host Python tool & CI verification unit tests
python3 -m unittest discover -s zllm/tests -v
```

## Documentation

- [RK3588 RKNPU2 Backend & Hardware Benchmarks](docs/rknpu2.md)
- [RK3588 Pipeline Profiling Tools (`tools/rknpu_profile/`)](docs/rknpu-profiling.md)
- [Single-Stream Decoding on ROCK 5B+](docs/rk3588-decode.md)
- [ATK-DLRK3588 Board Guide](docs/atk-dlrk3588.md)

## References

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — Original x86-64 assembly engine, `.asmbin` v1–v4 format, `export_weights.py`, and `verify_ref.py`.
- [`zephyrproject-rtos/zephyr`](https://github.com/zephyrproject-rtos/zephyr) — Zephyr RTOS (`v4.5+`), ARM64/x86-64 SMP kernel, MMU, Ztest/Twister, and Shell subsystem.
- [`processmission/qemu`](https://github.com/processmission/qemu) — QEMU RK3588 / RKNPU2 emulation used for automated CI testing.
- [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) — Reference end-to-end model and ChatML tokenizer.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — Reference CPU baseline (`b12843`) used for ARM64 HVF comparison.

## License

[Apache-2.0](LICENSE) — see [NOTICE](NOTICE) for clean-room implementation and third-party binary format interoperability attribution.
