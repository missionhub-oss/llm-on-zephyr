<div align="center">

<h1>zLLM</h1>

<p><strong>A lightweight, high-performance LLM inference engine for Zephyr RTOS.</strong><br/>
Heterogeneous CPU (<code>ARM64 NEON</code> / <code>SME2</code>) and NPU (<code>RK3588 RKNPU2</code>) execution for edge models</p>

<p>
  <img src="https://img.shields.io/badge/Zephyr_RTOS-v4.5%2B-7829D2?style=flat-square&logo=zephyr&logoColor=white" alt="Zephyr RTOS" />
  <img src="https://img.shields.io/badge/Backends-ARM64_NEON_%C2%B7_SME2_%C2%B7_RKNPU2-0091BD?style=flat-square" alt="Backends: ARM64 NEON, SME2, RKNPU2" />
  <img src="https://img.shields.io/badge/Quantization-Q8__0_%C2%B7_W8A8_%C2%B7_W4A8-10B981?style=flat-square" alt="Quantization: Q8_0, W8A8, W4A8" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0" />
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#backends--models">Backends &amp; Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation">Docs</a>
</p>

<br/>

<img src="assets/demo.gif" alt="Zephyr RTOS ARM64 HVF vs Debian Linux llama.cpp ARM64 HVF (4 vCPU)" width="100%" />

<sub>Real-time 1.0x capture · Identical 4 vCPU / 2 GiB QEMU ARM64 HVF · Apple M5 Pro · Full HD MP4: <a href="demo_zephyr_vs_llama_4core.mp4">demo_zephyr_vs_llama_4core.mp4</a></sub>

</div>

---

## Highlights

- **RTOS-Native Execution**: 1:1 CPU-pinned `K_PRIO_COOP` workers, tickless kernel, polling UART Shell (`zllm`), 2 MiB block MMU regions, and zero `malloc` (~2 ms cold boot, ~68 ms model load).
- **Heterogeneous CPU & NPU Backends**: Hand-tuned AArch64 `NEON SDOT` + `SME2 SMOPA` assembly kernels alongside a pure-C11 3-core **RK3588 RKNPU2** runtime with hardware PC task chaining, CNA weight compression (`DCOMP`), FP16 GQA attention, and DPU dequantization/SiLU offload.
- **Flexible Quantization & Multi-Slot Sessions**: Supports `Q8_0`, `W8A8`, `W4A8-hq`, `W4A8-cert`, and `W4A8` dense execution, prompt-lookup speculative decoding, streaming UTF-8 chat, and 3-slot concurrent batching (`M=3`).
- **Built-in Self-Tests & Pipeline Profiling**: On-target CPU and 3-core RKNPU2 operator tests (`zllm test`), `processmission/qemu` CI validation, and 24 MHz microsecond pipeline profiling (`tools/rknpu_profile/`).
- **Out-of-Tree `west` App**: Freestanding Zephyr manifest application (`west.yml`) with zero edits to upstream `zephyr/`.

## Backends & Models

### Execution Backends

| Backend | Targets | Status |
| :--- | :--- | :---: |
| ARM64 CPU (`NEON SDOT` + `SME2 SMOPA`) | QEMU `virt` (HVF/TCG), RK3588 Cortex-A76/A55 | Supported |
| RK3588 RKNPU2 (3-Core NPU + DPU) | Radxa ROCK 5B / ROCK 5B+, ATK-DLRK3588, `processmission/qemu` | Supported |

### Model Support

| Model / Format | Precision Modes | Status |
| :--- | :--- | :---: |
| `Qwen3-0.6B` (`.asmbin` v2) | `Q8_0`, `W8A8`, `W4A8-hq`, `W4A8-cert`, `W4A8` | Supported |
| Larger Qwen3 & additional edge LLM families (Llama / Gemma / SmolLM / Phi) | Multi-precision CPU + NPU | Planned |

## Benchmarks

### Radxa ROCK 5B+ (`RK3588`, 4x Cortex-A76 + 3-Core 1000 MHz RKNPU2, `Qwen3-0.6B`)

| Mode | `pp34` | `pp512` (`attn 1`) | Single `tg64` | 3-Slot `M=3` |
| :--- | ---: | ---: | ---: | ---: |
| CPU `Q8_0` baseline | 197.38 tok/s | — | 25.97 tok/s | — |
| NPU `w8a8` (`DCOMP`) | 468.12 tok/s | 636.43 tok/s | 26.71 tok/s | **72.21 tok/s** |
| NPU `w4a8-hq` | 556.84 tok/s | 719.88 tok/s | **34.05 tok/s** | **83.71 tok/s** |
| NPU `w4a8` | **699.33 tok/s** | **832.15 tok/s** | **44.97 tok/s** | **114.82 tok/s** |

On-target microsecond pipeline tracing measured **83.83%** 3-core NPU utilization (`16.17%` inter-task bubble). See [docs/rknpu2.md](docs/rknpu2.md) for `1xA55 + 3xNPU` DPU offload A/B results, speculative decoding, and accuracy verification.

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

# 3a. Build for QEMU ARM64 CPU (4-core interactive Shell)
west build -s zllm -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=n
./zllm/scripts/run_hvf.sh build-4t/zephyr/zephyr.elf 4 models/qwen3-0.6b-q8_0.asmbin

# 3b. Build for Radxa ROCK 5B+ with 3-Core RKNPU2
west build -s zllm -b rock_5b_plus/rk3588/smp -d build-rock5bplus -- \
  -DDTC_OVERLAY_FILE="$PWD/zllm/boards/rock5b-npu-1g.overlay" \
  -DCONFIG_LLM_RKNPU=y -DCONFIG_LLM_RKNPU_IRQ=y
```

Inside Zephyr Shell:

```text
uart:~$ zllm start
uart:~$ zllm npu dense w4a8-hq
uart:~$ zllm chat "Explain how a CPU cache works in 3 concise sentences."
uart:~$ zllm test
uart:~$ zllm clear
```

<details>
<summary>Shell Commands and Auto-Bench Build</summary>

- Core commands: `zllm start [threads]`, `zllm chat "<text>"`, `zllm prompt "<text>"`, `zllm clear`, `zllm think [0|1]`, `zllm threads [n]`, `zllm info`, `zllm bench [tokens]`, `zllm sweep`, `zllm test [all|cpu|npu]`.
- RKNPU2 commands: `zllm npu dense [w8a8|w4a8-hq|w4a8-cert|w4a8|q8]`, `zllm npu clock scmi 1000`, `zllm npu cores 3`, `zllm npu attn [0|1]`, `zllm npu dpu [auto|on|off]`, `zllm npu trace on|off|status|clear|summary|dump`.
- Auto-bench ELF (`pp34`/`tg64` sweep, per-stage cycle profiler, parity check):

```bash
west build -s zllm -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t-bench -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=y
```

</details>

## Documentation

- [RK3588 RKNPU2 Backend & Hardware Benchmarks](docs/rknpu2.md)
- [RK3588 Pipeline Profiling Tools (`tools/rknpu_profile/`)](docs/rknpu-profiling.md)
- [Single-Stream Decoding on ROCK 5B+](docs/rk3588-decode.md)
- [ATK-DLRK3588 Board Guide](docs/atk-dlrk3588.md)

## References

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — Original x86-64 assembly engine, `.asmbin` v2 format, `export_weights.py`, and `verify_ref.py`.
- [`zephyrproject-rtos/zephyr`](https://github.com/zephyrproject-rtos/zephyr) — Zephyr RTOS (`v4.5+`), ARM64 SMP kernel, MMU, and Shell subsystem.
- [`processmission/qemu`](https://github.com/processmission/qemu) — QEMU RK3588 / RKNPU2 emulation used for automated CI testing.
- [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) — Currently supported reference model and ChatML tokenizer.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — Reference CPU baseline (`b12843`) used for ARM64 HVF comparison.

## License

[Apache-2.0](LICENSE)
