<div align="center">

<h1>llm-on-zephyr</h1>

<p><strong>LLM on Zephyr</strong><br/>
Qwen3-0.6B (Q8_0) on ARM64 SMP with hand-tuned <code>NEON SDOT</code> &amp; <code>SME2 SMOPA</code> kernels</p>

<p>
  <img src="https://img.shields.io/badge/Zephyr_RTOS-v4.5.0--rc2-7829D2?style=flat-square&logo=zephyr&logoColor=white" alt="Zephyr RTOS" />
  <img src="https://img.shields.io/badge/Arch-ARM64_NEON_%2B_SME2-0091BD?style=flat-square&logo=arm&logoColor=white" alt="ARM64 NEON + SME2" />
  <img src="https://img.shields.io/badge/Model-Qwen3--0.6B_Q8__0-10B981?style=flat-square" alt="Qwen3-0.6B Q8_0" />
  <img src="https://img.shields.io/badge/Decode-226_tok%2Fs_(1.55x_vs_llama.cpp)-22C55E?style=flat-square" alt="Decode Throughput" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0" />
</p>

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#references">References</a>
</p>

<br/>

<img src="assets/demo.gif" alt="Zephyr RTOS ARM64 HVF vs Debian Linux llama.cpp ARM64 HVF (4 vCPU)" width="100%" />

<sub>Real-time 1.0x capture · Identical 4 vCPU / 2 GiB QEMU ARM64 HVF · Apple M5 Pro · Full HD MP4: <a href="demo_zephyr_vs_llama_4core.mp4">demo_zephyr_vs_llama_4core.mp4</a></sub>

</div>

---

## Highlights

- **RTOS-Native Execution**: 1:1 CPU-pinned `K_PRIO_COOP` workers, whole-burst EL1 IRQ shielding (`arch_irq_lock`), tickless kernel, polling UART Shell, and 2 MiB block MMU regions (~2 ms cold boot, ~68 ms model load, zero `malloc`).
- **AArch64 Assembly Kernels**: Parallel 4-core Q8_0 weight repacking (4-row interleaved, transposed FP16 scales) for single-stream `NEON SDOT` decode, plus hybrid 2x `SME2 SMOPA` + 2x `NEON` batched prefill.
- **Operator Fusion**: Fused `qkv + QK-norm + RoPE + KV + GQA`, `gate_up + SiLU + quant`, worker-side residual add, parallel vocab `argmax`, and barrier-wait L2 prefetch (141 -> 113 dispatches/token).
- **Out-of-Tree `west` App**: Freestanding Zephyr manifest application (`west.yml`) with zero edits to upstream `zephyr/`.

## Benchmarks

Measured on **Apple M5 Pro** inside the same **4 vCPU / 2 GiB QEMU ARM64 HVF** configuration (`-machine virt,gic-version=3 -accel hvf -cpu host -smp 4 -m 2G`, `Qwen3-0.6B Q8_0`, greedy `--temp 0`, thinking off).

### Throughput (`pp34` / `tg64`, 5x Alternated `Z-L-L-Z-Z-L-L-Z-Z-L`)

| Engine (4 vCPU ARM64 HVF) | Cold Boot + Load | `pp34` Median / Peak | `tg64` Median / Peak |
|---|---:|---:|---:|
| Debian 13 Linux + `llama-bench` (`b12843`) | ~7 s + ~1.3 s | **798.54** / 798.87 t/s | 132.31 / 211.39 t/s |
| **Zephyr RTOS (`NEON SDOT + SME2`)** | **~2 ms + ~68 ms** | 667.86 / 679.07 t/s | **163.60** / **229.50 t/s** |

Decode leads by **+23.6% (1.24x)** on 5-run alternated median (+29% under quiet steady load), peaking at **229.50 tok/s** (143-145 GB/s whole-token effective bandwidth, saturating the 4-vCPU HVF sequential read ceiling).

### Live 4-Turn Interactive Chat (1.0x Real-Time Recording)

| Prompt (Identical on Both Sides) | Zephyr RTOS HVF | Linux `llama-cli` HVF | Speedup |
|---|---:|---:|---:|
| Model load | **0.34 s** | 1.28 s | **3.8x** |
| `Explain how a CPU cache works in 3 concise sentences.` | **191.5 t/s** | 129.4 t/s | **1.48x** |
| `My favorite number is 42. Reply with OK.` | **249.9 t/s** | 160.8 t/s | **1.55x** |
| `What is my favorite number?` | **244.7 t/s** | 152.6 t/s | **1.60x** |
| `Explain RTOS in 2 concise Chinese sentences.` | **218.6 t/s** | 141.5 t/s | **1.54x** |
| **4-Turn Average Decode** | **226.2 t/s** | **146.1 t/s** | **1.55x (+54.8%)** |

## Architecture

```mermaid
flowchart LR
    S[Zephyr Shell · Polling UART] --> M[main.c]
    M --> BPE[tokenizer.c · Byte BPE]
    M --> T[transformer.c · Qwen3-0.6B]
    T --> TP[tp_zephyr.c · 1:1 Pinned COOP SMP + EL1 IRQ Shield]
    TP --> N[kernels_arm64.S · Packed NEON SDOT]
    TP --> SM[sme_arm64.S · Hybrid SME2 SMOPA]
    N --> MEM[2 MiB Block MMU · Weights & KV Arena]
    SM --> MEM
```

## Quick Start

For physical RK3588 hardware, see the [ATK-DLRK3588 board guide](docs/atk-dlrk3588.md).
For the Radxa ROCK 5B+ and optional NPU linear projections in prefill and decode, see the
[Zephyr RKNPU2 backend](docs/rknpu2.md).
See [single-stream decoding on ROCK 5B+](docs/rk3588-decode.md) for
Q8 output refinement, prompt lookup and optional W4A8 decoding.

```bash
# 1. Initialize workspace with west
west init -m https://github.com/zevorn/llm-on-zephyr --mr main zephyr-llm-ws
cd zephyr-llm-ws && west update

# 2. Export Qwen3-0.6B .asmbin v2 to models/qwen3-0.6b-q8_0.asmbin
#    (via alesha-pro/llm.asm scripts/export_weights.py --scale-dtype fp16)

# 3. Build 4-core interactive Shell ELF
west build -s llm-on-zephyr -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=n

# 4. Run on macOS QEMU ARM64 HVF
./llm-on-zephyr/scripts/run_hvf.sh build-4t/zephyr/zephyr.elf 4 models/qwen3-0.6b-q8_0.asmbin
```

Inside Zephyr Shell:

```text
llm-zephyr:~$ llm start
llm-zephyr:~$ llm chat "Explain how a CPU cache works in 3 concise sentences."
llm-zephyr:~$ llm clear
```

<details>
<summary>Shell Commands and Auto-Bench Build</summary>

- Commands: `llm start [threads]`, `llm chat "<text>"`, `llm prompt "<text>"`, `llm clear`, `llm think [0|1]`, `llm threads [n]`, `llm info`, `llm bench [tokens]`, `llm sweep`.
- Auto-bench ELF (`pp34`/`tg64` sweep, per-stage cycle profiler, parity check):

```bash
west build -s llm-on-zephyr -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-4t-bench -- \
  -DCONFIG_MP_MAX_NUM_CPUS=4 -DCONFIG_LLM_AUTO_BENCH=y
```

</details>

## References

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — Original x86-64 assembly Qwen3-0.6B engine, `.asmbin` v2 format, `export_weights.py`, and `verify_ref.py`.
- [`zephyrproject-rtos/zephyr`](https://github.com/zephyrproject-rtos/zephyr) — Zephyr RTOS (`v4.5.0-rc2`), ARM64 SMP kernel, MMU, and Shell subsystem.
- [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) — Qwen3-0.6B model architecture, weights, and ChatML tokenizer.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — Reference baseline (`b12843`) used for identical 4-vCPU ARM64 HVF comparison.

## License

[Apache-2.0](LICENSE)
