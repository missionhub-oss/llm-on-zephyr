<div align="center">

<h1>zLLM</h1>

<p><strong>LLM engine and on-device runtime for Zephyr RTOS.</strong></p>

<p>
  <img src="https://img.shields.io/badge/Zephyr_RTOS-v4.5%2B-7829D2?style=flat-square&logo=zephyr&logoColor=white" alt="Zephyr RTOS" />
  <img src="https://img.shields.io/badge/Targets-ARM64_%C2%B7_x86--64_%C2%B7_RK3588_RKNPU2-0091BD?style=flat-square" alt="Targets" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0" />
</p>

</div>

![zLLM on Zephyr vs Debian Linux llama.cpp](assets/demo.gif)

<p align="center">
  <sub>4 vCPU / 2 GiB QEMU ARM64 HVF · <a href="assets/demo_zephyr_vs_llama_4core.mp4">Full HD MP4</a></sub>
</p>

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.png" />
  <img alt="zLLM Performance Benchmarks" src="assets/benchmarks-light.png" width="100%" />
</picture>

## Demos

### Live Sandbox Games (`app run arkanoid|cube3d ansi`)

![Live Sandbox Games](assets/demo-games.gif)

### Self-Healing Sandbox (`app heal fault_div0`)

![Self-Healing Sandbox](assets/demo-heal.gif)

### Kernel Fault Surgeon (`guard surgeon`)

![Kernel Fault Surgeon](assets/demo-surgeon.gif)

### Zero-Float JEV1 INT8 Security Guard (`guard jev`)

![JEV1 Security Guard](assets/demo-jev.gif)

### On-Device Mini-GPT Trainer (`train 80 tui`)

![On-Device Mini-GPT Trainer](assets/demo-train.gif)

## Quick Start

```bash
west init -m https://github.com/missionhub-oss/zllm --mr main zllm-ws
cd zllm-ws && west update

# QEMU ARM64 (HVF / TCG)
west build -s zllm -b qemu_cortex_a53/qemu_cortex_a53/smp -d build-arm64 -- -DCONFIG_MP_MAX_NUM_CPUS=4
./zllm/scripts/qemu/run_hvf.sh build-arm64/zephyr/zephyr.elf 4 models/qwen3-0.6b-q8_0.asmbin

# QEMU x86-64
west build -s zllm -b qemu_x86_64 -d build-x86_64

# Radxa ROCK 5B+ (RK3588 3-Core RKNPU2)
west build -s zllm -b rock_5b_plus/rk3588/smp -d build-rock5bplus -- \
  -DEXTRA_DTC_OVERLAY_FILE="$PWD/zllm/boards/overlays/rock_5b_plus/npu-1g.overlay" \
  -DCONFIG_LLM_RKNPU=y -DCONFIG_LLM_RKNPU_IRQ=y
```

```text
zllm:~$ model load
zllm:~$ device npu dense w4a8-hq
zllm:~$ chat
you> Explain how a CPU cache works in 3 concise sentences.
you> /effort high
you> /stats
you> /exit
```

## Testing

```bash
west twister -T zllm/tests/zephyr/zllm -p qemu_cortex_a53/qemu_cortex_a53/smp -p qemu_x86_64 --inline-logs
python3 -m unittest discover -s zllm/tests -v
```

## Docs

- [RK3588 RKNPU2 & Benchmarks](docs/rknpu2.md)
- [RKNPU Pipeline Profiling](docs/rknpu-profiling.md)
- [ROCK 5B+ Decode Experiments](docs/rk3588-decode.md)
- [ATK-DLRK3588 Guide](docs/atk-dlrk3588.md)

## Acknowledgments

Thanks to [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) for pioneering bare-metal LLM inference, on-device training, kernel fault verification, and the `.asmbin` / `TLG1` / `.gptckpt` / `JEV1` / Tiny-C format designs that inspired zLLM's independent Zephyr RTOS implementation. Thanks also to [`zephyrproject-rtos/zephyr`](https://github.com/zephyrproject-rtos/zephyr) and [`processmission/qemu`](https://github.com/processmission/qemu).

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE)
