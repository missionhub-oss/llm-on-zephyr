# ATK-DLRK3588 上的 Zephyr Qwen3 推理

验证平台为正点原子 ATK-DLRK3588（8 GiB LPDDR4X），厂商 U-Boot 为 `2017.09-g0a4dd03`。调试串口使用 UART2，配置 **1500000 波特率、8N1、无流控**。本文的推理数据来自 ARM64 NEON CPU。RK3588 的可选 NPU 配置见 [RKNPU2 使用指南](rknpu2.md)。

测试环境为 Zephyr `v4.5.0-rc2`（`c136c73d7be3`）和 Zephyr SDK 1.0.1，应用基线为 `058b9539`。[MFCP #406](https://github.com/missionhub-oss/mfcp/issues/406)

## 1. 构建与打包

在包含 `zephyr/` 和 `llm-on-zephyr/` 的 west 工作区执行。板级配置启用八核 SMP 和 PSCI，RK3588 镜像使用 NEON SDOT。

```bash
west build -p always -b atk_dlrk3588/rk3588/smp -s llm-on-zephyr -d build/atk-llm -- \
  -DBOARD_ROOT="$PWD/llm-on-zephyr"

mkimage -A arm64 -O linux -T kernel -C none -a 0x20000000 -e 0x20000000 \
  -n 'ATK-DLRK3588 llm-on-zephyr' -d build/atk-llm/zephyr/zephyr.bin mfcp-406-llm.img
mkimage -l mfcp-406-llm.img
```

## 2. 模型与 DDR

下载 Qwen3-0.6B 的 `config.json`、`tokenizer.json` 和 `model.safetensors`。用安装了 NumPy 的 Python 在 `llm.asm` 根目录导出 Q8_0 权重。[Qwen3-0.6B c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [llm.asm 7765462](https://github.com/alesha-pro/llm.asm/tree/7765462656cd3f7424db4be08649edf58c3d1a5d)

```bash
python3 scripts/export_weights.py --model-dir /path/to/qwen3-0.6b-bf16 \
  --out mfcp-406-qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
sha256sum mfcp-406-qwen3-0.6b-q8_0.asmbin
```

实测 `.asmbin` v2 权重为 643,469,504 字节（`0x265a90c0`），SHA-256 为 `14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796`，CRC32 为 `2e1495b4`。

| 用途 | DDR 范围或起点 |
| --- | --- |
| legacy 镜像暂存 | `0x00400000` 起，长度为镜像文件长度 |
| U-Boot 启动 DTB 暂存 | `[0x0b000000, 0x0b04a000)`，含 DTB 展开空间 |
| Zephyr RAM | `[0x20000000, 0x21000000)`，16 MiB |
| `LLM_ARENA` | `[0x40000000, 0x88000000)`，1152 MiB |
| `LLM_MODEL` | `[0x90000000, 0xc0000000)`，768 MiB |

这些区间避开了实测 DDR 空洞、U-Boot 运行区和厂商 DTB 保留区。模型区和 arena 由设备树配置为 2 MiB 对齐的 normal write-back 内存，`CONFIG_MAX_XLAT_TABLES=32`。模型在推理中只读，arena 存放 KV cache、临时缓冲和重排权重。[内存 overlay](../boards/atk_dlrk3588_rk3588_smp.overlay)

## 3. 文件传输与 U-Boot 启动

启动板载 Linux，在主机上进入镜像和权重所在目录，用 ADB 把两份文件与板载 DTB 一起准备到 `/userdata`。实测该分区在 U-Boot 中对应 `mmc 0:8`。

```bash
adb shell 'cp /sys/firmware/fdt /userdata/mfcp-406-board.dtb'
adb push mfcp-406-llm.img /userdata/mfcp-406-llm.img
adb push mfcp-406-qwen3-0.6b-q8_0.asmbin /userdata/mfcp-406-qwen3-0.6b-q8_0.asmbin
adb shell 'sha256sum /userdata/mfcp-406-qwen3-0.6b-q8_0.asmbin; sync'
```

核对权重 SHA-256。重启时按 Ctrl+C 进入 U-Boot，确认 `printenv kernel_addr_r` 显示 `0x00400000`，再加载文件。

```text
ext4load mmc 0:8 ${kernel_addr_r} /mfcp-406-llm.img
crc32 ${kernel_addr_r} ${filesize}
ext4load mmc 0:8 0x0b000000 /mfcp-406-board.dtb
ext4load mmc 0:8 0x90000000 /mfcp-406-qwen3-0.6b-q8_0.asmbin
echo ${fileaddr} ${filesize}
crc32 0x90000000 265a90c0
```

核对每次读入长度。实测镜像长 168,480 字节、CRC32 为 `b51e8e0b`，重新打包时以本地新文件为准。权重地址、长度和 CRC32 应分别为 `0x90000000`、`0x265a90c0` 和 `2e1495b4`。校验通过后执行临时启动，`bootm` 负责 ARM64 交接时的 CPU 缓存清理。

```text
setenv verify yes
bootm ${kernel_addr_r} - 0x0b000000
```

实测厂商 U-Boot 曾打印 `FDT_ERR_BADOFFSET`，随后 Zephyr 正常启动。

## 4. 真机结果

启动探针确认八核上线并支持 DotProd 和 LSE。八核的数据缓存最小行长均为 64 B，线程池使用 128 B 对齐。推理入口固定在 CPU 4。四线程使用 CPU 4–7 的 A76，八线程再加入 CPU 0–3 的 A55。

```text
llm start 4 0x265a90c0
llm info
llm bench 64
llm clear
llm chat "Explain what an RTOS is in one sentence."
```

`llm bench 64` 用固定提示词 `Explain how a CPU cache works in 3 concise sentences.` 做贪心解码。真机按 1、4、8、4 线程依次运行时，25 个输入 token 和 49 个生成 token 均与 `058b9539` 的四核 QEMU 基线一致。串口对话和 `kernel reboot cold` 回到板载 Linux 均已验证。

## 5. 性能与回归

分别执行 `llm threads 4` 和 `llm threads 8` 切换模式，再用 `llm measure` 测量 34 个输入 token 和 64 步解码。每组预热一次，交替测五次并取中位数。两组共用同一份八核重排后的权重。

| 推理核心 | pp34 中位数 | tg64 中位数 |
| --- | ---: | ---: |
| 4 × Cortex-A76 | 100.09 tok/s | 26.64 tok/s |
| 4 × Cortex-A76 + 4 × Cortex-A55 | 122.40 tok/s | 24.11 tok/s |

| 两种模式共用的启动测量 | 时间 |
| --- | ---: |
| U-Boot 从 eMMC 读取权重，CRC32 另计 | 47.864–53.162 s |
| 串口收到 `Starting kernel` 到八核验证成功，含传输延迟 | 14.6–14.8 ms |
| `llm start` 初始化模型，含八核权重重排 | 162.9–163.0 ms |

RK3588 与原 QEMU 目标均通过干净构建。QEMU token 回归使用 Linux TCG，macOS HVF 与 SME2 实跑待验证。构建和串口日志保存在实验工作区的 `build/mfcp-406-evidence/minimal/`。
