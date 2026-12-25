# Single-stream Qwen3 decoding on ROCK 5B+

Use the [Q8_0 v2 export and DDR load procedure](rknpu2.md). The
experiments use four Cortex-A76 cores, the full 151,936-token vocabulary
and a 2048-token context. The model and KV cache stay on one RK3588.
These CPU experiments require neither vendor libraries nor the NPU.

## Build

From the west workspace, with Zephyr v4.5.0-rc2 and SDK 1.0.1:

```sh
west build -p always -b rock_5b_plus/rk3588/smp -s llm-on-zephyr -d build/decode -- \
  -DBOARD_ROOT="$PWD/llm-on-zephyr" -DCONFIG_LLM_DECODE_EXPERIMENTS=y \
  -DCONFIG_LLM_BLOCK_DOT=y -DCONFIG_ARM64_PMUV3=y \
  -DEXTRA_DTC_OVERLAY_FILE="$PWD/zllm/boards/overlays/rock_5b_plus/decode.overlay;$PWD/zllm/boards/overlays/rock_5b_plus/scmi.overlay" \
  -DCONFIG_CLOCK_CONTROL=y -DCONFIG_ARM_SCMI=y -DCONFIG_ARM_SCMI_POLLING_ONLY=y
```

The decode overlay reserves [0x20000000, 0x88000000) for the arena.
Verify this region is available before booting. The optional SCMI
overlay describes the lab board's BL31 shared memory at 0x10f000.
Omit the SCMI overlay and clock options to run at boot frequencies.
The firmware does not request any frequency change at startup.

## Board measurements

The test unit booted at 816 MHz on both CPU clusters. Its big-core
regulators were set to 800 mV. Only use `rk_clocks bench` after verifying
the board supports these [operating points](https://github.com/torvalds/linux/blob/master/arch/arm64/boot/dts/rockchip/rk3588-opp.dtsi)
at its current voltages with adequate cooling. This command requests
1008 MHz for the little cluster and 1416 MHz for both big clusters via
SCMI. Firmware adjusts the DSU alongside the little cluster. It does
not program voltage, DDR or persistent boot settings. PMU cycle rates
can differ from the firmware's reported rates.

```text
llm start 4 0x265a90c0
rk_clocks
rk_perf
rk_clocks bench
rk_clocks
rk_perf
llm decode q8
llm measure
llm bench 64
llm decode exact
llm bench 64
llm decode spec
llm bench 64
```

Use `rk_clocks 816` to request the initial CPU rates on the lab board.
Power cycling restores the board's original clock configuration.

## Decode modes

- `q8` uses the full Q8_0 projections. This is the default.
- `exact` scores every vocabulary entry with W4, evaluates the leading
  tile in Q8 and recomputes every tile whose upper bound can still win.
  Bounds include the L2 norm of the quantization error and a floating
  point allowance. This preserves greedy selection, not the complete
  logits needed for sampling.
- `spec` also proposes continuations from the prompt and generated
  history. Q8 causal verification accepts the matching prefix and uses
  the model prediction at the first mismatch. Unaccepted KV rows are
  overwritten. A draft contains at most 15 candidates. Single steps
  use the refined output head.
- `w4` applies approximate W4A8 products throughout single-token decode.
  It can change the answer. Batched prompt projections stay in Q8.

Selecting a mode clears the context. Packing and computing error bounds
happen during mode selection. With block dots enabled, batched and
single-token Q8 kernels use one FP32 accumulation per 32 weights.
Compare against `q8` in the same image because this changes rounding
relative to the original four-part accumulation.

## Reproduce a proofreading run

Run the following command first in `q8`, then in `spec`. Paste slowly on
UART to avoid dropping input. Compare both PROMPT_TOKENS and GEN_TOKENS.

```text
llm bench 128 "Fix the typo and output just the corrected paragraph: The kernel reads data from storage in pages. When a program requests a page that is already in memory, the kernel can satisfy the request without waiting for the storage device. A page that has been modified must eventually be written back to the file system. This can be done in the background while other programs continue to run. In some cases a program needs a stronger guarantee that the data has reached the device. For example, a database must ensure that a transaction is durably stored before it tells the client the operation was succesful."
```

The intended correction is “succesful” to “successful”. The timer starts
after prefill, includes draft search, verification and rejected work, and
stops before printing buffered output. `llm measure` always runs the fixed
34-token prefill and 64 serial steps. Use `llm bench` for speculative
generation. A high reuse rate on an editing task does not predict the
performance of open-ended generation.

## Paired hardware results

One request at a time, with no prefix cache across requests. The CPU
clock requests above yielded 1656–1678 MHz by PMU sampling. The four
workers read the model at 17.57 GB/s compared with 9.41 GB/s at boot.
All 995 generated IDs matched the same image's greedy Q8 run. This
checks output equivalence, not factual correctness.

| Case | Prompt tokens | Output tokens | Q8 tok/s | Spec tok/s |
| --- | ---: | ---: | ---: | ---: |
| Storage | 128 | 105 | 24.48 | 107.96 |
| Writeback | 139 | 109 | 24.26 | 103.15 |
| Page cache | 96 | 69 | 25.15 | 90.88 |
| Zephyr | 120 | 97 | 24.59 | 113.74 |
| Patch review | 112 | 91 | 24.74 | 113.06 |
| Scheduler | 116 | 90 | 24.67 | 111.07 |
| Driver | 100 | 77 | 24.93 | 115.68 |
| Build | 102 | 81 | 24.91 | 105.34 |
| CPU cache explanation | 25 | 52 | 26.35 | 28.72 |
| Chinese RTOS explanation | 24 | 96 | 25.96 | 28.02 |
| Python Fibonacci | 18 | 128 | 25.74 | 29.04 |

The first eight cases each correct a single typo. They took 6.691 s for
719 steps (107.46 tok/s). The three free-generation cases took 9.574 s
for 274 steps (28.62 tok/s). The combined rate was 61.05 tok/s. For
outputs capped at the requested length, the first token comes from
prefill and the final token is not fed back during timed decoding.
One run per case was measured. The first three edits were also used
during tuning. Real editing speed depends on the amount of unchanged text.

To repeat the comparison, capture a fresh serial log. Select
`llm decode spec` and run the command above followed by these ten commands. Repeat
the same sequence with `llm decode q8`. Check the resulting log with
`python3 scripts/profile/check_decode.py /path/to/capture.log` from the repository
root. Each prompt should occur exactly once per mode.

```text
llm bench 128 "Please proofread this passage and fix spelling errors. Return the paragraph without commentary.  When an application reads a file, the kernel checks whether the requested data is already in memory. If the data is present, the kernel can return it without waiting for a disk operation. Pages that have been modified in memory are written back to the underlying file system later. This reduces the number of writes to the storage device and allows several small updates to be combined into a single operation. If a program needs to ensure that the data has reached the device, it can call fsync before closing the file. This is especially importnat for database transactions."
llm bench 128 "Correct the spelling mistakes in this paragraph. Output only the corrected text: The Linux kernel uses a page cache to reduce the number of reads from storage. When an application reads a file, the kernel checks whether the requested data is already in memroy. If it is, the kernel can return that data without waiting for a disk operation. Pages that have been modified in memory are written back to the underlying file system later."
llm bench 128 "Fix spelling errors only and return the edited passage: Zephyr is a small real-time operating system for embedded devices. Applications are built together with the kernel and the drivers that the target board needs. A board description provides information about memory, interrupt controllers, timers, and peripheral devices. The same application can run on several different boards without changing its source code. This makes it easier to reproduce problems and test changes before sending a patch to the upstream project. A developer can start with a virtual machine and later switch to a physcial device."
llm bench 128 "Correct the spelling without changing the wording: Before submitting your patch, read the contribution guide and check that your changes follow the coding style of the project. Build the code and run the tests on a supported platform. Describe the problem in the commit message and explain why the change works. Include the commands that you used to reproduce the problem so that other developers can verify the result. If the reviewers ask for changes, send a revised version and include a short list of the differences from the previous verison."
llm bench 128 "Correct any typos and preserve the rest of the text: When a thread waits for a message, the scheduler can run another thread instead of wasting CPU time. The first thread becomes ready when a message arrives or the timeout expires. If the thread has a higher priority than the current thread, the scheduler may switch to it immediately. This allows the application to respond quickly to events while keeping the processor available for other tasks. The timeout also provides a way to recover when a device fails to respond to a reqeust."
llm bench 128 "Fix spelling errors only and return the edited passage: The first version of the driver supported only polling. Each application had to check the device status before reading a byte. The new implementation uses an interupt to notify the application when data is ready. That change lets the processor sleep while it waits for the next event. On boards with a battery, even a short period of sleep between messages can reduce power consumption and extend the time between charges."
llm bench 128 "Correct the spelling without changing the wording: The source code is availble under an open source license. To build the application, install the compiler and download the libraries listed in the manifest. Then select a board and run the build command from the root of the workspace. The build system will generate an image that you can load into memory with the boot loader. If you want to debug the application, connect the serial cable before you turn on the board."
llm bench 64
llm bench 96 "In Chinese, explain how an RTOS schedules a task."
llm bench 128 "Write a Python Fibonacci function."
```
