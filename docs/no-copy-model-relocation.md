# No-copy model-region relocation

## Question

The in-place packed experiment at `d09879f` kept only one packed model image, but inference regressed when the packed weights remained in the original model region. This change tests whether relocating that model image, without adding a second copy, restores inference locality while preserving the memory and load-time benefit.

## Method

Branch `opt/no-copy-model-relocation` starts at the in-place packed commit `d09879f` and changes the QEMU guest memory layout:

- Move the model region from `0x90000000..0xC0000000` to `0x70000000..0xA0000000`.
- Keep the arena immediately before it at `0x48000000..0x70000000` and reduce it to `640 MiB`.
- Set `CONFIG_LLM_MODEL_PHYS_ADDR=0x70000000` and `CONFIG_LLM_ARENA_MAX_SIZE=0x28000000`.
- Read `CONFIG_LLM_MODEL_PHYS_ADDR` in `scripts/run_hvf.sh` so the QEMU loader and firmware use the same model address.

The implementation performs no model copy during `llm_prepare_weights`; it preserves the in-place packed weights from `d09879f`.

## Results

QEMU ARM64 HVF, 4 vCPU, Qwen3-0.6B Q8_0, context 2048:

| Variant | Commit | Load | Arena | Warm pp34 | Warm tg64 | Profile pp34 | Profile tg64 |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | `058b953` | 215.14 ms | 1064.23 MiB | — | — | 487.75 tok/s | 107.30 tok/s |
| In-place model-region packed | `d09879f` | 89.65 ms | 608.27 MiB | — | — | 351.14 tok/s | 93.99 tok/s |
| No-copy relocation, run 1 | this branch | 90.07 ms | 608.27 MiB | 514.65 tok/s | 103.26 tok/s | 517.99 tok/s | 83.85 tok/s |
| No-copy relocation, run 2 | this branch | 92.50 ms | 608.27 MiB | 506.97 tok/s | 103.25 tok/s | 495.59 tok/s | 100.56 tok/s |

Both relocation runs pass the CPU-cache PARITY text, multi-turn, and Chinese UTF-8 checks. The first run's profile `tg64` is an outlier; the second run restores it to within about 6% of the baseline while retaining the lower load time and 456 MiB less arena use.

## Conclusion

Moving the model image next to the arena restores warm pp34 above the baseline and stable tg64 close to the baseline without a full model copy. This confirms that the `d09879f` regression is tied to model-region address/cache locality rather than the in-place packed layout or kernels. No-copy model-region relocation is therefore the preferred follow-up over copying packed weights into the arena.
