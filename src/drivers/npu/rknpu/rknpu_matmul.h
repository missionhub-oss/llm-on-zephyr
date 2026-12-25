/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_MATMUL_H
#define LLM_ON_ZEPHYR_RKNPU_MATMUL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compute out[m, n] = a[m, k] * b[n, k]^T on RK3588 NPU core0 using FP16 MACs.
 * Input matrices a [m, k] and b [n, k] are row-major FP32 and converted to
 * IEEE-754 FP16 in aligned static DMA buffers; out [m, n] is row-major FP32.
 * Supports m=1..64, k=896, n=128 and general positive shapes via M/K/N tiling.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_matmul(const float *a, const float *b, float *out, int m, int k, int n);

/*
 * Convert row-major FP32 b [n, k] into the RK3588 CNA FP16 weight layout
 * [n / 16, k / 32, 16, 32] in packed, then write the packed cache lines back to
 * memory once. The layout is the concatenation of 128-column tiles, so column
 * tile t starts at packed + t * 128 * k. Requires k = 1024, n a positive multiple
 * of 128, packed 64-byte aligned with capacity for n * k FP16 values inside the
 * 32-bit NPU address space, and no overlap between b and packed. Do not write
 * packed afterwards without packing again.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_pack_weights(const float *b, uint16_t *packed, int k, int n);

/*
 * Compute out[m, n] = a[m, k] * b[n, k]^T on RK3588 NPU using weights prepared
 * by rknpu_pack_weights(). Splits 128-column tiles across active NPU cores in
 * rknpu_active_core_mask() and submits via hardware PC chaining
 * (rknpu_submit_chain()). Requires 1 <= m <= 16, k = 1024 and n a positive
 * multiple of 128; out must not overlap a or packed.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_matmul_packed(const float *a, const uint16_t *packed, float *out, int m, int k, int n);

/*
 * Explicit core_mask and submit_flags variant of rknpu_matmul_packed().
 * core_mask == 0 uses rknpu_active_core_mask().
 */
int rknpu_matmul_packed_masked(const float *a, const uint16_t *packed, float *out,
			       int m, int k, int n, uint32_t core_mask, uint32_t submit_flags);

/*
 * Run hardware FP16 matmul self-tests on RK3588 NPU across single-row, batched,
 * N-tiled, single-core chained, and 3-core chained pre-packed weight shapes,
 * verifying hardware outputs against CPU FP64.
 *
 * Returns 0 on pass or a negative errno value on failure.
 */
int rknpu_selftest(void);
int rknpu_selftest_flags(uint32_t submit_flags);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_MATMUL_H */
