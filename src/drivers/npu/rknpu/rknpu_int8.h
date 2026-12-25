/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_INT8_H
#define LLM_ON_ZEPHYR_RKNPU_INT8_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rknpu_dcomp.h"
#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"

/* One 32-element Q8_0 block per row, padded to a full 64-byte CNA atom. */
#define RKNPU_INT8_BLOCK_COLUMNS   2048U

/* Full-K per-channel W8A8 limits on RK3588 NPU. */
#define RKNPU_W8A8_MAX_K           10240U
/* Exclude N=8192 which corrupts subsequent FP16/INT4 jobs on RK3588. */
#define RKNPU_W8A8_N_TILE_MAX      8128U
#define RKNPU_W8A8_MIN_WORKSPACE   (2U * 1024U * 1024U)
#define RKNPU_W8A8_BAKED_M_BUCKETS 8U /* Buckets: 0..6 -> {1, 2, 4, 8, 16, 32, 64}, 7 -> {3} */

#ifdef __cplusplus
extern "C" {
#endif

struct rknpu_w8a8_baked_chain {
	struct rknpu_core_chain chains[RKNPU_MAX_CORES];
	uint32_t core_mask;
	uint32_t feat_phys;
	uint32_t out_phys;
	uint32_t m_chunk;
	bool     valid;
};

struct rknpu_w8a8_dpu_baked {
	struct rknpu_core_chain     chains[RKNPU_MAX_CORES];
	struct rknpu_dpu_row_patch *patches;
	uint32_t                    patch_count;
	uint32_t                    core_mask;
	uint32_t                    feat_phys;
	uint32_t                    scr_phys;
	uint32_t                    out_phys;
	uint32_t                    m_chunk;
	bool                        is_silu;
	bool                        valid;
};

struct rknpu_w8a8_matrix {
	int8_t  *weights;     /* 64B-aligned packed INT8 or DCOMP weight payload */
	float   *scales;      /* Per-output-channel symmetric scale [N] */
	uint32_t k;
	uint32_t n;
	size_t   total_bytes;
	size_t   weight_bytes; /* Actual 64B-aligned payload bytes (<= k * n when DCOMP) */
	struct rknpu_dcomp_tile *dcomp_tiles; /* NULL when uncompressed */
	uint32_t n_dcomp_tiles;
	uint32_t dcomp_n_tile;
	struct rknpu_w8a8_baked_chain baked[RKNPU_W8A8_BAKED_M_BUCKETS];
	struct rknpu_w8a8_baked_chain half_baked[2];
	uint32_t half_split_col;
	/* Pre-baked DPU hardware dequantization & SiLU metadata (owned by bake cmd_buf). */
	uint32_t *dpu_coeff;
	uint16_t *dpu_silu_nrdma;
	uint32_t *dpu_up_coeff;
	int32_t   dpu_w_shift;
	int32_t   dpu_up_w_shift;
	struct rknpu_w8a8_dpu_baked dpu_baked[2];      /* [0]=M=1, [1]=M=3 */
	struct rknpu_w8a8_dpu_baked dpu_silu_baked[2]; /* [0]=M=1, [1]=M=3 (Gate+Up) */
};

/*
 * Return the byte capacity required in dst for rknpu_w8a8_pack_from_q8_ex().
 * When enable_dcomp is true, includes per-tile DCOMP metadata and one-tile
 * staging space for zero-heap compression; out->total_bytes reports the actual
 * compacted footprint after packing.
 * Returns 0 for invalid shapes (requires 32 <= k <= 10240, k % 32 == 0, n >= 32, n % 32 == 0).
 */
size_t rknpu_w8a8_packed_bytes_ex(uint32_t k, uint32_t n, bool enable_dcomp);

/*
 * Return the total byte capacity required in dst for rknpu_w8a8_pack_from_q8()
 * (uncompressed layout), including 64-byte alignment padding between weights and scales.
 */
size_t rknpu_w8a8_packed_bytes(uint32_t k, uint32_t n);

/*
 * Convert a row-major Q8_0 v2 weight matrix [n, k] (row stride k + k/16 with
 * FP16 block-32 scales) into a resident per-channel RK3588 native INT8 matrix
 * inside dst, optionally compressing each N-tile with RK3588 CNA hardware DCOMP
 * (falling back to raw bytes per tile when compressed size >= raw size), and
 * clean the packed weight payload cache lines once.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w8a8_pack_from_q8_ex(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			       void *dst, size_t dst_cap, bool enable_dcomp,
			       struct rknpu_w8a8_matrix *out);

/* Wrapper calling rknpu_w8a8_pack_from_q8_ex(..., false, out). */
int rknpu_w8a8_pack_from_q8(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			    void *dst, size_t dst_cap,
			    struct rknpu_w8a8_matrix *out);

/*
 * Return the 64B-aligned byte capacity required in cmd_buf to pre-bake static
 * PC chains for power-of-2 M buckets selected by m_mask (bit b -> m_chunk = 1<<b,
 * b in 0..6 for M in {1, 2, 4, 8, 16, 32, 64}).
 */
size_t rknpu_w8a8_bake_bytes(const struct rknpu_w8a8_matrix *w,
			     uint32_t core_mask, uint32_t m_mask);

/*
 * Pre-build and cache-clean static PC regcmd chains into cmd_buf for the
 * currently attached workspace and requested m_mask buckets. Subsequent calls
 * with matching (core_mask, m_chunk, workspace) submit with RKNPU_SUBMIT_NO_CLEAN
 * and zero per-run regcmd rebuild overhead.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w8a8_bake_chains(struct rknpu_w8a8_matrix *w, uint32_t core_mask,
			   uint32_t m_mask, void *cmd_buf, size_t cmd_cap,
			   size_t *used_out);

/*
 * Attach a 64-byte aligned, < 4 GiB scratch workspace for 3-core W8A8 regcmds,
 * quantized native features, and INT32 outputs. Cleans and invalidates the
 * read-only INT32 output pool once on attach so per-run submissions omit
 * pre-submit output invalidation. May share the 16 MiB scratch buffer with
 * rknpu_w4a8_workspace_attach() when calls do not overlap concurrently.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w8a8_workspace_attach(void *base, size_t bytes);

/*
 * Execute out[m, n] = a[m, k] * W^T (or out += ... when add_residual is true)
 * in 1 full-K wave across active cores in core_mask (0 = all active cores) via
 * one multi-core chained rknpu_submit_chain() call.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w8a8_run_f32(const struct rknpu_w8a8_matrix *w, const float *a,
		       float *out, uint32_t m, uint32_t ldo,
		       uint32_t core_mask, uint32_t submit_flags,
		       bool add_residual);

/*
 * Execute fused W8A8 matmul + per-thread chunked 4 KiB cache invalidation +
 * NEON fast-skip argmax directly on NPU INT32 outputs without writing FP32
 * logits to DDR. Preserves exact smaller-index-wins tie-breaking for M=1 and
 * batched M >= 2.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w8a8_run_argmax(const struct rknpu_w8a8_matrix *w, const float *a,
			  uint32_t *argmax_out, uint32_t m,
			  uint32_t core_mask, uint32_t submit_flags);

/*
 * Single-token (M=1) fused RMSNorm + W8A8 quantization directly from L1 cache
 * into NPU DMA feature buffer, skipping DDR write-back and second maxabs scan.
 */
int rknpu_w8a8_run_rmsnorm_f32(const struct rknpu_w8a8_matrix *w,
			       const float *x_raw, const float *norm_w,
			       float rms_eps, float *out, uint32_t ldo,
			       uint32_t core_mask, uint32_t submit_flags,
			       bool add_residual);

/*
 * Single-token (M=1) fused RMSNorm + W8A8 direct argmax (with split-half async
 * overlap when w->n >= 65536 and w->n % 128 == 0).
 */
int rknpu_w8a8_run_rmsnorm_argmax(const struct rknpu_w8a8_matrix *w,
				  const float *x_raw, const float *norm_w,
				  float rms_eps, uint32_t *argmax_out,
				  uint32_t core_mask, uint32_t submit_flags);

/* Fused W8A8 Gate+Up (DPU Hardware SiLU LUT) -> NEON mul+quant -> Down FFN. */
int rknpu_w8a8_run_ffn_f32(const struct rknpu_w8a8_matrix *gate_up,
			   const struct rknpu_w8a8_matrix *down,
			   const float *x, float *out, uint32_t m, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags,
			   bool add_residual);

int rknpu_w8a8_run_rmsnorm_ffn_f32(const struct rknpu_w8a8_matrix *gate_up,
				   const struct rknpu_w8a8_matrix *down,
				   const float *x_raw, const float *norm_w,
				   float rms_eps, float *out, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags,
				   bool add_residual);

/*
 * Validate 1-core and multi-core full-K PC-chained W8A8 (including K=1024,
 * K=3072, CNA hardware DCOMP, pre-baked PC chains, and fused argmax) against
 * exact CPU INT32 references.
 *
 * Returns 0 on pass or a negative errno value on failure.
 */
int rknpu_w8a8_selftest(uint32_t core_mask, uint32_t submit_flags);

/*
 * Compute out[m, n] = a[m, k] * b[n, k]^T on RK3588 NPU core0 using signed
 * INT8 MACs with exact INT32 accumulation and direct INT32 DPU writeback.
 *
 * Input matrices a [m, k] and b [n, k] are row-major signed int8_t; output
 * matrix out [m, n] is row-major signed int32_t. Supports m=1..16, k=32
 * (zero-padded to 64) and k=1024, n=128 in a single core0 submission, and
 * handles up to 2048 columns when k=32. Larger shapes are tiled.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_int8_matmul(const int8_t *a, const int8_t *b, int32_t *out, int m, int k, int n);

/* K-pair weights are prepacked and cleaned once by the model loader. */
int rknpu_int8_group(const int8_t *a, const int8_t *packed, const uint16_t *scales,
		     const float *xs, float *out, uint32_t m, uint32_t k,
		     uint32_t n, uint32_t ldo, uint32_t b);

/*
 * Run hardware signed INT8 -> INT32 matmul self-tests on RK3588 NPU core0
 * across deterministic signed boundary patterns (INT8_MIN, INT8_MAX, +-1, 0,
 * impulse lanes, and pseudo-random values) for m=1..16, k=32 and k=1024,
 * including wide and partial tiles, verifying exact agreement with the CPU.
 *
 * Returns 0 on pass or a negative errno value on failure.
 */
int rknpu_int8_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_INT8_H */
