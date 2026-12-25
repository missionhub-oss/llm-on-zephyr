/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_W4A8_H
#define LLM_ON_ZEPHYR_RKNPU_W4A8_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"

/* Hardware INT4xINT4->INT16 tile bounds on RK3588 NPU. */
#define RKNPU_W4A8_K_TILE_MAX        2048U
#define RKNPU_W4A8_K_TILE_UNIVERSAL  480U
/* Exclude N=8192 which corrupts subsequent INT8 jobs on RK3588. */
#define RKNPU_W4A8_N_TILE_MAX        8128U
#define RKNPU_W4A8_MIN_WORKSPACE     (2U * 1024U * 1024U)

/* Pre-baked m_chunk buckets: 0..6 -> {1, 2, 4, 8, 16, 32, 64}, 7 -> {3}. */
#define RKNPU_W4A8_BAKED_BUCKETS     8U
#define RKNPU_W4A8_BAKED_MASK_ALL    0xffU
#define RKNPU_W4A8_BAKED_MASK_HEAD   0x9fU

#ifdef __cplusplus
extern "C" {
#endif

struct rknpu_w4a8_baked_chain {
	struct rknpu_core_chain chains[RKNPU_MAX_CORES];
	uint32_t core_mask;
	uint32_t feat_phys;
	uint32_t partial_phys;
	uint32_t m_chunk;
	bool     valid;
};

#define RKNPU_W4A8_DPU_MAX_TILES     16U

struct rknpu_w4a8_dpu_tile {
	uint32_t col0;
	uint32_t cols;
};

struct rknpu_w4a8_dpu_baked {
	struct rknpu_core_chain     chains[RKNPU_MAX_CORES];
	struct rknpu_dpu_row_patch *patches;
	uint32_t                    patch_count;
	uint32_t                    core_mask;
	uint32_t                    feat_phys;
	uint32_t                    partial_phys;
	uint32_t                    m_chunk;
	bool                        is_silu;
	bool                        valid;
};

struct rknpu_w4a8_matrix {
	uint8_t  *weights;        /* 64B-aligned packed INT4 waves: [n_waves][N/64][pk/32][64][16B] */
	float    *scales;         /* Per-output-channel symmetric scale [N] */
	int32_t  *corrections;    /* Precomputed sum_k (8 * B[k, n]) [N] */
	uint16_t *cert_err_f16;   /* Optional FP16 upward-rounded weight residual bound [N] */
	uint16_t *cert_wnorm_f16; /* Optional FP16 upward-rounded ||w_q8||_2 bound [N] */
	uint32_t  k;
	uint32_t  n;
	uint32_t  k_tile;
	uint32_t  n_waves;
	size_t    total_bytes;
	struct rknpu_w4a8_baked_chain baked[RKNPU_W4A8_BAKED_BUCKETS];
	struct rknpu_w4a8_baked_chain half_baked[2];
	/* Pre-baked W4A8 Conv-Reduce + DPU_RDMA dequant/SiLU metadata (owned by bake cmd_buf). */
	float    *dpu_corr_f32;
	uint32_t *dpu_coeff;
	uint16_t *dpu_silu_nrdma;
	uint32_t *dpu_up_coeff;
	int32_t   dpu_w_shift;
	int32_t   dpu_up_w_shift;
	uint32_t  dpu_n_tiles;
	struct rknpu_w4a8_dpu_tile  dpu_tiles[RKNPU_W4A8_DPU_MAX_TILES];
	struct rknpu_w4a8_dpu_baked dpu_baked[2];      /* [0]=M=1, [1]=M=3 */
	struct rknpu_w4a8_dpu_baked dpu_silu_baked[2]; /* [0]=M=1, [1]=M=3 (Gate+Up) */
};

struct rknpu_w4a8_cert_stats {
	uint64_t calls;
	uint64_t rows_total;
	uint64_t survivors;
	uint64_t corrected;
	uint64_t full_fallbacks;
};

/*
 * Return the total byte capacity required in dst for rknpu_w4a8_pack_from_q8(),
 * including 64-byte alignment padding between weights, scales, and corrections.
 * Returns 0 for invalid shapes (requires k >= 32, k % 32 == 0, n >= 64, n % 64 == 0).
 */
size_t rknpu_w4a8_packed_bytes(uint32_t k, uint32_t n);

/*
 * Return the total byte capacity required in dst for rknpu_w4a8_pack_cert_head(),
 * adding two 64B-aligned FP16 per-token Cauchy-Schwarz bound arrays [N].
 */
size_t rknpu_w4a8_cert_packed_bytes(uint32_t k, uint32_t n);

/*
 * Convert a row-major Q8_0 v2 weight matrix [n, k] (row stride k + k/16 with
 * FP16 block-32 scales) into a resident RK3588 native INT4 W4A8 matrix inside
 * dst. Performs per-channel MSE-optimal symmetric INT4 quantization with strict
 * zero-overflow wave-minimal k_tile certification, precomputes corrections[n],
 * and cleans the packed weight cache lines once.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_pack_from_q8(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			    void *dst, size_t dst_cap,
			    struct rknpu_w4a8_matrix *out);

/*
 * Pack a Q8_0 v2 vocabulary head [n, k] into a resident W4A8 matrix plus
 * upward-rounded FP16 certified error bounds (cert_err_f16, cert_wnorm_f16)
 * using a widened MSE clipping grid for rknpu_w4a8_run_certified_argmax().
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_pack_cert_head(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			      void *dst, size_t dst_cap,
			      struct rknpu_w4a8_matrix *out);

/*
 * Attach a 64-byte aligned, < 4 GiB scratch workspace used for 3-core regcmds,
 * split-activation INT4 features, read-only INT16 partials (cleaned and
 * invalidated once at attach), and strictly disjoint CPU scratch (FFN middle
 * and certified lm_head FP16 scores). Recommended size is 16 MiB.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_workspace_attach(void *base, size_t bytes);

/*
 * Return the 64B-aligned byte capacity needed in cmd_buf to pre-bake static PC
 * regcmd chains for matrix w on core_mask (0 = all active hardware cores) for
 * all power-of-two m_chunk buckets selected by m_mask (bit b -> M = 1U << b).
 */
size_t rknpu_w4a8_bake_bytes(const struct rknpu_w4a8_matrix *w,
			     uint32_t core_mask, uint32_t m_mask);

/*
 * Pre-bake static PC regcmd chains for matrix w into 64B-aligned cmd_buf
 * bound to the currently attached workspace's feat_phys and partial_phys,
 * and clean the baked regcmd lines once. Sets *used_out (if non-NULL) to the
 * 64B-aligned bytes written.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_bake_chains(struct rknpu_w4a8_matrix *w,
			   uint32_t core_mask, uint32_t m_mask,
			   void *cmd_buf, size_t cmd_cap, size_t *used_out);

/*
 * Execute out[m, n] = a[m, k] * W^T (or out += ... when add_residual is true)
 * using W4A8 split-activation decomposition on RK3588 native INT4 hardware.
 * Uses pre-baked PC regcmd chains when matched, splits N/64 blocks across active
 * cores in core_mask (0 = all active cores), and performs per-thread chunked
 * cache invalidation during NEON reconstruction.
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_run_f32(const struct rknpu_w4a8_matrix *w, const float *a,
		       float *out, uint32_t m, uint32_t ldo,
		       uint32_t core_mask, uint32_t submit_flags,
		       bool add_residual);

/*
 * Execute fused Gate+Up W4A8 -> 4-thread chunked invd + NEON reconstruct +
 * degree-7 FP32 SwiGLU + maxabs collection -> Down W4A8 (with optional residual
 * add into out).
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_run_ffn_f32(const struct rknpu_w4a8_matrix *gate_up,
			   const struct rknpu_w4a8_matrix *down,
			   const float *x, float *out, uint32_t m, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags,
			   bool add_residual);

/*
 * Execute W4A8 projection and compute per-row greedy argmax directly from NPU
 * INT16 partials via 4-thread chunked cache invalidation + NEON fast-skip
 * reduction (zero FP32 logits buffer write). Supports M=1 and batched M=2..64.
 * out_vals is optional (may be NULL).
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_run_argmax(const struct rknpu_w4a8_matrix *w, const float *a,
			  uint32_t m, uint32_t core_mask, uint32_t submit_flags,
			  uint32_t *out_tokens, float *out_vals);

/*
 * Certified two-stage LM-head greedy argmax: runs 3-core NPU W4A8 shortlist,
 * prunes using upward-rounded Cauchy-Schwarz bounds against the exact Q8_0
 * seed logit, and verifies surviving candidates with exact Q8_0 CPU NEON SDOT
 * against raw q8_emb_base. Guarantees 100% bit-exact Q8_0 greedy argmax.
 * draft_seeds[0..m-1] is optional (NULL or UINT32_MAX per row if unseeded).
 * out_vals is optional (may be NULL).
 *
 * Returns 0 on success or a negative errno value on failure.
 */
int rknpu_w4a8_run_certified_argmax(const struct rknpu_w4a8_matrix *w,
				    const uint8_t *q8_emb_base,
				    const float *a, uint32_t m,
				    const uint32_t *draft_seeds,
				    uint32_t core_mask, uint32_t submit_flags,
				    uint32_t *out_tokens, float *out_vals);

/*
 * Single-token (M=1) fused RMSNorm + dynamic W4A8 quantization & split-pack
 * directly from L1 cache into NPU DMA feature buffer, skipping DDR write-back
 * and the second maxabs scan.
 */
int rknpu_w4a8_run_rmsnorm_f32(const struct rknpu_w4a8_matrix *w,
			       const float *x_raw, const float *norm_w,
			       float rms_eps, float *out, uint32_t ldo,
			       uint32_t core_mask, uint32_t submit_flags,
			       bool add_residual);

/*
 * Single-token (M=1) fused RMSNorm + Gate+Up W4A8 + SwiGLU + Down W4A8
 * (+ optional residual add into out).
 */
int rknpu_w4a8_run_rmsnorm_ffn_f32(const struct rknpu_w4a8_matrix *gate_up,
				   const struct rknpu_w4a8_matrix *down,
				   const float *x_raw, const float *norm_w,
				   float rms_eps, float *out, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags,
				   bool add_residual);

/*
 * Single-token (M=1) fused RMSNorm + W4A8 direct argmax (with split-half async
 * overlap when w->n >= 65536 and w->n % 128 == 0).
 */
int rknpu_w4a8_run_rmsnorm_argmax(const struct rknpu_w4a8_matrix *w,
				  const float *x_raw, const float *norm_w,
				  float rms_eps, uint32_t core_mask,
				  uint32_t submit_flags, uint32_t *out_token,
				  float *out_val);

/*
 * Single-token (M=1) fused RMSNorm + certified W4A8->Q8 exact argmax (with
 * split-half async overlap when w->n >= 65536 and w->n % 128 == 0).
 */
int rknpu_w4a8_run_rmsnorm_certified_argmax(const struct rknpu_w4a8_matrix *w,
					    const uint8_t *q8_emb_base,
					    const float *x_raw, const float *norm_w,
					    float rms_eps, uint32_t draft_seed,
					    uint32_t core_mask, uint32_t submit_flags,
					    uint32_t *out_token, float *out_val);

void rknpu_w4a8_cert_get_stats(struct rknpu_w4a8_cert_stats *out);
void rknpu_w4a8_cert_reset_stats(void);

/*
 * Run hardware W4A8 self-tests verifying exact integer dot-product identity,
 * bit-identical 1-core vs 3-core parity on Qwen3-0.6B shapes (4096x1024,
 * 1024x2048, 6144x1024, 1024x3072, and FFN 1024->3072->1024 at M=1 and M=34),
 * pre-baked PC chains, fused direct argmax, and certified Q8_0 exact argmax.
 *
 * Returns 0 on pass or a negative errno value on failure.
 */
int rknpu_w4a8_selftest(uint32_t core_mask, uint32_t submit_flags);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_W4A8_H */
