/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_ATTN_H
#define LLM_ON_ZEPHYR_RKNPU_ATTN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rknpu_device.h"

/* Native RK3588 CNA FP16 attention tiling constants. */
#define RKNPU_ATTN_KV_TILE        256U
#define RKNPU_ATTN_QK_N_TILE      4096U
#define RKNPU_ATTN_MAX_LAYERS     256U
#define RKNPU_ATTN_MAX_M_PHYS     128U
#define RKNPU_ATTN_CACHE_LINE     64U

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Arena-backed compact FP16 KV cache stored directly in RK3588 CNA native
 * weight layouts so NPU prefill reads K and V with zero runtime repacking:
 *   K[layer][kv_head]: [cap_seq / 16, head_dim / 32, 16, 32] FP16
 *   V[layer][kv_head]: [cap_seq / KV_TILE, head_dim / 16, KV_TILE / 32, 16, 32] FP16
 */
struct rknpu_attn_kv {
	uint16_t *k_data;
	uint16_t *v_data;
	uint32_t  k_phys;
	uint32_t  v_phys;
	uint32_t  n_layers;
	uint32_t  n_kv_heads;
	uint32_t  head_dim;
	uint32_t  max_seq;
	uint32_t  cap_seq;       /* ROUND_UP(max_seq, RKNPU_ATTN_KV_TILE) */
	uint32_t  len;           /* Committed sequence length across layers */
	uint32_t  layer_len[RKNPU_ATTN_MAX_LAYERS];
	uint32_t  layer_clean_len[RKNPU_ATTN_MAX_LAYERS];
	size_t    k_head_elems;  /* cap_seq * head_dim */
	size_t    v_head_elems;  /* cap_seq * head_dim */
	size_t    total_bytes;
	bool      ready;
};

/*
 * Arena-backed DMA & CPU scratch workspace for 3-core NPU FP16 GQA prefill
 * attention and 4-core NEON FP16-KV decode attention. Zero heap allocations.
 */
struct rknpu_attn_workspace {
	uint8_t  *base;
	size_t    total_bytes;

	uint64_t *regcmd;        /* 64B-aligned PC regcmd chain buffer */
	uint32_t  regcmd_phys;
	uint32_t  max_tasks;

	uint16_t *q_buf;         /* [n_kv_heads, head_dim / 8, max_m_phys, 8] FP16 */
	uint32_t  q_phys;
	size_t    q_bytes;

	uint16_t *score_buf;     /* [n_kv_heads, cap_seq / 8, max_m_phys, 8] FP16 (S & P in-place) */
	uint32_t  score_phys;
	size_t    score_bytes;

	uint16_t *v_tail_buf;    /* [n_kv_heads, head_dim / 16, (KV_TILE - 32) / 32, 16, 32] FP16 */
	uint32_t  v_tail_phys;
	size_t    v_tail_bytes;

	uint16_t *o_partial_buf; /* [n_kv_heads, max_blocks, head_dim / 8, max_m_phys, 8] FP16 */
	uint32_t  o_partial_phys;
	size_t    o_partial_bytes;

	/* Strictly disjoint CPU-only scratch for FP32 softmax & decode scores. */
	float    *cpu_scratch;
	size_t    cpu_scratch_bytes;

	uint32_t  n_heads;
	uint32_t  n_kv_heads;
	uint32_t  gqa_ratio;
	uint32_t  head_dim;
	uint32_t  max_seq;
	uint32_t  cap_seq;
	uint32_t  max_m;         /* Max logical query rows processed per NPU chunk */
	uint32_t  max_m_phys;    /* ROUND_UP(gqa_ratio * max_m, 4) <= RKNPU_ATTN_MAX_M_PHYS */
	float     scale;         /* Default: 1.0f / sqrtf((float)head_dim) */
	bool      ready;
};

struct rknpu_attn_stats {
	uint64_t prefill_calls;
	uint64_t prefill_tokens;
	uint64_t decode_calls;
	uint64_t qk_hw_ns;
	uint64_t pv_hw_ns;
	uint64_t kv_append_cyc;
	uint64_t pack_cyc;
	uint64_t softmax_cyc;
	uint64_t unpack_cyc;
};

/*
 * Return exact 64B-aligned byte capacity required for rknpu_attn_kv_init().
 * Returns 0 for invalid geometry (requires n_layers in 1..256, n_kv_heads >= 1,
 * head_dim >= 32 and head_dim % 32 == 0, max_seq >= 1).
 */
size_t rknpu_attn_kv_bytes(uint32_t n_layers, uint32_t n_kv_heads,
			   uint32_t head_dim, uint32_t max_seq);

/*
 * Initialize an arena-backed native FP16 KV cache inside a 64B-aligned, < 4 GiB
 * buffer of at least rknpu_attn_kv_bytes(...) bytes.
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_kv_init(struct rknpu_attn_kv *kv, void *buf, size_t buf_bytes,
		       uint32_t n_layers, uint32_t n_kv_heads,
		       uint32_t head_dim, uint32_t max_seq);

/* Reset logical KV length of all layers to 0 (O(1), no large memset). */
void rknpu_attn_kv_reset(struct rknpu_attn_kv *kv);

/*
 * Roll back KV cache length to new_len (e.g. speculative decode rejection),
 * clearing any trailing partial-stripe V/K padding lanes so future NPU P@V
 * tasks cannot read discarded tokens or NaNs.
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_kv_truncate(struct rknpu_attn_kv *kv, uint32_t new_len);

/*
 * Pack m FP32 K and V token vectors into native RK3588 CNA FP16 layouts for
 * layer at positions [pos .. pos + m) and clean touched DMA cache lines.
 * Contiguous layout: k_f32[m, n_kv_heads * head_dim], v_f32[m, n_kv_heads * head_dim].
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_kv_append_f32(struct rknpu_attn_kv *kv, uint32_t layer,
			     uint32_t pos, uint32_t m,
			     const float *k_f32, const float *v_f32);

/*
 * Strided zero-copy variant of rknpu_attn_kv_append_f32() where consecutive
 * tokens are separated by ldk / ldv floats (0 defaults to n_kv_heads * head_dim).
 * Allows packing directly from transformer.c prefill_qkv without intermediate copy.
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_kv_append_strided_f32(struct rknpu_attn_kv *kv, uint32_t layer,
				     uint32_t pos, uint32_t m,
				     const float *k_f32, uint32_t ldk,
				     const float *v_f32, uint32_t ldv);

/*
 * Return exact 64B-aligned byte capacity required for rknpu_attn_workspace_init().
 * Returns 0 for invalid geometry.
 */
size_t rknpu_attn_workspace_bytes(uint32_t n_heads, uint32_t n_kv_heads,
				  uint32_t head_dim, uint32_t max_seq,
				  uint32_t max_m);

/*
 * Initialize an arena-backed attention workspace inside a 64B-aligned, < 4 GiB
 * buffer of at least rknpu_attn_workspace_bytes(...) bytes.
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_workspace_init(struct rknpu_attn_workspace *ws, void *buf,
			      size_t buf_bytes, uint32_t n_heads,
			      uint32_t n_kv_heads, uint32_t head_dim,
			      uint32_t max_seq, uint32_t max_m);

/*
 * Execute 3-core RK3588 NPU FP16 causal GQA prefill attention for m query tokens
 * at positions [pos .. pos + m) attending over cached KV positions [0 .. pos + m):
 *   1. Pack Q * scale into native K8_M8 FP16 layout
 *   2. 3-core PC-chained NPU FP16 GEMM: S = (Q * scale) @ K^T
 *   3. 4xA76 NEON causal mask + accurate FP32 softmax -> in-place FP16 P
 *   4. 3-core PC-chained NPU FP16 GEMM: O = P @ V (tiled by KV_TILE)
 *   5. 4xA76 NEON FP16->FP32 unpack & multi-block reduction -> out_f32
 *
 * q_f32 has row stride ldq floats (0 -> n_heads * head_dim).
 * out_f32 has row stride ldo floats (0 -> n_heads * head_dim).
 * core_mask == 0 uses rknpu_active_core_mask().
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_prefill_f32(struct rknpu_attn_workspace *ws,
			   struct rknpu_attn_kv *kv,
			   uint32_t layer, uint32_t pos, uint32_t m,
			   const float *q_f32, uint32_t ldq,
			   float *out_f32, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags);

/*
 * Execute fast 4xA76 ARMv8.2 FP16 NEON causal GQA decode attention for one query
 * token at position pos attending over cached KV positions [0 .. pos].
 * Reads K and V directly from the compact native FP16 KV cache, sharing each
 * KV head across its GQA query heads to minimize DDR bandwidth.
 * Returns 0 on success or negative errno.
 */
int rknpu_attn_decode_f32(struct rknpu_attn_workspace *ws,
			  const struct rknpu_attn_kv *kv,
			  uint32_t layer, uint32_t pos,
			  const float *q_f32, float *out_f32);

/*
 * Batched causal CPU FP16-KV attention over m query tokens at [pos .. pos + m)
 * using a single parallel dispatch across KV heads so K/V stay hot in L1/L2.
 */
int rknpu_attn_decode_batch_f32(struct rknpu_attn_workspace *ws,
				const struct rknpu_attn_kv *kv,
				uint32_t layer, uint32_t pos, uint32_t m,
				const float *q_f32, uint32_t ldq,
				float *out_f32, uint32_t ldo);

/*
 * Per-thread fused single-token FP16 KV append + decode attention for KV head
 * slice [h_start, h_end). Caller invokes rknpu_attn_kv_commit_len() once after
 * all threads complete.
 */
int rknpu_attn_kv_append_decode_heads_f32(struct rknpu_attn_workspace *ws,
					  struct rknpu_attn_kv *kv,
					  uint32_t layer, uint32_t pos,
					  uint32_t h_start, uint32_t h_end,
					  const float *q_f32, const float *k_f32,
					  const float *v_f32, float *out_f32);

/* Commit layer KV length after parallel per-head single-token appends. */
void rknpu_attn_kv_commit_len(struct rknpu_attn_kv *kv, uint32_t layer,
			      uint32_t pos, uint32_t end_pos);

/* Partitioned KV range variants (kv_base must be a multiple of RKNPU_ATTN_KV_TILE). */
int rknpu_attn_prefill_range_f32(struct rknpu_attn_workspace *ws,
				 struct rknpu_attn_kv *kv,
				 uint32_t layer, uint32_t kv_base,
				 uint32_t rel_pos, uint32_t m,
				 const float *q_f32, uint32_t ldq,
				 float *out_f32, uint32_t ldo,
				 uint32_t core_mask, uint32_t submit_flags);
int rknpu_attn_decode_range_f32(struct rknpu_attn_workspace *ws,
				const struct rknpu_attn_kv *kv,
				uint32_t layer, uint32_t kv_base,
				uint32_t rel_pos,
				const float *q_f32, float *out_f32);
int rknpu_attn_decode_batch_range_f32(struct rknpu_attn_workspace *ws,
				      const struct rknpu_attn_kv *kv,
				      uint32_t layer, uint32_t kv_base,
				      uint32_t rel_pos, uint32_t m,
				      const float *q_f32, uint32_t ldq,
				      float *out_f32, uint32_t ldo);
int rknpu_attn_kv_append_decode_heads_range_f32(struct rknpu_attn_workspace *ws,
						struct rknpu_attn_kv *kv,
						uint32_t layer, uint32_t kv_base,
						uint32_t rel_pos,
						uint32_t h_start, uint32_t h_end,
						const float *q_f32, const float *k_f32,
						const float *v_f32, float *out_f32);

/* Inspect and reset lightweight attention profiling counters. */
void rknpu_attn_get_stats(struct rknpu_attn_stats *out);
void rknpu_attn_reset_stats(void);

/*
 * Self-contained hardware verification covering M in {1, 34, 64} x past in
 * {0, 64, 256} (n_heads=16, n_kv_heads=8, head_dim=128) on 1-core and 3-core
 * NPU, plus FP16-KV decode attention and KV truncate rollback parity.
 * Asserts max_abs_diff < 5e-3 and cosine_sim > 0.9999 against CPU FP32 GQA.
 * Returns 0 on pass or negative errno on failure.
 */
int rknpu_attn_selftest(uint32_t core_mask, uint32_t submit_flags);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_ATTN_H */
