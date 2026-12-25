/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_RUNTIME_H
#define LLM_ON_ZEPHYR_RKNPU_RUNTIME_H

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_dense.h"
#endif

/* Transformer layer whose Q projection is offloaded to the NPU during batched prefill */
#define RKNPU_OFFLOAD_LAYER 0U

/*
 * Scratch bound for the opt-in all-layer mode and native W4A8/W8A8 kernel workspaces.
 */
#define RKNPU_STREAM_SCRATCH_BYTES (16ULL << 20)

/* Largest layer count tracked by the runtime */
#define RKNPU_MAX_LAYERS 256U

#ifdef CONFIG_LLM_RKNPU
bool rknpu_runtime_dense(void);
bool rknpu_runtime_dense_wants_f32(void);
bool rknpu_runtime_dense_has_ffn(void);
bool rknpu_runtime_dense_has_ffn_layer(uint32_t layer);
bool rknpu_runtime_dense_has_ffn_layer_m(uint32_t layer, uint32_t m);
bool rknpu_runtime_has_lmhead_argmax(void);
enum rknpu_dense_mode rknpu_runtime_dense_mode(void);
int rknpu_runtime_dense_enable(bool enable);
int rknpu_runtime_dense_enable_mode(enum rknpu_dense_mode mode);
void rknpu_runtime_dense_suspend(bool suspend);
int rknpu_runtime_dense_error(void);

uint32_t rknpu_runtime_get_core_mask(void);
int rknpu_runtime_set_core_mask(uint32_t mask);
bool rknpu_runtime_get_poll(void);
void rknpu_runtime_set_poll(bool poll);
uint32_t rknpu_runtime_submit_flags(void);

void rknpu_runtime_linear(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
			  uint32_t m, uint32_t k, uint32_t n, uint32_t ldo);
void rknpu_runtime_linear_f32(const uint8_t *w, const float *a, uint32_t lda, float *out,
			      uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
			      bool add_residual);
void rknpu_runtime_ffn(const uint8_t *w_gate_up, const uint8_t *w_down,
		       const float *x, uint32_t ldx, float *out, uint32_t ldo,
		       uint32_t m, uint32_t dim, uint32_t hidden_dim, bool add_residual);
int rknpu_runtime_lmhead_argmax(const float *x, uint32_t m, uint32_t lda,
				uint32_t *argmax_out);
int rknpu_runtime_lmhead_argmax_seeded(const float *x, uint32_t m, uint32_t lda,
				       const uint32_t *draft_seeds, uint32_t *argmax_out);

/* Single-token (M=1) fused RMSNorm + dense NPU projection / FFN / lm_head argmax. */
void rknpu_runtime_rmsnorm_linear_f32(const uint8_t *w, const float *x_raw,
				      const float *norm_w, float rms_eps, float *out,
				      uint32_t k, uint32_t n, uint32_t ldo, bool add_residual);
void rknpu_runtime_rmsnorm_ffn(const uint8_t *w_gate_up, const uint8_t *w_down,
			       const float *x_raw, const float *norm_w, float rms_eps,
			       float *out, uint32_t ldo, uint32_t dim, uint32_t hidden_dim,
			       bool add_residual);
int rknpu_runtime_rmsnorm_lmhead_argmax(const float *x_raw, const float *norm_w,
					float rms_eps, uint32_t *argmax_out);

/* Pure-C 3-Core NPU FP16 Attention + Compact FP16 KV Cache controls. */
bool rknpu_runtime_attn_enabled(void);
bool rknpu_runtime_get_attn(void);
void rknpu_runtime_set_attn(bool enable);
void rknpu_runtime_attn_reset(void);
void rknpu_runtime_attn_truncate(uint32_t new_len);
void rknpu_runtime_attn_kv_append(uint32_t layer, uint32_t pos, uint32_t m,
				  const float *k_f32, uint32_t ldk,
				  const float *v_f32, uint32_t ldv);
void rknpu_runtime_attn_prefill(uint32_t layer, uint32_t pos, uint32_t m,
				const float *q_f32, uint32_t ldq,
				float *out_f32, uint32_t ldo);
void rknpu_runtime_attn_decode(uint32_t layer, uint32_t pos,
			       const float *q_f32, float *out_f32);
void rknpu_runtime_attn_decode_batch(uint32_t layer, uint32_t pos, uint32_t m,
				     const float *q_f32, uint32_t ldq,
				     float *out_f32, uint32_t ldo);
int rknpu_runtime_attn_kv_append_decode_heads(uint32_t layer, uint32_t pos,
					      uint32_t h_start, uint32_t h_end,
					      const float *q_f32, const float *k_f32,
					      const float *v_f32, float *out_f32);
void rknpu_runtime_attn_kv_commit(uint32_t layer, uint32_t pos, uint32_t end_pos);
void rknpu_runtime_attn_prefill_range(uint32_t layer, uint32_t kv_base,
				      uint32_t rel_pos, uint32_t m,
				      const float *q_f32, uint32_t ldq,
				      float *out_f32, uint32_t ldo);
void rknpu_runtime_attn_decode_range(uint32_t layer, uint32_t kv_base,
				     uint32_t rel_pos,
				     const float *q_f32, float *out_f32);
void rknpu_runtime_attn_decode_batch_range(uint32_t layer, uint32_t kv_base,
					   uint32_t rel_pos, uint32_t m,
					   const float *q_f32, uint32_t ldq,
					   float *out_f32, uint32_t ldo);
int rknpu_runtime_attn_kv_append_decode_heads_range(uint32_t layer, uint32_t kv_base,
						    uint32_t rel_pos,
						    uint32_t h_start, uint32_t h_end,
						    const float *q_f32, const float *k_f32,
						    const float *v_f32, float *out_f32);

/* Shell-facing controls. The runtime is disabled until enabled explicitly. */
void rknpu_runtime_enable(bool enable);
bool rknpu_runtime_ready(bool all);
uint64_t rknpu_runtime_cache_weights(void *base, uint64_t available);
void rknpu_runtime_stats(void);
void rknpu_runtime_reset_stats(void);

/*
 * Select the offload mode. false (initial): layer RKNPU_OFFLOAD_LAYER Q projection with cached
 * weights. true: full QKV projection of every layer, streamed through at most
 * RKNPU_STREAM_SCRATCH_BYTES of scratch. Selecting a mode restarts the per-layer first-pass
 * check and clears a previous stop; it does not enable the runtime.
 */
void rknpu_runtime_set_mode(bool all_layers, bool q8);

/* Bytes of scratch memory needed for a projection of up to max_m rows: B[n,k], A[max_m,k], out[max_m,n] */
uint64_t rknpu_runtime_scratch_bytes(uint32_t max_m, uint32_t k, uint32_t n);

/* Bind scratch memory and the projection shape. Returns 0 on success. */
int rknpu_runtime_attach(void *scratch, uint64_t scratch_bytes, uint32_t max_m, uint32_t k,
			 uint32_t n, uint32_t layer);
void rknpu_runtime_detach(void);

/*
 * Prepare the all-layer streaming layout in the attached scratch for n_qkv output rows per
 * layer. Call after rknpu_runtime_attach(). Returns 0, -EINVAL or -ENOMEM when the scratch
 * cannot hold a streaming tile.
 */
int rknpu_runtime_attach_qkv(uint32_t n_qkv, uint32_t n_layers);

/*
 * Run out[m,n] = a[m,k] * w^T on the NPU, where w holds n Q8_0 rows of k elements in the
 * model layout. n is the Q rows of the configured layer, or all QKV rows of any layer in the
 * all-layer mode. Returns false when the CPU path must compute the projection; nothing is
 * committed in that case. On true the result waits in scratch for rknpu_runtime_commit().
 */
bool rknpu_runtime_run(uint32_t layer, const uint8_t *w_rows, bool fp16_scales, const float *a,
		       uint64_t lda, uint32_t m);

/* True when the pending NPU result must be compared against a CPU reference at commit */
bool rknpu_runtime_validating(void);

/* Leading weight rows covered by the pending NPU result, 0 when nothing is pending */
uint32_t rknpu_runtime_pending_cols(void);

/*
 * Check the pending result and copy it into dst rows (stride ldd). When ref is not NULL it
 * holds the CPU result with the same layout as dst and is used for validation. Returns false
 * when the result was rejected; dst is untouched and the CPU result must be used.
 */
bool rknpu_runtime_commit(float *dst, uint64_t ldd, const float *ref, uint64_t ldr);

#else

static inline bool rknpu_runtime_dense(void)
{
	return false;
}

static inline bool rknpu_runtime_dense_wants_f32(void)
{
	return false;
}

static inline bool rknpu_runtime_dense_has_ffn(void)
{
	return false;
}

static inline bool rknpu_runtime_dense_has_ffn_layer(uint32_t layer)
{
	(void)layer;
	return false;
}

static inline bool rknpu_runtime_dense_has_ffn_layer_m(uint32_t layer, uint32_t m)
{
	(void)layer;
	(void)m;
	return false;
}

static inline bool rknpu_runtime_has_lmhead_argmax(void)
{
	return false;
}

static inline int rknpu_runtime_lmhead_argmax(const float *x, uint32_t m, uint32_t lda,
					      uint32_t *argmax_out)
{
	(void)x;
	(void)m;
	(void)lda;
	(void)argmax_out;
	return -ENOTSUP;
}

static inline int rknpu_runtime_lmhead_argmax_seeded(const float *x, uint32_t m, uint32_t lda,
						     const uint32_t *draft_seeds,
						     uint32_t *argmax_out)
{
	(void)x;
	(void)m;
	(void)lda;
	(void)draft_seeds;
	(void)argmax_out;
	return -ENOTSUP;
}

static inline int rknpu_runtime_dense_error(void)
{
	return 0;
}

static inline bool rknpu_runtime_attn_enabled(void)
{
	return false;
}

static inline void rknpu_runtime_attn_reset(void)
{
}

static inline void rknpu_runtime_attn_truncate(uint32_t new_len)
{
	(void)new_len;
}

static inline void rknpu_runtime_enable(bool enable)
{
	(void)enable;
}

static inline uint64_t rknpu_runtime_cache_weights(void *base, uint64_t available)
{
	(void)base;
	(void)available;
	return 0;
}

static inline void rknpu_runtime_stats(void)
{
}

static inline void rknpu_runtime_reset_stats(void)
{
}

static inline uint64_t rknpu_runtime_scratch_bytes(uint32_t max_m, uint32_t k, uint32_t n)
{
	(void)max_m;
	(void)k;
	(void)n;
	return 0;
}

static inline int rknpu_runtime_attach(void *scratch, uint64_t scratch_bytes, uint32_t max_m,
				       uint32_t k, uint32_t n, uint32_t layer)
{
	(void)scratch;
	(void)scratch_bytes;
	(void)max_m;
	(void)k;
	(void)n;
	(void)layer;
	return -ENOTSUP;
}

static inline void rknpu_runtime_detach(void)
{
}

static inline int rknpu_runtime_attach_qkv(uint32_t n_qkv, uint32_t n_layers)
{
	(void)n_qkv;
	(void)n_layers;
	return -ENOTSUP;
}

static inline bool rknpu_runtime_run(uint32_t layer, const uint8_t *w_rows, bool fp16_scales,
				     const float *a, uint64_t lda, uint32_t m)
{
	(void)layer;
	(void)w_rows;
	(void)fp16_scales;
	(void)a;
	(void)lda;
	(void)m;
	return false;
}

static inline bool rknpu_runtime_validating(void)
{
	return false;
}

static inline uint32_t rknpu_runtime_pending_cols(void)
{
	return 0;
}

static inline bool rknpu_runtime_commit(float *dst, uint64_t ldd, const float *ref, uint64_t ldr)
{
	(void)dst;
	(void)ldd;
	(void)ref;
	(void)ldr;
	return false;
}

#endif /* CONFIG_LLM_RKNPU */

#endif /* LLM_ON_ZEPHYR_RKNPU_RUNTIME_H */
