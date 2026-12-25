/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_RKNPU_DENSE_H
#define LLM_RKNPU_DENSE_H

#include <stdbool.h>
#include <stdint.h>

enum rknpu_dense_mode {
	RKNPU_DENSE_W4A8_MIXED = 0, /* 28 layers W4A8 + tied lm_head W8A8 (DCOMP) */
	RKNPU_DENSE_W4A8       = 1, /* All layers + lm_head W4A8 */
	RKNPU_DENSE_W4A8_CERT  = 2, /* 28 layers W4A8 + certified W4A8->Q8 lm_head */
	RKNPU_DENSE_W8A8       = 3, /* All layers + lm_head per-channel W8A8 (DCOMP) */
	RKNPU_DENSE_Q8_EXACT   = 4, /* Legacy block-32 Q8_0 */
	RKNPU_DENSE_W4A8_HQ    = 5, /* All Attn QKV+O & layers 0..3,24..27 FFN W8A8(DCOMP) + 4..23 FFN W4A8 + cert lm_head */
};

enum rknpu_layer_op {
	RKNPU_OP_QKV    = 0,
	RKNPU_OP_OPROJ  = 1,
	RKNPU_OP_FFN    = 2,
	RKNPU_OP_LMHEAD = 3,
	RKNPU_OP_COUNT  = 4,
};

const char *rknpu_dense_mode_name(enum rknpu_dense_mode mode);
bool rknpu_dense_mode_wants_f32(enum rknpu_dense_mode mode);
bool rknpu_dense_mode_has_ffn(enum rknpu_dense_mode mode);
bool rknpu_dense_mode_has_ffn_layer(enum rknpu_dense_mode mode, uint32_t layer);
bool rknpu_dense_mode_has_ffn_layer_m(enum rknpu_dense_mode mode, uint32_t layer, uint32_t m);
bool rknpu_dense_mode_has_lmhead_argmax(enum rknpu_dense_mode mode);

/* Reattach whenever the model changes or another backend reuses the storage. */
void rknpu_dense_attach(void *base, uint64_t bytes, void *scratch, uint64_t scratch_bytes);
void rknpu_dense_invalidate(void);
bool rknpu_dense_ready(void);
bool rknpu_dense_is_packed(enum rknpu_dense_mode mode);
enum rknpu_dense_mode rknpu_dense_current_mode(void);
uint64_t rknpu_dense_pack_us(void);
uint64_t rknpu_dense_packed_bytes(void);

/* Pack all 4*n_layers + 1 model projections once into the attached arena. */
int rknpu_dense_prepare(enum rknpu_dense_mode mode, uint32_t core_mask);

/* Run one FP32-input dense projection on NPU without CPU fallback. */
int rknpu_dense_run_f32(const uint8_t *w, const float *a, uint32_t lda, float *out,
			uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
			uint32_t core_mask, uint32_t submit_flags, bool add_residual,
			enum rknpu_layer_op *op_out);

/* Run fused Gate+Up + SwiGLU + Down (+ optional residual add) on NPU. */
int rknpu_dense_run_ffn_f32(const uint8_t *w_gate_up, const uint8_t *w_down,
			    const float *x, uint32_t ldx, float *out, uint32_t ldo,
			    uint32_t m, uint32_t dim, uint32_t hidden_dim,
			    uint32_t core_mask, uint32_t submit_flags, bool add_residual);

/* Run fused lm_head projection + direct greedy argmax without writing FP32 logits. */
int rknpu_dense_run_lmhead_argmax(const float *x, uint32_t m, uint32_t lda,
				  uint32_t *argmax_out);

/* Same as above with optional per-row draft seeds for certified W4A8->Q8 pruning. */
int rknpu_dense_run_lmhead_argmax_seeded(const float *x, uint32_t m, uint32_t lda,
					 const uint32_t *draft_seeds, uint32_t *argmax_out);

/* Run one Q8_0-quantized dense projection (used by RKNPU_DENSE_Q8_EXACT). */
int rknpu_dense_run(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
		    uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
		    uint32_t core_mask, uint32_t submit_flags,
		    enum rknpu_layer_op *op_out);

/* Single-token (M=1) fused RMSNorm + dense NPU projection / FFN / lm_head argmax. */
int rknpu_dense_run_rmsnorm_f32(const uint8_t *w, const float *x_raw, const float *norm_w,
				float rms_eps, float *out, uint32_t k, uint32_t n, uint32_t ldo,
				uint32_t core_mask, uint32_t submit_flags, bool add_residual,
				enum rknpu_layer_op *op_out);
int rknpu_dense_run_rmsnorm_ffn_f32(const uint8_t *w_gate_up, const uint8_t *w_down,
				    const float *x_raw, const float *norm_w, float rms_eps,
				    float *out, uint32_t ldo, uint32_t dim, uint32_t hidden_dim,
				    uint32_t core_mask, uint32_t submit_flags, bool add_residual);
int rknpu_dense_run_rmsnorm_lmhead_argmax(const float *x_raw, const float *norm_w,
					  float rms_eps, uint32_t *argmax_out);

/* Arena-backed Pure-C 3-Core NPU FP16 Attention + Compact FP16 KV Cache. */
bool rknpu_dense_attn_ready(void);
void rknpu_dense_attn_reset(void);
int rknpu_dense_attn_truncate(uint32_t new_len);
int rknpu_dense_attn_kv_append(uint32_t layer, uint32_t pos, uint32_t m,
			       const float *k_f32, uint32_t ldk,
			       const float *v_f32, uint32_t ldv);
int rknpu_dense_attn_prefill(uint32_t layer, uint32_t pos, uint32_t m,
			     const float *q_f32, uint32_t ldq,
			     float *out_f32, uint32_t ldo,
			     uint32_t core_mask, uint32_t submit_flags);
int rknpu_dense_attn_decode(uint32_t layer, uint32_t pos,
			    const float *q_f32, float *out_f32);
int rknpu_dense_attn_decode_batch(uint32_t layer, uint32_t pos, uint32_t m,
				  const float *q_f32, uint32_t ldq,
				  float *out_f32, uint32_t ldo);
int rknpu_dense_attn_kv_append_decode_heads(uint32_t layer, uint32_t pos,
					    uint32_t h_start, uint32_t h_end,
					    const float *q_f32, const float *k_f32,
					    const float *v_f32, float *out_f32);
void rknpu_dense_attn_kv_commit(uint32_t layer, uint32_t pos, uint32_t end_pos);
int rknpu_dense_attn_prefill_range(uint32_t layer, uint32_t kv_base,
				   uint32_t rel_pos, uint32_t m,
				   const float *q_f32, uint32_t ldq,
				   float *out_f32, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags);
int rknpu_dense_attn_decode_range(uint32_t layer, uint32_t kv_base,
				  uint32_t rel_pos,
				  const float *q_f32, float *out_f32);
int rknpu_dense_attn_decode_batch_range(uint32_t layer, uint32_t kv_base,
					uint32_t rel_pos, uint32_t m,
					const float *q_f32, uint32_t ldq,
					float *out_f32, uint32_t ldo);
int rknpu_dense_attn_kv_append_decode_heads_range(uint32_t layer, uint32_t kv_base,
						  uint32_t rel_pos,
						  uint32_t h_start, uint32_t h_end,
						  const float *q_f32, const float *k_f32,
						  const float *v_f32, float *out_f32);

#endif
