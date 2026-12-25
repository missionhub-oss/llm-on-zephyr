/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_OPS_H
#define ZLLM_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zllm_model.h"

#ifdef __cplusplus
extern "C" {
#endif

enum zllm_backend {
	ZLLM_BACKEND_CPU   = 0, /* ARM64 NEON / ISO C11 CPU execution */
	ZLLM_BACKEND_RKNPU = 1, /* RK3588 3-Core RKNPU2 hardware execution */
	ZLLM_BACKEND_AUTO  = 2, /* RKNPU2 when available & above threshold, else CPU */
};

/* Return true when CONFIG_LLM_RKNPU is enabled and NPU hardware initializes cleanly. */
bool zllm_ops_rknpu_available(void);

/*
 * Unified linear projection:
 *   out[m, n] = X[m, k] * W[n, k]^T (+ bias[n])  (accumulated when add_residual is true).
 * Dispatches to 3-core RKNPU2 (FP16 packed / W8A8 INT8 / tiled FP16) or CPU NEON.
 */
int zllm_ops_linear_f32(enum zllm_backend backend,
			const struct zllm_tensor *w,
			const struct zllm_tensor *bias,
			const float *x, uint32_t ldx,
			float *out, uint32_t ldo,
			uint32_t m, bool add_residual);

/*
 * Normalization supporting RMSNorm, RMSNorm(1+w), and LayerNorm (+ optional bias).
 */
int zllm_ops_rmsnorm(enum zllm_norm_kind kind, float *out, const float *x,
		     const struct zllm_tensor *w, const struct zllm_tensor *bias,
		     uint32_t dim, float eps);

/*
 * Rotary Positional Embedding supporting Neox half-split, Normal interleaved,
 * partial rot_dim <= head_dim, per-layer theta, and optional rope_freqs scaling.
 */
void zllm_ops_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t rot_dim,
		   uint32_t pos, float theta, enum zllm_rope_kind kind,
		   const float *rope_freqs);

/* Element-wise gated and non-gated MLP activations. */
void zllm_ops_swiglu(float *out, const float *gate, const float *up, uint32_t n);
void zllm_ops_geglu(float *out, const float *gate, const float *up, uint32_t n);
void zllm_ops_relu2_glu(float *out, const float *gate, const float *up, uint32_t n);
void zllm_ops_gelu_inplace(float *x, uint32_t n);

/*
 * Exact two-pass Gated DeltaNet recurrence + causal Conv1D + L2-norm + gated output:
 *   1) Causal depthwise Conv1D (tap conv_k-1 = current token) + SiLU, shifting conv_state.
 *   2) Per-head L2-norm on q (scaled by 1/sqrt(k_dim)) and k.
 *   3) Two-pass state update per value head h over S_h[k_dim][v_dim]:
 *        Pass 1: S_h *= decay; kv = S_h^T @ k_kh
 *        delta = (v_h - kv) * beta
 *        Pass 2: S_h += outer(k_kh, delta); o_h = S_h^T @ q_kh
 *   4) Per-head plain RMSNorm (ssm_norm) * silu(z_h).
 */
int zllm_ops_deltanet_step(const struct zllm_layer *ld,
			   uint32_t n_k_heads, uint32_t n_v_heads,
			   uint32_t k_dim, uint32_t v_dim,
			   uint32_t conv_k, bool v_grouped, float eps,
			   float *qkv, const float *z,
			   const float *a, const float *b,
			   float *conv_state, float *s_state,
			   float *out_o);

/*
 * Sparse MoE top-k router supporting softmax or sigmoid gating, optional top-k
 * probability renormalization, and expert_weights_scale.
 */
int zllm_ops_moe_route(const float *logits, uint32_t n_experts, uint32_t top_k,
		       bool use_sigmoid, bool norm_topk, float weight_scale,
		       uint32_t *out_ids, float *out_weights);

/*
 * Qwen4 4-stream Hyper-Connections:
 *   mix: normalizes each stream, computes dynamic stream gate & optional inject weights,
 *        and collapses [hc_streams, dim] -> [dim] layer input.
 *   combine: injects sub-layer output [dim] back into [hc_streams, dim] via 2*sigmoid(inj).
 */
int zllm_ops_qwen4_hc_mix(enum zllm_backend backend,
			  const struct zllm_hc_block *hc,
			  uint32_t hc_streams, uint32_t dim, float eps,
			  const float *res, float *mixed_out, float *inj_out,
			  float *work_buf, size_t work_floats);

void zllm_ops_qwen4_hc_combine(float *res, const float *sub_out,
			       const float *inj, uint32_t hc_streams, uint32_t dim);

/*
 * Qwen4 Layer-1 Per-Layer Embedding (PLE) 16-head XOR N-gram gather + gated residual.
 */
int zllm_ops_qwen4_ple_step(enum zllm_backend backend,
			    const struct zllm_ple_desc *ple,
			    uint32_t hc_streams, uint32_t dim, float eps,
			    const uint32_t *recent_tokens, uint32_t n_recent,
			    float *res, float *work_buf, size_t work_floats);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_OPS_H */
