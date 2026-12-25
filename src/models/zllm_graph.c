/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_graph.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#if defined(__ZEPHYR__)
#include <zephyr/kernel.h>
#endif
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

#include "cpu_ops.h"
#include "rknpu_ops.h"
#include "zllm_arena.h"
#include "zllm_quant.h"

static void graph_log(const struct shell *sh, const char *fmt, ...)
{
	char line[256];
	va_list ap;

	va_start(ap, fmt);
	(void)vsnprintf(line, sizeof(line), fmt, ap);
	va_end(ap);

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	printf("%s\n", line);
}

static inline float sigmoid_f(float x)
{
	return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

static void apply_fwht(const struct zllm_model_config *c, float *dst, const float *src,
		       const int8_t *signs, uint32_t n, bool inverse)
{
	if (c->fwht_block == 1024U && (n % 1024U) == 0U) {
		(void)zllm_fwht_1024_f32(dst, src, signs, n, inverse);
	} else {
		(void)zllm_fwht_f32(dst, src, signs, n, inverse);
	}
}

int zllm_graph_init(struct zllm_graph *g, const struct zllm_model *model,
		    enum zllm_backend backend, uint32_t max_seq)
{
	if (!g || !model || model->cfg.dim == 0U || model->cfg.n_layers == 0U) {
		return -EINVAL;
	}
	memset(g, 0, sizeof(*g));
	g->model = model;
	g->backend = backend;

	const struct zllm_model_config *c = &model->cfg;

	g->max_seq = (max_seq > 0U && max_seq <= c->max_seq) ? max_seq : c->max_seq;
	if (g->max_seq == 0U) {
		g->max_seq = 64U;
	}

	if (c->n_full_layers > 0U) {
		size_t kv_elems = (size_t)c->n_full_layers * c->n_kv_heads * g->max_seq * c->head_dim;

		g->k_cache = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, kv_elems * sizeof(float), 64U);
		g->v_cache = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, kv_elems * sizeof(float), 64U);
		if (!g->k_cache || !g->v_cache) {
			return -ENOMEM;
		}
	}

	if (c->n_lin_layers > 0U) {
		size_t s_elems = (size_t)c->n_lin_layers * c->n_lin_v_heads * c->lin_k_dim * c->lin_v_dim;
		uint32_t hist = (c->conv_k > 1U) ? (c->conv_k - 1U) : 1U;
		size_t c_elems = (size_t)c->n_lin_layers * hist * c->conv_dim;

		g->dn_state = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, s_elems * sizeof(float), 64U);
		g->dn_conv = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, c_elems * sizeof(float), 64U);
		if (!g->dn_state || !g->dn_conv) {
			return -ENOMEM;
		}
	}

	if (c->hc_streams > 1U) {
		g->hc_res = (float *)zllm_arena_zalloc(
			ZLLM_ARENA_MODEL, (size_t)c->hc_streams * c->dim * sizeof(float), 64U);
		if (!g->hc_res) {
			return -ENOMEM;
		}
	}

	uint32_t max_ff = (c->hidden_dim > c->expert_ff_dim) ? c->hidden_dim : c->expert_ff_dim;
	uint32_t max_qkv = c->q_dim * 2U + c->kv_dim * 2U;
	uint32_t lin_proj = c->conv_dim + c->n_lin_v_heads * c->lin_v_dim;

	if (lin_proj > max_qkv) {
		max_qkv = lin_proj;
	}
	uint32_t max_rot = c->dim;

	if (c->q_dim > max_rot) {
		max_rot = c->q_dim;
	}
	if (max_ff > max_rot) {
		max_rot = max_ff;
	}
	uint32_t max_att = (c->q_dim > (c->n_lin_v_heads * c->lin_v_dim))
			   ? c->q_dim : (c->n_lin_v_heads * c->lin_v_dim);
	size_t work_floats = (size_t)((c->hc_streams > 1U) ? c->hc_streams : 4U) * c->dim * 3U + 512U;

	g->buf_x = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->dim * sizeof(float), 64U);
	g->buf_xb = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->dim * sizeof(float), 64U);
	g->buf_xb2 = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->dim * sizeof(float), 64U);
	g->buf_rot = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)max_rot * sizeof(float), 64U);
	g->buf_q = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->q_dim * sizeof(float), 64U);
	g->buf_k = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->kv_dim * sizeof(float), 64U);
	g->buf_v = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->kv_dim * sizeof(float), 64U);
	g->buf_qgate = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->q_dim * sizeof(float), 64U);
	g->buf_qkv = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)max_qkv * sizeof(float), 64U);
	g->buf_att = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)max_att * sizeof(float), 64U);
	g->buf_scores = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)g->max_seq * sizeof(float), 64U);
	g->buf_gate = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)max_ff * 2U * sizeof(float), 64U);
	g->buf_up = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)max_ff * sizeof(float), 64U);
	g->buf_ffn_out = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, (size_t)c->dim * sizeof(float), 64U);
	g->buf_moe_logits = (float *)zllm_arena_zalloc(
		ZLLM_ARENA_MODEL, (size_t)((c->n_experts > 0U) ? c->n_experts : 1U) * sizeof(float), 64U);
	g->buf_work = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, work_floats * sizeof(float), 64U);
	g->buf_work_floats = work_floats;

	if (!g->buf_x || !g->buf_xb || !g->buf_xb2 || !g->buf_rot || !g->buf_q ||
	    !g->buf_k || !g->buf_v || !g->buf_qgate || !g->buf_qkv || !g->buf_att ||
	    !g->buf_scores || !g->buf_gate || !g->buf_up || !g->buf_ffn_out ||
	    !g->buf_moe_logits || !g->buf_work) {
		return -ENOMEM;
	}

	g->initialized = true;
	return 0;
}

void zllm_graph_reset(struct zllm_graph *g)
{
	if (!g || !g->initialized) {
		return;
	}
	const struct zllm_model_config *c = &g->model->cfg;

	if (g->k_cache && c->n_full_layers > 0U) {
		size_t kv_bytes = (size_t)c->n_full_layers * c->n_kv_heads * g->max_seq *
				  c->head_dim * sizeof(float);

		memset(g->k_cache, 0, kv_bytes);
		memset(g->v_cache, 0, kv_bytes);
	}
	if (g->dn_state && c->n_lin_layers > 0U) {
		size_t s_bytes = (size_t)c->n_lin_layers * c->n_lin_v_heads * c->lin_k_dim *
				 c->lin_v_dim * sizeof(float);
		uint32_t hist = (c->conv_k > 1U) ? (c->conv_k - 1U) : 1U;
		size_t c_bytes = (size_t)c->n_lin_layers * hist * c->conv_dim * sizeof(float);

		memset(g->dn_state, 0, s_bytes);
		memset(g->dn_conv, 0, c_bytes);
	}
	if (g->hc_res && c->hc_streams > 1U) {
		memset(g->hc_res, 0, (size_t)c->hc_streams * c->dim * sizeof(float));
	}
	g->pos = 0U;
	g->ple_hist_len = 0U;
}

void zllm_graph_free(struct zllm_graph *g)
{
	if (g) {
		memset(g, 0, sizeof(*g));
	}
	zllm_rknpu_cache_reset();
}

static int run_full_attention(struct zllm_graph *g, uint32_t layer_idx,
			      const struct zllm_layer *ld, const float *x_in,
			      uint32_t pos, float *sub_out)
{
	const struct zllm_model *m = g->model;
	const struct zllm_model_config *c = &m->cfg;
	const float *lin_x = x_in;

	if (c->has_hadamard && ld->w_qkv.hadamard) {
		apply_fwht(c, g->buf_rot, x_in, c->signs_dim, c->dim, false);
		lin_x = g->buf_rot;
	}

	/* Compute Q, K, V, and optional output gate. */
	bool has_gate = false;

	if (ld->w_k.data && ld->w_v.data) {
		if (c->has_attn_out_gate && ld->w_qkv.n == 2U * c->q_dim) {
			int rc = zllm_ops_linear_f32(g->backend, &ld->w_qkv, &ld->b_q,
						     lin_x, c->dim, g->buf_qkv,
						     2U * c->q_dim, 1U, false);
			if (rc != 0) {
				return rc;
			}
			has_gate = true;
			if (c->q_gate_interleaved) {
				for (uint32_t h = 0U; h < c->n_heads; ++h) {
					memcpy(g->buf_q + (size_t)h * c->head_dim,
					       g->buf_qkv + (size_t)(2U * h) * c->head_dim,
					       (size_t)c->head_dim * sizeof(float));
					memcpy(g->buf_qgate + (size_t)h * c->head_dim,
					       g->buf_qkv + (size_t)(2U * h + 1U) * c->head_dim,
					       (size_t)c->head_dim * sizeof(float));
				}
			} else {
				memcpy(g->buf_q, g->buf_qkv, (size_t)c->q_dim * sizeof(float));
				memcpy(g->buf_qgate, g->buf_qkv + c->q_dim,
				       (size_t)c->q_dim * sizeof(float));
			}
		} else {
			int rc = zllm_ops_linear_f32(g->backend, &ld->w_qkv, &ld->b_q,
						     lin_x, c->dim, g->buf_q,
						     c->q_dim, 1U, false);
			if (rc != 0) {
				return rc;
			}
		}
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_k, &ld->b_k,
					     lin_x, c->dim, g->buf_k, c->kv_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		rc = zllm_ops_linear_f32(g->backend, &ld->w_v, &ld->b_v,
					 lin_x, c->dim, g->buf_v, c->kv_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
	} else {
		/* Fused [Q | K | V (| Gate)]. */
		uint32_t qkv_n = ld->w_qkv.n;
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_qkv, NULL,
					     lin_x, c->dim, g->buf_qkv, qkv_n, 1U, false);
		if (rc != 0) {
			return rc;
		}
		memcpy(g->buf_q, g->buf_qkv, (size_t)c->q_dim * sizeof(float));
		memcpy(g->buf_k, g->buf_qkv + c->q_dim, (size_t)c->kv_dim * sizeof(float));
		memcpy(g->buf_v, g->buf_qkv + c->q_dim + c->kv_dim, (size_t)c->kv_dim * sizeof(float));
		if (c->has_attn_out_gate && qkv_n >= c->q_dim * 2U + c->kv_dim * 2U) {
			memcpy(g->buf_qgate, g->buf_qkv + c->q_dim + 2U * c->kv_dim,
			       (size_t)c->q_dim * sizeof(float));
			has_gate = true;
		}
	}

	/* Per-head QK-RMSNorm. */
	if (c->has_qk_norm && ld->q_norm.data && ld->k_norm.data) {
		for (uint32_t h = 0U; h < c->n_heads; ++h) {
			float *qh = g->buf_q + (size_t)h * c->head_dim;

			(void)zllm_ops_rmsnorm(c->norm_kind, qh, qh, &ld->q_norm, NULL,
					       c->head_dim, c->rms_eps);
		}
		for (uint32_t h = 0U; h < c->n_kv_heads; ++h) {
			float *kh = g->buf_k + (size_t)h * c->head_dim;

			(void)zllm_ops_rmsnorm(c->norm_kind, kh, kh, &ld->k_norm, NULL,
					       c->head_dim, c->rms_eps);
		}
	}

	/* Per-layer RoPE theta (supports Gemma-3 alternating local/global). */
	float theta = c->rope_theta;

	if (c->swa_period > 0U && c->rope_theta_local > 0.0f &&
	    (((layer_idx + 1U) % c->swa_period) != 0U)) {
		theta = c->rope_theta_local;
	}
	const float *rf = (m->rope_freqs.data && m->rope_freqs.wtype == ZLLM_WTYPE_F32)
			  ? (const float *)m->rope_freqs.data : NULL;

	zllm_ops_rope(g->buf_q, c->n_heads, c->head_dim, c->rot_dim, pos, theta, c->rope_kind, rf);
	zllm_ops_rope(g->buf_k, c->n_kv_heads, c->head_dim, c->rot_dim, pos, theta, c->rope_kind, rf);

	/* Append K and V to layer KV cache. */
	size_t layer_kv_stride = (size_t)c->n_kv_heads * g->max_seq * c->head_dim;
	float *k_layer = g->k_cache + (size_t)ld->kv_idx * layer_kv_stride;
	float *v_layer = g->v_cache + (size_t)ld->kv_idx * layer_kv_stride;

	for (uint32_t kh = 0U; kh < c->n_kv_heads; ++kh) {
		size_t slot_off = ((size_t)kh * g->max_seq + pos) * c->head_dim;

		memcpy(k_layer + slot_off, g->buf_k + (size_t)kh * c->head_dim,
		       (size_t)c->head_dim * sizeof(float));
		memcpy(v_layer + slot_off, g->buf_v + (size_t)kh * c->head_dim,
		       (size_t)c->head_dim * sizeof(float));
	}

	/* Causal (or sliding-window) GQA attention. */
	uint32_t kv_start = 0U;

	if (c->sliding_window > 0U && pos >= c->sliding_window) {
		bool is_global = (c->swa_period > 0U) && (((layer_idx + 1U) % c->swa_period) == 0U);

		if (!is_global) {
			kv_start = pos + 1U - c->sliding_window;
		}
	}
	uint32_t kv_end = pos + 1U;
	float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);
	uint32_t group_sz = c->n_heads / c->n_kv_heads;

	for (uint32_t h = 0U; h < c->n_heads; ++h) {
		uint32_t kh = h / group_sz;
		const float *qh = g->buf_q + (size_t)h * c->head_dim;
		const float *kl = k_layer + (size_t)kh * g->max_seq * c->head_dim;
		const float *vl = v_layer + (size_t)kh * g->max_seq * c->head_dim;

		for (uint32_t t = kv_start; t < kv_end; ++t) {
			const float *kt = kl + (size_t)t * c->head_dim;
			float sc = zllm_cpu_dot_f32(kt, qh, c->head_dim) * inv_sqrt_hd;

			if (c->attn_softcap > 0.0f) {
				sc = c->attn_softcap * tanhf(sc / c->attn_softcap);
			}
			g->buf_scores[t] = sc;
		}

		zllm_cpu_softmax_inplace(g->buf_scores + kv_start, kv_end - kv_start);
		float *oh = g->buf_att + (size_t)h * c->head_dim;

		memset(oh, 0, (size_t)c->head_dim * sizeof(float));
		for (uint32_t t = kv_start; t < kv_end; ++t) {
			const float *vt = vl + (size_t)t * c->head_dim;

			zllm_cpu_axpy_f32(oh, vt, g->buf_scores[t], c->head_dim);
		}
	}

	if (has_gate) {
		for (uint32_t i = 0U; i < c->q_dim; ++i) {
			g->buf_att[i] *= sigmoid_f(g->buf_qgate[i]);
		}
	}
	if (ld->attn_sub_norm.data) {
		(void)zllm_ops_rmsnorm(ZLLM_NORM_RMS, g->buf_att, g->buf_att,
				       &ld->attn_sub_norm, NULL, c->q_dim, c->rms_eps);
	}

	const float *o_in = g->buf_att;

	if (c->has_hadamard && ld->w_out.hadamard) {
		apply_fwht(c, g->buf_rot, g->buf_att, c->signs_q, c->q_dim, false);
		o_in = g->buf_rot;
	}
	return zllm_ops_linear_f32(g->backend, &ld->w_out, &ld->b_o,
				   o_in, c->q_dim, sub_out, c->dim, 1U, false);
}

static int run_deltanet_layer(struct zllm_graph *g, const struct zllm_layer *ld,
			      const float *x_in, float *sub_out)
{
	const struct zllm_model_config *c = &g->model->cfg;
	uint32_t v_total = c->n_lin_v_heads * c->lin_v_dim;
	const float *lin_x = x_in;

	if (c->has_hadamard && ld->w_qkv.hadamard) {
		apply_fwht(c, g->buf_rot, x_in, c->signs_dim, c->dim, false);
		lin_x = g->buf_rot;
	}

	float *qkv = g->buf_qkv;
	float *z_ptr = NULL;

	if (ld->w_qgate.data) {
		/* GGUF stores qkv and z as separate tensors. */
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_qkv, NULL,
					     lin_x, c->dim, qkv, c->conv_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		z_ptr = g->buf_qkv + c->conv_dim;
		rc = zllm_ops_linear_f32(g->backend, &ld->w_qgate, NULL,
					 lin_x, c->dim, z_ptr, v_total, 1U, false);
		if (rc != 0) {
			return rc;
		}
	} else {
		/* .asmbin v3 stores fused [qkv | z]. */
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_qkv, NULL,
					     lin_x, c->dim, qkv, c->conv_dim + v_total, 1U, false);
		if (rc != 0) {
			return rc;
		}
		z_ptr = qkv + c->conv_dim;
	}

	/* W_a and W_b ALWAYS use unrotated x_in and exact CPU FP32 dot product. */
	float a_vec[64];
	float b_vec[64];

	if (c->n_lin_v_heads > 64U) {
		return -EINVAL;
	}
	int rc = zllm_ops_linear_f32(ZLLM_BACKEND_CPU, &ld->ssm_alpha, NULL,
				     x_in, c->dim, a_vec, c->n_lin_v_heads, 1U, false);
	if (rc != 0) {
		return rc;
	}
	rc = zllm_ops_linear_f32(ZLLM_BACKEND_CPU, &ld->ssm_beta, NULL,
				 x_in, c->dim, b_vec, c->n_lin_v_heads, 1U, false);
	if (rc != 0) {
		return rc;
	}

	uint32_t hist = (c->conv_k > 1U) ? (c->conv_k - 1U) : 1U;
	float *conv_st = g->dn_conv + (size_t)ld->kv_idx * hist * c->conv_dim;
	float *s_st = g->dn_state + (size_t)ld->kv_idx * c->n_lin_v_heads * c->lin_k_dim * c->lin_v_dim;

	rc = zllm_ops_deltanet_step(ld, c->n_lin_k_heads, c->n_lin_v_heads,
				    c->lin_k_dim, c->lin_v_dim, c->conv_k,
				    c->gdn_v_grouped, c->rms_eps,
				    qkv, z_ptr, a_vec, b_vec, conv_st, s_st, g->buf_att);
	if (rc != 0) {
		return rc;
	}

	const float *o_in = g->buf_att;

	if (c->has_hadamard && ld->w_out.hadamard) {
		/* Prism ternary: reorder gated heads from (tile, key) to (key, tile) if grouped. */
		if (c->gdn_v_grouped && c->n_lin_v_heads > c->n_lin_k_heads &&
		    (c->n_lin_v_heads % c->n_lin_k_heads) == 0U) {
			uint32_t tiles = c->n_lin_v_heads / c->n_lin_k_heads;

			for (uint32_t t = 0U; t < tiles; ++t) {
				for (uint32_t k_h = 0U; k_h < c->n_lin_k_heads; ++k_h) {
					uint32_t src_h = t * c->n_lin_k_heads + k_h;
					uint32_t dst_h = k_h * tiles + t;

					memcpy(g->buf_work + (size_t)dst_h * c->lin_v_dim,
					       g->buf_att + (size_t)src_h * c->lin_v_dim,
					       (size_t)c->lin_v_dim * sizeof(float));
				}
			}
			memcpy(g->buf_att, g->buf_work, (size_t)v_total * sizeof(float));
		}
		apply_fwht(c, g->buf_rot, g->buf_att, c->signs_q, v_total, false);
		o_in = g->buf_rot;
	}

	return zllm_ops_linear_f32(g->backend, &ld->w_out, NULL,
				   o_in, v_total, sub_out, c->dim, 1U, false);
}

static void apply_glu_act(enum zllm_act_kind act, float *out,
			  const float *gate, const float *up, uint32_t n)
{
	switch (act) {
	case ZLLM_ACT_GEGLU:
		zllm_ops_geglu(out, gate, up, n);
		break;
	case ZLLM_ACT_RELU2:
		zllm_ops_relu2_glu(out, gate, up, n);
		break;
	case ZLLM_ACT_SWIGLU:
	default:
		zllm_ops_swiglu(out, gate, up, n);
		break;
	}
}

static int run_dense_ffn(struct zllm_graph *g, const struct zllm_layer *ld,
			 const float *x_in, float *sub_out)
{
	const struct zllm_model_config *c = &g->model->cfg;
	const float *lin_x = x_in;

	if (c->has_hadamard && ld->w_gate_up.hadamard) {
		apply_fwht(c, g->buf_rot, x_in, c->signs_dim, c->dim, false);
		lin_x = g->buf_rot;
	}

	if (c->act_kind == ZLLM_ACT_GELU && !ld->w_up.data && ld->w_gate_up.n == c->hidden_dim) {
		/* Phi-2 non-gated MLP. */
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_gate_up, &ld->b_up,
					     lin_x, c->dim, g->buf_gate, c->hidden_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		zllm_ops_gelu_inplace(g->buf_gate, c->hidden_dim);
	} else if (ld->w_up.data) {
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_gate_up, NULL,
					     lin_x, c->dim, g->buf_gate, c->hidden_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		rc = zllm_ops_linear_f32(g->backend, &ld->w_up, &ld->b_up,
					 lin_x, c->dim, g->buf_up, c->hidden_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		apply_glu_act(c->act_kind, g->buf_gate, g->buf_gate, g->buf_up, c->hidden_dim);
	} else {
		/* Fused [gate | up] tensor of 2 * hidden_dim rows. */
		int rc = zllm_ops_linear_f32(g->backend, &ld->w_gate_up, NULL,
					     lin_x, c->dim, g->buf_gate,
					     2U * c->hidden_dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		apply_glu_act(c->act_kind, g->buf_gate, g->buf_gate,
			      g->buf_gate + c->hidden_dim, c->hidden_dim);
	}

	if (ld->ffn_sub_norm.data) {
		(void)zllm_ops_rmsnorm(ZLLM_NORM_RMS, g->buf_gate, g->buf_gate,
				       &ld->ffn_sub_norm, NULL, c->hidden_dim, c->rms_eps);
	}

	const float *d_in = g->buf_gate;

	if (c->has_hadamard && ld->w_down.hadamard) {
		apply_fwht(c, g->buf_rot, g->buf_gate, c->signs_hidden, c->hidden_dim, false);
		d_in = g->buf_rot;
	}
	return zllm_ops_linear_f32(g->backend, &ld->w_down, &ld->b_down,
				   d_in, c->hidden_dim, sub_out, c->dim, 1U, false);
}

static struct zllm_tensor slice_expert(const struct zllm_tensor *t3d, uint32_t e)
{
	struct zllm_tensor s = *t3d;
	size_t exp_bytes = (size_t)t3d->n * t3d->row_stride;

	s.data = (const uint8_t *)t3d->data + (size_t)e * exp_bytes;
	s.n_experts = 1U;
	s.byte_size = exp_bytes;
	return s;
}

static int run_moe_ffn(struct zllm_graph *g, const struct zllm_layer *ld,
		       const float *x_in, float *sub_out)
{
	const struct zllm_model_config *c = &g->model->cfg;

	int rc = zllm_ops_linear_f32(ZLLM_BACKEND_CPU, &ld->moe_router, NULL,
				     x_in, c->dim, g->buf_moe_logits, c->n_experts, 1U, false);
	if (rc != 0) {
		return rc;
	}

	uint32_t ids[16];
	float wts[16];
	uint32_t top_k = (c->n_experts_used <= 16U) ? c->n_experts_used : 16U;

	rc = zllm_ops_moe_route(g->buf_moe_logits, c->n_experts, top_k,
				c->moe_sigmoid_router, c->norm_topk_prob,
				c->expert_weights_scale, ids, wts);
	if (rc != 0) {
		return rc;
	}

	memset(sub_out, 0, (size_t)c->dim * sizeof(float));

	for (uint32_t i = 0U; i < top_k; ++i) {
		uint32_t e = ids[i];
		float w_e = wts[i];
		struct zllm_tensor wg = slice_expert(&ld->moe_gate_exps, e);
		struct zllm_tensor wu = slice_expert(&ld->moe_up_exps, e);
		struct zllm_tensor wd = slice_expert(&ld->moe_down_exps, e);

		rc = zllm_ops_linear_f32(g->backend, &wg, NULL, x_in, c->dim,
					 g->buf_gate, wg.n, 1U, false);
		if (rc != 0) {
			return rc;
		}
		rc = zllm_ops_linear_f32(g->backend, &wu, NULL, x_in, c->dim,
					 g->buf_up, wu.n, 1U, false);
		if (rc != 0) {
			return rc;
		}
		apply_glu_act(c->act_kind, g->buf_gate, g->buf_gate, g->buf_up, wg.n);
		rc = zllm_ops_linear_f32(g->backend, &wd, NULL, g->buf_gate, wd.k,
					 g->buf_ffn_out, c->dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		for (uint32_t d = 0U; d < c->dim; ++d) {
			sub_out[d] += w_e * g->buf_ffn_out[d];
		}
	}

	/* Optional shared expert (Qwen3.5-MoE, Qwen4). */
	if (ld->moe_sh_gate.data && ld->moe_sh_up.data && ld->moe_sh_down.data) {
		float sh_gate = 1.0f;

		if (ld->moe_router_sh.data) {
			float raw_sh = 0.0f;

			rc = zllm_ops_linear_f32(ZLLM_BACKEND_CPU, &ld->moe_router_sh, NULL,
						 x_in, c->dim, &raw_sh, 1U, 1U, false);
			if (rc != 0) {
				return rc;
			}
			sh_gate = sigmoid_f(raw_sh);
		}
		rc = zllm_ops_linear_f32(g->backend, &ld->moe_sh_gate, NULL, x_in, c->dim,
					 g->buf_gate, ld->moe_sh_gate.n, 1U, false);
		if (rc != 0) {
			return rc;
		}
		rc = zllm_ops_linear_f32(g->backend, &ld->moe_sh_up, NULL, x_in, c->dim,
					 g->buf_up, ld->moe_sh_up.n, 1U, false);
		if (rc != 0) {
			return rc;
		}
		apply_glu_act(c->act_kind, g->buf_gate, g->buf_gate, g->buf_up, ld->moe_sh_gate.n);
		rc = zllm_ops_linear_f32(g->backend, &ld->moe_sh_down, NULL, g->buf_gate,
					 ld->moe_sh_down.k, g->buf_ffn_out, c->dim, 1U, false);
		if (rc != 0) {
			return rc;
		}
		for (uint32_t d = 0U; d < c->dim; ++d) {
			sub_out[d] += sh_gate * g->buf_ffn_out[d];
		}
	}

	return 0;
}

int zllm_graph_forward_token(struct zllm_graph *g, uint32_t token_id,
			     uint32_t pos, float *logits_out)
{
	if (!g || !g->initialized || !g->model) {
		return -EINVAL;
	}
	const struct zllm_model *m = g->model;
	const struct zllm_model_config *c = &m->cfg;

	if (token_id >= c->vocab_size || pos >= g->max_seq) {
		return -EINVAL;
	}

	/* Record token history for Qwen4 Layer-1 PLE. */
	if (g->ple_hist_len < 4U) {
		g->ple_hist[g->ple_hist_len++] = token_id;
	} else {
		g->ple_hist[0] = g->ple_hist[1];
		g->ple_hist[1] = g->ple_hist[2];
		g->ple_hist[2] = g->ple_hist[3];
		g->ple_hist[3] = token_id;
	}

	/* 1. Embedding lookup (+ optional inverse FWHT D*H*e and embed scaling). */
	const uint8_t *emb_row = (const uint8_t *)m->tok_emb.data +
				 (size_t)token_id * m->tok_emb.row_stride;
	int rc = zllm_dequant_row_f32(m->tok_emb.wtype, emb_row, g->buf_x, c->dim);

	if (rc != 0) {
		return rc;
	}
	if (c->has_hadamard && m->tok_emb.hadamard) {
		apply_fwht(c, g->buf_x, g->buf_x, c->signs_dim, c->dim, true);
	}
	if (c->emb_scale != 1.0f) {
		for (uint32_t d = 0U; d < c->dim; ++d) {
			g->buf_x[d] *= c->emb_scale;
		}
	}

	/* Broadcast to 4-stream Hyper-Connections if enabled (Qwen4). */
	bool use_hc = (c->hc_streams > 1U && g->hc_res != NULL);

	if (use_hc) {
		for (uint32_t s = 0U; s < c->hc_streams; ++s) {
			memcpy(g->hc_res + (size_t)s * c->dim, g->buf_x,
			       (size_t)c->dim * sizeof(float));
		}
	}

	/* 2. Transformer / Hybrid Layers. */
	for (uint32_t l = 0U; l < c->n_layers; ++l) {
		const struct zllm_layer *ld = &m->layers[l];
		float inj_attn[8] = { 0 };
		float inj_ffn[8] = { 0 };

		/* Optional Qwen4 Layer-1 PLE residual injection. */
		if (use_hc && m->ple.enabled && l == m->ple.layer_idx) {
			rc = zllm_ops_qwen4_ple_step(g->backend, &m->ple, c->hc_streams, c->dim,
						     c->rms_eps, g->ple_hist, g->ple_hist_len,
						     g->hc_res, g->buf_work, g->buf_work_floats);
			if (rc != 0) {
				return rc;
			}
		}

		/* Pre-attention norm or 4-stream HC mix. */
		if (use_hc && ld->hc_attn.down_inject.data) {
			rc = zllm_ops_qwen4_hc_mix(g->backend, &ld->hc_attn, c->hc_streams,
						   c->dim, c->rms_eps, g->hc_res, g->buf_xb,
						   inj_attn, g->buf_work, g->buf_work_floats);
		} else {
			rc = zllm_ops_rmsnorm(c->norm_kind, g->buf_xb, g->buf_x,
					      &ld->in_norm, &ld->in_norm_bias, c->dim, c->rms_eps);
		}
		if (rc != 0) {
			return rc;
		}

		/* Token mixer: Full Attention or Gated DeltaNet. */
		if (ld->kind == ZLLM_LAYER_DELTANET) {
			rc = run_deltanet_layer(g, ld, g->buf_xb, g->buf_xb2);
		} else {
			rc = run_full_attention(g, l, ld, g->buf_xb, pos, g->buf_xb2);
		}
		if (rc != 0) {
			return rc;
		}

		/* Residual combine (or HC combine). */
		if (use_hc && ld->hc_attn.has_inject) {
			zllm_ops_qwen4_hc_combine(g->hc_res, g->buf_xb2, inj_attn,
						  c->hc_streams, c->dim);
		} else {
			for (uint32_t d = 0U; d < c->dim; ++d) {
				g->buf_x[d] += c->residual_scale * g->buf_xb2[d];
			}
		}

		/* Pre-FFN norm or 4-stream HC mix. */
		if (use_hc && ld->hc_ffn.down_inject.data) {
			rc = zllm_ops_qwen4_hc_mix(g->backend, &ld->hc_ffn, c->hc_streams,
						   c->dim, c->rms_eps, g->hc_res, g->buf_xb,
						   inj_ffn, g->buf_work, g->buf_work_floats);
		} else {
			rc = zllm_ops_rmsnorm(c->norm_kind, g->buf_xb, g->buf_x,
					      &ld->post_norm, &ld->post_norm_bias,
					      c->dim, c->rms_eps);
		}
		if (rc != 0) {
			return rc;
		}

		/* FFN: Sparse MoE or Dense MLP. */
		if (ld->is_moe) {
			rc = run_moe_ffn(g, ld, g->buf_xb, g->buf_xb2);
		} else {
			rc = run_dense_ffn(g, ld, g->buf_xb, g->buf_xb2);
		}
		if (rc != 0) {
			return rc;
		}

		if (use_hc && ld->hc_ffn.has_inject) {
			zllm_ops_qwen4_hc_combine(g->hc_res, g->buf_xb2, inj_ffn,
						  c->hc_streams, c->dim);
		} else {
			for (uint32_t d = 0U; d < c->dim; ++d) {
				g->buf_x[d] += c->residual_scale * g->buf_xb2[d];
			}
		}
	}

	g->pos = pos + 1U;

	/* 3. Final output collapse / norm + LM head projection. */
	if (logits_out) {
		if (use_hc && m->out_hc.down_inject.data) {
			rc = zllm_ops_qwen4_hc_mix(g->backend, &m->out_hc, c->hc_streams,
						   c->dim, c->rms_eps, g->hc_res, g->buf_xb,
						   NULL, g->buf_work, g->buf_work_floats);
			if (rc != 0) {
				return rc;
			}
		} else {
			if (use_hc) {
				memset(g->buf_x, 0, (size_t)c->dim * sizeof(float));
				for (uint32_t s = 0U; s < c->hc_streams; ++s) {
					for (uint32_t d = 0U; d < c->dim; ++d) {
						g->buf_x[d] += g->hc_res[(size_t)s * c->dim + d];
					}
				}
				float inv_s = 1.0f / (float)c->hc_streams;

				for (uint32_t d = 0U; d < c->dim; ++d) {
					g->buf_x[d] *= inv_s;
				}
			}
			rc = zllm_ops_rmsnorm(c->norm_kind, g->buf_xb, g->buf_x,
					      &m->final_norm, &m->final_norm_bias,
					      c->dim, c->rms_eps);
			if (rc != 0) {
				return rc;
			}
		}

		const float *head_x = g->buf_xb;

		if (c->has_hadamard && m->lm_head.hadamard) {
			apply_fwht(c, g->buf_rot, g->buf_xb, c->signs_dim, c->dim, false);
			head_x = g->buf_rot;
		}

		rc = zllm_ops_linear_f32(g->backend, &m->lm_head, NULL,
					 head_x, c->dim, logits_out, c->vocab_size, 1U, false);
		if (rc != 0) {
			return rc;
		}
		if (c->final_softcap > 0.0f) {
			for (uint32_t v = 0U; v < c->vocab_size; ++v) {
				logits_out[v] = c->final_softcap * tanhf(logits_out[v] / c->final_softcap);
			}
		}
	}

	return 0;
}

/* ============================================================================
 * Built-in Multi-Architecture & Quantization Self-Test Suite
 * ============================================================================ */

static uint32_t st_rng(uint32_t *s)
{
	uint32_t x = *s;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*s = x;
	return x;
}

static float st_randf(uint32_t *s, float scale)
{
	uint32_t r = st_rng(s) & 0xffffU;

	return (((float)r * (2.0f / 65535.0f)) - 1.0f) * scale;
}

static void st_wr_u32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xffU);
	p[1] = (uint8_t)((v >> 8) & 0xffU);
	p[2] = (uint8_t)((v >> 16) & 0xffU);
	p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static void st_wr_u64(uint8_t *p, uint64_t v)
{
	st_wr_u32(p, (uint32_t)(v & 0xffffffffU));
	st_wr_u32(p + 4U, (uint32_t)(v >> 32));
}

static void st_wr_f32(uint8_t *p, float f)
{
	uint32_t b;

	memcpy(&b, &f, sizeof(b));
	st_wr_u32(p, b);
}

static void st_quant_matrix(enum zllm_wtype wt, uint32_t rows, uint32_t cols,
			    uint32_t *rng, float scale, uint8_t *dst)
{
	float row_f32[1024];
	size_t rbytes = zllm_wtype_row_bytes(wt, cols);

	for (uint32_t r = 0U; r < rows; ++r) {
		for (uint32_t c = 0U; c < cols; ++c) {
			row_f32[c] = st_randf(rng, scale);
		}
		uint8_t *out = dst + (size_t)r * rbytes;

		switch (wt) {
		case ZLLM_WTYPE_F32:
			memcpy(out, row_f32, (size_t)cols * sizeof(float));
			break;
		case ZLLM_WTYPE_F16:
			for (uint32_t c = 0U; c < cols; ++c) {
				uint16_t h = zllm_f32_to_f16(row_f32[c]);

				out[2U * c] = (uint8_t)(h & 0xffU);
				out[2U * c + 1U] = (uint8_t)(h >> 8);
			}
			break;
		case ZLLM_WTYPE_BF16:
			for (uint32_t c = 0U; c < cols; ++c) {
				uint16_t b = zllm_f32_to_bf16(row_f32[c]);

				out[2U * c] = (uint8_t)(b & 0xffU);
				out[2U * c + 1U] = (uint8_t)(b >> 8);
			}
			break;
		case ZLLM_WTYPE_Q8_0:
			zllm_quantize_row_q8_0(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_ASMBIN_Q8_V1:
			zllm_quantize_row_asmbin_q8_v1(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_ASMBIN_Q8_V2:
			zllm_quantize_row_asmbin_q8_v2(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q4_0:
			zllm_quantize_row_q4_0(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_ASMBIN_Q4_V4:
			zllm_quantize_row_asmbin_q4_v4(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q4_K:
			zllm_quantize_row_q4_k(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_V4_Q4K:
			zllm_quantize_row_v4_q4k(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q5_K:
			zllm_quantize_row_q5_k(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q6_K:
			zllm_quantize_row_q6_k(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_IQ4_NL:
			zllm_quantize_row_iq4_nl(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_IQ4_XS:
			zllm_quantize_row_iq4_xs(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_TQ1_0:
			zllm_quantize_row_tq1_0(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_TQ2_0:
			zllm_quantize_row_tq2_0(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q1_0:
			zllm_quantize_row_q1_0(row_f32, out, cols);
			break;
		case ZLLM_WTYPE_Q2_0:
			zllm_quantize_row_q2_0(row_f32, out, cols);
			break;
		default:
			break;
		}
	}
}

static size_t st_align64(size_t x)
{
	return (x + 63U) & ~63U;
}

/* Minimal in-memory GGUF v3 writer carved from ZLLM_ARENA_MODEL. */
struct st_gguf_kv_item {
	const char             *key;
	enum zllm_gguf_val_type type;
	uint32_t                u32;
	float                   f32;
	const char             *str;
	const uint32_t         *u32_arr;
	const uint64_t         *u64_arr;
	uint32_t                arr_len;
};

struct st_gguf_tensor_item {
	char     name[64];
	uint32_t ndims;
	uint64_t dims[3];
	uint32_t ggml_type;
	uint32_t rows_total;
	uint32_t cols;
	float    init_scale;
	bool     const_one;
	bool     neg_exp_a;
};

static uint8_t *st_emit_str(uint8_t *p, const char *s)
{
	uint64_t len = (uint64_t)strlen(s);

	st_wr_u64(p, len);
	p += 8U;
	memcpy(p, s, (size_t)len);
	return p + len;
}

static uint8_t *st_build_gguf_blob(const struct st_gguf_kv_item *kvs, uint32_t n_kv,
				   const struct st_gguf_tensor_item *ts, uint32_t n_ts,
				   uint32_t *rng, size_t *out_bytes)
{
	/* Reserve generous buffer from ZLLM_ARENA_MODEL (rewound after each test). */
	size_t cap = 4U * 1024U * 1024U;
	uint8_t *buf = (uint8_t *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, cap, 64U);

	if (!buf) {
		return NULL;
	}
	uint8_t *p = buf;

	st_wr_u32(p, ZLLM_GGUF_MAGIC);
	st_wr_u32(p + 4U, 3U);
	st_wr_u64(p + 8U, n_ts);
	st_wr_u64(p + 16U, n_kv);
	p += 24U;

	for (uint32_t i = 0U; i < n_kv; ++i) {
		p = st_emit_str(p, kvs[i].key);
		st_wr_u32(p, (uint32_t)kvs[i].type);
		p += 4U;
		if (kvs[i].type == ZLLM_GGUF_TYPE_UINT32) {
			st_wr_u32(p, kvs[i].u32);
			p += 4U;
		} else if (kvs[i].type == ZLLM_GGUF_TYPE_FLOAT32) {
			st_wr_f32(p, kvs[i].f32);
			p += 4U;
		} else if (kvs[i].type == ZLLM_GGUF_TYPE_STRING) {
			p = st_emit_str(p, kvs[i].str);
		} else if (kvs[i].type == ZLLM_GGUF_TYPE_ARRAY) {
			if (kvs[i].u32_arr) {
				st_wr_u32(p, ZLLM_GGUF_TYPE_UINT32);
				st_wr_u64(p + 4U, kvs[i].arr_len);
				p += 12U;
				for (uint32_t j = 0U; j < kvs[i].arr_len; ++j) {
					st_wr_u32(p, kvs[i].u32_arr[j]);
					p += 4U;
				}
			} else if (kvs[i].u64_arr) {
				st_wr_u32(p, ZLLM_GGUF_TYPE_UINT64);
				st_wr_u64(p + 4U, kvs[i].arr_len);
				p += 12U;
				for (uint32_t j = 0U; j < kvs[i].arr_len; ++j) {
					st_wr_u64(p, kvs[i].u64_arr[j]);
					p += 8U;
				}
			}
		}
	}

	uint64_t data_off = 0U;

	for (uint32_t i = 0U; i < n_ts; ++i) {
		enum zllm_wtype wt;

		(void)zllm_wtype_from_ggml(ts[i].ggml_type, true, &wt);
		size_t rbytes = zllm_wtype_row_bytes(wt, ts[i].cols);
		uint64_t tbytes = (uint64_t)ts[i].rows_total * (uint64_t)rbytes;

		p = st_emit_str(p, ts[i].name);
		st_wr_u32(p, ts[i].ndims);
		p += 4U;
		for (uint32_t d = 0U; d < ts[i].ndims; ++d) {
			st_wr_u64(p, ts[i].dims[d]);
			p += 8U;
		}
		st_wr_u32(p, ts[i].ggml_type);
		st_wr_u64(p + 4U, data_off);
		p += 12U;
		data_off = st_align64((size_t)(data_off + tbytes));
	}

	size_t hdr_end = ((size_t)(p - buf) + (ZLLM_GGUF_DEFAULT_ALIGNMENT - 1U)) &
			 ~(size_t)(ZLLM_GGUF_DEFAULT_ALIGNMENT - 1U);

	if (hdr_end + (size_t)data_off > cap) {
		return NULL;
	}

	uint64_t cur_off = 0U;

	for (uint32_t i = 0U; i < n_ts; ++i) {
		enum zllm_wtype wt;

		(void)zllm_wtype_from_ggml(ts[i].ggml_type, true, &wt);
		size_t rbytes = zllm_wtype_row_bytes(wt, ts[i].cols);
		uint64_t tbytes = (uint64_t)ts[i].rows_total * (uint64_t)rbytes;
		uint8_t *dst = buf + hdr_end + cur_off;

		if (ts[i].const_one && wt == ZLLM_WTYPE_F32) {
			for (uint32_t j = 0U; j < ts[i].rows_total * ts[i].cols; ++j) {
				st_wr_f32(dst + (size_t)j * 4U, 1.0f);
			}
		} else if (ts[i].neg_exp_a && wt == ZLLM_WTYPE_F32) {
			for (uint32_t j = 0U; j < ts[i].rows_total * ts[i].cols; ++j) {
				st_wr_f32(dst + (size_t)j * 4U, -0.5f);
			}
		} else {
			st_quant_matrix(wt, ts[i].rows_total, ts[i].cols, rng, ts[i].init_scale, dst);
		}
		cur_off = st_align64((size_t)(cur_off + tbytes));
	}

	*out_bytes = hdr_end + (size_t)cur_off;
	return buf;
}

static void add_t(struct st_gguf_tensor_item *arr, uint32_t *cnt,
		  const char *name, uint32_t d0, uint32_t d1, uint32_t d2,
		  uint32_t ggml_type, float scale, bool const_one, bool neg_a)
{
	struct st_gguf_tensor_item *t = &arr[(*cnt)++];

	memset(t, 0, sizeof(*t));
	(void)snprintf(t->name, sizeof(t->name), "%s", name);
	t->dims[0] = d0;
	t->dims[1] = d1;
	t->dims[2] = d2;
	t->ndims = (d2 > 0U) ? 3U : ((d1 > 0U) ? 2U : 1U);
	t->cols = d0;
	t->rows_total = ((d1 > 0U) ? d1 : 1U) * ((d2 > 0U) ? d2 : 1U);
	t->ggml_type = ggml_type;
	t->init_scale = scale;
	t->const_one = const_one;
	t->neg_exp_a = neg_a;
}

static int verify_model_run(const struct shell *sh, const char *label,
			    const void *blob, size_t blob_bytes,
			    enum zllm_model_format exp_fmt, enum zllm_arch exp_arch,
			    bool test_npu)
{
	struct zllm_model model;
	int rc = zllm_model_load(blob, blob_bytes, &model);

	if (rc != 0) {
		graph_log(sh, "[zllm-models] FAIL %s: load rc=%d", label, rc);
		return rc;
	}
	if (model.cfg.fmt != exp_fmt || model.cfg.arch != exp_arch) {
		graph_log(sh, "[zllm-models] FAIL %s: fmt=%u(exp %u) arch=%u(exp %u)",
			  label, (unsigned)model.cfg.fmt, (unsigned)exp_fmt,
			  (unsigned)model.cfg.arch, (unsigned)exp_arch);
		return -EIO;
	}

	uint32_t vocab = model.cfg.vocab_size;
	float *logits_cpu = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, vocab * sizeof(float), 64U);
	float *logits_npu = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, vocab * sizeof(float), 64U);

	if (!logits_cpu || !logits_npu) {
		return -ENOMEM;
	}

	struct zllm_graph g_cpu;

	rc = zllm_graph_init(&g_cpu, &model, ZLLM_BACKEND_CPU, 16U);
	if (rc != 0) {
		graph_log(sh, "[zllm-models] FAIL %s: graph_init cpu rc=%d", label, rc);
		return rc;
	}

	const uint32_t prompt[3] = { 1U, 3U, 5U };

	for (uint32_t i = 0U; i < 3U; ++i) {
		rc = zllm_graph_forward_token(&g_cpu, prompt[i] % vocab, i,
					      (i == 2U) ? logits_cpu : NULL);
		if (rc != 0) {
			graph_log(sh, "[zllm-models] FAIL %s: cpu forward step %u rc=%d", label, i, rc);
			return rc;
		}
	}

	uint32_t argmax_cpu = 0U;
	float best_cpu = logits_cpu[0];

	for (uint32_t v = 0U; v < vocab; ++v) {
		if (!isfinite(logits_cpu[v])) {
			graph_log(sh, "[zllm-models] FAIL %s: non-finite CPU logit at %u", label, v);
			return -EIO;
		}
		if (logits_cpu[v] > best_cpu) {
			best_cpu = logits_cpu[v];
			argmax_cpu = v;
		}
	}

	if (test_npu && zllm_ops_rknpu_available()) {
		struct zllm_graph g_npu;

		rc = zllm_graph_init(&g_npu, &model, ZLLM_BACKEND_RKNPU, 16U);
		if (rc != 0) {
			graph_log(sh, "[zllm-models] FAIL %s: graph_init npu rc=%d", label, rc);
			return rc;
		}
		for (uint32_t i = 0U; i < 3U; ++i) {
			rc = zllm_graph_forward_token(&g_npu, prompt[i] % vocab, i,
						      (i == 2U) ? logits_npu : NULL);
			if (rc != 0) {
				graph_log(sh, "[zllm-models] FAIL %s: npu forward step %u rc=%d",
					  label, i, rc);
				return rc;
			}
		}

		double dot = 0.0, n_c = 0.0, n_n = 0.0;
		uint32_t argmax_npu = 0U;
		float best_npu = logits_npu[0];

		for (uint32_t v = 0U; v < vocab; ++v) {
			dot += (double)logits_cpu[v] * (double)logits_npu[v];
			n_c += (double)logits_cpu[v] * (double)logits_cpu[v];
			n_n += (double)logits_npu[v] * (double)logits_npu[v];
			if (logits_npu[v] > best_npu) {
				best_npu = logits_npu[v];
				argmax_npu = v;
			}
		}
		double cos_sim = (n_c > 0.0 && n_n > 0.0) ? (dot / sqrt(n_c * n_n)) : 1.0;

		if (cos_sim < 0.995 || argmax_cpu != argmax_npu) {
			graph_log(sh, "[zllm-models] FAIL %s: NPU parity cos=%.6f argmax=%u/%u",
				  label, cos_sim, argmax_cpu, argmax_npu);
			return -EIO;
		}
		graph_log(sh, "[zllm-models] PASS %s (CPU+NPU cos=%.5f argmax=%u)",
			  label, cos_sim, argmax_cpu);
	} else {
		graph_log(sh, "[zllm-models] PASS %s (CPU argmax=%u top=%.4f)",
			  label, argmax_cpu, (double)best_cpu);
	}
	return 0;
}

static int test_all_quant_and_fwht(const struct shell *sh)
{
	uint32_t rng = 0x13572468U;
	float src[256];
	float x[256];
	float dec[256];
	uint8_t enc[256 * 4];

	for (uint32_t i = 0U; i < 256U; ++i) {
		src[i] = st_randf(&rng, 0.8f);
		x[i] = st_randf(&rng, 0.8f);
	}

	static const enum zllm_wtype all_wts[] = {
		ZLLM_WTYPE_F32, ZLLM_WTYPE_F16, ZLLM_WTYPE_BF16,
		ZLLM_WTYPE_Q8_0, ZLLM_WTYPE_Q4_0, ZLLM_WTYPE_Q4_K,
		ZLLM_WTYPE_V4_Q4K, ZLLM_WTYPE_Q5_K, ZLLM_WTYPE_Q6_K,
		ZLLM_WTYPE_IQ4_NL, ZLLM_WTYPE_IQ4_XS,
		ZLLM_WTYPE_TQ1_0, ZLLM_WTYPE_TQ2_0,
		ZLLM_WTYPE_ASMBIN_Q8_V1, ZLLM_WTYPE_ASMBIN_Q8_V2,
		ZLLM_WTYPE_ASMBIN_Q4_V4, ZLLM_WTYPE_Q1_0, ZLLM_WTYPE_Q2_0,
	};

	for (size_t ti = 0U; ti < sizeof(all_wts) / sizeof(all_wts[0]); ++ti) {
		enum zllm_wtype wt = all_wts[ti];
		uint32_t k = 256U;

		switch (wt) {
		case ZLLM_WTYPE_F32:
			memcpy(enc, src, k * sizeof(float));
			break;
		case ZLLM_WTYPE_F16:
			for (uint32_t i = 0U; i < k; ++i) {
				uint16_t h = zllm_f32_to_f16(src[i]);

				enc[2U * i] = (uint8_t)(h & 0xffU);
				enc[2U * i + 1U] = (uint8_t)(h >> 8);
			}
			break;
		case ZLLM_WTYPE_BF16:
			for (uint32_t i = 0U; i < k; ++i) {
				uint16_t b = zllm_f32_to_bf16(src[i]);

				enc[2U * i] = (uint8_t)(b & 0xffU);
				enc[2U * i + 1U] = (uint8_t)(b >> 8);
			}
			break;
		case ZLLM_WTYPE_Q8_0:
			zllm_quantize_row_q8_0(src, enc, k);
			break;
		case ZLLM_WTYPE_Q4_0:
			zllm_quantize_row_q4_0(src, enc, k);
			break;
		case ZLLM_WTYPE_Q4_K:
			zllm_quantize_row_q4_k(src, enc, k);
			break;
		case ZLLM_WTYPE_V4_Q4K:
			zllm_quantize_row_v4_q4k(src, enc, k);
			break;
		case ZLLM_WTYPE_Q5_K:
			zllm_quantize_row_q5_k(src, enc, k);
			break;
		case ZLLM_WTYPE_Q6_K:
			zllm_quantize_row_q6_k(src, enc, k);
			break;
		case ZLLM_WTYPE_IQ4_NL:
			zllm_quantize_row_iq4_nl(src, enc, k);
			break;
		case ZLLM_WTYPE_IQ4_XS:
			zllm_quantize_row_iq4_xs(src, enc, k);
			break;
		case ZLLM_WTYPE_TQ1_0:
			zllm_quantize_row_tq1_0(src, enc, k);
			break;
		case ZLLM_WTYPE_TQ2_0:
			zllm_quantize_row_tq2_0(src, enc, k);
			break;
		case ZLLM_WTYPE_ASMBIN_Q8_V1:
			zllm_quantize_row_asmbin_q8_v1(src, enc, k);
			break;
		case ZLLM_WTYPE_ASMBIN_Q8_V2:
			zllm_quantize_row_asmbin_q8_v2(src, enc, k);
			break;
		case ZLLM_WTYPE_ASMBIN_Q4_V4:
			zllm_quantize_row_asmbin_q4_v4(src, enc, k);
			break;
		case ZLLM_WTYPE_Q1_0:
			zllm_quantize_row_q1_0(src, enc, k);
			break;
		case ZLLM_WTYPE_Q2_0:
			zllm_quantize_row_q2_0(src, enc, k);
			break;
		default:
			break;
		}

		if (zllm_dequant_row_f32(wt, enc, dec, k) != 0) {
			graph_log(sh, "[zllm-models] FAIL quant dequant %s", zllm_wtype_name(wt));
			return -EIO;
		}
		float ref_dot = zllm_vec_dot_f32(ZLLM_WTYPE_F32, dec, x, k);
		float got_dot = zllm_vec_dot_f32(wt, enc, x, k);

		if (fabsf(ref_dot - got_dot) > 1e-4f) {
			graph_log(sh, "[zllm-models] FAIL quant dot %s: ref=%.6f got=%.6f",
				  zllm_wtype_name(wt), (double)ref_dot, (double)got_dot);
			return -EIO;
		}
	}

	/* Verify TQ1_0 exact 5-trits base-3 round-trip over all 243 combinations. */
	for (uint32_t q = 0U; q < 243U; ++q) {
		int8_t tr[5], out_tr[5];
		uint32_t tmp = q;

		for (int m = 4; m >= 0; --m) {
			tr[m] = (int8_t)((int)(tmp % 3U) - 1);
			tmp /= 3U;
		}
		uint8_t byte = zllm_tq1_encode_5trits(tr);

		zllm_tq1_decode_5trits(byte, out_tr);
		if (memcmp(tr, out_tr, 5U) != 0) {
			graph_log(sh, "[zllm-models] FAIL TQ1_0 LUT round-trip q=%u", q);
			return -EIO;
		}
	}

	/* Verify FWHT-1024 involution: D(H(H(D*v))) == v. */
	float *fw_in = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 1024U * sizeof(float), 64U);
	float *fw_tmp = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 1024U * sizeof(float), 64U);
	int8_t *fw_sgn = (int8_t *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 1024U, 64U);

	if (!fw_in || !fw_tmp || !fw_sgn) {
		return -ENOMEM;
	}
	for (uint32_t i = 0U; i < 1024U; ++i) {
		fw_in[i] = st_randf(&rng, 1.0f);
		fw_sgn[i] = (st_rng(&rng) & 1U) ? 1 : -1;
	}
	(void)zllm_fwht_1024_f32(fw_tmp, fw_in, fw_sgn, 1024U, false);
	(void)zllm_fwht_1024_f32(fw_tmp, fw_tmp, fw_sgn, 1024U, true);
	for (uint32_t i = 0U; i < 1024U; ++i) {
		if (fabsf(fw_tmp[i] - fw_in[i]) > 1e-4f) {
			graph_log(sh, "[zllm-models] FAIL FWHT-1024 involution idx=%u", i);
			return -EIO;
		}
	}
	graph_log(sh, "[zllm-models] PASS quant (18 formats + 243 TQ1_0 + FWHT-1024)");
	return 0;
}

static uint8_t *build_asmbin_v124_blob(uint32_t ver, uint32_t flags, uint32_t q4_mask,
				       bool untied, uint32_t *rng, size_t *out_bytes)
{
	uint32_t dim = (flags & ZLLM_HDR_FLAG_Q4K) ? 256U : ((flags & ZLLM_HDR_FLAG_Q1) ? 128U : 64U);
	uint32_t hid = dim;
	uint32_t n_heads = 2U;
	uint32_t n_kv = 1U;
	uint32_t hd = dim / n_heads;
	uint32_t vocab = 32U;
	enum zllm_wtype base_q8 = (ver == 1U) ? ZLLM_WTYPE_ASMBIN_Q8_V1 : ZLLM_WTYPE_ASMBIN_Q8_V2;
	enum zllm_wtype emb_wt = (flags & ZLLM_HDR_FLAG_Q1) ? ZLLM_WTYPE_Q1_0
				 : ((flags & ZLLM_HDR_FLAG_Q4_EMBED) ? ZLLM_WTYPE_ASMBIN_Q4_V4 : base_q8);
	enum zllm_wtype q4_wt = (flags & ZLLM_HDR_FLAG_Q4K) ? ZLLM_WTYPE_V4_Q4K : ZLLM_WTYPE_ASMBIN_Q4_V4;
	uint32_t eff_mask = (flags & ZLLM_HDR_FLAG_Q4_LAYERS) ? (q4_mask ? q4_mask : 0x7fU) : 0U;
	enum zllm_wtype pwt[7];

	for (uint32_t i = 0U; i < 7U; ++i) {
		pwt[i] = (flags & ZLLM_HDR_FLAG_Q1) ? ZLLM_WTYPE_Q1_0
			 : ((eff_mask & (1U << i)) ? q4_wt : base_q8);
	}

	uint8_t *buf = (uint8_t *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 1024U * 1024U, 64U);

	if (!buf) {
		return NULL;
	}
	size_t cur = 128U;
	size_t off_emb = cur;

	st_quant_matrix(emb_wt, vocab, dim, rng, 0.4f, buf + cur);
	cur = st_align64(cur + (size_t)vocab * zllm_wtype_row_bytes(emb_wt, dim));

	size_t off_layers = cur;
	size_t lstart = cur;

	for (uint32_t i = 0U; i < dim; ++i) {
		st_wr_f32(buf + cur + i * 4U, 1.0f);
	}
	cur = lstart + st_align64(cur - lstart + dim * 4U);
	if (flags & ZLLM_HDR_FLAG_QK_NORM) {
		for (uint32_t i = 0U; i < hd; ++i) {
			st_wr_f32(buf + cur + i * 4U, 1.0f);
		}
		cur = lstart + st_align64(cur - lstart + hd * 4U);
		for (uint32_t i = 0U; i < hd; ++i) {
			st_wr_f32(buf + cur + i * 4U, 1.0f);
		}
		cur = lstart + st_align64(cur - lstart + hd * 4U);
	}
	for (uint32_t i = 0U; i < dim; ++i) {
		st_wr_f32(buf + cur + i * 4U, 1.0f);
	}
	cur = lstart + st_align64(cur - lstart + dim * 4U);

	st_quant_matrix(pwt[0], dim, dim, rng, 0.2f, buf + cur);
	cur += (size_t)dim * zllm_wtype_row_bytes(pwt[0], dim);
	if (pwt[0] != pwt[1]) {
		cur = lstart + st_align64(cur - lstart);
	}
	st_quant_matrix(pwt[1], hd, dim, rng, 0.2f, buf + cur);
	cur += (size_t)hd * zllm_wtype_row_bytes(pwt[1], dim);
	if (pwt[1] != pwt[2]) {
		cur = lstart + st_align64(cur - lstart);
	}
	st_quant_matrix(pwt[2], hd, dim, rng, 0.2f, buf + cur);
	cur = lstart + st_align64(cur - lstart + (size_t)hd * zllm_wtype_row_bytes(pwt[2], dim));

	st_quant_matrix(pwt[3], dim, dim, rng, 0.2f, buf + cur);
	cur = lstart + st_align64(cur - lstart + (size_t)dim * zllm_wtype_row_bytes(pwt[3], dim));

	st_quant_matrix(pwt[4], hid, dim, rng, 0.2f, buf + cur);
	cur += (size_t)hid * zllm_wtype_row_bytes(pwt[4], dim);
	if (pwt[4] != pwt[5]) {
		cur = lstart + st_align64(cur - lstart);
	}
	st_quant_matrix(pwt[5], hid, dim, rng, 0.2f, buf + cur);
	cur = lstart + st_align64(cur - lstart + (size_t)hid * zllm_wtype_row_bytes(pwt[5], dim));

	st_quant_matrix(pwt[6], dim, hid, rng, 0.2f, buf + cur);
	cur = lstart + st_align64(cur - lstart + (size_t)dim * zllm_wtype_row_bytes(pwt[6], hid));
	size_t layer_stride = cur - lstart;

	size_t off_fn = cur;

	for (uint32_t i = 0U; i < dim; ++i) {
		st_wr_f32(buf + cur + i * 4U, 1.0f);
	}
	cur = st_align64(cur + dim * 4U);

	size_t off_head = 0U;

	if (untied) {
		off_head = cur;
		st_quant_matrix(emb_wt, vocab, dim, rng, 0.4f, buf + cur);
		cur = st_align64(cur + (size_t)vocab * zllm_wtype_row_bytes(emb_wt, dim));
	}

	st_wr_u32(buf + 0U, ZLLM_ASMBIN_MAGIC);
	st_wr_u32(buf + 4U, ver);
	st_wr_u32(buf + 8U, dim);
	st_wr_u32(buf + 12U, hid);
	st_wr_u32(buf + 16U, 1U);
	st_wr_u32(buf + 20U, n_heads);
	st_wr_u32(buf + 24U, n_kv);
	st_wr_u32(buf + 28U, hd);
	st_wr_u32(buf + 32U, vocab);
	st_wr_u32(buf + 36U, 64U);
	st_wr_f32(buf + 40U, 1e-6f);
	st_wr_f32(buf + 44U, 1000000.0f);
	st_wr_u32(buf + 48U, 2U);
	st_wr_u32(buf + 52U, 2U);
	st_wr_u32(buf + 60U, flags);
	st_wr_u64(buf + 72U, off_emb);
	st_wr_u64(buf + 80U, off_layers);
	st_wr_u64(buf + 88U, layer_stride);
	st_wr_u64(buf + 96U, off_fn);
	st_wr_u64(buf + 104U, cur);
	st_wr_u64(buf + 112U, off_head);
	st_wr_u32(buf + 120U, q4_mask);

	*out_bytes = cur;
	return buf;
}

static uint8_t *build_asmbin_v3_blob(bool ternary, uint32_t *rng, size_t *out_bytes)
{
	uint32_t dim = 64U;
	uint32_t hid = 64U;
	uint32_t n_heads = 2U;
	uint32_t n_kv = 1U;
	uint32_t hd = 32U;
	uint32_t lin_hk = 2U;
	uint32_t lin_hv = 2U;
	uint32_t lin_d = 32U;
	uint32_t conv_k = 4U;
	uint32_t conv_dim = 2U * lin_hk * lin_d + lin_hv * lin_d;
	uint32_t vocab = 32U;
	enum zllm_wtype wt = ternary ? ZLLM_WTYPE_Q2_0 : ZLLM_WTYPE_ASMBIN_Q8_V2;
	uint8_t *buf = (uint8_t *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 1024U * 1024U, 64U);

	if (!buf) {
		return NULL;
	}
	size_t off_table = 256U;
	size_t cur = st_align64(off_table + 2U * ZLLM_V3_DESC_STRIDE);
	size_t off_signs = 0U;

	if (ternary) {
		off_signs = cur;
		for (uint32_t i = 0U; i < dim + dim + hid; ++i) {
			buf[cur + i] = (uint8_t)((st_rng(rng) & 1U) ? 1 : -1);
		}
		cur = st_align64(cur + dim + dim + hid);
	}

	size_t off_emb = cur;

	st_quant_matrix(wt, vocab, dim, rng, 0.3f, buf + cur);
	cur = st_align64(cur + (size_t)vocab * zllm_wtype_row_bytes(wt, dim));

	/* Layer 0: Gated DeltaNet (type 1), Layer 1: Gated Full Attn (type 0). */
	for (uint32_t l = 0U; l < 2U; ++l) {
		uint8_t *desc = buf + off_table + (size_t)l * ZLLM_V3_DESC_STRIDE;
		uint32_t ltype = (l == 0U) ? 1U : 0U;

		st_wr_u32(desc, ltype);
		st_wr_u32(desc + 4U, 0U);

		st_wr_u64(desc + 8U + 0U * 8U, cur);
		for (uint32_t i = 0U; i < dim; ++i) {
			st_wr_f32(buf + cur + i * 4U, 1.0f);
		}
		cur = st_align64(cur + dim * 4U);

		st_wr_u64(desc + 8U + 1U * 8U, cur);
		for (uint32_t i = 0U; i < dim; ++i) {
			st_wr_f32(buf + cur + i * 4U, 1.0f);
		}
		cur = st_align64(cur + dim * 4U);

		if (ltype == 1U) {
			uint32_t v_tot = lin_hv * lin_d;

			st_wr_u64(desc + 8U + 2U * 8U, cur);
			st_quant_matrix(wt, conv_dim + v_tot, dim, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)(conv_dim + v_tot) * zllm_wtype_row_bytes(wt, dim));

			st_wr_u64(desc + 8U + 3U * 8U, cur);
			st_quant_matrix(wt, dim, v_tot, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)dim * zllm_wtype_row_bytes(wt, v_tot));

			st_wr_u64(desc + 8U + 6U * 8U, cur);
			st_quant_matrix(ZLLM_WTYPE_F32, conv_k, conv_dim, rng, 0.25f, buf + cur);
			cur = st_align64(cur + (size_t)conv_k * conv_dim * 4U);

			st_wr_u64(desc + 8U + 7U * 8U, cur);
			for (uint32_t i = 0U; i < lin_hv; ++i) {
				st_wr_f32(buf + cur + i * 4U, -0.5f);
			}
			cur = st_align64(cur + lin_hv * 4U);

			st_wr_u64(desc + 8U + 8U * 8U, cur);
			for (uint32_t i = 0U; i < lin_hv; ++i) {
				st_wr_f32(buf + cur + i * 4U, 0.1f);
			}
			cur = st_align64(cur + lin_hv * 4U);

			st_wr_u64(desc + 8U + 9U * 8U, cur);
			for (uint32_t i = 0U; i < lin_d; ++i) {
				st_wr_f32(buf + cur + i * 4U, 1.0f);
			}
			cur = st_align64(cur + lin_d * 4U);

			st_wr_u64(desc + 8U + 10U * 8U, cur);
			st_quant_matrix(ZLLM_WTYPE_F32, lin_hv, dim, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)lin_hv * dim * 4U);

			st_wr_u64(desc + 8U + 11U * 8U, cur);
			st_quant_matrix(ZLLM_WTYPE_F32, lin_hv, dim, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)lin_hv * dim * 4U);
		} else {
			uint32_t qkv_rows = dim + 2U * hd + dim;

			st_wr_u64(desc + 8U + 2U * 8U, cur);
			st_quant_matrix(wt, qkv_rows, dim, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)qkv_rows * zllm_wtype_row_bytes(wt, dim));

			st_wr_u64(desc + 8U + 3U * 8U, cur);
			st_quant_matrix(wt, dim, dim, rng, 0.15f, buf + cur);
			cur = st_align64(cur + (size_t)dim * zllm_wtype_row_bytes(wt, dim));

			st_wr_u64(desc + 8U + 6U * 8U, cur);
			for (uint32_t i = 0U; i < hd; ++i) {
				st_wr_f32(buf + cur + i * 4U, 1.0f);
			}
			cur = st_align64(cur + hd * 4U);

			st_wr_u64(desc + 8U + 7U * 8U, cur);
			for (uint32_t i = 0U; i < hd; ++i) {
				st_wr_f32(buf + cur + i * 4U, 1.0f);
			}
			cur = st_align64(cur + hd * 4U);
		}

		st_wr_u64(desc + 8U + 4U * 8U, cur);
		st_quant_matrix(wt, 2U * hid, dim, rng, 0.15f, buf + cur);
		cur = st_align64(cur + (size_t)(2U * hid) * zllm_wtype_row_bytes(wt, dim));

		st_wr_u64(desc + 8U + 5U * 8U, cur);
		st_quant_matrix(wt, dim, hid, rng, 0.15f, buf + cur);
		cur = st_align64(cur + (size_t)dim * zllm_wtype_row_bytes(wt, hid));
	}

	size_t off_fn = cur;

	for (uint32_t i = 0U; i < dim; ++i) {
		st_wr_f32(buf + cur + i * 4U, 1.0f);
	}
	cur = st_align64(cur + dim * 4U);

	size_t off_head = 0U;

	if (ternary) {
		off_head = cur;
		st_quant_matrix(wt, vocab, dim, rng, 0.3f, buf + cur);
		cur = st_align64(cur + (size_t)vocab * zllm_wtype_row_bytes(wt, dim));
	}

	st_wr_u32(buf + 0U, ZLLM_ASMBIN_MAGIC);
	st_wr_u32(buf + 4U, 3U);
	st_wr_u32(buf + 8U, dim);
	st_wr_u32(buf + 12U, hid);
	st_wr_u32(buf + 16U, 2U);
	st_wr_u32(buf + 20U, n_heads);
	st_wr_u32(buf + 24U, n_kv);
	st_wr_u32(buf + 28U, hd);
	st_wr_u32(buf + 32U, vocab);
	st_wr_u32(buf + 36U, 64U);
	st_wr_f32(buf + 40U, 1e-6f);
	st_wr_f32(buf + 44U, 10000000.0f);
	st_wr_u32(buf + 48U, 2U);
	st_wr_u32(buf + 52U, 2U);
	st_wr_u32(buf + 60U, ternary ? 6U : 7U);
	st_wr_u64(buf + 72U, off_emb);
	st_wr_u64(buf + 96U, off_fn);
	st_wr_u64(buf + 104U, cur);
	st_wr_u64(buf + 112U, off_head);
	st_wr_u64(buf + 128U, off_table);
	st_wr_u64(buf + 136U, 0x1ULL); /* Layer 0 = DeltaNet, Layer 1 = Full Attn */
	st_wr_u32(buf + 144U, lin_hk);
	st_wr_u32(buf + 148U, lin_hv);
	st_wr_u32(buf + 152U, lin_d);
	st_wr_u32(buf + 156U, lin_d);
	st_wr_u32(buf + 160U, conv_k);
	st_wr_u32(buf + 164U, 16U); /* Partial RoPE */
	st_wr_u32(buf + 168U, ternary ? 11U : 3U);
	st_wr_u32(buf + 212U, vocab);
	st_wr_u64(buf + 216U, off_signs);

	*out_bytes = cur;
	return buf;
}

static int test_gguf_dense_arch(const struct shell *sh, const char *arch_str,
				enum zllm_arch exp_arch, uint32_t ggml_wt,
				bool qk_norm, bool is_phi2, bool is_gemma2,
				bool is_minicpm, bool is_mistral, bool is_ternary_gguf,
				bool test_npu, uint32_t *rng)
{
	uint32_t dim = (ggml_wt == ZLLM_GGML_TYPE_TQ1_0 || ggml_wt == ZLLM_GGML_TYPE_Q4_K) ? 256U : 64U;
	uint32_t hid = dim;
	uint32_t n_heads = 2U;
	uint32_t n_kv = 1U;
	uint32_t hd = dim / n_heads;
	uint32_t vocab = 32U;

	char k_blk[48], k_emb[48], k_ff[48], k_nh[48], k_nkv[48], k_kl[48], k_ctx[48], k_eps[48];
	char k_th[48], k_sc1[48], k_sc2[48], k_se[48], k_sd[48], k_sw[48], k_r2[48];

	(void)snprintf(k_blk, sizeof(k_blk), "%s.block_count", arch_str);
	(void)snprintf(k_emb, sizeof(k_emb), "%s.embedding_length", arch_str);
	(void)snprintf(k_ff, sizeof(k_ff), "%s.feed_forward_length", arch_str);
	(void)snprintf(k_nh, sizeof(k_nh), "%s.attention.head_count", arch_str);
	(void)snprintf(k_nkv, sizeof(k_nkv), "%s.attention.head_count_kv", arch_str);
	(void)snprintf(k_kl, sizeof(k_kl), "%s.attention.key_length", arch_str);
	(void)snprintf(k_ctx, sizeof(k_ctx), "%s.context_length", arch_str);
	(void)snprintf(k_eps, sizeof(k_eps), "%s.attention.layer_norm_rms_epsilon", arch_str);
	(void)snprintf(k_th, sizeof(k_th), "%s.rope.freq_base", arch_str);
	(void)snprintf(k_sc1, sizeof(k_sc1), "%s.attn_logit_softcapping", arch_str);
	(void)snprintf(k_sc2, sizeof(k_sc2), "%s.final_logit_softcapping", arch_str);
	(void)snprintf(k_se, sizeof(k_se), "%s.scale_emb", arch_str);
	(void)snprintf(k_sd, sizeof(k_sd), "%s.scale_depth", arch_str);
	(void)snprintf(k_sw, sizeof(k_sw), "%s.attention.sliding_window", arch_str);
	(void)snprintf(k_r2, sizeof(k_r2), "%s.ffn.relu2", arch_str);

	struct st_gguf_kv_item kvs[20];
	uint32_t nk = 0U;

	kvs[nk++] = (struct st_gguf_kv_item){ "general.architecture", ZLLM_GGUF_TYPE_STRING, 0U, 0.0f, arch_str, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_blk, ZLLM_GGUF_TYPE_UINT32, 1U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_emb, ZLLM_GGUF_TYPE_UINT32, dim, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_ff, ZLLM_GGUF_TYPE_UINT32, hid, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_nh, ZLLM_GGUF_TYPE_UINT32, n_heads, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_nkv, ZLLM_GGUF_TYPE_UINT32, n_kv, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_kl, ZLLM_GGUF_TYPE_UINT32, hd, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_ctx, ZLLM_GGUF_TYPE_UINT32, 64U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_eps, ZLLM_GGUF_TYPE_FLOAT32, 0U, 1e-6f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ k_th, ZLLM_GGUF_TYPE_FLOAT32, 0U, 10000.0f, NULL, NULL, NULL, 0U };
	if (is_gemma2) {
		kvs[nk++] = (struct st_gguf_kv_item){ k_sc1, ZLLM_GGUF_TYPE_FLOAT32, 0U, 50.0f, NULL, NULL, NULL, 0U };
		kvs[nk++] = (struct st_gguf_kv_item){ k_sc2, ZLLM_GGUF_TYPE_FLOAT32, 0U, 30.0f, NULL, NULL, NULL, 0U };
	}
	if (is_minicpm) {
		kvs[nk++] = (struct st_gguf_kv_item){ k_se, ZLLM_GGUF_TYPE_FLOAT32, 0U, 4.0f, NULL, NULL, NULL, 0U };
		kvs[nk++] = (struct st_gguf_kv_item){ k_sd, ZLLM_GGUF_TYPE_FLOAT32, 0U, 1.4f, NULL, NULL, NULL, 0U };
	}
	if (is_mistral) {
		kvs[nk++] = (struct st_gguf_kv_item){ k_sw, ZLLM_GGUF_TYPE_UINT32, 4U, 0.0f, NULL, NULL, NULL, 0U };
	}
	if (is_ternary_gguf) {
		kvs[nk++] = (struct st_gguf_kv_item){ k_r2, ZLLM_GGUF_TYPE_UINT32, 1U, 0.0f, NULL, NULL, NULL, 0U };
	}

	struct st_gguf_tensor_item ts[24];
	uint32_t nt = 0U;

	add_t(ts, &nt, "token_embd.weight", dim, vocab, 0U, ggml_wt, 0.35f, false, false);
	add_t(ts, &nt, "output_norm.weight", dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	add_t(ts, &nt, "blk.0.attn_norm.weight", dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	add_t(ts, &nt, "blk.0.ffn_norm.weight", dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	add_t(ts, &nt, "blk.0.attn_q.weight", dim, dim, 0U, ggml_wt, 0.2f, false, false);
	add_t(ts, &nt, "blk.0.attn_k.weight", dim, hd, 0U, ggml_wt, 0.2f, false, false);
	add_t(ts, &nt, "blk.0.attn_v.weight", dim, hd, 0U, ggml_wt, 0.2f, false, false);
	add_t(ts, &nt, "blk.0.attn_output.weight", dim, dim, 0U, ggml_wt, 0.2f, false, false);
	if (qk_norm) {
		add_t(ts, &nt, "blk.0.attn_q_norm.weight", hd, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
		add_t(ts, &nt, "blk.0.attn_k_norm.weight", hd, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	}
	if (is_phi2) {
		add_t(ts, &nt, "blk.0.attn_norm.bias", dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.05f, false, false);
		add_t(ts, &nt, "blk.0.ffn_up.weight", dim, hid, 0U, ggml_wt, 0.2f, false, false);
		add_t(ts, &nt, "blk.0.ffn_up.bias", hid, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.05f, false, false);
	} else {
		add_t(ts, &nt, "blk.0.ffn_gate.weight", dim, hid, 0U, ggml_wt, 0.2f, false, false);
		add_t(ts, &nt, "blk.0.ffn_up.weight", dim, hid, 0U, ggml_wt, 0.2f, false, false);
	}
	add_t(ts, &nt, "blk.0.ffn_down.weight", hid, dim, 0U, ggml_wt, 0.2f, false, false);

	size_t blob_bytes = 0U;
	uint8_t *blob = st_build_gguf_blob(kvs, nk, ts, nt, rng, &blob_bytes);

	if (!blob) {
		return -ENOMEM;
	}
	char label[64];

	(void)snprintf(label, sizeof(label), "gguf-%s", arch_str);
	return verify_model_run(sh, label, blob, blob_bytes,
				ZLLM_MODEL_FMT_GGUF_V3, exp_arch, test_npu);
}

static int test_gguf_qwen4_hc_ple_moe(const struct shell *sh, bool test_npu, uint32_t *rng)
{
	const uint32_t dim = 32U;
	const uint32_t hc = 4U;
	const uint32_t hc_lr = 16U;
	const uint32_t n_heads = 2U;
	const uint32_t n_kv = 1U;
	const uint32_t hd = 16U;
	const uint32_t vocab = 32U;
	const uint32_t n_exp = 4U;
	const uint32_t top_k = 2U;
	const uint32_t exp_ff = 32U;
	const uint32_t lin_hk = 2U;
	const uint32_t lin_hv = 2U;
	const uint32_t lin_d = 16U;
	const uint32_t conv_k = 4U;
	const uint32_t conv_dim = 2U * lin_hk * lin_d + lin_hv * lin_d;
	static const uint32_t rec_layers[2] = { 1U, 0U };
	static const uint32_t ple_layers[1] = { 1U };
	static const uint64_t ple_mult[3] = { 11400714819323198485ULL, 14029467366897019727ULL, 1609587929392839161ULL };
	static const uint64_t ple_off[4] = { 0ULL, 8ULL, 16ULL, 24ULL };
	static const uint64_t ple_voc[4] = { 8ULL, 8ULL, 8ULL, 8ULL };

	struct st_gguf_kv_item kvs[28];
	uint32_t nk = 0U;

	kvs[nk++] = (struct st_gguf_kv_item){ "general.architecture", ZLLM_GGUF_TYPE_STRING, 0U, 0.0f, "qwen4exp", NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.block_count", ZLLM_GGUF_TYPE_UINT32, 2U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.embedding_length", ZLLM_GGUF_TYPE_UINT32, dim, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.attention.head_count", ZLLM_GGUF_TYPE_UINT32, n_heads, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.attention.head_count_kv", ZLLM_GGUF_TYPE_UINT32, n_kv, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.attention.key_length", ZLLM_GGUF_TYPE_UINT32, hd, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.rope.dimension_count", ZLLM_GGUF_TYPE_UINT32, 8U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.rope.freq_base", ZLLM_GGUF_TYPE_FLOAT32, 0U, 1000000.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.attention.layer_norm_rms_epsilon", ZLLM_GGUF_TYPE_FLOAT32, 0U, 1e-6f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.context_length", ZLLM_GGUF_TYPE_UINT32, 64U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.expert_count", ZLLM_GGUF_TYPE_UINT32, n_exp, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.expert_used_count", ZLLM_GGUF_TYPE_UINT32, top_k, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.expert_feed_forward_length", ZLLM_GGUF_TYPE_UINT32, exp_ff, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.hyper_connection.count", ZLLM_GGUF_TYPE_UINT32, hc, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.hyper_connection.low_rank", ZLLM_GGUF_TYPE_UINT32, hc_lr, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ssm.state_size", ZLLM_GGUF_TYPE_UINT32, lin_d, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ssm.group_count", ZLLM_GGUF_TYPE_UINT32, lin_hk, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ssm.time_step_rank", ZLLM_GGUF_TYPE_UINT32, lin_hv, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ssm.conv_kernel", ZLLM_GGUF_TYPE_UINT32, conv_k, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.attention.recurrent_layers", ZLLM_GGUF_TYPE_ARRAY, 0U, 0.0f, NULL, rec_layers, NULL, 2U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.layers", ZLLM_GGUF_TYPE_ARRAY, 0U, 0.0f, NULL, ple_layers, NULL, 1U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.ngram_size", ZLLM_GGUF_TYPE_UINT32, 3U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.heads_per_ngram", ZLLM_GGUF_TYPE_UINT32, 2U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.eos_token_id", ZLLM_GGUF_TYPE_UINT32, 2U, 0.0f, NULL, NULL, NULL, 0U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.layer_multipliers", ZLLM_GGUF_TYPE_ARRAY, 0U, 0.0f, NULL, NULL, ple_mult, 3U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.head_offsets", ZLLM_GGUF_TYPE_ARRAY, 0U, 0.0f, NULL, NULL, ple_off, 4U };
	kvs[nk++] = (struct st_gguf_kv_item){ "qwen4exp.ple.head_vocab_sizes", ZLLM_GGUF_TYPE_ARRAY, 0U, 0.0f, NULL, NULL, ple_voc, 4U };

	struct st_gguf_tensor_item ts[64];
	uint32_t nt = 0U;

	add_t(ts, &nt, "token_embd.weight", dim, vocab, 0U, ZLLM_GGML_TYPE_Q8_0, 0.3f, false, false);
	add_t(ts, &nt, "output_hc.norm.weight", hc * dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	add_t(ts, &nt, "output_hc.down.weight", hc * dim, hc_lr, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);
	add_t(ts, &nt, "output_hc.up.weight", hc_lr, hc * dim, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);

	/* PLE table (4 heads x 32 dims = 128 emb dim). */
	add_t(ts, &nt, "per_layer_token_embd.weight", 32U, 32U, 0U, ZLLM_GGML_TYPE_IQ4_NL, 0.25f, false, false);
	add_t(ts, &nt, "blk.1.ple_key.weight", 128U, hc * dim, 0U, ZLLM_GGML_TYPE_BF16, 0.15f, false, false);
	add_t(ts, &nt, "blk.1.ple_value.weight", 128U, dim, 0U, ZLLM_GGML_TYPE_BF16, 0.15f, false, false);
	add_t(ts, &nt, "blk.1.ple_norm_key.weight", hc * dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
	add_t(ts, &nt, "blk.1.ple_norm_query.weight", hc * dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);

	for (uint32_t l = 0U; l < 2U; ++l) {
		char nbuf[64];

		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_hc.norm.weight", l);
		add_t(ts, &nt, nbuf, hc * dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_hc.down_inject.weight", l);
		add_t(ts, &nt, nbuf, hc * dim, hc_lr + hc, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_hc.up.weight", l);
		add_t(ts, &nt, nbuf, hc_lr, hc * dim, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);

		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_hc.norm.weight", l);
		add_t(ts, &nt, nbuf, hc * dim, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_hc.down_inject.weight", l);
		add_t(ts, &nt, nbuf, hc * dim, hc_lr + hc, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_hc.up.weight", l);
		add_t(ts, &nt, nbuf, hc_lr, hc * dim, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);

		if (l == 0U) {
			add_t(ts, &nt, "blk.0.attn_qkv.weight", dim, conv_dim, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.0.attn_gate.weight", dim, lin_hv * lin_d, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.0.ssm_out.weight", lin_hv * lin_d, dim, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.0.ssm_conv1d.weight", conv_k, conv_dim, 0U, ZLLM_GGML_TYPE_F32, 0.2f, false, false);
			add_t(ts, &nt, "blk.0.ssm_a", lin_hv, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, false, true);
			add_t(ts, &nt, "blk.0.ssm_dt.bias", lin_hv, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.1f, false, false);
			add_t(ts, &nt, "blk.0.ssm_norm.weight", lin_d, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
			add_t(ts, &nt, "blk.0.ssm_beta.weight", dim, lin_hv, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);
			add_t(ts, &nt, "blk.0.ssm_alpha.weight", dim, lin_hv, 0U, ZLLM_GGML_TYPE_F32, 0.15f, false, false);
		} else {
			add_t(ts, &nt, "blk.1.attn_q.weight", dim, 2U * dim, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.1.attn_k.weight", dim, hd, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.1.attn_v.weight", dim, hd, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.1.attn_output.weight", dim, dim, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
			add_t(ts, &nt, "blk.1.attn_q_norm.weight", hd, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
			add_t(ts, &nt, "blk.1.attn_k_norm.weight", hd, 0U, 0U, ZLLM_GGML_TYPE_F32, 0.0f, true, false);
		}

		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_gate_inp.weight", l);
		add_t(ts, &nt, nbuf, dim, n_exp, 0U, ZLLM_GGML_TYPE_F32, 0.25f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_gate_inp_shexp.weight", l);
		add_t(ts, &nt, nbuf, dim, 1U, 0U, ZLLM_GGML_TYPE_F32, 0.2f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_gate_exps.weight", l);
		add_t(ts, &nt, nbuf, dim, exp_ff, n_exp, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_up_exps.weight", l);
		add_t(ts, &nt, nbuf, dim, exp_ff, n_exp, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_down_exps.weight", l);
		add_t(ts, &nt, nbuf, exp_ff, dim, n_exp, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_gate_shexp.weight", l);
		add_t(ts, &nt, nbuf, dim, exp_ff, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_up_shexp.weight", l);
		add_t(ts, &nt, nbuf, dim, exp_ff, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
		(void)snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_down_shexp.weight", l);
		add_t(ts, &nt, nbuf, exp_ff, dim, 0U, ZLLM_GGML_TYPE_Q8_0, 0.15f, false, false);
	}

	size_t blob_bytes = 0U;
	uint8_t *blob = st_build_gguf_blob(kvs, nk, ts, nt, rng, &blob_bytes);

	if (!blob) {
		return -ENOMEM;
	}
	return verify_model_run(sh, "gguf-qwen4-hc-ple-moe", blob, blob_bytes,
				ZLLM_MODEL_FMT_GGUF_V3, ZLLM_ARCH_QWEN4, test_npu);
}

int zllm_models_selftest(const struct shell *sh, bool test_npu)
{
	int rc = zllm_arena_init_default();

	if (rc != 0) {
		return rc;
	}
	size_t base_mark = zllm_arena_model_mark();
	uint32_t rng = 0x51a7c3d9U;

	/* 1. Verify all 18 quantization formats, TQ1_0 LUT, and FWHT-1024. */
	rc = test_all_quant_and_fwht(sh);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	/* 2. .asmbin v1 (FP32 Q8_0) & v2 (FP16 Q8_0). */
	size_t bsz = 0U;
	uint8_t *blob = build_asmbin_v124_blob(1U, ZLLM_HDR_FLAG_TIED_EMB | ZLLM_HDR_FLAG_QK_NORM,
					       0U, false, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v1-qwen3", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V1, ZLLM_ARCH_QWEN3, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	blob = build_asmbin_v124_blob(2U, ZLLM_HDR_FLAG_TIED_EMB | ZLLM_HDR_FLAG_QK_NORM |
				      ZLLM_HDR_FLAG_FP16_SCALES, 0U, false, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v2-qwen3", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V2, ZLLM_ARCH_QWEN3, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	/* 3. .asmbin v4 (Q4_0 mixed mask + V4_Q4K + Q1_0 untied). */
	blob = build_asmbin_v124_blob(4U, ZLLM_HDR_FLAG_QK_NORM | ZLLM_HDR_FLAG_FP16_SCALES |
				      ZLLM_HDR_FLAG_Q4_LAYERS | ZLLM_HDR_FLAG_Q4K,
				      0x7fU, true, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v4-q4k-untied", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V4, ZLLM_ARCH_QWEN3, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	blob = build_asmbin_v124_blob(4U, ZLLM_HDR_FLAG_QK_NORM | ZLLM_HDR_FLAG_FP16_SCALES |
				      ZLLM_HDR_FLAG_Q1, 0U, true, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v4-q1-bonsai", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V4, ZLLM_ARCH_TERNARY, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	/* 4. .asmbin v3: Qwen3.5 Hybrid (DeltaNet + Gated Full Attn) & Prism Ternary Q2_0 + FWHT. */
	blob = build_asmbin_v3_blob(false, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v3-qwen35", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V3, ZLLM_ARCH_QWEN35, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	blob = build_asmbin_v3_blob(true, &rng, &bsz);
	if (!blob) {
		return -ENOMEM;
	}
	rc = verify_model_run(sh, "asmbin-v3-ternary-fwht", blob, bsz,
			      ZLLM_MODEL_FMT_ASMBIN_V3, ZLLM_ARCH_TERNARY, test_npu);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	/* 5. GGUF v3: Qwen3, Llama, Mistral, Gemma2, MiniCPM, Phi2, BitNet TQ1_0, Qwen4 HC+PLE+MoE. */
	struct {
		const char    *arch_str;
		enum zllm_arch arch;
		uint32_t       ggml_wt;
		bool           qk, phi2, gemma2, minicpm, mistral, tern;
	} gguf_cases[] = {
		{ "qwen3",   ZLLM_ARCH_QWEN3,   ZLLM_GGML_TYPE_Q8_0,  true,  false, false, false, false, false },
		{ "llama",   ZLLM_ARCH_LLAMA,   ZLLM_GGML_TYPE_Q4_K,  false, false, false, false, false, false },
		{ "mistral", ZLLM_ARCH_MISTRAL, ZLLM_GGML_TYPE_Q4_0,  false, false, false, false, true,  false },
		{ "gemma2",  ZLLM_ARCH_GEMMA,   ZLLM_GGML_TYPE_Q8_0,  false, false, true,  false, false, false },
		{ "minicpm", ZLLM_ARCH_MINICPM, ZLLM_GGML_TYPE_F16,   false, false, false, true,  false, false },
		{ "phi2",    ZLLM_ARCH_PHI,     ZLLM_GGML_TYPE_BF16,  false, true,  false, false, false, false },
		{ "bitnet",  ZLLM_ARCH_TERNARY, ZLLM_GGML_TYPE_TQ1_0, false, false, false, false, false, true  },
	};

	for (size_t i = 0U; i < sizeof(gguf_cases) / sizeof(gguf_cases[0]); ++i) {
		rc = test_gguf_dense_arch(sh, gguf_cases[i].arch_str, gguf_cases[i].arch,
					  gguf_cases[i].ggml_wt, gguf_cases[i].qk,
					  gguf_cases[i].phi2, gguf_cases[i].gemma2,
					  gguf_cases[i].minicpm, gguf_cases[i].mistral,
					  gguf_cases[i].tern, test_npu, &rng);
		zllm_arena_model_rewind(base_mark);
		if (rc != 0) {
			return rc;
		}
	}

	rc = test_gguf_qwen4_hc_ple_moe(sh, test_npu, &rng);
	zllm_arena_model_rewind(base_mark);
	if (rc != 0) {
		return rc;
	}

	graph_log(sh, "[zllm-models] ALL 15 MULTI-MODEL & QUANTIZATION TESTS PASSED");
	return 0;
}

static uint64_t bench_now_us(void)
{
#ifdef __ZEPHYR__
	return k_cyc_to_us_floor64(k_cycle_get_64());
#else
	return 0ULL;
#endif
}

static double bench_median_us(uint64_t *samples, uint32_t n)
{
	for (uint32_t i = 1U; i < n; ++i) {
		uint64_t v = samples[i];
		uint32_t j = i;

		while (j > 0U && samples[j - 1U] > v) {
			samples[j] = samples[j - 1U];
			j--;
		}
		samples[j] = v;
	}
	return (double)samples[n / 2U];
}

int zllm_models_bench(const struct shell *sh, bool test_npu)
{
	if (!zllm_arena_zone_base(ZLLM_ARENA_MODEL)) {
		if (zllm_arena_init_default() != 0) {
			return -ENOMEM;
		}
	}

	size_t mark = zllm_arena_model_mark();
	const uint32_t n = 1024U;
	const uint32_t k = 1024U;
	const uint32_t iters = 15U;
	uint64_t samples[15];
	float *x = (float *)zllm_arena_alloc(ZLLM_ARENA_MODEL, (size_t)k * sizeof(float), 64U);
	float *out = (float *)zllm_arena_alloc(ZLLM_ARENA_MODEL, (size_t)n * sizeof(float), 64U);
	float *tmp = (float *)zllm_arena_alloc(ZLLM_ARENA_MODEL, (size_t)k * sizeof(float), 64U);

	if (!x || !out || !tmp) {
		zllm_arena_model_rewind(mark);
		return -ENOMEM;
	}

	uint32_t rng = 0x13572468U;

	for (uint32_t i = 0U; i < k; ++i) {
		x[i] = st_randf(&rng, 0.5f);
	}

	static const enum zllm_wtype bench_wts[] = {
		ZLLM_WTYPE_Q8_0,
		ZLLM_WTYPE_Q4_0,
		ZLLM_WTYPE_Q4_K,
		ZLLM_WTYPE_Q6_K,
		ZLLM_WTYPE_TQ2_0,
		ZLLM_WTYPE_Q1_0,
		ZLLM_WTYPE_F16,
	};

	graph_log(sh, "[zllm-bench] cpu=%s dims=%ux%u median_of=%u",
		  zllm_cpu_backend_name(), n, k, iters);

	for (size_t wi = 0U; wi < sizeof(bench_wts) / sizeof(bench_wts[0]); ++wi) {
		enum zllm_wtype wt = bench_wts[wi];
		size_t stride = zllm_wtype_row_bytes(wt, k);
		size_t wmark = zllm_arena_model_mark();
		uint8_t *wbuf = (uint8_t *)zllm_arena_alloc(ZLLM_ARENA_MODEL,
							    (size_t)n * stride, 64U);
		if (!wbuf) {
			continue;
		}
		st_quant_matrix(wt, n, k, &rng, 0.25f, wbuf);

		/* Warmup + per-iteration median CPU SIMD GEMV */
		(void)zllm_gemv_cpu_f32(wt, wbuf, n, k, stride, x, out, false);
		for (uint32_t it = 0U; it < iters; ++it) {
			uint64_t t0 = bench_now_us();

			(void)zllm_gemv_cpu_f32(wt, wbuf, n, k, stride, x, out, false);
			samples[it] = bench_now_us() - t0;
		}
		double us_per = bench_median_us(samples, iters);
		double gops = (us_per > 0.0) ? ((2.0 * (double)n * (double)k) / (us_per * 1e3)) : 0.0;

		if (test_npu && zllm_ops_rknpu_available()) {
			struct zllm_tensor tw;

			memset(&tw, 0, sizeof(tw));
			tw.data = wbuf;
			tw.wtype = wt;
			tw.n = n;
			tw.k = k;
			tw.row_stride = stride;
			tw.byte_size = (size_t)n * stride;

			/* Warmup (populates Zone-B NPU weight cache) */
			int nrc = zllm_ops_linear_f32(ZLLM_BACKEND_RKNPU, &tw, NULL,
						      x, k, out, n, 1U, false);
			if (nrc == 0) {
				for (uint32_t it = 0U; it < iters; ++it) {
					uint64_t nt0 = bench_now_us();

					(void)zllm_ops_linear_f32(ZLLM_BACKEND_RKNPU, &tw, NULL,
								  x, k, out, n, 1U, false);
					samples[it] = bench_now_us() - nt0;
				}
				double nus = bench_median_us(samples, iters);

				graph_log(sh, "[zllm-bench] %-12s CPU=%.1f us (%.2f GOPS) | "
					  "RKNPU(cached)=%.1f us (hits=%llu)",
					  zllm_wtype_name(wt), us_per, gops, nus,
					  (unsigned long long)zllm_rknpu_cache_hits());
				zllm_rknpu_cache_reset();
				zllm_arena_model_rewind(wmark);
				continue;
			}
		}

		graph_log(sh, "[zllm-bench] %-12s CPU=%.1f us (%.2f GOPS)",
			  zllm_wtype_name(wt), us_per, gops);
		zllm_arena_model_rewind(wmark);
	}

	/* Qwen3.5 DeltaNet 2-pass state kernel (128x128) & Prism FWHT-1024 */
	size_t dmark = zllm_arena_model_mark();
	float *dn_s = (float *)zllm_arena_zalloc(ZLLM_ARENA_MODEL, 128U * 128U * sizeof(float), 64U);

	if (dn_s) {
		float kv_t[128];
		float dl_t[128];
		float oo_t[128];

		for (uint32_t i = 0U; i < 128U; ++i) {
			dl_t[i] = x[i] * 0.1f;
		}
		uint64_t t0 = bench_now_us();

		for (uint32_t it = 0U; it < 64U; ++it) {
			zllm_cpu_deltanet_pass1(dn_s, x, 0.95f, kv_t, 128U, 128U);
			zllm_cpu_deltanet_pass2(dn_s, x, dl_t, x + 128U, oo_t, 128U, 128U);
		}
		uint64_t dt_dn = bench_now_us() - t0;

		t0 = bench_now_us();
		for (uint32_t it = 0U; it < 64U; ++it) {
			(void)zllm_fwht_1024_f32(tmp, x, NULL, 1024U, false);
		}
		uint64_t dt_fwht = bench_now_us() - t0;

		graph_log(sh, "[zllm-bench] DeltaNet(128x128)=%.1f us/head | FWHT-1024=%.1f us",
			  (double)dt_dn / 64.0, (double)dt_fwht / 64.0);
	}
	zllm_arena_model_rewind(dmark);
	zllm_arena_model_rewind(mark);
	return 0;
}
