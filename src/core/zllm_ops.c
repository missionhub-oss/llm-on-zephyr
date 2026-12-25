/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_ops.h"

#include <errno.h>
#include <math.h>
#include <string.h>

#include "cpu_ops.h"
#include "llm_engine.h"
#include "rknpu_ops.h"
#include "zllm_arena.h"
#include "zllm_quant.h"

static inline float sigmoid_f32(float x)
{
	if (x >= 0.0f) {
		return 1.0f / (1.0f + expf(-x));
	}
	float e = expf(x);

	return e / (1.0f + e);
}

static inline float silu_f32(float x)
{
	return x * sigmoid_f32(x);
}

static inline float softplus_f32(float x)
{
	if (x > 20.0f) {
		return x;
	}
	return log1pf(expf(x));
}

static inline float gelu_tanh_f32(float x)
{
	const float k = 0.7978845608f; /* sqrt(2 / pi) */

	return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

static float read_tensor_elem_f32(const struct zllm_tensor *t, uint32_t idx)
{
	if (!t || !t->data) {
		return 0.0f;
	}
	const uint8_t *p = (const uint8_t *)t->data;

	switch (t->wtype) {
	case ZLLM_WTYPE_F32: {
		float v;

		memcpy(&v, p + (size_t)idx * 4U, sizeof(v));
		return v;
	}
	case ZLLM_WTYPE_F16: {
		uint16_t h = (uint16_t)((uint16_t)p[(size_t)idx * 2U] |
					((uint16_t)p[(size_t)idx * 2U + 1U] << 8));

		return zllm_f16_to_f32(h);
	}
	case ZLLM_WTYPE_BF16: {
		uint16_t b = (uint16_t)((uint16_t)p[(size_t)idx * 2U] |
					((uint16_t)p[(size_t)idx * 2U + 1U] << 8));

		return zllm_bf16_to_f32(b);
	}
	default:
		return 0.0f;
	}
}

bool zllm_ops_rknpu_available(void)
{
	return zllm_rknpu_ops_available();
}

int zllm_ops_linear_f32(enum zllm_backend backend,
			const struct zllm_tensor *w,
			const struct zllm_tensor *bias,
			const float *x, uint32_t ldx,
			float *out, uint32_t ldo,
			uint32_t m, bool add_residual)
{
	if (!w || !w->data || !x || !out || m == 0U || w->k == 0U || w->n == 0U) {
		return -EINVAL;
	}

	int rc = -ENOTSUP;

	if (backend != ZLLM_BACKEND_CPU && zllm_rknpu_ops_available()) {
		/*
		 * Model-aware hybrid routing: in AUTO mode, keep tiny projections
		 * (Qwen3.5 W_a/W_b, MoE routers, Qwen4 HC low-rank gates) on CPU SIMD
		 * to avoid NPU dispatch overhead while offloading large dense GEMMs.
		 */
		bool above_thresh = (backend == ZLLM_BACKEND_RKNPU) ||
				    (w->k >= 64U && w->n >= 64U);

		if (above_thresh) {
			rc = zllm_rknpu_linear_exec(w, x, ldx, out, ldo, m, add_residual);
		}
	}

	if (rc != 0) {
		rc = zllm_gemm_cpu_f32(w->wtype, w->data, w->n, w->k, w->row_stride,
				       x, ldx, out, ldo, m, add_residual);
		if (rc != 0) {
			return rc;
		}
	}

	if (bias && bias->data) {
		for (uint32_t r = 0U; r < m; ++r) {
			float *row = out + (size_t)r * ldo;

			for (uint32_t c = 0U; c < w->n; ++c) {
				row[c] += read_tensor_elem_f32(bias, c);
			}
		}
	}
	return 0;
}

int zllm_ops_rmsnorm(enum zllm_norm_kind kind, float *out, const float *x,
		     const struct zllm_tensor *w, const struct zllm_tensor *bias,
		     uint32_t dim, float eps)
{
	if (!out || !x || dim == 0U) {
		return -EINVAL;
	}

	if (kind == ZLLM_NORM_LAYERNORM) {
		double mean = 0.0;

		for (uint32_t i = 0U; i < dim; ++i) {
			mean += (double)x[i];
		}
		mean /= (double)dim;

		double var = 0.0;

		for (uint32_t i = 0U; i < dim; ++i) {
			double d = (double)x[i] - mean;

			var += d * d;
		}
		var /= (double)dim;
		float inv_std = (float)(1.0 / sqrt(var + (double)eps));

		for (uint32_t i = 0U; i < dim; ++i) {
			float wn = (w && w->data) ? read_tensor_elem_f32(w, i) : 1.0f;
			float bn = (bias && bias->data) ? read_tensor_elem_f32(bias, i) : 0.0f;

			out[i] = ((x[i] - (float)mean) * inv_std) * wn + bn;
		}
		return 0;
	}

	double ss = zllm_cpu_sum_sq_f32(x, dim);
	float scale = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
	bool add_one = (kind == ZLLM_NORM_RMS_1PW);

	if (!w || !w->data) {
		zllm_cpu_rmsnorm_scale_f32(out, x, NULL, scale, false, dim);
		return 0;
	}
	if (w->wtype == ZLLM_WTYPE_F32) {
		zllm_cpu_rmsnorm_scale_f32(out, x, (const float *)w->data, scale, add_one, dim);
		return 0;
	}
	for (uint32_t j = 0U; j < dim; ++j) {
		float wn = read_tensor_elem_f32(w, j);
		float mult = add_one ? (1.0f + wn) : wn;

		out[j] = x[j] * scale * mult;
	}
	return 0;
}

void zllm_ops_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t rot_dim,
		   uint32_t pos, float theta, enum zllm_rope_kind kind,
		   const float *rope_freqs)
{
	if (!vec || n_heads == 0U || head_dim == 0U || rot_dim < 2U) {
		return;
	}
	if (rot_dim > head_dim) {
		rot_dim = head_dim;
	}
	uint32_t half = rot_dim / 2U;
	double log_theta = log((double)theta);

	for (uint32_t i = 0U; i < half; ++i) {
		double inv_freq = exp(-((double)(2U * i) / (double)rot_dim) * log_theta);

		if (rope_freqs && rope_freqs[i] != 0.0f) {
			inv_freq /= (double)rope_freqs[i];
		}
		double angle = (double)pos * inv_freq;
		float c = (float)cos(angle);
		float s = (float)sin(angle);

		for (uint32_t h = 0U; h < n_heads; ++h) {
			float *vh = vec + (size_t)h * head_dim;
			uint32_t i0, i1;

			if (kind == ZLLM_ROPE_INTERLEAVED) {
				i0 = 2U * i;
				i1 = 2U * i + 1U;
			} else {
				i0 = i;
				i1 = i + half;
			}
			float x0 = vh[i0];
			float x1 = vh[i1];

			vh[i0] = x0 * c - x1 * s;
			vh[i1] = x0 * s + x1 * c;
		}
	}
}

void zllm_ops_swiglu(float *out, const float *gate, const float *up, uint32_t n)
{
	zllm_cpu_silu_mul_to(out, gate, up, n);
}

void zllm_ops_geglu(float *out, const float *gate, const float *up, uint32_t n)
{
	for (uint32_t i = 0U; i < n; ++i) {
		out[i] = gelu_tanh_f32(gate[i]) * up[i];
	}
}

void zllm_ops_relu2_glu(float *out, const float *gate, const float *up, uint32_t n)
{
	zllm_cpu_relu2_glu_to(out, gate, up, n);
}

void zllm_ops_gelu_inplace(float *x, uint32_t n)
{
	for (uint32_t i = 0U; i < n; ++i) {
		x[i] = gelu_tanh_f32(x[i]);
	}
}

struct deltanet_head_ctx {
	const struct zllm_layer *ld;
	uint32_t                 n_k_heads;
	uint32_t                 n_v_heads;
	uint32_t                 k_dim;
	uint32_t                 v_dim;
	bool                     v_grouped;
	float                    eps;
	const float             *q_base;
	const float             *k_base;
	const float             *v_base;
	const float             *z;
	const float             *a;
	const float             *b;
	float                   *s_state;
	float                   *out_o;
};

static void deltanet_heads_work(void *arg, uint32_t h0, uint32_t h1)
{
	const struct deltanet_head_ctx *c = (const struct deltanet_head_ctx *)arg;
	float kv_tmp[512];
	float delta_tmp[512];

	for (uint32_t h = h0; h < h1; ++h) {
		uint32_t kh_idx = c->v_grouped ? (h % c->n_k_heads)
					       : ((h * c->n_k_heads) / c->n_v_heads);
		const float *qh = c->q_base + (size_t)kh_idx * c->k_dim;
		const float *kh = c->k_base + (size_t)kh_idx * c->k_dim;
		const float *vh = c->v_base + (size_t)h * c->v_dim;
		const float *zh = c->z + (size_t)h * c->v_dim;
		float *sh = c->s_state + (size_t)h * c->k_dim * c->v_dim;
		float *oh = c->out_o + (size_t)h * c->v_dim;

		float a_raw = read_tensor_elem_f32(&c->ld->ssm_a, h);
		float neg_exp_a = c->ld->ssm_a_is_log ? (float)(-exp((double)a_raw)) : a_raw;
		float dt_b = read_tensor_elem_f32(&c->ld->ssm_dt_bias, h);
		float g = neg_exp_a * softplus_f32(c->a[h] + dt_b);
		float decay = expf(g);
		float beta = sigmoid_f32(c->b[h]);

		/* Pass 1 (SIMD): S_h *= decay; kv = S_h^T @ k_kh */
		zllm_cpu_deltanet_pass1(sh, kh, decay, kv_tmp, c->k_dim, c->v_dim);

		for (uint32_t j = 0U; j < c->v_dim; ++j) {
			delta_tmp[j] = (vh[j] - kv_tmp[j]) * beta;
		}

		/* Pass 2 (SIMD): S_h += outer(k_kh, delta); o_h = S_h^T @ q_kh */
		zllm_cpu_deltanet_pass2(sh, kh, delta_tmp, qh, oh, c->k_dim, c->v_dim);

		/* Step 4: Plain per-head RMSNorm (NOT 1+w) multiplied by silu(z_h). */
		double ss = zllm_cpu_sum_sq_f32(oh, c->v_dim);
		float inv_rms = (float)(1.0 / sqrt(ss / (double)c->v_dim + (double)c->eps));

		for (uint32_t j = 0U; j < c->v_dim; ++j) {
			float gw = (c->ld->ssm_norm.data)
				   ? read_tensor_elem_f32(&c->ld->ssm_norm, j) : 1.0f;

			oh[j] = oh[j] * inv_rms * gw * silu_f32(zh[j]);
		}
	}
}

int zllm_ops_deltanet_step(const struct zllm_layer *ld,
			   uint32_t n_k_heads, uint32_t n_v_heads,
			   uint32_t k_dim, uint32_t v_dim,
			   uint32_t conv_k, bool v_grouped, float eps,
			   float *qkv, const float *z,
			   const float *a, const float *b,
			   float *conv_state, float *s_state,
			   float *out_o)
{
	if (!ld || !qkv || !z || !a || !b || !conv_state || !s_state || !out_o ||
	    n_k_heads == 0U || n_v_heads == 0U || k_dim == 0U || v_dim == 0U || conv_k == 0U) {
		return -EINVAL;
	}

	uint32_t conv_dim = 2U * n_k_heads * k_dim + n_v_heads * v_dim;
	uint32_t hist = (conv_k > 1U) ? (conv_k - 1U) : 0U;

	/* Step 1: Causal depthwise Conv1D (tap conv_k - 1 = current token) + SiLU. */
	for (uint32_t c = 0U; c < conv_dim; ++c) {
		float cur = qkv[c];
		float acc = 0.0f;

		for (uint32_t t = 0U; t < hist; ++t) {
			float w_tap = ld->conv_channel_major
				      ? read_tensor_elem_f32(&ld->ssm_conv1d, c * conv_k + t)
				      : read_tensor_elem_f32(&ld->ssm_conv1d, t * conv_dim + c);

			acc += conv_state[(size_t)t * conv_dim + c] * w_tap;
		}
		float w_last = ld->conv_channel_major
			       ? read_tensor_elem_f32(&ld->ssm_conv1d, c * conv_k + hist)
			       : read_tensor_elem_f32(&ld->ssm_conv1d, hist * conv_dim + c);

		acc += cur * w_last;

		for (uint32_t t = 0U; t + 1U < hist; ++t) {
			conv_state[(size_t)t * conv_dim + c] =
				conv_state[(size_t)(t + 1U) * conv_dim + c];
		}
		if (hist > 0U) {
			conv_state[(size_t)(hist - 1U) * conv_dim + c] = cur;
		}
		qkv[c] = silu_f32(acc);
	}

	/* Step 2: Per-head L2-norm on q (with 1/sqrt(k_dim)) and k. */
	float *q_base = qkv;
	float *k_base = qkv + (size_t)n_k_heads * k_dim;
	float *v_base = k_base + (size_t)n_k_heads * k_dim;
	float q_inv_sqrt = 1.0f / sqrtf((float)k_dim);

	for (uint32_t h = 0U; h < n_k_heads; ++h) {
		float *qh = q_base + (size_t)h * k_dim;
		float *kh = k_base + (size_t)h * k_dim;
		double q2 = zllm_cpu_sum_sq_f32(qh, k_dim);
		double k2 = zllm_cpu_sum_sq_f32(kh, k_dim);
		float qs = (float)(1.0 / sqrt(q2 + (double)eps)) * q_inv_sqrt;
		float ks = (float)(1.0 / sqrt(k2 + (double)eps));

		zllm_cpu_rmsnorm_scale_f32(qh, qh, NULL, qs, false, k_dim);
		zllm_cpu_rmsnorm_scale_f32(kh, kh, NULL, ks, false, k_dim);
	}

	/* Step 3: Exact two-pass Gated DeltaNet recurrence per value head (head-parallel + SIMD). */
	if (v_dim > 512U) {
		return -EINVAL;
	}

	struct deltanet_head_ctx hctx = {
		.ld = ld,
		.n_k_heads = n_k_heads,
		.n_v_heads = n_v_heads,
		.k_dim = k_dim,
		.v_dim = v_dim,
		.v_grouped = v_grouped,
		.eps = eps,
		.q_base = q_base,
		.k_base = k_base,
		.v_base = v_base,
		.z = z,
		.a = a,
		.b = b,
		.s_state = s_state,
		.out_o = out_o,
	};

	uint32_t max_t = (n_v_heads >= 4U && (uint64_t)k_dim * v_dim >= 1024ULL) ?
			 tp_get_threads() : 1U;

	llm_parallel_for(n_v_heads, max_t, deltanet_heads_work, &hctx);
	return 0;
}

int zllm_ops_moe_route(const float *logits, uint32_t n_experts, uint32_t top_k,
		       bool use_sigmoid, bool norm_topk, float weight_scale,
		       uint32_t *out_ids, float *out_weights)
{
	if (!logits || !out_ids || !out_weights || n_experts == 0U ||
	    top_k == 0U || top_k > n_experts || n_experts > 512U) {
		return -EINVAL;
	}

	float probs[512];

	if (use_sigmoid) {
		for (uint32_t e = 0U; e < n_experts; ++e) {
			probs[e] = sigmoid_f32(logits[e]);
		}
	} else {
		float max_v = logits[0];

		for (uint32_t e = 1U; e < n_experts; ++e) {
			if (logits[e] > max_v) {
				max_v = logits[e];
			}
		}
		double sum = 0.0;

		for (uint32_t e = 0U; e < n_experts; ++e) {
			probs[e] = expf(logits[e] - max_v);
			sum += (double)probs[e];
		}
		float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;

		for (uint32_t e = 0U; e < n_experts; ++e) {
			probs[e] *= inv_sum;
		}
	}

	bool chosen[512];

	memset(chosen, 0, n_experts * sizeof(bool));
	double wsum = 0.0;

	for (uint32_t k = 0U; k < top_k; ++k) {
		uint32_t best_e = 0U;
		float best_p = -1e30f;

		for (uint32_t e = 0U; e < n_experts; ++e) {
			if (!chosen[e] && probs[e] > best_p) {
				best_p = probs[e];
				best_e = e;
			}
		}
		chosen[best_e] = true;
		out_ids[k] = best_e;
		out_weights[k] = best_p;
		wsum += (double)best_p;
	}

	float scale = weight_scale;

	if (norm_topk && wsum > 0.0) {
		scale /= (float)wsum;
	}
	for (uint32_t k = 0U; k < top_k; ++k) {
		out_weights[k] *= scale;
	}
	return 0;
}

int zllm_ops_qwen4_hc_mix(enum zllm_backend backend,
			  const struct zllm_hc_block *hc,
			  uint32_t hc_streams, uint32_t dim, float eps,
			  const float *res, float *mixed_out, float *inj_out,
			  float *work_buf, size_t work_floats)
{
	if (!hc || !hc->down_inject.data || !hc->up.data || !res || !mixed_out || !work_buf ||
	    hc_streams == 0U || hc_streams > 8U || dim == 0U) {
		return -EINVAL;
	}

	uint32_t total_d = hc_streams * dim;
	uint32_t li_dim = hc->down_inject.n;

	if (hc->down_inject.k != total_d ||
	    (hc->has_inject && li_dim <= hc_streams) ||
	    (!hc->has_inject && li_dim == 0U)) {
		return -EINVAL;
	}
	uint32_t lr = hc->has_inject ? (li_dim - hc_streams) : li_dim;

	if (hc->up.k != lr || hc->up.n != total_d) {
		return -EINVAL;
	}

	if (work_floats < (size_t)total_d * 2U + li_dim) {
		return -ENOMEM;
	}

	float *xn = work_buf;
	float *gate = xn + total_d;
	float *li = gate + total_d;

	for (uint32_t s = 0U; s < hc_streams; ++s) {
		const float *rs = res + (size_t)s * dim;
		float *xs = xn + (size_t)s * dim;
		double ss = 0.0;

		for (uint32_t d = 0U; d < dim; ++d) {
			ss += (double)rs[d] * (double)rs[d];
		}
		float inv_rms = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));

		for (uint32_t d = 0U; d < dim; ++d) {
			float wn = hc->norm.data ? read_tensor_elem_f32(&hc->norm, s * dim + d) : 1.0f;

			xs[d] = rs[d] * inv_rms * wn;
		}
	}

	int rc = zllm_ops_linear_f32(backend, &hc->down_inject, NULL, xn, total_d,
				     li, li_dim, 1U, false);
	if (rc != 0) {
		return rc;
	}

	float inv_hc = 1.0f / (float)hc_streams;

	for (uint32_t i = 0U; i < li_dim; ++i) {
		li[i] *= inv_hc;
	}
	if (hc->has_inject && inj_out) {
		for (uint32_t s = 0U; s < hc_streams; ++s) {
			inj_out[s] = li[lr + s];
		}
	}
	for (uint32_t i = 0U; i < lr; ++i) {
		li[i] = silu_f32(li[i]);
	}

	rc = zllm_ops_linear_f32(backend, &hc->up, NULL, li, lr, gate, total_d, 1U, false);
	if (rc != 0) {
		return rc;
	}

	memset(mixed_out, 0, (size_t)dim * sizeof(float));
	for (uint32_t s = 0U; s < hc_streams; ++s) {
		const float *xs = xn + (size_t)s * dim;
		const float *gs = gate + (size_t)s * dim;

		for (uint32_t d = 0U; d < dim; ++d) {
			mixed_out[d] += xs[d] * sigmoid_f32(gs[d]);
		}
	}
	for (uint32_t d = 0U; d < dim; ++d) {
		mixed_out[d] *= inv_hc;
	}
	return 0;
}

void zllm_ops_qwen4_hc_combine(float *res, const float *sub_out,
			       const float *inj, uint32_t hc_streams, uint32_t dim)
{
	if (!res || !sub_out || !inj) {
		return;
	}
	for (uint32_t s = 0U; s < hc_streams; ++s) {
		float w = 2.0f * sigmoid_f32(inj[s]);
		float *rs = res + (size_t)s * dim;

		zllm_cpu_axpy_f32(rs, sub_out, w, dim);
	}
}

int zllm_ops_qwen4_ple_step(enum zllm_backend backend,
			    const struct zllm_ple_desc *ple,
			    uint32_t hc_streams, uint32_t dim, float eps,
			    const uint32_t *recent_tokens, uint32_t n_recent,
			    float *res, float *work_buf, size_t work_floats)
{
	if (!ple || !ple->enabled || !ple->table.data || !ple->ple_key.data ||
	    !ple->ple_val.data || !recent_tokens || n_recent == 0U || !res || !work_buf) {
		return 0;
	}

	uint32_t emb_dim = ple->n_heads * ple->head_dim;
	uint32_t total_d = hc_streams * dim;

	if (work_floats < (size_t)emb_dim + total_d + dim) {
		return -ENOMEM;
	}

	float *emb = work_buf;
	float *key = emb + emb_dim;
	float *val = key + total_d;

	uint32_t ctx[4];
	uint32_t ng = (ple->ngram_size >= 2U && ple->ngram_size <= 4U) ? ple->ngram_size : 3U;

	ctx[0] = recent_tokens[n_recent - 1U];
	bool cut = false;

	for (uint32_t s = 1U; s < ng; ++s) {
		if (cut || s >= n_recent) {
			cut = true;
			ctx[s] = ple->eos_token_id;
		} else {
			uint32_t tok = recent_tokens[n_recent - 1U - s];

			if (tok == ple->eos_token_id) {
				cut = true;
			}
			ctx[s] = cut ? ple->eos_token_id : tok;
		}
	}

	const uint8_t *tbase = (const uint8_t *)ple->table.data;
	uint32_t h_out = 0U;

	for (uint32_t n = 2U; n <= ng && h_out < ple->n_heads; ++n) {
		uint64_t mixed = (uint64_t)ctx[0] * ple->multipliers[0];

		for (uint32_t j = 1U; j < n; ++j) {
			mixed ^= (uint64_t)ctx[j] * ple->multipliers[j];
		}
		for (uint32_t gi = 0U; gi < ple->heads_per_ngram && h_out < ple->n_heads; ++gi) {
			uint64_t voc = (ple->head_vocabs[h_out] > 0U) ? ple->head_vocabs[h_out] : 1U;
			uint64_t row_id = ple->head_offsets[h_out] + (mixed % voc);

			if (row_id >= ple->table.n) {
				row_id %= ple->table.n;
			}
			int rc = zllm_dequant_row_f32(ple->table.wtype,
						      tbase + (size_t)row_id * ple->table.row_stride,
						      emb + (size_t)h_out * ple->head_dim,
						      ple->head_dim);
			if (rc != 0) {
				return rc;
			}
			h_out++;
		}
	}

	int rc = zllm_ops_linear_f32(backend, &ple->ple_key, NULL, emb, emb_dim,
				     key, total_d, 1U, false);
	if (rc != 0) {
		return rc;
	}
	rc = zllm_ops_linear_f32(backend, &ple->ple_val, NULL, emb, emb_dim,
				 val, dim, 1U, false);
	if (rc != 0) {
		return rc;
	}

	for (uint32_t s = 0U; s < hc_streams; ++s) {
		float *rs = res + (size_t)s * dim;
		const float *ks = key + (size_t)s * dim;
		double q_ss = 0.0;
		double k_ss = 0.0;

		for (uint32_t d = 0U; d < dim; ++d) {
			q_ss += (double)rs[d] * (double)rs[d];
			k_ss += (double)ks[d] * (double)ks[d];
		}
		float q_inv = (float)(1.0 / sqrt(q_ss / (double)dim + (double)eps));
		float k_inv = (float)(1.0 / sqrt(k_ss / (double)dim + (double)eps));
		double dot = 0.0;

		for (uint32_t d = 0U; d < dim; ++d) {
			float qn = rs[d] * q_inv *
				   (ple->norm_query.data ? read_tensor_elem_f32(&ple->norm_query, s * dim + d) : 1.0f);
			float kn = ks[d] * k_inv *
				   (ple->norm_key.data ? read_tensor_elem_f32(&ple->norm_key, s * dim + d) : 1.0f);

			dot += (double)qn * (double)kn;
		}
		float gate = sigmoid_f32((float)(dot / sqrt((double)dim)));

		zllm_cpu_axpy_f32(rs, val, gate, dim);
	}
	return 0;
}
