/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_ctxshift.h"

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ============================================================================
 * 1. Pure ISO C11 IEEE-754 Binary16 <-> Binary32 Conversions
 * ============================================================================ */

uint16_t zllm_cs_f32_to_f16(float f)
{
	uint32_t x = 0U;

	memcpy(&x, &f, sizeof(x));
	uint32_t sign = (x >> 16) & 0x8000U;
	uint32_t exp_u = (x >> 23) & 0xFFU;
	uint32_t mant = x & 0x7FFFFFU;

	if (exp_u == 0xFFU) {
		/* Inf or NaN. */
		if (mant == 0U) {
			return (uint16_t)(sign | 0x7C00U);
		}
		uint32_t nan_mant = mant >> 13;

		if (nan_mant == 0U) {
			nan_mant = 1U;
		}
		return (uint16_t)(sign | 0x7C00U | nan_mant);
	}

	int32_t exp = (int32_t)exp_u - 127 + 15;

	if (exp <= 0) {
		if (exp < -10) {
			return (uint16_t)sign;
		}
		/* Subnormal binary16 with round-to-nearest-even. */
		uint32_t sig = mant | 0x800000U;
		uint32_t shift = (uint32_t)(14 - exp);
		uint32_t half_bit = 1U << (shift - 1U);
		uint32_t low_mask = (1U << shift) - 1U;
		uint32_t rem = sig & low_mask;
		uint32_t h_mant = sig >> shift;

		if (rem > half_bit || (rem == half_bit && (h_mant & 1U) != 0U)) {
			h_mant++;
		}
		return (uint16_t)(sign | h_mant);
	}

	if (exp >= 31) {
		/* Clamp finite overflow to max finite FP16 (65504.0) for KV stability. */
		return (uint16_t)(sign | 0x7BFFU);
	}

	uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
	uint32_t rem = mant & 0x1FFFU;

	if (rem > 0x1000U || (rem == 0x1000U && (h & 1U) != 0U)) {
		h++;
		if ((h & 0x7FFFU) >= 0x7C00U) {
			h = sign | 0x7BFFU;
		}
	}
	return (uint16_t)h;
}

float zllm_cs_f16_to_f32(uint16_t h)
{
	uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
	uint32_t exp = ((uint32_t)h >> 10) & 0x1FU;
	uint32_t mant = (uint32_t)h & 0x3FFU;
	uint32_t bits;

	if (exp == 0U) {
		if (mant == 0U) {
			bits = sign;
		} else {
			int32_t e = -14;

			while ((mant & 0x400U) == 0U) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFU;
			bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
		}
	} else if (exp == 31U) {
		bits = sign | 0x7F800000U | (mant << 13);
	} else {
		bits = sign | ((exp + 112U) << 23) | (mant << 13);
	}

	float out = 0.0f;

	memcpy(&out, &bits, sizeof(out));
	return out;
}

/* ============================================================================
 * 2. Turn Boundary Tracker & Upstream Budget Formula
 * ============================================================================ */

void zllm_ctxshift_state_init(struct zllm_ctxshift_state *st)
{
	if (!st) {
		return;
	}
	memset(st, 0, sizeof(*st));
}

void zllm_ctxshift_note_turn(struct zllm_ctxshift_state *st, uint32_t pos)
{
	if (!st) {
		return;
	}
	if (pos == 0U) {
		st->n_turns = 0U;
	}
	if (st->n_turns < ZLLM_CS_TURN_CAP) {
		st->turn_starts[st->n_turns++] = pos;
	}
}

static bool cfg_has_any_linear_layer(const struct zllm_ctxshift_cfg *cfg)
{
	if (cfg->has_recurrent_layers) {
		return true;
	}
	if (cfg->layer_cfgs) {
		for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
			if (cfg->layer_cfgs[l].is_linear) {
				return true;
			}
		}
	}
	return false;
}

int zllm_ctxshift_plan(const struct zllm_ctxshift_cfg *cfg,
		       const struct zllm_ctxshift_state *st,
		       uint32_t seq_len, uint32_t need_tokens, uint32_t keep_pct,
		       uint32_t *drop_out, uint32_t *turns_dropped_out)
{
	if (!cfg || !st || !drop_out || !turns_dropped_out) {
		return -EINVAL;
	}
	*drop_out = 0U;
	*turns_dropped_out = 0U;

	if (cfg_has_any_linear_layer(cfg)) {
		return -ENOTSUP;
	}
	if (st->n_turns == 0U || st->n_turns >= ZLLM_CS_TURN_CAP) {
		return -EAGAIN;
	}
	if (keep_pct == 0U || keep_pct > 100U || cfg->max_seq == 0U) {
		return -EINVAL;
	}

	uint32_t keep = (cfg->keep_sink > 0U) ? cfg->keep_sink : ZLLM_CS_KEEP_DEFAULT;
	uint64_t pct_cap = ((uint64_t)cfg->max_seq * (uint64_t)keep_pct) / 100ULL;
	uint64_t margin_need = (uint64_t)need_tokens + (uint64_t)ZLLM_CS_MARGIN_TOKENS;

	if ((uint64_t)cfg->max_seq <= margin_need) {
		return -ENOSPC;
	}
	uint64_t room_cap = (uint64_t)cfg->max_seq - margin_need;
	uint64_t limit = (pct_cap < room_cap) ? pct_cap : room_cap;

	if (limit <= (uint64_t)keep) {
		return -ENOSPC;
	}
	uint32_t budget = (uint32_t)(limit - (uint64_t)keep);

	for (uint32_t t = 0U; t < st->n_turns; ++t) {
		uint32_t start = st->turn_starts[t];

		if (start > seq_len) {
			continue;
		}
		if ((seq_len - start) <= budget) {
			if (start <= keep) {
				return -EAGAIN;
			}
			*drop_out = start - keep;
			*turns_dropped_out = t;
			return 0;
		}
	}
	return -ENOSPC;
}

void zllm_ctxshift_commit_turns(struct zllm_ctxshift_state *st,
				uint32_t drop, uint32_t turns_dropped)
{
	if (!st || turns_dropped > st->n_turns) {
		return;
	}
	uint32_t rem = st->n_turns - turns_dropped;

	for (uint32_t i = 0U; i < rem; ++i) {
		uint32_t old_pos = st->turn_starts[i + turns_dropped];

		st->turn_starts[i] = (old_pos >= drop) ? (old_pos - drop) : 0U;
	}
	st->n_turns = rem;
}

/* ============================================================================
 * 3. Double-Precision Inverse-RoPE Table & RK3588 CNA FP16 Indexing
 * ============================================================================ */

static void compute_inv_rope_cs(uint32_t rot_dim, double theta, double rope_scale,
				const float *freq_factors, uint32_t drop,
				float *cos_out, float *sin_out)
{
	uint32_t half = rot_dim / 2U;
	double scale = (rope_scale > 0.0) ? rope_scale : 1.0;
	double neg_drop = -(double)drop;
	double inv_rot = 1.0 / (double)rot_dim;

	for (uint32_t i = 0U; i < half; ++i) {
		double exp_arg = (2.0 * (double)i) * inv_rot;
		double factor = (freq_factors != NULL && freq_factors[i] > 0.0f)
				? (double)freq_factors[i]
				: 1.0;
		double inv_freq = 1.0 / (pow(theta, exp_arg) * factor * scale);
		double angle = neg_drop * inv_freq;

		cos_out[i] = (float)cos(angle);
		sin_out[i] = (float)sin(angle);
	}
}

static inline void rotate_k_f32(float *vec, uint32_t rot_dim,
				enum zllm_cs_rope_kind rope_kind,
				const float *cos_tab, const float *sin_tab)
{
	uint32_t half = rot_dim / 2U;

	if (rope_kind == ZLLM_CS_ROPE_NEOX) {
		for (uint32_t i = 0U; i < half; ++i) {
			float x0 = vec[i];
			float x1 = vec[i + half];
			float c = cos_tab[i];
			float s = sin_tab[i];

			vec[i]        = x0 * c - x1 * s;
			vec[i + half] = x0 * s + x1 * c;
		}
	} else {
		for (uint32_t i = 0U; i < half; ++i) {
			uint32_t j = i * 2U;
			float x0 = vec[j];
			float x1 = vec[j + 1U];
			float c = cos_tab[i];
			float s = sin_tab[i];

			vec[j]      = x0 * c - x1 * s;
			vec[j + 1U] = x0 * s + x1 * c;
		}
	}
}

/* RK3588 CNA native K layout: [cap_seq / 16, head_dim / 32, 16, 32] FP16. */
static inline size_t rknpu_k_idx(uint32_t pos, uint32_t dim, uint32_t head_dim)
{
	uint32_t nb = pos / ZLLM_CS_RKNPU_K_NGRP;
	uint32_t nl = pos % ZLLM_CS_RKNPU_K_NGRP;
	uint32_t kb = dim / ZLLM_CS_RKNPU_K_KGRP;
	uint32_t kl = dim % ZLLM_CS_RKNPU_K_KGRP;
	uint32_t k_kb_count = head_dim / ZLLM_CS_RKNPU_K_KGRP;

	return (((size_t)nb * (size_t)k_kb_count + (size_t)kb) * ZLLM_CS_RKNPU_K_NGRP +
		(size_t)nl) * ZLLM_CS_RKNPU_K_KGRP + (size_t)kl;
}

/* RK3588 CNA native V layout: [cap_seq / 256, head_dim / 16, 256 / 32, 16, 32] FP16. */
static inline size_t rknpu_v_idx(uint32_t pos, uint32_t dim, uint32_t head_dim)
{
	uint32_t blk = pos / ZLLM_CS_RKNPU_KV_TILE;
	uint32_t p_in_blk = pos % ZLLM_CS_RKNPU_KV_TILE;
	uint32_t kb = p_in_blk / ZLLM_CS_RKNPU_V_KGRP;
	uint32_t kl = p_in_blk % ZLLM_CS_RKNPU_V_KGRP;
	uint32_t nb = dim / ZLLM_CS_RKNPU_V_NGRP;
	uint32_t nl = dim % ZLLM_CS_RKNPU_V_NGRP;
	uint32_t kb_per_tile = ZLLM_CS_RKNPU_KV_TILE / ZLLM_CS_RKNPU_V_KGRP;

	return (size_t)blk * (size_t)head_dim * (size_t)ZLLM_CS_RKNPU_KV_TILE +
	       (((size_t)nb * (size_t)kb_per_tile + (size_t)kb) * ZLLM_CS_RKNPU_V_NGRP +
		(size_t)nl) * ZLLM_CS_RKNPU_V_KGRP + (size_t)kl;
}

/* ============================================================================
 * 4. Model-Aware Context Shift Execution (FP32, Flat FP16, RK3588 CNA FP16)
 * ============================================================================ */

static int shift_layer_swa_ring_f32(float *k_head, float *v_head,
				    uint32_t win, uint32_t head_dim, uint32_t rot_dim,
				    enum zllm_cs_rope_kind rope_kind,
				    uint32_t seq_len, uint32_t drop,
				    const float *cos_tab, const float *sin_tab)
{
	/*
	 * In ring-indexed SWA caches, slot = pos % win. Shifting active tokens
	 * [win_start .. seq_len) down by `drop` rotates their keys by -drop and
	 * re-indexes each active slot to (p - drop) % win.
	 */
	uint32_t keep_start = (seq_len > win) ? (seq_len - win) : 0U;
	uint32_t new_len = seq_len - drop;
	uint32_t active_start = (keep_start > drop) ? keep_start : drop;

	if (active_start >= seq_len) {
		return 0;
	}

	/* Shift in a safe order when (drop % win) != 0 using GCD cycles. */
	uint32_t shift_mod = drop % win;

	if (shift_mod == 0U) {
		for (uint32_t p = active_start; p < seq_len; ++p) {
			uint32_t slot = p % win;

			rotate_k_f32(k_head + (size_t)slot * head_dim, rot_dim,
				     rope_kind, cos_tab, sin_tab);
		}
		return 0;
	}

	/* Perform in-place rotation via GCD cycles in 64-float chunks (low stack). */
	uint32_t a = win;
	uint32_t b = shift_mod;

	while (b != 0U) {
		uint32_t t = a % b;

		a = b;
		b = t;
	}
	uint32_t cycles = a;
	float tmp_k[64];
	float tmp_v[64];

	for (uint32_t c = 0U; c < cycles; ++c) {
		for (uint32_t d = 0U; d < head_dim; d += 64U) {
			uint32_t chunk = (head_dim - d < 64U) ? (head_dim - d) : 64U;
			size_t bytes = (size_t)chunk * sizeof(float);

			memcpy(tmp_k, k_head + (size_t)c * head_dim + d, bytes);
			memcpy(tmp_v, v_head + (size_t)c * head_dim + d, bytes);
			uint32_t dst = c;

			for (;;) {
				uint32_t src = dst + shift_mod;

				if (src >= win) {
					src -= win;
				}
				if (src == c) {
					break;
				}
				memcpy(k_head + (size_t)dst * head_dim + d,
				       k_head + (size_t)src * head_dim + d, bytes);
				memcpy(v_head + (size_t)dst * head_dim + d,
				       v_head + (size_t)src * head_dim + d, bytes);
				dst = src;
			}
			memcpy(k_head + (size_t)dst * head_dim + d, tmp_k, bytes);
			memcpy(v_head + (size_t)dst * head_dim + d, tmp_v, bytes);
		}
	}

	uint32_t new_active_start = (new_len > win) ? (new_len - win) : 0U;

	for (uint32_t p = new_active_start; p < new_len; ++p) {
		uint32_t slot = p % win;

		rotate_k_f32(k_head + (size_t)slot * head_dim, rot_dim,
			     rope_kind, cos_tab, sin_tab);
	}
	return 0;
}

int zllm_ctxshift_apply(const struct zllm_ctxshift_cfg *cfg,
			enum zllm_cs_kv_dtype dtype,
			void *k_cache, void *v_cache,
			uint32_t seq_len, uint32_t drop,
			uint32_t *new_seq_len_out)
{
	if (!cfg || !k_cache || !v_cache) {
		return -EINVAL;
	}
	if (cfg_has_any_linear_layer(cfg)) {
		return -ENOTSUP;
	}
	if (cfg->n_layers == 0U || cfg->n_kv_heads == 0U ||
	    cfg->head_dim == 0U || cfg->head_dim > ZLLM_CS_MAX_HEAD_DIM ||
	    cfg->max_seq == 0U) {
		return -EINVAL;
	}

	uint32_t rot_dim = (cfg->rot_dim > 0U) ? cfg->rot_dim : cfg->head_dim;

	if (rot_dim > cfg->head_dim || (rot_dim & 1U) != 0U) {
		return -EINVAL;
	}
	if (cfg->default_rope_theta <= 0.0) {
		return -EINVAL;
	}

	uint32_t keep = (cfg->keep_sink > 0U) ? cfg->keep_sink : ZLLM_CS_KEEP_DEFAULT;
	uint32_t cap_seq = (cfg->cap_seq > 0U) ? cfg->cap_seq : cfg->max_seq;

	if (seq_len > cfg->max_seq || cap_seq < cfg->max_seq) {
		return -EINVAL;
	}
	if (dtype == ZLLM_CS_KV_RKNPU_FP16) {
		if ((cap_seq % ZLLM_CS_RKNPU_KV_TILE) != 0U ||
		    (cfg->head_dim % ZLLM_CS_RKNPU_K_KGRP) != 0U) {
			return -EINVAL;
		}
	}

	if (drop == 0U) {
		if (new_seq_len_out) {
			*new_seq_len_out = seq_len;
		}
		return 0;
	}
	if (seq_len <= keep + drop) {
		return -EINVAL;
	}

	uint32_t moved = seq_len - keep - drop;
	uint32_t new_seq_len = seq_len - drop;
	float cos_tab[ZLLM_CS_MAX_HEAD_DIM / 2U];
	float sin_tab[ZLLM_CS_MAX_HEAD_DIM / 2U];
	float k_tmp[ZLLM_CS_MAX_HEAD_DIM];
	double cached_theta = -1.0;

	for (uint32_t l = 0U; l < cfg->n_layers; ++l) {
		double layer_theta = cfg->default_rope_theta;
		bool is_swa_ring = false;
		uint32_t swa_win = 0U;

		if (cfg->layer_cfgs) {
			if (cfg->layer_cfgs[l].rope_theta > 0.0) {
				layer_theta = cfg->layer_cfgs[l].rope_theta;
			}
			if (cfg->layer_cfgs[l].is_swa && cfg->layer_cfgs[l].swa_ring &&
			    cfg->layer_cfgs[l].swa_window > 0U) {
				is_swa_ring = true;
				swa_win = cfg->layer_cfgs[l].swa_window;
			}
		}

		if (layer_theta != cached_theta) {
			compute_inv_rope_cs(rot_dim, layer_theta, cfg->rope_scale,
					    cfg->rope_freq_factors, drop, cos_tab, sin_tab);
			cached_theta = layer_theta;
		}

		for (uint32_t h = 0U; h < cfg->n_kv_heads; ++h) {
			size_t head_stride = (size_t)cap_seq * (size_t)cfg->head_dim;
			size_t head_off = ((size_t)l * (size_t)cfg->n_kv_heads + (size_t)h) *
					  head_stride;

			if (dtype == ZLLM_CS_KV_FP32) {
				float *k_head = (float *)k_cache + head_off;
				float *v_head = (float *)v_cache + head_off;

				if (is_swa_ring && swa_win <= cap_seq) {
					shift_layer_swa_ring_f32(k_head, v_head, swa_win,
								 cfg->head_dim, rot_dim,
								 cfg->rope_kind, seq_len, drop,
								 cos_tab, sin_tab);
					continue;
				}

				/* Forward copy is overlap-safe because src = dst + drop > dst. */
				for (uint32_t i = 0U; i < moved; ++i) {
					uint32_t dst_p = keep + i;
					uint32_t src_p = dst_p + drop;
					float *kd = k_head + (size_t)dst_p * cfg->head_dim;
					const float *ks = k_head + (size_t)src_p * cfg->head_dim;
					float *vd = v_head + (size_t)dst_p * cfg->head_dim;
					const float *vs = v_head + (size_t)src_p * cfg->head_dim;

					memcpy(kd, ks, (size_t)cfg->head_dim * sizeof(float));
					memcpy(vd, vs, (size_t)cfg->head_dim * sizeof(float));
					rotate_k_f32(kd, rot_dim, cfg->rope_kind, cos_tab, sin_tab);
				}
			} else if (dtype == ZLLM_CS_KV_FP16) {
				uint16_t *k_head = (uint16_t *)k_cache + head_off;
				uint16_t *v_head = (uint16_t *)v_cache + head_off;

				for (uint32_t i = 0U; i < moved; ++i) {
					uint32_t dst_p = keep + i;
					uint32_t src_p = dst_p + drop;
					uint16_t *kd = k_head + (size_t)dst_p * cfg->head_dim;
					const uint16_t *ks = k_head + (size_t)src_p * cfg->head_dim;
					uint16_t *vd = v_head + (size_t)dst_p * cfg->head_dim;
					const uint16_t *vs = v_head + (size_t)src_p * cfg->head_dim;

					/* Convert FP16 -> FP32, rotate once, round back to FP16. */
					for (uint32_t d = 0U; d < rot_dim; ++d) {
						k_tmp[d] = zllm_cs_f16_to_f32(ks[d]);
					}
					rotate_k_f32(k_tmp, rot_dim, cfg->rope_kind,
						     cos_tab, sin_tab);
					for (uint32_t d = 0U; d < rot_dim; ++d) {
						kd[d] = zllm_cs_f32_to_f16(k_tmp[d]);
					}
					if (rot_dim < cfg->head_dim) {
						memcpy(kd + rot_dim, ks + rot_dim,
						       (size_t)(cfg->head_dim - rot_dim) *
						       sizeof(uint16_t));
					}
					memcpy(vd, vs, (size_t)cfg->head_dim * sizeof(uint16_t));
				}
			} else if (dtype == ZLLM_CS_KV_RKNPU_FP16) {
				uint16_t *k_head = (uint16_t *)k_cache + head_off;
				uint16_t *v_head = (uint16_t *)v_cache + head_off;

				for (uint32_t i = 0U; i < moved; ++i) {
					uint32_t dst_p = keep + i;
					uint32_t src_p = dst_p + drop;

					for (uint32_t d = 0U; d < cfg->head_dim; ++d) {
						size_t k_src = rknpu_k_idx(src_p, d, cfg->head_dim);

						k_tmp[d] = zllm_cs_f16_to_f32(k_head[k_src]);
					}
					rotate_k_f32(k_tmp, rot_dim, cfg->rope_kind,
						     cos_tab, sin_tab);
					for (uint32_t d = 0U; d < cfg->head_dim; ++d) {
						size_t k_dst = rknpu_k_idx(dst_p, d, cfg->head_dim);
						size_t v_src = rknpu_v_idx(src_p, d, cfg->head_dim);
						size_t v_dst = rknpu_v_idx(dst_p, d, cfg->head_dim);

						if (d < rot_dim) {
							k_head[k_dst] = zllm_cs_f32_to_f16(k_tmp[d]);
						} else {
							size_t k_src = rknpu_k_idx(src_p, d,
										   cfg->head_dim);
							k_head[k_dst] = k_head[k_src];
						}
						v_head[v_dst] = v_head[v_src];
					}
				}
			} else {
				return -EINVAL;
			}
		}
	}

	if (new_seq_len_out) {
		*new_seq_len_out = new_seq_len;
	}
	return 0;
}

int zllm_ctxshift_apply_fp32(const struct zllm_ctxshift_cfg *cfg,
			     float *k_cache, float *v_cache,
			     uint32_t seq_len, uint32_t drop,
			     uint32_t *new_seq_len_out)
{
	return zllm_ctxshift_apply(cfg, ZLLM_CS_KV_FP32, k_cache, v_cache,
				   seq_len, drop, new_seq_len_out);
}

int zllm_ctxshift_apply_fp16(const struct zllm_ctxshift_cfg *cfg,
			     uint16_t *k_cache, uint16_t *v_cache,
			     uint32_t seq_len, uint32_t drop,
			     uint32_t *new_seq_len_out)
{
	return zllm_ctxshift_apply(cfg, ZLLM_CS_KV_FP16, k_cache, v_cache,
				   seq_len, drop, new_seq_len_out);
}

/* ============================================================================
 * 5. Self-Test (Mathematical RoPE Dot-Product Invariance)
 * ============================================================================ */

static void st_apply_fwd_rope(const float *in, float *out, uint32_t head_dim,
			      uint32_t rot_dim, enum zllm_cs_rope_kind rope_kind,
			      double theta, const float *freq_factors, uint32_t pos)
{
	memcpy(out, in, (size_t)head_dim * sizeof(float));
	uint32_t half = rot_dim / 2U;

	for (uint32_t i = 0U; i < half; ++i) {
		double factor = (freq_factors != NULL) ? (double)freq_factors[i] : 1.0;
		double inv_freq = 1.0 / (pow(theta, (2.0 * (double)i) / (double)rot_dim) * factor);
		double a = (double)pos * inv_freq;
		float c = (float)cos(a);
		float s = (float)sin(a);

		if (rope_kind == ZLLM_CS_ROPE_NEOX) {
			float x0 = in[i];
			float x1 = in[i + half];

			out[i]        = x0 * c - x1 * s;
			out[i + half] = x0 * s + x1 * c;
		} else {
			uint32_t j = i * 2U;
			float x0 = in[j];
			float x1 = in[j + 1U];

			out[j]      = x0 * c - x1 * s;
			out[j + 1U] = x0 * s + x1 * c;
		}
	}
}

static float st_dot_f32(const float *a, const float *b, uint32_t n)
{
	float acc = 0.0f;

	for (uint32_t i = 0U; i < n; ++i) {
		acc += a[i] * b[i];
	}
	return acc;
}

static uint32_t st_lcg(uint32_t *s)
{
	uint32_t x = *s;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*s = x;
	return x;
}

static float st_rand_unit(uint32_t *s)
{
	return ((float)(st_lcg(s) & 0xFFFFU) / 32767.5f) - 1.0f;
}

/* Static test buffers in BSS to avoid large stack frames on Zephyr. */
#define ST_CS_LAYERS   2U
#define ST_CS_HEADS    2U
#define ST_CS_SEQ      24U
#define ST_CS_HD       64U
#define ST_CS_NPU_CAP  256U
#define ST_CS_NPU_HD   32U

static float    g_st_k_f32[ST_CS_LAYERS * ST_CS_HEADS * ST_CS_SEQ * ST_CS_HD];
static float    g_st_v_f32[ST_CS_LAYERS * ST_CS_HEADS * ST_CS_SEQ * ST_CS_HD];
static float    g_st_k_ref[ST_CS_LAYERS * ST_CS_HEADS * ST_CS_SEQ * ST_CS_HD];
static uint16_t g_st_k_f16[ST_CS_LAYERS * ST_CS_HEADS * ST_CS_SEQ * ST_CS_HD];
static uint16_t g_st_v_f16[ST_CS_LAYERS * ST_CS_HEADS * ST_CS_SEQ * ST_CS_HD];
static uint16_t g_st_k_npu[1U * 1U * ST_CS_NPU_CAP * ST_CS_NPU_HD];
static uint16_t g_st_v_npu[1U * 1U * ST_CS_NPU_CAP * ST_CS_NPU_HD];

int zllm_ctxshift_selftest(void)
{
	uint32_t rng = 0xC751F701U;
	float q_raw[ST_CS_HD];
	float q_orig[ST_CS_HD];
	float q_shift[ST_CS_HD];
	float k_raw[ST_CS_HD];

	for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
		q_raw[d] = st_rand_unit(&rng) * 0.5f;
	}

	/* 1. FP32 Neox half-split partial RoPE (rot_dim=32 of head_dim=64, per-layer theta). */
	struct zllm_ctxshift_layer_cfg lcfg[ST_CS_LAYERS] = {
		{ .is_linear = false, .is_swa = true,  .swa_ring = false,
		  .swa_window = 16U,  .rope_theta = 10000.0 },
		{ .is_linear = false, .is_swa = false, .swa_ring = false,
		  .swa_window = 0U,   .rope_theta = 1000000.0 },
	};
	struct zllm_ctxshift_cfg cfg = {
		.n_layers = ST_CS_LAYERS,
		.n_kv_heads = ST_CS_HEADS,
		.head_dim = ST_CS_HD,
		.rot_dim = 32U,
		.max_seq = ST_CS_SEQ,
		.cap_seq = ST_CS_SEQ,
		.keep_sink = ZLLM_CS_KEEP_DEFAULT,
		.rope_kind = ZLLM_CS_ROPE_NEOX,
		.default_rope_theta = 1000000.0,
		.rope_scale = 1.0,
		.rope_freq_factors = NULL,
		.layer_cfgs = lcfg,
		.has_recurrent_layers = false,
	};

	const uint32_t seq_len = ST_CS_SEQ;
	const uint32_t drop = 8U;
	const uint32_t query_pos = 23U;

	for (uint32_t l = 0U; l < ST_CS_LAYERS; ++l) {
		for (uint32_t h = 0U; h < ST_CS_HEADS; ++h) {
			for (uint32_t p = 0U; p < seq_len; ++p) {
				for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
					k_raw[d] = st_rand_unit(&rng) * 0.5f;
				}
				size_t off = (((size_t)l * ST_CS_HEADS + h) * seq_len + p) *
					     ST_CS_HD;

				st_apply_fwd_rope(k_raw, g_st_k_f32 + off, ST_CS_HD, cfg.rot_dim,
						  cfg.rope_kind, lcfg[l].rope_theta, NULL, p);
				memcpy(g_st_k_ref + off, g_st_k_f32 + off,
				       ST_CS_HD * sizeof(float));
				for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
					float v_val = (float)(p * 100U + d) * 0.01f;

					g_st_v_f32[off + d] = v_val;
					g_st_k_f16[off + d] = zllm_cs_f32_to_f16(g_st_k_f32[off + d]);
					g_st_v_f16[off + d] = zllm_cs_f32_to_f16(v_val);
				}
			}
		}
	}

	uint32_t new_len = 0U;

	if (zllm_ctxshift_apply_fp32(&cfg, g_st_k_f32, g_st_v_f32, seq_len, drop, &new_len) != 0 ||
	    new_len != seq_len - drop) {
		return -1;
	}

	for (uint32_t l = 0U; l < ST_CS_LAYERS; ++l) {
		st_apply_fwd_rope(q_raw, q_orig, ST_CS_HD, cfg.rot_dim,
				  cfg.rope_kind, lcfg[l].rope_theta, NULL, query_pos);
		st_apply_fwd_rope(q_raw, q_shift, ST_CS_HD, cfg.rot_dim,
				  cfg.rope_kind, lcfg[l].rope_theta, NULL, query_pos - drop);

		for (uint32_t h = 0U; h < ST_CS_HEADS; ++h) {
			/* Sink tokens [0..3] must remain untouched. */
			for (uint32_t p = 0U; p < ZLLM_CS_KEEP_DEFAULT; ++p) {
				size_t off = (((size_t)l * ST_CS_HEADS + h) * seq_len + p) *
					     ST_CS_HD;

				for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
					if (g_st_k_f32[off + d] != g_st_k_ref[off + d]) {
						return -2;
					}
				}
			}
			/* Shifted keys must preserve <q(pos-drop), k_shifted(j-drop)> == <q(pos), k(j)>. */
			for (uint32_t j = ZLLM_CS_KEEP_DEFAULT + drop; j < seq_len; ++j) {
				size_t orig_off = (((size_t)l * ST_CS_HEADS + h) * seq_len + j) *
						  ST_CS_HD;
				size_t sh_off = (((size_t)l * ST_CS_HEADS + h) * seq_len +
						 (j - drop)) * ST_CS_HD;
				float dot_orig = st_dot_f32(q_orig, g_st_k_ref + orig_off,
							    ST_CS_HD);
				float dot_shift = st_dot_f32(q_shift, g_st_k_f32 + sh_off,
							     ST_CS_HD);

				if (fabsf(dot_orig - dot_shift) >= 1e-5f) {
					return -3;
				}
				/* Unrotated tail [rot_dim..head_dim) must be bit-identical. */
				for (uint32_t d = cfg.rot_dim; d < ST_CS_HD; ++d) {
					if (g_st_k_f32[sh_off + d] != g_st_k_ref[orig_off + d]) {
						return -4;
					}
				}
			}
		}
	}

	/* 2. Flat FP16 KV shift (< 2e-3 dot-product invariance across heterogeneous layer thetas). */
	if (zllm_ctxshift_apply_fp16(&cfg, g_st_k_f16, g_st_v_f16, seq_len, drop, &new_len) != 0 ||
	    new_len != seq_len - drop) {
		return -5;
	}
	for (uint32_t l = 0U; l < ST_CS_LAYERS; ++l) {
		st_apply_fwd_rope(q_raw, q_orig, ST_CS_HD, cfg.rot_dim,
				  cfg.rope_kind, lcfg[l].rope_theta, NULL, query_pos);
		st_apply_fwd_rope(q_raw, q_shift, ST_CS_HD, cfg.rot_dim,
				  cfg.rope_kind, lcfg[l].rope_theta, NULL, query_pos - drop);

		for (uint32_t h = 0U; h < ST_CS_HEADS; ++h) {
			for (uint32_t j = ZLLM_CS_KEEP_DEFAULT + drop; j < seq_len; ++j) {
				size_t orig_off = (((size_t)l * ST_CS_HEADS + h) * seq_len + j) *
						  ST_CS_HD;
				size_t sh_off = (((size_t)l * ST_CS_HEADS + h) * seq_len +
						 (j - drop)) * ST_CS_HD;
				float k_f16_deq[ST_CS_HD];

				for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
					k_f16_deq[d] = zllm_cs_f16_to_f32(g_st_k_f16[sh_off + d]);
				}
				float dot_orig = st_dot_f32(q_orig, g_st_k_ref + orig_off,
							    ST_CS_HD);
				float dot_shift = st_dot_f32(q_shift, k_f16_deq, ST_CS_HD);

				if (fabsf(dot_orig - dot_shift) >= 2e-3f) {
					return -6;
				}
			}
		}
	}

	/* 3. FP32 Normal interleaved RoPE with Llama-3 frequency factors. */
	float freq_factors[ST_CS_HD / 2U];

	for (uint32_t i = 0U; i < ST_CS_HD / 2U; ++i) {
		freq_factors[i] = (i < 8U) ? 1.0f : (1.0f + 0.25f * (float)(i % 4U));
	}
	struct zllm_ctxshift_cfg norm_cfg = {
		.n_layers = 1U,
		.n_kv_heads = 1U,
		.head_dim = ST_CS_HD,
		.rot_dim = ST_CS_HD,
		.max_seq = ST_CS_SEQ,
		.cap_seq = ST_CS_SEQ,
		.keep_sink = ZLLM_CS_KEEP_DEFAULT,
		.rope_kind = ZLLM_CS_ROPE_NORMAL,
		.default_rope_theta = 500000.0,
		.rope_scale = 1.0,
		.rope_freq_factors = freq_factors,
		.layer_cfgs = NULL,
		.has_recurrent_layers = false,
	};

	for (uint32_t p = 0U; p < seq_len; ++p) {
		for (uint32_t d = 0U; d < ST_CS_HD; ++d) {
			k_raw[d] = st_rand_unit(&rng) * 0.5f;
		}
		st_apply_fwd_rope(k_raw, g_st_k_f32 + (size_t)p * ST_CS_HD, ST_CS_HD,
				  norm_cfg.rot_dim, norm_cfg.rope_kind,
				  norm_cfg.default_rope_theta, freq_factors, p);
		memcpy(g_st_k_ref + (size_t)p * ST_CS_HD, g_st_k_f32 + (size_t)p * ST_CS_HD,
		       ST_CS_HD * sizeof(float));
	}
	if (zllm_ctxshift_apply_fp32(&norm_cfg, g_st_k_f32, g_st_v_f32,
				     seq_len, drop, &new_len) != 0) {
		return -7;
	}
	st_apply_fwd_rope(q_raw, q_orig, ST_CS_HD, norm_cfg.rot_dim, norm_cfg.rope_kind,
			  norm_cfg.default_rope_theta, freq_factors, query_pos);
	st_apply_fwd_rope(q_raw, q_shift, ST_CS_HD, norm_cfg.rot_dim, norm_cfg.rope_kind,
			  norm_cfg.default_rope_theta, freq_factors, query_pos - drop);
	for (uint32_t j = ZLLM_CS_KEEP_DEFAULT + drop; j < seq_len; ++j) {
		float dot_orig = st_dot_f32(q_orig, g_st_k_ref + (size_t)j * ST_CS_HD, ST_CS_HD);
		float dot_shift = st_dot_f32(q_shift, g_st_k_f32 + (size_t)(j - drop) * ST_CS_HD,
					     ST_CS_HD);

		if (fabsf(dot_orig - dot_shift) >= 1e-5f) {
			return -8;
		}
	}

	/* 4. RK3588 CNA native FP16 KV layout test (ZLLM_CS_KV_RKNPU_FP16). */
	struct zllm_ctxshift_cfg npu_cfg = {
		.n_layers = 1U,
		.n_kv_heads = 1U,
		.head_dim = ST_CS_NPU_HD,
		.rot_dim = ST_CS_NPU_HD,
		.max_seq = 24U,
		.cap_seq = ST_CS_NPU_CAP,
		.keep_sink = ZLLM_CS_KEEP_DEFAULT,
		.rope_kind = ZLLM_CS_ROPE_NEOX,
		.default_rope_theta = 1000000.0,
		.rope_scale = 1.0,
		.rope_freq_factors = NULL,
		.layer_cfgs = NULL,
		.has_recurrent_layers = false,
	};

	memset(g_st_k_npu, 0, sizeof(g_st_k_npu));
	memset(g_st_v_npu, 0, sizeof(g_st_v_npu));
	for (uint32_t p = 0U; p < 24U; ++p) {
		for (uint32_t d = 0U; d < ST_CS_NPU_HD; ++d) {
			k_raw[d] = st_rand_unit(&rng) * 0.5f;
		}
		st_apply_fwd_rope(k_raw, g_st_k_ref + (size_t)p * ST_CS_NPU_HD,
				  ST_CS_NPU_HD, ST_CS_NPU_HD, ZLLM_CS_ROPE_NEOX,
				  1000000.0, NULL, p);
		for (uint32_t d = 0U; d < ST_CS_NPU_HD; ++d) {
			g_st_k_npu[rknpu_k_idx(p, d, ST_CS_NPU_HD)] =
				zllm_cs_f32_to_f16(g_st_k_ref[(size_t)p * ST_CS_NPU_HD + d]);
			g_st_v_npu[rknpu_v_idx(p, d, ST_CS_NPU_HD)] =
				zllm_cs_f32_to_f16((float)(p * 32U + d) * 0.05f);
		}
	}
	if (zllm_ctxshift_apply(&npu_cfg, ZLLM_CS_KV_RKNPU_FP16, g_st_k_npu, g_st_v_npu,
				24U, drop, &new_len) != 0 || new_len != 16U) {
		return -9;
	}
	st_apply_fwd_rope(q_raw, q_orig, ST_CS_NPU_HD, ST_CS_NPU_HD,
			  ZLLM_CS_ROPE_NEOX, 1000000.0, NULL, 23U);
	st_apply_fwd_rope(q_raw, q_shift, ST_CS_NPU_HD, ST_CS_NPU_HD,
			  ZLLM_CS_ROPE_NEOX, 1000000.0, NULL, 23U - drop);
	for (uint32_t j = ZLLM_CS_KEEP_DEFAULT + drop; j < 24U; ++j) {
		float k_deq[ST_CS_NPU_HD];

		for (uint32_t d = 0U; d < ST_CS_NPU_HD; ++d) {
			k_deq[d] = zllm_cs_f16_to_f32(
				g_st_k_npu[rknpu_k_idx(j - drop, d, ST_CS_NPU_HD)]);
			uint16_t exp_v = zllm_cs_f32_to_f16((float)(j * 32U + d) * 0.05f);

			if (g_st_v_npu[rknpu_v_idx(j - drop, d, ST_CS_NPU_HD)] != exp_v) {
				return -10;
			}
		}
		float dot_orig = st_dot_f32(q_orig, g_st_k_ref + (size_t)j * ST_CS_NPU_HD,
					    ST_CS_NPU_HD);
		float dot_shift = st_dot_f32(q_shift, k_deq, ST_CS_NPU_HD);

		if (fabsf(dot_orig - dot_shift) >= 2e-3f) {
			return -11;
		}
	}

	/* 5. Verify planner & hybrid recurrent rejection. */
	struct zllm_ctxshift_state st;

	zllm_ctxshift_state_init(&st);
	zllm_ctxshift_note_turn(&st, 0U);
	zllm_ctxshift_note_turn(&st, 40U);
	zllm_ctxshift_note_turn(&st, 90U);
	zllm_ctxshift_note_turn(&st, 150U);

	struct zllm_ctxshift_cfg plan_cfg = norm_cfg;

	plan_cfg.max_seq = 256U;
	plan_cfg.cap_seq = 256U;
	uint32_t planned_drop = 0U;
	uint32_t turns_dropped = 0U;

	if (zllm_ctxshift_plan(&plan_cfg, &st, 220U, 40U, 70U,
			       &planned_drop, &turns_dropped) != 0 ||
	    turns_dropped != 2U || planned_drop != (90U - ZLLM_CS_KEEP_DEFAULT)) {
		return -12;
	}
	zllm_ctxshift_commit_turns(&st, planned_drop, turns_dropped);
	if (st.n_turns != 2U || st.turn_starts[0] != ZLLM_CS_KEEP_DEFAULT ||
	    st.turn_starts[1] != (150U - planned_drop)) {
		return -13;
	}

	plan_cfg.has_recurrent_layers = true;
	if (zllm_ctxshift_plan(&plan_cfg, &st, 220U, 40U, 70U,
			       &planned_drop, &turns_dropped) != -ENOTSUP) {
		return -14;
	}

	return 0;
}
