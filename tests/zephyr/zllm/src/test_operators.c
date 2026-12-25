/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/ztest.h>

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/util.h>

#include "llm_engine.h"
#include "llm_sessions.h"
#include "zllm_arena.h"
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
#include "w4.h"
#endif
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_attn.h"
#include "rknpu_dcomp.h"
#include "rknpu_device.h"
#include "rknpu_regs.h"
#endif

static uint32_t lcg_next(uint32_t *state)
{
	uint32_t x = *state;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static float rand_sym(uint32_t *state, float scale)
{
	uint32_t r = lcg_next(state) & 0xffffU;

	return (((float)r * (2.0f / 65535.0f)) - 1.0f) * scale;
}

static uint16_t f32_to_f16_bits(float f)
{
	uint32_t x;

	memcpy(&x, &f, sizeof(x));
	uint32_t sign = (x >> 16) & 0x8000U;
	int32_t exp = (int32_t)((x >> 23) & 0xffU) - 127 + 15;
	uint32_t mant = x & 0x7fffffU;

	if (exp <= 0) {
		return (uint16_t)sign;
	}
	if (exp >= 31) {
		return (uint16_t)(sign | 0x7bffU);
	}
	uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);

	if ((mant & 0x1000U) && ((mant & 0x0fffU) || (h & 1U))) {
		h++;
	}
	return (uint16_t)h;
}

static float f16_bits_to_f32(uint16_t h)
{
	uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
	uint32_t exp = (h >> 10) & 0x1fU;
	uint32_t mant = h & 0x3ffU;
	uint32_t bits;

	if (exp == 0U) {
		if (mant == 0U) {
			bits = sign;
		} else {
			int e = -14;

			while ((mant & 0x400U) == 0U) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3ffU;
			bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
		}
	} else if (exp == 31U) {
		bits = sign | 0x7f800000U | (mant << 13);
	} else {
		bits = sign | ((exp + 112U) << 23) | (mant << 13);
	}

	float out;

	memcpy(&out, &bits, sizeof(out));
	return out;
}

/* Shared scratch buffers in BSS (<= 160 KiB) so test threads use minimal stack. */
#define ST_MAX_DIM  3072U
#define ST_MM_M     8U
#define ST_MM_K     256U

static float st_x[ST_MAX_DIM] __aligned(64);
static float st_w[ST_MAX_DIM] __aligned(64);
static float st_res[ST_MAX_DIM] __aligned(64);
static float st_out[ST_MAX_DIM] __aligned(64);
static float st_ref[ST_MAX_DIM] __aligned(64);
static int8_t st_xq[ST_MAX_DIM] __aligned(64);
static float st_xs[ST_MAX_DIM / 32U] __aligned(64);
static uint8_t st_q8_v1[ST_MM_M * (ST_MM_K + (ST_MM_K / 32U) * 4U)] __aligned(64);
static uint8_t st_q8_v2[ST_MM_M * (ST_MM_K + (ST_MM_K / 32U) * 2U)] __aligned(64);
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
static uint8_t st_w4_packed[ST_MM_M * (ST_MM_K / 32U) * 18U + 64U] __aligned(64);
#endif
static float st_attn_vals[33U * 128U] __aligned(64);
static float st_attn_scores[33U] __aligned(64);

static int test_rmsnorm(void)
{
	static const uint32_t dims[] = { 128U, 1024U, 3072U };
	const float eps = 1e-6f;
	uint32_t rng = 0x13579bdfU;

	for (size_t d = 0U; d < ARRAY_SIZE(dims); ++d) {
		uint32_t n = dims[d];
		double ss = 0.0;

		for (uint32_t i = 0U; i < n; ++i) {
			st_x[i] = rand_sym(&rng, 2.0f);
			st_w[i] = 0.5f + rand_sym(&rng, 0.4f);
			ss += (double)st_x[i] * (double)st_x[i];
		}

		double inv = 1.0 / sqrt(ss / (double)n + (double)eps);

		rmsnorm_arm64(st_out, st_x, st_w, n, eps);
		for (uint32_t i = 0U; i < n; ++i) {
			double ref = (double)st_x[i] * inv * (double)st_w[i];
			double err = fabs((double)st_out[i] - ref);

			if (err > 1e-5) {
				printf("[zllm-test] rmsnorm n=%u i=%u got=%.7f ref=%.7f\n",
				       n, i, (double)st_out[i], ref);
				return -EIO;
			}
		}

		ss = 0.0;
		for (uint32_t i = 0U; i < n; ++i) {
			st_res[i] = rand_sym(&rng, 1.5f);
			st_ref[i] = st_x[i] + st_res[i];
			ss += (double)st_ref[i] * (double)st_ref[i];
		}
		inv = 1.0 / sqrt(ss / (double)n + (double)eps);

		rmsnorm_add_arm64(st_out, st_x, st_w, n, st_res, eps);
		for (uint32_t i = 0U; i < n; ++i) {
			double ref_norm = (double)st_ref[i] * inv * (double)st_w[i];

			if (fabs((double)st_x[i] - (double)st_ref[i]) > 1e-6 ||
			    fabs((double)st_out[i] - ref_norm) > 1e-5) {
				printf("[zllm-test] rmsnorm_add n=%u i=%u mismatch\n", n, i);
				return -EIO;
			}
		}
	}
	return 0;
}

static int test_vec_and_attention_ops(void)
{
	uint32_t rng = 0x2468ace1U;
	const uint32_t n = 1024U;
	double dot_ref = 0.0;

	for (uint32_t i = 0U; i < n; ++i) {
		st_x[i] = rand_sym(&rng, 3.0f);
		st_w[i] = rand_sym(&rng, 3.0f);
		st_out[i] = st_x[i];
		st_ref[i] = st_x[i] + st_w[i];
		dot_ref += (double)st_x[i] * (double)st_w[i];
	}

	float dot_got = dot_f32_arm64(st_x, st_w, n);

	if (fabs((double)dot_got - dot_ref) > 1e-3) {
		printf("[zllm-test] dot_f32 got=%.6f ref=%.6f\n", (double)dot_got, dot_ref);
		return -EIO;
	}

	vec_add_arm64(st_out, st_w, n);
	for (uint32_t i = 0U; i < n; ++i) {
		if (fabs((double)st_out[i] - (double)st_ref[i]) > 1e-5) {
			printf("[zllm-test] vec_add mismatch at %u\n", i);
			return -EIO;
		}
	}

	const float alpha = -0.375f;

	for (uint32_t i = 0U; i < n; ++i) {
		st_out[i] = st_x[i];
		st_ref[i] = st_x[i] + alpha * st_w[i];
	}
	saxpy_f32_arm64(st_out, st_w, n, alpha);
	for (uint32_t i = 0U; i < n; ++i) {
		if (fabs((double)st_out[i] - (double)st_ref[i]) > 1e-5) {
			printf("[zllm-test] saxpy mismatch at %u\n", i);
			return -EIO;
		}
	}

	static const uint32_t counts[] = { 1U, 7U, 33U };

	for (size_t ci = 0U; ci < ARRAY_SIZE(counts); ++ci) {
		uint32_t cnt = counts[ci];
		double sum_w = 0.0;

		for (uint32_t t = 0U; t < cnt; ++t) {
			st_attn_scores[t] = 0.1f + (float)(lcg_next(&rng) & 0xffU) / 255.0f;
			sum_w += (double)st_attn_scores[t];
			for (uint32_t d = 0U; d < 128U; ++d) {
				st_attn_vals[t * 128U + d] = rand_sym(&rng, 2.0f);
			}
		}
		for (uint32_t t = 0U; t < cnt; ++t) {
			st_attn_scores[t] = (float)((double)st_attn_scores[t] / sum_w);
		}

		attention_values_128_arm64(st_out, st_attn_vals, st_attn_scores, cnt);
		for (uint32_t d = 0U; d < 128U; ++d) {
			double acc = 0.0;

			for (uint32_t t = 0U; t < cnt; ++t) {
				acc += (double)st_attn_scores[t] *
				       (double)st_attn_vals[t * 128U + d];
			}
			if (fabs((double)st_out[d] - acc) > 1e-4) {
				printf("[zllm-test] attention_values_128 cnt=%u d=%u got=%.6f ref=%.6f\n",
				       cnt, d, (double)st_out[d], acc);
				return -EIO;
			}
		}
	}
	return 0;
}

static int test_q8_quant_dequant(void)
{
	uint32_t rng = 0x517cc1b7U;
	const uint32_t k = 1024U;

	for (uint32_t i = 0U; i < k; ++i) {
		/* Keep block 3 all-zero to verify zero-scale handling. */
		st_x[i] = (i >= 96U && i < 128U) ? 0.0f : rand_sym(&rng, 4.0f);
	}

	quantize_x_q8_0_arm64(st_x, st_xq, st_xs, k);

	if (st_xs[3] != 0.0f) {
		printf("[zllm-test] q8 zero block scale=%.6f\n", (double)st_xs[3]);
		return -EIO;
	}
	for (uint32_t i = 96U; i < 128U; ++i) {
		if (st_xq[i] != 0) {
			printf("[zllm-test] q8 zero block elem=%d\n", (int)st_xq[i]);
			return -EIO;
		}
	}

	for (uint32_t b = 0U; b < k / 32U; ++b) {
		float scale = st_xs[b];

		for (uint32_t j = 0U; j < 32U; ++j) {
			uint32_t idx = b * 32U + j;
			float recon = (float)st_xq[idx] * scale;
			float tol = (scale > 0.0f) ? (0.55f * scale + 1e-5f) : 1e-6f;

			if (fabsf(recon - st_x[idx]) > tol) {
				printf("[zllm-test] q8 quant err idx=%u got=%.5f ref=%.5f\n",
				       idx, (double)recon, (double)st_x[idx]);
				return -EIO;
			}
		}
	}

	/* Verify v1 (FP32 scales) and v2 (FP16 scales) row dequantization. */
	uint8_t row_v1[1024U + 32U * 4U];
	uint8_t row_v2[1024U + 32U * 2U];

	memcpy(row_v1, st_xq, k);
	memcpy(row_v1 + k, st_xs, (k / 32U) * sizeof(float));
	dequant_row_q8_0_arm64(row_v1, st_out, k, 0U);
	for (uint32_t i = 0U; i < k; ++i) {
		float ref = (float)st_xq[i] * st_xs[i / 32U];

		if (fabsf(st_out[i] - ref) > 1e-5f) {
			printf("[zllm-test] dequant v1 mismatch at %u\n", i);
			return -EIO;
		}
	}

	memcpy(row_v2, st_xq, k);
	for (uint32_t b = 0U; b < k / 32U; ++b) {
		uint16_t h = f32_to_f16_bits(st_xs[b]);

		memcpy(row_v2 + k + b * 2U, &h, sizeof(h));
	}
	dequant_row_q8_0_arm64(row_v2, st_out, k, 1U);
	for (uint32_t i = 0U; i < k; ++i) {
		uint16_t h;

		memcpy(&h, row_v2 + k + (i / 32U) * 2U, sizeof(h));
		float ref = (float)st_xq[i] * f16_bits_to_f32(h);

		if (fabsf(st_out[i] - ref) > 1e-5f) {
			printf("[zllm-test] dequant v2 mismatch at %u\n", i);
			return -EIO;
		}
	}
	return 0;
}

static int test_q8_matmul_and_w4(void)
{
	uint32_t rng = 0x85ebca6bU;
	const uint32_t m = ST_MM_M;
	const uint32_t k = ST_MM_K;
	const uint32_t nb = k / 32U;
	const uint32_t stride_v1 = k + nb * 4U;
	const uint32_t stride_v2 = k + nb * 2U;

	for (uint32_t i = 0U; i < k; ++i) {
		st_x[i] = rand_sym(&rng, 1.5f);
	}
	quantize_x_q8_0_arm64(st_x, st_xq, st_xs, k);

	for (uint32_t r = 0U; r < m; ++r) {
		uint8_t *rv1 = st_q8_v1 + r * stride_v1;
		uint8_t *rv2 = st_q8_v2 + r * stride_v2;
		int8_t *q1 = (int8_t *)rv1;
		int8_t *q2 = (int8_t *)rv2;

		for (uint32_t i = 0U; i < k; ++i) {
			int8_t q = (int8_t)((int)(lcg_next(&rng) % 255U) - 127);

			q1[i] = q;
			q2[i] = q;
		}
		for (uint32_t b = 0U; b < nb; ++b) {
			float s = 0.002f + (float)(lcg_next(&rng) & 0xffU) * 0.0001f;
			uint16_t hs = f32_to_f16_bits(s);
			float s_fp16 = f16_bits_to_f32(hs);

			memcpy(rv1 + k + b * 4U, &s_fp16, sizeof(s_fp16));
			memcpy(rv2 + k + b * 2U, &hs, sizeof(hs));
		}
	}

	for (uint32_t r = 0U; r < m; ++r) {
		const uint8_t *rv2 = st_q8_v2 + r * stride_v2;
		const int8_t *wq = (const int8_t *)rv2;
		double acc = 0.0;

		for (uint32_t b = 0U; b < nb; ++b) {
			uint16_t hs;
			int32_t dot = 0;

			memcpy(&hs, rv2 + k + b * 2U, sizeof(hs));
			for (uint32_t j = 0U; j < 32U; ++j) {
				dot += (int32_t)wq[b * 32U + j] * (int32_t)st_xq[b * 32U + j];
			}
			acc += (double)dot * (double)f16_bits_to_f32(hs) * (double)st_xs[b];
		}
		st_ref[r] = (float)acc;
	}

	memset(st_out, 0, m * sizeof(float));
	matmul_q8_0_v1_range_arm64(st_q8_v1, st_xq, st_xs, st_out, k, 0U, m);
	for (uint32_t r = 0U; r < m; ++r) {
		if (fabsf(st_out[r] - st_ref[r]) > 1e-3f) {
			printf("[zllm-test] matmul_q8_v1 r=%u got=%.6f ref=%.6f\n",
			       r, (double)st_out[r], (double)st_ref[r]);
			return -EIO;
		}
	}

	memset(st_out, 0, m * sizeof(float));
	matmul_q8_0_v2_range_arm64(st_q8_v2, st_xq, st_xs, st_out, k, 0U, m);
	for (uint32_t r = 0U; r < m; ++r) {
		if (fabsf(st_out[r] - st_ref[r]) > 1e-3f) {
			printf("[zllm-test] matmul_q8_v2 r=%u got=%.6f ref=%.6f\n",
			       r, (double)st_out[r], (double)st_ref[r]);
			return -EIO;
		}
	}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	memset(st_w4_packed, 0, sizeof(st_w4_packed));
	w4_pack(st_w4_packed, st_q8_v2, m, k, 0U, 1U);
	memset(st_out, 0, m * sizeof(float));
	w4_matmul(st_w4_packed, st_xq, st_xs, st_out, k, 0U, m);

	/* Verify W4 outputs stay strongly correlated with Q8 reference (cos > 0.98). */
	double dot_cc = 0.0, norm_ref = 0.0, norm_got = 0.0;

	for (uint32_t r = 0U; r < m; ++r) {
		dot_cc += (double)st_out[r] * (double)st_ref[r];
		norm_ref += (double)st_ref[r] * (double)st_ref[r];
		norm_got += (double)st_out[r] * (double)st_out[r];
	}
	double cos_w4 = (norm_ref > 0.0 && norm_got > 0.0)
			? (dot_cc / sqrt(norm_ref * norm_got)) : 0.0;

	if (cos_w4 < 0.98) {
		printf("[zllm-test] w4_matmul cos=%.6f (< 0.98)\n", cos_w4);
		return -EIO;
	}
#endif
	return 0;
}

static int test_sampling(void)
{
	float logits[16] = {
		-5.0f, -2.5f, 0.1f, -9.0f, 3.25f, 3.25f, 1.0f, -0.5f,
		-3.0f, 0.0f, 4.75f, 2.0f, -1.0f, 4.5f, -4.0f, 0.25f,
	};
	float probs[16];

	if (llm_sample_greedy(logits, 16U) != 10U) {
		return -EIO;
	}

	/* Sharp peak at index 10 should always be sampled at low temperature. */
	float sharp[16];

	for (uint32_t i = 0U; i < 16U; ++i) {
		sharp[i] = (i == 10U) ? 20.0f : -20.0f;
	}
	uint64_t rng = 123456789ULL;
	uint32_t tok = llm_sample_topp(sharp, probs, 16U, 0.2f, 0.9f, &rng);

	if (tok != 10U) {
		return -EIO;
	}

	/* Regular sampling must return a valid index within [0, 16). */
	for (uint32_t iter = 0U; iter < 8U; ++iter) {
		float work[16];

		memcpy(work, logits, sizeof(work));
		tok = llm_sample_topp(work, probs, 16U, 0.8f, 0.95f, &rng);
		if (tok >= 16U) {
			return -EIO;
		}
	}
	return 0;
}

/*
 * Build a minimal valid .asmbin v2 model in arena memory (dim=128, hidden=128,
 * 1 layer, 2 Q heads, 1 KV head, head_dim=128, vocab=260, max_seq=32) to test
 * tokenizer BPE merges, weight packing, prefill vs decode parity, and sessions.
 */
static void fill_q8_v2_matrix(uint8_t *dst, uint32_t rows, uint32_t cols, uint32_t *rng)
{
	uint32_t nb = cols / 32U;
	uint32_t stride = cols + nb * 2U;

	for (uint32_t r = 0U; r < rows; ++r) {
		uint8_t *row = dst + (size_t)r * stride;
		int8_t *q = (int8_t *)row;

		for (uint32_t c = 0U; c < cols; ++c) {
			q[c] = (int8_t)((int)(lcg_next(rng) % 63U) - 31);
		}
		for (uint32_t b = 0U; b < nb; ++b) {
			uint16_t hs = f32_to_f16_bits(0.005f);

			memcpy(row + cols + b * 2U, &hs, sizeof(hs));
		}
	}
}

static uint64_t st_align64(uint64_t v)
{
	return (v + 63ULL) & ~63ULL;
}

static int test_mini_transformer_and_tokenizer(void)
{
	/* Place synthetic model and arena inside Zone B (works on both DT and fallback arenas). */
	size_t zone_cap = zllm_arena_zone_capacity(ZLLM_ARENA_MODEL);
	uint8_t *base = (uint8_t *)zllm_arena_zone_base(ZLLM_ARENA_MODEL);

	if (!base || zone_cap < 11U * 1024U * 1024U) {
		return -ENOTSUP;
	}
	zllm_arena_reset_model();

	const uint64_t model_cap = 9U * 1024U * 1024U;
	uint8_t *model_buf = base;
	uint8_t *arena_buf = base + model_cap;
	const uint64_t arena_cap = (uint64_t)(zone_cap - model_cap);

	const uint32_t dim = 128U;
	const uint32_t hidden = 128U;
	const uint32_t n_heads = 2U;
	const uint32_t n_kv_heads = 1U;
	const uint32_t head_dim = 128U;
	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	const uint32_t vocab = 260U;
	const uint32_t ht_slots = 1U << (64U - HT_SHIFT); /* 524,288 slots = 8 MiB */
	const uint32_t dim_stride = dim + dim / 16U;
	const uint32_t qdim_stride = q_dim + q_dim / 16U;

	memset(model_buf, 0, sizeof(asmbin_header_t));

	uint64_t off = st_align64(sizeof(asmbin_header_t));
	uint64_t off_tokenizer = off;
	tok_header_t *tokh = (tok_header_t *)(model_buf + off_tokenizer);

	uint64_t tok_off = st_align64(sizeof(tok_header_t));

	tokh->off_b2t = tok_off;
	uint32_t *b2t = (uint32_t *)(model_buf + off_tokenizer + tok_off);

	for (uint32_t b = 0U; b < 256U; ++b) {
		b2t[b] = b;
	}
	tok_off = st_align64(tok_off + 256U * sizeof(uint32_t));

	tokh->off_offsets = tok_off;
	uint32_t *tok_offs = (uint32_t *)(model_buf + off_tokenizer + tok_off);

	tok_off = st_align64(tok_off + (vocab + 1U) * sizeof(uint32_t));
	tokh->off_bytes = tok_off;
	uint8_t *tok_bytes = model_buf + off_tokenizer + tok_off;

	uint32_t byte_pos = 0U;

	for (uint32_t i = 0U; i < 256U; ++i) {
		tok_offs[i] = byte_pos;
		tok_bytes[byte_pos++] = (uint8_t)i;
	}
	/* Merged tokens: 256="ab", 257="abc", 258="cd", 259="abcd". */
	static const char *const extra_toks[4] = { "ab", "abc", "cd", "abcd" };

	for (uint32_t i = 0U; i < 4U; ++i) {
		size_t l = strlen(extra_toks[i]);

		tok_offs[256U + i] = byte_pos;
		memcpy(tok_bytes + byte_pos, extra_toks[i], l);
		byte_pos += (uint32_t)l;
	}
	tok_offs[vocab] = byte_pos;

	tok_off = st_align64(tok_off + byte_pos);
	tokh->off_ht = tok_off;
	merge_entry_t *ht = (merge_entry_t *)(model_buf + off_tokenizer + tok_off);

	for (uint32_t i = 0U; i < ht_slots; ++i) {
		ht[i].key = 0ULL;
		ht[i].merged_id = 0U;
		ht[i].rank = HT_EMPTY_RANK;
	}

	/* Insert BPE merges: ('a','b')->256 (rank 0), ('c','d')->258 (rank 1), (256,258)->259 (rank 2). */
	static const struct {
		uint32_t a;
		uint32_t b;
		uint32_t merged;
		uint32_t rank;
	} merges[] = {
		{ 'a', 'b', 256U, 0U },
		{ 'c', 'd', 258U, 1U },
		{ 256U, 258U, 259U, 2U },
		{ 256U, 'c', 257U, 3U },
	};

	for (size_t i = 0U; i < ARRAY_SIZE(merges); ++i) {
		uint64_t key = ((uint64_t)merges[i].a << 32) | merges[i].b;
		uint32_t slot = (uint32_t)((key * FIB_MULT_64) >> HT_SHIFT);

		while (ht[slot].rank != HT_EMPTY_RANK) {
			slot = (slot + 1U) & (ht_slots - 1U);
		}
		ht[slot].key = key;
		ht[slot].merged_id = merges[i].merged;
		ht[slot].rank = merges[i].rank;
	}

	off = st_align64(off_tokenizer + tok_off + (uint64_t)ht_slots * sizeof(merge_entry_t));

	uint32_t rng = 0x9e3779b9U;
	uint64_t off_embed = off;

	fill_q8_v2_matrix(model_buf + off_embed, vocab, dim, &rng);
	off = st_align64(off_embed + (uint64_t)vocab * dim_stride);

	uint64_t off_layers = off;
	float *norms = (float *)(model_buf + off_layers);
	uint32_t norm_elems = dim + head_dim + head_dim + dim;

	for (uint32_t i = 0U; i < norm_elems; ++i) {
		norms[i] = 1.0f;
	}
	off = st_align64(off_layers + (uint64_t)norm_elems * sizeof(float));
	fill_q8_v2_matrix(model_buf + off, q_dim, dim, &rng);
	off = st_align64(off + (uint64_t)q_dim * dim_stride);
	fill_q8_v2_matrix(model_buf + off, kv_dim, dim, &rng);
	off = st_align64(off + (uint64_t)kv_dim * dim_stride);
	fill_q8_v2_matrix(model_buf + off, kv_dim, dim, &rng);
	off = st_align64(off + (uint64_t)kv_dim * dim_stride);
	fill_q8_v2_matrix(model_buf + off, dim, q_dim, &rng);
	off = st_align64(off + (uint64_t)dim * qdim_stride);
	fill_q8_v2_matrix(model_buf + off, hidden, dim, &rng);
	off = st_align64(off + (uint64_t)hidden * dim_stride);
	fill_q8_v2_matrix(model_buf + off, hidden, dim, &rng);
	off = st_align64(off + (uint64_t)hidden * dim_stride);
	fill_q8_v2_matrix(model_buf + off, dim, hidden, &rng);
	off = st_align64(off + (uint64_t)dim * dim_stride);

	uint64_t layer_stride = off - off_layers;
	uint64_t off_final_norm = off;
	float *fnorm = (float *)(model_buf + off_final_norm);

	for (uint32_t i = 0U; i < dim; ++i) {
		fnorm[i] = 1.0f;
	}
	off = st_align64(off_final_norm + (uint64_t)dim * sizeof(float));
	if (off > model_cap) {
		return -ENOMEM;
	}

	asmbin_header_t *hdr = (asmbin_header_t *)model_buf;

	hdr->magic = ASMBIN_MAGIC;
	hdr->version = ASMBIN_VERSION_V2;
	hdr->dim = dim;
	hdr->hidden_dim = hidden;
	hdr->n_layers = 1U;
	hdr->n_heads = n_heads;
	hdr->n_kv_heads = n_kv_heads;
	hdr->head_dim = head_dim;
	hdr->vocab_size = vocab;
	hdr->max_seq_len = 32U;
	hdr->rms_eps = 1e-6f;
	hdr->rope_theta = 1000000.0f;
	hdr->eos_1 = 255U;
	hdr->eos_2 = 254U;
	hdr->ht_mask = ht_slots - 1U;
	hdr->flags = HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES;
	hdr->off_tokenizer = off_tokenizer;
	hdr->off_embed = off_embed;
	hdr->off_layers = off_layers;
	hdr->layer_stride = layer_stride;
	hdr->off_final_norm = off_final_norm;
	hdr->file_size = off;

	int rc = llm_model_init(model_buf, model_cap, arena_buf, arena_cap, 32U);

	if (rc != 0) {
		printf("[zllm-test] mini llm_model_init failed (%d)\n", rc);
		return rc;
	}
	llm_sessions_init();
	rc = tp_init(arch_num_cpus());
	if (rc != 0 && rc != -EALREADY) {
		/* Ignore if worker threads are already running from a prior run. */
		if (tp_get_threads() == 0U) {
			g_llm.ready = false;
			return rc;
		}
	}
	tp_set_threads(1U);
	llm_prepare_weights(arena_cap);

	/* 1. Verify BPE merge order ("abcd" -> [259], "abce" -> [257, 'e']). */
	uint32_t toks[16];
	uint32_t n1 = tok_encode_bpe((const uint8_t *)"abcd", 4U, toks, 16U);

	if (n1 != 1U || toks[0] != 259U) {
		printf("[zllm-test] bpe abcd got n=%u tok0=%u\n", n1, toks[0]);
		g_llm.ready = false;
		return -EIO;
	}
	uint32_t blen = 0U;
	const uint8_t *bptr = tok_get_bytes(259U, &blen);

	if (!bptr || blen != 4U || memcmp(bptr, "abcd", 4U) != 0) {
		g_llm.ready = false;
		return -EIO;
	}

	uint32_t n2 = tok_encode_bpe((const uint8_t *)"abce", 4U, toks, 16U);

	if (n2 != 2U || toks[0] != 257U || toks[1] != (uint32_t)'e') {
		printf("[zllm-test] bpe abce got n=%u [%u,%u]\n", n2, toks[0], toks[1]);
		g_llm.ready = false;
		return -EIO;
	}

	/* 2. Verify batched prefill vs sequential single-token decode parity. */
	const uint32_t prompt_toks[4] = { 10U, 20U, 30U, 40U };
	float seq_logits[260];

	tp_enter_active();
	g_llm.need_logits = true;
	llm_reset_kv();
	for (uint32_t i = 0U; i < 4U; ++i) {
		llm_forward(prompt_toks[i], i, i == 3U);
		g_llm.kv_pos++;
	}
	memcpy(seq_logits, g_llm.buf_logits, vocab * sizeof(float));
	uint32_t seq_tok = g_llm.greedy_token;

	llm_reset_kv();
	llm_prefill(prompt_toks, 4U);
	uint32_t pf_tok = g_llm.greedy_token;
	float max_diff = 0.0f;

	for (uint32_t i = 0U; i < vocab; ++i) {
		float d = fabsf(g_llm.buf_logits[i] - seq_logits[i]);

		if (d > max_diff) {
			max_diff = d;
		}
	}
	g_llm.need_logits = false;
	tp_leave_active();

	if (pf_tok != seq_tok || max_diff > 1e-3f) {
		printf("[zllm-test] prefill/decode parity mismatch: pf=%u seq=%u diff=%.6f\n",
		       pf_tok, seq_tok, (double)max_diff);
		g_llm.ready = false;
		return -EIO;
	}

	/* 3. Verify multi-session slot isolation and L3 safety block. */
	if (llm_sessions_attach(LLM_SLOT_LINUX_MON) != 0 ||
	    llm_sessions_active() != LLM_SLOT_LINUX_MON) {
		g_llm.ready = false;
		return -EIO;
	}
	llm_sessions_detach();
	if (llm_sessions_active() != LLM_SLOT_COORDINATOR) {
		g_llm.ready = false;
		return -EIO;
	}
	if (llm_vm_action("linux", "format_disk") != 0 ||
	    llm_vm_action("unknown_vm", "restart") != -EINVAL) {
		printf("[zllm-test] L3 policy or invalid vm check failed\n");
		g_llm.ready = false;
		return -EIO;
	}
	uint32_t unread_before = llm_mailbox_unread_count(LLM_SLOT_COORDINATOR);

	if (llm_mailbox_post(LLM_SLOT_LINUX_MON, LLM_SLOT_COORDINATOR,
			     "linux", "selftest", "INFO", "mailbox_ok") != 0 ||
	    llm_mailbox_unread_count(LLM_SLOT_COORDINATOR) <= unread_before) {
		printf("[zllm-test] mailbox post check failed\n");
		g_llm.ready = false;
		return -EIO;
	}

	/* Detach synthetic model so interactive `zllm start` sees a clean state. */
	g_llm.ready = false;
	return 0;
}

#ifdef CONFIG_LLM_RKNPU
static int dcomp_decode_tile_ref(const uint8_t *encoded, uint32_t tile_n, uint32_t k,
				 const uint32_t amounts[16], int8_t *decoded_out)
{
	static const uint8_t pats[8] = { 0U, 1U, 7U, 3U, 6U, 10U, 18U, 2U };
	static const uint8_t lens[8] = { 2U, 2U, 3U, 3U, 3U,  4U,  5U, 5U };
	const uint32_t nb_count = tile_n / 32U;
	const uint32_t kb_count = k / 32U;
	uint8_t *dst = (uint8_t *)decoded_out;
	size_t lane_off = 0U;

	for (uint32_t lane = 0U; lane < RKNPU_DCOMP_LANES; ++lane) {
		const uint8_t *lp = encoded + lane_off;
		uint8_t modal = lp[1];
		uint8_t book[8];

		for (uint32_t i = 0U; i < 8U; ++i) {
			book[i] = (uint8_t)((lp[4U + (i >> 1U)] >> ((i & 1U) * 4U)) & 0x0fU);
		}

		size_t bit_pos = 128U; /* 16-byte lane header */
		size_t lane_bytes = (((size_t)amounts[lane] + 1U) * 16U + 63U) & ~(size_t)63U;
		const uint32_t parity = lane >> 3U;
		const uint32_t quad_off = (lane & 7U) * 4U;

		for (uint32_t nb = 0U; nb < nb_count; ++nb) {
			for (uint32_t kb = 0U; kb < kb_count; ++kb) {
				uint8_t *blk = dst + ((size_t)nb * kb_count + kb) * 1024U;

				for (uint32_t half = 0U; half < 2U; ++half) {
					uint8_t *hp = blk + (size_t)half * 512U +
						      (size_t)parity * 32U + quad_off;

					for (uint32_t group = 0U; group < 8U; ++group) {
						uint8_t *p = hp + (size_t)group * 64U;

						for (uint32_t j = 0U; j < 4U; ++j) {
							uint32_t bits = 0U;

							for (uint32_t bi = 0U; bi < 16U; ++bi) {
								size_t bp = bit_pos + bi;

								if ((bp >> 3U) < lane_bytes) {
									uint32_t bval =
										(lp[bp >> 3U] >>
										 (bp & 7U)) &
										1U;
									bits |= bval << bi;
								}
							}
							int match = -1;

							for (uint32_t idx = 0U; idx < 8U; ++idx) {
								uint32_t mask = (1U << lens[idx]) -
										1U;

								if ((bits & mask) == pats[idx]) {
									match = (int)idx;
									break;
								}
							}
							if (match < 0) {
								return -EIO;
							}
							uint32_t w = book[match];
							uint32_t pfx = lens[match];
							uint32_t sign = (bits >> pfx) & 1U;
							uint32_t mag = 0U;

							if (w == 1U) {
								mag = 1U;
							} else if (w > 1U) {
								uint32_t low =
									(bits >> (pfx + 1U)) &
									((1U << (w - 1U)) - 1U);
								mag = (1U << (w - 1U)) | low;
							}
							uint32_t res = sign ? (255U - mag) : mag;

							p[j] = (uint8_t)(res + modal);
							bit_pos += pfx + 1U +
								   ((w > 1U) ? (w - 1U) : 0U);
						}
					}
				}
			}
		}
		lane_off += lane_bytes;
	}
	return 0;
}

static int test_rknpu_dcomp(void)
{
	static int8_t src_tile[64U * 64U] __aligned(64);
	static uint8_t enc_buf[64U * 64U + 1024U] __aligned(64);
	static int8_t dec_tile[64U * 64U] __aligned(64);
	uint32_t amounts[16];
	bool compressed = false;
	uint32_t rng = 0xc2b2ae35U;

	/* 1. Compressible weight tile (small residuals around modal value). */
	for (size_t i = 0U; i < sizeof(src_tile); ++i) {
		uint32_t r = lcg_next(&rng);

		src_tile[i] = ((r & 3U) != 0U) ? 0 : (int8_t)((int)(r % 7U) - 3);
	}
	size_t nbytes = rknpu_dcomp_encode_tile(src_tile, 64U, 64U, enc_buf, sizeof(enc_buf),
						amounts, &compressed);
	if (nbytes == 0U || !compressed || nbytes >= sizeof(src_tile)) {
		printf("[zllm-test] dcomp expected compression (bytes=%zu, compressed=%d)\n",
		       nbytes, compressed ? 1 : 0);
		return -EIO;
	}
	memset(dec_tile, 0x5a, sizeof(dec_tile));
	if (dcomp_decode_tile_ref(enc_buf, 64U, 64U, amounts, dec_tile) != 0 ||
	    memcmp(src_tile, dec_tile, sizeof(src_tile)) != 0) {
		printf("[zllm-test] dcomp lossless round-trip mismatch\n");
		return -EIO;
	}

	/* 2. Uniform random tile should cleanly fall back to uncompressed raw copy. */
	for (size_t i = 0U; i < sizeof(src_tile); ++i) {
		src_tile[i] = (int8_t)(lcg_next(&rng) & 0xffU);
	}
	nbytes = rknpu_dcomp_encode_tile(src_tile, 64U, 64U, enc_buf, sizeof(enc_buf),
					 amounts, &compressed);
	if (nbytes != sizeof(src_tile) || compressed ||
	    memcmp(src_tile, enc_buf, sizeof(src_tile)) != 0) {
		printf("[zllm-test] dcomp raw fallback failed\n");
		return -EIO;
	}
	return 0;
}

#define ST_NPU_INT8_M    32U
#define ST_NPU_INT8_K    64U
#define ST_NPU_INT8_N    32U
#define ST_NPU_FP16_M    8U
#define ST_NPU_FP16_K    32U
#define ST_NPU_FP16_N    16U
#define ST_NPU_CMD_QWORDS 112U
#define ST_NPU_MAX_TASKS  6U

static uint64_t npu_st_regcmd[ST_NPU_MAX_TASKS][ST_NPU_CMD_QWORDS] __aligned(64);
static int8_t npu_st_i8_in[ST_NPU_INT8_M * ST_NPU_INT8_K] __aligned(64);
static int8_t npu_st_i8_wt[ST_NPU_MAX_TASKS][ST_NPU_INT8_N * ST_NPU_INT8_K] __aligned(64);
static int32_t npu_st_i8_out[ST_NPU_MAX_TASKS][ST_NPU_INT8_M * ST_NPU_INT8_N] __aligned(64);

static uint16_t npu_st_f16_in[ST_NPU_FP16_M * ST_NPU_FP16_K] __aligned(64);
static uint16_t npu_st_f16_wt[RKNPU_MAX_CORES][ST_NPU_FP16_N * ST_NPU_FP16_K] __aligned(64);
static uint32_t npu_st_f16_out[RKNPU_MAX_CORES][ST_NPU_FP16_M * ST_NPU_FP16_N] __aligned(64);

static uint32_t npu_emit_int8_nc1hwc0_regcmd(uint64_t *dst, uint32_t in_phys,
					     uint32_t wt_phys, uint32_t out_phys,
					     uint32_t next_addr, uint32_t next_qwords)
{
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 0x0eU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, (ST_NPU_INT8_M + 1U) << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, 0x09U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, (1U << 16) | ST_NPU_INT8_M);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1,
			       ((ST_NPU_INT8_K - 1U) << 16) | ST_NPU_INT8_K);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, ST_NPU_INT8_M);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, ST_NPU_INT8_N * ST_NPU_INT8_K);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, ST_NPU_INT8_K);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2,
			       (1U << 24) | (1U << 16) | ST_NPU_INT8_N);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, (11U << 4) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, 0x0bU);
	for (uint32_t reg = REG_CNA_CVT_CON1; reg <= REG_CNA_CVT_CON4; reg += 4U) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, reg, 1U << 16);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, in_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON2, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, 0x000f000fU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, 4U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, ST_NPU_INT8_M - 4U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, (1U << 16) | ST_NPU_INT8_M);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, ST_NPU_INT8_K);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, wt_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, 0x1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, (ST_NPU_INT8_M - 1U) << 16);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, ST_NPU_INT8_N - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, 4U << 29);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, ST_NPU_INT8_M << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, ST_NPU_INT8_M - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH,
			       ((ST_NPU_INT8_N - 1U) << 16) | (ST_NPU_INT8_N - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x7feU);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, ST_NPU_INT8_N - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, (ST_NPU_INT8_M - 1U) << 16);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x383U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, (ST_NPU_INT8_M * 8U) << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	idx += RKNPU_PC_TAIL_COUNT;
	return idx;
}

static uint32_t npu_emit_fp16_nc1hwc0_regcmd(uint64_t *dst, uint32_t in_phys,
					     uint32_t wt_phys, uint32_t out_phys,
					     uint32_t output_precision)
{
	uint32_t idx = npu_emit_int8_nc1hwc0_regcmd(dst, in_phys, wt_phys, out_phys, 0U, 0U);

	static const struct {
		uint32_t tgt;
		uint32_t reg;
		uint32_t val;
	} patches[] = {
		{ TGT_CNA, REG_CNA_CONV_CON1, 0x120U },
		{ TGT_CNA, REG_CNA_CONV_CON2, 0x90U },
		{ TGT_CNA, REG_CNA_DATA_SIZE0, (1U << 16) | ST_NPU_FP16_M },
		{ TGT_CNA, REG_CNA_DATA_SIZE1, ((ST_NPU_FP16_K - 1U) << 16) | ST_NPU_FP16_K },
		{ TGT_CNA, REG_CNA_DATA_SIZE3, ST_NPU_FP16_M },
		{ TGT_CNA, REG_CNA_WEIGHT_SIZE0, ST_NPU_FP16_N * ST_NPU_FP16_K * 2U },
		{ TGT_CNA, REG_CNA_WEIGHT_SIZE1, ST_NPU_FP16_K * 2U },
		{ TGT_CNA, REG_CNA_WEIGHT_SIZE2, (1U << 24) | (1U << 16) | ST_NPU_FP16_N },
		{ TGT_CNA, REG_CNA_DMA_CON1, 4U },
		{ TGT_CNA, REG_CNA_DMA_CON2, 4U },
		{ TGT_CNA, REG_CNA_FC_DATA_SIZE0, (1U << 16) | ST_NPU_FP16_M },
		{ TGT_CNA, REG_CNA_FC_DATA_SIZE1, ST_NPU_FP16_K },
		{ TGT_CORE, REG_CORE_MISC_CFG, 0x201U },
		{ TGT_CORE, REG_CORE_DATAOUT_SIZE_0, (ST_NPU_FP16_M - 1U) << 16 },
		{ TGT_CORE, REG_CORE_DATAOUT_SIZE_1, ST_NPU_FP16_N - 1U },
		{ TGT_DPU, REG_DPU_DST_SURF_STRIDE, ST_NPU_FP16_M << 4 },
		{ TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, ST_NPU_FP16_M - 1U },
		{ TGT_DPU, REG_DPU_DATA_CUBE_CH,
		  ((ST_NPU_FP16_N - 1U) << 16) | (ST_NPU_FP16_N - 1U) },
		{ TGT_DPU, REG_DPU_BS_OW_CFG, 0x125U },
		{ TGT_DPU, REG_DPU_WDMA_SIZE_0, ST_NPU_FP16_N - 1U },
		{ TGT_DPU, REG_DPU_WDMA_SIZE_1, (ST_NPU_FP16_M - 1U) << 16 },
		{ TGT_DPU, REG_DPU_SURFACE_ADD, (ST_NPU_FP16_M * 8U) << 4 },
	};

	for (size_t p = 0U; p < ARRAY_SIZE(patches); ++p) {
		for (uint32_t i = 0U; i < idx; ++i) {
			if ((uint32_t)(dst[i] >> 48) == patches[p].tgt &&
			    (uint32_t)(dst[i] & 0xffffU) == patches[p].reg) {
				dst[i] = RKNPU_CMD(patches[p].tgt, patches[p].reg, patches[p].val);
				break;
			}
		}
	}
	uint32_t fmt = (output_precision << 29) | (2U << 26) | 2U;
	uint32_t scale = 1U | (output_precision == 2U ? (1U << 16) : 0U);
	uint32_t ow_cfg = (output_precision == 2U) ? 0x125U : 0x36eU;
	uint32_t surf_add = (output_precision == 2U) ? ((ST_NPU_FP16_M * 2U) << 4)
						     : ((ST_NPU_FP16_M * 4U) << 4);

	for (uint32_t i = 0U; i < idx; ++i) {
		if ((uint32_t)(dst[i] >> 48) == TGT_DPU &&
		    (uint32_t)(dst[i] & 0xffffU) == REG_DPU_DATA_FORMAT) {
			dst[i] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, fmt);
		} else if ((uint32_t)(dst[i] >> 48) == TGT_DPU &&
			   (uint32_t)(dst[i] & 0xffffU) == REG_DPU_OUT_CVT_SCALE) {
			dst[i] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, scale);
		} else if ((uint32_t)(dst[i] >> 48) == TGT_DPU &&
			   (uint32_t)(dst[i] & 0xffffU) == REG_DPU_BS_OW_CFG) {
			dst[i] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, ow_cfg);
		} else if ((uint32_t)(dst[i] >> 48) == TGT_DPU &&
			   (uint32_t)(dst[i] & 0xffffU) == REG_DPU_SURFACE_ADD) {
			dst[i] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, surf_add);
		}
	}
	return idx;
}

static int test_npu_int8_gemm(uint32_t core_mask, uint32_t tasks_per_core, uint32_t submit_flags)
{
	uint32_t n_cores = (core_mask == RKNPU_CORE_MASK_ALL) ? RKNPU_MAX_CORES : 1U;
	uint32_t total_tasks = n_cores * tasks_per_core;
	int8_t ref_a[ST_NPU_INT8_M][ST_NPU_INT8_K];

	if (total_tasks > ST_NPU_MAX_TASKS) {
		return -EINVAL;
	}

	for (uint32_t r = 0U; r < ST_NPU_INT8_M; ++r) {
		for (uint32_t c = 0U; c < ST_NPU_INT8_K; ++c) {
			int8_t v = (int8_t)(((int)((r * 37U + c * 11U + 3U) % 31U)) - 15);

			ref_a[r][c] = v;
			size_t idx = (size_t)(c / 16U) * ST_NPU_INT8_M * 16U + r * 16U + (c % 16U);
			npu_st_i8_in[idx] = v;
		}
	}

	for (uint32_t t = 0U; t < total_tasks; ++t) {
		for (uint32_t n = 0U; n < ST_NPU_INT8_N; ++n) {
			for (uint32_t c = 0U; c < ST_NPU_INT8_K; ++c) {
				int8_t w = (int8_t)(((int)(((n + t * 7U) * 19U + c * 7U + 5U) %
							   29U)) -
						    14);
				size_t widx = (size_t)(n / 32U) * 32U * ST_NPU_INT8_K +
					      (size_t)(c / 32U) * 1024U + (size_t)(n % 32U) * 32U +
					      (c % 32U);
				npu_st_i8_wt[t][widx] = w;
			}
		}
		memset(npu_st_i8_out[t], 0xa5, sizeof(npu_st_i8_out[t]));
	}

	int err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_i8_in, sizeof(npu_st_i8_in));

	if (err == 0) {
		err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_i8_wt,
					total_tasks * sizeof(npu_st_i8_wt[0]));
	}
	if (err == 0) {
		err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_i8_out,
					total_tasks * sizeof(npu_st_i8_out[0]));
	}
	if (err != 0) {
		return err;
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES] = { 0 };
	uint32_t task_idx = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c))) {
			continue;
		}
		uint32_t first = task_idx;
		uint32_t first_qw = 0U;

		for (uint32_t k = 0U; k < tasks_per_core; ++k) {
			uint32_t t = first + k;
			uint32_t next_addr = (k + 1U < tasks_per_core)
					     ? (uint32_t)(uintptr_t)npu_st_regcmd[t + 1U]
					     : 0U;
			uint32_t qw = npu_emit_int8_nc1hwc0_regcmd(
				npu_st_regcmd[t], (uint32_t)(uintptr_t)npu_st_i8_in,
				(uint32_t)(uintptr_t)npu_st_i8_wt[t],
				(uint32_t)(uintptr_t)npu_st_i8_out[t],
				next_addr, next_addr ? 108U : 0U);
			if (k == 0U) {
				first_qw = qw;
			}
			task_idx++;
		}
		chains[c].first_addr = (uint32_t)(uintptr_t)npu_st_regcmd[first];
		chains[c].first_qwords = first_qw;
		chains[c].task_count = tasks_per_core;
		chains[c].clean_addr = (uint32_t)(uintptr_t)npu_st_regcmd[first];
		chains[c].clean_bytes = tasks_per_core * sizeof(npu_st_regcmd[0]);
		chains[c].done_mask = RKNPU_INT_DPU_DONE;
	}

	struct rknpu_device_stats before = { 0 };
	struct rknpu_device_stats after = { 0 };

	rknpu_device_get_stats(&before);
	err = rknpu_submit_chain(core_mask, chains, submit_flags, RKNPU_SUBMIT_TIMEOUT_US, NULL);
	rknpu_device_get_stats(&after);
	if (err != 0) {
		return err;
	}

	if (submit_flags & RKNPU_SUBMIT_IRQ) {
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if ((core_mask & BIT(c)) &&
			    after.core[c].irq_wakes <= before.core[c].irq_wakes) {
				printf("[zllm-test] core%u did not wake on IRQ\n", c);
				return -EIO;
			}
		}
	}

	err = rknpu_cache_invalidate((uint32_t)(uintptr_t)npu_st_i8_out,
				     total_tasks * sizeof(npu_st_i8_out[0]));
	if (err != 0) {
		return err;
	}

	for (uint32_t t = 0U; t < total_tasks; ++t) {
		for (uint32_t r = 0U; r < ST_NPU_INT8_M; ++r) {
			for (uint32_t n = 0U; n < ST_NPU_INT8_N; ++n) {
				int64_t acc = 0;

				for (uint32_t c = 0U; c < ST_NPU_INT8_K; ++c) {
					int8_t w = (int8_t)(((int)(((n + t * 7U) * 19U + c * 7U +
								    5U) %
								   29U)) -
							    14);
					acc += (int64_t)ref_a[r][c] * (int64_t)w;
				}
				size_t oidx = (size_t)(n / 4U) * ST_NPU_INT8_M * 4U + r * 4U +
					      (n % 4U);
				int32_t got = npu_st_i8_out[t][oidx];

				if (got != (int32_t)acc) {
					printf("[zllm-test] npu int8 t=%u (%u,%u) got=%d ref=%d\n",
					       t, r, n, (int)got, (int)acc);
					return -EIO;
				}
			}
		}
	}
	return 0;
}

static int test_npu_fp16_gemm(uint32_t core_mask, uint32_t output_precision, uint32_t submit_flags)
{
	float ref_a[ST_NPU_FP16_M][ST_NPU_FP16_K];
	float ref_w[RKNPU_MAX_CORES][ST_NPU_FP16_N][ST_NPU_FP16_K];
	uint32_t rng = 0x71374491U ^ output_precision;

	for (uint32_t r = 0U; r < ST_NPU_FP16_M; ++r) {
		for (uint32_t c = 0U; c < ST_NPU_FP16_K; ++c) {
			uint16_t h = f32_to_f16_bits(rand_sym(&rng, 0.5f));

			ref_a[r][c] = f16_bits_to_f32(h);
			size_t idx = (size_t)(c / 8U) * ST_NPU_FP16_M * 8U + r * 8U + (c % 8U);
			npu_st_f16_in[idx] = h;
		}
	}

	for (uint32_t core = 0U; core < RKNPU_MAX_CORES; ++core) {
		for (uint32_t n = 0U; n < ST_NPU_FP16_N; ++n) {
			for (uint32_t c = 0U; c < ST_NPU_FP16_K; ++c) {
				uint16_t h = f32_to_f16_bits(rand_sym(&rng, 0.5f));

				ref_w[core][n][c] = f16_bits_to_f32(h);
				size_t widx = (size_t)(n / 16U) * (ST_NPU_FP16_K / 32U) * 512U +
					      (size_t)(c / 32U) * 512U + (size_t)(n % 16U) * 32U +
					      (c % 32U);
				npu_st_f16_wt[core][widx] = h;
			}
		}
		memset(npu_st_f16_out[core], 0, sizeof(npu_st_f16_out[core]));
	}

	int err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_f16_in, sizeof(npu_st_f16_in));

	if (err == 0) {
		err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_f16_wt, sizeof(npu_st_f16_wt));
	}
	if (err == 0) {
		err = rknpu_cache_clean((uint32_t)(uintptr_t)npu_st_f16_out,
					sizeof(npu_st_f16_out));
	}
	if (err != 0) {
		return err;
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES] = { 0 };

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c))) {
			continue;
		}
		uint32_t qw = npu_emit_fp16_nc1hwc0_regcmd(
			npu_st_regcmd[c], (uint32_t)(uintptr_t)npu_st_f16_in,
			(uint32_t)(uintptr_t)npu_st_f16_wt[c],
			(uint32_t)(uintptr_t)npu_st_f16_out[c], output_precision);

		chains[c].first_addr = (uint32_t)(uintptr_t)npu_st_regcmd[c];
		chains[c].first_qwords = qw;
		chains[c].task_count = 1U;
		chains[c].clean_addr = (uint32_t)(uintptr_t)npu_st_regcmd[c];
		chains[c].clean_bytes = sizeof(npu_st_regcmd[c]);
		chains[c].done_mask = RKNPU_INT_DPU_DONE;
	}

	struct rknpu_device_stats before = { 0 };
	struct rknpu_device_stats after = { 0 };

	rknpu_device_get_stats(&before);
	err = rknpu_submit_chain(core_mask, chains, submit_flags, RKNPU_SUBMIT_TIMEOUT_US, NULL);
	rknpu_device_get_stats(&after);
	if (err != 0) {
		return err;
	}

	if (submit_flags & RKNPU_SUBMIT_IRQ) {
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if ((core_mask & BIT(c)) &&
			    after.core[c].irq_wakes <= before.core[c].irq_wakes) {
				printf("[zllm-test] fp16 core%u did not wake on IRQ\n", c);
				return -EIO;
			}
		}
	}

	err = rknpu_cache_invalidate((uint32_t)(uintptr_t)npu_st_f16_out, sizeof(npu_st_f16_out));
	if (err != 0) {
		return err;
	}

	double dot = 0.0, norm_ref = 0.0, norm_got = 0.0, max_err = 0.0;

	for (uint32_t core = 0U; core < RKNPU_MAX_CORES; ++core) {
		if (!(core_mask & BIT(core))) {
			continue;
		}
		const uint16_t *out16 = (const uint16_t *)npu_st_f16_out[core];
		const float *out32 = (const float *)npu_st_f16_out[core];

		for (uint32_t r = 0U; r < ST_NPU_FP16_M; ++r) {
			for (uint32_t n = 0U; n < ST_NPU_FP16_N; ++n) {
				double ref = 0.0;

				for (uint32_t k = 0U; k < ST_NPU_FP16_K; ++k) {
					ref += (double)ref_a[r][k] * (double)ref_w[core][n][k];
				}
				float got;

				if (output_precision == 2U) {
					size_t oidx = (size_t)(n / 8U) * ST_NPU_FP16_M * 8U +
						      r * 8U + (n % 8U);
					got = f16_bits_to_f32(out16[oidx]);
				} else {
					size_t oidx = (size_t)(n / 4U) * ST_NPU_FP16_M * 4U +
						      r * 4U + (n % 4U);
					got = out32[oidx];
				}

				double d = fabs((double)got - ref);

				if (d > max_err) {
					max_err = d;
				}
				dot += (double)got * ref;
				norm_ref += ref * ref;
				norm_got += (double)got * (double)got;
			}
		}
	}

	double cos_sim = (norm_ref > 0.0 && norm_got > 0.0)
			 ? (dot / sqrt(norm_ref * norm_got)) : 0.0;
	double tol = (output_precision == 2U) ? 2e-2 : 5e-3;

	if (max_err > tol || cos_sim < 0.9995) {
		printf("[zllm-test] npu fp16 prec=%u max_err=%.6f cos=%.6f\n",
		       output_precision, max_err, cos_sim);
		return -EIO;
	}
	return 0;
}

static int test_npu_fp16_attn_m1(uint32_t core_mask, uint32_t submit_flags)
{
	size_t zone_cap = zllm_arena_zone_capacity(ZLLM_ARENA_MODEL);
	uint8_t *base = (uint8_t *)zllm_arena_zone_base(ZLLM_ARENA_MODEL);

	if (!base || zone_cap < 8U * 1024U * 1024U) {
		return -ENOTSUP;
	}

	uint8_t *pool = base;
	const uint32_t n_heads = 16U;
	const uint32_t n_kv = 8U;
	const uint32_t head_dim = 128U;
	const uint32_t max_seq = 64U;
	size_t kv_bytes = rknpu_attn_kv_bytes(1U, n_kv, head_dim, max_seq);
	size_t ws_bytes = rknpu_attn_workspace_bytes(n_heads, n_kv, head_dim, max_seq, 1U);
	struct rknpu_attn_kv kv;
	struct rknpu_attn_workspace ws;
	int err = rknpu_attn_kv_init(&kv, pool, kv_bytes, 1U, n_kv, head_dim, max_seq);

	if (err != 0) {
		return err;
	}
	err = rknpu_attn_workspace_init(&ws, pool + st_align64(kv_bytes), ws_bytes, n_heads, n_kv,
					head_dim, max_seq, 1U);
	if (err != 0) {
		return err;
	}

	static float q_buf[16U * 128U] __aligned(64);
	static float k_buf[8U * 128U] __aligned(64);
	static float v_buf[8U * 128U] __aligned(64);
	static float out_buf[16U * 128U] __aligned(64);
	uint32_t rng = 0xa5a5f00dU;

	for (size_t i = 0U; i < ARRAY_SIZE(q_buf); ++i) {
		q_buf[i] = rand_sym(&rng, 0.5f);
	}
	for (size_t i = 0U; i < ARRAY_SIZE(k_buf); ++i) {
		k_buf[i] = rand_sym(&rng, 0.5f);
		v_buf[i] = rand_sym(&rng, 0.5f);
	}
	memset(out_buf, 0, sizeof(out_buf));

	err = rknpu_attn_kv_append_f32(&kv, 0U, 0U, 1U, k_buf, v_buf);
	if (err != 0) {
		return err;
	}
	err = rknpu_attn_prefill_f32(&ws, &kv, 0U, 0U, 1U, q_buf, n_heads * head_dim, out_buf,
				     n_heads * head_dim, core_mask, submit_flags);
	if (err != 0) {
		return err;
	}

	/* With seq_len=1, softmax([score]) == 1.0 so output[h] must equal v[kv_h]. */
	double max_err = 0.0;

	for (uint32_t h = 0U; h < n_heads; ++h) {
		uint32_t kvh = h / (n_heads / n_kv);

		for (uint32_t d = 0U; d < head_dim; ++d) {
			double diff = fabs((double)out_buf[h * head_dim + d] -
					   (double)v_buf[kvh * head_dim + d]);

			if (diff > max_err) {
				max_err = diff;
			}
		}
	}
	if (max_err > 5e-3) {
		printf("[zllm-test] npu fp16 attn m1 max_err=%.6f\n", max_err);
		return -EIO;
	}
	return 0;
}

ZTEST_SUITE(zllm_rknpu_operators, NULL, NULL, NULL, NULL, NULL);

ZTEST(zllm_rknpu_operators, test_rknpu_dcomp_codec)
{
	zassert_equal(test_rknpu_dcomp(), 0, "RKNPU DCOMP codec failed");
}

ZTEST(zllm_rknpu_operators, test_npu_device_init_and_3core)
{
	zassert_equal(rknpu_device_init(), 0, "RKNPU device init failed");
	zassert_equal(rknpu_active_core_mask(), RKNPU_CORE_MASK_ALL,
		      "Expected all 3 RKNPU cores active");
}

ZTEST(zllm_rknpu_operators, test_npu_int8_gemm_1core_poll)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_int8_gemm(RKNPU_CORE_MASK_0, 1U, RKNPU_SUBMIT_POLL), 0);
}

ZTEST(zllm_rknpu_operators, test_npu_int8_gemm_3core_poll)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_int8_gemm(rknpu_active_core_mask(), 1U, RKNPU_SUBMIT_POLL), 0);
}

ZTEST(zllm_rknpu_operators, test_npu_int8_gemm_chained_3core)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_int8_gemm(rknpu_active_core_mask(), 2U, RKNPU_SUBMIT_POLL), 0);
}

ZTEST(zllm_rknpu_operators, test_npu_fp16_gemm_3core_fp16)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_fp16_gemm(rknpu_active_core_mask(), 2U, RKNPU_SUBMIT_POLL), 0);
}

ZTEST(zllm_rknpu_operators, test_npu_fp16_attn_m1)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_fp16_attn_m1(rknpu_active_core_mask(), RKNPU_SUBMIT_POLL), 0);
}

#ifdef CONFIG_LLM_RKNPU_IRQ
ZTEST(zllm_rknpu_operators, test_npu_int8_gemm_3core_irq)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_int8_gemm(rknpu_active_core_mask(), 1U, RKNPU_SUBMIT_IRQ), 0);
}

ZTEST(zllm_rknpu_operators, test_npu_fp16_gemm_3core_fp32_irq)
{
	zassert_equal(rknpu_device_init(), 0);
	zassert_equal(test_npu_fp16_gemm(rknpu_active_core_mask(), 5U, RKNPU_SUBMIT_IRQ), 0);
}
#endif
#endif

ZTEST_SUITE(zllm_cpu_operators, NULL, NULL, NULL, NULL, NULL);

ZTEST(zllm_cpu_operators, test_cpu_rmsnorm)
{
	zassert_equal(test_rmsnorm(), 0);
}

ZTEST(zllm_cpu_operators, test_cpu_vec_and_attn)
{
	zassert_equal(test_vec_and_attention_ops(), 0);
}

ZTEST(zllm_cpu_operators, test_cpu_q8_quant_dequant)
{
	zassert_equal(test_q8_quant_dequant(), 0);
}

ZTEST(zllm_cpu_operators, test_cpu_q8_matmul_w4)
{
	zassert_equal(test_q8_matmul_and_w4(), 0);
}

ZTEST(zllm_cpu_operators, test_cpu_sampling)
{
	zassert_equal(test_sampling(), 0);
}

ZTEST(zllm_cpu_operators, test_cpu_mini_transformer_bpe)
{
	zassert_equal(test_mini_transformer_and_tokenizer(), 0);
}
