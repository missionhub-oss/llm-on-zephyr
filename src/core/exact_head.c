/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "llm_engine.h"
#include "exact_head.h"
#include "w4.h"

/* Both packed SDOT kernels compute four vocabulary rows together. */
struct search {
	const uint8_t *q4;
	const uint8_t *q8;
	float *radius;
	double norm;
	uint32_t seed;
	uint32_t best[LLM_MAX_THREADS];
	uint32_t tiles[LLM_MAX_THREADS];
};

static struct {
	bool ready;
	uint64_t calls;
	uint64_t tiles;
	uint64_t corrected;
	uint64_t fallbacks;
} stats;

static struct search search_init(void)
{
	uint64_t off = g_llm.emb_ptr - g_llm.model_base;

	return (struct search){
		.q4 = g_llm.low_weights + w4_offset(off),
		.q8 = g_llm.packed_weights + off,
		.radius = g_llm.verify_logits + (size_t)PREFILL_BATCH * g_llm.vocab_size,
	};
}

static uint32_t split(uint32_t i, uint32_t nt)
{
	return ((uint64_t)(g_llm.vocab_size / 4) * i / nt) * 4;
}

static double scale_at(const uint8_t *addr)
{
	__fp16 scale;

	memcpy(&scale, addr, sizeof(scale));
	return scale;
}

/*
 * SDOT sums and their FP32 conversions are exact. Each coefficient then
 * sees one scale multiplication, at most k/32 FMAs and two final additions.
 * Cauchy-Schwarz bounds both the quantization residual and the absolute
 * dot sums in the standard gamma_n rounding bound. Use FLT_EPSILON for u
 * and leave room for FP64 norm reduction and conversion back to FP32.
 */
static void prepare_rows(void *arg, uint32_t tid, uint32_t nt)
{
	struct search *s = arg;
	const uint32_t k = g_llm.dim;
	const double nu = (k / 32 + 3) * (double)FLT_EPSILON;
	const double gamma = nu / (1.0 - nu);
	const uint32_t end = split(tid + 1, nt);
	const uint64_t stride = k + k / 16;

	for (uint32_t i = split(tid, nt); i < end; ++i) {
		const uint8_t *row = g_llm.emb_ptr + i * stride;
		const uint8_t *tile = s->q4 + (i & ~3U) * w4_stride(k);
		const uint32_t lane = i % 4;
		double err = 0, norm8 = 0, norm4 = 0;

		for (uint32_t b = 0; b < k / 32; ++b) {
			double d8 = scale_at(row + k + 2 * b);
			double d4 = scale_at(tile + 2 * k + 8 * b + 2 * lane);
			const uint8_t *p = tile + 64 * b + 4 * lane;

			for (uint32_t j = 0; j < 32; ++j) {
				/* W4 stores columns j and j+16 in the same byte. */
				int byte = p[16 * ((j % 16) / 4) + j % 4];
				int nibble = (byte >> (j < 16 ? 0 : 4)) & 15;
				double w4 = d4 * ((nibble ^ 8) - 8);
				double w8 = d8 * (int8_t)row[b * 32 + j];

				err += (w8 - w4) * (w8 - w4);
				norm8 += w8 * w8;
				norm4 += w4 * w4;
			}
		}
		double bound = sqrt(err) + gamma * (sqrt(norm8) + sqrt(norm4));

		s->radius[i] = (float)(bound * (1.0 + 4.0 * (double)FLT_EPSILON));
	}
}

bool exact_head_prepare(void)
{
	memset(&stats, 0, sizeof(stats));
	if (!g_llm.low_weights || !g_llm.packed_weights || !g_llm.verify_logits ||
	    !g_llm.fp16_scales || !g_llm.w4_ready || !g_llm.dim ||
	    g_llm.dim % 128 || g_llm.dim > 65536 || !g_llm.vocab_size || g_llm.vocab_size % 4) {
		return false;
	}
	struct search s = search_init();

	tp_run_parallel(prepare_rows, &s);
	for (uint32_t i = 0; i < g_llm.vocab_size; ++i) {
		if (!isfinite(s.radius[i])) {
			return false;
		}
	}
	stats.ready = true;
	return true;
}

static uint32_t winner(uint32_t a, uint32_t b)
{
	const float *v = g_llm.buf_logits;

	return v[b] > v[a] || (v[b] == v[a] && b < a) ? b : a;
}

static void coarse(void *arg, uint32_t tid, uint32_t nt)
{
	struct search *s = arg;
	uint32_t first = split(tid, nt), end = split(tid + 1, nt);
	uint32_t best = first;

	w4_matmul(s->q4, g_llm.buf_xq, g_llm.buf_xs, g_llm.buf_logits, g_llm.dim, first, end);
	for (uint32_t i = first + 1; i < end; ++i) {
		best = winner(best, i);
	}
	s->best[tid] = best;
}

static uint32_t refine(const struct search *s, uint32_t first)
{
	matmul_q8_0_v2_packed_arm64(s->q8, g_llm.buf_xq, g_llm.buf_xs, g_llm.buf_logits,
				     g_llm.dim, first, first + 4);
	return winner(winner(first, first + 1), winner(first + 2, first + 3));
}

static void prune(void *arg, uint32_t tid, uint32_t nt)
{
	struct search *s = arg;
	uint32_t end = split(tid + 1, nt);
	uint32_t best = s->seed, tiles = 0;

	for (uint32_t first = split(tid, nt); first < end; first += 4) {
		if (first == (s->seed & ~3U)) {
			continue;
		}
		for (uint32_t i = first; i < first + 4; ++i) {
			/* Cover subnormal FP32 intermediates even with flush-to-zero.
			 * Recompute ties and any unordered comparisons in Q8. */
			double upper = (double)g_llm.buf_logits[i] +
				       s->norm * (double)s->radius[i] + 0x1p-80;

			if (!(upper < (double)g_llm.buf_logits[best])) {
				best = winner(best, refine(s, first));
				++tiles;
				break;
			}
		}
	}
	s->best[tid] = best;
	s->tiles[tid] = tiles;
}

bool exact_head_run(const float *x)
{
	uint32_t nt = tp_get_threads();

	if (!stats.ready || !g_llm.w4_ready || g_llm.w4_enabled ||
	    g_llm.vocab_size / 4 < nt) {
		stats.fallbacks++;
		return false;
	}
	struct search s = search_init();
	double sum = 0;

	quantize_x_q8_0_arm64(x, g_llm.buf_xq, g_llm.buf_xs, g_llm.dim);
	for (uint32_t b = 0; b < g_llm.dim / 32; ++b) {
		int sq = 0;
		double scale = g_llm.buf_xs[b];

		/* Keep even the worst-case dot product within FP32 range. */
		if (!(fabs(scale) <= 0x1p60)) {
			stats.fallbacks++;
			return false;
		}
		for (uint32_t i = 0; i < 32; ++i) {
			int q = g_llm.buf_xq[b * 32 + i];

			sq += q * q;
		}
		sum += scale * scale * sq;
	}
	s.norm = sqrt(sum) * (1.0 + 4.0 * (double)FLT_EPSILON);
	tp_run_parallel(coarse, &s);
	uint32_t top = s.best[0];

	for (uint32_t i = 1; i < nt; ++i) {
		top = winner(top, s.best[i]);
	}
	/* This exact tile stays read-only for the entire parallel pass. */
	s.seed = refine(&s, top & ~3U);
	tp_run_parallel(prune, &s);
	uint32_t best = s.seed;

	stats.calls++;
	stats.tiles++;
	for (uint32_t i = 0; i < nt; ++i) {
		best = winner(best, s.best[i]);
		stats.tiles += s.tiles[i];
	}
	stats.corrected += top != best;
	g_llm.greedy_token = best;
	return true;
}

void exact_head_stats(void)
{
	printf("[exact] calls=%llu Q8 tiles=%llu/%llu corrected=%llu fallbacks=%llu\n",
	       (unsigned long long)stats.calls, (unsigned long long)stats.tiles,
	       (unsigned long long)(stats.calls * (g_llm.vocab_size / 4)),
	       (unsigned long long)stats.corrected, (unsigned long long)stats.fallbacks);
}
