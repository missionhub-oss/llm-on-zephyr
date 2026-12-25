/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdio.h>
#include <string.h>
#include "llm_engine.h"
#include "rknpu_runtime.h"
#include "spec.h"

/*
 * O(1) 2-way set-associative suffix hash table:
 * 1024 sets x 2 ways x 8 B = 16 KiB for 3-grams,
 * 1024 sets x 2 ways x 8 B = 16 KiB for 2-grams (4096 slots = 32 KiB total, static .bss).
 */
#define SPEC_SET_BITS     10U
#define SPEC_SETS         (1U << SPEC_SET_BITS)
#define SPEC_SET_MASK     (SPEC_SETS - 1U)
#define SPEC_WAYS         2U

/* Keep lm_head verification in one DDR pass. */
#define SPEC_NPU_SHORT_M       6U
#define SPEC_NPU_LONG_M        8U
#define SPEC_NPU_NATIVE_MAX_M  12U

/* Adaptive gate thresholds (Q8 fixed point: 256 = 1.0). */
#define SPEC_EMA_INIT_Q8       128U
#define SPEC_EMA_MIN_Q8        48U
#define SPEC_GATE_TRIALS_MIN   2U
#define SPEC_GATE_COOLDOWN     4U

struct spec_slot {
	uint32_t tag;
	uint32_t next_pos; /* Continuation index in history (0 = empty) */
};

static struct {
	struct spec_slot gram3[SPEC_SETS][SPEC_WAYS];
	struct spec_slot gram2[SPEC_SETS][SPEC_WAYS];
	uint32_t indexed_end;
	uint32_t prompt_len;
	uint32_t prompt_sig;
} g_spec_idx;

static inline uint32_t history(uint32_t prompt, uint32_t index)
{
	return index < prompt ? g_llm.buf_prompt[index] : g_llm.buf_gen[index - prompt];
}

static inline uint64_t mix64(uint64_t x)
{
	x ^= x >> 30;
	x *= 0xbf58476d1ce4e5b9ULL;
	x ^= x >> 27;
	x *= 0x94d049bb133111ebULL;
	x ^= x >> 31;
	return x;
}

static inline uint64_t hash_gram2(uint32_t t1, uint32_t t0)
{
	return mix64(((uint64_t)t1 << 32) | (uint64_t)t0);
}

static inline uint64_t hash_gram3(uint32_t t2, uint32_t t1, uint32_t t0)
{
	return mix64((((uint64_t)t2 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)t1 << 21)) ^
		     ((uint64_t)t0 * 0x517cc1b727220a95ULL));
}

static inline uint32_t compute_prompt_sig(uint32_t prompt)
{
	if (prompt == 0U) {
		return 0U;
	}
	uint64_t h = (uint64_t)prompt * 0x9e3779b97f4a7c15ULL;

	h ^= mix64((uint64_t)g_llm.buf_prompt[0] |
		   ((uint64_t)g_llm.buf_prompt[prompt - 1U] << 32));
	h ^= mix64((uint64_t)g_llm.buf_prompt[prompt / 2U] |
		   ((uint64_t)g_llm.buf_prompt[prompt / 3U] << 32));
	return (uint32_t)(h ^ (h >> 32));
}

void spec_index_reset(void)
{
	memset(&g_spec_idx, 0, sizeof(g_spec_idx));
}

static inline void insert_slot(struct spec_slot way[SPEC_WAYS], uint32_t tag, uint32_t next_pos)
{
	if (way[0].next_pos == next_pos) {
		return;
	}
	way[1] = way[0];
	way[0].tag = tag;
	way[0].next_pos = next_pos;
}

static void spec_index_sync(uint32_t prompt, uint32_t generated)
{
	uint32_t end = prompt + generated;
	uint32_t sig = compute_prompt_sig(prompt);

	if (g_spec_idx.prompt_len != prompt || g_spec_idx.prompt_sig != sig ||
	    g_spec_idx.indexed_end > end) {
		spec_index_reset();
		g_spec_idx.prompt_len = prompt;
		g_spec_idx.prompt_sig = sig;
	}

	uint32_t start = g_spec_idx.indexed_end;

	if (start < 2U) {
		start = 2U;
	}
	for (uint32_t next = start; next < end; ++next) {
		uint32_t t0 = history(prompt, next - 1U);
		uint32_t t1 = history(prompt, next - 2U);
		uint64_t h2 = hash_gram2(t1, t0);

		insert_slot(g_spec_idx.gram2[h2 & SPEC_SET_MASK], (uint32_t)(h2 >> 32), next);
		if (next >= 3U) {
			uint32_t t2 = history(prompt, next - 3U);
			uint64_t h3 = hash_gram3(t2, t1, t0);

			insert_slot(g_spec_idx.gram3[h3 & SPEC_SET_MASK],
				    (uint32_t)(h3 >> 32), next);
		}
	}
	g_spec_idx.indexed_end = end;
}

/* A copied passage often loses the leading space on its first BPE token. */
static uint32_t initial_source(uint32_t prompt, uint32_t anchor)
{
	uint32_t len;
	const uint8_t *word = tok_get_bytes(anchor, &len);
	uint32_t found = 0;

	if (!word || !len) {
		return 0;
	}
	for (uint32_t i = 1; i < prompt; i++) {
		uint32_t n;
		const uint8_t *p = tok_get_bytes(g_llm.buf_prompt[i], &n);

		if (!p || (g_llm.buf_prompt[i] != anchor &&
			   !(n == len + 1 && p[0] == ' ' && !memcmp(p + 1, word, len)))) {
			continue;
		}
		uint32_t before;
		const uint8_t *prev = tok_get_bytes(g_llm.buf_prompt[i - 1], &before);

		if (prev && before && (prev[before - 1] == ':' || prev[before - 1] == '\n' ||
				      prev[before - 1] == ' ')) {
			found = i + 1;
		}
	}
	return found;
}

static uint32_t extend_match_back(uint32_t prompt, uint32_t end, uint32_t next, uint32_t matched)
{
	while (matched < next && matched < PREFILL_BATCH &&
	       history(prompt, next - 1U - matched) == history(prompt, end - 1U - matched)) {
		++matched;
	}
	return matched;
}

static uint32_t npu_target_limit(uint32_t limit, uint32_t best)
{
#ifdef CONFIG_LLM_RKNPU
	uint32_t want;

	if (best < 4U) {
		want = SPEC_NPU_SHORT_M;
	} else if (best < 6U) {
		want = SPEC_NPU_LONG_M;
	} else {
		want = SPEC_NPU_NATIVE_MAX_M;
	}
	return limit < want ? limit : want;
#else
	(void)best;
	return limit;
#endif
}

/* Prefer the most recent continuation of the longest matching token suffix via O(1) hash lookup. */
static uint32_t propose(uint32_t prompt, uint32_t generated, uint32_t *batch, uint32_t limit,
			uint32_t *cursor, uint32_t *best_out, bool *is_short_ngram)
{
	const uint32_t end = prompt + generated;
	const uint32_t anchor = g_llm.buf_gen[generated - 1U];
	uint32_t source = 0U;
	uint32_t best = 0U;
	uint32_t count = 1U;
	uint32_t resume = *cursor;

	*cursor = 0U;
	*best_out = 0U;
	*is_short_ngram = false;

	batch[0] = anchor;
	if (limit < 2U) {
		return count;
	}

	spec_index_sync(prompt, generated);

	/* 1. O(1) 3-gram lookup (extends backward up to PREFILL_BATCH). */
	if (end >= 3U) {
		uint32_t t0 = anchor;
		uint32_t t1 = history(prompt, end - 2U);
		uint32_t t2 = history(prompt, end - 3U);
		uint64_t h3 = hash_gram3(t2, t1, t0);
		uint32_t tag3 = (uint32_t)(h3 >> 32);
		const struct spec_slot *ways = g_spec_idx.gram3[h3 & SPEC_SET_MASK];

		for (uint32_t w = 0U; w < SPEC_WAYS; ++w) {
			uint32_t next = ways[w].next_pos;

			if (next < 3U || next >= end || ways[w].tag != tag3) {
				continue;
			}
			if (history(prompt, next - 1U) == t0 &&
			    history(prompt, next - 2U) == t1 &&
			    history(prompt, next - 3U) == t2) {
				uint32_t matched = extend_match_back(prompt, end, next, 3U);

				if (matched > best || (matched == best && next > source)) {
					best = matched;
					source = next;
				}
			}
		}
	}

	/* 2. O(1) 2-gram fallback when no 3-gram matched. */
	if (!best && end >= 2U) {
		uint32_t t0 = anchor;
		uint32_t t1 = history(prompt, end - 2U);
		uint64_t h2 = hash_gram2(t1, t0);
		uint32_t tag2 = (uint32_t)(h2 >> 32);
		const struct spec_slot *ways = g_spec_idx.gram2[h2 & SPEC_SET_MASK];

		for (uint32_t w = 0U; w < SPEC_WAYS; ++w) {
			uint32_t next = ways[w].next_pos;

			if (next < 2U || next >= end || ways[w].tag != tag2) {
				continue;
			}
			if (history(prompt, next - 1U) == t0 &&
			    history(prompt, next - 2U) == t1) {
				if (next > source) {
					best = 2U;
					source = next;
				}
			}
		}
	}

	bool used_special = false;

	if (!best && generated == 1U) {
		source = initial_source(prompt, anchor);
		if (source) {
			used_special = true;
		}
	}
	if (!source && resume) {
		source = resume;
		used_special = true;
	}
	if (!source) {
		return count;
	}

	*best_out = best;
	*is_short_ngram = (!used_special && best < 4U);

	if (rknpu_runtime_dense()) {
		limit = npu_target_limit(limit, used_special ? 4U : best);
	} else if (best < PREFILL_GROUP && limit > PREFILL_GROUP &&
		   (source >= prompt || (best && generated > PREFILL_GROUP))) {
		/* CPU SDOT path: short matches use one 4-token group. */
		limit = PREFILL_GROUP;
	}

	*cursor = source;
	while (count < limit) {
		/* Overlap denotes a repeated suffix. Continue it from the draft itself. */
		uint32_t token = source < end ? history(prompt, source) : batch[source - end + 1U];

		if (token == g_llm.eos_1 || token == g_llm.eos_2) {
			break;
		}
		batch[count++] = token;
		++source;
	}
	return count;
}

/* After a correction, a single verified token can replace several source
 * tokens. Resume at the next word boundary and verify the new draft too.
 */
static uint32_t after_edit(uint32_t prompt, uint32_t source, uint32_t next)
{
	uint32_t n;
	const uint8_t *word = tok_get_bytes(next, &n);

	if (!word || n < 2 || word[0] != ' ') {
		return 0;
	}
	for (uint32_t i = source; i < prompt && i - source < PREFILL_GROUP; ++i) {
		const uint8_t *p = tok_get_bytes(g_llm.buf_prompt[i], &n);

		if (!p || !n || (i == source && p[0] != ' ')) {
			return 0;
		}
		if (i != source && (p[0] == ' ' || p[0] == '\n' || p[0] == '.' || p[0] == ',')) {
			return i;
		}
	}
	return 0;
}

uint32_t spec_step(uint32_t n_prompt, uint32_t n_gen, uint32_t max_tokens,
		   struct spec_stats *stats)
{
	const uint32_t start = g_llm.kv_pos;
	uint32_t batch[PREFILL_BATCH], predictions[PREFILL_BATCH];
	uint32_t limit = max_tokens - n_gen;

	/* Reserve the last output for the caller's usual unfed-token handling. */
	if (limit > PREFILL_BATCH) {
		limit = PREFILL_BATCH;
	}
	if (limit > g_llm.max_seq - start) {
		limit = g_llm.max_seq - start;
	}

	uint32_t source = stats->resume;
	uint32_t best = 0U;
	bool is_short = false;
	uint32_t count = propose(n_prompt, n_gen, batch, limit, &source, &best, &is_short);

	stats->resume = 0U;

	/* Adaptive gate: skip futile short-match batches on high-entropy free generation. */
	if (count > 1U && is_short) {
		if (stats->short_trials >= SPEC_GATE_TRIALS_MIN &&
		    stats->ema_short_q8 < SPEC_EMA_MIN_Q8) {
			if (stats->cooldown > 0U) {
				stats->cooldown--;
				stats->gated_skips++;
				count = 1U;
			}
		}
	}

	if (count > 1U && llm_verify_batch(batch, count, predictions)) {
		uint32_t keep = 1U;

		while (keep < count && predictions[keep - 1U] == batch[keep]) {
			++keep;
		}
		memcpy(g_llm.buf_gen + n_gen, batch + 1, (keep - 1U) * sizeof(*batch));
		/* Causal attention never reads the discarded suffix. Its rows are overwritten. */
		g_llm.kv_pos = start + keep;
#ifdef CONFIG_LLM_RKNPU
		if (keep < count) {
			rknpu_runtime_attn_truncate(start + keep);
		}
#endif
		g_llm.greedy_token = predictions[keep - 1U];

		if (is_short) {
			uint32_t acc = keep - 1U;
			uint32_t obs_q8 = (acc >= 2U) ? 256U : (acc * 128U);
			uint32_t prev = (stats->short_trials == 0U)
					? SPEC_EMA_INIT_Q8 : stats->ema_short_q8;

			stats->ema_short_q8 = (uint16_t)((prev * 3U + obs_q8) >> 2);
			if (stats->short_trials < 255U) {
				stats->short_trials++;
			}
			if (stats->short_trials >= SPEC_GATE_TRIALS_MIN &&
			    stats->ema_short_q8 < SPEC_EMA_MIN_Q8) {
				stats->cooldown = SPEC_GATE_COOLDOWN;
			} else {
				stats->cooldown = 0U;
			}
		}

		if (keep < count && keep >= PREFILL_GROUP && source < n_prompt) {
			stats->resume = after_edit(n_prompt, source + keep - 1U, g_llm.greedy_token);
		}
		stats->batches++;
		stats->proposed += count - 1U;
		stats->accepted += keep - 1U;
		return keep;
	}
	if (count > 1U) {
		stats->fallbacks++;
#ifdef CONFIG_LLM_RKNPU
		rknpu_runtime_attn_truncate(start);
#endif
	}
	g_llm.kv_pos = start;
	llm_forward(batch[0], start, true);
	g_llm.kv_pos = start + 1U;
	stats->single_steps++;
	return 1U;
}

void spec_print(const struct spec_stats *stats)
{
	printf("[spec] single_steps=%u batches=%u proposed=%u accepted=%u "
	       "discarded=%u fallbacks=%u gated=%u\n",
	       stats->single_steps, stats->batches, stats->proposed, stats->accepted,
	       stats->proposed - stats->accepted, stats->fallbacks, stats->gated_skips);
}
