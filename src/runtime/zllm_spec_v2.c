/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_spec_v2.h"

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ============================================================================
 * 1. Deterministic SplitMix64 PRNG & Hash Helpers
 * ============================================================================ */

static inline uint64_t splitmix64_next(uint64_t *state)
{
	uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);

	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

/* Unbiased uniform integer in [0, bound) via Lemire multiply-high rejection. */
static uint32_t rng_uniform_u32(uint64_t *state, uint32_t bound)
{
	if (bound <= 1U) {
		return 0U;
	}
	uint32_t threshold = (uint32_t)(0U - bound) % bound;

	for (;;) {
		uint32_t r = (uint32_t)(splitmix64_next(state) >> 32);
		uint64_t m = (uint64_t)r * (uint64_t)bound;
		uint32_t l = (uint32_t)m;

		if (l >= threshold) {
			return (uint32_t)(m >> 32);
		}
	}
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

static inline uint32_t hist_at(const uint32_t *prompt, uint32_t n_prompt,
			       const uint32_t *gen, uint32_t idx)
{
	return (idx < n_prompt) ? prompt[idx] : gen[idx - n_prompt];
}

static uint32_t prompt_sig(const uint32_t *prompt, uint32_t n_prompt)
{
	if (!prompt || n_prompt == 0U) {
		return 0U;
	}
	uint64_t h = (uint64_t)n_prompt * 0x9e3779b97f4a7c15ULL;

	h ^= mix64((uint64_t)prompt[0] | ((uint64_t)prompt[n_prompt - 1U] << 32));
	h ^= mix64((uint64_t)prompt[n_prompt / 2U] | ((uint64_t)prompt[n_prompt / 3U] << 32));
	return (uint32_t)(h ^ (h >> 32));
}

/* ============================================================================
 * 2. O(1) N-Gram Prompt Lookup Drafter (PLD, up to 8 tokens)
 * ============================================================================ */

void zllm_pld_reset(struct zllm_pld_index *idx)
{
	if (!idx) {
		return;
	}
	memset(idx, 0, sizeof(*idx));
}

static inline void pld_insert(struct zllm_pld_slot ways[ZLLM_PLD_WAYS],
			      uint32_t tag, uint32_t next_pos)
{
	if (ways[0].next_pos == next_pos) {
		return;
	}
	ways[1] = ways[0];
	ways[0].tag = tag;
	ways[0].next_pos = next_pos;
}

static void pld_sync(struct zllm_pld_index *idx,
		     const uint32_t *prompt, uint32_t n_prompt,
		     const uint32_t *gen, uint32_t n_gen)
{
	uint32_t end = n_prompt + n_gen;
	uint32_t sig = prompt_sig(prompt, n_prompt);

	if (idx->prompt_len != n_prompt || idx->prompt_sig != sig || idx->indexed_end > end) {
		zllm_pld_reset(idx);
		idx->prompt_len = n_prompt;
		idx->prompt_sig = sig;
	}

	uint32_t start = idx->indexed_end;

	if (start < 2U) {
		start = 2U;
	}
	for (uint32_t next = start; next < end; ++next) {
		uint32_t t0 = hist_at(prompt, n_prompt, gen, next - 1U);
		uint32_t t1 = hist_at(prompt, n_prompt, gen, next - 2U);
		uint64_t h2 = hash_gram2(t1, t0);

		pld_insert(idx->gram2[h2 & ZLLM_PLD_SET_MASK], (uint32_t)(h2 >> 32), next);
		if (next >= 3U) {
			uint32_t t2 = hist_at(prompt, n_prompt, gen, next - 3U);
			uint64_t h3 = hash_gram3(t2, t1, t0);

			pld_insert(idx->gram3[h3 & ZLLM_PLD_SET_MASK],
				   (uint32_t)(h3 >> 32), next);
		}
	}
	idx->indexed_end = end;
}

uint32_t zllm_pld_draft(struct zllm_pld_index *idx,
			const uint32_t *prompt, uint32_t n_prompt,
			const uint32_t *gen, uint32_t n_gen,
			uint32_t eos_1, uint32_t eos_2,
			uint32_t k_max, uint32_t *draft_out,
			uint32_t *best_match_out)
{
	if (best_match_out) {
		*best_match_out = 0U;
	}
	if (!idx || !draft_out || k_max == 0U) {
		return 0U;
	}
	uint32_t end = n_prompt + n_gen;

	if (end < 2U) {
		return 0U;
	}
	if (k_max > ZLLM_SPEC_PLD_MAX_K) {
		k_max = ZLLM_SPEC_PLD_MAX_K;
	}

	pld_sync(idx, prompt, n_prompt, gen, n_gen);

	uint32_t t0 = hist_at(prompt, n_prompt, gen, end - 1U);
	uint32_t t1 = hist_at(prompt, n_prompt, gen, end - 2U);
	uint32_t source = 0U;
	uint32_t best = 0U;

	/* 1. Try 3-gram suffix match with backward length extension. */
	if (end >= 3U) {
		uint32_t t2 = hist_at(prompt, n_prompt, gen, end - 3U);
		uint64_t h3 = hash_gram3(t2, t1, t0);
		uint32_t tag3 = (uint32_t)(h3 >> 32);
		const struct zllm_pld_slot *ways = idx->gram3[h3 & ZLLM_PLD_SET_MASK];

		for (uint32_t w = 0U; w < ZLLM_PLD_WAYS; ++w) {
			uint32_t next = ways[w].next_pos;

			if (next < 3U || next >= end || ways[w].tag != tag3) {
				continue;
			}
			if (hist_at(prompt, n_prompt, gen, next - 1U) == t0 &&
			    hist_at(prompt, n_prompt, gen, next - 2U) == t1 &&
			    hist_at(prompt, n_prompt, gen, next - 3U) == t2) {
				uint32_t m = 3U;

				while (m < next && m < ZLLM_SPEC_MAX_M &&
				       hist_at(prompt, n_prompt, gen, next - 1U - m) ==
				       hist_at(prompt, n_prompt, gen, end - 1U - m)) {
					++m;
				}
				if (m > best || (m == best && next > source)) {
					best = m;
					source = next;
				}
			}
		}
	}

	/* 2. Fall back to 2-gram suffix match. */
	if (best == 0U) {
		uint64_t h2 = hash_gram2(t1, t0);
		uint32_t tag2 = (uint32_t)(h2 >> 32);
		const struct zllm_pld_slot *ways = idx->gram2[h2 & ZLLM_PLD_SET_MASK];

		for (uint32_t w = 0U; w < ZLLM_PLD_WAYS; ++w) {
			uint32_t next = ways[w].next_pos;

			if (next < 2U || next >= end || ways[w].tag != tag2) {
				continue;
			}
			if (hist_at(prompt, n_prompt, gen, next - 1U) == t0 &&
			    hist_at(prompt, n_prompt, gen, next - 2U) == t1) {
				if (next > source) {
					best = 2U;
					source = next;
				}
			}
		}
	}

	if (source == 0U) {
		return 0U;
	}
	if (best_match_out) {
		*best_match_out = best;
	}

	uint32_t count = 0U;

	while (count < k_max) {
		/* Overlap repeats the suffix directly from already-drafted tokens. */
		uint32_t tok = (source < end)
			       ? hist_at(prompt, n_prompt, gen, source)
			       : draft_out[source - end];

		if ((eos_1 != 0U && tok == eos_1) || (eos_2 != 0U && tok == eos_2)) {
			break;
		}
		draft_out[count++] = tok;
		source++;
	}
	return count;
}

uint32_t zllm_spec_propose(enum zllm_draft_mode mode,
			   struct zllm_pld_index *pld,
			   zllm_spec_mtp_draft_fn mtp_fn, void *mtp_user,
			   zllm_spec_fast_draft_fn fast_fn, void *fast_user,
			   const uint32_t *prompt, uint32_t n_prompt,
			   const uint32_t *gen, uint32_t n_gen,
			   const float *last_hidden, uint32_t kv_pos,
			   uint32_t eos_1, uint32_t eos_2, uint32_t k_max,
			   uint32_t *draft_out, float *probs_out,
			   enum zllm_draft_mode *chosen_out)
{
	if (chosen_out) {
		*chosen_out = ZLLM_DRAFT_NONE;
	}
	if (!draft_out || k_max == 0U) {
		return 0U;
	}
	if (k_max > ZLLM_SPEC_MAX_K) {
		k_max = ZLLM_SPEC_MAX_K;
	}

	uint32_t end = n_prompt + n_gen;
	uint32_t anchor = (end > 0U) ? hist_at(prompt, n_prompt, gen, end - 1U) : 0U;

	if (mode == ZLLM_DRAFT_PLD || mode == ZLLM_DRAFT_AUTO) {
		uint32_t best = 0U;
		uint32_t n = zllm_pld_draft(pld, prompt, n_prompt, gen, n_gen,
					    eos_1, eos_2, k_max, draft_out, &best);
		if (n > 0U && (mode == ZLLM_DRAFT_PLD || best >= 2U)) {
			if (probs_out) {
				for (uint32_t i = 0U; i < n; ++i) {
					probs_out[i] = 1.0f;
				}
			}
			if (chosen_out) {
				*chosen_out = ZLLM_DRAFT_PLD;
			}
			return n;
		}
	}

	if ((mode == ZLLM_DRAFT_MTP || mode == ZLLM_DRAFT_AUTO) && mtp_fn != NULL) {
		uint32_t n = mtp_fn(anchor, last_hidden, k_max, draft_out, probs_out, mtp_user);

		if (n > k_max) {
			n = k_max;
		}
		if (n > 0U) {
			if (chosen_out) {
				*chosen_out = ZLLM_DRAFT_MTP;
			}
			return n;
		}
	}

	if ((mode == ZLLM_DRAFT_FAST_W4 || mode == ZLLM_DRAFT_AUTO) && fast_fn != NULL) {
		uint32_t n = fast_fn(anchor, kv_pos, k_max, draft_out, probs_out, fast_user);

		if (n > k_max) {
			n = k_max;
		}
		if (n > 0U) {
			if (chosen_out) {
				*chosen_out = ZLLM_DRAFT_FAST_W4;
			}
			return n;
		}
	}

	return 0U;
}

/* ============================================================================
 * 3. Flattened Branching Draft Tree for Batched M = K + 1 Verification
 * ============================================================================ */

void zllm_draft_tree_init(struct zllm_draft_tree *tree, uint32_t root_token)
{
	if (!tree) {
		return;
	}
	memset(tree, 0, sizeof(*tree));
	tree->n_nodes = 1U;
	tree->nodes[0].token_id = root_token;
	tree->nodes[0].parent_idx = -1;
	tree->nodes[0].depth = 0U;
	tree->nodes[0].ancestor_mask = 1U;
	tree->nodes[0].draft_prob = 1.0f;
}

int zllm_draft_tree_add(struct zllm_draft_tree *tree, int16_t parent_idx,
			uint32_t token_id, float draft_prob)
{
	if (!tree || tree->n_nodes == 0U || tree->n_nodes >= ZLLM_SPEC_TREE_MAX_NODES) {
		return -ENOSPC;
	}
	if (parent_idx < 0 || (uint32_t)parent_idx >= tree->n_nodes) {
		return -EINVAL;
	}
	uint32_t idx = tree->n_nodes;
	const struct zllm_draft_tree_node *p = &tree->nodes[parent_idx];
	struct zllm_draft_tree_node *n = &tree->nodes[idx];

	n->token_id = token_id;
	n->parent_idx = parent_idx;
	n->depth = (uint16_t)(p->depth + 1U);
	n->ancestor_mask = (uint16_t)(p->ancestor_mask | (uint16_t)(1U << idx));
	n->draft_prob = draft_prob;
	tree->n_nodes++;
	return (int)idx;
}

uint32_t zllm_draft_tree_flatten(const struct zllm_draft_tree *tree,
				 uint32_t *tokens_out, uint16_t *anc_masks_out,
				 uint32_t max_nodes)
{
	if (!tree || !tokens_out || max_nodes == 0U) {
		return 0U;
	}
	uint32_t n = (tree->n_nodes < max_nodes) ? tree->n_nodes : max_nodes;

	for (uint32_t i = 0U; i < n; ++i) {
		tokens_out[i] = tree->nodes[i].token_id;
		if (anc_masks_out) {
			anc_masks_out[i] = tree->nodes[i].ancestor_mask;
		}
	}
	return n;
}

uint32_t zllm_spec_verify_tree_greedy(const struct zllm_draft_tree *tree,
				      const uint32_t *target_greedy,
				      uint32_t *accepted_path_out,
				      uint32_t *node_path_out,
				      uint32_t max_path,
				      uint32_t *bonus_or_corr_out)
{
	if (!tree || tree->n_nodes == 0U || !target_greedy) {
		return 0U;
	}
	uint32_t cur = 0U;
	uint32_t accepted = 0U;

	for (;;) {
		uint32_t want = target_greedy[cur];
		uint32_t match_child = 0U;

		/* Find child of `cur` whose token matches the target greedy prediction. */
		for (uint32_t i = cur + 1U; i < tree->n_nodes; ++i) {
			if (tree->nodes[i].parent_idx == (int16_t)cur &&
			    tree->nodes[i].token_id == want) {
				match_child = i;
				break;
			}
		}
		if (match_child == 0U) {
			if (bonus_or_corr_out) {
				*bonus_or_corr_out = want;
			}
			break;
		}
		if (accepted_path_out && accepted < max_path) {
			accepted_path_out[accepted] = want;
		}
		if (node_path_out && accepted < max_path) {
			node_path_out[accepted] = match_child;
		}
		accepted++;
		cur = match_child;
	}
	return accepted;
}

/* ============================================================================
 * 4. Lossless Greedy & Integer-Mass Stochastic Rejection Sampling
 * ============================================================================ */

uint32_t zllm_spec_verify_greedy(const uint32_t *draft_tokens,
				 const uint32_t *target_greedy,
				 uint32_t k,
				 uint32_t *accepted_out,
				 uint32_t *bonus_or_corr_out)
{
	if (!target_greedy) {
		return 0U;
	}
	uint32_t accepted = 0U;

	while (accepted < k && draft_tokens && target_greedy[accepted] == draft_tokens[accepted]) {
		if (accepted_out) {
			accepted_out[accepted] = draft_tokens[accepted];
		}
		accepted++;
	}
	if (bonus_or_corr_out) {
		*bonus_or_corr_out = target_greedy[accepted];
	}
	return accepted;
}

int zllm_spec_logits_to_mass(const float *logits, uint32_t vocab_size,
			     float temperature, uint32_t *mass_out)
{
	if (!logits || !mass_out || vocab_size == 0U || temperature <= 0.0f) {
		return -EINVAL;
	}

	float max_l = logits[0];
	uint32_t argmax = 0U;

	for (uint32_t i = 1U; i < vocab_size; ++i) {
		if (logits[i] > max_l) {
			max_l = logits[i];
			argmax = i;
		}
	}

	double inv_t = 1.0 / (double)temperature;
	double sum_exp = 0.0;

	for (uint32_t i = 0U; i < vocab_size; ++i) {
		sum_exp += exp(((double)logits[i] - (double)max_l) * inv_t);
	}
	if (!(sum_exp > 0.0)) {
		memset(mass_out, 0, (size_t)vocab_size * sizeof(uint32_t));
		mass_out[argmax] = ZLLM_SPEC_MASS_SCALE;
		return 0;
	}

	double scale = (double)ZLLM_SPEC_MASS_SCALE / sum_exp;
	uint64_t total_mass = 0ULL;

	for (uint32_t i = 0U; i < vocab_size; ++i) {
		double m = floor(exp(((double)logits[i] - (double)max_l) * inv_t) * scale + 0.5);
		uint32_t mi = (m < 0.0) ? 0U :
			      (m > (double)ZLLM_SPEC_MASS_SCALE) ? ZLLM_SPEC_MASS_SCALE :
			      (uint32_t)m;
		mass_out[i] = mi;
		total_mass += (uint64_t)mi;
	}

	/* Conserve exact integer mass sum == ZLLM_SPEC_MASS_SCALE on argmax bucket. */
	if (total_mass < (uint64_t)ZLLM_SPEC_MASS_SCALE) {
		mass_out[argmax] += (uint32_t)((uint64_t)ZLLM_SPEC_MASS_SCALE - total_mass);
	} else if (total_mass > (uint64_t)ZLLM_SPEC_MASS_SCALE) {
		uint64_t excess = total_mass - (uint64_t)ZLLM_SPEC_MASS_SCALE;

		if ((uint64_t)mass_out[argmax] >= excess) {
			mass_out[argmax] -= (uint32_t)excess;
		} else {
			for (uint32_t i = 0U; i < vocab_size && excess > 0ULL; ++i) {
				uint32_t take = ((uint64_t)mass_out[i] < excess)
						? mass_out[i] : (uint32_t)excess;
				mass_out[i] -= take;
				excess -= (uint64_t)take;
			}
		}
	}
	return 0;
}

static uint32_t sample_from_mass(const uint32_t *mass, uint32_t vocab_size, uint64_t *rng_state)
{
	uint64_t total = 0ULL;

	for (uint32_t v = 0U; v < vocab_size; ++v) {
		total += (uint64_t)mass[v];
	}
	if (total == 0ULL) {
		return 0U;
	}
	uint32_t u = rng_uniform_u32(rng_state, (uint32_t)total);
	uint64_t acc = 0ULL;

	for (uint32_t v = 0U; v < vocab_size; ++v) {
		acc += (uint64_t)mass[v];
		if ((uint64_t)u < acc) {
			return v;
		}
	}
	return vocab_size - 1U;
}

static uint32_t sample_from_residual_mass(const uint32_t *p_mass, const uint32_t *q_mass,
					  uint32_t vocab_size, uint64_t *rng_state)
{
	uint64_t res_total = 0ULL;

	for (uint32_t v = 0U; v < vocab_size; ++v) {
		if (p_mass[v] > q_mass[v]) {
			res_total += (uint64_t)(p_mass[v] - q_mass[v]);
		}
	}
	if (res_total == 0ULL) {
		return sample_from_mass(p_mass, vocab_size, rng_state);
	}
	uint32_t u = rng_uniform_u32(rng_state, (uint32_t)res_total);
	uint64_t acc = 0ULL;

	for (uint32_t v = 0U; v < vocab_size; ++v) {
		if (p_mass[v] > q_mass[v]) {
			acc += (uint64_t)(p_mass[v] - q_mass[v]);
			if ((uint64_t)u < acc) {
				return v;
			}
		}
	}
	return vocab_size - 1U;
}

uint32_t zllm_spec_verify_stochastic(const uint32_t *draft_tokens,
				     const uint32_t *target_masses,
				     const uint32_t *draft_masses,
				     uint32_t k, uint32_t vocab_size,
				     uint64_t *rng_state,
				     uint32_t *accepted_out,
				     uint32_t *bonus_or_corr_out)
{
	if (!target_masses || vocab_size == 0U || !rng_state) {
		return 0U;
	}
	uint32_t accepted = 0U;

	for (uint32_t i = 0U; i < k; ++i) {
		const uint32_t *p = target_masses + (size_t)i * vocab_size;
		const uint32_t *q = draft_masses + (size_t)i * vocab_size;
		uint32_t x = draft_tokens[i];

		if (x >= vocab_size) {
			if (bonus_or_corr_out) {
				*bonus_or_corr_out = sample_from_mass(p, vocab_size, rng_state);
			}
			return accepted;
		}
		uint32_t p_x = p[x];
		uint32_t q_x = q[x];
		bool accept = false;

		if (q_x == 0U) {
			accept = (p_x > 0U);
		} else if (p_x >= q_x) {
			accept = true;
		} else {
			/* Accept with exact rational probability p_x / q_x. */
			uint32_t u = rng_uniform_u32(rng_state, q_x);

			accept = (u < p_x);
		}

		if (accept) {
			if (accepted_out) {
				accepted_out[accepted] = x;
			}
			accepted++;
		} else {
			if (bonus_or_corr_out) {
				*bonus_or_corr_out = sample_from_residual_mass(p, q, vocab_size,
									       rng_state);
			}
			return accepted;
		}
	}

	/* All k draft tokens accepted: sample bonus token from target distribution k. */
	if (bonus_or_corr_out) {
		const uint32_t *p_bonus = target_masses + (size_t)k * vocab_size;

		*bonus_or_corr_out = sample_from_mass(p_bonus, vocab_size, rng_state);
	}
	return accepted;
}

/* ============================================================================
 * 5. Active-Prefix Mind-Git (Single Snapshot + Accepted-Step Replay)
 * ============================================================================ */

void zllm_mindgit_init(struct zllm_mindgit *mg,
		       const struct zllm_mindgit_ops *ops, void *user,
		       void *snap_buf, size_t snap_bytes,
		       void *replay_buf, size_t replay_cap)
{
	if (!mg) {
		return;
	}
	memset(mg, 0, sizeof(*mg));
	if (ops) {
		mg->ops = *ops;
	}
	mg->user = user;
	mg->snap_buf = snap_buf;
	mg->snap_bytes = snap_bytes;
	mg->replay_buf = (uint8_t *)replay_buf;
	mg->replay_cap = replay_cap;
}

int zllm_mindgit_begin_batch(struct zllm_mindgit *mg, uint32_t kv_pos, uint32_t step_id)
{
	if (!mg) {
		return -EINVAL;
	}
	mg->snap_kv_pos = kv_pos;
	mg->snap_step_id = step_id;
	mg->journal_len = 0U;
	mg->replay_used = 0U;

	if (mg->ops.state_snapshot != NULL) {
		if (!mg->snap_buf || mg->snap_bytes == 0U) {
			return -EINVAL;
		}
		int rc = mg->ops.state_snapshot(mg->snap_buf, mg->snap_bytes, mg->user);

		if (rc != 0) {
			mg->snap_valid = false;
			return rc;
		}
	}
	mg->snap_valid = true;
	mg->snapshots_taken++;
	return 0;
}

int zllm_mindgit_record_step(struct zllm_mindgit *mg, uint32_t token_id,
			     uint32_t kv_pos, const void *step_payload,
			     size_t payload_bytes)
{
	if (!mg || !mg->snap_valid) {
		return -EINVAL;
	}
	if (mg->journal_len >= ZLLM_SPEC_MAX_M) {
		return -ENOSPC;
	}

	uint32_t off = (uint32_t)mg->replay_used;

	if (step_payload != NULL && payload_bytes > 0U) {
		if (!mg->replay_buf || mg->replay_used + payload_bytes > mg->replay_cap) {
			return -ENOSPC;
		}
		memcpy(mg->replay_buf + mg->replay_used, step_payload, payload_bytes);
		mg->replay_used += payload_bytes;
	}

	struct zllm_mindgit_step_rec *rec = &mg->journal[mg->journal_len++];

	rec->token_id = token_id;
	rec->kv_pos = kv_pos;
	rec->payload_off = off;
	rec->payload_len = (uint32_t)payload_bytes;
	return 0;
}

int zllm_mindgit_commit_or_rollback(struct zllm_mindgit *mg,
				    uint32_t accepted_steps,
				    uint32_t total_steps)
{
	if (!mg || !mg->snap_valid || accepted_steps > total_steps) {
		return -EINVAL;
	}

	if (accepted_steps == total_steps) {
		mg->commits_fast++;
		return 0;
	}

	/* 1. Truncate KV cache length to exact accepted prefix. */
	if (mg->ops.kv_truncate != NULL) {
		int rc = mg->ops.kv_truncate(mg->snap_kv_pos + accepted_steps, mg->user);

		if (rc != 0) {
			return rc;
		}
	}

	/* 2. Restore single recurrent snapshot and replay only accepted steps. */
	if (mg->ops.state_restore != NULL) {
		int rc = mg->ops.state_restore(mg->snap_buf, mg->snap_bytes, mg->user);

		if (rc != 0) {
			return rc;
		}
		if (mg->ops.state_replay_step != NULL) {
			uint32_t replay_n = (accepted_steps < mg->journal_len)
					    ? accepted_steps : mg->journal_len;

			for (uint32_t i = 0U; i < replay_n; ++i) {
				const struct zllm_mindgit_step_rec *rec = &mg->journal[i];
				const void *payload = (rec->payload_len > 0U)
						      ? (const void *)(mg->replay_buf +
								       rec->payload_off)
						      : NULL;

				rc = mg->ops.state_replay_step(i, rec->token_id, payload,
							       rec->payload_len, mg->user);
				if (rc != 0) {
					return rc;
				}
				mg->replayed_steps++;
			}
		}
	}

	mg->rollbacks++;
	return 0;
}

int zllm_mindgit_rollback_to_snapshot(struct zllm_mindgit *mg, uint32_t *discarded_steps_out)
{
	if (!mg || !mg->snap_valid) {
		return -EINVAL;
	}
	if (discarded_steps_out) {
		*discarded_steps_out = mg->journal_len;
	}
	if (mg->ops.kv_truncate != NULL) {
		int rc = mg->ops.kv_truncate(mg->snap_kv_pos, mg->user);

		if (rc != 0) {
			return rc;
		}
	}
	if (mg->ops.state_restore != NULL) {
		int rc = mg->ops.state_restore(mg->snap_buf, mg->snap_bytes, mg->user);

		if (rc != 0) {
			return rc;
		}
	}
	mg->journal_len = 0U;
	mg->replay_used = 0U;
	mg->rollbacks++;
	return 0;
}

/* ============================================================================
 * 6. 1/64 Randomized-Phase Hardware Reference Judge
 * ============================================================================ */

void zllm_spec_judge_init(struct zllm_spec_judge *judge, uint64_t seed,
			  float cosine_threshold, bool require_tok_match)
{
	if (!judge) {
		return;
	}
	memset(judge, 0, sizeof(*judge));
	judge->rng_state = (seed != 0ULL) ? seed : 0x51EC0064ULL;
	judge->epoch_idx = UINT32_MAX;
	judge->cosine_threshold = (cosine_threshold > 0.0f) ? cosine_threshold : 0.995f;
	judge->require_tok_match = require_tok_match;
	judge->agreement_rate_q16 = 65536U;
	judge->min_cosine_seen = 1.0f;
}

bool zllm_spec_judge_should_check(struct zllm_spec_judge *judge, uint32_t step_idx)
{
	if (!judge) {
		return false;
	}
	uint32_t epoch = step_idx / ZLLM_JUDGE_PERIOD;

	if (epoch != judge->epoch_idx) {
		judge->epoch_idx = epoch;
		judge->epoch_phase = (uint32_t)(splitmix64_next(&judge->rng_state) &
						ZLLM_JUDGE_PERIOD_MASK);
	}
	return (step_idx & ZLLM_JUDGE_PERIOD_MASK) == judge->epoch_phase;
}

bool zllm_spec_judge_record(struct zllm_spec_judge *judge,
			    uint32_t fast_tok, uint32_t ref_tok,
			    float cosine_sim, bool has_nan)
{
	if (!judge) {
		return false;
	}
	judge->checks++;

	bool is_nan = has_nan || isnan(cosine_sim);
	bool drift = !is_nan && (cosine_sim < judge->cosine_threshold);
	bool tok_mismatch = (fast_tok != ref_tok);

	if (!is_nan && cosine_sim < judge->min_cosine_seen) {
		judge->min_cosine_seen = cosine_sim;
	}
	if (is_nan) {
		judge->nan_faults++;
	}
	if (drift) {
		judge->drift_faults++;
	}
	if (tok_mismatch) {
		judge->mismatches++;
	} else {
		judge->agreements++;
	}

	judge->agreement_rate_q16 = (uint32_t)(((uint64_t)judge->agreements << 16) /
					       (uint64_t)judge->checks);

	bool fault = is_nan || drift || (judge->require_tok_match && tok_mismatch);

	judge->last_fault = fault;
	if (fault) {
		judge->consecutive_faults++;
	} else {
		judge->consecutive_faults = 0U;
	}
	return fault;
}

/* ============================================================================
 * 7. Online ABBA / BAAB Draft-Length K Auto-Tuner
 * ============================================================================ */

static uint32_t pick_candidate_k(uint32_t cur_k, uint32_t min_k, uint32_t max_k, int32_t *dir)
{
	if (min_k >= max_k) {
		return cur_k;
	}
	if (*dir > 0) {
		if (cur_k < max_k) {
			return cur_k + 1U;
		}
		*dir = -1;
		return cur_k - 1U;
	}
	if (cur_k > min_k) {
		return cur_k - 1U;
	}
	*dir = 1;
	return cur_k + 1U;
}

void zllm_spec_autotune_init(struct zllm_spec_autotune *tuner,
			     uint32_t min_k, uint32_t max_k, uint32_t init_k)
{
	if (!tuner) {
		return;
	}
	memset(tuner, 0, sizeof(*tuner));
	if (min_k == 0U) {
		min_k = 1U;
	}
	if (max_k > ZLLM_SPEC_MAX_K) {
		max_k = ZLLM_SPEC_MAX_K;
	}
	if (max_k < min_k) {
		max_k = min_k;
	}
	if (init_k < min_k) {
		init_k = min_k;
	}
	if (init_k > max_k) {
		init_k = max_k;
	}
	tuner->min_k = min_k;
	tuner->max_k = max_k;
	tuner->cur_k = init_k;
	tuner->search_dir = 1;
	tuner->cand_k = pick_candidate_k(init_k, min_k, max_k, &tuner->search_dir);
	tuner->improve_margin = 0.02f;
}

static bool slot_is_candidate(uint32_t round_idx, uint32_t slot)
{
	/* Even round: A, B, B, A (slots 1,2 are B). Odd round: B, A, A, B (slots 0,3 are B). */
	bool is_middle = (slot == 1U || slot == 2U);

	return ((round_idx & 1U) == 0U) ? is_middle : !is_middle;
}

uint32_t zllm_spec_autotune_next_k(const struct zllm_spec_autotune *tuner)
{
	if (!tuner) {
		return 1U;
	}
	return slot_is_candidate(tuner->round_idx, tuner->slot_in_round)
	       ? tuner->cand_k : tuner->cur_k;
}

uint32_t zllm_spec_autotune_update(struct zllm_spec_autotune *tuner,
				   uint32_t used_k, uint32_t emitted_tokens,
				   uint64_t elapsed_us)
{
	if (!tuner) {
		return 1U;
	}
	if (elapsed_us == 0ULL) {
		elapsed_us = 1ULL;
	}

	bool is_b = slot_is_candidate(tuner->round_idx, tuner->slot_in_round);

	if (used_k == tuner->cand_k && is_b) {
		tuner->b_tokens += (uint64_t)emitted_tokens;
		tuner->b_us += elapsed_us;
	} else {
		tuner->a_tokens += (uint64_t)emitted_tokens;
		tuner->a_us += elapsed_us;
	}

	tuner->slot_in_round++;
	if (tuner->slot_in_round >= 4U) {
		tuner->slot_in_round = 0U;
		tuner->rounds_done++;

		double tps_a = (tuner->a_us > 0ULL)
			       ? ((double)tuner->a_tokens / (double)tuner->a_us) : 0.0;
		double tps_b = (tuner->b_us > 0ULL)
			       ? ((double)tuner->b_tokens / (double)tuner->b_us) : 0.0;

		if (tps_b > tps_a * (1.0 + (double)tuner->improve_margin)) {
			tuner->cur_k = tuner->cand_k;
			tuner->promotions++;
			tuner->stable_rounds = 0U;
		} else {
			/* Flip exploration direction on non-improvement. */
			tuner->search_dir = -tuner->search_dir;
			tuner->stable_rounds++;
		}

		tuner->cand_k = pick_candidate_k(tuner->cur_k, tuner->min_k,
						 tuner->max_k, &tuner->search_dir);
		tuner->a_tokens = 0ULL;
		tuner->a_us = 0ULL;
		tuner->b_tokens = 0ULL;
		tuner->b_us = 0ULL;
		tuner->round_idx++;
	}
	return tuner->cur_k;
}

/* ============================================================================
 * 8. Self-Test
 * ============================================================================ */

static struct zllm_pld_index g_st_pld;

/* Synthetic stateful DeltaNet-like linear recurrence for Mind-Git rollback+replay test. */
struct st_rec_model {
	uint32_t kv_len;
	float    state[4];
};

struct st_rec_step {
	float decay;
	float k[4];
	float v;
};

static int st_mg_kv_trunc(uint32_t new_kv_len, void *user)
{
	struct st_rec_model *m = (struct st_rec_model *)user;

	m->kv_len = new_kv_len;
	return 0;
}

static int st_mg_snap(void *snap_buf, size_t snap_bytes, void *user)
{
	const struct st_rec_model *m = (const struct st_rec_model *)user;

	if (snap_bytes < sizeof(m->state)) {
		return -ENOSPC;
	}
	memcpy(snap_buf, m->state, sizeof(m->state));
	return 0;
}

static int st_mg_restore(const void *snap_buf, size_t snap_bytes, void *user)
{
	struct st_rec_model *m = (struct st_rec_model *)user;

	if (snap_bytes < sizeof(m->state)) {
		return -EINVAL;
	}
	memcpy(m->state, snap_buf, sizeof(m->state));
	return 0;
}

static void st_rec_apply_state(struct st_rec_model *m, const struct st_rec_step *s)
{
	for (uint32_t i = 0U; i < 4U; ++i) {
		m->state[i] = m->state[i] * s->decay + s->k[i] * s->v;
	}
}

static void st_rec_apply(struct st_rec_model *m, const struct st_rec_step *s)
{
	st_rec_apply_state(m, s);
	m->kv_len++;
}

static int st_mg_replay(uint32_t step_idx, uint32_t token_id,
			const void *payload, size_t payload_bytes, void *user)
{
	(void)step_idx;
	(void)token_id;
	if (!payload || payload_bytes != sizeof(struct st_rec_step)) {
		return -EINVAL;
	}
	struct st_rec_model *m = (struct st_rec_model *)user;
	struct st_rec_step s;

	memcpy(&s, payload, sizeof(s));
	st_rec_apply_state(m, &s);
	return 0;
}

static uint32_t st_mtp_cb(uint32_t anchor_tok, const float *hidden_state,
			  uint32_t k_max, uint32_t *draft_out,
			  float *probs_out, void *user)
{
	(void)hidden_state;
	(void)user;
	uint32_t n = (k_max < 2U) ? k_max : 2U;

	for (uint32_t i = 0U; i < n; ++i) {
		draft_out[i] = anchor_tok + 10U + i;
		if (probs_out) {
			probs_out[i] = 0.8f;
		}
	}
	return n;
}

int zllm_spec_v2_selftest(void)
{
	/* 1. Verify PLD n-gram drafting (3-gram match, max 8 tokens). */
	zllm_pld_reset(&g_st_pld);
	static const uint32_t prompt[16] = {
		10U, 20U, 30U, 40U, 50U, 60U, 70U, 80U,
		90U, 100U, 110U, 120U, 130U, 140U, 150U, 160U
	};
	static const uint32_t gen[3] = { 10U, 20U, 30U };
	uint32_t draft[ZLLM_SPEC_MAX_K];
	uint32_t best_m = 0U;
	uint32_t n_draft = zllm_pld_draft(&g_st_pld, prompt, 16U, gen, 3U,
					  999U, 998U, 8U, draft, &best_m);
	if (n_draft != 8U || best_m != 3U || draft[0] != 40U || draft[7] != 110U) {
		return -1;
	}

	/* Verify AUTO fallback to MTP when PLD misses. */
	static const uint32_t miss_gen[2] = { 701U, 702U };
	enum zllm_draft_mode chosen = ZLLM_DRAFT_NONE;
	uint32_t n_auto = zllm_spec_propose(ZLLM_DRAFT_AUTO, &g_st_pld,
					    st_mtp_cb, NULL, NULL, NULL,
					    prompt, 16U, miss_gen, 2U,
					    NULL, 18U, 999U, 998U, 4U,
					    draft, NULL, &chosen);
	if (n_auto != 2U || chosen != ZLLM_DRAFT_MTP ||
	    draft[0] != 712U || draft[1] != 713U) {
		return -2;
	}

	/* 2. Verify lossless greedy verification (all-accept, partial, zero-accept). */
	uint32_t d_toks[4] = { 40U, 50U, 60U, 70U };
	uint32_t t_all[5]  = { 40U, 50U, 60U, 70U, 80U };
	uint32_t t_part[5] = { 40U, 50U, 99U, 70U, 80U };
	uint32_t t_zero[5] = { 41U, 50U, 60U, 70U, 80U };
	uint32_t acc[4];
	uint32_t bonus = 0U;

	if (zllm_spec_verify_greedy(d_toks, t_all, 4U, acc, &bonus) != 4U || bonus != 80U) {
		return -3;
	}
	if (zllm_spec_verify_greedy(d_toks, t_part, 4U, acc, &bonus) != 2U ||
	    acc[0] != 40U || acc[1] != 50U || bonus != 99U) {
		return -4;
	}
	if (zllm_spec_verify_greedy(d_toks, t_zero, 4U, acc, &bonus) != 0U || bonus != 41U) {
		return -5;
	}

	/* 3. Verify integer-mass conversion & exact stochastic rejection sampling. */
	const float target_logits[4] = { 1.2f, 0.4f, -0.3f, -1.0f };
	const float draft_logits[4]  = { 0.1f, 1.5f,  0.2f, -0.5f };
	uint32_t p_mass[8]; /* 2 positions x 4 vocab */
	uint32_t q_mass[4];

	if (zllm_spec_logits_to_mass(target_logits, 4U, 1.0f, p_mass) != 0 ||
	    zllm_spec_logits_to_mass(target_logits, 4U, 1.0f, p_mass + 4U) != 0 ||
	    zllm_spec_logits_to_mass(draft_logits, 4U, 1.0f, q_mass) != 0) {
		return -6;
	}
	uint64_t sum_p = 0ULL;
	uint64_t sum_q = 0ULL;

	for (uint32_t v = 0U; v < 4U; ++v) {
		sum_p += p_mass[v];
		sum_q += q_mass[v];
	}
	if (sum_p != ZLLM_SPEC_MASS_SCALE || sum_q != ZLLM_SPEC_MASS_SCALE) {
		return -7;
	}

	/* Monte Carlo proof that stochastic spec sampling recovers exact target distribution p. */
	uint64_t rng = 0x123456789ABCDEF0ULL;
	uint32_t hist[4] = { 0U, 0U, 0U, 0U };
	const uint32_t trials = 4000U;

	for (uint32_t t = 0U; t < trials; ++t) {
		uint32_t d0 = sample_from_mass(q_mass, 4U, &rng);
		uint32_t out_acc = 0U;
		uint32_t out_next = 0U;
		uint32_t n_acc = zllm_spec_verify_stochastic(&d0, p_mass, q_mass, 1U, 4U,
							     &rng, &out_acc, &out_next);
		uint32_t first_tok = (n_acc == 1U) ? out_acc : out_next;

		hist[first_tok]++;
	}
	double l1_err = 0.0;

	for (uint32_t v = 0U; v < 4U; ++v) {
		double p_true = (double)p_mass[v] / (double)ZLLM_SPEC_MASS_SCALE;
		double p_emp = (double)hist[v] / (double)trials;

		l1_err += fabs(p_true - p_emp);
	}
	if (l1_err >= 0.04) {
		return -8;
	}

	/* 4. Verify flattened branching draft tree verification. */
	struct zllm_draft_tree tree;

	zllm_draft_tree_init(&tree, 1U);
	int n1 = zllm_draft_tree_add(&tree, 0, 10U, 0.6f);
	int n2 = zllm_draft_tree_add(&tree, 0, 20U, 0.4f);
	int n3 = zllm_draft_tree_add(&tree, (int16_t)n2, 21U, 0.7f);
	int n4 = zllm_draft_tree_add(&tree, (int16_t)n3, 22U, 0.8f);

	if (n1 != 1 || n2 != 2 || n3 != 3 || n4 != 4 || tree.n_nodes != 5U) {
		return -9;
	}
	/* Target chooses branch 0 -> 2(20) -> 3(21) -> bonus 99 (rejects 22). */
	uint32_t tree_target[5] = { 20U, 999U, 21U, 99U, 888U };
	uint32_t path_toks[5];
	uint32_t path_nodes[5];
	uint32_t tree_bonus = 0U;
	uint32_t tree_acc = zllm_spec_verify_tree_greedy(&tree, tree_target,
							 path_toks, path_nodes, 5U, &tree_bonus);
	if (tree_acc != 2U || path_toks[0] != 20U || path_toks[1] != 21U ||
	    path_nodes[0] != 2U || path_nodes[1] != 3U || tree_bonus != 99U) {
		return -10;
	}

	/* 5. Verify Active-Prefix Mind-Git single-snapshot + accepted-step replay rollback. */
	struct st_rec_model live = { .kv_len = 10U, .state = { 1.0f, -0.5f, 0.25f, 2.0f } };
	struct st_rec_model golden = live;
	float snap_buf[4];
	uint8_t replay_buf[sizeof(struct st_rec_step) * 8U];
	struct zllm_mindgit_ops mg_ops = {
		.kv_truncate = st_mg_kv_trunc,
		.state_snapshot = st_mg_snap,
		.state_restore = st_mg_restore,
		.state_replay_step = st_mg_replay,
	};
	struct zllm_mindgit mg;

	zllm_mindgit_init(&mg, &mg_ops, &live, snap_buf, sizeof(snap_buf),
			  replay_buf, sizeof(replay_buf));
	if (zllm_mindgit_begin_batch(&mg, live.kv_len, 100U) != 0) {
		return -11;
	}
	/* Speculatively advance 4 steps, then accept only 2 -> rollback & replay 2. */
	struct st_rec_step steps[4] = {
		{ 0.90f, { 0.1f, 0.2f, 0.3f, 0.4f },  1.5f },
		{ 0.85f, { 0.5f, -0.1f, 0.2f, 0.0f }, -0.7f },
		{ 0.95f, { -0.3f, 0.4f, 0.1f, 0.2f },  2.0f },
		{ 0.80f, { 0.2f, 0.2f, -0.5f, 0.3f },  0.8f },
	};
	for (uint32_t i = 0U; i < 4U; ++i) {
		st_rec_apply(&live, &steps[i]);
		if (zllm_mindgit_record_step(&mg, 50U + i, 10U + i,
					     &steps[i], sizeof(steps[i])) != 0) {
			return -12;
		}
	}
	if (zllm_mindgit_commit_or_rollback(&mg, 2U, 4U) != 0) {
		return -13;
	}
	/* Golden runs only the 2 accepted steps from the original state. */
	st_rec_apply(&golden, &steps[0]);
	st_rec_apply(&golden, &steps[1]);
	if (live.kv_len != 12U || mg.rollbacks != 1U || mg.replayed_steps != 2U) {
		return -14;
	}
	for (uint32_t i = 0U; i < 4U; ++i) {
		if (fabsf(live.state[i] - golden.state[i]) >= 1e-6f) {
			return -15;
		}
	}

	/* 6. Verify 1/64 Hardware Reference Judge scheduling, counters, and fault detection. */
	struct zllm_spec_judge judge;

	zllm_spec_judge_init(&judge, 0xCAFEBABEULL, 0.995f, true);
	uint32_t scheduled = 0U;

	for (uint32_t s = 0U; s < 256U; ++s) {
		if (zllm_spec_judge_should_check(&judge, s)) {
			scheduled++;
			bool fault = zllm_spec_judge_record(&judge, 42U, 42U, 0.9999f, false);

			if (fault) {
				return -16;
			}
		}
	}
	if (scheduled != 4U || judge.checks != 4U || judge.agreements != 4U ||
	    judge.agreement_rate_q16 != 65536U) {
		return -17;
	}
	/* Inject silent drift fault -> must trigger fault and allow full Mind-Git rollback. */
	if (!zllm_spec_judge_record(&judge, 42U, 43U, 0.910f, false) ||
	    judge.drift_faults != 1U || judge.mismatches != 1U) {
		return -18;
	}
	uint32_t disc = 0U;

	if (zllm_mindgit_rollback_to_snapshot(&mg, &disc) != 0 || live.kv_len != 10U) {
		return -19;
	}

	/* 7. Verify online ABBA / BAAB draft-length K auto-tuner convergence to K = 4. */
	struct zllm_spec_autotune tuner;

	zllm_spec_autotune_init(&tuner, 1U, 8U, 1U);
	for (uint32_t step = 0U; step < 48U; ++step) {
		uint32_t k = zllm_spec_autotune_next_k(&tuner);
		/* Synthetic curve peaking cleanly at K = 4 (highest tok/us). */
		uint32_t diff = (k > 4U) ? (k - 4U) : (4U - k);
		uint32_t emitted = 1U + ((k <= 4U) ? k : 4U);
		uint64_t us = (uint64_t)(1000U + 220U * k + 180U * diff * diff);

		(void)zllm_spec_autotune_update(&tuner, k, emitted, us);
	}
	if (tuner.cur_k != 4U || tuner.promotions == 0U) {
		return -20;
	}

	return 0;
}
