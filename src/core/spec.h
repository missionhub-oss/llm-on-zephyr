/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_SPEC_H
#define LLM_SPEC_H

#include <stdbool.h>
#include <stdint.h>

struct spec_stats {
	uint32_t single_steps;
	uint32_t batches;
	uint32_t proposed;
	uint32_t accepted;
	uint32_t fallbacks;
	uint32_t resume;
	uint32_t gated_skips;
	/* Adaptive acceptance EMA for short-match drafts (Q8: 256 = 1.0). */
	uint16_t ema_short_q8;
	uint8_t  short_trials;
	uint8_t  cooldown;
};

/* Reset the O(1) suffix hash table (optional; synced automatically on prompt change). */
void spec_index_reset(void);

/* Evaluate consecutive inputs starting at kv_pos. Return the next greedy ID for each. */
bool llm_verify_batch(const uint32_t *tokens, uint32_t count, uint32_t *predictions);

/*
 * The caller has emitted buf_gen[n_gen - 1] but has not fed it to the model.
 * Requires 0 < n_gen < max_tokens and space for the remaining output in KV.
 * Returns committed model steps. The first consumes the emitted token, further
 * steps append verified tokens to buf_gen. greedy_token holds the next ID.
 */
uint32_t spec_step(uint32_t n_prompt, uint32_t n_gen, uint32_t max_tokens,
		   struct spec_stats *stats);
void spec_print(const struct spec_stats *stats);

#endif
