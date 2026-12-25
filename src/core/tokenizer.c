/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <string.h>
#include "llm_engine.h"

uint32_t tok_encode_bpe(const uint8_t *text, uint32_t len, uint32_t *out_toks, uint32_t max_toks)
{
	if (len > max_toks) {
		len = max_toks;
	}
	if (len == 0) {
		return 0;
	}

	const uint32_t *b2t = g_llm.b2t;
	const merge_entry_t *ht = g_llm.ht;
	uint32_t ht_mask = g_llm.ht_mask;

	for (uint32_t i = 0; i < len; i++) {
		out_toks[i] = b2t[text[i]];
	}

	uint32_t n = len;
	while (n >= 2) {
		uint32_t best_rank = HT_EMPTY_RANK;
		int32_t best_idx = -1;
		uint32_t best_merged = 0;

		for (uint32_t i = 0; i + 1 < n; i++) {
			uint64_t key = ((uint64_t)out_toks[i] << 32) | (uint64_t)out_toks[i + 1];
			uint32_t slot = (uint32_t)((key * FIB_MULT_64) >> HT_SHIFT);

			for (;;) {
				uint32_t r = ht[slot].rank;
				if (r == HT_EMPTY_RANK) {
					break;
				}
				if (ht[slot].key == key) {
					if (r < best_rank) {
						best_rank = r;
						best_idx = (int32_t)i;
						best_merged = ht[slot].merged_id;
					}
					break;
				}
				slot = (slot + 1U) & ht_mask;
			}
		}

		if (best_idx < 0) {
			break;
		}

		out_toks[best_idx] = best_merged;
		memmove(&out_toks[best_idx + 1], &out_toks[best_idx + 2],
			(size_t)(n - (uint32_t)best_idx - 2U) * sizeof(uint32_t));
		n--;
	}

	return n;
}

uint32_t tok_build_chat_prompt(const char *prompt, uint32_t *out_toks, uint32_t max_toks,
			       bool raw_mode, bool think_mode)
{
	uint32_t slen = (uint32_t)strlen(prompt);

	if (raw_mode) {
		return tok_encode_bpe((const uint8_t *)prompt, slen, out_toks, max_toks);
	}

	if (max_toks < 16) {
		return 0;
	}

	uint32_t n = 0;
	out_toks[n++] = TOK_IM_START;
	out_toks[n++] = TOK_USER;
	out_toks[n++] = TOK_NL;

	n += tok_encode_bpe((const uint8_t *)prompt, slen, &out_toks[n], max_toks - 16);

	out_toks[n++] = TOK_IM_END;
	out_toks[n++] = TOK_NL;
	out_toks[n++] = TOK_IM_START;
	out_toks[n++] = TOK_ASSISTANT;
	out_toks[n++] = TOK_NL;

	if (!think_mode) {
		out_toks[n++] = TOK_THINK_START;
		out_toks[n++] = TOK_NL2;
		out_toks[n++] = TOK_THINK_END;
		out_toks[n++] = TOK_NL2;
	}

	return n;
}

const uint8_t *tok_get_bytes(uint32_t token_id, uint32_t *out_len)
{
	if (token_id >= g_llm.vocab_size) {
		*out_len = 0;
		return NULL;
	}
	uint32_t start = g_llm.tok_offs[token_id];
	uint32_t end = g_llm.tok_offs[token_id + 1];
	*out_len = end - start;
	return g_llm.tok_bytes + start;
}
