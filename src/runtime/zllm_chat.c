/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_chat.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ============================================================================
 * 1. Table-Driven Chat Template Families
 * ============================================================================ */

static const struct zllm_chat_family_desc g_chat_families[ZLLM_CHAT_FAMILY_COUNT] = {
	[ZLLM_CHAT_CHATML_QWEN3] = {
		.id               = ZLLM_CHAT_CHATML_QWEN3,
		.flags            = ZLLM_CF_FLAG_IM_TOKS | ZLLM_CF_FLAG_THINK,
		.name             = "chatml_qwen3",
		.turn_open_text   = "<|im_start|>",
		.sys_prefix       = "system\n",
		.usr_prefix       = "user\n",
		.ast_prefix       = "assistant\n",
		.tool_prefix      = "user\n",
		.turn_close_text  = "<|im_end|>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "<think>",
		.think_close_text = "</think>",
		.think_skip_sep   = "\n\n",
		.think_enter_sep  = "\n",
	},
	[ZLLM_CHAT_QWEN35_THINK] = {
		.id               = ZLLM_CHAT_QWEN35_THINK,
		.flags            = ZLLM_CF_FLAG_IM_TOKS | ZLLM_CF_FLAG_THINK,
		.name             = "qwen35_think",
		.turn_open_text   = "<|im_start|>",
		.sys_prefix       = "system\n",
		.usr_prefix       = "user\n",
		.ast_prefix       = "assistant\n",
		.tool_prefix      = "user\n",
		.turn_close_text  = "<|im_end|>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "<think>",
		.think_close_text = "</think>",
		.think_skip_sep   = "\n\n",
		.think_enter_sep  = "\n",
	},
	[ZLLM_CHAT_QWEN4_EFFORT] = {
		.id               = ZLLM_CHAT_QWEN4_EFFORT,
		.flags            = ZLLM_CF_FLAG_IM_TOKS | ZLLM_CF_FLAG_THINK | ZLLM_CF_FLAG_QWEN4,
		.name             = "qwen4_effort",
		.turn_open_text   = "<|im_start|>",
		.sys_prefix       = "system\n",
		.usr_prefix       = "user\n",
		.ast_prefix       = "assistant\n",
		.tool_prefix      = "tool\n",
		.turn_close_text  = "<|im_end|>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "",
		.tr_close         = "\n",
		.think_open_text  = "<think>",
		.think_close_text = "</think>",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_LLAMA3] = {
		.id               = ZLLM_CHAT_LLAMA3,
		.flags            = ZLLM_CF_FLAG_IM_TOKS,
		.name             = "llama3",
		.turn_open_text   = "",
		.sys_prefix       = "<|start_header_id|>system<|end_header_id|>\n\n",
		.usr_prefix       = "<|start_header_id|>user<|end_header_id|>\n\n",
		.ast_prefix       = "<|start_header_id|>assistant<|end_header_id|>\n\n",
		.tool_prefix      = "<|start_header_id|>ipython<|end_header_id|>\n\n",
		.turn_close_text  = "<|eot_id|>",
		.turn_sep         = "",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_GEMMA] = {
		.id               = ZLLM_CHAT_GEMMA,
		.flags            = ZLLM_CF_FLAG_IM_TOKS | ZLLM_CF_FLAG_SYS_IN_USR,
		.name             = "gemma",
		.turn_open_text   = "<start_of_turn>",
		.sys_prefix       = "user\n[System] ",
		.usr_prefix       = "user\n",
		.ast_prefix       = "model\n",
		.tool_prefix      = "user\n",
		.turn_close_text  = "<end_of_turn>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_MINICPM] = {
		.id               = ZLLM_CHAT_MINICPM,
		.flags            = ZLLM_CF_FLAG_IM_TOKS,
		.name             = "minicpm",
		.turn_open_text   = "<|im_start|>",
		.sys_prefix       = "system\n",
		.usr_prefix       = "user\n",
		.ast_prefix       = "assistant\n",
		.tool_prefix      = "tool\n",
		.turn_close_text  = "<|im_end|>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_PHI3] = {
		.id               = ZLLM_CHAT_PHI3,
		.flags            = 0U,
		.name             = "phi3",
		.turn_open_text   = "",
		.sys_prefix       = "<|system|>\n",
		.usr_prefix       = "<|user|>\n",
		.ast_prefix       = "<|assistant|>\n",
		.tool_prefix      = "<|user|>\n",
		.turn_close_text  = "<|end|>",
		.turn_sep         = "\n",
		.tc_open          = "<tool_call>",
		.tc_close         = "</tool_call>",
		.tr_open          = "<tool_response>\n",
		.tr_close         = "\n</tool_response>",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_MISTRAL] = {
		.id               = ZLLM_CHAT_MISTRAL,
		.flags            = 0U,
		.name             = "mistral",
		.turn_open_text   = "",
		.sys_prefix       = "[INST] ",
		.usr_prefix       = "[INST] ",
		.ast_prefix       = "",
		.tool_prefix      = "[TOOL_RESULTS] ",
		.turn_close_text  = " [/INST]",
		.turn_sep         = "",
		.tc_open          = "[TOOL_CALLS]",
		.tc_close         = "",
		.tr_open          = "",
		.tr_close         = " [/TOOL_RESULTS]",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
	[ZLLM_CHAT_RAW] = {
		.id               = ZLLM_CHAT_RAW,
		.flags            = 0U,
		.name             = "raw",
		.turn_open_text   = "",
		.sys_prefix       = "",
		.usr_prefix       = "",
		.ast_prefix       = "",
		.tool_prefix      = "",
		.turn_close_text  = "",
		.turn_sep         = "",
		.tc_open          = "",
		.tc_close         = "",
		.tr_open          = "",
		.tr_close         = "",
		.think_open_text  = "",
		.think_close_text = "",
		.think_skip_sep   = "",
		.think_enter_sep  = "",
	},
};

static unsigned char ascii_lower(unsigned char c)
{
	if (c >= (unsigned char)'A' && c <= (unsigned char)'Z') {
		return (unsigned char)(c + 32U);
	}
	return c;
}

static bool str_contains_ci(const char *hay, const char *needle)
{
	if (!hay || !needle || needle[0] == '\0') {
		return false;
	}
	for (size_t i = 0U; hay[i] != '\0'; ++i) {
		size_t j = 0U;

		while (needle[j] != '\0' && hay[i + j] != '\0' &&
		       ascii_lower((unsigned char)hay[i + j]) ==
		       ascii_lower((unsigned char)needle[j])) {
			++j;
		}
		if (needle[j] == '\0') {
			return true;
		}
	}
	return false;
}

static bool str_equals_ci(const char *a, const char *b)
{
	if (!a || !b) {
		return false;
	}
	while (*a != '\0' && *b != '\0') {
		if (ascii_lower((unsigned char)*a) != ascii_lower((unsigned char)*b)) {
			return false;
		}
		++a;
		++b;
	}
	return (*a == '\0' && *b == '\0');
}

const struct zllm_chat_family_desc *zllm_chat_family_get(enum zllm_chat_family fam)
{
	if ((uint32_t)fam >= (uint32_t)ZLLM_CHAT_FAMILY_COUNT) {
		return &g_chat_families[ZLLM_CHAT_CHATML_QWEN3];
	}
	return &g_chat_families[fam];
}

const char *zllm_chat_family_name(enum zllm_chat_family fam)
{
	return zllm_chat_family_get(fam)->name;
}

enum zllm_chat_family zllm_chat_family_detect(const char *arch, const char *model_name)
{
	if (str_contains_ci(arch, "qwen4") || str_contains_ci(model_name, "qwen4")) {
		return ZLLM_CHAT_QWEN4_EFFORT;
	}
	if (str_contains_ci(arch, "qwen35") || str_contains_ci(arch, "qwen3.5") ||
	    str_contains_ci(model_name, "qwen3.5") || str_contains_ci(model_name, "qwen35")) {
		return ZLLM_CHAT_QWEN35_THINK;
	}
	if (str_contains_ci(arch, "llama") || str_contains_ci(model_name, "llama")) {
		return ZLLM_CHAT_LLAMA3;
	}
	if (str_contains_ci(arch, "gemma") || str_contains_ci(model_name, "gemma")) {
		return ZLLM_CHAT_GEMMA;
	}
	if (str_contains_ci(arch, "minicpm") || str_contains_ci(model_name, "minicpm")) {
		return ZLLM_CHAT_MINICPM;
	}
	if (str_contains_ci(arch, "phi") || str_contains_ci(model_name, "phi")) {
		return ZLLM_CHAT_PHI3;
	}
	if (str_contains_ci(arch, "mistral") || str_contains_ci(model_name, "mistral")) {
		return ZLLM_CHAT_MISTRAL;
	}
	if (str_contains_ci(arch, "qwen") || str_contains_ci(model_name, "qwen")) {
		return ZLLM_CHAT_CHATML_QWEN3;
	}
	if (str_contains_ci(arch, "raw") || str_contains_ci(model_name, "raw")) {
		return ZLLM_CHAT_RAW;
	}
	return ZLLM_CHAT_CHATML_QWEN3;
}

/* Safe bounded string builder helper. */
struct str_buf {
	char  *dst;
	size_t cap;
	size_t len;
	bool   overflow;
};

static void sb_append_mem(struct str_buf *sb, const char *src, size_t n)
{
	if (!src || n == 0U || sb->overflow) {
		return;
	}
	if (sb->len + n + 1U > sb->cap) {
		sb->overflow = true;
		return;
	}
	memcpy(sb->dst + sb->len, src, n);
	sb->len += n;
	sb->dst[sb->len] = '\0';
}

static void sb_append_str(struct str_buf *sb, const char *s)
{
	if (!s || s[0] == '\0') {
		return;
	}
	sb_append_mem(sb, s, strlen(s));
}

static const char *role_prefix(const struct zllm_chat_family_desc *d, enum zllm_chat_role role)
{
	switch (role) {
	case ZLLM_ROLE_SYSTEM:
		return d->sys_prefix;
	case ZLLM_ROLE_ASSISTANT:
		return d->ast_prefix;
	case ZLLM_ROLE_TOOL:
		return d->tool_prefix;
	case ZLLM_ROLE_USER:
	default:
		return d->usr_prefix;
	}
}

int zllm_chat_format_turn(enum zllm_chat_family fam, enum zllm_chat_role role,
			  const char *text, size_t text_len,
			  char *out, size_t out_cap)
{
	if (!out || out_cap == 0U) {
		return -EINVAL;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	struct str_buf sb = { .dst = out, .cap = out_cap, .len = 0U, .overflow = false };

	out[0] = '\0';
	if (fam == ZLLM_CHAT_RAW) {
		sb_append_mem(&sb, text, text_len);
		return sb.overflow ? -ENOSPC : (int)sb.len;
	}

	sb_append_str(&sb, d->turn_open_text);
	sb_append_str(&sb, role_prefix(d, role));
	sb_append_mem(&sb, text, text_len);

	if (fam == ZLLM_CHAT_MISTRAL && role == ZLLM_ROLE_ASSISTANT) {
		sb_append_str(&sb, "</s>");
	} else {
		sb_append_str(&sb, d->turn_close_text);
		sb_append_str(&sb, d->turn_sep);
	}
	return sb.overflow ? -ENOSPC : (int)sb.len;
}

int zllm_chat_format_asst_open(enum zllm_chat_family fam, enum zllm_effort_level effort,
			       char *out, size_t out_cap)
{
	if (!out || out_cap == 0U) {
		return -EINVAL;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	struct str_buf sb = { .dst = out, .cap = out_cap, .len = 0U, .overflow = false };

	out[0] = '\0';
	if (fam == ZLLM_CHAT_RAW) {
		return 0;
	}

	sb_append_str(&sb, d->turn_open_text);
	sb_append_str(&sb, d->ast_prefix);

	if ((d->flags & ZLLM_CF_FLAG_THINK) != 0U) {
		sb_append_str(&sb, d->think_open_text);
		if (effort == ZLLM_EFFORT_OFF) {
			sb_append_str(&sb, d->think_skip_sep);
			sb_append_str(&sb, d->think_close_text);
			sb_append_str(&sb, d->think_skip_sep);
		} else {
			sb_append_str(&sb, d->think_enter_sep);
		}
	}
	return sb.overflow ? -ENOSPC : (int)sb.len;
}

int zllm_chat_format_turn_close(enum zllm_chat_family fam, char *out, size_t out_cap)
{
	if (!out || out_cap == 0U) {
		return -EINVAL;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	struct str_buf sb = { .dst = out, .cap = out_cap, .len = 0U, .overflow = false };

	out[0] = '\0';
	if (fam == ZLLM_CHAT_RAW) {
		return 0;
	}
	if (fam == ZLLM_CHAT_MISTRAL) {
		sb_append_str(&sb, "</s>");
	} else {
		sb_append_str(&sb, d->turn_close_text);
		sb_append_str(&sb, d->turn_sep);
	}
	return sb.overflow ? -ENOSPC : (int)sb.len;
}

int zllm_chat_format_tool_resp(enum zllm_chat_family fam, enum zllm_effort_level effort,
			       const char *resp, size_t resp_len,
			       char *out, size_t out_cap)
{
	if (!out || out_cap == 0U) {
		return -EINVAL;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	struct str_buf sb = { .dst = out, .cap = out_cap, .len = 0U, .overflow = false };

	out[0] = '\0';
	if (fam == ZLLM_CHAT_RAW) {
		sb_append_mem(&sb, resp, resp_len);
		return sb.overflow ? -ENOSPC : (int)sb.len;
	}

	/* 1. Close prior assistant tool-call turn. */
	if (fam == ZLLM_CHAT_MISTRAL) {
		sb_append_str(&sb, "</s>");
	} else {
		sb_append_str(&sb, d->turn_close_text);
		sb_append_str(&sb, d->turn_sep);
	}

	/* 2. Emit tool response turn (Qwen4 uses dedicated tool\n without wrapper). */
	sb_append_str(&sb, d->turn_open_text);
	sb_append_str(&sb, d->tool_prefix);
	if ((d->flags & ZLLM_CF_FLAG_QWEN4) == 0U) {
		sb_append_str(&sb, d->tr_open);
	}
	sb_append_mem(&sb, resp, resp_len);
	if ((d->flags & ZLLM_CF_FLAG_QWEN4) != 0U) {
		sb_append_str(&sb, "\n");
	} else {
		sb_append_str(&sb, d->tr_close);
	}
	if (fam != ZLLM_CHAT_MISTRAL) {
		sb_append_str(&sb, d->turn_close_text);
		sb_append_str(&sb, d->turn_sep);
	}

	/* 3. Re-open assistant turn in the same KV cache. */
	char asst_open[128];
	int n_open = zllm_chat_format_asst_open(fam, effort, asst_open, sizeof(asst_open));

	if (n_open < 0) {
		return n_open;
	}
	sb_append_mem(&sb, asst_open, (size_t)n_open);
	return sb.overflow ? -ENOSPC : (int)sb.len;
}

/* Token-ID encoder helpers. */
static uint32_t push_tok(uint32_t tok, uint32_t *out, uint32_t pos, uint32_t cap)
{
	if (pos < cap) {
		out[pos++] = tok;
	}
	return pos;
}

static uint32_t encode_str_toks(const char *s, zllm_chat_encode_fn fn, void *user,
				uint32_t *out, uint32_t pos, uint32_t cap)
{
	if (!s || s[0] == '\0' || !fn || pos >= cap) {
		return pos;
	}
	size_t slen = strlen(s);
	uint32_t n = fn((const uint8_t *)s, (uint32_t)slen, out + pos, cap - pos, user);

	return (n <= cap - pos) ? (pos + n) : cap;
}

uint32_t zllm_chat_encode_turn(enum zllm_chat_family fam,
			       const struct zllm_chat_special_toks *sp,
			       enum zllm_chat_role role,
			       const uint8_t *text, uint32_t text_len,
			       zllm_chat_encode_fn encode_fn, void *user,
			       uint32_t *out_ids, uint32_t max_ids)
{
	if (!out_ids || max_ids == 0U || !encode_fn) {
		return 0U;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	uint32_t pos = 0U;

	if (fam == ZLLM_CHAT_RAW) {
		if (text && text_len > 0U) {
			pos += encode_fn(text, text_len, out_ids, max_ids, user);
		}
		return pos;
	}

	if ((d->flags & ZLLM_CF_FLAG_IM_TOKS) != 0U && sp && sp->im_start != 0U) {
		pos = push_tok(sp->im_start, out_ids, pos, max_ids);
	} else {
		pos = encode_str_toks(d->turn_open_text, encode_fn, user, out_ids, pos, max_ids);
	}

	pos = encode_str_toks(role_prefix(d, role), encode_fn, user, out_ids, pos, max_ids);

	if (text && text_len > 0U && pos < max_ids) {
		uint32_t n = encode_fn(text, text_len, out_ids + pos, max_ids - pos, user);

		pos = (n <= max_ids - pos) ? (pos + n) : max_ids;
	}

	if ((d->flags & ZLLM_CF_FLAG_IM_TOKS) != 0U && sp && sp->im_end != 0U) {
		pos = push_tok(sp->im_end, out_ids, pos, max_ids);
	} else if (fam == ZLLM_CHAT_MISTRAL && role == ZLLM_ROLE_ASSISTANT) {
		if (sp && sp->eos != 0U) {
			pos = push_tok(sp->eos, out_ids, pos, max_ids);
		} else {
			pos = encode_str_toks("</s>", encode_fn, user, out_ids, pos, max_ids);
		}
		return pos;
	} else {
		pos = encode_str_toks(d->turn_close_text, encode_fn, user, out_ids, pos, max_ids);
	}

	pos = encode_str_toks(d->turn_sep, encode_fn, user, out_ids, pos, max_ids);
	return pos;
}

uint32_t zllm_chat_encode_asst_open(enum zllm_chat_family fam,
				    const struct zllm_chat_special_toks *sp,
				    enum zllm_effort_level effort,
				    zllm_chat_encode_fn encode_fn, void *user,
				    uint32_t *out_ids, uint32_t max_ids)
{
	if (!out_ids || max_ids == 0U || !encode_fn) {
		return 0U;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	uint32_t pos = 0U;

	if (fam == ZLLM_CHAT_RAW) {
		return 0U;
	}

	if ((d->flags & ZLLM_CF_FLAG_IM_TOKS) != 0U && sp && sp->im_start != 0U) {
		pos = push_tok(sp->im_start, out_ids, pos, max_ids);
	} else {
		pos = encode_str_toks(d->turn_open_text, encode_fn, user, out_ids, pos, max_ids);
	}

	pos = encode_str_toks(d->ast_prefix, encode_fn, user, out_ids, pos, max_ids);

	if ((d->flags & ZLLM_CF_FLAG_THINK) != 0U) {
		if (sp && sp->think_start != 0U) {
			pos = push_tok(sp->think_start, out_ids, pos, max_ids);
		} else {
			pos = encode_str_toks(d->think_open_text, encode_fn, user,
					      out_ids, pos, max_ids);
		}

		if (effort == ZLLM_EFFORT_OFF) {
			pos = encode_str_toks(d->think_skip_sep, encode_fn, user,
					      out_ids, pos, max_ids);
			if (sp && sp->think_end != 0U) {
				pos = push_tok(sp->think_end, out_ids, pos, max_ids);
			} else {
				pos = encode_str_toks(d->think_close_text, encode_fn, user,
						      out_ids, pos, max_ids);
			}
			pos = encode_str_toks(d->think_skip_sep, encode_fn, user,
					      out_ids, pos, max_ids);
		} else {
			pos = encode_str_toks(d->think_enter_sep, encode_fn, user,
					      out_ids, pos, max_ids);
		}
	}
	return pos;
}

uint32_t zllm_chat_encode_turn_close(enum zllm_chat_family fam,
				     const struct zllm_chat_special_toks *sp,
				     zllm_chat_encode_fn encode_fn, void *user,
				     uint32_t *out_ids, uint32_t max_ids)
{
	if (!out_ids || max_ids == 0U || !encode_fn || fam == ZLLM_CHAT_RAW) {
		return 0U;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	uint32_t pos = 0U;

	if ((d->flags & ZLLM_CF_FLAG_IM_TOKS) != 0U && sp && sp->im_end != 0U) {
		pos = push_tok(sp->im_end, out_ids, pos, max_ids);
	} else if (fam == ZLLM_CHAT_MISTRAL) {
		if (sp && sp->eos != 0U) {
			pos = push_tok(sp->eos, out_ids, pos, max_ids);
		} else {
			pos = encode_str_toks("</s>", encode_fn, user, out_ids, pos, max_ids);
		}
		return pos;
	} else {
		pos = encode_str_toks(d->turn_close_text, encode_fn, user, out_ids, pos, max_ids);
	}
	pos = encode_str_toks(d->turn_sep, encode_fn, user, out_ids, pos, max_ids);
	return pos;
}

uint32_t zllm_chat_encode_tool_resp(enum zllm_chat_family fam,
				    const struct zllm_chat_special_toks *sp,
				    enum zllm_effort_level effort,
				    const uint8_t *resp, uint32_t resp_len,
				    zllm_chat_encode_fn encode_fn, void *user,
				    uint32_t *out_ids, uint32_t max_ids)
{
	if (!out_ids || max_ids == 0U || !encode_fn) {
		return 0U;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(fam);
	uint32_t pos = 0U;

	if (fam == ZLLM_CHAT_RAW) {
		if (resp && resp_len > 0U) {
			pos += encode_fn(resp, resp_len, out_ids, max_ids, user);
		}
		return pos;
	}

	pos += zllm_chat_encode_turn_close(fam, sp, encode_fn, user, out_ids + pos, max_ids - pos);

	if ((d->flags & ZLLM_CF_FLAG_IM_TOKS) != 0U && sp && sp->im_start != 0U) {
		pos = push_tok(sp->im_start, out_ids, pos, max_ids);
	} else {
		pos = encode_str_toks(d->turn_open_text, encode_fn, user, out_ids, pos, max_ids);
	}

	pos = encode_str_toks(d->tool_prefix, encode_fn, user, out_ids, pos, max_ids);

	if ((d->flags & ZLLM_CF_FLAG_QWEN4) == 0U) {
		if (sp && sp->tool_resp_open != 0U) {
			pos = push_tok(sp->tool_resp_open, out_ids, pos, max_ids);
			pos = encode_str_toks("\n", encode_fn, user, out_ids, pos, max_ids);
		} else {
			pos = encode_str_toks(d->tr_open, encode_fn, user, out_ids, pos, max_ids);
		}
	}

	if (resp && resp_len > 0U && pos < max_ids) {
		uint32_t n = encode_fn(resp, resp_len, out_ids + pos, max_ids - pos, user);

		pos = (n <= max_ids - pos) ? (pos + n) : max_ids;
	}

	if ((d->flags & ZLLM_CF_FLAG_QWEN4) != 0U) {
		pos = encode_str_toks("\n", encode_fn, user, out_ids, pos, max_ids);
	} else if (sp && sp->tool_resp_close != 0U) {
		pos = encode_str_toks("\n", encode_fn, user, out_ids, pos, max_ids);
		pos = push_tok(sp->tool_resp_close, out_ids, pos, max_ids);
	} else {
		pos = encode_str_toks(d->tr_close, encode_fn, user, out_ids, pos, max_ids);
	}

	if (fam != ZLLM_CHAT_MISTRAL) {
		pos += zllm_chat_encode_turn_close(fam, sp, encode_fn, user,
						   out_ids + pos, max_ids - pos);
	}
	pos += zllm_chat_encode_asst_open(fam, sp, effort, encode_fn, user,
					  out_ids + pos, max_ids - pos);
	return pos;
}

/* ============================================================================
 * 2. /effort Thinking Budget Controller (Zero KV Wipe)
 * ============================================================================ */

uint32_t zllm_effort_default_budget(enum zllm_effort_level level)
{
	switch (level) {
	case ZLLM_EFFORT_OFF:
		return 0U;
	case ZLLM_EFFORT_LOW:
		return 128U;
	case ZLLM_EFFORT_HIGH:
		return 512U;
	case ZLLM_EFFORT_XHIGH:
		return 2048U;
	default:
		return 128U;
	}
}

const char *zllm_effort_name(enum zllm_effort_level level)
{
	switch (level) {
	case ZLLM_EFFORT_OFF:
		return "off";
	case ZLLM_EFFORT_LOW:
		return "low";
	case ZLLM_EFFORT_HIGH:
		return "high";
	case ZLLM_EFFORT_XHIGH:
		return "xhigh";
	default:
		return "unknown";
	}
}

int zllm_effort_parse(const char *arg, enum zllm_effort_level *level_out)
{
	if (!arg || !level_out) {
		return -EINVAL;
	}
	while (*arg == ' ' || *arg == '\t') {
		++arg;
	}
	/* Allow optional "/effort " command prefix. */
	if (arg[0] == '/' &&
	    (arg[1] == 'e' || arg[1] == 'E') &&
	    (arg[2] == 'f' || arg[2] == 'F') &&
	    (arg[3] == 'f' || arg[3] == 'F') &&
	    (arg[4] == 'o' || arg[4] == 'O') &&
	    (arg[5] == 'r' || arg[5] == 'R') &&
	    (arg[6] == 't' || arg[6] == 'T') &&
	    (arg[7] == ' ' || arg[7] == '\t')) {
		arg += 8;
		while (*arg == ' ' || *arg == '\t') {
			++arg;
		}
	}

	if (str_equals_ci(arg, "off") || str_equals_ci(arg, "none") || str_equals_ci(arg, "0")) {
		*level_out = ZLLM_EFFORT_OFF;
		return 0;
	}
	if (str_equals_ci(arg, "low") || str_equals_ci(arg, "1")) {
		*level_out = ZLLM_EFFORT_LOW;
		return 0;
	}
	if (str_equals_ci(arg, "high") || str_equals_ci(arg, "2")) {
		*level_out = ZLLM_EFFORT_HIGH;
		return 0;
	}
	if (str_equals_ci(arg, "xhigh") || str_equals_ci(arg, "max") || str_equals_ci(arg, "3")) {
		*level_out = ZLLM_EFFORT_XHIGH;
		return 0;
	}
	return -EINVAL;
}

void zllm_effort_init(struct zllm_effort_ctrl *ctrl, enum zllm_chat_family family,
		      enum zllm_effort_level level)
{
	if (!ctrl) {
		return;
	}
	memset(ctrl, 0, sizeof(*ctrl));
	ctrl->family = family;
	ctrl->level = level;
	ctrl->think_budget = zllm_effort_default_budget(level);
	ctrl->skip_think = (level == ZLLM_EFFORT_OFF);
	ctrl->kv_epoch = 1U;
}

void zllm_effort_set(struct zllm_effort_ctrl *ctrl, enum zllm_effort_level level)
{
	if (!ctrl) {
		return;
	}
	/* Deliberately preserves kv_epoch and kv_pos_snapshot: zero KV wipe. */
	ctrl->level = level;
	ctrl->think_budget = zllm_effort_default_budget(level);
	ctrl->skip_think = (level == ZLLM_EFFORT_OFF);
	ctrl->transitions++;
}

void zllm_effort_set_custom_budget(struct zllm_effort_ctrl *ctrl, uint32_t budget)
{
	if (!ctrl) {
		return;
	}
	ctrl->think_budget = budget;
	ctrl->skip_think = (budget == 0U);
	ctrl->transitions++;
}

void zllm_effort_begin_turn(struct zllm_effort_ctrl *ctrl)
{
	if (!ctrl) {
		return;
	}
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(ctrl->family);

	ctrl->think_tokens_used = 0U;
	ctrl->force_close_sent = false;
	ctrl->in_think = ((d->flags & ZLLM_CF_FLAG_THINK) != 0U) && !ctrl->skip_think;
}

bool zllm_effort_on_token(struct zllm_effort_ctrl *ctrl, uint32_t tok_id,
			  uint32_t tok_think_end)
{
	if (!ctrl || !ctrl->in_think) {
		return false;
	}
	if (tok_think_end != 0U && tok_id == tok_think_end) {
		ctrl->in_think = false;
		return false;
	}
	ctrl->think_tokens_used++;
	if (ctrl->think_budget > 0U && ctrl->think_tokens_used >= ctrl->think_budget) {
		ctrl->in_think = false;
		ctrl->force_close_sent = true;
		return true;
	}
	return false;
}

const char *zllm_effort_close_suffix(enum zllm_chat_family family)
{
	const struct zllm_chat_family_desc *d = zllm_chat_family_get(family);

	if ((d->flags & ZLLM_CF_FLAG_THINK) == 0U) {
		return "";
	}
	if ((d->flags & ZLLM_CF_FLAG_QWEN4) != 0U) {
		return "</think>";
	}
	return "\n</think>\n\n";
}

/* ============================================================================
 * 3. Regex-Class Unicode Pre-Tokenizer (Qwen / Llama-3 / GPT-4)
 * ============================================================================ */

enum pretok_char_class {
	PT_OTHER  = 0,
	PT_LETTER = 1,
	PT_NUMBER = 2,
	PT_SPACE  = 3, /* Whitespace other than CR/LF */
	PT_NL     = 4, /* CR or LF */
};

struct uc_range {
	uint32_t lo;
	uint32_t hi;
};

/*
 * Compact sorted Unicode category tables covering Latin Extended, Greek,
 * Cyrillic, Armenian, Hebrew, Arabic, Devanagari, Thai, Georgian, Ethiopic,
 * Hiragana, Katakana, Bopomofo, Hangul, CJK Unified Ideographs & Compatibility,
 * and Fullwidth forms.
 */
static const struct uc_range g_uc_letter_ranges[] = {
	{ 0x00AAU, 0x00AAU }, { 0x00B5U, 0x00B5U }, { 0x00BAU, 0x00BAU },
	{ 0x00C0U, 0x00D6U }, { 0x00D8U, 0x00F6U }, { 0x00F8U, 0x02C1U },
	{ 0x02C6U, 0x02D1U }, { 0x02E0U, 0x02E4U }, { 0x0370U, 0x0374U },
	{ 0x0376U, 0x0377U }, { 0x037AU, 0x037DU }, { 0x0386U, 0x0386U },
	{ 0x0388U, 0x038AU }, { 0x038CU, 0x038CU }, { 0x038EU, 0x03A1U },
	{ 0x03A3U, 0x03F5U }, { 0x03F7U, 0x0481U }, { 0x048AU, 0x052FU },
	{ 0x0531U, 0x0556U }, { 0x0560U, 0x0588U }, { 0x05D0U, 0x05EAU },
	{ 0x05EFU, 0x05F2U }, { 0x0620U, 0x064AU }, { 0x066EU, 0x066FU },
	{ 0x0671U, 0x06D3U }, { 0x06D5U, 0x06D5U }, { 0x06FAU, 0x06FCU },
	{ 0x0904U, 0x0939U }, { 0x0958U, 0x0961U }, { 0x0985U, 0x098CU },
	{ 0x098FU, 0x0990U }, { 0x0993U, 0x09A8U }, { 0x09AAU, 0x09B0U },
	{ 0x09B6U, 0x09B9U }, { 0x0E01U, 0x0E30U }, { 0x0E32U, 0x0E33U },
	{ 0x0E40U, 0x0E46U }, { 0x10A0U, 0x10C5U }, { 0x10D0U, 0x10FAU },
	{ 0x1100U, 0x1248U }, { 0x1E00U, 0x1F15U }, { 0x1F18U, 0x1F1DU },
	{ 0x1F20U, 0x1F45U }, { 0x1F48U, 0x1F4DU }, { 0x1F50U, 0x1F57U },
	{ 0x1F5FU, 0x1F7DU }, { 0x1F80U, 0x1FB4U }, { 0x1FB6U, 0x1FBCU },
	{ 0x2102U, 0x2102U }, { 0x210AU, 0x2113U }, { 0x2115U, 0x2115U },
	{ 0x2119U, 0x211DU }, { 0x2124U, 0x2124U }, { 0x2126U, 0x2126U },
	{ 0x212AU, 0x212DU }, { 0x212FU, 0x2139U }, { 0x3005U, 0x3006U },
	{ 0x3031U, 0x3035U }, { 0x303BU, 0x303CU }, { 0x3041U, 0x3096U },
	{ 0x309DU, 0x309FU }, { 0x30A1U, 0x30FAU }, { 0x30FCU, 0x30FFU },
	{ 0x3105U, 0x312FU }, { 0x3131U, 0x318EU }, { 0x31A0U, 0x31BFU },
	{ 0x3400U, 0x4DBFU }, { 0x4E00U, 0x9FFFU }, { 0xA000U, 0xA48CU },
	{ 0xAC00U, 0xD7A3U }, { 0xF900U, 0xFA6DU }, { 0xFA70U, 0xFAD9U },
	{ 0xFB00U, 0xFB06U }, { 0xFF21U, 0xFF3AU }, { 0xFF41U, 0xFF5AU },
	{ 0xFF66U, 0xFFBEU }, { 0x20000U, 0x2A6DFU }, { 0x2A700U, 0x2B739U },
	{ 0x2B740U, 0x2B81DU }, { 0x2B820U, 0x2CEA1U }, { 0x2CEB0U, 0x2EBE0U },
};

static const struct uc_range g_uc_number_ranges[] = {
	{ 0x00B2U, 0x00B3U }, { 0x00B9U, 0x00B9U }, { 0x00BCU, 0x00BEU },
	{ 0x0660U, 0x0669U }, { 0x06F0U, 0x06F9U }, { 0x0966U, 0x096FU },
	{ 0x09E6U, 0x09EFU }, { 0x0E50U, 0x0E59U }, { 0x2070U, 0x2070U },
	{ 0x2074U, 0x2079U }, { 0x2080U, 0x2089U }, { 0x2150U, 0x2182U },
	{ 0x2185U, 0x2189U }, { 0x2460U, 0x249BU }, { 0x3007U, 0x3007U },
	{ 0x3021U, 0x3029U }, { 0xFF10U, 0xFF19U },
};

static const struct uc_range g_uc_space_ranges[] = {
	{ 0x0085U, 0x0085U }, { 0x00A0U, 0x00A0U }, { 0x1680U, 0x1680U },
	{ 0x2000U, 0x200AU }, { 0x2028U, 0x2029U }, { 0x202FU, 0x202FU },
	{ 0x205FU, 0x205FU }, { 0x3000U, 0x3000U },
};

static bool uc_in_ranges(uint32_t cp, const struct uc_range *tbl, size_t n)
{
	size_t lo = 0U;
	size_t hi = n;

	while (lo < hi) {
		size_t mid = lo + ((hi - lo) >> 1);

		if (cp < tbl[mid].lo) {
			hi = mid;
		} else if (cp > tbl[mid].hi) {
			lo = mid + 1U;
		} else {
			return true;
		}
	}
	return false;
}

static enum pretok_char_class pt_classify(const uint8_t *p, const uint8_t *end, size_t *bytes_out)
{
	uint8_t b0 = p[0];

	*bytes_out = 1U;
	if (b0 < 0x80U) {
		if (b0 == '\n' || b0 == '\r') {
			return PT_NL;
		}
		if (b0 == ' ' || b0 == '\t' || b0 == '\v' || b0 == '\f') {
			return PT_SPACE;
		}
		if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z')) {
			return PT_LETTER;
		}
		if (b0 >= '0' && b0 <= '9') {
			return PT_NUMBER;
		}
		return PT_OTHER;
	}

	size_t avail = (size_t)(end - p);
	uint32_t cp = 0U;

	if ((b0 & 0xE0U) == 0xC0U) {
		if (avail < 2U || (p[1] & 0xC0U) != 0x80U) {
			return PT_OTHER;
		}
		cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
		if (cp < 0x80U) {
			return PT_OTHER;
		}
		*bytes_out = 2U;
	} else if ((b0 & 0xF0U) == 0xE0U) {
		if (avail < 3U || (p[1] & 0xC0U) != 0x80U || (p[2] & 0xC0U) != 0x80U) {
			return PT_OTHER;
		}
		cp = ((uint32_t)(b0 & 0x0FU) << 12) |
		     ((uint32_t)(p[1] & 0x3FU) << 6) |
		     (uint32_t)(p[2] & 0x3FU);
		if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) {
			return PT_OTHER;
		}
		*bytes_out = 3U;
	} else if ((b0 & 0xF8U) == 0xF0U) {
		if (avail < 4U || (p[1] & 0xC0U) != 0x80U ||
		    (p[2] & 0xC0U) != 0x80U || (p[3] & 0xC0U) != 0x80U) {
			return PT_OTHER;
		}
		cp = ((uint32_t)(b0 & 0x07U) << 18) |
		     ((uint32_t)(p[1] & 0x3FU) << 12) |
		     ((uint32_t)(p[2] & 0x3FU) << 6) |
		     (uint32_t)(p[3] & 0x3FU);
		if (cp < 0x10000U || cp > 0x10FFFFU) {
			return PT_OTHER;
		}
		*bytes_out = 4U;
	} else {
		return PT_OTHER;
	}

	if (uc_in_ranges(cp, g_uc_letter_ranges,
			 sizeof(g_uc_letter_ranges) / sizeof(g_uc_letter_ranges[0]))) {
		return PT_LETTER;
	}
	if (uc_in_ranges(cp, g_uc_number_ranges,
			 sizeof(g_uc_number_ranges) / sizeof(g_uc_number_ranges[0]))) {
		return PT_NUMBER;
	}
	if (uc_in_ranges(cp, g_uc_space_ranges,
			 sizeof(g_uc_space_ranges) / sizeof(g_uc_space_ranges[0]))) {
		return PT_SPACE;
	}
	return PT_OTHER;
}

size_t zllm_pretok_next(const uint8_t *text, size_t len, enum zllm_pretok_mode mode)
{
	if (!text || len == 0U) {
		return 0U;
	}
	const uint8_t *end = text + len;

	/* 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
	if (text[0] == (uint8_t)'\'' && len >= 2U) {
		unsigned char c1 = ascii_lower(text[1]);

		if (c1 == (unsigned char)'s' || c1 == (unsigned char)'t' ||
		    c1 == (unsigned char)'m' || c1 == (unsigned char)'d') {
			return 2U;
		}
		if (len >= 3U) {
			unsigned char c2 = ascii_lower(text[2]);

			if ((c1 == (unsigned char)'r' && c2 == (unsigned char)'e') ||
			    (c1 == (unsigned char)'v' && c2 == (unsigned char)'e') ||
			    (c1 == (unsigned char)'l' && c2 == (unsigned char)'l')) {
				return 3U;
			}
		}
	}

	size_t c0_len = 0U;
	enum pretok_char_class c0 = pt_classify(text, end, &c0_len);

	/* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
	if (c0 == PT_LETTER) {
		const uint8_t *cur = text + c0_len;

		while (cur < end) {
			size_t step = 0U;

			if (pt_classify(cur, end, &step) != PT_LETTER) {
				break;
			}
			cur += step;
		}
		return (size_t)(cur - text);
	}
	if ((c0 == PT_OTHER || c0 == PT_SPACE) && (text + c0_len) < end) {
		const uint8_t *cur = text + c0_len;
		size_t step = 0U;

		if (pt_classify(cur, end, &step) == PT_LETTER) {
			cur += step;
			while (cur < end) {
				if (pt_classify(cur, end, &step) != PT_LETTER) {
					break;
				}
				cur += step;
			}
			return (size_t)(cur - text);
		}
	}

	/* 3. Digits: \p{N} for Qwen, \p{N}{1,3} for Llama-3 / GPT-4. */
	if (c0 == PT_NUMBER) {
		uint32_t max_digits = (mode == ZLLM_PRETOK_QWEN) ? 1U : 3U;
		uint32_t count = 1U;
		const uint8_t *cur = text + c0_len;

		while (count < max_digits && cur < end) {
			size_t step = 0U;

			if (pt_classify(cur, end, &step) != PT_NUMBER) {
				break;
			}
			cur += step;
			count++;
		}
		return (size_t)(cur - text);
	}

	/* 4. Punctuation/symbol run:  ?[^\s\p{L}\p{N}]+[\r\n]* */
	{
		const uint8_t *cur = text;

		if (cur[0] == (uint8_t)' ') {
			cur++;
		}
		const uint8_t *run_start = cur;

		while (cur < end) {
			size_t step = 0U;

			if (pt_classify(cur, end, &step) != PT_OTHER) {
				break;
			}
			cur += step;
		}
		if (cur > run_start) {
			while (cur < end && (*cur == (uint8_t)'\n' || *cur == (uint8_t)'\r')) {
				cur++;
			}
			return (size_t)(cur - text);
		}
	}

	/* 5. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+ */
	{
		const uint8_t *cur = text;
		const uint8_t *last_nl_end = NULL;
		const uint8_t *last_ws_start = text;

		while (cur < end) {
			size_t step = 0U;
			enum pretok_char_class cls = pt_classify(cur, end, &step);

			if (cls != PT_SPACE && cls != PT_NL) {
				break;
			}
			last_ws_start = cur;
			cur += step;
			if (cls == PT_NL) {
				last_nl_end = cur;
			}
		}
		if (last_nl_end != NULL) {
			return (size_t)(last_nl_end - text);
		}
		if (cur >= end || last_ws_start == text) {
			return (size_t)(cur - text);
		}
		return (size_t)(last_ws_start - text);
	}
}

size_t zllm_pretok_split(const uint8_t *text, size_t len, enum zllm_pretok_mode mode,
			 struct zllm_pretok_span *spans, size_t max_spans)
{
	if (!text || len == 0U) {
		return 0U;
	}
	size_t off = 0U;
	size_t count = 0U;

	while (off < len) {
		size_t piece = zllm_pretok_next(text + off, len - off, mode);

		if (piece == 0U) {
			piece = 1U;
		}
		if (spans && count < max_spans) {
			spans[count].offset = (uint32_t)off;
			spans[count].len = (uint32_t)piece;
		}
		off += piece;
		count++;
	}
	return count;
}

/* ============================================================================
 * 4. 8-Slot LRU Pre-Tokenized Prompt Cache
 * ============================================================================ */

static uint64_t fnv1a_64(const uint8_t *data, uint32_t len)
{
	uint64_t h = 0xcbf29ce484222325ULL;

	for (uint32_t i = 0U; i < len; ++i) {
		h ^= (uint64_t)data[i];
		h *= 0x100000001b3ULL;
	}
	return h;
}

static uint64_t mix_hash_64(const uint8_t *data, uint32_t len, uint32_t tag)
{
	uint64_t h = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)tag << 32) ^ (uint64_t)len;

	for (uint32_t i = 0U; i < len; ++i) {
		h ^= (uint64_t)data[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
	}
	h ^= h >> 30;
	h *= 0xbf58476d1ce4e5b9ULL;
	h ^= h >> 27;
	h *= 0x94d049bb133111ebULL;
	h ^= h >> 31;
	return h;
}

static uint32_t pack_cache_meta(enum zllm_chat_family fam,
				enum zllm_effort_level effort,
				enum zllm_pretok_mode mode)
{
	return ((uint32_t)fam & 0xFFU) |
	       (((uint32_t)effort & 0xFFU) << 8) |
	       (((uint32_t)mode & 0xFFU) << 16);
}

void zllm_pretok_cache_init(struct zllm_pretok_cache *cache)
{
	if (!cache) {
		return;
	}
	memset(cache, 0, sizeof(*cache));
}

void zllm_pretok_cache_invalidate(struct zllm_pretok_cache *cache)
{
	if (!cache) {
		return;
	}
	for (uint32_t i = 0U; i < ZLLM_PRETOK_CACHE_SLOTS; ++i) {
		cache->slots[i].valid = false;
	}
}

bool zllm_pretok_cache_lookup(struct zllm_pretok_cache *cache,
			      const uint8_t *text, uint32_t text_len,
			      enum zllm_chat_family fam,
			      enum zllm_effort_level effort,
			      enum zllm_pretok_mode mode,
			      uint32_t *out_toks, uint32_t max_toks,
			      uint32_t *n_toks_out)
{
	if (!cache || (!text && text_len > 0U)) {
		return false;
	}
	uint32_t meta = pack_cache_meta(fam, effort, mode);
	uint64_t h_lo = fnv1a_64(text, text_len);
	uint64_t h_hi = mix_hash_64(text, text_len, meta);

	for (uint32_t i = 0U; i < ZLLM_PRETOK_CACHE_SLOTS; ++i) {
		struct zllm_pretok_cache_slot *s = &cache->slots[i];

		if (s->valid && s->text_len == text_len && s->meta_tag == meta &&
		    s->hash_lo == h_lo && s->hash_hi == h_hi) {
			if (out_toks && max_toks < s->n_toks) {
				cache->misses++;
				return false;
			}
			cache->clock++;
			s->last_used = cache->clock;
			cache->hits++;
			if (out_toks && s->n_toks > 0U) {
				memcpy(out_toks, s->toks, s->n_toks * sizeof(uint32_t));
			}
			if (n_toks_out) {
				*n_toks_out = s->n_toks;
			}
			return true;
		}
	}
	cache->misses++;
	return false;
}

int zllm_pretok_cache_insert(struct zllm_pretok_cache *cache,
			     const uint8_t *text, uint32_t text_len,
			     enum zllm_chat_family fam,
			     enum zllm_effort_level effort,
			     enum zllm_pretok_mode mode,
			     const uint32_t *toks, uint32_t n_toks)
{
	if (!cache || (!text && text_len > 0U) || (!toks && n_toks > 0U)) {
		return -EINVAL;
	}
	if (n_toks > ZLLM_PRETOK_CACHE_MAX_TOKS) {
		return -ENOSPC;
	}

	uint32_t meta = pack_cache_meta(fam, effort, mode);
	uint64_t h_lo = fnv1a_64(text, text_len);
	uint64_t h_hi = mix_hash_64(text, text_len, meta);

	/* Update in-place if key already exists, otherwise select empty or LRU slot. */
	uint32_t victim = 0U;
	bool found_empty = false;
	uint64_t oldest_ts = UINT64_MAX;

	for (uint32_t i = 0U; i < ZLLM_PRETOK_CACHE_SLOTS; ++i) {
		struct zllm_pretok_cache_slot *s = &cache->slots[i];

		if (s->valid && s->text_len == text_len && s->meta_tag == meta &&
		    s->hash_lo == h_lo && s->hash_hi == h_hi) {
			victim = i;
			found_empty = true;
			break;
		}
		if (!s->valid && !found_empty) {
			victim = i;
			found_empty = true;
		} else if (!found_empty && s->last_used < oldest_ts) {
			oldest_ts = s->last_used;
			victim = i;
		}
	}

	struct zllm_pretok_cache_slot *dst = &cache->slots[victim];

	if (!found_empty && dst->valid) {
		cache->evictions++;
	}
	cache->clock++;
	dst->hash_lo = h_lo;
	dst->hash_hi = h_hi;
	dst->last_used = cache->clock;
	dst->text_len = text_len;
	dst->meta_tag = meta;
	dst->n_toks = n_toks;
	dst->valid = true;
	if (n_toks > 0U) {
		memcpy(dst->toks, toks, n_toks * sizeof(uint32_t));
	}
	return 0;
}

/* ============================================================================
 * 5. Self-Test
 * ============================================================================ */

static struct zllm_pretok_cache g_st_pretok_cache;

static uint32_t st_byte_encode(const uint8_t *text, uint32_t len,
			       uint32_t *out_ids, uint32_t max_ids, void *user)
{
	(void)user;
	uint32_t n = (len < max_ids) ? len : max_ids;

	for (uint32_t i = 0U; i < n; ++i) {
		out_ids[i] = 1000U + (uint32_t)text[i];
	}
	return n;
}

int zllm_chat_selftest(void)
{
	char buf[256];
	uint32_t ids[64];

	/* 1. Verify detection and formatting across all 8 structured chat families + RAW. */
	if (zllm_chat_family_detect("qwen3", "Qwen3-0.6B") != ZLLM_CHAT_CHATML_QWEN3 ||
	    zllm_chat_family_detect("qwen35", "Qwen3.5-2B") != ZLLM_CHAT_QWEN35_THINK ||
	    zllm_chat_family_detect("qwen4exp", "Qwen4-35B") != ZLLM_CHAT_QWEN4_EFFORT ||
	    zllm_chat_family_detect("llama", "Llama-3.2-1B") != ZLLM_CHAT_LLAMA3 ||
	    zllm_chat_family_detect("gemma3", "Gemma-3-1B") != ZLLM_CHAT_GEMMA ||
	    zllm_chat_family_detect("minicpm", "MiniCPM5-2B") != ZLLM_CHAT_MINICPM ||
	    zllm_chat_family_detect("phi3", "Phi-3.5-mini") != ZLLM_CHAT_PHI3 ||
	    zllm_chat_family_detect("mistral", "Mistral-7B") != ZLLM_CHAT_MISTRAL ||
	    zllm_chat_family_detect("raw", "raw") != ZLLM_CHAT_RAW) {
		return -1;
	}

	static const char *const k_expected_user[ZLLM_CHAT_FAMILY_COUNT] = {
		[ZLLM_CHAT_CHATML_QWEN3] = "<|im_start|>user\nhi<|im_end|>\n",
		[ZLLM_CHAT_QWEN35_THINK] = "<|im_start|>user\nhi<|im_end|>\n",
		[ZLLM_CHAT_QWEN4_EFFORT] = "<|im_start|>user\nhi<|im_end|>\n",
		[ZLLM_CHAT_LLAMA3]       = "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>",
		[ZLLM_CHAT_GEMMA]        = "<start_of_turn>user\nhi<end_of_turn>\n",
		[ZLLM_CHAT_MINICPM]      = "<|im_start|>user\nhi<|im_end|>\n",
		[ZLLM_CHAT_PHI3]         = "<|user|>\nhi<|end|>\n",
		[ZLLM_CHAT_MISTRAL]      = "[INST] hi [/INST]",
		[ZLLM_CHAT_RAW]          = "hi",
	};

	for (uint32_t f = 0U; f < (uint32_t)ZLLM_CHAT_FAMILY_COUNT; ++f) {
		int rc = zllm_chat_format_turn((enum zllm_chat_family)f, ZLLM_ROLE_USER,
					       "hi", 2U, buf, sizeof(buf));
		if (rc < 0 || strcmp(buf, k_expected_user[f]) != 0) {
			return -2;
		}
	}

	/* Verify Qwen4 vs Qwen3.5 tool-response framing difference. */
	if (zllm_chat_format_tool_resp(ZLLM_CHAT_QWEN4_EFFORT, ZLLM_EFFORT_OFF,
				       "{\"ok\":true}", 11U, buf, sizeof(buf)) < 0 ||
	    strcmp(buf, "<|im_end|>\n<|im_start|>tool\n{\"ok\":true}\n<|im_end|>\n"
			"<|im_start|>assistant\n<think></think>") != 0) {
		return -3;
	}
	if (zllm_chat_format_tool_resp(ZLLM_CHAT_QWEN35_THINK, ZLLM_EFFORT_OFF,
				       "{\"ok\":true}", 11U, buf, sizeof(buf)) < 0 ||
	    strcmp(buf, "<|im_end|>\n<|im_start|>user\n<tool_response>\n{\"ok\":true}"
			"\n</tool_response><|im_end|>\n"
			"<|im_start|>assistant\n<think>\n\n</think>\n\n") != 0) {
		return -4;
	}

	/* Verify token-ID encoder path with special token IDs. */
	struct zllm_chat_special_toks sp = {
		.im_start = 151644U,
		.im_end = 151645U,
		.think_start = 151667U,
		.think_end = 151668U,
	};
	uint32_t n_ids = zllm_chat_encode_asst_open(ZLLM_CHAT_QWEN4_EFFORT, &sp,
						    ZLLM_EFFORT_OFF, st_byte_encode,
						    NULL, ids, 64U);
	if (n_ids < 3U || ids[0] != 151644U || ids[n_ids - 2U] != 151667U ||
	    ids[n_ids - 1U] != 151668U) {
		return -5;
	}

	/* 2. Verify /effort transitions without wiping KV cache + budget force-close. */
	struct zllm_effort_ctrl ec;
	enum zllm_effort_level parsed = ZLLM_EFFORT_OFF;

	zllm_effort_init(&ec, ZLLM_CHAT_QWEN35_THINK, ZLLM_EFFORT_OFF);
	ec.kv_pos_snapshot = 777U;
	uint32_t saved_epoch = ec.kv_epoch;

	if (zllm_effort_parse("/effort low", &parsed) != 0 || parsed != ZLLM_EFFORT_LOW) {
		return -6;
	}
	zllm_effort_set(&ec, parsed);
	if (ec.kv_epoch != saved_epoch || ec.kv_pos_snapshot != 777U ||
	    ec.think_budget != 128U || ec.skip_think) {
		return -7;
	}
	if (zllm_effort_parse("high", &parsed) != 0 || parsed != ZLLM_EFFORT_HIGH) {
		return -8;
	}
	zllm_effort_set(&ec, parsed);
	if (zllm_effort_parse("XHIGH", &parsed) != 0 || parsed != ZLLM_EFFORT_XHIGH) {
		return -9;
	}
	zllm_effort_set(&ec, parsed);
	if (ec.kv_epoch != saved_epoch || ec.kv_pos_snapshot != 777U ||
	    ec.think_budget != 2048U || ec.transitions != 3U) {
		return -10;
	}

	/* Verify assistant prefix changes cleanly with effort level. */
	if (zllm_chat_format_asst_open(ZLLM_CHAT_CHATML_QWEN3, ZLLM_EFFORT_OFF,
				       buf, sizeof(buf)) < 0 ||
	    strcmp(buf, "<|im_start|>assistant\n<think>\n\n</think>\n\n") != 0) {
		return -11;
	}
	if (zllm_chat_format_asst_open(ZLLM_CHAT_CHATML_QWEN3, ZLLM_EFFORT_HIGH,
				       buf, sizeof(buf)) < 0 ||
	    strcmp(buf, "<|im_start|>assistant\n<think>\n") != 0) {
		return -12;
	}

	/* Verify thinking token cap triggers force-close cleanly. */
	zllm_effort_set_custom_budget(&ec, 3U);
	zllm_effort_begin_turn(&ec);
	if (zllm_effort_on_token(&ec, 10U, 151668U) ||
	    zllm_effort_on_token(&ec, 11U, 151668U) ||
	    !zllm_effort_on_token(&ec, 12U, 151668U) ||
	    !ec.force_close_sent || ec.in_think) {
		return -13;
	}

	/* 3. Verify pretok regex-class Unicode splitting (Qwen vs Llama-3). */
	struct zllm_pretok_span spans[32];
	const char *s1 = "don't 2026  foo\n\n";
	size_t n_qwen = zllm_pretok_split((const uint8_t *)s1, strlen(s1),
					  ZLLM_PRETOK_QWEN, spans, 32U);
	/* Expected Qwen pieces: "don", "'t", " ", "2", "0", "2", "6", " ", " foo", "\n\n" -> 10 */
	if (n_qwen != 10U || spans[0].len != 3U || spans[1].len != 2U ||
	    spans[3].len != 1U || spans[4].len != 1U || spans[8].len != 4U ||
	    spans[9].len != 2U) {
		return -14;
	}

	size_t n_llama = zllm_pretok_split((const uint8_t *)s1, strlen(s1),
					   ZLLM_PRETOK_LLAMA3, spans, 32U);
	/* Expected Llama3 digits: "202" (3) + "6" (1) -> 8 total pieces. */
	if (n_llama != 8U || spans[3].len != 3U || spans[4].len != 1U) {
		return -15;
	}

	/* UTF-8 CJK + accented Latin + invalid UTF-8 byte tiling invariant. */
	static const uint8_t s_utf8[] = {
		0xE4U, 0xBDU, 0xA0U,           /* U+4F60 */
		0xE5U, 0xA5U, 0xBDU,           /* U+597D */
		' ', 'c', 'a', 'f', 0xC3U, 0xA9U, /* " cafe" with acute accent */
		0xFFU, '!', '!'
	};
	size_t n_u = zllm_pretok_split(s_utf8, sizeof(s_utf8), ZLLM_PRETOK_QWEN, spans, 32U);
	size_t total_cov = 0U;

	for (size_t i = 0U; i < n_u; ++i) {
		total_cov += spans[i].len;
	}
	/* CJK 2-char (6B) + accented " cafe" (6B) + 0xFF "!!" (3B) -> 3 pieces covering exact length. */
	if (total_cov != sizeof(s_utf8) || n_u != 3U || spans[0].len != 6U || spans[1].len != 6U) {
		return -16;
	}

	/* 4. Verify 8-slot LRU pre-tokenized prompt cache. */
	zllm_pretok_cache_init(&g_st_pretok_cache);
	for (uint32_t i = 0U; i < ZLLM_PRETOK_CACHE_SLOTS; ++i) {
		uint8_t key[4] = { 'k', 'e', 'y', (uint8_t)('0' + i) };
		uint32_t tok_val[2] = { 100U + i, 200U + i };

		if (zllm_pretok_cache_insert(&g_st_pretok_cache, key, 4U,
					     ZLLM_CHAT_CHATML_QWEN3, ZLLM_EFFORT_OFF,
					     ZLLM_PRETOK_QWEN, tok_val, 2U) != 0) {
			return -17;
		}
	}
	/* Touch key0 so key1 becomes the least recently used slot. */
	uint8_t k0[4] = { 'k', 'e', 'y', '0' };
	uint8_t k1[4] = { 'k', 'e', 'y', '1' };
	uint8_t k8[4] = { 'k', 'e', 'y', '8' };
	uint32_t out_t[4];
	uint32_t out_n = 0U;

	if (!zllm_pretok_cache_lookup(&g_st_pretok_cache, k0, 4U, ZLLM_CHAT_CHATML_QWEN3,
				      ZLLM_EFFORT_OFF, ZLLM_PRETOK_QWEN, out_t, 4U, &out_n) ||
	    out_n != 2U || out_t[0] != 100U || out_t[1] != 200U) {
		return -18;
	}

	/* Insert 9th entry -> must evict key1, keeping key0 alive. */
	uint32_t tok8[2] = { 108U, 208U };

	if (zllm_pretok_cache_insert(&g_st_pretok_cache, k8, 4U, ZLLM_CHAT_CHATML_QWEN3,
				     ZLLM_EFFORT_OFF, ZLLM_PRETOK_QWEN, tok8, 2U) != 0 ||
	    g_st_pretok_cache.evictions != 1U) {
		return -19;
	}
	if (zllm_pretok_cache_lookup(&g_st_pretok_cache, k1, 4U, ZLLM_CHAT_CHATML_QWEN3,
				     ZLLM_EFFORT_OFF, ZLLM_PRETOK_QWEN, out_t, 4U, &out_n)) {
		return -20;
	}
	if (!zllm_pretok_cache_lookup(&g_st_pretok_cache, k0, 4U, ZLLM_CHAT_CHATML_QWEN3,
				      ZLLM_EFFORT_OFF, ZLLM_PRETOK_QWEN, out_t, 4U, &out_n)) {
		return -21;
	}

	return 0;
}
