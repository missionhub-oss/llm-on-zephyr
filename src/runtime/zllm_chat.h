/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_CHAT_H
#define ZLLM_CHAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Chat family flags. */
#define ZLLM_CF_FLAG_IM_TOKS    (1U << 0) /* Uses special start/end turn tokens */
#define ZLLM_CF_FLAG_THINK      (1U << 1) /* Supports <think>...</think> framing */
#define ZLLM_CF_FLAG_QWEN4      (1U << 2) /* Qwen4 empty <think></think> & tool\n turn */
#define ZLLM_CF_FLAG_SYS_IN_USR (1U << 3) /* System message folded into user turn */

/* Pre-tokenized prompt cache sizing (8-slot LRU, zero heap). */
#define ZLLM_PRETOK_CACHE_SLOTS    8U
#define ZLLM_PRETOK_CACHE_MAX_TOKS 512U

enum zllm_chat_family {
	ZLLM_CHAT_CHATML_QWEN3 = 0,
	ZLLM_CHAT_QWEN35_THINK = 1,
	ZLLM_CHAT_QWEN4_EFFORT = 2,
	ZLLM_CHAT_LLAMA3       = 3,
	ZLLM_CHAT_GEMMA        = 4,
	ZLLM_CHAT_MINICPM      = 5,
	ZLLM_CHAT_PHI3         = 6,
	ZLLM_CHAT_MISTRAL      = 7,
	ZLLM_CHAT_RAW          = 8,
	ZLLM_CHAT_FAMILY_COUNT = 9,
};

enum zllm_chat_role {
	ZLLM_ROLE_SYSTEM    = 0,
	ZLLM_ROLE_USER      = 1,
	ZLLM_ROLE_ASSISTANT = 2,
	ZLLM_ROLE_TOOL      = 3,
};

enum zllm_effort_level {
	ZLLM_EFFORT_OFF   = 0, /* budget = 0, emits empty think skip prefix */
	ZLLM_EFFORT_LOW   = 1, /* budget = 128 thinking tokens */
	ZLLM_EFFORT_HIGH  = 2, /* budget = 512 thinking tokens */
	ZLLM_EFFORT_XHIGH = 3, /* budget = 2048 thinking tokens */
};

enum zllm_pretok_mode {
	ZLLM_PRETOK_QWEN   = 0, /* Single digit \p{N} per piece (Qwen2/3/3.5/4) */
	ZLLM_PRETOK_LLAMA3 = 1, /* Up to 3 digits \p{N}{1,3} per piece (Llama-3) */
	ZLLM_PRETOK_GPT4O  = 2, /* GPT-4/cl100k/o200k-style 1..3 digits & contractions */
};

/* Table-driven family descriptor. */
struct zllm_chat_family_desc {
	enum zllm_chat_family id;
	uint32_t              flags;
	const char           *name;
	const char           *turn_open_text;  /* Literal prefix when special token is absent */
	const char           *sys_prefix;
	const char           *usr_prefix;
	const char           *ast_prefix;
	const char           *tool_prefix;
	const char           *turn_close_text; /* Literal close token when special token is absent */
	const char           *turn_sep;        /* Trailing separator after turn close */
	const char           *tc_open;
	const char           *tc_close;
	const char           *tr_open;
	const char           *tr_close;
	const char           *think_open_text;
	const char           *think_close_text;
	const char           *think_skip_sep;  /* "\n\n" on Qwen3/3.5, "" on Qwen4 */
	const char           *think_enter_sep; /* "\n" on Qwen3/3.5, "" on Qwen4 */
};

/* Model-specific special token IDs (0 = emit literal text instead). */
struct zllm_chat_special_toks {
	uint32_t bos;
	uint32_t eos;
	uint32_t im_start;
	uint32_t im_end;
	uint32_t think_start;
	uint32_t think_end;
	uint32_t tool_resp_open;
	uint32_t tool_resp_close;
};

/* Tokenizer callback decouples chat framing from engine internals. */
typedef uint32_t (*zllm_chat_encode_fn)(const uint8_t *text, uint32_t len,
					uint32_t *out_ids, uint32_t max_ids,
					void *user);

/* Live /effort thinking budget controller (preserves active KV cache). */
struct zllm_effort_ctrl {
	enum zllm_chat_family  family;
	enum zllm_effort_level level;
	uint32_t               think_budget;
	uint32_t               think_tokens_used;
	uint32_t               kv_epoch;          /* Unchanged across /effort transitions */
	uint32_t               kv_pos_snapshot;   /* Caller-tracked KV pos; untouched by set */
	uint32_t               transitions;       /* Count of live /effort updates */
	bool                   skip_think;
	bool                   in_think;
	bool                   force_close_sent;
};

/* Byte span emitted by zllm_pretok_split(). */
struct zllm_pretok_span {
	uint32_t offset;
	uint32_t len;
};

/* Single slot inside the 8-slot LRU pre-tokenized prompt cache. */
struct zllm_pretok_cache_slot {
	uint64_t hash_lo;
	uint64_t hash_hi;
	uint64_t last_used;
	uint32_t text_len;
	uint32_t meta_tag; /* Packs family, effort, pretok mode */
	uint32_t n_toks;
	bool     valid;
	uint32_t toks[ZLLM_PRETOK_CACHE_MAX_TOKS];
};

struct zllm_pretok_cache {
	uint64_t                      clock;
	uint32_t                      hits;
	uint32_t                      misses;
	uint32_t                      evictions;
	struct zllm_pretok_cache_slot slots[ZLLM_PRETOK_CACHE_SLOTS];
};

/* Chat family lookup and auto-detection. */
const struct zllm_chat_family_desc *zllm_chat_family_get(enum zllm_chat_family fam);
enum zllm_chat_family zllm_chat_family_detect(const char *arch, const char *model_name);
const char *zllm_chat_family_name(enum zllm_chat_family fam);

/* Text-level framing (returns bytes written excluding NUL, or negative errno). */
int zllm_chat_format_turn(enum zllm_chat_family fam, enum zllm_chat_role role,
			  const char *text, size_t text_len,
			  char *out, size_t out_cap);
int zllm_chat_format_asst_open(enum zllm_chat_family fam, enum zllm_effort_level effort,
			       char *out, size_t out_cap);
int zllm_chat_format_turn_close(enum zllm_chat_family fam, char *out, size_t out_cap);
int zllm_chat_format_tool_resp(enum zllm_chat_family fam, enum zllm_effort_level effort,
			       const char *resp, size_t resp_len,
			       char *out, size_t out_cap);

/* Token-ID framing using caller-supplied special token IDs and encode callback. */
uint32_t zllm_chat_encode_turn(enum zllm_chat_family fam,
			       const struct zllm_chat_special_toks *sp,
			       enum zllm_chat_role role,
			       const uint8_t *text, uint32_t text_len,
			       zllm_chat_encode_fn encode_fn, void *user,
			       uint32_t *out_ids, uint32_t max_ids);
uint32_t zllm_chat_encode_asst_open(enum zllm_chat_family fam,
				    const struct zllm_chat_special_toks *sp,
				    enum zllm_effort_level effort,
				    zllm_chat_encode_fn encode_fn, void *user,
				    uint32_t *out_ids, uint32_t max_ids);
uint32_t zllm_chat_encode_turn_close(enum zllm_chat_family fam,
				     const struct zllm_chat_special_toks *sp,
				     zllm_chat_encode_fn encode_fn, void *user,
				     uint32_t *out_ids, uint32_t max_ids);
uint32_t zllm_chat_encode_tool_resp(enum zllm_chat_family fam,
				    const struct zllm_chat_special_toks *sp,
				    enum zllm_effort_level effort,
				    const uint8_t *resp, uint32_t resp_len,
				    zllm_chat_encode_fn encode_fn, void *user,
				    uint32_t *out_ids, uint32_t max_ids);

/* /effort thinking budget controller (never wipes live KV cache). */
void zllm_effort_init(struct zllm_effort_ctrl *ctrl, enum zllm_chat_family family,
		      enum zllm_effort_level level);
int  zllm_effort_parse(const char *arg, enum zllm_effort_level *level_out);
const char *zllm_effort_name(enum zllm_effort_level level);
uint32_t zllm_effort_default_budget(enum zllm_effort_level level);
void zllm_effort_set(struct zllm_effort_ctrl *ctrl, enum zllm_effort_level level);
void zllm_effort_set_custom_budget(struct zllm_effort_ctrl *ctrl, uint32_t budget);
void zllm_effort_begin_turn(struct zllm_effort_ctrl *ctrl);
bool zllm_effort_on_token(struct zllm_effort_ctrl *ctrl, uint32_t tok_id,
			  uint32_t tok_think_end);
const char *zllm_effort_close_suffix(enum zllm_chat_family family);

/* Regex-class Unicode pre-tokenizer. */
size_t zllm_pretok_next(const uint8_t *text, size_t len, enum zllm_pretok_mode mode);
size_t zllm_pretok_split(const uint8_t *text, size_t len, enum zllm_pretok_mode mode,
			 struct zllm_pretok_span *spans, size_t max_spans);

/* 8-slot LRU pre-tokenized prompt cache. */
void zllm_pretok_cache_init(struct zllm_pretok_cache *cache);
void zllm_pretok_cache_invalidate(struct zllm_pretok_cache *cache);
bool zllm_pretok_cache_lookup(struct zllm_pretok_cache *cache,
			      const uint8_t *text, uint32_t text_len,
			      enum zllm_chat_family fam,
			      enum zllm_effort_level effort,
			      enum zllm_pretok_mode mode,
			      uint32_t *out_toks, uint32_t max_toks,
			      uint32_t *n_toks_out);
int zllm_pretok_cache_insert(struct zllm_pretok_cache *cache,
			     const uint8_t *text, uint32_t text_len,
			     enum zllm_chat_family fam,
			     enum zllm_effort_level effort,
			     enum zllm_pretok_mode mode,
			     const uint32_t *toks, uint32_t n_toks);

/* Built-in self-test verifying all chat families, /effort, pretok, and LRU cache. */
int zllm_chat_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_CHAT_H */
