/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_engine.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#include "cpu_ops.h"
#include "llm_engine.h"
#include "llm_sessions.h"
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
#include "exact_head.h"
#include "spec.h"
#endif
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_device.h"
#include "rknpu_runtime.h"
#endif
#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_arena.h"
#include "zllm_gguf.h"
#endif
#ifdef CONFIG_ZLLM_RUNTIME
#include "zllm_tlog.h"
#endif

float g_zllm_temp = 0.0f;

struct zllm_engine_state {
	enum zllm_engine_path  path;
	enum zllm_backend      backend;
	enum zllm_effort_level effort;
	uint32_t               max_gen;
	uint64_t               rng;
	bool                   tp_started;
	struct zllm_turn_stats last_stats;
#ifdef CONFIG_ZLLM_RUNTIME
	struct zllm_effort_ctrl effort_ctrl;
	bool                    effort_inited;
	enum zllm_chat_family   chat_family;
#endif
#ifdef CONFIG_ZLLM_MULTI_MODEL
	struct zllm_model      mm_model;
	struct zllm_graph      mm_graph;
	float                 *mm_logits;
	uint32_t               mm_prompt_buf[MAX_PROMPT_TOKENS];
	uint32_t               mm_gen_buf[MAX_GEN_TOKENS];
#endif
};

static struct zllm_engine_state g_eng = {
	.path = ZLLM_ENGINE_NONE,
	.backend = ZLLM_BACKEND_AUTO,
	.effort = ZLLM_EFFORT_OFF,
	.max_gen = 0U,
	.rng = 42ULL,
};

double zllm_cycles_to_ms(uint64_t cyc)
{
	uint64_t freq = sys_clock_hw_cycles_per_sec();

	return freq ? ((double)cyc * 1000.0 / (double)freq) : 0.0;
}

int zllm_dense_error(void)
{
#ifdef CONFIG_LLM_RKNPU
	return rknpu_runtime_dense_error();
#else
	return 0;
#endif
}

int zllm_disable_npu_offload(void)
{
#ifdef CONFIG_LLM_RKNPU
	rknpu_runtime_enable(false);
	if (rknpu_runtime_dense() || zllm_dense_error()) {
		llm_reset_kv();
		return rknpu_runtime_dense_enable(false);
	}
#endif
	return 0;
}

int zllm_abort_inference(int err)
{
	g_prof.enabled = false;
	g_pprof.enabled = false;
	g_llm.need_logits = false;
	tp_leave_active();
	llm_sessions_leave_full_ctx();
	printf("[rknpu] dense inference failed (%d), discarded output and cleared KV\n", err);
	return err;
}

static void ensure_effort_inited(void)
{
#ifdef CONFIG_ZLLM_RUNTIME
	if (!g_eng.effort_inited) {
		zllm_effort_init(&g_eng.effort_ctrl, ZLLM_CHAT_CHATML_QWEN3, g_eng.effort);
		g_eng.chat_family = ZLLM_CHAT_CHATML_QWEN3;
		g_eng.effort_inited = true;
	}
#endif
}

const char *zllm_engine_effort_name(enum zllm_effort_level level)
{
#ifdef CONFIG_ZLLM_RUNTIME
	return zllm_effort_name(level);
#else
	switch (level) {
	case ZLLM_EFFORT_OFF:   return "off";
	case ZLLM_EFFORT_LOW:   return "low";
	case ZLLM_EFFORT_HIGH:  return "high";
	case ZLLM_EFFORT_XHIGH: return "xhigh";
	default:                return "off";
	}
#endif
}

int zllm_engine_parse_effort(const char *arg, enum zllm_effort_level *out)
{
	if (!arg || !out) {
		return -EINVAL;
	}
	if (!strcmp(arg, "0")) {
		*out = ZLLM_EFFORT_OFF;
		return 0;
	}
	if (!strcmp(arg, "1")) {
		*out = ZLLM_EFFORT_LOW;
		return 0;
	}
#ifdef CONFIG_ZLLM_RUNTIME
	return zllm_effort_parse(arg, out);
#else
	if (!strcmp(arg, "off")) {
		*out = ZLLM_EFFORT_OFF;
		return 0;
	}
	if (!strcmp(arg, "low")) {
		*out = ZLLM_EFFORT_LOW;
		return 0;
	}
	if (!strcmp(arg, "high")) {
		*out = ZLLM_EFFORT_HIGH;
		return 0;
	}
	if (!strcmp(arg, "xhigh")) {
		*out = ZLLM_EFFORT_XHIGH;
		return 0;
	}
	return -EINVAL;
#endif
}

int zllm_engine_set_effort(enum zllm_effort_level level)
{
	ensure_effort_inited();
	g_eng.effort = level;
#ifdef CONFIG_ZLLM_RUNTIME
	zllm_effort_set(&g_eng.effort_ctrl, level);
#endif
	return 0;
}

enum zllm_effort_level zllm_engine_get_effort(void)
{
	ensure_effort_inited();
	return g_eng.effort;
}

void zllm_engine_set_maxgen(uint32_t max_tokens)
{
	g_eng.max_gen = max_tokens;
}

uint32_t zllm_engine_get_maxgen(void)
{
	return g_eng.max_gen;
}

bool zllm_engine_ready(void)
{
	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST) {
		return g_llm.ready;
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		return g_eng.mm_graph.initialized;
	}
#endif
	return false;
}

enum zllm_engine_path zllm_engine_path(void)
{
	return g_eng.path;
}

void zllm_engine_get_last_stats(struct zllm_turn_stats *out)
{
	if (out) {
		*out = g_eng.last_stats;
	}
}

void zllm_engine_unload(void)
{
	(void)zllm_disable_npu_offload();
	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST) {
		if (g_llm.ready) {
			llm_reset_kv();
		}
		g_llm.ready = false;
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		zllm_graph_free(&g_eng.mm_graph);
		g_eng.mm_logits = NULL;
		zllm_arena_reset_model();
	}
#endif
	g_eng.path = ZLLM_ENGINE_NONE;
	memset(&g_eng.last_stats, 0, sizeof(g_eng.last_stats));
}

void zllm_engine_clear_kv(void)
{
	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST && g_llm.ready) {
		llm_sessions_reset_active();
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH && g_eng.mm_graph.initialized) {
		zllm_graph_reset(&g_eng.mm_graph);
	}
#endif
}

static int ensure_tp_started(uint32_t req_threads)
{
	if (!g_eng.tp_started) {
		int rc = tp_init(arch_num_cpus());

		if (rc != 0) {
			printf("[err] worker setup failed: %d\n", rc);
			return rc;
		}
		g_eng.tp_started = true;
	}
	if (req_threads > 0U && req_threads <= arch_num_cpus()) {
		tp_set_threads(req_threads);
	}
	return 0;
}

static bool is_legacy_qwen3_asmbin(const void *model_ptr, size_t max_bytes)
{
	if (!model_ptr || max_bytes < sizeof(asmbin_header_t)) {
		return false;
	}
	const asmbin_header_t *hdr = model_ptr;

	return hdr->magic == ASMBIN_MAGIC &&
	       (hdr->version == ASMBIN_VERSION_V1 || hdr->version == ASMBIN_VERSION_V2) &&
	       hdr->file_size >= sizeof(*hdr) &&
	       hdr->file_size <= max_bytes;
}

static int load_qwen3_fast_path(const void *model_ptr, enum zllm_backend backend,
				uint32_t req_threads, const char *size_hint)
{
	void *arena_ptr = (void *)(uintptr_t)CONFIG_LLM_ARENA_PHYS_ADDR;
	uint64_t t0 = k_cycle_get_64();

	if (IS_ENABLED(CONFIG_LLM_RK3588)) {
		const asmbin_header_t *hdr = model_ptr;
		int err = 0;
		uint64_t bytes = hdr->file_size;

		if (size_hint) {
			bytes = shell_strtoull(size_hint, 0, &err);
		}
		if (err || hdr->magic != ASMBIN_MAGIC || hdr->version != ASMBIN_VERSION_V2 ||
		    bytes != hdr->file_size || bytes < sizeof(*hdr) ||
		    bytes > CONFIG_LLM_MODEL_MAX_SIZE) {
			printf("[err] invalid .asmbin v2 header or loaded length\n");
			return -EINVAL;
		}
		printf("[model] address=%p format=asmbin-v%u length=%llu bytes\n",
		       model_ptr, hdr->version, (unsigned long long)bytes);
	}

	int rc = llm_model_init(model_ptr, CONFIG_LLM_MODEL_MAX_SIZE,
				arena_ptr, CONFIG_LLM_ARENA_MAX_SIZE,
				CONFIG_LLM_DEFAULT_CTX);
	if (rc != 0) {
		printf("[err] llm_model_init failed: rc=%d (model_ptr=%p)\n", rc, model_ptr);
		return rc;
	}
	llm_sessions_init();

	rc = ensure_tp_started(req_threads ? req_threads : arch_num_cpus());
	if (rc != 0) {
		g_llm.ready = false;
		return rc;
	}

	uint32_t saved_threads = tp_get_threads();

	tp_set_threads(arch_num_cpus());
	llm_prepare_weights(CONFIG_LLM_ARENA_MAX_SIZE);
	tp_set_threads(saved_threads);

	if (IS_ENABLED(CONFIG_LLM_HVF) && !g_llm.packed_weights) {
		const volatile uint8_t *mp = g_llm.model_base;

		for (uint64_t off = 0; off < g_llm.model_size; off += 4096ULL) {
			(void)mp[off];
		}
	}

	g_eng.path = ZLLM_ENGINE_QWEN3_FAST;
	g_eng.backend = backend;
	ensure_effort_inited();
#ifdef CONFIG_ZLLM_RUNTIME
	g_eng.chat_family = ZLLM_CHAT_CHATML_QWEN3;
	g_eng.effort_ctrl.family = ZLLM_CHAT_CHATML_QWEN3;
#endif

#ifdef CONFIG_LLM_RKNPU
	if (backend == ZLLM_BACKEND_RKNPU) {
		if (rknpu_device_init() == 0 &&
		    rknpu_runtime_dense_enable_mode(RKNPU_DENSE_W4A8_MIXED) == 0) {
			printf("[npu] 3-core RKNPU2 dense mode enabled\n");
		} else {
			printf("[npu] RKNPU2 unavailable, continuing on CPU\n");
		}
	}
#endif

	uint64_t t1 = k_cycle_get_64();

#ifdef CONFIG_ZLLM_RUNTIME
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_MODEL_LOAD, 0U, 0U,
			     g_llm.vocab_size, g_llm.n_layers, g_llm.max_seq,
			     (uint32_t)zllm_cycles_to_ms(t1 - t0));
#endif

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		printf("[model] Qwen3-0.6B v%u loaded in %.2f ms | "
		       "weights=%.2f MiB | arena=%.2f MiB (ctx=%u) | threads=%u\n",
		       g_llm.fp16_scales ? 2U : 1U,
		       zllm_cycles_to_ms(t1 - t0),
		       (double)g_llm.model_size / (1024.0 * 1024.0),
		       (double)g_llm.arena_size / (1024.0 * 1024.0),
		       g_llm.max_seq, tp_get_threads());
	} else {
		printf("model   : Qwen3-0.6B (.asmbin v%u, %.1f ms, packing=%s, %u threads)\n",
		       g_llm.fp16_scales ? 2U : 1U,
		       zllm_cycles_to_ms(t1 - t0),
		       g_llm.packed_weights ? "on" : "off",
		       tp_get_threads());
	}
	return 0;
}

#ifdef CONFIG_ZLLM_MULTI_MODEL
static int load_graph_path(const void *model_ptr, enum zllm_backend backend, uint32_t req_threads)
{
	uint64_t t0 = k_cycle_get_64();

	if (!zllm_arena_zone_base(ZLLM_ARENA_MODEL)) {
		zllm_arena_init_default();
	}
	zllm_arena_reset_model();

	int rc = zllm_model_load(model_ptr, CONFIG_LLM_MODEL_MAX_SIZE, &g_eng.mm_model);

	if (rc != 0) {
		printf("[err] zllm_model_load failed (%d)\n", rc);
		return rc;
	}

	uint32_t max_seq = g_eng.mm_model.cfg.max_seq;

	if (max_seq == 0U || max_seq > (uint32_t)CONFIG_LLM_DEFAULT_CTX) {
		max_seq = (uint32_t)CONFIG_LLM_DEFAULT_CTX;
	}
	if (max_seq > 512U && g_eng.mm_model.cfg.n_layers > 0U) {
		/* Fit comfortably within arena for large multi-model configs. */
		size_t avail = zllm_arena_zone_remaining(ZLLM_ARENA_MODEL);
		size_t per_tok = (size_t)g_eng.mm_model.cfg.n_layers *
				 (size_t)g_eng.mm_model.cfg.n_kv_heads *
				 (size_t)g_eng.mm_model.cfg.head_dim * 8U;

		if (per_tok > 0U && avail > (64UL * 1024UL * 1024UL)) {
			size_t fit = (avail - (64UL * 1024UL * 1024UL)) / per_tok;

			if (fit >= 64U && fit < max_seq) {
				max_seq = (uint32_t)fit;
			}
		}
	}

	rc = zllm_graph_init(&g_eng.mm_graph, &g_eng.mm_model, backend, max_seq);
	if (rc != 0) {
		printf("[err] zllm_graph_init failed (%d)\n", rc);
		zllm_arena_reset_model();
		return rc;
	}

	g_eng.mm_logits = zllm_arena_alloc(ZLLM_ARENA_MODEL,
					   (size_t)g_eng.mm_model.cfg.vocab_size * sizeof(float),
					   64U);
	if (!g_eng.mm_logits) {
		printf("[err] out of arena for logits (%u vocab)\n",
		       g_eng.mm_model.cfg.vocab_size);
		zllm_graph_free(&g_eng.mm_graph);
		zllm_arena_reset_model();
		return -ENOMEM;
	}

	rc = ensure_tp_started(req_threads ? req_threads : arch_num_cpus());
	if (rc != 0) {
		zllm_graph_free(&g_eng.mm_graph);
		g_eng.mm_logits = NULL;
		zllm_arena_reset_model();
		return rc;
	}

	g_eng.path = ZLLM_ENGINE_GRAPH;
	g_eng.backend = backend;
	ensure_effort_inited();
#ifdef CONFIG_ZLLM_RUNTIME
	g_eng.chat_family = zllm_chat_family_detect(zllm_arch_name(g_eng.mm_model.cfg.arch), "");
	g_eng.effort_ctrl.family = g_eng.chat_family;
#endif

	uint64_t t1 = k_cycle_get_64();

#ifdef CONFIG_ZLLM_RUNTIME
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_MODEL_LOAD, 0U, 1U,
			       g_eng.mm_model.cfg.vocab_size, g_eng.mm_model.cfg.n_layers,
			       g_eng.mm_graph.max_seq, (uint32_t)zllm_cycles_to_ms(t1 - t0));
#endif
	printf("model   : %s (%s, %.1f ms, ctx=%u, %u threads)\n",
	       zllm_arch_name(g_eng.mm_model.cfg.arch),
	       zllm_model_format_name(g_eng.mm_model.cfg.fmt),
	       zllm_cycles_to_ms(t1 - t0),
	       g_eng.mm_graph.max_seq, tp_get_threads());
	return 0;
}
#endif

int zllm_engine_load(enum zllm_backend backend, uint32_t req_threads, const char *size_hint)
{
	if (CONFIG_LLM_MODEL_PHYS_ADDR == 0UL || CONFIG_LLM_MODEL_MAX_SIZE == 0UL) {
		printf("[model] no preloaded model memory region configured on this target\n");
		return -ENOTSUP;
	}
	const void *model_ptr = (const void *)(uintptr_t)CONFIG_LLM_MODEL_PHYS_ADDR;

	zllm_engine_unload();

	if (is_legacy_qwen3_asmbin(model_ptr, CONFIG_LLM_MODEL_MAX_SIZE)) {
		return load_qwen3_fast_path(model_ptr, backend, req_threads, size_hint);
	}

#ifdef CONFIG_ZLLM_MULTI_MODEL
	enum zllm_model_format fmt =
		zllm_model_detect_format(model_ptr, CONFIG_LLM_MODEL_MAX_SIZE);

	if (fmt != ZLLM_MODEL_FMT_UNKNOWN) {
		return load_graph_path(model_ptr, backend, req_threads);
	}
#endif

	printf("[model] no valid .asmbin or GGUF image found at 0x%lx\n",
	       (unsigned long)CONFIG_LLM_MODEL_PHYS_ADDR);
	return -ENOENT;
}

static void print_qwen3_token(uint32_t tok, bool flush)
{
	uint32_t len = 0;
	const uint8_t *bytes = tok_get_bytes(tok, &len);

	for (uint32_t i = 0; i < len; i++) {
		putchar((int)bytes[i]);
	}
	if (flush) {
		fflush(stdout);
	}
}

#ifdef CONFIG_ZLLM_MULTI_MODEL
static const char *graph_tok_piece(const struct zllm_model *m, uint32_t tok, uint32_t *out_len)
{
	if (!m || tok >= m->cfg.vocab_size) {
		*out_len = 0U;
		return NULL;
	}
	if (m->has_gguf && m->gguf.tok.tokens_kv) {
		const char *s = NULL;
		uint64_t slen = 0U;

		if (zllm_gguf_get_array_str(m->gguf.tok.tokens_kv, tok, &s, &slen) == 0) {
			*out_len = (uint32_t)slen;
			return s;
		}
	}
	*out_len = 0U;
	return NULL;
}

static void print_graph_token(const struct zllm_model *m, uint32_t tok, bool flush)
{
	uint32_t len = 0U;
	const char *s = graph_tok_piece(m, tok, &len);

	if (s && len > 0U) {
		/* Translate SentencePiece U+2581 (0xE2 0x96 0x81) to ASCII space. */
		for (uint32_t i = 0U; i < len; ) {
			if (i + 2U < len &&
			    (uint8_t)s[i] == 0xE2U &&
			    (uint8_t)s[i + 1U] == 0x96U &&
			    (uint8_t)s[i + 2U] == 0x81U) {
				putchar(' ');
				i += 3U;
			} else {
				putchar((unsigned char)s[i]);
				i++;
			}
		}
	} else {
		printf("[%u]", tok);
	}
	if (flush) {
		fflush(stdout);
	}
}

static uint32_t graph_encode_text(const uint8_t *text, uint32_t len,
				  uint32_t *out_ids, uint32_t max_ids, void *user)
{
	const struct zllm_model *m = (const struct zllm_model *)user;
	uint32_t n = 0U;

	if (!m || !text || !out_ids || max_ids == 0U) {
		return 0U;
	}
	/* Greedy longest-match against GGUF vocabulary with byte fallback. */
	if (m->has_gguf && m->gguf.tok.tokens_kv && m->cfg.vocab_size > 0U) {
		uint32_t pos = 0U;
		uint32_t scan_cap = m->cfg.vocab_size;

		if (scan_cap > 65536U) {
			scan_cap = 65536U;
		}
		while (pos < len && n < max_ids) {
			uint32_t best_len = 0U;
			uint32_t best_id = text[pos] % m->cfg.vocab_size;

			for (uint32_t id = 0U; id < scan_cap; ++id) {
				uint32_t plen = 0U;
				const char *p = graph_tok_piece(m, id, &plen);

				if (p && plen > best_len && pos + plen <= len &&
				    memcmp(p, text + pos, plen) == 0) {
					best_len = plen;
					best_id = id;
				}
			}
			out_ids[n++] = best_id;
			pos += (best_len > 0U) ? best_len : 1U;
		}
		return n;
	}
	for (uint32_t i = 0U; i < len && n < max_ids; ++i) {
		out_ids[n++] = (uint32_t)text[i] % (m->cfg.vocab_size ? m->cfg.vocab_size : 256U);
	}
	return n;
}

static int run_graph_generation(const char *prompt, uint32_t max_tokens, bool raw_mode,
				bool reset_kv, bool print_tokens, bool stream_output,
				bool stream_markers)
{
	struct zllm_graph *g = &g_eng.mm_graph;
	const struct zllm_model *m = &g_eng.mm_model;

	if (!g->initialized || !g_eng.mm_logits) {
		printf("[model] graph engine not initialized\n");
		return -ENODEV;
	}
	if (reset_kv) {
		zllm_graph_reset(g);
	}

	uint32_t n_prompt = 0U;

	if (raw_mode) {
		n_prompt = graph_encode_text((const uint8_t *)prompt, (uint32_t)strlen(prompt),
					     g_eng.mm_prompt_buf, MAX_PROMPT_TOKENS, (void *)m);
	} else {
#ifdef CONFIG_ZLLM_RUNTIME
		struct zllm_chat_special_toks sp = {
			.bos = m->cfg.bos_id,
			.eos = m->cfg.eos_1,
			.im_start = m->cfg.im_start_id,
			.im_end = m->cfg.im_end_id,
			.think_start = m->cfg.think_start_id,
			.think_end = m->cfg.think_end_id,
		};
		n_prompt = zllm_chat_encode_turn(g_eng.chat_family, &sp, ZLLM_ROLE_USER,
						 (const uint8_t *)prompt,
						 (uint32_t)strlen(prompt),
						 graph_encode_text, (void *)m,
						 g_eng.mm_prompt_buf, MAX_PROMPT_TOKENS - 32U);
		n_prompt += zllm_chat_encode_asst_open(g_eng.chat_family, &sp, g_eng.effort,
						       graph_encode_text, (void *)m,
						       g_eng.mm_prompt_buf + n_prompt,
						       MAX_PROMPT_TOKENS - n_prompt);
#else
		n_prompt = graph_encode_text((const uint8_t *)prompt, (uint32_t)strlen(prompt),
					     g_eng.mm_prompt_buf, MAX_PROMPT_TOKENS, (void *)m);
#endif
	}

	if (n_prompt == 0U || n_prompt + 2U >= g->max_seq) {
		printf("[model] prompt (%u tok) does not fit in context (%u)\n",
		       n_prompt, g->max_seq);
		return -EINVAL;
	}
	if (g->pos > 0U && g->pos + n_prompt + 16U > g->max_seq) {
		printf("[model] context full (%u/%u), clearing KV\n", g->pos, g->max_seq);
		zllm_graph_reset(g);
	}

	uint32_t avail = g->max_seq - g->pos - n_prompt - 1U;
	uint32_t eff_max = (max_tokens == 0U || max_tokens > avail) ? avail : max_tokens;

	if (eff_max > MAX_GEN_TOKENS) {
		eff_max = MAX_GEN_TOKENS;
	}
	if (print_tokens) {
		printf("PROMPT_TOKENS:");
		for (uint32_t i = 0U; i < n_prompt; ++i) {
			printf(" %u", g_eng.mm_prompt_buf[i]);
		}
		printf("\n");
	}

	uint64_t t_pre0 = k_cycle_get_64();

	for (uint32_t i = 0U; i < n_prompt; ++i) {
		int rc = zllm_graph_forward_token(g, g_eng.mm_prompt_buf[i], g->pos,
						  (i + 1U == n_prompt) ? g_eng.mm_logits : NULL);
		if (rc != 0) {
			return rc;
		}
		g->pos++;
	}
	uint64_t t_pre1 = k_cycle_get_64();

	if (stream_markers) {
		printf("[STREAM_START]\n");
		fflush(stdout);
	}

	uint32_t next_tok = llm_sample_greedy(g_eng.mm_logits, m->cfg.vocab_size);
	uint32_t n_gen = 0U;
	uint32_t dec_steps = 0U;
	const char *stop_reason = "max_tokens";
	uint64_t t_dec0 = k_cycle_get_64();

	while (n_gen < eff_max && g->pos + 1U < g->max_seq) {
		if (next_tok == m->cfg.eos_1 ||
		    (m->cfg.eos_2 != 0U && next_tok == m->cfg.eos_2)) {
			stop_reason = "eos";
			break;
		}
		g_eng.mm_gen_buf[n_gen++] = next_tok;
		if (stream_output) {
			print_graph_token(m, next_tok, true);
		}
		if (n_gen >= eff_max) {
			stop_reason = (max_tokens == 0U) ? "kv_limit" : "max_tokens";
			break;
		}
		int rc = zllm_graph_forward_token(g, next_tok, g->pos, g_eng.mm_logits);

		if (rc != 0) {
			return rc;
		}
		g->pos++;
		dec_steps++;
		next_tok = llm_sample_greedy(g_eng.mm_logits, m->cfg.vocab_size);
	}
	uint64_t t_dec1 = k_cycle_get_64();

	if (!stream_output) {
		for (uint32_t i = 0U; i < n_gen; ++i) {
			print_graph_token(m, g_eng.mm_gen_buf[i], false);
		}
	}
	if (stream_markers) {
		printf("\n[STREAM_END]\n");
		fflush(stdout);
	} else {
		printf("\n");
	}
	if (print_tokens) {
		printf("GEN_TOKENS:");
		for (uint32_t i = 0U; i < n_gen; ++i) {
			printf(" %u", g_eng.mm_gen_buf[i]);
		}
		printf("\n");
	}

	double pre_ms = zllm_cycles_to_ms(t_pre1 - t_pre0);
	double dec_ms = zllm_cycles_to_ms(t_dec1 - t_dec0);
	double pre_tps = pre_ms > 0.0 ? ((double)n_prompt * 1000.0 / pre_ms) : 0.0;
	double dec_tps = (dec_ms > 0.0 && dec_steps > 0U)
			 ? ((double)dec_steps * 1000.0 / dec_ms) : 0.0;

	g_eng.last_stats.prompt_toks = n_prompt;
	g_eng.last_stats.gen_toks = n_gen;
	g_eng.last_stats.decode_steps = dec_steps;
	g_eng.last_stats.prefill_ms = pre_ms;
	g_eng.last_stats.decode_ms = dec_ms;
	g_eng.last_stats.prefill_tps = pre_tps;
	g_eng.last_stats.decode_tps = dec_tps;
	strncpy(g_eng.last_stats.stop_reason, stop_reason, sizeof(g_eng.last_stats.stop_reason) - 1U);
	g_eng.last_stats.stop_reason[sizeof(g_eng.last_stats.stop_reason) - 1U] = '\0';

#ifdef CONFIG_ZLLM_RUNTIME
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_PREFILL, 0U, 1U, n_prompt, (uint32_t)(pre_tps * 10.0),
			       g->pos, g->max_seq);
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_DECODE, 0U, 1U, n_gen, (uint32_t)(dec_tps * 10.0),
			       g->pos, g->max_seq);
#endif
	printf("\n[ Prompt: %.1f t/s | Generation: %.1f t/s | %u tok, stop=%s ]\n",
	       pre_tps, dec_tps, n_gen, stop_reason);
	return 0;
}
#endif

static int run_qwen3_fast_generation(const char *prompt, uint32_t max_tokens, bool raw_mode,
				     bool reset_kv, bool print_tokens, bool stream_output,
				     bool stream_markers, bool full_ctx)
{
	if (!g_llm.ready) {
		printf("[model] model not loaded (run 'model load')\n");
		return -ENODEV;
	}
	ensure_effort_inited();
	bool think_mode = (g_eng.effort != ZLLM_EFFORT_OFF);

	if (full_ctx) {
		llm_sessions_enter_full_ctx();
	}
	uint32_t kv_cap = full_ctx ? g_llm.max_seq
				   : (g_llm.kv_cap ? g_llm.kv_cap : g_llm.max_seq);
	uint32_t n_prompt = tok_build_chat_prompt(prompt, g_llm.buf_prompt,
						  MAX_PROMPT_TOKENS, raw_mode, think_mode);

	if (!n_prompt || n_prompt + 2U >= kv_cap) {
		printf("[model] prompt (%u tok) does not fit in context (%u)\n", n_prompt, kv_cap);
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return -EINVAL;
	}
	if (reset_kv && !full_ctx) {
		llm_sessions_reset_active();
	}
	if (g_llm.kv_pos > 0U && g_llm.kv_pos + n_prompt + 16U > kv_cap) {
		printf("[model] context full (%u/%u), clearing active slot KV\n",
		       g_llm.kv_pos, kv_cap);
		llm_sessions_reset_active();
	}

	uint32_t avail = (kv_cap > g_llm.kv_pos + n_prompt + 1U)
			 ? (kv_cap - g_llm.kv_pos - n_prompt - 1U) : 0U;

	if (avail == 0U) {
		printf("[model] no KV space left (%u/%u)\n", g_llm.kv_pos + n_prompt, kv_cap);
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return -EINVAL;
	}

	uint32_t eff_max = (max_tokens == 0U || max_tokens > avail) ? avail : max_tokens;

	if (eff_max > MAX_GEN_TOKENS) {
		eff_max = MAX_GEN_TOKENS;
	}
	if (print_tokens) {
		printf("PROMPT_TOKENS:");
		for (uint32_t i = 0; i < n_prompt; i++) {
			printf(" %u", g_llm.buf_prompt[i]);
		}
		printf("\n");
	}

	tp_enter_active();
	g_llm.need_logits = (g_zllm_temp > 1e-6f);
#ifdef CONFIG_ZLLM_RUNTIME
	zllm_effort_begin_turn(&g_eng.effort_ctrl);
#endif

	uint64_t t_pre0 = k_cycle_get_64();

	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();
	int err = zllm_dense_error();

	if (err) {
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return zllm_abort_inference(err);
	}

	if (stream_markers) {
		printf("[STREAM_START]\n");
		fflush(stdout);
	}

	uint32_t n_gen = 0;
	uint32_t dec_steps = 0;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	struct spec_stats stats = { 0 };
	bool verify = g_llm.spec_enabled && g_zllm_temp <= 1e-6f && full_ctx;
#endif
	bool last_unfed = false;
	const char *stop_reason = "max_tokens";
	uint32_t next_tok = (g_zllm_temp <= 1e-6f)
			    ? g_llm.greedy_token
			    : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
					      g_llm.vocab_size, g_zllm_temp, 0.95f, &g_eng.rng);

	uint64_t t_dec0 = k_cycle_get_64();

	while (n_gen < eff_max && g_llm.kv_pos < kv_cap - 1U) {
		if (next_tok == g_llm.eos_1 || next_tok == g_llm.eos_2) {
			stop_reason = "eos";
			break;
		}
		g_llm.buf_gen[n_gen++] = next_tok;
		if (stream_output) {
			print_qwen3_token(next_tok, true);
		}

		if (n_gen >= eff_max) {
			last_unfed = true;
			stop_reason = (max_tokens == 0U) ? "kv_limit" : "max_tokens";
			break;
		}
		if (g_llm.kv_pos >= kv_cap - 1U) {
			stop_reason = "kv_limit";
			break;
		}

#ifdef CONFIG_ZLLM_RUNTIME
		if (think_mode &&
		    zllm_effort_on_token(&g_eng.effort_ctrl, next_tok, TOK_THINK_END) &&
		    g_llm.kv_pos + 3U < kv_cap) {
			static const uint32_t close_seq[2] = { TOK_THINK_END, TOK_NL2 };

			llm_forward(next_tok, g_llm.kv_pos++, false);
			err = zllm_dense_error();
			if (!err) {
				llm_forward(close_seq[0], g_llm.kv_pos++, false);
				err = zllm_dense_error();
			}
			if (!err) {
				if (stream_output) {
					print_qwen3_token(close_seq[0], true);
				}
				llm_forward(close_seq[1], g_llm.kv_pos++, true);
				err = zllm_dense_error();
			}
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return zllm_abort_inference(err);
			}
			if (stream_output) {
				print_qwen3_token(close_seq[1], true);
			}
			dec_steps += 3U;
			next_tok = (g_zllm_temp <= 1e-6f)
				   ? g_llm.greedy_token
				   : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
						     g_llm.vocab_size, g_zllm_temp, 0.95f,
						     &g_eng.rng);
			continue;
		}
#endif

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
		if (verify) {
			uint32_t steps = spec_step(n_prompt, n_gen, eff_max, &stats);

			err = zllm_dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return zllm_abort_inference(err);
			}
			if (stream_output) {
				for (uint32_t i = 0; i + 1 < steps; i++) {
					print_qwen3_token(g_llm.buf_gen[n_gen + i], true);
				}
			}
			n_gen += steps - 1;
			dec_steps += steps;
			next_tok = g_llm.greedy_token;
			continue;
		}
#endif
		llm_forward(next_tok, g_llm.kv_pos, true);
		err = zllm_dense_error();
		if (err) {
			if (full_ctx) {
				llm_sessions_leave_full_ctx();
			}
			return zllm_abort_inference(err);
		}
		g_llm.kv_pos++;
		dec_steps++;
		next_tok = (g_zllm_temp <= 1e-6f)
			   ? g_llm.greedy_token
			   : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
					     g_llm.vocab_size, g_zllm_temp, 0.95f, &g_eng.rng);
	}
	uint64_t t_dec1 = k_cycle_get_64();

	if (!raw_mode) {
		if (last_unfed && g_llm.kv_pos < kv_cap) {
			llm_forward(next_tok, g_llm.kv_pos, false);
			err = zllm_dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return zllm_abort_inference(err);
			}
			g_llm.kv_pos++;
		}
		if (g_llm.kv_pos + 2U < kv_cap) {
			llm_forward(TOK_IM_END, g_llm.kv_pos, false);
			err = zllm_dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return zllm_abort_inference(err);
			}
			g_llm.kv_pos++;
			llm_forward(TOK_NL, g_llm.kv_pos, false);
			err = zllm_dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return zllm_abort_inference(err);
			}
			g_llm.kv_pos++;
		}
	}

	g_llm.need_logits = false;
	tp_leave_active();

	if (!stream_output) {
		for (uint32_t i = 0; i < n_gen; i++) {
			print_qwen3_token(g_llm.buf_gen[i], false);
		}
	}
	if (stream_markers) {
		printf("\n[STREAM_END]\n");
		fflush(stdout);
	} else {
		printf("\n");
	}

	uint32_t kv_used = g_llm.kv_pos;

	if (full_ctx) {
		llm_sessions_leave_full_ctx();
	} else {
		llm_sessions_note_turn(n_gen);
	}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (verify) {
		spec_print(&stats);
	}
	if (g_llm.exact_enabled) {
		exact_head_stats();
	}
#endif
	if (print_tokens) {
		printf("GEN_TOKENS:");
		for (uint32_t i = 0; i < n_gen; i++) {
			printf(" %u", g_llm.buf_gen[i]);
		}
		printf("\n");
	}

	double pre_ms = zllm_cycles_to_ms(t_pre1 - t_pre0);
	double dec_ms = zllm_cycles_to_ms(t_dec1 - t_dec0);
	double pre_tps = pre_ms > 0.0 ? ((double)n_prompt * 1000.0 / pre_ms) : 0.0;
	double dec_tps = (dec_ms > 0.0 && dec_steps > 0)
			 ? ((double)dec_steps * 1000.0 / dec_ms) : 0.0;

	g_eng.last_stats.prompt_toks = n_prompt;
	g_eng.last_stats.gen_toks = n_gen;
	g_eng.last_stats.decode_steps = dec_steps;
	g_eng.last_stats.prefill_ms = pre_ms;
	g_eng.last_stats.decode_ms = dec_ms;
	g_eng.last_stats.prefill_tps = pre_tps;
	g_eng.last_stats.decode_tps = dec_tps;
	strncpy(g_eng.last_stats.stop_reason, stop_reason, sizeof(g_eng.last_stats.stop_reason) - 1U);
	g_eng.last_stats.stop_reason[sizeof(g_eng.last_stats.stop_reason) - 1U] = '\0';

#ifdef CONFIG_ZLLM_RUNTIME
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_PREFILL, (uint8_t)llm_sessions_active(), 0U,
			       n_prompt, (uint32_t)(pre_tps * 10.0), kv_used, kv_cap);
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_DECODE, (uint8_t)llm_sessions_active(), 0U,
			       n_gen, (uint32_t)(dec_tps * 10.0), kv_used, kv_cap);
#endif

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH) || print_tokens || stream_markers) {
		printf("[stats] threads=%u prompt=%u tok (%.2f ms, %.2f tok/s) | "
		       "decode=%u tok (%u steps, %.2f ms, %.2f tok/s) | kv=%u/%u | stop=%s\n",
		       tp_get_threads(), n_prompt, pre_ms, pre_tps,
		       n_gen, dec_steps, dec_ms, dec_tps, kv_used, kv_cap, stop_reason);
	} else {
		printf("\n[ Prompt: %.1f t/s | Generation: %.1f t/s | %u tok, kv=%u/%u, stop=%s ]\n",
		       pre_tps, dec_tps, n_gen, kv_used, kv_cap, stop_reason);
	}
	return 0;
}

int zllm_engine_generate_ex(const char *prompt, uint32_t max_tokens, bool raw_mode,
			    bool reset_kv, bool print_tokens, bool stream_output,
			    bool stream_markers, bool full_ctx)
{
	if (!zllm_engine_ready()) {
		printf("[model] model not loaded (run 'model load')\n");
		return -ENODEV;
	}
	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST) {
		return run_qwen3_fast_generation(prompt, max_tokens, raw_mode, reset_kv,
						 print_tokens, stream_output,
						 stream_markers, full_ctx);
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		return run_graph_generation(prompt, max_tokens, raw_mode, reset_kv,
					    print_tokens, stream_output, stream_markers);
	}
#endif
	return -ENODEV;
}

int zllm_engine_generate(const char *prompt, uint32_t max_tokens, bool raw_mode,
			 bool reset_kv, bool print_tokens, bool stream_output)
{
	return zllm_engine_generate_ex(prompt, max_tokens, raw_mode, reset_kv,
				       print_tokens, stream_output, false, print_tokens);
}

static void print_profile(void)
{
	if (g_prof.steps == 0) {
		return;
	}
	double n = (double)g_prof.steps;
	double ms_emb  = zllm_cycles_to_ms(g_prof.cyc_emb_rope) / n;
	double ms_rms  = zllm_cycles_to_ms(g_prof.cyc_rmsnorm) / n;
	double ms_qkv  = zllm_cycles_to_ms(g_prof.cyc_mm_qkv) / n;
	double ms_op   = zllm_cycles_to_ms(g_prof.cyc_mm_oproj) / n;
	double ms_gu   = zllm_cycles_to_ms(g_prof.cyc_mm_gate_up) / n;
	double ms_sa   = zllm_cycles_to_ms(g_prof.cyc_silu_add) / n;
	double ms_dn   = zllm_cycles_to_ms(g_prof.cyc_mm_down) / n;
	double ms_lm   = zllm_cycles_to_ms(g_prof.cyc_mm_lmhead) / n;
	double ms_arg  = zllm_cycles_to_ms(g_prof.cyc_argmax) / n;
	double tot = ms_emb + ms_rms + ms_qkv + ms_op + ms_gu + ms_sa + ms_dn + ms_lm + ms_arg;

	double ms_q   = zllm_cycles_to_ms(g_prof.cyc_tp_quant) / n;
	double ms_sev = zllm_cycles_to_ms(g_prof.cyc_tp_sev) / n;
	double ms_c0  = zllm_cycles_to_ms(g_prof.cyc_tp_cpu0) / n;
	double ms_wt  = zllm_cycles_to_ms(g_prof.cyc_tp_wait) / n;

	printf("\n--- PER-TOKEN DECODE PROFILE (avg over %llu steps, total=%.3f ms = %.1f tok/s) ---\n",
	       (unsigned long long)g_prof.steps, tot, tot > 0.0 ? 1000.0 / tot : 0.0);
	printf("  mm_qkv+attn : %6.3f ms (%5.1f%%)\n", ms_qkv, 100.0 * ms_qkv / tot);
	printf("  mm_oproj    : %6.3f ms (%5.1f%%)\n", ms_op, 100.0 * ms_op / tot);
	printf("  mm_gate_up+silu: %6.3f ms (%5.1f%%)\n", ms_gu, 100.0 * ms_gu / tot);
	printf("  mm_down     : %6.3f ms (%5.1f%%)\n", ms_dn, 100.0 * ms_dn / tot);
	printf("  mm_lmhead   : %6.3f ms (%5.1f%%)\n", ms_lm, 100.0 * ms_lm / tot);
	printf("  rmsnorm     : %6.3f ms (%5.1f%%)\n", ms_rms, 100.0 * ms_rms / tot);
	printf("  residual add: %6.3f ms (%5.1f%%)\n", ms_sa, 100.0 * ms_sa / tot);
	printf("  argmax      : %6.3f ms (%5.1f%%)\n", ms_arg, 100.0 * ms_arg / tot);
	printf("  emb+rope_cs : %6.3f ms (%5.1f%%)\n", ms_emb, 100.0 * ms_emb / tot);
	printf("  [tp breakdown] quant=%.3f ms | sev=%.3f ms | cpu0=%.3f ms | wait=%.3f ms (calls/tok=%.0f)\n",
	       ms_q, ms_sev, ms_c0, ms_wt, (double)g_prof.tp_calls / n);
}

static void print_prefill_profile(double total_ms)
{
	static const char *const names[PF_STAGES] = {
		"pf.embed", "pf.rmsnorm", "pf.quant", "pf.mm_qkv", "pf.qkv_prep", "pf.attention",
		"pf.mm_oproj", "pf.mm_gate_up", "pf.silu", "pf.mm_down", "pf.logits",
	};
	double sum = 0.0;

	printf("\n--- PREFILL PROFILE (%.3f ms, %llu dispatches) ---\n", total_ms,
	       (unsigned long long)g_pprof.dispatches);
	for (uint32_t s = 0; s < PF_STAGES; s++) {
		double ms = zllm_cycles_to_ms(g_pprof.cyc[s]);

		sum += ms;
		printf("  %-14s: %7.3f ms (%5.1f%%)\n", names[s], ms, 100.0 * ms / total_ms);
	}
	printf("  pf.other      : %7.3f ms\n", total_ms - sum);
	printf("  pf.matmul busy per thread:");
	for (uint32_t t = 0; t < tp_get_threads(); t++) {
		printf(" t%u=%.3f", t, zllm_cycles_to_ms(g_pprof.mm_busy[t]));
	}
	printf(" ms\n");
}

int zllm_engine_bench_pp_tg(uint32_t n_prompt, uint32_t n_gen_steps, bool do_profile)
{
	if (!zllm_engine_ready() || n_prompt == 0U || n_prompt > MAX_PROMPT_TOKENS) {
		printf("[bench] requires a loaded model (run 'model load')\n");
		return -EINVAL;
	}

#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		struct zllm_graph *g = &g_eng.mm_graph;

		if (g->max_seq < n_prompt + n_gen_steps) {
			printf("[bench] context %u too small for %u tokens\n",
			       g->max_seq, n_prompt + n_gen_steps);
			return -EINVAL;
		}
		zllm_graph_reset(g);
		uint32_t vocab = g_eng.mm_model.cfg.vocab_size;
		uint64_t t_pre0 = k_cycle_get_64();

		for (uint32_t i = 0U; i < n_prompt; ++i) {
			int rc = zllm_graph_forward_token(g, (100U + i) % vocab, g->pos,
							  (i + 1U == n_prompt) ? g_eng.mm_logits : NULL);
			if (rc != 0) {
				return rc;
			}
			g->pos++;
		}
		uint64_t t_pre1 = k_cycle_get_64();
		uint32_t tok = llm_sample_greedy(g_eng.mm_logits, vocab);
		uint64_t t_dec0 = t_pre1;
		uint64_t t_dec1 = t_pre1;

		if (n_gen_steps > 0U) {
			t_dec0 = k_cycle_get_64();
			for (uint32_t i = 0U; i < n_gen_steps; ++i) {
				int rc = zllm_graph_forward_token(g, tok, g->pos, g_eng.mm_logits);

				if (rc != 0) {
					return rc;
				}
				g->pos++;
				tok = llm_sample_greedy(g_eng.mm_logits, vocab);
			}
			t_dec1 = k_cycle_get_64();
		}
		double pre_ms = zllm_cycles_to_ms(t_pre1 - t_pre0);

		if (n_gen_steps == 0U) {
			printf("[bench pp%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | first_token=%u\n",
			       n_prompt, tp_get_threads(), n_prompt,
			       (double)n_prompt * 1000.0 / pre_ms, pre_ms, tok);
			return 0;
		}
		double dec_ms = zllm_cycles_to_ms(t_dec1 - t_dec0);

		printf("[bench pp%u/tg%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | "
		       "tg%u: %7.2f tok/s (%.2f ms)\n",
		       n_prompt, n_gen_steps, tp_get_threads(),
		       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms,
		       n_gen_steps, (double)n_gen_steps * 1000.0 / dec_ms, dec_ms);
		return 0;
	}
#endif

	if (g_llm.max_seq < n_prompt + n_gen_steps) {
		printf("[bench] benchmark requires %u context tokens (max=%u)\n",
		       n_prompt + n_gen_steps, g_llm.max_seq);
		return -EINVAL;
	}
	llm_sessions_enter_full_ctx();
	for (uint32_t i = 0; i < n_prompt; i++) {
		g_llm.buf_prompt[i] = 1000U + i;
	}

	tp_enter_active();
	g_llm.need_logits = false;
	g_prof.enabled = false;
	if (do_profile) {
		memset(&g_pprof, 0, sizeof(g_pprof));
		g_pprof.enabled = true;
	}
	uint64_t t_pre0 = k_cycle_get_64();

	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();
	g_pprof.enabled = false;

	int err = zllm_dense_error();

	if (err) {
		return zllm_abort_inference(err);
	}

	uint32_t tok = g_llm.greedy_token;
	uint64_t t_dec0 = t_pre1;
	uint64_t t_dec1 = t_pre1;

	if (n_gen_steps > 0U) {
		if (do_profile) {
			memset(&g_prof, 0, sizeof(g_prof));
			g_prof.enabled = true;
		}
		t_dec0 = k_cycle_get_64();
		for (uint32_t i = 0; i < n_gen_steps; i++) {
			llm_forward(tok, g_llm.kv_pos, true);
			err = zllm_dense_error();
			if (err) {
				return zllm_abort_inference(err);
			}
			g_llm.kv_pos++;
			tok = g_llm.greedy_token;
		}
		t_dec1 = k_cycle_get_64();
		g_prof.enabled = false;
	}

	tp_leave_active();
	llm_sessions_leave_full_ctx();

	double pre_ms = zllm_cycles_to_ms(t_pre1 - t_pre0);

	if (n_gen_steps == 0U) {
		printf("[bench pp%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | first_token=%u\n",
		       n_prompt, tp_get_threads(),
		       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms, tok);
		if (do_profile) {
			print_prefill_profile(pre_ms);
		}
		return 0;
	}

	double dec_ms = zllm_cycles_to_ms(t_dec1 - t_dec0);

	printf("[bench pp%u/tg%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | "
	       "tg%u: %7.2f tok/s (%.2f ms)\n",
	       n_prompt, n_gen_steps, tp_get_threads(),
	       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms,
	       n_gen_steps, (double)n_gen_steps * 1000.0 / dec_ms, dec_ms);
	if (do_profile) {
		printf("[profile] prefill+decode=%.2f ms, final token=%u\n",
		       zllm_cycles_to_ms(t_dec1 - t_pre0), tok);
		print_prefill_profile(pre_ms);
		print_profile();
	}
	return 0;
}

void zllm_engine_print_info(const struct shell *sh)
{
	if (!zllm_engine_ready()) {
		if (CONFIG_LLM_MODEL_PHYS_ADDR == 0UL || CONFIG_LLM_MODEL_MAX_SIZE == 0UL) {
			shell_print(sh, "model: none loaded (no fixed model region on this target)");
			return;
		}
#ifdef CONFIG_ZLLM_MULTI_MODEL
		const void *blob = (const void *)(uintptr_t)CONFIG_LLM_MODEL_PHYS_ADDR;
		enum zllm_model_format fmt =
			zllm_model_detect_format(blob, CONFIG_LLM_MODEL_MAX_SIZE);

		shell_print(sh, "model: not loaded (preloaded 0x%lx, %lu MiB, format=%s; run 'model load')",
			    (unsigned long)CONFIG_LLM_MODEL_PHYS_ADDR,
			    (unsigned long)(CONFIG_LLM_MODEL_MAX_SIZE / (1024UL * 1024UL)),
			    zllm_model_format_name(fmt));
#else
		shell_print(sh, "model: not loaded (run 'model load')");
#endif
		return;
	}

	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST) {
		shell_print(sh, "model  : Qwen3-0.6B (.asmbin v%u, fast path)",
			    g_llm.fp16_scales ? 2U : 1U);
		shell_print(sh, "weights: %p (%.2f MiB), dim=%u, hidden=%u, layers=%u, heads=%u/%u",
			    (const void *)g_llm.model_base,
			    (double)g_llm.model_size / (1024.0 * 1024.0),
			    g_llm.dim, g_llm.hidden_dim, g_llm.n_layers,
			    g_llm.n_heads, g_llm.n_kv_heads);
		shell_print(sh, "context: kv=%u/%u (slot %u), effort=%s, maxgen=%u, threads=%u",
			    g_llm.kv_pos, g_llm.kv_cap ? g_llm.kv_cap : g_llm.max_seq,
			    llm_sessions_active(),
			    zllm_engine_effort_name(g_eng.effort),
			    g_eng.max_gen, tp_get_threads());
		return;
	}

#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		zllm_model_dump_info(&g_eng.mm_model, sh);
		shell_print(sh, "context: kv=%u/%u, effort=%s, maxgen=%u, threads=%u",
			    g_eng.mm_graph.pos, g_eng.mm_graph.max_seq,
			    zllm_engine_effort_name(g_eng.effort),
			    g_eng.max_gen, tp_get_threads());
	}
#endif
}

void zllm_engine_print_stats(const struct shell *sh)
{
	if (!zllm_engine_ready()) {
		shell_print(sh, "no model loaded");
		return;
	}
	uint32_t kv_pos = 0U;
	uint32_t kv_cap = 0U;
	const char *path_name = "none";

	if (g_eng.path == ZLLM_ENGINE_QWEN3_FAST) {
		kv_pos = g_llm.kv_pos;
		kv_cap = g_llm.kv_cap ? g_llm.kv_cap : g_llm.max_seq;
		path_name = "qwen3-fast";
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	else if (g_eng.path == ZLLM_ENGINE_GRAPH) {
		kv_pos = g_eng.mm_graph.pos;
		kv_cap = g_eng.mm_graph.max_seq;
		path_name = zllm_arch_name(g_eng.mm_model.cfg.arch);
	}
#endif
	shell_print(sh, "engine=%s threads=%u kv=%u/%u effort=%s maxgen=%u",
		    path_name, tp_get_threads(), kv_pos, kv_cap,
		    zllm_engine_effort_name(g_eng.effort), g_eng.max_gen);
	if (g_eng.last_stats.prompt_toks > 0U || g_eng.last_stats.gen_toks > 0U) {
		shell_print(sh, "last  : prompt=%u tok (%.1f t/s) | gen=%u tok (%.1f t/s) | stop=%s",
			    g_eng.last_stats.prompt_toks, g_eng.last_stats.prefill_tps,
			    g_eng.last_stats.gen_toks, g_eng.last_stats.decode_tps,
			    g_eng.last_stats.stop_reason);
	}
}
