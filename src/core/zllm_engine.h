/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_ENGINE_H
#define ZLLM_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_graph.h"
#include "zllm_model.h"
#else
enum zllm_backend {
	ZLLM_BACKEND_AUTO  = 0,
	ZLLM_BACKEND_CPU   = 1,
	ZLLM_BACKEND_RKNPU = 2,
};
#endif

#ifdef CONFIG_ZLLM_RUNTIME
#include "zllm_chat.h"
#else
enum zllm_effort_level {
	ZLLM_EFFORT_OFF   = 0,
	ZLLM_EFFORT_LOW   = 1,
	ZLLM_EFFORT_HIGH  = 2,
	ZLLM_EFFORT_XHIGH = 3,
};
#endif

struct shell;

enum zllm_engine_path {
	ZLLM_ENGINE_NONE = 0,
	ZLLM_ENGINE_QWEN3_FAST,
	ZLLM_ENGINE_GRAPH,
};

struct zllm_turn_stats {
	uint32_t prompt_toks;
	uint32_t gen_toks;
	uint32_t decode_steps;
	double   prefill_ms;
	double   decode_ms;
	double   prefill_tps;
	double   decode_tps;
	char     stop_reason[16];
};

extern float g_zllm_temp;

double zllm_cycles_to_ms(uint64_t cyc);
int zllm_dense_error(void);
int zllm_abort_inference(int err);
int zllm_disable_npu_offload(void);

/* Unified model lifecycle (auto-dispatches fast Qwen3 path vs multi-model graph). */
int zllm_engine_load(enum zllm_backend backend, uint32_t req_threads,
		     const char *size_hint);
void zllm_engine_unload(void);
bool zllm_engine_ready(void);
enum zllm_engine_path zllm_engine_path(void);

/* Context, thinking effort, and generation settings. */
void zllm_engine_clear_kv(void);
int zllm_engine_set_effort(enum zllm_effort_level level);
enum zllm_effort_level zllm_engine_get_effort(void);
const char *zllm_engine_effort_name(enum zllm_effort_level level);
int zllm_engine_parse_effort(const char *arg, enum zllm_effort_level *out);
void zllm_engine_set_maxgen(uint32_t max_tokens);
uint32_t zllm_engine_get_maxgen(void);

/* Unified generation & benchmark entry points. */
int zllm_engine_generate_ex(const char *prompt, uint32_t max_tokens, bool raw_mode,
			    bool reset_kv, bool print_tokens, bool stream_output,
			    bool stream_markers, bool full_ctx);
int zllm_engine_generate(const char *prompt, uint32_t max_tokens, bool raw_mode,
			 bool reset_kv, bool print_tokens, bool stream_output);
int zllm_engine_bench_pp_tg(uint32_t n_prompt, uint32_t n_gen_steps, bool do_profile);

/* Inspection & telemetry. */
void zllm_engine_print_info(const struct shell *sh);
void zllm_engine_print_stats(const struct shell *sh);
void zllm_engine_get_last_stats(struct zllm_turn_stats *out);

#endif /* ZLLM_ENGINE_H */
