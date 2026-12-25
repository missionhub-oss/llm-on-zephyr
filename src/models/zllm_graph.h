/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_GRAPH_H
#define ZLLM_GRAPH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zllm_model.h"
#include "zllm_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

struct shell;

struct zllm_graph {
	const struct zllm_model *model;
	enum zllm_backend        backend;
	uint32_t                 max_seq;
	uint32_t                 pos;
	bool                     initialized;

	/* Arena-allocated persistent KV & recurrent states (Zone B). */
	float                   *k_cache;   /* [n_full_layers, n_kv_heads, max_seq, head_dim] */
	float                   *v_cache;   /* [n_full_layers, n_kv_heads, max_seq, head_dim] */
	float                   *dn_state;  /* [n_lin_layers, n_lin_v_heads, lin_k_dim, lin_v_dim] */
	float                   *dn_conv;   /* [n_lin_layers, conv_k - 1, conv_dim] */
	float                   *hc_res;    /* [hc_streams * dim] for Qwen4 */
	uint32_t                 ple_hist[4];
	uint32_t                 ple_hist_len;

	/* Arena-allocated per-step activation buffers (Zone B). */
	float                   *buf_x;
	float                   *buf_xb;
	float                   *buf_xb2;
	float                   *buf_rot;
	float                   *buf_q;
	float                   *buf_k;
	float                   *buf_v;
	float                   *buf_qgate;
	float                   *buf_qkv;
	float                   *buf_att;
	float                   *buf_scores;
	float                   *buf_gate;
	float                   *buf_up;
	float                   *buf_ffn_out;
	float                   *buf_moe_logits;
	float                   *buf_work;
	size_t                   buf_work_floats;
};

/*
 * Allocate KV caches, DeltaNet states, and activation buffers from ZLLM_ARENA_MODEL
 * and bind the graph to model and backend.
 */
int zllm_graph_init(struct zllm_graph *g, const struct zllm_model *model,
		    enum zllm_backend backend, uint32_t max_seq);

/* Zero all KV caches, DeltaNet recurrent states, and PLE history. */
void zllm_graph_reset(struct zllm_graph *g);

/*
 * Execute one autoregressive forward step for token_id at sequence position pos.
 * Writes vocab_size FP32 logits into logits_out (if non-NULL).
 */
int zllm_graph_forward_token(struct zllm_graph *g, uint32_t token_id,
			     uint32_t pos, float *logits_out);

/* Detach graph resources (arena memory is reclaimed by zllm_arena_reset_model). */
void zllm_graph_free(struct zllm_graph *g);

/*
 * Comprehensive multi-model & quantization self-test:
 *   - Verifies all zllm_wtype dequantizers, dot products, and Sylvester FWHT.
 *   - Builds real in-memory .asmbin v1-v4 and GGUF v3 blobs for every architecture
 *     (Qwen3, Qwen3-MoE, Qwen3.5, Qwen3.5-MoE, Qwen4 HC+PLE, Llama, Mistral,
 *      Gemma, MiniCPM, Phi, Ternary/Bonsai).
 *   - Loads each through zllm_model_load(), runs CPU forward inference, and when
 *     test_npu is true and RKNPU2 is available, runs on 3-core RKNPU2 and verifies
 *     numerical parity (cosine_sim > 0.995 and exact argmax match).
 */
int zllm_models_selftest(const struct shell *sh, bool test_npu);

/*
 * Micro-benchmark per-quantization SIMD GEMV, Qwen3.5 DeltaNet, Prism FWHT-1024,
 * and (when test_npu is true) cached 3-core RKNPU2 throughput.
 */
int zllm_models_bench(const struct shell *sh, bool test_npu);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_GRAPH_H */
