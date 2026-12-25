/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_CTXSHIFT_H
#define ZLLM_CTXSHIFT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Attention-sink prefix tokens kept pinned at [0 .. ZLLM_CS_KEEP_DEFAULT). */
#define ZLLM_CS_KEEP_DEFAULT    4U
#define ZLLM_CS_TURN_CAP        128U
#define ZLLM_CS_MARGIN_TOKENS   64U
#define ZLLM_CS_MAX_HEAD_DIM    512U

/* RK3588 CNA FP16 native KV tiling constants (mirrors rknpu_attn.h). */
#define ZLLM_CS_RKNPU_KV_TILE   256U
#define ZLLM_CS_RKNPU_K_NGRP    16U
#define ZLLM_CS_RKNPU_K_KGRP    32U
#define ZLLM_CS_RKNPU_V_NGRP    16U
#define ZLLM_CS_RKNPU_V_KGRP    32U

enum zllm_cs_rope_kind {
	ZLLM_CS_ROPE_NEOX   = 0, /* Half-split pairs: (i, i + rot_dim/2) */
	ZLLM_CS_ROPE_NORMAL = 1, /* Interleaved pairs: (2*i, 2*i + 1) */
};

enum zllm_cs_kv_dtype {
	ZLLM_CS_KV_FP32       = 0, /* Flat [n_layers, n_kv_heads, max_seq, head_dim] float */
	ZLLM_CS_KV_FP16       = 1, /* Flat [n_layers, n_kv_heads, max_seq, head_dim] uint16_t */
	ZLLM_CS_KV_RKNPU_FP16 = 2, /* RK3588 CNA native K/V FP16 tiling (cap_seq % 256 == 0) */
};

/* Per-layer overrides for heterogeneous RoPE theta (Gemma3) and SWA. */
struct zllm_ctxshift_layer_cfg {
	bool     is_linear;   /* True for Gated DeltaNet recurrent layers (cannot shift) */
	bool     is_swa;      /* True for Sliding Window Attention layers */
	bool     swa_ring;    /* True if SWA layer stores tokens in a ring of size swa_window */
	uint32_t swa_window;  /* Active window length when is_swa is true */
	double   rope_theta;  /* <= 0.0 falls back to cfg->default_rope_theta */
};

/* Model-aware context shift geometry and RoPE parameters. */
struct zllm_ctxshift_cfg {
	uint32_t                              n_layers;
	uint32_t                              n_kv_heads;
	uint32_t                              head_dim;
	uint32_t                              rot_dim;            /* 0 -> head_dim; partial RoPE supported */
	uint32_t                              max_seq;
	uint32_t                              cap_seq;            /* Stride per head (0 -> max_seq; %256 for RKNPU) */
	uint32_t                              keep_sink;          /* 0 -> ZLLM_CS_KEEP_DEFAULT (4) */
	enum zllm_cs_rope_kind                rope_kind;
	double                                default_rope_theta; /* e.g. 1000000.0 for Qwen3 */
	double                                rope_scale;         /* <= 0.0 -> 1.0 */
	const float                          *rope_freq_factors;  /* Optional [rot_dim/2] Llama-3 factors */
	const struct zllm_ctxshift_layer_cfg *layer_cfgs;         /* Optional [n_layers] overrides */
	bool                                  has_recurrent_layers;
};

/* Per-session turn-boundary tracker for whole-turn dropping. */
struct zllm_ctxshift_state {
	uint32_t n_turns;
	uint32_t turn_starts[ZLLM_CS_TURN_CAP];
};

/* Pure ISO C11 IEEE-754 binary16 <-> binary32 helpers. */
uint16_t zllm_cs_f32_to_f16(float f);
float    zllm_cs_f16_to_f32(uint16_t h);

/* Session turn-boundary tracking and budget planning. */
void zllm_ctxshift_state_init(struct zllm_ctxshift_state *st);
void zllm_ctxshift_note_turn(struct zllm_ctxshift_state *st, uint32_t pos);
int  zllm_ctxshift_plan(const struct zllm_ctxshift_cfg *cfg,
			const struct zllm_ctxshift_state *st,
			uint32_t seq_len, uint32_t need_tokens, uint32_t keep_pct,
			uint32_t *drop_out, uint32_t *turns_dropped_out);
void zllm_ctxshift_commit_turns(struct zllm_ctxshift_state *st,
				uint32_t drop, uint32_t turns_dropped);

/*
 * Shift KV entries [keep + drop .. seq_len) down by `drop` positions and apply
 * exact inverse-RoPE phase rotation (-drop * inv_freq) to moved K vectors so
 * attention dot products <q(pos - drop), k_shifted(j - drop)> remain invariant.
 * Returns 0 on success or negative errno.
 */
int zllm_ctxshift_apply(const struct zllm_ctxshift_cfg *cfg,
			enum zllm_cs_kv_dtype dtype,
			void *k_cache, void *v_cache,
			uint32_t seq_len, uint32_t drop,
			uint32_t *new_seq_len_out);

/* Typed convenience wrappers for FP32 and flat FP16 KV buffers. */
int zllm_ctxshift_apply_fp32(const struct zllm_ctxshift_cfg *cfg,
			     float *k_cache, float *v_cache,
			     uint32_t seq_len, uint32_t drop,
			     uint32_t *new_seq_len_out);
int zllm_ctxshift_apply_fp16(const struct zllm_ctxshift_cfg *cfg,
			     uint16_t *k_cache, uint16_t *v_cache,
			     uint32_t seq_len, uint32_t drop,
			     uint32_t *new_seq_len_out);

/* Self-test verifying FP32 (< 1e-5) and FP16 (< 2e-3) RoPE dot-product invariance. */
int zllm_ctxshift_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_CTXSHIFT_H */
