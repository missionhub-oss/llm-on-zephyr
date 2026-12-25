/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 multi-model loader definitions.
 * Interoperates with the .asmbin v1-v4 container format originated by
 * alesha-pro/llm.asm (see NOTICE) and the GGUF v2/v3 format.
 */

#ifndef ZLLM_MODEL_H
#define ZLLM_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zllm_gguf.h"
#include "zllm_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

struct shell;

/* .asmbin magic, versions, and flag bits matching llm.asm/shared/constants.inc. */
#define ZLLM_ASMBIN_MAGIC          0x4C4D5341U /* "ASML" */
#define ZLLM_ASMBIN_V1             1U
#define ZLLM_ASMBIN_V2             2U
#define ZLLM_ASMBIN_V3             3U
#define ZLLM_ASMBIN_V4             4U

#define ZLLM_HDR_FLAG_TIED_EMB     (1U << 0)
#define ZLLM_HDR_FLAG_QK_NORM      (1U << 1)
#define ZLLM_HDR_FLAG_FP16_SCALES  (1U << 2)
#define ZLLM_HDR_FLAG_Q4_LAYERS    (1U << 3)
#define ZLLM_HDR_FLAG_Q4_EMBED     (1U << 4)
#define ZLLM_HDR_FLAG_Q4K          (1U << 5)
#define ZLLM_HDR_FLAG_Q1           (1U << 6)

#define ZLLM_HDR_FLAG2_ATTN_GATE   (1U << 0)
#define ZLLM_HDR_FLAG2_NORMS_1PW   (1U << 1)
#define ZLLM_HDR_FLAG2_EXT_QUANT   (1U << 2)
#define ZLLM_HDR_FLAG2_TERNARY     (1U << 3)

#define ZLLM_V3_DESC_STRIDE        136U
#define ZLLM_V3_DESC_SLOTS         16U

enum zllm_model_format {
	ZLLM_MODEL_FMT_UNKNOWN   = 0,
	ZLLM_MODEL_FMT_ASMBIN_V1 = 1,
	ZLLM_MODEL_FMT_ASMBIN_V2 = 2,
	ZLLM_MODEL_FMT_ASMBIN_V3 = 3,
	ZLLM_MODEL_FMT_ASMBIN_V4 = 4,
	ZLLM_MODEL_FMT_GGUF_V2   = 5,
	ZLLM_MODEL_FMT_GGUF_V3   = 6,
};

enum zllm_arch {
	ZLLM_ARCH_QWEN3      = 0,
	ZLLM_ARCH_QWEN3_MOE  = 1,
	ZLLM_ARCH_QWEN35     = 2,
	ZLLM_ARCH_QWEN35_MOE = 3,
	ZLLM_ARCH_QWEN4      = 4,
	ZLLM_ARCH_LLAMA      = 5,
	ZLLM_ARCH_MISTRAL    = 6,
	ZLLM_ARCH_GEMMA      = 7,
	ZLLM_ARCH_MINICPM    = 8,
	ZLLM_ARCH_PHI        = 9,
	ZLLM_ARCH_TERNARY    = 10,
};

enum zllm_norm_kind {
	ZLLM_NORM_RMS       = 0, /* rms(x) * w */
	ZLLM_NORM_RMS_1PW   = 1, /* rms(x) * (1.0f + w) */
	ZLLM_NORM_LAYERNORM = 2, /* ((x - mean) / sqrt(var + eps)) * w + b */
};

enum zllm_rope_kind {
	ZLLM_ROPE_NEOX        = 0, /* Split-half pairs (i, i + rot_dim / 2) */
	ZLLM_ROPE_INTERLEAVED = 1, /* Classic interleaved pairs (2*i, 2*i + 1) */
};

enum zllm_act_kind {
	ZLLM_ACT_SWIGLU = 0, /* silu(gate) * up */
	ZLLM_ACT_GEGLU  = 1, /* gelu_tanh(gate) * up */
	ZLLM_ACT_RELU2  = 2, /* max(0, gate)^2 * up */
	ZLLM_ACT_GELU   = 3, /* gelu_tanh(up) (Phi-2 non-gated MLP) */
};

enum zllm_layer_kind {
	ZLLM_LAYER_FULL_ATTN = 0,
	ZLLM_LAYER_DELTANET  = 1,
};

struct zllm_tensor {
	const void     *data;
	uint32_t        k;          /* Inner dimension (columns) */
	uint32_t        n;          /* Output rows (per expert when n_experts > 1) */
	uint32_t        n_experts;  /* 1 for dense, E for 3D MoE */
	size_t          row_stride; /* Bytes per row */
	size_t          byte_size;
	enum zllm_wtype wtype;
	bool            hadamard;   /* Input expects FWHT rotation */
};

struct zllm_hc_block {
	struct zllm_tensor norm;        /* [hc_streams * dim] */
	struct zllm_tensor down_inject; /* [hc_streams * dim, hc_low_rank (+ hc_streams)] */
	struct zllm_tensor up;          /* [hc_low_rank, hc_streams * dim] */
	bool               has_inject;
};

struct zllm_layer {
	enum zllm_layer_kind kind;
	uint32_t             kv_idx; /* Compact index in full-attn or DeltaNet state array */

	struct zllm_tensor   in_norm;
	struct zllm_tensor   in_norm_bias;
	struct zllm_tensor   post_norm;
	struct zllm_tensor   post_norm_bias;
	struct zllm_tensor   attn_sub_norm;
	struct zllm_tensor   ffn_sub_norm;

	/* Qwen4 4-stream Hyper-Connections. */
	struct zllm_hc_block hc_attn;
	struct zllm_hc_block hc_ffn;

	/* Full-attention or DeltaNet projections. */
	struct zllm_tensor   w_qkv;   /* Fused [Q|K|V(|Gate)] or [QKV|Z], or Q when split */
	struct zllm_tensor   w_k;     /* Split GGUF K projection */
	struct zllm_tensor   w_v;     /* Split GGUF V projection */
	struct zllm_tensor   w_qgate; /* Optional separate gate projection */
	struct zllm_tensor   b_q;
	struct zllm_tensor   b_k;
	struct zllm_tensor   b_v;
	struct zllm_tensor   b_o;
	struct zllm_tensor   q_norm;
	struct zllm_tensor   k_norm;
	struct zllm_tensor   w_out;

	/* Gated DeltaNet tensors (kind == ZLLM_LAYER_DELTANET). */
	struct zllm_tensor   ssm_conv1d;  /* [conv_k][conv_dim] tap-major or [conv_dim][conv_k] */
	struct zllm_tensor   ssm_a;       /* negExpA or A_log [n_lin_v_heads] */
	struct zllm_tensor   ssm_dt_bias; /* [n_lin_v_heads] */
	struct zllm_tensor   ssm_norm;    /* [lin_v_dim] plain weights */
	struct zllm_tensor   ssm_beta;    /* [n_lin_v_heads, dim] */
	struct zllm_tensor   ssm_alpha;   /* [n_lin_v_heads, dim] */
	bool                 conv_channel_major; /* true for GGUF [conv_k, conv_dim] where dim0=conv_k */
	bool                 ssm_a_is_log;       /* true if ssm_a stores A_log instead of -exp(A_log) */

	/* Dense FFN or Sparse MoE FFN. */
	bool                 is_moe;
	struct zllm_tensor   w_gate_up; /* Fused [gate|up] or gate when w_up.data != NULL */
	struct zllm_tensor   w_up;
	struct zllm_tensor   w_down;
	struct zllm_tensor   b_up;
	struct zllm_tensor   b_down;

	struct zllm_tensor   moe_router;
	struct zllm_tensor   moe_router_sh;
	struct zllm_tensor   moe_gate_exps;
	struct zllm_tensor   moe_up_exps;
	struct zllm_tensor   moe_down_exps;
	struct zllm_tensor   moe_sh_gate;
	struct zllm_tensor   moe_sh_up;
	struct zllm_tensor   moe_sh_down;
};

struct zllm_ple_desc {
	bool               enabled;
	uint32_t           layer_idx;
	uint32_t           ngram_size;
	uint32_t           heads_per_ngram;
	uint32_t           n_heads;
	uint32_t           head_dim;
	uint32_t           eos_token_id;
	uint64_t           multipliers[4];
	uint64_t           head_offsets[16];
	uint64_t           head_vocabs[16];
	struct zllm_tensor table;
	struct zllm_tensor ple_key;
	struct zllm_tensor ple_val;
	struct zllm_tensor norm_key;
	struct zllm_tensor norm_query;
	struct zllm_tensor norm_conv;
	struct zllm_tensor conv1d;
};

struct zllm_mtp_desc {
	bool                 enabled;
	struct zllm_tensor   enorm;
	struct zllm_tensor   hnorm;
	struct zllm_tensor   eh_proj;
	struct zllm_hc_block hc_head;
	struct zllm_layer    block;
};

struct zllm_model_config {
	enum zllm_model_format fmt;
	enum zllm_arch         arch;
	char                   arch_name[32];
	char                   model_name[64];

	uint32_t               dim;
	uint32_t               hidden_dim;
	uint32_t               n_layers;
	uint32_t               n_full_layers;
	uint32_t               n_lin_layers;
	uint32_t               n_heads;
	uint32_t               n_kv_heads;
	uint32_t               head_dim;
	uint32_t               rot_dim;
	uint32_t               q_dim;
	uint32_t               kv_dim;
	uint32_t               vocab_size;
	uint32_t               argmax_limit;
	uint32_t               max_seq;
	uint32_t               sliding_window;

	enum zllm_norm_kind    norm_kind;
	enum zllm_rope_kind    rope_kind;
	enum zllm_act_kind     act_kind;
	float                  rms_eps;
	float                  rope_theta;
	float                  rope_theta_local; /* Gemma-3 local layer theta (0 = use rope_theta) */
	uint32_t               swa_period;       /* Alternating local/global period (0 = uniform) */
	float                  emb_scale;        /* 1.0 default, sqrt(dim) Gemma, scale_emb MiniCPM */
	float                  residual_scale;   /* 1.0 default, scale_depth/sqrt(L) MiniCPM */
	float                  attn_softcap;     /* 0.0 disabled; Gemma-2 */
	float                  final_softcap;    /* 0.0 disabled; Gemma-2 30.0 */
	bool                   has_qk_norm;
	bool                   has_attn_out_gate;
	bool                   q_gate_interleaved; /* true for GGUF Qwen3.5 [q_h|gate_h] */
	bool                   tied_embeddings;

	/* DeltaNet geometry. */
	uint32_t               n_lin_k_heads;
	uint32_t               n_lin_v_heads;
	uint32_t               lin_k_dim;
	uint32_t               lin_v_dim;
	uint32_t               conv_k;
	uint32_t               conv_dim;
	bool                   gdn_v_grouped;    /* false: h*Hk/Hv; true: h%Hk (Prism ternary) */

	/* MoE geometry. */
	uint32_t               n_experts;
	uint32_t               n_experts_used;
	uint32_t               expert_ff_dim;
	float                  expert_weights_scale;
	bool                   norm_topk_prob;
	bool                   moe_sigmoid_router;

	/* Qwen4 Hyper-Connections. */
	uint32_t               hc_streams;       /* 0 = standard residual, 4 = Qwen4 */
	uint32_t               hc_low_rank;

	/* Ternary Hadamard signs. */
	bool                   has_hadamard;
	uint32_t               fwht_block;       /* 1024 for Prism/Bonsai, or power-of-2 dim */
	const int8_t          *signs_dim;
	const int8_t          *signs_q;
	const int8_t          *signs_hidden;

	/* Special token IDs. */
	uint32_t               bos_id;
	uint32_t               eos_1;
	uint32_t               eos_2;
	uint32_t               pad_id;
	uint32_t               im_start_id;
	uint32_t               im_end_id;
	uint32_t               think_start_id;
	uint32_t               think_end_id;
	bool                   add_bos;
};

struct zllm_model {
	struct zllm_model_config cfg;
	const uint8_t           *base;
	size_t                   byte_size;

	struct zllm_tensor       tok_emb;
	struct zllm_tensor       rope_freqs;
	struct zllm_tensor       final_norm;
	struct zllm_tensor       final_norm_bias;
	struct zllm_hc_block     out_hc;
	struct zllm_tensor       lm_head;
	struct zllm_layer       *layers; /* Arena-allocated [cfg.n_layers] */
	struct zllm_ple_desc     ple;
	struct zllm_mtp_desc     mtp;

	/* Optional parsed GGUF context when loaded from GGUF. */
	bool                     has_gguf;
	struct zllm_gguf         gguf;
	bool                     has_ple_gguf;
	struct zllm_gguf         ple_gguf;

	/* .asmbin tokenizer blob pointer (when loaded from .asmbin). */
	const uint8_t           *asmbin_tok_ptr;
	uint32_t                 asmbin_ht_mask;
};

/* Auto-detect binary container format from the first 8 bytes. */
enum zllm_model_format zllm_model_detect_format(const void *base, size_t max_bytes);

/* Human-readable format and architecture names. */
const char *zllm_model_format_name(enum zllm_model_format fmt);
const char *zllm_arch_name(enum zllm_arch arch);

/*
 * Load any .asmbin (v1-v4) or GGUF (v2-v3) image into out.
 * Metadata and layer tables are carved from ZLLM_ARENA_MODEL (zero heap).
 */
int zllm_model_load(const void *base, size_t max_bytes, struct zllm_model *out);

/* Extended loader supporting optional separate Qwen4 PLE shard and max_seq override. */
int zllm_model_load_ex(const void *base, size_t max_bytes,
		       const void *ple_base, size_t ple_bytes,
		       uint32_t max_seq_override, struct zllm_model *out);

/* Print detailed model inspection summary to shell (or stdout when sh == NULL). */
void zllm_model_dump_info(const struct zllm_model *m, const struct shell *sh);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_MODEL_H */
