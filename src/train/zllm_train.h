/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 Mini-GPT trainer definitions.
 * Interoperates with the .gptckpt (AGPT/TRNS) checkpoint header format
 * originated by alesha-pro/llm.asm (see NOTICE).
 */

#ifndef ZLLM_TRAIN_H
#define ZLLM_TRAIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

/* Binary checkpoint magic numbers matching 03-minigpt-train/train_constants.inc. */
#define ZLLM_CKPT_MAGIC          0x54504741U /* "AGPT" */
#define ZLLM_CKPT_VERSION        1U
#define ZLLM_CKPT_HDR_SIZE       64U
#define ZLLM_CKPT_VOCAB_BYTES    512U

#define ZLLM_CKST_MAGIC          0x534E5254U /* "TRNS" */
#define ZLLM_CKST_VERSION        2U
#define ZLLM_CKST_HDR_SIZE       96U

/* SGEMM operation flags. */
#define ZLLM_SGEMM_BETA_ZERO     0U
#define ZLLM_SGEMM_BETA_ONE      1U
#define ZLLM_SGEMM_TRANS_A       2U
#define ZLLM_SGEMM_TRANS_B       4U

#define ZLLM_TRAIN_MAX_LAYERS    12U
#define ZLLM_TRAIN_MAX_VOCAB     256U
#define ZLLM_TRAIN_CORPUS_CAP    16384U

/* Exact 64-byte little-endian AGPT v1 header. */
struct zllm_gptckpt_hdr {
	uint32_t magic;
	uint32_t version;
	uint32_t vocab;
	uint32_t dim;
	uint32_t layers;
	uint32_t heads;
	uint32_t hidden;
	uint32_t seq;
	uint64_t step;
	uint64_t n_params;
	float    rms_eps;
	float    rope_theta;
	uint8_t  reserved[8];
} __attribute__((packed));

/* Exact 96-byte little-endian TRNS v2 optimizer/RNG resume header. */
struct zllm_gptckpt_state_hdr {
	uint32_t magic;
	uint32_t version;
	uint64_t data_size;
	uint64_t data_hash;
	uint64_t rng;
	double   b1_pow;
	double   b2_pow;
	uint64_t steps;
	uint64_t warmup;
	uint64_t batch;
	uint32_t threads;
	float    grad_clip;
	float    lr_max;
	float    wd;
	uint64_t completed;
} __attribute__((packed));

_Static_assert(sizeof(struct zllm_gptckpt_hdr) == ZLLM_CKPT_HDR_SIZE,
	       "AGPT header must be exactly 64 bytes");
_Static_assert(sizeof(struct zllm_gptckpt_state_hdr) == ZLLM_CKST_HDR_SIZE,
	       "TRNS state header must be exactly 96 bytes");

struct zllm_train_cfg {
	uint32_t n_layer;       /* Transformer blocks (1..12) */
	uint32_t d_model;       /* Model embedding dimension (multiple of 8) */
	uint32_t n_head;        /* Attention heads (divides d_model, head_dim even) */
	uint32_t d_ff;          /* SwiGLU MLP intermediate dimension */
	uint32_t vocab_size;    /* 0 = auto-discover from corpus */
	uint32_t seq_len;       /* Context length T */
	uint32_t batch_size;    /* Batch size B */
	uint32_t steps;         /* Planned total optimization steps for LR schedule */
	uint32_t stop_after;    /* 0 = run until cfg->steps */
	uint32_t warmup_steps;  /* Linear warmup steps (UINT32_MAX = auto) */
	uint32_t eval_every;    /* Validation evaluation interval (0 = disabled) */
	uint32_t eval_batches;  /* Number of validation batches per eval */
	uint32_t sample_every;  /* Periodic sampling interval (0 = disabled) */
	uint32_t sample_tokens; /* Characters generated per sample */
	float    lr_max;        /* Peak learning rate */
	float    weight_decay;  /* Decoupled AdamW weight decay (2D weights only) */
	float    grad_clip;     /* Global L2 gradient clip threshold (0 = disabled) */
	float    rms_eps;       /* RMSNorm epsilon (default 1e-5f) */
	float    rope_theta;    /* RoPE base theta (default 10000.0f) */
	float    sample_temp;   /* Sampling temperature (0.0f = greedy) */
	float    sample_topp;   /* Top-p nucleus threshold */
	uint64_t seed;          /* Deterministic xorshift64* PRNG seed */
	bool     use_tui;       /* True = 80x24 UTF-8 Braille TUI; False = compact log */
	bool     use_npu;       /* True = offload eligible FP16 GEMMs to RK3588 RKNPU2 */
	bool     save_state;    /* True = include TRNS v2 AdamW moments & RNG state */
	const char    *prompt;       /* Sampling prompt (NULL -> "ROMEO:\n") */
	const uint8_t *corpus_data;  /* Optional external corpus pointer (NULL = active corpus) */
	size_t         corpus_len;   /* Length of external corpus_data */
};

struct zllm_train_metrics {
	uint32_t step;
	float    train_loss;
	float    val_loss;
	float    best_val_loss;
	float    grad_norm;
	float    lr;
	float    tok_per_sec;
	uint64_t n_params;
};

/* Runtime training context backed exclusively by a caller-supplied workspace buffer. */
struct zllm_train_ctx {
	struct zllm_train_cfg cfg;
	uint32_t vocab;
	uint32_t head_dim;
	uint32_t bt;
	uint32_t cur_step;
	uint32_t threads;
	bool     sample_only;
	bool     initialized;

	uint64_t n_params;
	uint64_t layer_params;
	uint64_t poff_layers;
	uint64_t poff_final_ln;
	uint64_t poff_lm_head;
	uint64_t loff_ln1;
	uint64_t loff_wq;
	uint64_t loff_wk;
	uint64_t loff_wv;
	uint64_t loff_wo;
	uint64_t loff_ln2;
	uint64_t loff_wgate;
	uint64_t loff_wup;
	uint64_t loff_wdown;

	float    att_scale;
	float    last_loss;
	float    last_gnorm;
	float    last_lr;
	double   b1_pow;
	double   b2_pow;
	uint64_t rng;
	uint64_t data_size;
	uint64_t data_hash;
	size_t   train_len;
	size_t   val_len;

	uint8_t  id_to_byte[ZLLM_TRAIN_MAX_VOCAB];
	uint8_t  byte_to_id[ZLLM_TRAIN_MAX_VOCAB];

	/* Pointers carved from caller-supplied workspace (zero malloc). */
	void     *ws_base;
	size_t    ws_size;
	size_t    ws_used;

	float    *params;
	float    *grads;
	float    *opt_m;
	float    *opt_v;

	float    *layer_x;
	uint8_t  *lact;
	size_t    lact_stride;
	size_t    off_ln1_out;
	size_t    off_ln1_inv;
	size_t    off_q;
	size_t    off_k;
	size_t    off_v;
	size_t    off_probs;
	size_t    off_att_out;
	size_t    off_x_mid;
	size_t    off_ln2_out;
	size_t    off_ln2_inv;
	size_t    off_gate;
	size_t    off_up;
	size_t    off_act;

	float    *final_out;
	float    *final_inv;
	float    *logits;
	float    *losses;

	float    *dx;
	float    *dtmp;
	float    *dq;
	float    *dk;
	float    *dv;
	float    *dgate;
	float    *dup;
	float    *dact;

	float    *rope_cos;
	float    *rope_sin;
	uint32_t *batch_x;
	uint32_t *batch_y;
	float    *sample_probs;
	uint8_t  *tok_ids;
};

/* Configuration presets. */
void zllm_train_cfg_default_tiny(struct zllm_train_cfg *cfg);
void zllm_train_cfg_default_rk3588(struct zllm_train_cfg *cfg);

/* Deterministic tiled NEON / C11 SGEMM with optional RKNPU2 FP16 acceleration hook. */
void zllm_sgemm(const float *A, const float *B, float *C,
		uint32_t M, uint32_t N, uint32_t K,
		uint32_t flags, bool use_npu);

/* Shell corpus upload and embedded TinyShakespeare corpus accessors. */
void           zllm_train_corpus_reset(void);
int            zllm_train_corpus_set(const uint8_t *bytes, size_t len);
int            zllm_train_corpus_append(const uint8_t *bytes, size_t len);
const uint8_t *zllm_train_corpus_get(size_t *len_out, bool *is_custom_out);

/* Exact workspace and checkpoint byte-size calculators. */
uint64_t zllm_train_param_count(uint32_t n_layer, uint32_t d_model,
				uint32_t d_ff, uint32_t vocab_size);
size_t   zllm_train_workspace_bytes(const struct zllm_train_cfg *cfg,
				    uint32_t vocab_size, size_t corpus_len,
				    bool sample_only);
size_t   zllm_train_ckpt_bytes(uint64_t n_params, bool with_state);

/* Core trainer lifecycle, forward/backward, optimization, and sampling. */
int   zllm_train_init(struct zllm_train_ctx *ctx, const struct zllm_train_cfg *cfg,
		      void *workspace, size_t workspace_bytes, bool sample_only);
float zllm_train_forward(struct zllm_train_ctx *ctx, const uint32_t *x_toks,
			 const uint32_t *y_toks, uint32_t cur_b, uint32_t cur_t,
			 bool compute_loss, bool write_dlogits);
void  zllm_train_backward(struct zllm_train_ctx *ctx, const uint32_t *x_toks);
float zllm_train_compute_lr(uint32_t step, uint32_t total_steps,
			    uint32_t warmup_steps, float lr_max);
void  zllm_train_adamw_step(struct zllm_train_ctx *ctx, float lr);
float zllm_train_eval_val(struct zllm_train_ctx *ctx, uint32_t n_batches);

/* End-to-end training loop with live Braille TUI or compact CI logging. */
int zllm_train_run(void *workspace, size_t workspace_bytes,
		   const struct zllm_train_cfg *cfg,
		   void *ckpt_buf, size_t ckpt_cap, size_t *ckpt_len_out,
		   const void *resume_ckpt, size_t resume_len,
		   const struct shell *sh, struct zllm_train_metrics *final_out);

/* Autoregressive deterministic text generation. */
int zllm_train_generate(struct zllm_train_ctx *ctx, const char *prompt,
			uint32_t n_tokens, float temp, float topp,
			uint64_t *rng_state, char *out_buf, size_t out_cap,
			size_t *out_len);

/* .gptckpt (AGPT v1 + optional TRNS v2 state) serialization to/from caller buffer. */
int zllm_train_ckpt_save(const struct zllm_train_ctx *ctx, bool save_state,
			 void *out_buf, size_t out_cap, size_t *bytes_written);
int zllm_train_ckpt_load(struct zllm_train_ctx *ctx, const void *ckpt_buf,
			 size_t ckpt_len, bool resume_state);

/* Comprehensive self-test: finite-diff grad check, 20-step loss drop, ckpt resume, sampling. */
int zllm_train_selftest(const struct shell *sh);
int zllm_train_selftest_with_ws(const struct shell *sh, void *ws, size_t ws_bytes);

#endif /* ZLLM_TRAIN_H */
