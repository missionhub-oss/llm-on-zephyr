/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 inference engine definitions.
 * Interoperates with the .asmbin v1/v2 binary weight container format
 * originated by alesha-pro/llm.asm (see NOTICE).
 */

#ifndef LLM_ENGINE_H
#define LLM_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ASMBIN_MAGIC          0x4C4D5341U /* "ASML" */
#define ASMBIN_VERSION_V1     1U
#define ASMBIN_VERSION_V2     2U
#define HDR_FLAG_TIED_EMB     1U
#define HDR_FLAG_QK_NORM      2U
#define HDR_FLAG_FP16_SCALES  4U

#define HT_EMPTY_RANK         0xFFFFFFFFU
#define HT_SHIFT              45U
#define FIB_MULT_64           0x9E3779B97F4A7C15ULL

/* Qwen3 special token IDs matching upstream shared/constants.inc */
#define TOK_ENDOFTEXT         151643U
#define TOK_IM_START          151644U
#define TOK_IM_END            151645U
#define TOK_THINK_START       151667U
#define TOK_THINK_END         151668U
#define TOK_USER              872U
#define TOK_ASSISTANT         77091U
#define TOK_NL                198U
#define TOK_NL2               271U

#define MAX_PROMPT_TOKENS     4096U
#define MAX_GEN_TOKENS        4096U
#define LLM_MAX_THREADS       32U
#define LLM_SME_TOKENS        16U
#define PREFILL_GROUP         4U   /* tokens per batched SDOT kernel call */
#ifdef CONFIG_LLM_PREFILL_BATCH
#define PREFILL_BATCH         ((uint32_t)CONFIG_LLM_PREFILL_BATCH)
#else
#define PREFILL_BATCH         16U
#endif

struct sme_input_block {
	uint32_t operands[8][LLM_SME_TOKENS];
	float scales[LLM_SME_TOKENS];
};

typedef struct __attribute__((packed)) {
	uint32_t magic;
	uint32_t version;
	uint32_t dim;
	uint32_t hidden_dim;
	uint32_t n_layers;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t vocab_size;
	uint32_t max_seq_len;
	float    rms_eps;
	float    rope_theta;
	uint32_t eos_1;
	uint32_t eos_2;
	uint32_t ht_mask;
	uint32_t flags;
	uint64_t off_tokenizer;
	uint64_t off_embed;
	uint64_t off_layers;
	uint64_t layer_stride;
	uint64_t off_final_norm;
	uint64_t file_size;
	uint8_t  reserved[16];
} asmbin_header_t;

typedef struct __attribute__((packed)) {
	uint64_t off_b2t;
	uint64_t off_offsets;
	uint64_t off_bytes;
	uint64_t off_ht;
} tok_header_t;

typedef struct __attribute__((packed)) {
	uint64_t key;
	uint32_t merged_id;
	uint32_t rank;
} merge_entry_t;

typedef struct {
	const uint8_t       *model_base;
	uint64_t             model_size;
	uint8_t             *arena_base;
	uint64_t             arena_size;

	const uint32_t      *b2t;
	const uint32_t      *tok_offs;
	const uint8_t       *tok_bytes;
	const merge_entry_t *ht;

	const uint8_t       *emb_ptr;
	const uint8_t       *layers_ptr;
	const float         *final_norm_ptr;
	const uint8_t       *packed_weights;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	uint8_t *low_weights;
	float *verify_logits;
	bool w4_ready;
	bool w4_enabled;
	bool spec_enabled;
	bool exact_enabled;
#endif

	uint32_t dim;
	uint32_t hidden_dim;
	uint32_t n_layers;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t q_dim;
	uint32_t kv_dim;
	uint32_t vocab_size;
	uint32_t max_seq;
	uint64_t layer_stride;
	uint32_t ht_mask;
	uint32_t eos_1;
	uint32_t eos_2;
	float    rms_eps;
	float    rope_theta;
	uint32_t fp16_scales;
	uint32_t scale_shift;

	/* Scratch & KV-cache pointers inside arena */
	float   *buf_x;
	float   *buf_xb;
	float   *buf_q;       /* contiguous with buf_k and buf_v */
	float   *buf_k;
	float   *buf_v;
	float   *buf_att_out;
	float   *buf_att_scr; /* n_heads * max_seq */
	float   *buf_gate;    /* contiguous with buf_up */
	float   *buf_up;
	float   *buf_logits;
	float   *buf_probs;
	int8_t  *buf_xq;
	float   *buf_xs;
	int8_t  *buf_hq;      /* quantized SiLU output, written by the fused gate_up epilogue */
	float   *buf_hs;
	double  *buf_inv_freq;
	float   *buf_cos;
	float   *buf_sin;
	float   *buf_k_cache; /* [n_layers, n_kv_heads, max_seq, head_dim] */
	float   *buf_v_cache;
	uint32_t *buf_prompt;
	uint32_t *buf_gen;
	/* Batched prefill buffers, PREFILL_BATCH token rows each */
	float   *prefill_x;
	float   *prefill_norm_buf; /* normed inputs, dim stride (zero-copy lda == k) */
	float   *prefill_att_buf;  /* attention output, q_dim stride (zero-copy lda == k) */
	float   *prefill_qkv;
	float   *prefill_tmp;
	float   *prefill_gate;     /* gate | up per token */
	float   *prefill_silu_buf; /* SiLU output, hidden_dim stride (zero-copy lda == k) */
	float   *prefill_rope;
	float   *prefill_scr;      /* per-thread attention scores */
	int8_t  *prefill_xq;
	float   *prefill_xs;
	struct sme_input_block *prefill_sme;

	/* Conversation KV-cache position and active partition window */
	uint32_t kv_base;
	uint32_t kv_cap;
	uint32_t kv_pos;
	uint32_t greedy_token;
	bool     need_logits;      /* Force full FP32 buf_logits write (sampling / verify) */
	bool     ready;
} llm_ctx_t;

extern llm_ctx_t g_llm;

typedef struct {
	bool     enabled;
	uint64_t steps;
	uint64_t cyc_emb_rope;
	uint64_t cyc_rmsnorm;
	uint64_t cyc_mm_qkv;      /* fused with QK-norm, RoPE, KV store and attention */
	uint64_t cyc_mm_oproj;
	uint64_t cyc_mm_gate_up;  /* fused with SiLU and quantization */
	uint64_t cyc_mm_down;
	uint64_t cyc_mm_lmhead;
	uint64_t cyc_silu_add;    /* residual adds */
	uint64_t cyc_argmax;
	/* Inside tp_matmul_q8_0 */
	uint64_t cyc_tp_quant;
	uint64_t cyc_tp_cpu0;
	uint64_t cyc_tp_wait;
	uint64_t cyc_tp_sev;
	uint64_t tp_calls;
} llm_prof_t;

extern llm_prof_t g_prof;

/* Prefill stage profile, filled while enabled */
enum pf_stage {
	PF_EMBED, PF_NORM, PF_QUANT, PF_MM_QKV, PF_QKV_PREP, PF_ATTN, PF_MM_O,
	PF_MM_GATE_UP, PF_SILU, PF_MM_DOWN, PF_LOGITS, PF_STAGES
};

typedef struct {
	bool     enabled;
	uint64_t cyc[PF_STAGES];
	uint64_t mm_busy[LLM_MAX_THREADS];  /* per-thread busy cycles inside matmul jobs */
	uint64_t dispatches;
} llm_prefill_prof_t;

extern llm_prefill_prof_t g_pprof;

/* AArch64 NEON + SDOT + FCVTL assembly kernels (src/kernels_arm64.S) */
void quantize_x_q8_0_arm64(const float *x, int8_t *xq, float *xs, uint64_t K);
void dequant_row_q8_0_arm64(const void *row_ptr, float *out, uint64_t K, uint32_t is_fp16);
void matmul_q8_0_v2_range_arm64(const void *W, const int8_t *xq, const float *xs,
				float *out, uint64_t K, uint64_t r0, uint64_t r1);
void matmul_q8_0_v2_packed_arm64(const void *W, const int8_t *xq, const float *xs,
				 float *out, uint64_t K, uint64_t r0, uint64_t r1);
void matmul_q8_0_packed_b4_arm64(const void *W, const int8_t *xq, const float *xs4,
				 float *out, uint64_t K, uint64_t r0, uint64_t r1, uint64_t ldo);
void verification_b4_arm64(const void *W, const int8_t *xq, const float *xs4,
			   float *out, uint64_t K, uint64_t r0, uint64_t r1, uint64_t ldo);
void matmul_q8_0_v1_range_arm64(const void *W, const int8_t *xq, const float *xs,
				float *out, uint64_t K, uint64_t r0, uint64_t r1);
float dot_f32_arm64(const float *a, const float *b, uint64_t n);
void saxpy_f32_arm64(float *dst, const float *src, uint64_t n, float alpha);
void attention_values_128_arm64(float *out, const float *values, const float *scores,
				  uint64_t count);
void vec_add_arm64(float *dst, const float *src, uint64_t n);
void rmsnorm_arm64(float *out, const float *x, const float *w, uint64_t n, float eps);
void rmsnorm_add_arm64(float *out, float *x, const float *w, uint64_t n,
		       const float *residual, float eps);
bool sme_enable_arm64(void);
void matmul_q8_0_sme_arm64(const uint8_t *weights, const struct sme_input_block *input,
			   float *out, uint64_t K, uint64_t rows);

/* Thread pool (src/tp_zephyr.c) */
int tp_init(uint32_t max_threads);
void tp_set_threads(uint32_t n_threads);
uint32_t tp_get_threads(void);
void tp_enter_active(void);
void tp_leave_active(void);
void tp_run_parallel(void (*work)(void *, uint32_t, uint32_t), void *arg);
void llm_parallel_for(uint32_t count, uint32_t max_threads,
		      void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg);
#define TP_MAX_PIECES 3U

/* Called by the thread that finished all pieces of units [u0, u1) */
typedef void (*tp_epilogue_fn)(void *arg, uint64_t u0, uint64_t u1, uint32_t tid);

/*
 * A matmul split into work units. Unit u computes output rows
 * piece_off[i] + u * piece_rows[i] .. + piece_rows[i] for every piece i, then runs
 * the optional epilogue, so dependent per-unit work needs no extra barrier.
 */
struct tp_matmul_desc {
	const void     *W;
	float          *out;
	uint64_t        K;
	uint64_t        units;
	uint32_t        n_pieces;
	uint64_t        piece_off[TP_MAX_PIECES];
	uint64_t        piece_rows[TP_MAX_PIECES];
	tp_epilogue_fn  epilogue;
	void           *epilogue_arg;
};

void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64_t M, uint64_t K);
void tp_matmul_q8_0_fused(const struct tp_matmul_desc *d, const float *x);
void tp_matmul_q8_0_quantized(const struct tp_matmul_desc *d, const int8_t *xq, const float *xs);
void tp_matmul_q8_0_batch(const void *W, const float *x, uint64_t ldx, float *out, uint64_t ldo,
			  uint64_t M, uint64_t K, uint32_t count);
/* Next matrix in program order (head of each thread's slice is prefetched while idle) */
void tp_set_next(const void *W, uint64_t M, uint64_t K);

/* Tokenizer (src/tokenizer.c) */
uint32_t tok_encode_bpe(const uint8_t *text, uint32_t len, uint32_t *out_toks, uint32_t max_toks);
uint32_t tok_build_chat_prompt(const char *prompt, uint32_t *out_toks, uint32_t max_toks,
			       bool raw_mode, bool think_mode);
const uint8_t *tok_get_bytes(uint32_t token_id, uint32_t *out_len);

/* Transformer (src/transformer.c) */
int llm_model_init(const void *model_base, uint64_t model_max_size,
		   void *arena_base, uint64_t arena_max_size, uint32_t max_seq_override);
void llm_prepare_weights(uint64_t arena_max_size);
void llm_reset_kv(void);
void llm_set_kv_window(uint32_t kv_base, uint32_t kv_cap, uint32_t kv_pos);
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
void llm_pack_w4(void);
#endif
void llm_forward(uint32_t token_id, uint32_t pos, bool compute_logits);
int llm_forward_batch_slots(const uint32_t *tokens, const uint32_t *kv_bases,
			    const uint32_t *rel_pos, uint32_t n_slots,
			    uint32_t *next_tokens_out);
void llm_prefill(const uint32_t *tokens, uint32_t count);
uint32_t llm_sample_greedy(const float *logits, uint32_t vocab_size);
uint32_t llm_sample_topp(float *logits, float *probs, uint32_t vocab_size,
			 float temp, float topp, uint64_t *rng_state);

#endif /* LLM_ENGINE_H */
