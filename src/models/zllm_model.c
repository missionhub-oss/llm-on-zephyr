/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_model.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

#include "zllm_arena.h"

static inline uint32_t rd_u32(const uint8_t *p, size_t off)
{
	const uint8_t *q = p + off;

	return (uint32_t)q[0] |
	       ((uint32_t)q[1] << 8) |
	       ((uint32_t)q[2] << 16) |
	       ((uint32_t)q[3] << 24);
}

static inline uint64_t rd_u64(const uint8_t *p, size_t off)
{
	return (uint64_t)rd_u32(p, off) | ((uint64_t)rd_u32(p, off + 4U) << 32);
}

static inline float rd_f32(const uint8_t *p, size_t off)
{
	uint32_t bits = rd_u32(p, off);
	float f;

	memcpy(&f, &bits, sizeof(f));
	return f;
}

static size_t align64(size_t v)
{
	return (v + 63U) & ~63U;
}

static void model_log(const struct shell *sh, const char *fmt, ...)
{
	char line[256];
	va_list ap;

	va_start(ap, fmt);
	(void)vsnprintf(line, sizeof(line), fmt, ap);
	va_end(ap);

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	printf("%s\n", line);
}

enum zllm_model_format zllm_model_detect_format(const void *base, size_t max_bytes)
{
	if (!base || max_bytes < 8U) {
		return ZLLM_MODEL_FMT_UNKNOWN;
	}
	const uint8_t *p = (const uint8_t *)base;
	uint32_t magic = rd_u32(p, 0U);
	uint32_t ver = rd_u32(p, 4U);

	if (magic == ZLLM_ASMBIN_MAGIC) {
		switch (ver) {
		case ZLLM_ASMBIN_V1: return ZLLM_MODEL_FMT_ASMBIN_V1;
		case ZLLM_ASMBIN_V2: return ZLLM_MODEL_FMT_ASMBIN_V2;
		case ZLLM_ASMBIN_V3: return ZLLM_MODEL_FMT_ASMBIN_V3;
		case ZLLM_ASMBIN_V4: return ZLLM_MODEL_FMT_ASMBIN_V4;
		default:             return ZLLM_MODEL_FMT_UNKNOWN;
		}
	}
	if (magic == ZLLM_GGUF_MAGIC) {
		if (ver == 2U) {
			return ZLLM_MODEL_FMT_GGUF_V2;
		}
		if (ver == 3U) {
			return ZLLM_MODEL_FMT_GGUF_V3;
		}
	}
	return ZLLM_MODEL_FMT_UNKNOWN;
}

const char *zllm_model_format_name(enum zllm_model_format fmt)
{
	switch (fmt) {
	case ZLLM_MODEL_FMT_ASMBIN_V1: return "asmbin-v1";
	case ZLLM_MODEL_FMT_ASMBIN_V2: return "asmbin-v2";
	case ZLLM_MODEL_FMT_ASMBIN_V3: return "asmbin-v3";
	case ZLLM_MODEL_FMT_ASMBIN_V4: return "asmbin-v4";
	case ZLLM_MODEL_FMT_GGUF_V2:   return "gguf-v2";
	case ZLLM_MODEL_FMT_GGUF_V3:   return "gguf-v3";
	default:                       return "unknown";
	}
}

const char *zllm_arch_name(enum zllm_arch arch)
{
	switch (arch) {
	case ZLLM_ARCH_QWEN3:      return "qwen3";
	case ZLLM_ARCH_QWEN3_MOE:  return "qwen3moe";
	case ZLLM_ARCH_QWEN35:     return "qwen35";
	case ZLLM_ARCH_QWEN35_MOE: return "qwen35moe";
	case ZLLM_ARCH_QWEN4:      return "qwen4";
	case ZLLM_ARCH_LLAMA:      return "llama";
	case ZLLM_ARCH_MISTRAL:    return "mistral";
	case ZLLM_ARCH_GEMMA:      return "gemma";
	case ZLLM_ARCH_MINICPM:    return "minicpm";
	case ZLLM_ARCH_PHI:        return "phi";
	case ZLLM_ARCH_TERNARY:    return "ternary";
	default:                   return "unknown";
	}
}

static int bind_asmbin_tensor(const uint8_t *base, size_t max_bytes, uint64_t off,
			      uint32_t k, uint32_t n, enum zllm_wtype wt,
			      bool hadamard, struct zllm_tensor *t)
{
	size_t rbytes = zllm_wtype_row_bytes(wt, k);

	if (rbytes == 0U || n == 0U) {
		return -EINVAL;
	}
	uint64_t total = (uint64_t)n * (uint64_t)rbytes;

	if (off > (uint64_t)max_bytes || total > ((uint64_t)max_bytes - off)) {
		return -EINVAL;
	}
	t->data = base + off;
	t->k = k;
	t->n = n;
	t->n_experts = 1U;
	t->row_stride = rbytes;
	t->byte_size = (size_t)total;
	t->wtype = wt;
	t->hadamard = hadamard;
	return 0;
}

static int load_asmbin_v124(const uint8_t *base, size_t max_bytes,
			    enum zllm_model_format fmt, uint32_t max_seq_override,
			    struct zllm_model *m)
{
	if (max_bytes < 128U) {
		return -EINVAL;
	}

	struct zllm_model_config *c = &m->cfg;
	uint32_t flags = rd_u32(base, 60U);
	uint64_t off_tok = rd_u64(base, 64U);
	uint64_t off_embed = rd_u64(base, 72U);
	uint64_t off_layers = rd_u64(base, 80U);
	uint64_t layer_stride = rd_u64(base, 88U);
	uint64_t off_final_norm = rd_u64(base, 96U);
	uint64_t file_size = rd_u64(base, 104U);
	uint64_t off_lm_head = rd_u64(base, 112U);
	uint32_t q4_mask = (fmt == ZLLM_MODEL_FMT_ASMBIN_V4) ? rd_u32(base, 120U) : 0U;

	if (file_size > (uint64_t)max_bytes || file_size < 128U) {
		return -EINVAL;
	}

	c->fmt = fmt;
	c->dim = rd_u32(base, 8U);
	c->hidden_dim = rd_u32(base, 12U);
	c->n_layers = rd_u32(base, 16U);
	c->n_heads = rd_u32(base, 20U);
	c->n_kv_heads = rd_u32(base, 24U);
	c->head_dim = rd_u32(base, 28U);
	c->vocab_size = rd_u32(base, 32U);
	c->max_seq = rd_u32(base, 36U);
	c->rms_eps = rd_f32(base, 40U);
	c->rope_theta = rd_f32(base, 44U);
	c->eos_1 = rd_u32(base, 48U);
	c->eos_2 = rd_u32(base, 52U);
	m->asmbin_ht_mask = rd_u32(base, 56U);

	if (c->dim == 0U || c->hidden_dim == 0U || c->n_layers == 0U ||
	    c->n_heads == 0U || c->n_kv_heads == 0U || c->head_dim == 0U ||
	    c->vocab_size == 0U) {
		return -EINVAL;
	}
	if (max_seq_override > 0U && max_seq_override < c->max_seq) {
		c->max_seq = max_seq_override;
	}

	c->rot_dim = c->head_dim;
	c->q_dim = c->n_heads * c->head_dim;
	c->kv_dim = c->n_kv_heads * c->head_dim;
	c->argmax_limit = c->vocab_size;
	c->n_full_layers = c->n_layers;
	c->n_lin_layers = 0U;
	c->norm_kind = ZLLM_NORM_RMS;
	c->rope_kind = ZLLM_ROPE_NEOX;
	c->act_kind = ZLLM_ACT_SWIGLU;
	c->emb_scale = 1.0f;
	c->residual_scale = 1.0f;
	c->has_qk_norm = (flags & ZLLM_HDR_FLAG_QK_NORM) != 0U;
	c->tied_embeddings = (off_lm_head == 0U) && ((flags & ZLLM_HDR_FLAG_TIED_EMB) != 0U);

	bool is_q1 = (fmt == ZLLM_MODEL_FMT_ASMBIN_V4) && ((flags & ZLLM_HDR_FLAG_Q1) != 0U);
	bool is_q4k = (fmt == ZLLM_MODEL_FMT_ASMBIN_V4) && ((flags & ZLLM_HDR_FLAG_Q4K) != 0U);
	bool is_q4_layers = (fmt == ZLLM_MODEL_FMT_ASMBIN_V4) &&
			    ((flags & ZLLM_HDR_FLAG_Q4_LAYERS) != 0U);
	bool is_q4_embed = (fmt == ZLLM_MODEL_FMT_ASMBIN_V4) &&
			   ((flags & ZLLM_HDR_FLAG_Q4_EMBED) != 0U);

	c->arch = is_q1 ? ZLLM_ARCH_TERNARY : ZLLM_ARCH_QWEN3;
	(void)snprintf(c->arch_name, sizeof(c->arch_name), "%s", zllm_arch_name(c->arch));
	(void)snprintf(c->model_name, sizeof(c->model_name), "asmbin-v%u-%s",
		       (unsigned)fmt, c->arch_name);

	enum zllm_wtype base_q8 = (fmt == ZLLM_MODEL_FMT_ASMBIN_V1)
				  ? ZLLM_WTYPE_ASMBIN_Q8_V1
				  : ZLLM_WTYPE_ASMBIN_Q8_V2;
	enum zllm_wtype emb_wt = is_q1 ? ZLLM_WTYPE_Q1_0
				 : (is_q4_embed ? ZLLM_WTYPE_ASMBIN_Q4_V4 : base_q8);
	enum zllm_wtype q4_wt = is_q4k ? ZLLM_WTYPE_V4_Q4K : ZLLM_WTYPE_ASMBIN_Q4_V4;

	if (off_tok > 0U && off_tok < file_size) {
		m->asmbin_tok_ptr = base + off_tok;
	}

	int rc = bind_asmbin_tensor(base, (size_t)file_size, off_embed,
				    c->dim, c->vocab_size, emb_wt, false, &m->tok_emb);
	if (rc != 0) {
		return rc;
	}
	rc = bind_asmbin_tensor(base, (size_t)file_size, off_final_norm,
				c->dim, 1U, ZLLM_WTYPE_F32, false, &m->final_norm);
	if (rc != 0) {
		return rc;
	}

	if (off_lm_head != 0U) {
		rc = bind_asmbin_tensor(base, (size_t)file_size, off_lm_head,
					c->dim, c->vocab_size, emb_wt, false, &m->lm_head);
		if (rc != 0) {
			return rc;
		}
	} else {
		m->lm_head = m->tok_emb;
	}

	m->layers = (struct zllm_layer *)zllm_arena_zalloc(
		ZLLM_ARENA_MODEL, (size_t)c->n_layers * sizeof(*m->layers), 64U);
	if (!m->layers) {
		return -ENOMEM;
	}

	/*
	 * Standard .asmbin v1/v2/v4 per-layer tensor order (each 64B aligned):
	 *   in_norm [dim F32], post_norm [dim F32], (q_norm [hd F32], k_norm [hd F32] if QK_NORM),
	 *   w_q [q_dim x dim], w_k [kv_dim x dim], w_v [kv_dim x dim], w_o [dim x q_dim],
	 *   w_gate [hidden x dim], w_up [hidden x dim], w_down [dim x hidden].
	 * In v4, q4_mask bits 0..6 select Q4_0/V4_Q4K for (q, k, v, o, gate, up, down);
	 * q4_mask == 0 with HDR_FLAG_Q4_LAYERS means all 7 projections use q4_wt.
	 */
	uint32_t eff_mask = is_q4_layers ? ((q4_mask != 0U) ? q4_mask : 0x7fU) : 0U;
	enum zllm_wtype proj_wt[7];

	for (uint32_t i = 0U; i < 7U; ++i) {
		if (is_q1) {
			proj_wt[i] = ZLLM_WTYPE_Q1_0;
		} else if ((eff_mask & (1U << i)) != 0U) {
			proj_wt[i] = q4_wt;
		} else {
			proj_wt[i] = base_q8;
		}
	}

	for (uint32_t l = 0U; l < c->n_layers; ++l) {
		struct zllm_layer *ld = &m->layers[l];
		uint64_t lbase = off_layers + (uint64_t)l * layer_stride;
		uint64_t cur = lbase;

		ld->kind = ZLLM_LAYER_FULL_ATTN;
		ld->kv_idx = l;

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, 1U,
					ZLLM_WTYPE_F32, false, &ld->in_norm);
		if (rc != 0) {
			return rc;
		}
		cur = lbase + align64((size_t)(cur - lbase + ld->in_norm.byte_size));

		if (c->has_qk_norm) {
			rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->head_dim, 1U,
						ZLLM_WTYPE_F32, false, &ld->q_norm);
			if (rc != 0) {
				return rc;
			}
			cur = lbase + align64((size_t)(cur - lbase + ld->q_norm.byte_size));

			rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->head_dim, 1U,
						ZLLM_WTYPE_F32, false, &ld->k_norm);
			if (rc != 0) {
				return rc;
			}
			cur = lbase + align64((size_t)(cur - lbase + ld->k_norm.byte_size));
		}

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, 1U,
					ZLLM_WTYPE_F32, false, &ld->post_norm);
		if (rc != 0) {
			return rc;
		}
		cur = lbase + align64((size_t)(cur - lbase + ld->post_norm.byte_size));

		/* Split or contiguous Q, K, V rows. */
		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, c->q_dim,
					proj_wt[0], false, &ld->w_qkv);
		if (rc != 0) {
			return rc;
		}
		cur += ld->w_qkv.byte_size;
		if (proj_wt[0] != proj_wt[1]) {
			cur = lbase + align64((size_t)(cur - lbase));
		}

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, c->kv_dim,
					proj_wt[1], false, &ld->w_k);
		if (rc != 0) {
			return rc;
		}
		cur += ld->w_k.byte_size;
		if (proj_wt[1] != proj_wt[2]) {
			cur = lbase + align64((size_t)(cur - lbase));
		}

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, c->kv_dim,
					proj_wt[2], false, &ld->w_v);
		if (rc != 0) {
			return rc;
		}
		cur = lbase + align64((size_t)(cur - lbase + ld->w_v.byte_size));

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->q_dim, c->dim,
					proj_wt[3], false, &ld->w_out);
		if (rc != 0) {
			return rc;
		}
		cur = lbase + align64((size_t)(cur - lbase + ld->w_out.byte_size));

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, c->hidden_dim,
					proj_wt[4], false, &ld->w_gate_up);
		if (rc != 0) {
			return rc;
		}
		cur += ld->w_gate_up.byte_size;
		if (proj_wt[4] != proj_wt[5]) {
			cur = lbase + align64((size_t)(cur - lbase));
		}

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->dim, c->hidden_dim,
					proj_wt[5], false, &ld->w_up);
		if (rc != 0) {
			return rc;
		}
		cur = lbase + align64((size_t)(cur - lbase + ld->w_up.byte_size));

		rc = bind_asmbin_tensor(base, (size_t)file_size, cur, c->hidden_dim, c->dim,
					proj_wt[6], false, &ld->w_down);
		if (rc != 0) {
			return rc;
		}
	}

	m->base = base;
	m->byte_size = (size_t)file_size;
	return 0;
}

static int load_asmbin_v3(const uint8_t *base, size_t max_bytes,
			  uint32_t max_seq_override, struct zllm_model *m)
{
	if (max_bytes < 256U) {
		return -EINVAL;
	}

	struct zllm_model_config *c = &m->cfg;
	uint32_t flags = rd_u32(base, 60U);
	uint64_t off_tok = rd_u64(base, 64U);
	uint64_t off_embed = rd_u64(base, 72U);
	uint64_t off_final_norm = rd_u64(base, 96U);
	uint64_t file_size = rd_u64(base, 104U);
	uint64_t off_lm_head = rd_u64(base, 112U);
	uint64_t off_layer_table = rd_u64(base, 128U);
	uint64_t layer_type_mask = rd_u64(base, 136U);
	uint32_t flags2 = rd_u32(base, 168U);
	uint64_t off_signs = rd_u64(base, 216U);

	if (file_size > (uint64_t)max_bytes || file_size < 256U) {
		return -EINVAL;
	}
	/* Reject unknown flags2 bits per ASMBIN_V3 specification. */
	if ((flags2 & ~0x0fU) != 0U) {
		return -EINVAL;
	}

	c->fmt = ZLLM_MODEL_FMT_ASMBIN_V3;
	c->dim = rd_u32(base, 8U);
	c->hidden_dim = rd_u32(base, 12U);
	c->n_layers = rd_u32(base, 16U);
	c->n_heads = rd_u32(base, 20U);
	c->n_kv_heads = rd_u32(base, 24U);
	c->head_dim = rd_u32(base, 28U);
	c->vocab_size = rd_u32(base, 32U);
	c->max_seq = rd_u32(base, 36U);
	c->rms_eps = rd_f32(base, 40U);
	c->rope_theta = rd_f32(base, 44U);
	c->eos_1 = rd_u32(base, 48U);
	c->eos_2 = rd_u32(base, 52U);
	m->asmbin_ht_mask = rd_u32(base, 56U);

	c->n_lin_k_heads = rd_u32(base, 144U);
	c->n_lin_v_heads = rd_u32(base, 148U);
	c->lin_k_dim = rd_u32(base, 152U);
	c->lin_v_dim = rd_u32(base, 156U);
	c->conv_k = rd_u32(base, 160U);
	c->rot_dim = rd_u32(base, 164U);

	c->im_start_id = rd_u32(base, 180U);
	c->im_end_id = rd_u32(base, 184U);
	c->think_start_id = rd_u32(base, 188U);
	c->think_end_id = rd_u32(base, 192U);
	c->argmax_limit = rd_u32(base, 212U);
	if (c->argmax_limit == 0U || c->argmax_limit > c->vocab_size) {
		c->argmax_limit = c->vocab_size;
	}

	if (c->dim == 0U || c->hidden_dim == 0U || c->n_layers == 0U ||
	    c->n_heads == 0U || c->n_kv_heads == 0U || c->head_dim == 0U ||
	    c->vocab_size == 0U) {
		return -EINVAL;
	}
	if (c->rot_dim == 0U || c->rot_dim > c->head_dim) {
		c->rot_dim = c->head_dim;
	}
	if (max_seq_override > 0U && max_seq_override < c->max_seq) {
		c->max_seq = max_seq_override;
	}

	c->q_dim = c->n_heads * c->head_dim;
	c->kv_dim = c->n_kv_heads * c->head_dim;
	c->conv_dim = 2U * c->n_lin_k_heads * c->lin_k_dim + c->n_lin_v_heads * c->lin_v_dim;
	c->rope_kind = ZLLM_ROPE_NEOX;
	c->act_kind = ZLLM_ACT_SWIGLU;
	c->emb_scale = 1.0f;
	c->residual_scale = 1.0f;
	c->has_qk_norm = (flags & ZLLM_HDR_FLAG_QK_NORM) != 0U;
	c->has_attn_out_gate = (flags2 & ZLLM_HDR_FLAG2_ATTN_GATE) != 0U;
	c->q_gate_interleaved = false; /* v3 stores de-interleaved [q | k | v | gate]. */
	c->norm_kind = (flags2 & ZLLM_HDR_FLAG2_NORMS_1PW) ? ZLLM_NORM_RMS : ZLLM_NORM_RMS_1PW;
	c->tied_embeddings = (off_lm_head == 0U) && ((flags & ZLLM_HDR_FLAG_TIED_EMB) != 0U);

	bool is_ternary = (flags2 & ZLLM_HDR_FLAG2_TERNARY) != 0U;
	bool ext_quant = (flags2 & ZLLM_HDR_FLAG2_EXT_QUANT) != 0U;

	if (is_ternary && ext_quant) {
		return -EINVAL;
	}

	c->arch = is_ternary ? ZLLM_ARCH_TERNARY : ZLLM_ARCH_QWEN35;
	(void)snprintf(c->arch_name, sizeof(c->arch_name), "%s", zllm_arch_name(c->arch));
	(void)snprintf(c->model_name, sizeof(c->model_name), "asmbin-v3-%s", c->arch_name);

	enum zllm_wtype base_wt = is_ternary ? ZLLM_WTYPE_Q2_0 : ZLLM_WTYPE_ASMBIN_Q8_V2;

	if (is_ternary) {
		c->has_hadamard = (off_signs != 0U);
		c->gdn_v_grouped = true;
		c->fwht_block = ((c->dim % 1024U) == 0U) ? 1024U : c->dim;
		if (off_signs != 0U) {
			uint64_t sign_len = (uint64_t)c->dim + c->q_dim + c->hidden_dim;

			if (off_signs > file_size || sign_len > (file_size - off_signs)) {
				return -EINVAL;
			}
			c->signs_dim = (const int8_t *)(base + off_signs);
			c->signs_q = c->signs_dim + c->dim;
			c->signs_hidden = c->signs_q + c->q_dim;
		}
	}

	if (off_tok > 0U && off_tok < file_size) {
		m->asmbin_tok_ptr = base + off_tok;
	}

	int rc = bind_asmbin_tensor(base, (size_t)file_size, off_embed,
				    c->dim, c->vocab_size, base_wt, is_ternary, &m->tok_emb);
	if (rc != 0) {
		return rc;
	}
	rc = bind_asmbin_tensor(base, (size_t)file_size, off_final_norm,
				c->dim, 1U, ZLLM_WTYPE_F32, false, &m->final_norm);
	if (rc != 0) {
		return rc;
	}
	if (off_lm_head != 0U) {
		rc = bind_asmbin_tensor(base, (size_t)file_size, off_lm_head,
					c->dim, c->vocab_size, base_wt, is_ternary, &m->lm_head);
		if (rc != 0) {
			return rc;
		}
	} else {
		m->lm_head = m->tok_emb;
	}

	uint64_t table_bytes = (uint64_t)c->n_layers * ZLLM_V3_DESC_STRIDE;

	if (off_layer_table > file_size || table_bytes > (file_size - off_layer_table)) {
		return -EINVAL;
	}

	m->layers = (struct zllm_layer *)zllm_arena_zalloc(
		ZLLM_ARENA_MODEL, (size_t)c->n_layers * sizeof(*m->layers), 64U);
	if (!m->layers) {
		return -ENOMEM;
	}

	uint32_t full_idx = 0U;
	uint32_t lin_idx = 0U;

	for (uint32_t l = 0U; l < c->n_layers; ++l) {
		const uint8_t *desc = base + off_layer_table + (uint64_t)l * ZLLM_V3_DESC_STRIDE;
		uint32_t ltype = rd_u32(desc, 0U);
		uint32_t qtypes = rd_u32(desc, 4U);
		uint64_t slots[ZLLM_V3_DESC_SLOTS];

		for (uint32_t s = 0U; s < ZLLM_V3_DESC_SLOTS; ++s) {
			slots[s] = rd_u64(desc, 8U + (size_t)s * 8U);
		}
		if (!ext_quant && qtypes != 0U) {
			return -EINVAL;
		}
		if (l < 64U) {
			uint32_t mask_bit = (uint32_t)((layer_type_mask >> l) & 1U);

			if (ltype != mask_bit) {
				return -EINVAL;
			}
		}

		struct zllm_layer *ld = &m->layers[l];
		enum zllm_wtype wt_slot[6];

		for (uint32_t s = 2U; s <= 5U; ++s) {
			uint32_t code = ext_quant ? ((qtypes >> (2U * s)) & 3U) : 0U;

			if (is_ternary) {
				wt_slot[s] = ZLLM_WTYPE_Q2_0;
			} else if (code == 0U) {
				wt_slot[s] = ZLLM_WTYPE_ASMBIN_Q8_V2;
			} else if (code == 1U) {
				wt_slot[s] = ZLLM_WTYPE_ASMBIN_Q4_V4;
			} else {
				return -EINVAL;
			}
		}

		rc = bind_asmbin_tensor(base, (size_t)file_size, slots[0], c->dim, 1U,
					ZLLM_WTYPE_F32, false, &ld->in_norm);
		if (rc != 0) {
			return rc;
		}
		rc = bind_asmbin_tensor(base, (size_t)file_size, slots[1], c->dim, 1U,
					ZLLM_WTYPE_F32, false, &ld->post_norm);
		if (rc != 0) {
			return rc;
		}
		rc = bind_asmbin_tensor(base, (size_t)file_size, slots[4], c->dim, 2U * c->hidden_dim,
					wt_slot[4], is_ternary, &ld->w_gate_up);
		if (rc != 0) {
			return rc;
		}
		rc = bind_asmbin_tensor(base, (size_t)file_size, slots[5], c->hidden_dim, c->dim,
					wt_slot[5], is_ternary, &ld->w_down);
		if (rc != 0) {
			return rc;
		}

		if (ltype == 0U) {
			ld->kind = ZLLM_LAYER_FULL_ATTN;
			ld->kv_idx = full_idx++;
			uint32_t qkv_rows = c->q_dim + 2U * c->kv_dim +
					    (c->has_attn_out_gate ? c->q_dim : 0U);

			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[2], c->dim, qkv_rows,
						wt_slot[2], is_ternary, &ld->w_qkv);
			if (rc != 0) {
				return rc;
			}
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[3], c->q_dim, c->dim,
						wt_slot[3], is_ternary, &ld->w_out);
			if (rc != 0) {
				return rc;
			}
			if (slots[6] != 0U) {
				rc = bind_asmbin_tensor(base, (size_t)file_size, slots[6],
							c->head_dim, 1U, ZLLM_WTYPE_F32,
							false, &ld->q_norm);
				if (rc != 0) {
					return rc;
				}
			}
			if (slots[7] != 0U) {
				rc = bind_asmbin_tensor(base, (size_t)file_size, slots[7],
							c->head_dim, 1U, ZLLM_WTYPE_F32,
							false, &ld->k_norm);
				if (rc != 0) {
					return rc;
				}
			}
		} else if (ltype == 1U) {
			ld->kind = ZLLM_LAYER_DELTANET;
			ld->kv_idx = lin_idx++;
			uint32_t v_dim = c->n_lin_v_heads * c->lin_v_dim;
			uint32_t proj_rows = c->conv_dim + v_dim;

			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[2], c->dim, proj_rows,
						wt_slot[2], is_ternary, &ld->w_qkv);
			if (rc != 0) {
				return rc;
			}
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[3], v_dim, c->dim,
						wt_slot[3], is_ternary, &ld->w_out);
			if (rc != 0) {
				return rc;
			}
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[6],
						c->conv_dim, c->conv_k, ZLLM_WTYPE_F32,
						false, &ld->ssm_conv1d);
			if (rc != 0) {
				return rc;
			}
			ld->conv_channel_major = false; /* v3 is tap-major [conv_k][conv_dim]. */
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[7],
						c->n_lin_v_heads, 1U, ZLLM_WTYPE_F32,
						false, &ld->ssm_a);
			if (rc != 0) {
				return rc;
			}
			ld->ssm_a_is_log = false; /* v3 stores precomputed -exp(A_log). */
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[8],
						c->n_lin_v_heads, 1U, ZLLM_WTYPE_F32,
						false, &ld->ssm_dt_bias);
			if (rc != 0) {
				return rc;
			}
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[9],
						c->lin_v_dim, 1U, ZLLM_WTYPE_F32,
						false, &ld->ssm_norm);
			if (rc != 0) {
				return rc;
			}
			/* W_b and W_a are unrotated FP32 even for ternary models. */
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[10],
						c->dim, c->n_lin_v_heads, ZLLM_WTYPE_F32,
						false, &ld->ssm_beta);
			if (rc != 0) {
				return rc;
			}
			rc = bind_asmbin_tensor(base, (size_t)file_size, slots[11],
						c->dim, c->n_lin_v_heads, ZLLM_WTYPE_F32,
						false, &ld->ssm_alpha);
			if (rc != 0) {
				return rc;
			}
		} else {
			return -EINVAL;
		}
	}

	c->n_full_layers = full_idx;
	c->n_lin_layers = lin_idx;
	m->base = base;
	m->byte_size = (size_t)file_size;
	return 0;
}

static bool bind_gguf_tensor(const struct zllm_gguf *g, const char *name,
			     bool allow_prism_ext, struct zllm_tensor *out)
{
	const struct zllm_gguf_tensor *t = zllm_gguf_find_tensor(g, name);

	if (!t) {
		return false;
	}
	enum zllm_wtype wt;

	if (!zllm_wtype_from_ggml(t->ggml_type, allow_prism_ext, &wt)) {
		return false;
	}

	out->data = t->data;
	out->k = (uint32_t)t->dims[0];
	out->n = (t->ndims >= 2U) ? (uint32_t)t->dims[1] : 1U;
	out->n_experts = (t->ndims >= 3U) ? (uint32_t)t->dims[2] : 1U;
	out->row_stride = zllm_wtype_row_bytes(wt, out->k);
	out->byte_size = (size_t)t->byte_size;
	out->wtype = wt;
	out->hadamard = false;
	return true;
}

static bool bind_gguf_layer_tensor(const struct zllm_gguf *g, uint32_t layer,
				   const char *suffix, bool allow_prism_ext,
				   struct zllm_tensor *out)
{
	char name[96];

	(void)snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix);
	return bind_gguf_tensor(g, name, allow_prism_ext, out);
}

static uint32_t gguf_arch_u32(const struct zllm_gguf *g, const char *arch,
			      const char *suffix, uint32_t def_val)
{
	char key[96];

	(void)snprintf(key, sizeof(key), "%s.%s", arch, suffix);
	return zllm_gguf_get_u32(g, key, def_val);
}

static float gguf_arch_f32(const struct zllm_gguf *g, const char *arch,
			   const char *suffix, float def_val)
{
	char key[96];

	(void)snprintf(key, sizeof(key), "%s.%s", arch, suffix);
	return zllm_gguf_get_f32(g, key, def_val);
}

static enum zllm_arch classify_gguf_arch(const char *arch_str, uint32_t n_experts)
{
	if (strcmp(arch_str, "qwen3moe") == 0) {
		return ZLLM_ARCH_QWEN3_MOE;
	}
	if (strcmp(arch_str, "qwen35moe") == 0 || strcmp(arch_str, "qwen3_5_moe") == 0) {
		return ZLLM_ARCH_QWEN35_MOE;
	}
	if (strcmp(arch_str, "qwen35") == 0 || strcmp(arch_str, "qwen3_5") == 0) {
		return (n_experts > 0U) ? ZLLM_ARCH_QWEN35_MOE : ZLLM_ARCH_QWEN35;
	}
	if (strcmp(arch_str, "qwen4") == 0 || strcmp(arch_str, "qwen4exp") == 0) {
		return ZLLM_ARCH_QWEN4;
	}
	if (strcmp(arch_str, "qwen3") == 0) {
		return (n_experts > 0U) ? ZLLM_ARCH_QWEN3_MOE : ZLLM_ARCH_QWEN3;
	}
	if (strcmp(arch_str, "mistral") == 0) {
		return ZLLM_ARCH_MISTRAL;
	}
	if (strncmp(arch_str, "gemma", 5U) == 0) {
		return ZLLM_ARCH_GEMMA;
	}
	if (strncmp(arch_str, "minicpm", 7U) == 0) {
		return ZLLM_ARCH_MINICPM;
	}
	if (strncmp(arch_str, "phi", 3U) == 0) {
		return ZLLM_ARCH_PHI;
	}
	if (strcmp(arch_str, "bitnet") == 0 || strcmp(arch_str, "bonsai") == 0 ||
	    strcmp(arch_str, "ternary") == 0) {
		return ZLLM_ARCH_TERNARY;
	}
	/* Default covers llama, qwen2, smollm2, and compatible GQA architectures. */
	return ZLLM_ARCH_LLAMA;
}

static void bind_hc_block(const struct zllm_gguf *g, const char *prefix,
			  bool allow_prism_ext, struct zllm_hc_block *hc)
{
	char name[96];

	(void)snprintf(name, sizeof(name), "%snorm.weight", prefix);
	(void)bind_gguf_tensor(g, name, allow_prism_ext, &hc->norm);

	(void)snprintf(name, sizeof(name), "%sdown_inject.weight", prefix);
	if (bind_gguf_tensor(g, name, allow_prism_ext, &hc->down_inject)) {
		hc->has_inject = true;
	} else {
		(void)snprintf(name, sizeof(name), "%sdown.weight", prefix);
		(void)bind_gguf_tensor(g, name, allow_prism_ext, &hc->down_inject);
		hc->has_inject = false;
	}

	(void)snprintf(name, sizeof(name), "%sup.weight", prefix);
	(void)bind_gguf_tensor(g, name, allow_prism_ext, &hc->up);
}

static int load_gguf_model(const void *base, size_t max_bytes,
			   const void *ple_base, size_t ple_bytes,
			   uint32_t max_seq_override, struct zllm_model *m)
{
	int rc = zllm_gguf_open_mem(base, max_bytes, &m->gguf);

	if (rc != 0) {
		return rc;
	}
	m->has_gguf = true;

	const struct zllm_gguf *g = &m->gguf;
	struct zllm_model_config *c = &m->cfg;

	c->fmt = (g->version == 2U) ? ZLLM_MODEL_FMT_GGUF_V2 : ZLLM_MODEL_FMT_GGUF_V3;

	char a[32];

	if (!zllm_gguf_get_str(g, "general.architecture", a, sizeof(a))) {
		(void)snprintf(a, sizeof(a), "llama");
	}
	(void)snprintf(c->arch_name, sizeof(c->arch_name), "%s", a);
	if (!zllm_gguf_get_str(g, "general.name", c->model_name, sizeof(c->model_name))) {
		(void)snprintf(c->model_name, sizeof(c->model_name), "gguf-%s", a);
	}

	c->n_experts = gguf_arch_u32(g, a, "expert_count", 0U);
	c->n_experts_used = gguf_arch_u32(g, a, "expert_used_count", (c->n_experts > 0U) ? 2U : 0U);
	c->arch = classify_gguf_arch(a, c->n_experts);

	bool allow_prism_ext = (c->arch == ZLLM_ARCH_TERNARY) ||
			       (strcmp(a, "qwen35") == 0);

	uint32_t nextn = gguf_arch_u32(g, a, "nextn_predict_layers", 0U);
	uint32_t raw_layers = gguf_arch_u32(g, a, "block_count", 0U);

	c->n_layers = (raw_layers > nextn) ? (raw_layers - nextn) : raw_layers;
	c->dim = gguf_arch_u32(g, a, "embedding_length", 0U);
	c->hidden_dim = gguf_arch_u32(g, a, "feed_forward_length", 0U);
	c->expert_ff_dim = gguf_arch_u32(g, a, "expert_feed_forward_length", c->hidden_dim);
	c->n_heads = gguf_arch_u32(g, a, "attention.head_count", 0U);
	c->n_kv_heads = gguf_arch_u32(g, a, "attention.head_count_kv", c->n_heads);
	c->head_dim = gguf_arch_u32(g, a, "attention.key_length",
				    (c->n_heads > 0U) ? (c->dim / c->n_heads) : 0U);
	c->rot_dim = gguf_arch_u32(g, a, "rope.dimension_count", c->head_dim);
	c->max_seq = gguf_arch_u32(g, a, "context_length", 2048U);
	c->sliding_window = gguf_arch_u32(g, a, "attention.sliding_window", 0U);
	c->rms_eps = gguf_arch_f32(g, a, "attention.layer_norm_rms_epsilon",
				   gguf_arch_f32(g, a, "attention.layer_norm_epsilon", 1e-6f));
	c->rope_theta = gguf_arch_f32(g, a, "rope.freq_base", 10000.0f);
	c->rope_theta_local = gguf_arch_f32(g, a, "rope.freq_base_swa", 0.0f);

	if (c->dim == 0U || c->n_layers == 0U || c->n_heads == 0U ||
	    c->n_kv_heads == 0U || c->head_dim == 0U) {
		return -EINVAL;
	}
	if (c->hidden_dim == 0U) {
		c->hidden_dim = (c->expert_ff_dim > 0U) ? c->expert_ff_dim : (c->dim * 4U);
	}
	if (c->rot_dim == 0U || c->rot_dim > c->head_dim) {
		c->rot_dim = c->head_dim;
	}
	if (max_seq_override > 0U && max_seq_override < c->max_seq) {
		c->max_seq = max_seq_override;
	}

	c->q_dim = c->n_heads * c->head_dim;
	c->kv_dim = c->n_kv_heads * c->head_dim;

	if (!bind_gguf_tensor(g, "token_embd.weight", allow_prism_ext, &m->tok_emb)) {
		return -EINVAL;
	}
	c->vocab_size = m->tok_emb.n;
	c->argmax_limit = c->vocab_size;

	if (bind_gguf_tensor(g, "output.weight", allow_prism_ext, &m->lm_head)) {
		c->tied_embeddings = false;
	} else {
		m->lm_head = m->tok_emb;
		c->tied_embeddings = true;
	}

	(void)bind_gguf_tensor(g, "output_norm.weight", allow_prism_ext, &m->final_norm);
	(void)bind_gguf_tensor(g, "output_norm.bias", allow_prism_ext, &m->final_norm_bias);
	(void)bind_gguf_tensor(g, "rope_freqs.weight", allow_prism_ext, &m->rope_freqs);

	/* Architecture defaults for norm, RoPE, activation, scaling, and softcapping. */
	c->norm_kind = ZLLM_NORM_RMS;
	c->rope_kind = ZLLM_ROPE_NEOX;
	c->act_kind = ZLLM_ACT_SWIGLU;
	c->emb_scale = 1.0f;
	c->residual_scale = 1.0f;
	c->expert_weights_scale = gguf_arch_f32(g, a, "expert_weights_scale", 1.0f);
	c->norm_topk_prob = true;

	switch (c->arch) {
	case ZLLM_ARCH_LLAMA:
	case ZLLM_ARCH_MISTRAL:
		c->rope_kind = (strcmp(a, "qwen2") == 0) ? ZLLM_ROPE_NEOX : ZLLM_ROPE_INTERLEAVED;
		break;
	case ZLLM_ARCH_GEMMA:
		c->norm_kind = ZLLM_NORM_RMS_1PW;
		c->act_kind = ZLLM_ACT_GEGLU;
		c->emb_scale = sqrtf((float)c->dim);
		c->attn_softcap = gguf_arch_f32(g, a, "attn_logit_softcapping", 0.0f);
		c->final_softcap = gguf_arch_f32(g, a, "final_logit_softcapping", 0.0f);
		if (strcmp(a, "gemma3") == 0 && c->rope_theta_local == 0.0f) {
			c->rope_theta_local = 10000.0f;
			c->swa_period = 6U;
		}
		break;
	case ZLLM_ARCH_MINICPM: {
		float scale_emb = gguf_arch_f32(g, a, "scale_emb", 12.0f);
		float scale_depth = gguf_arch_f32(g, a, "scale_depth", 1.4f);

		c->emb_scale = scale_emb;
		c->residual_scale = scale_depth / sqrtf((float)c->n_layers);
		c->rope_kind = ZLLM_ROPE_INTERLEAVED;
		break;
	}
	case ZLLM_ARCH_PHI:
		if (strcmp(a, "phi2") == 0) {
			c->norm_kind = ZLLM_NORM_LAYERNORM;
			c->act_kind = ZLLM_ACT_GELU;
		}
		break;
	case ZLLM_ARCH_QWEN35:
	case ZLLM_ARCH_QWEN35_MOE:
		c->has_attn_out_gate = true;
		c->q_gate_interleaved = true;
		c->norm_kind = ZLLM_NORM_RMS_1PW;
		break;
	case ZLLM_ARCH_QWEN4:
		c->has_attn_out_gate = true;
		c->q_gate_interleaved = true;
		c->hc_streams = gguf_arch_u32(g, a, "hyper_connection.count", 4U);
		if (c->hc_streams == 0U || c->hc_streams > 8U) {
			return -EINVAL;
		}
		c->hc_low_rank = gguf_arch_u32(g, a, "hyper_connection.low_rank", c->dim / 4U);
		break;
	case ZLLM_ARCH_TERNARY:
		c->has_hadamard = gguf_arch_u32(g, a, "hadamard.enabled", 0U) != 0U;
		c->fwht_block = gguf_arch_u32(g, a, "hadamard.block_size",
					      ((c->dim % 1024U) == 0U) ? 1024U : c->dim);
		if (gguf_arch_u32(g, a, "ffn.relu2", 0U) != 0U) {
			c->act_kind = ZLLM_ACT_RELU2;
		}
		break;
	default:
		break;
	}

	/* DeltaNet geometry from GGUF metadata (Qwen3.5 / Qwen4). */
	c->lin_k_dim = gguf_arch_u32(g, a, "ssm.state_size", 0U);
	c->lin_v_dim = c->lin_k_dim;
	c->n_lin_k_heads = gguf_arch_u32(g, a, "ssm.group_count", 0U);
	c->n_lin_v_heads = gguf_arch_u32(g, a, "ssm.time_step_rank", c->n_lin_k_heads);
	c->conv_k = gguf_arch_u32(g, a, "ssm.conv_kernel", 4U);
	if (c->n_lin_k_heads > 0U && c->lin_k_dim > 0U) {
		c->conv_dim = 2U * c->n_lin_k_heads * c->lin_k_dim +
			      c->n_lin_v_heads * c->lin_v_dim;
	}

	/* Optional recurrent layer flags array (Qwen4 / Qwen3.5). */
	uint32_t rec_flags[128];
	char rec_key[96];

	(void)snprintf(rec_key, sizeof(rec_key), "%s.attention.recurrent_layers", a);
	uint32_t n_rec_flags = zllm_gguf_get_u32_array(g, rec_key, rec_flags, 128U);
	uint32_t full_interval = gguf_arch_u32(g, a, "full_attention_interval", 0U);

	/* Special token IDs. */
	c->bos_id = g->tok.has_bos ? g->tok.bos_id : 1U;
	c->eos_1 = g->tok.has_eos ? g->tok.eos_id : 2U;
	c->eos_2 = c->eos_1;
	c->pad_id = g->tok.has_pad ? g->tok.pad_id : 0U;
	c->add_bos = g->tok.add_bos;

	/* Qwen4 output Hyper-Connections. */
	if (c->hc_streams > 1U) {
		bind_hc_block(g, "output_hc.", allow_prism_ext, &m->out_hc);
		if (m->out_hc.down_inject.data && c->hc_low_rank == 0U) {
			c->hc_low_rank = m->out_hc.down_inject.n;
		}
	}

	m->layers = (struct zllm_layer *)zllm_arena_zalloc(
		ZLLM_ARENA_MODEL, (size_t)c->n_layers * sizeof(*m->layers), 64U);
	if (!m->layers) {
		return -ENOMEM;
	}

	uint32_t full_idx = 0U;
	uint32_t lin_idx = 0U;

	for (uint32_t l = 0U; l < c->n_layers; ++l) {
		struct zllm_layer *ld = &m->layers[l];
		bool is_deltanet = false;

		if (l < n_rec_flags) {
			is_deltanet = (rec_flags[l] != 0U);
		} else if (bind_gguf_layer_tensor(g, l, "ssm_conv1d.weight",
						  allow_prism_ext, &ld->ssm_conv1d)) {
			is_deltanet = true;
		} else if (full_interval > 1U) {
			is_deltanet = (((l + 1U) % full_interval) != 0U);
		}

		(void)bind_gguf_layer_tensor(g, l, "attn_norm.weight", allow_prism_ext, &ld->in_norm);
		(void)bind_gguf_layer_tensor(g, l, "attn_norm.bias", allow_prism_ext, &ld->in_norm_bias);
		if (!bind_gguf_layer_tensor(g, l, "ffn_norm.weight", allow_prism_ext, &ld->post_norm)) {
			(void)bind_gguf_layer_tensor(g, l, "post_attention_norm.weight",
						     allow_prism_ext, &ld->post_norm);
		}
		(void)bind_gguf_layer_tensor(g, l, "ffn_norm.bias", allow_prism_ext, &ld->post_norm_bias);
		(void)bind_gguf_layer_tensor(g, l, "attn_sub_norm.weight",
					     allow_prism_ext, &ld->attn_sub_norm);
		(void)bind_gguf_layer_tensor(g, l, "ffn_sub_norm.weight",
					     allow_prism_ext, &ld->ffn_sub_norm);

		if (c->hc_streams > 1U) {
			char hc_pre[64];

			(void)snprintf(hc_pre, sizeof(hc_pre), "blk.%u.attn_hc.", l);
			bind_hc_block(g, hc_pre, allow_prism_ext, &ld->hc_attn);
			(void)snprintf(hc_pre, sizeof(hc_pre), "blk.%u.ffn_hc.", l);
			bind_hc_block(g, hc_pre, allow_prism_ext, &ld->hc_ffn);
		}

		if (is_deltanet) {
			ld->kind = ZLLM_LAYER_DELTANET;
			ld->kv_idx = lin_idx++;

			if (!bind_gguf_layer_tensor(g, l, "attn_qkv.weight", allow_prism_ext, &ld->w_qkv)) {
				(void)bind_gguf_layer_tensor(g, l, "ssm_in.weight",
							     allow_prism_ext, &ld->w_qkv);
			}
			(void)bind_gguf_layer_tensor(g, l, "attn_gate.weight",
						     allow_prism_ext, &ld->w_qgate);
			if (!bind_gguf_layer_tensor(g, l, "ssm_out.weight", allow_prism_ext, &ld->w_out)) {
				(void)bind_gguf_layer_tensor(g, l, "attn_output.weight",
							     allow_prism_ext, &ld->w_out);
			}
			(void)bind_gguf_layer_tensor(g, l, "ssm_conv1d.weight",
						     allow_prism_ext, &ld->ssm_conv1d);
			/* GGUF stores ssm_conv1d with dims[0] == conv_k (channel-major). */
			ld->conv_channel_major = (ld->ssm_conv1d.k == c->conv_k &&
						  ld->ssm_conv1d.n == c->conv_dim);
			(void)bind_gguf_layer_tensor(g, l, "ssm_a", allow_prism_ext, &ld->ssm_a);
			if (!ld->ssm_a.data) {
				(void)bind_gguf_layer_tensor(g, l, "ssm_a.weight",
							     allow_prism_ext, &ld->ssm_a);
			}
			/* Check whether ssm_a already stores negative -exp(A_log) values. */
			if (ld->ssm_a.data && ld->ssm_a.wtype == ZLLM_WTYPE_F32) {
				float a0 = ((const float *)ld->ssm_a.data)[0];

				ld->ssm_a_is_log = (a0 > 0.0f);
			}
			(void)bind_gguf_layer_tensor(g, l, "ssm_dt.bias", allow_prism_ext, &ld->ssm_dt_bias);
			(void)bind_gguf_layer_tensor(g, l, "ssm_norm.weight", allow_prism_ext, &ld->ssm_norm);
			(void)bind_gguf_layer_tensor(g, l, "ssm_beta.weight", allow_prism_ext, &ld->ssm_beta);
			(void)bind_gguf_layer_tensor(g, l, "ssm_alpha.weight", allow_prism_ext, &ld->ssm_alpha);
		} else {
			ld->kind = ZLLM_LAYER_FULL_ATTN;
			ld->kv_idx = full_idx++;

			if (!bind_gguf_layer_tensor(g, l, "attn_q.weight", allow_prism_ext, &ld->w_qkv)) {
				(void)bind_gguf_layer_tensor(g, l, "attn_qkv.weight",
							     allow_prism_ext, &ld->w_qkv);
			}
			(void)bind_gguf_layer_tensor(g, l, "attn_k.weight", allow_prism_ext, &ld->w_k);
			(void)bind_gguf_layer_tensor(g, l, "attn_v.weight", allow_prism_ext, &ld->w_v);
			(void)bind_gguf_layer_tensor(g, l, "attn_q.bias", allow_prism_ext, &ld->b_q);
			(void)bind_gguf_layer_tensor(g, l, "attn_k.bias", allow_prism_ext, &ld->b_k);
			(void)bind_gguf_layer_tensor(g, l, "attn_v.bias", allow_prism_ext, &ld->b_v);
			(void)bind_gguf_layer_tensor(g, l, "attn_output.weight", allow_prism_ext, &ld->w_out);
			(void)bind_gguf_layer_tensor(g, l, "attn_output.bias", allow_prism_ext, &ld->b_o);
			if (bind_gguf_layer_tensor(g, l, "attn_q_norm.weight",
						   allow_prism_ext, &ld->q_norm) &&
			    bind_gguf_layer_tensor(g, l, "attn_k_norm.weight",
						   allow_prism_ext, &ld->k_norm)) {
				c->has_qk_norm = true;
			}
		}

		/* Sparse MoE or Dense FFN. */
		if (c->n_experts > 0U &&
		    bind_gguf_layer_tensor(g, l, "ffn_gate_inp.weight",
					   allow_prism_ext, &ld->moe_router)) {
			ld->is_moe = true;
			(void)bind_gguf_layer_tensor(g, l, "ffn_gate_inp_shexp.weight",
						     allow_prism_ext, &ld->moe_router_sh);
			(void)bind_gguf_layer_tensor(g, l, "ffn_gate_exps.weight",
						     allow_prism_ext, &ld->moe_gate_exps);
			(void)bind_gguf_layer_tensor(g, l, "ffn_up_exps.weight",
						     allow_prism_ext, &ld->moe_up_exps);
			(void)bind_gguf_layer_tensor(g, l, "ffn_down_exps.weight",
						     allow_prism_ext, &ld->moe_down_exps);
			(void)bind_gguf_layer_tensor(g, l, "ffn_gate_shexp.weight",
						     allow_prism_ext, &ld->moe_sh_gate);
			(void)bind_gguf_layer_tensor(g, l, "ffn_up_shexp.weight",
						     allow_prism_ext, &ld->moe_sh_up);
			(void)bind_gguf_layer_tensor(g, l, "ffn_down_shexp.weight",
						     allow_prism_ext, &ld->moe_sh_down);
		} else {
			if (bind_gguf_layer_tensor(g, l, "ffn_gate.weight",
						   allow_prism_ext, &ld->w_gate_up)) {
				(void)bind_gguf_layer_tensor(g, l, "ffn_up.weight",
							     allow_prism_ext, &ld->w_up);
			} else {
				/* Fused gate_up (Phi-3) or non-gated MLP (Phi-2). */
				(void)bind_gguf_layer_tensor(g, l, "ffn_up.weight",
							     allow_prism_ext, &ld->w_gate_up);
			}
			(void)bind_gguf_layer_tensor(g, l, "ffn_up.bias", allow_prism_ext, &ld->b_up);
			(void)bind_gguf_layer_tensor(g, l, "ffn_down.weight", allow_prism_ext, &ld->w_down);
			(void)bind_gguf_layer_tensor(g, l, "ffn_down.bias", allow_prism_ext, &ld->b_down);
		}
	}

	c->n_full_layers = full_idx;
	c->n_lin_layers = lin_idx;

	/* Optional Qwen4 Layer-1 PLE binding. */
	if (c->arch == ZLLM_ARCH_QWEN4) {
		uint32_t ple_layers[4];
		char ple_key[96];

		(void)snprintf(ple_key, sizeof(ple_key), "%s.ple.layers", a);
		uint32_t n_pl = zllm_gguf_get_u32_array(g, ple_key, ple_layers, 4U);

		if (n_pl > 0U) {
			m->ple.enabled = true;
			m->ple.layer_idx = ple_layers[0];
			m->ple.ngram_size = gguf_arch_u32(g, a, "ple.ngram_size", 3U);
			m->ple.heads_per_ngram = gguf_arch_u32(g, a, "ple.heads_per_ngram", 2U);
			m->ple.n_heads = (m->ple.ngram_size >= 2U)
					 ? ((m->ple.ngram_size - 1U) * m->ple.heads_per_ngram)
					 : 1U;
			if (m->ple.n_heads > 16U) {
				m->ple.n_heads = 16U;
			}
			m->ple.eos_token_id = gguf_arch_u32(g, a, "ple.eos_token_id", c->eos_1);
			(void)snprintf(ple_key, sizeof(ple_key), "%s.ple.layer_multipliers", a);
			(void)zllm_gguf_get_u64_array(g, ple_key, m->ple.multipliers, 4U);
			(void)snprintf(ple_key, sizeof(ple_key), "%s.ple.head_offsets", a);
			(void)zllm_gguf_get_u64_array(g, ple_key, m->ple.head_offsets, 16U);
			(void)snprintf(ple_key, sizeof(ple_key), "%s.ple.head_vocab_sizes", a);
			(void)zllm_gguf_get_u64_array(g, ple_key, m->ple.head_vocabs, 16U);

			(void)bind_gguf_layer_tensor(g, m->ple.layer_idx, "ple_key.weight",
						     allow_prism_ext, &m->ple.ple_key);
			(void)bind_gguf_layer_tensor(g, m->ple.layer_idx, "ple_value.weight",
						     allow_prism_ext, &m->ple.ple_val);
			(void)bind_gguf_layer_tensor(g, m->ple.layer_idx, "ple_norm_key.weight",
						     allow_prism_ext, &m->ple.norm_key);
			(void)bind_gguf_layer_tensor(g, m->ple.layer_idx, "ple_norm_query.weight",
						     allow_prism_ext, &m->ple.norm_query);

			if (ple_base && ple_bytes > 24U &&
			    zllm_gguf_open_mem(ple_base, ple_bytes, &m->ple_gguf) == 0) {
				m->has_ple_gguf = true;
				(void)bind_gguf_tensor(&m->ple_gguf, "per_layer_token_embd.weight",
						       allow_prism_ext, &m->ple.table);
			} else {
				(void)bind_gguf_tensor(g, "per_layer_token_embd.weight",
						       allow_prism_ext, &m->ple.table);
			}
			if (m->ple.table.data) {
				m->ple.head_dim = m->ple.table.k;
			}
		}
	}

	m->base = (const uint8_t *)base;
	m->byte_size = max_bytes;
	return 0;
}

int zllm_model_load_ex(const void *base, size_t max_bytes,
		       const void *ple_base, size_t ple_bytes,
		       uint32_t max_seq_override, struct zllm_model *out)
{
	if (!base || !out || max_bytes < 16U) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));

	int rc = zllm_arena_init_default();

	if (rc != 0) {
		return rc;
	}

	enum zllm_model_format fmt = zllm_model_detect_format(base, max_bytes);

	switch (fmt) {
	case ZLLM_MODEL_FMT_ASMBIN_V1:
	case ZLLM_MODEL_FMT_ASMBIN_V2:
	case ZLLM_MODEL_FMT_ASMBIN_V4:
		return load_asmbin_v124((const uint8_t *)base, max_bytes, fmt,
					max_seq_override, out);
	case ZLLM_MODEL_FMT_ASMBIN_V3:
		return load_asmbin_v3((const uint8_t *)base, max_bytes,
				      max_seq_override, out);
	case ZLLM_MODEL_FMT_GGUF_V2:
	case ZLLM_MODEL_FMT_GGUF_V3:
		return load_gguf_model(base, max_bytes, ple_base, ple_bytes,
				       max_seq_override, out);
	default:
		return -EINVAL;
	}
}

int zllm_model_load(const void *base, size_t max_bytes, struct zllm_model *out)
{
	return zllm_model_load_ex(base, max_bytes, NULL, 0U, 0U, out);
}

void zllm_model_dump_info(const struct zllm_model *m, const struct shell *sh)
{
	if (!m) {
		return;
	}
	const struct zllm_model_config *c = &m->cfg;

	model_log(sh, "[zllm-model] name=%s fmt=%s arch=%s (%s)",
		  c->model_name, zllm_model_format_name(c->fmt),
		  zllm_arch_name(c->arch), c->arch_name);
	model_log(sh, "[zllm-model] dim=%u hidden=%u layers=%u (full=%u lin=%u) heads=%u/%u hd=%u rot=%u",
		  c->dim, c->hidden_dim, c->n_layers, c->n_full_layers, c->n_lin_layers,
		  c->n_heads, c->n_kv_heads, c->head_dim, c->rot_dim);
	model_log(sh, "[zllm-model] vocab=%u (argmax=%u) max_seq=%u emb_wtype=%s head_wtype=%s tied=%u",
		  c->vocab_size, c->argmax_limit, c->max_seq,
		  zllm_wtype_name(m->tok_emb.wtype), zllm_wtype_name(m->lm_head.wtype),
		  c->tied_embeddings ? 1U : 0U);
	model_log(sh, "[zllm-model] norm=%u rope=%u act=%u eps=%.1e theta=%.1f qk_norm=%u gate=%u",
		  (unsigned)c->norm_kind, (unsigned)c->rope_kind, (unsigned)c->act_kind,
		  (double)c->rms_eps, (double)c->rope_theta,
		  c->has_qk_norm ? 1U : 0U, c->has_attn_out_gate ? 1U : 0U);
	if (c->n_experts > 0U) {
		model_log(sh, "[zllm-model] moe: experts=%u topk=%u exp_ff=%u",
			  c->n_experts, c->n_experts_used, c->expert_ff_dim);
	}
	if (c->hc_streams > 1U) {
		model_log(sh, "[zllm-model] qwen4: hc_streams=%u hc_lr=%u ple=%u",
			  c->hc_streams, c->hc_low_rank, m->ple.enabled ? 1U : 0U);
	}
	if (c->has_hadamard) {
		model_log(sh, "[zllm-model] ternary: fwht_block=%u signs=%s",
			  c->fwht_block, c->signs_dim ? "yes" : "none");
	}
}
