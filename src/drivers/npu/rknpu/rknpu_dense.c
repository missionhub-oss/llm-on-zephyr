/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/util.h>
#include "llm_engine.h"
#include "rknpu_attn.h"
#include "rknpu_dense.h"
#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"
#include "rknpu_int8.h"
#include "rknpu_runtime.h"
#include "rknpu_trace.h"
#include "rknpu_w4a8.h"

#define DENSE_MAX_MATRICES (4U * RKNPU_MAX_LAYERS + 1U)

enum dense_entry_kind {
	ENTRY_NONE      = 0,
	ENTRY_W4A8      = 1,
	ENTRY_W8A8      = 2,
	ENTRY_Q8_EXACT  = 3,
};

struct dense_entry {
	const uint8_t *src;
	uint32_t k;
	uint32_t n;
	enum rknpu_layer_op op;
	enum dense_entry_kind kind;
	union {
		struct rknpu_w4a8_matrix w4;
		struct rknpu_w8a8_matrix w8;
		struct {
			int8_t *dst;
			uint16_t *scales;
		} q8;
	} u;
};

static struct dense_entry g_entries[DENSE_MAX_MATRICES];
static uint32_t g_n_entries;
static uint32_t g_last_idx;

static uint8_t *g_storage;
static uint64_t g_capacity;
static uint8_t *g_scratch;
static uint64_t g_scratch_bytes;
static uint8_t *g_w8_scratch;
static uint64_t g_w8_scratch_bytes;
static const uint8_t *g_model;

static float *g_a_stage;
static uint32_t g_a_stage_floats;

static bool g_packed;
static enum rknpu_dense_mode g_mode = RKNPU_DENSE_W4A8_MIXED;
static uint64_t g_pack_us;
static uint64_t g_packed_bytes;
static uint8_t *g_baked_base;
static size_t g_baked_bytes;
static uint32_t g_baked_core_mask;

static struct rknpu_attn_kv g_attn_kv;
static struct rknpu_attn_workspace g_attn_ws;
static bool g_attn_ready;
static uint64_t g_attn_offset;

static inline uint64_t align64_u64(uint64_t v)
{
	return (v + 63ULL) & ~63ULL;
}

const char *rknpu_dense_mode_name(enum rknpu_dense_mode mode)
{
	switch (mode) {
	case RKNPU_DENSE_W4A8_MIXED:
		return "w4a8-mix";
	case RKNPU_DENSE_W4A8:
		return "w4a8";
	case RKNPU_DENSE_W4A8_CERT:
		return "w4a8-cert";
	case RKNPU_DENSE_W8A8:
		return "w8a8";
	case RKNPU_DENSE_Q8_EXACT:
		return "q8";
	case RKNPU_DENSE_W4A8_HQ:
		return "w4a8-hq";
	default:
		return "unknown";
	}
}

static inline bool is_hq_w8_ffn_layer(uint32_t layer, uint32_t n_layers)
{
	return (layer < 4U) || (n_layers >= 4U && layer >= n_layers - 4U);
}

bool rknpu_dense_mode_wants_f32(enum rknpu_dense_mode mode)
{
	return mode != RKNPU_DENSE_Q8_EXACT;
}

bool rknpu_dense_mode_has_ffn(enum rknpu_dense_mode mode)
{
	return mode == RKNPU_DENSE_W4A8_MIXED ||
	       mode == RKNPU_DENSE_W4A8 ||
	       mode == RKNPU_DENSE_W4A8_CERT;
}

bool rknpu_dense_mode_has_ffn_layer_m(enum rknpu_dense_mode mode, uint32_t layer, uint32_t m)
{
	if (mode == RKNPU_DENSE_W8A8) {
		return rknpu_dpu_should_use_w8_silu(m);
	}
	if (mode == RKNPU_DENSE_W4A8_HQ) {
		if (is_hq_w8_ffn_layer(layer, g_llm.n_layers)) {
			return rknpu_dpu_should_use_w8_silu(m);
		}
		return true;
	}
	return rknpu_dense_mode_has_ffn(mode);
}

bool rknpu_dense_mode_has_ffn_layer(enum rknpu_dense_mode mode, uint32_t layer)
{
	return rknpu_dense_mode_has_ffn_layer_m(mode, layer, 1U);
}

bool rknpu_dense_mode_has_lmhead_argmax(enum rknpu_dense_mode mode)
{
	return mode != RKNPU_DENSE_Q8_EXACT;
}

void rknpu_dense_invalidate(void)
{
	g_n_entries = 0U;
	g_last_idx = 0U;
	g_packed = false;
	g_pack_us = 0U;
	g_packed_bytes = 0U;
	g_baked_base = NULL;
	g_baked_bytes = 0U;
	g_baked_core_mask = 0U;
	g_w8_scratch = NULL;
	g_w8_scratch_bytes = 0U;
	g_attn_ready = false;
	g_attn_offset = 0U;
	memset(&g_attn_kv, 0, sizeof(g_attn_kv));
	memset(&g_attn_ws, 0, sizeof(g_attn_ws));
}

void rknpu_dense_attach(void *base, uint64_t bytes, void *scratch, uint64_t scratch_bytes)
{
	rknpu_dense_invalidate();
	g_storage = base;
	g_capacity = bytes;
	g_scratch = scratch;
	g_scratch_bytes = scratch_bytes;
	g_model = g_llm.model_base;
	g_a_stage = NULL;
	g_a_stage_floats = 0U;
}

bool rknpu_dense_ready(void)
{
	uintptr_t s_addr = (uintptr_t)g_storage;
	uintptr_t w_addr = (uintptr_t)g_scratch;

	if (!g_storage || !g_scratch || !g_model || g_model != g_llm.model_base ||
	    !g_llm.fp16_scales || g_capacity == 0U || g_scratch_bytes < RKNPU_W4A8_MIN_WORKSPACE) {
		return false;
	}
	if ((s_addr & 63U) != 0U || (w_addr & 63U) != 0U ||
	    s_addr > (uintptr_t)UINT32_MAX || w_addr > (uintptr_t)UINT32_MAX) {
		return false;
	}
	if (g_capacity > (uint64_t)UINT32_MAX + 1ULL - s_addr ||
	    g_scratch_bytes > (uint64_t)UINT32_MAX + 1ULL - w_addr) {
		return false;
	}
	return true;
}

bool rknpu_dense_is_packed(enum rknpu_dense_mode mode)
{
	return g_packed && g_mode == mode && g_model == g_llm.model_base && g_n_entries > 0U;
}

enum rknpu_dense_mode rknpu_dense_current_mode(void)
{
	return g_mode;
}

uint64_t rknpu_dense_pack_us(void)
{
	return g_pack_us;
}

uint64_t rknpu_dense_packed_bytes(void)
{
	return g_packed_bytes;
}

struct q8_pack_job {
	const uint8_t *src;
	int8_t *dst;
	uint16_t *scales;
	uint32_t k;
	uint32_t n;
};

static void pack_q8_rows(void *arg, uint32_t tid, uint32_t nt)
{
	const struct q8_pack_job *job = arg;
	uint32_t k = job->k, n = job->n;
	uint32_t first = (n / 32U * tid / nt) * 32U;
	uint32_t end = (n / 32U * (tid + 1U) / nt) * 32U;
	size_t stride = k + k / 16U;

	for (uint32_t i = first; i < end; i += 32U) {
		const uint8_t *rows = job->src + (size_t)i * stride;

		for (uint32_t p = 0; p < k / 64U; p++) {
			int8_t *tile = job->dst + ((size_t)p * n + i) * 64U;
			uint16_t *scales = job->scales + (size_t)p * 2U * n + i;

			for (uint32_t r = 0; r < 32U; r++) {
				const uint8_t *row = rows + (size_t)r * stride;
				const uint8_t *src = row + (size_t)p * 64U;

				memcpy(tile + (size_t)r * 32U, src, 32U);
				memcpy(tile + (size_t)(32U + r) * 32U, src + 32U, 32U);
				memcpy(scales + r, row + k + (size_t)p * 4U, 2U);
				memcpy(scales + n + r, row + k + (size_t)p * 4U + 2U, 2U);
			}
		}
	}
}

struct model_matrix_spec {
	const uint8_t *src;
	uint32_t k;
	uint32_t n;
	uint32_t layer;
	enum rknpu_layer_op op;
};

static uint32_t collect_model_matrices(struct model_matrix_spec *specs, uint32_t max_specs)
{
	const uint8_t *base = g_llm.model_base;
	uint64_t dim_stride = (uint64_t)g_llm.dim + (g_llm.dim >> g_llm.scale_shift);
	uint64_t qdim_stride = (uint64_t)g_llm.q_dim + (g_llm.q_dim >> g_llm.scale_shift);
	uint32_t qkv_dim = g_llm.q_dim + 2U * g_llm.kv_dim;
	uint32_t count = 0U;

	if (4U * g_llm.n_layers + 1U > max_specs) {
		return 0U;
	}

	for (uint32_t l = 0; l < g_llm.n_layers; ++l) {
		const float *norms = (const float *)(g_llm.layers_ptr + l * g_llm.layer_stride);
		const float *post_norm = norms + g_llm.dim + 2U * g_llm.head_dim;
		uint64_t off = align64_u64((uint64_t)((const uint8_t *)(post_norm + g_llm.dim) - base));
		const uint8_t *w_qkv = base + off;

		off = align64_u64(off + (uint64_t)g_llm.q_dim * dim_stride);
		off = align64_u64(off + (uint64_t)g_llm.kv_dim * dim_stride);
		off = align64_u64(off + (uint64_t)g_llm.kv_dim * dim_stride);
		const uint8_t *w_o = base + off;

		off = align64_u64(off + (uint64_t)g_llm.dim * qdim_stride);
		const uint8_t *w_gate_up = base + off;

		off = align64_u64(off + (uint64_t)g_llm.hidden_dim * dim_stride);
		off = align64_u64(off + (uint64_t)g_llm.hidden_dim * dim_stride);
		const uint8_t *w_down = base + off;

		specs[count++] = (struct model_matrix_spec){
			.src = w_qkv, .k = g_llm.dim, .n = qkv_dim,
			.layer = l, .op = RKNPU_OP_QKV,
		};
		specs[count++] = (struct model_matrix_spec){
			.src = w_o, .k = g_llm.q_dim, .n = g_llm.dim,
			.layer = l, .op = RKNPU_OP_OPROJ,
		};
		specs[count++] = (struct model_matrix_spec){
			.src = w_gate_up, .k = g_llm.dim, .n = 2U * g_llm.hidden_dim,
			.layer = l, .op = RKNPU_OP_FFN,
		};
		specs[count++] = (struct model_matrix_spec){
			.src = w_down, .k = g_llm.hidden_dim, .n = g_llm.dim,
			.layer = l, .op = RKNPU_OP_FFN,
		};
	}

	specs[count++] = (struct model_matrix_spec){
		.src = g_llm.emb_ptr, .k = g_llm.dim, .n = g_llm.vocab_size,
		.layer = g_llm.n_layers, .op = RKNPU_OP_LMHEAD,
	};
	return count;
}


static int bake_entries_into(uint32_t first_idx, uint32_t count, uint32_t core_mask,
			     uint8_t *cmd_base, size_t cmd_cap, size_t *used_out)
{
	size_t total_need = 0U;

	for (uint32_t i = first_idx; i < first_idx + count; ++i) {
		const struct dense_entry *e = &g_entries[i];
		uint32_t m_mask = (e->op == RKNPU_OP_LMHEAD)
				  ? RKNPU_W4A8_BAKED_MASK_HEAD
				  : RKNPU_W4A8_BAKED_MASK_ALL;
		size_t need = 0U;

		if (e->kind == ENTRY_W4A8) {
			need = rknpu_w4a8_bake_bytes(&e->u.w4, core_mask, m_mask);
		} else if (e->kind == ENTRY_W8A8) {
			need = rknpu_w8a8_bake_bytes(&e->u.w8, core_mask, m_mask);
		}
		total_need += ROUND_UP(need, 64U);
	}

	if (total_need == 0U) {
		if (used_out) {
			*used_out = 0U;
		}
		return 0;
	}
	if (total_need > cmd_cap) {
		return -ENOMEM;
	}

	size_t off = 0U;

	for (uint32_t i = first_idx; i < first_idx + count; ++i) {
		struct dense_entry *e = &g_entries[i];
		uint32_t m_mask = (e->op == RKNPU_OP_LMHEAD)
				  ? RKNPU_W4A8_BAKED_MASK_HEAD
				  : RKNPU_W4A8_BAKED_MASK_ALL;
		size_t used = 0U;
		int rc = 0;

		if (e->kind == ENTRY_W4A8) {
			rc = rknpu_w4a8_bake_chains(&e->u.w4, core_mask, m_mask,
						    cmd_base + off, cmd_cap - off, &used);
		} else if (e->kind == ENTRY_W8A8) {
			rc = rknpu_w8a8_bake_chains(&e->u.w8, core_mask, m_mask,
						    cmd_base + off, cmd_cap - off, &used);
		}
		if (rc != 0) {
			return rc;
		}
		off += ROUND_UP(used, 64U);
	}

	if (off > 0U) {
		int rc = rknpu_cache_clean((uint32_t)(uintptr_t)cmd_base, off);

		if (rc != 0) {
			return rc;
		}
	}
	if (used_out) {
		*used_out = off;
	}
	return 0;
}

static void init_dense_attn(uint64_t used_cursor)
{
	size_t kv_bytes = rknpu_attn_kv_bytes(g_llm.n_layers, g_llm.n_kv_heads,
					      g_llm.head_dim, g_llm.max_seq);
	size_t ws_bytes = rknpu_attn_workspace_bytes(g_llm.n_heads, g_llm.n_kv_heads,
						     g_llm.head_dim, g_llm.max_seq,
						     PREFILL_BATCH);

	if (kv_bytes == 0U || ws_bytes == 0U) {
		g_attn_ready = false;
		return;
	}
	uint64_t kv_aligned = align64_u64((uint64_t)kv_bytes);
	uint64_t ws_aligned = align64_u64((uint64_t)ws_bytes);
	uint64_t attn_total = kv_aligned + ws_aligned;

	if (used_cursor + attn_total > g_capacity) {
		printf("[rknpu] attn FP16 KV+ws (%.1f MiB) exceeds remaining arena (%.1f MiB); "
		       "using FP32 CPU KV cache\n",
		       (double)attn_total / (1024.0 * 1024.0),
		       (double)(g_capacity > used_cursor ? g_capacity - used_cursor : 0ULL) /
			       (1024.0 * 1024.0));
		g_attn_ready = false;
		return;
	}

	uint64_t attn_off = ROUND_DOWN(g_capacity - attn_total, 64ULL);
	int rc = rknpu_attn_kv_init(&g_attn_kv, g_storage + attn_off, (size_t)kv_aligned,
				    g_llm.n_layers, g_llm.n_kv_heads, g_llm.head_dim,
				    g_llm.max_seq);
	if (rc == 0) {
		rc = rknpu_attn_workspace_init(&g_attn_ws, g_storage + attn_off + kv_aligned,
					       (size_t)ws_aligned, g_llm.n_heads,
					       g_llm.n_kv_heads, g_llm.head_dim,
					       g_llm.max_seq, PREFILL_BATCH);
	}
	if (rc != 0) {
		printf("[rknpu] attn FP16 KV/ws init failed (%d); using FP32 CPU KV cache\n", rc);
		memset(&g_attn_kv, 0, sizeof(g_attn_kv));
		memset(&g_attn_ws, 0, sizeof(g_attn_ws));
		g_attn_ready = false;
		return;
	}

	g_attn_offset = attn_off;
	g_attn_ready = true;
	printf("[rknpu] attn FP16 KV=%.1f MiB + ws=%.2f MiB initialized (max_seq=%u, max_m=%u)\n",
	       (double)kv_bytes / (1024.0 * 1024.0),
	       (double)ws_bytes / (1024.0 * 1024.0),
	       g_llm.max_seq, g_attn_ws.max_m);
}

int rknpu_dense_prepare(enum rknpu_dense_mode mode, uint32_t core_mask)
{
	if (!rknpu_dense_ready()) {
		return -ENODEV;
	}
	if ((unsigned int)mode > RKNPU_DENSE_W4A8_HQ) {
		return -EINVAL;
	}
	int rc = rknpu_device_init();

	if (rc != 0) {
		return rc;
	}
	rc = rknpu_w4a8_workspace_attach(g_scratch, (size_t)g_scratch_bytes);
	if (rc != 0) {
		return rc;
	}

	if (rknpu_dense_is_packed(mode)) {
		rc = rknpu_w8a8_workspace_attach(g_w8_scratch ? g_w8_scratch : g_scratch,
						 (size_t)(g_w8_scratch ? g_w8_scratch_bytes
								       : g_scratch_bytes));
		if (rc != 0) {
			return rc;
		}
		if (mode != RKNPU_DENSE_Q8_EXACT && g_baked_base != NULL &&
		    g_baked_core_mask != core_mask) {
			uint64_t bake_limit = g_attn_ready ? g_attn_offset : g_capacity;
			uint64_t baked_off = (uint64_t)(g_baked_base - g_storage);
			size_t avail = (bake_limit > baked_off)
					       ? (size_t)(bake_limit - baked_off) : 0U;
			size_t used = 0U;

			if (bake_entries_into(0U, g_n_entries, core_mask, g_baked_base, avail,
					      &used) == 0) {
				g_baked_bytes = used;
				g_baked_core_mask = core_mask;
				g_packed_bytes = baked_off + align64_u64(used);
			}
		}
		if (!g_attn_ready && mode != RKNPU_DENSE_Q8_EXACT) {
			init_dense_attn(g_packed_bytes);
		}
		return 0;
	}

	rknpu_dense_invalidate();
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	/* NPU dense cache may share the post-scratch region with CPU W4 weights. */
	g_llm.w4_ready = false;
#endif

	static struct model_matrix_spec specs[DENSE_MAX_MATRICES];
	uint32_t n_specs = collect_model_matrices(specs, DENSE_MAX_MATRICES);

	if (n_specs == 0U) {
		return -ENOSPC;
	}

	uint64_t t0 = k_cycle_get_64();
	uint64_t cursor = 0U;
	uint64_t dcomp_raw_bytes = 0ULL;
	uint64_t dcomp_weight_bytes = 0ULL;

	/* Stage strided prefill inputs in contiguous FP32 rows. */
	uint32_t max_k = MAX(g_llm.hidden_dim, MAX(g_llm.q_dim, g_llm.dim));
	uint64_t a_stage_bytes = align64_u64((uint64_t)PREFILL_BATCH * max_k * sizeof(float));

	if (a_stage_bytes > g_capacity) {
		return -ENOMEM;
	}
	g_a_stage = (float *)(g_storage + cursor);
	g_a_stage_floats = PREFILL_BATCH * max_k;
	cursor += a_stage_bytes;

	/*
	 * Hybrid modes execute W4A8 and W8A8 layers alternately without pre-submit
	 * output invalidations, so give W8A8 a strictly disjoint DMA workspace.
	 */
	if (mode == RKNPU_DENSE_W4A8_HQ || mode == RKNPU_DENSE_W4A8_MIXED) {
		uint64_t w8_ws_bytes = align64_u64(g_scratch_bytes);

		if (cursor + w8_ws_bytes > g_capacity) {
			rknpu_dense_invalidate();
			return -ENOMEM;
		}
		g_w8_scratch = g_storage + cursor;
		g_w8_scratch_bytes = w8_ws_bytes;
		cursor += w8_ws_bytes;
		rc = rknpu_w8a8_workspace_attach(g_w8_scratch, (size_t)g_w8_scratch_bytes);
	} else {
		g_w8_scratch = NULL;
		g_w8_scratch_bytes = 0U;
		rc = rknpu_w8a8_workspace_attach(g_scratch, (size_t)g_scratch_bytes);
	}
	if (rc != 0) {
		rknpu_dense_invalidate();
		return rc;
	}

	memset(g_entries, 0, sizeof(g_entries));

	for (uint32_t i = 0; i < n_specs; ++i) {
		const struct model_matrix_spec *sp = &specs[i];
		struct dense_entry *e = &g_entries[i];
		bool is_lmhead = (sp->op == RKNPU_OP_LMHEAD);

		e->src = sp->src;
		e->k = sp->k;
		e->n = sp->n;
		e->op = sp->op;

		bool hq_w8 = (mode == RKNPU_DENSE_W4A8_HQ && !is_lmhead &&
			      (sp->op == RKNPU_OP_QKV || sp->op == RKNPU_OP_OPROJ ||
			       is_hq_w8_ffn_layer(sp->layer, g_llm.n_layers)));

		if ((mode == RKNPU_DENSE_W4A8_CERT || mode == RKNPU_DENSE_W4A8_HQ) && is_lmhead) {
			size_t need = rknpu_w4a8_cert_packed_bytes(sp->k, sp->n);

			if (need == 0U || cursor + align64_u64(need) > g_capacity) {
				rknpu_dense_invalidate();
				return -ENOMEM;
			}
			rc = rknpu_w4a8_pack_cert_head(sp->src, sp->k, sp->n,
						       g_storage + cursor, need, &e->u.w4);
			if (rc != 0) {
				rknpu_dense_invalidate();
				return rc;
			}
			e->kind = ENTRY_W4A8;
			cursor += align64_u64(need);
		} else if (mode == RKNPU_DENSE_W8A8 ||
			   (mode == RKNPU_DENSE_W4A8_MIXED && is_lmhead) || hq_w8) {
			size_t need = rknpu_w8a8_packed_bytes_ex(sp->k, sp->n, true);

			if (need == 0U || cursor + align64_u64(need) > g_capacity) {
				rknpu_dense_invalidate();
				return -ENOMEM;
			}
			rc = rknpu_w8a8_pack_from_q8_ex(sp->src, sp->k, sp->n,
							g_storage + cursor, need, true, &e->u.w8);
			if (rc != 0) {
				rknpu_dense_invalidate();
				return rc;
			}
			e->kind = ENTRY_W8A8;
			dcomp_raw_bytes += (uint64_t)sp->k * sp->n;
			dcomp_weight_bytes += e->u.w8.weight_bytes;
			cursor += align64_u64(e->u.w8.total_bytes);
		} else if (mode == RKNPU_DENSE_W4A8 || mode == RKNPU_DENSE_W4A8_MIXED ||
			   mode == RKNPU_DENSE_W4A8_CERT || mode == RKNPU_DENSE_W4A8_HQ) {
			size_t need = rknpu_w4a8_packed_bytes(sp->k, sp->n);

			if (need == 0U || cursor + align64_u64(need) > g_capacity) {
				rknpu_dense_invalidate();
				return -ENOMEM;
			}
			rc = rknpu_w4a8_pack_from_q8(sp->src, sp->k, sp->n,
						     g_storage + cursor, need, &e->u.w4);
			if (rc != 0) {
				rknpu_dense_invalidate();
				return rc;
			}
			e->kind = ENTRY_W4A8;
			cursor += align64_u64(need);
		} else {
			/* RKNPU_DENSE_Q8_EXACT: pack block-32 CNA layout once at activation. */
			uint64_t elems = (uint64_t)sp->n * sp->k;
			uint64_t bytes = elems + elems / 16ULL;

			if (cursor + align64_u64(bytes) > g_capacity) {
				rknpu_dense_invalidate();
				return -ENOMEM;
			}
			struct q8_pack_job job = {
				.src = sp->src,
				.dst = (int8_t *)(g_storage + cursor),
				.scales = (uint16_t *)(g_storage + cursor + elems),
				.k = sp->k,
				.n = sp->n,
			};
			tp_run_parallel(pack_q8_rows, &job);
			rc = rknpu_cache_clean((uint32_t)(uintptr_t)job.dst, (size_t)elems);
			if (rc != 0) {
				rknpu_dense_invalidate();
				return rc;
			}
			e->u.q8.dst = job.dst;
			e->u.q8.scales = job.scales;
			e->kind = ENTRY_Q8_EXACT;
			cursor += align64_u64(bytes);
		}
	}

	g_n_entries = n_specs;

	size_t baked_bytes = 0U;

	if (mode != RKNPU_DENSE_Q8_EXACT) {
		g_baked_base = g_storage + cursor;
		rc = bake_entries_into(0U, g_n_entries, core_mask, g_baked_base,
				       (size_t)(g_capacity - cursor), &baked_bytes);
		if (rc != 0) {
			rknpu_dense_invalidate();
			return rc;
		}
		g_baked_bytes = baked_bytes;
		g_baked_core_mask = core_mask;
		cursor += align64_u64(baked_bytes);
	}

	g_mode = mode;
	g_packed = true;
	g_pack_us = k_cyc_to_us_floor64(k_cycle_get_64() - t0);
	g_packed_bytes = cursor;
	printf("[rknpu] packed %u matrices (%s) in %.1f ms (%.1f MiB / %llu MiB, baked=%.2f MiB)\n",
	       g_n_entries, rknpu_dense_mode_name(mode),
	       (double)g_pack_us / 1000.0,
	       (double)g_packed_bytes / (1024.0 * 1024.0),
	       (unsigned long long)(g_capacity >> 20),
	       (double)baked_bytes / (1024.0 * 1024.0));
	if (dcomp_raw_bytes > 0ULL) {
		double raw_mb = (double)dcomp_raw_bytes / (1024.0 * 1024.0);
		double cmp_mb = (double)dcomp_weight_bytes / (1024.0 * 1024.0);
		double ratio = 100.0 * (double)dcomp_weight_bytes / (double)dcomp_raw_bytes;
		double bpw = 8.0 * (double)dcomp_weight_bytes / (double)dcomp_raw_bytes;

		printf("[rknpu] DCOMP weights: %.2f MiB -> %.2f MiB (ratio=%.1f%%, saved=%.2f MiB, %.2f bpw)\n",
		       raw_mb, cmp_mb, ratio, raw_mb - cmp_mb, bpw);
	}
	if (mode != RKNPU_DENSE_Q8_EXACT) {
		(void)rknpu_dpu_ensure_silu_lut(core_mask, RKNPU_SUBMIT_POLL);
		init_dense_attn(cursor);
	}
	return 0;
}

static const struct dense_entry *find_entry(const uint8_t *w, uint32_t k, uint32_t n)
{
	if (!g_packed || g_n_entries == 0U) {
		return NULL;
	}
	uint32_t idx = g_last_idx;

	if (idx < g_n_entries) {
		if (g_entries[idx].src == w && g_entries[idx].k == k && g_entries[idx].n == n) {
			return &g_entries[idx];
		}
		uint32_t next = (idx + 1U < g_n_entries) ? (idx + 1U) : 0U;

		if (g_entries[next].src == w && g_entries[next].k == k && g_entries[next].n == n) {
			g_last_idx = next;
			return &g_entries[next];
		}
	}
	for (uint32_t i = 0; i < g_n_entries; ++i) {
		if (g_entries[i].src == w && g_entries[i].k == k && g_entries[i].n == n) {
			g_last_idx = i;
			return &g_entries[i];
		}
	}
	return NULL;
}

static const float *stage_input_f32(const float *a, uint32_t lda, uint32_t m, uint32_t k)
{
	if (m == 1U || lda == k) {
		return a;
	}
	if ((uint64_t)m * k > g_a_stage_floats) {
		return NULL;
	}
	for (uint32_t r = 0; r < m; ++r) {
		memcpy(g_a_stage + (size_t)r * k, a + (size_t)r * lda, (size_t)k * sizeof(float));
	}
	return g_a_stage;
}

static inline void trace_projection(const struct dense_entry *e)
{
	if (unlikely(g_rknpu_trace_en)) {
		static const uint8_t ops[] = {
			OP_NPU_QKV, OP_NPU_OPROJ, OP_NPU_GATE_UP, OP_NPU_DOWN,
		};

		g_rknpu_trace_op = e->op == RKNPU_OP_LMHEAD ? OP_NPU_LMHEAD :
				   ops[(e - g_entries) % ARRAY_SIZE(ops)];
	}
}

int rknpu_dense_run_f32(const uint8_t *w, const float *a, uint32_t lda, float *out,
			uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
			uint32_t core_mask, uint32_t submit_flags, bool add_residual,
			enum rknpu_layer_op *op_out)
{
	if (!g_packed || !w || !a || !out || m == 0U || m > PREFILL_BATCH ||
	    lda < k || ldo < n) {
		return -EINVAL;
	}

	const struct dense_entry *e = find_entry(w, k, n);

	if (!e) {
		return -ENOENT;
	}
	if (op_out) {
		*op_out = e->op;
	}

	trace_projection(e);
	const float *a_contig = stage_input_f32(a, lda, m, k);

	if (!a_contig) {
		return -ENOMEM;
	}

	if (e->kind == ENTRY_W4A8) {
		return rknpu_w4a8_run_f32(&e->u.w4, a_contig, out, m, ldo,
					  core_mask, submit_flags, add_residual);
	}
	if (e->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_f32(&e->u.w8, a_contig, out, m, ldo,
					  core_mask, submit_flags, add_residual);
	}
	return -ENOTSUP;
}

int rknpu_dense_run_ffn_f32(const uint8_t *w_gate_up, const uint8_t *w_down,
			    const float *x, uint32_t ldx, float *out, uint32_t ldo,
			    uint32_t m, uint32_t dim, uint32_t hidden_dim,
			    uint32_t core_mask, uint32_t submit_flags, bool add_residual)
{
	if (!g_packed || !w_gate_up || !w_down || !x || !out ||
	    m == 0U || m > PREFILL_BATCH || ldx < dim || ldo < dim) {
		return -EINVAL;
	}

	const struct dense_entry *gu = find_entry(w_gate_up, dim, 2U * hidden_dim);
	const struct dense_entry *dn = find_entry(w_down, hidden_dim, dim);

	if (!gu || !dn) {
		return -ENOENT;
	}

	const float *x_contig = stage_input_f32(x, ldx, m, dim);

	if (!x_contig) {
		return -ENOMEM;
	}

	if (gu->kind == ENTRY_W4A8 && dn->kind == ENTRY_W4A8) {
		return rknpu_w4a8_run_ffn_f32(&gu->u.w4, &dn->u.w4, x_contig, out, m, ldo,
					      core_mask, submit_flags, add_residual);
	}
	if (gu->kind == ENTRY_W8A8 && dn->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_ffn_f32(&gu->u.w8, &dn->u.w8, x_contig, out, m, ldo,
					      core_mask, submit_flags, add_residual);
	}
	return -ENOTSUP;
}

int rknpu_dense_run_lmhead_argmax_seeded(const float *x, uint32_t m, uint32_t lda,
					 const uint32_t *draft_seeds, uint32_t *argmax_out)
{
	if (!g_packed || g_n_entries == 0U || !x || !argmax_out ||
	    m == 0U || m > PREFILL_BATCH) {
		return -EINVAL;
	}

	const struct dense_entry *e = &g_entries[g_n_entries - 1U];

	if (e->op != RKNPU_OP_LMHEAD || e->src != g_llm.emb_ptr ||
	    e->k != g_llm.dim || e->n != g_llm.vocab_size) {
		e = find_entry(g_llm.emb_ptr, g_llm.dim, g_llm.vocab_size);
		if (!e) {
			return -ENOENT;
		}
	}
	if (lda < e->k) {
		return -EINVAL;
	}

	trace_projection(e);
	const float *x_contig = stage_input_f32(x, lda, m, e->k);

	if (!x_contig) {
		return -ENOMEM;
	}

	uint32_t core_mask = rknpu_runtime_get_core_mask();
	uint32_t submit_flags = rknpu_runtime_submit_flags();

	if (e->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_argmax(&e->u.w8, x_contig, argmax_out, m,
					     core_mask, submit_flags);
	}
	if (e->kind == ENTRY_W4A8) {
		if (e->u.w4.cert_err_f16 != NULL) {
			return rknpu_w4a8_run_certified_argmax(&e->u.w4, g_llm.emb_ptr,
							       x_contig, m, draft_seeds,
							       core_mask, submit_flags,
							       argmax_out, NULL);
		}
		return rknpu_w4a8_run_argmax(&e->u.w4, x_contig, m,
					     core_mask, submit_flags, argmax_out, NULL);
	}
	return -ENOTSUP;
}

int rknpu_dense_run_lmhead_argmax(const float *x, uint32_t m, uint32_t lda,
				  uint32_t *argmax_out)
{
	return rknpu_dense_run_lmhead_argmax_seeded(x, m, lda, NULL, argmax_out);
}

int rknpu_dense_run(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
		    uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
		    uint32_t core_mask, uint32_t submit_flags,
		    enum rknpu_layer_op *op_out)
{
	if (!g_packed || !w || !xq || !xs || !out || m == 0U || m > PREFILL_BATCH ||
	    k == 0U || (k % 64U) != 0U || n == 0U || (n % 32U) != 0U || ldo < n) {
		return -EINVAL;
	}

	const struct dense_entry *e = find_entry(w, k, n);

	if (!e) {
		return -ENOENT;
	}
	if (op_out) {
		*op_out = e->op;
	}

	/* If an F32 dense mode is called via Q8_0 interface, dequantize activations into staging. */
	if (e->kind != ENTRY_Q8_EXACT) {
		if ((uint64_t)m * k > g_a_stage_floats) {
			return -ENOMEM;
		}
		uint32_t nb = k / 32U;
		uint64_t start = rknpu_trace_start();

		for (uint32_t t = 0; t < m; ++t) {
			const int8_t *qrow = xq + (size_t)t * k;
			const float *srow = xs + (size_t)t * nb;
			float *drow = g_a_stage + (size_t)t * k;

			for (uint32_t b = 0; b < nb; ++b) {
				float sc = srow[b];
				for (uint32_t j = 0; j < 32U; ++j) {
					drow[(size_t)b * 32U + j] = (float)qrow[(size_t)b * 32U + j] * sc;
				}
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_DEQUANT, m);
		return rknpu_dense_run_f32(w, g_a_stage, k, out, m, k, n, ldo,
					   core_mask, submit_flags, false, op_out);
	}

	/* Legacy block-32 Q8_0 exact mode: chunk m <= 16 for rknpu_int8_group(). */
	trace_projection(e);
	ARG_UNUSED(core_mask);
	ARG_UNUSED(submit_flags);
	uint32_t nb = k / 32U;

	for (uint32_t t = 0; t < m; t++) {
		memset(out + (size_t)t * ldo, 0, (size_t)n * sizeof(*out));
	}
	for (uint32_t m0 = 0; m0 < m; m0 += 16U) {
		uint32_t mc = MIN(16U, m - m0);

		for (uint32_t b = 0; b < nb; b++) {
			int rc = rknpu_int8_group(xq + (size_t)m0 * k,
						  e->u.q8.dst + (size_t)(b / 2U) * n * 64U,
						  e->u.q8.scales + (size_t)b * n,
						  xs + (size_t)m0 * nb,
						  out + (size_t)m0 * ldo,
						  mc, k, n, ldo, b);
			if (rc != 0) {
				return rc;
			}
		}
	}
	return 0;
}

int rknpu_dense_run_rmsnorm_f32(const uint8_t *w, const float *x_raw, const float *norm_w,
				float rms_eps, float *out, uint32_t k, uint32_t n, uint32_t ldo,
				uint32_t core_mask, uint32_t submit_flags, bool add_residual,
				enum rknpu_layer_op *op_out)
{
	if (!g_packed || !w || !x_raw || !norm_w || !out || ldo < n) {
		return -EINVAL;
	}

	const struct dense_entry *e = find_entry(w, k, n);

	if (!e) {
		return -ENOENT;
	}
	if (op_out) {
		*op_out = e->op;
	}

	trace_projection(e);
	if (e->kind == ENTRY_W4A8) {
		return rknpu_w4a8_run_rmsnorm_f32(&e->u.w4, x_raw, norm_w, rms_eps, out, ldo,
						  core_mask, submit_flags, add_residual);
	}
	if (e->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_rmsnorm_f32(&e->u.w8, x_raw, norm_w, rms_eps, out, ldo,
						  core_mask, submit_flags, add_residual);
	}
	return -ENOTSUP;
}

int rknpu_dense_run_rmsnorm_ffn_f32(const uint8_t *w_gate_up, const uint8_t *w_down,
				    const float *x_raw, const float *norm_w, float rms_eps,
				    float *out, uint32_t ldo, uint32_t dim, uint32_t hidden_dim,
				    uint32_t core_mask, uint32_t submit_flags, bool add_residual)
{
	if (!g_packed || !w_gate_up || !w_down || !x_raw || !norm_w || !out || ldo < dim) {
		return -EINVAL;
	}

	const struct dense_entry *gu = find_entry(w_gate_up, dim, 2U * hidden_dim);
	const struct dense_entry *dn = find_entry(w_down, hidden_dim, dim);

	if (!gu || !dn) {
		return -ENOENT;
	}

	if (gu->kind == ENTRY_W4A8 && dn->kind == ENTRY_W4A8) {
		return rknpu_w4a8_run_rmsnorm_ffn_f32(&gu->u.w4, &dn->u.w4, x_raw, norm_w,
						      rms_eps, out, ldo,
						      core_mask, submit_flags, add_residual);
	}
	if (gu->kind == ENTRY_W8A8 && dn->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_rmsnorm_ffn_f32(&gu->u.w8, &dn->u.w8, x_raw, norm_w,
						      rms_eps, out, ldo,
						      core_mask, submit_flags, add_residual);
	}
	return -ENOTSUP;
}

int rknpu_dense_run_rmsnorm_lmhead_argmax(const float *x_raw, const float *norm_w,
					  float rms_eps, uint32_t *argmax_out)
{
	if (!g_packed || g_n_entries == 0U || !x_raw || !norm_w || !argmax_out) {
		return -EINVAL;
	}

	const struct dense_entry *e = &g_entries[g_n_entries - 1U];

	if (e->op != RKNPU_OP_LMHEAD || e->src != g_llm.emb_ptr ||
	    e->k != g_llm.dim || e->n != g_llm.vocab_size) {
		e = find_entry(g_llm.emb_ptr, g_llm.dim, g_llm.vocab_size);
		if (!e) {
			return -ENOENT;
		}
	}

	trace_projection(e);
	uint32_t core_mask = rknpu_runtime_get_core_mask();
	uint32_t submit_flags = rknpu_runtime_submit_flags();

	if (e->kind == ENTRY_W8A8) {
		return rknpu_w8a8_run_rmsnorm_argmax(&e->u.w8, x_raw, norm_w, rms_eps,
						     argmax_out, core_mask, submit_flags);
	}
	if (e->kind == ENTRY_W4A8) {
		if (e->u.w4.cert_err_f16 != NULL) {
			return rknpu_w4a8_run_rmsnorm_certified_argmax(
				&e->u.w4, g_llm.emb_ptr, x_raw, norm_w, rms_eps,
				UINT32_MAX, core_mask, submit_flags, argmax_out, NULL);
		}
		return rknpu_w4a8_run_rmsnorm_argmax(&e->u.w4, x_raw, norm_w, rms_eps,
						     core_mask, submit_flags, argmax_out, NULL);
	}
	return -ENOTSUP;
}

bool rknpu_dense_attn_ready(void)
{
	return g_packed && g_attn_ready && g_attn_kv.ready && g_attn_ws.ready;
}

void rknpu_dense_attn_reset(void)
{
	if (g_attn_kv.ready) {
		rknpu_attn_kv_reset(&g_attn_kv);
	}
}

int rknpu_dense_attn_truncate(uint32_t new_len)
{
	if (!g_attn_kv.ready) {
		return 0;
	}
	return rknpu_attn_kv_truncate(&g_attn_kv, new_len);
}

int rknpu_dense_attn_kv_append(uint32_t layer, uint32_t pos, uint32_t m,
			       const float *k_f32, uint32_t ldk,
			       const float *v_f32, uint32_t ldv)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_kv_append_strided_f32(&g_attn_kv, layer, pos, m,
						k_f32, ldk, v_f32, ldv);
}

int rknpu_dense_attn_prefill(uint32_t layer, uint32_t pos, uint32_t m,
			     const float *q_f32, uint32_t ldq,
			     float *out_f32, uint32_t ldo,
			     uint32_t core_mask, uint32_t submit_flags)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_prefill_f32(&g_attn_ws, &g_attn_kv, layer, pos, m,
				      q_f32, ldq, out_f32, ldo, core_mask, submit_flags);
}

int rknpu_dense_attn_decode(uint32_t layer, uint32_t pos,
			    const float *q_f32, float *out_f32)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_decode_f32(&g_attn_ws, &g_attn_kv, layer, pos, q_f32, out_f32);
}

int rknpu_dense_attn_decode_batch(uint32_t layer, uint32_t pos, uint32_t m,
				  const float *q_f32, uint32_t ldq,
				  float *out_f32, uint32_t ldo)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_decode_batch_f32(&g_attn_ws, &g_attn_kv, layer, pos, m,
					   q_f32, ldq, out_f32, ldo);
}

int rknpu_dense_attn_kv_append_decode_heads(uint32_t layer, uint32_t pos,
					    uint32_t h_start, uint32_t h_end,
					    const float *q_f32, const float *k_f32,
					    const float *v_f32, float *out_f32)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_kv_append_decode_heads_f32(&g_attn_ws, &g_attn_kv, layer, pos,
						     h_start, h_end, q_f32, k_f32, v_f32,
						     out_f32);
}

void rknpu_dense_attn_kv_commit(uint32_t layer, uint32_t pos, uint32_t end_pos)
{
	if (g_attn_kv.ready) {
		rknpu_attn_kv_commit_len(&g_attn_kv, layer, pos, end_pos);
	}
}

int rknpu_dense_attn_prefill_range(uint32_t layer, uint32_t kv_base,
				   uint32_t rel_pos, uint32_t m,
				   const float *q_f32, uint32_t ldq,
				   float *out_f32, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_prefill_range_f32(&g_attn_ws, &g_attn_kv, layer, kv_base, rel_pos, m,
					    q_f32, ldq, out_f32, ldo, core_mask, submit_flags);
}

int rknpu_dense_attn_decode_range(uint32_t layer, uint32_t kv_base,
				  uint32_t rel_pos,
				  const float *q_f32, float *out_f32)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_decode_range_f32(&g_attn_ws, &g_attn_kv, layer, kv_base, rel_pos,
					   q_f32, out_f32);
}

int rknpu_dense_attn_decode_batch_range(uint32_t layer, uint32_t kv_base,
					uint32_t rel_pos, uint32_t m,
					const float *q_f32, uint32_t ldq,
					float *out_f32, uint32_t ldo)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_decode_batch_range_f32(&g_attn_ws, &g_attn_kv, layer, kv_base,
						 rel_pos, m, q_f32, ldq, out_f32, ldo);
}

int rknpu_dense_attn_kv_append_decode_heads_range(uint32_t layer, uint32_t kv_base,
						  uint32_t rel_pos,
						  uint32_t h_start, uint32_t h_end,
						  const float *q_f32, const float *k_f32,
						  const float *v_f32, float *out_f32)
{
	if (!rknpu_dense_attn_ready()) {
		return -ENODEV;
	}
	return rknpu_attn_kv_append_decode_heads_range_f32(&g_attn_ws, &g_attn_kv, layer,
							   kv_base, rel_pos, h_start, h_end,
							   q_f32, k_f32, v_f32, out_f32);
}
