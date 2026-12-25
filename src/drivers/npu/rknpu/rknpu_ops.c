/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_ops.h"

#include <errno.h>
#include <math.h>
#include <string.h>
#include <zephyr/sys/util.h>

#include "rknpu_device.h"
#include "rknpu_int8.h"
#include "rknpu_matmul.h"
#include "rknpu_regs.h"
#include "zllm_arena.h"
#include "zllm_quant.h"

static int g_rknpu_init_state;        /* 0 = uninit, 1 = ready, -1 = failed */
static int g_rknpu_w8a8_native_state; /* 0 = untested, 1 = supported, -1 = unsupported */
static int g_rknpu_flat_fp16_state;   /* 0 = untested, 1 = supported, -1 = unsupported */

/* ============================================================================
 * Persistent Zone-B NPU weight packing cache (eliminates per-token repacking)
 * ============================================================================ */

#define ZLLM_RKNPU_WCACHE_MAX 512U

enum rknpu_cache_kind {
	RKNPU_CACHE_NONE = 0,
	RKNPU_CACHE_W8A8 = 1,
	RKNPU_CACHE_FP16_1024 = 2,
};

struct rknpu_wcache_entry {
	const void              *src_data;
	uint32_t                 n;
	uint32_t                 k;
	enum zllm_wtype          wtype;
	enum rknpu_cache_kind    kind;
	struct rknpu_w8a8_matrix w8a8;
	uint16_t                *fp16_packed;
};

static struct rknpu_wcache_entry g_wcache[ZLLM_RKNPU_WCACHE_MAX];
static uint32_t g_wcache_count;
static uint64_t g_wcache_hits;
static uint64_t g_wcache_misses;
static void *g_w8a8_ws_buf;
static bool g_w8a8_ws_attached;

void zllm_rknpu_cache_reset(void)
{
	g_wcache_count = 0U;
	g_wcache_hits = 0ULL;
	g_wcache_misses = 0ULL;
	g_w8a8_ws_buf = NULL;
	g_w8a8_ws_attached = false;
}

uint32_t zllm_rknpu_cache_entries(void)
{
	return g_wcache_count;
}

uint64_t zllm_rknpu_cache_hits(void)
{
	return g_wcache_hits;
}

uint64_t zllm_rknpu_cache_misses(void)
{
	return g_wcache_misses;
}

static struct rknpu_wcache_entry *wcache_lookup(const struct zllm_tensor *w,
						enum rknpu_cache_kind kind)
{
	for (uint32_t i = 0U; i < g_wcache_count; ++i) {
		struct rknpu_wcache_entry *e = &g_wcache[i];

		if (e->src_data == w->data && e->n == w->n && e->k == w->k &&
		    e->wtype == w->wtype && e->kind == kind) {
			g_wcache_hits++;
			return e;
		}
	}
	return NULL;
}

static bool ensure_w8a8_workspace(void)
{
	if (g_w8a8_ws_attached && g_w8a8_ws_buf) {
		return true;
	}
	void *buf = zllm_arena_alloc(ZLLM_ARENA_MODEL, RKNPU_W8A8_MIN_WORKSPACE, 64U);

	if (!buf || !zllm_arena_is_dma_safe(buf, RKNPU_W8A8_MIN_WORKSPACE)) {
		return false;
	}
	if (rknpu_w8a8_workspace_attach(buf, RKNPU_W8A8_MIN_WORKSPACE) != 0) {
		return false;
	}
	g_w8a8_ws_buf = buf;
	g_w8a8_ws_attached = true;
	return true;
}

/*
 * Direct lossless INT8 packing for ternary weights (TQ1_0 / TQ2_0 -> ASMBIN_Q8_V2).
 * Each trit in {-1, 0, +1} is represented exactly as int8_t {-1, 0, +1} with the
 * block's exact FP16 scale d, avoiding FP32 dequantization + re-quantization error.
 */
static int pack_ternary_row_to_q8_v2(enum zllm_wtype wt, const uint8_t *row,
				     uint8_t *q8_out, uint32_t k)
{
	int8_t *qs = (int8_t *)q8_out;
	uint8_t *sc = q8_out + k;
	uint32_t nsb = k / 256U;

	if (wt == ZLLM_WTYPE_TQ2_0) {
		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = row + (size_t)sb * 66U;
			uint16_t d16 = (uint16_t)((uint16_t)bp[64] | ((uint16_t)bp[65] << 8));

			for (uint32_t b = 0U; b < 8U; ++b) {
				size_t soff = ((size_t)sb * 8U + b) * 2U;

				sc[soff] = (uint8_t)(d16 & 0xffU);
				sc[soff + 1U] = (uint8_t)(d16 >> 8);
			}
			int8_t *qdst = qs + (size_t)sb * 256U;

			for (uint32_t half = 0U; half < 2U; ++half) {
				const uint8_t *q = bp + (size_t)half * 32U;
				int8_t *qh = qdst + (size_t)half * 128U;

				for (uint32_t l = 0U; l < 4U; ++l) {
					uint32_t sh = 2U * l;

					for (uint32_t m = 0U; m < 32U; ++m) {
						qh[l * 32U + m] =
							(int8_t)((int)((q[m] >> sh) & 3U) - 1);
					}
				}
			}
		}
		return 0;
	}

	if (wt == ZLLM_WTYPE_TQ1_0) {
		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = row + (size_t)sb * 54U;
			const uint8_t *qsrc = bp;
			const uint8_t *qh = bp + 48U;
			uint16_t d16 = (uint16_t)((uint16_t)bp[52] | ((uint16_t)bp[53] << 8));

			for (uint32_t b = 0U; b < 8U; ++b) {
				size_t soff = ((size_t)sb * 8U + b) * 2U;

				sc[soff] = (uint8_t)(d16 & 0xffU);
				sc[soff + 1U] = (uint8_t)(d16 >> 8);
			}
			int8_t *qdst = qs + (size_t)sb * 256U;
			int8_t trits[5];

			for (uint32_t n = 0U; n < 32U; ++n) {
				zllm_tq1_decode_5trits(qsrc[n], trits);
				for (uint32_t m = 0U; m < 5U; ++m) {
					qdst[m * 32U + n] = trits[m];
				}
			}
			for (uint32_t n = 0U; n < 16U; ++n) {
				zllm_tq1_decode_5trits(qsrc[32U + n], trits);
				for (uint32_t m = 0U; m < 5U; ++m) {
					qdst[160U + m * 16U + n] = trits[m];
				}
			}
			for (uint32_t n = 0U; n < 4U; ++n) {
				zllm_tq1_decode_5trits(qh[n], trits);
				for (uint32_t m = 0U; m < 4U; ++m) {
					qdst[240U + m * 4U + n] = trits[m];
				}
			}
		}
		return 0;
	}
	return -ENOTSUP;
}

bool zllm_rknpu_ops_available(void)
{
	if (g_rknpu_init_state == 1) {
		return true;
	}
	if (g_rknpu_init_state == -1) {
		return false;
	}
	if (rknpu_device_init() == 0 && rknpu_active_core_mask() != 0U) {
		g_rknpu_init_state = 1;
		return true;
	}
	g_rknpu_init_state = -1;
	return false;
}

static bool rknpu_w8a8_native_supported(void)
{
	if (g_rknpu_w8a8_native_state == 1) {
		return true;
	}
	if (g_rknpu_w8a8_native_state == -1) {
		return false;
	}

	const uint32_t k = 64U;
	const uint32_t n = 64U;
	size_t mark = zllm_arena_scratch_mark();
	size_t packed_cap = rknpu_w8a8_packed_bytes(k, n);
	size_t q8_stride = (size_t)k + (size_t)(k / 16U);
	void *ws_buf = zllm_arena_scratch_alloc(RKNPU_W8A8_MIN_WORKSPACE, 64U);
	void *packed_buf = zllm_arena_scratch_alloc(packed_cap, 64U);
	uint8_t *q8_buf = (uint8_t *)zllm_arena_scratch_alloc((size_t)n * q8_stride, 64U);
	float *row_f32 = (float *)zllm_arena_scratch_alloc((size_t)k * sizeof(float), 64U);
	float *x_f32 = (float *)zllm_arena_scratch_alloc((size_t)k * sizeof(float), 64U);
	float *out_f32 = (float *)zllm_arena_scratch_alloc((size_t)n * sizeof(float), 64U);
	bool ok = false;

	if (ws_buf && packed_buf && q8_buf && row_f32 && x_f32 && out_f32 &&
	    zllm_arena_is_dma_safe(ws_buf, RKNPU_W8A8_MIN_WORKSPACE) &&
	    zllm_arena_is_dma_safe(packed_buf, packed_cap)) {
		for (uint32_t j = 0U; j < k; ++j) {
			x_f32[j] = ((float)((int)((j * 5U + 1U) % 11U) - 5)) * 0.2f;
		}
		for (uint32_t r = 0U; r < n; ++r) {
			for (uint32_t j = 0U; j < k; ++j) {
				row_f32[j] =
					((float)((int)((r * 7U + j * 3U + 2U) % 9U) - 4)) * 0.1f;
			}
			zllm_quantize_row_asmbin_q8_v2(row_f32, q8_buf + (size_t)r * q8_stride, k);
		}
		struct rknpu_w8a8_matrix mat;

		if (rknpu_w8a8_workspace_attach(ws_buf, RKNPU_W8A8_MIN_WORKSPACE) == 0 &&
		    rknpu_w8a8_pack_from_q8(q8_buf, k, n, packed_buf, packed_cap, &mat) == 0 &&
		    rknpu_w8a8_run_f32(&mat, x_f32, out_f32, 1U, n,
				       0U, RKNPU_SUBMIT_POLL, false) == 0) {
			float max_err = 0.0f;

			for (uint32_t r = 0U; r < n; ++r) {
				float ref = 0.0f;

				for (uint32_t j = 0U; j < k; ++j) {
					float wv = ((float)((int)((r * 7U + j * 3U + 2U) % 9U) - 4)) *
						   0.1f;

					ref += wv * x_f32[j];
				}
				float diff = fabsf(out_f32[r] - ref);

				if (diff > max_err) {
					max_err = diff;
				}
			}
			if (max_err < 0.08f) {
				ok = true;
			}
		}
	}

	zllm_arena_scratch_rewind(mark);
	g_w8a8_ws_attached = false;
	g_rknpu_w8a8_native_state = ok ? 1 : -1;
	return ok;
}

static bool rknpu_flat_fp16_supported(void)
{
	if (g_rknpu_flat_fp16_state == 1) {
		return true;
	}
	if (g_rknpu_flat_fp16_state == -1) {
		return false;
	}

	const uint32_t k = 64U;
	const uint32_t n = 64U;
	size_t mark = zllm_arena_scratch_mark();
	float *x_f32 = (float *)zllm_arena_scratch_alloc((size_t)k * sizeof(float), 64U);
	float *w_f32 = (float *)zllm_arena_scratch_alloc((size_t)n * k * sizeof(float), 64U);
	float *out_f32 = (float *)zllm_arena_scratch_alloc((size_t)n * sizeof(float), 64U);
	bool ok = false;

	if (x_f32 && w_f32 && out_f32 &&
	    zllm_arena_is_dma_safe(x_f32, (size_t)k * sizeof(float)) &&
	    zllm_arena_is_dma_safe(w_f32, (size_t)n * k * sizeof(float)) &&
	    zllm_arena_is_dma_safe(out_f32, (size_t)n * sizeof(float))) {
		for (uint32_t j = 0U; j < k; ++j) {
			x_f32[j] = ((float)((int)((j * 5U + 1U) % 11U) - 5)) * 0.2f;
		}
		for (uint32_t r = 0U; r < n; ++r) {
			for (uint32_t j = 0U; j < k; ++j) {
				w_f32[(size_t)r * k + j] =
					((float)((int)((r * 7U + j * 3U + 2U) % 9U) - 4)) * 0.1f;
			}
		}
		if (rknpu_matmul(x_f32, w_f32, out_f32, 1, (int)k, (int)n) == 0) {
			float max_err = 0.0f;

			for (uint32_t r = 0U; r < n; ++r) {
				float ref = 0.0f;

				for (uint32_t j = 0U; j < k; ++j) {
					ref += w_f32[(size_t)r * k + j] * x_f32[j];
				}
				float diff = fabsf(out_f32[r] - ref);

				if (diff > max_err) {
					max_err = diff;
				}
			}
			if (max_err < 0.02f) {
				ok = true;
			}
		}
	}

	zllm_arena_scratch_rewind(mark);
	g_rknpu_flat_fp16_state = ok ? 1 : -1;
	return ok;
}

#define NC1_FP16_M_PAD   8U
#define NC1_FP16_K_TILE  256U
#define NC1_FP16_N_TILE  64U
#define NC1_CMD_QWORDS   112U

static uint32_t emit_nc1hwc0_fp16_to_fp32_regcmd(uint64_t *dst, uint32_t k_pad, uint32_t n_pad,
						 uint32_t in_phys, uint32_t wt_phys,
						 uint32_t out_phys)
{
	uint32_t idx = 0U;
	const uint32_t m_pad = NC1_FP16_M_PAD;
	uint32_t cbuf_entries = k_pad / 32U;

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 0x0eU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0x120U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, (m_pad + 1U) << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, 0x09U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, (1U << 16) | m_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, ((k_pad - 1U) << 16) | k_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, n_pad * k_pad * 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, k_pad * 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2,
			       (1U << 24) | (1U << 16) | n_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, (11U << 4) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, cbuf_entries);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, 0x0bU);
	for (uint32_t reg = REG_CNA_CVT_CON1; reg <= REG_CNA_CVT_CON4; reg += 4U) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, reg, 1U << 16);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, in_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON2, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, 0x000f000fU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, 4U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, m_pad - 4U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, (1U << 16) | m_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k_pad);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, wt_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, 0x201U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, (m_pad - 1U) << 16);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, n_pad - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, (5U << 29) | (2U << 26) | 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, m_pad << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, m_pad - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, ((n_pad - 1U) << 16) | (n_pad - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x125U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, n_pad - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, (m_pad - 1U) << 16);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x383U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, (m_pad * 8U) << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	rknpu_write_pc_tail(dst + idx, 0U, 0U, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

static int rknpu_nc1hwc0_fp16_linear(const float *x, const float *w_f32,
				     float *out, uint32_t m, uint32_t k, uint32_t n)
{
	uint32_t avail_mask = rknpu_active_core_mask();
	uint32_t core_ids[RKNPU_MAX_CORES];
	uint32_t n_cores = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (avail_mask & BIT(c)) {
			core_ids[n_cores++] = c;
		}
	}
	if (n_cores == 0U) {
		return -ENODEV;
	}

	size_t mark = zllm_arena_scratch_mark();
	size_t in_bytes = (size_t)NC1_FP16_M_PAD * NC1_FP16_K_TILE * sizeof(uint16_t);
	size_t wt_tile_bytes = (size_t)NC1_FP16_N_TILE * NC1_FP16_K_TILE * sizeof(uint16_t);
	size_t out_tile_bytes = (size_t)NC1_FP16_M_PAD * NC1_FP16_N_TILE * sizeof(float);
	size_t cmd_tile_bytes = (size_t)NC1_CMD_QWORDS * sizeof(uint64_t);

	uint16_t *dma_in = (uint16_t *)zllm_arena_scratch_alloc(in_bytes, 64U);
	uint16_t *dma_wt = (uint16_t *)zllm_arena_scratch_alloc(n_cores * wt_tile_bytes, 64U);
	float *dma_out = (float *)zllm_arena_scratch_alloc(n_cores * out_tile_bytes, 64U);
	uint64_t *dma_cmd = (uint64_t *)zllm_arena_scratch_alloc(n_cores * cmd_tile_bytes, 64U);

	if (!dma_in || !dma_wt || !dma_out || !dma_cmd ||
	    !zllm_arena_is_dma_safe(dma_in, in_bytes) ||
	    !zllm_arena_is_dma_safe(dma_wt, n_cores * wt_tile_bytes) ||
	    !zllm_arena_is_dma_safe(dma_out, n_cores * out_tile_bytes) ||
	    !zllm_arena_is_dma_safe(dma_cmd, n_cores * cmd_tile_bytes)) {
		zllm_arena_scratch_rewind(mark);
		return -ENOMEM;
	}

	memset(out, 0, (size_t)m * n * sizeof(float));
	int rc = 0;

	for (uint32_t m0 = 0U; m0 < m; m0 += NC1_FP16_M_PAD) {
		uint32_t m_cur = (m - m0 < NC1_FP16_M_PAD) ? (m - m0) : NC1_FP16_M_PAD;

		for (uint32_t k0 = 0U; k0 < k; k0 += NC1_FP16_K_TILE) {
			uint32_t k_cur = (k - k0 < NC1_FP16_K_TILE) ? (k - k0) : NC1_FP16_K_TILE;
			uint32_t k_pad = (k_cur + 31U) & ~31U;
			size_t cur_in_bytes = (size_t)NC1_FP16_M_PAD * k_pad * sizeof(uint16_t);

			memset(dma_in, 0, cur_in_bytes);
			for (uint32_t r = 0U; r < m_cur; ++r) {
				const float *xr = x + (size_t)(m0 + r) * k + k0;

				for (uint32_t c = 0U; c < k_cur; ++c) {
					size_t idx = (size_t)(c / 8U) * NC1_FP16_M_PAD * 8U +
						     (size_t)r * 8U + (c % 8U);
					dma_in[idx] = zllm_f32_to_f16(xr[c]);
				}
			}
			rc = rknpu_cache_clean((uint32_t)(uintptr_t)dma_in, cur_in_bytes);
			if (rc != 0) {
				goto out_done;
			}

			for (uint32_t n0 = 0U; n0 < n; ) {
				struct rknpu_core_chain chains[RKNPU_MAX_CORES];
				uint32_t active_mask = 0U;
				uint32_t tile_n0[RKNPU_MAX_CORES];
				uint32_t tile_ncur[RKNPU_MAX_CORES];
				uint32_t used_cores = 0U;

				memset(chains, 0, sizeof(chains));

				for (uint32_t ci = 0U; ci < n_cores && n0 < n; ++ci) {
					uint32_t cid = core_ids[ci];
					uint32_t n_cur = (n - n0 < NC1_FP16_N_TILE)
							 ? (n - n0) : NC1_FP16_N_TILE;
					uint32_t n_pad = (n_cur + 15U) & ~15U;
					uint16_t *wt_buf = dma_wt + (size_t)ci *
							   (NC1_FP16_N_TILE * NC1_FP16_K_TILE);
					float *out_buf = dma_out + (size_t)ci *
							 (NC1_FP16_M_PAD * NC1_FP16_N_TILE);
					uint64_t *cmd_buf = dma_cmd + (size_t)ci * NC1_CMD_QWORDS;
					size_t cur_wt_bytes = (size_t)n_pad * k_pad * sizeof(uint16_t);
					size_t cur_out_bytes = (size_t)NC1_FP16_M_PAD * n_pad * sizeof(float);

					memset(wt_buf, 0, cur_wt_bytes);
					for (uint32_t ni = 0U; ni < n_cur; ++ni) {
						const float *wr = w_f32 + (size_t)(n0 + ni) * k + k0;

						for (uint32_t c = 0U; c < k_cur; ++c) {
							size_t widx = (size_t)(ni / 16U) *
								      (k_pad / 32U) * 512U +
								      (size_t)(c / 32U) * 512U +
								      (size_t)(ni % 16U) * 32U +
								      (c % 32U);
							wt_buf[widx] = zllm_f32_to_f16(wr[c]);
						}
					}
					memset(out_buf, 0, cur_out_bytes);
					rc = rknpu_cache_clean((uint32_t)(uintptr_t)wt_buf,
							       cur_wt_bytes);
					if (rc == 0) {
						rc = rknpu_cache_clean((uint32_t)(uintptr_t)out_buf,
								       cur_out_bytes);
					}
					if (rc != 0) {
						goto out_done;
					}

					uint32_t qw = emit_nc1hwc0_fp16_to_fp32_regcmd(
						cmd_buf, k_pad, n_pad,
						(uint32_t)(uintptr_t)dma_in,
						(uint32_t)(uintptr_t)wt_buf,
						(uint32_t)(uintptr_t)out_buf);

					chains[cid].first_addr = (uint32_t)(uintptr_t)cmd_buf;
					chains[cid].first_qwords = qw;
					chains[cid].task_count = 1U;
					chains[cid].clean_addr = (uint32_t)(uintptr_t)cmd_buf;
					chains[cid].clean_bytes = cmd_tile_bytes;
					chains[cid].done_mask = RKNPU_INT_DPU_DONE;

					tile_n0[used_cores] = n0;
					tile_ncur[used_cores] = n_cur;
					active_mask |= BIT(cid);
					used_cores++;
					n0 += n_cur;
				}

				rc = rknpu_submit_chain(active_mask, chains, RKNPU_SUBMIT_POLL,
							RKNPU_SUBMIT_TIMEOUT_US, NULL);
				if (rc != 0) {
					goto out_done;
				}

				for (uint32_t ci = 0U; ci < used_cores; ++ci) {
					uint32_t n_cur = tile_ncur[ci];
					uint32_t n_pad = (n_cur + 15U) & ~15U;
					float *out_buf = dma_out + (size_t)ci *
							 (NC1_FP16_M_PAD * NC1_FP16_N_TILE);
					size_t cur_out_bytes = (size_t)NC1_FP16_M_PAD * n_pad * sizeof(float);

					rc = rknpu_cache_invalidate((uint32_t)(uintptr_t)out_buf,
								    cur_out_bytes);
					if (rc != 0) {
						goto out_done;
					}
					for (uint32_t r = 0U; r < m_cur; ++r) {
						float *dst_row = out + (size_t)(m0 + r) * n + tile_n0[ci];

						for (uint32_t ni = 0U; ni < n_cur; ++ni) {
							size_t oidx = (size_t)(ni / 4U) *
								      NC1_FP16_M_PAD * 4U +
								      (size_t)r * 4U + (ni % 4U);
							dst_row[ni] += out_buf[oidx];
						}
					}
				}
			}
		}
	}

out_done:
	zllm_arena_scratch_rewind(mark);
	return rc;
}

static int try_cached_w8a8_exec(const struct zllm_tensor *w, const float *x_cont,
				float *out_tmp, uint32_t m)
{
	uint32_t k = w->k;
	uint32_t n = w->n;

	if (k < 64U || k > RKNPU_W8A8_MAX_K || (k % 32U) != 0U ||
	    n < 64U || n > RKNPU_W8A8_N_TILE_MAX || (n % 32U) != 0U ||
	    !rknpu_w8a8_native_supported() || !ensure_w8a8_workspace()) {
		return -ENOTSUP;
	}

	struct rknpu_wcache_entry *ce = wcache_lookup(w, RKNPU_CACHE_W8A8);

	if (ce) {
		return rknpu_w8a8_run_f32(&ce->w8a8, x_cont, out_tmp, m, n,
					  0U, RKNPU_SUBMIT_POLL, false);
	}

	g_wcache_misses++;
	size_t packed_cap = rknpu_w8a8_packed_bytes(k, n);
	bool can_cache = (g_wcache_count < ZLLM_RKNPU_WCACHE_MAX);
	void *packed_buf = can_cache ? zllm_arena_alloc(ZLLM_ARENA_MODEL, packed_cap, 64U) : NULL;
	size_t smark = zllm_arena_scratch_mark();

	if (!packed_buf || !zllm_arena_is_dma_safe(packed_buf, packed_cap)) {
		can_cache = false;
		packed_buf = zllm_arena_scratch_alloc(packed_cap, 64U);
	}
	if (!packed_buf || !zllm_arena_is_dma_safe(packed_buf, packed_cap)) {
		zllm_arena_scratch_rewind(smark);
		return -ENOMEM;
	}

	const uint8_t *q8_v2 = NULL;

	if (w->wtype == ZLLM_WTYPE_ASMBIN_Q8_V2) {
		q8_v2 = (const uint8_t *)w->data;
	} else {
		size_t q8_stride = (size_t)k + (size_t)(k / 16U);
		uint8_t *q8_tmp = (uint8_t *)zllm_arena_scratch_alloc((size_t)n * q8_stride, 64U);
		float *row_tmp = (float *)zllm_arena_scratch_alloc((size_t)k * sizeof(float), 64U);

		if (q8_tmp && row_tmp) {
			const uint8_t *wp = (const uint8_t *)w->data;
			bool ok = true;
			bool is_ternary = (w->wtype == ZLLM_WTYPE_TQ1_0 ||
					   w->wtype == ZLLM_WTYPE_TQ2_0) &&
					  ((k % 256U) == 0U);

			for (uint32_t r = 0U; r < n; ++r) {
				const uint8_t *wrow = wp + (size_t)r * w->row_stride;
				uint8_t *qdst = q8_tmp + (size_t)r * q8_stride;

				if (is_ternary) {
					if (pack_ternary_row_to_q8_v2(w->wtype, wrow,
								      qdst, k) != 0) {
						ok = false;
						break;
					}
				} else {
					if (zllm_dequant_row_f32(w->wtype, wrow, row_tmp, k) != 0) {
						ok = false;
						break;
					}
					zllm_quantize_row_asmbin_q8_v2(row_tmp, qdst, k);
				}
			}
			if (ok) {
				q8_v2 = q8_tmp;
			}
		}
	}

	int rc = -ENOMEM;

	if (q8_v2) {
		struct rknpu_w8a8_matrix mat;

		if (rknpu_w8a8_pack_from_q8(q8_v2, k, n, packed_buf, packed_cap, &mat) == 0) {
			if (can_cache) {
				struct rknpu_wcache_entry *e = &g_wcache[g_wcache_count++];

				e->src_data = w->data;
				e->n = n;
				e->k = k;
				e->wtype = w->wtype;
				e->kind = RKNPU_CACHE_W8A8;
				e->w8a8 = mat;
				e->fp16_packed = NULL;
			}
			rc = rknpu_w8a8_run_f32(&mat, x_cont, out_tmp, m, n,
						0U, RKNPU_SUBMIT_POLL, false);
		}
	}

	zllm_arena_scratch_rewind(smark);
	return rc;
}

static int try_cached_fp16_1024_exec(const struct zllm_tensor *w, const float *x_cont,
				     float *out_tmp, uint32_t m)
{
	uint32_t k = w->k;
	uint32_t n = w->n;

	if (k != 1024U || (n % 128U) != 0U || m > 16U || !rknpu_flat_fp16_supported()) {
		return -ENOTSUP;
	}

	struct rknpu_wcache_entry *ce = wcache_lookup(w, RKNPU_CACHE_FP16_1024);

	if (ce && ce->fp16_packed) {
		return rknpu_matmul_packed(x_cont, ce->fp16_packed, out_tmp,
					   (int)m, (int)k, (int)n);
	}

	g_wcache_misses++;
	size_t packed_bytes = (size_t)n * k * sizeof(uint16_t);
	bool can_cache = (g_wcache_count < ZLLM_RKNPU_WCACHE_MAX);
	uint16_t *packed = can_cache ? (uint16_t *)zllm_arena_alloc(ZLLM_ARENA_MODEL,
								    packed_bytes, 64U)
				     : NULL;
	size_t smark = zllm_arena_scratch_mark();

	if (!packed || !zllm_arena_is_dma_safe(packed, packed_bytes)) {
		can_cache = false;
		packed = (uint16_t *)zllm_arena_scratch_alloc(packed_bytes, 64U);
	}
	float *w_f32 = (float *)zllm_arena_scratch_alloc((size_t)n * k * sizeof(float), 64U);

	if (!packed || !w_f32 || !zllm_arena_is_dma_safe(packed, packed_bytes)) {
		zllm_arena_scratch_rewind(smark);
		return -ENOMEM;
	}

	const uint8_t *wp = (const uint8_t *)w->data;

	for (uint32_t r = 0U; r < n; ++r) {
		if (zllm_dequant_row_f32(w->wtype, wp + (size_t)r * w->row_stride,
					 w_f32 + (size_t)r * k, k) != 0) {
			zllm_arena_scratch_rewind(smark);
			return -EINVAL;
		}
	}

	int rc = rknpu_pack_weights(w_f32, packed, (int)k, (int)n);

	if (rc == 0) {
		if (can_cache) {
			struct rknpu_wcache_entry *e = &g_wcache[g_wcache_count++];

			e->src_data = w->data;
			e->n = n;
			e->k = k;
			e->wtype = w->wtype;
			e->kind = RKNPU_CACHE_FP16_1024;
			e->fp16_packed = packed;
		}
		rc = rknpu_matmul_packed(x_cont, packed, out_tmp, (int)m, (int)k, (int)n);
	}
	zllm_arena_scratch_rewind(smark);
	return rc;
}

int zllm_rknpu_linear_exec(const struct zllm_tensor *w,
			   const float *x, uint32_t ldx,
			   float *out, uint32_t ldo,
			   uint32_t m, bool add_residual)
{
	uint32_t k = w->k;
	uint32_t n = w->n;
	bool acquired = false;

	if (zllm_arena_scratch_owner() == SCRATCH_NONE) {
		if (zllm_arena_scratch_acquire(SCRATCH_INFER) != 0) {
			return -EBUSY;
		}
		acquired = true;
	}

	size_t mark = zllm_arena_scratch_mark();
	int rc = -ENOMEM;
	const float *x_cont = x;

	if (ldx != k) {
		float *x_buf = (float *)zllm_arena_scratch_alloc(
			(size_t)m * k * sizeof(float), 64U);
		if (!x_buf) {
			goto out_cleanup;
		}
		for (uint32_t r = 0U; r < m; ++r) {
			memcpy(x_buf + (size_t)r * k, x + (size_t)r * ldx,
			       (size_t)k * sizeof(float));
		}
		x_cont = x_buf;
	}

	float *out_tmp = (ldo == n && !add_residual) ? out :
			 (float *)zllm_arena_scratch_alloc((size_t)m * n * sizeof(float), 64U);
	if (!out_tmp) {
		goto out_cleanup;
	}

	/*
	 * Model/precision-aware NPU dispatch priority:
	 *   1. Native 3-core W8A8 (cached in Zone B; exact INT8 for Q8_0 and TQ1_0/TQ2_0).
	 *   2. Native 1024-dim flat FP16 packed (cached in Zone B for Qwen3-0.6B/F16/BF16).
	 *   3. Flat FP16 or universal 3-core NC1HWC0 FP16->FP32 (processmission/qemu).
	 */
	bool prefer_fp16 = (w->wtype == ZLLM_WTYPE_F32 || w->wtype == ZLLM_WTYPE_F16 ||
			    w->wtype == ZLLM_WTYPE_BF16);

	if (prefer_fp16) {
		rc = try_cached_fp16_1024_exec(w, x_cont, out_tmp, m);
		if (rc == 0) {
			goto out_copy;
		}
		rc = try_cached_w8a8_exec(w, x_cont, out_tmp, m);
		if (rc == 0) {
			goto out_copy;
		}
	} else {
		rc = try_cached_w8a8_exec(w, x_cont, out_tmp, m);
		if (rc == 0) {
			goto out_copy;
		}
		rc = try_cached_fp16_1024_exec(w, x_cont, out_tmp, m);
		if (rc == 0) {
			goto out_copy;
		}
	}

	/* Universal FP16 tiled fallback (used on processmission/qemu or odd dimensions). */
	{
		size_t fb_mark = zllm_arena_scratch_mark();
		size_t wf_bytes = (size_t)n * k * sizeof(float);
		float *w_f32 = (float *)zllm_arena_scratch_alloc(wf_bytes, 64U);

		if (!w_f32 || !zllm_arena_is_dma_safe(w_f32, wf_bytes)) {
			zllm_arena_scratch_rewind(fb_mark);
			rc = -ENOMEM;
			goto out_cleanup;
		}
		const uint8_t *wp = (const uint8_t *)w->data;

		for (uint32_t r = 0U; r < n; ++r) {
			rc = zllm_dequant_row_f32(w->wtype, wp + (size_t)r * w->row_stride,
						  w_f32 + (size_t)r * k, k);
			if (rc != 0) {
				zllm_arena_scratch_rewind(fb_mark);
				goto out_cleanup;
			}
		}
		if (rknpu_flat_fp16_supported()) {
			rc = rknpu_matmul(x_cont, w_f32, out_tmp, (int)m, (int)k, (int)n);
		} else {
			rc = rknpu_nc1hwc0_fp16_linear(x_cont, w_f32, out_tmp, m, k, n);
		}
		zllm_arena_scratch_rewind(fb_mark);
		if (rc != 0) {
			goto out_cleanup;
		}
	}

out_copy:
	if (out_tmp != out) {
		for (uint32_t r = 0U; r < m; ++r) {
			float *dst = out + (size_t)r * ldo;
			const float *src = out_tmp + (size_t)r * n;

			if (add_residual) {
				for (uint32_t c = 0U; c < n; ++c) {
					dst[c] += src[c];
				}
			} else {
				memcpy(dst, src, (size_t)n * sizeof(float));
			}
		}
	}
	rc = 0;

out_cleanup:
	zllm_arena_scratch_rewind(mark);
	if (acquired) {
		(void)zllm_arena_scratch_release(SCRATCH_INFER);
	}
	return rc;
}
