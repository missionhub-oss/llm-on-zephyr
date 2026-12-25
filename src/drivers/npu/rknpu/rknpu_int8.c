/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_int8.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <zephyr/cache.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "rknpu_dcomp.h"
#include "rknpu_device.h"
#include "rknpu_trace.h"
#include "rknpu_regs.h"

/* Precision and CBUF geometry constants for signed INT8 -> INT32 on RK3588 NPU. */
#define PREC_INT8           0U
#define PREC_INT32          4U
#define CORE_MISC_QD_EN     BIT(0)
#define CBUF_TOTAL_BANKS    12U
#define CBUF_BANK_BYTES     32768U
#define CBUF_ENTRY_BYTES    64U
/* Pad K to 64 INT8 bytes so every normal-layout feature row spans whole 64B CBUF entries. */
#define INT8_K_ATOM         64U
#define INT8_N_ATOM         32U
#define WEIGHT_N_GROUP      32U
#define WEIGHT_K_GROUP      32U
#define DPU_INT32_SURF_CH   4U
#define DMA_CACHE_LINE      64U
#define DPU_MIN_OUT_SYNC    256U

/* Complete register stream length: 108 body writes + 4 PC tail writes. */
#define INT8_REGCMD_BODY_COUNT 108U
#define INT8_REGCMD_COUNT      (INT8_REGCMD_BODY_COUNT + RKNPU_PC_TAIL_COUNT)
#define INT8_REGCMD_CAP        128U

/* Static tile dimensions covering m=1..16, k=32 (padded to 64) and k=1024, n=128. */
#define INT8_M_TILE 16U
#define INT8_K_TILE 1024U
#define INT8_N_TILE 128U

/* Static self-test bounds kept out of thread call frames. */
#define SELFTEST_MAX_M   16U
#define SELFTEST_MAX_K   1024U
#define SELFTEST_MAX_N   128U
#define SELFTEST_A_ELEMS (SELFTEST_MAX_M * SELFTEST_MAX_K)
#define SELFTEST_B_ELEMS (SELFTEST_MAX_N * SELFTEST_MAX_K)
#define SELFTEST_C_ELEMS (8U * RKNPU_INT8_BLOCK_COLUMNS)

/* Cache-line aligned static DMA buffers in identity-mapped Zephyr BSS. */
static uint64_t dma_regcmd[INT8_REGCMD_CAP] __aligned(DMA_CACHE_LINE);
static int8_t dma_feat[INT8_M_TILE * INT8_K_TILE] __aligned(DMA_CACHE_LINE);
static int8_t dma_weight[INT8_N_TILE * INT8_K_TILE] __aligned(DMA_CACHE_LINE);
static int32_t dma_out[INT8_M_TILE * RKNPU_INT8_BLOCK_COLUMNS] __aligned(DMA_CACHE_LINE);

BUILD_ASSERT(RKNPU_INT8_BLOCK_COLUMNS * INT8_K_ATOM <= sizeof(dma_weight));

static int8_t selftest_a[SELFTEST_A_ELEMS] __aligned(DMA_CACHE_LINE);
static int8_t selftest_b[SELFTEST_B_ELEMS] __aligned(DMA_CACHE_LINE);
static int32_t selftest_out[SELFTEST_C_ELEMS] __aligned(DMA_CACHE_LINE);

BUILD_ASSERT((sizeof(dma_regcmd) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_feat) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_weight) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_out) % DMA_CACHE_LINE) == 0U &&
	     sizeof(dma_out) >= DPU_MIN_OUT_SYNC,
	     "INT8 DMA buffers must be multiples of the 64-byte cache line");

BUILD_ASSERT(sizeof(dma_regcmd) + sizeof(dma_feat) + sizeof(dma_weight) + sizeof(dma_out) +
		     sizeof(selftest_a) + sizeof(selftest_b) + sizeof(selftest_out) <=
		     512U * 1024U,
	     "Static RKNPU INT8 BSS must remain within 512 KiB");

static K_MUTEX_DEFINE(int8_matmul_lock);
static K_MUTEX_DEFINE(int8_selftest_lock);

static inline bool ptr_to_phys32(const void *ptr, uint32_t *phys_out)
{
	uintptr_t addr = (uintptr_t)ptr;

	if (addr == 0U || addr > (uintptr_t)UINT32_MAX) {
		return false;
	}
	*phys_out = (uint32_t)addr;
	return true;
}

static inline bool ranges_overlap(const void *p0, size_t bytes0, const void *p1, size_t bytes1)
{
	uintptr_t a0 = (uintptr_t)p0;
	uintptr_t b0 = (uintptr_t)p1;

	if (bytes0 == 0U || bytes1 == 0U) {
		return false;
	}
	return (a0 < b0 + bytes1) && (b0 < a0 + bytes0);
}

/* Pack A tile [m_cur, k_cur] from row-major a [m, k] into 64B-row-padded [m_cur, k_aligned]. */
static void pack_feature_tile(const int8_t *a, uint32_t full_k, uint32_t m0, uint32_t m_cur,
			      uint32_t k0, uint32_t k_cur, uint32_t k_aligned)
{
	uint32_t pad_k = k_aligned - k_cur;

	for (uint32_t r = 0U; r < m_cur; ++r) {
		const int8_t *src = a + (size_t)(m0 + r) * full_k + k0;
		int8_t *dst = dma_feat + (size_t)r * k_aligned;

		memcpy(dst, src, (size_t)k_cur);
		if (pad_k != 0U) {
			memset(dst + k_cur, 0, (size_t)pad_k);
		}
	}
}

/*
 * Pack B tile [n_cur, k_cur] from row-major b [n, k] into RK3588 CNA INT8 weight layout:
 * [n_aligned / 32, k_aligned / 32, 32, 32]. Each 32-element K slice of row n maps
 * contiguously onto the innermost 32-byte lane; padded K blocks (e.g. k=32..63) are zeroed.
 */
static void pack_weight_tile(const int8_t *b, uint32_t full_k, uint32_t n0, uint32_t n_cur,
			     uint32_t n_aligned, uint32_t k0, uint32_t k_cur, uint32_t k_aligned)
{
	uint32_t nb_count = n_aligned / WEIGHT_N_GROUP;
	uint32_t kb_count = k_aligned / WEIGHT_K_GROUP;

	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t kb = 0U; kb < kb_count; ++kb) {
			uint32_t k_off = kb * WEIGHT_K_GROUP;
			uint32_t valid_k = 0U;

			if (k_off < k_cur) {
				valid_k = MIN(WEIGHT_K_GROUP, k_cur - k_off);
			}

			int8_t *block = dma_weight +
					((size_t)nb * kb_count + kb) *
						(WEIGHT_N_GROUP * WEIGHT_K_GROUP);

			if (valid_k == 0U) {
				memset(block, 0, WEIGHT_N_GROUP * WEIGHT_K_GROUP);
				continue;
			}

			for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
				uint32_t col_n = nb * WEIGHT_N_GROUP + nl;
				int8_t *dst = block + (size_t)nl * WEIGHT_K_GROUP;

				if (col_n < n_cur) {
					const int8_t *src = b + (size_t)(n0 + col_n) * full_k +
							    k0 + k_off;

					memcpy(dst, src, (size_t)valid_k);
					if (valid_k < WEIGHT_K_GROUP) {
						memset(dst + valid_k, 0,
						       (size_t)(WEIGHT_K_GROUP - valid_k));
					}
				} else {
					memset(dst, 0, WEIGHT_K_GROUP);
				}
			}
		}
	}
}

static void unpack_output_tile(int32_t *out, uint32_t full_n, uint32_t m0, uint32_t m_cur,
			       uint32_t n0, uint32_t n_cur, uint32_t n_aligned, bool accumulate)
{
	for (uint32_t r = 0U; r < m_cur; ++r) {
		const int32_t *src = dma_out + (size_t)r * n_aligned;
		int32_t *dst = out + (size_t)(m0 + r) * full_n + n0;

		if (!accumulate) {
			memcpy(dst, src, (size_t)n_cur * sizeof(int32_t));
			continue;
		}

		uint32_t c = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
		for (; c + 4U <= n_cur; c += 4U) {
			int32x4_t acc = vaddq_s32(vld1q_s32(dst + c), vld1q_s32(src + c));

			vst1q_s32(dst + c, acc);
		}
#endif
		for (; c < n_cur; ++c) {
			dst[c] = (int32_t)((uint32_t)dst[c] + (uint32_t)src[c]);
		}
	}
}

/*
 * Emit a complete 112-entry (108 body + 4 tail) PC register command list for one
 * 1x1 signed INT8 -> INT32 GEMM task on core0. Every register in the active
 * ping-pong bank is written so mixed FP16 and INT8 submissions never leak state.
 */
static uint32_t build_int8_gemm_regcmd(uint32_t m_cur, uint32_t k_aligned, uint32_t n_aligned,
				       uint32_t feat_phys, uint32_t weight_phys, uint32_t out_phys)
{
	uint32_t feat_row_bytes = k_aligned * (uint32_t)sizeof(int8_t);
	uint32_t feat_total_bytes = m_cur * feat_row_bytes;
	uint32_t data_banks = DIV_ROUND_UP(feat_total_bytes, CBUF_BANK_BYTES);

	data_banks = CLAMP(data_banks, 1U, CBUF_TOTAL_BANKS - 2U);
	uint32_t weight_banks = CBUF_TOTAL_BANKS - data_banks;
	uint32_t cbuf_con0 = (weight_banks << 4) | data_banks;
	uint32_t cbuf_con1 = DIV_ROUND_UP(feat_row_bytes, CBUF_ENTRY_BYTES);
	uint32_t conv_con1 = BIT(29) | (PREC_INT8 << 7) | (PREC_INT8 << 4);
	uint32_t feature_grains = MAX(m_cur, 2U);
	uint32_t data_size0 = (1U << 16) | m_cur;
	uint32_t data_size1 = ((k_aligned - 1U) << 16) | k_aligned;
	uint32_t line_stride = feat_row_bytes / 16U;
	uint32_t notch = (n_aligned / DPU_INT32_SURF_CH) - 1U;
	uint32_t dpu_format = (PREC_INT32 << 29) | (PREC_INT8 << 26) | PREC_INT8;
	uint32_t bs_ow_cfg = (7U << 8) | (7U << 5) | (7U << 2);
	uint32_t idx = 0U;

	/* CNA preamble and ping-pong group latch. */
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, BIT(3) | BIT(2) | BIT(1));
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, feature_grains << 4);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, BIT(3) | BIT(0));
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, data_size0);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, data_size1);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_cur);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, feat_row_bytes * n_aligned);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, feat_row_bytes);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2,
				      (1U << 24) | (1U << 16) | n_aligned);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, cbuf_con1);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, BIT(3) | BIT(1) | BIT(0));
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON1, 1U << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON2, 1U << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON3, 1U << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON4, 1U << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON0, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON1, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON0, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, feat_phys);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON2, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, (15U << 16) | 15U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, line_stride);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, data_size0);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k_aligned);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, weight_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	/* CORE INT8 quad-density MAC array with exact INT32 accumulation. */
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG,
				      (PREC_INT8 << 8) | CORE_MISC_QD_EN);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, (m_cur - 1U) << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, n_aligned - 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	/* DPU post-processing bypassed with direct INT32 WDMA output. */
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, (15U << 5) | (2U << 1));
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, dpu_format);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 1U << 4);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, m_cur - 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, (notch << 16) | notch);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH,
				      ((n_aligned - 1U) << 16) | (n_aligned - 1U));
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, bs_ow_cfg);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, n_aligned - 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, (m_cur - 1U) << 16);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x0383U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 8U << 4);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dma_regcmd[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	/* 4-entry PC end-of-chain tail expected by core0 PC and rknpu_submit(). */
	dma_regcmd[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_PC_REG, REG_PC_REGISTER_AMOUNTS, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_VERSION, 0U, 0U);
	dma_regcmd[idx++] = RKNPU_CMD(TGT_PC_OP, REG_PC_OP_EN, PC_OP_ENABLE_CNA_CORE_DPU);

	return idx;
}

int rknpu_int8_matmul(const int8_t *a, const int8_t *b, int32_t *out, int m, int k, int n)
{
	if (!a || !b || !out || m <= 0 || k <= 0 || n <= 0) {
		return -EINVAL;
	}

	uint64_t a_bytes64 = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)k * sizeof(int8_t);
	uint64_t b_bytes64 = (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)k * sizeof(int8_t);
	uint64_t c_bytes64 = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n * sizeof(int32_t);

	if (a_bytes64 > SIZE_MAX || b_bytes64 > SIZE_MAX || c_bytes64 > SIZE_MAX) {
		return -EOVERFLOW;
	}
	if (ranges_overlap(out, (size_t)c_bytes64, a, (size_t)a_bytes64) ||
	    ranges_overlap(out, (size_t)c_bytes64, b, (size_t)b_bytes64)) {
		return -EINVAL;
	}

	uint32_t regcmd_phys;
	uint32_t feat_phys;
	uint32_t weight_phys;
	uint32_t out_phys;

	if (!ptr_to_phys32(dma_regcmd, &regcmd_phys) ||
	    !ptr_to_phys32(dma_feat, &feat_phys) ||
	    !ptr_to_phys32(dma_weight, &weight_phys) ||
	    !ptr_to_phys32(dma_out, &out_phys)) {
		return -EFAULT;
	}

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t full_m = (uint32_t)m;
	uint32_t full_k = (uint32_t)k;
	uint32_t full_n = (uint32_t)n;

	k_mutex_lock(&int8_matmul_lock, K_FOREVER);

	for (uint32_t k0 = 0U; k0 < full_k; k0 += INT8_K_TILE) {
		uint32_t k_cur = MIN(INT8_K_TILE, full_k - k0);
		uint32_t k_aligned = ROUND_UP(k_cur, INT8_K_ATOM);
		bool accumulate = (k0 != 0U);

		for (uint32_t m0 = 0U; m0 < full_m; m0 += INT8_M_TILE) {
			uint32_t m_cur = MIN(INT8_M_TILE, full_m - m0);
			size_t feat_bytes = (size_t)m_cur * k_aligned * sizeof(int8_t);

			pack_feature_tile(a, full_k, m0, m_cur, k0, k_cur, k_aligned);
			err = rknpu_cache_clean(feat_phys, feat_bytes);
			if (err != 0) {
				goto out_unlock;
			}

			/* Reuse the 128 KiB weight buffer for wider short-K tiles. */
			uint32_t width = k_aligned == INT8_K_ATOM ?
					 RKNPU_INT8_BLOCK_COLUMNS : INT8_N_TILE;
			for (uint32_t n0 = 0U; n0 < full_n; n0 += width) {
				uint32_t n_cur = MIN(width, full_n - n0);
				uint32_t n_aligned = ROUND_UP(n_cur, INT8_N_ATOM);
				size_t weight_bytes =
					(size_t)n_aligned * k_aligned * sizeof(int8_t);
				size_t out_raw_bytes =
					(size_t)m_cur * n_aligned * sizeof(int32_t);
				size_t out_sync_bytes =
					MAX(ROUND_UP(out_raw_bytes, DMA_CACHE_LINE),
					    (size_t)DPU_MIN_OUT_SYNC);

				pack_weight_tile(b, full_k, n0, n_cur, n_aligned, k0, k_cur,
						 k_aligned);
				err = rknpu_cache_clean(weight_phys, weight_bytes);
				if (err != 0) {
					goto out_unlock;
				}

				/* Clean and invalidate output lines so no dirty line evicts over WDMA. */
				err = rknpu_cache_clean(out_phys, out_sync_bytes);
				if (err != 0) {
					goto out_unlock;
				}
				err = rknpu_cache_invalidate(out_phys, out_sync_bytes);
				if (err != 0) {
					goto out_unlock;
				}

				uint32_t count = build_int8_gemm_regcmd(m_cur, k_aligned, n_aligned,
									feat_phys, weight_phys,
									out_phys);

				if (count != INT8_REGCMD_COUNT) {
					err = -EFAULT;
					goto out_unlock;
				}

				err = rknpu_submit(regcmd_phys, count);
				if (err != 0) {
					goto out_unlock;
				}

				err = rknpu_cache_invalidate(out_phys, out_sync_bytes);
				if (err != 0) {
					goto out_unlock;
				}

				unpack_output_tile(out, full_n, m0, m_cur, n0, n_cur, n_aligned,
						   accumulate);
			}
		}
	}

out_unlock:
	k_mutex_unlock(&int8_matmul_lock);
	return err;
}

/* Reuse a pair of 32-element weight blocks. Zeroing the unused half of
 * the activation preserves both original Q8_0 scales without padding B.
 */
int rknpu_int8_group(const int8_t *a, const int8_t *packed, const uint16_t *scales,
		     const float *xs, float *out, uint32_t m, uint32_t k,
		     uint32_t n, uint32_t ldo, uint32_t b)
{
	uint32_t cmd, feat, weight, dst;
	int err = 0;

	if (!a || !packed || !xs || !scales || !out || !m || m > INT8_M_TILE ||
	    !n || n % 32 || ldo < n || k % 64 || b >= k / 32 ||
	    !ptr_to_phys32(dma_regcmd, &cmd) || !ptr_to_phys32(dma_feat, &feat) ||
	    !ptr_to_phys32(dma_out, &dst) || !ptr_to_phys32(packed, &weight) ||
	    !IS_ALIGNED(weight, DMA_CACHE_LINE) || n > (UINT32_MAX - weight) / 64U) {
		return -EINVAL;
	}

	k_mutex_lock(&int8_matmul_lock, K_FOREVER);
	for (uint32_t r = 0; r < m; ++r) {
		int8_t *row = dma_feat + r * 64;

		memset(row, 0, 64);
		memcpy(row + (b & 1U) * 32, a + r * k + b * 32, 32);
	}
	err = rknpu_cache_clean(feat, m * 64);
	for (uint32_t col = 0; !err && col < n; col += RKNPU_INT8_BLOCK_COLUMNS) {
		uint32_t width = MIN(RKNPU_INT8_BLOCK_COLUMNS, n - col);
		size_t bytes = MAX(m * width * sizeof(int32_t), DPU_MIN_OUT_SYNC);

		/* The CPU never writes dma_out. Discard stale lines before WDMA. */
		err = rknpu_cache_invalidate(dst, bytes);
		if (err) {
			break;
		}
		uint32_t count = build_int8_gemm_regcmd(m, 64, width, feat, weight + col * 64, dst);

		err = rknpu_submit(cmd, count);
		if (!err) {
			err = rknpu_cache_invalidate(dst, bytes);
		}
		if (err) {
			break;
		}
		/* Fuse dequantization and accumulation directly from the DMA output. */
		uint64_t start = rknpu_trace_start();
		for (uint32_t r = 0; r < m; ++r) {
			float *y = out + r * ldo + col;
			float scale = xs[r * (k / 32) + b];
			for (uint32_t j = 0; j < width; j += 4) {
				float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u16(
					vld1_u16(scales + col + j)));
				float32x4_t v = vcvtq_f32_s32(vld1q_s32(dma_out + r * width + j));
				vst1q_f32(y + j, vfmaq_f32(vld1q_f32(y + j), v, vmulq_n_f32(d, scale)));
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_DEQUANT, m);
	}
	k_mutex_unlock(&int8_matmul_lock);
	return err;
}

static inline uint32_t xorshift32_next(uint32_t *state)
{
	uint32_t x = *state;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

enum selftest_pattern {
	PATTERN_EXTREME_BOUNDARY = 0,
	PATTERN_IMPULSE_AND_PAD  = 1,
	PATTERN_MIXED_BOUNDARY   = 2,
};

struct int8_selftest_case {
	const char *name;
	int m;
	int k;
	int n;
	enum selftest_pattern pattern;
	uint32_t seed_a;
	uint32_t seed_b;
};

static void fill_selftest_inputs(const struct int8_selftest_case *tc)
{
	static const int8_t boundary_vals[8] = {
		INT8_MIN, -127, -64, -1, 0, 1, 63, INT8_MAX
	};
	uint32_t st_a = tc->seed_a;
	uint32_t st_b = tc->seed_b;
	size_t a_elems = (size_t)tc->m * (size_t)tc->k;
	size_t b_elems = (size_t)tc->n * (size_t)tc->k;

	for (size_t i = 0U; i < a_elems; ++i) {
		uint32_t r = xorshift32_next(&st_a);

		selftest_a[i] = ((r & 7U) == 0U) ? boundary_vals[(r >> 3) & 7U]
						 : (int8_t)((int)(r & 0xffU) - 128);
	}
	for (size_t i = 0U; i < b_elems; ++i) {
		uint32_t r = xorshift32_next(&st_b);

		selftest_b[i] = ((r & 7U) == 0U) ? boundary_vals[(r >> 3) & 7U]
						 : (int8_t)((int)(r & 0xffU) - 128);
	}

	if (tc->pattern == PATTERN_EXTREME_BOUNDARY) {
		/* Row 0 and Col 0: (k-1)*(-128)*(-128) + (-127)*(-127), odd exact INT32 sum. */
		memset(selftest_a, (uint8_t)INT8_MIN, (size_t)tc->k);
		selftest_a[0] = -127;
		if (tc->m > 1) {
			/* Row 1: all INT8_MIN (-128). */
			memset(selftest_a + (size_t)tc->k, (uint8_t)INT8_MIN, (size_t)tc->k);
		}
		if (tc->m > 2) {
			/* Row 2: all INT8_MAX (+127). */
			memset(selftest_a + 2U * (size_t)tc->k, (uint8_t)INT8_MAX, (size_t)tc->k);
		}
		if (tc->m > 3) {
			/* Row 3: alternating signed extremes [-128, +127, -1, +1, 0, ...]. */
			int8_t *row3 = selftest_a + 3U * (size_t)tc->k;

			for (int p = 0; p < tc->k; ++p) {
				row3[p] = boundary_vals[(uint32_t)p & 7U];
			}
		}

		if (tc->n > 0) {
			memset(selftest_b, (uint8_t)INT8_MIN, (size_t)tc->k);
			selftest_b[0] = -127;
		}
		if (tc->n > 1) {
			memset(selftest_b + (size_t)tc->k, (uint8_t)INT8_MIN, (size_t)tc->k);
		}
		if (tc->n > 2) {
			memset(selftest_b + 2U * (size_t)tc->k, (uint8_t)INT8_MAX, (size_t)tc->k);
		}
		if (tc->n > 3) {
			memset(selftest_b + 3U * (size_t)tc->k, 0, (size_t)tc->k);
		}
	} else if (tc->pattern == PATTERN_IMPULSE_AND_PAD) {
		/* Unit and extreme impulses at K lane boundaries (0, 15, 16, k-1). */
		int lanes[4] = { 0, MIN(15, tc->k - 1), MIN(16, tc->k - 1), tc->k - 1 };

		for (int r = 0; r < MIN(tc->m, 4); ++r) {
			int8_t *a_row = selftest_a + (size_t)r * (size_t)tc->k;

			memset(a_row, 0, (size_t)tc->k);
			a_row[lanes[r]] = (r & 1) ? INT8_MIN : 1;
		}
		if (tc->m > 4) {
			memset(selftest_a + 4U * (size_t)tc->k, (uint8_t)INT8_MIN, (size_t)tc->k);
		}
		if (tc->m > 5) {
			memset(selftest_a + 5U * (size_t)tc->k, (uint8_t)INT8_MAX, (size_t)tc->k);
		}
	}
}

static int run_int8_selftest_case(const struct int8_selftest_case *tc)
{
	size_t a_elems = (size_t)tc->m * (size_t)tc->k;
	size_t b_elems = (size_t)tc->n * (size_t)tc->k;
	size_t c_elems = (size_t)tc->m * (size_t)tc->n;

	if (a_elems > SELFTEST_A_ELEMS || b_elems > SELFTEST_B_ELEMS ||
	    c_elems > SELFTEST_C_ELEMS) {
		return -ENOMEM;
	}

	fill_selftest_inputs(tc);
	for (size_t i = 0U; i < c_elems; ++i) {
		selftest_out[i] = (int32_t)0xdeadbeefU;
	}

	int err = rknpu_int8_matmul(selftest_a, selftest_b, selftest_out, tc->m, tc->k, tc->n);

	if (err != 0) {
		printk("[rknpu_int8] selftest %s m=%d k=%d n=%d submit failed (%d)\n",
		       tc->name, tc->m, tc->k, tc->n, err);
		return err;
	}

	int32_t min_val = INT32_MAX;
	int32_t max_val = INT32_MIN;

	for (int i = 0; i < tc->m; ++i) {
		const int8_t *a_row = selftest_a + (size_t)i * (size_t)tc->k;
		const int32_t *c_row = selftest_out + (size_t)i * (size_t)tc->n;

		for (int j = 0; j < tc->n; ++j) {
			const int8_t *b_row = selftest_b + (size_t)j * (size_t)tc->k;
			int64_t acc = 0;

			for (int p = 0; p < tc->k; ++p) {
				acc += (int64_t)a_row[p] * (int64_t)b_row[p];
			}

			int32_t ref = (int32_t)acc;
			int32_t got = c_row[j];

			if (got != ref) {
				printk("[rknpu_int8] selftest %s m=%d k=%d n=%d mismatch at "
				       "(%d,%d): got=%d ref=%d\n",
				       tc->name, tc->m, tc->k, tc->n, i, j, (int)got, (int)ref);
				return -EIO;
			}
			if (got < min_val) {
				min_val = got;
			}
			if (got > max_val) {
				max_val = got;
			}
		}
	}

	printk("[rknpu_int8] selftest %s m=%d k=%d n=%d ok: exact match, range=[%d, %d]\n",
	       tc->name, tc->m, tc->k, tc->n, (int)min_val, (int)max_val);
	return 0;
}

int rknpu_int8_selftest(void)
{
	/*
	 * Run k=1024 before k=32 so non-zero bytes occupy dma_feat/dma_weight
	 * columns 32..1023 prior to testing k=32 -> 64 zero-padding.
	 */
	static const struct int8_selftest_case cases[] = {
		{ "q8_wide", 8, 32, 2048, PATTERN_MIXED_BOUNDARY, 0xaf038b31U, 0xa81383ffU },
		{ "q8_tail", 7, 32, 2061, PATTERN_MIXED_BOUNDARY, 0xcf333591U, 0xb57ec9adU },
		{ "extreme_k1024", 16, 1024, 128, PATTERN_EXTREME_BOUNDARY, 0x13579bdfU, 0x2468ace1U },
		{ "pad64_m1",       1,   32, 128, PATTERN_EXTREME_BOUNDARY, 0x9e3779b9U, 0x7f4a7c15U },
		{ "pad64_m2",       2,   32, 128, PATTERN_MIXED_BOUNDARY,   0x517cc1b7U, 0x27220a95U },
		{ "pad64_m7",       7,   32, 128, PATTERN_MIXED_BOUNDARY,   0x85ebca6bU, 0xc2b2ae35U },
		{ "pad64_m16",     16,   32, 128, PATTERN_IMPULSE_AND_PAD,  0xa5a5f00dU, 0x3c6ef372U },
		{ "decode_k1024",   1, 1024, 128, PATTERN_EXTREME_BOUNDARY, 0xbb67ae85U, 0x6a09e667U },
		{ "odd_m15_k1024", 15, 1024, 128, PATTERN_MIXED_BOUNDARY,   0x1f83d9abU, 0x5be0cd19U },
	};

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	k_mutex_lock(&int8_selftest_lock, K_FOREVER);
	for (size_t i = 0U; i < ARRAY_SIZE(cases); ++i) {
		err = run_int8_selftest_case(&cases[i]);
		if (err != 0) {
			break;
		}
	}
	k_mutex_unlock(&int8_selftest_lock);
	return err;
}

/* ============================================================================
 * High-Speed Full-K Per-Channel 3-Core PC-Chained W8A8 Engine
 * ============================================================================
 */

extern void llm_parallel_for(uint32_t count, uint32_t max_threads,
			     void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
	__attribute__((weak));

#define W8A8_REGCMD_SLOT_BYTES   (INT8_REGCMD_COUNT * sizeof(uint64_t))
#define W8A8_MAX_TASKS_TOTAL     1024U
#define W8A8_N_TILE_DEFAULT      RKNPU_W8A8_N_TILE_MAX
#define W8A8_ENTRIES_PER_BANK    (CBUF_BANK_BYTES / CBUF_ENTRY_BYTES)
#define W8A8_WS_REGCMD_MAX_BYTES (W8A8_MAX_TASKS_TOTAL * W8A8_REGCMD_SLOT_BYTES)
#define W8A8_WS_FEAT_MAX_BYTES   (1024U * 1024U)
#define W8A8_WS_META_BYTES       (4U * 1024U)
#define W8A8_ARGMAX_MAX_M        64U
#define W8A8_ARGMAX_SLICES       4U
#define W8A8_SPLIT_HALF_MIN_N    65536U
#define W8A8_RMSNORM_STACK_MAX   1024U
#define W8A8_DPU_SCR_PER_CORE    (128U * 1024U)
#define W8A8_DPU_OUT_OFFSET      (512U * 1024U)
#define W8A8_DPU_MIN_OUT_BYTES   (1024U * 1024U)
#define W8A8_DPU_DYN_PATCH_CAP   128U

struct w8a8_argmax_slice {
	float    best_val[W8A8_ARGMAX_MAX_M];
	uint32_t best_idx[W8A8_ARGMAX_MAX_M];
};

struct w8a8_workspace {
	uint8_t  *base;
	size_t    total_bytes;
	uint64_t *regcmd;
	uint32_t  regcmd_phys;
	uint32_t  max_tasks;
	int8_t   *feat;
	uint32_t  feat_phys;
	size_t    feat_bytes;
	float    *a_scale;
	float    *a_inv;
	int32_t  *out_i32;
	uint32_t  out_phys;
	size_t    out_bytes;
};

static struct w8a8_workspace g_w8_ws;
static struct w8a8_argmax_slice g_argmax_slices[W8A8_ARGMAX_SLICES] __aligned(DMA_CACHE_LINE);
static struct rknpu_dpu_row_patch g_w8_dyn_patches[W8A8_DPU_DYN_PATCH_CAP];
static float g_w8_ffn_mid[4U * 4096U] __aligned(DMA_CACHE_LINE);
static K_MUTEX_DEFINE(w8a8_lock);
static K_MUTEX_DEFINE(w8a8_selftest_lock);

/* Self-contained 4 MiB buffer for W8A8 selftests when no arena workspace is attached. */
static uint8_t w8a8_st_pool[4U * 1024U * 1024U] __aligned(DMA_CACHE_LINE);

static inline void w8a8_par_for(uint32_t count, uint32_t max_threads,
				void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
{
	if (count == 0U) {
		return;
	}
	if (count == 1U || max_threads <= 1U || !llm_parallel_for) {
		fn(arg, 0U, count);
		return;
	}
	llm_parallel_for(count, max_threads, fn, arg);
}

static inline bool w8_range_to_phys32(const void *ptr, uint64_t bytes, uint32_t *phys_out)
{
	uintptr_t addr = (uintptr_t)ptr;

	if (addr == 0U || bytes == 0U || addr > (uintptr_t)UINT32_MAX) {
		return false;
	}
	if ((uint64_t)addr + bytes > ((uint64_t)UINT32_MAX + 1ULL)) {
		return false;
	}
	*phys_out = (uint32_t)addr;
	return true;
}

static inline uint32_t w8_popcount3(uint32_t mask)
{
	return ((mask & 1U) ? 1U : 0U) + ((mask & 2U) ? 1U : 0U) + ((mask & 4U) ? 1U : 0U);
}

static uint32_t w8_effective_core_mask(uint32_t requested, uint32_t avail, uint32_t work_units)
{
	uint32_t mask = (requested != 0U) ? (requested & avail) : avail;

	if (mask != RKNPU_CORE_MASK_ALL && mask != RKNPU_CORE_MASK_01 &&
	    mask != RKNPU_CORE_MASK_0 && mask != RKNPU_CORE_MASK_1 &&
	    mask != RKNPU_CORE_MASK_2) {
		if ((mask & RKNPU_CORE_MASK_01) == RKNPU_CORE_MASK_01) {
			mask = RKNPU_CORE_MASK_01;
		} else if (mask & RKNPU_CORE_MASK_0) {
			mask = RKNPU_CORE_MASK_0;
		} else if (mask & RKNPU_CORE_MASK_1) {
			mask = RKNPU_CORE_MASK_1;
		} else if (mask & RKNPU_CORE_MASK_2) {
			mask = RKNPU_CORE_MASK_2;
		} else {
			return 0U;
		}
	}

	if (mask == RKNPU_CORE_MASK_ALL && work_units < 3U) {
		mask = (work_units >= 2U) ? RKNPU_CORE_MASK_01 : RKNPU_CORE_MASK_0;
	} else if (mask == RKNPU_CORE_MASK_01 && work_units < 2U) {
		mask = RKNPU_CORE_MASK_0;
	}
	return mask;
}

static inline float w8_fp16_bits_to_f32(uint16_t bits)
{
	__fp16 h;

	memcpy(&h, &bits, sizeof(h));
	return (float)h;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline int8x16_t w8_neon_quant16_f32_s8(const float *p, float inv_scale)
{
	float32x4_t sc = vdupq_n_f32(inv_scale);
	int32x4_t lo = vdupq_n_s32(-127);
	int32x4_t hi = vdupq_n_s32(127);

	int16x4_t q0 = vqmovn_s32(vmaxq_s32(lo, vminq_s32(hi,
			vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p), sc)))));
	int16x4_t q1 = vqmovn_s32(vmaxq_s32(lo, vminq_s32(hi,
			vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p + 4), sc)))));
	int16x4_t q2 = vqmovn_s32(vmaxq_s32(lo, vminq_s32(hi,
			vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p + 8), sc)))));
	int16x4_t q3 = vqmovn_s32(vmaxq_s32(lo, vminq_s32(hi,
			vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p + 12), sc)))));

	return vcombine_s8(vqmovn_s16(vcombine_s16(q0, q1)),
			   vqmovn_s16(vcombine_s16(q2, q3)));
}
#endif

static uint32_t w8a8_choose_dcomp_n_tile(uint32_t n)
{
	uint32_t n_blocks = n / WEIGHT_N_GROUP;

	if (n_blocks <= RKNPU_MAX_CORES) {
		return WEIGHT_N_GROUP;
	}
	/* Choose the smallest multiple-of-3 tile count keeping tile_n <= RKNPU_W8A8_N_TILE_MAX. */
	uint32_t min_tiles = DIV_ROUND_UP(n, RKNPU_W8A8_N_TILE_MAX);
	uint32_t target_tiles = ROUND_UP(MAX(min_tiles, RKNPU_MAX_CORES), RKNPU_MAX_CORES);

	if (target_tiles > n_blocks) {
		target_tiles = n_blocks;
	}
	uint32_t tile_blocks = DIV_ROUND_UP(n_blocks, target_tiles);
	uint32_t tile_n = tile_blocks * WEIGHT_N_GROUP;

	if (tile_n > RKNPU_W8A8_N_TILE_MAX) {
		tile_n = RKNPU_W8A8_N_TILE_MAX;
	}
	return tile_n;
}

size_t rknpu_w8a8_packed_bytes_ex(uint32_t k, uint32_t n, bool enable_dcomp)
{
	if (k < WEIGHT_K_GROUP || k > RKNPU_W8A8_MAX_K || (k % WEIGHT_K_GROUP) != 0U ||
	    n < WEIGHT_N_GROUP || (n % WEIGHT_N_GROUP) != 0U) {
		return 0U;
	}
	uint64_t w_bytes = ROUND_UP((uint64_t)k * (uint64_t)n, DMA_CACHE_LINE);
	uint64_t s_bytes = ROUND_UP((uint64_t)n * sizeof(float), DMA_CACHE_LINE);

	if (!enable_dcomp) {
		uint64_t total = w_bytes + s_bytes;

		if (total > SIZE_MAX || w_bytes > UINT32_MAX) {
			return 0U;
		}
		return (size_t)total;
	}

	uint32_t dcomp_n_tile = w8a8_choose_dcomp_n_tile(n);
	uint32_t n_tiles = DIV_ROUND_UP(n, dcomp_n_tile);
	uint64_t t_bytes = ROUND_UP((uint64_t)n_tiles * sizeof(struct rknpu_dcomp_tile),
				    DMA_CACHE_LINE);
	uint64_t stage_bytes = ROUND_UP((uint64_t)dcomp_n_tile * (uint64_t)k, DMA_CACHE_LINE);
	uint64_t total = s_bytes + t_bytes + w_bytes + stage_bytes;

	if (total > SIZE_MAX || w_bytes > UINT32_MAX) {
		return 0U;
	}
	return (size_t)total;
}

size_t rknpu_w8a8_packed_bytes(uint32_t k, uint32_t n)
{
	return rknpu_w8a8_packed_bytes_ex(k, n, false);
}

struct w8a8_pack_ctx {
	const uint8_t *q8_v2;
	int8_t *weights;
	float *scales;
	uint32_t k;
	uint32_t n;
	uint32_t nb_offset; /* Logical N/32 block offset in q8_v2 and scales */
};

static void w8a8_pack_worker(void *arg, uint32_t nb_start, uint32_t nb_end)
{
	const struct w8a8_pack_ctx *ctx = arg;
	uint32_t k = ctx->k;
	uint32_t kb_count = k / WEIGHT_K_GROUP;
	size_t row_stride = (size_t)k + (size_t)(k / 16U);

	for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
		uint32_t global_nb = ctx->nb_offset + nb;

		for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
			uint32_t row_idx = global_nb * WEIGHT_N_GROUP + nl;
			const uint8_t *row = ctx->q8_v2 + (size_t)row_idx * row_stride;
			const int8_t *q8 = (const int8_t *)row;
			const uint16_t *d16 = (const uint16_t *)(row + k);
			float peak = 0.0f;

			for (uint32_t kb = 0U; kb < kb_count; ++kb) {
				float ad = fabsf(w8_fp16_bits_to_f32(d16[kb]));

				if (ad == 0.0f) {
					continue;
				}
				int max_q = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
				int8x16_t x0 = vld1q_s8(q8 + kb * 32U);
				int8x16_t x1 = vld1q_s8(q8 + kb * 32U + 16U);
				int hi = vmaxvq_s8(vmaxq_s8(x0, x1));
				int lo = vminvq_s8(vminq_s8(x0, x1));
				max_q = (hi > -lo) ? hi : -lo;
#else
				for (uint32_t j = 0U; j < 32U; ++j) {
					int v = q8[kb * 32U + j];
					int av = (v < 0) ? -v : v;
					if (av > max_q) {
						max_q = av;
					}
				}
#endif
				float bp = (float)max_q * ad;
				if (bp > peak) {
					peak = bp;
				}
			}

			float scale = (peak > 0.0f && isfinite(peak))
					      ? MAX(peak / 127.0f, FLT_MIN)
					      : 1.0f;
			float inv_scale = (peak > 0.0f && isfinite(peak)) ? (1.0f / scale) : 0.0f;

			ctx->scales[row_idx] = scale;

			for (uint32_t kb = 0U; kb < kb_count; ++kb) {
				int8_t *dst = ctx->weights +
					      (((size_t)nb * kb_count + kb) * WEIGHT_N_GROUP + nl) *
						      WEIGHT_K_GROUP;
				float mul = w8_fp16_bits_to_f32(d16[kb]) * inv_scale;

				if (mul == 0.0f) {
					memset(dst, 0, WEIGHT_K_GROUP);
					continue;
				}

				const int8_t *src = q8 + kb * 32U;
#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t vmul = vdupq_n_f32(mul);
				int32x4_t vlo = vdupq_n_s32(-127);
				int32x4_t vhi = vdupq_n_s32(127);

				for (uint32_t j = 0U; j < 32U; j += 16U) {
					int8x16_t raw = vld1q_s8(src + j);
					int16x8_t s0 = vmovl_s8(vget_low_s8(raw));
					int16x8_t s1 = vmovl_high_s8(raw);

					int32x4_t i0 = vmaxq_s32(vlo, vminq_s32(vhi,
						vcvtaq_s32_f32(vmulq_f32(
							vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),
							vmul))));
					int32x4_t i1 = vmaxq_s32(vlo, vminq_s32(vhi,
						vcvtaq_s32_f32(vmulq_f32(
							vcvtq_f32_s32(vmovl_high_s16(s0)),
							vmul))));
					int32x4_t i2 = vmaxq_s32(vlo, vminq_s32(vhi,
						vcvtaq_s32_f32(vmulq_f32(
							vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),
							vmul))));
					int32x4_t i3 = vmaxq_s32(vlo, vminq_s32(vhi,
						vcvtaq_s32_f32(vmulq_f32(
							vcvtq_f32_s32(vmovl_high_s16(s1)),
							vmul))));

					int8x16_t q = vcombine_s8(
						vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
						vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
					vst1q_s8(dst + j, q);
				}
#else
				for (uint32_t j = 0U; j < 32U; ++j) {
					float v = roundf((float)src[j] * mul);
					int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);
					dst[j] = (int8_t)q;
				}
#endif
			}
		}
	}
}

struct w8a8_dcomp_par_ctx {
	const int8_t *native_tile;
	uint8_t *dst;
	uint32_t tile_n;
	uint32_t k;
	struct rknpu_dcomp_lane_plan plans[RKNPU_DCOMP_LANES];
	size_t lane_off[RKNPU_DCOMP_LANES];
	int lane_err[RKNPU_DCOMP_LANES];
};

static void w8a8_dcomp_plan_worker(void *arg, uint32_t lane_start, uint32_t lane_end)
{
	struct w8a8_dcomp_par_ctx *ctx = arg;

	for (uint32_t lane = lane_start; lane < lane_end; ++lane) {
		ctx->lane_err[lane] = rknpu_dcomp_plan_lane(ctx->native_tile, ctx->tile_n,
							    ctx->k, lane, &ctx->plans[lane]);
	}
}

static void w8a8_dcomp_emit_worker(void *arg, uint32_t lane_start, uint32_t lane_end)
{
	const struct w8a8_dcomp_par_ctx *ctx = arg;

	for (uint32_t lane = lane_start; lane < lane_end; ++lane) {
		rknpu_dcomp_emit_lane(ctx->native_tile, ctx->tile_n, ctx->k, lane,
				      &ctx->plans[lane], ctx->dst + ctx->lane_off[lane]);
	}
}

static int w8a8_dcomp_encode_tile_par(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
				      uint8_t *dst, size_t dst_cap, uint32_t amounts_out[16],
				      bool *compressed_out, size_t *bytes_out)
{
	size_t raw_bytes = (size_t)tile_n * (size_t)k;
	struct w8a8_dcomp_par_ctx dctx;

	memset(&dctx, 0, sizeof(dctx));
	dctx.native_tile = native_tile;
	dctx.dst = dst;
	dctx.tile_n = tile_n;
	dctx.k = k;

	w8a8_par_for(RKNPU_DCOMP_LANES, 4U, w8a8_dcomp_plan_worker, &dctx);

	size_t total_bytes = 0U;

	for (uint32_t lane = 0U; lane < RKNPU_DCOMP_LANES; ++lane) {
		if (dctx.lane_err[lane] != 0 ||
		    total_bytes > SIZE_MAX - (size_t)dctx.plans[lane].lane_bytes) {
			return -EINVAL;
		}
		dctx.lane_off[lane] = total_bytes;
		total_bytes += (size_t)dctx.plans[lane].lane_bytes;
	}

	if (total_bytes < raw_bytes) {
		if (dst_cap < total_bytes) {
			return -ENOMEM;
		}
		w8a8_par_for(RKNPU_DCOMP_LANES, 4U, w8a8_dcomp_emit_worker, &dctx);
		for (uint32_t lane = 0U; lane < RKNPU_DCOMP_LANES; ++lane) {
			amounts_out[lane] = dctx.plans[lane].amount;
		}
		*compressed_out = true;
		*bytes_out = total_bytes;
		return 0;
	}

	if (dst_cap < raw_bytes) {
		return -ENOMEM;
	}
	memcpy(dst, native_tile, raw_bytes);
	memset(amounts_out, 0, RKNPU_DCOMP_LANES * sizeof(uint32_t));
	*compressed_out = false;
	*bytes_out = raw_bytes;
	return 0;
}

int rknpu_w8a8_pack_from_q8_ex(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			       void *dst, size_t dst_cap, bool enable_dcomp,
			       struct rknpu_w8a8_matrix *out)
{
	if (!q8_v2 || !dst || !out || !IS_ALIGNED((uintptr_t)dst, DMA_CACHE_LINE)) {
		return -EINVAL;
	}

	if (!enable_dcomp) {
		size_t needed = rknpu_w8a8_packed_bytes_ex(k, n, false);

		if (needed == 0U || dst_cap < needed) {
			return -EINVAL;
		}

		uint32_t dst_phys;

		if (!w8_range_to_phys32(dst, needed, &dst_phys)) {
			return -EFAULT;
		}

		size_t w_bytes = ROUND_UP((size_t)k * (size_t)n, DMA_CACHE_LINE);
		int8_t *weights = (int8_t *)dst;
		float *scales = (float *)((uint8_t *)dst + w_bytes);

		struct w8a8_pack_ctx ctx = {
			.q8_v2 = q8_v2,
			.weights = weights,
			.scales = scales,
			.k = k,
			.n = n,
			.nb_offset = 0U,
		};

		w8a8_par_for(n / WEIGHT_N_GROUP, 4U, w8a8_pack_worker, &ctx);

		int err = rknpu_cache_clean(dst_phys, w_bytes);

		if (err != 0) {
			return err;
		}

		memset(out, 0, sizeof(*out));
		out->weights = weights;
		out->scales = scales;
		out->k = k;
		out->n = n;
		out->total_bytes = needed;
		out->weight_bytes = w_bytes;
		return 0;
	}

	size_t raw_need = rknpu_w8a8_packed_bytes_ex(k, n, false);
	size_t dcomp_need = rknpu_w8a8_packed_bytes_ex(k, n, true);

	if (raw_need == 0U || dcomp_need == 0U) {
		return -EINVAL;
	}

	uint32_t dcomp_n_tile = w8a8_choose_dcomp_n_tile(n);
	uint32_t n_tiles = DIV_ROUND_UP(n, dcomp_n_tile);
	size_t s_bytes = ROUND_UP((size_t)n * sizeof(float), DMA_CACHE_LINE);
	size_t t_bytes = ROUND_UP((size_t)n_tiles * sizeof(struct rknpu_dcomp_tile),
				  DMA_CACHE_LINE);
	size_t meta_bytes = s_bytes + t_bytes;
	size_t raw_w_bytes = ROUND_UP((size_t)k * (size_t)n, DMA_CACHE_LINE);
	size_t max_tile_bytes = ROUND_UP((size_t)dcomp_n_tile * (size_t)k, DMA_CACHE_LINE);

	if (dst_cap < meta_bytes + raw_w_bytes) {
		return -EINVAL;
	}

	uint8_t *base = (uint8_t *)dst;
	float *scales = (float *)base;
	struct rknpu_dcomp_tile *tiles = (struct rknpu_dcomp_tile *)(base + s_bytes);
	int8_t *weights = (int8_t *)(base + meta_bytes);
	uint32_t weights_phys;

	if (!w8_range_to_phys32(weights, raw_w_bytes, &weights_phys)) {
		return -EFAULT;
	}

	/* Place dedicated one-tile staging slab past raw_w_bytes when dst_cap allows. */
	int8_t *dedicated_stage = (dst_cap >= meta_bytes + raw_w_bytes + max_tile_bytes)
					  ? (int8_t *)(base + meta_bytes + raw_w_bytes)
					  : NULL;
	size_t cursor = 0U;

	for (uint32_t t = 0U; t < n_tiles; ++t) {
		uint32_t tile_n0 = t * dcomp_n_tile;
		uint32_t tile_n = MIN(dcomp_n_tile, n - tile_n0);
		size_t raw_tile_bytes = (size_t)tile_n * (size_t)k;
		int8_t *stage = dedicated_stage;

		if (!stage && cursor + raw_tile_bytes <= raw_w_bytes - raw_tile_bytes) {
			stage = weights + (raw_w_bytes - raw_tile_bytes);
		}

		if (stage) {
			struct w8a8_pack_ctx pctx = {
				.q8_v2 = q8_v2,
				.weights = stage,
				.scales = scales,
				.k = k,
				.n = tile_n,
				.nb_offset = tile_n0 / WEIGHT_N_GROUP,
			};

			w8a8_par_for(tile_n / WEIGHT_N_GROUP, 4U, w8a8_pack_worker, &pctx);

			size_t tile_bytes = 0U;
			bool compressed = false;
			int err = w8a8_dcomp_encode_tile_par(stage, tile_n, k,
							     (uint8_t *)weights + cursor,
							     raw_w_bytes - cursor,
							     tiles[t].amounts, &compressed,
							     &tile_bytes);
			if (err != 0) {
				return err;
			}
			tiles[t].offset = (uint32_t)cursor;
			tiles[t].bytes = (uint32_t)tile_bytes;
			tiles[t].compressed = compressed;
			cursor += tile_bytes;
		} else {
			/* No non-overlapping scratch slot available: pack raw tile in place. */
			struct w8a8_pack_ctx pctx = {
				.q8_v2 = q8_v2,
				.weights = weights + cursor,
				.scales = scales,
				.k = k,
				.n = tile_n,
				.nb_offset = tile_n0 / WEIGHT_N_GROUP,
			};

			w8a8_par_for(tile_n / WEIGHT_N_GROUP, 4U, w8a8_pack_worker, &pctx);
			tiles[t].offset = (uint32_t)cursor;
			tiles[t].bytes = (uint32_t)raw_tile_bytes;
			memset(tiles[t].amounts, 0, sizeof(tiles[t].amounts));
			tiles[t].compressed = false;
			cursor += raw_tile_bytes;
		}
	}

	int err = rknpu_cache_clean(weights_phys, cursor);

	if (err != 0) {
		return err;
	}

	memset(out, 0, sizeof(*out));
	out->weights = weights;
	out->scales = scales;
	out->k = k;
	out->n = n;
	out->weight_bytes = cursor;
	out->total_bytes = meta_bytes + cursor;
	out->dcomp_tiles = tiles;
	out->n_dcomp_tiles = n_tiles;
	out->dcomp_n_tile = dcomp_n_tile;
	return 0;
}

int rknpu_w8a8_pack_from_q8(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			    void *dst, size_t dst_cap,
			    struct rknpu_w8a8_matrix *out)
{
	return rknpu_w8a8_pack_from_q8_ex(q8_v2, k, n, dst, dst_cap, false, out);
}

static int w8a8_workspace_configure_locked(void *base, size_t bytes)
{
	if (!base) {
		memset(&g_w8_ws, 0, sizeof(g_w8_ws));
		return 0;
	}
	if (!IS_ALIGNED((uintptr_t)base, DMA_CACHE_LINE) || bytes < 512U * 1024U) {
		return -EINVAL;
	}

	uint32_t base_phys;
	if (!w8_range_to_phys32(base, bytes, &base_phys)) {
		return -EFAULT;
	}

	size_t reg_bytes = (bytes >= 4U * 1024U * 1024U)
				   ? ROUND_UP(W8A8_WS_REGCMD_MAX_BYTES, DMA_CACHE_LINE)
				   : ROUND_UP(128U * W8A8_REGCMD_SLOT_BYTES, DMA_CACHE_LINE);
	size_t feat_bytes = (bytes >= 4U * 1024U * 1024U) ? W8A8_WS_FEAT_MAX_BYTES
							  : (192U * 1024U);
	size_t meta_bytes = W8A8_WS_META_BYTES;

	if (reg_bytes + feat_bytes + meta_bytes + 64U * 1024U > bytes) {
		return -ENOMEM;
	}

	uint8_t *p = (uint8_t *)base;
	uint8_t *out_ptr = p + reg_bytes + feat_bytes + meta_bytes;
	uint32_t out_phys = base_phys + (uint32_t)(out_ptr - p);
	size_t out_bytes = ROUND_DOWN(bytes - (size_t)(out_ptr - p), DMA_CACHE_LINE);

	/*
	 * CPU never writes to out_i32. Clean and invalidate once on attach so no
	 * pre-existing dirty cache line can evict over future NPU WDMA writes.
	 */
	if (out_bytes > 0U) {
		int err = rknpu_cache_clean(out_phys, out_bytes);

		if (err != 0) {
			return err;
		}
		err = rknpu_cache_invalidate(out_phys, out_bytes);
		if (err != 0) {
			return err;
		}
	}

	g_w8_ws.base = p;
	g_w8_ws.total_bytes = bytes;
	g_w8_ws.regcmd = (uint64_t *)p;
	g_w8_ws.regcmd_phys = base_phys;
	g_w8_ws.max_tasks = (uint32_t)(reg_bytes / W8A8_REGCMD_SLOT_BYTES);
	p += reg_bytes;

	g_w8_ws.feat = (int8_t *)p;
	g_w8_ws.feat_phys = base_phys + (uint32_t)(p - g_w8_ws.base);
	g_w8_ws.feat_bytes = feat_bytes;
	p += feat_bytes;

	g_w8_ws.a_scale = (float *)p;
	g_w8_ws.a_inv = g_w8_ws.a_scale + 256U;
	p += meta_bytes;

	g_w8_ws.out_i32 = (int32_t *)out_ptr;
	g_w8_ws.out_phys = out_phys;
	g_w8_ws.out_bytes = out_bytes;
	return 0;
}

int rknpu_w8a8_workspace_attach(void *base, size_t bytes)
{
	if (!base || bytes < RKNPU_W8A8_MIN_WORKSPACE) {
		return -EINVAL;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	int rc = w8a8_workspace_configure_locked(base, bytes);
	k_mutex_unlock(&w8a8_lock);
	return rc;
}

/*
 * Emit exact 112-qword (108 body + 4 PC tail) native INT8->INT32 register list
 * matching upstream rk_npu_matmul_i8.cpp for NATIVE_K16_M16 input, optional
 * CNA normal-mode 16-lane DCOMP weights, and NATIVE_N4_M4 INT32 output.
 */
static int build_w8a8_native_regcmd(uint64_t *dst, uint32_t m_cur, uint32_t k,
				    uint32_t tile_n, uint32_t feat_phys,
				    uint32_t weight_phys, uint32_t out_phys,
				    const struct rknpu_dcomp_tile *dcomp,
				    uint32_t next_addr, uint32_t next_qwords)
{
	bool use_dcomp = (dcomp != NULL && dcomp->compressed);

	if (m_cur < 1U || m_cur > 128U || k < WEIGHT_K_GROUP || k > RKNPU_W8A8_MAX_K ||
	    (k % WEIGHT_K_GROUP) != 0U || tile_n < WEIGHT_N_GROUP ||
	    tile_n > RKNPU_W8A8_N_TILE_MAX || (tile_n % WEIGHT_N_GROUP) != 0U ||
	    ((feat_phys | weight_phys | out_phys) & 0xfU) != 0U ||
	    (use_dcomp && (weight_phys & (DMA_CACHE_LINE - 1U)) != 0U)) {
		return -EINVAL;
	}

	uint32_t entries = DIV_ROUND_UP(m_cur * k, CBUF_ENTRY_BYTES);
	uint32_t data_banks = MAX(1U, DIV_ROUND_UP(entries, W8A8_ENTRIES_PER_BANK));
	if (data_banks >= CBUF_TOTAL_BANKS) {
		return -EINVAL;
	}
	uint32_t cbuf_con0 = ((CBUF_TOTAL_BANKS - data_banks) << 4) | data_banks;
	uint32_t data_size0 = (m_cur << 16) | 1U;
	uint32_t data_size1 = ((k - 1U) << 16) | k;
	uint32_t dma_con2 = 0x10000000U - (m_cur * 3U);
	uint32_t dpu_format = (PREC_INT32 << 29) | (PREC_INT8 << 26) | PREC_INT8;
	uint32_t bs_ow_cfg = 0x000007fcU;
	uint32_t dcomp_ctrl = use_dcomp ? 1U : 0U;
	uint32_t dcomp_regnum = use_dcomp ? RKNPU_DCOMP_NORMAL_REGNUM : 0U;
	uint32_t idx = 0U;

	/* CNA native INT8 configuration (full-M, bit 29 = 0) with dual-write DCOMP control. */
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, dcomp_regnum);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, dcomp_ctrl);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, BIT(3) | BIT(2) | BIT(1));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, 2U << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, BIT(3) | BIT(0));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, data_size0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, data_size1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, m_cur);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_cur);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, k * tile_n);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2, (1U << 24) | (1U << 16) | tile_n);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, entries);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, 0x0000000bU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON1, 1U << 16);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON2, 1U << 16);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON3, 1U << 16);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON4, 1U << 16);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, feat_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON2, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, (15U << 16) | 15U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, 0x200U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, dma_con2);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, data_size0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, dcomp_ctrl);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, dcomp_regnum);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, weight_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		uint32_t amt = use_dcomp ? dcomp->amounts[i] : 0U;

		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, amt);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	/* CORE INT8 MAC array. */
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, (PREC_INT8 << 8) | CORE_MISC_QD_EN);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, m_cur - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, tile_n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	/* DPU native N4_M4 INT32 output writer [N/4, m_cur, 4]. */
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, (15U << 5) | (2U << 1));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, dpu_format);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, m_cur * 16U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, m_cur - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH,
			       ((tile_n - 1U) << 16) | (tile_n - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, bs_ow_cfg);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, tile_n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, m_cur - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x0383U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, m_cur << 7);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	if (idx != INT8_REGCMD_BODY_COUNT) {
		return -EFAULT;
	}
	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return 0;
}

static int w8a8_compute_a_scales(const float *a, uint32_t m, uint32_t k,
				 float *scales, float *inv_scales)
{
	for (uint32_t r = 0U; r < m; ++r) {
		const float *row = a + (size_t)r * k;
		float maxabs = 0.0f;
		uint32_t j = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
		float32x4_t vmax = vdupq_n_f32(0.0f);
		uint32x4_t invalid = vdupq_n_u32(0U);
		uint32x4_t absmask = vdupq_n_u32(0x7fffffffU);
		uint32x4_t infbits = vdupq_n_u32(0x7f800000U);

		for (; j + 4U <= k; j += 4U) {
			float32x4_t x = vld1q_f32(row + j);
			uint32x4_t bits = vandq_u32(vreinterpretq_u32_f32(x), absmask);

			invalid = vorrq_u32(invalid, vcgeq_u32(bits, infbits));
			vmax = vmaxq_f32(vmax, vabsq_f32(x));
		}
		if (vmaxvq_u32(invalid) != 0U) {
			return -EINVAL;
		}
		maxabs = vmaxvq_f32(vmax);
#endif
		for (; j < k; ++j) {
			float v = row[j];

			if (!isfinite(v)) {
				return -EINVAL;
			}
			float av = fabsf(v);
			if (av > maxabs) {
				maxabs = av;
			}
		}

		float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);
		scales[r] = s;
		inv_scales[r] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	}
	return 0;
}

struct w8a8_quant_ctx {
	const float *a;
	const float *a_inv;
	int8_t *feat;
	uint32_t m_chunk;
	uint32_t k;
};

static void w8a8_quant_native_worker(void *arg, uint32_t kb_start, uint32_t kb_end)
{
	const struct w8a8_quant_ctx *ctx = arg;
	uint32_t m_chunk = ctx->m_chunk;
	uint32_t k = ctx->k;

	for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
		uint32_t k0 = kb * 16U;

		for (uint32_t r = 0U; r < m_chunk; ++r) {
			const float *src = ctx->a + (size_t)r * k + k0;
			int8_t *dst = ctx->feat + ((size_t)kb * m_chunk + r) * 16U;
			float inv = ctx->a_inv[r];

#if defined(__aarch64__) && defined(__ARM_NEON)
			vst1q_s8(dst, w8_neon_quant16_f32_s8(src, inv));
#else
			for (uint32_t j = 0U; j < 16U; ++j) {
				float v = roundf(src[j] * inv);
				int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);
				dst[j] = (int8_t)q;
			}
#endif
		}
	}
}

static inline void w8a8_invalidate(void *addr, size_t bytes)
{
	uint64_t start = rknpu_trace_start();

	sys_cache_data_invd_range(addr, bytes);
	rknpu_trace_end(start, RKNPU_TRK_DMA, OP_CACHE_INV, bytes);
}

struct w8a8_dequant_ctx {
	const int32_t *src;
	const float *w_scales;
	const float *a_scales;
	float *out;
	uint32_t m_chunk;
	uint32_t ldo;
	bool add_residual;
};

static void w8a8_dequant_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	const struct w8a8_dequant_ctx *ctx = arg;
	uint32_t m_chunk = ctx->m_chunk;

	if (m_chunk == 1U) {
		float as_val = ctx->a_scales[0];
#if defined(__aarch64__) && defined(__ARM_NEON)
		float32x4_t as = vdupq_n_f32(as_val);
#endif
		/* Invalidate 4 KiB (64 * 64B) chunks immediately before reading into L1D. */
		for (uint32_t blk = g16_start; blk < g16_end; blk += 64U) {
			uint32_t end = MIN(blk + 64U, g16_end);

			w8a8_invalidate((void *)(uintptr_t)(ctx->src + (size_t)blk * 16U),
					(size_t)(end - blk) * 64U);

			for (uint32_t g16 = blk; g16 < end; ++g16) {
				uint32_t n0 = g16 * 16U;
				const int32_t *sp = ctx->src + n0;
				const float *ws = ctx->w_scales + n0;
				float *dp = ctx->out + n0;
#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp)), as),
							   vld1q_f32(ws));
				float32x4_t y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 4)), as),
							   vld1q_f32(ws + 4));
				float32x4_t y2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 8)), as),
							   vld1q_f32(ws + 8));
				float32x4_t y3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 12)), as),
							   vld1q_f32(ws + 12));
				if (ctx->add_residual) {
					y0 = vaddq_f32(vld1q_f32(dp), y0);
					y1 = vaddq_f32(vld1q_f32(dp + 4), y1);
					y2 = vaddq_f32(vld1q_f32(dp + 8), y2);
					y3 = vaddq_f32(vld1q_f32(dp + 12), y3);
				}
				vst1q_f32(dp, y0);
				vst1q_f32(dp + 4, y1);
				vst1q_f32(dp + 8, y2);
				vst1q_f32(dp + 12, y3);
#else
				for (uint32_t j = 0U; j < 16U; ++j) {
					float y = ((float)sp[j] * as_val) * ws[j];

					dp[j] = ctx->add_residual ? (dp[j] + y) : y;
				}
#endif
			}
		}
		return;
	}

	/* Batched native N4_M4 layout: each g16 spans m_chunk * 64B (always 64B-aligned). */
	uint32_t chunk_g16 = MAX(1U, 64U / m_chunk);

	for (uint32_t blk = g16_start; blk < g16_end; blk += chunk_g16) {
		uint32_t end = MIN(blk + chunk_g16, g16_end);

		w8a8_invalidate(
			(void *)(uintptr_t)(ctx->src + (size_t)blk * m_chunk * 16U),
			(size_t)(end - blk) * m_chunk * 64U);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 4U;
			const float *ws = ctx->w_scales + n0;

#if defined(__aarch64__) && defined(__ARM_NEON)
			float32x4_t w0 = vld1q_f32(ws);
			float32x4_t w1 = vld1q_f32(ws + 4);
			float32x4_t w2 = vld1q_f32(ws + 8);
			float32x4_t w3 = vld1q_f32(ws + 12);

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				float32x4_t as = vdupq_n_f32(ctx->a_scales[r]);
				const int32_t *s0 = ctx->src + ((size_t)nb0 * m_chunk + r) * 4U;
				const int32_t *s1 = ctx->src + ((size_t)(nb0 + 1U) * m_chunk + r) * 4U;
				const int32_t *s2 = ctx->src + ((size_t)(nb0 + 2U) * m_chunk + r) * 4U;
				const int32_t *s3 = ctx->src + ((size_t)(nb0 + 3U) * m_chunk + r) * 4U;
				float *dp = ctx->out + (size_t)r * ctx->ldo + n0;

				float32x4_t y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0)), as), w0);
				float32x4_t y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s1)), as), w1);
				float32x4_t y2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s2)), as), w2);
				float32x4_t y3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s3)), as), w3);
				if (ctx->add_residual) {
					y0 = vaddq_f32(vld1q_f32(dp), y0);
					y1 = vaddq_f32(vld1q_f32(dp + 4), y1);
					y2 = vaddq_f32(vld1q_f32(dp + 8), y2);
					y3 = vaddq_f32(vld1q_f32(dp + 12), y3);
				}
				vst1q_f32(dp, y0);
				vst1q_f32(dp + 4, y1);
				vst1q_f32(dp + 8, y2);
				vst1q_f32(dp + 12, y3);
			}
#else
			for (uint32_t r = 0U; r < m_chunk; ++r) {
				float as = ctx->a_scales[r];
				float *dp = ctx->out + (size_t)r * ctx->ldo + n0;

				for (uint32_t sub = 0U; sub < 4U; ++sub) {
					const int32_t *sp = ctx->src +
							    ((size_t)(nb0 + sub) * m_chunk + r) * 4U;
					for (uint32_t j = 0U; j < 4U; ++j) {
						uint32_t c = sub * 4U + j;
						float y = ((float)sp[j] * as) * ws[c];

						dp[c] = ctx->add_residual ? (dp[c] + y) : y;
					}
				}
			}
#endif
		}
	}
}

struct w8a8_argmax_ctx {
	const int32_t *src;
	const float *w_scales;
	struct w8a8_argmax_slice *slices;
	uint32_t start_g16;
	uint32_t total_g16;
	uint32_t n_slices;
	uint32_t m_chunk;
};

static void w8a8_argmax_m1_worker(void *arg, uint32_t s_start, uint32_t s_end)
{
	const struct w8a8_argmax_ctx *ctx = arg;

	for (uint32_t s = s_start; s < s_end; ++s) {
		uint32_t g0 = ctx->start_g16 +
			      (uint32_t)(((uint64_t)ctx->total_g16 * s) / ctx->n_slices);
		uint32_t g1 = ctx->start_g16 +
			      (uint32_t)(((uint64_t)ctx->total_g16 * (s + 1U)) / ctx->n_slices);
		float best_val = -INFINITY;
		uint32_t best_idx = UINT32_MAX;

		for (uint32_t blk = g0; blk < g1; blk += 64U) {
			uint32_t end = MIN(blk + 64U, g1);

			w8a8_invalidate(
				(void *)(uintptr_t)(ctx->src + (size_t)blk * 16U),
				(size_t)(end - blk) * 64U);

			for (uint32_t g = blk; g < end; ++g) {
				uint32_t off = g * 16U;
				const int32_t *sp = ctx->src + off;
				const float *ws = ctx->w_scales + off;
#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t y0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp)),
							   vld1q_f32(ws));
				float32x4_t y1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 4)),
							   vld1q_f32(ws + 4));
				float32x4_t y2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 8)),
							   vld1q_f32(ws + 8));
				float32x4_t y3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp + 12)),
							   vld1q_f32(ws + 12));
				float32x4_t mx = vmaxq_f32(vmaxq_f32(y0, y1), vmaxq_f32(y2, y3));

				if (__builtin_expect(vmaxvq_f32(mx) >= best_val, 0)) {
					float tmp[16];

					vst1q_f32(tmp, y0);
					vst1q_f32(tmp + 4, y1);
					vst1q_f32(tmp + 8, y2);
					vst1q_f32(tmp + 12, y3);
					for (uint32_t j = 0U; j < 16U; ++j) {
						uint32_t idx = off + j;

						if (tmp[j] > best_val ||
						    (tmp[j] == best_val && idx < best_idx)) {
							best_val = tmp[j];
							best_idx = idx;
						}
					}
				}
#else
				for (uint32_t j = 0U; j < 16U; ++j) {
					float y = (float)sp[j] * ws[j];
					uint32_t idx = off + j;

					if (y > best_val || (y == best_val && idx < best_idx)) {
						best_val = y;
						best_idx = idx;
					}
				}
#endif
			}
		}

		ctx->slices[s].best_val[0] = best_val;
		ctx->slices[s].best_idx[0] = best_idx;
	}
}

static void w8a8_argmax_batch_worker(void *arg, uint32_t s_start, uint32_t s_end)
{
	const struct w8a8_argmax_ctx *ctx = arg;
	uint32_t m_chunk = ctx->m_chunk;
	uint32_t chunk_g16 = MAX(1U, 64U / m_chunk);

	for (uint32_t s = s_start; s < s_end; ++s) {
		uint32_t g0 = (uint32_t)(((uint64_t)ctx->total_g16 * s) / ctx->n_slices);
		uint32_t g1 = (uint32_t)(((uint64_t)ctx->total_g16 * (s + 1U)) / ctx->n_slices);
		float *best_val = ctx->slices[s].best_val;
		uint32_t *best_idx = ctx->slices[s].best_idx;

		for (uint32_t r = 0U; r < m_chunk; ++r) {
			best_val[r] = -INFINITY;
			best_idx[r] = UINT32_MAX;
		}

		for (uint32_t blk = g0; blk < g1; blk += chunk_g16) {
			uint32_t end = MIN(blk + chunk_g16, g1);

			w8a8_invalidate(
				(void *)(uintptr_t)(ctx->src + (size_t)blk * m_chunk * 16U),
				(size_t)(end - blk) * m_chunk * 64U);

			for (uint32_t g = blk; g < end; ++g) {
				uint32_t n0 = g * 16U;
				uint32_t nb0 = g * 4U;
				const float *ws = ctx->w_scales + n0;

#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t w0 = vld1q_f32(ws);
				float32x4_t w1 = vld1q_f32(ws + 4);
				float32x4_t w2 = vld1q_f32(ws + 8);
				float32x4_t w3 = vld1q_f32(ws + 12);

				for (uint32_t r = 0U; r < m_chunk; ++r) {
					const int32_t *s0 = ctx->src +
							    ((size_t)nb0 * m_chunk + r) * 4U;
					const int32_t *s1 = ctx->src +
							    ((size_t)(nb0 + 1U) * m_chunk + r) * 4U;
					const int32_t *s2 = ctx->src +
							    ((size_t)(nb0 + 2U) * m_chunk + r) * 4U;
					const int32_t *s3 = ctx->src +
							    ((size_t)(nb0 + 3U) * m_chunk + r) * 4U;

					float32x4_t y0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0)), w0);
					float32x4_t y1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s1)), w1);
					float32x4_t y2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s2)), w2);
					float32x4_t y3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s3)), w3);
					float32x4_t mx = vmaxq_f32(vmaxq_f32(y0, y1),
								   vmaxq_f32(y2, y3));

					if (__builtin_expect(vmaxvq_f32(mx) >= best_val[r], 0)) {
						float tmp[16];

						vst1q_f32(tmp, y0);
						vst1q_f32(tmp + 4, y1);
						vst1q_f32(tmp + 8, y2);
						vst1q_f32(tmp + 12, y3);
						for (uint32_t j = 0U; j < 16U; ++j) {
							uint32_t idx = n0 + j;

							if (tmp[j] > best_val[r] ||
							    (tmp[j] == best_val[r] &&
							     idx < best_idx[r])) {
								best_val[r] = tmp[j];
								best_idx[r] = idx;
							}
						}
					}
				}
#else
				for (uint32_t r = 0U; r < m_chunk; ++r) {
					for (uint32_t sub = 0U; sub < 4U; ++sub) {
						const int32_t *sp = ctx->src +
								    ((size_t)(nb0 + sub) * m_chunk + r) * 4U;
						for (uint32_t j = 0U; j < 4U; ++j) {
							uint32_t c = sub * 4U + j;
							uint32_t idx = n0 + c;
							float y = (float)sp[j] * ws[c];

							if (y > best_val[r] ||
							    (y == best_val[r] &&
							     idx < best_idx[r])) {
								best_val[r] = y;
								best_idx[r] = idx;
							}
						}
					}
				}
#endif
			}
		}
	}
}

static inline uint32_t w8a8_bucket_m_chunk(uint32_t b)
{
	return (b == 7U) ? 3U : (1U << b);
}

static inline int w8a8_m_bucket_idx(uint32_t m_chunk)
{
	if (m_chunk == 3U) {
		return 7;
	}
	if (m_chunk == 0U || m_chunk > 64U ||
	    (m_chunk & (m_chunk - 1U)) != 0U) {
		return -1;
	}
	return __builtin_ctz(m_chunk);
}

static uint32_t w8a8_cbuf_max_rows(uint32_t k)
{
	/* Match upstream I8TilePlan CBUF budget for native A. */
	uint32_t group_bytes = k * WEIGHT_N_GROUP;
	uint32_t weight_banks = DIV_ROUND_UP(group_bytes, CBUF_BANK_BYTES) +
				(((group_bytes % CBUF_BANK_BYTES) != 0U) ? 1U : 0U);
	if (weight_banks >= CBUF_TOTAL_BANKS) {
		return 0U;
	}
	uint32_t data_budget = MIN(4U, CBUF_TOTAL_BANKS - weight_banks);
	uint32_t cbuf_rows = MIN(128U, (data_budget * CBUF_BANK_BYTES) / k);

	if (cbuf_rows >= 4U) {
		cbuf_rows = (cbuf_rows / 4U) * 4U;
	}
	return cbuf_rows;
}

static uint32_t w8a8_max_m_chunk(uint32_t k, uint32_t n)
{
	uint32_t cbuf_rows = w8a8_cbuf_max_rows(k);

	if (cbuf_rows == 0U) {
		return 0U;
	}

	uint32_t feat_rows = (uint32_t)(g_w8_ws.feat_bytes / k);
	uint32_t out_rows = (uint32_t)(g_w8_ws.out_bytes / ((size_t)n * sizeof(int32_t)));
	uint32_t max_m = MIN(cbuf_rows, MIN(feat_rows, out_rows));

	/* Clamp >= 16 to a power of 2 <= 64 so M=32/64 split into baked chunks. */
	if (max_m >= 16U) {
		uint32_t pow2 = 16U;

		while ((pow2 << 1U) <= max_m && (pow2 << 1U) <= W8A8_ARGMAX_MAX_M) {
			pow2 <<= 1U;
		}
		max_m = pow2;
	}
	return max_m;
}

static int w8a8_validate_matrix(const struct rknpu_w8a8_matrix *w, uint32_t *weights_phys_out,
				uint32_t *work_units_out)
{
	if (!w || !w->weights || !w->scales ||
	    w->k < WEIGHT_K_GROUP || w->k > RKNPU_W8A8_MAX_K || (w->k % WEIGHT_K_GROUP) != 0U ||
	    w->n < WEIGHT_N_GROUP || (w->n % WEIGHT_N_GROUP) != 0U) {
		return -EINVAL;
	}

	uint64_t w_span = (w->weight_bytes != 0U) ? (uint64_t)w->weight_bytes
						  : ((uint64_t)w->k * (uint64_t)w->n);
	uint32_t weights_phys;

	if (!w8_range_to_phys32(w->weights, w_span, &weights_phys)) {
		return -EFAULT;
	}

	if (w->dcomp_tiles != NULL) {
		if (w->n_dcomp_tiles == 0U || w->dcomp_n_tile < WEIGHT_N_GROUP ||
		    w->dcomp_n_tile > RKNPU_W8A8_N_TILE_MAX ||
		    (w->dcomp_n_tile % WEIGHT_N_GROUP) != 0U ||
		    DIV_ROUND_UP(w->n, w->dcomp_n_tile) != w->n_dcomp_tiles ||
		    !IS_ALIGNED(weights_phys, DMA_CACHE_LINE)) {
			return -EINVAL;
		}
		if (work_units_out) {
			*work_units_out = w->n_dcomp_tiles;
		}
	} else if (work_units_out) {
		*work_units_out = w->n / WEIGHT_N_GROUP;
	}

	if (weights_phys_out) {
		*weights_phys_out = weights_phys;
	}
	return 0;
}

static uint32_t w8a8_split_col_for_mask(const struct rknpu_w8a8_matrix *w, uint32_t eff_mask,
					uint32_t *split_tile_out)
{
	if (w->n < W8A8_SPLIT_HALF_MIN_N || (w->n % 128U) != 0U) {
		return 0U;
	}
	if (w->dcomp_tiles != NULL) {
		uint32_t n_tiles = w->n_dcomp_tiles;
		uint32_t n_cores = w8_popcount3(eff_mask);

		if (n_tiles < 2U || n_cores == 0U) {
			return 0U;
		}
		uint32_t split_tile;

		if (n_tiles >= 2U * n_cores) {
			split_tile = DIV_ROUND_UP(n_tiles / 2U, n_cores) * n_cores;
			if (split_tile >= n_tiles) {
				split_tile = n_tiles - n_cores;
			}
		} else {
			split_tile = n_tiles / 2U;
		}
		uint32_t split_col = split_tile * w->dcomp_n_tile;

		if (split_col == 0U || split_col >= w->n || (split_col % 16U) != 0U) {
			return 0U;
		}
		if (split_tile_out) {
			*split_tile_out = split_tile;
		}
		return split_col;
	}
	if (split_tile_out) {
		*split_tile_out = 0U;
	}
	return w->n / 2U;
}

static uint32_t w8a8_count_tasks_range(const struct rknpu_w8a8_matrix *w, uint32_t eff_mask,
				       uint32_t range_count)
{
	if (w->dcomp_tiles != NULL) {
		return range_count;
	}

	uint32_t n_blocks = range_count / WEIGHT_N_GROUP;
	uint32_t n_cores = w8_popcount3(eff_mask);
	uint32_t total = 0U;
	uint32_t logical_core = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff_mask & BIT(c))) {
			continue;
		}
		uint32_t core_blocks = (n_blocks / n_cores) +
				       ((logical_core < (n_blocks % n_cores)) ? 1U : 0U);
		uint32_t core_cols = core_blocks * WEIGHT_N_GROUP;

		total += DIV_ROUND_UP(core_cols, W8A8_N_TILE_DEFAULT);
		logical_core++;
	}
	return total;
}

static uint32_t w8a8_count_tasks(const struct rknpu_w8a8_matrix *w, uint32_t eff_mask)
{
	return w8a8_count_tasks_range(w, eff_mask,
				      w->dcomp_tiles ? w->n_dcomp_tiles : w->n);
}

static int w8a8_build_chains_range(const struct rknpu_w8a8_matrix *w, uint32_t weights_phys,
				   uint32_t m_chunk, uint32_t eff_mask,
				   uint32_t range_start, uint32_t range_count,
				   uint32_t feat_phys, uint32_t out_phys,
				   uint64_t *cmd_buf, uint32_t cmd_phys, uint32_t max_tasks,
				   struct rknpu_core_chain chains[RKNPU_MAX_CORES],
				   uint32_t *tasks_used_out, bool for_baked)
{
	memset(chains, 0, sizeof(struct rknpu_core_chain) * RKNPU_MAX_CORES);

	uint32_t n_cores = w8_popcount3(eff_mask);
	uint32_t task_cursor = 0U;
	uint32_t logical_core = 0U;
	int first_core = -1;

	if (w->dcomp_tiles != NULL) {
		uint32_t n_tiles = range_count;
		uint32_t tile_cursor = range_start;
		uint64_t w_span = (w->weight_bytes != 0U) ? (uint64_t)w->weight_bytes
							  : ((uint64_t)w->k * (uint64_t)w->n);

		if (n_tiles == 0U || range_start > w->n_dcomp_tiles ||
		    n_tiles > w->n_dcomp_tiles - range_start) {
			return -EINVAL;
		}

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(eff_mask & BIT(c))) {
				continue;
			}
			if (first_core < 0) {
				first_core = (int)c;
			}
			uint32_t core_tasks = (n_tiles / n_cores) +
					      ((logical_core < (n_tiles % n_cores)) ? 1U : 0U);

			if (core_tasks == 0U || core_tasks > RKNPU_MAX_CHAIN_TASKS ||
			    task_cursor + core_tasks > max_tasks) {
				return -ENOMEM;
			}

			uint32_t core_first_task = task_cursor;

			for (uint32_t local_idx = 0U; local_idx < core_tasks; ++local_idx) {
				uint32_t t = tile_cursor + local_idx;
				const struct rknpu_dcomp_tile *tile = &w->dcomp_tiles[t];
				uint32_t tile_n0 = t * w->dcomp_n_tile;
				uint32_t tile_n = MIN(w->dcomp_n_tile, w->n - tile_n0);

				if ((uint64_t)tile->offset + (uint64_t)tile->bytes > w_span ||
				    !IS_ALIGNED(tile->offset, DMA_CACHE_LINE)) {
					return -EINVAL;
				}

				uint32_t b_phys = weights_phys + tile->offset;
				uint32_t c_phys = out_phys +
						  (uint32_t)((size_t)tile_n0 * m_chunk *
							     sizeof(int32_t));
				uint32_t slot = task_cursor + local_idx;
				bool is_last = (local_idx + 1U == core_tasks);
				uint32_t next_addr = is_last ? 0U :
					(cmd_phys + (slot + 1U) * W8A8_REGCMD_SLOT_BYTES);
				uint32_t next_qw = is_last ? 0U : INT8_REGCMD_COUNT;

				int err = build_w8a8_native_regcmd(
					cmd_buf + (size_t)slot * INT8_REGCMD_COUNT,
					m_chunk, w->k, tile_n, feat_phys,
					b_phys, c_phys, tile, next_addr, next_qw);
				if (err != 0) {
					return err;
				}
			}

			chains[c].first_addr = cmd_phys + core_first_task * W8A8_REGCMD_SLOT_BYTES;
			chains[c].first_qwords = INT8_REGCMD_COUNT;
			chains[c].task_count = core_tasks;
			chains[c].done_mask = RKNPU_INT_DPU_DONE;

			task_cursor += core_tasks;
			tile_cursor += core_tasks;
			logical_core++;
		}
	} else {
		if (range_count == 0U || (range_start % WEIGHT_N_GROUP) != 0U ||
		    (range_count % WEIGHT_N_GROUP) != 0U || range_start > w->n ||
		    range_count > w->n - range_start) {
			return -EINVAL;
		}
		uint32_t n_blocks = range_count / WEIGHT_N_GROUP;
		uint32_t nb_cursor = 0U;

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(eff_mask & BIT(c))) {
				continue;
			}
			if (first_core < 0) {
				first_core = (int)c;
			}
			uint32_t core_blocks = (n_blocks / n_cores) +
					       ((logical_core < (n_blocks % n_cores)) ? 1U : 0U);
			uint32_t core_n0 = range_start + nb_cursor * WEIGHT_N_GROUP;
			uint32_t core_n1 = core_n0 + core_blocks * WEIGHT_N_GROUP;
			uint32_t core_tasks = DIV_ROUND_UP(core_n1 - core_n0, W8A8_N_TILE_DEFAULT);

			if (core_tasks == 0U || core_tasks > RKNPU_MAX_CHAIN_TASKS ||
			    task_cursor + core_tasks > max_tasks) {
				return -ENOMEM;
			}

			uint32_t core_first_task = task_cursor;
			uint32_t local_idx = 0U;

			for (uint32_t tile_n0 = core_n0; tile_n0 < core_n1;) {
				uint32_t tile_n = MIN(W8A8_N_TILE_DEFAULT, core_n1 - tile_n0);
				uint32_t b_phys = weights_phys + (uint32_t)((size_t)tile_n0 * w->k);
				uint32_t c_phys = out_phys +
						  (uint32_t)((size_t)tile_n0 * m_chunk *
							     sizeof(int32_t));
				uint32_t slot = task_cursor + local_idx;
				bool is_last = (local_idx + 1U == core_tasks);
				uint32_t next_addr = is_last ? 0U :
					(cmd_phys + (slot + 1U) * W8A8_REGCMD_SLOT_BYTES);
				uint32_t next_qw = is_last ? 0U : INT8_REGCMD_COUNT;

				int err = build_w8a8_native_regcmd(
					cmd_buf + (size_t)slot * INT8_REGCMD_COUNT,
					m_chunk, w->k, tile_n, feat_phys,
					b_phys, c_phys, NULL, next_addr, next_qw);
				if (err != 0) {
					return err;
				}
				tile_n0 += tile_n;
				local_idx++;
			}

			chains[c].first_addr = cmd_phys + core_first_task * W8A8_REGCMD_SLOT_BYTES;
			chains[c].first_qwords = INT8_REGCMD_COUNT;
			chains[c].task_count = core_tasks;
			chains[c].done_mask = RKNPU_INT_DPU_DONE;

			task_cursor += core_tasks;
			nb_cursor += core_blocks;
			logical_core++;
		}
	}

	/* Coalesce dynamic regcmd clean onto the first active core (1 clean instead of 3). */
	if (!for_baked && first_core >= 0 && task_cursor > 0U) {
		chains[first_core].clean_addr = cmd_phys;
		chains[first_core].clean_bytes =
			(uint32_t)ROUND_UP((size_t)task_cursor * W8A8_REGCMD_SLOT_BYTES,
					   DMA_CACHE_LINE);
	}
	if (tasks_used_out) {
		*tasks_used_out = task_cursor;
	}
	return 0;
}

static int w8a8_build_chains(const struct rknpu_w8a8_matrix *w, uint32_t weights_phys,
			     uint32_t m_chunk, uint32_t eff_mask,
			     uint32_t feat_phys, uint32_t out_phys,
			     uint64_t *cmd_buf, uint32_t cmd_phys, uint32_t max_tasks,
			     struct rknpu_core_chain chains[RKNPU_MAX_CORES],
			     uint32_t *tasks_used_out, bool for_baked)
{
	return w8a8_build_chains_range(w, weights_phys, m_chunk, eff_mask,
				       0U, w->dcomp_tiles ? w->n_dcomp_tiles : w->n,
				       feat_phys, out_phys, cmd_buf, cmd_phys, max_tasks,
				       chains, tasks_used_out, for_baked);
}

static bool w8a8_dpu_is_silu_eligible(const struct rknpu_w8a8_matrix *w)
{
	if (!w || w->n < 1024U || w->n > RKNPU_DPU_MAX_CHANNELS || (w->n % 1024U) != 0U) {
		return false;
	}
	if (w->dcomp_tiles != NULL) {
		return (w->dcomp_n_tile % RKNPU_DPU_SILU_CHANNELS) == 0U;
	}
	return false;
}

static size_t w8a8_dpu_chain_bytes_and_patches(const struct rknpu_w8a8_matrix *w,
					       uint32_t eff_mask, uint32_t m_chunk,
					       bool is_silu, uint32_t *patches_out)
{
	uint32_t n_tiles = w->dcomp_tiles ? w->n_dcomp_tiles : w8a8_count_tasks(w, eff_mask);
	uint32_t dpu_tasks = 0U;

	if (is_silu) {
		uint32_t half_n = w->n / 2U;

		for (uint32_t t = 0U; t < n_tiles; ++t) {
			uint32_t tn0 = t * w->dcomp_n_tile;
			uint32_t tn = MIN(w->dcomp_n_tile, w->n - tn0);
			uint32_t col = tn0;

			while (col < tn0 + tn) {
				if (col < half_n) {
					col += RKNPU_DPU_SILU_CHANNELS;
				} else {
					col = tn0 + tn;
				}
				dpu_tasks += m_chunk;
			}
		}
	} else {
		dpu_tasks = n_tiles * m_chunk;
	}

	if (patches_out) {
		*patches_out = dpu_tasks;
	}
	size_t cmd_b = (size_t)n_tiles * RKNPU_DPU_GEMM_SLOT_QWORDS * sizeof(uint64_t) +
		       (size_t)dpu_tasks * RKNPU_DPU_RDMA_SLOT_QWORDS * sizeof(uint64_t);
	return ROUND_UP(cmd_b, DMA_CACHE_LINE);
}

static int w8a8_dpu_build_chains(const struct rknpu_w8a8_matrix *w, uint32_t weights_phys,
				 uint32_t m_chunk, uint32_t eff_mask, bool is_silu,
				 uint32_t feat_phys, uint32_t scr_base_phys,
				 uint32_t out_phys, uint32_t coeff_phys,
				 uint32_t nrdma_phys, uint32_t up_coeff_phys,
				 uint8_t *cmd_buf, uint32_t cmd_phys, size_t cmd_cap,
				 struct rknpu_dpu_row_patch *patch_buf, uint32_t patch_cap,
				 struct rknpu_core_chain chains[RKNPU_MAX_CORES],
				 uint32_t *patch_cnt_out, size_t *bytes_used_out)
{
	memset(chains, 0, sizeof(struct rknpu_core_chain) * RKNPU_MAX_CORES);
	if (!w->dcomp_tiles && is_silu) {
		return -ENOTSUP;
	}

	uint32_t n_cores = w8_popcount3(eff_mask);
	uint32_t half_n = w->n / 2U;
	uint16_t f16_1 = rknpu_dpu_f32_to_f16_bits(1.0f);
	size_t gemm_bytes = RKNPU_DPU_GEMM_SLOT_QWORDS * sizeof(uint64_t);
	size_t rdma_bytes = RKNPU_DPU_RDMA_SLOT_QWORDS * sizeof(uint64_t);
	size_t byte_cur = 0U;
	uint32_t patch_cur = 0U;
	uint32_t lcore = 0U;

	if (w->dcomp_tiles != NULL) {
		uint32_t n_tiles = w->n_dcomp_tiles;
		uint32_t tile_cur = 0U;

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(eff_mask & BIT(c))) {
				continue;
			}
			uint32_t c_tiles = (n_tiles / n_cores) +
					   ((lcore < (n_tiles % n_cores)) ? 1U : 0U);
			uint32_t c_scr = scr_base_phys + lcore * W8A8_DPU_SCR_PER_CORE;
			uint32_t first_phys = cmd_phys + (uint32_t)byte_cur;
			uint32_t first_qw = 0U;
			uint32_t c_tasks = 0U;
			uint64_t *prev_tail = NULL;
			uint32_t prev_en = 0U;

			for (uint32_t lt = 0U; lt < c_tiles; ++lt) {
				uint32_t t = tile_cur + lt;
				const struct rknpu_dcomp_tile *tile = &w->dcomp_tiles[t];
				uint32_t tn0 = t * w->dcomp_n_tile;
				uint32_t tn = MIN(w->dcomp_n_tile, w->n - tn0);

				if (byte_cur + gemm_bytes > cmd_cap) {
					return -ENOMEM;
				}
				uint64_t *g_slot = (uint64_t *)(cmd_buf + byte_cur);
				uint32_t g_phys = cmd_phys + (uint32_t)byte_cur;
				uint32_t g_qw = rknpu_dpu_emit_w8a8_gemm_dcomp(
					g_slot, m_chunk, w->k, tn, feat_phys,
					weights_phys + tile->offset, c_scr, tile,
					true, 0U, 0U);

				if (prev_tail) {
					rknpu_write_pc_tail(prev_tail, g_phys, g_qw, prev_en);
				} else {
					first_qw = g_qw;
				}
				prev_tail = g_slot + g_qw - RKNPU_PC_TAIL_COUNT;
				prev_en = PC_OP_ENABLE_CNA_CORE_DPU;
				byte_cur += gemm_bytes;
				c_tasks++;

				for (uint32_t r = 0U; r < m_chunk; ++r) {
					if (!is_silu) {
						if (byte_cur + rdma_bytes > cmd_cap ||
						    patch_cur >= patch_cap) {
							return -ENOMEM;
						}
						uint64_t *d_slot = (uint64_t *)(cmd_buf + byte_cur);
						uint32_t d_phys = cmd_phys + (uint32_t)byte_cur;
						uint32_t bs_i = 0U, bn_c_i = 0U, bn_m_i = 0U;
						uint32_t d_qw = rknpu_dpu_emit_dequant_task(
							d_slot, m_chunk, tn,
							c_scr + r * 16U,
							coeff_phys + tn0 * 4U,
							out_phys + (uint32_t)(((size_t)r * w->n +
									       tn0) * 4U),
							f16_1, 0U, 0U, 0U,
							&bs_i, &bn_c_i, &bn_m_i);

						rknpu_write_pc_tail(prev_tail, d_phys, d_qw, prev_en);
						prev_tail = d_slot + d_qw - RKNPU_PC_TAIL_COUNT;
						prev_en = PC_OP_ENABLE_DPU_RDMA;

						patch_buf[patch_cur].cmd_slot = d_slot;
						patch_buf[patch_cur].bs_mul_idx = bs_i;
						patch_buf[patch_cur].bn_cfg_idx = bn_c_i;
						patch_buf[patch_cur].bn_mul_idx = bn_m_i;
						patch_buf[patch_cur].row = (uint16_t)r;
						patch_buf[patch_cur].is_silu = 0U;
						patch_buf[patch_cur].div_lut_scale = 0U;
						patch_cur++;

						byte_cur += rdma_bytes;
						c_tasks++;
					} else {
						uint32_t col = tn0;

						while (col < tn0 + tn) {
							if (byte_cur + rdma_bytes > cmd_cap ||
							    patch_cur >= patch_cap) {
								return -ENOMEM;
							}
							uint64_t *d_slot = (uint64_t *)(cmd_buf + byte_cur);
							uint32_t d_phys = cmd_phys + (uint32_t)byte_cur;
							uint32_t in_p = c_scr +
								(uint32_t)((size_t)(col - tn0) *
									   m_chunk * 4U + r * 16U);
							uint32_t dst_p = out_phys +
								(uint32_t)(((size_t)r * w->n + col) * 4U);

							if (col < half_n) {
								uint32_t bs_i = 0U;
								uint32_t d_qw = rknpu_dpu_emit_silu_task(
									d_slot, m_chunk,
									RKNPU_DPU_SILU_CHANNELS,
									in_p,
									nrdma_phys + (col / 4U) * 16U,
									dst_p, f16_1, 0U, 0U, &bs_i);

								rknpu_write_pc_tail(prev_tail, d_phys,
										    d_qw, prev_en);
								prev_tail = d_slot + d_qw -
									    RKNPU_PC_TAIL_COUNT;
								prev_en = PC_OP_ENABLE_DPU_RDMA;

								patch_buf[patch_cur].cmd_slot = d_slot;
								patch_buf[patch_cur].bs_mul_idx = bs_i;
								patch_buf[patch_cur].bn_cfg_idx = 0U;
								patch_buf[patch_cur].bn_mul_idx = 0U;
								patch_buf[patch_cur].row = (uint16_t)r;
								patch_buf[patch_cur].is_silu = 1U;
								patch_buf[patch_cur].div_lut_scale = 0U;
								patch_cur++;

								col += RKNPU_DPU_SILU_CHANNELS;
							} else {
								uint32_t ch = (tn0 + tn) - col;
								uint32_t bs_i = 0U, bn_c_i = 0U;
								uint32_t bn_m_i = 0U;
								uint32_t d_qw = rknpu_dpu_emit_dequant_task(
									d_slot, m_chunk, ch, in_p,
									up_coeff_phys + (col - half_n) * 4U,
									dst_p, f16_1, 0U, 0U, 0U,
									&bs_i, &bn_c_i, &bn_m_i);

								rknpu_write_pc_tail(prev_tail, d_phys,
										    d_qw, prev_en);
								prev_tail = d_slot + d_qw -
									    RKNPU_PC_TAIL_COUNT;
								prev_en = PC_OP_ENABLE_DPU_RDMA;

								patch_buf[patch_cur].cmd_slot = d_slot;
								patch_buf[patch_cur].bs_mul_idx = bs_i;
								patch_buf[patch_cur].bn_cfg_idx = bn_c_i;
								patch_buf[patch_cur].bn_mul_idx = bn_m_i;
								patch_buf[patch_cur].row = (uint16_t)r;
								patch_buf[patch_cur].is_silu = 0U;
								patch_buf[patch_cur].div_lut_scale = 1U;
								patch_cur++;

								col += ch;
							}
							byte_cur += rdma_bytes;
							c_tasks++;
						}
					}
				}
			}

			chains[c].first_addr = first_phys;
			chains[c].first_qwords = first_qw;
			chains[c].task_count = c_tasks;
			chains[c].done_mask = RKNPU_INT_DPU_DONE;

			tile_cur += c_tiles;
			lcore++;
		}
	} else {
		uint32_t n_blocks = w->n / WEIGHT_N_GROUP;
		uint32_t nb_cur = 0U;

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(eff_mask & BIT(c))) {
				continue;
			}
			uint32_t c_blks = (n_blocks / n_cores) +
					  ((lcore < (n_blocks % n_cores)) ? 1U : 0U);
			uint32_t c_n0 = nb_cur * WEIGHT_N_GROUP;
			uint32_t c_n1 = c_n0 + c_blks * WEIGHT_N_GROUP;
			uint32_t c_scr = scr_base_phys + lcore * W8A8_DPU_SCR_PER_CORE;
			uint32_t first_phys = cmd_phys + (uint32_t)byte_cur;
			uint32_t first_qw = 0U;
			uint32_t c_tasks = 0U;
			uint64_t *prev_tail = NULL;
			uint32_t prev_en = 0U;

			for (uint32_t tn0 = c_n0; tn0 < c_n1;) {
				uint32_t tn = MIN(W8A8_N_TILE_DEFAULT, c_n1 - tn0);

				if (byte_cur + gemm_bytes > cmd_cap) {
					return -ENOMEM;
				}
				uint64_t *g_slot = (uint64_t *)(cmd_buf + byte_cur);
				uint32_t g_phys = cmd_phys + (uint32_t)byte_cur;
				uint32_t g_qw = rknpu_dpu_emit_w8a8_gemm_dcomp(
					g_slot, m_chunk, w->k, tn, feat_phys,
					weights_phys + (uint32_t)((size_t)tn0 * w->k),
					c_scr, NULL, true, 0U, 0U);

				if (prev_tail) {
					rknpu_write_pc_tail(prev_tail, g_phys, g_qw, prev_en);
				} else {
					first_qw = g_qw;
				}
				prev_tail = g_slot + g_qw - RKNPU_PC_TAIL_COUNT;
				prev_en = PC_OP_ENABLE_CNA_CORE_DPU;
				byte_cur += gemm_bytes;
				c_tasks++;

				for (uint32_t r = 0U; r < m_chunk; ++r) {
					if (byte_cur + rdma_bytes > cmd_cap ||
					    patch_cur >= patch_cap) {
						return -ENOMEM;
					}
					uint64_t *d_slot = (uint64_t *)(cmd_buf + byte_cur);
					uint32_t d_phys = cmd_phys + (uint32_t)byte_cur;
					uint32_t bs_i = 0U, bn_c_i = 0U, bn_m_i = 0U;
					uint32_t d_qw = rknpu_dpu_emit_dequant_task(
						d_slot, m_chunk, tn, c_scr + r * 16U,
						coeff_phys + tn0 * 4U,
						out_phys + (uint32_t)(((size_t)r * w->n +
								       tn0) * 4U),
						f16_1, 0U, 0U, 0U,
						&bs_i, &bn_c_i, &bn_m_i);

					rknpu_write_pc_tail(prev_tail, d_phys, d_qw, prev_en);
					prev_tail = d_slot + d_qw - RKNPU_PC_TAIL_COUNT;
					prev_en = PC_OP_ENABLE_DPU_RDMA;

					patch_buf[patch_cur].cmd_slot = d_slot;
					patch_buf[patch_cur].bs_mul_idx = bs_i;
					patch_buf[patch_cur].bn_cfg_idx = bn_c_i;
					patch_buf[patch_cur].bn_mul_idx = bn_m_i;
					patch_buf[patch_cur].row = (uint16_t)r;
					patch_buf[patch_cur].is_silu = 0U;
					patch_buf[patch_cur].div_lut_scale = 0U;
					patch_cur++;

					byte_cur += rdma_bytes;
					c_tasks++;
				}
				tn0 += tn;
			}

			chains[c].first_addr = first_phys;
			chains[c].first_qwords = first_qw;
			chains[c].task_count = c_tasks;
			chains[c].done_mask = RKNPU_INT_DPU_DONE;

			nb_cur += c_blks;
			lcore++;
		}
	}

	if (patch_cnt_out) {
		*patch_cnt_out = patch_cur;
	}
	if (bytes_used_out) {
		*bytes_used_out = ROUND_UP(byte_cur, DMA_CACHE_LINE);
	}
	return 0;
}

size_t rknpu_w8a8_bake_bytes(const struct rknpu_w8a8_matrix *w,
			     uint32_t core_mask, uint32_t m_mask)
{
	uint32_t work_units = 0U;

	if (w8a8_validate_matrix(w, NULL, &work_units) != 0) {
		return 0U;
	}

	uint32_t req_mask = m_mask & ((1U << RKNPU_W8A8_BAKED_M_BUCKETS) - 1U);

	if (req_mask == 0U) {
		return 0U;
	}

	uint32_t avail = rknpu_active_core_mask();

	if (avail == 0U) {
		avail = RKNPU_CORE_MASK_ALL;
	}
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return 0U;
	}

	uint32_t max_m = g_w8_ws.base ? w8a8_max_m_chunk(w->k, w->n) : w8a8_cbuf_max_rows(w->k);
	uint32_t tasks_per_bucket = w8a8_count_tasks(w, eff_mask);
	size_t bucket_bytes = ROUND_UP((size_t)tasks_per_bucket * W8A8_REGCMD_SLOT_BYTES,
				       DMA_CACHE_LINE);
	size_t total = 0U;

	for (uint32_t b = 0U; b < RKNPU_W8A8_BAKED_M_BUCKETS; ++b) {
		if (!(req_mask & BIT(b))) {
			continue;
		}
		if (w8a8_bucket_m_chunk(b) > max_m) {
			continue;
		}
		if (total > SIZE_MAX - bucket_bytes) {
			return 0U;
		}
		total += bucket_bytes;
	}

	if ((req_mask & BIT(0)) && max_m >= 1U) {
		uint32_t split_tile = 0U;
		uint32_t split_col = w8a8_split_col_for_mask(w, eff_mask, &split_tile);

		if (split_col != 0U) {
			uint32_t cnt0 = w->dcomp_tiles ? split_tile : split_col;
			uint32_t cnt1 = w->dcomp_tiles ? (w->n_dcomp_tiles - split_tile)
						       : (w->n - split_col);
			uint32_t t0 = w8a8_count_tasks_range(w, eff_mask, cnt0);
			uint32_t t1 = w8a8_count_tasks_range(w, eff_mask, cnt1);
			size_t b0 = ROUND_UP((size_t)t0 * W8A8_REGCMD_SLOT_BYTES, DMA_CACHE_LINE);
			size_t b1 = ROUND_UP((size_t)t1 * W8A8_REGCMD_SLOT_BYTES, DMA_CACHE_LINE);

			if (total <= SIZE_MAX - b0 - b1) {
				total += b0 + b1;
			}
		}
	}

	/* Reserve space for pre-baked DPU hardware dequantization & SiLU chains (M=1, M=3). */
	if (w->n <= RKNPU_DPU_MAX_CHANNELS &&
	    (!g_w8_ws.base || g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES)) {
		static const uint32_t dpu_ms[2] = { 1U, 3U };
		bool silu_ok = w8a8_dpu_is_silu_eligible(w);

		total += ROUND_UP((size_t)w->n * sizeof(uint32_t), DMA_CACHE_LINE);
		if (silu_ok) {
			uint32_t half_n = w->n / 2U;

			total += ROUND_UP((size_t)(half_n / 4U) * 8U * sizeof(uint16_t),
					  DMA_CACHE_LINE);
			total += ROUND_UP((size_t)half_n * sizeof(uint32_t), DMA_CACHE_LINE);
		}
		for (uint32_t di = 0U; di < 2U; ++di) {
			uint32_t dm = dpu_ms[di];

			if (dm > max_m) {
				continue;
			}
			uint32_t pcnt = 0U;

			total += w8a8_dpu_chain_bytes_and_patches(w, eff_mask, dm, false, &pcnt);
			total += ROUND_UP((size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
					  DMA_CACHE_LINE);
			if (silu_ok) {
				total += w8a8_dpu_chain_bytes_and_patches(w, eff_mask, dm, true,
									  &pcnt);
				total += ROUND_UP((size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
						  DMA_CACHE_LINE);
			}
		}
	}
	return total;
}

int rknpu_w8a8_bake_chains(struct rknpu_w8a8_matrix *w, uint32_t core_mask,
			   uint32_t m_mask, void *cmd_buf, size_t cmd_cap,
			   size_t *used_out)
{
	uint32_t weights_phys = 0U;
	uint32_t work_units = 0U;
	int err = w8a8_validate_matrix(w, &weights_phys, &work_units);

	if (err != 0) {
		return err;
	}
	if (!cmd_buf || !IS_ALIGNED((uintptr_t)cmd_buf, DMA_CACHE_LINE)) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	uint32_t req_mask = m_mask & ((1U << RKNPU_W8A8_BAKED_M_BUCKETS) - 1U);

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t max_m = w8a8_max_m_chunk(w->k, w->n);

	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	memset(w->baked, 0, sizeof(w->baked));
	memset(w->half_baked, 0, sizeof(w->half_baked));
	w->half_split_col = 0U;
	w->dpu_coeff = NULL;
	w->dpu_silu_nrdma = NULL;
	w->dpu_up_coeff = NULL;
	w->dpu_w_shift = 0;
	w->dpu_up_w_shift = 0;
	memset(w->dpu_baked, 0, sizeof(w->dpu_baked));
	memset(w->dpu_silu_baked, 0, sizeof(w->dpu_silu_baked));

	uint32_t tasks_per_bucket = w8a8_count_tasks(w, eff_mask);
	size_t bucket_bytes = ROUND_UP((size_t)tasks_per_bucket * W8A8_REGCMD_SLOT_BYTES,
				       DMA_CACHE_LINE);
	size_t cursor = 0U;

	for (uint32_t b = 0U; b < RKNPU_W8A8_BAKED_M_BUCKETS; ++b) {
		if (!(req_mask & BIT(b))) {
			continue;
		}
		uint32_t m_chunk = w8a8_bucket_m_chunk(b);

		if (m_chunk > max_m) {
			continue;
		}
		if (cursor + bucket_bytes > cmd_cap) {
			memset(w->baked, 0, sizeof(w->baked));
			err = -ENOMEM;
			goto out_unlock;
		}

		uint8_t *slot_ptr = (uint8_t *)cmd_buf + cursor;
		uint32_t slot_phys = 0U;

		if (!w8_range_to_phys32(slot_ptr, bucket_bytes, &slot_phys)) {
			memset(w->baked, 0, sizeof(w->baked));
			err = -EFAULT;
			goto out_unlock;
		}

		uint32_t used_tasks = 0U;

		err = w8a8_build_chains(w, weights_phys, m_chunk, eff_mask,
					g_w8_ws.feat_phys, g_w8_ws.out_phys,
					(uint64_t *)slot_ptr, slot_phys, tasks_per_bucket,
					w->baked[b].chains, &used_tasks, true);
		if (err != 0) {
			memset(w->baked, 0, sizeof(w->baked));
			goto out_unlock;
		}

		w->baked[b].core_mask = eff_mask;
		w->baked[b].feat_phys = g_w8_ws.feat_phys;
		w->baked[b].out_phys = g_w8_ws.out_phys;
		w->baked[b].m_chunk = m_chunk;
		w->baked[b].valid = true;
		cursor += bucket_bytes;
	}

	/* Pre-bake split-half M=1 chains for async CPU/NPU overlap on large vocab heads. */
	if ((req_mask & BIT(0)) && w->baked[0].valid) {
		uint32_t split_tile = 0U;
		uint32_t split_col = w8a8_split_col_for_mask(w, eff_mask, &split_tile);

		if (split_col != 0U) {
			uint32_t rstart[2] = { 0U, w->dcomp_tiles ? split_tile : split_col };
			uint32_t rcnt[2] = {
				w->dcomp_tiles ? split_tile : split_col,
				w->dcomp_tiles ? (w->n_dcomp_tiles - split_tile)
					       : (w->n - split_col),
			};
			uint32_t ht[2] = {
				w8a8_count_tasks_range(w, eff_mask, rcnt[0]),
				w8a8_count_tasks_range(w, eff_mask, rcnt[1]),
			};
			size_t hb[2] = {
				ROUND_UP((size_t)ht[0] * W8A8_REGCMD_SLOT_BYTES, DMA_CACHE_LINE),
				ROUND_UP((size_t)ht[1] * W8A8_REGCMD_SLOT_BYTES, DMA_CACHE_LINE),
			};

			if (ht[0] > 0U && ht[1] > 0U && cursor + hb[0] + hb[1] <= cmd_cap) {
				bool ok = true;

				for (uint32_t h = 0U; h < 2U; ++h) {
					uint8_t *sp = (uint8_t *)cmd_buf + cursor;
					uint32_t sp_phys = 0U;
					uint32_t used_t = 0U;

					if (!w8_range_to_phys32(sp, hb[h], &sp_phys) ||
					    w8a8_build_chains_range(
						    w, weights_phys, 1U, eff_mask,
						    rstart[h], rcnt[h],
						    g_w8_ws.feat_phys, g_w8_ws.out_phys,
						    (uint64_t *)sp, sp_phys, ht[h],
						    w->half_baked[h].chains, &used_t, true) != 0) {
						ok = false;
						break;
					}
					w->half_baked[h].core_mask = eff_mask;
					w->half_baked[h].feat_phys = g_w8_ws.feat_phys;
					w->half_baked[h].out_phys = g_w8_ws.out_phys;
					w->half_baked[h].m_chunk = 1U;
					w->half_baked[h].valid = true;
					cursor += hb[h];
				}
				if (ok) {
					w->half_split_col = split_col;
				} else {
					memset(w->half_baked, 0, sizeof(w->half_baked));
					w->half_split_col = 0U;
				}
			}
		}
	}

	/* Pre-bake DPU hardware dequantization & SiLU chains for M=1 and M=3. */
	if (w->n <= RKNPU_DPU_MAX_CHANNELS && g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES) {
		static const uint32_t dpu_ms[2] = { 1U, 3U };
		uint32_t scr_base_phys = g_w8_ws.out_phys;
		uint32_t dpu_out_phys = g_w8_ws.out_phys + W8A8_DPU_OUT_OFFSET;
		size_t coeff_bytes = ROUND_UP((size_t)w->n * sizeof(uint32_t), DMA_CACHE_LINE);

		if (cursor + coeff_bytes <= cmd_cap) {
			uint32_t *coeff_ptr = (uint32_t *)((uint8_t *)cmd_buf + cursor);
			uint32_t coeff_phys = 0U;
			int32_t w_sh = rknpu_dpu_compute_w_shift(w->scales, w->n);

			if (w8_range_to_phys32(coeff_ptr, coeff_bytes, &coeff_phys) &&
			    rknpu_dpu_pack_w_scales_erdma(w->scales, w->n, w->n, w_sh,
							  coeff_ptr) == 0) {
				w->dpu_coeff = coeff_ptr;
				w->dpu_w_shift = w_sh;
				cursor += coeff_bytes;

				uint32_t nrdma_phys = 0U, up_coeff_phys = 0U;
				bool silu_ok = w8a8_dpu_is_silu_eligible(w);

				if (silu_ok) {
					uint32_t half_n = w->n / 2U;
					size_t nb = ROUND_UP((size_t)(half_n / 4U) * 8U *
							     sizeof(uint16_t), DMA_CACHE_LINE);
					size_t ub = ROUND_UP((size_t)half_n * sizeof(uint32_t),
							     DMA_CACHE_LINE);

					if (cursor + nb + ub <= cmd_cap) {
						uint16_t *nrdma_ptr =
							(uint16_t *)((uint8_t *)cmd_buf + cursor);
						uint32_t *up_ptr =
							(uint32_t *)((uint8_t *)cmd_buf + cursor + nb);
						int32_t u_sh = rknpu_dpu_compute_w_shift(
							w->scales + half_n, half_n);

						if (w8_range_to_phys32(nrdma_ptr, nb, &nrdma_phys) &&
						    w8_range_to_phys32(up_ptr, ub, &up_coeff_phys) &&
						    rknpu_dpu_pack_w_scales_nrdma(
							    w->scales, half_n, half_n,
							    RKNPU_DPU_SILU_LUT_SCALE, nrdma_ptr) == 0 &&
						    rknpu_dpu_pack_w_scales_erdma(
							    w->scales + half_n, half_n, half_n,
							    u_sh, up_ptr) == 0) {
							w->dpu_silu_nrdma = nrdma_ptr;
							w->dpu_up_coeff = up_ptr;
							w->dpu_up_w_shift = u_sh;
							cursor += nb + ub;
						} else {
							silu_ok = false;
						}
					} else {
						silu_ok = false;
					}
				}

				for (uint32_t di = 0U; di < 2U; ++di) {
					uint32_t dm = dpu_ms[di];

					if (dm > max_m) {
						continue;
					}

					uint32_t pcnt = 0U;
					size_t cbytes = w8a8_dpu_chain_bytes_and_patches(
						w, eff_mask, dm, false, &pcnt);
					size_t pbytes = ROUND_UP(
						(size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
						DMA_CACHE_LINE);

					if (cursor + cbytes + pbytes <= cmd_cap) {
						uint8_t *cp = (uint8_t *)cmd_buf + cursor;
						uint32_t c_phys = 0U;
						struct rknpu_dpu_row_patch *pp =
							(struct rknpu_dpu_row_patch *)(cp + cbytes);
						uint32_t p_used = 0U;
						size_t b_used = 0U;

						if (w8_range_to_phys32(cp, cbytes, &c_phys) &&
						    w8a8_dpu_build_chains(
							    w, weights_phys, dm, eff_mask, false,
							    g_w8_ws.feat_phys, scr_base_phys,
							    dpu_out_phys, coeff_phys, 0U, 0U,
							    cp, c_phys, cbytes, pp, pcnt,
							    w->dpu_baked[di].chains,
							    &p_used, &b_used) == 0) {
							w->dpu_baked[di].patches = pp;
							w->dpu_baked[di].patch_count = p_used;
							w->dpu_baked[di].core_mask = eff_mask;
							w->dpu_baked[di].feat_phys = g_w8_ws.feat_phys;
							w->dpu_baked[di].scr_phys = scr_base_phys;
							w->dpu_baked[di].out_phys = dpu_out_phys;
							w->dpu_baked[di].m_chunk = dm;
							w->dpu_baked[di].is_silu = false;
							w->dpu_baked[di].valid = true;
							cursor += cbytes + pbytes;
						}
					}

					if (silu_ok) {
						cbytes = w8a8_dpu_chain_bytes_and_patches(
							w, eff_mask, dm, true, &pcnt);
						pbytes = ROUND_UP(
							(size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
							DMA_CACHE_LINE);

						if (cursor + cbytes + pbytes <= cmd_cap) {
							uint8_t *cp = (uint8_t *)cmd_buf + cursor;
							uint32_t c_phys = 0U;
							struct rknpu_dpu_row_patch *pp =
								(struct rknpu_dpu_row_patch *)(cp + cbytes);
							uint32_t p_used = 0U;
							size_t b_used = 0U;

							if (w8_range_to_phys32(cp, cbytes, &c_phys) &&
							    w8a8_dpu_build_chains(
								    w, weights_phys, dm, eff_mask,
								    true, g_w8_ws.feat_phys,
								    scr_base_phys, dpu_out_phys,
								    coeff_phys, nrdma_phys,
								    up_coeff_phys, cp, c_phys,
								    cbytes, pp, pcnt,
								    w->dpu_silu_baked[di].chains,
								    &p_used, &b_used) == 0) {
								w->dpu_silu_baked[di].patches = pp;
								w->dpu_silu_baked[di].patch_count = p_used;
								w->dpu_silu_baked[di].core_mask = eff_mask;
								w->dpu_silu_baked[di].feat_phys =
									g_w8_ws.feat_phys;
								w->dpu_silu_baked[di].scr_phys =
									scr_base_phys;
								w->dpu_silu_baked[di].out_phys =
									dpu_out_phys;
								w->dpu_silu_baked[di].m_chunk = dm;
								w->dpu_silu_baked[di].is_silu = true;
								w->dpu_silu_baked[di].valid = true;
								cursor += cbytes + pbytes;
							}
						}
					}
				}
			}
		}
	}

	if (cursor > 0U) {
		uint32_t cmd_phys = 0U;

		if (!w8_range_to_phys32(cmd_buf, cursor, &cmd_phys)) {
			memset(w->baked, 0, sizeof(w->baked));
			memset(w->half_baked, 0, sizeof(w->half_baked));
			w->half_split_col = 0U;
			err = -EFAULT;
			goto out_unlock;
		}
		err = rknpu_cache_clean(cmd_phys, cursor);
		if (err != 0) {
			memset(w->baked, 0, sizeof(w->baked));
			memset(w->half_baked, 0, sizeof(w->half_baked));
			w->half_split_col = 0U;
			goto out_unlock;
		}
	}

	if (used_out) {
		*used_out = cursor;
	}

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static int w8a8_submit_chunk_locked(const struct rknpu_w8a8_matrix *w, uint32_t weights_phys,
				    const float *a_ptr, uint32_t m_chunk,
				    uint32_t eff_mask, uint32_t submit_flags)
{
	uint64_t start = rknpu_trace_start();
	int err = w8a8_compute_a_scales(a_ptr, m_chunk, w->k, g_w8_ws.a_scale, g_w8_ws.a_inv);

	if (err != 0) {
		return err;
	}

	/* Dynamic per-token quantization into native [K/16, m_chunk, 16]. */
	if (m_chunk == 1U) {
		float inv = g_w8_ws.a_inv[0];
		uint32_t j = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
		for (; j + 16U <= w->k; j += 16U) {
			vst1q_s8(g_w8_ws.feat + j, w8_neon_quant16_f32_s8(a_ptr + j, inv));
		}
#endif
		for (; j < w->k; ++j) {
			float v = roundf(a_ptr[j] * inv);
			int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);

			g_w8_ws.feat[j] = (int8_t)q;
		}
	} else {
		struct w8a8_quant_ctx qctx = {
			.a = a_ptr,
			.a_inv = g_w8_ws.a_inv,
			.feat = g_w8_ws.feat,
			.m_chunk = m_chunk,
			.k = w->k,
		};
		/* Each kb slice is m_chunk * 16 bytes; >= 64B cache line when m_chunk >= 4. */
		uint32_t qthr = (m_chunk >= 4U && (uint64_t)m_chunk * w->k >= 4096ULL) ? 4U : 1U;

		w8a8_par_for(w->k / 16U, qthr, w8a8_quant_native_worker, &qctx);
	}
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_QUANT, m_chunk);

	size_t feat_sync = ROUND_UP((size_t)m_chunk * w->k, DMA_CACHE_LINE);
	size_t out_bytes = ROUND_UP((size_t)m_chunk * w->n * sizeof(int32_t), DMA_CACHE_LINE);

	if (out_bytes > g_w8_ws.out_bytes || feat_sync > g_w8_ws.feat_bytes) {
		return -ENOMEM;
	}

	err = rknpu_cache_clean(g_w8_ws.feat_phys, feat_sync);
	if (err != 0) {
		return err;
	}

	/* Fast path: submit pre-baked static PC chain directly with RKNPU_SUBMIT_NO_CLEAN. */
	int bucket = w8a8_m_bucket_idx(m_chunk);
	const struct rknpu_w8a8_baked_chain *bc = (bucket >= 0) ? &w->baked[bucket] : NULL;

	if (bc && bc->valid && bc->core_mask == eff_mask &&
	    bc->feat_phys == g_w8_ws.feat_phys && bc->out_phys == g_w8_ws.out_phys) {
		return rknpu_submit_chain(eff_mask, bc->chains,
					  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					  RKNPU_SUBMIT_TIMEOUT_US, NULL);
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES];

	err = w8a8_build_chains(w, weights_phys, m_chunk, eff_mask,
				g_w8_ws.feat_phys, g_w8_ws.out_phys,
				g_w8_ws.regcmd, g_w8_ws.regcmd_phys,
				g_w8_ws.max_tasks, chains, NULL, false);
	if (err != 0) {
		return err;
	}

	return rknpu_submit_chain(eff_mask, chains, submit_flags & ~RKNPU_SUBMIT_NO_CLEAN,
				  RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

static int w8a8_dpu_submit_from_feat_locked(const struct rknpu_w8a8_matrix *w,
					    uint32_t weights_phys, uint32_t m_chunk,
					    uint32_t eff_mask, uint32_t submit_flags,
					    bool is_silu)
{
	size_t feat_sync = ROUND_UP((size_t)m_chunk * w->k, DMA_CACHE_LINE);

	if (feat_sync > g_w8_ws.feat_bytes || g_w8_ws.out_bytes < W8A8_DPU_MIN_OUT_BYTES) {
		return -ENOMEM;
	}

	int err = rknpu_cache_clean(g_w8_ws.feat_phys, feat_sync);

	if (err != 0) {
		return err;
	}

	uint32_t scr_base_phys = g_w8_ws.out_phys;
	uint32_t dpu_out_phys = g_w8_ws.out_phys + W8A8_DPU_OUT_OFFSET;
	int db = (m_chunk == 1U) ? 0 : ((m_chunk == 3U) ? 1 : -1);
	const struct rknpu_w8a8_dpu_baked *bc =
		(db >= 0) ? (is_silu ? &w->dpu_silu_baked[db] : &w->dpu_baked[db]) : NULL;

	if (bc && bc->valid && bc->core_mask == eff_mask &&
	    bc->feat_phys == g_w8_ws.feat_phys && bc->scr_phys == scr_base_phys &&
	    bc->out_phys == dpu_out_phys) {
		rknpu_dpu_patch_rows(bc->patches, bc->patch_count, g_w8_ws.a_scale, m_chunk,
				     w->dpu_w_shift, w->dpu_up_w_shift);
		return rknpu_submit_chain(eff_mask, bc->chains,
					  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					  RKNPU_SUBMIT_TIMEOUT_US, NULL);
	}

	/* Dynamic fallback (e.g. 1-core verify when baked for 3-core) keeping exact DPU parity. */
	uint32_t coeff_phys = 0U, nrdma_phys = 0U, up_coeff_phys = 0U;

	if (!w8_range_to_phys32(w->dpu_coeff, (uint64_t)w->n * sizeof(uint32_t), &coeff_phys)) {
		return -EFAULT;
	}
	if (is_silu) {
		uint32_t half_n = w->n / 2U;

		if (!w->dpu_silu_nrdma || !w->dpu_up_coeff ||
		    !w8_range_to_phys32(w->dpu_silu_nrdma,
					(uint64_t)(half_n / 4U) * 8U * sizeof(uint16_t),
					&nrdma_phys) ||
		    !w8_range_to_phys32(w->dpu_up_coeff, (uint64_t)half_n * sizeof(uint32_t),
					&up_coeff_phys)) {
			return -EFAULT;
		}
	}

	struct rknpu_core_chain dyn_chains[RKNPU_MAX_CORES];
	uint32_t p_used = 0U;
	size_t b_used = 0U;
	size_t reg_cap = (size_t)g_w8_ws.max_tasks * W8A8_REGCMD_SLOT_BYTES;

	err = w8a8_dpu_build_chains(w, weights_phys, m_chunk, eff_mask, is_silu,
				    g_w8_ws.feat_phys, scr_base_phys, dpu_out_phys,
				    coeff_phys, nrdma_phys, up_coeff_phys,
				    (uint8_t *)g_w8_ws.regcmd, g_w8_ws.regcmd_phys, reg_cap,
				    g_w8_dyn_patches, W8A8_DPU_DYN_PATCH_CAP,
				    dyn_chains, &p_used, &b_used);
	if (err != 0) {
		return err;
	}
	rknpu_dpu_patch_rows(g_w8_dyn_patches, p_used, g_w8_ws.a_scale, m_chunk,
			     w->dpu_w_shift, w->dpu_up_w_shift);
	err = rknpu_cache_clean(g_w8_ws.regcmd_phys, b_used);
	if (err != 0) {
		return err;
	}
	return rknpu_submit_chain(eff_mask, dyn_chains,
				  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
				  RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

static int w8a8_dpu_copy_out_locked(float *out, uint32_t m_chunk, uint32_t n, uint32_t ldo,
				    bool add_residual)
{
	uint32_t dpu_out_phys = g_w8_ws.out_phys + W8A8_DPU_OUT_OFFSET;
	size_t out_bytes = MAX(ROUND_UP((size_t)m_chunk * n * sizeof(float), DMA_CACHE_LINE),
			       DPU_MIN_OUT_SYNC);
	int err = rknpu_cache_invalidate(dpu_out_phys, out_bytes);

	if (err != 0) {
		return err;
	}
	const float *src = (const float *)((const uint8_t *)g_w8_ws.out_i32 + W8A8_DPU_OUT_OFFSET);

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		const float *sr = src + (size_t)r * n;
		float *dr = out + (size_t)r * ldo;

		if (!add_residual) {
			memcpy(dr, sr, (size_t)n * sizeof(float));
		} else {
			uint32_t j = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
			for (; j + 16U <= n; j += 16U) {
				vst1q_f32(dr + j, vaddq_f32(vld1q_f32(dr + j), vld1q_f32(sr + j)));
				vst1q_f32(dr + j + 4, vaddq_f32(vld1q_f32(dr + j + 4),
								vld1q_f32(sr + j + 4)));
				vst1q_f32(dr + j + 8, vaddq_f32(vld1q_f32(dr + j + 8),
								vld1q_f32(sr + j + 8)));
				vst1q_f32(dr + j + 12, vaddq_f32(vld1q_f32(dr + j + 12),
								 vld1q_f32(sr + j + 12)));
			}
			for (; j + 4U <= n; j += 4U) {
				vst1q_f32(dr + j, vaddq_f32(vld1q_f32(dr + j), vld1q_f32(sr + j)));
			}
#endif
			for (; j < n; ++j) {
				dr[j] += sr[j];
			}
		}
	}
	return 0;
}

static void w8a8_quant_from_f32_locked(const float *a_ptr, uint32_t m_chunk, uint32_t k)
{
	if (m_chunk == 1U) {
		float inv = g_w8_ws.a_inv[0];
		uint32_t j = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
		for (; j + 16U <= k; j += 16U) {
			vst1q_s8(g_w8_ws.feat + j, w8_neon_quant16_f32_s8(a_ptr + j, inv));
		}
#endif
		for (; j < k; ++j) {
			float v = roundf(a_ptr[j] * inv);
			int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);

			g_w8_ws.feat[j] = (int8_t)q;
		}
		return;
	}
	struct w8a8_quant_ctx qctx = {
		.a = a_ptr,
		.a_inv = g_w8_ws.a_inv,
		.feat = g_w8_ws.feat,
		.m_chunk = m_chunk,
		.k = k,
	};
	uint32_t qthr = (m_chunk >= 4U && (uint64_t)m_chunk * k >= 4096ULL) ? 4U : 1U;

	w8a8_par_for(k / 16U, qthr, w8a8_quant_native_worker, &qctx);
}

int rknpu_w8a8_run_f32(const struct rknpu_w8a8_matrix *w, const float *a,
		       float *out, uint32_t m, uint32_t ldo,
		       uint32_t core_mask, uint32_t submit_flags,
		       bool add_residual)
{
	uint32_t weights_phys = 0U;
	uint32_t work_units = 0U;
	int err = w8a8_validate_matrix(w, &weights_phys, &work_units);

	if (err != 0) {
		return err;
	}
	if (!a || !out || m == 0U || ldo < w->n) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t max_m = w8a8_max_m_chunk(w->k, w->n);

	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	for (uint32_t m0 = 0U; m0 < m; m0 += max_m) {
		uint32_t m_chunk = MIN(max_m, m - m0);
		const float *a_ptr = a + (size_t)m0 * w->k;
		float *out_ptr = out + (size_t)m0 * ldo;

		if (rknpu_dpu_should_use_w8_linear(m_chunk, w->n) &&
		    w->dpu_coeff != NULL && g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES) {
			uint64_t qstart = rknpu_trace_start();

			err = w8a8_compute_a_scales(a_ptr, m_chunk, w->k,
						    g_w8_ws.a_scale, g_w8_ws.a_inv);
			if (err == 0) {
				w8a8_quant_from_f32_locked(a_ptr, m_chunk, w->k);
			}
			rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, m_chunk);
			if (err != 0) {
				goto out_unlock;
			}
			err = w8a8_dpu_submit_from_feat_locked(w, weights_phys, m_chunk,
							       eff_mask, submit_flags, false);
			if (err != 0) {
				goto out_unlock;
			}
			RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
					err = w8a8_dpu_copy_out_locked(out_ptr, m_chunk, w->n,
								       ldo, add_residual));
			if (err != 0) {
				goto out_unlock;
			}
			continue;
		}

		err = w8a8_submit_chunk_locked(w, weights_phys, a_ptr, m_chunk,
					       eff_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}

		struct w8a8_dequant_ctx dctx = {
			.src = g_w8_ws.out_i32,
			.w_scales = w->scales,
			.a_scales = g_w8_ws.a_scale,
			.out = out_ptr,
			.m_chunk = m_chunk,
			.ldo = ldo,
			.add_residual = add_residual,
		};
		uint32_t dthr = ((uint64_t)m_chunk * w->n >= 4096ULL) ? 4U : 1U;

		RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
				w8a8_par_for(w->n / 16U, dthr, w8a8_dequant_worker, &dctx));
	}

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static void w8a8_pack_m1_feat_locked(const float *a_ptr, float inv, uint32_t k)
{
	uint32_t j = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
	for (; j + 16U <= k; j += 16U) {
		vst1q_s8(g_w8_ws.feat + j, w8_neon_quant16_f32_s8(a_ptr + j, inv));
	}
#endif
	for (; j < k; ++j) {
		float v = roundf(a_ptr[j] * inv);
		int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);

		g_w8_ws.feat[j] = (int8_t)q;
	}
}

static int w8a8_rmsnorm_pack_m1_locked(const float *x_raw, const float *norm_w,
				       float rms_eps, uint32_t k)
{
	_Alignas(64) float y_stack[W8A8_RMSNORM_STACK_MAX];
	float *y_buf = y_stack;
	static float y_heap_fallback[RKNPU_W8A8_MAX_K];

	if (k > W8A8_RMSNORM_STACK_MAX) {
		if (k > RKNPU_W8A8_MAX_K) {
			return -EINVAL;
		}
		y_buf = y_heap_fallback;
	}

	uint64_t rstart = rknpu_trace_start();
	float sum_sq = 0.0f;
	float maxabs = 0.0f;

#if defined(__aarch64__) && defined(__ARM_NEON)
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	uint32_t j = 0U;

	for (; j + 16U <= k; j += 16U) {
		float32x4_t x0 = vld1q_f32(x_raw + j);
		float32x4_t x1 = vld1q_f32(x_raw + j + 4U);
		float32x4_t x2 = vld1q_f32(x_raw + j + 8U);
		float32x4_t x3 = vld1q_f32(x_raw + j + 12U);

		acc0 = vfmaq_f32(acc0, x0, x0);
		acc1 = vfmaq_f32(acc1, x1, x1);
		acc0 = vfmaq_f32(acc0, x2, x2);
		acc1 = vfmaq_f32(acc1, x3, x3);
	}
	sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
	for (; j < k; ++j) {
		sum_sq = fmaf(x_raw[j], x_raw[j], sum_sq);
	}
	if (!isfinite(sum_sq)) {
		return -EINVAL;
	}

	float inv_rms = 1.0f / sqrtf(sum_sq / (float)k + rms_eps);
	float32x4_t vinv = vdupq_n_f32(inv_rms);
	float32x4_t vmax = vdupq_n_f32(0.0f);
	uint32x4_t invalid = vdupq_n_u32(0U);
	uint32x4_t absmask = vdupq_n_u32(0x7fffffffU);
	uint32x4_t infbits = vdupq_n_u32(0x7f800000U);

	j = 0U;
	for (; j + 16U <= k; j += 16U) {
		float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(x_raw + j), vinv),
					   vld1q_f32(norm_w + j));
		float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(x_raw + j + 4U), vinv),
					   vld1q_f32(norm_w + j + 4U));
		float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(x_raw + j + 8U), vinv),
					   vld1q_f32(norm_w + j + 8U));
		float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(x_raw + j + 12U), vinv),
					   vld1q_f32(norm_w + j + 12U));

		vst1q_f32(y_buf + j, y0);
		vst1q_f32(y_buf + j + 4U, y1);
		vst1q_f32(y_buf + j + 8U, y2);
		vst1q_f32(y_buf + j + 12U, y3);

		uint32x4_t b0 = vandq_u32(vreinterpretq_u32_f32(y0), absmask);
		uint32x4_t b1 = vandq_u32(vreinterpretq_u32_f32(y1), absmask);
		uint32x4_t b2 = vandq_u32(vreinterpretq_u32_f32(y2), absmask);
		uint32x4_t b3 = vandq_u32(vreinterpretq_u32_f32(y3), absmask);

		invalid = vorrq_u32(invalid, vcgeq_u32(b0, infbits));
		invalid = vorrq_u32(invalid, vcgeq_u32(b1, infbits));
		invalid = vorrq_u32(invalid, vcgeq_u32(b2, infbits));
		invalid = vorrq_u32(invalid, vcgeq_u32(b3, infbits));
		vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1)),
						 vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3))));
	}
	if (vmaxvq_u32(invalid) != 0U) {
		return -EINVAL;
	}
	maxabs = vmaxvq_f32(vmax);
	for (; j < k; ++j) {
		float y = (x_raw[j] * inv_rms) * norm_w[j];

		if (!isfinite(y)) {
			return -EINVAL;
		}
		y_buf[j] = y;
		float av = fabsf(y);
		if (av > maxabs) {
			maxabs = av;
		}
	}
#else
	for (uint32_t j = 0U; j < k; ++j) {
		sum_sq = fmaf(x_raw[j], x_raw[j], sum_sq);
	}
	if (!isfinite(sum_sq)) {
		return -EINVAL;
	}
	float inv_rms = 1.0f / sqrtf(sum_sq / (float)k + rms_eps);

	for (uint32_t j = 0U; j < k; ++j) {
		float y = (x_raw[j] * inv_rms) * norm_w[j];

		if (!isfinite(y)) {
			return -EINVAL;
		}
		y_buf[j] = y;
		float av = fabsf(y);
		if (av > maxabs) {
			maxabs = av;
		}
	}
#endif

	float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);
	float inv_s = (maxabs == 0.0f) ? 0.0f : (1.0f / s);

	g_w8_ws.a_scale[0] = s;
	g_w8_ws.a_inv[0] = inv_s;
	rknpu_trace_end(rstart, RKNPU_TRK_CPU, OP_RMSNORM, 1U);

	uint64_t qstart = rknpu_trace_start();
	w8a8_pack_m1_feat_locked(y_buf, inv_s, k);
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
	return 0;
}

static int w8a8_submit_m1_from_feat_locked(const struct rknpu_w8a8_matrix *w,
					   uint32_t weights_phys, uint32_t eff_mask,
					   uint32_t submit_flags)
{
	size_t feat_sync = ROUND_UP((size_t)w->k, DMA_CACHE_LINE);
	size_t out_bytes = ROUND_UP((size_t)w->n * sizeof(int32_t), DMA_CACHE_LINE);

	if (out_bytes > g_w8_ws.out_bytes || feat_sync > g_w8_ws.feat_bytes) {
		return -ENOMEM;
	}

	int err = rknpu_cache_clean(g_w8_ws.feat_phys, feat_sync);
	if (err != 0) {
		return err;
	}

	const struct rknpu_w8a8_baked_chain *bc = &w->baked[0];

	if (bc->valid && bc->core_mask == eff_mask &&
	    bc->feat_phys == g_w8_ws.feat_phys && bc->out_phys == g_w8_ws.out_phys) {
		return rknpu_submit_chain(eff_mask, bc->chains,
					  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					  RKNPU_SUBMIT_TIMEOUT_US, NULL);
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES];

	err = w8a8_build_chains(w, weights_phys, 1U, eff_mask,
				g_w8_ws.feat_phys, g_w8_ws.out_phys,
				g_w8_ws.regcmd, g_w8_ws.regcmd_phys,
				g_w8_ws.max_tasks, chains, NULL, false);
	if (err != 0) {
		return err;
	}
	return rknpu_submit_chain(eff_mask, chains, submit_flags & ~RKNPU_SUBMIT_NO_CLEAN,
				  RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

static int w8a8_prepare_half_chains_locked(const struct rknpu_w8a8_matrix *w,
					   uint32_t weights_phys, uint32_t eff_mask,
					   uint32_t submit_flags, uint32_t split_tile,
					   uint32_t split_col,
					   struct rknpu_core_chain dyn_half[2][RKNPU_MAX_CORES],
					   const struct rknpu_core_chain **c0_out,
					   const struct rknpu_core_chain **c1_out,
					   uint32_t *flags_out)
{
	if (w->half_baked[0].valid && w->half_baked[1].valid &&
	    w->half_split_col == split_col &&
	    w->half_baked[0].core_mask == eff_mask &&
	    w->half_baked[1].core_mask == eff_mask &&
	    w->half_baked[0].feat_phys == g_w8_ws.feat_phys &&
	    w->half_baked[0].out_phys == g_w8_ws.out_phys &&
	    w->half_baked[1].feat_phys == g_w8_ws.feat_phys &&
	    w->half_baked[1].out_phys == g_w8_ws.out_phys) {
		*c0_out = w->half_baked[0].chains;
		*c1_out = w->half_baked[1].chains;
		*flags_out = submit_flags | RKNPU_SUBMIT_NO_CLEAN;
		return 0;
	}

	uint32_t rstart[2] = { 0U, w->dcomp_tiles ? split_tile : split_col };
	uint32_t rcnt[2] = {
		w->dcomp_tiles ? split_tile : split_col,
		w->dcomp_tiles ? (w->n_dcomp_tiles - split_tile) : (w->n - split_col),
	};
	uint32_t t0 = 0U, t1 = 0U;

	int err = w8a8_build_chains_range(w, weights_phys, 1U, eff_mask,
					  rstart[0], rcnt[0],
					  g_w8_ws.feat_phys, g_w8_ws.out_phys,
					  g_w8_ws.regcmd, g_w8_ws.regcmd_phys,
					  g_w8_ws.max_tasks, dyn_half[0], &t0, true);
	if (err != 0) {
		return err;
	}
	if (t0 >= g_w8_ws.max_tasks) {
		return -ENOMEM;
	}

	uint32_t off1 = t0 * W8A8_REGCMD_SLOT_BYTES;

	err = w8a8_build_chains_range(w, weights_phys, 1U, eff_mask,
				      rstart[1], rcnt[1],
				      g_w8_ws.feat_phys, g_w8_ws.out_phys,
				      g_w8_ws.regcmd + (size_t)t0 * INT8_REGCMD_COUNT,
				      g_w8_ws.regcmd_phys + off1, g_w8_ws.max_tasks - t0,
				      dyn_half[1], &t1, true);
	if (err != 0) {
		return err;
	}

	err = rknpu_cache_clean(g_w8_ws.regcmd_phys,
				ROUND_UP((size_t)(t0 + t1) * W8A8_REGCMD_SLOT_BYTES,
					 DMA_CACHE_LINE));
	if (err != 0) {
		return err;
	}

	*c0_out = dyn_half[0];
	*c1_out = dyn_half[1];
	*flags_out = submit_flags | RKNPU_SUBMIT_NO_CLEAN;
	return 0;
}

static int w8a8_argmax_m1_from_feat_locked(const struct rknpu_w8a8_matrix *w,
					   uint32_t weights_phys, uint32_t eff_mask,
					   uint32_t submit_flags, uint32_t *argmax_out)
{
	uint32_t split_tile = 0U;
	uint32_t split_col = w8a8_split_col_for_mask(w, eff_mask, &split_tile);
	int err;

	if (split_col != 0U) {
		size_t feat_sync = ROUND_UP((size_t)w->k, DMA_CACHE_LINE);
		size_t out_bytes = ROUND_UP((size_t)w->n * sizeof(int32_t), DMA_CACHE_LINE);

		if (out_bytes > g_w8_ws.out_bytes || feat_sync > g_w8_ws.feat_bytes) {
			return -ENOMEM;
		}

		struct rknpu_core_chain dyn_half[2][RKNPU_MAX_CORES];
		const struct rknpu_core_chain *c0 = NULL;
		const struct rknpu_core_chain *c1 = NULL;
		uint32_t run_flags = 0U;

		err = w8a8_prepare_half_chains_locked(w, weights_phys, eff_mask, submit_flags,
						      split_tile, split_col,
						      dyn_half, &c0, &c1, &run_flags);
		if (err != 0) {
			return err;
		}
		err = rknpu_cache_clean(g_w8_ws.feat_phys, feat_sync);
		if (err != 0) {
			return err;
		}

		struct rknpu_async_job job0 = { 0 };
		struct rknpu_async_job job1 = { 0 };

		err = rknpu_submit_chain_start(eff_mask, c0, run_flags,
					       RKNPU_SUBMIT_TIMEOUT_US, &job0);
		if (err != 0) {
			return err;
		}
		err = rknpu_submit_chain_wait(&job0, NULL);
		if (err != 0) {
			return err;
		}

		/* Start Half 1 immediately, then run Half 0 chunked invd + NEON argmax in parallel. */
		err = rknpu_submit_chain_start(eff_mask, c1, run_flags,
					       RKNPU_SUBMIT_TIMEOUT_US, &job1);
		if (err != 0) {
			return err;
		}

		uint32_t g16_0 = split_col / 16U;
		uint32_t g16_1 = (w->n - split_col) / 16U;
		uint32_t n_slices0 = MIN(W8A8_ARGMAX_SLICES, g16_0);
		uint32_t n_slices1 = MIN(W8A8_ARGMAX_SLICES, g16_1);
		struct w8a8_argmax_ctx actx0 = {
			.src = g_w8_ws.out_i32,
			.w_scales = w->scales,
			.slices = g_argmax_slices,
			.start_g16 = 0U,
			.total_g16 = g16_0,
			.n_slices = n_slices0,
			.m_chunk = 1U,
		};

		uint64_t start = rknpu_trace_start();
		w8a8_par_for(n_slices0, n_slices0, w8a8_argmax_m1_worker, &actx0);
		float best_val = g_argmax_slices[0].best_val[0];
		uint32_t best_idx = g_argmax_slices[0].best_idx[0];

		for (uint32_t s = 1U; s < n_slices0; ++s) {
			float v = g_argmax_slices[s].best_val[0];
			uint32_t idx = g_argmax_slices[s].best_idx[0];

			if (v > best_val || (v == best_val && idx < best_idx)) {
				best_val = v;
				best_idx = idx;
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);

		err = rknpu_submit_chain_wait(&job1, NULL);
		if (err != 0) {
			return err;
		}

		struct w8a8_argmax_ctx actx1 = {
			.src = g_w8_ws.out_i32,
			.w_scales = w->scales,
			.slices = g_argmax_slices,
			.start_g16 = g16_0,
			.total_g16 = g16_1,
			.n_slices = n_slices1,
			.m_chunk = 1U,
		};

		start = rknpu_trace_start();
		w8a8_par_for(n_slices1, n_slices1, w8a8_argmax_m1_worker, &actx1);
		for (uint32_t s = 0U; s < n_slices1; ++s) {
			float v = g_argmax_slices[s].best_val[0];
			uint32_t idx = g_argmax_slices[s].best_idx[0];

			if (v > best_val || (v == best_val && idx < best_idx)) {
				best_val = v;
				best_idx = idx;
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);

		*argmax_out = best_idx;
		return 0;
	}

	err = w8a8_submit_m1_from_feat_locked(w, weights_phys, eff_mask, submit_flags);
	if (err != 0) {
		return err;
	}

	uint32_t total_g16 = w->n / 16U;
	uint32_t n_slices = (w->n >= 4096U) ? MIN(W8A8_ARGMAX_SLICES, total_g16) : 1U;
	struct w8a8_argmax_ctx actx = {
		.src = g_w8_ws.out_i32,
		.w_scales = w->scales,
		.slices = g_argmax_slices,
		.start_g16 = 0U,
		.total_g16 = total_g16,
		.n_slices = n_slices,
		.m_chunk = 1U,
	};

	uint64_t start = rknpu_trace_start();
	w8a8_par_for(n_slices, n_slices, w8a8_argmax_m1_worker, &actx);

	float best_val = g_argmax_slices[0].best_val[0];
	uint32_t best_idx = g_argmax_slices[0].best_idx[0];

	for (uint32_t s = 1U; s < n_slices; ++s) {
		float v = g_argmax_slices[s].best_val[0];
		uint32_t idx = g_argmax_slices[s].best_idx[0];

		if (v > best_val || (v == best_val && idx < best_idx)) {
			best_val = v;
			best_idx = idx;
		}
	}
	*argmax_out = best_idx;
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);
	return 0;
}

int rknpu_w8a8_run_argmax(const struct rknpu_w8a8_matrix *w, const float *a,
			  uint32_t *argmax_out, uint32_t m,
			  uint32_t core_mask, uint32_t submit_flags)
{
	uint32_t weights_phys = 0U;
	uint32_t work_units = 0U;
	int err = w8a8_validate_matrix(w, &weights_phys, &work_units);

	if (err != 0) {
		return err;
	}
	if (!a || !argmax_out || m == 0U) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t max_m = MIN(w8a8_max_m_chunk(w->k, w->n), W8A8_ARGMAX_MAX_M);

	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	if (m == 1U) {
		uint64_t qstart = rknpu_trace_start();

		err = w8a8_compute_a_scales(a, 1U, w->k, g_w8_ws.a_scale, g_w8_ws.a_inv);
		if (err == 0) {
			w8a8_pack_m1_feat_locked(a, g_w8_ws.a_inv[0], w->k);
		}
		rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
		if (err != 0) {
			goto out_unlock;
		}
		err = w8a8_argmax_m1_from_feat_locked(w, weights_phys, eff_mask,
						      submit_flags, &argmax_out[0]);
		goto out_unlock;
	}

	uint32_t total_g16 = w->n / 16U;

	for (uint32_t m0 = 0U; m0 < m; m0 += max_m) {
		uint32_t m_chunk = MIN(max_m, m - m0);
		const float *a_ptr = a + (size_t)m0 * w->k;

		err = w8a8_submit_chunk_locked(w, weights_phys, a_ptr, m_chunk,
					       eff_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}

		uint32_t n_slices = ((uint64_t)m_chunk * w->n >= 4096ULL)
					    ? MIN(W8A8_ARGMAX_SLICES, total_g16)
					    : 1U;
		struct w8a8_argmax_ctx actx = {
			.src = g_w8_ws.out_i32,
			.w_scales = w->scales,
			.slices = g_argmax_slices,
			.start_g16 = 0U,
			.total_g16 = total_g16,
			.n_slices = n_slices,
			.m_chunk = m_chunk,
		};

		uint64_t start = rknpu_trace_start();
		if (m_chunk == 1U) {
			w8a8_par_for(n_slices, n_slices, w8a8_argmax_m1_worker, &actx);
		} else {
			w8a8_par_for(n_slices, n_slices, w8a8_argmax_batch_worker, &actx);
		}

		for (uint32_t r = 0U; r < m_chunk; ++r) {
			float best_val = g_argmax_slices[0].best_val[r];
			uint32_t best_idx = g_argmax_slices[0].best_idx[r];

			for (uint32_t s = 1U; s < n_slices; ++s) {
				float v = g_argmax_slices[s].best_val[r];
				uint32_t idx = g_argmax_slices[s].best_idx[r];

				if (v > best_val || (v == best_val && idx < best_idx)) {
					best_val = v;
					best_idx = idx;
				}
			}
			argmax_out[m0 + r] = best_idx;
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, m_chunk);
	}

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

int rknpu_w8a8_run_rmsnorm_f32(const struct rknpu_w8a8_matrix *w,
			       const float *x_raw, const float *norm_w,
			       float rms_eps, float *out, uint32_t ldo,
			       uint32_t core_mask, uint32_t submit_flags,
			       bool add_residual)
{
	uint32_t weights_phys = 0U;
	uint32_t work_units = 0U;
	int err = w8a8_validate_matrix(w, &weights_phys, &work_units);

	if (err != 0) {
		return err;
	}
	if (!x_raw || !norm_w || !out || ldo < w->n) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}
	if (w8a8_max_m_chunk(w->k, w->n) == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	err = w8a8_rmsnorm_pack_m1_locked(x_raw, norm_w, rms_eps, w->k);
	if (err != 0) {
		goto out_unlock;
	}

	if (rknpu_dpu_should_use_w8_linear(1U, w->n) &&
	    w->dpu_coeff != NULL && g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES) {
		err = w8a8_dpu_submit_from_feat_locked(w, weights_phys, 1U,
						       eff_mask, submit_flags, false);
		if (err == 0) {
			RKNPU_TRACE_CPU(OP_DEQUANT, 1U,
					err = w8a8_dpu_copy_out_locked(out, 1U, w->n,
								       ldo, add_residual));
		}
		goto out_unlock;
	}

	err = w8a8_submit_m1_from_feat_locked(w, weights_phys, eff_mask, submit_flags);
	if (err != 0) {
		goto out_unlock;
	}

	struct w8a8_dequant_ctx dctx = {
		.src = g_w8_ws.out_i32,
		.w_scales = w->scales,
		.a_scales = g_w8_ws.a_scale,
		.out = out,
		.m_chunk = 1U,
		.ldo = ldo,
		.add_residual = add_residual,
	};
	uint32_t dthr = (w->n >= 4096U) ? 4U : 1U;

	RKNPU_TRACE_CPU(OP_DEQUANT, 1U,
			w8a8_par_for(w->n / 16U, dthr, w8a8_dequant_worker, &dctx));

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static int w8a8_dpu_silu_mul_and_quant_locked(uint32_t m_chunk, uint32_t f_dim)
{
	uint32_t dpu_out_phys = g_w8_ws.out_phys + W8A8_DPU_OUT_OFFSET;
	size_t out_bytes = MAX(ROUND_UP((size_t)m_chunk * 2U * f_dim * sizeof(float),
					DMA_CACHE_LINE), DPU_MIN_OUT_SYNC);
	int err = rknpu_cache_invalidate(dpu_out_phys, out_bytes);

	if (err != 0) {
		return err;
	}

	const float *src = (const float *)((const uint8_t *)g_w8_ws.out_i32 + W8A8_DPU_OUT_OFFSET);

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		const float *gp = src + (size_t)r * 2U * f_dim;
		const float *up = gp + f_dim;
		float *mp = g_w8_ffn_mid + (size_t)r * f_dim;
		float maxabs = 0.0f;
		uint32_t j = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
		float32x4_t vmax = vdupq_n_f32(0.0f);

		for (; j + 16U <= f_dim; j += 16U) {
			float32x4_t y0 = vmulq_f32(vld1q_f32(gp + j), vld1q_f32(up + j));
			float32x4_t y1 = vmulq_f32(vld1q_f32(gp + j + 4), vld1q_f32(up + j + 4));
			float32x4_t y2 = vmulq_f32(vld1q_f32(gp + j + 8), vld1q_f32(up + j + 8));
			float32x4_t y3 = vmulq_f32(vld1q_f32(gp + j + 12), vld1q_f32(up + j + 12));

			vst1q_f32(mp + j, y0);
			vst1q_f32(mp + j + 4, y1);
			vst1q_f32(mp + j + 8, y2);
			vst1q_f32(mp + j + 12, y3);
			vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1)),
							 vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3))));
		}
		maxabs = vmaxvq_f32(vmax);
#endif
		for (; j < f_dim; ++j) {
			float y = gp[j] * up[j];

			mp[j] = y;
			float av = fabsf(y);
			if (av > maxabs) {
				maxabs = av;
			}
		}

		float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);

		g_w8_ws.a_scale[r] = s;
		g_w8_ws.a_inv[r] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	}

	w8a8_quant_from_f32_locked(g_w8_ffn_mid, m_chunk, f_dim);
	return 0;
}

static int w8a8_cpu_silu_mul_and_quant_locked(const struct rknpu_w8a8_matrix *gate_up,
					      uint32_t m_chunk, uint32_t f_dim)
{
	const int32_t *src = g_w8_ws.out_i32;
	size_t in_bytes = MAX(ROUND_UP((size_t)m_chunk * gate_up->n * sizeof(int32_t),
				       DMA_CACHE_LINE), DPU_MIN_OUT_SYNC);
	int err = rknpu_cache_invalidate(g_w8_ws.out_phys, in_bytes);

	if (err != 0) {
		return err;
	}

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		float a_sc = g_w8_ws.a_scale[r];
		float *mp = g_w8_ffn_mid + (size_t)r * f_dim;
		float maxabs = 0.0f;

		for (uint32_t j = 0U; j < f_dim; ++j) {
			uint32_t ug = f_dim + j;
			int32_t gi = (m_chunk == 1U) ? src[j]
						     : src[((size_t)(j / 4U) * m_chunk + r) * 4U +
							   (j % 4U)];
			int32_t ui = (m_chunk == 1U) ? src[ug]
						     : src[((size_t)(ug / 4U) * m_chunk + r) * 4U +
							   (ug % 4U)];
			float g = ((float)gi * a_sc) * gate_up->scales[j];
			float u = ((float)ui * a_sc) * gate_up->scales[ug];
			float y = (g / (1.0f + expf(-g))) * u;

			mp[j] = y;
			float av = fabsf(y);
			if (av > maxabs) {
				maxabs = av;
			}
		}

		float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);

		g_w8_ws.a_scale[r] = s;
		g_w8_ws.a_inv[r] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	}
	w8a8_quant_from_f32_locked(g_w8_ffn_mid, m_chunk, f_dim);
	return 0;
}

static int w8a8_run_down_from_feat_locked(const struct rknpu_w8a8_matrix *down,
					  uint32_t down_wt_phys, uint32_t m_chunk,
					  float *out_ptr, uint32_t ldo,
					  uint32_t eff_mask, uint32_t submit_flags,
					  bool add_residual)
{
	int err;

	if (rknpu_dpu_should_use_w8_linear(m_chunk, down->n) &&
	    down->dpu_coeff != NULL && g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES) {
		err = w8a8_dpu_submit_from_feat_locked(down, down_wt_phys, m_chunk,
						       eff_mask, submit_flags, false);
		if (err != 0) {
			return err;
		}
		RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
				err = w8a8_dpu_copy_out_locked(out_ptr, m_chunk, down->n,
							       ldo, add_residual));
		return err;
	}

	size_t feat_sync = ROUND_UP((size_t)m_chunk * down->k, DMA_CACHE_LINE);

	err = rknpu_cache_clean(g_w8_ws.feat_phys, feat_sync);
	if (err != 0) {
		return err;
	}

	int bucket = w8a8_m_bucket_idx(m_chunk);
	const struct rknpu_w8a8_baked_chain *bc = (bucket >= 0) ? &down->baked[bucket] : NULL;

	if (bc && bc->valid && bc->core_mask == eff_mask &&
	    bc->feat_phys == g_w8_ws.feat_phys && bc->out_phys == g_w8_ws.out_phys) {
		err = rknpu_submit_chain(eff_mask, bc->chains,
					 submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					 RKNPU_SUBMIT_TIMEOUT_US, NULL);
	} else {
		struct rknpu_core_chain chains[RKNPU_MAX_CORES];

		err = w8a8_build_chains(down, down_wt_phys, m_chunk, eff_mask,
					g_w8_ws.feat_phys, g_w8_ws.out_phys,
					g_w8_ws.regcmd, g_w8_ws.regcmd_phys,
					g_w8_ws.max_tasks, chains, NULL, false);
		if (err == 0) {
			err = rknpu_submit_chain(eff_mask, chains,
						 submit_flags & ~RKNPU_SUBMIT_NO_CLEAN,
						 RKNPU_SUBMIT_TIMEOUT_US, NULL);
		}
	}
	if (err != 0) {
		return err;
	}

	struct w8a8_dequant_ctx dctx = {
		.src = g_w8_ws.out_i32,
		.w_scales = down->scales,
		.a_scales = g_w8_ws.a_scale,
		.out = out_ptr,
		.m_chunk = m_chunk,
		.ldo = ldo,
		.add_residual = add_residual,
	};
	uint32_t dthr = ((uint64_t)m_chunk * down->n >= 4096ULL) ? 4U : 1U;

	RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
			w8a8_par_for(down->n / 16U, dthr, w8a8_dequant_worker, &dctx));
	return 0;
}

int rknpu_w8a8_run_ffn_f32(const struct rknpu_w8a8_matrix *gate_up,
			   const struct rknpu_w8a8_matrix *down,
			   const float *x, float *out, uint32_t m, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags,
			   bool add_residual)
{
	uint32_t gu_wt_phys = 0U, dn_wt_phys = 0U;
	uint32_t gu_wu = 0U, dn_wu = 0U;
	int err = w8a8_validate_matrix(gate_up, &gu_wt_phys, &gu_wu);

	if (err == 0) {
		err = w8a8_validate_matrix(down, &dn_wt_phys, &dn_wu);
	}
	if (err != 0) {
		return err;
	}
	if (!x || !out || m == 0U || ldo < down->n || (gate_up->n / 2U) != down->k ||
	    down->k > 4096U) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t gu_mask = w8_effective_core_mask(core_mask, avail, gu_wu);
	uint32_t dn_mask = w8_effective_core_mask(core_mask, avail, dn_wu);

	if (gu_mask == 0U || dn_mask == 0U) {
		return -ENODEV;
	}

	if (rknpu_dpu_should_use_w8_silu(m) && gate_up->dpu_silu_nrdma != NULL) {
		err = rknpu_dpu_ensure_silu_lut(gu_mask, submit_flags);
		if (err != 0) {
			return err;
		}
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t f_dim = down->k;
	uint32_t max_m = MIN(4U, MIN(w8a8_max_m_chunk(gate_up->k, gate_up->n),
				     w8a8_max_m_chunk(down->k, down->n)));

	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	for (uint32_t m0 = 0U; m0 < m; m0 += max_m) {
		uint32_t m_chunk = MIN(max_m, m - m0);
		const float *x_ptr = x + (size_t)m0 * gate_up->k;
		float *out_ptr = out + (size_t)m0 * ldo;

		rknpu_trace_npu(OP_NPU_GATE_UP);
		uint64_t qstart = rknpu_trace_start();

		err = w8a8_compute_a_scales(x_ptr, m_chunk, gate_up->k,
					    g_w8_ws.a_scale, g_w8_ws.a_inv);
		if (err == 0) {
			w8a8_quant_from_f32_locked(x_ptr, m_chunk, gate_up->k);
		}
		rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, m_chunk);
		if (err != 0) {
			goto out_unlock;
		}

		bool silu_ok = rknpu_dpu_should_use_w8_silu(m_chunk) &&
			       gate_up->dpu_silu_nrdma != NULL &&
			       g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES;

		for (uint32_t r = 0U; silu_ok && r < m_chunk; ++r) {
			if (g_w8_ws.a_scale[r] < 1e-4f || g_w8_ws.a_scale[r] > 100.0f) {
				silu_ok = false;
			}
		}

		if (silu_ok) {
			err = w8a8_dpu_submit_from_feat_locked(gate_up, gu_wt_phys, m_chunk,
							       gu_mask, submit_flags, true);
			if (err != 0) {
				goto out_unlock;
			}
			RKNPU_TRACE_CPU(OP_SWIGLU, m_chunk,
					err = w8a8_dpu_silu_mul_and_quant_locked(m_chunk, f_dim));
		} else {
			err = w8a8_submit_chunk_locked(gate_up, gu_wt_phys, x_ptr, m_chunk,
						       gu_mask, submit_flags);
			if (err != 0) {
				goto out_unlock;
			}
			RKNPU_TRACE_CPU(OP_SWIGLU, m_chunk,
					err = w8a8_cpu_silu_mul_and_quant_locked(gate_up, m_chunk,
										 f_dim));
		}
		if (err != 0) {
			goto out_unlock;
		}

		rknpu_trace_npu(OP_NPU_DOWN);
		err = w8a8_run_down_from_feat_locked(down, dn_wt_phys, m_chunk, out_ptr, ldo,
						     dn_mask, submit_flags, add_residual);
		if (err != 0) {
			goto out_unlock;
		}
	}

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

int rknpu_w8a8_run_rmsnorm_ffn_f32(const struct rknpu_w8a8_matrix *gate_up,
				   const struct rknpu_w8a8_matrix *down,
				   const float *x_raw, const float *norm_w,
				   float rms_eps, float *out, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags,
				   bool add_residual)
{
	uint32_t gu_wt_phys = 0U, dn_wt_phys = 0U;
	uint32_t gu_wu = 0U, dn_wu = 0U;
	int err = w8a8_validate_matrix(gate_up, &gu_wt_phys, &gu_wu);

	if (err == 0) {
		err = w8a8_validate_matrix(down, &dn_wt_phys, &dn_wu);
	}
	if (err != 0) {
		return err;
	}
	if (!x_raw || !norm_w || !out || ldo < down->n || (gate_up->n / 2U) != down->k ||
	    down->k > 4096U) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t gu_mask = w8_effective_core_mask(core_mask, avail, gu_wu);
	uint32_t dn_mask = w8_effective_core_mask(core_mask, avail, dn_wu);

	if (gu_mask == 0U || dn_mask == 0U) {
		return -ENODEV;
	}

	if (rknpu_dpu_should_use_w8_silu(1U) && gate_up->dpu_silu_nrdma != NULL) {
		err = rknpu_dpu_ensure_silu_lut(gu_mask, submit_flags);
		if (err != 0) {
			return err;
		}
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	rknpu_trace_npu(OP_NPU_GATE_UP);
	err = w8a8_rmsnorm_pack_m1_locked(x_raw, norm_w, rms_eps, gate_up->k);
	if (err != 0) {
		goto out_unlock;
	}

	uint32_t f_dim = down->k;
	bool silu_ok = rknpu_dpu_should_use_w8_silu(1U) && gate_up->dpu_silu_nrdma != NULL &&
		       g_w8_ws.out_bytes >= W8A8_DPU_MIN_OUT_BYTES &&
		       g_w8_ws.a_scale[0] >= 1e-4f && g_w8_ws.a_scale[0] <= 100.0f;

	if (silu_ok) {
		err = w8a8_dpu_submit_from_feat_locked(gate_up, gu_wt_phys, 1U,
						       gu_mask, submit_flags, true);
		if (err != 0) {
			goto out_unlock;
		}
		RKNPU_TRACE_CPU(OP_SWIGLU, 1U,
				err = w8a8_dpu_silu_mul_and_quant_locked(1U, f_dim));
	} else {
		err = w8a8_submit_m1_from_feat_locked(gate_up, gu_wt_phys, gu_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}
		RKNPU_TRACE_CPU(OP_SWIGLU, 1U,
				err = w8a8_cpu_silu_mul_and_quant_locked(gate_up, 1U, f_dim));
	}
	if (err != 0) {
		goto out_unlock;
	}

	rknpu_trace_npu(OP_NPU_DOWN);
	err = w8a8_run_down_from_feat_locked(down, dn_wt_phys, 1U, out, ldo,
					     dn_mask, submit_flags, add_residual);

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

int rknpu_w8a8_run_rmsnorm_argmax(const struct rknpu_w8a8_matrix *w,
				  const float *x_raw, const float *norm_w,
				  float rms_eps, uint32_t *argmax_out,
				  uint32_t core_mask, uint32_t submit_flags)
{
	uint32_t weights_phys = 0U;
	uint32_t work_units = 0U;
	int err = w8a8_validate_matrix(w, &weights_phys, &work_units);

	if (err != 0) {
		return err;
	}
	if (!x_raw || !norm_w || !argmax_out) {
		return -EINVAL;
	}

	err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = w8_effective_core_mask(core_mask, avail, work_units);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	if (!g_w8_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}
	if (w8a8_max_m_chunk(w->k, w->n) == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	err = w8a8_rmsnorm_pack_m1_locked(x_raw, norm_w, rms_eps, w->k);
	if (err != 0) {
		goto out_unlock;
	}
	err = w8a8_argmax_m1_from_feat_locked(w, weights_phys, eff_mask,
					      submit_flags, argmax_out);

out_unlock:
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static inline int8_t w8_st_elem(uint32_t seed, uint32_t r, uint32_t c)
{
	uint32_t h = seed ^ (r * 0x9e3779b1U) ^ (c * 0x85ebca77U);

	h ^= h >> 15;
	h *= 0x2c1b3c6dU;
	h ^= h >> 12;
	/* Map into [-64, 63] so INT32 dot products stay exact in FP32 (< 2^24). */
	return (int8_t)((int)(h & 0x7fU) - 64);
}

static int run_w8a8_selftest_case(const char *name, uint32_t m, uint32_t k, uint32_t n,
				  uint32_t core_mask, uint32_t submit_flags,
				  uint32_t seed_a, uint32_t seed_b)
{
	size_t ws_bytes = 768U * 1024U;
	size_t w_bytes = rknpu_w8a8_packed_bytes(k, n);
	size_t a_bytes = ROUND_UP((size_t)m * k * sizeof(float), DMA_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)m * n * sizeof(float), DMA_CACHE_LINE);

	if (ws_bytes + w_bytes + a_bytes + c_bytes > sizeof(w8a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w8a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	float *a_buf = (float *)p;
	p += a_bytes;
	float *c_buf = (float *)p;

	size_t raw_w_bytes = ROUND_UP((size_t)k * (size_t)n, DMA_CACHE_LINE);
	int8_t *weights = (int8_t *)w_ptr;
	float *scales = (float *)(w_ptr + raw_w_bytes);
	uint32_t nb_count = n / WEIGHT_N_GROUP;
	uint32_t kb_count = k / WEIGHT_K_GROUP;

	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
			uint32_t row = nb * WEIGHT_N_GROUP + nl;
			scales[row] = 1.0f;
			for (uint32_t kb = 0U; kb < kb_count; ++kb) {
				int8_t *dst = weights +
					      (((size_t)nb * kb_count + kb) * WEIGHT_N_GROUP + nl) *
						      WEIGHT_K_GROUP;
				for (uint32_t kl = 0U; kl < WEIGHT_K_GROUP; ++kl) {
					dst[kl] = w8_st_elem(seed_b, row, kb * WEIGHT_K_GROUP + kl);
				}
			}
		}
	}

	uint32_t w_phys;
	if (!w8_range_to_phys32(weights, raw_w_bytes, &w_phys)) {
		return -EFAULT;
	}
	int err = rknpu_cache_clean(w_phys, raw_w_bytes);
	if (err != 0) {
		return err;
	}

	struct rknpu_w8a8_matrix mat = {
		.weights = weights,
		.scales = scales,
		.k = k,
		.n = n,
		.total_bytes = w_bytes,
	};

	/* Place 127 at col 0 of each row so dynamic a_scale == 1.0f exactly. */
	for (uint32_t r = 0U; r < m; ++r) {
		a_buf[(size_t)r * k] = 127.0f;
		for (uint32_t col = 1U; col < k; ++col) {
			a_buf[(size_t)r * k + col] = (float)w8_st_elem(seed_a, r, col);
		}
	}
	for (size_t i = 0U; i < (size_t)m * n; ++i) {
		c_buf[i] = -999999.0f;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	struct w8a8_workspace saved_ws = g_w8_ws;
	err = w8a8_workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w8a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w8a8_run_f32(&mat, a_buf, c_buf, m, n, core_mask, submit_flags, false);

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	g_w8_ws = saved_ws;
	k_mutex_unlock(&w8a8_lock);

	if (err != 0) {
		printk("[rknpu_w8a8] selftest %s mask=0x%x m=%u k=%u n=%u failed (%d)\n",
		       name, core_mask, m, k, n, err);
		return err;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		const float *arow = a_buf + (size_t)r * k;
		const float *crow = c_buf + (size_t)r * n;

		for (uint32_t col = 0U; col < n; ++col) {
			int64_t ref = 0;

			for (uint32_t kk = 0U; kk < k; ++kk) {
				ref += (int64_t)(int32_t)arow[kk] *
				       (int64_t)w8_st_elem(seed_b, col, kk);
			}
			int32_t got = (int32_t)crow[col];
			if ((int64_t)got != ref) {
				printk("[rknpu_w8a8] selftest %s mask=0x%x m=%u k=%u n=%u "
				       "mismatch at (%u,%u): got=%d ref=%lld\n",
				       name, core_mask, m, k, n, r, col, (int)got, (long long)ref);
				return -EIO;
			}
		}
	}

	printk("[rknpu_w8a8] selftest %s mask=0x%x m=%u k=%u n=%u ok (exact)\n",
	       name, core_mask, m, k, n);
	return 0;

restore_ws:
	k_mutex_lock(&w8a8_lock, K_FOREVER);
	g_w8_ws = saved_ws;
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static inline int8_t w8_st_clustered_elem(uint32_t seed, uint32_t r, uint32_t c)
{
	uint32_t h = seed ^ (r * 0x9e3779b1U) ^ (c * 0x85ebca77U);

	h ^= h >> 15;
	h *= 0x2c1b3c6dU;
	h ^= h >> 12;
	/* Clustered residual distribution around -3 with occasional tail values. */
	if ((h & 15U) == 0U) {
		return (int8_t)((int)(h & 0x3fU) - 32);
	}
	return (int8_t)(-3 + (int)(h & 15U) - 8);
}

static int run_w8a8_dcomp_selftest_case(const char *name, uint32_t m, uint32_t k, uint32_t n,
					uint32_t core_mask, uint32_t submit_flags,
					uint32_t seed_a, uint32_t seed_b, bool expect_compress)
{
	size_t ws_bytes = (n >= 16384U || k >= 3072U) ? (512U * 1024U) : (768U * 1024U);
	size_t row_stride = (size_t)k + (size_t)(k / 16U);
	size_t q8_bytes = ROUND_UP((size_t)n * row_stride, DMA_CACHE_LINE);
	size_t w_cap = rknpu_w8a8_packed_bytes_ex(k, n, true);
	size_t a_bytes = ROUND_UP((size_t)m * k * sizeof(float), DMA_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)m * n * sizeof(float), DMA_CACHE_LINE);
	size_t bake_cap = 64U * 1024U;

	if (w_cap == 0U || ws_bytes + q8_bytes + w_cap + a_bytes + c_bytes + bake_cap >
				   sizeof(w8a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w8a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *q8_buf = p;
	p += q8_bytes;
	uint8_t *w_ptr = p;
	p += w_cap;
	float *a_buf = (float *)p;
	p += a_bytes;
	float *c_buf = (float *)p;
	p += c_bytes;
	uint8_t *bake_buf = p;

	/* Place 127 at col 0 of each row so dynamic a_scale == 1.0f exactly. */
	for (uint32_t r = 0U; r < m; ++r) {
		a_buf[(size_t)r * k] = 127.0f;
		for (uint32_t col = 1U; col < k; ++col) {
			a_buf[(size_t)r * k + col] = (float)w8_st_elem(seed_a, r, col);
		}
	}

	const uint16_t fp16_one = 0x3c00U;
	uint32_t kb_count = k / WEIGHT_K_GROUP;

	/* Build synthetic Q8_0 v2 rows with col 0 = 127 and d16 = 1.0 so scales[row] == 1.0f. */
	for (uint32_t row = 0U; row < n; ++row) {
		uint8_t *dst = q8_buf + (size_t)row * row_stride;
		int8_t *q8 = (int8_t *)dst;
		uint16_t *d16 = (uint16_t *)(dst + k);

		q8[0] = 127;
		for (uint32_t col = 1U; col < k; ++col) {
			q8[col] = expect_compress ? w8_st_clustered_elem(seed_b, row, col)
						  : w8_st_elem(seed_b, row, col);
		}
		for (uint32_t kb = 0U; kb < kb_count; ++kb) {
			d16[kb] = fp16_one;
		}
	}

	/*
	 * Create an exact cross-slice global maximum tie on rows 3 and (n - 5) for row 0
	 * (sign-matched to a_buf[0] in +-63, col 0 = 127) to verify smaller-index tie-break.
	 */
	if (n >= 64U) {
		uint8_t *r3 = q8_buf + (size_t)3U * row_stride;
		uint8_t *rn = q8_buf + (size_t)(n - 5U) * row_stride;
		int8_t *q3 = (int8_t *)r3;

		q3[0] = 127;
		for (uint32_t col = 1U; col < k; ++col) {
			q3[col] = (a_buf[col] >= 0.0f) ? 63 : -63;
		}
		memcpy(rn, r3, row_stride);
	}

	struct rknpu_w8a8_matrix mat;
	int err = rknpu_w8a8_pack_from_q8_ex(q8_buf, k, n, w_ptr, w_cap, true, &mat);

	if (err != 0) {
		printk("[rknpu_w8a8] selftest %s pack failed (%d)\n", name, err);
		return err;
	}

	uint32_t n_comp = 0U;

	for (uint32_t t = 0U; t < mat.n_dcomp_tiles; ++t) {
		if (mat.dcomp_tiles[t].compressed) {
			n_comp++;
		}
	}
	if (expect_compress && (n_comp == 0U || mat.weight_bytes >= (size_t)k * n)) {
		printk("[rknpu_w8a8] selftest %s expected DCOMP compression (comp=%u/%u bytes=%zu)\n",
		       name, n_comp, mat.n_dcomp_tiles, mat.weight_bytes);
		return -EIO;
	}
	if (!expect_compress && n_comp != 0U) {
		printk("[rknpu_w8a8] selftest %s expected raw fallback (comp=%u)\n", name, n_comp);
		return -EIO;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	struct w8a8_workspace saved_ws = g_w8_ws;

	err = w8a8_workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w8a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	/* Pass 1: unbaked dynamic chain with DCOMP weights. */
	for (size_t i = 0U; i < (size_t)m * n; ++i) {
		c_buf[i] = -999999.0f;
	}
	err = rknpu_w8a8_run_f32(&mat, a_buf, c_buf, m, n, core_mask, submit_flags, false);
	if (err != 0) {
		printk("[rknpu_w8a8] selftest %s dynamic run failed (%d)\n", name, err);
		goto restore_ws;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		const float *arow = a_buf + (size_t)r * k;
		const float *crow = c_buf + (size_t)r * n;

		for (uint32_t col = 0U; col < n; ++col) {
			const int8_t *brow = (const int8_t *)(q8_buf + (size_t)col * row_stride);
			int64_t ref = 0;

			for (uint32_t kk = 0U; kk < k; ++kk) {
				ref += (int64_t)(int32_t)arow[kk] * (int64_t)brow[kk];
			}
			if ((int64_t)(int32_t)crow[col] != ref) {
				printk("[rknpu_w8a8] selftest %s dyn mask=0x%x mismatch (%u,%u): "
				       "got=%d ref=%lld\n",
				       name, core_mask, r, col, (int)(int32_t)crow[col],
				       (long long)ref);
				err = -EIO;
				goto restore_ws;
			}
		}
	}

	/* Pass 2: pre-bake static PC chains and verify bit-exact output via NO_CLEAN path. */
	size_t need_bake = rknpu_w8a8_bake_bytes(&mat, core_mask, 0x7fU);
	size_t used_bake = 0U;

	if (need_bake == 0U || need_bake > bake_cap) {
		err = -ENOMEM;
		goto restore_ws;
	}
	err = rknpu_w8a8_bake_chains(&mat, core_mask, 0x7fU, bake_buf, bake_cap, &used_bake);
	if (err != 0 || used_bake > need_bake) {
		printk("[rknpu_w8a8] selftest %s bake failed (%d, used=%zu need=%zu)\n",
		       name, err, used_bake, need_bake);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	int bucket = w8a8_m_bucket_idx(m);

	if (bucket >= 0 && !mat.baked[bucket].valid) {
		printk("[rknpu_w8a8] selftest %s bucket %d not valid after bake\n", name, bucket);
		err = -EIO;
		goto restore_ws;
	}

	for (size_t i = 0U; i < (size_t)m * n; ++i) {
		c_buf[i] = -777777.0f;
	}
	err = rknpu_w8a8_run_f32(&mat, a_buf, c_buf, m, n, core_mask, submit_flags, false);
	if (err != 0) {
		printk("[rknpu_w8a8] selftest %s baked run failed (%d)\n", name, err);
		goto restore_ws;
	}

	/* Pass 3: fused direct argmax (with exact tie-breaking verification). */
	uint32_t argmax_got[W8A8_ARGMAX_MAX_M];

	memset(argmax_got, 0xff, sizeof(argmax_got));
	err = rknpu_w8a8_run_argmax(&mat, a_buf, argmax_got, m, core_mask, submit_flags);
	if (err != 0) {
		printk("[rknpu_w8a8] selftest %s argmax run failed (%d)\n", name, err);
		goto restore_ws;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		const float *arow = a_buf + (size_t)r * k;
		const float *crow = c_buf + (size_t)r * n;
		float best_val = -INFINITY;
		uint32_t best_idx = UINT32_MAX;

		for (uint32_t col = 0U; col < n; ++col) {
			const int8_t *brow = (const int8_t *)(q8_buf + (size_t)col * row_stride);
			int64_t ref = 0;

			for (uint32_t kk = 0U; kk < k; ++kk) {
				ref += (int64_t)(int32_t)arow[kk] * (int64_t)brow[kk];
			}
			if ((int64_t)(int32_t)crow[col] != ref) {
				printk("[rknpu_w8a8] selftest %s baked mask=0x%x mismatch (%u,%u): "
				       "got=%d ref=%lld\n",
				       name, core_mask, r, col, (int)(int32_t)crow[col],
				       (long long)ref);
				err = -EIO;
				goto restore_ws;
			}
			float val = (float)ref * mat.scales[col];

			if (val > best_val || (val == best_val && col < best_idx)) {
				best_val = val;
				best_idx = col;
			}
		}
		if (argmax_got[r] != best_idx) {
			printk("[rknpu_w8a8] selftest %s argmax mask=0x%x row=%u got=%u ref=%u\n",
			       name, core_mask, r, argmax_got[r], best_idx);
			err = -EIO;
			goto restore_ws;
		}
	}

	printk("[rknpu_w8a8] selftest %s mask=0x%x m=%u k=%u n=%u ok "
	       "(dcomp=%u/%u tiles %zu/%zu B, baked=%zu B, argmax exact)\n",
	       name, core_mask, m, k, n, n_comp, mat.n_dcomp_tiles,
	       mat.weight_bytes, (size_t)k * n, used_bake);

restore_ws:
	k_mutex_lock(&w8a8_lock, K_FOREVER);
	g_w8_ws = saved_ws;
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static int run_w8a8_split_half_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	const uint32_t k = 32U;
	const uint32_t n = W8A8_SPLIT_HALF_MIN_N;
	size_t ws_bytes = 768U * 1024U;
	size_t w_bytes = rknpu_w8a8_packed_bytes(k, n);
	size_t c_bytes = ROUND_UP((size_t)n * sizeof(float), DMA_CACHE_LINE);
	size_t bake_cap = 128U * 1024U;

	if (ws_bytes + w_bytes + c_bytes + bake_cap > sizeof(w8a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w8a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	float *c_buf = (float *)p;
	p += c_bytes;
	uint8_t *bake_buf = p;

	size_t raw_w_bytes = ROUND_UP((size_t)k * (size_t)n, DMA_CACHE_LINE);
	int8_t *weights = (int8_t *)w_ptr;
	float *scales = (float *)(w_ptr + raw_w_bytes);
	uint32_t nb_count = n / WEIGHT_N_GROUP;

	float x_raw[32], norm_w[32], y_ref[32];
	float sum_sq = 0.0f;

	for (uint32_t kk = 0U; kk < k; ++kk) {
		x_raw[kk] = (float)w8_st_elem(0x13579bdfU, 0U, kk) * 0.02f;
		norm_w[kk] = 0.8f + 0.01f * (float)kk;
		sum_sq = fmaf(x_raw[kk], x_raw[kk], sum_sq);
	}
	float inv_rms = 1.0f / sqrtf(sum_sq / (float)k + 1e-6f);
	for (uint32_t kk = 0U; kk < k; ++kk) {
		y_ref[kk] = (x_raw[kk] * inv_rms) * norm_w[kk];
	}

	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
			uint32_t row = nb * WEIGHT_N_GROUP + nl;
			int8_t *dst = weights + ((size_t)nb * WEIGHT_N_GROUP + nl) * WEIGHT_K_GROUP;

			scales[row] = 1.0f;
			for (uint32_t kl = 0U; kl < WEIGHT_K_GROUP; ++kl) {
				dst[kl] = w8_st_elem(0x2468ace1U, row, kl);
			}
		}
	}

	/* Create an exact cross-half tie at col 17 (Half 0) and col 40000 (Half 1): 17 must win. */
	int8_t *r17 = weights + (size_t)17U * WEIGHT_K_GROUP;
	int8_t *r40k = weights + (size_t)40000U * WEIGHT_K_GROUP;
	for (uint32_t kl = 0U; kl < WEIGHT_K_GROUP; ++kl) {
		r17[kl] = (y_ref[kl] >= 0.0f) ? 63 : -63;
		r40k[kl] = r17[kl];
	}

	uint32_t w_phys = 0U;
	if (!w8_range_to_phys32(weights, raw_w_bytes, &w_phys)) {
		return -EFAULT;
	}
	int err = rknpu_cache_clean(w_phys, raw_w_bytes);
	if (err != 0) {
		return err;
	}

	struct rknpu_w8a8_matrix mat = {
		.weights = weights,
		.scales = scales,
		.k = k,
		.n = n,
		.total_bytes = w_bytes,
	};

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	struct w8a8_workspace saved_ws = g_w8_ws;
	err = w8a8_workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w8a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w8a8_run_f32(&mat, y_ref, c_buf, 1U, n, core_mask, submit_flags, false);
	if (err != 0) {
		goto restore_ws;
	}
	float ref_val = -INFINITY;
	uint32_t ref_idx = UINT32_MAX;
	for (uint32_t col = 0U; col < n; ++col) {
		if (c_buf[col] > ref_val || (c_buf[col] == ref_val && col < ref_idx)) {
			ref_val = c_buf[col];
			ref_idx = col;
		}
	}

	uint32_t got_u = UINT32_MAX, got_ru = UINT32_MAX;
	err = rknpu_w8a8_run_argmax(&mat, y_ref, &got_u, 1U, core_mask, submit_flags);
	if (err == 0) {
		err = rknpu_w8a8_run_rmsnorm_argmax(&mat, x_raw, norm_w, 1e-6f,
						    &got_ru, core_mask, submit_flags);
	}
	if (err != 0) {
		goto restore_ws;
	}
	if (got_u != ref_idx || got_ru != ref_idx) {
		printk("[rknpu_w8a8] split-half unbaked mismatch: got=%u/%u ref=%u\n",
		       got_u, got_ru, ref_idx);
		err = -EIO;
		goto restore_ws;
	}

	size_t used_bake = 0U;
	err = rknpu_w8a8_bake_chains(&mat, core_mask, BIT(0), bake_buf, bake_cap, &used_bake);
	if (err != 0 || !mat.half_baked[0].valid || !mat.half_baked[1].valid) {
		printk("[rknpu_w8a8] split-half bake failed (%d)\n", err);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	uint32_t got_b = UINT32_MAX;
	err = rknpu_w8a8_run_argmax(&mat, y_ref, &got_b, 1U, core_mask, submit_flags);
	if (err != 0 || got_b != ref_idx) {
		printk("[rknpu_w8a8] split-half baked mismatch: err=%d got=%u ref=%u\n",
		       err, got_b, ref_idx);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	printk("[rknpu_w8a8] selftest split-half+rmsnorm mask=0x%x k=%u n=%u ok (bit-exact)\n",
	       core_mask, k, n);

restore_ws:
	k_mutex_lock(&w8a8_lock, K_FOREVER);
	g_w8_ws = saved_ws;
	k_mutex_unlock(&w8a8_lock);
	return err;
}

static int run_w8a8_dpu_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	/* Verify 3-core W8A8 DCOMP DPU dequant + DPU Hardware SiLU Gate+Up FFN (M=1 & M=3). */
	const uint32_t k_gu = 64U, n_gu = 6144U, f_dim = 3072U, n_dn = 128U;
	size_t ws_bytes = 1536U * 1024U;
	size_t q8_gu_bytes = ROUND_UP((size_t)n_gu * (k_gu + k_gu / 16U), DMA_CACHE_LINE);
	size_t q8_dn_bytes = ROUND_UP((size_t)n_dn * (f_dim + f_dim / 16U), DMA_CACHE_LINE);
	size_t p_gu_bytes = rknpu_w8a8_packed_bytes_ex(k_gu, n_gu, true);
	size_t p_dn_bytes = rknpu_w8a8_packed_bytes_ex(f_dim, n_dn, true);
	size_t bake_cap = 256U * 1024U;
	size_t io_bytes = 128U * 1024U;

	if (ws_bytes + q8_gu_bytes + q8_dn_bytes + p_gu_bytes + p_dn_bytes + bake_cap + io_bytes >
	    sizeof(w8a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w8a8_st_pool;
	uint8_t *ws_ptr = p; p += ws_bytes;
	uint8_t *q8_gu = p;  p += q8_gu_bytes;
	uint8_t *q8_dn = p;  p += q8_dn_bytes;
	uint8_t *p_gu = p;   p += p_gu_bytes;
	uint8_t *p_dn = p;   p += p_dn_bytes;
	uint8_t *bake_buf = p; p += bake_cap;
	float *x_buf = (float *)p;
	float *out_cpu = x_buf + 4U * k_gu;
	float *out_dpu = out_cpu + 4U * n_gu;
	float *out_1c = out_dpu + 4U * n_gu;

	uint16_t s16_gu = rknpu_dpu_f32_to_f16_bits(0.002f);
	uint16_t s16_dn = rknpu_dpu_f32_to_f16_bits(0.001f);

	for (uint32_t row = 0U; row < n_gu; ++row) {
		uint8_t *dst = q8_gu + (size_t)row * (k_gu + k_gu / 16U);

		for (uint32_t j = 0U; j < k_gu; ++j) {
			dst[j] = (uint8_t)w8_st_elem(0x11223344U, row, j);
		}
		for (uint32_t b = 0U; b < k_gu / 32U; ++b) {
			memcpy(dst + k_gu + b * 2U, &s16_gu, 2U);
		}
	}
	for (uint32_t row = 0U; row < n_dn; ++row) {
		uint8_t *dst = q8_dn + (size_t)row * (f_dim + f_dim / 16U);

		for (uint32_t j = 0U; j < f_dim; ++j) {
			dst[j] = (uint8_t)w8_st_elem(0x55667788U, row, j);
		}
		for (uint32_t b = 0U; b < f_dim / 32U; ++b) {
			memcpy(dst + f_dim + b * 2U, &s16_dn, 2U);
		}
	}

	struct rknpu_w8a8_matrix gu_mat, dn_mat;
	int err = rknpu_w8a8_pack_from_q8_ex(q8_gu, k_gu, n_gu, p_gu, p_gu_bytes, true, &gu_mat);

	if (err == 0) {
		err = rknpu_w8a8_pack_from_q8_ex(q8_dn, f_dim, n_dn, p_dn, p_dn_bytes, true, &dn_mat);
	}
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w8a8_lock, K_FOREVER);
	struct w8a8_workspace saved_ws = g_w8_ws;

	err = w8a8_workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w8a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	size_t used_gu = 0U, used_dn = 0U;

	err = rknpu_w8a8_bake_chains(&gu_mat, core_mask, BIT(0) | BIT(7),
				     bake_buf, bake_cap, &used_gu);
	if (err == 0) {
		used_gu = ROUND_UP(used_gu, DMA_CACHE_LINE);
		err = rknpu_w8a8_bake_chains(&dn_mat, core_mask, BIT(0) | BIT(7),
					     bake_buf + used_gu, bake_cap - used_gu, &used_dn);
	}
	if (err != 0 || !gu_mat.dpu_baked[0].valid || !gu_mat.dpu_silu_baked[0].valid ||
	    !gu_mat.dpu_silu_baked[1].valid || !dn_mat.dpu_baked[0].valid) {
		printk("[rknpu_w8a8] DPU bake failed (%d)\n", err);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	for (uint32_t i = 0U; i < 3U * k_gu; ++i) {
		x_buf[i] = (float)w8_st_elem(0x99aabbccU, i / k_gu, i % k_gu) * 0.01f;
	}

	static const uint32_t ms[2] = { 1U, 3U };

	for (uint32_t mi = 0U; mi < 2U; ++mi) {
		uint32_t m = ms[mi];

		/* A. Linear DCOMP + DPU Hardware Dequant vs CPU NEON + 1c vs 3c bit-exact. */
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
		err = rknpu_w8a8_run_f32(&gu_mat, x_buf, out_cpu, m, n_gu, core_mask,
					 submit_flags, false);
		if (err != 0) {
			goto restore_ws;
		}
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_ON);
		err = rknpu_w8a8_run_f32(&gu_mat, x_buf, out_dpu, m, n_gu, core_mask,
					 submit_flags, false);
		if (err == 0) {
			err = rknpu_w8a8_run_f32(&gu_mat, x_buf, out_1c, m, n_gu,
						 RKNPU_CORE_MASK_0, submit_flags, false);
		}
		if (err != 0) {
			goto restore_ws;
		}
		if (memcmp(out_dpu, out_1c, (size_t)m * n_gu * sizeof(float)) != 0) {
			printk("[rknpu_w8a8] DPU linear M=%u 1c vs 3c mismatch!\n", m);
			err = -EIO;
			goto restore_ws;
		}
		double dot = 0.0, nr = 0.0, ng = 0.0;

		for (size_t i = 0U; i < (size_t)m * n_gu; ++i) {
			dot += (double)out_cpu[i] * (double)out_dpu[i];
			nr += (double)out_cpu[i] * (double)out_cpu[i];
			ng += (double)out_dpu[i] * (double)out_dpu[i];
		}
		double cos_l = (nr > 0.0 && ng > 0.0) ? (dot / (sqrt(nr) * sqrt(ng))) : 1.0;

		if (cos_l < 0.9999) {
			printk("[rknpu_w8a8] DPU linear M=%u cos=%.6f < 0.9999\n", m, cos_l);
			err = -EIO;
			goto restore_ws;
		}

		/* B. Fused W8A8 Gate+Up DPU Hardware SiLU -> Down FFN vs CPU + 1c vs 3c. */
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
		err = rknpu_w8a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_cpu, m, n_dn,
					     core_mask, submit_flags, false);
		if (err != 0) {
			goto restore_ws;
		}
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_ON);
		err = rknpu_w8a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_dpu, m, n_dn,
					     core_mask, submit_flags, false);
		if (err == 0) {
			err = rknpu_w8a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_1c, m, n_dn,
						     RKNPU_CORE_MASK_0, submit_flags, false);
		}
		if (err != 0) {
			goto restore_ws;
		}
		if (memcmp(out_dpu, out_1c, (size_t)m * n_dn * sizeof(float)) != 0) {
			printk("[rknpu_w8a8] DPU SiLU FFN M=%u 1c vs 3c mismatch!\n", m);
			err = -EIO;
			goto restore_ws;
		}
		dot = 0.0; nr = 0.0; ng = 0.0;
		for (size_t i = 0U; i < (size_t)m * n_dn; ++i) {
			dot += (double)out_cpu[i] * (double)out_dpu[i];
			nr += (double)out_cpu[i] * (double)out_cpu[i];
			ng += (double)out_dpu[i] * (double)out_dpu[i];
		}
		double cos_f = (nr > 0.0 && ng > 0.0) ? (dot / (sqrt(nr) * sqrt(ng))) : 1.0;

		if (cos_f < 0.999) {
			printk("[rknpu_w8a8] DPU SiLU FFN M=%u cos=%.6f < 0.999\n", m, cos_f);
			err = -EIO;
			goto restore_ws;
		}
		printk("[rknpu_w8a8] selftest DPU DCOMP+SiLU M=%u mask=0x%x ok "
		       "(lin_cos=%.6f ffn_cos=%.6f 1c==3c)\n",
		       m, core_mask, cos_l, cos_f);
	}

restore_ws:
	k_mutex_lock(&w8a8_lock, K_FOREVER);
	g_w8_ws = saved_ws;
	k_mutex_unlock(&w8a8_lock);
	return err;
}

int rknpu_w8a8_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	static const struct {
		const char *name;
		uint32_t m;
		uint32_t k;
		uint32_t n;
		uint32_t seed_a;
		uint32_t seed_b;
	} cases[] = {
		{ "k1024_m1",    1U, 1024U,  1024U, 0x13579bdfU, 0x2468ace1U },
		{ "k1024_m16",  16U, 1024U,  2048U, 0x9e3779b9U, 0x7f4a7c15U },
		{ "k3072_m1",    1U, 3072U,  1024U, 0x517cc1b7U, 0x27220a95U },
		{ "k3072_m16",  16U, 3072U,   512U, 0x85ebca6bU, 0xc2b2ae35U },
		{ "chain_n16k",  4U,  128U, 16384U, 0x3c6ef372U, 0xa54ff53aU },
	};
	static const struct {
		const char *name;
		uint32_t m;
		uint32_t k;
		uint32_t n;
		uint32_t seed_a;
		uint32_t seed_b;
		bool expect_compress;
	} dcomp_cases[] = {
		{ "dcomp_k1024_m1",  1U, 1024U,  1024U, 0x13579bdfU, 0x2468ace1U, true  },
		{ "dcomp_k1024_m16", 16U, 1024U, 1024U, 0x9e3779b9U, 0x7f4a7c15U, true  },
		{ "dcomp_k3072_m1",  1U, 3072U,   384U, 0x517cc1b7U, 0x27220a95U, true  },
		{ "dcomp_chain6_m1", 1U,   32U, 28672U, 0x3c6ef372U, 0xa54ff53aU, true  },
		{ "dcomp_raw_fb",    1U,   64U,    64U, 0x85ebca6bU, 0xc2b2ae35U, false },
	};

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t masks[2];
	uint32_t n_masks = 0U;

	masks[n_masks++] = RKNPU_CORE_MASK_0;
	uint32_t req = (core_mask != 0U) ? (core_mask & avail) : avail;
	if (req == RKNPU_CORE_MASK_ALL || req == RKNPU_CORE_MASK_01) {
		masks[n_masks++] = req;
	}

	k_mutex_lock(&w8a8_selftest_lock, K_FOREVER);
	enum rknpu_dpu_policy saved_dpu = rknpu_dpu_get_policy();

	rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
	for (uint32_t mi = 0U; mi < n_masks && err == 0; ++mi) {
		for (size_t i = 0U; i < ARRAY_SIZE(cases) && err == 0; ++i) {
			err = run_w8a8_selftest_case(cases[i].name, cases[i].m, cases[i].k,
						     cases[i].n, masks[mi], submit_flags,
						     cases[i].seed_a, cases[i].seed_b);
		}
		for (size_t i = 0U; i < ARRAY_SIZE(dcomp_cases) && err == 0; ++i) {
			err = run_w8a8_dcomp_selftest_case(
				dcomp_cases[i].name, dcomp_cases[i].m, dcomp_cases[i].k,
				dcomp_cases[i].n, masks[mi], submit_flags,
				dcomp_cases[i].seed_a, dcomp_cases[i].seed_b,
				dcomp_cases[i].expect_compress);
		}
	}
	if (err == 0) {
		err = run_w8a8_split_half_selftest(masks[n_masks - 1U], submit_flags);
	}
	if (err == 0) {
		err = run_w8a8_dpu_selftest(masks[n_masks - 1U], submit_flags);
	}
	rknpu_dpu_set_policy(saved_dpu);
	k_mutex_unlock(&w8a8_selftest_lock);
	return err;
}
