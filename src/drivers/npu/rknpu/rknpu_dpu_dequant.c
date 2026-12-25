/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_dpu_dequant.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <string.h>
#include <zephyr/cache.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>

#include "llm_engine.h"
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif
#include "rknpu_regs.h"

#define DPU_CACHE_LINE       64U
#define DPU_CBUF_BANKS       12U
#define DPU_CBUF_BANK_BYTES  32768U
#define DPU_CBUF_ENTRY_BYTES 64U
#define DPU_ENTRIES_PER_BANK (DPU_CBUF_BANK_BYTES / DPU_CBUF_ENTRY_BYTES)
#define DPU_PREC_INT8        0U
#define DPU_PREC_INT32       4U
#define DPU_PREC_FP32        5U
#define DPU_CORE_MISC_QD_EN  BIT(0)
#define DPU_W4_MAX_WAVES     16U

static enum rknpu_dpu_policy g_dpu_policy = RKNPU_DPU_POLICY_AUTO;
static atomic_t g_silu_lut_loaded_mask = ATOMIC_INIT(0);
static K_MUTEX_DEFINE(g_dpu_lut_lock);

/* Static DMA buffers for SiLU LUT broadcast load and shared W4 Conv-Reduce weights. */
static uint64_t g_lut_cmd[RKNPU_MAX_CORES * RKNPU_DPU_LUT_LOAD_QWORDS] __aligned(DPU_CACHE_LINE);
static uint8_t  g_lut_scratch[256] __aligned(DPU_CACHE_LINE);
static int16_t  g_w4_conv_wt[DPU_W4_MAX_WAVES * 256U] __aligned(DPU_CACHE_LINE);
static uint32_t g_w4_conv_wt_waves;

/* Static DMA buffers for rknpu_dpu_selftest(). */
static uint64_t g_dpu_st_cmd[6U * RKNPU_DPU_GEMM_SLOT_QWORDS] __aligned(DPU_CACHE_LINE);
static int8_t   g_dpu_st_feat[128U] __aligned(DPU_CACHE_LINE);
static int8_t   g_dpu_st_wt[128U * 128U] __aligned(DPU_CACHE_LINE);
static float    g_dpu_st_scr[512U] __aligned(DPU_CACHE_LINE);
static float    g_dpu_st_out[512U] __aligned(DPU_CACHE_LINE);
static uint32_t g_dpu_st_coeff[512U] __aligned(DPU_CACHE_LINE);
static uint16_t g_dpu_st_nrdma[512U * 2U] __aligned(DPU_CACHE_LINE);

static inline bool dpu_range_to_phys32(const void *ptr, uint64_t bytes, uint32_t *phys_out)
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

static inline uint32_t dpu_popcount3(uint32_t mask)
{
	return ((mask & 1U) ? 1U : 0U) + ((mask & 2U) ? 1U : 0U) + ((mask & 4U) ? 1U : 0U);
}

static uint32_t dpu_effective_core_mask(uint32_t requested, uint32_t avail, uint32_t work_units)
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

void rknpu_dpu_set_policy(enum rknpu_dpu_policy policy)
{
	if ((unsigned int)policy <= (unsigned int)RKNPU_DPU_POLICY_ON) {
		g_dpu_policy = policy;
	}
}

enum rknpu_dpu_policy rknpu_dpu_get_policy(void)
{
	return g_dpu_policy;
}

const char *rknpu_dpu_policy_name(enum rknpu_dpu_policy policy)
{
	switch (policy) {
	case RKNPU_DPU_POLICY_OFF:
		return "off";
	case RKNPU_DPU_POLICY_AUTO:
		return "auto";
	case RKNPU_DPU_POLICY_ON:
		return "on";
	default:
		return "unknown";
	}
}

bool rknpu_dpu_is_low_cpu(void)
{
#ifdef CONFIG_LLM_RK3588
	if (llm_rk3588_get_vm2_sim()) {
		return true;
	}
#endif
	return tp_get_threads() <= 2U;
}

bool rknpu_dpu_should_use_w8_linear(uint32_t m, uint32_t n)
{
	if (g_dpu_policy == RKNPU_DPU_POLICY_OFF || (m != 1U && m != 3U) ||
	    n > RKNPU_DPU_MAX_CHANNELS) {
		return false;
	}
	if (g_dpu_policy == RKNPU_DPU_POLICY_ON) {
		return true;
	}
	/* AUTO: 1xA55 wins on all shapes (M=1 & M=3); 4xA76 wins on M=1 small-N (O_proj/Down). */
	if (rknpu_dpu_is_low_cpu()) {
		return true;
	}
	return (m == 1U && n <= 1024U);
}

bool rknpu_dpu_should_use_w8_silu(uint32_t m)
{
	if (g_dpu_policy == RKNPU_DPU_POLICY_OFF || (m != 1U && m != 3U)) {
		return false;
	}
	if (g_dpu_policy == RKNPU_DPU_POLICY_ON) {
		return true;
	}
	/* AUTO: Hardware SiLU wins on M=1 for both 4xA76 (+0.86 ms) and 1xA55 (+13.13 ms), and M=3 on 1xA55. */
	if (m == 1U) {
		return true;
	}
	return rknpu_dpu_is_low_cpu();
}

bool rknpu_dpu_should_use_w4_linear(uint32_t m, uint32_t n, uint32_t n_waves)
{
	if (g_dpu_policy == RKNPU_DPU_POLICY_OFF || (m != 1U && m != 3U) ||
	    n > RKNPU_DPU_MAX_CHANNELS) {
		return false;
	}
	if (g_dpu_policy == RKNPU_DPU_POLICY_ON) {
		return true;
	}
	/* AUTO: 4xA76 NEON wins on W4A8 linear; 1xA55 wins on M=1 (QKV/Down) and M=3 2-wave Down. */
	if (!rknpu_dpu_is_low_cpu()) {
		return false;
	}
	if (m == 1U) {
		return (n >= 4096U || n_waves >= 2U);
	}
	return (n_waves >= 2U);
}

bool rknpu_dpu_should_use_w4_silu(uint32_t m)
{
	if (g_dpu_policy == RKNPU_DPU_POLICY_OFF || (m != 1U && m != 3U)) {
		return false;
	}
	if (g_dpu_policy == RKNPU_DPU_POLICY_ON) {
		return true;
	}
	/* AUTO: Hardware SiLU eliminates 1xA55 SwiGLU cost; 4xA76 stays on NEON SwiGLU for W4A8. */
	return rknpu_dpu_is_low_cpu();
}

uint16_t rknpu_dpu_f32_to_f16_bits(float v)
{
	__fp16 h = (__fp16)v;
	uint16_t bits;

	memcpy(&bits, &h, sizeof(bits));
	return bits;
}

float rknpu_dpu_f16_bits_to_f32(uint16_t bits)
{
	__fp16 h;

	memcpy(&h, &bits, sizeof(h));
	return (float)h;
}

int32_t rknpu_dpu_compute_w_shift(const float *w_scales, uint32_t n)
{
	float max_abs = 0.0f;
	float min_pos = FLT_MAX;

	for (uint32_t i = 0U; i < n; ++i) {
		float a = fabsf(w_scales[i]);

		if (a > max_abs) {
			max_abs = a;
		}
		if (a > 0.0f && a < min_pos) {
			min_pos = a;
		}
	}
	if (max_abs == 0.0f || !isfinite(max_abs)) {
		return 0;
	}

	int max_exp = 0;

	(void)frexpf(max_abs, &max_exp);
	int32_t shift = 14 - max_exp;

	if (min_pos < FLT_MAX) {
		int min_exp = 0;

		(void)frexpf(min_pos, &min_exp);
		int32_t min_needed = -12 - min_exp;

		if (min_needed > shift) {
			shift = MIN(min_needed, 15 - max_exp);
		}
	}
	if (shift < -12) {
		shift = -12;
	}
	if (shift > 14) {
		shift = 14;
	}
	return shift;
}

int rknpu_dpu_pack_w_scales_erdma(const float *w_scales, uint32_t n, uint32_t n_padded,
				  int32_t w_shift_exp, uint32_t *coeff_dst)
{
	if (!w_scales || !coeff_dst || n == 0U || n_padded < n) {
		return -EINVAL;
	}

	float factor = ldexpf(1.0f, (int)w_shift_exp);

	for (uint32_t i = 0U; i < n; ++i) {
		coeff_dst[i] = (uint32_t)rknpu_dpu_f32_to_f16_bits(w_scales[i] * factor);
	}
	for (uint32_t i = n; i < n_padded; ++i) {
		coeff_dst[i] = 0U;
	}

	uint32_t phys;
	size_t bytes = ROUND_UP((size_t)n_padded * sizeof(uint32_t), DPU_CACHE_LINE);

	if (!dpu_range_to_phys32(coeff_dst, bytes, &phys)) {
		return -EFAULT;
	}
	return rknpu_cache_clean(phys, bytes);
}

int rknpu_dpu_pack_w_scales_nrdma(const float *w_scales, uint32_t n, uint32_t n_padded,
				  float mul_factor, uint16_t *coeff_dst)
{
	if (!w_scales || !coeff_dst || n == 0U || n_padded < n || (n_padded % 4U) != 0U) {
		return -EINVAL;
	}

	for (uint32_t g = 0U; g < n_padded / 4U; ++g) {
		uint16_t *dst = coeff_dst + (size_t)g * 8U;

		for (uint32_t lane = 0U; lane < 4U; ++lane) {
			uint32_t col = g * 4U + lane;
			float v = (col < n) ? (w_scales[col] * mul_factor) : 0.0f;

			dst[lane] = rknpu_dpu_f32_to_f16_bits(v);
			dst[4U + lane] = 0U;
		}
	}

	uint32_t phys;
	size_t bytes = ROUND_UP((size_t)(n_padded / 4U) * 8U * sizeof(uint16_t), DPU_CACHE_LINE);

	if (!dpu_range_to_phys32(coeff_dst, bytes, &phys)) {
		return -EFAULT;
	}
	return rknpu_cache_clean(phys, bytes);
}

void rknpu_dpu_split_a_scale(float a_scale, int32_t w_shift_exp,
			     uint16_t *bs_f16_out, uint16_t *bn_f16_out)
{
	float eff = ldexpf(a_scale, -(int)w_shift_exp);
	float abs_eff = fabsf(eff);

	if (abs_eff == 0.0f || !isfinite(abs_eff)) {
		*bs_f16_out = 0U;
		*bn_f16_out = 0U;
		return;
	}

	/* Keep BS_MUL inside normal FP16 [2^-13, 2^15]; spill excess power of 2 into BN_MUL. */
	if (abs_eff >= 1.220703125e-4f && abs_eff <= 32768.0f) {
		*bs_f16_out = rknpu_dpu_f32_to_f16_bits(eff);
		*bn_f16_out = 0U;
		return;
	}

	int eff_exp = 0;

	(void)frexpf(abs_eff, &eff_exp);
	int bn_exp = eff_exp;

	if (bn_exp < -14) {
		bn_exp = -14;
	}
	if (bn_exp > 14) {
		bn_exp = 14;
	}
	float bn_val = ldexpf(1.0f, bn_exp);
	float bs_val = ldexpf(eff, -bn_exp);

	*bs_f16_out = rknpu_dpu_f32_to_f16_bits(bs_val);
	*bn_f16_out = rknpu_dpu_f32_to_f16_bits(bn_val);
}

void rknpu_dpu_patch_rows(const struct rknpu_dpu_row_patch *patches, uint32_t patch_count,
			  const float *a_scales, uint32_t m,
			  int32_t w_shift_exp, int32_t up_w_shift_exp)
{
	uint16_t row_bs[64];
	uint16_t row_bn[64];
	uint16_t row_silu_bs[64];
	uint16_t row_up_bs[64];
	uint16_t row_up_bn[64];

	for (uint32_t r = 0U; r < m; ++r) {
		rknpu_dpu_split_a_scale(a_scales[r], w_shift_exp, &row_bs[r], &row_bn[r]);
		row_silu_bs[r] = rknpu_dpu_f32_to_f16_bits(a_scales[r]);
		rknpu_dpu_split_a_scale(a_scales[r] / RKNPU_DPU_SILU_LUT_SCALE,
					up_w_shift_exp, &row_up_bs[r], &row_up_bn[r]);
	}

	for (uint32_t i = 0U; i < patch_count; ++i) {
		const struct rknpu_dpu_row_patch *p = &patches[i];
		uint32_t r = p->row;

		if (p->is_silu) {
			p->cmd_slot[p->bs_mul_idx] =
				RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG,
					  ((uint32_t)row_silu_bs[r]) << 16);
			sys_cache_data_flush_range((uint8_t *)p->cmd_slot + 64U, 64U);
		} else {
			uint16_t bs = p->div_lut_scale ? row_up_bs[r] : row_bs[r];
			uint16_t bn = p->div_lut_scale ? row_up_bn[r] : row_bn[r];

			p->cmd_slot[p->bs_mul_idx] =
				RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, ((uint32_t)bs) << 16);
			p->cmd_slot[p->bn_cfg_idx] =
				RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, (bn != 0U) ? 0x42U : 0x53U);
			p->cmd_slot[p->bn_mul_idx] =
				RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG,
					  (bn != 0U) ? (((uint32_t)bn) << 16) : 0U);
			sys_cache_data_flush_range((uint8_t *)p->cmd_slot + 64U, 128U);
		}
	}
}

uint32_t rknpu_dpu_emit_w8a8_gemm_dcomp(uint64_t *dst, uint32_t m_cur, uint32_t k,
					uint32_t tile_n, uint32_t feat_phys,
					uint32_t weight_phys, uint32_t out_phys,
					const struct rknpu_dcomp_tile *dcomp,
					bool out_fp32, uint32_t next_addr,
					uint32_t next_qwords)
{
	bool use_dcomp = (dcomp != NULL && dcomp->compressed);
	uint32_t entries = DIV_ROUND_UP(m_cur * k, DPU_CBUF_ENTRY_BYTES);
	uint32_t data_banks = MAX(1U, DIV_ROUND_UP(entries, DPU_ENTRIES_PER_BANK));
	uint32_t cbuf_con0 = ((DPU_CBUF_BANKS - data_banks) << 4) | data_banks;
	uint32_t data_size0 = (m_cur << 16) | 1U;
	uint32_t data_size1 = ((k - 1U) << 16) | k;
	uint32_t dma_con2 = 0x10000000U - (m_cur * 3U);
	uint32_t out_prec = out_fp32 ? DPU_PREC_FP32 : DPU_PREC_INT32;
	uint32_t dpu_format = (out_prec << 29) | (DPU_PREC_INT8 << 26) | DPU_PREC_INT8;
	uint32_t dcomp_ctrl = use_dcomp ? 1U : 0U;
	uint32_t dcomp_regnum = use_dcomp ? RKNPU_DCOMP_NORMAL_REGNUM : 0U;
	uint32_t idx = 0U;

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

	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG,
			       (DPU_PREC_INT8 << 8) | DPU_CORE_MISC_QD_EN);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, m_cur - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, tile_n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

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
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x000007fcU);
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
	/* Omit 0x4100..0x412c zero writes so task_pp_en ping-pong never clobbers shared LUT regs. */

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_w4a8_gemm(uint64_t *dst, uint32_t m_hw, uint32_t k, uint32_t tile_n,
				  uint32_t feat_phys, uint32_t weight_phys, uint32_t out_phys,
				  uint32_t dpu_data_format, uint32_t next_addr,
				  uint32_t next_qwords)
{
	uint32_t k_banks = MAX(1U, DIV_ROUND_UP((m_hw * k) / 2U, DPU_CBUF_BANK_BYTES));
	uint32_t cbuf_con0 = ((DPU_CBUF_BANKS - k_banks) << 4) | k_banks;
	uint32_t cbuf_con1 = m_hw * DIV_ROUND_UP(k, 128U);
	uint32_t dma_con2 = (uint32_t)(-(int32_t)(3U * m_hw)) & 0x0fffffffU;
	uint32_t surf_stride = (((dpu_data_format >> 29) & 7U) == DPU_PREC_FP32)
				       ? (m_hw * 32U) : (m_hw * 16U);
	uint32_t surf_add = (((dpu_data_format >> 29) & 7U) == DPU_PREC_FP32)
				    ? (m_hw * 256U) : (m_hw * 128U);
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0x00000360U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 0x0000000eU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0x00000360U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, 2U << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, 9U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, (m_hw << 16) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, ((k - 1U) << 16) | k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, m_hw);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_hw);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, (tile_n * k) / 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, k / 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2, (1U << 24) | (1U << 16) | tile_n);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, cbuf_con1);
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
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, 0x000f000fU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, 4U * m_hw);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, dma_con2);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, (m_hw << 16) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, weight_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, 0x00000601U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, m_hw - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, tile_n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x000001e4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, dpu_data_format);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, surf_stride);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, m_hw - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH,
			       ((tile_n - 1U) << 16) | (tile_n - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x000007feU);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, tile_n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, m_hw - 1U);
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
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, surf_add);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	/* Omit 0x4100..0x412c zero writes so task_pp_en ping-pong never clobbers shared LUT regs. */

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_w4a8_reduce_conv(uint64_t *dst, uint32_t rows, uint32_t waves,
					 uint32_t storage_rows, uint32_t a_phys,
					 uint32_t wt_phys, uint32_t c_phys, bool out_fp32,
					 uint32_t next_addr, uint32_t next_qwords)
{
	uint32_t banks = DIV_ROUND_UP(rows * 64U * (waves + 1U), DPU_CBUF_BANK_BYTES);
	uint32_t stride = ROUND_UP(rows, 4U) * 16U;
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1,
			       (storage_rows == rows) ? 0x90U : 0x20000090U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, (waves + 1U) << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, 10U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, ((rows * 2U) << 16) | waves);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, (7U << 16) | 16U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, rows);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, rows);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, waves * 512U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, waves * 64U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2, (2U << 24) | (waves << 16) | 8U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, ((DPU_CBUF_BANKS - banks) << 4) | banks);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, rows);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, 11U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON1, 0x10000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON2, 0x10000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON3, 0x10000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON4, 0x10000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, a_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, 0x000f000fU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1,
			       (storage_rows == rows) ? (rows * 8U) : (storage_rows * 2U));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2,
			       storage_rows * 2U * ((waves > 4U) ? (waves - 4U) : 0U));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, ((rows * 2U) << 16) | waves);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, 16U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, wt_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 7U);

	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, 0x101U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, rows - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, 15U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT,
			       out_fp32 ? 0xa4000001U : 0x84000001U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, c_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, stride);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, rows - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, (7U << 16) | 15U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x36eU);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, 15U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, rows - 1U);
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
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, stride * 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	if ((idx & 1U) != 0U) {
		dst[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_dequant_task(uint64_t *dst, uint32_t src_rows, uint32_t channels,
				     uint32_t input_phys, uint32_t coeff_phys,
				     uint32_t output_phys, uint16_t bs_f16, uint16_t bn_f16,
				     uint32_t next_addr, uint32_t next_qwords,
				     uint32_t *bs_idx_out, uint32_t *bn_cfg_idx_out,
				     uint32_t *bn_mul_idx_out)
{
	uint32_t c = channels - 1U;
	bool use_bn = (bn_f16 != 0U);
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e5U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT,
			       (DPU_PREC_FP32 << 29) | (DPU_PREC_FP32 << 26) | DPU_PREC_FP32);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, output_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 16U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, (c << 16) | c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x42U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	if (bs_idx_out) {
		*bs_idx_out = idx;
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, ((uint32_t)bs_f16) << 16);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, 0U);
	if (bn_cfg_idx_out) {
		*bn_cfg_idx_out = idx;
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, use_bn ? 0x42U : 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	if (bn_mul_idx_out) {
		*bn_mul_idx_out = idx;
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG,
			       use_bn ? (((uint32_t)bn_f16) << 16) : 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x10c003c4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 16U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}

	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_CH, c);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_BASE_ADDR, input_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BS_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_NRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BN_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_CFG, 0x4000000cU);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_BASE_ADDR, coeff_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_STRIDE, 16U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_FEATURE_MODE_CFG,
			       (5U << 15) | (15U << 11) | (5U << 5) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_DMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SURF_NOTCH, (src_rows - 1U) * 16U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_PAD_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_WEIGHT, 0x01010101U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_NOTCH, 0U);
	if ((idx & 1U) != 0U) {
		dst[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_DPU_RDMA);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_ew_add_task(uint64_t *dst, uint32_t src_a_rows, uint32_t src_b_rows,
				    uint32_t w_pix, uint32_t n_elems, uint32_t in_a_phys,
				    uint32_t in_b_phys, uint32_t out_phys, uint16_t bs_f16,
				    uint32_t next_addr, uint32_t next_qwords)
{
	uint32_t ch = n_elems / w_pix;
	uint32_t c = ch - 1U;
	uint32_t wm1 = w_pix - 1U;
	uint32_t dst_stride = w_pix * 16U;
	bool use_bs = (bs_f16 != rknpu_dpu_f32_to_f16_bits(1.0f));
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e5U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT,
			       (DPU_PREC_FP32 << 29) | (DPU_PREC_FP32 << 26) | DPU_PREC_FP32);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, dst_stride);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, wm1);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, (c << 16) | c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, use_bs ? 0x42U : 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG,
			       use_bs ? (((uint32_t)bs_f16) << 16) : 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, wm1);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x10c203c0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, dst_stride);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}

	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_WIDTH, wm1);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_CH, c);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_BASE_ADDR, in_a_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BS_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_NRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BN_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_CFG, 0x4000000cU);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_BASE_ADDR, in_b_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_STRIDE, dst_stride);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_FEATURE_MODE_CFG,
			       (5U << 15) | (15U << 11) | (5U << 5) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_DMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SURF_NOTCH, (src_a_rows - 1U) * dst_stride);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_PAD_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_WEIGHT, 0x01010101U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_NOTCH, (src_b_rows - 1U) * dst_stride);
	if ((idx & 1U) != 0U) {
		dst[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_DPU_RDMA);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_silu_task(uint64_t *dst, uint32_t src_rows, uint32_t channels,
				  uint32_t input_phys, uint32_t nrdma_coeff_phys,
				  uint32_t output_phys, uint16_t bs_f16,
				  uint32_t next_addr, uint32_t next_qwords,
				  uint32_t *bs_idx_out)
{
	uint32_t c = channels - 1U;
	uint32_t idx = 0U;

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e5U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT,
			       (DPU_PREC_FP32 << 29) | (DPU_PREC_FP32 << 26) | DPU_PREC_FP32);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, output_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 16U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, (c << 16) | c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x42U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	if (bs_idx_out) {
		*bs_idx_out = idx;
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, ((uint32_t)bs_f16) << 16);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, c);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x42U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x302U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 16U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}

	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_CH, c);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_BASE_ADDR, input_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BS_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_NRDMA_CFG, 8U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BN_BASE_ADDR, nrdma_coeff_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_CFG, 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_STRIDE, 16U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_FEATURE_MODE_CFG,
			       (5U << 15) | (15U << 11) | (5U << 5) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_DMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SURF_NOTCH, (src_rows - 1U) * 16U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_PAD_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_WEIGHT, 0x01010101U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_NOTCH, 0U);

	static const uint32_t lut_fields[][2] = {
		{ 0x4108U, 0x68U },
		{ 0x410cU, 0x60600U },
		{ 0x4110U, 0xffff8000U },
		{ 0x4114U, 0U },
		{ 0x4118U, 0U },
		{ 0x411cU, 32768U },
		{ 0x4120U, 0U },
		{ 0x4124U, 0U },
		{ 0x4128U, 8192U << 16 },
		{ 0x412cU, 13U << 5 },
	};
	for (size_t i = 0U; i < ARRAY_SIZE(lut_fields); ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, lut_fields[i][0], lut_fields[i][1]);
	}
	if ((idx & 1U) != 0U) {
		dst[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_DPU_RDMA);
	return idx + RKNPU_PC_TAIL_COUNT;
}

uint32_t rknpu_dpu_emit_silu_lut_load(uint64_t *dst, uint32_t dummy_in_phys,
				      uint32_t dummy_out_phys)
{
	uint32_t idx = 0U;

	for (uint32_t table = 0U; table < 2U; ++table) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, 0x4100U, (2U | table) << 16);
		for (int i = 0; i < 513; ++i) {
			double x = (double)(i + (table == 0U ? -512 : 0)) / 64.0;
			double y = x / (1.0 + exp(-x));
			int code = (int)lrint(y * (double)RKNPU_DPU_SILU_LUT_SCALE);

			if (code < -32768) {
				code = -32768;
			} else if (code > 32767) {
				code = 32767;
			}
			dst[idx++] = RKNPU_CMD(TGT_DPU, 0x4104U, (uint32_t)code);
		}
	}

	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x1e5U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT,
			       (DPU_PREC_FP32 << 29) | (DPU_PREC_FP32 << 26) | DPU_PREC_FP32);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, dummy_out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 32U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, 0x30003U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 2U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, 3U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x20040U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0x80000000U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0x6c000000U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x302U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 10U << 12);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 32U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}

	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_S_POINTER, 14U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_WIDTH, 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_DATA_CUBE_CH, 3U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_BASE_ADDR, dummy_in_phys);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BS_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_NRDMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_BN_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_CFG, 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_ERDMA_BASE_ADDR, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_STRIDE, 32U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_FEATURE_MODE_CFG,
			       (5U << 15) | (15U << 11) | (5U << 5) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SRC_DMA_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_SURF_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_PAD_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_WEIGHT, 0x01010101U);
	dst[idx++] = RKNPU_CMD(TGT_RDMA, REG_RDMA_EW_SURF_NOTCH, 0U);

	static const uint32_t lut_fields[][2] = {
		{ 0x4108U, 0x68U },
		{ 0x410cU, 0x60600U },
		{ 0x4110U, 0xffff8000U },
		{ 0x4114U, 0U },
		{ 0x4118U, 0U },
		{ 0x411cU, 32768U },
		{ 0x4120U, 0U },
		{ 0x4124U, 0U },
		{ 0x4128U, 8192U << 16 },
		{ 0x412cU, 13U << 5 },
	};
	for (size_t i = 0U; i < ARRAY_SIZE(lut_fields); ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, lut_fields[i][0], lut_fields[i][1]);
	}
	if ((idx & 1U) != 0U) {
		dst[idx++] = RKNPU_CMD(TGT_NOP, 0U, 0U);
	}

	rknpu_write_pc_tail(dst + idx, 0U, 0U, PC_OP_ENABLE_DPU_RDMA);
	return idx + RKNPU_PC_TAIL_COUNT;
}

void rknpu_dpu_invalidate_silu_lut(void)
{
	atomic_set(&g_silu_lut_loaded_mask, 0);
}

void rknpu_dpu_invalidate_silu_lut_core(uint32_t core)
{
	if (core < RKNPU_MAX_CORES) {
		atomic_and(&g_silu_lut_loaded_mask, ~(atomic_val_t)BIT(core));
	}
}

int rknpu_dpu_ensure_silu_lut(uint32_t core_mask, uint32_t submit_flags)
{
	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff = dpu_effective_core_mask(core_mask, avail, RKNPU_MAX_CORES);

	if (eff == 0U) {
		return -ENODEV;
	}

	if ((((uint32_t)atomic_get(&g_silu_lut_loaded_mask)) & eff) == eff) {
		return 0;
	}

	k_mutex_lock(&g_dpu_lut_lock, K_FOREVER);
	if ((((uint32_t)atomic_get(&g_silu_lut_loaded_mask)) & eff) == eff) {
		k_mutex_unlock(&g_dpu_lut_lock);
		return 0;
	}

	uint32_t cmd_phys, scr_phys;
	size_t slot_bytes = RKNPU_DPU_LUT_LOAD_QWORDS * sizeof(uint64_t);

	if (!dpu_range_to_phys32(g_lut_cmd, sizeof(g_lut_cmd), &cmd_phys) ||
	    !dpu_range_to_phys32(g_lut_scratch, sizeof(g_lut_scratch), &scr_phys)) {
		k_mutex_unlock(&g_dpu_lut_lock);
		return -EFAULT;
	}

	memset(g_lut_scratch, 0, sizeof(g_lut_scratch));
	err = rknpu_cache_clean(scr_phys, sizeof(g_lut_scratch));
	if (err != 0) {
		k_mutex_unlock(&g_dpu_lut_lock);
		return err;
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES];
	uint32_t idx = 0U;

	memset(chains, 0, sizeof(chains));
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff & BIT(c))) {
			continue;
		}
		uint64_t *slot = g_lut_cmd + (size_t)idx * RKNPU_DPU_LUT_LOAD_QWORDS;
		uint32_t slot_phys = cmd_phys + idx * (uint32_t)slot_bytes;
		uint32_t qw = rknpu_dpu_emit_silu_lut_load(slot, scr_phys,
							   scr_phys + 64U + c * 64U);

		chains[c].first_addr = slot_phys;
		chains[c].first_qwords = qw;
		chains[c].task_count = 1U;
		chains[c].clean_addr = slot_phys;
		chains[c].clean_bytes = (uint32_t)slot_bytes;
		chains[c].done_mask = RKNPU_INT_DPU_DONE;
		idx++;
	}

	err = rknpu_submit_chain(eff, chains, submit_flags | RKNPU_SUBMIT_NO_PP,
				 RKNPU_SUBMIT_TIMEOUT_US, NULL);
	if (err == 0) {
		atomic_or(&g_silu_lut_loaded_mask, (atomic_val_t)eff);
	}
	k_mutex_unlock(&g_dpu_lut_lock);
	return err;
}

int rknpu_dpu_get_w4_conv_wt_phys(uint32_t n_waves, uint32_t *phys_out)
{
	if (!phys_out || n_waves == 0U || n_waves > DPU_W4_MAX_WAVES) {
		return -EINVAL;
	}

	uint32_t phys;

	if (!dpu_range_to_phys32(g_w4_conv_wt, sizeof(g_w4_conv_wt), &phys)) {
		return -EFAULT;
	}

	k_mutex_lock(&g_dpu_lut_lock, K_FOREVER);
	if (g_w4_conv_wt_waves < n_waves) {
		memset(g_w4_conv_wt, 0, (size_t)n_waves * 512U);
		for (uint32_t w = 0U; w < n_waves; ++w) {
			for (uint32_t ch = 0U; ch < 8U; ++ch) {
				g_w4_conv_wt[((w * 2U) * 8U + ch) * 16U + ch] = 16;
				g_w4_conv_wt[((w * 2U + 1U) * 8U + ch) * 16U + ch] = 1;
			}
		}
		int err = rknpu_cache_clean(phys, ROUND_UP((size_t)n_waves * 512U, DPU_CACHE_LINE));

		if (err != 0) {
			k_mutex_unlock(&g_dpu_lut_lock);
			return err;
		}
		g_w4_conv_wt_waves = n_waves;
	}
	k_mutex_unlock(&g_dpu_lut_lock);

	*phys_out = phys;
	return 0;
}

int rknpu_dpu_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff = dpu_effective_core_mask(core_mask, avail, RKNPU_MAX_CORES);

	if (eff == 0U) {
		return -ENODEV;
	}

	/* 1. Verify chained INT8->FP32 GEMM + smart 2^s DPU_RDMA dequant on tiny scales. */
	const uint32_t K = 128U, N = 128U;
	uint32_t st = 0x13572468U;
	float w_scales[128];

	for (uint32_t i = 0U; i < K; ++i) {
		st = st * 1664525U + 1013904223U;
		g_dpu_st_feat[i] = (int8_t)((int)((st >> 24) & 0x7fU) - 64);
	}
	for (uint32_t i = 0U; i < K * N; ++i) {
		st = st * 1664525U + 1013904223U;
		g_dpu_st_wt[i] = (int8_t)((int)((st >> 24) & 0x3fU) - 32);
	}
	for (uint32_t j = 0U; j < N; ++j) {
		w_scales[j] = 1.5e-4f + 2.5e-5f * (float)(j % 16U);
	}

	uint32_t feat_p, wt_p, scr_p, out_p, coeff_p, nrdma_p, cmd_p;

	if (!dpu_range_to_phys32(g_dpu_st_feat, sizeof(g_dpu_st_feat), &feat_p) ||
	    !dpu_range_to_phys32(g_dpu_st_wt, sizeof(g_dpu_st_wt), &wt_p) ||
	    !dpu_range_to_phys32(g_dpu_st_scr, sizeof(g_dpu_st_scr), &scr_p) ||
	    !dpu_range_to_phys32(g_dpu_st_out, sizeof(g_dpu_st_out), &out_p) ||
	    !dpu_range_to_phys32(g_dpu_st_coeff, sizeof(g_dpu_st_coeff), &coeff_p) ||
	    !dpu_range_to_phys32(g_dpu_st_nrdma, sizeof(g_dpu_st_nrdma), &nrdma_p) ||
	    !dpu_range_to_phys32(g_dpu_st_cmd, sizeof(g_dpu_st_cmd), &cmd_p)) {
		return -EFAULT;
	}

	err = rknpu_cache_clean(feat_p, sizeof(g_dpu_st_feat));
	if (err == 0) {
		err = rknpu_cache_clean(wt_p, sizeof(g_dpu_st_wt));
	}
	if (err != 0) {
		return err;
	}

	int32_t w_sh = rknpu_dpu_compute_w_shift(w_scales, N);

	err = rknpu_dpu_pack_w_scales_erdma(w_scales, N, N, w_sh, g_dpu_st_coeff);
	if (err != 0) {
		return err;
	}

	float a_scale = 2.0e-4f;
	uint16_t bs16 = 0U, bn16 = 0U;

	rknpu_dpu_split_a_scale(a_scale, w_sh, &bs16, &bn16);

	uint64_t *s0 = g_dpu_st_cmd;
	uint64_t *s1 = g_dpu_st_cmd + RKNPU_DPU_GEMM_SLOT_QWORDS;
	uint32_t s1_p = cmd_p + RKNPU_DPU_GEMM_SLOT_QWORDS * (uint32_t)sizeof(uint64_t);
	uint32_t qw1 = rknpu_dpu_emit_dequant_task(s1, 1U, N, scr_p, coeff_p, out_p,
						   bs16, bn16, 0U, 0U, NULL, NULL, NULL);
	uint32_t qw0 = rknpu_dpu_emit_w8a8_gemm_dcomp(s0, 1U, K, N, feat_p, wt_p, scr_p,
						      NULL, true, s1_p, qw1);

	err = rknpu_cache_clean(cmd_p, 2U * RKNPU_DPU_GEMM_SLOT_QWORDS * sizeof(uint64_t));
	if (err == 0) {
		err = rknpu_cache_clean(scr_p, sizeof(g_dpu_st_scr));
	}
	if (err == 0) {
		err = rknpu_cache_invalidate(scr_p, sizeof(g_dpu_st_scr));
	}
	if (err == 0) {
		err = rknpu_cache_clean(out_p, sizeof(g_dpu_st_out));
	}
	if (err == 0) {
		err = rknpu_cache_invalidate(out_p, sizeof(g_dpu_st_out));
	}
	if (err != 0) {
		return err;
	}

	struct rknpu_core_chain chains[RKNPU_MAX_CORES];

	memset(chains, 0, sizeof(chains));
	chains[0].first_addr = cmd_p;
	chains[0].first_qwords = qw0;
	chains[0].task_count = 2U;
	chains[0].done_mask = RKNPU_INT_DPU_DONE;

	err = rknpu_submit_chain(RKNPU_CORE_MASK_0, chains,
				 submit_flags | RKNPU_SUBMIT_NO_CLEAN,
				 RKNPU_SUBMIT_TIMEOUT_US, NULL);
	if (err != 0) {
		return err;
	}
	err = rknpu_cache_invalidate(out_p, sizeof(g_dpu_st_out));
	if (err != 0) {
		return err;
	}

	double dot = 0.0, nr = 0.0, ng = 0.0;

	for (uint32_t nb = 0U; nb < N / 32U; ++nb) {
		for (uint32_t nl = 0U; nl < 32U; ++nl) {
			uint32_t col = nb * 32U + nl;
			int32_t acc = 0;

			for (uint32_t kb = 0U; kb < K / 32U; ++kb) {
				const int8_t *wp = g_dpu_st_wt +
					(((size_t)nb * (K / 32U) + kb) * 32U + nl) * 32U;

				for (uint32_t j = 0U; j < 32U; ++j) {
					acc += (int32_t)g_dpu_st_feat[kb * 32U + j] *
					       (int32_t)wp[j];
				}
			}
			double ref = ((double)acc * (double)a_scale) * (double)w_scales[col];
			double got = (double)g_dpu_st_out[col];

			dot += ref * got;
			nr += ref * ref;
			ng += got * got;
		}
	}
	double cos_dq = (nr > 0.0 && ng > 0.0) ? (dot / (sqrt(nr) * sqrt(ng))) : 1.0;

	if (cos_dq < 0.9999) {
		printk("[rknpu_dpu] dequant selftest failed: cos=%.6f\n", cos_dq);
		return -EIO;
	}

	/* 2. Verify SiLU LUT load across active cores + 512ch hardware SiLU accuracy. */
	rknpu_dpu_invalidate_silu_lut();
	err = rknpu_dpu_ensure_silu_lut(eff, submit_flags);
	if (err != 0) {
		return err;
	}

	float unit_scales[512];

	for (uint32_t j = 0U; j < 512U; ++j) {
		g_dpu_st_scr[j] = -10.0f + 20.0f * ((float)j / 511.0f);
		unit_scales[j] = 1.0f;
	}
	err = rknpu_cache_clean(scr_p, 512U * sizeof(float));
	if (err == 0) {
		err = rknpu_dpu_pack_w_scales_nrdma(unit_scales, 512U, 512U,
						    RKNPU_DPU_SILU_LUT_SCALE, g_dpu_st_nrdma);
	}
	if (err != 0) {
		return err;
	}

	uint32_t qw_s = rknpu_dpu_emit_silu_task(s0, 1U, 512U, scr_p, nrdma_p, out_p,
						 rknpu_dpu_f32_to_f16_bits(1.0f),
						 0U, 0U, NULL);

	err = rknpu_cache_clean(cmd_p, RKNPU_DPU_RDMA_SLOT_QWORDS * sizeof(uint64_t));
	if (err == 0) {
		err = rknpu_cache_clean(out_p, 512U * sizeof(float));
	}
	if (err == 0) {
		err = rknpu_cache_invalidate(out_p, 512U * sizeof(float));
	}
	if (err != 0) {
		return err;
	}

	memset(chains, 0, sizeof(chains));
	chains[0].first_addr = cmd_p;
	chains[0].first_qwords = qw_s;
	chains[0].task_count = 1U;
	chains[0].done_mask = RKNPU_INT_DPU_DONE;

	err = rknpu_submit_chain(RKNPU_CORE_MASK_0, chains,
				 submit_flags | RKNPU_SUBMIT_NO_CLEAN,
				 RKNPU_SUBMIT_TIMEOUT_US, NULL);
	if (err != 0) {
		return err;
	}
	err = rknpu_cache_invalidate(out_p, 512U * sizeof(float));
	if (err != 0) {
		return err;
	}

	double s_dot = 0.0, s_nr = 0.0, s_ng = 0.0;

	for (uint32_t j = 0U; j < 512U; ++j) {
		double x = (double)g_dpu_st_scr[j];
		double ref = x / (1.0 + exp(-x));
		double got = (double)g_dpu_st_out[j] / (double)RKNPU_DPU_SILU_LUT_SCALE;

		s_dot += ref * got;
		s_nr += ref * ref;
		s_ng += got * got;
	}
	double cos_silu = (s_nr > 0.0 && s_ng > 0.0) ? (s_dot / (sqrt(s_nr) * sqrt(s_ng))) : 1.0;

	if (cos_silu < 0.9999) {
		printk("[rknpu_dpu] SiLU LUT selftest failed: cos=%.6f\n", cos_silu);
		return -EIO;
	}

	printk("[rknpu_dpu] selftest ok (core_mask=0x%x deq_cos=%.6f silu_cos=%.6f)\n",
	       eff, cos_dq, cos_silu);
	return 0;
}
