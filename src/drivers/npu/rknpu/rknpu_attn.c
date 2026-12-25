/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_attn.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "rknpu_device.h"
#include "rknpu_regs.h"

extern void llm_parallel_for(uint32_t count, uint32_t max_threads,
			     void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
	__attribute__((weak));

/* RK3588 NPU FP16 native K8_M8 / N8_M8 hardware constants. */
#define ATTN_PREC_FP16           2U
#define ATTN_CBUF_TOTAL_BANKS    12U
#define ATTN_CBUF_BANK_BYTES     32768U
#define ATTN_NATIVE_A_MAX_BANKS  4U
#define ATTN_FP16_K_ATOM         32U
#define ATTN_FP16_N_ATOM         32U
#define ATTN_WEIGHT_N_GROUP      16U
#define ATTN_WEIGHT_K_GROUP      32U
#define ATTN_NATIVE_ROW_BYTES    16U
#define ATTN_DPU_MIN_OUT_SYNC    256U

/* Register stream size: 108 body writes + 4 PC tail writes = 112 qwords (896 B = 14 * 64 B). */
#define ATTN_REGCMD_BODY_QWORDS  108U
#define ATTN_REGCMD_QWORDS       (ATTN_REGCMD_BODY_QWORDS + RKNPU_PC_TAIL_COUNT)
#define ATTN_REGCMD_SLOT_BYTES   (ATTN_REGCMD_QWORDS * sizeof(uint64_t))

/* Selftest geometry: Qwen3-0.6B attention shape (n_heads=16, n_kv=8, hd=128, max_seq=320). */
#define ATTN_ST_N_HEADS          16U
#define ATTN_ST_N_KV_HEADS       8U
#define ATTN_ST_HEAD_DIM         128U
#define ATTN_ST_MAX_SEQ          320U
#define ATTN_ST_MAX_M            64U
#define ATTN_ST_POOL_BYTES       (8U * 1024U * 1024U)

BUILD_ASSERT(sizeof(__fp16) == sizeof(uint16_t), "__fp16 must be IEEE-754 binary16");
BUILD_ASSERT((ATTN_REGCMD_SLOT_BYTES % RKNPU_ATTN_CACHE_LINE) == 0U,
	     "Regcmd slot must be a multiple of the 64-byte cache line");
BUILD_ASSERT((RKNPU_ATTN_KV_TILE % ATTN_WEIGHT_K_GROUP) == 0U &&
	     RKNPU_ATTN_KV_TILE >= ATTN_WEIGHT_K_GROUP,
	     "KV tile must be a positive multiple of 32");
BUILD_ASSERT((RKNPU_ATTN_QK_N_TILE % ATTN_FP16_N_ATOM) == 0U &&
	     RKNPU_ATTN_QK_N_TILE <= 4096U,
	     "QK N tile must stay within RK3588 safe DPU channel limit");

static K_MUTEX_DEFINE(attn_npu_lock);
static K_MUTEX_DEFINE(attn_selftest_lock);

static struct rknpu_attn_stats g_attn_stats;

/* Self-contained 8 MiB static DMA pool for hardware selftests (zero heap). */
static uint8_t attn_st_pool[ATTN_ST_POOL_BYTES] __aligned(RKNPU_ATTN_CACHE_LINE);

static inline void attn_par_for(uint32_t count, uint32_t max_threads,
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

static inline bool attn_range_to_phys32(const void *ptr, uint64_t bytes, uint32_t *phys_out)
{
	uintptr_t addr = (uintptr_t)ptr;

	if (addr == 0U || bytes == 0U || addr > (uintptr_t)UINT32_MAX) {
		return false;
	}
	if ((addr % RKNPU_ATTN_CACHE_LINE) != 0U) {
		return false;
	}
	if ((uint64_t)addr + bytes > ((uint64_t)UINT32_MAX + 1ULL)) {
		return false;
	}
	*phys_out = (uint32_t)addr;
	return true;
}

static inline uint32_t attn_popcount3(uint32_t mask)
{
	return ((mask & 1U) ? 1U : 0U) + ((mask & 2U) ? 1U : 0U) + ((mask & 4U) ? 1U : 0U);
}

static uint32_t attn_effective_core_mask(uint32_t requested, uint32_t avail, uint32_t tasks)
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

	if (mask == RKNPU_CORE_MASK_ALL && tasks < 3U) {
		mask = (tasks >= 2U) ? RKNPU_CORE_MASK_01 : RKNPU_CORE_MASK_0;
	} else if (mask == RKNPU_CORE_MASK_01 && tasks < 2U) {
		mask = RKNPU_CORE_MASK_0;
	}
	return mask;
}

static inline uint16_t fp32_to_fp16_bits(float f)
{
	__fp16 h = (__fp16)f;
	uint16_t bits;

	memcpy(&bits, &h, sizeof(bits));
	return bits;
}

static inline float fp16_bits_to_fp32(uint16_t bits)
{
	__fp16 h;

	memcpy(&h, &bits, sizeof(h));
	return (float)h;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
/* Fast 4-wide NEON expf(x) accurate to < 2e-7 relative error. */
static inline float32x4_t attn_fast_expf_neon(float32x4_t x)
{
	const float32x4_t v_min = vdupq_n_f32(-87.0f);
	const float32x4_t v_max = vdupq_n_f32(87.0f);
	const float32x4_t v_inv_ln2 = vdupq_n_f32(1.4426950408889634f);
	const float32x4_t v_ln2_hi = vdupq_n_f32(0.693359375f);
	const float32x4_t v_ln2_lo = vdupq_n_f32(-2.12194440e-4f);
	const float32x4_t c1 = vdupq_n_f32(1.0f);
	const float32x4_t c2 = vdupq_n_f32(0.5f);
	const float32x4_t c3 = vdupq_n_f32(0.1666666716f);
	const float32x4_t c4 = vdupq_n_f32(0.0416666679f);
	const float32x4_t c5 = vdupq_n_f32(0.00833333377f);
	const float32x4_t c6 = vdupq_n_f32(0.00138888892f);

	x = vminq_f32(vmaxq_f32(x, v_min), v_max);
	float32x4_t z = vrndnq_f32(vmulq_f32(x, v_inv_ln2));
	float32x4_t r = vfmsq_f32(vfmsq_f32(x, z, v_ln2_hi), z, v_ln2_lo);

	float32x4_t p = vfmaq_f32(c5, r, c6);
	p = vfmaq_f32(c4, r, p);
	p = vfmaq_f32(c3, r, p);
	p = vfmaq_f32(c2, r, p);
	p = vfmaq_f32(c1, r, p);
	p = vfmaq_f32(c1, r, p);

	int32x4_t ki = vaddq_s32(vcvtq_s32_f32(z), vdupq_n_s32(127));
	float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
	return vmulq_f32(p, scale);
}

static inline uint16x8_t cvt_f32x8_to_u16x8(const float *src)
{
	float16x4_t lo = vcvt_f16_f32(vld1q_f32(src));
	float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + 4U));

	return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}

/*
 * Convert an 8-row x 8-column FP32 tile (row stride src_stride floats) to FP16
 * and transpose it in-register into an 8-row x 8-column uint16_t tile
 * (row stride dst_stride uint16_t).
 */
static inline void cvt_transpose8x8_f32_to_f16(uint16_t *dst, const float *src,
					       uint32_t src_stride, uint32_t dst_stride)
{
	uint16x8_t s0 = cvt_f32x8_to_u16x8(src + (size_t)0U * src_stride);
	uint16x8_t s1 = cvt_f32x8_to_u16x8(src + (size_t)1U * src_stride);
	uint16x8_t s2 = cvt_f32x8_to_u16x8(src + (size_t)2U * src_stride);
	uint16x8_t s3 = cvt_f32x8_to_u16x8(src + (size_t)3U * src_stride);
	uint16x8_t s4 = cvt_f32x8_to_u16x8(src + (size_t)4U * src_stride);
	uint16x8_t s5 = cvt_f32x8_to_u16x8(src + (size_t)5U * src_stride);
	uint16x8_t s6 = cvt_f32x8_to_u16x8(src + (size_t)6U * src_stride);
	uint16x8_t s7 = cvt_f32x8_to_u16x8(src + (size_t)7U * src_stride);

	uint16x8x2_t t01 = vzipq_u16(s0, s1);
	uint16x8x2_t t23 = vzipq_u16(s2, s3);
	uint16x8x2_t t45 = vzipq_u16(s4, s5);
	uint16x8x2_t t67 = vzipq_u16(s6, s7);

	uint32x4x2_t u0 = vzipq_u32(vreinterpretq_u32_u16(t01.val[0]),
				    vreinterpretq_u32_u16(t23.val[0]));
	uint32x4x2_t u1 = vzipq_u32(vreinterpretq_u32_u16(t01.val[1]),
				    vreinterpretq_u32_u16(t23.val[1]));
	uint32x4x2_t u2 = vzipq_u32(vreinterpretq_u32_u16(t45.val[0]),
				    vreinterpretq_u32_u16(t67.val[0]));
	uint32x4x2_t u3 = vzipq_u32(vreinterpretq_u32_u16(t45.val[1]),
				    vreinterpretq_u32_u16(t67.val[1]));

	uint64x2_t u00 = vreinterpretq_u64_u32(u0.val[0]);
	uint64x2_t u01 = vreinterpretq_u64_u32(u0.val[1]);
	uint64x2_t u10 = vreinterpretq_u64_u32(u1.val[0]);
	uint64x2_t u11 = vreinterpretq_u64_u32(u1.val[1]);
	uint64x2_t u20 = vreinterpretq_u64_u32(u2.val[0]);
	uint64x2_t u21 = vreinterpretq_u64_u32(u2.val[1]);
	uint64x2_t u30 = vreinterpretq_u64_u32(u3.val[0]);
	uint64x2_t u31 = vreinterpretq_u64_u32(u3.val[1]);

	vst1q_u16(dst + (size_t)0U * dst_stride, vreinterpretq_u16_u64(vzip1q_u64(u00, u20)));
	vst1q_u16(dst + (size_t)1U * dst_stride, vreinterpretq_u16_u64(vzip2q_u64(u00, u20)));
	vst1q_u16(dst + (size_t)2U * dst_stride, vreinterpretq_u16_u64(vzip1q_u64(u01, u21)));
	vst1q_u16(dst + (size_t)3U * dst_stride, vreinterpretq_u16_u64(vzip2q_u64(u01, u21)));
	vst1q_u16(dst + (size_t)4U * dst_stride, vreinterpretq_u16_u64(vzip1q_u64(u10, u30)));
	vst1q_u16(dst + (size_t)5U * dst_stride, vreinterpretq_u16_u64(vzip2q_u64(u10, u30)));
	vst1q_u16(dst + (size_t)6U * dst_stride, vreinterpretq_u16_u64(vzip1q_u64(u11, u31)));
	vst1q_u16(dst + (size_t)7U * dst_stride, vreinterpretq_u16_u64(vzip2q_u64(u11, u31)));
}
#endif

static inline void cvt_f32_to_f16_32(const float *src, uint16_t *dst)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
	vst1q_u16(dst + 0U, cvt_f32x8_to_u16x8(src + 0U));
	vst1q_u16(dst + 8U, cvt_f32x8_to_u16x8(src + 8U));
	vst1q_u16(dst + 16U, cvt_f32x8_to_u16x8(src + 16U));
	vst1q_u16(dst + 24U, cvt_f32x8_to_u16x8(src + 24U));
#else
	for (uint32_t i = 0U; i < 32U; ++i) {
		dst[i] = fp32_to_fp16_bits(src[i]);
	}
#endif
}

/*
 * Emit a 112-qword (108 body + 4 PC tail) RK3588 native FP16 GEMM register list:
 *   A layout: NATIVE_K8_M8 ([K/8, m_phys, 8], FP16)
 *   B layout: CNA native   ([N/16, K/32, 16, 32], FP16)
 *   D layout: NATIVE_N8_M8 ([N/8, m_phys, 8], FP16)
 * Requires: m_phys >= 4 (multiple of 4), k_aligned % 32 == 0, n_aligned % 32 == 0,
 *           m_phys * k_aligned * 2 <= ATTN_NATIVE_A_MAX_BANKS * ATTN_CBUF_BANK_BYTES.
 */
static uint32_t build_native_f16_gemm_regcmd(uint64_t *dst, uint32_t m_phys,
					     uint32_t k_aligned, uint32_t n_aligned,
					     uint32_t feat_phys, uint32_t weight_phys,
					     uint32_t out_phys, uint32_t next_addr,
					     uint32_t next_qwords)
{
	uint32_t input_row_bytes = k_aligned * (uint32_t)sizeof(uint16_t);
	uint32_t feat_total_bytes = m_phys * input_row_bytes;
	uint32_t data_banks = DIV_ROUND_UP(feat_total_bytes, ATTN_CBUF_BANK_BYTES);

	data_banks = CLAMP(data_banks, 1U, ATTN_CBUF_TOTAL_BANKS - 1U);
	uint32_t weight_banks = ATTN_CBUF_TOTAL_BANKS - data_banks;
	uint32_t cbuf_con0 = (weight_banks << 4) | data_banks;
	uint32_t cbuf_con1 = (m_phys * k_aligned) / ATTN_FP16_K_ATOM;
	uint32_t conv_con1 = (ATTN_PREC_FP16 << 7) | (ATTN_PREC_FP16 << 4);
	uint32_t data_size0 = (m_phys << 16) | 1U;
	uint32_t data_size1 = ((k_aligned - 1U) << 16) | k_aligned;
	uint32_t dma_con2 = 0x10000000U - m_phys * 3U;
	uint32_t dpu_format = (ATTN_PREC_FP16 << 29) | (ATTN_PREC_FP16 << 26) | ATTN_PREC_FP16;
	uint32_t idx = 0U;

	/* CNA preamble and full bank initialization. */
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, BIT(3) | BIT(2) | BIT(1));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, 2U << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, BIT(3) | BIT(0));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, data_size0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, data_size1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, m_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, input_row_bytes * n_aligned);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, input_row_bytes);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2,
			       (1U << 24) | (1U << 16) | n_aligned);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, cbuf_con1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, BIT(3) | BIT(1) | BIT(0));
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
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k_aligned);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, weight_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	/* CORE MAC array configuration (W = m_phys, H = 1). */
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, ATTN_PREC_FP16 << 8);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, m_phys - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, n_aligned - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	/* DPU native N8_M8 FP16 output writer (BS/BN/EW/LUT bypassed). */
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, (15U << 5) | (2U << 1));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, dpu_format);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, m_phys * ATTN_NATIVE_ROW_BYTES);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, m_phys - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH,
			       ((n_aligned - 1U) << 16) | (n_aligned - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG,
			       (1U << 8) | (1U << 5) | (1U << 2) | BIT(1));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, n_aligned - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, m_phys - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x53U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x0383U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, (1U << 16) | 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, m_phys * 32U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

/* ============================================================================
 * Compact Native FP16 KV Cache
 * ============================================================================ */

static bool kv_shape_valid(uint32_t n_layers, uint32_t n_kv_heads,
			   uint32_t head_dim, uint32_t max_seq)
{
	return n_layers >= 1U && n_layers <= RKNPU_ATTN_MAX_LAYERS &&
	       n_kv_heads >= 1U && n_kv_heads <= 64U &&
	       head_dim >= ATTN_FP16_K_ATOM && (head_dim % ATTN_FP16_K_ATOM) == 0U &&
	       max_seq >= 1U && max_seq <= 32768U;
}

size_t rknpu_attn_kv_bytes(uint32_t n_layers, uint32_t n_kv_heads,
			   uint32_t head_dim, uint32_t max_seq)
{
	if (!kv_shape_valid(n_layers, n_kv_heads, head_dim, max_seq)) {
		return 0U;
	}

	uint64_t cap_seq = ROUND_UP((uint64_t)max_seq, (uint64_t)RKNPU_ATTN_KV_TILE);
	uint64_t half_bytes = ROUND_UP((uint64_t)n_layers * n_kv_heads * cap_seq *
				       head_dim * sizeof(uint16_t),
				       (uint64_t)RKNPU_ATTN_CACHE_LINE);
	uint64_t total = half_bytes * 2ULL;

	if (total > (uint64_t)SIZE_MAX || total > ((uint64_t)UINT32_MAX + 1ULL)) {
		return 0U;
	}
	return (size_t)total;
}

int rknpu_attn_kv_init(struct rknpu_attn_kv *kv, void *buf, size_t buf_bytes,
		       uint32_t n_layers, uint32_t n_kv_heads,
		       uint32_t head_dim, uint32_t max_seq)
{
	if (!kv || !buf) {
		return -EINVAL;
	}

	size_t needed = rknpu_attn_kv_bytes(n_layers, n_kv_heads, head_dim, max_seq);

	if (needed == 0U || buf_bytes < needed) {
		return -EINVAL;
	}

	uint32_t base_phys = 0U;

	if (!attn_range_to_phys32(buf, (uint64_t)needed, &base_phys)) {
		return -EFAULT;
	}

	uint32_t cap_seq = ROUND_UP(max_seq, RKNPU_ATTN_KV_TILE);
	size_t half_bytes = needed / 2U;

	memset(kv, 0, sizeof(*kv));
	kv->k_data = (uint16_t *)buf;
	kv->v_data = (uint16_t *)((uint8_t *)buf + half_bytes);
	kv->k_phys = base_phys;
	kv->v_phys = base_phys + (uint32_t)half_bytes;
	kv->n_layers = n_layers;
	kv->n_kv_heads = n_kv_heads;
	kv->head_dim = head_dim;
	kv->max_seq = max_seq;
	kv->cap_seq = cap_seq;
	kv->k_head_elems = (size_t)cap_seq * head_dim;
	kv->v_head_elems = (size_t)cap_seq * head_dim;
	kv->total_bytes = needed;
	kv->len = 0U;
	kv->ready = true;
	return 0;
}

void rknpu_attn_kv_reset(struct rknpu_attn_kv *kv)
{
	if (!kv || !kv->ready) {
		return;
	}
	kv->len = 0U;
	memset(kv->layer_len, 0, kv->n_layers * sizeof(kv->layer_len[0]));
	memset(kv->layer_clean_len, 0, kv->n_layers * sizeof(kv->layer_clean_len[0]));
}

/* Zero trailing V/K padding lanes in RAM after rollback; DMA clean is deferred to NPU prefill. */
static void kv_zero_tail_ram(struct rknpu_attn_kv *kv, uint32_t layer, uint32_t new_len)
{
	uint32_t hd = kv->head_dim;
	uint32_t n_kv = kv->n_kv_heads;
	uint32_t lane = new_len % ATTN_WEIGHT_K_GROUP;
	uint32_t v_kb_per_tile = RKNPU_ATTN_KV_TILE / ATTN_WEIGHT_K_GROUP;
	uint32_t nb_count = hd / ATTN_WEIGHT_N_GROUP;
	size_t layer_elems = (size_t)n_kv * kv->v_head_elems;

	if (lane != 0U) {
		uint32_t blk = new_len / RKNPU_ATTN_KV_TILE;
		uint32_t kb = (new_len % RKNPU_ATTN_KV_TILE) / ATTN_WEIGHT_K_GROUP;
		uint32_t zero_lanes = ATTN_WEIGHT_K_GROUP - lane;

		for (uint32_t hi = 0U; hi < n_kv; ++hi) {
			size_t blk_off = layer * layer_elems + (size_t)hi * kv->v_head_elems +
					 (size_t)blk * hd * RKNPU_ATTN_KV_TILE;
			uint16_t *v_blk = kv->v_data + blk_off;

			for (uint32_t nb = 0U; nb < nb_count; ++nb) {
				size_t stripe_off = ((size_t)nb * v_kb_per_tile + kb) * 512U;
				uint16_t *dst = v_blk + stripe_off;

				for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP; ++nl) {
					memset(dst + (size_t)nl * ATTN_WEIGHT_K_GROUP + lane, 0,
					       (size_t)zero_lanes * sizeof(uint16_t));
				}
			}
		}
	}

	uint32_t k_pad_end = ROUND_UP(new_len, ATTN_FP16_N_ATOM);
	if (k_pad_end > new_len) {
		uint32_t k_kb_count = hd / ATTN_WEIGHT_K_GROUP;
		size_t k_layer_elems = (size_t)n_kv * kv->k_head_elems;

		for (uint32_t hi = 0U; hi < n_kv; ++hi) {
			size_t h_off = layer * k_layer_elems + (size_t)hi * kv->k_head_elems;
			uint16_t *k_head = kv->k_data + h_off;

			for (uint32_t p = new_len; p < k_pad_end; ++p) {
				uint32_t nb = p / ATTN_WEIGHT_N_GROUP;
				uint32_t nl = p % ATTN_WEIGHT_N_GROUP;

				for (uint32_t kb = 0U; kb < k_kb_count; ++kb) {
					memset(k_head + ((size_t)nb * k_kb_count + kb) * 512U +
						       (size_t)nl * ATTN_WEIGHT_K_GROUP,
					       0, ATTN_WEIGHT_K_GROUP * sizeof(uint16_t));
				}
			}
		}
	}
}

/* Lazily zero tail padding and clean dirty [start_pos .. need_end) lines for NPU DMA. */
static int kv_sync_layer_range_for_npu(struct rknpu_attn_kv *kv, uint32_t layer,
				       uint32_t kv_base, uint32_t need_end)
{
	uint32_t dirty_pos = (kv_base == 0U) ? kv->layer_clean_len[layer] : kv_base;

	if (dirty_pos >= need_end) {
		return 0;
	}

	kv_zero_tail_ram(kv, layer, need_end);

	uint32_t hd = kv->head_dim;
	uint32_t n_kv = kv->n_kv_heads;
	size_t k_layer_off = (size_t)layer * n_kv * kv->k_head_elems;
	size_t v_layer_off = (size_t)layer * n_kv * kv->v_head_elems;
	uint32_t k_first = (dirty_pos / ATTN_WEIGHT_N_GROUP) * ATTN_WEIGHT_N_GROUP;
	uint32_t k_last = ROUND_UP(need_end, ATTN_FP16_N_ATOM);
	size_t k_clean_bytes = (size_t)(k_last - k_first) * hd * sizeof(uint16_t);

	uint32_t blk_first = dirty_pos / RKNPU_ATTN_KV_TILE;
	uint32_t blk_last = DIV_ROUND_UP(need_end, RKNPU_ATTN_KV_TILE);
	uint32_t v_nb_count = hd / ATTN_WEIGHT_N_GROUP;
	uint32_t v_kb_per_tile = RKNPU_ATTN_KV_TILE / ATTN_WEIGHT_K_GROUP;

	for (uint32_t hi = 0U; hi < n_kv; ++hi) {
		size_t k_off_elems = k_layer_off + (size_t)hi * kv->k_head_elems +
				     (size_t)k_first * hd;
		int err = rknpu_cache_clean(kv->k_phys + (uint32_t)(k_off_elems * 2U),
					    k_clean_bytes);
		if (err != 0) {
			return err;
		}

		for (uint32_t blk = blk_first; blk < blk_last; ++blk) {
			uint32_t lo = (dirty_pos > blk * RKNPU_ATTN_KV_TILE)
					      ? (dirty_pos - blk * RKNPU_ATTN_KV_TILE)
					      : 0U;
			uint32_t hi_pos = MIN(need_end, (blk + 1U) * RKNPU_ATTN_KV_TILE) -
					  blk * RKNPU_ATTN_KV_TILE;
			uint32_t kb0 = lo / ATTN_WEIGHT_K_GROUP;
			uint32_t kb1 = DIV_ROUND_UP(hi_pos, ATTN_WEIGHT_K_GROUP);
			size_t blk_off = v_layer_off + (size_t)hi * kv->v_head_elems +
					 (size_t)blk * hd * RKNPU_ATTN_KV_TILE;

			if ((kb1 - kb0) * 2U >= v_kb_per_tile) {
				err = rknpu_cache_clean(kv->v_phys + (uint32_t)(blk_off * 2U),
							(size_t)hd * RKNPU_ATTN_KV_TILE * 2U);
				if (err != 0) {
					return err;
				}
			} else {
				size_t stripe_bytes = (size_t)(kb1 - kb0) * 512U * 2U;

				for (uint32_t nb = 0U; nb < v_nb_count; ++nb) {
					size_t s_off = blk_off +
						       ((size_t)nb * v_kb_per_tile + kb0) * 512U;
					err = rknpu_cache_clean(kv->v_phys + (uint32_t)(s_off * 2U),
								stripe_bytes);
					if (err != 0) {
						return err;
					}
				}
			}
		}
	}

	if (kv_base == 0U) {
		kv->layer_clean_len[layer] = need_end;
	}
	return 0;
}

int rknpu_attn_kv_truncate(struct rknpu_attn_kv *kv, uint32_t new_len)
{
	if (!kv || !kv->ready || new_len > kv->max_seq || new_len > kv->len) {
		return -EINVAL;
	}
	if (new_len == kv->len) {
		return 0;
	}

	for (uint32_t l = 0U; l < kv->n_layers; ++l) {
		if (kv->layer_len[l] > new_len) {
			kv_zero_tail_ram(kv, l, new_len);
			kv->layer_len[l] = new_len;
			if (kv->layer_clean_len[l] > new_len) {
				kv->layer_clean_len[l] = new_len;
			}
		}
	}
	kv->len = new_len;
	return 0;
}

struct kv_append_job {
	struct rknpu_attn_kv *kv;
	uint32_t layer;
	uint32_t pos;
	uint32_t m;
	const float *k_f32;
	uint32_t ldk;
	const float *v_f32;
	uint32_t ldv;
	bool zero_tail_pad;
};

static void kv_append_head_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct kv_append_job *j = (const struct kv_append_job *)arg;
	struct rknpu_attn_kv *kv = j->kv;
	const uint32_t hd = kv->head_dim;
	const uint32_t n_kv = kv->n_kv_heads;
	const uint32_t pos = j->pos;
	const uint32_t m = j->m;
	const uint32_t end_pos = pos + m;
	const uint32_t k_kb_count = hd / ATTN_WEIGHT_K_GROUP;
	const uint32_t v_nb_count = hd / ATTN_WEIGHT_N_GROUP;
	const uint32_t v_kb_per_tile = RKNPU_ATTN_KV_TILE / ATTN_WEIGHT_K_GROUP;
	const size_t k_layer_off = (size_t)j->layer * n_kv * kv->k_head_elems;
	const size_t v_layer_off = (size_t)j->layer * n_kv * kv->v_head_elems;

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		/* 1. Pack K: [cap_seq / 16, head_dim / 32, 16, 32] FP16. */
		uint16_t *k_head = kv->k_data + k_layer_off + (size_t)hi * kv->k_head_elems;

		for (uint32_t t = 0U; t < m; ++t) {
			uint32_t p = pos + t;
			uint32_t nb = p / ATTN_WEIGHT_N_GROUP;
			uint32_t nl = p % ATTN_WEIGHT_N_GROUP;
			const float *k_src = j->k_f32 + (size_t)t * j->ldk + (size_t)hi * hd;

			for (uint32_t kb = 0U; kb < k_kb_count; ++kb) {
				uint16_t *k_dst = k_head +
						  ((size_t)nb * k_kb_count + kb) * 512U +
						  (size_t)nl * ATTN_WEIGHT_K_GROUP;
				cvt_f32_to_f16_32(k_src + (size_t)kb * ATTN_WEIGHT_K_GROUP, k_dst);
			}
		}

		/* Zero remaining K padding up to 32-token boundary on multi-token append or fresh stripe. */
		if (j->zero_tail_pad) {
			uint32_t k_pad_end = ROUND_UP(end_pos, ATTN_FP16_N_ATOM);

			for (uint32_t p = end_pos; p < k_pad_end; ++p) {
				uint32_t nb = p / ATTN_WEIGHT_N_GROUP;
				uint32_t nl = p % ATTN_WEIGHT_N_GROUP;

				for (uint32_t kb = 0U; kb < k_kb_count; ++kb) {
					memset(k_head + ((size_t)nb * k_kb_count + kb) * 512U +
						       (size_t)nl * ATTN_WEIGHT_K_GROUP,
					       0, ATTN_WEIGHT_K_GROUP * sizeof(uint16_t));
				}
			}
		}

		/* 2. Pack V: [n_blocks, head_dim / 16, KV_TILE / 32, 16, 32] FP16. */
		uint16_t *v_head = kv->v_data + v_layer_off + (size_t)hi * kv->v_head_elems;
		uint32_t t = 0U;

		while (t < m) {
			uint32_t p = pos + t;
			uint32_t blk = p / RKNPU_ATTN_KV_TILE;
			uint32_t inner = p % RKNPU_ATTN_KV_TILE;
			uint32_t kb = inner / ATTN_WEIGHT_K_GROUP;
			uint32_t lane_lo = inner % ATTN_WEIGHT_K_GROUP;
			uint32_t count = MIN(m - t, ATTN_WEIGHT_K_GROUP - lane_lo);
			uint32_t lane_hi = lane_lo + count;
			uint16_t *v_blk = v_head + (size_t)blk * hd * RKNPU_ATTN_KV_TILE;

			for (uint32_t nb = 0U; nb < v_nb_count; ++nb) {
				uint16_t *dst = v_blk + ((size_t)nb * v_kb_per_tile + kb) * 512U;
				const float *v_base = j->v_f32 + (size_t)t * j->ldv +
						      (size_t)hi * hd +
						      (size_t)nb * ATTN_WEIGHT_N_GROUP;

				/* Zero trailing lanes in an incomplete stripe so P@V never sees stale V. */
				if (j->zero_tail_pad && lane_hi < ATTN_WEIGHT_K_GROUP) {
					uint32_t z = ATTN_WEIGHT_K_GROUP - lane_hi;

					for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP; ++nl) {
						memset(dst + (size_t)nl * ATTN_WEIGHT_K_GROUP +
							       lane_hi,
						       0, (size_t)z * sizeof(uint16_t));
					}
				}

				uint32_t r = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
				for (; r + 8U <= count; r += 8U) {
					const float *s = v_base + (size_t)r * j->ldv;
					uint16_t *d = dst + (lane_lo + r);

					cvt_transpose8x8_f32_to_f16(d, s, j->ldv,
								    ATTN_WEIGHT_K_GROUP);
					cvt_transpose8x8_f32_to_f16(
						d + 8U * ATTN_WEIGHT_K_GROUP, s + 8U, j->ldv,
						ATTN_WEIGHT_K_GROUP);
				}
#endif
				for (; r < count; ++r) {
					const float *s = v_base + (size_t)r * j->ldv;
					uint32_t lane = lane_lo + r;
#if defined(__aarch64__) && defined(__ARM_NEON)
					uint16_t tmp[16];

					vst1q_u16(tmp, cvt_f32x8_to_u16x8(s));
					vst1q_u16(tmp + 8U, cvt_f32x8_to_u16x8(s + 8U));
					for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP; ++nl) {
						dst[(size_t)nl * ATTN_WEIGHT_K_GROUP + lane] =
							tmp[nl];
					}
#else
					for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP; ++nl) {
						dst[(size_t)nl * ATTN_WEIGHT_K_GROUP + lane] =
							fp32_to_fp16_bits(s[nl]);
					}
#endif
				}
			}

			t += count;
		}
	}
}

int rknpu_attn_kv_append_strided_f32(struct rknpu_attn_kv *kv, uint32_t layer,
				     uint32_t pos, uint32_t m,
				     const float *k_f32, uint32_t ldk,
				     const float *v_f32, uint32_t ldv)
{
	if (!kv || !kv->ready || !k_f32 || !v_f32 || layer >= kv->n_layers ||
	    m == 0U || pos > kv->max_seq || m > kv->max_seq - pos) {
		return -EINVAL;
	}

	uint32_t kv_dim = kv->n_kv_heads * kv->head_dim;

	if (ldk == 0U) {
		ldk = kv_dim;
	}
	if (ldv == 0U) {
		ldv = kv_dim;
	}
	if (ldk < kv_dim || ldv < kv_dim) {
		return -EINVAL;
	}

	uint64_t t0 = k_cycle_get_64();
	uint32_t end_pos = pos + m;
	bool zero_tail_pad = (m > 1U) ||
			     (m == 1U && (pos % ATTN_WEIGHT_K_GROUP) == 0U);

	struct kv_append_job job = {
		.kv = kv,
		.layer = layer,
		.pos = pos,
		.m = m,
		.k_f32 = k_f32,
		.ldk = ldk,
		.v_f32 = v_f32,
		.ldv = ldv,
		.zero_tail_pad = zero_tail_pad,
	};

	attn_par_for(kv->n_kv_heads, (m >= 4U) ? 4U : 1U, kv_append_head_worker, &job);

	/* Defer DMA cache clean until NPU prefill actually reads this layer. */
	if (kv->layer_clean_len[layer] > pos) {
		kv->layer_clean_len[layer] = pos;
	}
	if (end_pos > kv->layer_len[layer]) {
		kv->layer_len[layer] = end_pos;
	}
	if (end_pos > kv->len) {
		kv->len = end_pos;
	}

	g_attn_stats.kv_append_cyc += k_cycle_get_64() - t0;
	return 0;
}

int rknpu_attn_kv_append_f32(struct rknpu_attn_kv *kv, uint32_t layer,
			     uint32_t pos, uint32_t m,
			     const float *k_f32, const float *v_f32)
{
	return rknpu_attn_kv_append_strided_f32(kv, layer, pos, m, k_f32, 0U, v_f32, 0U);
}

/* ============================================================================
 * Arena-Backed Attention Workspace
 * ============================================================================ */

struct ws_layout {
	uint32_t gqa_ratio;
	uint32_t cap_seq;
	uint32_t max_m;
	uint32_t max_m_phys;
	uint32_t max_blocks;
	uint32_t max_tasks;
	size_t   regcmd_off, regcmd_bytes;
	size_t   q_off, q_bytes;
	size_t   score_off, score_bytes;
	size_t   v_tail_off, v_tail_bytes;
	size_t   o_partial_off, o_partial_bytes;
	size_t   cpu_scratch_off, cpu_scratch_bytes;
	size_t   total_bytes;
};

static bool compute_ws_layout(uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
			      uint32_t max_seq, uint32_t max_m, struct ws_layout *l)
{
	if (n_kv_heads < 1U || n_kv_heads > 64U || n_heads < n_kv_heads ||
	    (n_heads % n_kv_heads) != 0U || head_dim < ATTN_FP16_K_ATOM ||
	    (head_dim % ATTN_FP16_K_ATOM) != 0U || max_seq < 1U || max_seq > 32768U ||
	    max_m < 1U) {
		return false;
	}

	uint32_t gqa_ratio = n_heads / n_kv_heads;
	uint32_t max_k = MAX(head_dim, RKNPU_ATTN_KV_TILE);
	uint32_t cbuf_m_limit = ((ATTN_NATIVE_A_MAX_BANKS * ATTN_CBUF_BANK_BYTES) /
				 (max_k * (uint32_t)sizeof(uint16_t))) &
				~3U;
	uint32_t phys_cap = MIN(RKNPU_ATTN_MAX_M_PHYS, cbuf_m_limit);

	if (phys_cap < 4U || gqa_ratio > phys_cap) {
		return false;
	}

	uint32_t eff_max_m = MIN(max_m, phys_cap / gqa_ratio);

	if (eff_max_m == 0U) {
		return false;
	}

	uint32_t max_m_phys = ROUND_UP(eff_max_m * gqa_ratio, 4U);
	uint32_t cap_seq = ROUND_UP(max_seq, RKNPU_ATTN_KV_TILE);
	uint32_t max_blocks = cap_seq / RKNPU_ATTN_KV_TILE;
	uint32_t max_qk_tasks = n_kv_heads * DIV_ROUND_UP(cap_seq, RKNPU_ATTN_QK_N_TILE);
	uint32_t max_pv_tasks = n_kv_heads * max_blocks;
	uint32_t max_tasks = MAX(max_qk_tasks, max_pv_tasks);

	if (max_tasks == 0U || max_tasks > RKNPU_MAX_CHAIN_TASKS) {
		return false;
	}

	uint64_t off = 0U;

	l->gqa_ratio = gqa_ratio;
	l->cap_seq = cap_seq;
	l->max_m = eff_max_m;
	l->max_m_phys = max_m_phys;
	l->max_blocks = max_blocks;
	l->max_tasks = max_tasks;

	l->regcmd_off = (size_t)off;
	uint64_t b = ROUND_UP((uint64_t)max_tasks * ATTN_REGCMD_SLOT_BYTES, RKNPU_ATTN_CACHE_LINE);
	l->regcmd_bytes = (size_t)b;
	off += b;

	l->q_off = (size_t)off;
	b = MAX(ROUND_UP((uint64_t)n_kv_heads * max_m_phys * head_dim * sizeof(uint16_t),
			 RKNPU_ATTN_CACHE_LINE),
		(uint64_t)ATTN_DPU_MIN_OUT_SYNC);
	l->q_bytes = (size_t)b;
	off += b;

	l->score_off = (size_t)off;
	b = MAX(ROUND_UP((uint64_t)n_kv_heads * max_m_phys * cap_seq * sizeof(uint16_t),
			 RKNPU_ATTN_CACHE_LINE),
		(uint64_t)ATTN_DPU_MIN_OUT_SYNC);
	l->score_bytes = (size_t)b;
	off += b;

	l->v_tail_off = (size_t)off;
	uint32_t max_tail = RKNPU_ATTN_KV_TILE - ATTN_WEIGHT_K_GROUP;
	b = MAX(ROUND_UP((uint64_t)n_kv_heads * head_dim * max_tail * sizeof(uint16_t),
			 RKNPU_ATTN_CACHE_LINE),
		(uint64_t)RKNPU_ATTN_CACHE_LINE);
	l->v_tail_bytes = (size_t)b;
	off += b;

	l->o_partial_off = (size_t)off;
	b = MAX(ROUND_UP((uint64_t)n_kv_heads * max_blocks * max_m_phys * head_dim *
				 sizeof(uint16_t),
			 RKNPU_ATTN_CACHE_LINE),
		(uint64_t)ATTN_DPU_MIN_OUT_SYNC);
	l->o_partial_bytes = (size_t)b;
	off += b;

	l->cpu_scratch_off = (size_t)off;
	uint64_t softmax_floats = (uint64_t)n_kv_heads * 4U * cap_seq;
	uint64_t decode_floats = (uint64_t)n_heads * cap_seq;
	b = ROUND_UP(MAX(softmax_floats, decode_floats) * sizeof(float), RKNPU_ATTN_CACHE_LINE);
	l->cpu_scratch_bytes = (size_t)b;
	off += b;

	if (off > (uint64_t)SIZE_MAX || off > ((uint64_t)UINT32_MAX + 1ULL)) {
		return false;
	}
	l->total_bytes = (size_t)off;
	return true;
}

size_t rknpu_attn_workspace_bytes(uint32_t n_heads, uint32_t n_kv_heads,
				  uint32_t head_dim, uint32_t max_seq,
				  uint32_t max_m)
{
	struct ws_layout l;

	if (!compute_ws_layout(n_heads, n_kv_heads, head_dim, max_seq, max_m, &l)) {
		return 0U;
	}
	return l.total_bytes;
}

int rknpu_attn_workspace_init(struct rknpu_attn_workspace *ws, void *buf,
			      size_t buf_bytes, uint32_t n_heads,
			      uint32_t n_kv_heads, uint32_t head_dim,
			      uint32_t max_seq, uint32_t max_m)
{
	if (!ws || !buf) {
		return -EINVAL;
	}

	struct ws_layout l;

	if (!compute_ws_layout(n_heads, n_kv_heads, head_dim, max_seq, max_m, &l)) {
		return -EINVAL;
	}
	if (buf_bytes < l.total_bytes) {
		return -ENOMEM;
	}

	uint32_t base_phys = 0U;

	if (!attn_range_to_phys32(buf, (uint64_t)l.total_bytes, &base_phys)) {
		return -EFAULT;
	}

	uint8_t *b = (uint8_t *)buf;

	memset(ws, 0, sizeof(*ws));
	ws->base = b;
	ws->total_bytes = l.total_bytes;
	ws->regcmd = (uint64_t *)(b + l.regcmd_off);
	ws->regcmd_phys = base_phys + (uint32_t)l.regcmd_off;
	ws->max_tasks = l.max_tasks;
	ws->q_buf = (uint16_t *)(b + l.q_off);
	ws->q_phys = base_phys + (uint32_t)l.q_off;
	ws->q_bytes = l.q_bytes;
	ws->score_buf = (uint16_t *)(b + l.score_off);
	ws->score_phys = base_phys + (uint32_t)l.score_off;
	ws->score_bytes = l.score_bytes;
	ws->v_tail_buf = (uint16_t *)(b + l.v_tail_off);
	ws->v_tail_phys = base_phys + (uint32_t)l.v_tail_off;
	ws->v_tail_bytes = l.v_tail_bytes;
	ws->o_partial_buf = (uint16_t *)(b + l.o_partial_off);
	ws->o_partial_phys = base_phys + (uint32_t)l.o_partial_off;
	ws->o_partial_bytes = l.o_partial_bytes;
	ws->cpu_scratch = (float *)(b + l.cpu_scratch_off);
	ws->cpu_scratch_bytes = l.cpu_scratch_bytes;

	ws->n_heads = n_heads;
	ws->n_kv_heads = n_kv_heads;
	ws->gqa_ratio = l.gqa_ratio;
	ws->head_dim = head_dim;
	ws->max_seq = max_seq;
	ws->cap_seq = l.cap_seq;
	ws->max_m = l.max_m;
	ws->max_m_phys = l.max_m_phys;
	ws->scale = 1.0f / sqrtf((float)head_dim);

	/* Ensure no dirty CPU lines exist in NPU WDMA targets before first submission. */
	int err = rknpu_cache_clean(ws->score_phys, ws->score_bytes);

	if (err == 0) {
		err = rknpu_cache_invalidate(ws->score_phys, ws->score_bytes);
	}
	if (err == 0) {
		err = rknpu_cache_clean(ws->o_partial_phys, ws->o_partial_bytes);
	}
	if (err == 0) {
		err = rknpu_cache_invalidate(ws->o_partial_phys, ws->o_partial_bytes);
	}
	if (err != 0) {
		memset(ws, 0, sizeof(*ws));
		return err;
	}

	ws->ready = true;
	return 0;
}

/* ============================================================================
 * 3-Core NPU FP16 GQA Prefill Attention
 * ============================================================================ */

struct pack_q_job {
	struct rknpu_attn_workspace *ws;
	const float *q_f32;
	uint32_t ldq;
	uint32_t m;
	uint32_t m_phys;
};

/* Pack Q * scale into RK3588 native K8_M8 FP16 layout: [n_kv_heads, head_dim/8, m_phys, 8]. */
static void pack_q_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct pack_q_job *j = (const struct pack_q_job *)arg;
	struct rknpu_attn_workspace *ws = j->ws;
	const uint32_t hd = ws->head_dim;
	const uint32_t gqa = ws->gqa_ratio;
	const uint32_t m = j->m;
	const uint32_t m_phys = j->m_phys;
	const uint32_t real_rows = gqa * m;
	const uint32_t kb8_count = hd / 8U;
	const float scale = ws->scale;
#if defined(__aarch64__) && defined(__ARM_NEON)
	const float32x4_t v_scale = vdupq_n_f32(scale);
#endif

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		uint16_t *q_head = ws->q_buf + (size_t)hi * m_phys * hd;

		for (uint32_t r = 0U; r < real_rows; ++r) {
			uint32_t qh = hi * gqa + (r / m);
			uint32_t t = r % m;
			const float *src = j->q_f32 + (size_t)t * j->ldq + (size_t)qh * hd;

			for (uint32_t kb8 = 0U; kb8 < kb8_count; ++kb8) {
				uint16_t *dst = q_head + ((size_t)kb8 * m_phys + r) * 8U;
				const float *sp = src + (size_t)kb8 * 8U;
#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t lo = vmulq_f32(vld1q_f32(sp), v_scale);
				float32x4_t hi_v = vmulq_f32(vld1q_f32(sp + 4U), v_scale);
				float16x8_t h16 = vcombine_f16(vcvt_f16_f32(lo),
							       vcvt_f16_f32(hi_v));

				vst1q_u16(dst, vreinterpretq_u16_f16(h16));
#else
				for (uint32_t lane = 0U; lane < 8U; ++lane) {
					dst[lane] = fp32_to_fp16_bits(sp[lane] * scale);
				}
#endif
			}
		}

		if (real_rows < m_phys) {
			for (uint32_t kb8 = 0U; kb8 < kb8_count; ++kb8) {
				memset(q_head + ((size_t)kb8 * m_phys + real_rows) * 8U, 0,
				       (size_t)(m_phys - real_rows) * 8U * sizeof(uint16_t));
			}
		}
	}
}

struct softmax_job {
	struct rknpu_attn_workspace *ws;
	uint32_t pos;
	uint32_t m;
	uint32_t m_phys;
	uint32_t seq_len;
	uint32_t seq_aligned;
};

/*
 * 4xA76 NEON causal mask + accurate FP32 softmax + in-place FP16 P write.
 * Operates directly on score_buf [n_kv_heads, seq_aligned / 8, m_phys, 8],
 * which is bit-identical to the NATIVE_K8_M8 feature layout needed by P @ V.
 */
static void softmax_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct softmax_job *j = (const struct softmax_job *)arg;
	struct rknpu_attn_workspace *ws = j->ws;
	const uint32_t m = j->m;
	const uint32_t m_phys = j->m_phys;
	const uint32_t real_rows = ws->gqa_ratio * m;
	const uint32_t seq_len = j->seq_len;
	const uint32_t seq_aligned = j->seq_aligned;
	const uint32_t jg_total = seq_aligned / 8U;
	const uint32_t common_jg = MIN(seq_len, j->pos + 1U) / 8U;
	const uint32_t max_jg = DIV_ROUND_UP(MIN(seq_len, j->pos + m), 8U);

	uint32_t row_end[RKNPU_ATTN_MAX_M_PHYS];
	float row_max[RKNPU_ATTN_MAX_M_PHYS];

	for (uint32_t r = 0U; r < real_rows; ++r) {
		uint32_t t = r % m;

		row_end[r] = MIN(seq_len, j->pos + t + 1U);
	}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
	static const int16_t lanes_init[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
	const int16x8_t v_lanes = vld1q_s16(lanes_init);
	const float16x8_t v_neg_inf16 = vdupq_n_f16((__fp16)(-INFINITY));
#endif

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		uint16_t *head_s = ws->score_buf + (size_t)hi * m_phys * seq_aligned;
		float *exp_slab = ws->cpu_scratch + (size_t)hi * 4U * ws->cap_seq;

		/* Pass 1: find per-row causal maximum in 64-row slabs (keeps stack tiny). */
		for (uint32_t r_base = 0U; r_base < real_rows; r_base += 64U) {
			uint32_t r_cnt = MIN(64U, real_rows - r_base);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
			float16x8_t vmax[64];

			for (uint32_t k = 0U; k < r_cnt; ++k) {
				vmax[k] = v_neg_inf16;
			}
			for (uint32_t jg = 0U; jg < common_jg; ++jg) {
				const uint16_t *p = head_s + ((size_t)jg * m_phys + r_base) * 8U;

				for (uint32_t k = 0U; k < r_cnt; ++k) {
					float16x8_t x = vreinterpretq_f16_u16(
						vld1q_u16(p + (size_t)k * 8U));
					vmax[k] = vmaxq_f16(vmax[k], x);
				}
			}
			for (uint32_t jg = common_jg; jg < max_jg; ++jg) {
				const uint16_t *p = head_s + ((size_t)jg * m_phys + r_base) * 8U;
				int32_t col0 = (int32_t)(jg * 8U);

				for (uint32_t k = 0U; k < r_cnt; ++k) {
					int32_t delta = (int32_t)row_end[r_base + k] - col0;

					if (delta <= 0) {
						continue;
					}
					float16x8_t x = vreinterpretq_f16_u16(
						vld1q_u16(p + (size_t)k * 8U));
					if (delta < 8) {
						uint16x8_t valid = vcltq_s16(
							v_lanes, vdupq_n_s16((int16_t)delta));
						x = vbslq_f16(valid, x, v_neg_inf16);
					}
					vmax[k] = vmaxq_f16(vmax[k], x);
				}
			}
			for (uint32_t k = 0U; k < r_cnt; ++k) {
				row_max[r_base + k] = (float)vmaxvq_f16(vmax[k]);
			}
#else
			for (uint32_t k = 0U; k < r_cnt; ++k) {
				row_max[r_base + k] = -INFINITY;
			}
			for (uint32_t jg = 0U; jg < max_jg; ++jg) {
				const uint16_t *p = head_s + ((size_t)jg * m_phys + r_base) * 8U;
				uint32_t col0 = jg * 8U;

				for (uint32_t k = 0U; k < r_cnt; ++k) {
					uint32_t end = row_end[r_base + k];
					uint32_t valid = (col0 < end) ? MIN(8U, end - col0) : 0U;

					for (uint32_t lane = 0U; lane < valid; ++lane) {
						float v = fp16_bits_to_fp32(
							p[(size_t)k * 8U + lane]);
						if (v > row_max[r_base + k]) {
							row_max[r_base + k] = v;
						}
					}
				}
			}
#endif
		}

		/* Pass 2 & 3: exp(s - max), sum, normalize, and store FP16 P in 4-row slabs. */
		for (uint32_t r0 = 0U; r0 < real_rows; r0 += 4U) {
			uint32_t rc = MIN(4U, real_rows - r0);
			uint32_t slab_end = 0U;
			float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			float inv_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#if defined(__aarch64__) && defined(__ARM_NEON)
			float32x4_t vsum[4];

			for (uint32_t k = 0U; k < rc; ++k) {
				vsum[k] = vdupq_n_f32(0.0f);
			}
#endif
			for (uint32_t k = 0U; k < rc; ++k) {
				if (row_end[r0 + k] > slab_end) {
					slab_end = row_end[r0 + k];
				}
			}
			uint32_t slab_jg = DIV_ROUND_UP(slab_end, 8U);

			/* Pass 2: compute FP32 exp into L1-resident exp_slab. */
			for (uint32_t jg = 0U; jg < slab_jg; ++jg) {
				const uint16_t *p = head_s + ((size_t)jg * m_phys + r0) * 8U;
				uint32_t col0 = jg * 8U;

				for (uint32_t k = 0U; k < rc; ++k) {
					uint32_t end = row_end[r0 + k];
					float mx = row_max[r0 + k];

					if (col0 >= end || !isfinite(mx)) {
						continue;
					}
					float *eb = exp_slab + (size_t)k * seq_aligned + col0;
					const uint16_t *sp = p + (size_t)k * 8U;
					uint32_t valid = MIN(8U, end - col0);
#if defined(__aarch64__) && defined(__ARM_NEON)
					float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(sp));
					float32x4_t vmx = vdupq_n_f32(mx);
					float32x4_t e0 = attn_fast_expf_neon(
						vsubq_f32(vcvt_f32_f16(vget_low_f16(h)), vmx));
					float32x4_t e1 = attn_fast_expf_neon(
						vsubq_f32(vcvt_f32_f16(vget_high_f16(h)), vmx));

					if (valid == 8U) {
						vst1q_f32(eb, e0);
						vst1q_f32(eb + 4U, e1);
						vsum[k] = vaddq_f32(vsum[k], vaddq_f32(e0, e1));
					} else {
						vst1q_f32(eb, e0);
						vst1q_f32(eb + 4U, e1);
						for (uint32_t lane = valid; lane < 8U; ++lane) {
							eb[lane] = 0.0f;
						}
						for (uint32_t lane = 0U; lane < valid; ++lane) {
							sum[k] += eb[lane];
						}
					}
#else
					for (uint32_t lane = 0U; lane < valid; ++lane) {
						float e = expf(fp16_bits_to_fp32(sp[lane]) - mx);

						eb[lane] = e;
						sum[k] += e;
					}
					for (uint32_t lane = valid; lane < 8U; ++lane) {
						eb[lane] = 0.0f;
					}
#endif
				}
			}

			for (uint32_t k = 0U; k < rc; ++k) {
#if defined(__aarch64__) && defined(__ARM_NEON)
				sum[k] += vaddvq_f32(vsum[k]);
#endif
				inv_sum[k] = (sum[k] > 0.0f && isfinite(row_max[r0 + k]))
						     ? (1.0f / sum[k])
						     : 0.0f;
			}

			/* Pass 3: normalize and write FP16 P back into head_s in-place. */
			for (uint32_t jg = 0U; jg < slab_jg; ++jg) {
				uint16_t *p = head_s + ((size_t)jg * m_phys + r0) * 8U;
				uint32_t col0 = jg * 8U;

				for (uint32_t k = 0U; k < rc; ++k) {
					uint16_t *dp = p + (size_t)k * 8U;
					uint32_t end = row_end[r0 + k];

					if (col0 >= end || inv_sum[k] == 0.0f) {
						memset(dp, 0, 8U * sizeof(uint16_t));
						continue;
					}
					const float *eb = exp_slab + (size_t)k * seq_aligned + col0;
#if defined(__aarch64__) && defined(__ARM_NEON)
					float32x4_t vinv = vdupq_n_f32(inv_sum[k]);
					float32x4_t p0 = vmulq_f32(vld1q_f32(eb), vinv);
					float32x4_t p1 = vmulq_f32(vld1q_f32(eb + 4U), vinv);
					float16x8_t h16 = vcombine_f16(vcvt_f16_f32(p0),
								       vcvt_f16_f32(p1));

					vst1q_u16(dp, vreinterpretq_u16_f16(h16));
#else
					for (uint32_t lane = 0U; lane < 8U; ++lane) {
						dp[lane] = fp32_to_fp16_bits(eb[lane] * inv_sum[k]);
					}
#endif
				}
			}

			for (uint32_t jg = slab_jg; jg < jg_total; ++jg) {
				uint16_t *p = head_s + ((size_t)jg * m_phys + r0) * 8U;

				memset(p, 0, (size_t)rc * 8U * sizeof(uint16_t));
			}
		}

		/* Zero padding rows [real_rows .. m_phys). */
		if (real_rows < m_phys) {
			for (uint32_t jg = 0U; jg < jg_total; ++jg) {
				memset(head_s + ((size_t)jg * m_phys + real_rows) * 8U, 0,
				       (size_t)(m_phys - real_rows) * 8U * sizeof(uint16_t));
			}
		}
	}
}

struct stage_v_tail_job {
	struct rknpu_attn_workspace *ws;
	const struct rknpu_attn_kv *kv;
	uint32_t layer;
	uint32_t kv_base;
	uint32_t full_blocks;
	uint32_t tail_len;
};

/* Stage contiguous partial V tail slices (length tail_len, multiple of 32) into v_tail_buf. */
static void stage_v_tail_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct stage_v_tail_job *j = (const struct stage_v_tail_job *)arg;
	struct rknpu_attn_workspace *ws = j->ws;
	const struct rknpu_attn_kv *kv = j->kv;
	const uint32_t hd = kv->head_dim;
	const uint32_t nb_count = hd / ATTN_WEIGHT_N_GROUP;
	const uint32_t tail_len = j->tail_len;
	const size_t v_layer_off = (size_t)j->layer * kv->n_kv_heads * kv->v_head_elems;
	const size_t src_nb_stride = (size_t)ATTN_WEIGHT_N_GROUP * RKNPU_ATTN_KV_TILE;
	const size_t dst_nb_stride = (size_t)ATTN_WEIGHT_N_GROUP * tail_len;
	const size_t copy_bytes = dst_nb_stride * sizeof(uint16_t);

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		const uint16_t *src_blk = kv->v_data + v_layer_off +
					  (size_t)hi * kv->v_head_elems +
					  (size_t)(j->kv_base + j->full_blocks * RKNPU_ATTN_KV_TILE) *
						  hd;
		uint16_t *dst_blk = ws->v_tail_buf + (size_t)hi * hd * tail_len;

		for (uint32_t nb = 0U; nb < nb_count; ++nb) {
			memcpy(dst_blk + (size_t)nb * dst_nb_stride,
			       src_blk + (size_t)nb * src_nb_stride, copy_bytes);
		}
	}
}

struct unpack_o_job {
	struct rknpu_attn_workspace *ws;
	float *out_f32;
	uint32_t ldo;
	uint32_t m;
	uint32_t m_phys;
	uint32_t n_v_blocks;
};

/* Unpack & sum P@V partial blocks from NATIVE_N8_M8 FP16 into row-major FP32 out_f32. */
static void unpack_o_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct unpack_o_job *j = (const struct unpack_o_job *)arg;
	struct rknpu_attn_workspace *ws = j->ws;
	const uint32_t hd = ws->head_dim;
	const uint32_t gqa = ws->gqa_ratio;
	const uint32_t m = j->m;
	const uint32_t m_phys = j->m_phys;
	const uint32_t real_rows = gqa * m;
	const uint32_t n_v_blocks = j->n_v_blocks;
	const uint32_t db8_count = hd / 8U;
	const size_t block_elems = (size_t)m_phys * hd;

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		const uint16_t *head_o = ws->o_partial_buf +
					 (size_t)hi * n_v_blocks * block_elems;

		for (uint32_t r = 0U; r < real_rows; ++r) {
			uint32_t qh = hi * gqa + (r / m);
			uint32_t t = r % m;
			float *dst = j->out_f32 + (size_t)t * j->ldo + (size_t)qh * hd;

			for (uint32_t db8 = 0U; db8 < db8_count; ++db8) {
				size_t off = ((size_t)db8 * m_phys + r) * 8U;
#if defined(__aarch64__) && defined(__ARM_NEON)
				float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(head_o + off));
				float32x4_t acc0 = vcvt_f32_f16(vget_low_f16(h0));
				float32x4_t acc1 = vcvt_f32_f16(vget_high_f16(h0));

				for (uint32_t b = 1U; b < n_v_blocks; ++b) {
					float16x8_t hb = vreinterpretq_f16_u16(
						vld1q_u16(head_o + (size_t)b * block_elems + off));
					acc0 = vaddq_f32(acc0, vcvt_f32_f16(vget_low_f16(hb)));
					acc1 = vaddq_f32(acc1, vcvt_f32_f16(vget_high_f16(hb)));
				}
				vst1q_f32(dst + (size_t)db8 * 8U, acc0);
				vst1q_f32(dst + (size_t)db8 * 8U + 4U, acc1);
#else
				for (uint32_t lane = 0U; lane < 8U; ++lane) {
					float acc = fp16_bits_to_fp32(head_o[off + lane]);

					for (uint32_t b = 1U; b < n_v_blocks; ++b) {
						acc += fp16_bits_to_fp32(
							head_o[(size_t)b * block_elems + off +
							       lane]);
					}
					dst[(size_t)db8 * 8U + lane] = acc;
				}
#endif
			}
		}
	}
}

static int prefill_chunk_locked(struct rknpu_attn_workspace *ws,
				const struct rknpu_attn_kv *kv,
				uint32_t layer, uint32_t kv_base, uint32_t pos, uint32_t m,
				const float *q_f32, uint32_t ldq,
				float *out_f32, uint32_t ldo,
				uint32_t core_mask, uint32_t submit_flags)
{
	const uint32_t n_kv = ws->n_kv_heads;
	const uint32_t hd = ws->head_dim;
	const uint32_t m_phys = ROUND_UP(ws->gqa_ratio * m, 4U);
	const uint32_t seq_len = pos + m;
	const uint32_t seq_aligned = ROUND_UP(seq_len, ATTN_FP16_N_ATOM);
	const uint32_t avail_mask = rknpu_active_core_mask();
	const uint32_t flags = submit_flags & ~RKNPU_SUBMIT_NO_CLEAN;

	/* Step 1a: Pack Q * scale into native K8_M8 FP16 layout. */
	uint64_t t0 = k_cycle_get_64();
	struct pack_q_job pq = {
		.ws = ws,
		.q_f32 = q_f32,
		.ldq = ldq,
		.m = m,
		.m_phys = m_phys,
	};

	attn_par_for(n_kv, (m >= 4U) ? 4U : 1U, pack_q_worker, &pq);
	g_attn_stats.pack_cyc += k_cycle_get_64() - t0;

	size_t q_clean_bytes = ROUND_UP((size_t)n_kv * m_phys * hd * sizeof(uint16_t),
					RKNPU_ATTN_CACHE_LINE);
	int err = rknpu_cache_clean(ws->q_phys, q_clean_bytes);

	if (err != 0) {
		return err;
	}

	/* Step 1b: Build and submit 3-core PC-chained NPU FP16 GEMM: S = (Q * scale) @ K^T. */
	uint32_t qk_n_tiles = DIV_ROUND_UP(seq_aligned, RKNPU_ATTN_QK_N_TILE);
	uint32_t qk_total_tasks = n_kv * qk_n_tiles;
	uint32_t qk_eff_mask = attn_effective_core_mask(core_mask, avail_mask, qk_total_tasks);

	if (qk_eff_mask == 0U || qk_total_tasks > ws->max_tasks) {
		return -ENODEV;
	}

	uint32_t qk_cores = attn_popcount3(qk_eff_mask);
	struct rknpu_core_chain qk_chains[RKNPU_MAX_CORES] = { 0 };
	uint32_t k_layer_phys = kv->k_phys +
				(uint32_t)((size_t)layer * n_kv * kv->k_head_elems * 2U);
	uint32_t cursor = 0U;
	uint32_t logical_core = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(qk_eff_mask & BIT(c))) {
			continue;
		}
		uint32_t core_tasks = (qk_total_tasks / qk_cores) +
				      ((logical_core < (qk_total_tasks % qk_cores)) ? 1U : 0U);
		uint32_t core_first = cursor;

		for (uint32_t j = 0U; j < core_tasks; ++j) {
			uint32_t slot = cursor + j;
			uint32_t hi = slot / qk_n_tiles;
			uint32_t nt = slot % qk_n_tiles;
			uint32_t n_start = nt * RKNPU_ATTN_QK_N_TILE;
			uint32_t n_cur = MIN(RKNPU_ATTN_QK_N_TILE, seq_aligned - n_start);
			uint32_t feat_phys = ws->q_phys +
					     (uint32_t)((size_t)hi * m_phys * hd * 2U);
			uint32_t wt_phys = k_layer_phys +
					   (uint32_t)(((size_t)hi * kv->cap_seq + kv_base +
						       n_start) * hd * 2U);
			uint32_t out_phys = ws->score_phys +
					    (uint32_t)(((size_t)hi * seq_aligned + n_start) *
						       m_phys * 2U);
			bool is_last = (j + 1U == core_tasks);
			uint32_t next_addr = is_last ? 0U
						     : (ws->regcmd_phys +
							(slot + 1U) * ATTN_REGCMD_SLOT_BYTES);
			uint32_t next_qw = is_last ? 0U : ATTN_REGCMD_QWORDS;

			uint32_t cnt = build_native_f16_gemm_regcmd(
				ws->regcmd + (size_t)slot * ATTN_REGCMD_QWORDS, m_phys, hd, n_cur,
				feat_phys, wt_phys, out_phys, next_addr, next_qw);
			if (cnt != ATTN_REGCMD_QWORDS) {
				return -EFAULT;
			}
		}

		qk_chains[c].first_addr = ws->regcmd_phys + core_first * ATTN_REGCMD_SLOT_BYTES;
		qk_chains[c].first_qwords = ATTN_REGCMD_QWORDS;
		qk_chains[c].task_count = core_tasks;
		qk_chains[c].clean_addr = qk_chains[c].first_addr;
		qk_chains[c].clean_bytes = core_tasks * ATTN_REGCMD_SLOT_BYTES;
		qk_chains[c].done_mask = RKNPU_INT_DPU_DONE;

		cursor += core_tasks;
		logical_core++;
	}

	size_t score_sync_bytes = MAX(ROUND_UP((size_t)n_kv * m_phys * seq_aligned *
					       sizeof(uint16_t),
					       RKNPU_ATTN_CACHE_LINE),
				      (size_t)ATTN_DPU_MIN_OUT_SYNC);

	err = rknpu_cache_invalidate(ws->score_phys, score_sync_bytes);
	if (err != 0) {
		return err;
	}

	uint64_t qk_ns = 0U;

	err = rknpu_submit_chain(qk_eff_mask, qk_chains, flags, RKNPU_SUBMIT_TIMEOUT_US, &qk_ns);
	if (err != 0) {
		return err;
	}
	g_attn_stats.qk_hw_ns += qk_ns;

	err = rknpu_cache_invalidate(ws->score_phys, score_sync_bytes);
	if (err != 0) {
		return err;
	}

	/* Step 2: 4xA76 NEON causal mask + accurate FP32 softmax -> in-place FP16 P. */
	t0 = k_cycle_get_64();
	struct softmax_job sm = {
		.ws = ws,
		.pos = pos,
		.m = m,
		.m_phys = m_phys,
		.seq_len = seq_len,
		.seq_aligned = seq_aligned,
	};

	attn_par_for(n_kv, (m * seq_len >= 128U) ? 4U : 1U, softmax_worker, &sm);
	g_attn_stats.softmax_cyc += k_cycle_get_64() - t0;

	/* Clean P back to DDR (also leaves score_buf free of dirty lines for the next call). */
	err = rknpu_cache_clean(ws->score_phys, score_sync_bytes);
	if (err != 0) {
		return err;
	}

	/* Step 3a: Stage partial V tail if seq_aligned is not a multiple of KV_TILE. */
	uint32_t full_blocks = seq_aligned / RKNPU_ATTN_KV_TILE;
	uint32_t tail_len = seq_aligned % RKNPU_ATTN_KV_TILE;
	uint32_t n_v_blocks = full_blocks + ((tail_len != 0U) ? 1U : 0U);

	if (tail_len != 0U) {
		struct stage_v_tail_job st = {
			.ws = ws,
			.kv = kv,
			.layer = layer,
			.kv_base = kv_base,
			.full_blocks = full_blocks,
			.tail_len = tail_len,
		};

		attn_par_for(n_kv, (tail_len >= 64U) ? 4U : 1U, stage_v_tail_worker, &st);
		size_t tail_clean_bytes = ROUND_UP((size_t)n_kv * hd * tail_len * sizeof(uint16_t),
						   RKNPU_ATTN_CACHE_LINE);
		err = rknpu_cache_clean(ws->v_tail_phys, tail_clean_bytes);
		if (err != 0) {
			return err;
		}
	}

	/* Step 3b: Build and submit 3-core PC-chained NPU FP16 GEMM: O = P @ V. */
	uint32_t pv_total_tasks = n_kv * n_v_blocks;
	uint32_t pv_eff_mask = attn_effective_core_mask(core_mask, avail_mask, pv_total_tasks);

	if (pv_eff_mask == 0U || pv_total_tasks > ws->max_tasks) {
		return -ENODEV;
	}

	uint32_t pv_cores = attn_popcount3(pv_eff_mask);
	struct rknpu_core_chain pv_chains[RKNPU_MAX_CORES] = { 0 };
	uint32_t v_layer_phys = kv->v_phys +
				(uint32_t)((size_t)layer * n_kv * kv->v_head_elems * 2U);
	cursor = 0U;
	logical_core = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(pv_eff_mask & BIT(c))) {
			continue;
		}
		uint32_t core_tasks = (pv_total_tasks / pv_cores) +
				      ((logical_core < (pv_total_tasks % pv_cores)) ? 1U : 0U);
		uint32_t core_first = cursor;

		for (uint32_t j = 0U; j < core_tasks; ++j) {
			uint32_t slot = cursor + j;
			uint32_t hi = slot / n_v_blocks;
			uint32_t blk = slot % n_v_blocks;
			bool is_tail = (tail_len != 0U && blk == full_blocks);
			uint32_t k_cur = is_tail ? tail_len : RKNPU_ATTN_KV_TILE;
			uint32_t feat_phys = ws->score_phys +
					     (uint32_t)(((size_t)hi * seq_aligned +
							 (size_t)blk * RKNPU_ATTN_KV_TILE) *
							m_phys * 2U);
			uint32_t wt_phys =
				is_tail ? (ws->v_tail_phys +
					   (uint32_t)((size_t)hi * hd * tail_len * 2U))
					: (v_layer_phys +
					   (uint32_t)(((size_t)hi * kv->cap_seq + kv_base +
						       (size_t)blk * RKNPU_ATTN_KV_TILE) *
						      hd * 2U));
			uint32_t out_phys = ws->o_partial_phys +
					    (uint32_t)(((size_t)hi * n_v_blocks + blk) *
						       m_phys * hd * 2U);
			bool is_last = (j + 1U == core_tasks);
			uint32_t next_addr = is_last ? 0U
						     : (ws->regcmd_phys +
							(slot + 1U) * ATTN_REGCMD_SLOT_BYTES);
			uint32_t next_qw = is_last ? 0U : ATTN_REGCMD_QWORDS;

			uint32_t cnt = build_native_f16_gemm_regcmd(
				ws->regcmd + (size_t)slot * ATTN_REGCMD_QWORDS, m_phys, k_cur, hd,
				feat_phys, wt_phys, out_phys, next_addr, next_qw);
			if (cnt != ATTN_REGCMD_QWORDS) {
				return -EFAULT;
			}
		}

		pv_chains[c].first_addr = ws->regcmd_phys + core_first * ATTN_REGCMD_SLOT_BYTES;
		pv_chains[c].first_qwords = ATTN_REGCMD_QWORDS;
		pv_chains[c].task_count = core_tasks;
		pv_chains[c].clean_addr = pv_chains[c].first_addr;
		pv_chains[c].clean_bytes = core_tasks * ATTN_REGCMD_SLOT_BYTES;
		pv_chains[c].done_mask = RKNPU_INT_DPU_DONE;

		cursor += core_tasks;
		logical_core++;
	}

	size_t o_sync_bytes = MAX(ROUND_UP((size_t)n_kv * n_v_blocks * m_phys * hd *
					   sizeof(uint16_t),
					   RKNPU_ATTN_CACHE_LINE),
				  (size_t)ATTN_DPU_MIN_OUT_SYNC);

	err = rknpu_cache_invalidate(ws->o_partial_phys, o_sync_bytes);
	if (err != 0) {
		return err;
	}

	uint64_t pv_ns = 0U;

	err = rknpu_submit_chain(pv_eff_mask, pv_chains, flags, RKNPU_SUBMIT_TIMEOUT_US, &pv_ns);
	if (err != 0) {
		return err;
	}
	g_attn_stats.pv_hw_ns += pv_ns;

	err = rknpu_cache_invalidate(ws->o_partial_phys, o_sync_bytes);
	if (err != 0) {
		return err;
	}

	/* Step 4: Unpack & sum multi-block FP16 partials into row-major FP32 out_f32. */
	t0 = k_cycle_get_64();
	struct unpack_o_job uo = {
		.ws = ws,
		.out_f32 = out_f32,
		.ldo = ldo,
		.m = m,
		.m_phys = m_phys,
		.n_v_blocks = n_v_blocks,
	};

	attn_par_for(n_kv, (m >= 4U) ? 4U : 1U, unpack_o_worker, &uo);
	g_attn_stats.unpack_cyc += k_cycle_get_64() - t0;

	return 0;
}

int rknpu_attn_prefill_range_f32(struct rknpu_attn_workspace *ws,
				 struct rknpu_attn_kv *kv,
				 uint32_t layer, uint32_t kv_base,
				 uint32_t pos, uint32_t m,
				 const float *q_f32, uint32_t ldq,
				 float *out_f32, uint32_t ldo,
				 uint32_t core_mask, uint32_t submit_flags)
{
	if (!ws || !ws->ready || !kv || !kv->ready || !q_f32 || !out_f32 ||
	    layer >= kv->n_layers || m == 0U ||
	    (kv_base % RKNPU_ATTN_KV_TILE) != 0U ||
	    ws->n_kv_heads != kv->n_kv_heads || ws->head_dim != kv->head_dim ||
	    kv_base > kv->max_seq || pos > kv->max_seq - kv_base ||
	    m > kv->max_seq - kv_base - pos || pos + m > ws->cap_seq ||
	    kv_base + pos + m > kv->layer_len[layer]) {
		return -EINVAL;
	}

	uint32_t q_dim = ws->n_heads * ws->head_dim;

	if (ldq == 0U) {
		ldq = q_dim;
	}
	if (ldo == 0U) {
		ldo = q_dim;
	}
	if (ldq < q_dim || ldo < q_dim) {
		return -EINVAL;
	}

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	k_mutex_lock(&attn_npu_lock, K_FOREVER);

	/* Ensure all appended K/V entries up to kv_base + pos + m are padded and clean in DDR. */
	err = kv_sync_layer_range_for_npu(kv, layer, kv_base, kv_base + pos + m);
	if (err != 0) {
		k_mutex_unlock(&attn_npu_lock);
		return err;
	}

	for (uint32_t off = 0U; off < m; off += ws->max_m) {
		uint32_t cur_m = MIN(ws->max_m, m - off);

		err = prefill_chunk_locked(ws, kv, layer, kv_base, pos + off, cur_m,
					   q_f32 + (size_t)off * ldq, ldq,
					   out_f32 + (size_t)off * ldo, ldo,
					   core_mask, submit_flags);
		if (err != 0) {
			break;
		}
	}

	if (err == 0) {
		g_attn_stats.prefill_calls++;
		g_attn_stats.prefill_tokens += m;
	}

	k_mutex_unlock(&attn_npu_lock);
	return err;
}

int rknpu_attn_prefill_f32(struct rknpu_attn_workspace *ws,
			   struct rknpu_attn_kv *kv,
			   uint32_t layer, uint32_t pos, uint32_t m,
			   const float *q_f32, uint32_t ldq,
			   float *out_f32, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags)
{
	return rknpu_attn_prefill_range_f32(ws, kv, layer, 0U, pos, m,
					    q_f32, ldq, out_f32, ldo,
					    core_mask, submit_flags);
}

/* ============================================================================
 * 4xA76 ARMv8.2 FP16 NEON Decode Attention
 * ============================================================================ */

struct decode_job {
	struct rknpu_attn_workspace *ws;
	const struct rknpu_attn_kv *kv;
	uint32_t layer;
	uint32_t kv_base;
	uint32_t seq_len;
	const float *q_f32;
	float *out_f32;
};

static inline void decode_softmax_f32(float *scores, uint32_t seq_len, float max_val)
{
	uint32_t i = 0U;
	float sum = 0.0f;

#if defined(__aarch64__) && defined(__ARM_NEON)
	float32x4_t vmx = vdupq_n_f32(max_val);
	float32x4_t vsum = vdupq_n_f32(0.0f);

	for (; i + 4U <= seq_len; i += 4U) {
		float32x4_t e = attn_fast_expf_neon(vsubq_f32(vld1q_f32(scores + i), vmx));

		vst1q_f32(scores + i, e);
		vsum = vaddq_f32(vsum, e);
	}
	sum = vaddvq_f32(vsum);
#endif
	for (; i < seq_len; ++i) {
		float e = expf(scores[i] - max_val);

		scores[i] = e;
		sum += e;
	}

	float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
	i = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
	float32x4_t vinv = vdupq_n_f32(inv_sum);

	for (; i + 4U <= seq_len; i += 4U) {
		vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
	}
#endif
	for (; i < seq_len; ++i) {
		scores[i] *= inv_sum;
	}

	uint32_t seq_pad32 = ROUND_UP(seq_len, ATTN_WEIGHT_K_GROUP);

	if (seq_pad32 > seq_len) {
		memset(scores + seq_len, 0, (size_t)(seq_pad32 - seq_len) * sizeof(float));
	}
}

/*
 * Process KV heads [h_start .. h_end). For GQA ratio 2 (Qwen3-0.6B), both query
 * heads sharing a KV head stream K and V once in lockstep, cutting KV DDR traffic
 * by 4x compared to per-head FP32 KV attention.
 */
static void decode_kv_head_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct decode_job *j = (const struct decode_job *)arg;
	struct rknpu_attn_workspace *ws = j->ws;
	const struct rknpu_attn_kv *kv = j->kv;
	const uint32_t hd = kv->head_dim;
	const uint32_t gqa = ws->gqa_ratio;
	const uint32_t seq_len = j->seq_len;
	const float scale = ws->scale;
	const uint32_t n_nb_k = DIV_ROUND_UP(seq_len, ATTN_WEIGHT_N_GROUP);
	const uint32_t k_kb_count = hd / ATTN_WEIGHT_K_GROUP;
	const uint32_t n_v_blocks = DIV_ROUND_UP(seq_len, RKNPU_ATTN_KV_TILE);
	const uint32_t v_nb_count = hd / ATTN_WEIGHT_N_GROUP;
	const uint32_t v_kb_per_tile = RKNPU_ATTN_KV_TILE / ATTN_WEIGHT_K_GROUP;
	const size_t k_layer_off = (size_t)j->layer * kv->n_kv_heads * kv->k_head_elems;
	const size_t v_layer_off = (size_t)j->layer * kv->n_kv_heads * kv->v_head_elems;

	for (uint32_t hi = h_start; hi < h_end; ++hi) {
		const uint16_t *k_head = kv->k_data + k_layer_off +
					 (size_t)hi * kv->k_head_elems +
					 (size_t)j->kv_base * hd;
		const uint16_t *v_head = kv->v_data + v_layer_off +
					 (size_t)hi * kv->v_head_elems +
					 (size_t)j->kv_base * hd;

#if defined(__aarch64__) && defined(__ARM_NEON)
		if (gqa == 2U) {
			uint32_t qh0 = hi * 2U;
			uint32_t qh1 = qh0 + 1U;
			const float *q0_ptr = j->q_f32 + (size_t)qh0 * hd;
			const float *q1_ptr = j->q_f32 + (size_t)qh1 * hd;
			float *sc0 = ws->cpu_scratch + (size_t)qh0 * ws->cap_seq;
			float *sc1 = ws->cpu_scratch + (size_t)qh1 * ws->cap_seq;
			float *o0 = j->out_f32 + (size_t)qh0 * hd;
			float *o1 = j->out_f32 + (size_t)qh1 * hd;
			float max0 = -INFINITY;
			float max1 = -INFINITY;

			/* Step 1: Q @ K^T reading each 64B K line once for both Q heads. */
			for (uint32_t nb = 0U; nb < n_nb_k; ++nb) {
				uint32_t t0 = nb * ATTN_WEIGHT_N_GROUP;
				uint32_t valid = MIN(ATTN_WEIGHT_N_GROUP, seq_len - t0);
				float acc0[16] = { 0 };
				float acc1[16] = { 0 };

				for (uint32_t kb = 0U; kb < k_kb_count; ++kb) {
					const float *qp0 = q0_ptr + (size_t)kb * 32U;
					const float *qp1 = q1_ptr + (size_t)kb * 32U;
					float32x4_t a0 = vld1q_f32(qp0 + 0U);
					float32x4_t a1 = vld1q_f32(qp0 + 4U);
					float32x4_t a2 = vld1q_f32(qp0 + 8U);
					float32x4_t a3 = vld1q_f32(qp0 + 12U);
					float32x4_t a4 = vld1q_f32(qp0 + 16U);
					float32x4_t a5 = vld1q_f32(qp0 + 20U);
					float32x4_t a6 = vld1q_f32(qp0 + 24U);
					float32x4_t a7 = vld1q_f32(qp0 + 28U);
					float32x4_t b0 = vld1q_f32(qp1 + 0U);
					float32x4_t b1 = vld1q_f32(qp1 + 4U);
					float32x4_t b2 = vld1q_f32(qp1 + 8U);
					float32x4_t b3 = vld1q_f32(qp1 + 12U);
					float32x4_t b4 = vld1q_f32(qp1 + 16U);
					float32x4_t b5 = vld1q_f32(qp1 + 20U);
					float32x4_t b6 = vld1q_f32(qp1 + 24U);
					float32x4_t b7 = vld1q_f32(qp1 + 28U);
					const uint16_t *k_blk = k_head +
								((size_t)nb * k_kb_count + kb) *
									512U;

					for (uint32_t nl = 0U; nl < valid; ++nl) {
						const uint16_t *kp = k_blk + (size_t)nl * 32U;
						float16x8_t h0 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 0U));
						float16x8_t h1 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 8U));
						float16x8_t h2 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 16U));
						float16x8_t h3 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 24U));

						float32x4_t k0 = vcvt_f32_f16(vget_low_f16(h0));
						float32x4_t k1 = vcvt_f32_f16(vget_high_f16(h0));
						float32x4_t k2 = vcvt_f32_f16(vget_low_f16(h1));
						float32x4_t k3 = vcvt_f32_f16(vget_high_f16(h1));
						float32x4_t k4 = vcvt_f32_f16(vget_low_f16(h2));
						float32x4_t k5 = vcvt_f32_f16(vget_high_f16(h2));
						float32x4_t k6 = vcvt_f32_f16(vget_low_f16(h3));
						float32x4_t k7 = vcvt_f32_f16(vget_high_f16(h3));

						float32x4_t s0 = vmulq_f32(a0, k0);
						float32x4_t s1 = vmulq_f32(a1, k1);
						s0 = vfmaq_f32(s0, a2, k2);
						s1 = vfmaq_f32(s1, a3, k3);
						s0 = vfmaq_f32(s0, a4, k4);
						s1 = vfmaq_f32(s1, a5, k5);
						s0 = vfmaq_f32(s0, a6, k6);
						s1 = vfmaq_f32(s1, a7, k7);
						acc0[nl] += vaddvq_f32(vaddq_f32(s0, s1));

						float32x4_t t_0 = vmulq_f32(b0, k0);
						float32x4_t t_1 = vmulq_f32(b1, k1);
						t_0 = vfmaq_f32(t_0, b2, k2);
						t_1 = vfmaq_f32(t_1, b3, k3);
						t_0 = vfmaq_f32(t_0, b4, k4);
						t_1 = vfmaq_f32(t_1, b5, k5);
						t_0 = vfmaq_f32(t_0, b6, k6);
						t_1 = vfmaq_f32(t_1, b7, k7);
						acc1[nl] += vaddvq_f32(vaddq_f32(t_0, t_1));
					}
				}

				for (uint32_t nl = 0U; nl < valid; ++nl) {
					float v0 = acc0[nl] * scale;
					float v1 = acc1[nl] * scale;

					sc0[t0 + nl] = v0;
					sc1[t0 + nl] = v1;
					if (v0 > max0) {
						max0 = v0;
					}
					if (v1 > max1) {
						max1 = v1;
					}
				}
			}

			/* Step 2: Softmax for both Q heads. */
			decode_softmax_f32(sc0, seq_len, max0);
			decode_softmax_f32(sc1, seq_len, max1);

			/* Step 3: P @ V reading each 64B V line once for both Q heads. */
			memset(o0, 0, (size_t)hd * sizeof(float));
			memset(o1, 0, (size_t)hd * sizeof(float));

			for (uint32_t blk = 0U; blk < n_v_blocks; ++blk) {
				uint32_t b_start = blk * RKNPU_ATTN_KV_TILE;
				uint32_t b_valid = MIN(RKNPU_ATTN_KV_TILE, seq_len - b_start);
				uint32_t b_kbs = DIV_ROUND_UP(b_valid, ATTN_WEIGHT_K_GROUP);
				const uint16_t *v_blk = v_head +
							(size_t)blk * hd * RKNPU_ATTN_KV_TILE;

				for (uint32_t nb = 0U; nb < v_nb_count; ++nb) {
					float *od0 = o0 + (size_t)nb * ATTN_WEIGHT_N_GROUP;
					float *od1 = o1 + (size_t)nb * ATTN_WEIGHT_N_GROUP;

					for (uint32_t kb = 0U; kb < b_kbs; ++kb) {
						const float *pp0 = sc0 + b_start + (size_t)kb * 32U;
						const float *pp1 = sc1 + b_start + (size_t)kb * 32U;
						float32x4_t p00 = vld1q_f32(pp0 + 0U);
						float32x4_t p01 = vld1q_f32(pp0 + 4U);
						float32x4_t p02 = vld1q_f32(pp0 + 8U);
						float32x4_t p03 = vld1q_f32(pp0 + 12U);
						float32x4_t p04 = vld1q_f32(pp0 + 16U);
						float32x4_t p05 = vld1q_f32(pp0 + 20U);
						float32x4_t p06 = vld1q_f32(pp0 + 24U);
						float32x4_t p07 = vld1q_f32(pp0 + 28U);
						float32x4_t p10 = vld1q_f32(pp1 + 0U);
						float32x4_t p11 = vld1q_f32(pp1 + 4U);
						float32x4_t p12 = vld1q_f32(pp1 + 8U);
						float32x4_t p13 = vld1q_f32(pp1 + 12U);
						float32x4_t p14 = vld1q_f32(pp1 + 16U);
						float32x4_t p15 = vld1q_f32(pp1 + 20U);
						float32x4_t p16 = vld1q_f32(pp1 + 24U);
						float32x4_t p17 = vld1q_f32(pp1 + 28U);
						const uint16_t *vp_base =
							v_blk +
							((size_t)nb * v_kb_per_tile + kb) * 512U;

						for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP;
						     ++nl) {
							const uint16_t *vp =
								vp_base + (size_t)nl * 32U;
							float16x8_t h0 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 0U));
							float16x8_t h1 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 8U));
							float16x8_t h2 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 16U));
							float16x8_t h3 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 24U));

							float32x4_t v0 = vcvt_f32_f16(
								vget_low_f16(h0));
							float32x4_t v1 = vcvt_f32_f16(
								vget_high_f16(h0));
							float32x4_t v2 = vcvt_f32_f16(
								vget_low_f16(h1));
							float32x4_t v3 = vcvt_f32_f16(
								vget_high_f16(h1));
							float32x4_t v4 = vcvt_f32_f16(
								vget_low_f16(h2));
							float32x4_t v5 = vcvt_f32_f16(
								vget_high_f16(h2));
							float32x4_t v6 = vcvt_f32_f16(
								vget_low_f16(h3));
							float32x4_t v7 = vcvt_f32_f16(
								vget_high_f16(h3));

							float32x4_t s0 = vmulq_f32(p00, v0);
							float32x4_t s1 = vmulq_f32(p01, v1);
							s0 = vfmaq_f32(s0, p02, v2);
							s1 = vfmaq_f32(s1, p03, v3);
							s0 = vfmaq_f32(s0, p04, v4);
							s1 = vfmaq_f32(s1, p05, v5);
							s0 = vfmaq_f32(s0, p06, v6);
							s1 = vfmaq_f32(s1, p07, v7);
							od0[nl] += vaddvq_f32(vaddq_f32(s0, s1));

							float32x4_t t_0 = vmulq_f32(p10, v0);
							float32x4_t t_1 = vmulq_f32(p11, v1);
							t_0 = vfmaq_f32(t_0, p12, v2);
							t_1 = vfmaq_f32(t_1, p13, v3);
							t_0 = vfmaq_f32(t_0, p14, v4);
							t_1 = vfmaq_f32(t_1, p15, v5);
							t_0 = vfmaq_f32(t_0, p16, v6);
							t_1 = vfmaq_f32(t_1, p17, v7);
							od1[nl] += vaddvq_f32(vaddq_f32(t_0, t_1));
						}
					}
				}
			}
			continue;
		}
#endif

		/* Generic GQA ratio path. */
		for (uint32_t g = 0U; g < gqa; ++g) {
			uint32_t qh = hi * gqa + g;
			const float *q_ptr = j->q_f32 + (size_t)qh * hd;
			float *sc = ws->cpu_scratch + (size_t)qh * ws->cap_seq;
			float *o_ptr = j->out_f32 + (size_t)qh * hd;
			float max_v = -INFINITY;

			for (uint32_t nb = 0U; nb < n_nb_k; ++nb) {
				uint32_t t0 = nb * ATTN_WEIGHT_N_GROUP;
				uint32_t valid = MIN(ATTN_WEIGHT_N_GROUP, seq_len - t0);
				float acc[16] = { 0 };

				for (uint32_t kb = 0U; kb < k_kb_count; ++kb) {
					const float *qp = q_ptr + (size_t)kb * 32U;
					const uint16_t *k_blk = k_head +
								((size_t)nb * k_kb_count + kb) *
									512U;
#if defined(__aarch64__) && defined(__ARM_NEON)
					float32x4_t a0 = vld1q_f32(qp + 0U);
					float32x4_t a1 = vld1q_f32(qp + 4U);
					float32x4_t a2 = vld1q_f32(qp + 8U);
					float32x4_t a3 = vld1q_f32(qp + 12U);
					float32x4_t a4 = vld1q_f32(qp + 16U);
					float32x4_t a5 = vld1q_f32(qp + 20U);
					float32x4_t a6 = vld1q_f32(qp + 24U);
					float32x4_t a7 = vld1q_f32(qp + 28U);

					for (uint32_t nl = 0U; nl < valid; ++nl) {
						const uint16_t *kp = k_blk + (size_t)nl * 32U;
						float16x8_t h0 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 0U));
						float16x8_t h1 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 8U));
						float16x8_t h2 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 16U));
						float16x8_t h3 = vreinterpretq_f16_u16(
							vld1q_u16(kp + 24U));
						float32x4_t s0 = vmulq_f32(
							a0, vcvt_f32_f16(vget_low_f16(h0)));
						float32x4_t s1 = vmulq_f32(
							a1, vcvt_f32_f16(vget_high_f16(h0)));
						s0 = vfmaq_f32(s0, a2,
							       vcvt_f32_f16(vget_low_f16(h1)));
						s1 = vfmaq_f32(s1, a3,
							       vcvt_f32_f16(vget_high_f16(h1)));
						s0 = vfmaq_f32(s0, a4,
							       vcvt_f32_f16(vget_low_f16(h2)));
						s1 = vfmaq_f32(s1, a5,
							       vcvt_f32_f16(vget_high_f16(h2)));
						s0 = vfmaq_f32(s0, a6,
							       vcvt_f32_f16(vget_low_f16(h3)));
						s1 = vfmaq_f32(s1, a7,
							       vcvt_f32_f16(vget_high_f16(h3)));
						acc[nl] += vaddvq_f32(vaddq_f32(s0, s1));
					}
#else
					for (uint32_t nl = 0U; nl < valid; ++nl) {
						const uint16_t *kp = k_blk + (size_t)nl * 32U;
						float s = 0.0f;

						for (uint32_t kl = 0U; kl < 32U; ++kl) {
							s += qp[kl] * fp16_bits_to_fp32(kp[kl]);
						}
						acc[nl] += s;
					}
#endif
				}

				for (uint32_t nl = 0U; nl < valid; ++nl) {
					float v = acc[nl] * scale;

					sc[t0 + nl] = v;
					if (v > max_v) {
						max_v = v;
					}
				}
			}

			decode_softmax_f32(sc, seq_len, max_v);
			memset(o_ptr, 0, (size_t)hd * sizeof(float));

			for (uint32_t blk = 0U; blk < n_v_blocks; ++blk) {
				uint32_t b_start = blk * RKNPU_ATTN_KV_TILE;
				uint32_t b_valid = MIN(RKNPU_ATTN_KV_TILE, seq_len - b_start);
				uint32_t b_kbs = DIV_ROUND_UP(b_valid, ATTN_WEIGHT_K_GROUP);
				const uint16_t *v_blk = v_head +
							(size_t)blk * hd * RKNPU_ATTN_KV_TILE;

				for (uint32_t nb = 0U; nb < v_nb_count; ++nb) {
					float *od = o_ptr + (size_t)nb * ATTN_WEIGHT_N_GROUP;

					for (uint32_t kb = 0U; kb < b_kbs; ++kb) {
						const float *pp = sc + b_start + (size_t)kb * 32U;
						const uint16_t *vp_base =
							v_blk +
							((size_t)nb * v_kb_per_tile + kb) * 512U;
#if defined(__aarch64__) && defined(__ARM_NEON)
						float32x4_t p0 = vld1q_f32(pp + 0U);
						float32x4_t p1 = vld1q_f32(pp + 4U);
						float32x4_t p2 = vld1q_f32(pp + 8U);
						float32x4_t p3 = vld1q_f32(pp + 12U);
						float32x4_t p4 = vld1q_f32(pp + 16U);
						float32x4_t p5 = vld1q_f32(pp + 20U);
						float32x4_t p6 = vld1q_f32(pp + 24U);
						float32x4_t p7 = vld1q_f32(pp + 28U);

						for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP;
						     ++nl) {
							const uint16_t *vp =
								vp_base + (size_t)nl * 32U;
							float16x8_t h0 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 0U));
							float16x8_t h1 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 8U));
							float16x8_t h2 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 16U));
							float16x8_t h3 = vreinterpretq_f16_u16(
								vld1q_u16(vp + 24U));
							float32x4_t s0 = vmulq_f32(
								p0,
								vcvt_f32_f16(vget_low_f16(h0)));
							float32x4_t s1 = vmulq_f32(
								p1,
								vcvt_f32_f16(vget_high_f16(h0)));
							s0 = vfmaq_f32(
								s0, p2,
								vcvt_f32_f16(vget_low_f16(h1)));
							s1 = vfmaq_f32(
								s1, p3,
								vcvt_f32_f16(vget_high_f16(h1)));
							s0 = vfmaq_f32(
								s0, p4,
								vcvt_f32_f16(vget_low_f16(h2)));
							s1 = vfmaq_f32(
								s1, p5,
								vcvt_f32_f16(vget_high_f16(h2)));
							s0 = vfmaq_f32(
								s0, p6,
								vcvt_f32_f16(vget_low_f16(h3)));
							s1 = vfmaq_f32(
								s1, p7,
								vcvt_f32_f16(vget_high_f16(h3)));
							od[nl] += vaddvq_f32(vaddq_f32(s0, s1));
						}
#else
						for (uint32_t nl = 0U; nl < ATTN_WEIGHT_N_GROUP;
						     ++nl) {
							const uint16_t *vp =
								vp_base + (size_t)nl * 32U;
							float s = 0.0f;

							for (uint32_t kl = 0U; kl < 32U; ++kl) {
								s += pp[kl] *
								     fp16_bits_to_fp32(vp[kl]);
							}
							od[nl] += s;
						}
#endif
					}
				}
			}
		}
	}
}

int rknpu_attn_decode_range_f32(struct rknpu_attn_workspace *ws,
				const struct rknpu_attn_kv *kv,
				uint32_t layer, uint32_t kv_base,
				uint32_t pos,
				const float *q_f32, float *out_f32)
{
	if (!ws || !ws->ready || !kv || !kv->ready || !q_f32 || !out_f32 ||
	    layer >= kv->n_layers || (kv_base % RKNPU_ATTN_KV_TILE) != 0U ||
	    ws->n_kv_heads != kv->n_kv_heads || ws->head_dim != kv->head_dim ||
	    kv_base >= kv->max_seq || pos >= kv->max_seq - kv_base ||
	    pos + 1U > ws->cap_seq || kv_base + pos + 1U > kv->layer_len[layer]) {
		return -EINVAL;
	}

	struct decode_job job = {
		.ws = ws,
		.kv = kv,
		.layer = layer,
		.kv_base = kv_base,
		.seq_len = pos + 1U,
		.q_f32 = q_f32,
		.out_f32 = out_f32,
	};

	attn_par_for(kv->n_kv_heads, (pos + 1U >= 16U) ? 4U : 1U, decode_kv_head_worker, &job);
	g_attn_stats.decode_calls++;
	return 0;
}

int rknpu_attn_decode_f32(struct rknpu_attn_workspace *ws,
			  const struct rknpu_attn_kv *kv,
			  uint32_t layer, uint32_t pos,
			  const float *q_f32, float *out_f32)
{
	return rknpu_attn_decode_range_f32(ws, kv, layer, 0U, pos, q_f32, out_f32);
}

struct decode_batch_job {
	struct rknpu_attn_workspace *ws;
	const struct rknpu_attn_kv *kv;
	uint32_t layer;
	uint32_t kv_base;
	uint32_t pos;
	uint32_t m;
	const float *q_f32;
	uint32_t ldq;
	float *out_f32;
	uint32_t ldo;
};

static void decode_batch_kv_head_worker(void *arg, uint32_t h_start, uint32_t h_end)
{
	const struct decode_batch_job *bj = (const struct decode_batch_job *)arg;

	for (uint32_t t = 0U; t < bj->m; ++t) {
		struct decode_job dj = {
			.ws = bj->ws,
			.kv = bj->kv,
			.layer = bj->layer,
			.kv_base = bj->kv_base,
			.seq_len = bj->pos + t + 1U,
			.q_f32 = bj->q_f32 + (size_t)t * bj->ldq,
			.out_f32 = bj->out_f32 + (size_t)t * bj->ldo,
		};

		decode_kv_head_worker(&dj, h_start, h_end);
	}
}

int rknpu_attn_decode_batch_range_f32(struct rknpu_attn_workspace *ws,
				      const struct rknpu_attn_kv *kv,
				      uint32_t layer, uint32_t kv_base,
				      uint32_t pos, uint32_t m,
				      const float *q_f32, uint32_t ldq,
				      float *out_f32, uint32_t ldo)
{
	if (!ws || !ws->ready || !kv || !kv->ready || !q_f32 || !out_f32 ||
	    layer >= kv->n_layers || m == 0U ||
	    (kv_base % RKNPU_ATTN_KV_TILE) != 0U ||
	    ws->n_kv_heads != kv->n_kv_heads || ws->head_dim != kv->head_dim ||
	    kv_base > kv->max_seq || pos > kv->max_seq - kv_base ||
	    m > kv->max_seq - kv_base - pos || pos + m > ws->cap_seq ||
	    kv_base + pos + m > kv->layer_len[layer]) {
		return -EINVAL;
	}

	uint32_t q_dim = ws->n_heads * ws->head_dim;

	if (ldq == 0U) {
		ldq = q_dim;
	}
	if (ldo == 0U) {
		ldo = q_dim;
	}
	if (ldq < q_dim || ldo < q_dim) {
		return -EINVAL;
	}

	struct decode_batch_job job = {
		.ws = ws,
		.kv = kv,
		.layer = layer,
		.kv_base = kv_base,
		.pos = pos,
		.m = m,
		.q_f32 = q_f32,
		.ldq = ldq,
		.out_f32 = out_f32,
		.ldo = ldo,
	};

	attn_par_for(kv->n_kv_heads, 4U, decode_batch_kv_head_worker, &job);
	g_attn_stats.decode_calls += m;
	return 0;
}

int rknpu_attn_decode_batch_f32(struct rknpu_attn_workspace *ws,
				const struct rknpu_attn_kv *kv,
				uint32_t layer, uint32_t pos, uint32_t m,
				const float *q_f32, uint32_t ldq,
				float *out_f32, uint32_t ldo)
{
	return rknpu_attn_decode_batch_range_f32(ws, kv, layer, 0U, pos, m,
						 q_f32, ldq, out_f32, ldo);
}

int rknpu_attn_kv_append_decode_heads_range_f32(struct rknpu_attn_workspace *ws,
						struct rknpu_attn_kv *kv,
						uint32_t layer, uint32_t kv_base,
						uint32_t rel_pos,
						uint32_t h_start, uint32_t h_end,
						const float *q_f32, const float *k_f32,
						const float *v_f32, float *out_f32)
{
	if (!ws || !ws->ready || !kv || !kv->ready || !q_f32 || !k_f32 || !v_f32 || !out_f32 ||
	    layer >= kv->n_layers || (kv_base % RKNPU_ATTN_KV_TILE) != 0U ||
	    kv_base >= kv->max_seq || rel_pos >= kv->max_seq - kv_base ||
	    h_end > kv->n_kv_heads) {
		return -EINVAL;
	}
	if (h_start >= h_end) {
		return 0;
	}

	uint32_t phys_pos = kv_base + rel_pos;
	struct kv_append_job aj = {
		.kv = kv,
		.layer = layer,
		.pos = phys_pos,
		.m = 1U,
		.k_f32 = k_f32,
		.ldk = kv->n_kv_heads * kv->head_dim,
		.v_f32 = v_f32,
		.ldv = kv->n_kv_heads * kv->head_dim,
		.zero_tail_pad = ((phys_pos % ATTN_WEIGHT_K_GROUP) == 0U),
	};

	kv_append_head_worker(&aj, h_start, h_end);

	struct decode_job dj = {
		.ws = ws,
		.kv = kv,
		.layer = layer,
		.kv_base = kv_base,
		.seq_len = rel_pos + 1U,
		.q_f32 = q_f32,
		.out_f32 = out_f32,
	};

	decode_kv_head_worker(&dj, h_start, h_end);
	return 0;
}

int rknpu_attn_kv_append_decode_heads_f32(struct rknpu_attn_workspace *ws,
					  struct rknpu_attn_kv *kv,
					  uint32_t layer, uint32_t pos,
					  uint32_t h_start, uint32_t h_end,
					  const float *q_f32, const float *k_f32,
					  const float *v_f32, float *out_f32)
{
	return rknpu_attn_kv_append_decode_heads_range_f32(ws, kv, layer, 0U, pos,
							   h_start, h_end,
							   q_f32, k_f32, v_f32, out_f32);
}

void rknpu_attn_kv_commit_len(struct rknpu_attn_kv *kv, uint32_t layer,
			      uint32_t pos, uint32_t end_pos)
{
	if (!kv || !kv->ready || layer >= kv->n_layers) {
		return;
	}
	if (kv->layer_clean_len[layer] > pos) {
		kv->layer_clean_len[layer] = pos;
	}
	if (end_pos > kv->layer_len[layer]) {
		kv->layer_len[layer] = end_pos;
	}
	if (end_pos > kv->len) {
		kv->len = end_pos;
	}
	g_attn_stats.decode_calls++;
}

void rknpu_attn_get_stats(struct rknpu_attn_stats *out)
{
	if (out) {
		*out = g_attn_stats;
	}
}

void rknpu_attn_reset_stats(void)
{
	memset(&g_attn_stats, 0, sizeof(g_attn_stats));
}

/* ============================================================================
 * Hardware Self-Test (M in {1, 34, 64} x past in {0, 64, 256}, 1-core & 3-core)
 * ============================================================================ */

static inline uint32_t st_xorshift32(uint32_t *state)
{
	uint32_t x = *state;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static void st_fill_matrix(float *buf, size_t count, uint32_t seed, float amp)
{
	uint32_t s = seed;

	for (size_t i = 0U; i < count; ++i) {
		int32_t v = (int32_t)(st_xorshift32(&s) & 0xFFFFU) - 32768;

		buf[i] = ((float)v / 32768.0f) * amp;
	}
}

/* Exact CPU FP32 causal GQA reference compared directly against candidate output. */
static void st_compare_against_cpu_ref(const float *q_f32, const float *k_f32, const float *v_f32,
				       const float *cand_f32, uint32_t n_heads,
				       uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos,
				       uint32_t m, float *scores_tmp, float *max_abs_out,
				       double *cos_sim_out)
{
	const uint32_t gqa = n_heads / n_kv_heads;
	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	const float scale = 1.0f / sqrtf((float)head_dim);
	float ref_vec[ATTN_ST_HEAD_DIM];
	float max_abs = 0.0f;
	double dot_ab = 0.0;
	double norm_a = 0.0;
	double norm_b = 0.0;

	for (uint32_t t = 0U; t < m; ++t) {
		uint32_t vis_len = pos + t + 1U;

		for (uint32_t qh = 0U; qh < n_heads; ++qh) {
			uint32_t kvh = qh / gqa;
			const float *qp = q_f32 + (size_t)t * q_dim + (size_t)qh * head_dim;
			const float *cp = cand_f32 + (size_t)t * q_dim + (size_t)qh * head_dim;
			float mx = -INFINITY;

			for (uint32_t s = 0U; s < vis_len; ++s) {
				const float *kp = k_f32 + (size_t)s * kv_dim +
						  (size_t)kvh * head_dim;
				float acc = 0.0f;

				for (uint32_t d = 0U; d < head_dim; ++d) {
					acc += qp[d] * kp[d];
				}
				acc *= scale;
				scores_tmp[s] = acc;
				if (acc > mx) {
					mx = acc;
				}
			}

			float denom = 0.0f;

			for (uint32_t s = 0U; s < vis_len; ++s) {
				float e = expf(scores_tmp[s] - mx);

				scores_tmp[s] = e;
				denom += e;
			}
			float inv = 1.0f / denom;

			for (uint32_t d = 0U; d < head_dim; ++d) {
				ref_vec[d] = 0.0f;
			}
			for (uint32_t s = 0U; s < vis_len; ++s) {
				float p = scores_tmp[s] * inv;
				const float *vp = v_f32 + (size_t)s * kv_dim +
						  (size_t)kvh * head_dim;

				for (uint32_t d = 0U; d < head_dim; ++d) {
					ref_vec[d] += p * vp[d];
				}
			}

			for (uint32_t d = 0U; d < head_dim; ++d) {
				float diff = fabsf(cp[d] - ref_vec[d]);

				if (diff > max_abs) {
					max_abs = diff;
				}
				dot_ab += (double)cp[d] * (double)ref_vec[d];
				norm_a += (double)cp[d] * (double)cp[d];
				norm_b += (double)ref_vec[d] * (double)ref_vec[d];
			}
		}
	}

	*max_abs_out = max_abs;
	*cos_sim_out = (norm_a > 0.0 && norm_b > 0.0) ? (dot_ab / sqrt(norm_a * norm_b)) : 0.0;
}

int rknpu_attn_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	int err = rknpu_device_init();

	if (err != 0) {
		printk("[rknpu_attn] selftest: device init failed (%d)\n", err);
		return err;
	}

	k_mutex_lock(&attn_selftest_lock, K_FOREVER);

	size_t kv_sz = rknpu_attn_kv_bytes(1U, ATTN_ST_N_KV_HEADS, ATTN_ST_HEAD_DIM,
					   ATTN_ST_MAX_SEQ);
	size_t ws_sz = rknpu_attn_workspace_bytes(ATTN_ST_N_HEADS, ATTN_ST_N_KV_HEADS,
						  ATTN_ST_HEAD_DIM, ATTN_ST_MAX_SEQ,
						  ATTN_ST_MAX_M);
	size_t k_f32_sz = ROUND_UP((size_t)ATTN_ST_MAX_SEQ * ATTN_ST_N_KV_HEADS *
				   ATTN_ST_HEAD_DIM * sizeof(float),
				   RKNPU_ATTN_CACHE_LINE);
	size_t v_f32_sz = k_f32_sz;
	size_t q_f32_sz = ROUND_UP((size_t)ATTN_ST_MAX_M * ATTN_ST_N_HEADS *
				   ATTN_ST_HEAD_DIM * sizeof(float),
				   RKNPU_ATTN_CACHE_LINE);
	size_t out_f32_sz = q_f32_sz;
	size_t scr_f32_sz = ROUND_UP((size_t)ATTN_ST_MAX_SEQ * sizeof(float),
				     RKNPU_ATTN_CACHE_LINE);

	if (kv_sz == 0U || ws_sz == 0U ||
	    kv_sz + ws_sz + k_f32_sz + v_f32_sz + q_f32_sz + out_f32_sz + scr_f32_sz >
		    sizeof(attn_st_pool)) {
		printk("[rknpu_attn] selftest: static pool too small\n");
		err = -ENOMEM;
		goto out_unlock;
	}

	size_t off = 0U;
	uint8_t *kv_buf = attn_st_pool + off;
	off += kv_sz;
	uint8_t *ws_buf = attn_st_pool + off;
	off += ws_sz;
	float *k_f32 = (float *)(attn_st_pool + off);
	off += k_f32_sz;
	float *v_f32 = (float *)(attn_st_pool + off);
	off += v_f32_sz;
	float *q_f32 = (float *)(attn_st_pool + off);
	off += q_f32_sz;
	float *out_cand = (float *)(attn_st_pool + off);
	off += out_f32_sz;
	float *scores_tmp = (float *)(attn_st_pool + off);

	struct rknpu_attn_kv kv;
	struct rknpu_attn_workspace ws;

	err = rknpu_attn_kv_init(&kv, kv_buf, kv_sz, 1U, ATTN_ST_N_KV_HEADS,
				 ATTN_ST_HEAD_DIM, ATTN_ST_MAX_SEQ);
	if (err != 0) {
		printk("[rknpu_attn] selftest: kv_init failed (%d)\n", err);
		goto out_unlock;
	}

	err = rknpu_attn_workspace_init(&ws, ws_buf, ws_sz, ATTN_ST_N_HEADS, ATTN_ST_N_KV_HEADS,
					ATTN_ST_HEAD_DIM, ATTN_ST_MAX_SEQ, ATTN_ST_MAX_M);
	if (err != 0) {
		printk("[rknpu_attn] selftest: workspace_init failed (%d)\n", err);
		goto out_unlock;
	}

	st_fill_matrix(k_f32, (size_t)ATTN_ST_MAX_SEQ * ATTN_ST_N_KV_HEADS * ATTN_ST_HEAD_DIM,
		       0x13579BDFU, 1.5f);
	st_fill_matrix(v_f32, (size_t)ATTN_ST_MAX_SEQ * ATTN_ST_N_KV_HEADS * ATTN_ST_HEAD_DIM,
		       0x2468ACE1U, 1.0f);
	st_fill_matrix(q_f32, (size_t)ATTN_ST_MAX_M * ATTN_ST_N_HEADS * ATTN_ST_HEAD_DIM,
		       0xDEADBEEFU, 1.5f);

	uint32_t req_mask = (core_mask != 0U) ? core_mask : rknpu_active_core_mask();
	uint32_t masks[2] = { RKNPU_CORE_MASK_0, req_mask };
	uint32_t n_masks = (req_mask == RKNPU_CORE_MASK_0) ? 1U : 2U;
	static const uint32_t past_cases[3] = { 0U, 64U, 256U };
	static const uint32_t m_cases[3] = { 1U, 34U, 64U };
	const uint32_t kv_dim = ATTN_ST_N_KV_HEADS * ATTN_ST_HEAD_DIM;

	printk("[rknpu_attn] selftest: H=%u KV=%u D=%u (kv=%u KiB, ws=%u KiB)\n",
	       ATTN_ST_N_HEADS, ATTN_ST_N_KV_HEADS, ATTN_ST_HEAD_DIM,
	       (unsigned int)(kv_sz >> 10), (unsigned int)(ws_sz >> 10));

	for (uint32_t mi = 0U; mi < n_masks; ++mi) {
		uint32_t cmask = masks[mi];

		for (uint32_t pi = 0U; pi < ARRAY_SIZE(past_cases); ++pi) {
			uint32_t past = past_cases[pi];

			for (uint32_t ki = 0U; ki < ARRAY_SIZE(m_cases); ++ki) {
				uint32_t m = m_cases[ki];
				uint32_t total_seq = past + m;

				rknpu_attn_kv_reset(&kv);
				if (past > 0U) {
					err = rknpu_attn_kv_append_f32(&kv, 0U, 0U, past,
								       k_f32, v_f32);
					if (err != 0) {
						printk("[rknpu_attn] selftest: append past=%u failed (%d)\n",
						       past, err);
						goto out_unlock;
					}
				}
				err = rknpu_attn_kv_append_f32(&kv, 0U, past, m,
							       k_f32 + (size_t)past * kv_dim,
							       v_f32 + (size_t)past * kv_dim);
				if (err != 0) {
					printk("[rknpu_attn] selftest: append m=%u failed (%d)\n",
					       m, err);
					goto out_unlock;
				}

				uint64_t t0 = k_cycle_get_64();

				err = rknpu_attn_prefill_f32(&ws, &kv, 0U, past, m, q_f32, 0U,
							     out_cand, 0U, cmask, submit_flags);
				uint64_t dt_us = k_cyc_to_us_floor64(k_cycle_get_64() - t0);

				if (err != 0) {
					printk("[rknpu_attn] selftest: prefill mask=0x%x past=%u M=%u failed (%d)\n",
					       cmask, past, m, err);
					goto out_unlock;
				}

				float max_abs = 0.0f;
				double cos_sim = 0.0;

				st_compare_against_cpu_ref(q_f32, k_f32, v_f32, out_cand,
							   ATTN_ST_N_HEADS, ATTN_ST_N_KV_HEADS,
							   ATTN_ST_HEAD_DIM, past, m, scores_tmp,
							   &max_abs, &cos_sim);

				bool ok = (max_abs < 5e-3f) && (cos_sim > 0.9999);

				printk("[rknpu_attn] prefill mask=0x%x past=%u M=%u seq=%u: "
				       "max_abs=%.6f cos=%.6f (%llu us) %s\n",
				       cmask, past, m, total_seq, (double)max_abs, cos_sim,
				       (unsigned long long)dt_us, ok ? "PASS" : "FAIL");
				if (!ok) {
					err = -EIO;
					goto out_unlock;
				}
			}
		}
	}

	/* Verify KV rollback (truncate) + re-append + NPU prefill parity. */
	rknpu_attn_kv_reset(&kv);
	err = rknpu_attn_kv_append_f32(&kv, 0U, 0U, 300U, k_f32, v_f32);
	if (err == 0) {
		err = rknpu_attn_kv_truncate(&kv, 250U);
	}
	if (err == 0) {
		err = rknpu_attn_kv_append_f32(&kv, 0U, 250U, 34U,
					       k_f32 + (size_t)250U * kv_dim,
					       v_f32 + (size_t)250U * kv_dim);
	}
	if (err == 0) {
		err = rknpu_attn_prefill_f32(&ws, &kv, 0U, 250U, 34U, q_f32, 0U, out_cand, 0U,
					     req_mask, submit_flags);
	}
	if (err != 0) {
		printk("[rknpu_attn] selftest: truncate rollback failed (%d)\n", err);
		goto out_unlock;
	} else {
		float max_abs = 0.0f;
		double cos_sim = 0.0;

		st_compare_against_cpu_ref(q_f32, k_f32, v_f32, out_cand, ATTN_ST_N_HEADS,
					   ATTN_ST_N_KV_HEADS, ATTN_ST_HEAD_DIM, 250U, 34U,
					   scores_tmp, &max_abs, &cos_sim);
		bool ok = (max_abs < 5e-3f) && (cos_sim > 0.9999);

		printk("[rknpu_attn] truncate 300->250+34: max_abs=%.6f cos=%.6f %s\n",
		       (double)max_abs, cos_sim, ok ? "PASS" : "FAIL");
		if (!ok) {
			err = -EIO;
			goto out_unlock;
		}
	}

	/* Verify 4xA76 NEON FP16-KV decode attention at multiple sequence lengths. */
	rknpu_attn_kv_reset(&kv);
	err = rknpu_attn_kv_append_f32(&kv, 0U, 0U, ATTN_ST_MAX_SEQ, k_f32, v_f32);
	if (err != 0) {
		printk("[rknpu_attn] selftest: decode KV append failed (%d)\n", err);
		goto out_unlock;
	}

	static const uint32_t dec_positions[4] = { 0U, 63U, 255U, 319U };

	for (uint32_t di = 0U; di < ARRAY_SIZE(dec_positions); ++di) {
		uint32_t dpos = dec_positions[di];
		uint64_t t0 = k_cycle_get_64();

		err = rknpu_attn_decode_f32(&ws, &kv, 0U, dpos, q_f32, out_cand);
		uint64_t dt_us = k_cyc_to_us_floor64(k_cycle_get_64() - t0);

		if (err != 0) {
			printk("[rknpu_attn] selftest: decode pos=%u failed (%d)\n", dpos, err);
			goto out_unlock;
		}

		float max_abs = 0.0f;
		double cos_sim = 0.0;

		st_compare_against_cpu_ref(q_f32, k_f32, v_f32, out_cand, ATTN_ST_N_HEADS,
					   ATTN_ST_N_KV_HEADS, ATTN_ST_HEAD_DIM, dpos, 1U,
					   scores_tmp, &max_abs, &cos_sim);
		bool ok = (max_abs < 5e-3f) && (cos_sim > 0.9999);

		printk("[rknpu_attn] decode pos=%u: max_abs=%.6f cos=%.6f (%llu us) %s\n",
		       dpos, (double)max_abs, cos_sim, (unsigned long long)dt_us,
		       ok ? "PASS" : "FAIL");
		if (!ok) {
			err = -EIO;
			goto out_unlock;
		}
	}

	printk("[rknpu_attn] selftest: ALL PASS\n");
	err = 0;

out_unlock:
	k_mutex_unlock(&attn_selftest_lock);
	return err;
}
