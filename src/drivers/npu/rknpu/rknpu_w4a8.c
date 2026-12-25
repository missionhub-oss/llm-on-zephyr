/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_w4a8.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <zephyr/cache.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "rknpu_device.h"
#include "rknpu_trace.h"
#include "rknpu_regs.h"

extern void llm_parallel_for(uint32_t count, uint32_t max_threads,
			     void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
	__attribute__((weak));

extern void quantize_x_q8_0_arm64(const float *x, int8_t *xq, float *xs, uint64_t K)
	__attribute__((weak));

extern void matmul_q8_0_v2_range_arm64(const void *W, const int8_t *xq, const float *xs,
				       float *out, uint64_t K, uint64_t r0, uint64_t r1)
	__attribute__((weak));

#define W4A8_CACHE_LINE          64U
#define W4A8_CBUF_BANKS          12U
#define W4A8_CBUF_BANK_BYTES     32768U
#define W4A8_REGCMD_BODY_QWORDS  108U
#define W4A8_REGCMD_QWORDS       (W4A8_REGCMD_BODY_QWORDS + RKNPU_PC_TAIL_COUNT)
#define W4A8_REGCMD_SLOT_BYTES   (W4A8_REGCMD_QWORDS * sizeof(uint64_t))
#define W4A8_N_BLOCK             64U
#define W4A8_K_BLOCK             32U
#define W4A8_N_TILE_DEFAULT      RKNPU_W4A8_N_TILE_MAX
#define W4A8_MAX_M_LOGICAL_CHUNK 64U
#define W4A8_MAX_WAVES           32U
#define W4A8_MAX_TASKS_TOTAL     1024U
#define W4A8_MAX_K_CANDIDATES    8U
#define W4A8_DPU_MIN_SYNC        256U
#define W4A8_MAX_WORKER_SLOTS    8U
#define W4A8_PACK_INVQ_CAP       16384U
#define W4A8_SPLIT_HALF_MIN_N    65536U
#define W4A8_RMSNORM_STACK_MAX   1024U

/* Workspace slice budgets for standard 16 MiB attachment (scaled down if smaller). */
#define W4A8_WS_REGCMD_MAX_BYTES (W4A8_MAX_TASKS_TOTAL * W4A8_REGCMD_SLOT_BYTES)
#define W4A8_WS_FEAT_MAX_BYTES   (1024U * 1024U)
#define W4A8_WS_META_BYTES       (64U * 1024U)
#define W4A8_WS_SCRATCH_MAX      (4U * 1024U * 1024U)
#define W4A8_DPU_PART_PER_CORE   (128U * 1024U)
#define W4A8_DPU_TMP_OFFSET      (384U * 1024U)
#define W4A8_DPU_TMP_PER_CORE    (64U * 1024U)
#define W4A8_DPU_OUT_OFFSET      (640U * 1024U)
#define W4A8_DPU_MIN_PART_BYTES  (1024U * 1024U)
#define W4A8_DPU_DYN_PATCH_CAP   128U

struct w4a8_workspace {
	uint8_t  *base;
	size_t    total_bytes;
	uint64_t *regcmd;
	uint32_t  regcmd_phys;
	uint32_t  max_tasks;
	uint8_t  *feat;
	uint32_t  feat_phys;
	size_t    feat_bytes;
	float    *a_scale;
	float    *a_inv;
	float    *ffn_scale;
	float    *ffn_inv;
	uint8_t  *q8_act_buf;
	size_t    q8_act_bytes;
	/* Read-only on CPU (cleaned+invalidated once on attach); NPU WDMA target only. */
	int16_t  *partial;
	uint32_t  partial_phys;
	size_t    partial_bytes;
	/* Strictly above partial + partial_bytes; CPU-written FFN middle & FP16 scores. */
	uint8_t  *cpu_scratch;
	size_t    cpu_scratch_bytes;
};

static struct w4a8_workspace g_ws;
static K_MUTEX_DEFINE(w4a8_lock);
static K_MUTEX_DEFINE(w4a8_selftest_lock);
static K_MUTEX_DEFINE(w4a8_pack_scratch_lock);

static float g_pack_inv_q[W4A8_PACK_INVQ_CAP];
static struct rknpu_w4a8_cert_stats g_cert_stats;
static struct rknpu_dpu_row_patch g_w4_dyn_patches[W4A8_DPU_DYN_PATCH_CAP];

/* Self-contained 8 MiB static pool for Qwen3-0.6B M=34 parity and certified selftests. */
static uint8_t w4a8_st_pool[8U * 1024U * 1024U] __aligned(W4A8_CACHE_LINE);

static inline void w4a8_par_for(uint32_t count, uint32_t max_threads,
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

static inline bool range_to_phys32(const void *ptr, uint64_t bytes, uint32_t *phys_out)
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

static inline uint32_t popcount3(uint32_t mask)
{
	return ((mask & 1U) ? 1U : 0U) + ((mask & 2U) ? 1U : 0U) + ((mask & 4U) ? 1U : 0U);
}

static inline uint32_t m_bucket_size(uint32_t b)
{
	return (b == 7U) ? 3U : (1U << b);
}

static inline int m_bucket_idx(uint32_t m_chunk)
{
	if (m_chunk == 3U) {
		return 7;
	}
	if (m_chunk == 0U || m_chunk > W4A8_MAX_M_LOGICAL_CHUNK ||
	    (m_chunk & (m_chunk - 1U)) != 0U) {
		return -1;
	}
	return __builtin_ctz(m_chunk);
}

static inline uint32_t round_down_pow2_u32(uint32_t v)
{
	if (v == 0U) {
		return 0U;
	}
	return 1U << (31U - (uint32_t)__builtin_clz(v));
}

static uint32_t effective_core_mask(uint32_t requested, uint32_t avail, uint32_t work_units)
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

static inline float fp16_bits_to_f32(uint16_t bits)
{
	__fp16 h;

	memcpy(&h, &bits, sizeof(h));
	return (float)h;
}

static inline uint16_t f32_to_fp16_bits(float v)
{
	__fp16 h = (__fp16)v;
	uint16_t bits;

	memcpy(&bits, &h, sizeof(bits));
	return bits;
}

/* Round a non-negative double upward to the smallest binary16 >= v (+inf if > 65504 or NaN). */
static inline uint16_t round_up_f16(double v)
{
	if (isnan(v) || isinf(v) || v > 65504.0) {
		return 0x7c00U;
	}
	if (v <= 0.0) {
		return 0U;
	}
	__fp16 h = (__fp16)v;
	uint16_t bits;

	memcpy(&bits, &h, sizeof(bits));
	if ((double)h < v && bits < 0x7c00U) {
		bits++;
	}
	return bits;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline int8x16_t neon_quant16_f32_s8(const float *p, float inv_scale)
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

static inline void neon_pack16_nibbles(uint8x16_t nibbles, uint8_t *dst)
{
	uint8x8_t even = vget_low_u8(vuzp1q_u8(nibbles, nibbles));
	uint8x8_t odd = vget_low_u8(vuzp2q_u8(nibbles, nibbles));

	vst1_u8(dst, vorr_u8(vshl_n_u8(even, 4), odd));
}

/* 2-step Newton-Raphson reciprocal for d >= 1.0f (full 23-bit IEEE FP32 accuracy). */
static inline float32x4_t neon_rcp_nr2(float32x4_t d)
{
	float32x4_t inv = vrecpeq_f32(d);

	inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
	inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
	return inv;
}

/* Register-direct degree-7 FP32 SwiGLU with 2-NR reciprocal (no stack bounce). */
static inline uint32x4_t neon_swiglu16_regs(float32x4_t g0, float32x4_t g1,
					    float32x4_t g2, float32x4_t g3,
					    float32x4_t u0, float32x4_t u1,
					    float32x4_t u2, float32x4_t u3,
					    float *out, bool collect_max)
{
	float32x4_t c_min = vdupq_n_f32(-80.0f);
	float32x4_t c_max = vdupq_n_f32(80.0f);
	float32x4_t c_half = vdupq_n_f32(0.5f);
	float32x4_t c_one = vdupq_n_f32(1.0f);
	float32x4_t c_nzero = vdupq_n_f32(-0.0f);

	float32x4_t x0 = vmaxq_f32(c_min, vminq_f32(c_max, vnegq_f32(g0)));
	float32x4_t x1 = vmaxq_f32(c_min, vminq_f32(c_max, vnegq_f32(g1)));
	float32x4_t x2 = vmaxq_f32(c_min, vminq_f32(c_max, vnegq_f32(g2)));
	float32x4_t x3 = vmaxq_f32(c_min, vminq_f32(c_max, vnegq_f32(g3)));

	float32x4_t n0 = vrndmq_f32(vfmaq_n_f32(c_half, x0, 1.4426950408889634f));
	float32x4_t n1 = vrndmq_f32(vfmaq_n_f32(c_half, x1, 1.4426950408889634f));
	float32x4_t n2 = vrndmq_f32(vfmaq_n_f32(c_half, x2, 1.4426950408889634f));
	float32x4_t n3 = vrndmq_f32(vfmaq_n_f32(c_half, x3, 1.4426950408889634f));

	float32x4_t r0 = vfmsq_n_f32(vfmsq_n_f32(x0, n0, 0.693145751953125f),
				     n0, 1.428606765330187e-6f);
	float32x4_t r1 = vfmsq_n_f32(vfmsq_n_f32(x1, n1, 0.693145751953125f),
				     n1, 1.428606765330187e-6f);
	float32x4_t r2 = vfmsq_n_f32(vfmsq_n_f32(x2, n2, 0.693145751953125f),
				     n2, 1.428606765330187e-6f);
	float32x4_t r3 = vfmsq_n_f32(vfmsq_n_f32(x3, n3, 0.693145751953125f),
				     n3, 1.428606765330187e-6f);

	float32x4_t p0 = vdupq_n_f32(1.0f / 5040.0f);
	float32x4_t p1 = p0, p2 = p0, p3 = p0;

#define HORNER_STEP(coeff) do { \
	float32x4_t _c = vdupq_n_f32((coeff)); \
	p0 = vfmaq_f32(_c, p0, r0); \
	p1 = vfmaq_f32(_c, p1, r1); \
	p2 = vfmaq_f32(_c, p2, r2); \
	p3 = vfmaq_f32(_c, p3, r3); \
} while (0)
	HORNER_STEP(1.0f / 720.0f);
	HORNER_STEP(1.0f / 120.0f);
	HORNER_STEP(1.0f / 24.0f);
	HORNER_STEP(1.0f / 6.0f);
	HORNER_STEP(0.5f);
	HORNER_STEP(1.0f);
	HORNER_STEP(1.0f);
#undef HORNER_STEP

	int32x4_t bias = vdupq_n_s32(127);
	float32x4_t d0 = vaddq_f32(c_one, vmulq_f32(p0,
		vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n0), bias), 23))));
	float32x4_t d1 = vaddq_f32(c_one, vmulq_f32(p1,
		vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n1), bias), 23))));
	float32x4_t d2 = vaddq_f32(c_one, vmulq_f32(p2,
		vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n2), bias), 23))));
	float32x4_t d3 = vaddq_f32(c_one, vmulq_f32(p3,
		vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n3), bias), 23))));

	float32x4_t y0 = vmulq_f32(vbslq_f32(vcltq_f32(g0, c_min), c_nzero,
					     vmulq_f32(g0, neon_rcp_nr2(d0))), u0);
	float32x4_t y1 = vmulq_f32(vbslq_f32(vcltq_f32(g1, c_min), c_nzero,
					     vmulq_f32(g1, neon_rcp_nr2(d1))), u1);
	float32x4_t y2 = vmulq_f32(vbslq_f32(vcltq_f32(g2, c_min), c_nzero,
					     vmulq_f32(g2, neon_rcp_nr2(d2))), u2);
	float32x4_t y3 = vmulq_f32(vbslq_f32(vcltq_f32(g3, c_min), c_nzero,
					     vmulq_f32(g3, neon_rcp_nr2(d3))), u3);

	vst1q_f32(out, y0);
	vst1q_f32(out + 4, y1);
	vst1q_f32(out + 8, y2);
	vst1q_f32(out + 12, y3);

	if (!collect_max) {
		return vdupq_n_u32(0U);
	}
	uint32x4_t absmask = vdupq_n_u32(0x7fffffffU);
	uint32x4_t m01 = vmaxq_u32(vandq_u32(vreinterpretq_u32_f32(y0), absmask),
				   vandq_u32(vreinterpretq_u32_f32(y1), absmask));
	uint32x4_t m23 = vmaxq_u32(vandq_u32(vreinterpretq_u32_f32(y2), absmask),
				   vandq_u32(vreinterpretq_u32_f32(y3), absmask));
	return vmaxq_u32(m01, m23);
}
#endif

/*
 * Emit exact 112-qword (108 body + 4 PC tail) native INT4xINT4->INT16 register
 * command matching upstream rk_npu_i4_regs.cpp (I4InputLayout::Native).
 * Enforces m_hw in [1, 128], k in [32, 2048] (k % 32 == 0), n in [64, 8128] (n % 64 == 0).
 */
static int build_i4_native_regcmd(uint64_t *dst, uint32_t m_hw, uint32_t k, uint32_t n,
				  uint32_t a_phys, uint32_t b_phys, uint32_t c_phys,
				  uint32_t next_addr, uint32_t next_qwords)
{
	if (m_hw < 1U || m_hw > 128U || k < 32U || k > RKNPU_W4A8_K_TILE_MAX || (k % 32U) != 0U ||
	    n < 64U || n > RKNPU_W4A8_N_TILE_MAX || (n % 64U) != 0U ||
	    ((a_phys | b_phys | c_phys) & 0xfU) != 0U) {
		return -EINVAL;
	}

	uint32_t width = m_hw;
	uint32_t height = 1U;
	uint32_t grains = 2U;
	uint32_t banks = MAX(1U, DIV_ROUND_UP((m_hw * k) / 2U, W4A8_CBUF_BANK_BYTES));
	uint32_t cbuf = ((W4A8_CBUF_BANKS - banks) << 4) | banks;
	uint32_t cbuf_entries = m_hw * DIV_ROUND_UP(k, 128U);
	uint32_t dma_con2 = (uint32_t)(-(int32_t)(3U * m_hw)) & 0x0fffffffU;
	uint32_t idx = 0U;

	/* CNA preamble and configuration (53 writes including DPU S_POINTER). */
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0x00000360U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, 0x0000000eU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, 0x00000360U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, grains << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, 9U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, (width << 16) | height);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, ((k - 1U) << 16) | k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, width);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_hw);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, (k * n) / 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, k / 2U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE2, 0x01010000U | n);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON1, cbuf_entries);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON0, 0x0000000bU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON1, 0x00010000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON2, 0x00010000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON3, 0x00010000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON4, 0x00010000U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON1, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON0, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FEATURE_DATA_ADDR, a_phys);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_CON2, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON0, 0x000f000fU);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, 4U * m_hw);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, dma_con2);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE0, (width << 16) | height);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_FC_DATA_SIZE1, k);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_ADDR0, b_phys);
	for (uint32_t i = 0U; i < CNA_DCOMP_AMOUNT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_AMOUNT_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CVT_CON5, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_PAD_CON1, 0U);

	/* CORE INT4 MAC array (5 writes). */
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, 0x00000601U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0,
			       ((height - 1U) << 16) | (width - 1U));
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	/* DPU INT4->INT16 native output writer [N/8, m_hw, 8] (50 writes). */
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, 0x000001e4U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, 0x38000006U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, c_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 16U * m_hw);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, m_hw - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_CH, ((n - 1U) << 16) | (n - 1U));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_CFG, 0x00000053U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_CFG, 0x000007feU);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BS_OW_OP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_0, n - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, m_hw - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_CFG, 0x00000053U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_ALU_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_MUL_CFG, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_BN_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CFG, 0x00000383U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_RELUX_CMP, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_OFFSET, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SCALE, 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OUT_CVT_SHIFT, 0U);
	for (uint32_t i = 0U; i < DPU_EW_OP_VALUE_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_EW_OP_VALUE_BASE + 4U * i, 0U);
	}
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 128U * m_hw);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	if (idx != W4A8_REGCMD_BODY_QWORDS) {
		return -EFAULT;
	}
	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return 0;
}

size_t rknpu_w4a8_packed_bytes(uint32_t k, uint32_t n)
{
	if (k < W4A8_K_BLOCK || (k % W4A8_K_BLOCK) != 0U ||
	    n < W4A8_N_BLOCK || (n % W4A8_N_BLOCK) != 0U) {
		return 0U;
	}
	uint64_t w_bytes = ROUND_UP(((uint64_t)k * (uint64_t)n) / 2ULL, W4A8_CACHE_LINE);
	uint64_t s_bytes = ROUND_UP((uint64_t)n * sizeof(float), W4A8_CACHE_LINE);
	uint64_t c_bytes = ROUND_UP((uint64_t)n * sizeof(int32_t), W4A8_CACHE_LINE);
	uint64_t total = w_bytes + s_bytes + c_bytes;

	if (total > SIZE_MAX || w_bytes > UINT32_MAX) {
		return 0U;
	}
	return (size_t)total;
}

size_t rknpu_w4a8_cert_packed_bytes(uint32_t k, uint32_t n)
{
	size_t base = rknpu_w4a8_packed_bytes(k, n);

	if (base == 0U) {
		return 0U;
	}
	uint64_t b_bytes = ROUND_UP((uint64_t)n * sizeof(uint16_t), W4A8_CACHE_LINE);
	uint64_t total = (uint64_t)base + 2ULL * b_bytes;

	if (total > SIZE_MAX) {
		return 0U;
	}
	return (size_t)total;
}

/*
 * Find MSE-optimal symmetric INT4 quantization parameters for one Q8_0 v2 row.
 * Uses the exact same mul = d * inv quantization rounding as quantize_block32_q8_to_i4
 * so selected scales match packed nibbles bit-for-bit.
 */
static void find_mse_int4_row(const uint8_t *row, uint32_t k, bool certified_grid,
			      float *scale_out, float *inv_quant_out)
{
	const int8_t *q8 = (const int8_t *)row;
	const uint16_t *d16 = (const uint16_t *)(row + k);
	uint32_t n_blocks = k / 32U;
	float peak = 0.0f;

	for (uint32_t b = 0U; b < n_blocks; ++b) {
		float d = fp16_bits_to_f32(d16[b]);
		float ad = fabsf(d);

		if (ad == 0.0f) {
			continue;
		}
		int max_q = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
		int8x16_t x0 = vld1q_s8(q8 + b * 32U);
		int8x16_t x1 = vld1q_s8(q8 + b * 32U + 16U);
		int hi = vmaxvq_s8(vmaxq_s8(x0, x1));
		int lo = vminvq_s8(vminq_s8(x0, x1));
		max_q = (hi > -lo) ? hi : -lo;
#else
		for (uint32_t j = 0U; j < 32U; ++j) {
			int v = q8[b * 32U + j];
			int av = (v < 0) ? -v : v;
			if (av > max_q) {
				max_q = av;
			}
		}
#endif
		float bpeak = (float)max_q * ad;
		if (bpeak > peak) {
			peak = bpeak;
		}
	}

	if (!(peak > 0.0f) || !isfinite(peak)) {
		*scale_out = 1.0f;
		*inv_quant_out = 0.0f;
		return;
	}

	static const float layer_denoms[8] = {
		7.0f, 8.0f, 9.5f, 11.5f, 14.0f, 17.5f, 22.0f, 28.0f
	};
	static const float cert_denoms[12] = {
		7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 10.0f, 11.0f, 12.0f,
		14.0f, 17.5f, 22.0f, 28.0f
	};
	const float *denoms = certified_grid ? cert_denoms : layer_denoms;
	int n_cands = certified_grid ? 12 : 8;
	float inv_cands[12];
	double qq[12] = { 0.0 };
	double qx[12] = { 0.0 };

	for (int ci = 0; ci < n_cands; ++ci) {
		inv_cands[ci] = denoms[ci] / peak;
	}

	for (uint32_t b = 0U; b < n_blocks; ++b) {
		float d = fp16_bits_to_f32(d16[b]);

		if (d == 0.0f) {
			continue;
		}
		const int8_t *bq = q8 + b * 32U;
		float qf[32];
		float vals[32];

		for (uint32_t j = 0U; j < 32U; ++j) {
			float qv = (float)bq[j];
			qf[j] = qv;
			vals[j] = qv * d;
		}

		for (int ci = 0; ci < n_cands; ++ci) {
			float mul = d * inv_cands[ci];
			int32_t acc_qq = 0;
			float acc_qx = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
			float32x4_t vmul = vdupq_n_f32(mul);
			int32x4_t vlo = vdupq_n_s32(-8);
			int32x4_t vhi = vdupq_n_s32(7);
			int32x4_t vqq = vdupq_n_s32(0);
			float32x4_t vqx = vdupq_n_f32(0.0f);

			for (uint32_t j = 0U; j < 32U; j += 4U) {
				float32x4_t fq = vld1q_f32(qf + j);
				float32x4_t w = vld1q_f32(vals + j);
				int32x4_t q = vmaxq_s32(vlo, vminq_s32(vhi,
						vcvtaq_s32_f32(vmulq_f32(fq, vmul))));
				vqq = vmlaq_s32(vqq, q, q);
				vqx = vfmaq_f32(vqx, vcvtq_f32_s32(q), w);
			}
			acc_qq = vaddvq_s32(vqq);
			acc_qx = vaddvq_f32(vqx);
#else
			for (uint32_t j = 0U; j < 32U; ++j) {
				int q = (int)roundf(qf[j] * mul);
				if (q < -8) {
					q = -8;
				} else if (q > 7) {
					q = 7;
				}
				acc_qq += q * q;
				acc_qx += (float)q * vals[j];
			}
#endif
			qq[ci] += (double)acc_qq;
			qx[ci] += (double)acc_qx;
		}
	}

	double best_gain = -1.0;
	float best_scale = peak / 7.5f;
	float best_inv = 7.5f / peak;

	for (int ci = 0; ci < n_cands; ++ci) {
		if (qq[ci] <= 0.0 || qx[ci] <= 0.0) {
			continue;
		}
		double s = qx[ci] / qq[ci];
		double gain = s * (2.0 * qx[ci] - s * qq[ci]);

		if (gain > best_gain) {
			best_gain = gain;
			best_scale = (float)s;
			best_inv = inv_cands[ci];
		}
	}

	if (!(best_scale > 0.0f) || !isfinite(best_scale)) {
		best_scale = MAX(peak / 7.5f, FLT_MIN);
	}
	*scale_out = best_scale;
	*inv_quant_out = best_inv;
}

static inline void quantize_block32_q8_to_i4(const int8_t *q8, float d, float inv_quant,
					     int8_t out_i4[32], uint8_t *packed16,
					     int32_t *sum_out, int32_t *pos_out, int32_t *neg_out)
{
	int32_t sum = 0;
	int32_t pos = 0;
	int32_t neg = 0;
	float mul = d * inv_quant;

	if (mul == 0.0f) {
		if (packed16) {
			memset(packed16, 0, 16U);
		}
		if (out_i4) {
			memset(out_i4, 0, 32U);
		}
		*sum_out = 0;
		*pos_out = 0;
		*neg_out = 0;
		return;
	}

	int8_t tmp[32];
	int8_t *qdst = out_i4 ? out_i4 : tmp;

#if defined(__aarch64__) && defined(__ARM_NEON)
	float32x4_t vmul = vdupq_n_f32(mul);
	int32x4_t vlo = vdupq_n_s32(-8);
	int32x4_t vhi = vdupq_n_s32(7);

	for (uint32_t j = 0U; j < 32U; j += 16U) {
		int8x16_t raw = vld1q_s8(q8 + j);
		int16x8_t s0 = vmovl_s8(vget_low_s8(raw));
		int16x8_t s1 = vmovl_high_s8(raw);

		int32x4_t i0 = vmaxq_s32(vlo, vminq_s32(vhi,
			vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vmul))));
		int32x4_t i1 = vmaxq_s32(vlo, vminq_s32(vhi,
			vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s0)), vmul))));
		int32x4_t i2 = vmaxq_s32(vlo, vminq_s32(vhi,
			vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vmul))));
		int32x4_t i3 = vmaxq_s32(vlo, vminq_s32(vhi,
			vcvtaq_s32_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s1)), vmul))));

		int8x16_t q = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
					  vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
		vst1q_s8(qdst + j, q);
		if (packed16) {
			neon_pack16_nibbles(vandq_u8(vreinterpretq_u8_s8(q), vdupq_n_u8(15U)),
					    packed16 + (j >> 1));
		}
	}
#else
	for (uint32_t j = 0U; j < 32U; ++j) {
		int v = (int)roundf((float)q8[j] * mul);
		if (v < -8) {
			v = -8;
		} else if (v > 7) {
			v = 7;
		}
		qdst[j] = (int8_t)v;
		if (packed16) {
			uint8_t nib = (uint8_t)v & 0x0fU;
			if (j & 1U) {
				packed16[j >> 1] |= nib;
			} else {
				packed16[j >> 1] = (uint8_t)(nib << 4);
			}
		}
	}
#endif

	for (uint32_t j = 0U; j < 32U; ++j) {
		int32_t v = qdst[j];

		sum += v;
		pos += (v >= 0) ? (7 * v) : (-8 * v);
		neg += (v >= 0) ? (8 * v) : (-7 * v);
	}
	*sum_out = sum;
	*pos_out = pos;
	*neg_out = neg;
}

/*
 * Minimally tighten inv_q on outlier rows whose worst-case adversarial L1 sum
 * exceeds the strict INT16 bound for target_kt, refitting least-squares scale.
 * Keeps O_proj (K=2048) strictly overflow-free at 1 wave and Down (K=3072) at 2 waves.
 */
static void tighten_row_for_target_kt(const uint8_t *row, uint32_t k, uint32_t target_kt,
				      float *scale_io, float *inv_q_io)
{
	const int8_t *q8 = (const int8_t *)row;
	const uint16_t *d16 = (const uint16_t *)(row + k);
	uint32_t k_blocks = k / W4A8_K_BLOCK;
	float inv_q = *inv_q_io;

	if (!(inv_q > 0.0f) || target_kt <= RKNPU_W4A8_K_TILE_UNIVERSAL) {
		return;
	}

	for (int iter = 0; iter < 8; ++iter) {
		int32_t wpos = 0, wneg = 0;
		int32_t max_pos = 0, max_neg = 0;
		double qq = 0.0, qx = 0.0;

		for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
			float d = fp16_bits_to_f32(d16[kb]);
			int8_t q4[32];
			int32_t bsum, bpos, bneg;

			quantize_block32_q8_to_i4(q8 + kb * 32U, d, inv_q, q4, NULL,
						  &bsum, &bpos, &bneg);
			wpos += bpos;
			wneg += bneg;
			if (wpos > max_pos) {
				max_pos = wpos;
			}
			if (wneg > max_neg) {
				max_neg = wneg;
			}
			uint32_t k_after = (kb + 1U) * 32U;
			if ((k_after % target_kt) == 0U || k_after == k) {
				wpos = 0;
				wneg = 0;
			}
			for (uint32_t j = 0U; j < 32U; ++j) {
				double qv = (double)q4[j];
				qq += qv * qv;
				qx += qv * ((double)q8[kb * 32U + j] * (double)d);
			}
		}

		if (max_pos <= 32767 && max_neg <= 32768) {
			if (qq > 0.0 && qx > 0.0) {
				float refit = (float)(qx / qq);
				if (isfinite(refit) && refit > 0.0f) {
					*scale_io = refit;
				}
			}
			*inv_q_io = inv_q;
			return;
		}

		float r_pos = (max_pos > 32767) ? (32767.0f / (float)max_pos) : 1.0f;
		float r_neg = (max_neg > 32768) ? (32768.0f / (float)max_neg) : 1.0f;
		float ratio = MIN(MIN(r_pos, r_neg) * 0.985f, 0.94f);

		inv_q *= ratio;
	}
	*inv_q_io = inv_q;
}

static uint32_t target_balanced_k_tile(uint32_t k)
{
	if (k <= RKNPU_W4A8_K_TILE_MAX) {
		return k;
	}
	uint32_t waves = DIV_ROUND_UP(k, 1536U);
	uint32_t kt = ROUND_UP(DIV_ROUND_UP(k, waves), W4A8_K_BLOCK);

	return MIN(kt, RKNPU_W4A8_K_TILE_MAX);
}

/* Wave-minimal balanced k_tile candidates: K=3072 -> {1536, 1024, 768, 640, 512, 480}, etc. */
static uint32_t build_k_candidates(uint32_t k, uint32_t cands[W4A8_MAX_K_CANDIDATES])
{
	if (k <= RKNPU_W4A8_K_TILE_UNIVERSAL) {
		cands[0] = k;
		return 1U;
	}

	uint32_t cnt = 0U;
	uint32_t min_w = DIV_ROUND_UP(k, RKNPU_W4A8_K_TILE_MAX);

	for (uint32_t w = min_w; cnt < W4A8_MAX_K_CANDIDATES; ++w) {
		uint32_t kt = ROUND_UP(DIV_ROUND_UP(k, w), W4A8_K_BLOCK);

		if (kt > RKNPU_W4A8_K_TILE_MAX) {
			continue;
		}
		if (kt < RKNPU_W4A8_K_TILE_UNIVERSAL) {
			kt = RKNPU_W4A8_K_TILE_UNIVERSAL;
		}
		if (cnt == 0U || cands[cnt - 1U] != kt) {
			cands[cnt++] = kt;
		}
		if (kt == RKNPU_W4A8_K_TILE_UNIVERSAL) {
			break;
		}
	}
	return cnt;
}

struct w4a8_pack_pass1_ctx {
	const uint8_t *q8_v2;
	uint8_t *dst_weights;
	float *scales;
	int32_t *corrections;
	uint16_t *cert_err_f16;
	uint16_t *cert_wnorm_f16;
	float *inv_q_cache;
	uint32_t k;
	uint32_t n;
	uint32_t target_kt;
	uint32_t n_cands;
	uint32_t cands[W4A8_MAX_K_CANDIDATES];
	bool write_single_wave;
	bool certified;
	double gamma_k;
	atomic_t unsafe_mask;
};

struct w4a8_pack_pass2_ctx {
	const uint8_t *q8_v2;
	const float *inv_q_cache;
	uint8_t *dst_weights;
	uint32_t k;
	uint32_t n;
	uint32_t k_tile;
	uint32_t n_waves;
	bool certified;
	uint32_t target_kt;
};

static void w4a8_pack_pass2_worker(void *arg, uint32_t nb_start, uint32_t nb_end)
{
	const struct w4a8_pack_pass2_ctx *ctx = arg;
	uint32_t k = ctx->k;
	uint32_t n = ctx->n;
	size_t row_stride = (size_t)k + (size_t)(k / 16U);

	for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
		for (uint32_t nl = 0U; nl < W4A8_N_BLOCK; ++nl) {
			uint32_t row_idx = nb * W4A8_N_BLOCK + nl;
			const uint8_t *row = ctx->q8_v2 + (size_t)row_idx * row_stride;
			const int8_t *q8 = (const int8_t *)row;
			const uint16_t *d16 = (const uint16_t *)(row + k);
			float inv_q;

			if (ctx->inv_q_cache) {
				inv_q = ctx->inv_q_cache[row_idx];
			} else {
				float scale;

				find_mse_int4_row(row, k, ctx->certified, &scale, &inv_q);
				tighten_row_for_target_kt(row, k, ctx->target_kt, &scale, &inv_q);
			}

			size_t wave_wt_off = 0U;
			for (uint32_t w = 0U; w < ctx->n_waves; ++w) {
				uint32_t k0 = w * ctx->k_tile;
				uint32_t pk = MIN(ctx->k_tile, k - k0);
				uint32_t pk_blocks = pk / W4A8_K_BLOCK;
				uint8_t *wave_dst = ctx->dst_weights + wave_wt_off;

				for (uint32_t kb = 0U; kb < pk_blocks; ++kb) {
					uint32_t gk_blk = (k0 / W4A8_K_BLOCK) + kb;
					uint8_t *p16 = wave_dst +
						(((size_t)nb * pk_blocks + kb) * W4A8_N_BLOCK + nl) *
							16U;
					int32_t bsum, bpos, bneg;

					quantize_block32_q8_to_i4(q8 + gk_blk * 32U,
								  fp16_bits_to_f32(d16[gk_blk]),
								  inv_q, NULL, p16,
								  &bsum, &bpos, &bneg);
				}
				wave_wt_off += ((size_t)pk * (size_t)n) / 2U;
			}
		}
	}
}

/*
 * Check unsafe_mask carefully when target_kt tightening triggered on a row:
 * Pass 1 tracks per-row unsafe bits only on the FINAL (post-tighten) row pass!
 */
static void w4a8_pack_pass1_worker_exact(void *arg, uint32_t nb_start, uint32_t nb_end)
{
	struct w4a8_pack_pass1_ctx *ctx = arg;
	uint32_t k = ctx->k;
	uint32_t k_blocks = k / W4A8_K_BLOCK;
	size_t row_stride = (size_t)k + (size_t)(k / 16U);
	uint32_t local_unsafe = 0U;

	for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
		for (uint32_t nl = 0U; nl < W4A8_N_BLOCK; ++nl) {
			uint32_t row_idx = nb * W4A8_N_BLOCK + nl;
			const uint8_t *row = ctx->q8_v2 + (size_t)row_idx * row_stride;
			const int8_t *q8 = (const int8_t *)row;
			const uint16_t *d16 = (const uint16_t *)(row + k);
			float scale, inv_q;

			find_mse_int4_row(row, k, ctx->certified, &scale, &inv_q);

			bool retried = false;
retry_row:
			{
				int32_t wpos[W4A8_MAX_K_CANDIDATES] = { 0 };
				int32_t wneg[W4A8_MAX_K_CANDIDATES] = { 0 };
				uint32_t row_unsafe = 0U;
				int32_t tpos = 0, tneg = 0;
				bool target_exceeded = false;
				int32_t total_sum = 0;
				double err_sq = 0.0, norm8_sq = 0.0, norm4_sq = 0.0;

				for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
					float d = fp16_bits_to_f32(d16[kb]);
					uint8_t *p16 = NULL;

					if (ctx->write_single_wave) {
						p16 = ctx->dst_weights +
						      (((size_t)nb * k_blocks + kb) *
							       W4A8_N_BLOCK +
						       nl) *
							      16U;
					}

					int8_t q4[32];
					int32_t bsum, bpos, bneg;

					quantize_block32_q8_to_i4(q8 + kb * 32U, d, inv_q,
								  ctx->certified ? q4 : NULL,
								  p16, &bsum, &bpos, &bneg);
					total_sum += bsum;

					uint32_t k_after = (kb + 1U) * 32U;

					tpos += bpos;
					tneg += bneg;
					if (tpos > 32767 || tneg > 32768) {
						target_exceeded = true;
					}
					if ((k_after % ctx->target_kt) == 0U || k_after == k) {
						tpos = 0;
						tneg = 0;
					}

					if (ctx->certified) {
						double dd = (double)d;
						double ds = (double)scale;

						for (uint32_t j = 0U; j < 32U; ++j) {
							double w8 = dd * (double)q8[kb * 32U + j];
							double w4 = ds * (double)q4[j];
							double diff = w8 - w4;

							err_sq += diff * diff;
							norm8_sq += w8 * w8;
							norm4_sq += w4 * w4;
						}
					}

					uint32_t skip = local_unsafe | row_unsafe;
					for (uint32_t ci = 0U; ci < ctx->n_cands; ++ci) {
						if (skip & BIT(ci)) {
							continue;
						}
						wpos[ci] += bpos;
						wneg[ci] += bneg;
						if (wpos[ci] > 32767 || wneg[ci] > 32768) {
							row_unsafe |= BIT(ci);
						}
						if ((k_after % ctx->cands[ci]) == 0U ||
						    k_after == k) {
							wpos[ci] = 0;
							wneg[ci] = 0;
						}
					}
				}

				if (target_exceeded && !retried) {
					retried = true;
					tighten_row_for_target_kt(row, k, ctx->target_kt,
								  &scale, &inv_q);
					goto retry_row;
				}

				local_unsafe |= row_unsafe;
				ctx->scales[row_idx] = scale;
				ctx->corrections[row_idx] = 8 * total_sum;
				if (ctx->inv_q_cache) {
					ctx->inv_q_cache[row_idx] = inv_q;
				}
				if (ctx->certified) {
					double err_b = (sqrt(err_sq) +
							ctx->gamma_k * sqrt(norm4_sq)) *
						       (1.0 + 4.0 * (double)FLT_EPSILON);
					double wnorm_b = sqrt(norm8_sq) *
							 (1.0 + 4.0 * (double)FLT_EPSILON);

					ctx->cert_err_f16[row_idx] = round_up_f16(err_b);
					ctx->cert_wnorm_f16[row_idx] = round_up_f16(wnorm_b);
				}
			}
		}
	}

	if (local_unsafe != 0U) {
		atomic_or(&ctx->unsafe_mask, (atomic_val_t)local_unsafe);
	}
}

static int pack_from_q8_internal(const uint8_t *q8_v2, uint32_t k, uint32_t n,
				 void *dst, size_t dst_cap,
				 struct rknpu_w4a8_matrix *out, bool certified)
{
	size_t needed = certified ? rknpu_w4a8_cert_packed_bytes(k, n)
				  : rknpu_w4a8_packed_bytes(k, n);

	if (!q8_v2 || !dst || !out || needed == 0U || dst_cap < needed ||
	    !IS_ALIGNED((uintptr_t)dst, W4A8_CACHE_LINE)) {
		return -EINVAL;
	}

	uint32_t dst_phys;
	if (!range_to_phys32(dst, needed, &dst_phys)) {
		return -EFAULT;
	}

	size_t w_bytes = ROUND_UP(((size_t)k * (size_t)n) / 2U, W4A8_CACHE_LINE);
	size_t s_bytes = ROUND_UP((size_t)n * sizeof(float), W4A8_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)n * sizeof(int32_t), W4A8_CACHE_LINE);
	size_t b_bytes = ROUND_UP((size_t)n * sizeof(uint16_t), W4A8_CACHE_LINE);
	uint8_t *weights = (uint8_t *)dst;
	float *scales = (float *)(weights + w_bytes);
	int32_t *corrections = (int32_t *)((uint8_t *)scales + s_bytes);
	uint16_t *cert_err = certified ? (uint16_t *)((uint8_t *)corrections + c_bytes) : NULL;
	uint16_t *cert_wnorm = certified ? (uint16_t *)((uint8_t *)cert_err + b_bytes) : NULL;

	double nu = (double)(k / 32U + 4U) * (double)FLT_EPSILON;
	double gamma_k = nu / (1.0 - nu);
	uint32_t target_kt = target_balanced_k_tile(k);

	bool have_inv_cache = false;
	if (n <= W4A8_PACK_INVQ_CAP && k_mutex_lock(&w4a8_pack_scratch_lock, K_NO_WAIT) == 0) {
		have_inv_cache = true;
	}

	struct w4a8_pack_pass1_ctx p1 = {
		.q8_v2 = q8_v2,
		.dst_weights = weights,
		.scales = scales,
		.corrections = corrections,
		.cert_err_f16 = cert_err,
		.cert_wnorm_f16 = cert_wnorm,
		.inv_q_cache = have_inv_cache ? g_pack_inv_q : NULL,
		.k = k,
		.n = n,
		.target_kt = target_kt,
		.write_single_wave = (k <= RKNPU_W4A8_K_TILE_MAX),
		.certified = certified,
		.gamma_k = gamma_k,
		.unsafe_mask = ATOMIC_INIT(0),
	};
	p1.n_cands = build_k_candidates(k, p1.cands);

	w4a8_par_for(n / W4A8_N_BLOCK, 4U, w4a8_pack_pass1_worker_exact, &p1);

	uint32_t unsafe = (uint32_t)atomic_get(&p1.unsafe_mask);
	uint32_t k_tile = MIN(k, RKNPU_W4A8_K_TILE_UNIVERSAL);

	for (uint32_t ci = 0U; ci < p1.n_cands; ++ci) {
		if (!(unsafe & BIT(ci))) {
			k_tile = p1.cands[ci];
			break;
		}
	}

	uint32_t n_waves = DIV_ROUND_UP(k, k_tile);
	if (n_waves > W4A8_MAX_WAVES) {
		if (have_inv_cache) {
			k_mutex_unlock(&w4a8_pack_scratch_lock);
		}
		return -EINVAL;
	}

	if (n_waves > 1U || !p1.write_single_wave) {
		struct w4a8_pack_pass2_ctx p2 = {
			.q8_v2 = q8_v2,
			.inv_q_cache = have_inv_cache ? g_pack_inv_q : NULL,
			.dst_weights = weights,
			.k = k,
			.n = n,
			.k_tile = k_tile,
			.n_waves = n_waves,
			.certified = certified,
			.target_kt = target_kt,
		};
		w4a8_par_for(n / W4A8_N_BLOCK, 4U, w4a8_pack_pass2_worker, &p2);
	}

	if (have_inv_cache) {
		k_mutex_unlock(&w4a8_pack_scratch_lock);
	}

	int err = rknpu_cache_clean(dst_phys, w_bytes);
	if (err != 0) {
		return err;
	}

	memset(out, 0, sizeof(*out));
	out->weights = weights;
	out->scales = scales;
	out->corrections = corrections;
	out->cert_err_f16 = cert_err;
	out->cert_wnorm_f16 = cert_wnorm;
	out->k = k;
	out->n = n;
	out->k_tile = k_tile;
	out->n_waves = n_waves;
	out->total_bytes = needed;
	return 0;
}

int rknpu_w4a8_pack_from_q8(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			    void *dst, size_t dst_cap,
			    struct rknpu_w4a8_matrix *out)
{
	return pack_from_q8_internal(q8_v2, k, n, dst, dst_cap, out, false);
}

int rknpu_w4a8_pack_cert_head(const uint8_t *q8_v2, uint32_t k, uint32_t n,
			      void *dst, size_t dst_cap,
			      struct rknpu_w4a8_matrix *out)
{
	return pack_from_q8_internal(q8_v2, k, n, dst, dst_cap, out, true);
}

static int workspace_configure_locked(void *base, size_t bytes)
{
	if (!base) {
		memset(&g_ws, 0, sizeof(g_ws));
		return 0;
	}
	bytes = ROUND_DOWN(bytes, W4A8_CACHE_LINE);
	if (!IS_ALIGNED((uintptr_t)base, W4A8_CACHE_LINE) || bytes < 512U * 1024U) {
		return -EINVAL;
	}

	uint32_t base_phys;
	if (!range_to_phys32(base, bytes, &base_phys)) {
		return -EFAULT;
	}

	size_t reg_bytes = (bytes >= 4U * 1024U * 1024U)
				   ? ROUND_UP(W4A8_WS_REGCMD_MAX_BYTES, W4A8_CACHE_LINE)
				   : ROUND_UP(128U * W4A8_REGCMD_SLOT_BYTES, W4A8_CACHE_LINE);
	size_t feat_bytes = (bytes >= 4U * 1024U * 1024U)
				    ? W4A8_WS_FEAT_MAX_BYTES
				    : ((bytes >= 2U * 1024U * 1024U) ? (256U * 1024U)
								     : (128U * 1024U));
	size_t meta_bytes = (bytes >= 4U * 1024U * 1024U) ? W4A8_WS_META_BYTES : (16U * 1024U);

	if (reg_bytes + feat_bytes + meta_bytes + 128U * 1024U > bytes) {
		return -ENOMEM;
	}

	size_t rem = bytes - reg_bytes - feat_bytes - meta_bytes;
	size_t scratch_bytes = ROUND_DOWN(rem / 3U, W4A8_CACHE_LINE);
	if (scratch_bytes > W4A8_WS_SCRATCH_MAX) {
		scratch_bytes = W4A8_WS_SCRATCH_MAX;
	}
	size_t partial_bytes = rem - scratch_bytes;

	if (partial_bytes < 64U * 1024U || scratch_bytes < 32U * 1024U) {
		return -ENOMEM;
	}

	uint8_t *p = (uint8_t *)base;

	g_ws.base = p;
	g_ws.total_bytes = bytes;
	g_ws.regcmd = (uint64_t *)p;
	g_ws.regcmd_phys = base_phys;
	g_ws.max_tasks = (uint32_t)(reg_bytes / W4A8_REGCMD_SLOT_BYTES);
	p += reg_bytes;

	g_ws.feat = p;
	g_ws.feat_phys = base_phys + (uint32_t)(p - g_ws.base);
	g_ws.feat_bytes = feat_bytes;
	p += feat_bytes;

	g_ws.a_scale = (float *)p;
	g_ws.a_inv = g_ws.a_scale + 256U;
	g_ws.ffn_scale = g_ws.a_inv + 256U;
	g_ws.ffn_inv = g_ws.ffn_scale + 256U;
	g_ws.q8_act_buf = p + 4096U;
	g_ws.q8_act_bytes = meta_bytes - 4096U;
	p += meta_bytes;

	/* Partial pool is read-only on CPU; cpu_scratch sits strictly above it. */
	g_ws.partial = (int16_t *)p;
	g_ws.partial_phys = base_phys + (uint32_t)(p - g_ws.base);
	g_ws.partial_bytes = partial_bytes;
	p += partial_bytes;

	g_ws.cpu_scratch = p;
	g_ws.cpu_scratch_bytes = scratch_bytes;

	/* Flush & invalidate the read-only partial region once so no dirty lines remain. */
	int err = sys_cache_data_flush_and_invd_range(g_ws.partial, g_ws.partial_bytes);
	if (err != 0) {
		memset(&g_ws, 0, sizeof(g_ws));
		return err;
	}
	return 0;
}

int rknpu_w4a8_workspace_attach(void *base, size_t bytes)
{
	if (!base || bytes < RKNPU_W4A8_MIN_WORKSPACE) {
		return -EINVAL;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	int rc = workspace_configure_locked(base, bytes);
	k_mutex_unlock(&w4a8_lock);
	return rc;
}

/* Compute tasks required per chunk for n_count columns of matrix w under effective core_mask. */
static uint32_t count_chain_tasks_range(const struct rknpu_w4a8_matrix *w,
					uint32_t n_count, uint32_t eff_mask)
{
	uint32_t n_blocks = n_count / W4A8_N_BLOCK;
	uint32_t n_cores = popcount3(eff_mask);
	uint32_t total = 0U;
	uint32_t logical_core = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff_mask & BIT(c))) {
			continue;
		}
		uint32_t core_blocks = (n_blocks / n_cores) +
				       ((logical_core < (n_blocks % n_cores)) ? 1U : 0U);
		uint32_t core_n = core_blocks * W4A8_N_BLOCK;
		uint32_t n_tiles = DIV_ROUND_UP(core_n, W4A8_N_TILE_DEFAULT);
		uint32_t core_tasks = n_tiles * w->n_waves;

		if (core_tasks == 0U || core_tasks > RKNPU_MAX_CHAIN_TASKS) {
			return 0U;
		}
		total += core_tasks;
		logical_core++;
	}
	return total;
}

static uint32_t count_chain_tasks(const struct rknpu_w4a8_matrix *w, uint32_t eff_mask)
{
	return count_chain_tasks_range(w, w->n, eff_mask);
}

/* Emit chained INT4 regcmds for columns [n_start, n_start + n_count) into cmd_dst at cmd_phys. */
static int build_chains_range_into(const struct rknpu_w4a8_matrix *w, uint32_t m_chunk,
				   uint32_t n_start, uint32_t n_count,
				   uint32_t eff_mask, uint32_t feat_phys, uint32_t partial_phys,
				   uint64_t *cmd_dst, uint32_t cmd_phys, uint32_t max_tasks,
				   struct rknpu_core_chain chains[RKNPU_MAX_CORES],
				   uint32_t *tasks_used_out)
{
	if (n_count == 0U || (n_start % W4A8_N_BLOCK) != 0U ||
	    (n_count % W4A8_N_BLOCK) != 0U || n_start > w->n || n_count > w->n - n_start) {
		return -EINVAL;
	}

	uint32_t weights_phys;
	size_t weights_bytes = ((size_t)w->k * (size_t)w->n) / 2U;

	if (!range_to_phys32(w->weights, weights_bytes, &weights_phys)) {
		return -EFAULT;
	}

	uint32_t m_hw = 2U * m_chunk;
	size_t wave_out_bytes = (size_t)m_hw * (size_t)w->n * sizeof(int16_t);
	size_t wave_in_off[W4A8_MAX_WAVES];
	size_t wave_wt_off[W4A8_MAX_WAVES];
	uint32_t wave_pk[W4A8_MAX_WAVES];
	size_t foff = 0U, woff = 0U;

	for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
		uint32_t k0 = wave * w->k_tile;
		uint32_t pk = MIN(w->k_tile, w->k - k0);

		wave_pk[wave] = pk;
		wave_in_off[wave] = foff;
		wave_wt_off[wave] = woff;
		foff += ROUND_UP(((size_t)m_hw * pk) / 2U, W4A8_CACHE_LINE);
		woff += ((size_t)pk * (size_t)w->n) / 2U;
	}

	uint32_t n_blocks = n_count / W4A8_N_BLOCK;
	uint32_t n_cores = popcount3(eff_mask);
	uint32_t task_cursor = 0U;
	uint32_t n_block_cursor = 0U;
	uint32_t logical_core = 0U;

	memset(chains, 0, sizeof(struct rknpu_core_chain) * RKNPU_MAX_CORES);

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff_mask & BIT(c))) {
			continue;
		}
		uint32_t core_blocks = (n_blocks / n_cores) +
				       ((logical_core < (n_blocks % n_cores)) ? 1U : 0U);
		uint32_t core_n0 = n_start + n_block_cursor * W4A8_N_BLOCK;
		uint32_t core_n1 = core_n0 + core_blocks * W4A8_N_BLOCK;
		uint32_t n_tiles = DIV_ROUND_UP(core_n1 - core_n0, W4A8_N_TILE_DEFAULT);
		uint32_t core_tasks = n_tiles * w->n_waves;

		if (core_tasks == 0U || core_tasks > RKNPU_MAX_CHAIN_TASKS ||
		    task_cursor + core_tasks > max_tasks) {
			return -ENOMEM;
		}

		uint32_t core_first_task = task_cursor;
		uint32_t local_idx = 0U;

		for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
			uint32_t pk = wave_pk[wave];
			uint32_t a_phys = feat_phys + (uint32_t)wave_in_off[wave];
			uint32_t wave_b_base = weights_phys + (uint32_t)wave_wt_off[wave];
			uint32_t wave_c_base = partial_phys + (uint32_t)(wave * wave_out_bytes);

			for (uint32_t tile_n0 = core_n0; tile_n0 < core_n1;) {
				uint32_t tile_n = MIN(W4A8_N_TILE_DEFAULT, core_n1 - tile_n0);
				uint32_t b_phys = wave_b_base +
						  (uint32_t)(((size_t)tile_n0 * pk) / 2U);
				uint32_t c_phys = wave_c_base +
						  (uint32_t)((size_t)tile_n0 * m_hw *
							     sizeof(int16_t));
				uint32_t slot = task_cursor + local_idx;
				bool is_last = (local_idx + 1U == core_tasks);
				uint32_t next_addr = is_last ? 0U :
					(cmd_phys + (slot + 1U) * W4A8_REGCMD_SLOT_BYTES);
				uint32_t next_qw = is_last ? 0U : W4A8_REGCMD_QWORDS;

				int err = build_i4_native_regcmd(
					cmd_dst + (size_t)slot * W4A8_REGCMD_QWORDS,
					m_hw, pk, tile_n, a_phys, b_phys, c_phys,
					next_addr, next_qw);
				if (err != 0) {
					return err;
				}
				tile_n0 += tile_n;
				local_idx++;
			}
		}

		chains[c].first_addr = cmd_phys + core_first_task * W4A8_REGCMD_SLOT_BYTES;
		chains[c].first_qwords = W4A8_REGCMD_QWORDS;
		chains[c].task_count = core_tasks;
		chains[c].clean_addr = 0U;
		chains[c].clean_bytes = 0U;
		chains[c].done_mask = RKNPU_INT_DPU_DONE;

		task_cursor += core_tasks;
		n_block_cursor += core_blocks;
		logical_core++;
	}

	/* Coalesce single clean span on the first active core for non-NO_CLEAN fallback. */
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (eff_mask & BIT(c)) {
			chains[c].clean_addr = cmd_phys;
			chains[c].clean_bytes = task_cursor * W4A8_REGCMD_SLOT_BYTES;
			break;
		}
	}

	if (tasks_used_out) {
		*tasks_used_out = task_cursor;
	}
	return 0;
}

static int build_chains_into(const struct rknpu_w4a8_matrix *w, uint32_t m_chunk,
			     uint32_t eff_mask, uint32_t feat_phys, uint32_t partial_phys,
			     uint64_t *cmd_dst, uint32_t cmd_phys, uint32_t max_tasks,
			     struct rknpu_core_chain chains[RKNPU_MAX_CORES],
			     uint32_t *tasks_used_out)
{
	return build_chains_range_into(w, m_chunk, 0U, w->n, eff_mask, feat_phys, partial_phys,
				       cmd_dst, cmd_phys, max_tasks, chains, tasks_used_out);
}

static inline bool w4a8_can_split_half(const struct rknpu_w4a8_matrix *w)
{
	return w->n >= W4A8_SPLIT_HALF_MIN_N && (w->n % 128U) == 0U;
}

static uint32_t w4a8_dpu_compute_tiles(const struct rknpu_w4a8_matrix *w, uint32_t eff_mask,
				       struct rknpu_w4a8_dpu_tile *tiles_out)
{
	uint32_t n_blocks = w->n / W4A8_N_BLOCK;
	uint32_t n_cores = popcount3(eff_mask);
	uint32_t nb_cur = 0U, lcore = 0U, count = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff_mask & BIT(c))) {
			continue;
		}
		uint32_t c_blks = (n_blocks / n_cores) +
				  ((lcore < (n_blocks % n_cores)) ? 1U : 0U);
		uint32_t c_n0 = nb_cur * W4A8_N_BLOCK;
		uint32_t c_n1 = c_n0 + c_blks * W4A8_N_BLOCK;

		for (uint32_t t_n0 = c_n0; t_n0 < c_n1;) {
			uint32_t t_n = MIN(RKNPU_DPU_W4_TILE_N_MAX, c_n1 - t_n0);

			if (count >= RKNPU_W4A8_DPU_MAX_TILES) {
				return 0U;
			}
			if (tiles_out) {
				tiles_out[count].col0 = t_n0;
				tiles_out[count].cols = t_n;
			}
			count++;
			t_n0 += t_n;
		}
		nb_cur += c_blks;
		lcore++;
	}
	return count;
}

static bool w4a8_dpu_is_silu_eligible(const struct rknpu_w4a8_matrix *w,
				      const struct rknpu_w4a8_dpu_tile *tiles, uint32_t n_tiles)
{
	if (!w || !tiles || n_tiles == 0U || w->n != 6144U) {
		return false;
	}
	for (uint32_t t = 0U; t < n_tiles; ++t) {
		if (tiles[t].cols != 1024U) {
			return false;
		}
	}
	return true;
}

static size_t w4a8_dpu_chain_bytes_and_patches(const struct rknpu_w4a8_matrix *w,
					       const struct rknpu_w4a8_dpu_tile *tiles,
					       uint32_t n_tiles, uint32_t m_chunk,
					       bool is_silu, uint32_t *patches_out)
{
	uint32_t gemm_tasks = n_tiles * w->n_waves;
	uint32_t conv_tasks = n_tiles;
	uint32_t rdma_tasks = 0U;
	uint32_t patches = 0U;
	uint32_t half_n = w->n / 2U;

	for (uint32_t t = 0U; t < n_tiles; ++t) {
		bool is_gate = is_silu && (tiles[t].col0 < half_n);
		uint32_t halves = (is_gate || m_chunk > 1U) ? 2U : 1U;

		/* Each half needs 1 EW_ADD(+corr) + 1 Dequant/SiLU task per row. */
		rdma_tasks += m_chunk * halves * 2U;
		patches += m_chunk * halves;
	}
	if (patches_out) {
		*patches_out = patches;
	}
	size_t cmd_b = (size_t)gemm_tasks * RKNPU_DPU_GEMM_SLOT_QWORDS * sizeof(uint64_t) +
		       (size_t)(conv_tasks + rdma_tasks) * RKNPU_DPU_RDMA_SLOT_QWORDS *
			       sizeof(uint64_t);
	return ROUND_UP(cmd_b, W4A8_CACHE_LINE);
}

static int w4a8_dpu_build_chains(const struct rknpu_w4a8_matrix *w,
				 const struct rknpu_w4a8_dpu_tile *tiles, uint32_t n_tiles,
				 uint32_t m_chunk, uint32_t eff_mask, bool is_silu,
				 uint32_t feat_phys, uint32_t part_base_phys,
				 uint32_t corr_phys, uint32_t coeff_phys,
				 uint32_t nrdma_phys, uint32_t up_coeff_phys,
				 uint32_t conv_wt_phys,
				 uint8_t *cmd_buf, uint32_t cmd_phys, size_t cmd_cap,
				 struct rknpu_dpu_row_patch *patch_buf, uint32_t patch_cap,
				 struct rknpu_core_chain chains[RKNPU_MAX_CORES],
				 uint32_t *patch_cnt_out, size_t *bytes_used_out)
{
	memset(chains, 0, sizeof(struct rknpu_core_chain) * RKNPU_MAX_CORES);

	uint32_t wt_phys = 0U;

	if (!range_to_phys32(w->weights, ((uint64_t)w->k * (uint64_t)w->n) / 2ULL, &wt_phys)) {
		return -EFAULT;
	}

	uint32_t m_hw = 2U * m_chunk;
	uint32_t n_cores = popcount3(eff_mask);
	uint32_t half_n = w->n / 2U;
	uint16_t f16_1 = rknpu_dpu_f32_to_f16_bits(1.0f);
	size_t gemm_bytes = RKNPU_DPU_GEMM_SLOT_QWORDS * sizeof(uint64_t);
	size_t rdma_bytes = RKNPU_DPU_RDMA_SLOT_QWORDS * sizeof(uint64_t);
	uint32_t tmp_base_phys = part_base_phys + W4A8_DPU_TMP_OFFSET;
	uint32_t out_phys = part_base_phys + W4A8_DPU_OUT_OFFSET;

	size_t wave_in_off[W4A8_MAX_WAVES];
	size_t wave_wt_off[W4A8_MAX_WAVES];
	uint32_t wave_pk[W4A8_MAX_WAVES];
	size_t foff = 0U, woff = 0U;

	for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
		uint32_t pk = MIN(w->k_tile, w->k - wave * w->k_tile);

		wave_pk[wave] = pk;
		wave_in_off[wave] = foff;
		wave_wt_off[wave] = woff;
		foff += ROUND_UP(((size_t)m_hw * pk) / 2U, W4A8_CACHE_LINE);
		woff += ((size_t)pk * w->n) / 2U;
	}

	size_t byte_cur = 0U;
	uint32_t patch_cur = 0U;
	uint32_t tile_cur = 0U;
	uint32_t lcore = 0U;

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(eff_mask & BIT(c))) {
			continue;
		}
		uint32_t c_tiles = (n_tiles / n_cores) +
				   ((lcore < (n_tiles % n_cores)) ? 1U : 0U);
		uint32_t c_part = part_base_phys + lcore * W4A8_DPU_PART_PER_CORE;
		uint32_t c_tmp_a = tmp_base_phys + lcore * W4A8_DPU_TMP_PER_CORE;
		uint32_t c_tmp_b = c_tmp_a + 16U * 1024U;
		uint32_t first_phys = cmd_phys + (uint32_t)byte_cur;
		uint32_t first_qw = 0U;
		uint32_t c_tasks = 0U;
		uint64_t *prev_tail = NULL;
		uint32_t prev_en = 0U;

		for (uint32_t lt = 0U; lt < c_tiles; ++lt) {
			uint32_t t_n0 = tiles[tile_cur + lt].col0;
			uint32_t t_n = tiles[tile_cur + lt].cols;
			size_t wave_part_bytes = (size_t)m_hw * t_n * sizeof(int16_t);

			/* 1) Standard INT4->INT16 GEMM (0x38000006) across all K-waves. */
			for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
				if (byte_cur + gemm_bytes > cmd_cap) {
					return -ENOMEM;
				}
				uint64_t *g_slot = (uint64_t *)(cmd_buf + byte_cur);
				uint32_t g_phys = cmd_phys + (uint32_t)byte_cur;
				uint32_t a_p = feat_phys + (uint32_t)wave_in_off[wave];
				uint32_t b_p = wt_phys + (uint32_t)(wave_wt_off[wave] +
								    ((size_t)t_n0 * wave_pk[wave]) / 2U);
				uint32_t c_p = c_part + (uint32_t)(wave * wave_part_bytes);
				uint32_t g_qw = rknpu_dpu_emit_w4a8_gemm(
					g_slot, m_hw, wave_pk[wave], t_n, a_p, b_p, c_p,
					0x38000006U, 0U, 0U);

				if (prev_tail) {
					rknpu_write_pc_tail(prev_tail, g_phys, g_qw, prev_en);
				} else {
					first_qw = g_qw;
				}
				prev_tail = g_slot + g_qw - RKNPU_PC_TAIL_COUNT;
				prev_en = PC_OP_ENABLE_CNA_CORE_DPU;
				byte_cur += gemm_bytes;
				c_tasks++;
			}

			/* 2) Single INT16xINT16->FP32 Conv-Reduce (0xa4000001) across ALL waves. */
			if (byte_cur + rdma_bytes > cmd_cap) {
				return -ENOMEM;
			}
			uint32_t red_rows = m_chunk * (t_n / 8U);
			uint64_t *r_slot = (uint64_t *)(cmd_buf + byte_cur);
			uint32_t r_phys = cmd_phys + (uint32_t)byte_cur;
			uint32_t r_qw = rknpu_dpu_emit_w4a8_reduce_conv(
				r_slot, red_rows, w->n_waves, red_rows,
				c_part, conv_wt_phys, c_tmp_a, true, 0U, 0U);

			rknpu_write_pc_tail(prev_tail, r_phys, r_qw, prev_en);
			prev_tail = r_slot + r_qw - RKNPU_PC_TAIL_COUNT;
			prev_en = PC_OP_ENABLE_CNA_CORE_DPU;
			byte_cur += rdma_bytes;
			c_tasks++;

			/* 3) Chained DPU_RDMA: +corr_f32 and Dequant or Hardware SiLU. */
			bool is_gate = is_silu && (t_n0 < half_n);
			bool is_up = is_silu && (t_n0 >= half_n);
			uint32_t halves = (is_gate || m_chunk > 1U) ? 2U : 1U;
			uint32_t half_ch = (halves == 1U) ? t_n : (t_n / 2U);

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				for (uint32_t h = 0U; h < halves; ++h) {
					if (byte_cur + 2U * rdma_bytes > cmd_cap ||
					    patch_cur >= patch_cap) {
						return -ENOMEM;
					}
					uint32_t col_off = h * half_ch;
					uint32_t in_p = c_tmp_a +
						(uint32_t)((size_t)h * m_chunk * half_ch * 4U +
							   (size_t)r * 16U);

					uint64_t *dc = (uint64_t *)(cmd_buf + byte_cur);
					uint32_t dc_p = cmd_phys + (uint32_t)byte_cur;
					uint32_t qw = rknpu_dpu_emit_ew_add_task(
						dc, m_chunk, 1U, 1U, half_ch, in_p,
						corr_phys + (t_n0 + col_off) * 4U,
						c_tmp_b, f16_1, 0U, 0U);

					rknpu_write_pc_tail(prev_tail, dc_p, qw, prev_en);
					prev_tail = dc + qw - RKNPU_PC_TAIL_COUNT;
					prev_en = PC_OP_ENABLE_DPU_RDMA;
					byte_cur += rdma_bytes;
					c_tasks++;

					uint64_t *dq = (uint64_t *)(cmd_buf + byte_cur);
					uint32_t dq_p = cmd_phys + (uint32_t)byte_cur;
					uint32_t dst_p = out_phys +
						(uint32_t)(((size_t)r * w->n + t_n0 + col_off) * 4U);

					if (is_gate) {
						uint32_t bs_i = 0U;

						qw = rknpu_dpu_emit_silu_task(
							dq, 1U, half_ch, c_tmp_b,
							nrdma_phys + ((t_n0 + col_off) / 4U) * 16U,
							dst_p, f16_1, 0U, 0U, &bs_i);
						patch_buf[patch_cur].cmd_slot = dq;
						patch_buf[patch_cur].bs_mul_idx = bs_i;
						patch_buf[patch_cur].bn_cfg_idx = 0U;
						patch_buf[patch_cur].bn_mul_idx = 0U;
						patch_buf[patch_cur].row = (uint16_t)r;
						patch_buf[patch_cur].is_silu = 1U;
						patch_buf[patch_cur].div_lut_scale = 0U;
					} else {
						uint32_t bs_i = 0U, bn_c_i = 0U, bn_m_i = 0U;
						uint32_t c_addr = is_up
							? (up_coeff_phys +
							   (t_n0 - half_n + col_off) * 4U)
							: (coeff_phys + (t_n0 + col_off) * 4U);

						qw = rknpu_dpu_emit_dequant_task(
							dq, 1U, half_ch, c_tmp_b, c_addr,
							dst_p, f16_1, 0U, 0U, 0U,
							&bs_i, &bn_c_i, &bn_m_i);
						patch_buf[patch_cur].cmd_slot = dq;
						patch_buf[patch_cur].bs_mul_idx = bs_i;
						patch_buf[patch_cur].bn_cfg_idx = bn_c_i;
						patch_buf[patch_cur].bn_mul_idx = bn_m_i;
						patch_buf[patch_cur].row = (uint16_t)r;
						patch_buf[patch_cur].is_silu = 0U;
						patch_buf[patch_cur].div_lut_scale = is_up ? 1U : 0U;
					}

					rknpu_write_pc_tail(prev_tail, dq_p, qw, prev_en);
					prev_tail = dq + qw - RKNPU_PC_TAIL_COUNT;
					prev_en = PC_OP_ENABLE_DPU_RDMA;
					patch_cur++;
					byte_cur += rdma_bytes;
					c_tasks++;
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

	if (patch_cnt_out) {
		*patch_cnt_out = patch_cur;
	}
	if (bytes_used_out) {
		*bytes_used_out = ROUND_UP(byte_cur, W4A8_CACHE_LINE);
	}
	return 0;
}

size_t rknpu_w4a8_bake_bytes(const struct rknpu_w4a8_matrix *w,
			     uint32_t core_mask, uint32_t m_mask)
{
	if (!w || !w->weights || w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return 0U;
	}

	uint32_t avail = rknpu_active_core_mask();
	if (avail == 0U) {
		avail = RKNPU_CORE_MASK_ALL;
	}
	uint32_t eff_mask = effective_core_mask(core_mask, avail, w->n / W4A8_N_BLOCK);
	if (eff_mask == 0U) {
		return 0U;
	}

	uint32_t tasks_per_bucket = count_chain_tasks(w, eff_mask);
	if (tasks_per_bucket == 0U) {
		return 0U;
	}

	size_t bucket_bytes = ROUND_UP((size_t)tasks_per_bucket * W4A8_REGCMD_SLOT_BYTES,
				       W4A8_CACHE_LINE);
	size_t total = 0U;

	for (uint32_t b = 0U; b < RKNPU_W4A8_BAKED_BUCKETS; ++b) {
		if (m_mask & BIT(b)) {
			total += bucket_bytes;
		}
	}
	if ((m_mask & BIT(0)) && w4a8_can_split_half(w)) {
		uint32_t half_tasks = count_chain_tasks_range(w, w->n / 2U, eff_mask);

		if (half_tasks != 0U) {
			total += 2U * ROUND_UP((size_t)half_tasks * W4A8_REGCMD_SLOT_BYTES,
					       W4A8_CACHE_LINE);
		}
	}

	/* Reserve space for W4A8 Conv-Reduce + DPU_RDMA dequant/SiLU chains (M=1, M=3). */
	if (w->n <= RKNPU_DPU_MAX_CHANNELS && w->n_waves <= 16U &&
	    (!g_ws.base || g_ws.partial_bytes >= W4A8_DPU_MIN_PART_BYTES)) {
		struct rknpu_w4a8_dpu_tile tiles[RKNPU_W4A8_DPU_MAX_TILES];
		uint32_t n_tiles = w4a8_dpu_compute_tiles(w, eff_mask, tiles);

		if (n_tiles > 0U) {
			static const uint32_t dpu_ms[2] = { 1U, 3U };
			bool silu_ok = w4a8_dpu_is_silu_eligible(w, tiles, n_tiles);

			total += ROUND_UP((size_t)w->n * sizeof(float), W4A8_CACHE_LINE);
			total += ROUND_UP((size_t)w->n * sizeof(uint32_t), W4A8_CACHE_LINE);
			if (silu_ok) {
				uint32_t half_n = w->n / 2U;

				total += ROUND_UP((size_t)(half_n / 4U) * 8U * sizeof(uint16_t),
						  W4A8_CACHE_LINE);
				total += ROUND_UP((size_t)half_n * sizeof(uint32_t),
						  W4A8_CACHE_LINE);
			}
			for (uint32_t di = 0U; di < 2U; ++di) {
				uint32_t pcnt = 0U;

				total += w4a8_dpu_chain_bytes_and_patches(
					w, tiles, n_tiles, dpu_ms[di], false, &pcnt);
				total += ROUND_UP((size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
						  W4A8_CACHE_LINE);
				if (silu_ok) {
					total += w4a8_dpu_chain_bytes_and_patches(
						w, tiles, n_tiles, dpu_ms[di], true, &pcnt);
					total += ROUND_UP(
						(size_t)pcnt * sizeof(struct rknpu_dpu_row_patch),
						W4A8_CACHE_LINE);
				}
			}
		}
	}
	return total;
}

int rknpu_w4a8_bake_chains(struct rknpu_w4a8_matrix *w,
			   uint32_t core_mask, uint32_t m_mask,
			   void *cmd_buf, size_t cmd_cap, size_t *used_out)
{
	if (!w || !w->weights || !cmd_buf || !IS_ALIGNED((uintptr_t)cmd_buf, W4A8_CACHE_LINE) ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = effective_core_mask(core_mask, avail, w->n / W4A8_N_BLOCK);
	if (eff_mask == 0U) {
		return -ENODEV;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		k_mutex_unlock(&w4a8_lock);
		return -ENODEV;
	}
	uint32_t feat_phys = g_ws.feat_phys;
	size_t feat_bytes = g_ws.feat_bytes;
	uint32_t partial_phys = g_ws.partial_phys;
	size_t partial_bytes = g_ws.partial_bytes;
	k_mutex_unlock(&w4a8_lock);

	uint32_t cmd_base_phys;
	if (!range_to_phys32(cmd_buf, cmd_cap, &cmd_base_phys)) {
		return -EFAULT;
	}

	memset(w->baked, 0, sizeof(w->baked));
	memset(w->half_baked, 0, sizeof(w->half_baked));
	w->dpu_corr_f32 = NULL;
	w->dpu_coeff = NULL;
	w->dpu_silu_nrdma = NULL;
	w->dpu_up_coeff = NULL;
	w->dpu_w_shift = 0;
	w->dpu_up_w_shift = 0;
	w->dpu_n_tiles = 0U;
	memset(w->dpu_baked, 0, sizeof(w->dpu_baked));
	memset(w->dpu_silu_baked, 0, sizeof(w->dpu_silu_baked));

	size_t byte_cursor = 0U;
	uint8_t *dst_u8 = (uint8_t *)cmd_buf;

	for (uint32_t b = 0U; b < RKNPU_W4A8_BAKED_BUCKETS; ++b) {
		if (!(m_mask & BIT(b))) {
			continue;
		}
		uint32_t m_chunk = m_bucket_size(b);
		uint32_t m_hw = 2U * m_chunk;

		/* Skip buckets whose feature or partial buffers exceed the attached workspace. */
		size_t need_feat = 0U;
		for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
			uint32_t pk = MIN(w->k_tile, w->k - wave * w->k_tile);
			need_feat += ROUND_UP(((size_t)m_hw * pk) / 2U, W4A8_CACHE_LINE);
		}
		size_t need_part = MAX(ROUND_UP((size_t)w->n_waves * m_hw * w->n * sizeof(int16_t),
						W4A8_CACHE_LINE),
				       (size_t)W4A8_DPU_MIN_SYNC);
		if (need_feat > feat_bytes || need_part > partial_bytes) {
			continue;
		}

		uint32_t need_tasks = count_chain_tasks(w, eff_mask);
		size_t need_bytes = (size_t)need_tasks * W4A8_REGCMD_SLOT_BYTES;
		if (need_tasks == 0U || byte_cursor + need_bytes > cmd_cap) {
			memset(w->baked, 0, sizeof(w->baked));
			memset(w->half_baked, 0, sizeof(w->half_baked));
			return -ENOMEM;
		}

		uint32_t built_tasks = 0U;
		err = build_chains_into(w, m_chunk, eff_mask, feat_phys, partial_phys,
					(uint64_t *)(dst_u8 + byte_cursor),
					cmd_base_phys + (uint32_t)byte_cursor,
					need_tasks, w->baked[b].chains, &built_tasks);
		if (err != 0) {
			memset(w->baked, 0, sizeof(w->baked));
			memset(w->half_baked, 0, sizeof(w->half_baked));
			return err;
		}

		w->baked[b].core_mask = eff_mask;
		w->baked[b].feat_phys = feat_phys;
		w->baked[b].partial_phys = partial_phys;
		w->baked[b].m_chunk = m_chunk;
		w->baked[b].valid = true;
		byte_cursor += ROUND_UP((size_t)built_tasks * W4A8_REGCMD_SLOT_BYTES,
					W4A8_CACHE_LINE);
	}

	/* Pre-bake split-half M=1 chains for async CPU/NPU overlap on large vocab heads. */
	if ((m_mask & BIT(0)) && w->baked[0].valid && w4a8_can_split_half(w)) {
		uint32_t half_n = w->n / 2U;
		uint32_t half_tasks = count_chain_tasks_range(w, half_n, eff_mask);
		size_t half_bytes = ROUND_UP((size_t)half_tasks * W4A8_REGCMD_SLOT_BYTES,
					     W4A8_CACHE_LINE);

		if (half_tasks > 0U && byte_cursor + 2U * half_bytes <= cmd_cap) {
			for (uint32_t h = 0U; h < 2U; ++h) {
				uint32_t built = 0U;

				err = build_chains_range_into(
					w, 1U, h * half_n, half_n, eff_mask,
					feat_phys, partial_phys,
					(uint64_t *)(dst_u8 + byte_cursor),
					cmd_base_phys + (uint32_t)byte_cursor,
					half_tasks, w->half_baked[h].chains, &built);
				if (err != 0) {
					memset(w->half_baked, 0, sizeof(w->half_baked));
					break;
				}
				w->half_baked[h].core_mask = eff_mask;
				w->half_baked[h].feat_phys = feat_phys;
				w->half_baked[h].partial_phys = partial_phys;
				w->half_baked[h].m_chunk = 1U;
				w->half_baked[h].valid = true;
				byte_cursor += ROUND_UP((size_t)built * W4A8_REGCMD_SLOT_BYTES,
							W4A8_CACHE_LINE);
			}
		}
	}

	/* Pre-bake W4A8 Conv-Reduce + DPU_RDMA dequant/SiLU chains for M=1 and M=3. */
	if (w->n <= RKNPU_DPU_MAX_CHANNELS && w->n_waves <= 16U &&
	    partial_bytes >= W4A8_DPU_MIN_PART_BYTES) {
		uint32_t n_tiles = w4a8_dpu_compute_tiles(w, eff_mask, w->dpu_tiles);
		uint32_t conv_wt_phys = 0U;

		if (n_tiles > 0U && rknpu_dpu_get_w4_conv_wt_phys(w->n_waves, &conv_wt_phys) == 0) {
			size_t corr_b = ROUND_UP((size_t)w->n * sizeof(float), W4A8_CACHE_LINE);
			size_t coeff_b = ROUND_UP((size_t)w->n * sizeof(uint32_t), W4A8_CACHE_LINE);

			if (byte_cursor + corr_b + coeff_b <= cmd_cap) {
				float *corr_ptr = (float *)(dst_u8 + byte_cursor);
				uint32_t *coeff_ptr = (uint32_t *)(dst_u8 + byte_cursor + corr_b);
				uint32_t corr_phys = 0U, coeff_phys = 0U;
				int32_t w_sh = rknpu_dpu_compute_w_shift(w->scales, w->n);
				float factor = ldexpf(1.0f, (int)w_sh);

				/* Pack per-tile [Surface 0 | Surface 1] matching Conv-Reduce layout. */
				for (uint32_t t = 0U; t < n_tiles; ++t) {
					uint32_t t0 = w->dpu_tiles[t].col0;
					uint32_t tn = w->dpu_tiles[t].cols;
					uint32_t half = tn / 2U;

					for (uint32_t b = 0U; b < tn / 8U; ++b) {
						for (uint32_t l = 0U; l < 4U; ++l) {
							uint32_t c0 = t0 + b * 8U + l;
							uint32_t c1 = c0 + 4U;

							corr_ptr[t0 + b * 4U + l] =
								(float)w->corrections[c0];
							corr_ptr[t0 + half + b * 4U + l] =
								(float)w->corrections[c1];
							coeff_ptr[t0 + b * 4U + l] =
								(uint32_t)rknpu_dpu_f32_to_f16_bits(
									w->scales[c0] * factor);
							coeff_ptr[t0 + half + b * 4U + l] =
								(uint32_t)rknpu_dpu_f32_to_f16_bits(
									w->scales[c1] * factor);
						}
					}
				}

				if (range_to_phys32(corr_ptr, corr_b, &corr_phys) &&
				    range_to_phys32(coeff_ptr, coeff_b, &coeff_phys)) {
					w->dpu_corr_f32 = corr_ptr;
					w->dpu_coeff = coeff_ptr;
					w->dpu_w_shift = w_sh;
					w->dpu_n_tiles = n_tiles;
					byte_cursor += corr_b + coeff_b;

					uint32_t nrdma_phys = 0U, up_coeff_phys = 0U;
					bool silu_ok = w4a8_dpu_is_silu_eligible(w, w->dpu_tiles,
										 n_tiles);

					if (silu_ok) {
						uint32_t half_n = w->n / 2U;
						size_t nb = ROUND_UP((size_t)(half_n / 4U) * 8U *
								     sizeof(uint16_t),
								     W4A8_CACHE_LINE);
						size_t ub = ROUND_UP((size_t)half_n *
								     sizeof(uint32_t),
								     W4A8_CACHE_LINE);

						if (byte_cursor + nb + ub <= cmd_cap) {
							uint16_t *nrdma_ptr =
								(uint16_t *)(dst_u8 + byte_cursor);
							uint32_t *up_ptr =
								(uint32_t *)(dst_u8 + byte_cursor +
									     nb);
							int32_t u_sh = rknpu_dpu_compute_w_shift(
								w->scales + half_n, half_n);
							float u_fac = ldexpf(1.0f, (int)u_sh);

							for (uint32_t t = 0U; t < n_tiles; ++t) {
								uint32_t t0 = w->dpu_tiles[t].col0;
								uint32_t tn = w->dpu_tiles[t].cols;
								uint32_t half = tn / 2U;

								if (t0 < half_n) {
									for (uint32_t b = 0U;
									     b < tn / 8U; ++b) {
										uint16_t *g0 = nrdma_ptr +
											((size_t)(t0 + b * 4U) / 4U) * 8U;
										uint16_t *g1 = nrdma_ptr +
											((size_t)(t0 + half + b * 4U) / 4U) * 8U;
										for (uint32_t l = 0U; l < 4U; ++l) {
											g0[l] = rknpu_dpu_f32_to_f16_bits(
												w->scales[t0 + b * 8U + l] *
												RKNPU_DPU_SILU_LUT_SCALE);
											g0[4U + l] = 0U;
											g1[l] = rknpu_dpu_f32_to_f16_bits(
												w->scales[t0 + b * 8U + 4U + l] *
												RKNPU_DPU_SILU_LUT_SCALE);
											g1[4U + l] = 0U;
										}
									}
								} else {
									uint32_t u0 = t0 - half_n;

									for (uint32_t b = 0U;
									     b < tn / 8U; ++b) {
										for (uint32_t l = 0U; l < 4U; ++l) {
											up_ptr[u0 + b * 4U + l] =
												(uint32_t)rknpu_dpu_f32_to_f16_bits(
													w->scales[t0 + b * 8U + l] * u_fac);
											up_ptr[u0 + half + b * 4U + l] =
												(uint32_t)rknpu_dpu_f32_to_f16_bits(
													w->scales[t0 + b * 8U + 4U + l] * u_fac);
										}
									}
								}
							}

							if (range_to_phys32(nrdma_ptr, nb,
									    &nrdma_phys) &&
							    range_to_phys32(up_ptr, ub,
									    &up_coeff_phys)) {
								w->dpu_silu_nrdma = nrdma_ptr;
								w->dpu_up_coeff = up_ptr;
								w->dpu_up_w_shift = u_sh;
								byte_cursor += nb + ub;
							} else {
								silu_ok = false;
							}
						} else {
							silu_ok = false;
						}
					}

					static const uint32_t dpu_ms[2] = { 1U, 3U };

					for (uint32_t di = 0U; di < 2U; ++di) {
						uint32_t dm = dpu_ms[di];
						uint32_t pcnt = 0U;
						size_t cbytes = w4a8_dpu_chain_bytes_and_patches(
							w, w->dpu_tiles, n_tiles, dm, false, &pcnt);
						size_t pbytes = ROUND_UP(
							(size_t)pcnt *
								sizeof(struct rknpu_dpu_row_patch),
							W4A8_CACHE_LINE);

						if (byte_cursor + cbytes + pbytes <= cmd_cap) {
							uint8_t *cp = dst_u8 + byte_cursor;
							uint32_t c_phys = 0U;
							struct rknpu_dpu_row_patch *pp =
								(struct rknpu_dpu_row_patch *)(cp + cbytes);
							uint32_t p_used = 0U;
							size_t b_used = 0U;

							if (range_to_phys32(cp, cbytes, &c_phys) &&
							    w4a8_dpu_build_chains(
								    w, w->dpu_tiles, n_tiles, dm,
								    eff_mask, false, feat_phys,
								    partial_phys, corr_phys,
								    coeff_phys, 0U, 0U,
								    conv_wt_phys, cp, c_phys,
								    cbytes, pp, pcnt,
								    w->dpu_baked[di].chains,
								    &p_used, &b_used) == 0) {
								w->dpu_baked[di].patches = pp;
								w->dpu_baked[di].patch_count = p_used;
								w->dpu_baked[di].core_mask = eff_mask;
								w->dpu_baked[di].feat_phys = feat_phys;
								w->dpu_baked[di].partial_phys = partial_phys;
								w->dpu_baked[di].m_chunk = dm;
								w->dpu_baked[di].is_silu = false;
								w->dpu_baked[di].valid = true;
								byte_cursor += cbytes + pbytes;
							}
						}

						if (silu_ok) {
							cbytes = w4a8_dpu_chain_bytes_and_patches(
								w, w->dpu_tiles, n_tiles, dm,
								true, &pcnt);
							pbytes = ROUND_UP(
								(size_t)pcnt *
									sizeof(struct rknpu_dpu_row_patch),
								W4A8_CACHE_LINE);

							if (byte_cursor + cbytes + pbytes <= cmd_cap) {
								uint8_t *cp = dst_u8 + byte_cursor;
								uint32_t c_phys = 0U;
								struct rknpu_dpu_row_patch *pp =
									(struct rknpu_dpu_row_patch *)(cp + cbytes);
								uint32_t p_used = 0U;
								size_t b_used = 0U;

								if (range_to_phys32(cp, cbytes, &c_phys) &&
								    w4a8_dpu_build_chains(
									    w, w->dpu_tiles, n_tiles,
									    dm, eff_mask, true,
									    feat_phys, partial_phys,
									    corr_phys, coeff_phys,
									    nrdma_phys,
									    up_coeff_phys,
									    conv_wt_phys, cp,
									    c_phys, cbytes, pp,
									    pcnt,
									    w->dpu_silu_baked[di].chains,
									    &p_used, &b_used) == 0) {
									w->dpu_silu_baked[di].patches = pp;
									w->dpu_silu_baked[di].patch_count = p_used;
									w->dpu_silu_baked[di].core_mask = eff_mask;
									w->dpu_silu_baked[di].feat_phys = feat_phys;
									w->dpu_silu_baked[di].partial_phys = partial_phys;
									w->dpu_silu_baked[di].m_chunk = dm;
									w->dpu_silu_baked[di].is_silu = true;
									w->dpu_silu_baked[di].valid = true;
									byte_cursor += cbytes + pbytes;
								}
							}
						}
					}
				}
			}
		}
	}

	if (byte_cursor > 0U) {
		err = rknpu_cache_clean(cmd_base_phys, byte_cursor);
		if (err != 0) {
			memset(w->baked, 0, sizeof(w->baked));
			memset(w->half_baked, 0, sizeof(w->half_baked));
			return err;
		}
	}

	if (used_out) {
		*used_out = byte_cursor;
	}
	return 0;
}

/* Compute dynamic per-token activation scales and check for non-finite values. */
static int compute_activation_scales(const float *a, uint32_t m, uint32_t k,
				     float *scales, float *inv_scales)
{
	uint64_t start = rknpu_trace_start();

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
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_QUANT, m);
	return 0;
}

struct w4a8_quant_a_ctx {
	const float *a;
	const float *inv_scales;
	uint8_t *feat_base;
	uint32_t m_chunk;
	uint32_t k;
	uint32_t k_tile;
	uint32_t n_waves;
	size_t wave_in_off[W4A8_MAX_WAVES];
};

static void quant_pack_a_row_block(const struct w4a8_quant_a_ctx *ctx,
				   uint32_t w, uint32_t kb)
{
	uint32_t k0 = w * ctx->k_tile;
	uint32_t m_hw = 2U * ctx->m_chunk;
	uint8_t *wave_dst = ctx->feat_base + ctx->wave_in_off[w];

	for (uint32_t r = 0U; r < ctx->m_chunk; ++r) {
		const float *src = ctx->a + (size_t)r * ctx->k + k0 + kb * 32U;
		float inv = ctx->inv_scales[r];
		uint8_t *high = wave_dst + ((size_t)kb * m_hw + (size_t)(2U * r)) * 16U;
		uint8_t *low = high + 16U;

#if defined(__aarch64__) && defined(__ARM_NEON)
		uint8x16_t m15 = vdupq_n_u8(15U);
		uint8x16_t m8 = vdupq_n_u8(8U);

		uint8x16_t q0 = vreinterpretq_u8_s8(neon_quant16_f32_s8(src, inv));
		neon_pack16_nibbles(vshrq_n_u8(q0, 4), high);
		neon_pack16_nibbles(veorq_u8(vandq_u8(q0, m15), m8), low);

		uint8x16_t q1 = vreinterpretq_u8_s8(neon_quant16_f32_s8(src + 16U, inv));
		neon_pack16_nibbles(vshrq_n_u8(q1, 4), high + 8U);
		neon_pack16_nibbles(veorq_u8(vandq_u8(q1, m15), m8), low + 8U);
#else
		for (uint32_t j = 0U; j < 32U; ++j) {
			float scaled = roundf(src[j] * inv);
			int code = (scaled < -127.0f) ? -127
						      : ((scaled > 127.0f) ? 127 : (int)scaled);
			uint8_t q = (uint8_t)code;
			uint8_t h = q >> 4;
			uint8_t l = (q & 0x0fU) ^ 0x08U;

			if (j & 1U) {
				high[j >> 1] |= h;
				low[j >> 1] |= l;
			} else {
				high[j >> 1] = (uint8_t)(h << 4);
				low[j >> 1] = (uint8_t)(l << 4);
			}
		}
#endif
	}
}

static void w4a8_quant_a_worker(void *arg, uint32_t kb_start, uint32_t kb_end)
{
	const struct w4a8_quant_a_ctx *ctx = arg;

	for (uint32_t gkb = kb_start; gkb < kb_end; ++gkb) {
		uint32_t k_pos = gkb * 32U;
		uint32_t w = k_pos / ctx->k_tile;
		uint32_t local_kb = (k_pos - w * ctx->k_tile) / 32U;

		quant_pack_a_row_block(ctx, w, local_kb);
	}
}

/*
 * Submit one m_chunk on RK3588 NPU using pre-baked PC regcmd chains when matched,
 * or dynamic regcmd chains with a single coalesced regcmd cache clean.
 * Pre-submit output invalidation is eliminated (partial pool is CPU read-only);
 * post-submit invalidation is performed per-thread in 4 KiB chunks by consumers.
 */
static int submit_w4a8_chunk_locked(const struct rknpu_w4a8_matrix *w,
				    uint32_t m_chunk, size_t total_feat_bytes,
				    uint32_t partial_phys,
				    uint32_t core_mask, uint32_t submit_flags)
{
	uint32_t avail = rknpu_active_core_mask();
	uint32_t n_blocks = w->n / W4A8_N_BLOCK;
	uint32_t eff_mask = effective_core_mask(core_mask, avail, n_blocks);

	if (eff_mask == 0U) {
		return -ENODEV;
	}

	/* Fast path: static pre-baked PC regcmd chains (zero CPU build & zero regcmd clean). */
	int b = m_bucket_idx(m_chunk);
	if (b >= 0 && w->baked[b].valid &&
	    w->baked[b].core_mask == eff_mask &&
	    w->baked[b].feat_phys == g_ws.feat_phys &&
	    w->baked[b].partial_phys == partial_phys) {
		int err = rknpu_cache_clean(g_ws.feat_phys, total_feat_bytes);
		if (err != 0) {
			return err;
		}
		return rknpu_submit_chain(eff_mask, w->baked[b].chains,
					  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					  RKNPU_SUBMIT_TIMEOUT_US, NULL);
	}

	/* Fallback path: build dynamic regcmds into workspace with single coalesced clean. */
	struct rknpu_core_chain chains[RKNPU_MAX_CORES];
	int err = build_chains_into(w, m_chunk, eff_mask, g_ws.feat_phys, partial_phys,
				    g_ws.regcmd, g_ws.regcmd_phys, g_ws.max_tasks,
				    chains, NULL);
	if (err != 0) {
		return err;
	}

	err = rknpu_cache_clean(g_ws.feat_phys, total_feat_bytes);
	if (err != 0) {
		return err;
	}

	uint32_t flags = submit_flags & ~RKNPU_SUBMIT_NO_CLEAN;
	return rknpu_submit_chain(eff_mask, chains, flags, RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

static inline void invd_partial_g16_chunk(const int16_t *p0_base, size_t wstride,
					  uint32_t n_waves, uint32_t m_chunk,
					  uint32_t g16_blk, uint32_t g16_cnt)
{
	size_t off_s16 = (size_t)g16_blk * 32U * m_chunk;
	size_t bytes = (size_t)g16_cnt * 64U * m_chunk;
	uint64_t start = rknpu_trace_start();

	for (uint32_t w = 0U; w < n_waves; ++w) {
		sys_cache_data_invd_range((void *)(uintptr_t)(p0_base + w * wstride + off_s16),
					  bytes);
	}
	rknpu_trace_end(start, RKNPU_TRK_DMA, OP_CACHE_INV, n_waves * bytes);
}

struct w4a8_recon_ctx {
	const int16_t *partial_base;
	const int32_t *corrections;
	const float *w_scales;
	const float *a_scales;
	float *out;
	size_t wave_stride_s16;
	uint32_t m_chunk;
	uint32_t n;
	uint32_t ldo;
	uint32_t n_waves;
	bool add_residual;
};

static void w4a8_recon_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	const struct w4a8_recon_ctx *ctx = arg;
	uint32_t m_chunk = ctx->m_chunk;
	uint32_t n_waves = ctx->n_waves;
	size_t wstride = ctx->wave_stride_s16;
	const int16_t *p0_base = ctx->partial_base;
	const int16_t *p1_base = (n_waves >= 2U) ? (p0_base + wstride) : NULL;
	uint32_t chunk_g16 = MAX(1U, 64U / m_chunk); /* <= 4 KiB per wave */

	for (uint32_t blk = g16_start; blk < g16_end; blk += chunk_g16) {
		uint32_t end = MIN(blk + chunk_g16, g16_end);

		invd_partial_g16_chunk(p0_base, wstride, n_waves, m_chunk, blk, end - blk);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 2U;
			const int32_t *corr = ctx->corrections + n0;
			const float *ws = ctx->w_scales + n0;

#if defined(__aarch64__) && defined(__ARM_NEON)
			int32x4_t c0 = vld1q_s32(corr);
			int32x4_t c1 = vld1q_s32(corr + 4);
			int32x4_t c2 = vld1q_s32(corr + 8);
			int32x4_t c3 = vld1q_s32(corr + 12);
			float32x4_t w0 = vld1q_f32(ws);
			float32x4_t w1 = vld1q_f32(ws + 4);
			float32x4_t w2 = vld1q_f32(ws + 8);
			float32x4_t w3 = vld1q_f32(ws + 12);

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				size_t idx0 = ((size_t)nb0 * m_chunk + r) * 16U;
				size_t idx1 = ((size_t)(nb0 + 1U) * m_chunk + r) * 16U;
				int32x4_t v0, v1, v2, v3;

				if (n_waves == 1U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else if (n_waves == 2U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));

					h0 = vld1q_s16(p1_base + idx0);
					l0 = vld1q_s16(p1_base + idx0 + 8U);
					h1 = vld1q_s16(p1_base + idx1);
					l1 = vld1q_s16(p1_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else {
					v0 = c0;
					v1 = c1;
					v2 = c2;
					v3 = c3;
					for (uint32_t w = 0U; w < n_waves; ++w) {
						const int16_t *pw = p0_base + w * wstride;
						int16x8_t h0 = vld1q_s16(pw + idx0);
						int16x8_t l0 = vld1q_s16(pw + idx0 + 8U);
						int16x8_t h1 = vld1q_s16(pw + idx1);
						int16x8_t l1 = vld1q_s16(pw + idx1 + 8U);

						v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
							       vget_low_s16(l0));
						v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
							       vget_high_s16(l0));
						v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
							       vget_low_s16(l1));
						v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
							       vget_high_s16(l1));
					}
				}

				float32x4_t as = vdupq_n_f32(ctx->a_scales[r]);
				float32x4_t y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v0), as), w0);
				float32x4_t y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v1), as), w1);
				float32x4_t y2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v2), as), w2);
				float32x4_t y3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v3), as), w3);
				float *dst = ctx->out + (size_t)r * ctx->ldo + n0;

				if (ctx->add_residual) {
					y0 = vaddq_f32(vld1q_f32(dst), y0);
					y1 = vaddq_f32(vld1q_f32(dst + 4), y1);
					y2 = vaddq_f32(vld1q_f32(dst + 8), y2);
					y3 = vaddq_f32(vld1q_f32(dst + 12), y3);
				}
				vst1q_f32(dst, y0);
				vst1q_f32(dst + 4, y1);
				vst1q_f32(dst + 8, y2);
				vst1q_f32(dst + 12, y3);
			}
#else
			for (uint32_t r = 0U; r < m_chunk; ++r) {
				float *dst = ctx->out + (size_t)r * ctx->ldo + n0;
				float as = ctx->a_scales[r];

				for (uint32_t sub = 0U; sub < 2U; ++sub) {
					size_t idx = ((size_t)(nb0 + sub) * m_chunk + r) * 16U;

					for (uint32_t j = 0U; j < 8U; ++j) {
						int64_t acc = corr[sub * 8U + j];

						for (uint32_t w = 0U; w < n_waves; ++w) {
							const int16_t *p = p0_base + w * wstride + idx;
							acc += 16LL * (int64_t)p[j] +
							       (int64_t)p[8U + j];
						}
						float y = ((float)(int32_t)acc * as) *
							  ws[sub * 8U + j];
						dst[sub * 8U + j] = ctx->add_residual
									    ? (dst[sub * 8U + j] + y)
									    : y;
					}
				}
			}
#endif
		}
	}
}

static int quant_and_submit_locked(const struct rknpu_w4a8_matrix *w,
				   const float *a, const float *a_inv,
				   uint32_t m_chunk, uint32_t core_mask,
				   uint32_t submit_flags)
{
	uint32_t m_hw = 2U * m_chunk;
	struct w4a8_quant_a_ctx qctx = {
		.a = a,
		.inv_scales = a_inv,
		.feat_base = g_ws.feat,
		.m_chunk = m_chunk,
		.k = w->k,
		.k_tile = w->k_tile,
		.n_waves = w->n_waves,
	};

	size_t foff = 0U;
	for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
		uint32_t k0 = wave * w->k_tile;
		uint32_t pk = MIN(w->k_tile, w->k - k0);

		qctx.wave_in_off[wave] = foff;
		foff += ROUND_UP(((size_t)m_hw * pk) / 2U, W4A8_CACHE_LINE);
	}
	if (foff > g_ws.feat_bytes) {
		return -ENOMEM;
	}

	uint32_t total_kb = w->k / W4A8_K_BLOCK;
	uint32_t quant_threads = (m_chunk >= 2U && (uint64_t)m_chunk * w->k >= 8192ULL) ? 4U : 1U;
	RKNPU_TRACE_CPU(OP_QUANT, m_chunk,
			w4a8_par_for(total_kb, quant_threads, w4a8_quant_a_worker, &qctx));

	return submit_w4a8_chunk_locked(w, m_chunk, foff, g_ws.partial_phys,
					core_mask, submit_flags);
}

static int w4a8_dpu_submit_from_feat_locked(const struct rknpu_w4a8_matrix *w,
					    uint32_t m_chunk, size_t total_feat_bytes,
					    const float *a_scales, uint32_t core_mask,
					    uint32_t submit_flags, bool is_silu)
{
	uint32_t avail = rknpu_active_core_mask();
	uint32_t eff_mask = effective_core_mask(core_mask, avail, w->n / W4A8_N_BLOCK);

	if (eff_mask == 0U || g_ws.partial_bytes < W4A8_DPU_MIN_PART_BYTES) {
		return -ENODEV;
	}

	int err = rknpu_cache_clean(g_ws.feat_phys, total_feat_bytes);

	if (err != 0) {
		return err;
	}

	int db = (m_chunk == 1U) ? 0 : ((m_chunk == 3U) ? 1 : -1);
	const struct rknpu_w4a8_dpu_baked *bc =
		(db >= 0) ? (is_silu ? &w->dpu_silu_baked[db] : &w->dpu_baked[db]) : NULL;

	if (bc && bc->valid && bc->core_mask == eff_mask &&
	    bc->feat_phys == g_ws.feat_phys && bc->partial_phys == g_ws.partial_phys) {
		rknpu_dpu_patch_rows(bc->patches, bc->patch_count, a_scales, m_chunk,
				     w->dpu_w_shift, w->dpu_up_w_shift);
		return rknpu_submit_chain(eff_mask, bc->chains,
					  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
					  RKNPU_SUBMIT_TIMEOUT_US, NULL);
	}

	/* Dynamic fallback reusing the exact baked tile table for 1-core vs 3-core parity. */
	uint32_t corr_phys = 0U, coeff_phys = 0U, nrdma_phys = 0U, up_coeff_phys = 0U;
	uint32_t conv_wt_phys = 0U;

	if (!w->dpu_corr_f32 || !w->dpu_coeff || w->dpu_n_tiles == 0U ||
	    !range_to_phys32(w->dpu_corr_f32, (uint64_t)w->n * sizeof(float), &corr_phys) ||
	    !range_to_phys32(w->dpu_coeff, (uint64_t)w->n * sizeof(uint32_t), &coeff_phys) ||
	    rknpu_dpu_get_w4_conv_wt_phys(w->n_waves, &conv_wt_phys) != 0) {
		return -EFAULT;
	}
	if (is_silu) {
		uint32_t half_n = w->n / 2U;

		if (!w->dpu_silu_nrdma || !w->dpu_up_coeff ||
		    !range_to_phys32(w->dpu_silu_nrdma,
				     (uint64_t)(half_n / 4U) * 8U * sizeof(uint16_t),
				     &nrdma_phys) ||
		    !range_to_phys32(w->dpu_up_coeff, (uint64_t)half_n * sizeof(uint32_t),
				     &up_coeff_phys)) {
			return -EFAULT;
		}
	}

	struct rknpu_core_chain dyn_chains[RKNPU_MAX_CORES];
	uint32_t p_used = 0U;
	size_t b_used = 0U;
	size_t reg_cap = (size_t)g_ws.max_tasks * W4A8_REGCMD_SLOT_BYTES;

	err = w4a8_dpu_build_chains(w, w->dpu_tiles, w->dpu_n_tiles, m_chunk, eff_mask, is_silu,
				    g_ws.feat_phys, g_ws.partial_phys, corr_phys, coeff_phys,
				    nrdma_phys, up_coeff_phys, conv_wt_phys,
				    (uint8_t *)g_ws.regcmd, g_ws.regcmd_phys, reg_cap,
				    g_w4_dyn_patches, W4A8_DPU_DYN_PATCH_CAP,
				    dyn_chains, &p_used, &b_used);
	if (err != 0) {
		return err;
	}
	rknpu_dpu_patch_rows(g_w4_dyn_patches, p_used, a_scales, m_chunk,
			     w->dpu_w_shift, w->dpu_up_w_shift);
	err = rknpu_cache_clean(g_ws.regcmd_phys, b_used);
	if (err != 0) {
		return err;
	}
	return rknpu_submit_chain(eff_mask, dyn_chains,
				  submit_flags | RKNPU_SUBMIT_NO_CLEAN,
				  RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

static int w4a8_dpu_deinterleave_out_locked(const struct rknpu_w4a8_matrix *w,
					    float *out, uint32_t m_chunk, uint32_t ldo,
					    bool add_residual)
{
	uint32_t out_phys = g_ws.partial_phys + W4A8_DPU_OUT_OFFSET;
	size_t out_bytes = MAX(ROUND_UP((size_t)m_chunk * w->n * sizeof(float), W4A8_CACHE_LINE),
			       W4A8_DPU_MIN_SYNC);
	int err = rknpu_cache_invalidate(out_phys, out_bytes);

	if (err != 0) {
		return err;
	}
	const float *src = (const float *)((const uint8_t *)g_ws.partial + W4A8_DPU_OUT_OFFSET);

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		const float *sr = src + (size_t)r * w->n;
		float *dr = out + (size_t)r * ldo;

		for (uint32_t t = 0U; t < w->dpu_n_tiles; ++t) {
			uint32_t t0 = w->dpu_tiles[t].col0;
			uint32_t tn = w->dpu_tiles[t].cols;
			uint32_t half = tn / 2U;
			const float *s0 = sr + t0;
			const float *s1 = s0 + half;
			float *dp = dr + t0;

			if (!add_residual) {
				for (uint32_t b = 0U; b < tn / 8U; ++b) {
#if defined(__aarch64__) && defined(__ARM_NEON)
					vst1q_f32(dp + b * 8U, vld1q_f32(s0 + b * 4U));
					vst1q_f32(dp + b * 8U + 4U, vld1q_f32(s1 + b * 4U));
#else
					memcpy(dp + b * 8U, s0 + b * 4U, 16U);
					memcpy(dp + b * 8U + 4U, s1 + b * 4U, 16U);
#endif
				}
			} else {
				for (uint32_t b = 0U; b < tn / 8U; ++b) {
#if defined(__aarch64__) && defined(__ARM_NEON)
					vst1q_f32(dp + b * 8U,
						  vaddq_f32(vld1q_f32(dp + b * 8U),
							    vld1q_f32(s0 + b * 4U)));
					vst1q_f32(dp + b * 8U + 4U,
						  vaddq_f32(vld1q_f32(dp + b * 8U + 4U),
							    vld1q_f32(s1 + b * 4U)));
#else
					for (uint32_t l = 0U; l < 4U; ++l) {
						dp[b * 8U + l] += s0[b * 4U + l];
						dp[b * 8U + 4U + l] += s1[b * 4U + l];
					}
#endif
				}
			}
		}
	}
	return 0;
}

static int w4a8_dpu_silu_mul_deinterleave_locked(const struct rknpu_w4a8_matrix *gate_up,
						 float *middle, uint32_t m_chunk, uint32_t f_dim)
{
	uint32_t out_phys = g_ws.partial_phys + W4A8_DPU_OUT_OFFSET;
	size_t out_bytes = MAX(ROUND_UP((size_t)m_chunk * gate_up->n * sizeof(float),
					W4A8_CACHE_LINE), W4A8_DPU_MIN_SYNC);
	int err = rknpu_cache_invalidate(out_phys, out_bytes);

	if (err != 0) {
		return err;
	}
	const float *src = (const float *)((const uint8_t *)g_ws.partial + W4A8_DPU_OUT_OFFSET);

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		const float *sr = src + (size_t)r * gate_up->n;
		float *mr = middle + (size_t)r * f_dim;
		float maxabs = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
		float32x4_t vmax = vdupq_n_f32(0.0f);
#endif
		for (uint32_t t = 0U; t < gate_up->dpu_n_tiles / 2U; ++t) {
			uint32_t t0 = gate_up->dpu_tiles[t].col0;
			uint32_t tn = gate_up->dpu_tiles[t].cols;
			uint32_t half = tn / 2U;
			const float *g0 = sr + t0;
			const float *g1 = g0 + half;
			const float *u0 = sr + f_dim + t0;
			const float *u1 = u0 + half;
			float *dp = mr + t0;

			for (uint32_t b = 0U; b < tn / 8U; ++b) {
#if defined(__aarch64__) && defined(__ARM_NEON)
				float32x4_t y0 = vmulq_f32(vld1q_f32(g0 + b * 4U),
							   vld1q_f32(u0 + b * 4U));
				float32x4_t y1 = vmulq_f32(vld1q_f32(g1 + b * 4U),
							   vld1q_f32(u1 + b * 4U));

				vst1q_f32(dp + b * 8U, y0);
				vst1q_f32(dp + b * 8U + 4U, y1);
				vmax = vmaxq_f32(vmax, vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1)));
#else
				for (uint32_t l = 0U; l < 4U; ++l) {
					float y0 = g0[b * 4U + l] * u0[b * 4U + l];
					float y1 = g1[b * 4U + l] * u1[b * 4U + l];

					dp[b * 8U + l] = y0;
					dp[b * 8U + 4U + l] = y1;
					maxabs = MAX(maxabs, MAX(fabsf(y0), fabsf(y1)));
				}
#endif
			}
		}
#if defined(__aarch64__) && defined(__ARM_NEON)
		maxabs = vmaxvq_f32(vmax);
#endif
		if (!isfinite(maxabs)) {
			return -EINVAL;
		}
		float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);

		g_ws.ffn_scale[r] = s;
		g_ws.ffn_inv[r] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	}
	return 0;
}

static int quant_pack_feat_only_locked(const struct rknpu_w4a8_matrix *w,
				       const float *a, const float *a_inv,
				       uint32_t m_chunk, size_t *feat_bytes_out)
{
	uint32_t m_hw = 2U * m_chunk;
	struct w4a8_quant_a_ctx qctx = {
		.a = a,
		.inv_scales = a_inv,
		.feat_base = g_ws.feat,
		.m_chunk = m_chunk,
		.k = w->k,
		.k_tile = w->k_tile,
		.n_waves = w->n_waves,
	};

	size_t foff = 0U;
	for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
		uint32_t k0 = wave * w->k_tile;
		uint32_t pk = MIN(w->k_tile, w->k - k0);

		qctx.wave_in_off[wave] = foff;
		foff += ROUND_UP(((size_t)m_hw * pk) / 2U, W4A8_CACHE_LINE);
	}
	if (foff > g_ws.feat_bytes) {
		return -ENOMEM;
	}

	uint32_t total_kb = w->k / W4A8_K_BLOCK;
	uint32_t quant_threads = (m_chunk >= 2U && (uint64_t)m_chunk * w->k >= 8192ULL) ? 4U : 1U;

	RKNPU_TRACE_CPU(OP_QUANT, m_chunk,
			w4a8_par_for(total_kb, quant_threads, w4a8_quant_a_worker, &qctx));
	*feat_bytes_out = foff;
	return 0;
}

static int run_w4a8_prescaled_locked(const struct rknpu_w4a8_matrix *w,
				     const float *a, const float *a_scales,
				     const float *a_inv, float *out,
				     uint32_t m_chunk, uint32_t ldo,
				     uint32_t core_mask, uint32_t submit_flags,
				     bool add_residual)
{
	if (rknpu_dpu_should_use_w4_linear(m_chunk, w->n, w->n_waves) &&
	    w->dpu_coeff != NULL && g_ws.partial_bytes >= W4A8_DPU_MIN_PART_BYTES) {
		size_t foff = 0U;
		int err = quant_pack_feat_only_locked(w, a, a_inv, m_chunk, &foff);

		if (err != 0) {
			return err;
		}
		err = w4a8_dpu_submit_from_feat_locked(w, m_chunk, foff, a_scales,
						       core_mask, submit_flags, false);
		if (err != 0) {
			return err;
		}
		RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
				err = w4a8_dpu_deinterleave_out_locked(w, out, m_chunk, ldo,
								       add_residual));
		return err;
	}

	int err = quant_and_submit_locked(w, a, a_inv, m_chunk, core_mask, submit_flags);
	if (err != 0) {
		return err;
	}

	struct w4a8_recon_ctx rctx = {
		.partial_base = g_ws.partial,
		.corrections = w->corrections,
		.w_scales = w->scales,
		.a_scales = a_scales,
		.out = out,
		.wave_stride_s16 = (size_t)(2U * m_chunk) * w->n,
		.m_chunk = m_chunk,
		.n = w->n,
		.ldo = ldo,
		.n_waves = w->n_waves,
		.add_residual = add_residual,
	};

	uint32_t recon_threads = ((uint64_t)m_chunk * w->n >= 4096ULL) ? 4U : 1U;
	RKNPU_TRACE_CPU(OP_DEQUANT, m_chunk,
			w4a8_par_for(w->n / 16U, recon_threads, w4a8_recon_worker, &rctx));
	return 0;
}

static uint32_t compute_max_m_chunk(uint32_t k, uint32_t n, uint32_t n_waves)
{
	size_t feat_per_row = (size_t)k + (size_t)n_waves * W4A8_CACHE_LINE;
	uint32_t max_m_feat = (uint32_t)(g_ws.feat_bytes / feat_per_row);
	size_t part_per_row = (size_t)n_waves * 2U * (size_t)n * sizeof(int16_t);
	uint32_t max_m_part = (part_per_row > 0U && g_ws.partial_bytes >= W4A8_DPU_MIN_SYNC)
				      ? (uint32_t)(g_ws.partial_bytes / part_per_row)
				      : 0U;

	return MIN(W4A8_MAX_M_LOGICAL_CHUNK, MIN(max_m_feat, max_m_part));
}

int rknpu_w4a8_run_f32(const struct rknpu_w4a8_matrix *w, const float *a,
		       float *out, uint32_t m, uint32_t ldo,
		       uint32_t core_mask, uint32_t submit_flags,
		       bool add_residual)
{
	if (!w || !w->weights || !w->scales || !w->corrections || !a || !out ||
	    m == 0U || w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES || ldo < w->n) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t max_m = compute_max_m_chunk(w->k, w->n, w->n_waves);
	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}
	uint32_t step_m = (m > max_m && max_m >= 16U) ? round_down_pow2_u32(max_m) : max_m;

	for (uint32_t m0 = 0U; m0 < m; m0 += step_m) {
		uint32_t m_chunk = MIN(step_m, m - m0);
		const float *a_ptr = a + (size_t)m0 * w->k;
		float *out_ptr = out + (size_t)m0 * ldo;

		err = compute_activation_scales(a_ptr, m_chunk, w->k, g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}
		err = run_w4a8_prescaled_locked(w, a_ptr, g_ws.a_scale, g_ws.a_inv,
						out_ptr, m_chunk, ldo,
						core_mask, submit_flags, add_residual);
		if (err != 0) {
			goto out_unlock;
		}
	}

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

/* ============================================================================
 * Fused Gate+Up -> 4T Chunked invd + Register-Direct SwiGLU -> Down FFN
 * ============================================================================
 */

struct w4a8_swiglu_ctx {
	const int16_t *partial_base;
	const int32_t *corrections;
	const float *w_scales;
	const float *a_scales;
	float *middle;
	size_t wave_stride_s16;
	uint32_t m_chunk;
	uint32_t f_dim;
	uint32_t n_waves;
	atomic_t row_max_bits[W4A8_MAX_M_LOGICAL_CHUNK];
};

static inline void atomic_max_u32(atomic_t *target, uint32_t val)
{
	atomic_val_t cur = atomic_get(target);

	while ((uint32_t)cur < val) {
		if (atomic_cas(target, cur, (atomic_val_t)val)) {
			break;
		}
		cur = atomic_get(target);
	}
}

/*
 * Column-partitioned fused Gate+Up worker: each thread invalidates its own
 * 64B-aligned gate and up partial slices in <= 4 KiB chunks, reconstructs
 * directly into NEON registers, evaluates 2-NR degree-7 SwiGLU, writes
 * disjoint 64B cache lines in middle, and collects per-row maxabs.
 */
static void w4a8_ffn_swiglu_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	struct w4a8_swiglu_ctx *ctx = arg;
	uint32_t m_chunk = ctx->m_chunk;
	uint32_t f_dim = ctx->f_dim;
	uint32_t f_g16 = f_dim / 16U;
	uint32_t f_nb = f_dim / 8U;
	uint32_t n_waves = ctx->n_waves;
	size_t wstride = ctx->wave_stride_s16;
	const int16_t *p0_base = ctx->partial_base;
	const int16_t *p1_base = (n_waves >= 2U) ? (p0_base + wstride) : NULL;
	uint32_t local_max[W4A8_MAX_M_LOGICAL_CHUNK] = { 0 };
	uint32_t chunk_g16 = MAX(1U, 32U / m_chunk); /* Gate + Up <= 4 KiB per wave */

	for (uint32_t blk = g16_start; blk < g16_end; blk += chunk_g16) {
		uint32_t end = MIN(blk + chunk_g16, g16_end);
		uint32_t cnt = end - blk;

		invd_partial_g16_chunk(p0_base, wstride, n_waves, m_chunk, blk, cnt);
		invd_partial_g16_chunk(p0_base, wstride, n_waves, m_chunk, blk + f_g16, cnt);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 2U;

#if defined(__aarch64__) && defined(__ARM_NEON)
			const int32_t *gc = ctx->corrections + n0;
			const int32_t *uc = gc + f_dim;
			const float *gws = ctx->w_scales + n0;
			const float *uws = gws + f_dim;

			int32x4_t gc0 = vld1q_s32(gc),      gc1 = vld1q_s32(gc + 4);
			int32x4_t gc2 = vld1q_s32(gc + 8),  gc3 = vld1q_s32(gc + 12);
			int32x4_t uc0 = vld1q_s32(uc),      uc1 = vld1q_s32(uc + 4);
			int32x4_t uc2 = vld1q_s32(uc + 8),  uc3 = vld1q_s32(uc + 12);

			float32x4_t gw0 = vld1q_f32(gws),     gw1 = vld1q_f32(gws + 4);
			float32x4_t gw2 = vld1q_f32(gws + 8), gw3 = vld1q_f32(gws + 12);
			float32x4_t uw0 = vld1q_f32(uws),     uw1 = vld1q_f32(uws + 4);
			float32x4_t uw2 = vld1q_f32(uws + 8), uw3 = vld1q_f32(uws + 12);

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				size_t g_idx0 = ((size_t)nb0 * m_chunk + r) * 16U;
				size_t g_idx1 = ((size_t)(nb0 + 1U) * m_chunk + r) * 16U;
				size_t u_idx0 = ((size_t)(nb0 + f_nb) * m_chunk + r) * 16U;
				size_t u_idx1 = ((size_t)(nb0 + 1U + f_nb) * m_chunk + r) * 16U;

				int32x4_t g0 = gc0, g1 = gc1, g2 = gc2, g3 = gc3;
				int32x4_t u0 = uc0, u1 = uc1, u2 = uc2, u3 = uc3;

				if (n_waves == 1U) {
					int16x8_t gh0 = vld1q_s16(p0_base + g_idx0);
					int16x8_t gl0 = vld1q_s16(p0_base + g_idx0 + 8U);
					int16x8_t gh1 = vld1q_s16(p0_base + g_idx1);
					int16x8_t gl1 = vld1q_s16(p0_base + g_idx1 + 8U);
					int16x8_t uh0 = vld1q_s16(p0_base + u_idx0);
					int16x8_t ul0 = vld1q_s16(p0_base + u_idx0 + 8U);
					int16x8_t uh1 = vld1q_s16(p0_base + u_idx1);
					int16x8_t ul1 = vld1q_s16(p0_base + u_idx1 + 8U);

					g0 = vaddw_s16(vmlal_n_s16(g0, vget_low_s16(gh0), 16),
						       vget_low_s16(gl0));
					g1 = vaddw_s16(vmlal_n_s16(g1, vget_high_s16(gh0), 16),
						       vget_high_s16(gl0));
					g2 = vaddw_s16(vmlal_n_s16(g2, vget_low_s16(gh1), 16),
						       vget_low_s16(gl1));
					g3 = vaddw_s16(vmlal_n_s16(g3, vget_high_s16(gh1), 16),
						       vget_high_s16(gl1));
					u0 = vaddw_s16(vmlal_n_s16(u0, vget_low_s16(uh0), 16),
						       vget_low_s16(ul0));
					u1 = vaddw_s16(vmlal_n_s16(u1, vget_high_s16(uh0), 16),
						       vget_high_s16(ul0));
					u2 = vaddw_s16(vmlal_n_s16(u2, vget_low_s16(uh1), 16),
						       vget_low_s16(ul1));
					u3 = vaddw_s16(vmlal_n_s16(u3, vget_high_s16(uh1), 16),
						       vget_high_s16(ul1));
				} else if (n_waves == 2U) {
					int16x8_t gh0 = vld1q_s16(p0_base + g_idx0);
					int16x8_t gl0 = vld1q_s16(p0_base + g_idx0 + 8U);
					int16x8_t gh1 = vld1q_s16(p0_base + g_idx1);
					int16x8_t gl1 = vld1q_s16(p0_base + g_idx1 + 8U);
					int16x8_t uh0 = vld1q_s16(p0_base + u_idx0);
					int16x8_t ul0 = vld1q_s16(p0_base + u_idx0 + 8U);
					int16x8_t uh1 = vld1q_s16(p0_base + u_idx1);
					int16x8_t ul1 = vld1q_s16(p0_base + u_idx1 + 8U);

					g0 = vaddw_s16(vmlal_n_s16(g0, vget_low_s16(gh0), 16),
						       vget_low_s16(gl0));
					g1 = vaddw_s16(vmlal_n_s16(g1, vget_high_s16(gh0), 16),
						       vget_high_s16(gl0));
					g2 = vaddw_s16(vmlal_n_s16(g2, vget_low_s16(gh1), 16),
						       vget_low_s16(gl1));
					g3 = vaddw_s16(vmlal_n_s16(g3, vget_high_s16(gh1), 16),
						       vget_high_s16(gl1));
					u0 = vaddw_s16(vmlal_n_s16(u0, vget_low_s16(uh0), 16),
						       vget_low_s16(ul0));
					u1 = vaddw_s16(vmlal_n_s16(u1, vget_high_s16(uh0), 16),
						       vget_high_s16(ul0));
					u2 = vaddw_s16(vmlal_n_s16(u2, vget_low_s16(uh1), 16),
						       vget_low_s16(ul1));
					u3 = vaddw_s16(vmlal_n_s16(u3, vget_high_s16(uh1), 16),
						       vget_high_s16(ul1));

					gh0 = vld1q_s16(p1_base + g_idx0);
					gl0 = vld1q_s16(p1_base + g_idx0 + 8U);
					gh1 = vld1q_s16(p1_base + g_idx1);
					gl1 = vld1q_s16(p1_base + g_idx1 + 8U);
					uh0 = vld1q_s16(p1_base + u_idx0);
					ul0 = vld1q_s16(p1_base + u_idx0 + 8U);
					uh1 = vld1q_s16(p1_base + u_idx1);
					ul1 = vld1q_s16(p1_base + u_idx1 + 8U);

					g0 = vaddw_s16(vmlal_n_s16(g0, vget_low_s16(gh0), 16),
						       vget_low_s16(gl0));
					g1 = vaddw_s16(vmlal_n_s16(g1, vget_high_s16(gh0), 16),
						       vget_high_s16(gl0));
					g2 = vaddw_s16(vmlal_n_s16(g2, vget_low_s16(gh1), 16),
						       vget_low_s16(gl1));
					g3 = vaddw_s16(vmlal_n_s16(g3, vget_high_s16(gh1), 16),
						       vget_high_s16(gl1));
					u0 = vaddw_s16(vmlal_n_s16(u0, vget_low_s16(uh0), 16),
						       vget_low_s16(ul0));
					u1 = vaddw_s16(vmlal_n_s16(u1, vget_high_s16(uh0), 16),
						       vget_high_s16(ul0));
					u2 = vaddw_s16(vmlal_n_s16(u2, vget_low_s16(uh1), 16),
						       vget_low_s16(ul1));
					u3 = vaddw_s16(vmlal_n_s16(u3, vget_high_s16(uh1), 16),
						       vget_high_s16(ul1));
				} else {
					for (uint32_t w = 0U; w < n_waves; ++w) {
						const int16_t *pw = p0_base + w * wstride;
						int16x8_t gh0 = vld1q_s16(pw + g_idx0);
						int16x8_t gl0 = vld1q_s16(pw + g_idx0 + 8U);
						int16x8_t gh1 = vld1q_s16(pw + g_idx1);
						int16x8_t gl1 = vld1q_s16(pw + g_idx1 + 8U);
						int16x8_t uh0 = vld1q_s16(pw + u_idx0);
						int16x8_t ul0 = vld1q_s16(pw + u_idx0 + 8U);
						int16x8_t uh1 = vld1q_s16(pw + u_idx1);
						int16x8_t ul1 = vld1q_s16(pw + u_idx1 + 8U);

						g0 = vaddw_s16(vmlal_n_s16(g0, vget_low_s16(gh0), 16),
							       vget_low_s16(gl0));
						g1 = vaddw_s16(vmlal_n_s16(g1, vget_high_s16(gh0), 16),
							       vget_high_s16(gl0));
						g2 = vaddw_s16(vmlal_n_s16(g2, vget_low_s16(gh1), 16),
							       vget_low_s16(gl1));
						g3 = vaddw_s16(vmlal_n_s16(g3, vget_high_s16(gh1), 16),
							       vget_high_s16(gl1));
						u0 = vaddw_s16(vmlal_n_s16(u0, vget_low_s16(uh0), 16),
							       vget_low_s16(ul0));
						u1 = vaddw_s16(vmlal_n_s16(u1, vget_high_s16(uh0), 16),
							       vget_high_s16(ul0));
						u2 = vaddw_s16(vmlal_n_s16(u2, vget_low_s16(uh1), 16),
							       vget_low_s16(ul1));
						u3 = vaddw_s16(vmlal_n_s16(u3, vget_high_s16(uh1), 16),
							       vget_high_s16(ul1));
					}
				}

				float32x4_t as = vdupq_n_f32(ctx->a_scales[r]);
				float32x4_t fg0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g0), as), gw0);
				float32x4_t fg1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g1), as), gw1);
				float32x4_t fg2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g2), as), gw2);
				float32x4_t fg3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g3), as), gw3);
				float32x4_t fu0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u0), as), uw0);
				float32x4_t fu1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u1), as), uw1);
				float32x4_t fu2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u2), as), uw2);
				float32x4_t fu3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(u3), as), uw3);

				float *mid_dst = ctx->middle + (size_t)r * f_dim + n0;
				uint32x4_t vm = neon_swiglu16_regs(fg0, fg1, fg2, fg3,
								   fu0, fu1, fu2, fu3,
								   mid_dst, true);
				uint32_t mb = vmaxvq_u32(vm);
				if (mb > local_max[r]) {
					local_max[r] = mb;
				}
			}
#else
			for (uint32_t r = 0U; r < m_chunk; ++r) {
				float *mid_row = ctx->middle + (size_t)r * f_dim;
				float as_scalar = ctx->a_scales[r];

				for (uint32_t sub = 0U; sub < 2U; ++sub) {
					uint32_t g_nb = nb0 + sub;
					uint32_t u_nb = g_nb + f_nb;
					size_t g_idx = ((size_t)g_nb * m_chunk + r) * 16U;
					size_t u_idx = ((size_t)u_nb * m_chunk + r) * 16U;

					for (uint32_t j = 0U; j < 8U; ++j) {
						uint32_t col = n0 + sub * 8U + j;
						int64_t gacc = ctx->corrections[col];
						int64_t uacc = ctx->corrections[f_dim + col];

						for (uint32_t w = 0U; w < n_waves; ++w) {
							const int16_t *gp = p0_base + w * wstride +
									    g_idx;
							const int16_t *up = p0_base + w * wstride +
									    u_idx;
							gacc += 16LL * (int64_t)gp[j] +
								(int64_t)gp[8U + j];
							uacc += 16LL * (int64_t)up[j] +
								(int64_t)up[8U + j];
						}
						float gf = ((float)(int32_t)gacc * as_scalar) *
							   ctx->w_scales[col];
						float uf = ((float)(int32_t)uacc * as_scalar) *
							   ctx->w_scales[f_dim + col];
						float y = (gf / (1.0f + expf(-gf))) * uf;
						uint32_t bits;

						mid_row[col] = y;
						memcpy(&bits, &y, sizeof(bits));
						bits &= 0x7fffffffU;
						if (bits > local_max[r]) {
							local_max[r] = bits;
						}
					}
				}
			}
#endif
		}
	}

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		if (local_max[r] != 0U) {
			atomic_max_u32(&ctx->row_max_bits[r], local_max[r]);
		}
	}
}

int rknpu_w4a8_run_ffn_f32(const struct rknpu_w4a8_matrix *gate_up,
			   const struct rknpu_w4a8_matrix *down,
			   const float *x, float *out, uint32_t m, uint32_t ldo,
			   uint32_t core_mask, uint32_t submit_flags,
			   bool add_residual)
{
	if (!gate_up || !down || !gate_up->weights || !down->weights ||
	    !gate_up->scales || !gate_up->corrections || !down->scales || !down->corrections ||
	    !x || !out || m == 0U || ldo < down->n ||
	    (gate_up->n % W4A8_N_BLOCK) != 0U || (gate_up->n / 2U) != down->k ||
	    (down->k % W4A8_K_BLOCK) != 0U || (gate_up->k % W4A8_K_BLOCK) != 0U ||
	    (down->n % W4A8_N_BLOCK) != 0U ||
	    gate_up->n_waves == 0U || gate_up->n_waves > W4A8_MAX_WAVES ||
	    down->n_waves == 0U || down->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t f_dim = down->k;
	size_t gu_part_per_row = (size_t)gate_up->n_waves * 2U * gate_up->n * sizeof(int16_t);
	size_t dn_part_per_row = (size_t)down->n_waves * 2U * down->n * sizeof(int16_t);
	size_t max_part_per_row = MAX(gu_part_per_row, dn_part_per_row);
	size_t mid_per_row = (size_t)f_dim * sizeof(float);
	size_t feat_per_row = MAX((size_t)gate_up->k + (size_t)gate_up->n_waves * W4A8_CACHE_LINE,
				  (size_t)down->k + (size_t)down->n_waves * W4A8_CACHE_LINE);

	uint32_t max_m_feat = (uint32_t)(g_ws.feat_bytes / feat_per_row);
	uint32_t max_m_part = (uint32_t)(g_ws.partial_bytes / max_part_per_row);
	uint32_t max_m_mid = (uint32_t)(g_ws.cpu_scratch_bytes / mid_per_row);
	uint32_t max_m = MIN(W4A8_MAX_M_LOGICAL_CHUNK,
			     MIN(max_m_feat, MIN(max_m_part, max_m_mid)));

	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}
	uint32_t step_m = (m > max_m && max_m >= 16U) ? round_down_pow2_u32(max_m) : max_m;

	for (uint32_t m0 = 0U; m0 < m; m0 += step_m) {
		uint32_t m_chunk = MIN(step_m, m - m0);
		uint32_t m_hw = 2U * m_chunk;
		const float *x_ptr = x + (size_t)m0 * gate_up->k;
		float *out_ptr = out + (size_t)m0 * ldo;

		/* Step 1: Gate+Up W4A8 on NPU (DPU Hardware SiLU when selected, else NEON SwiGLU). */
		rknpu_trace_npu(OP_NPU_GATE_UP);
		err = compute_activation_scales(x_ptr, m_chunk, gate_up->k,
						g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}
		float *middle = (float *)g_ws.cpu_scratch;
		bool use_dpu_silu = rknpu_dpu_should_use_w4_silu(m_chunk) &&
				    gate_up->dpu_silu_nrdma != NULL &&
				    g_ws.partial_bytes >= W4A8_DPU_MIN_PART_BYTES;

		for (uint32_t r = 0U; use_dpu_silu && r < m_chunk; ++r) {
			if (g_ws.a_scale[r] < 1e-4f || g_ws.a_scale[r] > 100.0f) {
				use_dpu_silu = false;
			}
		}

		if (use_dpu_silu) {
			size_t foff = 0U;

			err = rknpu_dpu_ensure_silu_lut(core_mask, submit_flags);
			if (err == 0) {
				err = quant_pack_feat_only_locked(gate_up, x_ptr, g_ws.a_inv,
								  m_chunk, &foff);
			}
			if (err == 0) {
				err = w4a8_dpu_submit_from_feat_locked(gate_up, m_chunk, foff,
								       g_ws.a_scale, core_mask,
								       submit_flags, true);
			}
			if (err != 0) {
				goto out_unlock;
			}
			RKNPU_TRACE_CPU(OP_SWIGLU, m_chunk,
					err = w4a8_dpu_silu_mul_deinterleave_locked(
						gate_up, middle, m_chunk, f_dim));
			if (err != 0) {
				goto out_unlock;
			}
		} else {
			err = quant_and_submit_locked(gate_up, x_ptr, g_ws.a_inv, m_chunk,
						      core_mask, submit_flags);
			if (err != 0) {
				goto out_unlock;
			}

			/* Step 2: 4T chunked invd + SwiGLU + maxabs into disjoint cpu_scratch. */
			struct w4a8_swiglu_ctx sctx = {
				.partial_base = g_ws.partial,
				.corrections = gate_up->corrections,
				.w_scales = gate_up->scales,
				.a_scales = g_ws.a_scale,
				.middle = middle,
				.wave_stride_s16 = (size_t)m_hw * gate_up->n,
				.m_chunk = m_chunk,
				.f_dim = f_dim,
				.n_waves = gate_up->n_waves,
			};

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				atomic_set(&sctx.row_max_bits[r], 0);
			}
			uint32_t swiglu_thr = ((uint64_t)m_chunk * f_dim >= 2048ULL) ? 4U : 1U;
			RKNPU_TRACE_CPU(OP_SWIGLU, m_chunk,
					w4a8_par_for(f_dim / 16U, swiglu_thr,
						     w4a8_ffn_swiglu_worker, &sctx));

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				uint32_t bits = (uint32_t)atomic_get(&sctx.row_max_bits[r]);

				if (bits >= 0x7f800000U) {
					err = -EINVAL;
					goto out_unlock;
				}
				float maxabs;
				memcpy(&maxabs, &bits, sizeof(maxabs));
				float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);
				g_ws.ffn_scale[r] = s;
				g_ws.ffn_inv[r] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
			}
		}

		/* Step 3: Down W4A8 reusing collected ffn_scale/ffn_inv + fused residual add. */
		rknpu_trace_npu(OP_NPU_DOWN);
		err = run_w4a8_prescaled_locked(down, middle, g_ws.ffn_scale, g_ws.ffn_inv,
						out_ptr, m_chunk, ldo,
						core_mask, submit_flags, add_residual);
		if (err != 0) {
			goto out_unlock;
		}
	}

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

/* ============================================================================
 * Fused Direct W4A8 Argmax (4T Chunked invd + NEON Fast-Skip, Zero Logit Write)
 * ============================================================================
 */

struct w4a8_argmax_slot {
	uint32_t idx[W4A8_MAX_M_LOGICAL_CHUNK];
	float    val[W4A8_MAX_M_LOGICAL_CHUNK];
} __aligned(W4A8_CACHE_LINE);

struct w4a8_argmax_ctx {
	const int16_t *partial_base;
	const int32_t *corrections;
	const float   *w_scales;
	size_t         wave_stride_s16;
	uint32_t       g16_offset;
	uint32_t       m_chunk;
	uint32_t       n_waves;
	atomic_t       slot_seq;
	struct w4a8_argmax_slot slots[W4A8_MAX_WORKER_SLOTS];
};

static inline void argmax_update(float v, uint32_t col, float *best_val, uint32_t *best_idx)
{
	if (v > *best_val || (v == *best_val && col < *best_idx)) {
		*best_val = v;
		*best_idx = col;
	}
}

static void w4a8_argmax_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	struct w4a8_argmax_ctx *ctx = arg;
	uint32_t slot_id = (uint32_t)atomic_inc(&ctx->slot_seq);
	if (slot_id >= W4A8_MAX_WORKER_SLOTS) {
		return;
	}

	uint32_t m_chunk = ctx->m_chunk;
	uint32_t n_waves = ctx->n_waves;
	size_t wstride = ctx->wave_stride_s16;
	const int16_t *p0_base = ctx->partial_base;
	const int16_t *p1_base = (n_waves >= 2U) ? (p0_base + wstride) : NULL;
	uint32_t chunk_g16 = MAX(1U, 64U / m_chunk); /* <= 4 KiB per wave */
	uint32_t abs_start = ctx->g16_offset + g16_start;
	uint32_t abs_end = ctx->g16_offset + g16_end;

	float best_val[W4A8_MAX_M_LOGICAL_CHUNK];
	uint32_t best_idx[W4A8_MAX_M_LOGICAL_CHUNK];

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		best_val[r] = -INFINITY;
		best_idx[r] = UINT32_MAX;
	}

	for (uint32_t blk = abs_start; blk < abs_end; blk += chunk_g16) {
		uint32_t end = MIN(blk + chunk_g16, abs_end);

		invd_partial_g16_chunk(p0_base, wstride, n_waves, m_chunk, blk, end - blk);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 2U;
			const int32_t *corr = ctx->corrections + n0;
			const float *ws = ctx->w_scales + n0;

#if defined(__aarch64__) && defined(__ARM_NEON)
			int32x4_t c0 = vld1q_s32(corr);
			int32x4_t c1 = vld1q_s32(corr + 4);
			int32x4_t c2 = vld1q_s32(corr + 8);
			int32x4_t c3 = vld1q_s32(corr + 12);
			float32x4_t w0 = vld1q_f32(ws);
			float32x4_t w1 = vld1q_f32(ws + 4);
			float32x4_t w2 = vld1q_f32(ws + 8);
			float32x4_t w3 = vld1q_f32(ws + 12);

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				size_t idx0 = ((size_t)nb0 * m_chunk + r) * 16U;
				size_t idx1 = ((size_t)(nb0 + 1U) * m_chunk + r) * 16U;
				int32x4_t v0, v1, v2, v3;

				if (n_waves == 1U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else if (n_waves == 2U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));

					h0 = vld1q_s16(p1_base + idx0);
					l0 = vld1q_s16(p1_base + idx0 + 8U);
					h1 = vld1q_s16(p1_base + idx1);
					l1 = vld1q_s16(p1_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else {
					v0 = c0;
					v1 = c1;
					v2 = c2;
					v3 = c3;
					for (uint32_t w = 0U; w < n_waves; ++w) {
						const int16_t *pw = p0_base + w * wstride;
						int16x8_t h0 = vld1q_s16(pw + idx0);
						int16x8_t l0 = vld1q_s16(pw + idx0 + 8U);
						int16x8_t h1 = vld1q_s16(pw + idx1);
						int16x8_t l1 = vld1q_s16(pw + idx1 + 8U);

						v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
							       vget_low_s16(l0));
						v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
							       vget_high_s16(l0));
						v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
							       vget_low_s16(l1));
						v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
							       vget_high_s16(l1));
					}
				}

				/* a_scale[r] > 0 is constant per row; omit it from comparisons. */
				float32x4_t y0 = vmulq_f32(vcvtq_f32_s32(v0), w0);
				float32x4_t y1 = vmulq_f32(vcvtq_f32_s32(v1), w1);
				float32x4_t y2 = vmulq_f32(vcvtq_f32_s32(v2), w2);
				float32x4_t y3 = vmulq_f32(vcvtq_f32_s32(v3), w3);
				float32x4_t mx = vmaxq_f32(vmaxq_f32(y0, y1), vmaxq_f32(y2, y3));

				if (__builtin_expect(vmaxvq_f32(mx) >= best_val[r], 0)) {
					float tmp[16];
					vst1q_f32(tmp, y0);
					vst1q_f32(tmp + 4, y1);
					vst1q_f32(tmp + 8, y2);
					vst1q_f32(tmp + 12, y3);
					for (uint32_t j = 0U; j < 16U; ++j) {
						argmax_update(tmp[j], n0 + j,
							      &best_val[r], &best_idx[r]);
					}
				}
			}
#else
			for (uint32_t r = 0U; r < m_chunk; ++r) {
				for (uint32_t sub = 0U; sub < 2U; ++sub) {
					size_t idx = ((size_t)(nb0 + sub) * m_chunk + r) * 16U;

					for (uint32_t j = 0U; j < 8U; ++j) {
						int64_t acc = corr[sub * 8U + j];

						for (uint32_t w = 0U; w < n_waves; ++w) {
							const int16_t *p = p0_base + w * wstride + idx;
							acc += 16LL * (int64_t)p[j] +
							       (int64_t)p[8U + j];
						}
						float y = (float)(int32_t)acc * ws[sub * 8U + j];
						argmax_update(y, n0 + sub * 8U + j,
							      &best_val[r], &best_idx[r]);
					}
				}
			}
#endif
		}
	}

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		ctx->slots[slot_id].val[r] = best_val[r];
		ctx->slots[slot_id].idx[r] = best_idx[r];
	}
}

/* Pack M=1 activation row directly into NPU split-INT4 feature buffer. */
static int w4a8_pack_m1_feat_locked(const struct rknpu_w4a8_matrix *w, const float *a,
				    float a_inv, size_t *feat_bytes_out)
{
	size_t foff = 0U;

	for (uint32_t wave = 0U; wave < w->n_waves; ++wave) {
		uint32_t k0 = wave * w->k_tile;
		uint32_t pk = MIN(w->k_tile, w->k - k0);
		size_t wave_bytes = ROUND_UP((size_t)pk, W4A8_CACHE_LINE);

		if (foff + wave_bytes > g_ws.feat_bytes) {
			return -ENOMEM;
		}

		uint8_t *wave_dst = g_ws.feat + foff;
		uint32_t kb_cnt = pk / W4A8_K_BLOCK;

		for (uint32_t kb = 0U; kb < kb_cnt; ++kb) {
			const float *src = a + k0 + kb * 32U;
			uint8_t *high = wave_dst + (size_t)kb * 32U;
			uint8_t *low = high + 16U;

#if defined(__aarch64__) && defined(__ARM_NEON)
			uint8x16_t m15 = vdupq_n_u8(15U);
			uint8x16_t m8 = vdupq_n_u8(8U);
			uint8x16_t q0 = vreinterpretq_u8_s8(neon_quant16_f32_s8(src, a_inv));

			neon_pack16_nibbles(vshrq_n_u8(q0, 4), high);
			neon_pack16_nibbles(veorq_u8(vandq_u8(q0, m15), m8), low);

			uint8x16_t q1 = vreinterpretq_u8_s8(neon_quant16_f32_s8(src + 16U, a_inv));

			neon_pack16_nibbles(vshrq_n_u8(q1, 4), high + 8U);
			neon_pack16_nibbles(veorq_u8(vandq_u8(q1, m15), m8), low + 8U);
#else
			for (uint32_t j = 0U; j < 32U; ++j) {
				float scaled = roundf(src[j] * a_inv);
				int code = (scaled < -127.0f) ? -127
							      : ((scaled > 127.0f) ? 127
										   : (int)scaled);
				uint8_t q = (uint8_t)code;
				uint8_t h = q >> 4;
				uint8_t l = (q & 0x0fU) ^ 0x08U;

				if (j & 1U) {
					high[j >> 1] |= h;
					low[j >> 1] |= l;
				} else {
					high[j >> 1] = (uint8_t)(h << 4);
					low[j >> 1] = (uint8_t)(l << 4);
				}
			}
#endif
		}
		foff += wave_bytes;
	}

	*feat_bytes_out = foff;
	return 0;
}

/* Fused NEON RMSNorm + maxabs into L1-resident y_buf (zero DDR round-trip). */
static int w4a8_rmsnorm_scale_m1(const float *x_raw, const float *norm_w, float rms_eps,
				 uint32_t k, float *y_buf, float *scale_out, float *inv_out)
{
	uint64_t start = rknpu_trace_start();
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

	*scale_out = s;
	*inv_out = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_RMSNORM, 1U);
	return 0;
}

static int w4a8_prepare_half_chains_locked(const struct rknpu_w4a8_matrix *w,
					   uint32_t eff_mask, uint32_t submit_flags,
					   struct rknpu_core_chain dyn_half[2][RKNPU_MAX_CORES],
					   const struct rknpu_core_chain **c0_out,
					   const struct rknpu_core_chain **c1_out,
					   uint32_t *flags_out)
{
	if (w->half_baked[0].valid && w->half_baked[1].valid &&
	    w->half_baked[0].core_mask == eff_mask &&
	    w->half_baked[1].core_mask == eff_mask &&
	    w->half_baked[0].feat_phys == g_ws.feat_phys &&
	    w->half_baked[0].partial_phys == g_ws.partial_phys &&
	    w->half_baked[1].feat_phys == g_ws.feat_phys &&
	    w->half_baked[1].partial_phys == g_ws.partial_phys) {
		*c0_out = w->half_baked[0].chains;
		*c1_out = w->half_baked[1].chains;
		*flags_out = submit_flags | RKNPU_SUBMIT_NO_CLEAN;
		return 0;
	}

	uint32_t half_n = w->n / 2U;
	uint32_t t0 = 0U, t1 = 0U;
	int err = build_chains_range_into(w, 1U, 0U, half_n, eff_mask,
					  g_ws.feat_phys, g_ws.partial_phys,
					  g_ws.regcmd, g_ws.regcmd_phys, g_ws.max_tasks,
					  dyn_half[0], &t0);
	if (err != 0) {
		return err;
	}
	if (t0 >= g_ws.max_tasks) {
		return -ENOMEM;
	}

	uint32_t cmd1_off = t0 * W4A8_REGCMD_SLOT_BYTES;

	err = build_chains_range_into(w, 1U, half_n, half_n, eff_mask,
				      g_ws.feat_phys, g_ws.partial_phys,
				      g_ws.regcmd + (size_t)t0 * W4A8_REGCMD_QWORDS,
				      g_ws.regcmd_phys + cmd1_off, g_ws.max_tasks - t0,
				      dyn_half[1], &t1);
	if (err != 0) {
		return err;
	}

	err = rknpu_cache_clean(g_ws.regcmd_phys,
				(size_t)(t0 + t1) * W4A8_REGCMD_SLOT_BYTES);
	if (err != 0) {
		return err;
	}

	*c0_out = dyn_half[0];
	*c1_out = dyn_half[1];
	*flags_out = submit_flags | RKNPU_SUBMIT_NO_CLEAN;
	return 0;
}

static int w4a8_argmax_m1_from_feat_locked(const struct rknpu_w4a8_matrix *w,
					   size_t feat_bytes, uint32_t core_mask,
					   uint32_t submit_flags,
					   uint32_t *out_token, float *out_val)
{
	static struct w4a8_argmax_ctx actx;
	uint32_t thr = (w->n >= 4096U) ? 4U : 1U;
	int err;

	if (w4a8_can_split_half(w)) {
		uint32_t avail = rknpu_active_core_mask();
		uint32_t eff_mask = effective_core_mask(core_mask, avail,
							(w->n / 2U) / W4A8_N_BLOCK);
		if (eff_mask == 0U) {
			return -ENODEV;
		}

		struct rknpu_core_chain dyn_half[2][RKNPU_MAX_CORES];
		const struct rknpu_core_chain *c0 = NULL;
		const struct rknpu_core_chain *c1 = NULL;
		uint32_t run_flags = 0U;

		err = w4a8_prepare_half_chains_locked(w, eff_mask, submit_flags,
						      dyn_half, &c0, &c1, &run_flags);
		if (err != 0) {
			return err;
		}
		err = rknpu_cache_clean(g_ws.feat_phys, feat_bytes);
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

		/* Launch Half 1 immediately, then overlap Half 0 CPU argmax while NPU runs. */
		err = rknpu_submit_chain_start(eff_mask, c1, run_flags,
					       RKNPU_SUBMIT_TIMEOUT_US, &job1);
		if (err != 0) {
			return err;
		}

		uint32_t half_g16 = (w->n / 2U) / 16U;
		float best_v = -INFINITY;
		uint32_t best_i = 0U;

		actx.partial_base = g_ws.partial;
		actx.corrections = w->corrections;
		actx.w_scales = w->scales;
		actx.wave_stride_s16 = (size_t)2U * w->n;
		actx.g16_offset = 0U;
		actx.m_chunk = 1U;
		actx.n_waves = w->n_waves;
		atomic_set(&actx.slot_seq, 0);

		uint64_t start = rknpu_trace_start();
		w4a8_par_for(half_g16, thr, w4a8_argmax_worker, &actx);
		uint32_t n_slots0 = MIN((uint32_t)atomic_get(&actx.slot_seq),
					W4A8_MAX_WORKER_SLOTS);
		for (uint32_t s = 0U; s < n_slots0; ++s) {
			if (actx.slots[s].idx[0] != UINT32_MAX) {
				argmax_update(actx.slots[s].val[0], actx.slots[s].idx[0],
					      &best_v, &best_i);
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);

		err = rknpu_submit_chain_wait(&job1, NULL);
		if (err != 0) {
			return err;
		}

		actx.g16_offset = half_g16;
		atomic_set(&actx.slot_seq, 0);

		start = rknpu_trace_start();
		w4a8_par_for(half_g16, thr, w4a8_argmax_worker, &actx);
		uint32_t n_slots1 = MIN((uint32_t)atomic_get(&actx.slot_seq),
					W4A8_MAX_WORKER_SLOTS);
		for (uint32_t s = 0U; s < n_slots1; ++s) {
			if (actx.slots[s].idx[0] != UINT32_MAX) {
				argmax_update(actx.slots[s].val[0], actx.slots[s].idx[0],
					      &best_v, &best_i);
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);

		*out_token = best_i;
		if (out_val) {
			*out_val = best_v * g_ws.a_scale[0];
		}
		return 0;
	}

	err = submit_w4a8_chunk_locked(w, 1U, feat_bytes, g_ws.partial_phys,
				       core_mask, submit_flags);
	if (err != 0) {
		return err;
	}

	actx.partial_base = g_ws.partial;
	actx.corrections = w->corrections;
	actx.w_scales = w->scales;
	actx.wave_stride_s16 = (size_t)2U * w->n;
	actx.g16_offset = 0U;
	actx.m_chunk = 1U;
	actx.n_waves = w->n_waves;
	atomic_set(&actx.slot_seq, 0);

	uint64_t start = rknpu_trace_start();
	w4a8_par_for(w->n / 16U, thr, w4a8_argmax_worker, &actx);

	uint32_t n_slots = MIN((uint32_t)atomic_get(&actx.slot_seq), W4A8_MAX_WORKER_SLOTS);
	float best_v = -INFINITY;
	uint32_t best_i = 0U;

	for (uint32_t s = 0U; s < n_slots; ++s) {
		if (actx.slots[s].idx[0] != UINT32_MAX) {
			argmax_update(actx.slots[s].val[0], actx.slots[s].idx[0],
				      &best_v, &best_i);
		}
	}
	*out_token = best_i;
	if (out_val) {
		*out_val = best_v * g_ws.a_scale[0];
	}
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, 1U);
	return 0;
}

int rknpu_w4a8_run_argmax(const struct rknpu_w4a8_matrix *w, const float *a,
			  uint32_t m, uint32_t core_mask, uint32_t submit_flags,
			  uint32_t *out_tokens, float *out_vals)
{
	if (!w || !w->weights || !w->scales || !w->corrections || !a || !out_tokens ||
	    m == 0U || w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t max_m = compute_max_m_chunk(w->k, w->n, w->n_waves);
	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	if (m == 1U) {
		size_t feat_bytes = 0U;

		err = compute_activation_scales(a, 1U, w->k, g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}
		uint64_t qstart = rknpu_trace_start();
		err = w4a8_pack_m1_feat_locked(w, a, g_ws.a_inv[0], &feat_bytes);
		rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
		if (err != 0) {
			goto out_unlock;
		}
		err = w4a8_argmax_m1_from_feat_locked(w, feat_bytes, core_mask, submit_flags,
						      &out_tokens[0],
						      out_vals ? &out_vals[0] : NULL);
		goto out_unlock;
	}

	uint32_t step_m = (m > max_m && max_m >= 16U) ? round_down_pow2_u32(max_m) : max_m;

	for (uint32_t m0 = 0U; m0 < m; m0 += step_m) {
		uint32_t m_chunk = MIN(step_m, m - m0);
		const float *a_ptr = a + (size_t)m0 * w->k;

		err = compute_activation_scales(a_ptr, m_chunk, w->k, g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}
		err = quant_and_submit_locked(w, a_ptr, g_ws.a_inv, m_chunk,
					      core_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}

		static struct w4a8_argmax_ctx actx;
		actx.partial_base = g_ws.partial;
		actx.corrections = w->corrections;
		actx.w_scales = w->scales;
		actx.wave_stride_s16 = (size_t)(2U * m_chunk) * w->n;
		actx.g16_offset = 0U;
		actx.m_chunk = m_chunk;
		actx.n_waves = w->n_waves;
		atomic_set(&actx.slot_seq, 0);

		uint32_t thr = ((uint64_t)m_chunk * w->n >= 4096ULL) ? 4U : 1U;
		uint64_t start = rknpu_trace_start();
		w4a8_par_for(w->n / 16U, thr, w4a8_argmax_worker, &actx);

		uint32_t n_slots = MIN((uint32_t)atomic_get(&actx.slot_seq),
				       W4A8_MAX_WORKER_SLOTS);
		for (uint32_t r = 0U; r < m_chunk; ++r) {
			float best_v = -INFINITY;
			uint32_t best_i = 0U;

			for (uint32_t s = 0U; s < n_slots; ++s) {
				if (actx.slots[s].idx[r] != UINT32_MAX) {
					argmax_update(actx.slots[s].val[r], actx.slots[s].idx[r],
						      &best_v, &best_i);
				}
			}
			out_tokens[m0 + r] = best_i;
			if (out_vals) {
				out_vals[m0 + r] = best_v * g_ws.a_scale[r];
			}
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, m_chunk);
	}

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

/* ============================================================================
 * Certified Two-Stage W4A8 NPU Shortlist -> Exact Q8_0 CPU NEON Verify
 * ============================================================================
 */

static inline void quantize_x_q8_0_row(const float *x, int8_t *xq, float *xs, uint32_t k)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
	if (quantize_x_q8_0_arm64 != NULL) {
		quantize_x_q8_0_arm64(x, xq, xs, k);
		return;
	}
#endif
	uint32_t nb = k / 32U;
	for (uint32_t b = 0U; b < nb; ++b) {
		const float *bx = x + b * 32U;
		float maxabs = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float av = fabsf(bx[j]);
			if (av > maxabs) {
				maxabs = av;
			}
		}
		float s = maxabs / 127.0f;
		float inv = (maxabs > 0.0f) ? (127.0f / maxabs) : 0.0f;
		xs[b] = s;
		for (uint32_t j = 0U; j < 32U; ++j) {
			float v = roundf(bx[j] * inv);
			int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);
			xq[b * 32U + j] = (int8_t)q;
		}
	}
}

static inline float eval_q8_0_row(const uint8_t *q8_emb_base,
				  const int8_t *xq, const float *xs,
				  uint32_t k, uint32_t row_idx)
{
	size_t row_stride = (size_t)k + (size_t)(k >> 4);
	const uint8_t *row_ptr = q8_emb_base + (size_t)row_idx * row_stride;

#if defined(__aarch64__) && defined(__ARM_NEON)
	if ((k & 127U) == 0U && matmul_q8_0_v2_range_arm64 != NULL) {
		float val = 0.0f;
		/* Pass row_ptr as base with r0=0, r1=1 because the ASM kernel writes out[r0]. */
		matmul_q8_0_v2_range_arm64(row_ptr, xq, xs, &val, k, 0U, 1U);
		return val;
	}
#endif
	const int8_t *wq = (const int8_t *)row_ptr;
	const uint16_t *ws = (const uint16_t *)(row_ptr + k);
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		int32_t isum = 0;
		for (uint32_t j = 0U; j < 32U; ++j) {
			isum += (int32_t)wq[b * 32U + j] * (int32_t)xq[b * 32U + j];
		}
		sum = fmaf((float)isum, fp16_bits_to_f32(ws[b]) * xs[b], sum);
	}
	return sum;
}

/* Compute exact L2 norms of x_a8, (x_q8 - x_a8), and x_q8 for certified Cauchy-Schwarz pruning. */
static bool compute_cert_act_norms(const float *a_row, float a_scale, float a_inv,
				   const int8_t *xq, const float *xs, uint32_t k,
				   double gamma_k, double *norm_a8_out, double *w_coeff_out)
{
	uint32_t nb = k / 32U;
	double sum_a8 = 0.0, sum_dx = 0.0, sum_q8 = 0.0;

	for (uint32_t b = 0U; b < nb; ++b) {
		double s_q8 = (double)xs[b];

		if (!isfinite(s_q8) || fabs(s_q8) > 0x1p60) {
			return false;
		}
		int8_t qa[32];
		const float *src = a_row + b * 32U;

#if defined(__aarch64__) && defined(__ARM_NEON)
		vst1q_s8(qa, neon_quant16_f32_s8(src, a_inv));
		vst1q_s8(qa + 16, neon_quant16_f32_s8(src + 16U, a_inv));
#else
		for (uint32_t j = 0U; j < 32U; ++j) {
			float v = roundf(src[j] * a_inv);
			int q = (v < -127.0f) ? -127 : ((v > 127.0f) ? 127 : (int)v);
			qa[j] = (int8_t)q;
		}
#endif
		double s_a8 = (double)a_scale;
		for (uint32_t j = 0U; j < 32U; ++j) {
			double xa8 = (double)qa[j] * s_a8;
			double xq8 = (double)xq[b * 32U + j] * s_q8;
			double dx = xq8 - xa8;

			sum_a8 += xa8 * xa8;
			sum_dx += dx * dx;
			sum_q8 += xq8 * xq8;
		}
	}

	double guard = 1.0 + 4.0 * (double)FLT_EPSILON;
	double norm_a8 = sqrt(sum_a8) * guard;
	double norm_dx = sqrt(sum_dx) * guard;
	double norm_q8 = sqrt(sum_q8) * guard;
	double w_coeff = (norm_dx + gamma_k * norm_q8) * guard;

	if (!isfinite(norm_a8) || !isfinite(w_coeff)) {
		return false;
	}
	*norm_a8_out = norm_a8;
	*w_coeff_out = w_coeff;
	return true;
}

struct w4a8_cert_p1_m1_ctx {
	const int16_t *partial_base;
	const int32_t *corrections;
	const float   *w_scales;
	uint16_t      *scores_f16;
	size_t         wave_stride_s16;
	uint32_t       g16_offset;
	uint32_t       n_waves;
	float          a_scale;
	atomic_t       slot_seq;
	struct {
		float    top_val;
		uint32_t top_idx;
	} slots[W4A8_MAX_WORKER_SLOTS] __aligned(W4A8_CACHE_LINE);
};

static void w4a8_cert_p1_m1_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	struct w4a8_cert_p1_m1_ctx *ctx = arg;
	uint32_t slot_id = (uint32_t)atomic_inc(&ctx->slot_seq);
	if (slot_id >= W4A8_MAX_WORKER_SLOTS) {
		return;
	}

	uint32_t n_waves = ctx->n_waves;
	size_t wstride = ctx->wave_stride_s16;
	const int16_t *p0_base = ctx->partial_base;
	const int16_t *p1_base = (n_waves >= 2U) ? (p0_base + wstride) : NULL;
	float best_val = -INFINITY;
	uint32_t best_idx = UINT32_MAX;
	uint32_t abs_start = ctx->g16_offset + g16_start;
	uint32_t abs_end = ctx->g16_offset + g16_end;

	for (uint32_t blk = abs_start; blk < abs_end; blk += 64U) { /* 64 * 64B = 4 KiB */
		uint32_t end = MIN(blk + 64U, abs_end);

		invd_partial_g16_chunk(p0_base, wstride, n_waves, 1U, blk, end - blk);

#if defined(__aarch64__) && defined(__ARM_NEON)
		float32x4_t as = vdupq_n_f32(ctx->a_scale);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			size_t idx0 = (size_t)g16 * 32U;
			size_t idx1 = idx0 + 16U;
			const int32_t *corr = ctx->corrections + n0;
			const float *ws = ctx->w_scales + n0;

			int32x4_t c0 = vld1q_s32(corr);
			int32x4_t c1 = vld1q_s32(corr + 4);
			int32x4_t c2 = vld1q_s32(corr + 8);
			int32x4_t c3 = vld1q_s32(corr + 12);
			int32x4_t v0, v1, v2, v3;

			if (n_waves == 1U) {
				int16x8_t h0 = vld1q_s16(p0_base + idx0);
				int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
				int16x8_t h1 = vld1q_s16(p0_base + idx1);
				int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

				v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
					       vget_low_s16(l0));
				v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
					       vget_high_s16(l0));
				v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
					       vget_low_s16(l1));
				v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
					       vget_high_s16(l1));
			} else if (n_waves == 2U) {
				int16x8_t h0 = vld1q_s16(p0_base + idx0);
				int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
				int16x8_t h1 = vld1q_s16(p0_base + idx1);
				int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

				v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
					       vget_low_s16(l0));
				v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
					       vget_high_s16(l0));
				v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
					       vget_low_s16(l1));
				v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
					       vget_high_s16(l1));

				h0 = vld1q_s16(p1_base + idx0);
				l0 = vld1q_s16(p1_base + idx0 + 8U);
				h1 = vld1q_s16(p1_base + idx1);
				l1 = vld1q_s16(p1_base + idx1 + 8U);

				v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
					       vget_low_s16(l0));
				v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
					       vget_high_s16(l0));
				v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
					       vget_low_s16(l1));
				v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
					       vget_high_s16(l1));
			} else {
				v0 = c0;
				v1 = c1;
				v2 = c2;
				v3 = c3;
				for (uint32_t w = 0U; w < n_waves; ++w) {
					const int16_t *pw = p0_base + w * wstride;
					int16x8_t h0 = vld1q_s16(pw + idx0);
					int16x8_t l0 = vld1q_s16(pw + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(pw + idx1);
					int16x8_t l1 = vld1q_s16(pw + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				}
			}

			float32x4_t y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v0), as), vld1q_f32(ws));
			float32x4_t y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v1), as),
						   vld1q_f32(ws + 4));
			float32x4_t y2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v2), as),
						   vld1q_f32(ws + 8));
			float32x4_t y3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v3), as),
						   vld1q_f32(ws + 12));

			__fp16 *dst = (__fp16 *)(ctx->scores_f16 + n0);
			vst1q_f16(dst, vcombine_f16(vcvt_f16_f32(y0), vcvt_f16_f32(y1)));
			vst1q_f16(dst + 8, vcombine_f16(vcvt_f16_f32(y2), vcvt_f16_f32(y3)));

			float32x4_t mx = vmaxq_f32(vmaxq_f32(y0, y1), vmaxq_f32(y2, y3));
			if (__builtin_expect(vmaxvq_f32(mx) >= best_val, 0)) {
				float tmp[16];
				vst1q_f32(tmp, y0);
				vst1q_f32(tmp + 4, y1);
				vst1q_f32(tmp + 8, y2);
				vst1q_f32(tmp + 12, y3);
				for (uint32_t j = 0U; j < 16U; ++j) {
					argmax_update(tmp[j], n0 + j, &best_val, &best_idx);
				}
			}
		}
#else
		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 2U;

			for (uint32_t sub = 0U; sub < 2U; ++sub) {
				size_t idx = (size_t)(nb0 + sub) * 16U;

				for (uint32_t j = 0U; j < 8U; ++j) {
					uint32_t col = n0 + sub * 8U + j;
					int64_t acc = ctx->corrections[col];

					for (uint32_t w = 0U; w < n_waves; ++w) {
						const int16_t *p = p0_base + w * wstride + idx;
						acc += 16LL * (int64_t)p[j] + (int64_t)p[8U + j];
					}
					float y = ((float)(int32_t)acc * ctx->a_scale) *
						  ctx->w_scales[col];
					ctx->scores_f16[col] = f32_to_fp16_bits(y);
					argmax_update(y, col, &best_val, &best_idx);
				}
			}
		}
#endif
	}

	ctx->slots[slot_id].top_val = best_val;
	ctx->slots[slot_id].top_idx = best_idx;
}

struct w4a8_cert_p2_ctx {
	const uint8_t  *q8_emb_base;
	const uint16_t *scores_f16;
	const uint16_t *cert_err_f16;
	const uint16_t *cert_wnorm_f16;
	const int8_t   *xq;
	const float    *xs;
	uint32_t        k;
	uint32_t        g4_offset;
	uint32_t        seed_idx;
	float           seed_val;
	double          norm_a8;
	double          w_coeff;
	bool            force_full;
	atomic_t        slot_seq;
	struct {
		float    best_val;
		uint32_t best_idx;
		uint64_t survivors;
	} slots[W4A8_MAX_WORKER_SLOTS] __aligned(W4A8_CACHE_LINE);
};

static void w4a8_cert_p2_worker(void *arg, uint32_t g4_start, uint32_t g4_end)
{
	struct w4a8_cert_p2_ctx *ctx = arg;
	uint32_t slot_id = (uint32_t)atomic_inc(&ctx->slot_seq);
	if (slot_id >= W4A8_MAX_WORKER_SLOTS) {
		return;
	}

	uint32_t abs_start = ctx->g4_offset + g4_start;
	uint32_t abs_end = ctx->g4_offset + g4_end;
	float best_val = ctx->seed_val;
	uint32_t best_idx = ctx->seed_idx;
	uint64_t survivors = 0U;

	if (ctx->force_full) {
		for (uint32_t i = abs_start * 4U; i < abs_end * 4U; ++i) {
			if (i == ctx->seed_idx) {
				continue;
			}
			float ev = eval_q8_0_row(ctx->q8_emb_base, ctx->xq, ctx->xs, ctx->k, i);
			survivors++;
			argmax_update(ev, i, &best_val, &best_idx);
		}
		ctx->slots[slot_id].best_val = best_val;
		ctx->slots[slot_id].best_idx = best_idx;
		ctx->slots[slot_id].survivors = survivors;
		return;
	}

	double norm_a8 = ctx->norm_a8;
	double w_coeff = ctx->w_coeff;

#if defined(__aarch64__) && defined(__ARM_NEON)
	/* Conservative FP32 pre-filter (rounded strictly upward) before scalar double verify. */
	float f_guard = 1.0f + 16.0f * FLT_EPSILON;
	float32x4_t v_na8 = vdupq_n_f32((float)(norm_a8 * (double)f_guard));
	float32x4_t v_wc = vdupq_n_f32((float)(w_coeff * (double)f_guard));
	float32x4_t v_f16_eps = vdupq_n_f32(0x1p-10f * f_guard);
	float32x4_t v_floor = vdupq_n_f32(0x1p-13f);
	float32x4_t v_best = vdupq_n_f32(best_val);

	const __fp16 *sc_p = (const __fp16 *)ctx->scores_f16;
	const __fp16 *er_p = (const __fp16 *)ctx->cert_err_f16;
	const __fp16 *wn_p = (const __fp16 *)ctx->cert_wnorm_f16;

	for (uint32_t g = abs_start; g < abs_end; ++g) {
		uint32_t base = g * 4U;
		float32x4_t s = vcvt_f32_f16(vld1_f16(sc_p + base));
		float32x4_t er = vcvt_f32_f16(vld1_f16(er_p + base));
		float32x4_t wn = vcvt_f32_f16(vld1_f16(wn_p + base));
		float32x4_t rad = vfmaq_f32(vfmaq_f32(v_floor, er, v_na8), wn, v_wc);
		rad = vfmaq_f32(rad, vabsq_f32(s), v_f16_eps);
		float32x4_t upper = vaddq_f32(s, rad);

		/* vcltq_f32 is 0xFFFFFFFF iff upper < best_val (and neither is NaN). */
		uint32x4_t pruned = vcltq_f32(upper, v_best);
		if (__builtin_expect(vminvq_u32(pruned) == 0U, 0)) {
			for (uint32_t j = 0U; j < 4U; ++j) {
				uint32_t col = base + j;

				if (col == ctx->seed_idx) {
					continue;
				}
				double sd = (double)fp16_bits_to_f32(ctx->scores_f16[col]);
				double ed = (double)fp16_bits_to_f32(ctx->cert_err_f16[col]);
				double wd = (double)fp16_bits_to_f32(ctx->cert_wnorm_f16[col]);
				double up = sd + ed * norm_a8 + wd * w_coeff +
					    fabs(sd) * 0x1p-10 + 0x1p-14;

				if (!(up < (double)best_val)) {
					float ev = eval_q8_0_row(ctx->q8_emb_base, ctx->xq,
								 ctx->xs, ctx->k, col);
					survivors++;
					if (ev > best_val ||
					    (ev == best_val && col < best_idx)) {
						best_val = ev;
						best_idx = col;
						v_best = vdupq_n_f32(best_val);
					}
				}
			}
		}
	}
#else
	for (uint32_t col = abs_start * 4U; col < abs_end * 4U; ++col) {
		if (col == ctx->seed_idx) {
			continue;
		}
		double sd = (double)fp16_bits_to_f32(ctx->scores_f16[col]);
		double ed = (double)fp16_bits_to_f32(ctx->cert_err_f16[col]);
		double wd = (double)fp16_bits_to_f32(ctx->cert_wnorm_f16[col]);
		double up = sd + ed * norm_a8 + wd * w_coeff + fabs(sd) * 0x1p-10 + 0x1p-14;

		if (!(up < (double)best_val)) {
			float ev = eval_q8_0_row(ctx->q8_emb_base, ctx->xq, ctx->xs, ctx->k, col);
			survivors++;
			argmax_update(ev, col, &best_val, &best_idx);
		}
	}
#endif

	ctx->slots[slot_id].best_val = best_val;
	ctx->slots[slot_id].best_idx = best_idx;
	ctx->slots[slot_id].survivors = survivors;
}

struct w4a8_cert_batch_p1_ctx {
	const int16_t  *partial_base;
	const int32_t  *corrections;
	const float    *w_scales;
	const float    *a_scales;
	const uint16_t *cert_err_f16;
	const uint16_t *cert_wnorm_f16;
	const uint8_t  *q8_emb_base;
	const int8_t   *xq_base;
	const float    *xs_base;
	uint16_t       *scores_f16_base; /* Only for unseeded rows (indexed by unseed_slot[r]) */
	size_t          wave_stride_s16;
	uint32_t        k;
	uint32_t        n;
	uint32_t        m_chunk;
	uint32_t        n_waves;
	bool            has_seed[W4A8_MAX_M_LOGICAL_CHUNK];
	bool            force_full[W4A8_MAX_M_LOGICAL_CHUNK];
	uint32_t        seed_idx[W4A8_MAX_M_LOGICAL_CHUNK];
	float           seed_val[W4A8_MAX_M_LOGICAL_CHUNK];
	int32_t         unseed_slot[W4A8_MAX_M_LOGICAL_CHUNK];
	double          norm_a8[W4A8_MAX_M_LOGICAL_CHUNK];
	double          w_coeff[W4A8_MAX_M_LOGICAL_CHUNK];
	atomic_t        slot_seq;
	struct {
		float    val[W4A8_MAX_M_LOGICAL_CHUNK];
		uint32_t idx[W4A8_MAX_M_LOGICAL_CHUNK];
		uint64_t survivors;
	} slots[W4A8_MAX_WORKER_SLOTS] __aligned(W4A8_CACHE_LINE);
};

/*
 * Batched M=2..12 certified Pass 1:
 * - Seeded rows prune directly against exact Q8_0 seed_val[r] in registers and
 *   verify only surviving candidates (zero scores_f16 write and zero Pass 2).
 * - Unseeded rows store compact FP16 scores_f16 + coarse top_idx for Pass 2.
 */
static void w4a8_cert_batch_p1_worker(void *arg, uint32_t g16_start, uint32_t g16_end)
{
	struct w4a8_cert_batch_p1_ctx *ctx = arg;
	uint32_t slot_id = (uint32_t)atomic_inc(&ctx->slot_seq);
	if (slot_id >= W4A8_MAX_WORKER_SLOTS) {
		return;
	}

	uint32_t m_chunk = ctx->m_chunk;
	uint32_t n_waves = ctx->n_waves;
	uint32_t k = ctx->k;
	uint32_t nb_k = k / 32U;
	size_t wstride = ctx->wave_stride_s16;
	const int16_t *p0_base = ctx->partial_base;
	const int16_t *p1_base = (n_waves >= 2U) ? (p0_base + wstride) : NULL;
	uint32_t chunk_g16 = MAX(1U, 64U / m_chunk);

	float *cur_val = ctx->slots[slot_id].val;
	uint32_t *cur_idx = ctx->slots[slot_id].idx;
	uint64_t survivors = 0U;

	for (uint32_t r = 0U; r < m_chunk; ++r) {
		if (ctx->has_seed[r]) {
			cur_val[r] = ctx->seed_val[r];
			cur_idx[r] = ctx->seed_idx[r];
		} else {
			cur_val[r] = -INFINITY;
			cur_idx[r] = UINT32_MAX;
		}
	}

	for (uint32_t blk = g16_start; blk < g16_end; blk += chunk_g16) {
		uint32_t end = MIN(blk + chunk_g16, g16_end);

		invd_partial_g16_chunk(p0_base, wstride, n_waves, m_chunk, blk, end - blk);

		for (uint32_t g16 = blk; g16 < end; ++g16) {
			uint32_t n0 = g16 * 16U;
			uint32_t nb0 = g16 * 2U;
			const int32_t *corr = ctx->corrections + n0;
			const float *ws = ctx->w_scales + n0;

#if defined(__aarch64__) && defined(__ARM_NEON)
			int32x4_t c0 = vld1q_s32(corr);
			int32x4_t c1 = vld1q_s32(corr + 4);
			int32x4_t c2 = vld1q_s32(corr + 8);
			int32x4_t c3 = vld1q_s32(corr + 12);
			float32x4_t w0 = vld1q_f32(ws);
			float32x4_t w1 = vld1q_f32(ws + 4);
			float32x4_t w2 = vld1q_f32(ws + 8);
			float32x4_t w3 = vld1q_f32(ws + 12);
			const __fp16 *er_p = (const __fp16 *)(ctx->cert_err_f16 + n0);
			const __fp16 *wn_p = (const __fp16 *)(ctx->cert_wnorm_f16 + n0);
			float32x4_t er0 = vcvt_f32_f16(vld1_f16(er_p));
			float32x4_t er1 = vcvt_f32_f16(vld1_f16(er_p + 4));
			float32x4_t er2 = vcvt_f32_f16(vld1_f16(er_p + 8));
			float32x4_t er3 = vcvt_f32_f16(vld1_f16(er_p + 12));
			float32x4_t wn0 = vcvt_f32_f16(vld1_f16(wn_p));
			float32x4_t wn1 = vcvt_f32_f16(vld1_f16(wn_p + 4));
			float32x4_t wn2 = vcvt_f32_f16(vld1_f16(wn_p + 8));
			float32x4_t wn3 = vcvt_f32_f16(vld1_f16(wn_p + 12));
#endif

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				if (ctx->has_seed[r] && ctx->force_full[r]) {
					const int8_t *xq_r = ctx->xq_base + (size_t)r * k;
					const float *xs_r = ctx->xs_base + (size_t)r * nb_k;

					for (uint32_t j = 0U; j < 16U; ++j) {
						uint32_t col = n0 + j;
						if (col == ctx->seed_idx[r]) {
							continue;
						}
						float ev = eval_q8_0_row(ctx->q8_emb_base, xq_r,
									 xs_r, k, col);
						survivors++;
						argmax_update(ev, col, &cur_val[r], &cur_idx[r]);
					}
					continue;
				}

				float yvals[16];
#if defined(__aarch64__) && defined(__ARM_NEON)
				size_t idx0 = ((size_t)nb0 * m_chunk + r) * 16U;
				size_t idx1 = ((size_t)(nb0 + 1U) * m_chunk + r) * 16U;
				int32x4_t v0, v1, v2, v3;

				if (n_waves == 1U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else if (n_waves == 2U) {
					int16x8_t h0 = vld1q_s16(p0_base + idx0);
					int16x8_t l0 = vld1q_s16(p0_base + idx0 + 8U);
					int16x8_t h1 = vld1q_s16(p0_base + idx1);
					int16x8_t l1 = vld1q_s16(p0_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(c0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(c1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(c2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(c3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));

					h0 = vld1q_s16(p1_base + idx0);
					l0 = vld1q_s16(p1_base + idx0 + 8U);
					h1 = vld1q_s16(p1_base + idx1);
					l1 = vld1q_s16(p1_base + idx1 + 8U);

					v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
						       vget_low_s16(l0));
					v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
						       vget_high_s16(l0));
					v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
						       vget_low_s16(l1));
					v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
						       vget_high_s16(l1));
				} else {
					v0 = c0;
					v1 = c1;
					v2 = c2;
					v3 = c3;
					for (uint32_t w = 0U; w < n_waves; ++w) {
						const int16_t *pw = p0_base + w * wstride;
						int16x8_t h0 = vld1q_s16(pw + idx0);
						int16x8_t l0 = vld1q_s16(pw + idx0 + 8U);
						int16x8_t h1 = vld1q_s16(pw + idx1);
						int16x8_t l1 = vld1q_s16(pw + idx1 + 8U);

						v0 = vaddw_s16(vmlal_n_s16(v0, vget_low_s16(h0), 16),
							       vget_low_s16(l0));
						v1 = vaddw_s16(vmlal_n_s16(v1, vget_high_s16(h0), 16),
							       vget_high_s16(l0));
						v2 = vaddw_s16(vmlal_n_s16(v2, vget_low_s16(h1), 16),
							       vget_low_s16(l1));
						v3 = vaddw_s16(vmlal_n_s16(v3, vget_high_s16(h1), 16),
							       vget_high_s16(l1));
					}
				}

				float32x4_t as = vdupq_n_f32(ctx->a_scales[r]);
				float32x4_t y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v0), as), w0);
				float32x4_t y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v1), as), w1);
				float32x4_t y2 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v2), as), w2);
				float32x4_t y3 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(v3), as), w3);

				if (ctx->has_seed[r]) {
					float f_guard = 1.0f + 16.0f * FLT_EPSILON;
					float32x4_t v_na8 = vdupq_n_f32(
						(float)(ctx->norm_a8[r] * (double)f_guard));
					float32x4_t v_wc = vdupq_n_f32(
						(float)(ctx->w_coeff[r] * (double)f_guard));
					float32x4_t v_fl = vdupq_n_f32(0x1p-20f);
					float32x4_t v_best = vdupq_n_f32(cur_val[r]);

					float32x4_t u0 = vaddq_f32(y0, vfmaq_f32(vfmaq_f32(v_fl, er0, v_na8), wn0, v_wc));
					float32x4_t u1 = vaddq_f32(y1, vfmaq_f32(vfmaq_f32(v_fl, er1, v_na8), wn1, v_wc));
					float32x4_t u2 = vaddq_f32(y2, vfmaq_f32(vfmaq_f32(v_fl, er2, v_na8), wn2, v_wc));
					float32x4_t u3 = vaddq_f32(y3, vfmaq_f32(vfmaq_f32(v_fl, er3, v_na8), wn3, v_wc));

					uint32x4_t ok = vandq_u32(
						vandq_u32(vcltq_f32(u0, v_best),
							  vcltq_f32(u1, v_best)),
						vandq_u32(vcltq_f32(u2, v_best),
							  vcltq_f32(u3, v_best)));
					if (__builtin_expect(vminvq_u32(ok) == 0U, 0)) {
						vst1q_f32(yvals, y0);
						vst1q_f32(yvals + 4, y1);
						vst1q_f32(yvals + 8, y2);
						vst1q_f32(yvals + 12, y3);
						const int8_t *xq_r = ctx->xq_base + (size_t)r * k;
						const float *xs_r = ctx->xs_base + (size_t)r * nb_k;

						for (uint32_t j = 0U; j < 16U; ++j) {
							uint32_t col = n0 + j;
							if (col == ctx->seed_idx[r]) {
								continue;
							}
							double ed = (double)fp16_bits_to_f32(
								ctx->cert_err_f16[col]);
							double wd = (double)fp16_bits_to_f32(
								ctx->cert_wnorm_f16[col]);
							double up = (double)yvals[j] +
								    ed * ctx->norm_a8[r] +
								    wd * ctx->w_coeff[r] + 0x1p-20;

							if (!(up < (double)cur_val[r])) {
								float ev = eval_q8_0_row(
									ctx->q8_emb_base, xq_r,
									xs_r, k, col);
								survivors++;
								argmax_update(ev, col,
									      &cur_val[r],
									      &cur_idx[r]);
							}
						}
					}
				} else {
					__fp16 *dst = (__fp16 *)(ctx->scores_f16_base +
						(size_t)ctx->unseed_slot[r] * ctx->n + n0);
					vst1q_f16(dst, vcombine_f16(vcvt_f16_f32(y0),
								    vcvt_f16_f32(y1)));
					vst1q_f16(dst + 8, vcombine_f16(vcvt_f16_f32(y2),
									vcvt_f16_f32(y3)));
					float32x4_t mx = vmaxq_f32(vmaxq_f32(y0, y1),
								   vmaxq_f32(y2, y3));
					if (__builtin_expect(vmaxvq_f32(mx) >= cur_val[r], 0)) {
						vst1q_f32(yvals, y0);
						vst1q_f32(yvals + 4, y1);
						vst1q_f32(yvals + 8, y2);
						vst1q_f32(yvals + 12, y3);
						for (uint32_t j = 0U; j < 16U; ++j) {
							argmax_update(yvals[j], n0 + j,
								      &cur_val[r], &cur_idx[r]);
						}
					}
				}
#else
				float as_s = ctx->a_scales[r];
				for (uint32_t sub = 0U; sub < 2U; ++sub) {
					size_t idx = ((size_t)(nb0 + sub) * m_chunk + r) * 16U;

					for (uint32_t j = 0U; j < 8U; ++j) {
						uint32_t c_idx = sub * 8U + j;
						int64_t acc = corr[c_idx];

						for (uint32_t w = 0U; w < n_waves; ++w) {
							const int16_t *p = p0_base + w * wstride + idx;
							acc += 16LL * (int64_t)p[j] +
							       (int64_t)p[8U + j];
						}
						yvals[c_idx] = ((float)(int32_t)acc * as_s) *
							       ws[c_idx];
					}
				}

				if (ctx->has_seed[r]) {
					const int8_t *xq_r = ctx->xq_base + (size_t)r * k;
					const float *xs_r = ctx->xs_base + (size_t)r * nb_k;

					for (uint32_t j = 0U; j < 16U; ++j) {
						uint32_t col = n0 + j;
						if (col == ctx->seed_idx[r]) {
							continue;
						}
						double ed = (double)fp16_bits_to_f32(
							ctx->cert_err_f16[col]);
						double wd = (double)fp16_bits_to_f32(
							ctx->cert_wnorm_f16[col]);
						double up = (double)yvals[j] +
							    ed * ctx->norm_a8[r] +
							    wd * ctx->w_coeff[r] + 0x1p-20;

						if (!(up < (double)cur_val[r])) {
							float ev = eval_q8_0_row(ctx->q8_emb_base,
										 xq_r, xs_r, k,
										 col);
							survivors++;
							argmax_update(ev, col, &cur_val[r],
								      &cur_idx[r]);
						}
					}
				} else {
					uint16_t *dst = ctx->scores_f16_base +
						(size_t)ctx->unseed_slot[r] * ctx->n + n0;

					for (uint32_t j = 0U; j < 16U; ++j) {
						dst[j] = f32_to_fp16_bits(yvals[j]);
						argmax_update(yvals[j], n0 + j, &cur_val[r],
							      &cur_idx[r]);
					}
				}
#endif
			}
		}
	}

	ctx->slots[slot_id].survivors = survivors;
}

static int w4a8_cert_argmax_m1_from_feat_locked(const struct rknpu_w4a8_matrix *w,
						const uint8_t *q8_emb_base,
						const float *a_row, uint32_t draft_seed,
						size_t feat_bytes, uint32_t core_mask,
						uint32_t submit_flags,
						uint32_t *out_token, float *out_val)
{
	static struct w4a8_cert_p1_m1_ctx p1;
	static struct w4a8_cert_p2_ctx p2;

	uint32_t nb_k = w->k / 32U;
	double nu = (double)(nb_k + 4U) * (double)FLT_EPSILON;
	double gamma_k = nu / (1.0 - nu);
	int8_t *xq_base = (int8_t *)g_ws.q8_act_buf;
	float *xs_base = (float *)(g_ws.q8_act_buf + ROUND_UP((size_t)w->k, 16U));
	double norm_a8 = 0.0, w_coeff = 0.0;
	uint64_t qstart = rknpu_trace_start();

	quantize_x_q8_0_row(a_row, xq_base, xs_base, w->k);
	bool force_full = !compute_cert_act_norms(a_row, g_ws.a_scale[0], g_ws.a_inv[0],
						  xq_base, xs_base, w->k, gamma_k,
						  &norm_a8, &w_coeff);
	if (force_full) {
		g_cert_stats.full_fallbacks++;
	}
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);

	uint16_t *scores_f16 = (uint16_t *)g_ws.cpu_scratch;
	uint32_t thr = (w->n >= 4096U) ? 4U : 1U;
	int err;

	if (w4a8_can_split_half(w)) {
		uint32_t avail = rknpu_active_core_mask();
		uint32_t eff_mask = effective_core_mask(core_mask, avail,
							(w->n / 2U) / W4A8_N_BLOCK);
		if (eff_mask == 0U) {
			return -ENODEV;
		}

		struct rknpu_core_chain dyn_half[2][RKNPU_MAX_CORES];
		const struct rknpu_core_chain *c0 = NULL;
		const struct rknpu_core_chain *c1 = NULL;
		uint32_t run_flags = 0U;

		err = w4a8_prepare_half_chains_locked(w, eff_mask, submit_flags,
						      dyn_half, &c0, &c1, &run_flags);
		if (err != 0) {
			return err;
		}
		err = rknpu_cache_clean(g_ws.feat_phys, feat_bytes);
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

		/* Start Half 1 immediately and overlap Half 0 Pass 1 + Pass 2 on 4xA76. */
		err = rknpu_submit_chain_start(eff_mask, c1, run_flags,
					       RKNPU_SUBMIT_TIMEOUT_US, &job1);
		if (err != 0) {
			return err;
		}

		uint32_t half_n = w->n / 2U;
		uint32_t half_g16 = half_n / 16U;
		uint32_t half_g4 = half_n / 4U;
		uint64_t surv = 0U;

		uint64_t start = rknpu_trace_start();
		p1.partial_base = g_ws.partial;
		p1.corrections = w->corrections;
		p1.w_scales = w->scales;
		p1.scores_f16 = scores_f16;
		p1.wave_stride_s16 = (size_t)2U * w->n;
		p1.g16_offset = 0U;
		p1.n_waves = w->n_waves;
		p1.a_scale = g_ws.a_scale[0];
		atomic_set(&p1.slot_seq, 0);

		w4a8_par_for(half_g16, thr, w4a8_cert_p1_m1_worker, &p1);

		uint32_t n_slots = MIN((uint32_t)atomic_get(&p1.slot_seq),
				       W4A8_MAX_WORKER_SLOTS);
		float top0_v = -INFINITY;
		uint32_t top0_idx = 0U;

		for (uint32_t s = 0U; s < n_slots; ++s) {
			if (p1.slots[s].top_idx != UINT32_MAX) {
				argmax_update(p1.slots[s].top_val, p1.slots[s].top_idx,
					      &top0_v, &top0_idx);
			}
		}

		uint32_t seed0_idx = top0_idx;
		float seed0_val = eval_q8_0_row(q8_emb_base, xq_base, xs_base, w->k, seed0_idx);
		surv++;

		if (draft_seed < w->n && draft_seed != seed0_idx) {
			float dv = eval_q8_0_row(q8_emb_base, xq_base, xs_base, w->k, draft_seed);
			surv++;
			argmax_update(dv, draft_seed, &seed0_val, &seed0_idx);
		}

		p2.q8_emb_base = q8_emb_base;
		p2.scores_f16 = scores_f16;
		p2.cert_err_f16 = w->cert_err_f16;
		p2.cert_wnorm_f16 = w->cert_wnorm_f16;
		p2.xq = xq_base;
		p2.xs = xs_base;
		p2.k = w->k;
		p2.g4_offset = 0U;
		p2.seed_idx = seed0_idx;
		p2.seed_val = seed0_val;
		p2.norm_a8 = norm_a8;
		p2.w_coeff = w_coeff;
		p2.force_full = force_full;
		atomic_set(&p2.slot_seq, 0);

		w4a8_par_for(half_g4, thr, w4a8_cert_p2_worker, &p2);

		uint32_t p2_slots0 = MIN((uint32_t)atomic_get(&p2.slot_seq),
					 W4A8_MAX_WORKER_SLOTS);
		float best0_v = seed0_val;
		uint32_t best0_i = seed0_idx;

		for (uint32_t s = 0U; s < p2_slots0; ++s) {
			argmax_update(p2.slots[s].best_val, p2.slots[s].best_idx,
				      &best0_v, &best0_i);
			surv += p2.slots[s].survivors;
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CERT_REFINE, 1U);

		/* Wait for Half 1 NPU completion, then refine Half 1 seeded with Half 0 exact max. */
		err = rknpu_submit_chain_wait(&job1, NULL);
		if (err != 0) {
			return err;
		}

		start = rknpu_trace_start();
		p1.g16_offset = half_g16;
		atomic_set(&p1.slot_seq, 0);
		w4a8_par_for(half_g16, thr, w4a8_cert_p1_m1_worker, &p1);

		n_slots = MIN((uint32_t)atomic_get(&p1.slot_seq), W4A8_MAX_WORKER_SLOTS);
		float top1_v = -INFINITY;
		uint32_t top1_idx = half_n;

		for (uint32_t s = 0U; s < n_slots; ++s) {
			if (p1.slots[s].top_idx != UINT32_MAX) {
				argmax_update(p1.slots[s].top_val, p1.slots[s].top_idx,
					      &top1_v, &top1_idx);
			}
		}

		float seed1_val = best0_v;
		uint32_t seed1_idx = best0_i;
		if (top1_idx != seed1_idx) {
			float ev1 = eval_q8_0_row(q8_emb_base, xq_base, xs_base, w->k, top1_idx);
			surv++;
			argmax_update(ev1, top1_idx, &seed1_val, &seed1_idx);
		}

		p2.g4_offset = half_g4;
		p2.seed_idx = seed1_idx;
		p2.seed_val = seed1_val;
		atomic_set(&p2.slot_seq, 0);

		w4a8_par_for(half_g4, thr, w4a8_cert_p2_worker, &p2);

		uint32_t p2_slots1 = MIN((uint32_t)atomic_get(&p2.slot_seq),
					 W4A8_MAX_WORKER_SLOTS);
		float best_v = seed1_val;
		uint32_t best_i = seed1_idx;

		for (uint32_t s = 0U; s < p2_slots1; ++s) {
			argmax_update(p2.slots[s].best_val, p2.slots[s].best_idx,
				      &best_v, &best_i);
			surv += p2.slots[s].survivors;
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CERT_REFINE, 1U);

		float coarse_v = top0_v;
		uint32_t coarse_idx = top0_idx;
		argmax_update(top1_v, top1_idx, &coarse_v, &coarse_idx);

		*out_token = best_i;
		if (out_val) {
			*out_val = best_v;
		}
		g_cert_stats.calls++;
		g_cert_stats.rows_total++;
		g_cert_stats.survivors += surv;
		g_cert_stats.corrected += (best_i != coarse_idx) ? 1U : 0U;
		return 0;
	}

	err = submit_w4a8_chunk_locked(w, 1U, feat_bytes, g_ws.partial_phys,
				       core_mask, submit_flags);
	if (err != 0) {
		return err;
	}

	uint64_t start = rknpu_trace_start();

	p1.partial_base = g_ws.partial;
	p1.corrections = w->corrections;
	p1.w_scales = w->scales;
	p1.scores_f16 = scores_f16;
	p1.wave_stride_s16 = (size_t)2U * w->n;
	p1.g16_offset = 0U;
	p1.n_waves = w->n_waves;
	p1.a_scale = g_ws.a_scale[0];
	atomic_set(&p1.slot_seq, 0);

	w4a8_par_for(w->n / 16U, thr, w4a8_cert_p1_m1_worker, &p1);

	uint32_t n_slots = MIN((uint32_t)atomic_get(&p1.slot_seq), W4A8_MAX_WORKER_SLOTS);
	float top_v = -INFINITY;
	uint32_t top_idx = 0U;

	for (uint32_t s = 0U; s < n_slots; ++s) {
		if (p1.slots[s].top_idx != UINT32_MAX) {
			argmax_update(p1.slots[s].top_val, p1.slots[s].top_idx, &top_v, &top_idx);
		}
	}

	uint32_t seed_idx = top_idx;
	float seed_val = eval_q8_0_row(q8_emb_base, xq_base, xs_base, w->k, seed_idx);
	uint64_t surv = 1U;

	if (draft_seed < w->n && draft_seed != seed_idx) {
		float dv = eval_q8_0_row(q8_emb_base, xq_base, xs_base, w->k, draft_seed);
		surv++;
		argmax_update(dv, draft_seed, &seed_val, &seed_idx);
	}

	p2.q8_emb_base = q8_emb_base;
	p2.scores_f16 = scores_f16;
	p2.cert_err_f16 = w->cert_err_f16;
	p2.cert_wnorm_f16 = w->cert_wnorm_f16;
	p2.xq = xq_base;
	p2.xs = xs_base;
	p2.k = w->k;
	p2.g4_offset = 0U;
	p2.seed_idx = seed_idx;
	p2.seed_val = seed_val;
	p2.norm_a8 = norm_a8;
	p2.w_coeff = w_coeff;
	p2.force_full = force_full;
	atomic_set(&p2.slot_seq, 0);

	w4a8_par_for(w->n / 4U, thr, w4a8_cert_p2_worker, &p2);

	uint32_t p2_slots = MIN((uint32_t)atomic_get(&p2.slot_seq), W4A8_MAX_WORKER_SLOTS);
	float best_v = seed_val;
	uint32_t best_i = seed_idx;

	for (uint32_t s = 0U; s < p2_slots; ++s) {
		argmax_update(p2.slots[s].best_val, p2.slots[s].best_idx, &best_v, &best_i);
		surv += p2.slots[s].survivors;
	}

	*out_token = best_i;
	if (out_val) {
		*out_val = best_v;
	}
	g_cert_stats.calls++;
	g_cert_stats.rows_total++;
	g_cert_stats.survivors += surv;
	g_cert_stats.corrected += (best_i != top_idx) ? 1U : 0U;
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CERT_REFINE, 1U);
	return 0;
}

int rknpu_w4a8_run_certified_argmax(const struct rknpu_w4a8_matrix *w,
				    const uint8_t *q8_emb_base,
				    const float *a, uint32_t m,
				    const uint32_t *draft_seeds,
				    uint32_t core_mask, uint32_t submit_flags,
				    uint32_t *out_tokens, float *out_vals)
{
	if (!w || !w->weights || !w->scales || !w->corrections ||
	    !w->cert_err_f16 || !w->cert_wnorm_f16 || !q8_emb_base ||
	    !a || !out_tokens || m == 0U ||
	    w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t nb_k = w->k / 32U;
	size_t q8_per_row = ROUND_UP((size_t)w->k + (size_t)nb_k * sizeof(float), 16U);
	uint32_t max_m_q8 = (uint32_t)(g_ws.q8_act_bytes / q8_per_row);
	uint32_t max_m_npu = compute_max_m_chunk(w->k, w->n, w->n_waves);
	size_t score_row_bytes = (size_t)w->n * sizeof(uint16_t);
	uint32_t max_unseed_slots = (uint32_t)(g_ws.cpu_scratch_bytes / score_row_bytes);

	uint32_t max_m = MIN(max_m_npu, max_m_q8);
	if (!draft_seeds) {
		max_m = MIN(max_m, max_unseed_slots);
	} else if (max_unseed_slots == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}
	if (max_m == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	if (m == 1U) {
		size_t feat_bytes = 0U;

		err = compute_activation_scales(a, 1U, w->k, g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}
		uint64_t qstart = rknpu_trace_start();
		err = w4a8_pack_m1_feat_locked(w, a, g_ws.a_inv[0], &feat_bytes);
		rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
		if (err != 0) {
			goto out_unlock;
		}
		uint32_t seed = draft_seeds ? draft_seeds[0] : UINT32_MAX;

		err = w4a8_cert_argmax_m1_from_feat_locked(w, q8_emb_base, a, seed,
							   feat_bytes, core_mask, submit_flags,
							   &out_tokens[0],
							   out_vals ? &out_vals[0] : NULL);
		goto out_unlock;
	}

	double nu = (double)(nb_k + 4U) * (double)FLT_EPSILON;
	double gamma_k = nu / (1.0 - nu);
	uint32_t step_m = (m > max_m && max_m >= 8U) ? round_down_pow2_u32(max_m) : max_m;

	for (uint32_t m0 = 0U; m0 < m; ) {
		uint32_t m_chunk = MIN(step_m, m - m0);
		const float *a_ptr = a + (size_t)m0 * w->k;

		/* Clamp m_chunk if unseeded rows in this slice exceed cpu_scratch capacity. */
		if (draft_seeds) {
			uint32_t unseeded = 0U;
			for (uint32_t r = 0U; r < m_chunk; ++r) {
				if (draft_seeds[m0 + r] >= w->n) {
					if (unseeded >= max_unseed_slots) {
						m_chunk = r;
						break;
					}
					unseeded++;
				}
			}
			if (m_chunk == 0U) {
				err = -ENOMEM;
				goto out_unlock;
			}
		}

		err = compute_activation_scales(a_ptr, m_chunk, w->k, g_ws.a_scale, g_ws.a_inv);
		if (err != 0) {
			goto out_unlock;
		}

		/* Quantize Q8_0 activations and compute exact Cauchy-Schwarz norm bounds. */
		static struct w4a8_cert_p1_m1_ctx p1;
		static struct w4a8_cert_p2_ctx p2;
		static struct w4a8_cert_batch_p1_ctx bp1;
		int8_t *xq_base = (int8_t *)g_ws.q8_act_buf;
		float *xs_base = (float *)(g_ws.q8_act_buf +
					   ROUND_UP((size_t)m_chunk * w->k, 16U));
		double *norm_a8 = bp1.norm_a8;
		double *w_coeff = bp1.w_coeff;
		bool *force_full = bp1.force_full;
		uint64_t start = rknpu_trace_start();

		for (uint32_t r = 0U; r < m_chunk; ++r) {
			const float *arow = a_ptr + (size_t)r * w->k;
			int8_t *xq_r = xq_base + (size_t)r * w->k;
			float *xs_r = xs_base + (size_t)r * nb_k;

			quantize_x_q8_0_row(arow, xq_r, xs_r, w->k);
			force_full[r] = !compute_cert_act_norms(arow, g_ws.a_scale[r],
								g_ws.a_inv[r], xq_r, xs_r, w->k,
								gamma_k, &norm_a8[r], &w_coeff[r]);
			if (force_full[r]) {
				g_cert_stats.full_fallbacks++;
			}
		}

		/* Submit 3-core NPU W4A8 shortlist. */
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_QUANT, m_chunk);
		err = quant_and_submit_locked(w, a_ptr, g_ws.a_inv, m_chunk,
					      core_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}

		uint32_t thr = (w->n >= 4096U) ? 4U : 1U;
		start = rknpu_trace_start();

		if (m_chunk == 1U) {
			uint16_t *scores_f16 = (uint16_t *)g_ws.cpu_scratch;
			p1.partial_base = g_ws.partial;
			p1.corrections = w->corrections;
			p1.w_scales = w->scales;
			p1.scores_f16 = scores_f16;
			p1.wave_stride_s16 = (size_t)2U * w->n;
			p1.g16_offset = 0U;
			p1.n_waves = w->n_waves;
			p1.a_scale = g_ws.a_scale[0];
			atomic_set(&p1.slot_seq, 0);

			w4a8_par_for(w->n / 16U, thr, w4a8_cert_p1_m1_worker, &p1);

			uint32_t n_slots = MIN((uint32_t)atomic_get(&p1.slot_seq),
					       W4A8_MAX_WORKER_SLOTS);
			float top_v = -INFINITY;
			uint32_t top_idx = 0U;

			for (uint32_t s = 0U; s < n_slots; ++s) {
				if (p1.slots[s].top_idx != UINT32_MAX) {
					argmax_update(p1.slots[s].top_val, p1.slots[s].top_idx,
						      &top_v, &top_idx);
				}
			}

			/* Seed exact Q8_0 logit at coarse top_idx (and optional draft seed). */
			uint32_t seed_idx = top_idx;
			float seed_val = eval_q8_0_row(q8_emb_base, xq_base, xs_base,
						       w->k, seed_idx);
			uint64_t surv = 1U;

			if (draft_seeds && draft_seeds[m0] < w->n && draft_seeds[m0] != seed_idx) {
				float dv = eval_q8_0_row(q8_emb_base, xq_base, xs_base,
							 w->k, draft_seeds[m0]);
				surv++;
				argmax_update(dv, draft_seeds[m0], &seed_val, &seed_idx);
			}

			p2.q8_emb_base = q8_emb_base;
			p2.scores_f16 = scores_f16;
			p2.cert_err_f16 = w->cert_err_f16;
			p2.cert_wnorm_f16 = w->cert_wnorm_f16;
			p2.xq = xq_base;
			p2.xs = xs_base;
			p2.k = w->k;
			p2.g4_offset = 0U;
			p2.seed_idx = seed_idx;
			p2.seed_val = seed_val;
			p2.norm_a8 = norm_a8[0];
			p2.w_coeff = w_coeff[0];
			p2.force_full = force_full[0];
			atomic_set(&p2.slot_seq, 0);

			w4a8_par_for(w->n / 4U, thr, w4a8_cert_p2_worker, &p2);

			uint32_t p2_slots = MIN((uint32_t)atomic_get(&p2.slot_seq),
						W4A8_MAX_WORKER_SLOTS);
			float best_v = seed_val;
			uint32_t best_i = seed_idx;

			for (uint32_t s = 0U; s < p2_slots; ++s) {
				argmax_update(p2.slots[s].best_val, p2.slots[s].best_idx,
					      &best_v, &best_i);
				surv += p2.slots[s].survivors;
			}

			out_tokens[m0] = best_i;
			if (out_vals) {
				out_vals[m0] = best_v;
			}
			g_cert_stats.calls++;
			g_cert_stats.rows_total++;
			g_cert_stats.survivors += surv;
			g_cert_stats.corrected += (best_i != top_idx) ? 1U : 0U;
		} else {
			bp1.partial_base = g_ws.partial;
			bp1.corrections = w->corrections;
			bp1.w_scales = w->scales;
			bp1.a_scales = g_ws.a_scale;
			bp1.cert_err_f16 = w->cert_err_f16;
			bp1.cert_wnorm_f16 = w->cert_wnorm_f16;
			bp1.q8_emb_base = q8_emb_base;
			bp1.xq_base = xq_base;
			bp1.xs_base = xs_base;
			bp1.scores_f16_base = (uint16_t *)g_ws.cpu_scratch;
			bp1.wave_stride_s16 = (size_t)(2U * m_chunk) * w->n;
			bp1.k = w->k;
			bp1.n = w->n;
			bp1.m_chunk = m_chunk;
			bp1.n_waves = w->n_waves;
			atomic_set(&bp1.slot_seq, 0);

			int32_t next_unseed = 0;
			uint64_t surv = 0U;

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				if (draft_seeds && draft_seeds[m0 + r] < w->n) {
					uint32_t sid = draft_seeds[m0 + r];

					bp1.has_seed[r] = true;
					bp1.seed_idx[r] = sid;
					bp1.seed_val[r] = eval_q8_0_row(
						q8_emb_base, xq_base + (size_t)r * w->k,
						xs_base + (size_t)r * nb_k, w->k, sid);
					bp1.unseed_slot[r] = -1;
					surv++;
				} else {
					bp1.has_seed[r] = false;
					bp1.unseed_slot[r] = next_unseed++;
				}
			}

			w4a8_par_for(w->n / 16U, thr, w4a8_cert_batch_p1_worker, &bp1);

			uint32_t n_slots = MIN((uint32_t)atomic_get(&bp1.slot_seq),
					       W4A8_MAX_WORKER_SLOTS);
			for (uint32_t s = 0U; s < n_slots; ++s) {
				surv += bp1.slots[s].survivors;
			}

			for (uint32_t r = 0U; r < m_chunk; ++r) {
				if (bp1.has_seed[r]) {
					float best_v = bp1.seed_val[r];
					uint32_t best_i = bp1.seed_idx[r];

					for (uint32_t s = 0U; s < n_slots; ++s) {
						argmax_update(bp1.slots[s].val[r],
							      bp1.slots[s].idx[r],
							      &best_v, &best_i);
					}
					out_tokens[m0 + r] = best_i;
					if (out_vals) {
						out_vals[m0 + r] = best_v;
					}
					g_cert_stats.corrected +=
						(best_i != bp1.seed_idx[r]) ? 1U : 0U;
				} else {
					float top_v = -INFINITY;
					uint32_t top_idx = 0U;

					for (uint32_t s = 0U; s < n_slots; ++s) {
						if (bp1.slots[s].idx[r] != UINT32_MAX) {
							argmax_update(bp1.slots[s].val[r],
								      bp1.slots[s].idx[r],
								      &top_v, &top_idx);
						}
					}

					const int8_t *xq_r = xq_base + (size_t)r * w->k;
					const float *xs_r = xs_base + (size_t)r * nb_k;
					float seed_v = eval_q8_0_row(q8_emb_base, xq_r, xs_r,
								     w->k, top_idx);
					surv++;

					p2.q8_emb_base = q8_emb_base;
					p2.scores_f16 = bp1.scores_f16_base +
						(size_t)bp1.unseed_slot[r] * w->n;
					p2.cert_err_f16 = w->cert_err_f16;
					p2.cert_wnorm_f16 = w->cert_wnorm_f16;
					p2.xq = xq_r;
					p2.xs = xs_r;
					p2.k = w->k;
					p2.g4_offset = 0U;
					p2.seed_idx = top_idx;
					p2.seed_val = seed_v;
					p2.norm_a8 = norm_a8[r];
					p2.w_coeff = w_coeff[r];
					p2.force_full = force_full[r];
					atomic_set(&p2.slot_seq, 0);

					w4a8_par_for(w->n / 4U, thr, w4a8_cert_p2_worker, &p2);

					uint32_t p2_slots = MIN((uint32_t)atomic_get(&p2.slot_seq),
								W4A8_MAX_WORKER_SLOTS);
					float best_v = seed_v;
					uint32_t best_i = top_idx;

					for (uint32_t s = 0U; s < p2_slots; ++s) {
						argmax_update(p2.slots[s].best_val,
							      p2.slots[s].best_idx,
							      &best_v, &best_i);
						surv += p2.slots[s].survivors;
					}
					out_tokens[m0 + r] = best_i;
					if (out_vals) {
						out_vals[m0 + r] = best_v;
					}
					g_cert_stats.corrected += (best_i != top_idx) ? 1U : 0U;
				}
			}
			g_cert_stats.calls++;
			g_cert_stats.rows_total += m_chunk;
			g_cert_stats.survivors += surv;
		}

		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CERT_REFINE, m_chunk);
		m0 += m_chunk;
	}

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

void rknpu_w4a8_cert_get_stats(struct rknpu_w4a8_cert_stats *out)
{
	if (!out) {
		return;
	}
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	*out = g_cert_stats;
	k_mutex_unlock(&w4a8_lock);
}

void rknpu_w4a8_cert_reset_stats(void)
{
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	memset(&g_cert_stats, 0, sizeof(g_cert_stats));
	k_mutex_unlock(&w4a8_lock);
}

/* ============================================================================
 * Fused Single-Token (M=1) RMSNorm + W4A8 Quantize & Pack (Zero Round-Trip)
 * ============================================================================
 */

int rknpu_w4a8_run_rmsnorm_f32(const struct rknpu_w4a8_matrix *w,
			       const float *x_raw, const float *norm_w,
			       float rms_eps, float *out, uint32_t ldo,
			       uint32_t core_mask, uint32_t submit_flags,
			       bool add_residual)
{
	if (!w || !w->weights || !w->scales || !w->corrections || !x_raw || !norm_w || !out ||
	    w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES || ldo < w->n) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}
	if (compute_max_m_chunk(w->k, w->n, w->n_waves) == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	_Alignas(64) float y_stack[W4A8_RMSNORM_STACK_MAX];
	float *y_buf = y_stack;

	if (w->k > W4A8_RMSNORM_STACK_MAX) {
		if ((size_t)w->k * sizeof(float) > g_ws.cpu_scratch_bytes) {
			err = -ENOMEM;
			goto out_unlock;
		}
		y_buf = (float *)g_ws.cpu_scratch;
	}

	err = w4a8_rmsnorm_scale_m1(x_raw, norm_w, rms_eps, w->k, y_buf,
				    &g_ws.a_scale[0], &g_ws.a_inv[0]);
	if (err != 0) {
		goto out_unlock;
	}

	size_t feat_bytes = 0U;
	uint64_t qstart = rknpu_trace_start();
	err = w4a8_pack_m1_feat_locked(w, y_buf, g_ws.a_inv[0], &feat_bytes);
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
	if (err != 0) {
		goto out_unlock;
	}

	if (rknpu_dpu_should_use_w4_linear(1U, w->n, w->n_waves) &&
	    w->dpu_coeff != NULL && g_ws.partial_bytes >= W4A8_DPU_MIN_PART_BYTES) {
		err = w4a8_dpu_submit_from_feat_locked(w, 1U, feat_bytes, g_ws.a_scale,
						       core_mask, submit_flags, false);
		if (err == 0) {
			RKNPU_TRACE_CPU(OP_DEQUANT, 1U,
					err = w4a8_dpu_deinterleave_out_locked(w, out, 1U, ldo,
									       add_residual));
		}
		goto out_unlock;
	}

	err = submit_w4a8_chunk_locked(w, 1U, feat_bytes, g_ws.partial_phys,
				       core_mask, submit_flags);
	if (err != 0) {
		goto out_unlock;
	}

	struct w4a8_recon_ctx rctx = {
		.partial_base = g_ws.partial,
		.corrections = w->corrections,
		.w_scales = w->scales,
		.a_scales = g_ws.a_scale,
		.out = out,
		.wave_stride_s16 = (size_t)2U * w->n,
		.m_chunk = 1U,
		.n = w->n,
		.ldo = ldo,
		.n_waves = w->n_waves,
		.add_residual = add_residual,
	};
	uint32_t recon_threads = (w->n >= 4096U) ? 4U : 1U;

	RKNPU_TRACE_CPU(OP_DEQUANT, 1U,
			w4a8_par_for(w->n / 16U, recon_threads, w4a8_recon_worker, &rctx));

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

int rknpu_w4a8_run_rmsnorm_ffn_f32(const struct rknpu_w4a8_matrix *gate_up,
				   const struct rknpu_w4a8_matrix *down,
				   const float *x_raw, const float *norm_w,
				   float rms_eps, float *out, uint32_t ldo,
				   uint32_t core_mask, uint32_t submit_flags,
				   bool add_residual)
{
	if (!gate_up || !down || !gate_up->weights || !down->weights ||
	    !gate_up->scales || !gate_up->corrections || !down->scales || !down->corrections ||
	    !x_raw || !norm_w || !out || ldo < down->n ||
	    (gate_up->n % W4A8_N_BLOCK) != 0U || (gate_up->n / 2U) != down->k ||
	    (down->k % W4A8_K_BLOCK) != 0U || (gate_up->k % W4A8_K_BLOCK) != 0U ||
	    (down->n % W4A8_N_BLOCK) != 0U ||
	    gate_up->n_waves == 0U || gate_up->n_waves > W4A8_MAX_WAVES ||
	    down->n_waves == 0U || down->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t f_dim = down->k;
	size_t max_part_per_row = MAX((size_t)gate_up->n_waves * 2U * gate_up->n * sizeof(int16_t),
				      (size_t)down->n_waves * 2U * down->n * sizeof(int16_t));
	size_t feat_per_row = MAX((size_t)gate_up->k + (size_t)gate_up->n_waves * W4A8_CACHE_LINE,
				  (size_t)down->k + (size_t)down->n_waves * W4A8_CACHE_LINE);

	if (feat_per_row > g_ws.feat_bytes || max_part_per_row > g_ws.partial_bytes ||
	    (size_t)f_dim * sizeof(float) > g_ws.cpu_scratch_bytes) {
		err = -ENOMEM;
		goto out_unlock;
	}

	_Alignas(64) float y_stack[W4A8_RMSNORM_STACK_MAX];
	float *y_buf = y_stack;

	if (gate_up->k > W4A8_RMSNORM_STACK_MAX) {
		if ((size_t)gate_up->k * sizeof(float) > g_ws.cpu_scratch_bytes) {
			err = -ENOMEM;
			goto out_unlock;
		}
		y_buf = (float *)g_ws.cpu_scratch;
	}

	/* Step 1: Fused RMSNorm + pack -> Gate+Up W4A8 on NPU. */
	rknpu_trace_npu(OP_NPU_GATE_UP);
	err = w4a8_rmsnorm_scale_m1(x_raw, norm_w, rms_eps, gate_up->k, y_buf,
				    &g_ws.a_scale[0], &g_ws.a_inv[0]);
	if (err != 0) {
		goto out_unlock;
	}
	size_t feat_bytes = 0U;
	uint64_t qstart = rknpu_trace_start();
	err = w4a8_pack_m1_feat_locked(gate_up, y_buf, g_ws.a_inv[0], &feat_bytes);
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
	if (err != 0) {
		goto out_unlock;
	}
	float *middle = (float *)g_ws.cpu_scratch;
	bool use_dpu_silu = rknpu_dpu_should_use_w4_silu(1U) &&
			    gate_up->dpu_silu_nrdma != NULL &&
			    g_ws.partial_bytes >= W4A8_DPU_MIN_PART_BYTES &&
			    g_ws.a_scale[0] >= 1e-4f && g_ws.a_scale[0] <= 100.0f;

	if (use_dpu_silu) {
		err = rknpu_dpu_ensure_silu_lut(core_mask, submit_flags);
		if (err == 0) {
			err = w4a8_dpu_submit_from_feat_locked(gate_up, 1U, feat_bytes,
							       g_ws.a_scale, core_mask,
							       submit_flags, true);
		}
		if (err != 0) {
			goto out_unlock;
		}
		RKNPU_TRACE_CPU(OP_SWIGLU, 1U,
				err = w4a8_dpu_silu_mul_deinterleave_locked(gate_up, middle,
									    1U, f_dim));
		if (err != 0) {
			goto out_unlock;
		}
	} else {
		err = submit_w4a8_chunk_locked(gate_up, 1U, feat_bytes, g_ws.partial_phys,
					       core_mask, submit_flags);
		if (err != 0) {
			goto out_unlock;
		}

		/* Step 2: 4T chunked invd + SwiGLU + maxabs into disjoint cpu_scratch. */
		struct w4a8_swiglu_ctx sctx = {
			.partial_base = g_ws.partial,
			.corrections = gate_up->corrections,
			.w_scales = gate_up->scales,
			.a_scales = g_ws.a_scale,
			.middle = middle,
			.wave_stride_s16 = (size_t)2U * gate_up->n,
			.m_chunk = 1U,
			.f_dim = f_dim,
			.n_waves = gate_up->n_waves,
		};

		atomic_set(&sctx.row_max_bits[0], 0);
		uint32_t swiglu_thr = (f_dim >= 2048U) ? 4U : 1U;
		RKNPU_TRACE_CPU(OP_SWIGLU, 1U,
				w4a8_par_for(f_dim / 16U, swiglu_thr,
					     w4a8_ffn_swiglu_worker, &sctx));

		uint32_t bits = (uint32_t)atomic_get(&sctx.row_max_bits[0]);
		if (bits >= 0x7f800000U) {
			err = -EINVAL;
			goto out_unlock;
		}
		float maxabs;
		memcpy(&maxabs, &bits, sizeof(maxabs));
		float s = (maxabs == 0.0f) ? 1.0f : MAX(maxabs / 127.0f, FLT_MIN);
		g_ws.ffn_scale[0] = s;
		g_ws.ffn_inv[0] = (maxabs == 0.0f) ? 0.0f : (1.0f / s);
	}

	/* Step 3: Down W4A8 reusing collected ffn_scale/ffn_inv + fused residual add. */
	rknpu_trace_npu(OP_NPU_DOWN);
	err = run_w4a8_prescaled_locked(down, middle, g_ws.ffn_scale, g_ws.ffn_inv,
					out, 1U, ldo, core_mask, submit_flags, add_residual);

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

int rknpu_w4a8_run_rmsnorm_argmax(const struct rknpu_w4a8_matrix *w,
				  const float *x_raw, const float *norm_w,
				  float rms_eps, uint32_t core_mask,
				  uint32_t submit_flags, uint32_t *out_token,
				  float *out_val)
{
	if (!w || !w->weights || !w->scales || !w->corrections || !x_raw || !norm_w ||
	    !out_token || w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}
	if (compute_max_m_chunk(w->k, w->n, w->n_waves) == 0U) {
		err = -ENOMEM;
		goto out_unlock;
	}

	_Alignas(64) float y_stack[W4A8_RMSNORM_STACK_MAX];
	float *y_buf = y_stack;

	if (w->k > W4A8_RMSNORM_STACK_MAX) {
		if ((size_t)w->k * sizeof(float) > g_ws.cpu_scratch_bytes) {
			err = -ENOMEM;
			goto out_unlock;
		}
		y_buf = (float *)g_ws.cpu_scratch;
	}

	err = w4a8_rmsnorm_scale_m1(x_raw, norm_w, rms_eps, w->k, y_buf,
				    &g_ws.a_scale[0], &g_ws.a_inv[0]);
	if (err != 0) {
		goto out_unlock;
	}

	size_t feat_bytes = 0U;
	uint64_t qstart = rknpu_trace_start();
	err = w4a8_pack_m1_feat_locked(w, y_buf, g_ws.a_inv[0], &feat_bytes);
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
	if (err != 0) {
		goto out_unlock;
	}

	err = w4a8_argmax_m1_from_feat_locked(w, feat_bytes, core_mask, submit_flags,
					      out_token, out_val);

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

int rknpu_w4a8_run_rmsnorm_certified_argmax(const struct rknpu_w4a8_matrix *w,
					    const uint8_t *q8_emb_base,
					    const float *x_raw, const float *norm_w,
					    float rms_eps, uint32_t draft_seed,
					    uint32_t core_mask, uint32_t submit_flags,
					    uint32_t *out_token, float *out_val)
{
	if (!w || !w->weights || !w->scales || !w->corrections ||
	    !w->cert_err_f16 || !w->cert_wnorm_f16 || !q8_emb_base ||
	    !x_raw || !norm_w || !out_token ||
	    w->k < W4A8_K_BLOCK || (w->k % W4A8_K_BLOCK) != 0U ||
	    w->n < W4A8_N_BLOCK || (w->n % W4A8_N_BLOCK) != 0U ||
	    w->n_waves == 0U || w->n_waves > W4A8_MAX_WAVES) {
		return -EINVAL;
	}

	int err = rknpu_device_init();
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	if (!g_ws.base) {
		err = -ENODEV;
		goto out_unlock;
	}

	uint32_t nb_k = w->k / 32U;
	size_t q8_per_row = ROUND_UP((size_t)w->k + (size_t)nb_k * sizeof(float), 16U);

	if (compute_max_m_chunk(w->k, w->n, w->n_waves) == 0U ||
	    g_ws.q8_act_bytes < q8_per_row ||
	    g_ws.cpu_scratch_bytes < (size_t)w->n * sizeof(uint16_t)) {
		err = -ENOMEM;
		goto out_unlock;
	}

	_Alignas(64) float y_stack[W4A8_RMSNORM_STACK_MAX];
	float *y_buf = y_stack;

	if (w->k > W4A8_RMSNORM_STACK_MAX) {
		if ((size_t)w->k * sizeof(float) > g_ws.cpu_scratch_bytes) {
			err = -ENOMEM;
			goto out_unlock;
		}
		y_buf = (float *)g_ws.cpu_scratch;
	}

	err = w4a8_rmsnorm_scale_m1(x_raw, norm_w, rms_eps, w->k, y_buf,
				    &g_ws.a_scale[0], &g_ws.a_inv[0]);
	if (err != 0) {
		goto out_unlock;
	}

	size_t feat_bytes = 0U;
	uint64_t qstart = rknpu_trace_start();
	err = w4a8_pack_m1_feat_locked(w, y_buf, g_ws.a_inv[0], &feat_bytes);
	rknpu_trace_end(qstart, RKNPU_TRK_CPU, OP_QUANT, 1U);
	if (err != 0) {
		goto out_unlock;
	}

	err = w4a8_cert_argmax_m1_from_feat_locked(w, q8_emb_base, y_buf, draft_seed,
						   feat_bytes, core_mask, submit_flags,
						   out_token, out_val);

out_unlock:
	k_mutex_unlock(&w4a8_lock);
	return err;
}

/* ============================================================================
 * Hardware Self-Tests: Exact Integer Identity, 1-Core vs 3-Core Bit-Identical
 * Parity on Qwen3-0.6B Shapes, Pre-Baked Chains, Fused Argmax & Certified Head
 * ============================================================================
 */

static inline int8_t st_i4_weight(uint32_t seed, uint32_t n, uint32_t k)
{
	uint32_t h = seed ^ (n * 0x9e3779b1U) ^ (k * 0x85ebca77U);

	h ^= h >> 15;
	h *= 0x2c1b3c6dU;
	h ^= h >> 12;
	return (int8_t)((int)(h & 0x0fU) - 8);
}

static inline int8_t st_i8_act(uint32_t seed, uint32_t m, uint32_t k)
{
	uint32_t h = seed ^ (m * 0xc2b2ae3dU) ^ (k * 0x27d4eb2fU);

	h ^= h >> 16;
	h *= 0x165667b1U;
	h ^= h >> 13;
	return (int8_t)((int)(h % 255U) - 127);
}

static int st_pack_deterministic_i4(uint32_t seed, uint32_t k, uint32_t n,
				    float w_scale_val, void *dst, size_t dst_cap,
				    struct rknpu_w4a8_matrix *out)
{
	size_t needed = rknpu_w4a8_packed_bytes(k, n);

	if (needed == 0U || dst_cap < needed || !IS_ALIGNED((uintptr_t)dst, W4A8_CACHE_LINE)) {
		return -EINVAL;
	}

	uint32_t dst_phys;
	if (!range_to_phys32(dst, needed, &dst_phys)) {
		return -EFAULT;
	}

	size_t w_bytes = ROUND_UP(((size_t)k * (size_t)n) / 2U, W4A8_CACHE_LINE);
	size_t s_bytes = ROUND_UP((size_t)n * sizeof(float), W4A8_CACHE_LINE);
	uint8_t *weights = (uint8_t *)dst;
	float *scales = (float *)(weights + w_bytes);
	int32_t *corrections = (int32_t *)((uint8_t *)scales + s_bytes);

	uint32_t cands[W4A8_MAX_K_CANDIDATES];
	uint32_t n_cands = build_k_candidates(k, cands);
	uint32_t unsafe = 0U;

	for (uint32_t row = 0U; row < n; ++row) {
		int32_t wpos[W4A8_MAX_K_CANDIDATES] = { 0 };
		int32_t wneg[W4A8_MAX_K_CANDIDATES] = { 0 };
		int32_t total = 0;

		for (uint32_t col = 0U; col < k; ++col) {
			int32_t v = st_i4_weight(seed, row, col);

			total += v;
			int32_t p = (v >= 0) ? (7 * v) : (-8 * v);
			int32_t ng = (v >= 0) ? (8 * v) : (-7 * v);

			for (uint32_t ci = 0U; ci < n_cands; ++ci) {
				if (unsafe & BIT(ci)) {
					continue;
				}
				wpos[ci] += p;
				wneg[ci] += ng;
				if (wpos[ci] > 32767 || wneg[ci] > 32768) {
					unsafe |= BIT(ci);
				}
				if (((col + 1U) % cands[ci]) == 0U || (col + 1U) == k) {
					wpos[ci] = 0;
					wneg[ci] = 0;
				}
			}
		}
		scales[row] = w_scale_val;
		corrections[row] = 8 * total;
	}

	uint32_t k_tile = MIN(k, RKNPU_W4A8_K_TILE_UNIVERSAL);
	for (uint32_t ci = 0U; ci < n_cands; ++ci) {
		if (!(unsafe & BIT(ci))) {
			k_tile = cands[ci];
			break;
		}
	}

	uint32_t n_waves = DIV_ROUND_UP(k, k_tile);
	size_t wave_off = 0U;

	for (uint32_t wave = 0U; wave < n_waves; ++wave) {
		uint32_t k0 = wave * k_tile;
		uint32_t pk = MIN(k_tile, k - k0);
		uint32_t pk_blocks = pk / W4A8_K_BLOCK;
		uint8_t *wdst = weights + wave_off;

		for (uint32_t nb = 0U; nb < n / W4A8_N_BLOCK; ++nb) {
			for (uint32_t kb = 0U; kb < pk_blocks; ++kb) {
				for (uint32_t nl = 0U; nl < W4A8_N_BLOCK; ++nl) {
					uint32_t row = nb * W4A8_N_BLOCK + nl;
					uint8_t *p16 = wdst +
						(((size_t)nb * pk_blocks + kb) * W4A8_N_BLOCK + nl) *
							16U;

					for (uint32_t j = 0U; j < 32U; ++j) {
						uint8_t nib = (uint8_t)st_i4_weight(
							seed, row, k0 + kb * 32U + j) & 0x0fU;
						if (j & 1U) {
							p16[j >> 1] |= nib;
						} else {
							p16[j >> 1] = (uint8_t)(nib << 4);
						}
					}
				}
			}
		}
		wave_off += ((size_t)pk * (size_t)n) / 2U;
	}

	int err = rknpu_cache_clean(dst_phys, w_bytes);
	if (err != 0) {
		return err;
	}

	memset(out, 0, sizeof(*out));
	out->weights = weights;
	out->scales = scales;
	out->corrections = corrections;
	out->k = k;
	out->n = n;
	out->k_tile = k_tile;
	out->n_waves = n_waves;
	out->total_bytes = needed;
	return 0;
}

static int run_exact_w4a8_case(const char *name, uint32_t m, uint32_t k, uint32_t n,
			       uint32_t core_mask, uint32_t submit_flags,
			       uint32_t seed_a, uint32_t seed_b)
{
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t w_bytes = rknpu_w4a8_packed_bytes(k, n);
	size_t a_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)m * n * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + w_bytes + a_bytes + c_bytes > sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	float *a_buf = (float *)p;
	p += a_bytes;
	float *c_buf = (float *)p;

	struct rknpu_w4a8_matrix mat;
	int err = st_pack_deterministic_i4(seed_b, k, n, 1.0f, w_ptr, w_bytes, &mat);
	if (err != 0) {
		return err;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		a_buf[(size_t)r * k] = 127.0f;
		for (uint32_t col = 1U; col < k; ++col) {
			a_buf[(size_t)r * k + col] = (float)st_i8_act(seed_a, r, col);
		}
	}
	for (size_t i = 0U; i < (size_t)m * n; ++i) {
		c_buf[i] = -999999.0f;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w4a8_run_f32(&mat, a_buf, c_buf, m, n, core_mask, submit_flags, false);

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);

	if (err != 0) {
		printk("[rknpu_w4a8] selftest %s mask=0x%x m=%u k=%u n=%u run failed (%d)\n",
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
				       (int64_t)st_i4_weight(seed_b, col, kk);
			}
			int32_t got = (int32_t)crow[col];
			if ((int64_t)got != ref) {
				printk("[rknpu_w4a8] selftest %s mask=0x%x m=%u k=%u n=%u "
				       "mismatch at (%u,%u): got=%d ref=%lld (k_tile=%u waves=%u)\n",
				       name, core_mask, m, k, n, r, col, (int)got,
				       (long long)ref, mat.k_tile, mat.n_waves);
				return -EIO;
			}
		}
	}

	printk("[rknpu_w4a8] selftest %s mask=0x%x m=%u k=%u n=%u k_tile=%u waves=%u ok (exact)\n",
	       name, core_mask, m, k, n, mat.k_tile, mat.n_waves);
	return 0;

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

static int run_ffn_w4a8_case(uint32_t m, uint32_t k, uint32_t f_dim,
			     uint32_t core_mask, uint32_t submit_flags)
{
	uint32_t n_gu = 2U * f_dim;
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t gu_bytes = rknpu_w4a8_packed_bytes(k, n_gu);
	size_t dn_bytes = rknpu_w4a8_packed_bytes(f_dim, k);
	size_t x_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t res_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t mid_bytes = ROUND_UP((size_t)m * f_dim * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + gu_bytes + dn_bytes + x_bytes + res_bytes + mid_bytes >
	    sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *gu_ptr = p;
	p += gu_bytes;
	uint8_t *dn_ptr = p;
	p += dn_bytes;
	float *x_buf = (float *)p;
	p += x_bytes;
	float *out_buf = (float *)p;
	p += res_bytes;
	float *ref_mid = (float *)p;

	const uint32_t seed_x = 0x41c64e6dU;
	const uint32_t seed_gu = 0x12345678U;
	const uint32_t seed_dn = 0x87654321U;
	const float w_scale = 0.004f;

	static struct rknpu_w4a8_matrix gu_mat, dn_mat;
	int err = st_pack_deterministic_i4(seed_gu, k, n_gu, w_scale, gu_ptr, gu_bytes, &gu_mat);
	if (err != 0) {
		return err;
	}
	err = st_pack_deterministic_i4(seed_dn, f_dim, k, w_scale, dn_ptr, dn_bytes, &dn_mat);
	if (err != 0) {
		return err;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t col = 0U; col < k; ++col) {
			x_buf[(size_t)r * k + col] = (float)st_i8_act(seed_x, r, col) * 0.01f;
			out_buf[(size_t)r * k + col] =
				(float)st_i8_act(seed_x ^ 0x55U, r, col) * 0.005f;
		}
	}

	float a_s[16], a_inv[16];
	err = compute_activation_scales(x_buf, m, k, a_s, a_inv);
	if (err != 0) {
		return err;
	}
	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t f = 0U; f < f_dim; ++f) {
			int64_t gacc = 0, uacc = 0;

			for (uint32_t kk = 0U; kk < k; ++kk) {
				float qf = roundf(x_buf[(size_t)r * k + kk] * a_inv[r]);
				int32_t q = (qf < -127.0f) ? -127
							   : ((qf > 127.0f) ? 127 : (int32_t)qf);
				gacc += (int64_t)q * st_i4_weight(seed_gu, f, kk);
				uacc += (int64_t)q * st_i4_weight(seed_gu, f_dim + f, kk);
			}
			float gf = ((float)gacc * a_s[r]) * w_scale;
			float uf = ((float)uacc * a_s[r]) * w_scale;
			ref_mid[(size_t)r * f_dim + f] = (gf / (1.0f + expf(-gf))) * uf;
		}
	}

	float m_s[16], m_inv[16];
	err = compute_activation_scales(ref_mid, m, f_dim, m_s, m_inv);
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_buf, m, k,
				     core_mask, submit_flags, true);

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);

	if (err != 0) {
		printk("[rknpu_w4a8] selftest ffn mask=0x%x m=%u k=%u f=%u failed (%d)\n",
		       core_mask, m, k, f_dim, err);
		return err;
	}

	double max_err = 0.0;
	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t col = 0U; col < k; ++col) {
			int64_t dacc = 0;

			for (uint32_t f = 0U; f < f_dim; ++f) {
				float qf = roundf(ref_mid[(size_t)r * f_dim + f] * m_inv[r]);
				int32_t q = (qf < -127.0f) ? -127
							   : ((qf > 127.0f) ? 127 : (int32_t)qf);
				dacc += (int64_t)q * st_i4_weight(seed_dn, col, f);
			}
			float res = (float)st_i8_act(seed_x ^ 0x55U, r, col) * 0.005f;
			float ref = res + ((float)dacc * m_s[r]) * w_scale;
			double diff = fabs((double)out_buf[(size_t)r * k + col] - (double)ref);
			if (diff > max_err) {
				max_err = diff;
			}
		}
	}

	if (max_err > 1e-3) {
		printk("[rknpu_w4a8] selftest ffn mask=0x%x m=%u k=%u f=%u max_err_ug=%llu FAIL\n",
		       core_mask, m, k, f_dim, (unsigned long long)(max_err * 1000000.0));
		return -EIO;
	}

	printk("[rknpu_w4a8] selftest ffn mask=0x%x m=%u k=%u f=%u ok: max_err_ug=%llu\n",
	       core_mask, m, k, f_dim, (unsigned long long)(max_err * 1000000.0));
	return 0;

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

/* Assert bit-identical output between core_mask=0x1, multi_mask (0x7), and baked chains. */
static int run_parity_w4a8_case(const char *name, uint32_t m, uint32_t k, uint32_t n,
				uint32_t multi_mask, uint32_t submit_flags)
{
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t w_bytes = rknpu_w4a8_packed_bytes(k, n);
	size_t bake_cap = 64U * 1024U;
	size_t a_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)m * n * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + w_bytes + bake_cap + a_bytes + 2U * c_bytes > sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	uint8_t *bake_ptr = p;
	p += bake_cap;
	float *a_buf = (float *)p;
	p += a_bytes;
	float *c_1c = (float *)p;
	p += c_bytes;
	float *c_mc = (float *)p;

	struct rknpu_w4a8_matrix mat;
	int err = st_pack_deterministic_i4(0x6b2f13c5U ^ n ^ (k << 16), k, n, 0.003f,
					   w_ptr, w_bytes, &mat);
	if (err != 0) {
		return err;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t col = 0U; col < k; ++col) {
			a_buf[(size_t)r * k + col] =
				(float)st_i8_act(0x27d4eb2fU ^ m, r, col) * 0.01f;
		}
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	/* 1. Run 1-core dynamic. */
	err = rknpu_w4a8_run_f32(&mat, a_buf, c_1c, m, n, RKNPU_CORE_MASK_0, submit_flags, false);
	if (err != 0) {
		goto restore_ws;
	}

	/* 2. Run 3-core dynamic and assert bit-identical to 1-core. */
	err = rknpu_w4a8_run_f32(&mat, a_buf, c_mc, m, n, multi_mask, submit_flags, false);
	if (err != 0) {
		goto restore_ws;
	}
	if (memcmp(c_1c, c_mc, (size_t)m * n * sizeof(float)) != 0) {
		printk("[rknpu_w4a8] PARITY FAIL %s m=%u k=%u n=%u (0x1 vs 0x%x dynamic)\n",
		       name, m, k, n, multi_mask);
		err = -EIO;
		goto restore_ws;
	}

	/* 3. Bake static chains for multi_mask and assert bit-identical when M is power-of-2. */
	size_t need_bake = rknpu_w4a8_bake_bytes(&mat, multi_mask, RKNPU_W4A8_BAKED_MASK_ALL);
	if (need_bake > 0U && need_bake <= bake_cap) {
		size_t used = 0U;
		err = rknpu_w4a8_bake_chains(&mat, multi_mask, RKNPU_W4A8_BAKED_MASK_ALL,
					     bake_ptr, bake_cap, &used);
		if (err != 0) {
			goto restore_ws;
		}
		memset(c_mc, 0, (size_t)m * n * sizeof(float));
		err = rknpu_w4a8_run_f32(&mat, a_buf, c_mc, m, n, multi_mask, submit_flags, false);
		if (err != 0) {
			goto restore_ws;
		}
		if (memcmp(c_1c, c_mc, (size_t)m * n * sizeof(float)) != 0) {
			printk("[rknpu_w4a8] BAKED PARITY FAIL %s m=%u k=%u n=%u (0x1 vs 0x%x baked)\n",
			       name, m, k, n, multi_mask);
			err = -EIO;
			goto restore_ws;
		}
	}

	printk("[rknpu_w4a8] selftest parity %s m=%u k=%u n=%u k_tile=%u waves=%u 0x1==0x%x ok (bit-exact)\n",
	       name, m, k, n, mat.k_tile, mat.n_waves, multi_mask);

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

static int run_ffn_parity_w4a8_case(uint32_t m, uint32_t k, uint32_t f_dim,
				    uint32_t multi_mask, uint32_t submit_flags)
{
	uint32_t n_gu = 2U * f_dim;
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t gu_bytes = rknpu_w4a8_packed_bytes(k, n_gu);
	size_t dn_bytes = rknpu_w4a8_packed_bytes(f_dim, k);
	size_t x_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t out_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + gu_bytes + dn_bytes + x_bytes + 2U * out_bytes > sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *gu_ptr = p;
	p += gu_bytes;
	uint8_t *dn_ptr = p;
	p += dn_bytes;
	float *x_buf = (float *)p;
	p += x_bytes;
	float *out_1c = (float *)p;
	p += out_bytes;
	float *out_mc = (float *)p;

	static struct rknpu_w4a8_matrix gu_mat, dn_mat;
	int err = st_pack_deterministic_i4(0x13572468U, k, n_gu, 0.004f, gu_ptr, gu_bytes, &gu_mat);
	if (err != 0) {
		return err;
	}
	err = st_pack_deterministic_i4(0x86427531U, f_dim, k, 0.004f, dn_ptr, dn_bytes, &dn_mat);
	if (err != 0) {
		return err;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t col = 0U; col < k; ++col) {
			float res = (float)st_i8_act(0x55aa33ccU, r, col) * 0.005f;
			x_buf[(size_t)r * k + col] = (float)st_i8_act(0x11223344U, r, col) * 0.01f;
			out_1c[(size_t)r * k + col] = res;
			out_mc[(size_t)r * k + col] = res;
		}
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_1c, m, k,
				     RKNPU_CORE_MASK_0, submit_flags, true);
	if (err != 0) {
		goto restore_ws;
	}

	err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_mc, m, k,
				     multi_mask, submit_flags, true);
	if (err != 0) {
		goto restore_ws;
	}

	if (memcmp(out_1c, out_mc, (size_t)m * k * sizeof(float)) != 0) {
		printk("[rknpu_w4a8] FFN PARITY FAIL m=%u k=%u f=%u (0x1 vs 0x%x)\n",
		       m, k, f_dim, multi_mask);
		err = -EIO;
		goto restore_ws;
	}

	printk("[rknpu_w4a8] selftest parity ffn m=%u k=%u f=%u 0x1==0x%x ok (bit-exact)\n",
	       m, k, f_dim, multi_mask);

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

static int run_argmax_and_cert_case(uint32_t core_mask, uint32_t submit_flags)
{
	const uint32_t k = 1024U;
	const uint32_t n = 1024U;
	const uint32_t m = 4U;
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t q8_bytes = ROUND_UP((size_t)n * (k + k / 16U), W4A8_CACHE_LINE);
	size_t w_bytes = rknpu_w4a8_cert_packed_bytes(k, n);
	size_t bake_cap = 64U * 1024U;
	size_t a_bytes = ROUND_UP((size_t)m * k * sizeof(float), W4A8_CACHE_LINE);
	size_t c_bytes = ROUND_UP((size_t)m * n * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + q8_bytes + w_bytes + bake_cap + a_bytes + c_bytes > sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *q8_ptr = p;
	p += q8_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	uint8_t *bake_ptr = p;
	p += bake_cap;
	float *a_buf = (float *)p;
	p += a_bytes;
	float *c_buf = (float *)p;

	__fp16 scale_h = (__fp16)0.01f;
	uint16_t scale_bits;
	memcpy(&scale_bits, &scale_h, sizeof(scale_bits));
	size_t rstride = k + k / 16U;

	for (uint32_t r = 0U; r < n; ++r) {
		uint8_t *row = q8_ptr + (size_t)r * rstride;
		for (uint32_t kk = 0U; kk < k; ++kk) {
			row[kk] = (uint8_t)st_i8_act(0x55aa1234U, r, kk);
		}
		for (uint32_t b = 0U; b < k / 32U; ++b) {
			memcpy(row + k + b * 2U, &scale_bits, sizeof(scale_bits));
		}
	}

	/* Craft near-tie rows 77 and 78 to force W4A8 shortlist refinement in Pass 2. */
	memcpy(q8_ptr + (size_t)78U * rstride, q8_ptr + (size_t)77U * rstride, rstride);
	((int8_t *)(q8_ptr + (size_t)78U * rstride))[0] = 127;
	((int8_t *)(q8_ptr + (size_t)77U * rstride))[0] = 125;

	for (uint32_t r = 0U; r < m; ++r) {
		for (uint32_t kk = 0U; kk < k; ++kk) {
			/* Align row 0 strongly with rows 77/78 to produce a sharp near-tie peak. */
			if (r == 0U) {
				a_buf[kk] = (float)((int8_t *)q8_ptr)[(size_t)77U * rstride + kk] *
					    0.01f;
			} else {
				a_buf[(size_t)r * k + kk] =
					(float)st_i8_act(0x11223344U, r, kk) * 0.01f;
			}
		}
	}

	static struct rknpu_w4a8_matrix cmat;
	int err = rknpu_w4a8_pack_cert_head(q8_ptr, k, n, w_ptr, w_bytes, &cmat);
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	size_t used = 0U;
	err = rknpu_w4a8_bake_chains(&cmat, core_mask, 0x07U, bake_ptr, bake_cap, &used);
	if (err != 0) {
		goto restore_ws;
	}

	/* 1. Verify fused direct W4A8 argmax matches full rknpu_w4a8_run_f32() argmax. */
	err = rknpu_w4a8_run_f32(&cmat, a_buf, c_buf, m, n, core_mask, submit_flags, false);
	if (err != 0) {
		goto restore_ws;
	}

	uint32_t dir_tok_m1 = 0U;
	float dir_val_m1 = 0.0f;
	err = rknpu_w4a8_run_argmax(&cmat, a_buf, 1U, core_mask, submit_flags,
				    &dir_tok_m1, &dir_val_m1);
	if (err != 0) {
		goto restore_ws;
	}

	uint32_t dir_toks[4] = { 0 };
	float dir_vals[4] = { 0 };
	err = rknpu_w4a8_run_argmax(&cmat, a_buf, m, core_mask, submit_flags, dir_toks, dir_vals);
	if (err != 0) {
		goto restore_ws;
	}

	for (uint32_t r = 0U; r < m; ++r) {
		float ref_v = -INFINITY;
		uint32_t ref_i = 0U;

		for (uint32_t col = 0U; col < n; ++col) {
			argmax_update(c_buf[(size_t)r * n + col], col, &ref_v, &ref_i);
		}
		if (dir_toks[r] != ref_i || (r == 0U && dir_tok_m1 != ref_i)) {
			printk("[rknpu_w4a8] selftest argmax mismatch row %u: got=%u m1=%u ref=%u\n",
			       r, dir_toks[r], dir_tok_m1, ref_i);
			err = -EIO;
			goto restore_ws;
		}
	}

	/* 2. Verify certified two-stage argmax matches brute-force exact Q8_0 (M=1, M=4, seeded). */
	uint32_t ref_q8_toks[4];
	float ref_q8_vals[4];
	static int8_t xq_tmp[1024];
	static float xs_tmp[32];

	for (uint32_t r = 0U; r < m; ++r) {
		quantize_x_q8_0_row(a_buf + (size_t)r * k, xq_tmp, xs_tmp, k);
		float bv = -INFINITY;
		uint32_t bi = 0U;

		for (uint32_t col = 0U; col < n; ++col) {
			float ev = eval_q8_0_row(q8_ptr, xq_tmp, xs_tmp, k, col);
			argmax_update(ev, col, &bv, &bi);
		}
		ref_q8_toks[r] = bi;
		ref_q8_vals[r] = bv;
	}

	uint32_t cert_m1_tok = 0U;
	float cert_m1_val = 0.0f;
	err = rknpu_w4a8_run_certified_argmax(&cmat, q8_ptr, a_buf, 1U, NULL,
					      core_mask, submit_flags, &cert_m1_tok, &cert_m1_val);
	if (err != 0) {
		goto restore_ws;
	}

	uint32_t cert_toks[4] = { 0 };
	float cert_vals[4] = { 0 };
	err = rknpu_w4a8_run_certified_argmax(&cmat, q8_ptr, a_buf, m, NULL,
					      core_mask, submit_flags, cert_toks, cert_vals);
	if (err != 0) {
		goto restore_ws;
	}

	uint32_t seeds[4] = { 77U, ref_q8_toks[1], 0U, UINT32_MAX };
	uint32_t seeded_toks[4] = { 0 };
	float seeded_vals[4] = { 0 };
	err = rknpu_w4a8_run_certified_argmax(&cmat, q8_ptr, a_buf, m, seeds,
					      core_mask, submit_flags, seeded_toks, seeded_vals);
	if (err != 0) {
		goto restore_ws;
	}

	if (cert_m1_tok != ref_q8_toks[0] || cert_m1_val != ref_q8_vals[0]) {
		printk("[rknpu_w4a8] selftest cert_argmax M=1 mismatch: got=%u ref=%u\n",
		       cert_m1_tok, ref_q8_toks[0]);
		err = -EIO;
		goto restore_ws;
	}
	for (uint32_t r = 0U; r < m; ++r) {
		if (cert_toks[r] != ref_q8_toks[r] || cert_vals[r] != ref_q8_vals[r] ||
		    seeded_toks[r] != ref_q8_toks[r] || seeded_vals[r] != ref_q8_vals[r]) {
			printk("[rknpu_w4a8] selftest cert_argmax M=4 row %u mismatch: "
			       "unseeded=%u seeded=%u ref=%u\n",
			       r, cert_toks[r], seeded_toks[r], ref_q8_toks[r]);
			err = -EIO;
			goto restore_ws;
		}
	}

	printk("[rknpu_w4a8] selftest argmax+cert_head mask=0x%x k=%u n=%u ok (exact Q8_0 match)\n",
	       core_mask, k, n);

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

static int run_split_half_and_rmsnorm_case(uint32_t core_mask, uint32_t submit_flags)
{
	const uint32_t k = 32U;
	const uint32_t n = W4A8_SPLIT_HALF_MIN_N;
	size_t ws_bytes = 2U * 1024U * 1024U;
	size_t rstride = (size_t)k + (size_t)(k / 16U);
	size_t q8_bytes = ROUND_UP((size_t)n * rstride, W4A8_CACHE_LINE);
	size_t w_bytes = rknpu_w4a8_cert_packed_bytes(k, n);
	size_t bake_cap = 128U * 1024U;
	size_t c_bytes = ROUND_UP((size_t)n * sizeof(float), W4A8_CACHE_LINE);

	if (ws_bytes + q8_bytes + w_bytes + bake_cap + c_bytes > sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;
	p += ws_bytes;
	uint8_t *q8_ptr = p;
	p += q8_bytes;
	uint8_t *w_ptr = p;
	p += w_bytes;
	uint8_t *bake_ptr = p;
	p += bake_cap;
	float *c_buf = (float *)p;

	__fp16 scale_h = (__fp16)0.01f;
	uint16_t scale_bits;
	memcpy(&scale_bits, &scale_h, sizeof(scale_bits));

	for (uint32_t r = 0U; r < n; ++r) {
		uint8_t *row = q8_ptr + (size_t)r * rstride;
		for (uint32_t kk = 0U; kk < k; ++kk) {
			row[kk] = (uint8_t)st_i8_act(0x2468ace1U, r, kk);
		}
		memcpy(row + k, &scale_bits, sizeof(scale_bits));
	}

	/* Place exact tie across Half 0 (col 31) and Half 1 (col 40000), plus Half 1 peak. */
	float x_raw[32], norm_w[32], y_ref[32];
	float sum_sq = 0.0f;

	for (uint32_t kk = 0U; kk < k; ++kk) {
		x_raw[kk] = (float)st_i8_act(0x13579bdfU, 0U, kk) * 0.02f;
		norm_w[kk] = 0.75f + 0.01f * (float)kk;
		sum_sq = fmaf(x_raw[kk], x_raw[kk], sum_sq);
	}
	float inv_rms = 1.0f / sqrtf(sum_sq / (float)k + 1e-6f);
	for (uint32_t kk = 0U; kk < k; ++kk) {
		y_ref[kk] = (x_raw[kk] * inv_rms) * norm_w[kk];
	}

	uint8_t *r0 = q8_ptr + (size_t)31U * rstride;
	uint8_t *r1 = q8_ptr + (size_t)40000U * rstride;
	for (uint32_t kk = 0U; kk < k; ++kk) {
		((int8_t *)r0)[kk] = (y_ref[kk] >= 0.0f) ? 120 : -120;
	}
	memcpy(r1, r0, rstride);
	/* Make Half 1 col 50001 slightly higher to test Half 1 winner too. */
	uint8_t *r2 = q8_ptr + (size_t)50001U * rstride;
	memcpy(r2, r0, rstride);
	((int8_t *)r2)[0] = (y_ref[0] >= 0.0f) ? 127 : -127;

	static struct rknpu_w4a8_matrix smat;
	int err = rknpu_w4a8_pack_cert_head(q8_ptr, k, n, w_ptr, w_bytes, &smat);
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;
	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	/* 1. Verify fused RMSNorm matmul matches standalone RMSNorm + run_f32 bit-for-bit. */
	err = rknpu_w4a8_run_f32(&smat, y_ref, c_buf, 1U, n, core_mask, submit_flags, false);
	if (err != 0) {
		goto restore_ws;
	}
	float ref_w4_val = -INFINITY;
	uint32_t ref_w4_idx = 0U;
	for (uint32_t col = 0U; col < n; ++col) {
		argmax_update(c_buf[col], col, &ref_w4_val, &ref_w4_idx);
	}

	/* Brute-force exact Q8_0 reference. */
	int8_t xq_ref[32];
	float xs_ref[1];
	quantize_x_q8_0_row(y_ref, xq_ref, xs_ref, k);
	float ref_q8_val = -INFINITY;
	uint32_t ref_q8_idx = 0U;
	for (uint32_t col = 0U; col < n; ++col) {
		float ev = eval_q8_0_row(q8_ptr, xq_ref, xs_ref, k, col);
		argmax_update(ev, col, &ref_q8_val, &ref_q8_idx);
	}

	/* 2. Unbaked split-half argmax & certified argmax + fused RMSNorm variants. */
	uint32_t tok_u = 0U, tok_cu = 0U, tok_ru = 0U, tok_rcu = 0U;
	float val_u = 0.0f, val_cu = 0.0f;

	err = rknpu_w4a8_run_argmax(&smat, y_ref, 1U, core_mask, submit_flags, &tok_u, &val_u);
	if (err == 0) {
		err = rknpu_w4a8_run_certified_argmax(&smat, q8_ptr, y_ref, 1U, NULL,
						      core_mask, submit_flags, &tok_cu, &val_cu);
	}
	if (err == 0) {
		err = rknpu_w4a8_run_rmsnorm_argmax(&smat, x_raw, norm_w, 1e-6f,
						    core_mask, submit_flags, &tok_ru, NULL);
	}
	if (err == 0) {
		err = rknpu_w4a8_run_rmsnorm_certified_argmax(&smat, q8_ptr, x_raw, norm_w, 1e-6f,
							      UINT32_MAX, core_mask, submit_flags,
							      &tok_rcu, NULL);
	}
	if (err != 0) {
		goto restore_ws;
	}
	if (tok_u != ref_w4_idx || tok_ru != ref_w4_idx ||
	    tok_cu != ref_q8_idx || tok_rcu != ref_q8_idx || val_cu != ref_q8_val) {
		printk("[rknpu_w4a8] split-half unbaked mismatch: w4=%u/%u(ref %u) cert=%u/%u(ref %u)\n",
		       tok_u, tok_ru, ref_w4_idx, tok_cu, tok_rcu, ref_q8_idx);
		err = -EIO;
		goto restore_ws;
	}

	/* 3. Bake half-chains and verify baked split-half argmax & certified argmax. */
	size_t used = 0U;
	err = rknpu_w4a8_bake_chains(&smat, core_mask, BIT(0), bake_ptr, bake_cap, &used);
	if (err != 0 || !smat.half_baked[0].valid || !smat.half_baked[1].valid) {
		printk("[rknpu_w4a8] split-half bake failed (%d, valid=%u/%u)\n",
		       err, smat.half_baked[0].valid ? 1U : 0U, smat.half_baked[1].valid ? 1U : 0U);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	uint32_t tok_b = 0U, tok_cb = 0U;
	err = rknpu_w4a8_run_argmax(&smat, y_ref, 1U, core_mask, submit_flags, &tok_b, NULL);
	if (err == 0) {
		err = rknpu_w4a8_run_certified_argmax(&smat, q8_ptr, y_ref, 1U, NULL,
						      core_mask, submit_flags, &tok_cb, NULL);
	}
	if (err != 0) {
		goto restore_ws;
	}
	if (tok_b != ref_w4_idx || tok_cb != ref_q8_idx) {
		printk("[rknpu_w4a8] split-half baked mismatch: w4=%u(ref %u) cert=%u(ref %u)\n",
		       tok_b, ref_w4_idx, tok_cb, ref_q8_idx);
		err = -EIO;
		goto restore_ws;
	}

	printk("[rknpu_w4a8] selftest split-half+rmsnorm mask=0x%x k=%u n=%u ok (bit-exact)\n",
	       core_mask, k, n);

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

static int run_w4a8_dpu_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	/* Verify 3-core W4A8 Conv-Reduce DPU dequant + DPU Hardware SiLU Gate+Up FFN (M=1 & M=3). */
	const uint32_t k_gu = 64U, n_gu = 6144U, f_dim = 3072U, n_dn = 128U;
	size_t ws_bytes = 2560U * 1024U;
	size_t q8_gu_bytes = ROUND_UP((size_t)n_gu * (k_gu + k_gu / 16U), W4A8_CACHE_LINE);
	size_t q8_dn_bytes = ROUND_UP((size_t)n_dn * (f_dim + f_dim / 16U), W4A8_CACHE_LINE);
	size_t p_gu_bytes = rknpu_w4a8_packed_bytes(k_gu, n_gu);
	size_t p_dn_bytes = rknpu_w4a8_packed_bytes(f_dim, n_dn);
	size_t bake_cap = 512U * 1024U;
	size_t io_bytes = 384U * 1024U;

	if (ws_bytes + q8_gu_bytes + q8_dn_bytes + p_gu_bytes + p_dn_bytes + bake_cap + io_bytes >
	    sizeof(w4a8_st_pool)) {
		return -ENOMEM;
	}

	uint8_t *p = w4a8_st_pool;
	uint8_t *ws_ptr = p;   p += ws_bytes;
	uint8_t *q8_gu = p;    p += q8_gu_bytes;
	uint8_t *q8_dn = p;    p += q8_dn_bytes;
	uint8_t *p_gu = p;     p += p_gu_bytes;
	uint8_t *p_dn = p;     p += p_dn_bytes;
	uint8_t *bake_buf = p; p += bake_cap;
	float *x_buf = (float *)p;
	float *out_cpu = x_buf + 4U * k_gu;
	float *out_dpu = out_cpu + 4U * n_gu;
	float *out_1c = out_dpu + 4U * n_gu;

	uint16_t s16_gu = rknpu_dpu_f32_to_f16_bits(0.002f);
	uint16_t s16_dn = rknpu_dpu_f32_to_f16_bits(0.001f);
	uint32_t st = 0x12345678U;

	for (uint32_t row = 0U; row < n_gu; ++row) {
		uint8_t *dst = q8_gu + (size_t)row * (k_gu + k_gu / 16U);

		for (uint32_t j = 0U; j < k_gu; ++j) {
			st = st * 1664525U + 1013904223U;
			dst[j] = (uint8_t)(int8_t)((int)((st >> 24) & 0x7fU) - 64);
		}
		for (uint32_t b = 0U; b < k_gu / 32U; ++b) {
			memcpy(dst + k_gu + b * 2U, &s16_gu, 2U);
		}
	}
	for (uint32_t row = 0U; row < n_dn; ++row) {
		uint8_t *dst = q8_dn + (size_t)row * (f_dim + f_dim / 16U);

		for (uint32_t j = 0U; j < f_dim; ++j) {
			st = st * 1664525U + 1013904223U;
			dst[j] = (uint8_t)(int8_t)((int)((st >> 24) & 0x7fU) - 64);
		}
		for (uint32_t b = 0U; b < f_dim / 32U; ++b) {
			memcpy(dst + f_dim + b * 2U, &s16_dn, 2U);
		}
	}

	struct rknpu_w4a8_matrix gu_mat, dn_mat;
	int err = rknpu_w4a8_pack_from_q8(q8_gu, k_gu, n_gu, p_gu, p_gu_bytes, &gu_mat);

	if (err == 0) {
		err = rknpu_w4a8_pack_from_q8(q8_dn, f_dim, n_dn, p_dn, p_dn_bytes, &dn_mat);
	}
	if (err != 0) {
		return err;
	}

	k_mutex_lock(&w4a8_lock, K_FOREVER);
	struct w4a8_workspace saved_ws = g_ws;

	err = workspace_configure_locked(ws_ptr, ws_bytes);
	k_mutex_unlock(&w4a8_lock);
	if (err != 0) {
		goto restore_ws;
	}

	size_t used_gu = 0U, used_dn = 0U;

	err = rknpu_w4a8_bake_chains(&gu_mat, core_mask, BIT(0) | BIT(7),
				     bake_buf, bake_cap, &used_gu);
	if (err == 0) {
		used_gu = ROUND_UP(used_gu, W4A8_CACHE_LINE);
		err = rknpu_w4a8_bake_chains(&dn_mat, core_mask, BIT(0) | BIT(7),
					     bake_buf + used_gu, bake_cap - used_gu, &used_dn);
	}
	if (err != 0 || !gu_mat.dpu_baked[0].valid || !gu_mat.dpu_silu_baked[0].valid ||
	    !gu_mat.dpu_silu_baked[1].valid || !dn_mat.dpu_baked[0].valid) {
		printk("[rknpu_w4a8] DPU Conv-Reduce bake failed (%d)\n", err);
		err = (err != 0) ? err : -EIO;
		goto restore_ws;
	}

	for (uint32_t i = 0U; i < 3U * k_gu; ++i) {
		st = st * 1664525U + 1013904223U;
		x_buf[i] = (float)((int)((st >> 24) & 0x7fU) - 64) * 0.01f;
	}

	static const uint32_t ms[2] = { 1U, 3U };

	for (uint32_t mi = 0U; mi < 2U; ++mi) {
		uint32_t m = ms[mi];

		/* A. W4A8 Conv-Reduce linear dequant vs CPU NEON + 1c vs 3c bit-exact. */
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
		err = rknpu_w4a8_run_f32(&gu_mat, x_buf, out_cpu, m, n_gu, core_mask,
					 submit_flags, false);
		if (err != 0) {
			goto restore_ws;
		}
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_ON);
		err = rknpu_w4a8_run_f32(&gu_mat, x_buf, out_dpu, m, n_gu, core_mask,
					 submit_flags, false);
		if (err == 0) {
			err = rknpu_w4a8_run_f32(&gu_mat, x_buf, out_1c, m, n_gu,
						 RKNPU_CORE_MASK_0, submit_flags, false);
		}
		if (err != 0) {
			goto restore_ws;
		}
		if (memcmp(out_dpu, out_1c, (size_t)m * n_gu * sizeof(float)) != 0) {
			printk("[rknpu_w4a8] DPU Conv-Reduce linear M=%u 1c vs 3c mismatch!\n", m);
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
			printk("[rknpu_w4a8] DPU Conv-Reduce linear M=%u cos=%.6f < 0.9999\n",
			       m, cos_l);
			err = -EIO;
			goto restore_ws;
		}

		/* B. Fused W4A8 Gate+Up Conv-Reduce + DPU Hardware SiLU -> multi-wave Down FFN. */
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
		err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_cpu, m, n_dn,
					     core_mask, submit_flags, false);
		if (err != 0) {
			goto restore_ws;
		}
		rknpu_dpu_set_policy(RKNPU_DPU_POLICY_ON);
		err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_dpu, m, n_dn,
					     core_mask, submit_flags, false);
		if (err == 0) {
			err = rknpu_w4a8_run_ffn_f32(&gu_mat, &dn_mat, x_buf, out_1c, m, n_dn,
						     RKNPU_CORE_MASK_0, submit_flags, false);
		}
		if (err != 0) {
			goto restore_ws;
		}
		if (memcmp(out_dpu, out_1c, (size_t)m * n_dn * sizeof(float)) != 0) {
			size_t first = 0U, diffs = 0U;

			for (size_t i = 0U; i < (size_t)m * n_dn; ++i) {
				if (memcmp(&out_dpu[i], &out_1c[i], sizeof(float)) != 0) {
					if (diffs == 0U) {
						first = i;
					}
					diffs++;
				}
			}
			printk("[rknpu_w4a8] DPU Conv-Reduce SiLU FFN M=%u 1c vs 3c mismatch "
			       "(diffs=%zu first=%zu cpu=%.6f dpu3c=%.6f dpu1c=%.6f)!\n",
			       m, diffs, first, (double)out_cpu[first],
			       (double)out_dpu[first], (double)out_1c[first]);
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
			printk("[rknpu_w4a8] DPU Conv-Reduce SiLU FFN M=%u cos=%.6f < 0.999\n",
			       m, cos_f);
			err = -EIO;
			goto restore_ws;
		}
		printk("[rknpu_w4a8] selftest DPU Conv-Reduce+SiLU M=%u mask=0x%x waves=%u ok "
		       "(lin_cos=%.6f ffn_cos=%.6f 1c==3c)\n",
		       m, core_mask, dn_mat.n_waves, cos_l, cos_f);
	}

restore_ws:
	k_mutex_lock(&w4a8_lock, K_FOREVER);
	g_ws = saved_ws;
	k_mutex_unlock(&w4a8_lock);
	return err;
}

int rknpu_w4a8_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	static const struct {
		const char *name;
		uint32_t m;
		uint32_t k;
		uint32_t n;
		uint32_t seed_a;
		uint32_t seed_b;
	} cases[] = {
		{ "small_m1",  1U,   64U,   64U, 0x13579bdfU, 0x2468ace1U },
		{ "med_m4",    4U, 1024U,  512U, 0x9e3779b9U, 0x7f4a7c15U },
		{ "wide_m16", 16U, 1024U, 1024U, 0x517cc1b7U, 0x27220a95U },
		{ "wav2_m1",   1U, 3072U, 1024U, 0x85ebca6bU, 0xc2b2ae35U },
		{ "wav2_m4",   4U, 3072U,  512U, 0xa5a5f00dU, 0x3c6ef372U },
		{ "wav2_m16", 16U, 3072U,  512U, 0xbb67ae85U, 0x6a09e667U },
		{ "chain_n16k", 4U,  64U, 16384U, 0x3c6ef372U, 0xa54ff53aU },
	};

	static const struct {
		const char *name;
		uint32_t m;
		uint32_t k;
		uint32_t n;
	} qwen_parity[] = {
		{ "qkv_m1",     1U, 1024U, 4096U },
		{ "qkv_m34",   34U, 1024U, 4096U },
		{ "oproj_m1",   1U, 2048U, 1024U },
		{ "oproj_m34", 34U, 2048U, 1024U },
		{ "gu_m1",      1U, 1024U, 6144U },
		{ "gu_m34",    34U, 1024U, 6144U },
		{ "down_m1",    1U, 3072U, 1024U },
		{ "down_m34",  34U, 3072U, 1024U },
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

	k_mutex_lock(&w4a8_selftest_lock, K_FOREVER);
	enum rknpu_dpu_policy saved_dpu = rknpu_dpu_get_policy();

	rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);

	for (uint32_t mi = 0U; mi < n_masks && err == 0; ++mi) {
		uint32_t mask = masks[mi];

		for (size_t i = 0U; i < ARRAY_SIZE(cases) && err == 0; ++i) {
			err = run_exact_w4a8_case(cases[i].name, cases[i].m, cases[i].k,
						  cases[i].n, mask, submit_flags,
						  cases[i].seed_a, cases[i].seed_b);
		}
		if (err == 0) {
			err = run_ffn_w4a8_case(4U, 1024U, 512U, mask, submit_flags);
		}
		if (err == 0) {
			err = run_ffn_w4a8_case(1U, 64U, 64U, mask, submit_flags);
		}
	}

	/* Assert 1-core vs multi-core bit-identical parity on exact Qwen3-0.6B shapes. */
	if (err == 0 && n_masks > 1U) {
		uint32_t multi_mask = masks[1];

		for (size_t i = 0U; i < ARRAY_SIZE(qwen_parity) && err == 0; ++i) {
			err = run_parity_w4a8_case(qwen_parity[i].name, qwen_parity[i].m,
						   qwen_parity[i].k, qwen_parity[i].n,
						   multi_mask, submit_flags);
		}
		if (err == 0) {
			err = run_ffn_parity_w4a8_case(1U, 1024U, 3072U, multi_mask, submit_flags);
		}
		if (err == 0) {
			err = run_ffn_parity_w4a8_case(34U, 1024U, 3072U, multi_mask, submit_flags);
		}
	}

	/* Verify Q8_0 certified head packing, pre-baked chains, fused argmax & exact Q8_0 verify. */
	if (err == 0) {
		err = run_argmax_and_cert_case(masks[n_masks - 1U], submit_flags);
	}
	if (err == 0) {
		err = run_split_half_and_rmsnorm_case(masks[n_masks - 1U], submit_flags);
	}
	if (err == 0) {
		err = run_w4a8_dpu_selftest(masks[n_masks - 1U], submit_flags);
	}

	rknpu_dpu_set_policy(saved_dpu);
	k_mutex_unlock(&w4a8_selftest_lock);
	return err;
}
