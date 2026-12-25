/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_matmul.h"

#include <errno.h>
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

/* Precision and CBUF geometry constants on RK3588 NPU. */
#define PREC_FP16            2U
#define CBUF_TOTAL_BANKS     12U
#define CBUF_BANK_BYTES      32768U
#define FP16_K_ATOM          32U
#define FP16_N_ATOM          32U
#define WEIGHT_N_GROUP       16U
#define WEIGHT_K_GROUP       32U
#define DPU_FP16_SURF_CH     8U
#define DMA_CACHE_LINE       64U
#define DPU_MIN_OUT_SYNC     256U

/* Register stream length: 108 configuration writes + 4 PC tail writes. */
#define GEMM_REGCMD_BODY_COUNT 108U
#define GEMM_REGCMD_COUNT      (GEMM_REGCMD_BODY_COUNT + RKNPU_PC_TAIL_COUNT)
#define GEMM_REGCMD_CAP        128U

/* Static tile dimensions sized so m=1..64, k<=1024 (incl. 896), n=128 run without split-K. */
#define MATMUL_M_TILE 64U
#define MATMUL_K_TILE 1024U
#define MATMUL_N_TILE 128U

/* Pre-packed weight path: fixed K, N in whole 128-column tiles, at most 16 rows. */
#define PACKED_K               1024U
#define PACKED_MAX_M           16U
#define PACKED_CHAIN_MAX_TILES 32U
#define GEMM_REGCMD_SLOT_BYTES (GEMM_REGCMD_COUNT * sizeof(uint64_t))

/*
 * Hardware self-test buffer bounds. Direct cases cover m=1..64 with k=896 and
 * m=16, k=1024, n=256; packed cases cover m=16, k=1024, n=256 and 3-core
 * chained m=4, k=1024, n=768 (6 tiles = 2 chained tiles/core).
 */
#define SELFTEST_MAX_M        64U
#define SELFTEST_MAX_K        1024U
#define SELFTEST_MAX_N        256U
#define SELFTEST_WIDE_N       768U
#define SELFTEST_PACKED_ELEMS (SELFTEST_MAX_N * SELFTEST_MAX_K)
#define SELFTEST_A_ELEMS      (SELFTEST_PACKED_ELEMS / 2U)
#define SELFTEST_B_ELEMS      (SELFTEST_MAX_N * SELFTEST_MAX_K)
#define SELFTEST_C_ELEMS      (SELFTEST_MAX_M * 128U)

/* Cache-line aligned static DMA buffers in identity-mapped Zephyr BSS. */
static uint64_t dma_regcmd[GEMM_REGCMD_CAP] __aligned(DMA_CACHE_LINE);
static uint64_t dma_packed_regcmd[PACKED_CHAIN_MAX_TILES * GEMM_REGCMD_COUNT]
	__aligned(DMA_CACHE_LINE);
static uint16_t dma_feat[MATMUL_M_TILE * MATMUL_K_TILE] __aligned(DMA_CACHE_LINE);
static uint16_t dma_weight[MATMUL_N_TILE * MATMUL_K_TILE] __aligned(DMA_CACHE_LINE);
static uint16_t dma_out[MATMUL_M_TILE * MATMUL_N_TILE] __aligned(DMA_CACHE_LINE);
static uint16_t dma_packed_out[PACKED_CHAIN_MAX_TILES * PACKED_MAX_M * MATMUL_N_TILE]
	__aligned(DMA_CACHE_LINE);

/*
 * Static self-test matrices kept out of the 32 KiB inference thread call frame.
 * Direct/packed cases use view .std; the 3-core chained n=768 test reuses the
 * same 1.5 MiB region as packed FP16 weights without extra BSS.
 */
static union {
	struct {
		union {
			float a[SELFTEST_A_ELEMS];
			uint16_t packed[SELFTEST_PACKED_ELEMS];
		} arena;
		float b[SELFTEST_B_ELEMS];
	} std;
	uint16_t packed_wide[SELFTEST_WIDE_N * PACKED_K];
} selftest_mem __aligned(DMA_CACHE_LINE);
static float selftest_out[SELFTEST_C_ELEMS] __aligned(DMA_CACHE_LINE);

#define selftest_arena (selftest_mem.std.arena)
#define selftest_b     (selftest_mem.std.b)

BUILD_ASSERT(sizeof(__fp16) == sizeof(uint16_t), "__fp16 must be IEEE-754 binary16");
BUILD_ASSERT(sizeof(selftest_arena.a) == sizeof(selftest_arena.packed),
	     "Self-test arena views must cover the same bytes");
BUILD_ASSERT(sizeof(selftest_mem.packed_wide) <= sizeof(selftest_mem.std),
	     "Wide packed self-test view must fit inside standard self-test buffers");
BUILD_ASSERT(PACKED_K <= MATMUL_K_TILE && PACKED_MAX_M <= MATMUL_M_TILE &&
		     (PACKED_K % WEIGHT_K_GROUP) == 0U && (MATMUL_N_TILE % WEIGHT_N_GROUP) == 0U,
	     "Packed path must fit one feature tile and whole weight groups");

BUILD_ASSERT((sizeof(dma_regcmd) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_packed_regcmd) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_feat) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_weight) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_out) % DMA_CACHE_LINE) == 0U &&
	     (sizeof(dma_packed_out) % DMA_CACHE_LINE) == 0U,
	     "DMA buffers must be multiples of the 64-byte cache line");

BUILD_ASSERT(sizeof(dma_regcmd) + sizeof(dma_packed_regcmd) + sizeof(dma_feat) +
		     sizeof(dma_weight) + sizeof(dma_out) + sizeof(dma_packed_out) +
		     sizeof(selftest_mem) + sizeof(selftest_out) <=
		     (2U * 1024U * 1024U + 256U * 1024U),
	     "Static RKNPU matmul BSS must remain within 2.25 MiB");

static K_MUTEX_DEFINE(matmul_lock);
static K_MUTEX_DEFINE(selftest_lock);

static inline bool ptr_to_phys32(const void *ptr, uint32_t *phys_out)
{
	uintptr_t addr = (uintptr_t)ptr;

	if (addr == 0U || addr > (uintptr_t)UINT32_MAX) {
		return false;
	}
	*phys_out = (uint32_t)addr;
	return true;
}

/* Physical addresses of the static DMA buffers shared by both matmul paths. */
struct gemm_dma_phys {
	uint32_t regcmd;
	uint32_t feat;
	uint32_t weight;
	uint32_t out;
};

static bool resolve_dma_phys(struct gemm_dma_phys *phys)
{
	return ptr_to_phys32(dma_regcmd, &phys->regcmd) &&
	       ptr_to_phys32(dma_feat, &phys->feat) &&
	       ptr_to_phys32(dma_weight, &phys->weight) &&
	       ptr_to_phys32(dma_out, &phys->out);
}

/* Resolve a caller buffer whose whole [ptr, ptr + bytes) range is NPU addressable. */
static bool range_to_phys32(const void *ptr, uint64_t bytes, uint32_t *phys_out)
{
	if (!ptr_to_phys32(ptr, phys_out)) {
		return false;
	}
	return (uint64_t)*phys_out + bytes <= ((uint64_t)UINT32_MAX + 1U);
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

static inline void cvt_f32_to_f16_row(const float *src, uint16_t *dst, uint32_t count)
{
	uint32_t i = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
	for (; i + 8U <= count; i += 8U) {
		float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
		float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4U));

		vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
	}
#endif
	for (; i < count; ++i) {
		dst[i] = fp32_to_fp16_bits(src[i]);
	}
}

static inline void cvt_f16_to_f32_row(const uint16_t *src, float *dst, uint32_t count,
				      bool accumulate)
{
	uint32_t i = 0U;

#if defined(__aarch64__) && defined(__ARM_NEON)
	if (!accumulate) {
		for (; i + 8U <= count; i += 8U) {
			float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));

			vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
			vst1q_f32(dst + i + 4U, vcvt_f32_f16(vget_high_f16(h)));
		}
	} else {
		for (; i + 8U <= count; i += 8U) {
			float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
			float32x4_t lo = vaddq_f32(vld1q_f32(dst + i),
						   vcvt_f32_f16(vget_low_f16(h)));
			float32x4_t hi = vaddq_f32(vld1q_f32(dst + i + 4U),
						   vcvt_f32_f16(vget_high_f16(h)));

			vst1q_f32(dst + i, lo);
			vst1q_f32(dst + i + 4U, hi);
		}
	}
#endif
	if (!accumulate) {
		for (; i < count; ++i) {
			dst[i] = fp16_bits_to_fp32(src[i]);
		}
	} else {
		for (; i < count; ++i) {
			dst[i] += fp16_bits_to_fp32(src[i]);
		}
	}
}

/* Pack A tile [m_cur, k_cur] from row-major a [m, k] into compact FP16 [m_cur, k_aligned]. */
static void pack_feature_tile(const float *a, uint32_t full_k, uint32_t m0, uint32_t m_cur,
			      uint32_t k0, uint32_t k_cur, uint32_t k_aligned)
{
	uint32_t pad_k = k_aligned - k_cur;

	for (uint32_t r = 0U; r < m_cur; ++r) {
		const float *src = a + (size_t)(m0 + r) * full_k + k0;
		uint16_t *dst = dma_feat + (size_t)r * k_aligned;

		cvt_f32_to_f16_row(src, dst, k_cur);
		if (pad_k != 0U) {
			memset(dst + k_cur, 0, (size_t)pad_k * sizeof(uint16_t));
		}
	}
}

/*
 * Pack B tile [n_cur, k_cur] from row-major b [n, k] into RK3588 CNA FP16 weight layout:
 * [n_aligned / 16, k_aligned / 32, 16, 32]. Because b is [n, k] row-major, each 32-channel
 * K slice of row n maps contiguously onto the innermost 32-element weight lane.
 * Consecutive 16-row groups are contiguous, so packing N columns at once equals the
 * concatenation of independently packed 128-column tiles.
 */
static void pack_weight_tile(const float *b, uint32_t full_k, uint32_t n0, uint32_t n_cur,
			     uint32_t n_aligned, uint32_t k0, uint32_t k_cur, uint32_t k_aligned,
			     uint16_t *dst_base)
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

			uint16_t *block = dst_base +
					  ((size_t)nb * kb_count + kb) *
						  (WEIGHT_N_GROUP * WEIGHT_K_GROUP);

			for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
				uint32_t col_n = nb * WEIGHT_N_GROUP + nl;
				uint16_t *dst = block + (size_t)nl * WEIGHT_K_GROUP;

				if (col_n < n_cur && valid_k > 0U) {
					const float *src = b + (size_t)(n0 + col_n) * full_k +
							   k0 + k_off;

					cvt_f32_to_f16_row(src, dst, valid_k);
					if (valid_k < WEIGHT_K_GROUP) {
						memset(dst + valid_k, 0,
						       (size_t)(WEIGHT_K_GROUP - valid_k) *
							       sizeof(uint16_t));
					}
				} else {
					memset(dst, 0, WEIGHT_K_GROUP * sizeof(uint16_t));
				}
			}
		}
	}
}

static void unpack_output_tile(float *out, uint32_t full_n, uint32_t m0, uint32_t m_cur,
			       uint32_t n0, uint32_t n_cur, uint32_t n_aligned, bool accumulate)
{
	for (uint32_t r = 0U; r < m_cur; ++r) {
		const uint16_t *src = dma_out + (size_t)r * n_aligned;
		float *dst = out + (size_t)(m0 + r) * full_n + n0;

		cvt_f16_to_f32_row(src, dst, n_cur, accumulate);
	}
}

/*
 * Emit a complete 112-entry (108 body + 4 tail) PC register command list for one
 * 1x1 FP16 convolution (GEMM) task into dst. Every register in the active ping-pong
 * bank is explicitly initialized so consecutive ping-pong tasks never inherit stale state.
 */
static uint32_t build_gemm_regcmd_at(uint64_t *dst, uint32_t m_cur, uint32_t k_aligned,
				     uint32_t n_aligned, uint32_t feat_phys, uint32_t weight_phys,
				     uint32_t out_phys, uint32_t next_addr, uint32_t next_qwords)
{
	uint32_t feat_row_bytes = k_aligned * (uint32_t)sizeof(uint16_t);
	uint32_t feat_total_bytes = m_cur * feat_row_bytes;
	uint32_t data_banks = DIV_ROUND_UP(feat_total_bytes, CBUF_BANK_BYTES);

	data_banks = CLAMP(data_banks, 1U, CBUF_TOTAL_BANKS - 2U);
	uint32_t weight_banks = CBUF_TOTAL_BANKS - data_banks;
	uint32_t cbuf_con0 = (weight_banks << 4) | data_banks;
	uint32_t cbuf_con1 = k_aligned / FP16_K_ATOM;
	uint32_t conv_con1 = BIT(29) | (PREC_FP16 << 7) | (PREC_FP16 << 4);
	uint32_t feature_grains = m_cur + 1U;
	uint32_t data_size0 = (1U << 16) | m_cur;
	uint32_t data_size1 = ((k_aligned - 1U) << 16) | k_aligned;
	uint32_t line_stride = feat_row_bytes / 16U;
	uint32_t notch = (n_aligned / DPU_FP16_SURF_CH) - 1U;
	uint32_t dpu_format = (PREC_FP16 << 29) | (PREC_FP16 << 26) | PREC_FP16;
	uint32_t idx = 0U;

	/* CNA preamble and ping-pong group latch. */
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CBUF_CON0, cbuf_con0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_REGNUM, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DCOMP_CTRL, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_S_POINTER, BIT(3) | BIT(2) | BIT(1));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON1, conv_con1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON2, feature_grains << 4);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_CONV_CON3, BIT(3) | BIT(0));
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE0, data_size0);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE1, data_size1);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE2, 1U);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DATA_SIZE3, m_cur);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE0, feat_row_bytes * n_aligned);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_WEIGHT_SIZE1, feat_row_bytes);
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
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON1, line_stride);
	dst[idx++] = RKNPU_CMD(TGT_CNA, REG_CNA_DMA_CON2, 0U);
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

	/* CORE MAC array configuration. */
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_MISC_CFG, PREC_FP16 << 8);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_0, (m_cur - 1U) << 16);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_DATAOUT_SIZE_1, n_aligned - 1U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_CLIP_TRUNCATE, 0U);
	dst[idx++] = RKNPU_CMD(TGT_CORE, REG_CORE_ZERO_CTL, 0U);

	/* DPU post-processing (BS/BN/EW/LUT bypassed) and FP16 WDMA output writer. */
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_FEATURE_MODE_CFG, (15U << 5) | (2U << 1));
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_FORMAT, dpu_format);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_OFFSET_PEND, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_BASE_ADDR, out_phys);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DST_SURF_STRIDE, 1U << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_WIDTH, 0U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_HEIGHT, m_cur - 1U);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_DATA_CUBE_NOTCH, (notch << 16) | notch);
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
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_WDMA_SIZE_1, (m_cur - 1U) << 16);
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
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SURFACE_ADD, 2U << 4);
	dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_SDP_RSVD_40C4, 0U);
	for (uint32_t i = 0U; i < DPU_LUT_REGS; ++i) {
		dst[idx++] = RKNPU_CMD(TGT_DPU, REG_DPU_LUT_BASE + 4U * i, 0U);
	}

	rknpu_write_pc_tail(dst + idx, next_addr, next_qwords, PC_OP_ENABLE_CNA_CORE_DPU);
	return idx + RKNPU_PC_TAIL_COUNT;
}

static uint32_t build_gemm_regcmd(uint32_t m_cur, uint32_t k_aligned, uint32_t n_aligned,
				  uint32_t feat_phys, uint32_t weight_phys, uint32_t out_phys)
{
	return build_gemm_regcmd_at(dma_regcmd, m_cur, k_aligned, n_aligned,
				    feat_phys, weight_phys, out_phys, 0U, 0U);
}

/*
 * Run one GEMM task on core0 reading FP16 features at feat_phys and CNA-packed
 * weights at weight_phys, leaving the [m_cur, n_aligned] FP16 result in dma_out.
 * Caller holds matmul_lock and has cleaned the feature and weight lines.
 */
static int run_gemm_tile(const struct gemm_dma_phys *phys, uint32_t m_cur, uint32_t k_aligned,
			 uint32_t n_aligned, uint32_t weight_phys)
{
	size_t out_raw_bytes = (size_t)m_cur * n_aligned * sizeof(uint16_t);
	size_t out_sync_bytes =
		MAX(ROUND_UP(out_raw_bytes, DMA_CACHE_LINE), (size_t)DPU_MIN_OUT_SYNC);

	/* Clean and invalidate output lines so no dirty line evicts over WDMA. */
	int err = rknpu_cache_clean(phys->out, out_sync_bytes);

	if (err != 0) {
		return err;
	}
	err = rknpu_cache_invalidate(phys->out, out_sync_bytes);
	if (err != 0) {
		return err;
	}

	uint32_t count = build_gemm_regcmd(m_cur, k_aligned, n_aligned, phys->feat, weight_phys,
					   phys->out);

	if (count != GEMM_REGCMD_COUNT) {
		return -EFAULT;
	}

	err = rknpu_submit(phys->regcmd, count);
	if (err != 0) {
		return err;
	}

	return rknpu_cache_invalidate(phys->out, out_sync_bytes);
}

int rknpu_matmul(const float *a, const float *b, float *out, int m, int k, int n)
{
	if (!a || !b || !out || m <= 0 || k <= 0 || n <= 0) {
		return -EINVAL;
	}

	uint64_t a_bytes64 = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)k * sizeof(float);
	uint64_t b_bytes64 = (uint64_t)(uint32_t)n * (uint64_t)(uint32_t)k * sizeof(float);
	uint64_t c_bytes64 = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n * sizeof(float);

	if (a_bytes64 > SIZE_MAX || b_bytes64 > SIZE_MAX || c_bytes64 > SIZE_MAX) {
		return -EOVERFLOW;
	}
	if (ranges_overlap(out, (size_t)c_bytes64, a, (size_t)a_bytes64) ||
	    ranges_overlap(out, (size_t)c_bytes64, b, (size_t)b_bytes64)) {
		return -EINVAL;
	}

	struct gemm_dma_phys phys;

	if (!resolve_dma_phys(&phys)) {
		return -EFAULT;
	}

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t full_m = (uint32_t)m;
	uint32_t full_k = (uint32_t)k;
	uint32_t full_n = (uint32_t)n;

	k_mutex_lock(&matmul_lock, K_FOREVER);

	for (uint32_t k0 = 0U; k0 < full_k; k0 += MATMUL_K_TILE) {
		uint32_t k_cur = MIN(MATMUL_K_TILE, full_k - k0);
		uint32_t k_aligned = ROUND_UP(k_cur, FP16_K_ATOM);
		bool accumulate = (k0 != 0U);

		for (uint32_t m0 = 0U; m0 < full_m; m0 += MATMUL_M_TILE) {
			uint32_t m_cur = MIN(MATMUL_M_TILE, full_m - m0);
			size_t feat_bytes = (size_t)m_cur * k_aligned * sizeof(uint16_t);

			pack_feature_tile(a, full_k, m0, m_cur, k0, k_cur, k_aligned);
			err = rknpu_cache_clean(phys.feat, feat_bytes);
			if (err != 0) {
				goto out_unlock;
			}

			for (uint32_t n0 = 0U; n0 < full_n; n0 += MATMUL_N_TILE) {
				uint32_t n_cur = MIN(MATMUL_N_TILE, full_n - n0);
				uint32_t n_aligned = ROUND_UP(n_cur, FP16_N_ATOM);
				size_t weight_bytes =
					(size_t)n_aligned * k_aligned * sizeof(uint16_t);

				pack_weight_tile(b, full_k, n0, n_cur, n_aligned, k0, k_cur,
						 k_aligned, dma_weight);
				err = rknpu_cache_clean(phys.weight, weight_bytes);
				if (err != 0) {
					goto out_unlock;
				}

				err = run_gemm_tile(&phys, m_cur, k_aligned, n_aligned,
						    phys.weight);
				if (err != 0) {
					goto out_unlock;
				}

				unpack_output_tile(out, full_n, m0, m_cur, n0, n_cur, n_aligned,
						   accumulate);
			}
		}
	}

out_unlock:
	k_mutex_unlock(&matmul_lock);
	return err;
}

static bool packed_shape_valid(const uint16_t *packed, int k, int n)
{
	return packed && ((uintptr_t)packed % DMA_CACHE_LINE) == 0U &&
	       k == (int)PACKED_K && n > 0 && ((uint32_t)n % MATMUL_N_TILE) == 0U;
}

int rknpu_pack_weights(const float *b, uint16_t *packed, int k, int n)
{
	if (!b || !packed_shape_valid(packed, k, n)) {
		return -EINVAL;
	}

	uint64_t elems = (uint64_t)(uint32_t)n * PACKED_K;
	uint64_t b_bytes64 = elems * sizeof(float);
	uint64_t packed_bytes64 = elems * sizeof(uint16_t);
	uint32_t packed_phys;

	if (b_bytes64 > SIZE_MAX) {
		return -EOVERFLOW;
	}
	if (ranges_overlap(b, (size_t)b_bytes64, packed, (size_t)packed_bytes64)) {
		return -EINVAL;
	}
	if (!range_to_phys32(packed, packed_bytes64, &packed_phys)) {
		return -EFAULT;
	}

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	pack_weight_tile(b, PACKED_K, 0U, (uint32_t)n, (uint32_t)n, 0U, PACKED_K, PACKED_K,
			 packed);

	/* Write back once; rknpu_matmul_packed() then streams these lines without re-cleaning. */
	return rknpu_cache_clean(packed_phys, (size_t)packed_bytes64);
}

static inline uint32_t fp16_popcount3(uint32_t mask)
{
	return ((mask & 1U) ? 1U : 0U) + ((mask & 2U) ? 1U : 0U) + ((mask & 4U) ? 1U : 0U);
}

static uint32_t fp16_effective_core_mask(uint32_t requested, uint32_t avail, uint32_t tiles)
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

	if (mask == RKNPU_CORE_MASK_ALL && tiles < 3U) {
		mask = (tiles >= 2U) ? RKNPU_CORE_MASK_01 : RKNPU_CORE_MASK_0;
	} else if (mask == RKNPU_CORE_MASK_01 && tiles < 2U) {
		mask = RKNPU_CORE_MASK_0;
	}
	return mask;
}

int rknpu_matmul_packed_masked(const float *a, const uint16_t *packed, float *out,
			       int m, int k, int n, uint32_t core_mask, uint32_t submit_flags)
{
	if (!a || !out || !packed_shape_valid(packed, k, n) || m <= 0 ||
	    m > (int)PACKED_MAX_M) {
		return -EINVAL;
	}

	uint64_t a_bytes64 = (uint64_t)(uint32_t)m * PACKED_K * sizeof(float);
	uint64_t packed_bytes64 = (uint64_t)(uint32_t)n * PACKED_K * sizeof(uint16_t);
	uint64_t c_bytes64 = (uint64_t)(uint32_t)m * (uint64_t)(uint32_t)n * sizeof(float);
	uint32_t packed_phys;
	uint32_t chain_reg_phys;
	uint32_t chain_out_phys;

	if (packed_bytes64 > SIZE_MAX || c_bytes64 > SIZE_MAX) {
		return -EOVERFLOW;
	}
	if (ranges_overlap(out, (size_t)c_bytes64, a, (size_t)a_bytes64) ||
	    ranges_overlap(out, (size_t)c_bytes64, packed, (size_t)packed_bytes64)) {
		return -EINVAL;
	}
	if (!range_to_phys32(packed, packed_bytes64, &packed_phys) ||
	    !range_to_phys32(dma_packed_regcmd, sizeof(dma_packed_regcmd), &chain_reg_phys) ||
	    !range_to_phys32(dma_packed_out, sizeof(dma_packed_out), &chain_out_phys)) {
		return -EFAULT;
	}

	struct gemm_dma_phys phys;

	if (!resolve_dma_phys(&phys)) {
		return -EFAULT;
	}

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();
	uint32_t m_cur = (uint32_t)m;
	uint32_t full_n = (uint32_t)n;
	uint32_t total_tiles = full_n / MATMUL_N_TILE;
	size_t tile_weight_bytes = (size_t)MATMUL_N_TILE * PACKED_K * sizeof(uint16_t);
	size_t tile_out_elems = (size_t)m_cur * MATMUL_N_TILE;
	size_t tile_out_bytes = tile_out_elems * sizeof(uint16_t);

	k_mutex_lock(&matmul_lock, K_FOREVER);

	pack_feature_tile(a, PACKED_K, 0U, m_cur, 0U, PACKED_K, PACKED_K);
	err = rknpu_cache_clean(phys.feat, (size_t)m_cur * PACKED_K * sizeof(uint16_t));
	if (err != 0) {
		goto out_unlock;
	}

	for (uint32_t tile0 = 0U; tile0 < total_tiles; tile0 += PACKED_CHAIN_MAX_TILES) {
		uint32_t batch_tiles = MIN(PACKED_CHAIN_MAX_TILES, total_tiles - tile0);
		uint32_t eff_mask = fp16_effective_core_mask(core_mask, avail, batch_tiles);

		if (eff_mask == 0U) {
			err = -ENODEV;
			goto out_unlock;
		}

		uint32_t n_cores = fp16_popcount3(eff_mask);
		struct rknpu_core_chain chains[RKNPU_MAX_CORES] = { 0 };
		uint32_t local_cursor = 0U;
		uint32_t logical_core = 0U;

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(eff_mask & BIT(c))) {
				continue;
			}
			uint32_t core_tiles = (batch_tiles / n_cores) +
					      ((logical_core < (batch_tiles % n_cores)) ? 1U : 0U);
			uint32_t core_first = local_cursor;

			for (uint32_t j = 0U; j < core_tiles; ++j) {
				uint32_t slot = local_cursor + j;
				uint32_t g_tile = tile0 + slot;
				uint32_t w_phys = packed_phys +
						  (uint32_t)((size_t)g_tile * tile_weight_bytes);
				uint32_t o_phys = chain_out_phys +
						  (uint32_t)((size_t)slot * tile_out_bytes);
				bool is_last = (j + 1U == core_tiles);
				uint32_t next_addr = is_last ? 0U :
					(chain_reg_phys + (slot + 1U) * GEMM_REGCMD_SLOT_BYTES);
				uint32_t next_qw = is_last ? 0U : GEMM_REGCMD_COUNT;

				uint32_t count = build_gemm_regcmd_at(
					dma_packed_regcmd + (size_t)slot * GEMM_REGCMD_COUNT,
					m_cur, PACKED_K, MATMUL_N_TILE, phys.feat,
					w_phys, o_phys, next_addr, next_qw);
				if (count != GEMM_REGCMD_COUNT) {
					err = -EFAULT;
					goto out_unlock;
				}
			}

			chains[c].first_addr = chain_reg_phys + core_first * GEMM_REGCMD_SLOT_BYTES;
			chains[c].first_qwords = GEMM_REGCMD_COUNT;
			chains[c].task_count = core_tiles;
			chains[c].clean_addr = chains[c].first_addr;
			chains[c].clean_bytes = core_tiles * GEMM_REGCMD_SLOT_BYTES;
			chains[c].done_mask = RKNPU_INT_DPU_DONE;

			local_cursor += core_tiles;
			logical_core++;
		}

		size_t batch_out_bytes = MAX(ROUND_UP((size_t)batch_tiles * tile_out_bytes,
						      DMA_CACHE_LINE),
					     (size_t)DPU_MIN_OUT_SYNC);

		err = rknpu_cache_invalidate(chain_out_phys, batch_out_bytes);
		if (err != 0) {
			goto out_unlock;
		}

		uint32_t flags = submit_flags & ~RKNPU_SUBMIT_NO_CLEAN;
		err = rknpu_submit_chain(eff_mask, chains, flags, RKNPU_SUBMIT_TIMEOUT_US, NULL);
		if (err != 0) {
			goto out_unlock;
		}

		err = rknpu_cache_invalidate(chain_out_phys, batch_out_bytes);
		if (err != 0) {
			goto out_unlock;
		}

		for (uint32_t t = 0U; t < batch_tiles; ++t) {
			const uint16_t *tile_src = dma_packed_out + (size_t)t * tile_out_elems;
			uint32_t n0 = (tile0 + t) * MATMUL_N_TILE;

			for (uint32_t r = 0U; r < m_cur; ++r) {
				cvt_f16_to_f32_row(tile_src + (size_t)r * MATMUL_N_TILE,
						   out + (size_t)r * full_n + n0,
						   MATMUL_N_TILE, false);
			}
		}
	}

out_unlock:
	k_mutex_unlock(&matmul_lock);
	return err;
}

int rknpu_matmul_packed(const float *a, const uint16_t *packed, float *out, int m, int k, int n)
{
	return rknpu_matmul_packed_masked(a, packed, out, m, k, n, rknpu_active_core_mask(), 0U);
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

static void fill_selftest_matrix(float *buf, size_t count, uint32_t seed)
{
	uint32_t st = seed;

	for (size_t i = 0U; i < count; ++i) {
		uint32_t r = xorshift32_next(&st) & 0xffffU;

		/* Deterministic values in [-0.5, +0.5] with non-zero fractional mantissas. */
		buf[i] = ((float)r * (1.0f / 65535.0f)) - 0.5f;
	}
}

struct selftest_case {
	int m;
	int k;
	int n;
	uint32_t seed_a;
	uint32_t seed_b;
};

struct selftest_stats {
	double sum_err2;
	double sum_ref2;
	double sum_got2;
	double dot;
	double max_abs;
};

static double selftest_dot(const float *a_row, const float *b_row, int k)
{
	double ref = 0.0;

	for (int p = 0; p < k; ++p) {
		ref += (double)a_row[p] * (double)b_row[p];
	}
	return ref;
}

static int selftest_accumulate(struct selftest_stats *st, const char *path,
			       const struct selftest_case *tc, int i, int j, float got_f,
			       double ref)
{
	if (!isfinite(got_f)) {
		printk("[rknpu] selftest %s m=%d k=%d n=%d non-finite at (%d,%d)\n", path,
		       tc->m, tc->k, tc->n, i, j);
		return -EIO;
	}

	double got = (double)got_f;
	double diff = fabs(got - ref);

	if (diff > st->max_abs) {
		st->max_abs = diff;
	}
	if (diff > (0.10 + 0.02 * fabs(ref))) {
		printk("[rknpu] selftest %s m=%d k=%d n=%d mismatch at (%d,%d): err_ug=%llu\n",
		       path, tc->m, tc->k, tc->n, i, j, (unsigned long long)(diff * 1000000.0));
		return -EIO;
	}

	st->sum_err2 += diff * diff;
	st->sum_ref2 += ref * ref;
	st->sum_got2 += got * got;
	st->dot += got * ref;
	return 0;
}

static int selftest_finish(const struct selftest_stats *st, const char *path,
			   const struct selftest_case *tc, uint32_t elapsed_us)
{
	double rel_rmse = sqrt(st->sum_err2 / (st->sum_ref2 > 1e-24 ? st->sum_ref2 : 1e-24));
	double denom = sqrt(st->sum_got2 * st->sum_ref2);
	double cosine = (denom > 1e-24) ? (st->dot / denom) : 0.0;

	if (rel_rmse > 0.01 || cosine < 0.9995) {
		printk("[rknpu] selftest %s m=%d k=%d n=%d accuracy out of bounds: "
		       "rel_rmse_ppm=%llu cosine_ppm=%llu\n",
		       path, tc->m, tc->k, tc->n,
		       (unsigned long long)(rel_rmse * 1000000.0),
		       (unsigned long long)(cosine * 1000000.0));
		return -EIO;
	}

	printk("[rknpu] selftest %s m=%d k=%d n=%d ok: max_abs_ug=%llu rel_rmse_ppm=%llu "
	       "cosine_ppm=%llu time_us=%u\n",
	       path, tc->m, tc->k, tc->n,
	       (unsigned long long)(st->max_abs * 1000000.0),
	       (unsigned long long)(rel_rmse * 1000000.0),
	       (unsigned long long)(cosine * 1000000.0), elapsed_us);
	return 0;
}

static int run_selftest_case(const struct selftest_case *tc)
{
	size_t a_elems = (size_t)tc->m * (size_t)tc->k;
	size_t b_elems = (size_t)tc->n * (size_t)tc->k;
	size_t c_elems = (size_t)tc->m * (size_t)tc->n;
	float *sa = selftest_arena.a;

	if (a_elems > SELFTEST_A_ELEMS || b_elems > SELFTEST_B_ELEMS ||
	    c_elems > SELFTEST_C_ELEMS) {
		return -ENOMEM;
	}

	fill_selftest_matrix(sa, a_elems, tc->seed_a);
	fill_selftest_matrix(selftest_b, b_elems, tc->seed_b);
	for (size_t i = 0U; i < c_elems; ++i) {
		selftest_out[i] = -12345.0f;
	}

	uint32_t t0 = k_cycle_get_32();
	int err = rknpu_matmul(sa, selftest_b, selftest_out, tc->m, tc->k, tc->n);
	uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);

	if (err != 0) {
		printk("[rknpu] selftest direct m=%d k=%d n=%d submit failed (%d)\n",
		       tc->m, tc->k, tc->n, err);
		return err;
	}

	struct selftest_stats st = { 0 };

	for (int i = 0; i < tc->m; ++i) {
		const float *a_row = sa + (size_t)i * (size_t)tc->k;
		const float *c_row = selftest_out + (size_t)i * (size_t)tc->n;

		for (int j = 0; j < tc->n; ++j) {
			const float *b_row = selftest_b + (size_t)j * (size_t)tc->k;

			err = selftest_accumulate(&st, "direct", tc, i, j, c_row[j],
						  selftest_dot(a_row, b_row, tc->k));
			if (err != 0) {
				return err;
			}
		}
	}

	return selftest_finish(&st, "direct", tc, elapsed_us);
}

/*
 * Packed-weight case: the CPU FP64 reference is stored in the upper half of
 * selftest_out, the packed weights overwrite A in selftest_arena, and A is then
 * regenerated from its seed into selftest_b, which is free once B is packed.
 */
static int run_packed_selftest_case(const struct selftest_case *tc)
{
	size_t a_elems = (size_t)tc->m * (size_t)tc->k;
	size_t b_elems = (size_t)tc->n * (size_t)tc->k;
	size_t c_elems = (size_t)tc->m * (size_t)tc->n;

	if (a_elems > SELFTEST_A_ELEMS || b_elems > SELFTEST_B_ELEMS ||
	    b_elems > SELFTEST_PACKED_ELEMS || 2U * c_elems > SELFTEST_C_ELEMS) {
		return -ENOMEM;
	}

	float *ref = selftest_out + c_elems;

	fill_selftest_matrix(selftest_arena.a, a_elems, tc->seed_a);
	fill_selftest_matrix(selftest_b, b_elems, tc->seed_b);
	for (int i = 0; i < tc->m; ++i) {
		const float *a_row = selftest_arena.a + (size_t)i * (size_t)tc->k;

		for (int j = 0; j < tc->n; ++j) {
			const float *b_row = selftest_b + (size_t)j * (size_t)tc->k;

			ref[(size_t)i * (size_t)tc->n + j] =
				(float)selftest_dot(a_row, b_row, tc->k);
		}
	}

	int err = rknpu_pack_weights(selftest_b, selftest_arena.packed, tc->k, tc->n);

	if (err != 0) {
		printk("[rknpu] selftest packed m=%d k=%d n=%d pack failed (%d)\n",
		       tc->m, tc->k, tc->n, err);
		return err;
	}

	fill_selftest_matrix(selftest_b, a_elems, tc->seed_a);
	for (size_t i = 0U; i < c_elems; ++i) {
		selftest_out[i] = -12345.0f;
	}

	uint32_t t0 = k_cycle_get_32();

	err = rknpu_matmul_packed(selftest_b, selftest_arena.packed, selftest_out, tc->m, tc->k,
				  tc->n);
	uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);

	if (err != 0) {
		printk("[rknpu] selftest packed m=%d k=%d n=%d submit failed (%d)\n",
		       tc->m, tc->k, tc->n, err);
		return err;
	}

	struct selftest_stats st = { 0 };

	for (int i = 0; i < tc->m; ++i) {
		for (int j = 0; j < tc->n; ++j) {
			size_t idx = (size_t)i * (size_t)tc->n + j;

			err = selftest_accumulate(&st, "packed", tc, i, j, selftest_out[idx],
						  (double)ref[idx]);
			if (err != 0) {
				return err;
			}
		}
	}

	return selftest_finish(&st, "packed", tc, elapsed_us);
}

static inline float st_wide_b_val(uint32_t seed, uint32_t row, uint32_t col)
{
	uint32_t h = seed ^ (row * 0x9e3779b1U) ^ (col * 0x85ebca77U);

	h ^= h >> 15;
	h *= 0x2c1b3c6dU;
	h ^= h >> 12;
	return ((float)(h & 0xffffU) * (1.0f / 65535.0f)) - 0.5f;
}

static int run_chained_packed_selftest(uint32_t core_mask, uint32_t submit_flags)
{
	const struct selftest_case tc = {
		.m = 4,
		.k = (int)PACKED_K,
		.n = (int)SELFTEST_WIDE_N,
		.seed_a = 0x71374491U,
		.seed_b = 0xb5c0fbcfU,
	};
	const uint32_t nb_count = SELFTEST_WIDE_N / WEIGHT_N_GROUP;
	const uint32_t kb_count = PACKED_K / WEIGHT_K_GROUP;
	uint16_t *packed = selftest_mem.packed_wide;
	float *a_buf = selftest_out;
	float *c_buf = selftest_out + (size_t)tc.m * (size_t)tc.k;
	uint32_t packed_phys;

	if (!range_to_phys32(packed, sizeof(selftest_mem.packed_wide), &packed_phys)) {
		return -EFAULT;
	}

	/* Pack 768 rows (6 x 128-col tiles) directly into CNA FP16 layout. */
	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t kb = 0U; kb < kb_count; ++kb) {
			uint16_t *block = packed +
					  ((size_t)nb * kb_count + kb) *
						  (WEIGHT_N_GROUP * WEIGHT_K_GROUP);

			for (uint32_t nl = 0U; nl < WEIGHT_N_GROUP; ++nl) {
				uint32_t row = nb * WEIGHT_N_GROUP + nl;
				uint16_t *dst = block + (size_t)nl * WEIGHT_K_GROUP;

				for (uint32_t kl = 0U; kl < WEIGHT_K_GROUP; ++kl) {
					dst[kl] = fp32_to_fp16_bits(
						st_wide_b_val(tc.seed_b, row,
							      kb * WEIGHT_K_GROUP + kl));
				}
			}
		}
	}

	int err = rknpu_cache_clean(packed_phys, sizeof(selftest_mem.packed_wide));
	if (err != 0) {
		return err;
	}

	fill_selftest_matrix(a_buf, (size_t)tc.m * (size_t)tc.k, tc.seed_a);
	for (size_t i = 0U; i < (size_t)tc.m * (size_t)tc.n; ++i) {
		c_buf[i] = -12345.0f;
	}

	uint32_t t0 = k_cycle_get_32();
	err = rknpu_matmul_packed_masked(a_buf, packed, c_buf, tc.m, tc.k, tc.n,
					 core_mask, submit_flags);
	uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - t0);
	if (err != 0) {
		printk("[rknpu] selftest chained_packed mask=0x%x m=%d k=%d n=%d failed (%d)\n",
		       core_mask, tc.m, tc.k, tc.n, err);
		return err;
	}

	struct selftest_stats st = { 0 };
	const char *label = (core_mask == RKNPU_CORE_MASK_ALL) ? "packed_3core" : "packed_1core";

	for (int i = 0; i < tc.m; ++i) {
		const float *a_row = a_buf + (size_t)i * (size_t)tc.k;

		for (int j = 0; j < tc.n; ++j) {
			double ref = 0.0;

			for (int p = 0; p < tc.k; ++p) {
				ref += (double)a_row[p] *
				       (double)st_wide_b_val(tc.seed_b, (uint32_t)j, (uint32_t)p);
			}
			err = selftest_accumulate(&st, label, &tc, i, j,
						  c_buf[(size_t)i * (size_t)tc.n + j], ref);
			if (err != 0) {
				return err;
			}
		}
	}

	return selftest_finish(&st, label, &tc, elapsed_us);
}

int rknpu_selftest_flags(uint32_t submit_flags)
{
	static const struct selftest_case cases[] = {
		{ .m = 1,  .k = 896,  .n = 128, .seed_a = 0x13579bdfU, .seed_b = 0x2468ace1U },
		{ .m = 17, .k = 896,  .n = 128, .seed_a = 0x9e3779b9U, .seed_b = 0x7f4a7c15U },
		{ .m = 16, .k = 896,  .n = 256, .seed_a = 0x517cc1b7U, .seed_b = 0x27220a95U },
		{ .m = 64, .k = 896,  .n = 128, .seed_a = 0x85ebca6bU, .seed_b = 0xc2b2ae35U },
		{ .m = 16, .k = 1024, .n = 256, .seed_a = 0x165667b1U, .seed_b = 0xd3a2646cU },
	};
	static const struct selftest_case packed_cases[] = {
		{ .m = 16, .k = 1024, .n = 256, .seed_a = 0xfd7046c5U, .seed_b = 0xb55a4f09U },
	};

	int err = rknpu_device_init();

	if (err != 0) {
		return err;
	}

	uint32_t avail = rknpu_active_core_mask();

	k_mutex_lock(&selftest_lock, K_FOREVER);
	for (size_t i = 0U; i < ARRAY_SIZE(cases) && err == 0; ++i) {
		err = run_selftest_case(&cases[i]);
	}
	for (size_t i = 0U; i < ARRAY_SIZE(packed_cases) && err == 0; ++i) {
		err = run_packed_selftest_case(&packed_cases[i]);
	}
	if (err == 0) {
		err = run_chained_packed_selftest(RKNPU_CORE_MASK_0, submit_flags);
	}
	if (err == 0 && avail == RKNPU_CORE_MASK_ALL) {
		err = run_chained_packed_selftest(RKNPU_CORE_MASK_ALL, submit_flags);
	}
	k_mutex_unlock(&selftest_lock);
	return err;
}

int rknpu_selftest(void)
{
	return rknpu_selftest_flags(0U);
}
