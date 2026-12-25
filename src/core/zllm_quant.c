/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_quant.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>

#include "cpu_ops.h"
#include "llm_engine.h"

static const int8_t g_kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113,
};

/*
 * Padded 256 x 8 lookup table for GGML TQ1_0 base-3 decoding (5 trits/byte).
 * Entry b stores trits[0..4] in {-1, 0, +1} computed via GGML's fixed-point
 * pow3 formula: ((uint16_t)((uint8_t)(b * 3^m)) * 3) >> 8 - 1.
 */
static int8_t g_tq1_lut[256][8];
static atomic_bool g_tq1_lut_ready;

static void tq1_lut_init(void)
{
	if (atomic_load_explicit(&g_tq1_lut_ready, memory_order_acquire)) {
		return;
	}
	static const uint8_t pow3[5] = { 1U, 3U, 9U, 27U, 81U };

	for (uint32_t b = 0U; b < 256U; ++b) {
		for (uint32_t m = 0U; m < 5U; ++m) {
			uint8_t q = (uint8_t)(b * pow3[m]);
			uint16_t xi = (uint16_t)((uint16_t)q * 3U) >> 8;

			g_tq1_lut[b][m] = (int8_t)((int)xi - 1);
		}
		g_tq1_lut[b][5] = 0;
		g_tq1_lut[b][6] = 0;
		g_tq1_lut[b][7] = 0;
	}
	atomic_store_explicit(&g_tq1_lut_ready, true, memory_order_release);
}

uint8_t zllm_tq1_encode_5trits(const int8_t trits[5])
{
	uint32_t q = 0U;

	for (uint32_t m = 0U; m < 5U; ++m) {
		int v = trits[m];

		if (v < -1) {
			v = -1;
		} else if (v > 1) {
			v = 1;
		}
		q = q * 3U + (uint32_t)(v + 1);
	}
	/* GGML scaled byte mapping 0..242 -> 0..255 for exact pow3 >> 8 decode. */
	return (uint8_t)((q * 256U + 242U) / 243U);
}

void zllm_tq1_decode_5trits(uint8_t byte, int8_t trits[5])
{
	tq1_lut_init();
	for (uint32_t m = 0U; m < 5U; ++m) {
		trits[m] = g_tq1_lut[byte][m];
	}
}

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32_le(const uint8_t *p)
{
	return (uint32_t)p[0] |
	       ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static inline void wr_u16_le(uint8_t *p, uint16_t v)
{
	p[0] = (uint8_t)(v & 0xffU);
	p[1] = (uint8_t)((v >> 8) & 0xffU);
}

static inline void wr_u32_le(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xffU);
	p[1] = (uint8_t)((v >> 8) & 0xffU);
	p[2] = (uint8_t)((v >> 16) & 0xffU);
	p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline float rd_f32_le(const uint8_t *p)
{
	uint32_t bits = rd_u32_le(p);
	float f;

	memcpy(&f, &bits, sizeof(f));
	return f;
}

static inline void wr_f32_le(uint8_t *p, float f)
{
	uint32_t bits;

	memcpy(&bits, &f, sizeof(bits));
	wr_u32_le(p, bits);
}

float zllm_f16_to_f32(uint16_t h)
{
	uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
	uint32_t exp = (h >> 10) & 0x1fU;
	uint32_t mant = h & 0x3ffU;
	uint32_t bits;

	if (exp == 0U) {
		if (mant == 0U) {
			bits = sign;
		} else {
			int e = -14;

			while ((mant & 0x400U) == 0U) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3ffU;
			bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
		}
	} else if (exp == 31U) {
		bits = sign | 0x7f800000U | (mant << 13);
	} else {
		bits = sign | ((exp + 112U) << 23) | (mant << 13);
	}

	float out;

	memcpy(&out, &bits, sizeof(out));
	return out;
}

uint16_t zllm_f32_to_f16(float f)
{
	uint32_t x;

	memcpy(&x, &f, sizeof(x));
	uint32_t sign = (x >> 16) & 0x8000U;
	uint32_t exp32 = (x >> 23) & 0xffU;
	uint32_t mant = x & 0x7fffffU;

	if (exp32 == 255U) {
		if (mant != 0U) {
			return (uint16_t)(sign | 0x7e00U | (mant >> 13));
		}
		return (uint16_t)(sign | 0x7c00U);
	}

	int32_t exp = (int32_t)exp32 - 127 + 15;

	if (exp <= 0) {
		if (exp < -10) {
			return (uint16_t)sign;
		}
		mant = (mant | 0x800000U) >> (uint32_t)(1 - exp);
		if ((mant & 0x1000U) && ((mant & 0x0fffU) || ((mant >> 13) & 1U))) {
			mant += 0x2000U;
		}
		return (uint16_t)(sign | (mant >> 13));
	}
	if (exp >= 31) {
		return (uint16_t)(sign | 0x7bffU);
	}

	uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);

	if ((mant & 0x1000U) && ((mant & 0x0fffU) || (h & 1U))) {
		h++;
	}
	return (uint16_t)h;
}

float zllm_bf16_to_f32(uint16_t b)
{
	uint32_t bits = ((uint32_t)b) << 16;
	float out;

	memcpy(&out, &bits, sizeof(out));
	return out;
}

uint16_t zllm_f32_to_bf16(float f)
{
	uint32_t x;

	memcpy(&x, &f, sizeof(x));
	if ((x & 0x7fffffffU) > 0x7f800000U) {
		return (uint16_t)((x >> 16) | 0x0040U);
	}
	uint32_t lsb = (x >> 16) & 1U;
	uint32_t bias = 0x7fffU + lsb;

	return (uint16_t)((x + bias) >> 16);
}

const char *zllm_wtype_name(enum zllm_wtype wt)
{
	switch (wt) {
	case ZLLM_WTYPE_F32:          return "F32";
	case ZLLM_WTYPE_F16:          return "F16";
	case ZLLM_WTYPE_BF16:         return "BF16";
	case ZLLM_WTYPE_Q8_0:         return "Q8_0";
	case ZLLM_WTYPE_Q4_0:         return "Q4_0";
	case ZLLM_WTYPE_Q4_K:         return "Q4_K";
	case ZLLM_WTYPE_V4_Q4K:       return "V4_Q4K";
	case ZLLM_WTYPE_Q5_K:         return "Q5_K";
	case ZLLM_WTYPE_Q6_K:         return "Q6_K";
	case ZLLM_WTYPE_IQ4_NL:       return "IQ4_NL";
	case ZLLM_WTYPE_IQ4_XS:       return "IQ4_XS";
	case ZLLM_WTYPE_TQ1_0:        return "TQ1_0";
	case ZLLM_WTYPE_TQ2_0:        return "TQ2_0";
	case ZLLM_WTYPE_ASMBIN_Q8_V1: return "ASMBIN_Q8_V1";
	case ZLLM_WTYPE_ASMBIN_Q8_V2: return "ASMBIN_Q8_V2";
	case ZLLM_WTYPE_ASMBIN_Q4_V4: return "ASMBIN_Q4_V4";
	case ZLLM_WTYPE_Q1_0:         return "Q1_0";
	case ZLLM_WTYPE_Q2_0:         return "Q2_0";
	default:                      return "UNKNOWN";
	}
}

uint32_t zllm_wtype_block_elems(enum zllm_wtype wt)
{
	switch (wt) {
	case ZLLM_WTYPE_F32:
	case ZLLM_WTYPE_F16:
	case ZLLM_WTYPE_BF16:
		return 1U;
	case ZLLM_WTYPE_Q8_0:
	case ZLLM_WTYPE_Q4_0:
	case ZLLM_WTYPE_IQ4_NL:
	case ZLLM_WTYPE_ASMBIN_Q8_V1:
	case ZLLM_WTYPE_ASMBIN_Q8_V2:
		return 32U;
	case ZLLM_WTYPE_ASMBIN_Q4_V4:
	case ZLLM_WTYPE_Q2_0:
		return 64U;
	case ZLLM_WTYPE_Q1_0:
		return 128U;
	case ZLLM_WTYPE_Q4_K:
	case ZLLM_WTYPE_V4_Q4K:
	case ZLLM_WTYPE_Q5_K:
	case ZLLM_WTYPE_Q6_K:
	case ZLLM_WTYPE_IQ4_XS:
	case ZLLM_WTYPE_TQ1_0:
	case ZLLM_WTYPE_TQ2_0:
		return 256U;
	default:
		return 0U;
	}
}

size_t zllm_wtype_row_bytes(enum zllm_wtype wt, uint32_t k)
{
	uint32_t blk = zllm_wtype_block_elems(wt);

	if (blk == 0U || (k % blk) != 0U) {
		return 0U;
	}

	switch (wt) {
	case ZLLM_WTYPE_F32:          return (size_t)k * 4U;
	case ZLLM_WTYPE_F16:          return (size_t)k * 2U;
	case ZLLM_WTYPE_BF16:         return (size_t)k * 2U;
	case ZLLM_WTYPE_Q8_0:         return (size_t)(k / 32U) * 34U;
	case ZLLM_WTYPE_Q4_0:         return (size_t)(k / 32U) * 18U;
	case ZLLM_WTYPE_Q4_K:         return (size_t)(k / 256U) * 144U;
	case ZLLM_WTYPE_V4_Q4K:       return (size_t)(k / 2U) + (size_t)(k / 16U);
	case ZLLM_WTYPE_Q5_K:         return (size_t)(k / 256U) * 176U;
	case ZLLM_WTYPE_Q6_K:         return (size_t)(k / 256U) * 210U;
	case ZLLM_WTYPE_IQ4_NL:       return (size_t)(k / 32U) * 18U;
	case ZLLM_WTYPE_IQ4_XS:       return (size_t)(k / 256U) * 136U;
	case ZLLM_WTYPE_TQ1_0:        return (size_t)(k / 256U) * 54U;
	case ZLLM_WTYPE_TQ2_0:        return (size_t)(k / 256U) * 66U;
	case ZLLM_WTYPE_ASMBIN_Q8_V1: return (size_t)k + (size_t)(k / 8U);
	case ZLLM_WTYPE_ASMBIN_Q8_V2: return (size_t)k + (size_t)(k / 16U);
	case ZLLM_WTYPE_ASMBIN_Q4_V4: return (size_t)(k / 2U) + (size_t)(k / 16U);
	case ZLLM_WTYPE_Q1_0:         return (size_t)(k / 128U) * 18U;
	case ZLLM_WTYPE_Q2_0:         return (size_t)(k / 64U) * 18U;
	default:                      return 0U;
	}
}

bool zllm_wtype_from_ggml(uint32_t ggml_type, bool allow_prism_ext, enum zllm_wtype *out_wt)
{
	if (!out_wt) {
		return false;
	}
	switch (ggml_type) {
	case ZLLM_GGML_TYPE_F32:
		*out_wt = ZLLM_WTYPE_F32;
		return true;
	case ZLLM_GGML_TYPE_F16:
		*out_wt = ZLLM_WTYPE_F16;
		return true;
	case ZLLM_GGML_TYPE_Q4_0:
		*out_wt = ZLLM_WTYPE_Q4_0;
		return true;
	case ZLLM_GGML_TYPE_Q8_0:
		*out_wt = ZLLM_WTYPE_Q8_0;
		return true;
	case ZLLM_GGML_TYPE_Q4_K:
		*out_wt = ZLLM_WTYPE_Q4_K;
		return true;
	case ZLLM_GGML_TYPE_Q5_K:
		*out_wt = ZLLM_WTYPE_Q5_K;
		return true;
	case ZLLM_GGML_TYPE_Q6_K:
		*out_wt = ZLLM_WTYPE_Q6_K;
		return true;
	case ZLLM_GGML_TYPE_IQ4_NL:
		*out_wt = ZLLM_WTYPE_IQ4_NL;
		return true;
	case ZLLM_GGML_TYPE_IQ4_XS:
		*out_wt = ZLLM_WTYPE_IQ4_XS;
		return true;
	case ZLLM_GGML_TYPE_BF16:
		*out_wt = ZLLM_WTYPE_BF16;
		return true;
	case ZLLM_GGML_TYPE_TQ1_0:
		*out_wt = ZLLM_WTYPE_TQ1_0;
		return true;
	case ZLLM_GGML_TYPE_TQ2_0:
		*out_wt = ZLLM_WTYPE_TQ2_0;
		return true;
	case ZLLM_GGML_TYPE_Q1_0:
		if (!allow_prism_ext) {
			return false;
		}
		*out_wt = ZLLM_WTYPE_Q1_0;
		return true;
	case ZLLM_GGML_TYPE_Q2_0:
		if (!allow_prism_ext) {
			return false;
		}
		*out_wt = ZLLM_WTYPE_Q2_0;
		return true;
	default:
		return false;
	}
}

static inline void get_scale_min_k4(uint32_t j, const uint8_t *q, uint8_t *sc, uint8_t *mn)
{
	if (j < 4U) {
		*sc = q[j] & 63U;
		*mn = q[j + 4U] & 63U;
	} else {
		*sc = (uint8_t)((q[j + 4U] & 0x0fU) | ((q[j - 4U] >> 6) << 4));
		*mn = (uint8_t)((q[j + 4U] >> 4) | ((q[j] >> 6) << 4));
	}
}

static inline float dot_f32_slice(const float *a, const float *b, uint32_t n)
{
	return zllm_cpu_dot_f32(a, b, n);
}

int zllm_dequant_row_f32(enum zllm_wtype wt, const void *row, float *dst, uint32_t k)
{
	if (!row || !dst) {
		return -EINVAL;
	}
	uint32_t blk = zllm_wtype_block_elems(wt);

	if (blk == 0U || (k % blk) != 0U) {
		return -EINVAL;
	}

	const uint8_t *p = (const uint8_t *)row;

	switch (wt) {
	case ZLLM_WTYPE_F32:
		memcpy(dst, p, (size_t)k * sizeof(float));
		return 0;

	case ZLLM_WTYPE_F16:
		for (uint32_t i = 0U; i < k; ++i) {
			dst[i] = zllm_f16_to_f32(rd_u16_le(p + (size_t)i * 2U));
		}
		return 0;

	case ZLLM_WTYPE_BF16:
		for (uint32_t i = 0U; i < k; ++i) {
			dst[i] = zllm_bf16_to_f32(rd_u16_le(p + (size_t)i * 2U));
		}
		return 0;

	case ZLLM_WTYPE_Q8_0: {
		uint32_t nb = k / 32U;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 34U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const int8_t *qs = (const int8_t *)(bp + 2U);
			float *y = dst + (size_t)b * 32U;

			for (uint32_t j = 0U; j < 32U; ++j) {
				y[j] = d * (float)qs[j];
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_ASMBIN_Q8_V1: {
		const int8_t *qs = (const int8_t *)p;
		const uint8_t *sc = p + k;
		uint32_t nb = k / 32U;

		for (uint32_t b = 0U; b < nb; ++b) {
			float d = rd_f32_le(sc + (size_t)b * 4U);
			float *y = dst + (size_t)b * 32U;
			const int8_t *qb = qs + (size_t)b * 32U;

			for (uint32_t j = 0U; j < 32U; ++j) {
				y[j] = d * (float)qb[j];
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_ASMBIN_Q8_V2: {
		const int8_t *qs = (const int8_t *)p;
		const uint8_t *sc = p + k;
		uint32_t nb = k / 32U;

		for (uint32_t b = 0U; b < nb; ++b) {
			float d = zllm_f16_to_f32(rd_u16_le(sc + (size_t)b * 2U));
			float *y = dst + (size_t)b * 32U;
			const int8_t *qb = qs + (size_t)b * 32U;

			for (uint32_t j = 0U; j < 32U; ++j) {
				y[j] = d * (float)qb[j];
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q4_0: {
		uint32_t nb = k / 32U;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 18U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const uint8_t *qs = bp + 2U;
			float *y = dst + (size_t)b * 32U;

			for (uint32_t j = 0U; j < 16U; ++j) {
				int v0 = (int)(qs[j] & 0x0fU) - 8;
				int v1 = (int)(qs[j] >> 4) - 8;

				y[j] = d * (float)v0;
				y[j + 16U] = d * (float)v1;
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_ASMBIN_Q4_V4: {
		const uint8_t *packed = p;
		const uint8_t *scales = p + (k / 2U);
		uint32_t ng = k / 64U;

		for (uint32_t g = 0U; g < ng; ++g) {
			float d0 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g) * 2U));
			float d1 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g + 1U) * 2U));
			const uint8_t *gp = packed + (size_t)g * 32U;
			float *y = dst + (size_t)g * 64U;

			for (uint32_t j = 0U; j < 32U; ++j) {
				int v0 = (int)(gp[j] & 0x0fU) - 8;
				int v1 = (int)(gp[j] >> 4) - 8;

				y[j] = d0 * (float)v0;
				y[j + 32U] = d1 * (float)v1;
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q4_K: {
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 144U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			float dmin = zllm_f16_to_f32(rd_u16_le(bp + 2U));
			const uint8_t *scales = bp + 4U;
			const uint8_t *qs = bp + 16U;
			float *y = dst + (size_t)sb * 256U;

			for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
				uint8_t sc0, mn0, sc1, mn1;

				get_scale_min_k4(2U * chunk, scales, &sc0, &mn0);
				get_scale_min_k4(2U * chunk + 1U, scales, &sc1, &mn1);
				float d1 = d * (float)sc0;
				float m1 = dmin * (float)mn0;
				float d2 = d * (float)sc1;
				float m2 = dmin * (float)mn1;
				const uint8_t *q = qs + (size_t)chunk * 32U;
				float *yc = y + (size_t)chunk * 64U;

				for (uint32_t l = 0U; l < 32U; ++l) {
					yc[l] = d1 * (float)(q[l] & 0x0fU) - m1;
					yc[l + 32U] = d2 * (float)(q[l] >> 4) - m2;
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_V4_Q4K: {
		/*
		 * llm.asm v4 Q4_K row-split layout:
		 *   [0 .. K/2 - 1]     : nibbles in 64-elem groups (32 B: lo = 64g+j, hi = 64g+32+j)
		 *   [K/2 .. K/2+K/16-1]: (K/256) x 16B headers:
		 *     +0..1  f16 d
		 *     +2..3  f16 dm
		 *     +4..11 8 bytes: lo4 = sc[j] & 15, hi4 = mn[j] & 15
		 *     +12..15 u32 hi: bits 2j..2j+1 = (sc[j]>>4)&3, bits 16+2j..17+2j = (mn[j]>>4)&3
		 */
		const uint8_t *packed = p;
		const uint8_t *hdrs = p + (k / 2U);
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *h = hdrs + (size_t)sb * 16U;
			float d = zllm_f16_to_f32(rd_u16_le(h));
			float dm = zllm_f16_to_f32(rd_u16_le(h + 2U));
			uint32_t hb = rd_u32_le(h + 12U);
			float *y = dst + (size_t)sb * 256U;

			for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
				uint32_t i0 = 2U * chunk;
				uint32_t i1 = i0 + 1U;
				uint32_t sc0 = (uint32_t)(h[4U + i0] & 0x0fU) |
					       (((hb >> (2U * i0)) & 3U) << 4);
				uint32_t mn0 = (uint32_t)(h[4U + i0] >> 4) |
					       (((hb >> (16U + 2U * i0)) & 3U) << 4);
				uint32_t sc1 = (uint32_t)(h[4U + i1] & 0x0fU) |
					       (((hb >> (2U * i1)) & 3U) << 4);
				uint32_t mn1 = (uint32_t)(h[4U + i1] >> 4) |
					       (((hb >> (16U + 2U * i1)) & 3U) << 4);
				float s0 = d * (float)sc0;
				float m0 = dm * (float)mn0;
				float s1 = d * (float)sc1;
				float m1 = dm * (float)mn1;
				const uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;
				float *yc = y + (size_t)chunk * 64U;

				for (uint32_t j = 0U; j < 32U; ++j) {
					yc[j] = s0 * (float)(gp[j] & 0x0fU) - m0;
					yc[j + 32U] = s1 * (float)(gp[j] >> 4) - m1;
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q5_K: {
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 176U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			float dmin = zllm_f16_to_f32(rd_u16_le(bp + 2U));
			const uint8_t *scales = bp + 4U;
			const uint8_t *qh = bp + 16U;
			const uint8_t *qs = bp + 48U;
			float *y = dst + (size_t)sb * 256U;

			for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
				uint8_t sc0, mn0, sc1, mn1;

				get_scale_min_k4(2U * chunk, scales, &sc0, &mn0);
				get_scale_min_k4(2U * chunk + 1U, scales, &sc1, &mn1);
				float d1 = d * (float)sc0;
				float m1 = dmin * (float)mn0;
				float d2 = d * (float)sc1;
				float m2 = dmin * (float)mn1;
				uint8_t u1 = (uint8_t)(1U << (2U * chunk));
				uint8_t u2 = (uint8_t)(1U << (2U * chunk + 1U));
				const uint8_t *ql = qs + (size_t)chunk * 32U;
				float *yc = y + (size_t)chunk * 64U;

				for (uint32_t l = 0U; l < 32U; ++l) {
					uint32_t q0 = (uint32_t)(ql[l] & 0x0fU) +
						      ((qh[l] & u1) ? 16U : 0U);
					uint32_t q1 = (uint32_t)(ql[l] >> 4) +
						      ((qh[l] & u2) ? 16U : 0U);

					yc[l] = d1 * (float)q0 - m1;
					yc[l + 32U] = d2 * (float)q1 - m2;
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q6_K: {
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 210U;
			const uint8_t *ql = bp;
			const uint8_t *qh = bp + 128U;
			const int8_t *sc = (const int8_t *)(bp + 192U);
			float d = zllm_f16_to_f32(rd_u16_le(bp + 208U));
			float *y = dst + (size_t)sb * 256U;

			for (uint32_t half = 0U; half < 2U; ++half) {
				const uint8_t *qlh = ql + (size_t)half * 64U;
				const uint8_t *qhh = qh + (size_t)half * 32U;
				const int8_t *sch = sc + (size_t)half * 8U;
				float *yh = y + (size_t)half * 128U;

				for (uint32_t l = 0U; l < 32U; ++l) {
					uint32_t is = l / 16U;
					int q1 = (int)((qlh[l] & 0x0fU) |
						       (((qhh[l] >> 0) & 3U) << 4)) - 32;
					int q2 = (int)((qlh[l + 32U] & 0x0fU) |
						       (((qhh[l] >> 2) & 3U) << 4)) - 32;
					int q3 = (int)((qlh[l] >> 4) |
						       (((qhh[l] >> 4) & 3U) << 4)) - 32;
					int q4 = (int)((qlh[l + 32U] >> 4) |
						       (((qhh[l] >> 6) & 3U) << 4)) - 32;

					yh[l + 0U] = d * (float)sch[is + 0U] * (float)q1;
					yh[l + 32U] = d * (float)sch[is + 2U] * (float)q2;
					yh[l + 64U] = d * (float)sch[is + 4U] * (float)q3;
					yh[l + 96U] = d * (float)sch[is + 6U] * (float)q4;
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_IQ4_NL: {
		uint32_t nb = k / 32U;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 18U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const uint8_t *qs = bp + 2U;
			float *y = dst + (size_t)b * 32U;

			for (uint32_t j = 0U; j < 16U; ++j) {
				y[j] = d * (float)g_kvalues_iq4nl[qs[j] & 0x0fU];
				y[j + 16U] = d * (float)g_kvalues_iq4nl[qs[j] >> 4];
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_IQ4_XS: {
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 136U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			uint16_t scales_h = rd_u16_le(bp + 2U);
			const uint8_t *scales_l = bp + 4U;
			const uint8_t *qs = bp + 8U;
			float *y = dst + (size_t)sb * 256U;

			for (uint32_t ib = 0U; ib < 8U; ++ib) {
				uint32_t lo = (uint32_t)((scales_l[ib / 2U] >> (4U * (ib & 1U))) & 0x0fU);
				uint32_t hi = (uint32_t)((scales_h >> (2U * ib)) & 3U);
				int ls = (int)(lo | (hi << 4)) - 32;
				float dl = d * (float)ls;
				const uint8_t *qb = qs + (size_t)ib * 16U;
				float *yb = y + (size_t)ib * 32U;

				for (uint32_t j = 0U; j < 16U; ++j) {
					yb[j] = dl * (float)g_kvalues_iq4nl[qb[j] & 0x0fU];
					yb[j + 16U] = dl * (float)g_kvalues_iq4nl[qb[j] >> 4];
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_TQ1_0: {
		tq1_lut_init();
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 54U;
			const uint8_t *qs = bp;
			const uint8_t *qh = bp + 48U;
			float d = zllm_f16_to_f32(rd_u16_le(bp + 52U));
			float *y = dst + (size_t)sb * 256U;
			uint32_t out_idx = 0U;

			/* 32 bytes -> 5 groups of 32 trits (160 elems). */
			for (uint32_t m = 0U; m < 5U; ++m) {
				for (uint32_t n = 0U; n < 32U; ++n) {
					y[out_idx++] = d * (float)g_tq1_lut[qs[n]][m];
				}
			}
			/* 16 bytes -> 5 groups of 16 trits (80 elems). */
			for (uint32_t m = 0U; m < 5U; ++m) {
				for (uint32_t n = 0U; n < 16U; ++n) {
					y[out_idx++] = d * (float)g_tq1_lut[qs[32U + n]][m];
				}
			}
			/* 4 bytes -> 4 groups of 4 trits (16 elems). */
			for (uint32_t m = 0U; m < 4U; ++m) {
				for (uint32_t n = 0U; n < 4U; ++n) {
					y[out_idx++] = d * (float)g_tq1_lut[qh[n]][m];
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_TQ2_0: {
		uint32_t nsb = k / 256U;

		for (uint32_t sb = 0U; sb < nsb; ++sb) {
			const uint8_t *bp = p + (size_t)sb * 66U;
			const uint8_t *qs = bp;
			float d = zllm_f16_to_f32(rd_u16_le(bp + 64U));
			float *y = dst + (size_t)sb * 256U;

			/* GGML TQ2_0: 64 bytes in two 32-byte halves; each byte yields 4 trits spaced by 32. */
			for (uint32_t half = 0U; half < 2U; ++half) {
				const uint8_t *q = qs + (size_t)half * 32U;
				float *yh = y + (size_t)half * 128U;

				for (uint32_t l = 0U; l < 4U; ++l) {
					uint32_t shift = 2U * l;

					for (uint32_t m = 0U; m < 32U; ++m) {
						int t = (int)((q[m] >> shift) & 3U) - 1;

						yh[l * 32U + m] = d * (float)t;
					}
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q1_0: {
		uint32_t nb = k / 128U;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 18U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const uint8_t *bits = bp + 2U;
			float *y = dst + (size_t)b * 128U;

			for (uint32_t byte_i = 0U; byte_i < 16U; ++byte_i) {
				uint8_t mask = bits[byte_i];

				for (uint32_t bit = 0U; bit < 8U; ++bit) {
					y[byte_i * 8U + bit] = ((mask >> bit) & 1U) ? d : -d;
				}
			}
		}
		return 0;
	}

	case ZLLM_WTYPE_Q2_0: {
		uint32_t nb = k / 64U;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 18U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const uint8_t *qs = bp + 2U;
			float *y = dst + (size_t)b * 64U;

			for (uint32_t byte_i = 0U; byte_i < 16U; ++byte_i) {
				uint8_t v = qs[byte_i];

				y[byte_i * 4U + 0U] = d * (float)((int)((v >> 0) & 3U) - 1);
				y[byte_i * 4U + 1U] = d * (float)((int)((v >> 2) & 3U) - 1);
				y[byte_i * 4U + 2U] = d * (float)((int)((v >> 4) & 3U) - 1);
				y[byte_i * 4U + 3U] = d * (float)((int)((v >> 6) & 3U) - 1);
			}
		}
		return 0;
	}

	default:
		return -EINVAL;
	}
}

float zllm_vec_dot_f32(enum zllm_wtype wt, const void *row, const float *x, uint32_t k)
{
	if (!row || !x || k == 0U) {
		return 0.0f;
	}

	const uint8_t *p = (const uint8_t *)row;

	switch (wt) {
	case ZLLM_WTYPE_F32:
		return dot_f32_slice((const float *)p, x, k);

	case ZLLM_WTYPE_F16:
		return zllm_cpu_dot_f16_f32(p, x, k);

	case ZLLM_WTYPE_BF16:
		return zllm_cpu_dot_bf16_f32(p, x, k);

	case ZLLM_WTYPE_Q8_0: {
		uint32_t nb = k / 32U;
		float sum = 0.0f;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 34U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const int8_t *qs = (const int8_t *)(bp + 2U);
			const float *xb = x + (size_t)b * 32U;

			sum += d * zllm_cpu_dot_i8_f32_32(qs, xb);
		}
		return sum;
	}

	case ZLLM_WTYPE_ASMBIN_Q8_V1:
	case ZLLM_WTYPE_ASMBIN_Q8_V2: {
		const int8_t *qs = (const int8_t *)p;
		const uint8_t *sc = p + k;
		bool fp16 = (wt == ZLLM_WTYPE_ASMBIN_Q8_V2);
		uint32_t nb = k / 32U;
		float sum = 0.0f;

		for (uint32_t b = 0U; b < nb; ++b) {
			float d = fp16 ? zllm_f16_to_f32(rd_u16_le(sc + (size_t)b * 2U))
				       : rd_f32_le(sc + (size_t)b * 4U);
			const int8_t *qb = qs + (size_t)b * 32U;
			const float *xb = x + (size_t)b * 32U;

			sum += d * zllm_cpu_dot_i8_f32_32(qb, xb);
		}
		return sum;
	}

	case ZLLM_WTYPE_Q4_0: {
		uint32_t nb = k / 32U;
		float sum = 0.0f;

		for (uint32_t b = 0U; b < nb; ++b) {
			const uint8_t *bp = p + (size_t)b * 18U;
			float d = zllm_f16_to_f32(rd_u16_le(bp));
			const uint8_t *qs = bp + 2U;
			const float *xb = x + (size_t)b * 32U;
			float bsum = 0.0f;

			for (uint32_t j = 0U; j < 16U; ++j) {
				int v0 = (int)(qs[j] & 0x0fU) - 8;
				int v1 = (int)(qs[j] >> 4) - 8;

				bsum += (float)v0 * xb[j] + (float)v1 * xb[j + 16U];
			}
			sum += d * bsum;
		}
		return sum;
	}

	case ZLLM_WTYPE_ASMBIN_Q4_V4: {
		const uint8_t *packed = p;
		const uint8_t *scales = p + (k / 2U);
		uint32_t ng = k / 64U;
		float sum = 0.0f;

		for (uint32_t g = 0U; g < ng; ++g) {
			float d0 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g) * 2U));
			float d1 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g + 1U) * 2U));
			const uint8_t *gp = packed + (size_t)g * 32U;
			const float *xg = x + (size_t)g * 64U;
			float s0 = 0.0f;
			float s1 = 0.0f;

			for (uint32_t j = 0U; j < 32U; ++j) {
				s0 += (float)((int)(gp[j] & 0x0fU) - 8) * xg[j];
				s1 += (float)((int)(gp[j] >> 4) - 8) * xg[j + 32U];
			}
			sum += d0 * s0 + d1 * s1;
		}
		return sum;
	}

	case ZLLM_WTYPE_Q4_K:
	case ZLLM_WTYPE_V4_Q4K:
	case ZLLM_WTYPE_Q5_K:
	case ZLLM_WTYPE_Q6_K:
	case ZLLM_WTYPE_IQ4_NL:
	case ZLLM_WTYPE_IQ4_XS:
	case ZLLM_WTYPE_TQ1_0:
	case ZLLM_WTYPE_TQ2_0:
	case ZLLM_WTYPE_Q1_0:
	case ZLLM_WTYPE_Q2_0: {
		/* Tile dequantize in stack-safe 256-float L1 chunks and NEON dot. */
		float tmp[256];
		uint32_t blk = zllm_wtype_block_elems(wt);
		uint32_t step = (blk <= 256U) ? 256U : blk;

		if (k < step) {
			step = blk;
		}
		size_t step_bytes = zllm_wtype_row_bytes(wt, step);
		float sum = 0.0f;

		for (uint32_t off = 0U; off < k; off += step) {
			uint32_t cur = ((k - off) >= step) ? step : (k - off);

			if (wt == ZLLM_WTYPE_V4_Q4K) {
				/* Row-split V4_Q4K separates nibbles and headers across whole row. */
				const uint8_t *packed = p + (off / 2U);
				const uint8_t *h = p + (k / 2U) + (size_t)(off / 256U) * 16U;
				float d = zllm_f16_to_f32(rd_u16_le(h));
				float dm = zllm_f16_to_f32(rd_u16_le(h + 2U));
				uint32_t hb = rd_u32_le(h + 12U);

				for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
					uint32_t i0 = 2U * chunk;
					uint32_t i1 = i0 + 1U;
					uint32_t sc0 = (uint32_t)(h[4U + i0] & 0x0fU) |
						       (((hb >> (2U * i0)) & 3U) << 4);
					uint32_t mn0 = (uint32_t)(h[4U + i0] >> 4) |
						       (((hb >> (16U + 2U * i0)) & 3U) << 4);
					uint32_t sc1 = (uint32_t)(h[4U + i1] & 0x0fU) |
						       (((hb >> (2U * i1)) & 3U) << 4);
					uint32_t mn1 = (uint32_t)(h[4U + i1] >> 4) |
						       (((hb >> (16U + 2U * i1)) & 3U) << 4);
					float s0 = d * (float)sc0;
					float m0 = dm * (float)mn0;
					float s1 = d * (float)sc1;
					float m1 = dm * (float)mn1;
					const uint8_t *gp = packed + (size_t)chunk * 32U;
					float *yc = tmp + (size_t)chunk * 64U;

					for (uint32_t j = 0U; j < 32U; ++j) {
						yc[j] = s0 * (float)(gp[j] & 0x0fU) - m0;
						yc[j + 32U] = s1 * (float)(gp[j] >> 4) - m1;
					}
				}
				sum += dot_f32_slice(tmp, x + off, 256U);
			} else {
				const uint8_t *bp = p + (size_t)(off / step) * step_bytes;

				(void)zllm_dequant_row_f32(wt, bp, tmp, cur);
				sum += dot_f32_slice(tmp, x + off, cur);
			}
		}
		return sum;
	}

	default:
		return 0.0f;
	}
}

#define ZLLM_GEMV_Q8_MAX_K 16384U

static int8_t g_gemv_xq[ZLLM_GEMV_Q8_MAX_K] __attribute__((aligned(64)));
static float g_gemv_xs[ZLLM_GEMV_Q8_MAX_K / 32U] __attribute__((aligned(64)));
static float g_gemv_xsum[ZLLM_GEMV_Q8_MAX_K / 32U] __attribute__((aligned(64)));
static atomic_bool g_gemv_q8_busy;

struct gemv_par_ctx {
	enum zllm_wtype wt;
	const uint8_t  *wp;
	size_t          row_stride;
	const float    *x;
	const int8_t   *xq;
	const float    *xs;
	const float    *xsum;
	float          *out;
	uint32_t        k;
	bool            add_residual;
	bool            use_q8;
};

static bool wtype_supports_q8_simd(enum zllm_wtype wt, uint32_t k)
{
	switch (wt) {
	case ZLLM_WTYPE_Q8_0:
	case ZLLM_WTYPE_ASMBIN_Q8_V2:
	case ZLLM_WTYPE_ASMBIN_Q8_V1:
	case ZLLM_WTYPE_Q4_0:
		return (k >= 32U) && ((k % 32U) == 0U);
	case ZLLM_WTYPE_ASMBIN_Q4_V4:
		return (k >= 64U) && ((k % 64U) == 0U);
	case ZLLM_WTYPE_Q4_K:
	case ZLLM_WTYPE_V4_Q4K:
	case ZLLM_WTYPE_Q6_K:
	case ZLLM_WTYPE_TQ2_0:
		return (k >= 256U) && ((k % 256U) == 0U);
	default:
		return false;
	}
}

static float gemv_row_dot_q8(enum zllm_wtype wt, const void *row,
			     const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k)
{
	switch (wt) {
	case ZLLM_WTYPE_Q8_0:
		return zllm_cpu_dot_q8_0_q8(row, xq, xs, k);
	case ZLLM_WTYPE_ASMBIN_Q8_V2:
		return zllm_cpu_dot_asmbin_q8_v2_q8(row, xq, xs, k);
	case ZLLM_WTYPE_ASMBIN_Q8_V1:
		return zllm_cpu_dot_asmbin_q8_v1_q8(row, xq, xs, k);
	case ZLLM_WTYPE_Q4_0:
		return zllm_cpu_dot_q4_0_q8(row, xq, xs, k);
	case ZLLM_WTYPE_ASMBIN_Q4_V4:
		return zllm_cpu_dot_asmbin_q4_v4_q8(row, xq, xs, k);
	case ZLLM_WTYPE_Q4_K:
		return zllm_cpu_dot_q4_k_q8(row, xq, xs, xsum, k);
	case ZLLM_WTYPE_V4_Q4K:
		return zllm_cpu_dot_v4_q4k_q8(row, xq, xs, xsum, k);
	case ZLLM_WTYPE_Q6_K:
		return zllm_cpu_dot_q6_k_q8(row, xq, xs, k);
	case ZLLM_WTYPE_TQ2_0:
		return zllm_cpu_dot_tq2_0_q8(row, xq, xs, k);
	default:
		return 0.0f;
	}
}

static float gemv_row_dot_f32_fast(enum zllm_wtype wt, const void *row,
				   const float *x, uint32_t k)
{
	switch (wt) {
	case ZLLM_WTYPE_F32:
		return zllm_cpu_dot_f32((const float *)row, x, k);
	case ZLLM_WTYPE_F16:
		return zllm_cpu_dot_f16_f32(row, x, k);
	case ZLLM_WTYPE_BF16:
		return zllm_cpu_dot_bf16_f32(row, x, k);
	case ZLLM_WTYPE_Q1_0:
		return zllm_cpu_dot_q1_0_f32(row, x, k);
	default:
		return zllm_vec_dot_f32(wt, row, x, k);
	}
}

static void gemv_par_range(void *arg, uint32_t r0, uint32_t r1)
{
	const struct gemv_par_ctx *c = (const struct gemv_par_ctx *)arg;

	if (c->use_q8) {
		for (uint32_t r = r0; r < r1; ++r) {
			float v = gemv_row_dot_q8(c->wt, c->wp + (size_t)r * c->row_stride,
						  c->xq, c->xs, c->xsum, c->k);

			c->out[r] = c->add_residual ? (c->out[r] + v) : v;
		}
	} else {
		for (uint32_t r = r0; r < r1; ++r) {
			float v = gemv_row_dot_f32_fast(c->wt, c->wp + (size_t)r * c->row_stride,
							c->x, c->k);

			c->out[r] = c->add_residual ? (c->out[r] + v) : v;
		}
	}
}

int zllm_gemv_cpu_f32(enum zllm_wtype wt, const void *w, uint32_t n, uint32_t k,
		      size_t row_stride, const float *x, float *out, bool add_residual)
{
	if (!w || !x || !out || n == 0U || k == 0U) {
		return -EINVAL;
	}
	size_t min_stride = zllm_wtype_row_bytes(wt, k);

	if (min_stride == 0U) {
		return -EINVAL;
	}
	if (row_stride == 0U) {
		row_stride = min_stride;
	} else if (row_stride < min_stride) {
		return -EINVAL;
	}

	bool want_q8 = (k <= ZLLM_GEMV_Q8_MAX_K) && wtype_supports_q8_simd(wt, k);
	bool got_q8_buf = false;

	if (want_q8 && !atomic_exchange_explicit(&g_gemv_q8_busy, true, memory_order_acquire)) {
		got_q8_buf = true;
		bool need_xsum = (wt == ZLLM_WTYPE_Q4_K || wt == ZLLM_WTYPE_V4_Q4K);

		zllm_cpu_quantize_q8_32(x, g_gemv_xq, g_gemv_xs,
					need_xsum ? g_gemv_xsum : NULL, k);
	}

	struct gemv_par_ctx ctx = {
		.wt = wt,
		.wp = (const uint8_t *)w,
		.row_stride = row_stride,
		.x = x,
		.xq = got_q8_buf ? g_gemv_xq : NULL,
		.xs = got_q8_buf ? g_gemv_xs : NULL,
		.xsum = got_q8_buf ? g_gemv_xsum : NULL,
		.out = out,
		.k = k,
		.add_residual = add_residual,
		.use_q8 = got_q8_buf,
	};

	uint32_t max_t = ((uint64_t)n * (uint64_t)k >= 16384ULL && n >= 16U) ?
			 tp_get_threads() : 1U;

	llm_parallel_for(n, max_t, gemv_par_range, &ctx);

	if (got_q8_buf) {
		atomic_store_explicit(&g_gemv_q8_busy, false, memory_order_release);
	}
	return 0;
}

int zllm_gemm_cpu_f32(enum zllm_wtype wt, const void *w, uint32_t n, uint32_t k,
		      size_t row_stride, const float *x, uint32_t ldx,
		      float *out, uint32_t ldo, uint32_t m, bool add_residual)
{
	if (!w || !x || !out || m == 0U || n == 0U || k == 0U) {
		return -EINVAL;
	}
	if (ldx < k || ldo < n) {
		return -EINVAL;
	}

	for (uint32_t t = 0U; t < m; ++t) {
		int rc = zllm_gemv_cpu_f32(wt, w, n, k, row_stride,
					   x + (size_t)t * ldx,
					   out + (size_t)t * ldo,
					   add_residual);
		if (rc != 0) {
			return rc;
		}
	}
	return 0;
}

static void fwht_apply_signs(float *buf, const int8_t *signs, uint32_t n)
{
	if (!signs) {
		return;
	}
	for (uint32_t i = 0U; i < n; ++i) {
		if (signs[i] < 0) {
			buf[i] = -buf[i];
		}
	}
}

static void fwht_butterfly_pow2(float *buf, uint32_t n, float norm)
{
	zllm_cpu_fwht_butterfly_f32(buf, n, norm);
}

int zllm_fwht_f32(float *dst, const float *src, const int8_t *signs,
		  uint32_t n, bool inverse)
{
	if (!dst || !src || n < 2U || (n & (n - 1U)) != 0U) {
		return -EINVAL;
	}
	if (dst != src) {
		memcpy(dst, src, (size_t)n * sizeof(float));
	}

	float norm = 1.0f / sqrtf((float)n);

	if (!inverse) {
		fwht_apply_signs(dst, signs, n);
	}
	fwht_butterfly_pow2(dst, n, norm);
	if (inverse) {
		fwht_apply_signs(dst, signs, n);
	}
	return 0;
}

int zllm_fwht_1024_f32(float *dst, const float *src, const int8_t *signs,
		       uint32_t n, bool inverse)
{
	if (!dst || !src || n == 0U || (n % 1024U) != 0U) {
		return -EINVAL;
	}

	for (uint32_t off = 0U; off < n; off += 1024U) {
		float *d = dst + off;
		const float *s = src + off;
		const int8_t *sg = signs ? (signs + off) : NULL;

		if (d != s) {
			memcpy(d, s, 1024U * sizeof(float));
		}
		if (!inverse) {
			fwht_apply_signs(d, sg, 1024U);
		}
		fwht_butterfly_pow2(d, 1024U, 0.03125f);
		if (inverse) {
			fwht_apply_signs(d, sg, 1024U);
		}
	}
	return 0;
}

/* ============================================================================
 * Row quantizers (for NPU packing and in-memory test fixture construction)
 * ============================================================================ */

static int clamp_int(int v, int lo, int hi)
{
	if (v < lo) {
		return lo;
	}
	if (v > hi) {
		return hi;
	}
	return v;
}

static int nearest_int(float v)
{
	return (v >= 0.0f) ? (int)(v + 0.5f) : (int)(v - 0.5f);
}

void zllm_quantize_row_q8_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 32U;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax / 127.0f);
		float d = zllm_f16_to_f32(d16);
		float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
		uint8_t *bp = out + (size_t)b * 34U;

		wr_u16_le(bp, d16);
		int8_t *qs = (int8_t *)(bp + 2U);

		for (uint32_t j = 0U; j < 32U; ++j) {
			qs[j] = (int8_t)clamp_int(nearest_int(xb[j] * id), -127, 127);
		}
	}
}

void zllm_quantize_row_asmbin_q8_v1(const float *src, void *dst, uint32_t k)
{
	int8_t *qs = (int8_t *)dst;
	uint8_t *sc = (uint8_t *)dst + k;
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 32U;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		float d = amax / 127.0f;
		float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

		wr_f32_le(sc + (size_t)b * 4U, d);
		int8_t *qb = qs + (size_t)b * 32U;

		for (uint32_t j = 0U; j < 32U; ++j) {
			qb[j] = (int8_t)clamp_int(nearest_int(xb[j] * id), -127, 127);
		}
	}
}

void zllm_quantize_row_asmbin_q8_v2(const float *src, void *dst, uint32_t k)
{
	int8_t *qs = (int8_t *)dst;
	uint8_t *sc = (uint8_t *)dst + k;
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 32U;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax / 127.0f);
		float d = zllm_f16_to_f32(d16);
		float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

		wr_u16_le(sc + (size_t)b * 2U, d16);
		int8_t *qb = qs + (size_t)b * 32U;

		for (uint32_t j = 0U; j < 32U; ++j) {
			qb[j] = (int8_t)clamp_int(nearest_int(xb[j] * id), -127, 127);
		}
	}
}

void zllm_quantize_row_q4_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 32U;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax / 7.0f);
		float d = zllm_f16_to_f32(d16);
		float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
		uint8_t *bp = out + (size_t)b * 18U;

		wr_u16_le(bp, d16);
		for (uint32_t j = 0U; j < 16U; ++j) {
			uint8_t q0 = (uint8_t)clamp_int(nearest_int(xb[j] * id) + 8, 0, 15);
			uint8_t q1 = (uint8_t)clamp_int(nearest_int(xb[j + 16U] * id) + 8, 0, 15);

			bp[2U + j] = (uint8_t)(q0 | (q1 << 4));
		}
	}
}

void zllm_quantize_row_asmbin_q4_v4(const float *src, void *dst, uint32_t k)
{
	uint8_t *packed = (uint8_t *)dst;
	uint8_t *scales = packed + (k / 2U);
	uint32_t ng = k / 64U;

	for (uint32_t g = 0U; g < ng; ++g) {
		const float *x0 = src + (size_t)g * 64U;
		const float *x1 = x0 + 32U;
		float amax0 = 0.0f;
		float amax1 = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a0 = fabsf(x0[j]);
			float a1 = fabsf(x1[j]);

			if (a0 > amax0) {
				amax0 = a0;
			}
			if (a1 > amax1) {
				amax1 = a1;
			}
		}
		uint16_t d0_16 = zllm_f32_to_f16(amax0 / 7.0f);
		uint16_t d1_16 = zllm_f32_to_f16(amax1 / 7.0f);
		float d0 = zllm_f16_to_f32(d0_16);
		float d1 = zllm_f16_to_f32(d1_16);
		float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
		float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;

		wr_u16_le(scales + (size_t)(2U * g) * 2U, d0_16);
		wr_u16_le(scales + (size_t)(2U * g + 1U) * 2U, d1_16);
		uint8_t *gp = packed + (size_t)g * 32U;

		for (uint32_t j = 0U; j < 32U; ++j) {
			uint8_t q0 = (uint8_t)clamp_int(nearest_int(x0[j] * id0) + 8, 0, 15);
			uint8_t q1 = (uint8_t)clamp_int(nearest_int(x1[j] * id1) + 8, 0, 15);

			gp[j] = (uint8_t)(q0 | (q1 << 4));
		}
	}
}

static void pack_k4_scales(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12])
{
	memset(out, 0, 12U);
	for (uint32_t j = 0U; j < 4U; ++j) {
		out[j] = sc[j] & 63U;
		out[j + 4U] = mn[j] & 63U;
	}
	for (uint32_t j = 4U; j < 8U; ++j) {
		out[j + 4U] = (uint8_t)((sc[j] & 0x0fU) | ((mn[j] & 0x0fU) << 4));
		out[j - 4U] |= (uint8_t)(((sc[j] >> 4) & 3U) << 6);
		out[j] |= (uint8_t)(((mn[j] >> 4) & 3U) << 6);
	}
}

void zllm_quantize_row_q4_k(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float scf[8], mnf[8];
		float max_sc = 0.0f, max_mn = 0.0f;

		for (uint32_t b = 0U; b < 8U; ++b) {
			const float *xb = xsb + (size_t)b * 32U;
			float vmin = 0.0f, vmax = 0.0f;

			for (uint32_t j = 0U; j < 32U; ++j) {
				if (xb[j] < vmin) {
					vmin = xb[j];
				}
				if (xb[j] > vmax) {
					vmax = xb[j];
				}
			}
			mnf[b] = -vmin;
			scf[b] = (vmax - vmin) / 15.0f;
			if (scf[b] > max_sc) {
				max_sc = scf[b];
			}
			if (mnf[b] > max_mn) {
				max_mn = mnf[b];
			}
		}

		uint16_t d16 = zllm_f32_to_f16(max_sc / 63.0f);
		uint16_t dm16 = zllm_f32_to_f16(max_mn / 63.0f);
		float d = zllm_f16_to_f32(d16);
		float dm = zllm_f16_to_f32(dm16);
		uint8_t scq[8], mnq[8];

		for (uint32_t b = 0U; b < 8U; ++b) {
			scq[b] = (uint8_t)clamp_int((d > 0.0f) ? nearest_int(scf[b] / d) : 0, 0, 63);
			mnq[b] = (uint8_t)clamp_int((dm > 0.0f) ? nearest_int(mnf[b] / dm) : 0, 0, 63);
		}

		uint8_t *bp = out + (size_t)sb * 144U;

		wr_u16_le(bp, d16);
		wr_u16_le(bp + 2U, dm16);
		pack_k4_scales(scq, mnq, bp + 4U);
		uint8_t *qs = bp + 16U;

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			float d1 = d * (float)scq[2U * chunk];
			float m1 = dm * (float)mnq[2U * chunk];
			float d2 = d * (float)scq[2U * chunk + 1U];
			float m2 = dm * (float)mnq[2U * chunk + 1U];
			float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
			float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
			const float *xc = xsb + (size_t)chunk * 64U;
			uint8_t *q = qs + (size_t)chunk * 32U;

			for (uint32_t l = 0U; l < 32U; ++l) {
				uint8_t q0 = (uint8_t)clamp_int(nearest_int((xc[l] + m1) * id1), 0, 15);
				uint8_t q1 = (uint8_t)clamp_int(nearest_int((xc[l + 32U] + m2) * id2), 0, 15);

				q[l] = (uint8_t)(q0 | (q1 << 4));
			}
		}
	}
}

void zllm_quantize_row_v4_q4k(const float *src, void *dst, uint32_t k)
{
	uint8_t *packed = (uint8_t *)dst;
	uint8_t *hdrs = packed + (k / 2U);
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float scf[8], mnf[8];
		float max_sc = 0.0f, max_mn = 0.0f;

		for (uint32_t b = 0U; b < 8U; ++b) {
			const float *xb = xsb + (size_t)b * 32U;
			float vmin = 0.0f, vmax = 0.0f;

			for (uint32_t j = 0U; j < 32U; ++j) {
				if (xb[j] < vmin) {
					vmin = xb[j];
				}
				if (xb[j] > vmax) {
					vmax = xb[j];
				}
			}
			mnf[b] = -vmin;
			scf[b] = (vmax - vmin) / 15.0f;
			if (scf[b] > max_sc) {
				max_sc = scf[b];
			}
			if (mnf[b] > max_mn) {
				max_mn = mnf[b];
			}
		}

		uint16_t d16 = zllm_f32_to_f16(max_sc / 63.0f);
		uint16_t dm16 = zllm_f32_to_f16(max_mn / 63.0f);
		float d = zllm_f16_to_f32(d16);
		float dm = zllm_f16_to_f32(dm16);
		uint8_t scq[8], mnq[8];
		uint32_t hi = 0U;
		uint8_t *h = hdrs + (size_t)sb * 16U;

		wr_u16_le(h, d16);
		wr_u16_le(h + 2U, dm16);
		for (uint32_t b = 0U; b < 8U; ++b) {
			scq[b] = (uint8_t)clamp_int((d > 0.0f) ? nearest_int(scf[b] / d) : 0, 0, 63);
			mnq[b] = (uint8_t)clamp_int((dm > 0.0f) ? nearest_int(mnf[b] / dm) : 0, 0, 63);
			h[4U + b] = (uint8_t)((scq[b] & 0x0fU) | ((mnq[b] & 0x0fU) << 4));
			hi |= (((uint32_t)(scq[b] >> 4) & 3U) << (2U * b));
			hi |= (((uint32_t)(mnq[b] >> 4) & 3U) << (16U + 2U * b));
		}
		wr_u32_le(h + 12U, hi);

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			float d1 = d * (float)scq[2U * chunk];
			float m1 = dm * (float)mnq[2U * chunk];
			float d2 = d * (float)scq[2U * chunk + 1U];
			float m2 = dm * (float)mnq[2U * chunk + 1U];
			float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
			float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
			const float *xc = xsb + (size_t)chunk * 64U;
			uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;

			for (uint32_t j = 0U; j < 32U; ++j) {
				uint8_t q0 = (uint8_t)clamp_int(nearest_int((xc[j] + m1) * id1), 0, 15);
				uint8_t q1 = (uint8_t)clamp_int(nearest_int((xc[j + 32U] + m2) * id2), 0, 15);

				gp[j] = (uint8_t)(q0 | (q1 << 4));
			}
		}
	}
}

void zllm_quantize_row_q5_k(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float scf[8], mnf[8];
		float max_sc = 0.0f, max_mn = 0.0f;

		for (uint32_t b = 0U; b < 8U; ++b) {
			const float *xb = xsb + (size_t)b * 32U;
			float vmin = 0.0f, vmax = 0.0f;

			for (uint32_t j = 0U; j < 32U; ++j) {
				if (xb[j] < vmin) {
					vmin = xb[j];
				}
				if (xb[j] > vmax) {
					vmax = xb[j];
				}
			}
			mnf[b] = -vmin;
			scf[b] = (vmax - vmin) / 31.0f;
			if (scf[b] > max_sc) {
				max_sc = scf[b];
			}
			if (mnf[b] > max_mn) {
				max_mn = mnf[b];
			}
		}

		uint16_t d16 = zllm_f32_to_f16(max_sc / 63.0f);
		uint16_t dm16 = zllm_f32_to_f16(max_mn / 63.0f);
		float d = zllm_f16_to_f32(d16);
		float dm = zllm_f16_to_f32(dm16);
		uint8_t scq[8], mnq[8];

		for (uint32_t b = 0U; b < 8U; ++b) {
			scq[b] = (uint8_t)clamp_int((d > 0.0f) ? nearest_int(scf[b] / d) : 0, 0, 63);
			mnq[b] = (uint8_t)clamp_int((dm > 0.0f) ? nearest_int(mnf[b] / dm) : 0, 0, 63);
		}

		uint8_t *bp = out + (size_t)sb * 176U;

		wr_u16_le(bp, d16);
		wr_u16_le(bp + 2U, dm16);
		pack_k4_scales(scq, mnq, bp + 4U);
		uint8_t *qh = bp + 16U;
		uint8_t *qs = bp + 48U;

		memset(qh, 0, 32U);
		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			float d1 = d * (float)scq[2U * chunk];
			float m1 = dm * (float)mnq[2U * chunk];
			float d2 = d * (float)scq[2U * chunk + 1U];
			float m2 = dm * (float)mnq[2U * chunk + 1U];
			float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
			float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
			uint8_t u1 = (uint8_t)(1U << (2U * chunk));
			uint8_t u2 = (uint8_t)(1U << (2U * chunk + 1U));
			const float *xc = xsb + (size_t)chunk * 64U;
			uint8_t *ql = qs + (size_t)chunk * 32U;

			for (uint32_t l = 0U; l < 32U; ++l) {
				uint32_t q0 = (uint32_t)clamp_int(nearest_int((xc[l] + m1) * id1), 0, 31);
				uint32_t q1 = (uint32_t)clamp_int(nearest_int((xc[l + 32U] + m2) * id2), 0, 31);

				ql[l] = (uint8_t)((q0 & 0x0fU) | ((q1 & 0x0fU) << 4));
				if (q0 & 16U) {
					qh[l] |= u1;
				}
				if (q1 & 16U) {
					qh[l] |= u2;
				}
			}
		}
	}
}

void zllm_quantize_row_q6_k(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float block_sc[16];
		float max_sc = 0.0f;

		for (uint32_t ib = 0U; ib < 16U; ++ib) {
			const float *xb = xsb + (size_t)ib * 16U;
			float amax = 0.0f;

			for (uint32_t j = 0U; j < 16U; ++j) {
				float a = fabsf(xb[j]);

				if (a > amax) {
					amax = a;
				}
			}
			block_sc[ib] = amax / 31.0f;
			if (block_sc[ib] > max_sc) {
				max_sc = block_sc[ib];
			}
		}

		uint16_t d16 = zllm_f32_to_f16(max_sc / 127.0f);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)sb * 210U;
		uint8_t *ql = bp;
		uint8_t *qh = bp + 128U;
		int8_t *sc = (int8_t *)(bp + 192U);

		memset(bp, 0, 210U);
		wr_u16_le(bp + 208U, d16);
		for (uint32_t ib = 0U; ib < 16U; ++ib) {
			sc[ib] = (int8_t)clamp_int((d > 0.0f) ? nearest_int(block_sc[ib] / d) : 0, -127, 127);
		}

		for (uint32_t half = 0U; half < 2U; ++half) {
			uint8_t *qlh = ql + (size_t)half * 64U;
			uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			const float *xh = xsb + (size_t)half * 128U;

			for (uint32_t l = 0U; l < 32U; ++l) {
				uint32_t is = l / 16U;
				float s0 = d * (float)sch[is + 0U];
				float s1 = d * (float)sch[is + 2U];
				float s2 = d * (float)sch[is + 4U];
				float s3 = d * (float)sch[is + 6U];
				uint32_t q1 = (uint32_t)clamp_int((s0 != 0.0f) ? nearest_int(xh[l + 0U] / s0) + 32 : 32, 0, 63);
				uint32_t q2 = (uint32_t)clamp_int((s1 != 0.0f) ? nearest_int(xh[l + 32U] / s1) + 32 : 32, 0, 63);
				uint32_t q3 = (uint32_t)clamp_int((s2 != 0.0f) ? nearest_int(xh[l + 64U] / s2) + 32 : 32, 0, 63);
				uint32_t q4 = (uint32_t)clamp_int((s3 != 0.0f) ? nearest_int(xh[l + 96U] / s3) + 32 : 32, 0, 63);

				qlh[l] = (uint8_t)((q1 & 0x0fU) | ((q3 & 0x0fU) << 4));
				qlh[l + 32U] = (uint8_t)((q2 & 0x0fU) | ((q4 & 0x0fU) << 4));
				qhh[l] = (uint8_t)(((q1 >> 4) & 3U) |
						   (((q2 >> 4) & 3U) << 2) |
						   (((q3 >> 4) & 3U) << 4) |
						   (((q4 >> 4) & 3U) << 6));
			}
		}
	}
}

static uint8_t best_iq4nl_idx(float val, float scale)
{
	uint8_t best = 0U;
	float best_err = 1e30f;

	for (uint8_t i = 0U; i < 16U; ++i) {
		float diff = val - scale * (float)g_kvalues_iq4nl[i];
		float err = diff * diff;

		if (err < best_err) {
			best_err = err;
			best = i;
		}
	}
	return best;
}

void zllm_quantize_row_iq4_nl(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 32U;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax / 127.0f);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)b * 18U;

		wr_u16_le(bp, d16);
		for (uint32_t j = 0U; j < 16U; ++j) {
			uint8_t i0 = (d > 0.0f) ? best_iq4nl_idx(xb[j], d) : 7U;
			uint8_t i1 = (d > 0.0f) ? best_iq4nl_idx(xb[j + 16U], d) : 7U;

			bp[2U + j] = (uint8_t)(i0 | (i1 << 4));
		}
	}
}

void zllm_quantize_row_iq4_xs(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float bsc[8];
		float max_sc = 0.0f;

		for (uint32_t ib = 0U; ib < 8U; ++ib) {
			const float *xb = xsb + (size_t)ib * 32U;
			float amax = 0.0f;

			for (uint32_t j = 0U; j < 32U; ++j) {
				float a = fabsf(xb[j]);

				if (a > amax) {
					amax = a;
				}
			}
			bsc[ib] = amax / 127.0f;
			if (bsc[ib] > max_sc) {
				max_sc = bsc[ib];
			}
		}

		uint16_t d16 = zllm_f32_to_f16(max_sc / 31.0f);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)sb * 136U;
		uint16_t scales_h = 0U;
		uint8_t scales_l[4] = { 0, 0, 0, 0 };
		uint8_t *qs = bp + 8U;

		wr_u16_le(bp, d16);
		for (uint32_t ib = 0U; ib < 8U; ++ib) {
			int ls = clamp_int((d > 0.0f) ? nearest_int(bsc[ib] / d) : 0, -32, 31);
			uint32_t u = (uint32_t)(ls + 32);

			scales_l[ib / 2U] |= (uint8_t)((u & 0x0fU) << (4U * (ib & 1U)));
			scales_h |= (uint16_t)(((u >> 4) & 3U) << (2U * ib));
			float dl = d * (float)ls;
			const float *xb = xsb + (size_t)ib * 32U;
			uint8_t *qb = qs + (size_t)ib * 16U;

			for (uint32_t j = 0U; j < 16U; ++j) {
				uint8_t i0 = (dl != 0.0f) ? best_iq4nl_idx(xb[j], dl) : 7U;
				uint8_t i1 = (dl != 0.0f) ? best_iq4nl_idx(xb[j + 16U], dl) : 7U;

				qb[j] = (uint8_t)(i0 | (i1 << 4));
			}
		}
		wr_u16_le(bp + 2U, scales_h);
		memcpy(bp + 4U, scales_l, 4U);
	}
}

static int8_t quant_trit(float x, float d)
{
	if (d <= 0.0f) {
		return 0;
	}
	float r = x / d;

	if (r > 0.5f) {
		return 1;
	}
	if (r < -0.5f) {
		return -1;
	}
	return 0;
}

void zllm_quantize_row_tq1_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float amax = 0.0f;

		for (uint32_t i = 0U; i < 256U; ++i) {
			float a = fabsf(xsb[i]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)sb * 54U;
		uint8_t *qs = bp;
		uint8_t *qh = bp + 48U;

		wr_u16_le(bp + 52U, d16);
		for (uint32_t n = 0U; n < 32U; ++n) {
			int8_t trits[5];

			for (uint32_t m = 0U; m < 5U; ++m) {
				trits[m] = quant_trit(xsb[m * 32U + n], d);
			}
			qs[n] = zllm_tq1_encode_5trits(trits);
		}
		for (uint32_t n = 0U; n < 16U; ++n) {
			int8_t trits[5];

			for (uint32_t m = 0U; m < 5U; ++m) {
				trits[m] = quant_trit(xsb[160U + m * 16U + n], d);
			}
			qs[32U + n] = zllm_tq1_encode_5trits(trits);
		}
		for (uint32_t n = 0U; n < 4U; ++n) {
			int8_t trits[5];

			for (uint32_t m = 0U; m < 4U; ++m) {
				trits[m] = quant_trit(xsb[240U + m * 4U + n], d);
			}
			trits[4] = 0;
			qh[n] = zllm_tq1_encode_5trits(trits);
		}
	}
}

void zllm_quantize_row_tq2_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nsb = k / 256U;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const float *xsb = src + (size_t)sb * 256U;
		float amax = 0.0f;

		for (uint32_t i = 0U; i < 256U; ++i) {
			float a = fabsf(xsb[i]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)sb * 66U;

		wr_u16_le(bp + 64U, d16);
		for (uint32_t half = 0U; half < 2U; ++half) {
			const float *xh = xsb + (size_t)half * 128U;
			uint8_t *q = bp + (size_t)half * 32U;

			for (uint32_t m = 0U; m < 32U; ++m) {
				uint8_t byte = 0U;

				for (uint32_t l = 0U; l < 4U; ++l) {
					uint8_t code = (uint8_t)(quant_trit(xh[l * 32U + m], d) + 1);

					byte |= (uint8_t)(code << (2U * l));
				}
				q[m] = byte;
			}
		}
	}
}

void zllm_quantize_row_q1_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nb = k / 128U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 128U;
		float sum_abs = 0.0f;

		for (uint32_t i = 0U; i < 128U; ++i) {
			sum_abs += fabsf(xb[i]);
		}
		uint16_t d16 = zllm_f32_to_f16(sum_abs / 128.0f);
		uint8_t *bp = out + (size_t)b * 18U;

		wr_u16_le(bp, d16);
		uint8_t *bits = bp + 2U;

		memset(bits, 0, 16U);
		for (uint32_t i = 0U; i < 128U; ++i) {
			if (xb[i] >= 0.0f) {
				bits[i / 8U] |= (uint8_t)(1U << (i & 7U));
			}
		}
	}
}

void zllm_quantize_row_q2_0(const float *src, void *dst, uint32_t k)
{
	uint8_t *out = (uint8_t *)dst;
	uint32_t nb = k / 64U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = src + (size_t)b * 64U;
		float amax = 0.0f;

		for (uint32_t i = 0U; i < 64U; ++i) {
			float a = fabsf(xb[i]);

			if (a > amax) {
				amax = a;
			}
		}
		uint16_t d16 = zllm_f32_to_f16(amax);
		float d = zllm_f16_to_f32(d16);
		uint8_t *bp = out + (size_t)b * 18U;

		wr_u16_le(bp, d16);
		uint8_t *qs = bp + 2U;

		for (uint32_t byte_i = 0U; byte_i < 16U; ++byte_i) {
			uint8_t v = 0U;

			for (uint32_t j = 0U; j < 4U; ++j) {
				float x = xb[byte_i * 4U + j];
				int q = (d > 0.0f) ? clamp_int(nearest_int(x / d), -1, 2) : 0;

				v |= (uint8_t)((uint8_t)(q + 1) << (2U * j));
			}
			qs[byte_i] = v;
		}
	}
}
