/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "w4.h"
#include <arm_neon.h>
#include <string.h>

/* Multiply by a Q15 reciprocal and round to a signed nibble. */
static inline int8x16_t round_q4(int8x16_t x, int16_t multiplier)
{
	int16x8_t a = vqrdmulhq_n_s16(vmovl_s8(vget_low_s8(x)), multiplier);
	int16x8_t b = vqrdmulhq_n_s16(vmovl_high_s8(x), multiplier);
	int8x16_t q = vcombine_s8(vqmovn_s16(a), vqmovn_s16(b));

	return vmaxq_s8(vdupq_n_s8(-8), vminq_s8(vdupq_n_s8(7), q));
}

static inline int dot32(int8x16_t x0, int8x16_t x1, int8x16_t y0, int8x16_t y1)
{
	int32x4_t d = vdotq_s32(vdupq_n_s32(0), x0, y0);

	return vaddvq_s32(vdotq_s32(d, x1, y1));
}

static inline uint8x16_t pack_block(const uint8_t *row, uint64_t k, uint64_t block,
				    uint8_t *scale)
{
	const int8_t *w = (const int8_t *)row + block * 32;
	int8x16_t x0 = vld1q_s8(w);
	int8x16_t x1 = vld1q_s8(w + 16);
	int hi = vmaxvq_s8(vmaxq_s8(x0, x1));
	int lo = vminvq_s8(vminq_s8(x0, x1));
	int peak = hi > -lo ? hi : -lo;
	__fp16 d8, best_scale = 0;
	uint8x16_t best = vdupq_n_u8(0);
	double best_gain = 0;

	memcpy(&d8, row + k + block * 2, sizeof(d8));
	/* Map the larger extreme toward -8. Try peak codes 7 through 9 in half
	 * steps, including the unclipped 8. Fit each scale by least squares and
	 * compare the actual reduction in squared error after rounding to FP16.
	 */
	for (int step = 14; step <= 18 && peak; ++step) {
		int mag = (step * 16384 + peak / 2) / peak;

		if (mag > 32767) {
			mag = 32767;
		}
		int16_t inv = hi > -lo ? -mag : mag;
		int8x16_t q0 = round_q4(x0, inv);
		int8x16_t q1 = round_q4(x1, inv);
		int qq = dot32(q0, q1, q0, q1);
		int qx = dot32(q0, q1, x0, x1);
		__fp16 d4 = (float)d8 * ((float)qx / (float)qq);
		double gain = (double)d4 * (2.0 * (double)d8 * qx - (double)d4 * qq);

		if (gain > best_gain) {
			best_gain = gain;
			best_scale = d4;
			best = vsliq_n_u8(vreinterpretq_u8_s8(q0), vreinterpretq_u8_s8(q1), 4);
		}
		if (mag == 32767) {
			break;
		}
	}
	memcpy(scale, &best_scale, sizeof(best_scale));
	return best;
}

void w4_pack(uint8_t *dst, const uint8_t *src, uint64_t m, uint64_t k, uint32_t tid, uint32_t nt)
{
	uint64_t stride = k + k / 16;
	uint64_t begin = m / 4 * tid / nt;
	uint64_t end = m / 4 * (tid + 1) / nt;

	for (uint64_t tile = begin; tile < end; ++tile) {
		const uint8_t *rows = src + tile * 4 * stride;
		uint8_t *p = dst + tile * 4 * w4_stride(k);
		uint8_t *scales = p + 2 * k;

		for (uint64_t b = 0; b < k / 32; ++b) {
			/* Interleave four-byte lanes across rows for indexed SDOT. */
			uint32x4x4_t group;

			for (int i = 0; i < 4; ++i) {
				group.val[i] = vreinterpretq_u32_u8(
					pack_block(rows + i * stride, k, b, scales + 2 * i));
			}
			vst4q_u32((uint32_t *)p, group);
			p += 64;
			scales += 8;
		}
	}
}

/* Shift both nibbles into the signed high half. The conversion to float
 * removes the factor of 16, so both signs need only one instruction each.
 */
static inline float32x4_t block_dot(const uint8_t *w, int8x16_t a, int8x16_t b)
{
	uint8x16_t mask = vdupq_n_u8(0xf0);
	int32x4_t lo = vdupq_n_s32(0);
	int32x4_t hi = vdupq_n_s32(0);

#define DOT_LANE(lane) do { \
	uint8x16_t v = vld1q_u8(w + 16 * (lane)); \
	lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(vshlq_n_u8(v, 4)), a, lane); \
	hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(vandq_u8(v, mask)), b, lane); \
} while (0)
	DOT_LANE(0);
	DOT_LANE(1);
	DOT_LANE(2);
	DOT_LANE(3);
#undef DOT_LANE
	return vcvtq_n_f32_s32(vaddq_s32(lo, hi), 4);
}

void w4_matmul(const void *packed, const int8_t *xq, const float *xs, float *out,
	       uint64_t k, uint64_t r0, uint64_t r1)
{
	for (uint64_t r = r0; r < r1; r += 4) {
		const uint8_t *w = (const uint8_t *)packed + r * w4_stride(k);
		const uint8_t *scales = w + 2 * k;
		float32x4_t sum = vdupq_n_f32(0);

		for (uint64_t i = 0; i < k / 32; ++i) {
			float16x4_t d;

			memcpy(&d, scales + i * 8, sizeof(d));
			float32x4_t scale = vmulq_n_f32(vcvt_f32_f16(d), xs[i]);
			float32x4_t dots = block_dot(w + i * 64, vld1q_s8(xq + i * 32),
						  vld1q_s8(xq + i * 32 + 16));

			sum = vfmaq_f32(sum, dots, scale);
		}
		vst1q_f32(out + r, sum);
	}
}
