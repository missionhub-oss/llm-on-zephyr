/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "llm_engine.h"

static inline float fp16_to_f32_portable(uint16_t h)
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

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float rd_f32_le(const uint8_t *p)
{
	float v;

	memcpy(&v, p, sizeof(v));
	return v;
}

void quantize_x_q8_0_arm64(const float *x, int8_t *xq, float *xs, uint64_t K)
{
	uint64_t nb = K / 32ULL;

	for (uint64_t b = 0ULL; b < nb; ++b) {
		const float *xb = x + b * 32ULL;
		int8_t *qb = xq + b * 32ULL;
		float amax = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float a = fabsf(xb[j]);

			if (a > amax) {
				amax = a;
			}
		}
		float d = amax / 127.0f;
		float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

		xs[b] = d;
		for (uint32_t j = 0U; j < 32U; ++j) {
			float s = xb[j] * id;
			int q = (int)(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));

			if (q < -127) {
				q = -127;
			} else if (q > 127) {
				q = 127;
			}
			qb[j] = (int8_t)q;
		}
	}
}

void dequant_row_q8_0_arm64(const void *row_ptr, float *out, uint64_t K, uint32_t is_fp16)
{
	const int8_t *qs = (const int8_t *)row_ptr;
	const uint8_t *sc = (const uint8_t *)row_ptr + K;
	uint64_t nb = K / 32ULL;

	for (uint64_t b = 0ULL; b < nb; ++b) {
		float d = is_fp16 ? fp16_to_f32_portable(rd_u16_le(sc + b * 2ULL))
				  : rd_f32_le(sc + b * 4ULL);
		const int8_t *qb = qs + b * 32ULL;
		float *ob = out + b * 32ULL;

		for (uint32_t j = 0U; j < 32U; ++j) {
			ob[j] = (float)qb[j] * d;
		}
	}
}

void matmul_q8_0_v2_range_arm64(const void *W, const int8_t *xq, const float *xs,
				float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t nb = K / 32ULL;
	const uint64_t stride = K + nb * 2ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; ++r) {
		const int8_t *qs = (const int8_t *)(base + r * stride);
		const uint8_t *sc = base + r * stride + K;
		float acc = 0.0f;

		for (uint64_t b = 0ULL; b < nb; ++b) {
			const int8_t *wq = qs + b * 32ULL;
			const int8_t *aq = xq + b * 32ULL;
			int32_t isum = 0;

			for (uint32_t j = 0U; j < 32U; ++j) {
				isum += (int32_t)wq[j] * (int32_t)aq[j];
			}
			float wd = fp16_to_f32_portable(rd_u16_le(sc + b * 2ULL));

			acc += (float)isum * (wd * xs[b]);
		}
		out[r] = acc;
	}
}

void matmul_q8_0_v1_range_arm64(const void *W, const int8_t *xq, const float *xs,
				float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t nb = K / 32ULL;
	const uint64_t stride = K + nb * 4ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; ++r) {
		const int8_t *qs = (const int8_t *)(base + r * stride);
		const uint8_t *sc = base + r * stride + K;
		float acc = 0.0f;

		for (uint64_t b = 0ULL; b < nb; ++b) {
			const int8_t *wq = qs + b * 32ULL;
			const int8_t *aq = xq + b * 32ULL;
			int32_t isum = 0;

			for (uint32_t j = 0U; j < 32U; ++j) {
				isum += (int32_t)wq[j] * (int32_t)aq[j];
			}
			float wd = rd_f32_le(sc + b * 4ULL);

			acc += (float)isum * (wd * xs[b]);
		}
		out[r] = acc;
	}
}

void matmul_q8_0_v2_packed_arm64(const void *W, const int8_t *xq, const float *xs,
				 float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t stride = K + (K / 16ULL);
	const uint64_t quads = K / 128ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; r += 4ULL) {
		const uint8_t *tile = base + r * stride;
		float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

		for (uint64_t q = 0ULL; q < quads; ++q) {
			const uint8_t *qp = tile + q * 544ULL;
			const uint8_t *sp = qp + 512ULL;

			for (uint64_t blk = 0ULL; blk < 4ULL; ++blk) {
				const int8_t *ax = xq + q * 128ULL + blk * 32ULL;
				const float xd = xs[q * 4ULL + blk];
				int32_t isum[4] = { 0, 0, 0, 0 };

				for (uint64_t half = 0ULL; half < 2ULL; ++half) {
					const int8_t *hp = (const int8_t *)(qp + blk * 128ULL +
									    half * 64ULL);
					const int8_t *ah = ax + half * 16ULL;

					for (uint32_t g4 = 0U; g4 < 4U; ++g4) {
						const int8_t *ag = ah + g4 * 4U;
						const int8_t *wg = hp + g4 * 16U;

						for (uint32_t row = 0U; row < 4U; ++row) {
							const int8_t *wr = wg + row * 4U;

							isum[row] += (int32_t)wr[0] * (int32_t)ag[0] +
								     (int32_t)wr[1] * (int32_t)ag[1] +
								     (int32_t)wr[2] * (int32_t)ag[2] +
								     (int32_t)wr[3] * (int32_t)ag[3];
						}
					}
				}
				for (uint32_t row = 0U; row < 4U; ++row) {
					float wd = fp16_to_f32_portable(
						rd_u16_le(sp + blk * 8ULL + row * 2ULL));
					acc[row] += (float)isum[row] * (wd * xd);
				}
			}
		}
		for (uint32_t row = 0U; row < 4U && (r + row) < r1; ++row) {
			out[r + row] = acc[row];
		}
	}
}

void matmul_q8_0_packed_b4_arm64(const void *W, const int8_t *xq, const float *xs4,
				 float *out, uint64_t K, uint64_t r0, uint64_t r1, uint64_t ldo)
{
	const uint64_t stride = K + (K / 16ULL);
	const uint64_t quads = K / 128ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; r += 4ULL) {
		const uint8_t *tile = base + r * stride;
		float acc[4][4];

		memset(acc, 0, sizeof(acc));
		for (uint64_t q = 0ULL; q < quads; ++q) {
			const uint8_t *qp = tile + q * 544ULL;
			const uint8_t *sp = qp + 512ULL;

			for (uint64_t blk = 0ULL; blk < 4ULL; ++blk) {
				const float *xd = xs4 + (q * 4ULL + blk) * 4ULL;
				float wd[4];

				for (uint32_t row = 0U; row < 4U; ++row) {
					wd[row] = fp16_to_f32_portable(
						rd_u16_le(sp + blk * 8ULL + row * 2ULL));
				}

				for (uint32_t t = 0U; t < 4U; ++t) {
					const int8_t *ax = xq + (uint64_t)t * K +
							   q * 128ULL + blk * 32ULL;
					int32_t isum[4] = { 0, 0, 0, 0 };

					for (uint64_t half = 0ULL; half < 2ULL; ++half) {
						const int8_t *hp =
							(const int8_t *)(qp + blk * 128ULL +
									 half * 64ULL);
						const int8_t *ah = ax + half * 16ULL;

						for (uint32_t g4 = 0U; g4 < 4U; ++g4) {
							const int8_t *ag = ah + g4 * 4U;
							const int8_t *wg = hp + g4 * 16U;

							for (uint32_t row = 0U; row < 4U; ++row) {
								const int8_t *wr = wg + row * 4U;

								isum[row] += (int32_t)wr[0] * (int32_t)ag[0] +
									     (int32_t)wr[1] * (int32_t)ag[1] +
									     (int32_t)wr[2] * (int32_t)ag[2] +
									     (int32_t)wr[3] * (int32_t)ag[3];
							}
						}
					}
					for (uint32_t row = 0U; row < 4U; ++row) {
						acc[t][row] += (float)isum[row] * (wd[row] * xd[t]);
					}
				}
			}
		}
		for (uint32_t t = 0U; t < 4U; ++t) {
			for (uint32_t row = 0U; row < 4U && (r + row) < r1; ++row) {
				out[(uint64_t)t * ldo + r + row] = acc[t][row];
			}
		}
	}
}

float dot_f32_arm64(const float *a, const float *b, uint64_t n)
{
	float sum = 0.0f;

	for (uint64_t i = 0ULL; i < n; ++i) {
		sum += a[i] * b[i];
	}
	return sum;
}

void saxpy_f32_arm64(float *dst, const float *src, uint64_t n, float alpha)
{
	for (uint64_t i = 0ULL; i < n; ++i) {
		dst[i] += alpha * src[i];
	}
}

void attention_values_128_arm64(float *out, const float *values, const float *scores,
				uint64_t count)
{
	memset(out, 0, 128U * sizeof(float));
	for (uint64_t t = 0ULL; t < count; ++t) {
		float s = scores[t];
		const float *v = values + t * 128ULL;

		for (uint32_t i = 0U; i < 128U; ++i) {
			out[i] += s * v[i];
		}
	}
}

void vec_add_arm64(float *dst, const float *src, uint64_t n)
{
	for (uint64_t i = 0ULL; i < n; ++i) {
		dst[i] += src[i];
	}
}

void rmsnorm_arm64(float *out, const float *x, const float *w, uint64_t n, float eps)
{
	float ss = 0.0f;

	for (uint64_t i = 0ULL; i < n; ++i) {
		ss += x[i] * x[i];
	}
	float inv = 1.0f / sqrtf(ss / (float)n + eps);

	for (uint64_t i = 0ULL; i < n; ++i) {
		out[i] = x[i] * inv * w[i];
	}
}

void rmsnorm_add_arm64(float *out, float *x, const float *w, uint64_t n,
		       const float *residual, float eps)
{
	float ss = 0.0f;

	for (uint64_t i = 0ULL; i < n; ++i) {
		float v = x[i] + residual[i];

		x[i] = v;
		ss += v * v;
	}
	float inv = 1.0f / sqrtf(ss / (float)n + eps);

	for (uint64_t i = 0ULL; i < n; ++i) {
		out[i] = x[i] * inv * w[i];
	}
}
