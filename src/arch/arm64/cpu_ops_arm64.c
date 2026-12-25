/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cpu_ops.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

#include "llm_engine.h"
#include "zllm_quant.h"

static int g_arm64_dp_state; /* 0 = untested, 1 = has dotprod, -1 = baseline neon */

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float arm64_f16_le(const uint8_t *p)
{
	__fp16 h;

	memcpy(&h, p, sizeof(h));
	return (float)h;
}

static inline uint32_t rd_u32_le(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void unpack_k4_scale_min(uint32_t j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
	if (j < 4U) {
		*d = q[j] & 63U;
		*m = q[j + 4U] & 63U;
	} else {
		*d = (uint8_t)((q[j + 4U] & 0x0fU) | ((q[j - 4U] >> 6) << 4));
		*m = (uint8_t)((q[j + 4U] >> 4) | ((q[j] >> 6) << 4));
	}
}

uint32_t zllm_cpu_dotprod_level(void)
{
	uint64_t isar0 = 0ULL;

	__asm__ volatile("mrs %0, id_aa64isar0_el1" : "=r"(isar0));
	return (uint32_t)((isar0 >> 44) & 0xFU);
}

static inline bool arm64_has_dotprod(void)
{
	if (g_arm64_dp_state == 0) {
		g_arm64_dp_state = (zllm_cpu_dotprod_level() >= 1U) ? 1 : -1;
	}
	return g_arm64_dp_state > 0;
}

const char *zllm_cpu_backend_name(void)
{
	return arm64_has_dotprod() ? "ARM64 NEON+SDOT" : "ARM64 NEON";
}

uint64_t zllm_cpu_fetch_add_u64(uint64_t *ptr, uint64_t val)
{
	return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
}

void zllm_cpu_signal_event(void)
{
	__asm__ volatile("dsb ishst\nsev\n" ::: "memory");
}

void zllm_cpu_wait_backoff(uint32_t *spins, uint32_t spin_limit)
{
	if (++(*spins) > spin_limit) {
		__asm__ volatile("wfe" ::: "memory");
	} else {
		__asm__ volatile("" ::: "memory");
	}
}

void zllm_cpu_prefetch_l2(const void *addr)
{
	__asm__ volatile("prfm pldl2keep, [%0]" :: "r"(addr));
}

void zllm_cpu_rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
			 uint32_t n_heads, uint32_t head_dim)
{
	uint32_t half = head_dim / 2U;

	for (uint32_t h = 0U; h < n_heads; ++h) {
		float *v0 = vecs + (size_t)h * head_dim;
		float *v1 = v0 + half;
		uint32_t i = 0U;

		for (; i + 4U <= half; i += 4U) {
			float32x4_t x0 = vld1q_f32(v0 + i);
			float32x4_t x1 = vld1q_f32(v1 + i);
			float32x4_t c = vld1q_f32(cos_tab + i);
			float32x4_t s = vld1q_f32(sin_tab + i);
			float32x4_t y0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
			float32x4_t y1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);

			vst1q_f32(v0 + i, y0);
			vst1q_f32(v1 + i, y1);
		}
		for (; i < half; ++i) {
			float x0 = v0[i];
			float x1 = v1[i];
			float c = cos_tab[i];
			float s = sin_tab[i];

			v0[i] = x0 * c - x1 * s;
			v1[i] = x1 * c + x0 * s;
		}
	}
}

static inline float32x4_t fast_expf_neon(float32x4_t x)
{
	const float32x4_t v_min = vdupq_n_f32(-88.0f);
	const float32x4_t v_max = vdupq_n_f32(88.0f);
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

void zllm_cpu_softmax_inplace(float *x, uint32_t n)
{
	float maxv = x[0];

	for (uint32_t i = 1U; i < n; ++i) {
		if (x[i] > maxv) {
			maxv = x[i];
		}
	}

	float32x4_t vmax = vdupq_n_f32(maxv);
	float32x4_t vsum = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		float32x4_t e = fast_expf_neon(vsubq_f32(vld1q_f32(x + i), vmax));

		vst1q_f32(x + i, e);
		vsum = vaddq_f32(vsum, e);
	}
	float sum = vaddvq_f32(vsum);

	for (; i < n; ++i) {
		float e = expf(x[i] - maxv);

		x[i] = e;
		sum += e;
	}

	float inv_sum = 1.0f / sum;
	float32x4_t vinv = vdupq_n_f32(inv_sum);

	i = 0U;
	for (; i + 4U <= n; i += 4U) {
		vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
	}
	for (; i < n; ++i) {
		x[i] *= inv_sum;
	}
}

void zllm_cpu_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	const float32x4_t v_one = vdupq_n_f32(1.0f);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		float32x4_t g = vld1q_f32(gate + i);
		float32x4_t u = vld1q_f32(up + i);
		float32x4_t e = fast_expf_neon(vnegq_f32(g));
		float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, e));

		vst1q_f32(dst + i, vmulq_f32(vmulq_f32(g, sig), u));
	}
	for (; i < n; ++i) {
		float g = gate[i];
		float sig = 1.0f / (1.0f + expf(-g));

		dst[i] = (g * sig) * up[i];
	}
}

void zllm_cpu_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	const float32x4_t v_zero = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 8U <= n; i += 8U) {
		float32x4_t g0 = vmaxq_f32(vld1q_f32(gate + i), v_zero);
		float32x4_t g1 = vmaxq_f32(vld1q_f32(gate + i + 4U), v_zero);

		vst1q_f32(dst + i, vmulq_f32(vmulq_f32(g0, g0), vld1q_f32(up + i)));
		vst1q_f32(dst + i + 4U, vmulq_f32(vmulq_f32(g1, g1), vld1q_f32(up + i + 4U)));
	}
	for (; i < n; ++i) {
		float g = (gate[i] > 0.0f) ? gate[i] : 0.0f;

		dst[i] = (g * g) * up[i];
	}
}

void zllm_cpu_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n)
{
	const float32x4_t vscale = vdupq_n_f32(scale);
	const float32x4_t vone = vdupq_n_f32(1.0f);
	uint32_t i = 0U;

	if (!w) {
		for (; i + 8U <= n; i += 8U) {
			vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vscale));
			vst1q_f32(out + i + 4U, vmulq_f32(vld1q_f32(x + i + 4U), vscale));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale;
		}
		return;
	}
	if (add_one) {
		for (; i + 8U <= n; i += 8U) {
			float32x4_t w0 = vaddq_f32(vld1q_f32(w + i), vone);
			float32x4_t w1 = vaddq_f32(vld1q_f32(w + i + 4U), vone);

			vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vscale), w0));
			vst1q_f32(out + i + 4U,
				  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4U), vscale), w1));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale * (1.0f + w[i]);
		}
	} else {
		for (; i + 8U <= n; i += 8U) {
			vst1q_f32(out + i,
				  vmulq_f32(vmulq_f32(vld1q_f32(x + i), vscale),
					    vld1q_f32(w + i)));
			vst1q_f32(out + i + 4U,
				  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4U), vscale),
					    vld1q_f32(w + i + 4U)));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale * w[i];
		}
	}
}

void zllm_cpu_axpy_f32(float *dst, const float *src, float alpha, uint32_t n)
{
	uint32_t i = 0U;

	for (; i + 8U <= n; i += 8U) {
		float32x4_t d0 = vld1q_f32(dst + i);
		float32x4_t d1 = vld1q_f32(dst + i + 4U);

		vst1q_f32(dst + i, vfmaq_n_f32(d0, vld1q_f32(src + i), alpha));
		vst1q_f32(dst + i + 4U, vfmaq_n_f32(d1, vld1q_f32(src + i + 4U), alpha));
	}
	for (; i + 4U <= n; i += 4U) {
		vst1q_f32(dst + i, vfmaq_n_f32(vld1q_f32(dst + i), vld1q_f32(src + i), alpha));
	}
	for (; i < n; ++i) {
		dst[i] += alpha * src[i];
	}
}

void zllm_cpu_pack_q8_v2_tile(uint8_t *dst, const uint8_t *const rows[4], uint64_t k)
{
	for (uint64_t quad = 0ULL; quad < k / 128ULL; ++quad) {
		for (uint64_t block = 0ULL; block < 4ULL; ++block) {
			uint64_t off = quad * 128ULL + block * 32ULL;

			for (uint64_t half = 0ULL; half < 2ULL; ++half, off += 16ULL) {
				int32x4_t a = vreinterpretq_s32_u8(vld1q_u8(rows[0] + off));
				int32x4_t b = vreinterpretq_s32_u8(vld1q_u8(rows[1] + off));
				int32x4_t c = vreinterpretq_s32_u8(vld1q_u8(rows[2] + off));
				int32x4_t d = vreinterpretq_s32_u8(vld1q_u8(rows[3] + off));
				int64x2_t ab0 = vreinterpretq_s64_s32(vzip1q_s32(a, b));
				int64x2_t cd0 = vreinterpretq_s64_s32(vzip1q_s32(c, d));
				int64x2_t ab1 = vreinterpretq_s64_s32(vzip2q_s32(a, b));
				int64x2_t cd1 = vreinterpretq_s64_s32(vzip2q_s32(c, d));
				uint8_t *out = dst + block * 128ULL + half * 64ULL;

				vst1q_u8(out, vreinterpretq_u8_s64(vzip1q_s64(ab0, cd0)));
				vst1q_u8(out + 16, vreinterpretq_u8_s64(vzip2q_s64(ab0, cd0)));
				vst1q_u8(out + 32, vreinterpretq_u8_s64(vzip1q_s64(ab1, cd1)));
				vst1q_u8(out + 48, vreinterpretq_u8_s64(vzip2q_s64(ab1, cd1)));
			}
		}
		for (uint64_t block = 0ULL; block < 4ULL; ++block) {
			uint64_t off = k + quad * 8ULL + block * 2ULL;

			for (uint64_t row = 0ULL; row < 4ULL; ++row) {
				memcpy(dst + 512ULL + block * 8ULL + row * 2ULL,
				       rows[row] + off, 2U);
			}
		}
		dst += 544ULL;
	}
}

static inline bool better_logit(float value, uint32_t index, float best, uint32_t best_index)
{
	return value > best || (value == best && index < best_index);
}

void zllm_cpu_interleave_pair_4x2(float *out, const float even[4], const float odd[4])
{
	float32x4_t ve = vld1q_f32(even);
	float32x4_t vo = vld1q_f32(odd);

	vst1q_f32(out, vcombine_f32(vget_low_f32(ve), vget_low_f32(vo)));
	vst1q_f32(out + 4, vcombine_f32(vget_high_f32(ve), vget_high_f32(vo)));
}

uint32_t zllm_cpu_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best)
{
	float value = (best == UINT32_MAX) ? -INFINITY : logits[best];
	uint32_t i = first;

	for (; end - i >= 16U; i += 16U) {
		float32x4_t a = vld1q_f32(logits + i);
		float32x4_t b = vld1q_f32(logits + i + 4U);
		float32x4_t c = vld1q_f32(logits + i + 8U);
		float32x4_t d = vld1q_f32(logits + i + 12U);
		float32x4_t maxima = vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d));

		if (better_logit(vmaxvq_f32(maxima), i, value, best)) {
			for (uint32_t j = i; j < i + 16U; ++j) {
				if (better_logit(logits[j], j, value, best)) {
					best = j;
					value = logits[j];
				}
			}
		}
	}
	for (; i < end; ++i) {
		if (better_logit(logits[i], i, value, best)) {
			best = i;
			value = logits[i];
		}
	}
	return best;
}

float zllm_cpu_dot_f32(const float *a, const float *b, uint32_t n)
{
	float32x4_t v0 = vdupq_n_f32(0.0f);
	float32x4_t v1 = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 8U <= n; i += 8U) {
		v0 = vfmaq_f32(v0, vld1q_f32(a + i), vld1q_f32(b + i));
		v1 = vfmaq_f32(v1, vld1q_f32(a + i + 4U), vld1q_f32(b + i + 4U));
	}
	v0 = vaddq_f32(v0, v1);
	for (; i + 4U <= n; i += 4U) {
		v0 = vfmaq_f32(v0, vld1q_f32(a + i), vld1q_f32(b + i));
	}
	float sum = vaddvq_f32(v0);

	for (; i < n; ++i) {
		sum += a[i] * b[i];
	}
	return sum;
}

float zllm_cpu_dot_i8_f32_32(const int8_t *q8, const float *x)
{
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);

	for (uint32_t j = 0U; j < 32U; j += 8U) {
		int8x8_t vq8 = vld1_s8(q8 + j);
		int16x8_t vq16 = vmovl_s8(vq8);
		float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vq16)));
		float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vq16)));

		acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x + j));
		acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x + j + 4U));
	}
	return vaddvq_f32(vaddq_f32(acc0, acc1));
}

double zllm_cpu_sum_sq_f32(const float *x, uint32_t n)
{
	float32x4_t vss = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		float32x4_t vx = vld1q_f32(x + i);

		vss = vfmaq_f32(vss, vx, vx);
	}
	double ss = (double)vaddvq_f32(vss);

	for (; i < n; ++i) {
		ss += (double)x[i] * (double)x[i];
	}
	return ss;
}

void zllm_cpu_fwht_butterfly_f32(float *buf, uint32_t n, float norm)
{
	for (uint32_t h = 1U; h < n; h <<= 1) {
		uint32_t step = h << 1;

		for (uint32_t i = 0U; i < n; i += step) {
			if (h >= 4U) {
				for (uint32_t j = 0U; j + 4U <= h; j += 4U) {
					float32x4_t u = vld1q_f32(buf + i + j);
					float32x4_t v = vld1q_f32(buf + i + j + h);

					vst1q_f32(buf + i + j, vaddq_f32(u, v));
					vst1q_f32(buf + i + j + h, vsubq_f32(u, v));
				}
				continue;
			}
			for (uint32_t j = 0U; j < h; ++j) {
				float u = buf[i + j];
				float v = buf[i + j + h];

				buf[i + j] = u + v;
				buf[i + j + h] = u - v;
			}
		}
	}

	float32x4_t vnorm = vdupq_n_f32(norm);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		vst1q_f32(buf + i, vmulq_f32(vld1q_f32(buf + i), vnorm));
	}
	for (; i < n; ++i) {
		buf[i] *= norm;
	}
}

/* ============================================================================
 * Quantized activation + per-format ARM64 NEON / SDOT dot kernels
 * ============================================================================ */

void zllm_cpu_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k)
{
	quantize_x_q8_0_arm64(x, xq, xs, (uint64_t)k);
	if (!xsum) {
		return;
	}
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = x + (size_t)b * 32U;
		float32x4_t s0 = vaddq_f32(vld1q_f32(xb), vld1q_f32(xb + 4U));
		float32x4_t s1 = vaddq_f32(vld1q_f32(xb + 8U), vld1q_f32(xb + 12U));
		float32x4_t s2 = vaddq_f32(vld1q_f32(xb + 16U), vld1q_f32(xb + 20U));
		float32x4_t s3 = vaddq_f32(vld1q_f32(xb + 24U), vld1q_f32(xb + 28U));

		xsum[b] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
	}
}

static inline int32_t neon_dot_s8_16_base(int8x16_t a, int8x16_t b)
{
	int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
	int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));

	return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
}

static inline int32_t neon_dot_s8_32_base(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1)
{
	int16x8_t p0 = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
	int16x8_t p1 = vmull_s8(vget_high_s8(a0), vget_high_s8(b0));
	int16x8_t p2 = vmull_s8(vget_low_s8(a1), vget_low_s8(b1));
	int16x8_t p3 = vmull_s8(vget_high_s8(a1), vget_high_s8(b1));
	int32x4_t s0 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
	int32x4_t s1 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));

	return vaddvq_s32(vaddq_s32(s0, s1));
}

__attribute__((target("+dotprod")))
static float arm64_dot_q8_0_q8_sdot(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 34U;
		float d = arm64_f16_le(bp);
		const int8_t *w = (const int8_t *)(bp + 2U);
		const int8_t *x = xq + (size_t)b * 32U;
		int32x4_t acc = vdupq_n_s32(0);

		acc = vdotq_s32(acc, vld1q_s8(w), vld1q_s8(x));
		acc = vdotq_s32(acc, vld1q_s8(w + 16U), vld1q_s8(x + 16U));
		sum += (float)vaddvq_s32(acc) * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_q8_0_q8_sdot(row, xq, xs, k);
	}
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 34U;
		float d = arm64_f16_le(bp);
		const int8_t *w = (const int8_t *)(bp + 2U);
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = neon_dot_s8_32_base(vld1q_s8(w), vld1q_s8(w + 16U),
						  vld1q_s8(x), vld1q_s8(x + 16U));

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_asmbin_q8_v2_q8_sdot(const void *row, const int8_t *xq,
					    const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = arm64_f16_le(sc + (size_t)b * 2U);
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32x4_t acc = vdupq_n_s32(0);

		acc = vdotq_s32(acc, vld1q_s8(w), vld1q_s8(x));
		acc = vdotq_s32(acc, vld1q_s8(w + 16U), vld1q_s8(x + 16U));
		sum += (float)vaddvq_s32(acc) * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_asmbin_q8_v2_q8_sdot(row, xq, xs, k);
	}
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = arm64_f16_le(sc + (size_t)b * 2U);
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = neon_dot_s8_32_base(vld1q_s8(w), vld1q_s8(w + 16U),
						  vld1q_s8(x), vld1q_s8(x + 16U));

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_asmbin_q8_v1_q8_sdot(const void *row, const int8_t *xq,
					    const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d;

		memcpy(&d, sc + (size_t)b * 4U, sizeof(d));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32x4_t acc = vdupq_n_s32(0);

		acc = vdotq_s32(acc, vld1q_s8(w), vld1q_s8(x));
		acc = vdotq_s32(acc, vld1q_s8(w + 16U), vld1q_s8(x + 16U));
		sum += (float)vaddvq_s32(acc) * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_asmbin_q8_v1_q8_sdot(row, xq, xs, k);
	}
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d;

		memcpy(&d, sc + (size_t)b * 4U, sizeof(d));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = neon_dot_s8_32_base(vld1q_s8(w), vld1q_s8(w + 16U),
						  vld1q_s8(x), vld1q_s8(x + 16U));

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_q4_0_q8_sdot(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	const int8x16_t off8 = vdupq_n_s8(8);
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = arm64_f16_le(bp);
		uint8x16_t q = vld1q_u8(bp + 2U);
		int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), off8);
		int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), off8);
		const int8_t *x = xq + (size_t)b * 32U;
		int32x4_t acc = vdupq_n_s32(0);

		acc = vdotq_s32(acc, w0, vld1q_s8(x));
		acc = vdotq_s32(acc, w1, vld1q_s8(x + 16U));
		sum += (float)vaddvq_s32(acc) * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_q4_0_q8_sdot(row, xq, xs, k);
	}
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	const int8x16_t off8 = vdupq_n_s8(8);
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = arm64_f16_le(bp);
		uint8x16_t q = vld1q_u8(bp + 2U);
		int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask)), off8);
		int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), off8);
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = neon_dot_s8_32_base(w0, w1, vld1q_s8(x), vld1q_s8(x + 16U));

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_asmbin_q4_v4_q8_sdot(const void *row, const int8_t *xq,
					    const float *xs, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *scales = packed + (k / 2U);
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	const int8x16_t off8 = vdupq_n_s8(8);
	uint32_t ng = k / 64U;
	float sum = 0.0f;

	for (uint32_t g = 0U; g < ng; ++g) {
		float d0 = arm64_f16_le(scales + (size_t)(2U * g) * 2U);
		float d1 = arm64_f16_le(scales + (size_t)(2U * g + 1U) * 2U);
		const uint8_t *gp = packed + (size_t)g * 32U;
		const int8_t *x0 = xq + (size_t)g * 64U;
		const int8_t *x1 = x0 + 32U;
		uint8x16_t q0 = vld1q_u8(gp);
		uint8x16_t q1 = vld1q_u8(gp + 16U);
		int8x16_t lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask)), off8);
		int8x16_t lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask)), off8);
		int8x16_t hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), off8);
		int8x16_t hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), off8);
		int32x4_t acc0 = vdupq_n_s32(0);
		int32x4_t acc1 = vdupq_n_s32(0);

		acc0 = vdotq_s32(acc0, lo0, vld1q_s8(x0));
		acc0 = vdotq_s32(acc0, lo1, vld1q_s8(x0 + 16U));
		acc1 = vdotq_s32(acc1, hi0, vld1q_s8(x1));
		acc1 = vdotq_s32(acc1, hi1, vld1q_s8(x1 + 16U));
		sum += (float)vaddvq_s32(acc0) * (d0 * xs[2U * g]) +
		       (float)vaddvq_s32(acc1) * (d1 * xs[2U * g + 1U]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_asmbin_q4_v4_q8_sdot(row, xq, xs, k);
	}
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *scales = packed + (k / 2U);
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	const int8x16_t off8 = vdupq_n_s8(8);
	uint32_t ng = k / 64U;
	float sum = 0.0f;

	for (uint32_t g = 0U; g < ng; ++g) {
		float d0 = arm64_f16_le(scales + (size_t)(2U * g) * 2U);
		float d1 = arm64_f16_le(scales + (size_t)(2U * g + 1U) * 2U);
		const uint8_t *gp = packed + (size_t)g * 32U;
		const int8_t *x0 = xq + (size_t)g * 64U;
		const int8_t *x1 = x0 + 32U;
		uint8x16_t q0 = vld1q_u8(gp);
		uint8x16_t q1 = vld1q_u8(gp + 16U);
		int32_t dot0 = neon_dot_s8_32_base(
			vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask)), off8),
			vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask)), off8),
			vld1q_s8(x0), vld1q_s8(x0 + 16U));
		int32_t dot1 = neon_dot_s8_32_base(
			vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), off8),
			vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), off8),
			vld1q_s8(x1), vld1q_s8(x1 + 16U));

		sum += (float)dot0 * (d0 * xs[2U * g]) + (float)dot1 * (d1 * xs[2U * g + 1U]);
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_q4_k_q8_sdot(const void *row, const int8_t *xq, const float *xs,
				    const float *xsum, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 144U;
		float d = arm64_f16_le(bp);
		float dmin = arm64_f16_le(bp + 2U);
		const uint8_t *scales = bp + 4U;
		const uint8_t *qs = bp + 16U;

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			uint8_t sc0, mn0, sc1, mn1;

			unpack_k4_scale_min(2U * chunk, scales, &sc0, &mn0);
			unpack_k4_scale_min(2U * chunk + 1U, scales, &sc1, &mn1);
			uint32_t b0 = sb * 8U + 2U * chunk;
			uint32_t b1 = b0 + 1U;
			const uint8_t *q = qs + (size_t)chunk * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			uint8x16_t q0 = vld1q_u8(q);
			uint8x16_t q1 = vld1q_u8(q + 16U);
			int32x4_t acc0 = vdupq_n_s32(0);
			int32x4_t acc1 = vdupq_n_s32(0);

			acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(q0, mask)),
					 vld1q_s8(x0));
			acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(q1, mask)),
					 vld1q_s8(x0 + 16U));
			acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),
					 vld1q_s8(x1));
			acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),
					 vld1q_s8(x1 + 16U));
			sum += (d * (float)sc0 * xs[b0]) * (float)vaddvq_s32(acc0) -
			       (dmin * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)vaddvq_s32(acc1) -
			       (dmin * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_q4_k_q8_sdot(row, xq, xs, xsum, k);
	}
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 144U;
		float d = arm64_f16_le(bp);
		float dmin = arm64_f16_le(bp + 2U);
		const uint8_t *scales = bp + 4U;
		const uint8_t *qs = bp + 16U;

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			uint8_t sc0, mn0, sc1, mn1;

			unpack_k4_scale_min(2U * chunk, scales, &sc0, &mn0);
			unpack_k4_scale_min(2U * chunk + 1U, scales, &sc1, &mn1);
			uint32_t b0 = sb * 8U + 2U * chunk;
			uint32_t b1 = b0 + 1U;
			const uint8_t *q = qs + (size_t)chunk * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			uint8x16_t q0 = vld1q_u8(q);
			uint8x16_t q1 = vld1q_u8(q + 16U);
			int32_t dot0 = neon_dot_s8_32_base(
				vreinterpretq_s8_u8(vandq_u8(q0, mask)),
				vreinterpretq_s8_u8(vandq_u8(q1, mask)),
				vld1q_s8(x0), vld1q_s8(x0 + 16U));
			int32_t dot1 = neon_dot_s8_32_base(
				vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),
				vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),
				vld1q_s8(x1), vld1q_s8(x1 + 16U));

			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dmin * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dmin * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_v4_q4k_q8_sdot(const void *row, const int8_t *xq, const float *xs,
				      const float *xsum, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *hdrs = packed + (k / 2U);
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *h = hdrs + (size_t)sb * 16U;
		float d = arm64_f16_le(h);
		float dm = arm64_f16_le(h + 2U);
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
			uint32_t b0 = sb * 8U + i0;
			uint32_t b1 = sb * 8U + i1;
			const uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			uint8x16_t q0 = vld1q_u8(gp);
			uint8x16_t q1 = vld1q_u8(gp + 16U);
			int32x4_t acc0 = vdupq_n_s32(0);
			int32x4_t acc1 = vdupq_n_s32(0);

			acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(q0, mask)),
					 vld1q_s8(x0));
			acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(q1, mask)),
					 vld1q_s8(x0 + 16U));
			acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),
					 vld1q_s8(x1));
			acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),
					 vld1q_s8(x1 + 16U));
			sum += (d * (float)sc0 * xs[b0]) * (float)vaddvq_s32(acc0) -
			       (dm * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)vaddvq_s32(acc1) -
			       (dm * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_v4_q4k_q8_sdot(row, xq, xs, xsum, k);
	}
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *hdrs = packed + (k / 2U);
	const uint8x16_t mask = vdupq_n_u8(0x0fU);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *h = hdrs + (size_t)sb * 16U;
		float d = arm64_f16_le(h);
		float dm = arm64_f16_le(h + 2U);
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
			uint32_t b0 = sb * 8U + i0;
			uint32_t b1 = sb * 8U + i1;
			const uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			uint8x16_t q0 = vld1q_u8(gp);
			uint8x16_t q1 = vld1q_u8(gp + 16U);
			int32_t dot0 = neon_dot_s8_32_base(
				vreinterpretq_s8_u8(vandq_u8(q0, mask)),
				vreinterpretq_s8_u8(vandq_u8(q1, mask)),
				vld1q_s8(x0), vld1q_s8(x0 + 16U));
			int32_t dot1 = neon_dot_s8_32_base(
				vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),
				vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),
				vld1q_s8(x1), vld1q_s8(x1 + 16U));

			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dm * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dm * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_q6_k_q8_sdot(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t m4 = vdupq_n_u8(0x0fU);
	const uint8x16_t m2 = vdupq_n_u8(0x03U);
	const int8x16_t off32 = vdupq_n_s8(32);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 210U;
		const uint8_t *ql = bp;
		const uint8_t *qh = bp + 128U;
		const int8_t *sc = (const int8_t *)(bp + 192U);
		float d = arm64_f16_le(bp + 208U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *qlh = ql + (size_t)half * 64U;
			const uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t is = 0U; is < 2U; ++is) {
				uint32_t off = is * 16U;
				uint8x16_t ql0 = vld1q_u8(qlh + off);
				uint8x16_t ql1 = vld1q_u8(qlh + 32U + off);
				uint8x16_t qhv = vld1q_u8(qhh + off);
				int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vandq_u8(ql0, m4),
						 vshlq_n_u8(vandq_u8(qhv, m2), 4))), off32);
				int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vandq_u8(ql1, m4),
						 vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2), 4))),
					off32);
				int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vshrq_n_u8(ql0, 4),
						 vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2), 4))),
					off32);
				int8x16_t w4 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vshrq_n_u8(ql1, 4),
						 vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), off32);
				const int8_t *xb = xq + (size_t)hb * 32U + off;
				int32_t d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xb)));
				int32_t d2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w2,
								  vld1q_s8(xb + 32U)));
				int32_t d3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w3,
								  vld1q_s8(xb + 64U)));
				int32_t d4 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w4,
								  vld1q_s8(xb + 96U)));

				sum += d * ((float)sch[is + 0U] * xs[hb + 0U] * (float)d1 +
					    (float)sch[is + 2U] * xs[hb + 1U] * (float)d2 +
					    (float)sch[is + 4U] * xs[hb + 2U] * (float)d3 +
					    (float)sch[is + 6U] * xs[hb + 3U] * (float)d4);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_q6_k_q8_sdot(row, xq, xs, k);
	}
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t m4 = vdupq_n_u8(0x0fU);
	const uint8x16_t m2 = vdupq_n_u8(0x03U);
	const int8x16_t off32 = vdupq_n_s8(32);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 210U;
		const uint8_t *ql = bp;
		const uint8_t *qh = bp + 128U;
		const int8_t *sc = (const int8_t *)(bp + 192U);
		float d = arm64_f16_le(bp + 208U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *qlh = ql + (size_t)half * 64U;
			const uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t is = 0U; is < 2U; ++is) {
				uint32_t off = is * 16U;
				uint8x16_t ql0 = vld1q_u8(qlh + off);
				uint8x16_t ql1 = vld1q_u8(qlh + 32U + off);
				uint8x16_t qhv = vld1q_u8(qhh + off);
				int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vandq_u8(ql0, m4),
						 vshlq_n_u8(vandq_u8(qhv, m2), 4))), off32);
				int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vandq_u8(ql1, m4),
						 vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2), 4))),
					off32);
				int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vshrq_n_u8(ql0, 4),
						 vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2), 4))),
					off32);
				int8x16_t w4 = vsubq_s8(vreinterpretq_s8_u8(
					vorrq_u8(vshrq_n_u8(ql1, 4),
						 vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), off32);
				const int8_t *xb = xq + (size_t)hb * 32U + off;
				int32_t d1 = neon_dot_s8_16_base(w1, vld1q_s8(xb));
				int32_t d2 = neon_dot_s8_16_base(w2, vld1q_s8(xb + 32U));
				int32_t d3 = neon_dot_s8_16_base(w3, vld1q_s8(xb + 64U));
				int32_t d4 = neon_dot_s8_16_base(w4, vld1q_s8(xb + 96U));

				sum += d * ((float)sch[is + 0U] * xs[hb + 0U] * (float)d1 +
					    (float)sch[is + 2U] * xs[hb + 1U] * (float)d2 +
					    (float)sch[is + 4U] * xs[hb + 2U] * (float)d3 +
					    (float)sch[is + 6U] * xs[hb + 3U] * (float)d4);
			}
		}
	}
	return sum;
}

__attribute__((target("+dotprod")))
static float arm64_dot_tq2_0_q8_sdot(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t m2 = vdupq_n_u8(0x03U);
	const int8x16_t off1 = vdupq_n_s8(1);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 66U;
		float d = arm64_f16_le(bp + 64U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *q = bp + (size_t)half * 32U;
			uint8x16_t q0 = vld1q_u8(q);
			uint8x16_t q1 = vld1q_u8(q + 16U);
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t l = 0U; l < 4U; ++l) {
				uint8x16_t s0, s1;

				if (l == 0U) {
					s0 = vandq_u8(q0, m2);
					s1 = vandq_u8(q1, m2);
				} else if (l == 1U) {
					s0 = vandq_u8(vshrq_n_u8(q0, 2), m2);
					s1 = vandq_u8(vshrq_n_u8(q1, 2), m2);
				} else if (l == 2U) {
					s0 = vandq_u8(vshrq_n_u8(q0, 4), m2);
					s1 = vandq_u8(vshrq_n_u8(q1, 4), m2);
				} else {
					s0 = vshrq_n_u8(q0, 6);
					s1 = vshrq_n_u8(q1, 6);
				}
				int8x16_t t0 = vsubq_s8(vreinterpretq_s8_u8(s0), off1);
				int8x16_t t1 = vsubq_s8(vreinterpretq_s8_u8(s1), off1);
				const int8_t *x = xq + (size_t)(hb + l) * 32U;
				int32x4_t acc = vdupq_n_s32(0);

				acc = vdotq_s32(acc, t0, vld1q_s8(x));
				acc = vdotq_s32(acc, t1, vld1q_s8(x + 16U));
				sum += (float)vaddvq_s32(acc) * (d * xs[hb + l]);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	if (arm64_has_dotprod()) {
		return arm64_dot_tq2_0_q8_sdot(row, xq, xs, k);
	}
	const uint8_t *p = (const uint8_t *)row;
	const uint8x16_t m2 = vdupq_n_u8(0x03U);
	const int8x16_t off1 = vdupq_n_s8(1);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 66U;
		float d = arm64_f16_le(bp + 64U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *q = bp + (size_t)half * 32U;
			uint8x16_t q0 = vld1q_u8(q);
			uint8x16_t q1 = vld1q_u8(q + 16U);
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t l = 0U; l < 4U; ++l) {
				uint8x16_t s0, s1;

				if (l == 0U) {
					s0 = vandq_u8(q0, m2);
					s1 = vandq_u8(q1, m2);
				} else if (l == 1U) {
					s0 = vandq_u8(vshrq_n_u8(q0, 2), m2);
					s1 = vandq_u8(vshrq_n_u8(q1, 2), m2);
				} else if (l == 2U) {
					s0 = vandq_u8(vshrq_n_u8(q0, 4), m2);
					s1 = vandq_u8(vshrq_n_u8(q1, 4), m2);
				} else {
					s0 = vshrq_n_u8(q0, 6);
					s1 = vshrq_n_u8(q1, 6);
				}
				const int8_t *x = xq + (size_t)(hb + l) * 32U;
				int32_t dot = neon_dot_s8_32_base(
					vsubq_s8(vreinterpretq_s8_u8(s0), off1),
					vsubq_s8(vreinterpretq_s8_u8(s1), off1),
					vld1q_s8(x), vld1q_s8(x + 16U));

				sum += (float)dot * (d * xs[hb + l]);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_q1_0_f32(const void *row, const float *x, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const uint32x4_t bit_mask_lo = { 1U, 2U, 4U, 8U };
	const uint32x4_t bit_mask_hi = { 16U, 32U, 64U, 128U };
	const uint32x4_t sign_bit = vdupq_n_u32(0x80000000U);
	uint32_t nb = k / 128U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = arm64_f16_le(bp);
		const uint8_t *bits = bp + 2U;
		const float *xb = x + (size_t)b * 128U;
		float32x4_t acc0 = vdupq_n_f32(0.0f);
		float32x4_t acc1 = vdupq_n_f32(0.0f);

		for (uint32_t bi = 0U; bi < 16U; ++bi) {
			uint32x4_t mb = vdupq_n_u32(bits[bi]);
			/* bit==1 -> sign 0 (+x); bit==0 -> sign 0x80000000 (-x) */
			uint32x4_t s0 = vandq_u32(vceqzq_u32(vandq_u32(mb, bit_mask_lo)), sign_bit);
			uint32x4_t s1 = vandq_u32(vceqzq_u32(vandq_u32(mb, bit_mask_hi)), sign_bit);
			uint32x4_t x0 = vreinterpretq_u32_f32(vld1q_f32(xb + (size_t)bi * 8U));
			uint32x4_t x1 = vreinterpretq_u32_f32(vld1q_f32(xb + (size_t)bi * 8U + 4U));

			acc0 = vaddq_f32(acc0, vreinterpretq_f32_u32(veorq_u32(x0, s0)));
			acc1 = vaddq_f32(acc1, vreinterpretq_f32_u32(veorq_u32(x1, s1)));
		}
		sum += d * vaddvq_f32(vaddq_f32(acc0, acc1));
	}
	return sum;
}

float zllm_cpu_dot_f16_f32(const void *row, const float *x, uint32_t k)
{
	const uint16_t *hp = (const uint16_t *)row;
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 8U <= k; i += 8U) {
		float16x4_t h0 = vreinterpret_f16_u16(vld1_u16(hp + i));
		float16x4_t h1 = vreinterpret_f16_u16(vld1_u16(hp + i + 4U));

		acc0 = vfmaq_f32(acc0, vcvt_f32_f16(h0), vld1q_f32(x + i));
		acc1 = vfmaq_f32(acc1, vcvt_f32_f16(h1), vld1q_f32(x + i + 4U));
	}
	float sum = vaddvq_f32(vaddq_f32(acc0, acc1));

	for (; i < k; ++i) {
		sum += zllm_f16_to_f32(hp[i]) * x[i];
	}
	return sum;
}

float zllm_cpu_dot_bf16_f32(const void *row, const float *x, uint32_t k)
{
	const uint16_t *bp = (const uint16_t *)row;
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	uint32_t i = 0U;

	for (; i + 8U <= k; i += 8U) {
		float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(bp + i), 16));
		float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(bp + i + 4U), 16));

		acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + i));
		acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + i + 4U));
	}
	float sum = vaddvq_f32(vaddq_f32(acc0, acc1));

	for (; i < k; ++i) {
		sum += zllm_bf16_to_f32(bp[i]) * x[i];
	}
	return sum;
}

/* ============================================================================
 * Qwen3.5 / Qwen3.5-MoE Gated DeltaNet two-pass recurrent state kernels
 * ============================================================================ */

void zllm_cpu_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim)
{
	memset(kv_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];
		uint32_t j = 0U;

		for (; j + 8U <= v_dim; j += 8U) {
			float32x4_t s0 = vmulq_n_f32(vld1q_f32(srow + j), decay);
			float32x4_t s1 = vmulq_n_f32(vld1q_f32(srow + j + 4U), decay);

			vst1q_f32(srow + j, s0);
			vst1q_f32(srow + j + 4U, s1);
			vst1q_f32(kv_out + j, vfmaq_n_f32(vld1q_f32(kv_out + j), s0, ki));
			vst1q_f32(kv_out + j + 4U,
				  vfmaq_n_f32(vld1q_f32(kv_out + j + 4U), s1, ki));
		}
		for (; j + 4U <= v_dim; j += 4U) {
			float32x4_t s0 = vmulq_n_f32(vld1q_f32(srow + j), decay);

			vst1q_f32(srow + j, s0);
			vst1q_f32(kv_out + j, vfmaq_n_f32(vld1q_f32(kv_out + j), s0, ki));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] * decay;

			srow[j] = sv;
			kv_out[j] += sv * ki;
		}
	}
}

void zllm_cpu_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim)
{
	memset(o_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];
		float qi = q[i];
		uint32_t j = 0U;

		for (; j + 8U <= v_dim; j += 8U) {
			float32x4_t s0 = vfmaq_n_f32(vld1q_f32(srow + j),
						     vld1q_f32(delta + j), ki);
			float32x4_t s1 = vfmaq_n_f32(vld1q_f32(srow + j + 4U),
						     vld1q_f32(delta + j + 4U), ki);

			vst1q_f32(srow + j, s0);
			vst1q_f32(srow + j + 4U, s1);
			vst1q_f32(o_out + j, vfmaq_n_f32(vld1q_f32(o_out + j), s0, qi));
			vst1q_f32(o_out + j + 4U,
				  vfmaq_n_f32(vld1q_f32(o_out + j + 4U), s1, qi));
		}
		for (; j + 4U <= v_dim; j += 4U) {
			float32x4_t s0 = vfmaq_n_f32(vld1q_f32(srow + j),
						     vld1q_f32(delta + j), ki);

			vst1q_f32(srow + j, s0);
			vst1q_f32(o_out + j, vfmaq_n_f32(vld1q_f32(o_out + j), s0, qi));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] + ki * delta[j];

			srow[j] = sv;
			o_out[j] += sv * qi;
		}
	}
}

void zllm_cpu_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
	uint32_t i = m0;

	for (; i + 4U <= m1; i += 4U) {
		const float *a0 = A + (size_t)(i + 0U) * K;
		const float *a1 = A + (size_t)(i + 1U) * K;
		const float *a2 = A + (size_t)(i + 2U) * K;
		const float *a3 = A + (size_t)(i + 3U) * K;
		float *c0 = C + (size_t)(i + 0U) * N;
		float *c1 = C + (size_t)(i + 1U) * N;
		float *c2 = C + (size_t)(i + 2U) * N;
		float *c3 = C + (size_t)(i + 3U) * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			float32x4_t acc0 = beta_one ? vld1q_f32(c0 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc1 = beta_one ? vld1q_f32(c1 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc2 = beta_one ? vld1q_f32(c2 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc3 = beta_one ? vld1q_f32(c3 + j) : vdupq_n_f32(0.0f);

			for (uint32_t k = 0U; k < K; ++k) {
				float32x4_t bv = vld1q_f32(B + (size_t)k * N + j);

				acc0 = vfmaq_n_f32(acc0, bv, a0[k]);
				acc1 = vfmaq_n_f32(acc1, bv, a1[k]);
				acc2 = vfmaq_n_f32(acc2, bv, a2[k]);
				acc3 = vfmaq_n_f32(acc3, bv, a3[k]);
			}
			vst1q_f32(c0 + j, acc0);
			vst1q_f32(c1 + j, acc1);
			vst1q_f32(c2 + j, acc2);
			vst1q_f32(c3 + j, acc3);
		}
		for (; j < N; ++j) {
			float s0 = beta_one ? c0[j] : 0.0f;
			float s1 = beta_one ? c1[j] : 0.0f;
			float s2 = beta_one ? c2[j] : 0.0f;
			float s3 = beta_one ? c3[j] : 0.0f;

			for (uint32_t k = 0U; k < K; ++k) {
				float bval = B[(size_t)k * N + j];

				s0 += a0[k] * bval;
				s1 += a1[k] * bval;
				s2 += a2[k] * bval;
				s3 += a3[k] * bval;
			}
			c0[j] = s0;
			c1[j] = s1;
			c2[j] = s2;
			c3[j] = s3;
		}
	}
	for (; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			float32x4_t acc = beta_one ? vld1q_f32(crow + j) : vdupq_n_f32(0.0f);

			for (uint32_t k = 0U; k < K; ++k) {
				float32x4_t bv = vld1q_f32(B + (size_t)k * N + j);

				acc = vfmaq_n_f32(acc, bv, arow[k]);
			}
			vst1q_f32(crow + j, acc);
		}
		for (; j < N; ++j) {
			float acc = beta_one ? crow[j] : 0.0f;

			for (uint32_t k = 0U; k < K; ++k) {
				acc += arow[k] * B[(size_t)k * N + j];
			}
			crow[j] = acc;
		}
	}
}

void zllm_cpu_sgemm_rows_nt(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			const float *b0 = B + (size_t)(j + 0U) * K;
			const float *b1 = B + (size_t)(j + 1U) * K;
			const float *b2 = B + (size_t)(j + 2U) * K;
			const float *b3 = B + (size_t)(j + 3U) * K;
			float32x4_t acc0 = vdupq_n_f32(0.0f);
			float32x4_t acc1 = vdupq_n_f32(0.0f);
			float32x4_t acc2 = vdupq_n_f32(0.0f);
			float32x4_t acc3 = vdupq_n_f32(0.0f);
			uint32_t k = 0U;

			for (; k + 4U <= K; k += 4U) {
				float32x4_t av = vld1q_f32(arow + k);

				acc0 = vfmaq_f32(acc0, av, vld1q_f32(b0 + k));
				acc1 = vfmaq_f32(acc1, av, vld1q_f32(b1 + k));
				acc2 = vfmaq_f32(acc2, av, vld1q_f32(b2 + k));
				acc3 = vfmaq_f32(acc3, av, vld1q_f32(b3 + k));
			}
			float s0 = vaddvq_f32(acc0);
			float s1 = vaddvq_f32(acc1);
			float s2 = vaddvq_f32(acc2);
			float s3 = vaddvq_f32(acc3);

			for (; k < K; ++k) {
				float av = arow[k];

				s0 += av * b0[k];
				s1 += av * b1[k];
				s2 += av * b2[k];
				s3 += av * b3[k];
			}
			if (beta_one) {
				crow[j + 0U] += s0;
				crow[j + 1U] += s1;
				crow[j + 2U] += s2;
				crow[j + 3U] += s3;
			} else {
				crow[j + 0U] = s0;
				crow[j + 1U] = s1;
				crow[j + 2U] = s2;
				crow[j + 3U] = s3;
			}
		}
		for (; j < N; ++j) {
			float acc = zllm_cpu_dot_f32(arow, B + (size_t)j * K, K);

			crow[j] = beta_one ? (crow[j] + acc) : acc;
		}
	}
}

void zllm_cpu_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one)
{
	uint32_t i = m0;

	for (; i + 4U <= m1; i += 4U) {
		float *c0 = C + (size_t)(i + 0U) * N;
		float *c1 = C + (size_t)(i + 1U) * N;
		float *c2 = C + (size_t)(i + 2U) * N;
		float *c3 = C + (size_t)(i + 3U) * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			float32x4_t acc0 = beta_one ? vld1q_f32(c0 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc1 = beta_one ? vld1q_f32(c1 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc2 = beta_one ? vld1q_f32(c2 + j) : vdupq_n_f32(0.0f);
			float32x4_t acc3 = beta_one ? vld1q_f32(c3 + j) : vdupq_n_f32(0.0f);

			for (uint32_t k = 0U; k < K; ++k) {
				const float *arow = A + (size_t)k * M + i;
				float32x4_t bv = vld1q_f32(B + (size_t)k * N + j);

				acc0 = vfmaq_n_f32(acc0, bv, arow[0]);
				acc1 = vfmaq_n_f32(acc1, bv, arow[1]);
				acc2 = vfmaq_n_f32(acc2, bv, arow[2]);
				acc3 = vfmaq_n_f32(acc3, bv, arow[3]);
			}
			vst1q_f32(c0 + j, acc0);
			vst1q_f32(c1 + j, acc1);
			vst1q_f32(c2 + j, acc2);
			vst1q_f32(c3 + j, acc3);
		}
		for (; j < N; ++j) {
			float s0 = beta_one ? c0[j] : 0.0f;
			float s1 = beta_one ? c1[j] : 0.0f;
			float s2 = beta_one ? c2[j] : 0.0f;
			float s3 = beta_one ? c3[j] : 0.0f;

			for (uint32_t k = 0U; k < K; ++k) {
				const float *arow = A + (size_t)k * M + i;
				float bval = B[(size_t)k * N + j];

				s0 += arow[0] * bval;
				s1 += arow[1] * bval;
				s2 += arow[2] * bval;
				s3 += arow[3] * bval;
			}
			c0[j] = s0;
			c1[j] = s1;
			c2[j] = s2;
			c3[j] = s3;
		}
	}
	for (; i < m1; ++i) {
		float *crow = C + (size_t)i * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			float32x4_t acc = beta_one ? vld1q_f32(crow + j) : vdupq_n_f32(0.0f);

			for (uint32_t k = 0U; k < K; ++k) {
				float aval = A[(size_t)k * M + i];
				float32x4_t bv = vld1q_f32(B + (size_t)k * N + j);

				acc = vfmaq_n_f32(acc, bv, aval);
			}
			vst1q_f32(crow + j, acc);
		}
		for (; j < N; ++j) {
			float acc = beta_one ? crow[j] : 0.0f;

			for (uint32_t k = 0U; k < K; ++k) {
				acc += A[(size_t)k * M + i] * B[(size_t)k * N + j];
			}
			crow[j] = acc;
		}
	}
}
