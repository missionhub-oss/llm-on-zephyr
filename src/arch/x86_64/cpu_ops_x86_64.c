/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cpu_ops.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

#include "zllm_quant.h"

static int g_x86_avx2_state; /* 0 = untested, 1 = AVX2+FMA, -1 = SSE2 */

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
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

static inline void x86_cpuid(uint32_t leaf, uint32_t subleaf,
			     uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx)
{
	__asm__ volatile("cpuid"
			 : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
			 : "a"(leaf), "c"(subleaf));
}

static bool x86_has_avx2_fma(void)
{
	if (g_x86_avx2_state != 0) {
		return g_x86_avx2_state > 0;
	}
	uint32_t eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;

	x86_cpuid(0U, 0U, &eax, &ebx, &ecx, &edx);
	if (eax < 7U) {
		g_x86_avx2_state = -1;
		return false;
	}
	x86_cpuid(1U, 0U, &eax, &ebx, &ecx, &edx);
	bool has_osxsave = (ecx & (1U << 27)) != 0U;
	bool has_avx = (ecx & (1U << 28)) != 0U;
	bool has_fma = (ecx & (1U << 12)) != 0U;

	if (!has_osxsave || !has_avx || !has_fma) {
		g_x86_avx2_state = -1;
		return false;
	}
	uint32_t xcr0_lo = 0U, xcr0_hi = 0U;

	__asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0U));
	if ((xcr0_lo & 0x6U) != 0x6U) {
		g_x86_avx2_state = -1;
		return false;
	}
	x86_cpuid(7U, 0U, &eax, &ebx, &ecx, &edx);
	g_x86_avx2_state = ((ebx & (1U << 5)) != 0U) ? 1 : -1;
	return g_x86_avx2_state > 0;
}

const char *zllm_cpu_backend_name(void)
{
	return x86_has_avx2_fma() ? "x86-64 AVX2+FMA" : "x86-64 SSE2";
}

uint32_t zllm_cpu_dotprod_level(void)
{
	return x86_has_avx2_fma() ? 2U : 1U;
}

uint64_t zllm_cpu_fetch_add_u64(uint64_t *ptr, uint64_t val)
{
	return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
}

void zllm_cpu_signal_event(void)
{
	__atomic_thread_fence(__ATOMIC_RELEASE);
}

void zllm_cpu_wait_backoff(uint32_t *spins, uint32_t spin_limit)
{
	if (++(*spins) > spin_limit) {
		__asm__ volatile("pause" ::: "memory");
	} else {
		__asm__ volatile("" ::: "memory");
	}
}

void zllm_cpu_prefetch_l2(const void *addr)
{
	__builtin_prefetch(addr, 0, 2);
}

static inline float sse2_hsum_ps(__m128 v)
{
	__m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
	__m128 sums = _mm_add_ps(v, shuf);

	shuf = _mm_movehl_ps(shuf, sums);
	sums = _mm_add_ss(sums, shuf);
	return _mm_cvtss_f32(sums);
}

static inline int32_t sse2_hsum_epi32(__m128i v)
{
	__m128i hi = _mm_unpackhi_epi64(v, v);
	__m128i s = _mm_add_epi32(v, hi);
	__m128i s2 = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 1, 1, 1));

	return _mm_cvtsi128_si32(_mm_add_epi32(s, s2));
}

/* Sign-extend 16 int8 values into two int16x8 vectors and compute dot product via _mm_madd_epi16. */
static inline int32_t sse2_dot_s8_16(__m128i a, __m128i b)
{
	__m128i zero = _mm_setzero_si128();
	__m128i a_sign = _mm_cmpgt_epi8(zero, a);
	__m128i b_sign = _mm_cmpgt_epi8(zero, b);
	__m128i a_lo = _mm_unpacklo_epi8(a, a_sign);
	__m128i a_hi = _mm_unpackhi_epi8(a, a_sign);
	__m128i b_lo = _mm_unpacklo_epi8(b, b_sign);
	__m128i b_hi = _mm_unpackhi_epi8(b, b_sign);
	__m128i prod = _mm_add_epi32(_mm_madd_epi16(a_lo, b_lo), _mm_madd_epi16(a_hi, b_hi));

	return sse2_hsum_epi32(prod);
}

__attribute__((target("avx2,fma")))
static inline float avx2_hsum_ps(__m256 v)
{
	__m128 lo = _mm256_castps256_ps128(v);
	__m128 hi = _mm256_extractf128_ps(v, 1);

	return sse2_hsum_ps(_mm_add_ps(lo, hi));
}

__attribute__((target("avx2,fma")))
static inline int32_t avx2_dot_s8_32(const int8_t *a, const int8_t *b)
{
	__m128i a0 = _mm_loadu_si128((const __m128i *)a);
	__m128i a1 = _mm_loadu_si128((const __m128i *)(a + 16U));
	__m128i b0 = _mm_loadu_si128((const __m128i *)b);
	__m128i b1 = _mm_loadu_si128((const __m128i *)(b + 16U));
	__m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0));
	__m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1));
	__m256i s = _mm256_add_epi32(p0, p1);
	__m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));

	return sse2_hsum_epi32(s128);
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
			__m128 x0 = _mm_loadu_ps(v0 + i);
			__m128 x1 = _mm_loadu_ps(v1 + i);
			__m128 c = _mm_loadu_ps(cos_tab + i);
			__m128 s = _mm_loadu_ps(sin_tab + i);

			_mm_storeu_ps(v0 + i, _mm_sub_ps(_mm_mul_ps(x0, c), _mm_mul_ps(x1, s)));
			_mm_storeu_ps(v1 + i, _mm_add_ps(_mm_mul_ps(x1, c), _mm_mul_ps(x0, s)));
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

void zllm_cpu_softmax_inplace(float *x, uint32_t n)
{
	float maxv = x[0];

	for (uint32_t i = 1U; i < n; ++i) {
		if (x[i] > maxv) {
			maxv = x[i];
		}
	}

	float sum = 0.0f;

	for (uint32_t i = 0U; i < n; ++i) {
		float e = expf(x[i] - maxv);

		x[i] = e;
		sum += e;
	}

	float inv_sum = 1.0f / sum;
	__m128 vinv = _mm_set1_ps(inv_sum);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		_mm_storeu_ps(x + i, _mm_mul_ps(_mm_loadu_ps(x + i), vinv));
	}
	for (; i < n; ++i) {
		x[i] *= inv_sum;
	}
}

void zllm_cpu_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	for (uint32_t i = 0U; i < n; ++i) {
		float g = gate[i];
		float sig = 1.0f / (1.0f + expf(-g));

		dst[i] = (g * sig) * up[i];
	}
}

void zllm_cpu_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	__m128 vz = _mm_setzero_ps();
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		__m128 g = _mm_max_ps(_mm_loadu_ps(gate + i), vz);
		__m128 u = _mm_loadu_ps(up + i);

		_mm_storeu_ps(dst + i, _mm_mul_ps(_mm_mul_ps(g, g), u));
	}
	for (; i < n; ++i) {
		float g = (gate[i] > 0.0f) ? gate[i] : 0.0f;

		dst[i] = (g * g) * up[i];
	}
}

void zllm_cpu_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n)
{
	__m128 vscale = _mm_set1_ps(scale);
	__m128 vone = _mm_set1_ps(1.0f);
	uint32_t i = 0U;

	if (!w) {
		for (; i + 4U <= n; i += 4U) {
			_mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(x + i), vscale));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale;
		}
		return;
	}
	if (add_one) {
		for (; i + 4U <= n; i += 4U) {
			__m128 wv = _mm_add_ps(_mm_loadu_ps(w + i), vone);

			_mm_storeu_ps(out + i,
				      _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i), vscale), wv));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale * (1.0f + w[i]);
		}
	} else {
		for (; i + 4U <= n; i += 4U) {
			_mm_storeu_ps(out + i,
				      _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i), vscale),
						 _mm_loadu_ps(w + i)));
		}
		for (; i < n; ++i) {
			out[i] = x[i] * scale * w[i];
		}
	}
}

__attribute__((target("avx2,fma")))
static void avx2_axpy_f32(float *dst, const float *src, float alpha, uint32_t n)
{
	__m256 va = _mm256_set1_ps(alpha);
	uint32_t i = 0U;

	for (; i + 8U <= n; i += 8U) {
		__m256 d = _mm256_loadu_ps(dst + i);
		__m256 s = _mm256_loadu_ps(src + i);

		_mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, s, d));
	}
	for (; i < n; ++i) {
		dst[i] += alpha * src[i];
	}
}

void zllm_cpu_axpy_f32(float *dst, const float *src, float alpha, uint32_t n)
{
	if (x86_has_avx2_fma()) {
		avx2_axpy_f32(dst, src, alpha, n);
		return;
	}
	__m128 va = _mm_set1_ps(alpha);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		__m128 d = _mm_loadu_ps(dst + i);
		__m128 s = _mm_loadu_ps(src + i);

		_mm_storeu_ps(dst + i, _mm_add_ps(d, _mm_mul_ps(va, s)));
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
				uint8_t *out = dst + block * 128ULL + half * 64ULL;

				for (uint32_t g4 = 0U; g4 < 4U; ++g4) {
					for (uint32_t row = 0U; row < 4U; ++row) {
						memcpy(out + g4 * 16U + row * 4U,
						       rows[row] + off + g4 * 4U, 4U);
					}
				}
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
	out[0] = even[0];
	out[1] = even[1];
	out[2] = odd[0];
	out[3] = odd[1];
	out[4] = even[2];
	out[5] = even[3];
	out[6] = odd[2];
	out[7] = odd[3];
}

uint32_t zllm_cpu_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best)
{
	float value = (best == UINT32_MAX) ? -INFINITY : logits[best];

	for (uint32_t i = first; i < end; ++i) {
		if (better_logit(logits[i], i, value, best)) {
			best = i;
			value = logits[i];
		}
	}
	return best;
}

__attribute__((target("avx2,fma")))
static float avx2_dot_f32(const float *a, const float *b, uint32_t n)
{
	__m256 v0 = _mm256_setzero_ps();
	__m256 v1 = _mm256_setzero_ps();
	uint32_t i = 0U;

	for (; i + 16U <= n; i += 16U) {
		v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
		v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U), v1);
	}
	v0 = _mm256_add_ps(v0, v1);
	for (; i + 8U <= n; i += 8U) {
		v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
	}
	float sum = avx2_hsum_ps(v0);

	for (; i < n; ++i) {
		sum += a[i] * b[i];
	}
	return sum;
}

float zllm_cpu_dot_f32(const float *a, const float *b, uint32_t n)
{
	if (x86_has_avx2_fma()) {
		return avx2_dot_f32(a, b, n);
	}
	__m128 v0 = _mm_setzero_ps();
	__m128 v1 = _mm_setzero_ps();
	uint32_t i = 0U;

	for (; i + 8U <= n; i += 8U) {
		v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
		v1 = _mm_add_ps(v1, _mm_mul_ps(_mm_loadu_ps(a + i + 4U), _mm_loadu_ps(b + i + 4U)));
	}
	v0 = _mm_add_ps(v0, v1);
	for (; i + 4U <= n; i += 4U) {
		v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
	}
	float sum = sse2_hsum_ps(v0);

	for (; i < n; ++i) {
		sum += a[i] * b[i];
	}
	return sum;
}

float zllm_cpu_dot_i8_f32_32(const int8_t *q8, const float *x)
{
	__m128 acc0 = _mm_setzero_ps();
	__m128 acc1 = _mm_setzero_ps();

	for (uint32_t j = 0U; j < 32U; j += 8U) {
		__m128 f0 = _mm_set_ps((float)q8[j + 3U], (float)q8[j + 2U],
				       (float)q8[j + 1U], (float)q8[j + 0U]);
		__m128 f1 = _mm_set_ps((float)q8[j + 7U], (float)q8[j + 6U],
				       (float)q8[j + 5U], (float)q8[j + 4U]);

		acc0 = _mm_add_ps(acc0, _mm_mul_ps(f0, _mm_loadu_ps(x + j)));
		acc1 = _mm_add_ps(acc1, _mm_mul_ps(f1, _mm_loadu_ps(x + j + 4U)));
	}
	return sse2_hsum_ps(_mm_add_ps(acc0, acc1));
}

double zllm_cpu_sum_sq_f32(const float *x, uint32_t n)
{
	__m128 vss = _mm_setzero_ps();
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		__m128 vx = _mm_loadu_ps(x + i);

		vss = _mm_add_ps(vss, _mm_mul_ps(vx, vx));
	}
	double ss = (double)sse2_hsum_ps(vss);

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
					__m128 u = _mm_loadu_ps(buf + i + j);
					__m128 v = _mm_loadu_ps(buf + i + j + h);

					_mm_storeu_ps(buf + i + j, _mm_add_ps(u, v));
					_mm_storeu_ps(buf + i + j + h, _mm_sub_ps(u, v));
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
	__m128 vnorm = _mm_set1_ps(norm);
	uint32_t i = 0U;

	for (; i + 4U <= n; i += 4U) {
		_mm_storeu_ps(buf + i, _mm_mul_ps(_mm_loadu_ps(buf + i), vnorm));
	}
	for (; i < n; ++i) {
		buf[i] *= norm;
	}
}

void zllm_cpu_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k)
{
	const __m128 sign_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = x + (size_t)b * 32U;
		__m128 vmax = _mm_setzero_ps();
		__m128 vsum = _mm_setzero_ps();

		for (uint32_t j = 0U; j < 32U; j += 4U) {
			__m128 v = _mm_loadu_ps(xb + j);

			vmax = _mm_max_ps(vmax, _mm_and_ps(v, sign_mask));
			vsum = _mm_add_ps(vsum, v);
		}
		__m128 m1 = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, _MM_SHUFFLE(2, 3, 0, 1)));
		__m128 m2 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
		float amax = _mm_cvtss_f32(m2);
		float scale = amax * (1.0f / 127.0f);
		float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

		xs[b] = scale;
		if (xsum) {
			xsum[b] = sse2_hsum_ps(vsum);
		}
		int8_t *qb = xq + (size_t)b * 32U;
		__m128 vinv = _mm_set1_ps(inv);

		for (uint32_t j = 0U; j < 32U; j += 4U) {
			__m128i qi = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb + j), vinv));
			int32_t tmp[4];

			_mm_storeu_si128((__m128i *)tmp, qi);
			for (uint32_t u = 0U; u < 4U; ++u) {
				int32_t v = tmp[u];

				if (v > 127) {
					v = 127;
				} else if (v < -127) {
					v = -127;
				}
				qb[j + u] = (int8_t)v;
			}
		}
	}
}

float zllm_cpu_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	bool avx2 = x86_has_avx2_fma();
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 34U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		const int8_t *w = (const int8_t *)(bp + 2U);
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot;

		if (avx2) {
			dot = avx2_dot_s8_32(w, x);
		} else {
			dot = sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)w),
					     _mm_loadu_si128((const __m128i *)x)) +
			      sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)(w + 16U)),
					     _mm_loadu_si128((const __m128i *)(x + 16U)));
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	bool avx2 = x86_has_avx2_fma();
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = zllm_f16_to_f32(rd_u16_le(sc + (size_t)b * 2U));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot;

		if (avx2) {
			dot = avx2_dot_s8_32(w, x);
		} else {
			dot = sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)w),
					     _mm_loadu_si128((const __m128i *)x)) +
			      sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)(w + 16U)),
					     _mm_loadu_si128((const __m128i *)(x + 16U)));
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	bool avx2 = x86_has_avx2_fma();
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d;

		memcpy(&d, sc + (size_t)b * 4U, sizeof(d));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot;

		if (avx2) {
			dot = avx2_dot_s8_32(w, x);
		} else {
			dot = sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)w),
					     _mm_loadu_si128((const __m128i *)x)) +
			      sse2_dot_s8_16(_mm_loadu_si128((const __m128i *)(w + 16U)),
					     _mm_loadu_si128((const __m128i *)(x + 16U)));
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const __m128i mask = _mm_set1_epi8(0x0f);
	const __m128i off8 = _mm_set1_epi8(8);
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		__m128i q = _mm_loadu_si128((const __m128i *)(bp + 2U));
		__m128i w0 = _mm_sub_epi8(_mm_and_si128(q, mask), off8);
		__m128i w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), off8);
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = sse2_dot_s8_16(w0, _mm_loadu_si128((const __m128i *)x)) +
			      sse2_dot_s8_16(w1, _mm_loadu_si128((const __m128i *)(x + 16U)));

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *scales = packed + (k / 2U);
	const __m128i mask = _mm_set1_epi8(0x0f);
	const __m128i off8 = _mm_set1_epi8(8);
	uint32_t ng = k / 64U;
	float sum = 0.0f;

	for (uint32_t g = 0U; g < ng; ++g) {
		float d0 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g) * 2U));
		float d1 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g + 1U) * 2U));
		const uint8_t *gp = packed + (size_t)g * 32U;
		const int8_t *x0 = xq + (size_t)g * 64U;
		const int8_t *x1 = x0 + 32U;
		__m128i q0 = _mm_loadu_si128((const __m128i *)gp);
		__m128i q1 = _mm_loadu_si128((const __m128i *)(gp + 16U));
		int32_t dot0 = sse2_dot_s8_16(_mm_sub_epi8(_mm_and_si128(q0, mask), off8),
					      _mm_loadu_si128((const __m128i *)x0)) +
			       sse2_dot_s8_16(_mm_sub_epi8(_mm_and_si128(q1, mask), off8),
					      _mm_loadu_si128((const __m128i *)(x0 + 16U)));
		int32_t dot1 = sse2_dot_s8_16(
			_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask), off8),
			_mm_loadu_si128((const __m128i *)x1)) +
			sse2_dot_s8_16(
			_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), mask), off8),
			_mm_loadu_si128((const __m128i *)(x1 + 16U)));

		sum += (float)dot0 * (d0 * xs[2U * g]) + (float)dot1 * (d1 * xs[2U * g + 1U]);
	}
	return sum;
}

float zllm_cpu_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const __m128i mask = _mm_set1_epi8(0x0f);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 144U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		float dmin = zllm_f16_to_f32(rd_u16_le(bp + 2U));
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
			__m128i q0 = _mm_loadu_si128((const __m128i *)q);
			__m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16U));
			int32_t dot0 = sse2_dot_s8_16(_mm_and_si128(q0, mask),
						      _mm_loadu_si128((const __m128i *)x0)) +
				       sse2_dot_s8_16(_mm_and_si128(q1, mask),
						      _mm_loadu_si128((const __m128i *)(x0 + 16U)));
			int32_t dot1 = sse2_dot_s8_16(_mm_and_si128(_mm_srli_epi16(q0, 4), mask),
						      _mm_loadu_si128((const __m128i *)x1)) +
				       sse2_dot_s8_16(_mm_and_si128(_mm_srli_epi16(q1, 4), mask),
						      _mm_loadu_si128((const __m128i *)(x1 + 16U)));

			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dmin * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dmin * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *hdrs = packed + (k / 2U);
	const __m128i mask = _mm_set1_epi8(0x0f);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *h = hdrs + (size_t)sb * 16U;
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
			uint32_t b0 = sb * 8U + i0;
			uint32_t b1 = sb * 8U + i1;
			const uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			__m128i q0 = _mm_loadu_si128((const __m128i *)gp);
			__m128i q1 = _mm_loadu_si128((const __m128i *)(gp + 16U));
			int32_t dot0 = sse2_dot_s8_16(_mm_and_si128(q0, mask),
						      _mm_loadu_si128((const __m128i *)x0)) +
				       sse2_dot_s8_16(_mm_and_si128(q1, mask),
						      _mm_loadu_si128((const __m128i *)(x0 + 16U)));
			int32_t dot1 = sse2_dot_s8_16(_mm_and_si128(_mm_srli_epi16(q0, 4), mask),
						      _mm_loadu_si128((const __m128i *)x1)) +
				       sse2_dot_s8_16(_mm_and_si128(_mm_srli_epi16(q1, 4), mask),
						      _mm_loadu_si128((const __m128i *)(x1 + 16U)));

			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dm * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dm * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const __m128i m4 = _mm_set1_epi8(0x0f);
	const __m128i m2 = _mm_set1_epi8(0x03);
	const __m128i off32 = _mm_set1_epi8(32);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 210U;
		const uint8_t *ql = bp;
		const uint8_t *qh = bp + 128U;
		const int8_t *sc = (const int8_t *)(bp + 192U);
		float d = zllm_f16_to_f32(rd_u16_le(bp + 208U));

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *qlh = ql + (size_t)half * 64U;
			const uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t is = 0U; is < 2U; ++is) {
				uint32_t off = is * 16U;
				__m128i ql0 = _mm_loadu_si128((const __m128i *)(qlh + off));
				__m128i ql1 = _mm_loadu_si128((const __m128i *)(qlh + 32U + off));
				__m128i qhv = _mm_loadu_si128((const __m128i *)(qhh + off));
				__m128i w1 = _mm_sub_epi8(_mm_or_si128(
					_mm_and_si128(ql0, m4),
					_mm_slli_epi16(_mm_and_si128(qhv, m2), 4)), off32);
				__m128i w2 = _mm_sub_epi8(_mm_or_si128(
					_mm_and_si128(ql1, m4),
					_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m2), 4)),
					off32);
				__m128i w3 = _mm_sub_epi8(_mm_or_si128(
					_mm_and_si128(_mm_srli_epi16(ql0, 4), m4),
					_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m2), 4)),
					off32);
				__m128i w4 = _mm_sub_epi8(_mm_or_si128(
					_mm_and_si128(_mm_srli_epi16(ql1, 4), m4),
					_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m2), 4)),
					off32);
				const int8_t *xb = xq + (size_t)hb * 32U + off;
				int32_t d1 = sse2_dot_s8_16(w1, _mm_loadu_si128((const __m128i *)xb));
				int32_t d2 = sse2_dot_s8_16(w2, _mm_loadu_si128((const __m128i *)(xb + 32U)));
				int32_t d3 = sse2_dot_s8_16(w3, _mm_loadu_si128((const __m128i *)(xb + 64U)));
				int32_t d4 = sse2_dot_s8_16(w4, _mm_loadu_si128((const __m128i *)(xb + 96U)));

				sum += d * ((float)sch[is + 0U] * xs[hb + 0U] * (float)d1 +
					    (float)sch[is + 2U] * xs[hb + 1U] * (float)d2 +
					    (float)sch[is + 4U] * xs[hb + 2U] * (float)d3 +
					    (float)sch[is + 6U] * xs[hb + 3U] * (float)d4);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const __m128i m2 = _mm_set1_epi8(0x03);
	const __m128i off1 = _mm_set1_epi8(1);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 66U;
		float d = zllm_f16_to_f32(rd_u16_le(bp + 64U));

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *q = bp + (size_t)half * 32U;
			__m128i q0 = _mm_loadu_si128((const __m128i *)q);
			__m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16U));
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t l = 0U; l < 4U; ++l) {
				__m128i s0 = _mm_sub_epi8(
					_mm_and_si128(_mm_srli_epi16(q0, (int)(2U * l)), m2), off1);
				__m128i s1 = _mm_sub_epi8(
					_mm_and_si128(_mm_srli_epi16(q1, (int)(2U * l)), m2), off1);
				const int8_t *x = xq + (size_t)(hb + l) * 32U;
				int32_t dot = sse2_dot_s8_16(s0, _mm_loadu_si128((const __m128i *)x)) +
					      sse2_dot_s8_16(s1, _mm_loadu_si128((const __m128i *)(x + 16U)));

				sum += (float)dot * (d * xs[hb + l]);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_q1_0_f32(const void *row, const float *x, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	const __m128i bmask_lo = _mm_set_epi32(8, 4, 2, 1);
	const __m128i bmask_hi = _mm_set_epi32(128, 64, 32, 16);
	const __m128i sign_bit = _mm_set1_epi32((int)0x80000000U);
	const __m128i zero = _mm_setzero_si128();
	uint32_t nb = k / 128U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		const uint8_t *bits = bp + 2U;
		const float *xb = x + (size_t)b * 128U;
		__m128 acc0 = _mm_setzero_ps();
		__m128 acc1 = _mm_setzero_ps();

		for (uint32_t bi = 0U; bi < 16U; ++bi) {
			__m128i mb = _mm_set1_epi32((int)bits[bi]);
			__m128i s0 = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(mb, bmask_lo), zero),
						   sign_bit);
			__m128i s1 = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(mb, bmask_hi), zero),
						   sign_bit);

			acc0 = _mm_add_ps(acc0, _mm_xor_ps(_mm_loadu_ps(xb + (size_t)bi * 8U),
							   _mm_castsi128_ps(s0)));
			acc1 = _mm_add_ps(acc1, _mm_xor_ps(_mm_loadu_ps(xb + (size_t)bi * 8U + 4U),
							   _mm_castsi128_ps(s1)));
		}
		sum += d * sse2_hsum_ps(_mm_add_ps(acc0, acc1));
	}
	return sum;
}

float zllm_cpu_dot_f16_f32(const void *row, const float *x, uint32_t k)
{
	const uint16_t *hp = (const uint16_t *)row;
	__m128 acc = _mm_setzero_ps();
	uint32_t i = 0U;

	for (; i + 4U <= k; i += 4U) {
		__m128 w = _mm_set_ps(zllm_f16_to_f32(hp[i + 3U]), zllm_f16_to_f32(hp[i + 2U]),
				      zllm_f16_to_f32(hp[i + 1U]), zllm_f16_to_f32(hp[i + 0U]));

		acc = _mm_add_ps(acc, _mm_mul_ps(w, _mm_loadu_ps(x + i)));
	}
	float sum = sse2_hsum_ps(acc);

	for (; i < k; ++i) {
		sum += zllm_f16_to_f32(hp[i]) * x[i];
	}
	return sum;
}

float zllm_cpu_dot_bf16_f32(const void *row, const float *x, uint32_t k)
{
	const uint16_t *bp = (const uint16_t *)row;
	const __m128i zero = _mm_setzero_si128();
	__m128 acc = _mm_setzero_ps();
	uint32_t i = 0U;

	for (; i + 4U <= k; i += 4U) {
		__m128i b4 = _mm_loadl_epi64((const __m128i *)(bp + i));
		__m128 w = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, b4));

		acc = _mm_add_ps(acc, _mm_mul_ps(w, _mm_loadu_ps(x + i)));
	}
	float sum = sse2_hsum_ps(acc);

	for (; i < k; ++i) {
		sum += zllm_bf16_to_f32(bp[i]) * x[i];
	}
	return sum;
}

__attribute__((target("avx2,fma")))
static void avx2_deltanet_pass1(float *s_state, const float *k, float decay,
				float *kv_out, uint32_t k_dim, uint32_t v_dim)
{
	__m256 vdec = _mm256_set1_ps(decay);

	memset(kv_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		__m256 vki = _mm256_set1_ps(k[i]);
		uint32_t j = 0U;

		for (; j + 8U <= v_dim; j += 8U) {
			__m256 sv = _mm256_mul_ps(_mm256_loadu_ps(srow + j), vdec);

			_mm256_storeu_ps(srow + j, sv);
			_mm256_storeu_ps(kv_out + j,
					 _mm256_fmadd_ps(sv, vki, _mm256_loadu_ps(kv_out + j)));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] * decay;

			srow[j] = sv;
			kv_out[j] += sv * k[i];
		}
	}
}

void zllm_cpu_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim)
{
	if (x86_has_avx2_fma()) {
		avx2_deltanet_pass1(s_state, k, decay, kv_out, k_dim, v_dim);
		return;
	}
	__m128 vdec = _mm_set1_ps(decay);

	memset(kv_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		__m128 vki = _mm_set1_ps(k[i]);
		uint32_t j = 0U;

		for (; j + 4U <= v_dim; j += 4U) {
			__m128 sv = _mm_mul_ps(_mm_loadu_ps(srow + j), vdec);

			_mm_storeu_ps(srow + j, sv);
			_mm_storeu_ps(kv_out + j,
				      _mm_add_ps(_mm_loadu_ps(kv_out + j), _mm_mul_ps(sv, vki)));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] * decay;

			srow[j] = sv;
			kv_out[j] += sv * k[i];
		}
	}
}

__attribute__((target("avx2,fma")))
static void avx2_deltanet_pass2(float *s_state, const float *k, const float *delta,
				const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim)
{
	memset(o_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		__m256 vki = _mm256_set1_ps(k[i]);
		__m256 vqi = _mm256_set1_ps(q[i]);
		uint32_t j = 0U;

		for (; j + 8U <= v_dim; j += 8U) {
			__m256 sv = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j),
						    _mm256_loadu_ps(srow + j));

			_mm256_storeu_ps(srow + j, sv);
			_mm256_storeu_ps(o_out + j,
					 _mm256_fmadd_ps(sv, vqi, _mm256_loadu_ps(o_out + j)));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] + k[i] * delta[j];

			srow[j] = sv;
			o_out[j] += sv * q[i];
		}
	}
}

void zllm_cpu_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim)
{
	if (x86_has_avx2_fma()) {
		avx2_deltanet_pass2(s_state, k, delta, q, o_out, k_dim, v_dim);
		return;
	}
	memset(o_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		__m128 vki = _mm_set1_ps(k[i]);
		__m128 vqi = _mm_set1_ps(q[i]);
		uint32_t j = 0U;

		for (; j + 4U <= v_dim; j += 4U) {
			__m128 sv = _mm_add_ps(_mm_loadu_ps(srow + j),
					       _mm_mul_ps(vki, _mm_loadu_ps(delta + j)));

			_mm_storeu_ps(srow + j, sv);
			_mm_storeu_ps(o_out + j,
				      _mm_add_ps(_mm_loadu_ps(o_out + j), _mm_mul_ps(sv, vqi)));
		}
		for (; j < v_dim; ++j) {
			float sv = srow[j] + k[i] * delta[j];

			srow[j] = sv;
			o_out[j] += sv * q[i];
		}
	}
}

void zllm_cpu_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			__m128 acc = beta_one ? _mm_loadu_ps(crow + j) : _mm_setzero_ps();

			for (uint32_t k = 0U; k < K; ++k) {
				__m128 av = _mm_set1_ps(arow[k]);

				acc = _mm_add_ps(acc, _mm_mul_ps(av, _mm_loadu_ps(B + (size_t)k * N + j)));
			}
			_mm_storeu_ps(crow + j, acc);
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

		for (uint32_t j = 0U; j < N; ++j) {
			float acc = zllm_cpu_dot_f32(arow, B + (size_t)j * K, K);

			crow[j] = beta_one ? (crow[j] + acc) : acc;
		}
	}
}

void zllm_cpu_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		float *crow = C + (size_t)i * N;
		uint32_t j = 0U;

		for (; j + 4U <= N; j += 4U) {
			__m128 acc = beta_one ? _mm_loadu_ps(crow + j) : _mm_setzero_ps();

			for (uint32_t k = 0U; k < K; ++k) {
				__m128 av = _mm_set1_ps(A[(size_t)k * M + i]);

				acc = _mm_add_ps(acc, _mm_mul_ps(av, _mm_loadu_ps(B + (size_t)k * N + j)));
			}
			_mm_storeu_ps(crow + j, acc);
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
