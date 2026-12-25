/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_CPU_OPS_H
#define ZLLM_CPU_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

const char *zllm_cpu_backend_name(void);
uint32_t zllm_cpu_dotprod_level(void);

uint64_t zllm_cpu_fetch_add_u64(uint64_t *ptr, uint64_t val);
void zllm_cpu_signal_event(void);
void zllm_cpu_wait_backoff(uint32_t *spins, uint32_t spin_limit);
void zllm_cpu_prefetch_l2(const void *addr);

void zllm_cpu_rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
			 uint32_t n_heads, uint32_t head_dim);
void zllm_cpu_softmax_inplace(float *x, uint32_t n);
void zllm_cpu_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n);
void zllm_cpu_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n);
void zllm_cpu_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n);
void zllm_cpu_axpy_f32(float *dst, const float *src, float alpha, uint32_t n);

void zllm_cpu_pack_q8_v2_tile(uint8_t *dst, const uint8_t *const rows[4], uint64_t k);
void zllm_cpu_interleave_pair_4x2(float *out, const float even[4], const float odd[4]);
uint32_t zllm_cpu_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best);

float zllm_cpu_dot_f32(const float *a, const float *b, uint32_t n);
float zllm_cpu_dot_i8_f32_32(const int8_t *q8, const float *x);
double zllm_cpu_sum_sq_f32(const float *x, uint32_t n);
void zllm_cpu_fwht_butterfly_f32(float *buf, uint32_t n, float norm);

/*
 * Quantized activation + per-format SIMD dot kernels (k must match format alignment).
 * zllm_cpu_quantize_q8_32 quantizes x[k] into 32-element Q8_0 blocks (xq[k], xs[k/32])
 * and records exact FP32 block sums in xsum[k/32] (for K-quant min terms).
 */
void zllm_cpu_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k);
float zllm_cpu_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k);
float zllm_cpu_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k);
float zllm_cpu_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_cpu_dot_q1_0_f32(const void *row, const float *x, uint32_t k);
float zllm_cpu_dot_f16_f32(const void *row, const float *x, uint32_t k);
float zllm_cpu_dot_bf16_f32(const void *row, const float *x, uint32_t k);

/* Qwen3.5 / Qwen3.5-MoE Gated DeltaNet two-pass recurrent state update. */
void zllm_cpu_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim);
void zllm_cpu_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim);

void zllm_cpu_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one);
void zllm_cpu_sgemm_rows_nt(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one);
void zllm_cpu_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one);

#endif /* ZLLM_CPU_OPS_H */
