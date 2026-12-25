/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 quantization format definitions.
 * Interoperates with GGML quantization formats and .asmbin v1-v4 layouts
 * originated by alesha-pro/llm.asm (see NOTICE).
 */

#ifndef ZLLM_QUANT_H
#define ZLLM_QUANT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Unified quantization format enum.
 * GGML Q4_K (144 B / 256 interleaved super-block) and llm.asm v4 Q4_K
 * (row-split nibbles + 16 B super-block headers, stride K/2 + K/16) are kept
 * strictly distinct.
 */
enum zllm_wtype {
	ZLLM_WTYPE_F32          = 0,
	ZLLM_WTYPE_F16          = 1,
	ZLLM_WTYPE_BF16         = 2,
	ZLLM_WTYPE_Q8_0         = 3,  /* GGML block-32: 2B fp16 d + 32B int8 (34 B / 32) */
	ZLLM_WTYPE_Q4_0         = 4,  /* GGML block-32: 2B fp16 d + 16B nibbles (18 B / 32) */
	ZLLM_WTYPE_Q4_K         = 5,  /* GGML 256-elem super-block (144 B / 256) */
	ZLLM_WTYPE_V4_Q4K       = 6,  /* llm.asm v4 custom row-split Q4_K (K/2 + K/16) */
	ZLLM_WTYPE_Q5_K         = 7,  /* GGML 256-elem super-block (176 B / 256) */
	ZLLM_WTYPE_Q6_K         = 8,  /* GGML 256-elem super-block (210 B / 256) */
	ZLLM_WTYPE_IQ4_NL       = 9,  /* GGML 32-elem non-linear LUT (18 B / 32) */
	ZLLM_WTYPE_IQ4_XS       = 10, /* GGML 256-elem non-linear super-block (136 B / 256) */
	ZLLM_WTYPE_TQ1_0        = 11, /* GGML 256-elem 5-trits/byte base-3 (54 B / 256) */
	ZLLM_WTYPE_TQ2_0        = 12, /* GGML 256-elem 4-trits/byte 2-bit (66 B / 256) */
	ZLLM_WTYPE_ASMBIN_Q8_V1 = 13, /* .asmbin v1 row-split [K int8][K/32 fp32] */
	ZLLM_WTYPE_ASMBIN_Q8_V2 = 14, /* .asmbin v2/v3/v4 row-split [K int8][K/32 fp16] */
	ZLLM_WTYPE_ASMBIN_Q4_V4 = 15, /* .asmbin v3/v4 row-split [K/2 nibbles][K/32 fp16] */
	ZLLM_WTYPE_Q1_0         = 16, /* Bonsai 128-elem 1-bit {-d,+d} (18 B / 128) */
	ZLLM_WTYPE_Q2_0         = 17, /* Prism 64-elem 2-bit (code-1)*d (18 B / 64) */
	ZLLM_WTYPE_COUNT        = 18,
};

/* GGML wire type IDs (for GGUF parsing). */
#define ZLLM_GGML_TYPE_F32     0U
#define ZLLM_GGML_TYPE_F16     1U
#define ZLLM_GGML_TYPE_Q4_0    2U
#define ZLLM_GGML_TYPE_Q8_0    8U
#define ZLLM_GGML_TYPE_Q4_K    12U
#define ZLLM_GGML_TYPE_Q5_K    13U
#define ZLLM_GGML_TYPE_Q6_K    14U
#define ZLLM_GGML_TYPE_IQ4_NL  20U
#define ZLLM_GGML_TYPE_IQ4_XS  23U
#define ZLLM_GGML_TYPE_BF16    30U
#define ZLLM_GGML_TYPE_TQ1_0   34U
#define ZLLM_GGML_TYPE_TQ2_0   35U
#define ZLLM_GGML_TYPE_Q1_0    41U
#define ZLLM_GGML_TYPE_Q2_0    42U

/* IEEE-754 FP16 and BF16 scalar conversions. */
float    zllm_f16_to_f32(uint16_t h);
uint16_t zllm_f32_to_f16(float f);
float    zllm_bf16_to_f32(uint16_t b);
uint16_t zllm_f32_to_bf16(float f);

/* Format metadata helpers. */
const char *zllm_wtype_name(enum zllm_wtype wt);
uint32_t    zllm_wtype_block_elems(enum zllm_wtype wt);
size_t      zllm_wtype_row_bytes(enum zllm_wtype wt, uint32_t k);
bool        zllm_wtype_from_ggml(uint32_t ggml_type, bool allow_prism_ext,
				 enum zllm_wtype *out_wt);

/*
 * Dequantize one row of k elements from any supported zllm_wtype into FP32.
 * Returns 0 on success or -EINVAL on unsupported type / misaligned k.
 */
int zllm_dequant_row_f32(enum zllm_wtype wt, const void *row, float *dst, uint32_t k);

/*
 * Compute dot(row_w, x_f32) across k elements for any zllm_wtype.
 * Dispatches SIMD primitives via cpu_ops.h.
 */
float zllm_vec_dot_f32(enum zllm_wtype wt, const void *row, const float *x, uint32_t k);

/*
 * CPU GEMV: out[0..n-1] = W[n, k] * x[k] (or += when add_residual is true).
 * Returns 0 on success or negative errno.
 */
int zllm_gemv_cpu_f32(enum zllm_wtype wt, const void *w, uint32_t n, uint32_t k,
		      size_t row_stride, const float *x, float *out, bool add_residual);

/*
 * CPU GEMM: out[m, n] = X[m, k] * W[n, k]^T (or += when add_residual is true).
 * X has row stride ldx, out has row stride ldo.
 */
int zllm_gemm_cpu_f32(enum zllm_wtype wt, const void *w, uint32_t n, uint32_t k,
		      size_t row_stride, const float *x, uint32_t ldx,
		      float *out, uint32_t ldo, uint32_t m, bool add_residual);

/*
 * Sylvester Fast Walsh-Hadamard Transform.
 * zllm_fwht_f32: normalized by 1/sqrt(n) for any power-of-two n >= 2.
 *   forward (inverse == false): H(D * x)
 *   inverse (inverse == true) : D(H * x)
 *   signs may be NULL (treated as all +1). dst may alias src.
 * zllm_fwht_1024_f32: independent 1024-element blocks (n multiple of 1024),
 *   normalized by 1/32.0f per block (Prism/Bonsai Ternary exact layout).
 */
int zllm_fwht_f32(float *dst, const float *src, const int8_t *signs,
		  uint32_t n, bool inverse);
int zllm_fwht_1024_f32(float *dst, const float *src, const int8_t *signs,
		       uint32_t n, bool inverse);

/*
 * Encoding helpers used by NPU weight conversion and self-test model builders.
 */
void zllm_quantize_row_q8_0(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_asmbin_q8_v1(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_asmbin_q8_v2(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q4_0(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_asmbin_q4_v4(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q4_k(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_v4_q4k(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q5_k(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q6_k(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_iq4_nl(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_iq4_xs(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_tq1_0(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_tq2_0(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q1_0(const float *src, void *dst, uint32_t k);
void zllm_quantize_row_q2_0(const float *src, void *dst, uint32_t k);

/* Encode 5 signed trits in {-1, 0, +1} into one GGML TQ1_0 byte. */
uint8_t zllm_tq1_encode_5trits(const int8_t trits[5]);

/* Decode one GGML TQ1_0 byte into 5 signed trits in {-1, 0, +1}. */
void zllm_tq1_decode_5trits(uint8_t byte, int8_t trits[5]);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_QUANT_H */
