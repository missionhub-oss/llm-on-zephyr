/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_W4_H
#define LLM_W4_H

#include <stdint.h>

/* One FP16 scale for each 32 signed nibbles. */
static inline uint64_t w4_stride(uint64_t k)
{
	return k / 32 * 18;
}

/* Q8_0 packed matrices use four-row tiles and k divisible by 128.
 * Their converted lengths are multiples of 32, so rounding the starting
 * offsets down preserves disjoint storage and aligns the NEON loads.
 */
static inline uint64_t w4_offset(uint64_t off)
{
	return (off / 34 * 18) & ~31ULL;
}

/* The matrix starts at src, with k signed bytes and k/32 FP16 scales per row.
 * m must be divisible by four, k by 32. dst must not overlap src.
 */
void w4_pack(uint8_t *dst, const uint8_t *src, uint64_t m, uint64_t k, uint32_t tid, uint32_t nt);

/* Compute rows [r0, r1) of a single-token projection. Both bounds are multiples of four. */
void w4_matmul(const void *packed, const int8_t *xq, const float *xs, float *out,
	       uint64_t k, uint64_t r0, uint64_t r1);

#endif
