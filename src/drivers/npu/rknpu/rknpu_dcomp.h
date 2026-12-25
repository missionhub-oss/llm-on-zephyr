/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_DCOMP_H
#define LLM_ON_ZEPHYR_RKNPU_DCOMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Normal-mode 16-lane CNA DCOMP enable value for REG_CNA_DCOMP_REGNUM. */
#define RKNPU_DCOMP_NORMAL_REGNUM 0x55555555U
#define RKNPU_DCOMP_LANES         16U

#ifdef __cplusplus
extern "C" {
#endif

struct rknpu_dcomp_tile {
	uint32_t offset;      /* 64B-aligned byte offset in packed weight buffer */
	uint32_t bytes;       /* Total 64B-aligned encoded bytes */
	uint32_t amounts[16]; /* REG_CNA_DCOMP_AMOUNT0..15 */
	bool     compressed;  /* true if DCOMP smaller than raw, else raw fallback */
};

/* Per-lane compression metadata produced by rknpu_dcomp_plan_lane(). */
struct rknpu_dcomp_lane_plan {
	uint32_t amount;      /* Value for REG_CNA_DCOMP_AMOUNTn (blocks - 1) */
	uint32_t lane_bytes;  /* 64B-aligned encoded byte size for this lane */
	uint8_t  modal;       /* Modal byte subtracted to form residuals */
	uint8_t  book[8];     /* Width codebook sorted by descending frequency */
	uint8_t  inverse[8];  /* Inverse map: width -> codebook slot */
};

/*
 * Analyze one lane (0..15) of a native INT8 weight tile [tile_n/32, k/32, 32, 32]
 * and compute its modal residual codebook, hardware amount register, and 64B-aligned
 * output byte size. Returns 0 on success or -1 on invalid arguments.
 */
int rknpu_dcomp_plan_lane(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			  uint32_t lane, struct rknpu_dcomp_lane_plan *plan_out);

/*
 * Emit one lane (0..15) into lane_dst (must hold at least plan->lane_bytes bytes)
 * using the plan computed by rknpu_dcomp_plan_lane().
 */
void rknpu_dcomp_emit_lane(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			   uint32_t lane, const struct rknpu_dcomp_lane_plan *plan,
			   uint8_t *lane_dst);

/*
 * Compress a native INT8 weight tile [tile_n/32, k/32, 32, 32] into dst using
 * the RK3588 CNA normal-mode 16-lane lossless Huffman codec.
 *
 * If the compressed size is >= raw size (tile_n * k), copies raw native bytes
 * into dst, zeroes amounts_out, and sets *compressed_out = false.
 *
 * Zero heap allocation. Returns 64B-aligned byte count written to dst, or 0
 * on invalid shape or insufficient dst_cap.
 */
size_t rknpu_dcomp_encode_tile(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			       uint8_t *dst, size_t dst_cap, uint32_t amounts_out[16],
			       bool *compressed_out);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_DCOMP_H */
