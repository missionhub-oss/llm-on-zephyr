/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_dcomp.h"

#include <string.h>

/* Canonical LSB-first prefix codes matching RK3588 CNA normal-mode DCOMP hardware. */
static const uint8_t dcomp_patterns[8] = { 0U, 1U, 7U, 3U, 6U, 10U, 18U, 2U };
static const uint8_t dcomp_lengths[8]  = { 2U, 2U, 3U, 3U, 3U,  4U,  5U, 5U };

static inline size_t dcomp_align64(size_t x)
{
	return (x + 63U) & ~(size_t)63U;
}

static inline bool dcomp_valid_shape(uint32_t tile_n, uint32_t k)
{
	if (tile_n == 0U || k == 0U || (tile_n % 32U) != 0U || (k % 32U) != 0U) {
		return false;
	}
	uint64_t elems = (uint64_t)tile_n * (uint64_t)k;

	return elems <= ((uint64_t)SIZE_MAX / 16U) && elems <= (uint64_t)UINT32_MAX;
}

static inline uint32_t dcomp_magnitude(uint32_t residual)
{
	return (residual < 128U) ? residual : (255U - residual);
}

static inline uint32_t dcomp_width(uint32_t mag)
{
	return (mag != 0U) ? (32U - (uint32_t)__builtin_clz(mag)) : 0U;
}

int rknpu_dcomp_plan_lane(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			  uint32_t lane, struct rknpu_dcomp_lane_plan *plan_out)
{
	if (!native_tile || !plan_out || lane >= RKNPU_DCOMP_LANES ||
	    !dcomp_valid_shape(tile_n, k)) {
		return -1;
	}

	uint32_t hist[256];

	memset(hist, 0, sizeof(hist));

	const uint32_t nb_count = tile_n / 32U;
	const uint32_t kb_count = k / 32U;
	const uint32_t parity = lane >> 3U;
	const uint32_t quad_off = (lane & 7U) * 4U;
	const uint8_t *src = (const uint8_t *)native_tile;

	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t kb = 0U; kb < kb_count; ++kb) {
			const uint8_t *blk = src + ((size_t)nb * kb_count + kb) * 1024U;

			for (uint32_t half = 0U; half < 2U; ++half) {
				const uint8_t *hp = blk + (size_t)half * 512U +
						    (size_t)parity * 32U + quad_off;

				for (uint32_t group = 0U; group < 8U; ++group) {
					const uint8_t *p = hp + (size_t)group * 64U;

					hist[p[0]]++;
					hist[p[1]]++;
					hist[p[2]]++;
					hist[p[3]]++;
				}
			}
		}
	}

	/* Find modal byte (tie-break: smallest byte value). */
	uint32_t modal = 0U;
	uint32_t modal_cnt = hist[0];

	for (uint32_t b = 1U; b < 256U; ++b) {
		if (hist[b] > modal_cnt) {
			modal_cnt = hist[b];
			modal = b;
		}
	}

	uint64_t whist[8];

	memset(whist, 0, sizeof(whist));
	for (uint32_t b = 0U; b < 256U; ++b) {
		if (hist[b] == 0U) {
			continue;
		}
		uint32_t r = (uint8_t)(b - modal);
		uint32_t w = dcomp_width(dcomp_magnitude(r));

		whist[w] += (uint64_t)hist[b];
	}

	/* Sort widths 0..7 descending by frequency (tie-break: smaller width). */
	uint8_t book[8] = { 0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U };

	for (uint32_t i = 1U; i < 8U; ++i) {
		uint8_t key = book[i];
		uint64_t key_cnt = whist[key];
		uint32_t j = i;

		while (j > 0U) {
			uint8_t prev = book[j - 1U];
			uint64_t prev_cnt = whist[prev];

			if (prev_cnt > key_cnt || (prev_cnt == key_cnt && prev < key)) {
				break;
			}
			book[j] = prev;
			j--;
		}
		book[j] = key;
	}

	uint8_t inverse[8];

	for (uint32_t i = 0U; i < 8U; ++i) {
		inverse[book[i]] = (uint8_t)i;
	}

	uint64_t bits = 128ULL; /* 16-byte lane header */

	for (uint32_t w = 0U; w < 8U; ++w) {
		uint32_t code_bits = (uint32_t)dcomp_lengths[inverse[w]] + 1U +
				     ((w > 1U) ? (w - 1U) : 0U);

		bits += whist[w] * (uint64_t)code_bits;
	}

	uint64_t blocks = (bits + 127ULL) / 128ULL;

	if (blocks < 8ULL) {
		blocks = 8ULL;
	}
	if (blocks - 1ULL > (uint64_t)UINT32_MAX) {
		return -1;
	}

	uint64_t raw_lane_bytes = blocks * 16ULL;

	if (raw_lane_bytes > (uint64_t)UINT32_MAX - 63ULL) {
		return -1;
	}

	plan_out->amount = (uint32_t)(blocks - 1ULL);
	plan_out->lane_bytes = (uint32_t)dcomp_align64((size_t)raw_lane_bytes);
	plan_out->modal = (uint8_t)modal;
	memcpy(plan_out->book, book, sizeof(book));
	memcpy(plan_out->inverse, inverse, sizeof(inverse));
	return 0;
}

void rknpu_dcomp_emit_lane(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			   uint32_t lane, const struct rknpu_dcomp_lane_plan *plan,
			   uint8_t *lane_dst)
{
	uint16_t symbol[256];
	uint8_t nbits[256];
	const uint32_t modal = plan->modal;

	for (uint32_t b = 0U; b < 256U; ++b) {
		uint32_t r = (uint8_t)(b - modal);
		uint32_t mag = dcomp_magnitude(r);
		uint32_t w = dcomp_width(mag);
		uint32_t idx = plan->inverse[w];
		uint32_t prefix = dcomp_lengths[idx];
		uint32_t sym = (uint32_t)dcomp_patterns[idx] |
			       ((r >= 128U ? 1U : 0U) << prefix);

		if (w > 1U) {
			sym |= (mag & ((1U << (w - 1U)) - 1U)) << (prefix + 1U);
		}
		symbol[b] = (uint16_t)sym;
		nbits[b] = (uint8_t)(prefix + 1U + ((w > 1U) ? (w - 1U) : 0U));
	}

	/* Write 16-byte lane header. */
	memset(lane_dst, 0, 16U);
	lane_dst[1] = plan->modal;
	for (uint32_t i = 0U; i < 8U; ++i) {
		lane_dst[4U + (i >> 1U)] |= (uint8_t)(plan->book[i] << ((i & 1U) * 4U));
	}

	const uint32_t nb_count = tile_n / 32U;
	const uint32_t kb_count = k / 32U;
	const uint32_t parity = lane >> 3U;
	const uint32_t quad_off = (lane & 7U) * 4U;
	const uint8_t *src = (const uint8_t *)native_tile;

	uint64_t bitbuf = 0ULL;
	uint32_t bitcnt = 0U;
	size_t out_byte = 16U;

	for (uint32_t nb = 0U; nb < nb_count; ++nb) {
		for (uint32_t kb = 0U; kb < kb_count; ++kb) {
			const uint8_t *blk = src + ((size_t)nb * kb_count + kb) * 1024U;

			for (uint32_t half = 0U; half < 2U; ++half) {
				const uint8_t *hp = blk + (size_t)half * 512U +
						    (size_t)parity * 32U + quad_off;

				for (uint32_t group = 0U; group < 8U; ++group) {
					const uint8_t *p = hp + (size_t)group * 64U;

					for (uint32_t j = 0U; j < 4U; ++j) {
						uint8_t b = p[j];

						bitbuf |= ((uint64_t)symbol[b]) << bitcnt;
						bitcnt += nbits[b];
						if (bitcnt >= 32U) {
							uint32_t word = (uint32_t)bitbuf;

							memcpy(lane_dst + out_byte, &word,
							       sizeof(word));
							out_byte += 4U;
							bitbuf >>= 32U;
							bitcnt -= 32U;
						}
					}
				}
			}
		}
	}

	while (bitcnt > 0U) {
		lane_dst[out_byte++] = (uint8_t)(bitbuf & 0xffU);
		bitbuf >>= 8U;
		bitcnt = (bitcnt >= 8U) ? (bitcnt - 8U) : 0U;
	}

	if (out_byte < (size_t)plan->lane_bytes) {
		memset(lane_dst + out_byte, 0, (size_t)plan->lane_bytes - out_byte);
	}
}

size_t rknpu_dcomp_encode_tile(const int8_t *native_tile, uint32_t tile_n, uint32_t k,
			       uint8_t *dst, size_t dst_cap, uint32_t amounts_out[16],
			       bool *compressed_out)
{
	if (!native_tile || !dst || !amounts_out || !compressed_out ||
	    !dcomp_valid_shape(tile_n, k)) {
		return 0U;
	}

	const size_t raw_bytes = (size_t)tile_n * (size_t)k;
	struct rknpu_dcomp_lane_plan plans[RKNPU_DCOMP_LANES];
	size_t lane_off[RKNPU_DCOMP_LANES];
	size_t total_bytes = 0U;

	for (uint32_t lane = 0U; lane < RKNPU_DCOMP_LANES; ++lane) {
		if (rknpu_dcomp_plan_lane(native_tile, tile_n, k, lane, &plans[lane]) != 0) {
			return 0U;
		}
		if (total_bytes > SIZE_MAX - (size_t)plans[lane].lane_bytes) {
			return 0U;
		}
		lane_off[lane] = total_bytes;
		total_bytes += (size_t)plans[lane].lane_bytes;
	}

	if (total_bytes < raw_bytes) {
		if (dst_cap < total_bytes) {
			return 0U;
		}
		for (uint32_t lane = 0U; lane < RKNPU_DCOMP_LANES; ++lane) {
			rknpu_dcomp_emit_lane(native_tile, tile_n, k, lane, &plans[lane],
					      dst + lane_off[lane]);
			amounts_out[lane] = plans[lane].amount;
		}
		*compressed_out = true;
		return total_bytes;
	}

	/* Compressed stream is not smaller than raw native bytes; store raw fallback. */
	if (dst_cap < raw_bytes) {
		return 0U;
	}
	memcpy(dst, native_tile, raw_bytes);
	memset(amounts_out, 0, RKNPU_DCOMP_LANES * sizeof(uint32_t));
	*compressed_out = false;
	return raw_bytes;
}
