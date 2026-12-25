/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_OS_CANVAS_H
#define ZLLM_OS_CANVAS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

#define ZLLM_CANVAS_W          128U
#define ZLLM_CANVAS_H          64U
#define ZLLM_CANVAS_BYTES      (ZLLM_CANVAS_W * ZLLM_CANVAS_H * 3U) /* 24 KiB */

struct zllm_canvas {
	uint8_t  rgb[ZLLM_CANVAS_BYTES];
	uint32_t frame_count;
};

/* Return pointer to default shared 128x64 RGB canvas (24 KiB in .bss). */
struct zllm_canvas *zllm_canvas_default(void);

/* Reset and clear canvas to dark background. */
void zllm_canvas_init(struct zllm_canvas *cv);

/* Primitive drawing operations (strictly clipped to 0..127 x 0..63). */
void zllm_canvas_cls(struct zllm_canvas *cv, uint32_t rgb);
void zllm_canvas_pixel(struct zllm_canvas *cv, int32_t x, int32_t y, uint32_t rgb);
void zllm_canvas_rect(struct zllm_canvas *cv, int32_t x, int32_t y,
		      int32_t w, int32_t h, uint32_t rgb);
void zllm_canvas_box(struct zllm_canvas *cv, int32_t x, int32_t y,
		     int32_t w, int32_t h, uint32_t fill_rgb, uint32_t border_rgb);
void zllm_canvas_line(struct zllm_canvas *cv, int32_t x0, int32_t y0,
		      int32_t x1, int32_t y1, uint32_t rgb);
void zllm_canvas_text(struct zllm_canvas *cv, int32_t x, int32_t y,
		      const char *str, uint32_t rgb);
void zllm_canvas_num(struct zllm_canvas *cv, int32_t x, int32_t y,
		     int32_t val, uint32_t rgb);

/* Pixel query & verification helpers. */
uint32_t zllm_canvas_get_pixel(const struct zllm_canvas *cv, int32_t x, int32_t y);
uint32_t zllm_canvas_count_nonbg(const struct zllm_canvas *cv, uint32_t bg_rgb);
uint32_t zllm_canvas_checksum(const struct zllm_canvas *cv);

/*
 * Render canvas as ANSI 24-bit TrueColor half-block ('▀', U+2580) rows into out.
 * step_x / step_y allow 1:1 (128x32 chars) or 2:2 (64x16 chars) compact output.
 * Returns number of bytes written (excluding NUL terminator).
 */
size_t zllm_canvas_render_ansi(const struct zllm_canvas *cv, char *out, size_t cap,
			       uint32_t step_x, uint32_t step_y);

/*
 * Render compact ASCII luminance summary for CI / non-ANSI terminals.
 * cols <= 128, rows <= 64. Returns bytes written (excluding NUL).
 */
size_t zllm_canvas_render_ascii(const struct zllm_canvas *cv, char *out, size_t cap,
				uint32_t cols, uint32_t rows);

/* Stream rendered canvas directly to Zephyr shell (or stdout when sh == NULL). */
void zllm_canvas_print(const struct zllm_canvas *cv, const struct shell *sh,
		       bool ansi_truecolor);

#endif /* ZLLM_OS_CANVAS_H */
