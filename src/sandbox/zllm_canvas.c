/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_canvas.h"

#include <stdio.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

static struct zllm_canvas g_canvas_default;

/* Compact 5x7 ASCII font (0x20..0x7E, 5 columns per glyph, bit 0 = top row). */
static const uint8_t k_font5x7[95][5] = {
	{ 0x00, 0x00, 0x00, 0x00, 0x00 }, /* ' ' */
	{ 0x00, 0x00, 0x5f, 0x00, 0x00 }, /* '!' */
	{ 0x00, 0x07, 0x00, 0x07, 0x00 }, /* '"' */
	{ 0x14, 0x7f, 0x14, 0x7f, 0x14 }, /* '#' */
	{ 0x24, 0x2a, 0x7f, 0x2a, 0x12 }, /* '$' */
	{ 0x23, 0x13, 0x08, 0x64, 0x62 }, /* '%' */
	{ 0x36, 0x49, 0x55, 0x22, 0x50 }, /* '&' */
	{ 0x00, 0x05, 0x03, 0x00, 0x00 }, /* '\'' */
	{ 0x00, 0x1c, 0x22, 0x41, 0x00 }, /* '(' */
	{ 0x00, 0x41, 0x22, 0x1c, 0x00 }, /* ')' */
	{ 0x14, 0x08, 0x3e, 0x08, 0x14 }, /* '*' */
	{ 0x08, 0x08, 0x3e, 0x08, 0x08 }, /* '+' */
	{ 0x00, 0x50, 0x30, 0x00, 0x00 }, /* ',' */
	{ 0x08, 0x08, 0x08, 0x08, 0x08 }, /* '-' */
	{ 0x00, 0x60, 0x60, 0x00, 0x00 }, /* '.' */
	{ 0x20, 0x10, 0x08, 0x04, 0x02 }, /* '/' */
	{ 0x3e, 0x51, 0x49, 0x45, 0x3e }, /* '0' */
	{ 0x00, 0x42, 0x7f, 0x40, 0x00 }, /* '1' */
	{ 0x42, 0x61, 0x51, 0x49, 0x46 }, /* '2' */
	{ 0x21, 0x41, 0x45, 0x4b, 0x31 }, /* '3' */
	{ 0x18, 0x14, 0x12, 0x7f, 0x10 }, /* '4' */
	{ 0x27, 0x45, 0x45, 0x45, 0x39 }, /* '5' */
	{ 0x3c, 0x4a, 0x49, 0x49, 0x30 }, /* '6' */
	{ 0x01, 0x71, 0x09, 0x05, 0x03 }, /* '7' */
	{ 0x36, 0x49, 0x49, 0x49, 0x36 }, /* '8' */
	{ 0x06, 0x49, 0x49, 0x29, 0x1e }, /* '9' */
	{ 0x00, 0x36, 0x36, 0x00, 0x00 }, /* ':' */
	{ 0x00, 0x56, 0x36, 0x00, 0x00 }, /* ';' */
	{ 0x08, 0x14, 0x22, 0x41, 0x00 }, /* '<' */
	{ 0x14, 0x14, 0x14, 0x14, 0x14 }, /* '=' */
	{ 0x00, 0x41, 0x22, 0x14, 0x08 }, /* '>' */
	{ 0x02, 0x01, 0x51, 0x09, 0x06 }, /* '?' */
	{ 0x32, 0x49, 0x79, 0x41, 0x3e }, /* '@' */
	{ 0x7e, 0x11, 0x11, 0x11, 0x7e }, /* 'A' */
	{ 0x7f, 0x49, 0x49, 0x49, 0x36 }, /* 'B' */
	{ 0x3e, 0x41, 0x41, 0x41, 0x22 }, /* 'C' */
	{ 0x7f, 0x41, 0x41, 0x22, 0x1c }, /* 'D' */
	{ 0x7f, 0x49, 0x49, 0x49, 0x41 }, /* 'E' */
	{ 0x7f, 0x09, 0x09, 0x09, 0x01 }, /* 'F' */
	{ 0x3e, 0x41, 0x49, 0x49, 0x7a }, /* 'G' */
	{ 0x7f, 0x08, 0x08, 0x08, 0x7f }, /* 'H' */
	{ 0x00, 0x41, 0x7f, 0x41, 0x00 }, /* 'I' */
	{ 0x20, 0x40, 0x41, 0x3f, 0x01 }, /* 'J' */
	{ 0x7f, 0x08, 0x14, 0x22, 0x41 }, /* 'K' */
	{ 0x7f, 0x40, 0x40, 0x40, 0x40 }, /* 'L' */
	{ 0x7f, 0x02, 0x0c, 0x02, 0x7f }, /* 'M' */
	{ 0x7f, 0x04, 0x08, 0x10, 0x7f }, /* 'N' */
	{ 0x3e, 0x41, 0x41, 0x41, 0x3e }, /* 'O' */
	{ 0x7f, 0x09, 0x09, 0x09, 0x06 }, /* 'P' */
	{ 0x3e, 0x41, 0x51, 0x21, 0x5e }, /* 'Q' */
	{ 0x7f, 0x09, 0x19, 0x29, 0x46 }, /* 'R' */
	{ 0x46, 0x49, 0x49, 0x49, 0x31 }, /* 'S' */
	{ 0x01, 0x01, 0x7f, 0x01, 0x01 }, /* 'T' */
	{ 0x3f, 0x40, 0x40, 0x40, 0x3f }, /* 'U' */
	{ 0x1f, 0x20, 0x40, 0x20, 0x1f }, /* 'V' */
	{ 0x3f, 0x40, 0x38, 0x40, 0x3f }, /* 'W' */
	{ 0x63, 0x14, 0x08, 0x14, 0x63 }, /* 'X' */
	{ 0x07, 0x08, 0x70, 0x08, 0x07 }, /* 'Y' */
	{ 0x61, 0x51, 0x49, 0x45, 0x43 }, /* 'Z' */
	{ 0x00, 0x7f, 0x41, 0x41, 0x00 }, /* '[' */
	{ 0x02, 0x04, 0x08, 0x10, 0x20 }, /* '\\' */
	{ 0x00, 0x41, 0x41, 0x7f, 0x00 }, /* ']' */
	{ 0x04, 0x02, 0x01, 0x02, 0x04 }, /* '^' */
	{ 0x40, 0x40, 0x40, 0x40, 0x40 }, /* '_' */
	{ 0x00, 0x01, 0x02, 0x04, 0x00 }, /* '`' */
	{ 0x20, 0x54, 0x54, 0x54, 0x78 }, /* 'a' */
	{ 0x7f, 0x48, 0x44, 0x44, 0x38 }, /* 'b' */
	{ 0x38, 0x44, 0x44, 0x44, 0x20 }, /* 'c' */
	{ 0x38, 0x44, 0x44, 0x48, 0x7f }, /* 'd' */
	{ 0x38, 0x54, 0x54, 0x54, 0x18 }, /* 'e' */
	{ 0x08, 0x7e, 0x09, 0x01, 0x02 }, /* 'f' */
	{ 0x0c, 0x52, 0x52, 0x52, 0x3e }, /* 'g' */
	{ 0x7f, 0x08, 0x04, 0x04, 0x78 }, /* 'h' */
	{ 0x00, 0x44, 0x7d, 0x40, 0x00 }, /* 'i' */
	{ 0x20, 0x40, 0x44, 0x3d, 0x00 }, /* 'j' */
	{ 0x7f, 0x10, 0x28, 0x44, 0x00 }, /* 'k' */
	{ 0x00, 0x41, 0x7f, 0x40, 0x00 }, /* 'l' */
	{ 0x7c, 0x04, 0x18, 0x04, 0x78 }, /* 'm' */
	{ 0x7c, 0x08, 0x04, 0x04, 0x78 }, /* 'n' */
	{ 0x38, 0x44, 0x44, 0x44, 0x38 }, /* 'o' */
	{ 0x7c, 0x14, 0x14, 0x14, 0x08 }, /* 'p' */
	{ 0x08, 0x14, 0x14, 0x18, 0x7c }, /* 'q' */
	{ 0x7c, 0x08, 0x04, 0x04, 0x08 }, /* 'r' */
	{ 0x48, 0x54, 0x54, 0x54, 0x20 }, /* 's' */
	{ 0x04, 0x3f, 0x44, 0x40, 0x20 }, /* 't' */
	{ 0x3c, 0x40, 0x40, 0x20, 0x7c }, /* 'u' */
	{ 0x1c, 0x20, 0x40, 0x20, 0x1c }, /* 'v' */
	{ 0x3c, 0x40, 0x30, 0x40, 0x3c }, /* 'w' */
	{ 0x44, 0x28, 0x10, 0x28, 0x44 }, /* 'x' */
	{ 0x0c, 0x50, 0x50, 0x50, 0x3c }, /* 'y' */
	{ 0x44, 0x64, 0x54, 0x4c, 0x44 }, /* 'z' */
	{ 0x00, 0x08, 0x36, 0x41, 0x00 }, /* '{' */
	{ 0x00, 0x00, 0x7f, 0x00, 0x00 }, /* '|' */
	{ 0x00, 0x41, 0x36, 0x08, 0x00 }, /* '}' */
	{ 0x10, 0x08, 0x08, 0x10, 0x08 }, /* '~' */
};

struct zllm_canvas *zllm_canvas_default(void)
{
	return &g_canvas_default;
}

void zllm_canvas_init(struct zllm_canvas *cv)
{
	if (!cv) {
		return;
	}
	memset(cv->rgb, 0, sizeof(cv->rgb));
	cv->frame_count = 0U;
}

void zllm_canvas_cls(struct zllm_canvas *cv, uint32_t rgb)
{
	if (!cv) {
		return;
	}
	uint8_t r = (uint8_t)((rgb >> 16) & 0xFFU);
	uint8_t g = (uint8_t)((rgb >> 8) & 0xFFU);
	uint8_t b = (uint8_t)(rgb & 0xFFU);

	for (size_t i = 0U; i < ZLLM_CANVAS_W * ZLLM_CANVAS_H; ++i) {
		cv->rgb[i * 3U + 0U] = r;
		cv->rgb[i * 3U + 1U] = g;
		cv->rgb[i * 3U + 2U] = b;
	}
	cv->frame_count++;
}

void zllm_canvas_pixel(struct zllm_canvas *cv, int32_t x, int32_t y, uint32_t rgb)
{
	if (!cv || x < 0 || y < 0 || x >= (int32_t)ZLLM_CANVAS_W || y >= (int32_t)ZLLM_CANVAS_H) {
		return;
	}
	size_t off = ((size_t)y * ZLLM_CANVAS_W + (size_t)x) * 3U;

	cv->rgb[off + 0U] = (uint8_t)((rgb >> 16) & 0xFFU);
	cv->rgb[off + 1U] = (uint8_t)((rgb >> 8) & 0xFFU);
	cv->rgb[off + 2U] = (uint8_t)(rgb & 0xFFU);
}

void zllm_canvas_rect(struct zllm_canvas *cv, int32_t x, int32_t y,
		      int32_t w, int32_t h, uint32_t rgb)
{
	if (!cv || w <= 0 || h <= 0) {
		return;
	}
	int32_t x0 = (x < 0) ? 0 : x;
	int32_t y0 = (y < 0) ? 0 : y;
	int32_t x1 = x + w;
	int32_t y1 = y + h;

	if (x1 > (int32_t)ZLLM_CANVAS_W) {
		x1 = (int32_t)ZLLM_CANVAS_W;
	}
	if (y1 > (int32_t)ZLLM_CANVAS_H) {
		y1 = (int32_t)ZLLM_CANVAS_H;
	}
	uint8_t r = (uint8_t)((rgb >> 16) & 0xFFU);
	uint8_t g = (uint8_t)((rgb >> 8) & 0xFFU);
	uint8_t b = (uint8_t)(rgb & 0xFFU);

	for (int32_t py = y0; py < y1; ++py) {
		size_t row = (size_t)py * ZLLM_CANVAS_W;

		for (int32_t px = x0; px < x1; ++px) {
			size_t off = (row + (size_t)px) * 3U;

			cv->rgb[off + 0U] = r;
			cv->rgb[off + 1U] = g;
			cv->rgb[off + 2U] = b;
		}
	}
}

void zllm_canvas_box(struct zllm_canvas *cv, int32_t x, int32_t y,
		     int32_t w, int32_t h, uint32_t fill_rgb, uint32_t border_rgb)
{
	if (!cv || w <= 0 || h <= 0) {
		return;
	}
	zllm_canvas_rect(cv, x, y, w, h, fill_rgb);
	zllm_canvas_rect(cv, x, y, w, 1, border_rgb);
	zllm_canvas_rect(cv, x, y + h - 1, w, 1, border_rgb);
	zllm_canvas_rect(cv, x, y, 1, h, border_rgb);
	zllm_canvas_rect(cv, x + w - 1, y, 1, h, border_rgb);
}

void zllm_canvas_line(struct zllm_canvas *cv, int32_t x0, int32_t y0,
		      int32_t x1, int32_t y1, uint32_t rgb)
{
	if (!cv) {
		return;
	}
	int32_t dx = (x1 >= x0) ? (x1 - x0) : (x0 - x1);
	int32_t sx = (x0 < x1) ? 1 : -1;
	int32_t dy = (y1 >= y0) ? -(y1 - y0) : -(y0 - y1);
	int32_t sy = (y0 < y1) ? 1 : -1;
	int32_t err = dx + dy;

	for (int32_t steps = 0; steps < 512; ++steps) {
		zllm_canvas_pixel(cv, x0, y0, rgb);
		if (x0 == x1 && y0 == y1) {
			break;
		}
		int32_t e2 = 2 * err;

		if (e2 >= dy) {
			err += dy;
			x0 += sx;
		}
		if (e2 <= dx) {
			err += dx;
			y0 += sy;
		}
	}
}

void zllm_canvas_text(struct zllm_canvas *cv, int32_t x, int32_t y,
		      const char *str, uint32_t rgb)
{
	if (!cv || !str) {
		return;
	}
	int32_t cx = x;

	for (const char *p = str; *p != '\0'; ++p) {
		unsigned char ch = (unsigned char)*p;

		if (ch == '\n') {
			cx = x;
			y += 8;
			continue;
		}
		if (ch >= 0x20U && ch <= 0x7EU) {
			const uint8_t *glyph = k_font5x7[ch - 0x20U];

			for (int32_t col = 0; col < 5; ++col) {
				uint8_t bits = glyph[col];

				for (int32_t row = 0; row < 7; ++row) {
					if ((bits & (1U << row)) != 0U) {
						zllm_canvas_pixel(cv, cx + col, y + row, rgb);
					}
				}
			}
		}
		cx += 6;
		if (cx >= (int32_t)ZLLM_CANVAS_W) {
			break;
		}
	}
}

void zllm_canvas_num(struct zllm_canvas *cv, int32_t x, int32_t y,
		     int32_t val, uint32_t rgb)
{
	char buf[16];

	(void)snprintf(buf, sizeof(buf), "%d", (int)val);
	zllm_canvas_text(cv, x, y, buf, rgb);
}

uint32_t zllm_canvas_get_pixel(const struct zllm_canvas *cv, int32_t x, int32_t y)
{
	if (!cv || x < 0 || y < 0 || x >= (int32_t)ZLLM_CANVAS_W || y >= (int32_t)ZLLM_CANVAS_H) {
		return 0U;
	}
	size_t off = ((size_t)y * ZLLM_CANVAS_W + (size_t)x) * 3U;

	return ((uint32_t)cv->rgb[off + 0U] << 16) |
	       ((uint32_t)cv->rgb[off + 1U] << 8) |
	       (uint32_t)cv->rgb[off + 2U];
}

uint32_t zllm_canvas_count_nonbg(const struct zllm_canvas *cv, uint32_t bg_rgb)
{
	if (!cv) {
		return 0U;
	}
	uint8_t br = (uint8_t)((bg_rgb >> 16) & 0xFFU);
	uint8_t bg = (uint8_t)((bg_rgb >> 8) & 0xFFU);
	uint8_t bb = (uint8_t)(bg_rgb & 0xFFU);
	uint32_t cnt = 0U;

	for (size_t i = 0U; i < ZLLM_CANVAS_W * ZLLM_CANVAS_H; ++i) {
		if (cv->rgb[i * 3U + 0U] != br ||
		    cv->rgb[i * 3U + 1U] != bg ||
		    cv->rgb[i * 3U + 2U] != bb) {
			cnt++;
		}
	}
	return cnt;
}

uint32_t zllm_canvas_checksum(const struct zllm_canvas *cv)
{
	if (!cv) {
		return 0U;
	}
	uint32_t h = 2166136261U;

	for (size_t i = 0U; i < ZLLM_CANVAS_BYTES; ++i) {
		h ^= (uint32_t)cv->rgb[i];
		h *= 16777619U;
	}
	return h;
}

static size_t append_str(char *out, size_t pos, size_t cap, const char *s)
{
	while (*s != '\0' && pos + 1U < cap) {
		out[pos++] = *s++;
	}
	if (cap > 0U) {
		out[pos] = '\0';
	}
	return pos;
}

size_t zllm_canvas_render_ansi(const struct zllm_canvas *cv, char *out, size_t cap,
			       uint32_t step_x, uint32_t step_y)
{
	if (!cv || !out || cap == 0U) {
		return 0U;
	}
	if (step_x == 0U) {
		step_x = 1U;
	}
	if (step_y == 0U) {
		step_y = 1U;
	}

	size_t pos = 0U;
	uint32_t row_inc = step_y * 2U;

	out[0] = '\0';
	for (uint32_t y = 0U; y + step_y < ZLLM_CANVAS_H && pos + 48U < cap; y += row_inc) {
		uint32_t last_fg = 0xFFFFFFFFU;
		uint32_t last_bg = 0xFFFFFFFFU;

		for (uint32_t x = 0U; x < ZLLM_CANVAS_W && pos + 44U < cap; x += step_x) {
			uint32_t top = zllm_canvas_get_pixel(cv, (int32_t)x, (int32_t)y);
			uint32_t bot = zllm_canvas_get_pixel(cv, (int32_t)x,
							     (int32_t)(y + step_y));
			char esc[40];

			if (top != last_fg) {
				(void)snprintf(esc, sizeof(esc), "\x1b[38;2;%u;%u;%um",
					       (unsigned)((top >> 16) & 0xFFU),
					       (unsigned)((top >> 8) & 0xFFU),
					       (unsigned)(top & 0xFFU));
				pos = append_str(out, pos, cap, esc);
				last_fg = top;
			}
			if (bot != last_bg) {
				(void)snprintf(esc, sizeof(esc), "\x1b[48;2;%u;%u;%um",
					       (unsigned)((bot >> 16) & 0xFFU),
					       (unsigned)((bot >> 8) & 0xFFU),
					       (unsigned)(bot & 0xFFU));
				pos = append_str(out, pos, cap, esc);
				last_bg = bot;
			}
			/* UTF-8 U+2580 UPPER HALF BLOCK */
			pos = append_str(out, pos, cap, "\xE2\x96\x80");
		}
		pos = append_str(out, pos, cap, "\x1b[0m\n");
	}
	return pos;
}

size_t zllm_canvas_render_ascii(const struct zllm_canvas *cv, char *out, size_t cap,
				uint32_t cols, uint32_t rows)
{
	static const char k_ramp[] = " .:-=+*#%@";

	if (!cv || !out || cap == 0U) {
		return 0U;
	}
	if (cols == 0U || cols > ZLLM_CANVAS_W) {
		cols = 64U;
	}
	if (rows == 0U || rows > ZLLM_CANVAS_H) {
		rows = 16U;
	}

	size_t pos = 0U;

	out[0] = '\0';
	for (uint32_t r = 0U; r < rows && pos + 2U < cap; ++r) {
		uint32_t py = (r * ZLLM_CANVAS_H) / rows;

		for (uint32_t c = 0U; c < cols && pos + 2U < cap; ++c) {
			uint32_t px = (c * ZLLM_CANVAS_W) / cols;
			uint32_t rgb = zllm_canvas_get_pixel(cv, (int32_t)px, (int32_t)py);
			uint32_t rr = (rgb >> 16) & 0xFFU;
			uint32_t gg = (rgb >> 8) & 0xFFU;
			uint32_t bb = rgb & 0xFFU;
			uint32_t lum = (rr * 3U + gg * 6U + bb) / 10U;
			uint32_t idx = (lum * 9U) / 255U;

			out[pos++] = k_ramp[idx];
		}
		out[pos++] = '\n';
		out[pos] = '\0';
	}
	return pos;
}

void zllm_canvas_print(const struct zllm_canvas *cv, const struct shell *sh,
		       bool ansi_truecolor)
{
	if (!cv) {
		return;
	}
	char line[2048];

	if (!ansi_truecolor) {
		(void)zllm_canvas_render_ascii(cv, line, sizeof(line), 64U, 16U);
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
		if (sh != NULL) {
			shell_fprintf(sh, SHELL_NORMAL, "%s", line);
			return;
		}
#else
		(void)sh;
#endif
		printf("%s", line);
		return;
	}

	/* Stream two canvas rows per terminal row using half-block TrueColor (step 2x2). */
	for (uint32_t y = 0U; y + 2U < ZLLM_CANVAS_H; y += 4U) {
		size_t pos = 0U;
		uint32_t last_fg = 0xFFFFFFFFU;
		uint32_t last_bg = 0xFFFFFFFFU;

		line[0] = '\0';
		for (uint32_t x = 0U; x < ZLLM_CANVAS_W && pos + 44U < sizeof(line); x += 2U) {
			uint32_t top = zllm_canvas_get_pixel(cv, (int32_t)x, (int32_t)y);
			uint32_t bot = zllm_canvas_get_pixel(cv, (int32_t)x, (int32_t)(y + 2U));
			char esc[40];

			if (top != last_fg) {
				(void)snprintf(esc, sizeof(esc), "\x1b[38;2;%u;%u;%um",
					       (unsigned)((top >> 16) & 0xFFU),
					       (unsigned)((top >> 8) & 0xFFU),
					       (unsigned)(top & 0xFFU));
				pos = append_str(line, pos, sizeof(line), esc);
				last_fg = top;
			}
			if (bot != last_bg) {
				(void)snprintf(esc, sizeof(esc), "\x1b[48;2;%u;%u;%um",
					       (unsigned)((bot >> 16) & 0xFFU),
					       (unsigned)((bot >> 8) & 0xFFU),
					       (unsigned)(bot & 0xFFU));
				pos = append_str(line, pos, sizeof(line), esc);
				last_bg = bot;
			}
			pos = append_str(line, pos, sizeof(line), "\xE2\x96\x80");
		}
		pos = append_str(line, pos, sizeof(line), "\x1b[0m");
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
		if (sh != NULL) {
			shell_print(sh, "%s", line);
		} else {
			printf("%s\n", line);
		}
#else
		(void)sh;
		printf("%s\n", line);
#endif
	}
}
