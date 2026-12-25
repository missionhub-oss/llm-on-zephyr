/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_train_tui.h"

#include <stdio.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

/* Standard ISO/TR 11548-1 Braille dot bits indexed by (dx * 4 + dy). */
static const uint8_t k_braille_bits[8] = {
	0x01U, 0x02U, 0x04U, 0x40U,
	0x08U, 0x10U, 0x20U, 0x80U,
};

/* Static 16 KiB frame assembly buffer so TUI rendering uses zero heap and minimal stack. */
static char g_tui_frame_buf[16384];

struct tui_writer {
	char  *buf;
	size_t cap;
	size_t len;
	uint32_t vis_col;
};

static void tw_raw(struct tui_writer *w, const char *s)
{
	while (*s != '\0' && w->len + 1U < w->cap) {
		w->buf[w->len++] = *s++;
	}
}

static void tw_char(struct tui_writer *w, char c)
{
	if (w->len + 1U < w->cap) {
		w->buf[w->len++] = c;
		w->vis_col++;
	}
}

static void tw_ascii(struct tui_writer *w, const char *s)
{
	while (*s != '\0' && w->len + 1U < w->cap) {
		w->buf[w->len++] = *s++;
		w->vis_col++;
	}
}

static void tw_utf8(struct tui_writer *w, const char *s, uint32_t vis_width)
{
	tw_raw(w, s);
	w->vis_col += vis_width;
}

static void tw_repeat_utf8(struct tui_writer *w, const char *glyph, uint32_t count)
{
	for (uint32_t i = 0U; i < count; i++) {
		tw_raw(w, glyph);
		w->vis_col++;
	}
}

static void tw_u64(struct tui_writer *w, uint64_t val)
{
	char tmp[24];
	uint32_t n = 0U;

	if (val == 0ULL) {
		tw_char(w, '0');
		return;
	}
	while (val > 0ULL && n < sizeof(tmp)) {
		tmp[n++] = (char)('0' + (val % 10ULL));
		val /= 10ULL;
	}
	while (n > 0U) {
		tw_char(w, tmp[--n]);
	}
}

static void tw_f64_ndp(struct tui_writer *w, double val, uint32_t digits)
{
	if (val < 0.0) {
		val = 0.0;
	}
	uint64_t scale = 1ULL;

	for (uint32_t i = 0U; i < digits; i++) {
		scale *= 10ULL;
	}
	uint64_t scaled = (uint64_t)(val * (double)scale + 0.5);
	uint64_t int_part = scaled / scale;
	uint64_t frac_part = scaled % scale;

	tw_u64(w, int_part);
	tw_char(w, '.');
	char digs[8];

	for (uint32_t i = digits; i > 0U; i--) {
		digs[i - 1U] = (char)('0' + (frac_part % 10ULL));
		frac_part /= 10ULL;
	}
	for (uint32_t i = 0U; i < digits; i++) {
		tw_char(w, digs[i]);
	}
}

static void tw_row_start(struct tui_writer *w)
{
	w->vis_col = 0U;
	tw_utf8(w, "\x1b[36m\xe2\x94\x82\x1b[0m ", 2U);
}

static void tw_row_end(struct tui_writer *w)
{
	tw_raw(w, "\x1b[0m");
	while (w->vis_col < 79U) {
		tw_char(w, ' ');
	}
	tw_raw(w, "\x1b[36m\xe2\x94\x82\x1b[0m\n");
	w->vis_col = 80U;
}

static void tw_hline(struct tui_writer *w, const char *left_glyph,
		     const char *right_glyph, bool add_nl)
{
	w->vis_col = 0U;
	tw_raw(w, "\x1b[36m");
	tw_utf8(w, left_glyph, 1U);
	tw_repeat_utf8(w, "\xe2\x94\x80", 78U);
	tw_utf8(w, right_glyph, 1U);
	tw_raw(w, "\x1b[0m");
	if (add_nl && w->len + 1U < w->cap) {
		w->buf[w->len++] = '\n';
	}
}

static void tui_write_output(const struct shell *sh, const char *data, size_t len)
{
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		size_t off = 0U;

		while (off < len) {
			size_t chunk = len - off;

			if (chunk > 128U) {
				chunk = 128U;
			}
			shell_fprintf(sh, SHELL_NORMAL, "%.*s", (int)chunk, data + off);
			off += chunk;
		}
		return;
	}
#else
	(void)sh;
#endif
	if (len > 0U) {
		(void)fwrite(data, 1U, len, stdout);
		(void)fflush(stdout);
	}
}

static void set_braille_px(uint8_t cells[ZLLM_TUI_PLOT_ROWS * ZLLM_TUI_PLOT_COLS],
			   int32_t px, int32_t py)
{
	if (px < 0) {
		px = 0;
	} else if (px >= (int32_t)ZLLM_TUI_PLOT_PX_W) {
		px = (int32_t)ZLLM_TUI_PLOT_PX_W - 1;
	}
	if (py < 0) {
		py = 0;
	} else if (py >= (int32_t)ZLLM_TUI_PLOT_PX_H) {
		py = (int32_t)ZLLM_TUI_PLOT_PX_H - 1;
	}
	uint32_t cx = (uint32_t)px >> 1;
	uint32_t dx = (uint32_t)px & 1U;
	uint32_t cy = (uint32_t)py >> 2;
	uint32_t dy = (uint32_t)py & 3U;

	cells[cy * ZLLM_TUI_PLOT_COLS + cx] |= k_braille_bits[(dx << 2) | dy];
}

void zllm_train_tui_init(struct zllm_train_tui *tui,
			 const struct zllm_train_tui_info *info,
			 const struct shell *sh, bool use_tui)
{
	if (!tui) {
		return;
	}
	memset(tui, 0, sizeof(*tui));
	if (info) {
		tui->info = *info;
	}
	if (!tui->info.backend_name) {
		tui->info.backend_name = "C11";
	}
	tui->use_tui = use_tui;
	tui->cur_step = tui->info.start_step;
	tui->best_val = 999.0f;

	if (use_tui) {
		static const char k_enter[] = "\x1b[?25l\x1b[2J\x1b[H";

		tui_write_output(sh, k_enter, sizeof(k_enter) - 1U);
	}
}

void zllm_train_tui_record_train(struct zllm_train_tui *tui, uint32_t step1,
				 float loss, float gnorm, float lr,
				 uint64_t step_ns, uint64_t elapsed_ns)
{
	if (!tui) {
		return;
	}
	tui->cur_step = step1;
	tui->last_loss = loss;
	tui->last_gnorm = gnorm;
	tui->last_lr = lr;
	tui->step_ns = step_ns;
	tui->elapsed_ns = elapsed_ns;

	if (tui->n_train < ZLLM_TUI_MAX_TRAIN_HIST) {
		tui->train_step[tui->n_train] = step1;
		tui->train_hist[tui->n_train] = loss;
		tui->n_train++;
	} else {
		/* Compact by 2x averaging when exceeding ring capacity. */
		uint32_t half = ZLLM_TUI_MAX_TRAIN_HIST / 2U;

		for (uint32_t i = 0U; i < half; i++) {
			tui->train_step[i] = tui->train_step[2U * i + 1U];
			tui->train_hist[i] = 0.5f * (tui->train_hist[2U * i] +
						     tui->train_hist[2U * i + 1U]);
		}
		tui->train_step[half] = step1;
		tui->train_hist[half] = loss;
		tui->n_train = half + 1U;
	}
}

void zllm_train_tui_record_val(struct zllm_train_tui *tui, uint32_t step_num,
			       float val_loss)
{
	if (!tui) {
		return;
	}
	tui->last_val = val_loss;
	tui->has_val = true;
	if (val_loss < tui->best_val) {
		tui->best_val = val_loss;
	}
	if (tui->n_val < ZLLM_TUI_MAX_VAL_HIST) {
		tui->val_step[tui->n_val] = step_num;
		tui->val_hist[tui->n_val] = val_loss;
		tui->n_val++;
	} else {
		tui->val_step[ZLLM_TUI_MAX_VAL_HIST - 1U] = step_num;
		tui->val_hist[ZLLM_TUI_MAX_VAL_HIST - 1U] = val_loss;
	}
}

void zllm_train_tui_set_sample(struct zllm_train_tui *tui, uint32_t step_num,
			       const char *text, size_t len)
{
	if (!tui) {
		return;
	}
	tui->sample_step = step_num;
	if (!text || len == 0U) {
		tui->sample_len = 0U;
		tui->sample_buf[0] = '\0';
		return;
	}
	if (len >= ZLLM_TUI_SAMPLE_CAP) {
		len = ZLLM_TUI_SAMPLE_CAP - 1U;
	}
	memcpy(tui->sample_buf, text, len);
	tui->sample_buf[len] = '\0';
	tui->sample_len = (uint32_t)len;
}

size_t zllm_train_tui_format_frame(const struct zllm_train_tui *tui,
				   char *out, size_t out_cap)
{
	if (!tui || !out || out_cap < 256U) {
		return 0U;
	}

	uint8_t braille[ZLLM_TUI_PLOT_ROWS * ZLLM_TUI_PLOT_COLS];
	uint8_t val_mark[ZLLM_TUI_PLOT_ROWS * ZLLM_TUI_PLOT_COLS];
	double bin_sum[ZLLM_TUI_PLOT_PX_W];
	uint32_t bin_cnt[ZLLM_TUI_PLOT_PX_W];

	memset(braille, 0, sizeof(braille));
	memset(val_mark, 0, sizeof(val_mark));
	memset(bin_sum, 0, sizeof(bin_sum));
	memset(bin_cnt, 0, sizeof(bin_cnt));

	/* 1. Compute Y-axis bounds across train and validation loss histories. */
	double lo = 1.0e9;
	double hi = -1.0e9;
	bool any_pt = false;

	for (uint32_t i = 0U; i < tui->n_train; i++) {
		double v = (double)tui->train_hist[i];

		if (v < lo) {
			lo = v;
		}
		if (v > hi) {
			hi = v;
		}
		any_pt = true;
	}
	for (uint32_t i = 0U; i < tui->n_val; i++) {
		double v = (double)tui->val_hist[i];

		if (v < lo) {
			lo = v;
		}
		if (v > hi) {
			hi = v;
		}
		any_pt = true;
	}

	double y_min;
	double y_max;

	if (!any_pt) {
		y_min = 0.0;
		y_max = 5.0;
	} else {
		y_min = lo - 0.15;
		if (y_min < 0.0) {
			y_min = 0.0;
		}
		y_max = hi + 0.15;
		if (y_max - y_min < 0.5) {
			y_max = y_min + 0.5;
		}
	}
	double y_span = y_max - y_min;

	/* 2. Bin train loss points across 140 horizontal sub-pixels and interpolate. */
	uint32_t start_step = tui->info.start_step;
	uint32_t total_steps = tui->info.total_steps;
	uint32_t step_span = (total_steps > start_step + 1U) ? (total_steps - start_step) : 1U;

	for (uint32_t i = 0U; i < tui->n_train; i++) {
		uint32_t rel = (tui->train_step[i] > start_step) ?
			       (tui->train_step[i] - start_step) : 0U;
		uint32_t px = (uint32_t)(((uint64_t)rel * (ZLLM_TUI_PLOT_PX_W - 1U)) /
					 (uint64_t)step_span);

		if (px >= ZLLM_TUI_PLOT_PX_W) {
			px = ZLLM_TUI_PLOT_PX_W - 1U;
		}
		bin_sum[px] += (double)tui->train_hist[i];
		bin_cnt[px]++;
	}

	bool has_prev = false;
	int32_t prev_px = 0;
	int32_t prev_py = 0;

	for (uint32_t px = 0U; px < ZLLM_TUI_PLOT_PX_W; px++) {
		if (bin_cnt[px] == 0U) {
			continue;
		}
		double avg = bin_sum[px] / (double)bin_cnt[px];
		int32_t cur_py = (int32_t)(((y_max - avg) / y_span) * 35.0 + 0.5);

		if (cur_py < 0) {
			cur_py = 0;
		} else if (cur_py >= (int32_t)ZLLM_TUI_PLOT_PX_H) {
			cur_py = (int32_t)ZLLM_TUI_PLOT_PX_H - 1;
		}
		int32_t cur_px = (int32_t)px;

		set_braille_px(braille, cur_px, cur_py);
		if (has_prev) {
			int32_t dx = cur_px - prev_px;
			int32_t dy = cur_py - prev_py;
			int32_t abs_dy = dy < 0 ? -dy : dy;
			int32_t steps = dx > abs_dy ? dx : abs_dy;

			for (int32_t s = 1; s < steps; s++) {
				int32_t ix = prev_px + (dx * s) / steps;
				int32_t iy = prev_py + (dy * s) / steps;

				set_braille_px(braille, ix, iy);
			}
		}
		prev_px = cur_px;
		prev_py = cur_py;
		has_prev = true;
	}

	/* 3. Place validation diamond markers onto 70x9 cell grid. */
	for (uint32_t i = 0U; i < tui->n_val; i++) {
		uint32_t rel = (tui->val_step[i] > start_step) ?
			       (tui->val_step[i] - start_step) : 0U;
		uint32_t cx = (uint32_t)(((uint64_t)rel * (ZLLM_TUI_PLOT_COLS - 1U)) /
					 (uint64_t)step_span);

		if (cx >= ZLLM_TUI_PLOT_COLS) {
			cx = ZLLM_TUI_PLOT_COLS - 1U;
		}
		int32_t cy = (int32_t)(((y_max - (double)tui->val_hist[i]) / y_span) * 8.0 + 0.5);

		if (cy < 0) {
			cy = 0;
		} else if (cy >= (int32_t)ZLLM_TUI_PLOT_ROWS) {
			cy = (int32_t)ZLLM_TUI_PLOT_ROWS - 1;
		}
		val_mark[(uint32_t)cy * ZLLM_TUI_PLOT_COLS + cx] = 1U;
	}

	/* 4. Assemble exact 80x24 ANSI/UTF-8 frame. */
	struct tui_writer w = {
		.buf = out,
		.cap = out_cap,
		.len = 0U,
		.vis_col = 0U,
	};

	if (tui->use_tui) {
		tw_raw(&w, "\x1b[H");
	}

	/* Row 1: Top border */
	tw_hline(&w, "\xe2\x95\xad", "\xe2\x95\xae", true);

	/* Row 2: Title bar */
	tw_row_start(&w);
	tw_raw(&w, "\x1b[1;96m");
	tw_ascii(&w, "zllm-train");
	tw_raw(&w, "\x1b[0m");
	tw_utf8(&w, " \xe2\x94\x82 ", 3U);
	tw_raw(&w, "\x1b[1;97m");
	tw_ascii(&w, "Mini-GPT Trainer");
	tw_raw(&w, "\x1b[0m\x1b[90m");
	tw_ascii(&w, " (Zephyr ARM64, backend=");
	tw_ascii(&w, tui->info.backend_name ? tui->info.backend_name : "C11");
	tw_ascii(&w, ")");
	tw_row_end(&w);

	/* Row 3: Model dimensions, params, batch, threads */
	tw_row_start(&w);
	tw_ascii(&w, "L=");
	tw_u64(&w, tui->info.n_layer);
	tw_ascii(&w, " D=");
	tw_u64(&w, tui->info.d_model);
	tw_ascii(&w, " H=");
	tw_u64(&w, tui->info.n_head);
	tw_ascii(&w, " FF=");
	tw_u64(&w, tui->info.d_ff);
	tw_ascii(&w, " V=");
	tw_u64(&w, tui->info.vocab_size);
	tw_utf8(&w, " \xe2\x94\x82 ", 3U);
	tw_ascii(&w, "params=");
	tw_u64(&w, tui->info.n_params);
	tw_utf8(&w, " \xe2\x94\x82 ", 3U);
	tw_ascii(&w, "B=");
	tw_u64(&w, tui->info.batch_size);
	tw_ascii(&w, " T=");
	tw_u64(&w, tui->info.seq_len);
	tw_utf8(&w, " \xe2\x94\x82 ", 3U);
	tw_ascii(&w, "thr=");
	tw_u64(&w, tui->info.threads);
	tw_row_end(&w);

	/* Row 4: Divider */
	tw_hline(&w, "\xe2\x94\x9c", "\xe2\x94\xa4", true);

	/* Row 5: Chart header & legend */
	tw_row_start(&w);
	tw_raw(&w, "\x1b[1;97m");
	tw_ascii(&w, "Loss Curve (");
	tw_u64(&w, start_step);
	tw_ascii(&w, "..");
	tw_raw(&w, "\x1b[0m");
	tw_u64(&w, total_steps);
	tw_ascii(&w, ")    ");
	tw_raw(&w, "\x1b[91m");
	tw_utf8(&w, "\xe2\xa3\xbf", 1U);
	tw_raw(&w, "\x1b[93m");
	tw_utf8(&w, "\xe2\xa3\xbf", 1U);
	tw_raw(&w, "\x1b[92m");
	tw_utf8(&w, "\xe2\xa3\xbf", 1U);
	tw_raw(&w, "\x1b[0m");
	tw_ascii(&w, " train   ");
	tw_raw(&w, "\x1b[1;96m");
	tw_utf8(&w, "\xe2\x97\x86", 1U);
	tw_raw(&w, "\x1b[0m");
	tw_ascii(&w, " val");
	if (tui->has_val) {
		tw_ascii(&w, "    best_val=");
		tw_f64_ndp(&w, (double)tui->best_val, 4U);
	}
	tw_row_end(&w);

	/* Rows 6..14: 9 Braille chart rows (140x36 sub-pixel grid) */
	for (uint32_t cy = 0U; cy < ZLLM_TUI_PLOT_ROWS; cy++) {
		tw_row_start(&w);
		tw_raw(&w, "\x1b[90m");
		if ((cy & 1U) == 0U) {
			double y_val = y_max - ((double)cy * y_span) / 8.0;

			tw_f64_ndp(&w, y_val, 2U);
			while (w.vis_col < 7U) {
				tw_char(&w, ' ');
			}
			tw_utf8(&w, "\xe2\x94\xa4", 1U);
		} else {
			while (w.vis_col < 7U) {
				tw_char(&w, ' ');
			}
			tw_utf8(&w, "\xe2\x94\x82", 1U);
		}
		tw_raw(&w, "\x1b[0m");

		for (uint32_t cx = 0U; cx < ZLLM_TUI_PLOT_COLS; cx++) {
			uint32_t idx = cy * ZLLM_TUI_PLOT_COLS + cx;

			if (val_mark[idx] != 0U) {
				tw_raw(&w, "\x1b[1;96m");
				tw_utf8(&w, "\xe2\x97\x86", 1U);
				tw_raw(&w, "\x1b[0m");
			} else if (braille[idx] != 0U) {
				uint8_t m = braille[idx];
				char br[4];

				if (cy <= 2U) {
					tw_raw(&w, "\x1b[91m");
				} else if (cy <= 5U) {
					tw_raw(&w, "\x1b[93m");
				} else {
					tw_raw(&w, "\x1b[92m");
				}
				br[0] = (char)0xE2U;
				br[1] = (char)(0xA0U | (m >> 6));
				br[2] = (char)(0x80U | (m & 0x3FU));
				br[3] = '\0';
				tw_utf8(&w, br, 1U);
				tw_raw(&w, "\x1b[0m");
			} else if (((cy & 1U) == 0U) && ((cx & 3U) == 0U)) {
				tw_raw(&w, "\x1b[90m");
				tw_utf8(&w, "\xc2\xb7", 1U);
				tw_raw(&w, "\x1b[0m");
			} else {
				tw_char(&w, ' ');
			}
		}
		tw_row_end(&w);
	}

	/* Row 15: X-axis */
	tw_row_start(&w);
	tw_raw(&w, "\x1b[90m");
	while (w.vis_col < 7U) {
		tw_char(&w, ' ');
	}
	tw_utf8(&w, "\xe2\x94\x94", 1U);
	tw_ascii(&w, "step ");
	tw_u64(&w, start_step);
	tw_char(&w, ' ');
	while (w.vis_col < 40U) {
		tw_utf8(&w, "\xe2\x94\x80", 1U);
	}
	tw_char(&w, ' ');
	tw_u64(&w, start_step + ((total_steps > start_step) ?
				 ((total_steps - start_step) / 2U) : 0U));
	tw_char(&w, ' ');
	while (w.vis_col < 71U) {
		tw_utf8(&w, "\xe2\x94\x80", 1U);
	}
	tw_char(&w, ' ');
	tw_u64(&w, total_steps);
	tw_row_end(&w);

	/* Row 16: Divider */
	tw_hline(&w, "\xe2\x94\x9c", "\xe2\x94\xa4", true);

	/* Row 17: Step progress bar (28 cols) + elapsed time */
	tw_row_start(&w);
	tw_raw(&w, "\x1b[1;97m");
	tw_ascii(&w, "Step ");
	tw_u64(&w, tui->cur_step);
	tw_char(&w, '/');
	tw_u64(&w, total_steps);
	tw_raw(&w, "\x1b[0m");
	tw_ascii(&w, " [");

	uint32_t denom = (total_steps > 0U) ? total_steps : 1U;
	uint32_t filled = (uint32_t)(((uint64_t)tui->cur_step * 28ULL) / (uint64_t)denom);

	if (filled > 28U) {
		filled = 28U;
	}
	tw_raw(&w, "\x1b[92m");
	tw_repeat_utf8(&w, "\xe2\x96\x88", filled);
	tw_raw(&w, "\x1b[90m");
	tw_repeat_utf8(&w, "\xe2\x96\x91", 28U - filled);
	tw_raw(&w, "\x1b[0m");
	tw_ascii(&w, "] ");

	uint32_t pct = (uint32_t)(((uint64_t)tui->cur_step * 100ULL) / (uint64_t)denom);

	if (pct > 100U) {
		pct = 100U;
	}
	tw_u64(&w, pct);
	tw_char(&w, '%');
	tw_utf8(&w, " \xe2\x94\x82 ", 3U);
	tw_ascii(&w, "elapsed ");
	tw_f64_ndp(&w, (double)tui->elapsed_ns / 1.0e9, 1U);
	tw_char(&w, 's');
	tw_row_end(&w);

	/* Row 18: Metrics footer */
	tw_row_start(&w);
	tw_ascii(&w, "loss=");
	tw_raw(&w, "\x1b[1;93m");
	tw_f64_ndp(&w, (double)tui->last_loss, 4U);
	tw_raw(&w, "\x1b[0m");
	tw_ascii(&w, "  val=");
	if (tui->has_val) {
		tw_raw(&w, "\x1b[1;96m");
		tw_f64_ndp(&w, (double)tui->last_val, 4U);
		tw_raw(&w, "\x1b[0m");
		tw_ascii(&w, "  best=");
		tw_raw(&w, "\x1b[92m");
		tw_f64_ndp(&w, (double)tui->best_val, 4U);
		tw_raw(&w, "\x1b[0m");
	} else {
		tw_ascii(&w, "----  best=----");
	}
	tw_ascii(&w, "  gnorm=");
	tw_f64_ndp(&w, (double)tui->last_gnorm, 2U);
	tw_ascii(&w, "  lr=");
	tw_f64_ndp(&w, (double)tui->last_lr, 6U);
	tw_ascii(&w, "  ");
	uint64_t tps = 0ULL;

	if (tui->step_ns > 0ULL) {
		uint64_t bt = (uint64_t)tui->info.batch_size * (uint64_t)tui->info.seq_len;

		tps = (uint64_t)(((double)bt * 1.0e9) / (double)tui->step_ns);
	}
	tw_raw(&w, "\x1b[1;92m");
	tw_u64(&w, tps);
	tw_ascii(&w, " tok/s");
	tw_row_end(&w);

	/* Row 19: Live sample divider */
	w.vis_col = 0U;
	tw_raw(&w, "\x1b[36m");
	tw_utf8(&w, "\xe2\x94\x9c\xe2\x94\x80", 2U);
	tw_char(&w, ' ');
	tw_raw(&w, "\x1b[1;97m");
	tw_ascii(&w, "Live Sample (step ");
	tw_u64(&w, tui->sample_step);
	tw_char(&w, ')');
	tw_raw(&w, "\x1b[36m");
	tw_char(&w, ' ');
	while (w.vis_col < 79U) {
		tw_utf8(&w, "\xe2\x94\x80", 1U);
	}
	tw_utf8(&w, "\xe2\x94\xa4", 1U);
	tw_raw(&w, "\x1b[0m\n");

	/* Rows 20..23: 4 lines of generated sample */
	uint32_t pos = 0U;

	while (pos < tui->sample_len && tui->sample_buf[pos] == '\n') {
		pos++;
	}
	for (uint32_t line = 0U; line < 4U; line++) {
		tw_row_start(&w);
		if (tui->sample_len == 0U) {
			if (line == 0U) {
				tw_raw(&w, "\x1b[90m");
				tw_ascii(&w, "(awaiting first sample...)");
			}
		} else {
			tw_raw(&w, "\x1b[97m");
			while (pos < tui->sample_len && w.vis_col < 78U) {
				unsigned char ch = (unsigned char)tui->sample_buf[pos++];

				if (ch == '\n') {
					break;
				}
				if (ch >= 32U && ch <= 126U) {
					tw_char(&w, (char)ch);
				}
			}
		}
		tw_row_end(&w);
	}

	/* Row 24: Bottom border (no trailing newline in TUI mode to prevent 80x24 scroll). */
	tw_hline(&w, "\xe2\x95\xb0", "\xe2\x95\xaf", !tui->use_tui);
	out[w.len] = '\0';
	return w.len;
}

void zllm_train_tui_render(struct zllm_train_tui *tui, const struct shell *sh)
{
	if (!tui) {
		return;
	}
	if (tui->use_tui) {
		size_t n = zllm_train_tui_format_frame(tui, g_tui_frame_buf,
						       sizeof(g_tui_frame_buf));

		tui_write_output(sh, g_tui_frame_buf, n);
		return;
	}

	/* Compact single-line summary for non-TTY / CI logs. */
	uint64_t tps = 0ULL;

	if (tui->step_ns > 0ULL) {
		uint64_t bt = (uint64_t)tui->info.batch_size * (uint64_t)tui->info.seq_len;

		tps = (uint64_t)(((double)bt * 1.0e9) / (double)tui->step_ns);
	}
	char line[192];
	int n;

	if (tui->has_val) {
		n = snprintf(line, sizeof(line),
			     "[zllm-train] step %u/%u loss=%.4f val=%.4f best=%.4f "
			     "gnorm=%.2f lr=%.6f %llu tok/s\n",
			     tui->cur_step, tui->info.total_steps,
			     (double)tui->last_loss, (double)tui->last_val,
			     (double)tui->best_val, (double)tui->last_gnorm,
			     (double)tui->last_lr, (unsigned long long)tps);
	} else {
		n = snprintf(line, sizeof(line),
			     "[zllm-train] step %u/%u loss=%.4f gnorm=%.2f "
			     "lr=%.6f %llu tok/s\n",
			     tui->cur_step, tui->info.total_steps,
			     (double)tui->last_loss, (double)tui->last_gnorm,
			     (double)tui->last_lr, (unsigned long long)tps);
	}
	if (n > 0) {
		size_t out_len = ((size_t)n < sizeof(line)) ? (size_t)n : (sizeof(line) - 1U);

		tui_write_output(sh, line, out_len);
	}
}

void zllm_train_tui_finish(struct zllm_train_tui *tui, const struct shell *sh)
{
	if (!tui) {
		return;
	}
	zllm_train_tui_render(tui, sh);
	if (tui->use_tui) {
		static const char k_leave[] = "\x1b[25;1H\x1b[?25h\n";

		tui_write_output(sh, k_leave, sizeof(k_leave) - 1U);
	}
}
