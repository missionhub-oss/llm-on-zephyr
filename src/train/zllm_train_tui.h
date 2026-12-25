/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_TRAIN_TUI_H
#define ZLLM_TRAIN_TUI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

#define ZLLM_TUI_COLS           80U
#define ZLLM_TUI_ROWS           24U
#define ZLLM_TUI_PLOT_COLS      70U
#define ZLLM_TUI_PLOT_ROWS      9U
#define ZLLM_TUI_PLOT_PX_W      140U
#define ZLLM_TUI_PLOT_PX_H      36U
#define ZLLM_TUI_MAX_TRAIN_HIST 512U
#define ZLLM_TUI_MAX_VAL_HIST   64U
#define ZLLM_TUI_SAMPLE_CAP     512U

struct zllm_train_tui_info {
	uint32_t    n_layer;
	uint32_t    d_model;
	uint32_t    n_head;
	uint32_t    d_ff;
	uint32_t    vocab_size;
	uint32_t    batch_size;
	uint32_t    seq_len;
	uint32_t    start_step;
	uint32_t    total_steps;
	uint32_t    threads;
	uint64_t    n_params;
	const char *backend_name;
};

struct zllm_train_tui {
	struct zllm_train_tui_info info;
	bool     use_tui;
	bool     has_val;
	uint32_t cur_step;
	uint32_t n_train;
	uint32_t n_val;
	uint32_t sample_step;
	uint32_t sample_len;
	uint64_t step_ns;
	uint64_t elapsed_ns;
	float    last_loss;
	float    last_val;
	float    best_val;
	float    last_gnorm;
	float    last_lr;
	uint32_t train_step[ZLLM_TUI_MAX_TRAIN_HIST];
	float    train_hist[ZLLM_TUI_MAX_TRAIN_HIST];
	uint32_t val_step[ZLLM_TUI_MAX_VAL_HIST];
	float    val_hist[ZLLM_TUI_MAX_VAL_HIST];
	char     sample_buf[ZLLM_TUI_SAMPLE_CAP];
};

/* Initialize dashboard state; emits cursor-hide and initial clear when use_tui is true. */
void zllm_train_tui_init(struct zllm_train_tui *tui,
			 const struct zllm_train_tui_info *info,
			 const struct shell *sh, bool use_tui);

/* Record a completed training step into the loss history ring. */
void zllm_train_tui_record_train(struct zllm_train_tui *tui, uint32_t step1,
				 float loss, float gnorm, float lr,
				 uint64_t step_ns, uint64_t elapsed_ns);

/* Record a validation evaluation loss point. */
void zllm_train_tui_record_val(struct zllm_train_tui *tui, uint32_t step_num,
			       float val_loss);

/* Update the 4-line live sample text box. */
void zllm_train_tui_set_sample(struct zllm_train_tui *tui, uint32_t step_num,
			       const char *text, size_t len);

/* Format a complete 80x24 UTF-8 Braille frame into caller buffer. Returns bytes written. */
size_t zllm_train_tui_format_frame(const struct zllm_train_tui *tui,
				   char *out, size_t out_cap);

/* Render either the 80x24 Braille TUI frame or a single-line compact CI log summary. */
void zllm_train_tui_render(struct zllm_train_tui *tui, const struct shell *sh);

/* Render final frame and restore terminal cursor cleanly when use_tui is true. */
void zllm_train_tui_finish(struct zllm_train_tui *tui, const struct shell *sh);

#endif /* ZLLM_TRAIN_TUI_H */
