/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_OS_THEME_H
#define ZLLM_OS_THEME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ZLLM_THEME_PRESET_COUNT 6U

struct zllm_theme_palette {
	char     name[16];
	uint32_t bg;
	uint32_t panel;
	uint32_t chat;
	uint32_t bar;
	uint32_t border;
	uint32_t border_focus;
	uint32_t text;
	uint32_t muted;
	uint32_t accent;
	uint32_t think;
	uint32_t warn;
	uint32_t err;
	uint32_t ok;
	uint32_t teal;
};

/* Initialize live RAM palette to the default dark preset. */
void zllm_theme_init(void);

/* Access current live theme palette (read-only view). */
const struct zllm_theme_palette *zllm_theme_current(void);

/* Switch live theme to one of: default, matrix, doom, cyberpunk, amber, solar. */
int zllm_theme_set_preset(const char *name);

/* Update a theme key (preset/theme/accent/background/panel/border/text/think/warn/ok/err). */
int zllm_theme_set_custom(const char *key, const char *value);

/* Parse #RRGGBB, 0xRRGGBB, RRGGBB, #RGB, or friendly color names into 0x00RRGGBB. */
int zllm_theme_parse_rgb(const char *str, uint32_t *rgb_out);

/* Return preset name for index 0..(ZLLM_THEME_PRESET_COUNT - 1), or NULL. */
const char *zllm_theme_preset_name(uint32_t idx);

/* Format active theme state into JSON string in buf. Returns bytes written (excluding NUL). */
size_t zllm_theme_info(char *buf, size_t cap);

/* Emit 24-bit ANSI TrueColor foreground/background escape sequences. */
size_t zllm_theme_ansi_fg(uint32_t rgb, char *buf, size_t cap);
size_t zllm_theme_ansi_bg(uint32_t rgb, char *buf, size_t cap);

#endif /* ZLLM_OS_THEME_H */
