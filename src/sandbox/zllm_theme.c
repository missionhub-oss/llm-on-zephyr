/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_theme.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

static const struct zllm_theme_palette k_presets[ZLLM_THEME_PRESET_COUNT] = {
	{
		.name = "default",
		.bg = 0x090d14U,
		.panel = 0x0f1520U,
		.chat = 0x0d1117U,
		.bar = 0x131b29U,
		.border = 0x243247U,
		.border_focus = 0x38bdf8U,
		.text = 0xe6edf3U,
		.muted = 0x7d8ea3U,
		.accent = 0x38bdf8U,
		.think = 0xa78bfaU,
		.warn = 0xf59e0bU,
		.err = 0xf43f5eU,
		.ok = 0x4ade80U,
		.teal = 0x22d3eeU,
	},
	{
		.name = "matrix",
		.bg = 0x020a04U,
		.panel = 0x061a0bU,
		.chat = 0x041207U,
		.bar = 0x08220fU,
		.border = 0x14532dU,
		.border_focus = 0x00ff88U,
		.text = 0xd1fae5U,
		.muted = 0x4ade80U,
		.accent = 0x00ff88U,
		.think = 0x34d399U,
		.warn = 0xa3e635U,
		.err = 0xff4466U,
		.ok = 0x00e676U,
		.teal = 0x22ff99U,
	},
	{
		.name = "doom",
		.bg = 0x120608U,
		.panel = 0x1d0b0eU,
		.chat = 0x17080bU,
		.bar = 0x260e12U,
		.border = 0x5c1c24U,
		.border_focus = 0xff2a40U,
		.text = 0xfde8e8U,
		.muted = 0xc08088U,
		.accent = 0xff2a40U,
		.think = 0xe879f9U,
		.warn = 0xfb923cU,
		.err = 0xff1744U,
		.ok = 0xfacc15U,
		.teal = 0xff6b35U,
	},
	{
		.name = "cyberpunk",
		.bg = 0x0b0618U,
		.panel = 0x140c29U,
		.chat = 0x100921U,
		.bar = 0x1b1038U,
		.border = 0x4c1d95U,
		.border_focus = 0xff2a9dU,
		.text = 0xf5f3ffU,
		.muted = 0xa78bfaU,
		.accent = 0xff2a9dU,
		.think = 0xc084fcU,
		.warn = 0xfacc15U,
		.err = 0xff3366U,
		.ok = 0x00ffaaU,
		.teal = 0x00f0ffU,
	},
	{
		.name = "amber",
		.bg = 0x100b02U,
		.panel = 0x1b1305U,
		.chat = 0x150e03U,
		.bar = 0x241906U,
		.border = 0x593d0dU,
		.border_focus = 0xffb000U,
		.text = 0xfef3c7U,
		.muted = 0xb48a38U,
		.accent = 0xffb000U,
		.think = 0xd97706U,
		.warn = 0xf59e0bU,
		.err = 0xef4444U,
		.ok = 0xfde047U,
		.teal = 0xffcc33U,
	},
	{
		.name = "solar",
		.bg = 0x002b36U,
		.panel = 0x073642U,
		.chat = 0x032f3aU,
		.bar = 0x0a3c4aU,
		.border = 0x245966U,
		.border_focus = 0x2aa198U,
		.text = 0xeee8d5U,
		.muted = 0x93a1a1U,
		.accent = 0x2aa198U,
		.think = 0x6c71c4U,
		.warn = 0xcb4b16U,
		.err = 0xdc322fU,
		.ok = 0x859900U,
		.teal = 0x268bd2U,
	},
};

struct named_color {
	const char *name;
	uint32_t    rgb;
};

static const struct named_color k_named_colors[] = {
	{ "neon green",  0x00ff88U },
	{ "green",       0x00ff66U },
	{ "matrix dark", 0x020a04U },
	{ "matrix",      0x020a04U },
	{ "red",         0xff2a40U },
	{ "cyan",        0x38bdf8U },
	{ "blue",        0x3b82f6U },
	{ "amber",       0xf59e0bU },
	{ "orange",      0xff8800U },
	{ "magenta",     0xff2a9dU },
	{ "pink",        0xec4899U },
	{ "purple",      0xa78bfaU },
	{ "white",       0xffffffU },
	{ "black",       0x05070bU },
	{ "dark",        0x090d14U },
};

static struct zllm_theme_palette g_theme;
static bool g_theme_initialized;

static bool streq_ci(const char *a, const char *b)
{
	if (!a || !b) {
		return false;
	}
	while (*a != '\0' && *b != '\0') {
		if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
			return false;
		}
		a++;
		b++;
	}
	return *a == '\0' && *b == '\0';
}

static uint32_t tint_add(uint32_t rgb, uint32_t delta)
{
	uint32_t r = ((rgb >> 16) & 0xFFU) + ((delta >> 16) & 0xFFU);
	uint32_t g = ((rgb >> 8) & 0xFFU) + ((delta >> 8) & 0xFFU);
	uint32_t b = (rgb & 0xFFU) + (delta & 0xFFU);

	if (r > 255U) {
		r = 255U;
	}
	if (g > 255U) {
		g = 255U;
	}
	if (b > 255U) {
		b = 255U;
	}
	return (r << 16) | (g << 8) | b;
}

static int hex_nibble(char c)
{
	if (c >= '0' && c <= '9') {
		return c - '0';
	}
	if (c >= 'a' && c <= 'f') {
		return c - 'a' + 10;
	}
	if (c >= 'A' && c <= 'F') {
		return c - 'A' + 10;
	}
	return -1;
}

void zllm_theme_init(void)
{
	g_theme = k_presets[0];
	g_theme_initialized = true;
}

const struct zllm_theme_palette *zllm_theme_current(void)
{
	if (!g_theme_initialized) {
		zllm_theme_init();
	}
	return &g_theme;
}

const char *zllm_theme_preset_name(uint32_t idx)
{
	if (idx >= ZLLM_THEME_PRESET_COUNT) {
		return NULL;
	}
	return k_presets[idx].name;
}

int zllm_theme_set_preset(const char *name)
{
	if (!name) {
		return -EINVAL;
	}
	if (!g_theme_initialized) {
		zllm_theme_init();
	}
	for (uint32_t i = 0U; i < ZLLM_THEME_PRESET_COUNT; ++i) {
		if (streq_ci(name, k_presets[i].name)) {
			g_theme = k_presets[i];
			return 0;
		}
	}
	return -ENOENT;
}

int zllm_theme_parse_rgb(const char *str, uint32_t *rgb_out)
{
	if (!str || !rgb_out) {
		return -EINVAL;
	}
	while (*str == ' ' || *str == '\t') {
		str++;
	}
	size_t len = strlen(str);

	while (len > 0U && (str[len - 1U] == ' ' || str[len - 1U] == '\t')) {
		len--;
	}
	if (len == 0U) {
		return -EINVAL;
	}

	const char *p = str;
	size_t plen = len;

	if (p[0] == '#') {
		p++;
		plen--;
	} else if (plen >= 2U && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
		p += 2;
		plen -= 2U;
	}

	if (plen == 6U) {
		uint32_t v = 0U;
		bool ok = true;

		for (size_t i = 0U; i < 6U; ++i) {
			int d = hex_nibble(p[i]);

			if (d < 0) {
				ok = false;
				break;
			}
			v = (v << 4) | (uint32_t)d;
		}
		if (ok) {
			*rgb_out = v & 0x00FFFFFFU;
			return 0;
		}
	} else if (plen == 3U) {
		uint32_t v = 0U;
		bool ok = true;

		for (size_t i = 0U; i < 3U; ++i) {
			int d = hex_nibble(p[i]);

			if (d < 0) {
				ok = false;
				break;
			}
			v = (v << 8) | ((uint32_t)d << 4) | (uint32_t)d;
		}
		if (ok) {
			*rgb_out = v & 0x00FFFFFFU;
			return 0;
		}
	}

	char trimmed[32];

	if (len < sizeof(trimmed)) {
		memcpy(trimmed, str, len);
		trimmed[len] = '\0';
		for (size_t i = 0U; i < sizeof(k_named_colors) / sizeof(k_named_colors[0]); ++i) {
			if (streq_ci(trimmed, k_named_colors[i].name)) {
				*rgb_out = k_named_colors[i].rgb;
				return 0;
			}
		}
	}

	return -EINVAL;
}

int zllm_theme_set_custom(const char *key, const char *value)
{
	if (!key || !value) {
		return -EINVAL;
	}
	if (!g_theme_initialized) {
		zllm_theme_init();
	}

	if (streq_ci(key, "preset") || streq_ci(key, "theme")) {
		return zllm_theme_set_preset(value);
	}

	uint32_t rgb = 0U;

	if (zllm_theme_parse_rgb(value, &rgb) != 0) {
		return -EINVAL;
	}

	if (streq_ci(key, "accent") || streq_ci(key, "primary")) {
		g_theme.accent = rgb;
		g_theme.border_focus = rgb;
		g_theme.teal = rgb;
	} else if (streq_ci(key, "background") || streq_ci(key, "bg")) {
		g_theme.bg = rgb;
		g_theme.chat = tint_add(rgb, 0x040404U);
		g_theme.panel = tint_add(rgb, 0x080a0cU);
		g_theme.bar = tint_add(rgb, 0x0c0e12U);
	} else if (streq_ci(key, "bg_canvas")) {
		g_theme.bg = rgb;
	} else if (streq_ci(key, "panel") || streq_ci(key, "bg_panel")) {
		g_theme.panel = rgb;
	} else if (streq_ci(key, "chat") || streq_ci(key, "bg_chat")) {
		g_theme.chat = rgb;
	} else if (streq_ci(key, "bar") || streq_ci(key, "bg_bar")) {
		g_theme.bar = rgb;
	} else if (streq_ci(key, "border")) {
		g_theme.border = rgb;
	} else if (streq_ci(key, "border_focus")) {
		g_theme.border_focus = rgb;
	} else if (streq_ci(key, "text")) {
		g_theme.text = rgb;
	} else if (streq_ci(key, "muted")) {
		g_theme.muted = rgb;
	} else if (streq_ci(key, "think") || streq_ci(key, "violet")) {
		g_theme.think = rgb;
	} else if (streq_ci(key, "warn") || streq_ci(key, "amber")) {
		g_theme.warn = rgb;
	} else if (streq_ci(key, "err") || streq_ci(key, "red")) {
		g_theme.err = rgb;
	} else if (streq_ci(key, "ok") || streq_ci(key, "green") || streq_ci(key, "lime")) {
		g_theme.ok = rgb;
	} else if (streq_ci(key, "teal")) {
		g_theme.teal = rgb;
	} else {
		return -ENOENT;
	}

	(void)snprintf(g_theme.name, sizeof(g_theme.name), "custom");
	return 0;
}

size_t zllm_theme_info(char *buf, size_t cap)
{
	if (!buf || cap == 0U) {
		return 0U;
	}
	const struct zllm_theme_palette *t = zllm_theme_current();
	int n = snprintf(
		buf, cap,
		"{\"name\":\"%s\",\"bg\":\"#%06x\",\"panel\":\"#%06x\","
		"\"border\":\"#%06x\",\"text\":\"#%06x\",\"accent\":\"#%06x\","
		"\"think\":\"#%06x\",\"warn\":\"#%06x\",\"ok\":\"#%06x\"}",
		t->name,
		(unsigned)t->bg, (unsigned)t->panel,
		(unsigned)t->border, (unsigned)t->text, (unsigned)t->accent,
		(unsigned)t->think, (unsigned)t->warn, (unsigned)t->ok);

	if (n < 0) {
		buf[0] = '\0';
		return 0U;
	}
	return ((size_t)n >= cap) ? (cap - 1U) : (size_t)n;
}

size_t zllm_theme_ansi_fg(uint32_t rgb, char *buf, size_t cap)
{
	if (!buf || cap == 0U) {
		return 0U;
	}
	int n = snprintf(buf, cap, "\x1b[38;2;%u;%u;%um",
			 (unsigned)((rgb >> 16) & 0xFFU),
			 (unsigned)((rgb >> 8) & 0xFFU),
			 (unsigned)(rgb & 0xFFU));

	return (n < 0) ? 0U : (((size_t)n >= cap) ? (cap - 1U) : (size_t)n);
}

size_t zllm_theme_ansi_bg(uint32_t rgb, char *buf, size_t cap)
{
	if (!buf || cap == 0U) {
		return 0U;
	}
	int n = snprintf(buf, cap, "\x1b[48;2;%u;%u;%um",
			 (unsigned)((rgb >> 16) & 0xFFU),
			 (unsigned)((rgb >> 8) & 0xFFU),
			 (unsigned)(rgb & 0xFFU));

	return (n < 0) ? 0U : (((size_t)n >= cap) ? (cap - 1U) : (size_t)n);
}
