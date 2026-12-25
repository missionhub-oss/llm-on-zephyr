/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_appfs.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

/* Built-in Tiny-C demo apps (128x64 canvas). */
static const char k_app_sysmon[] =
	"#include <os.h>\n"
	"int phase = 0;\n"
	"int accent = 0x38bdf8;\n"
	"void on_init() { phase = 0; accent = 0x38bdf8; }\n"
	"void on_key(int k) {\n"
	"  if (k == 99) accent = (accent == 0x38bdf8) ? 0x4ade80 : 0x38bdf8;\n"
	"}\n"
	"void on_tick() { phase = (phase + 6) % 104; }\n"
	"void on_draw() {\n"
	"  int t = gpu_temp();\n"
	"  int vu = vram_used();\n"
	"  int vt = vram_total();\n"
	"  int tps = last_tps();\n"
	"  int vbar = (vt > 0) ? ((vu * 100) / vt) : 0;\n"
	"  cls(0x090d14);\n"
	"  box(2, 2, 124, 13, 0x131b29, accent);\n"
	"  text(6, 5, \"SYSMON RK3588\", accent);\n"
	"  box(2, 17, 60, 20, 0x0f1520, 0x243247);\n"
	"  text(5, 19, \"NPU C\", 0x7d8ea3);\n"
	"  num(5, 28, t, (t > 70) ? 0xf43f5e : 0x4ade80);\n"
	"  box(65, 17, 61, 20, 0x0f1520, 0x243247);\n"
	"  text(68, 19, \"TOK/S\", 0x7d8ea3);\n"
	"  num(68, 28, tps, 0xf59e0b);\n"
	"  box(2, 39, 124, 12, 0x0f1520, 0x243247);\n"
	"  rect(4, 42, vbar, 6, accent);\n"
	"  rect(4, 54, 120, 6, 0x162032);\n"
	"  rect(4 + phase, 54, 16, 6, 0x4ade80);\n"
	"}\n";

static const char k_app_cube3d[] =
	"#include <os.h>\n"
	"int ang = 0;\n"
	"int vx[8] = { -1, 1, 1, -1, -1, 1, 1, -1 };\n"
	"int vy[8] = { -1, -1, 1, 1, -1, -1, 1, 1 };\n"
	"int vz[8] = { -1, -1, -1, -1, 1, 1, 1, 1 };\n"
	"int e0[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3 };\n"
	"int e1[12] = { 1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7 };\n"
	"void draw_cube(int scale, int a, int col) {\n"
	"  int px[8];\n"
	"  int py[8];\n"
	"  int sa = sin256(a);\n"
	"  int ca = cos256(a);\n"
	"  int sb = sin256(a / 2);\n"
	"  int cb = cos256(a / 2);\n"
	"  int i;\n"
	"  for (i = 0; i < 8; i++) {\n"
	"    int x = vx[i] * scale;\n"
	"    int y = vy[i] * scale;\n"
	"    int z = vz[i] * scale;\n"
	"    int x1 = (x * ca - z * sa) / 256;\n"
	"    int z1 = (x * sa + z * ca) / 256;\n"
	"    int y2 = (y * cb - z1 * sb) / 256;\n"
	"    int z2 = (y * sb + z1 * cb) / 256 + 64;\n"
	"    if (z2 < 16) z2 = 16;\n"
	"    px[i] = 64 + (x1 * 48) / z2;\n"
	"    py[i] = 32 + (y2 * 48) / z2;\n"
	"  }\n"
	"  for (i = 0; i < 12; i++) {\n"
	"    line(px[e0[i]], py[e0[i]], px[e1[i]], py[e1[i]], col);\n"
	"  }\n"
	"}\n"
	"void on_init() { ang = 12; }\n"
	"void on_tick() { ang = (ang + 5) & 255; }\n"
	"void on_draw() {\n"
	"  cls(0x090d14);\n"
	"  draw_cube(18, ang, 0x22d3ee);\n"
	"  draw_cube(9, (256 - ang * 2) & 255, 0xfacc15);\n"
	"  text(4, 2, \"CUBE3D\", 0x38bdf8);\n"
	"}\n";

static const char k_app_arkanoid[] =
	"#include <os.h>\n"
	"int pad_x = 52;\n"
	"int bx = 64;\n"
	"int by = 40;\n"
	"int bdx = 2;\n"
	"int bdy = -2;\n"
	"int score = 0;\n"
	"int bricks[3][8];\n"
	"void on_init() {\n"
	"  int r, c;\n"
	"  pad_x = 52; bx = 64; by = 40; bdx = 2; bdy = -2; score = 0;\n"
	"  for (r = 0; r < 3; r++)\n"
	"    for (c = 0; c < 8; c++)\n"
	"      bricks[r][c] = 1;\n"
	"}\n"
	"void on_key(int k) {\n"
	"  if (k == 97 && pad_x > 4) pad_x -= 6;\n"
	"  if (k == 100 && pad_x < 100) pad_x += 6;\n"
	"}\n"
	"void on_tick() {\n"
	"  bx += bdx; by += bdy;\n"
	"  if (bx <= 2 || bx >= 123) bdx = -bdx;\n"
	"  if (by <= 10) bdy = -bdy;\n"
	"  if (by >= 54 && bx >= pad_x && bx <= pad_x + 24) { bdy = -2; score += 5; }\n"
	"  if (by > 61) { by = 40; bdy = -2; }\n"
	"  if (by >= 12 && by < 27) {\n"
	"    int r = (by - 12) / 5;\n"
	"    int c = (bx - 4) / 15;\n"
	"    if (r >= 0 && r < 3 && c >= 0 && c < 8 && bricks[r][c]) {\n"
	"      bricks[r][c] = 0; bdy = -bdy; score += 10;\n"
	"    }\n"
	"  }\n"
	"  if (bx < pad_x + 12 && pad_x > 4) pad_x -= 2;\n"
	"  else if (bx > pad_x + 12 && pad_x < 100) pad_x += 2;\n"
	"}\n"
	"void on_draw() {\n"
	"  int r, c;\n"
	"  cls(0x0b0618);\n"
	"  text(4, 1, \"ARKANOID\", 0xff2a9d);\n"
	"  num(96, 1, score, 0x00ffaa);\n"
	"  for (r = 0; r < 3; r++) {\n"
	"    int col = (r == 0) ? 0xff2a9d : ((r == 1) ? 0x00f0ff : 0xfacc15);\n"
	"    for (c = 0; c < 8; c++) {\n"
	"      if (bricks[r][c]) rect(4 + c * 15, 12 + r * 5, 13, 4, col);\n"
	"    }\n"
	"  }\n"
	"  rect(pad_x, 56, 24, 4, 0x00f0ff);\n"
	"  rect(bx, by, 3, 3, 0xffffff);\n"
	"}\n";

/* Phase-06 Zero-App self-healing broken presets. */
static const char k_preset_fault_div0[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int denom = 0;\n"
	"  int bar = 100 / denom;\n"
	"  cls(0x090d14);\n"
	"  rect(10, 20, bar, 12, 0x4ade80);\n"
	"}\n";

static const char k_preset_fault_oob[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int *p = 0;\n"
	"  int v = *p;\n"
	"  cls(0x090d14);\n"
	"  num(10, 10, v, 0xf43f5e);\n"
	"}\n";

static const char k_preset_fault_loop[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int x = 0;\n"
	"  while (1) { x++; }\n"
	"  cls(0x090d14);\n"
	"}\n";

static const char k_preset_fault_syntax[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int broken = ;\n"
	"  cls(0x090d14);\n"
	"}\n";

static const char k_repaired_div0[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int denom = 2;\n"
	"  int bar = (denom != 0) ? (100 / denom) : 0;\n"
	"  cls(0x090d14);\n"
	"  rect(10, 20, bar, 12, 0x4ade80);\n"
	"  text(10, 6, \"HEALED DIV0\", 0x4ade80);\n"
	"}\n";

static const char k_repaired_oob[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int safe_v = 42;\n"
	"  int *p = &safe_v;\n"
	"  cls(0x090d14);\n"
	"  num(10, 20, *p, 0x4ade80);\n"
	"  text(10, 6, \"HEALED OOB\", 0x4ade80);\n"
	"}\n";

static const char k_repaired_loop[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int i, s = 0;\n"
	"  for (i = 0; i < 64; i++) s += i;\n"
	"  cls(0x090d14);\n"
	"  rect(10, 24, 80, 10, 0x38bdf8);\n"
	"  text(10, 6, \"HEALED LOOP\", 0x4ade80);\n"
	"}\n";

static const char k_repaired_syntax[] =
	"#include <os.h>\n"
	"void on_draw() {\n"
	"  int fixed = 64;\n"
	"  cls(0x090d14);\n"
	"  rect(10, 24, fixed, 10, 0x4ade80);\n"
	"  text(10, 6, \"HEALED SYNTAX\", 0x4ade80);\n"
	"}\n";

/* Compact static .bss fallback pools (~179 KiB total) when no Arena Zone A is attached. */
static struct zllm_app_slot_info g_slots[ZLLM_APPFS_MAX_SLOTS];
static char g_static_src[ZLLM_APPFS_MAX_SLOTS][ZLLM_APPFS_STATIC_SRC_CAP];
static struct zllm_tinyc_insn g_static_active_code[ZLLM_TINYC_MAX_CODE];
static uint8_t g_static_active_data[ZLLM_TINYC_DATA_TOTAL];
static struct zllm_tinyc_insn g_static_stage_code[ZLLM_TINYC_MAX_CODE];
static uint8_t g_static_stage_data[ZLLM_TINYC_DATA_TOTAL];

/* Runtime backing pointers (either Arena Zone A or static .bss pools). */
static bool g_appfs_ready;
static bool g_using_arena;
static uint8_t *g_arena_base;
static uint32_t g_src_cap = ZLLM_APPFS_STATIC_SRC_CAP;
static int g_active_slot = -1;
static int g_loaded_slot = -1; /* Slot currently materialized in g_static_active_* */
static bool g_slot_inited[ZLLM_APPFS_MAX_SLOTS];

static char *slot_src_ptr(int slot)
{
	if (g_using_arena) {
		size_t stride = ZLLM_APPFS_ARENA_SRC_CAP +
				(ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) +
				ZLLM_TINYC_DATA_TOTAL;

		return (char *)(g_arena_base + (size_t)slot * stride);
	}
	return g_static_src[slot];
}

static struct zllm_tinyc_insn *slot_code_ptr(int slot)
{
	if (g_using_arena) {
		size_t stride = ZLLM_APPFS_ARENA_SRC_CAP +
				(ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) +
				ZLLM_TINYC_DATA_TOTAL;

		return (struct zllm_tinyc_insn *)(void *)(g_arena_base + (size_t)slot * stride +
							  ZLLM_APPFS_ARENA_SRC_CAP);
	}
	return g_static_active_code;
}

static uint8_t *slot_data_ptr(int slot)
{
	if (g_using_arena) {
		size_t stride = ZLLM_APPFS_ARENA_SRC_CAP +
				(ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) +
				ZLLM_TINYC_DATA_TOTAL;

		return g_arena_base + (size_t)slot * stride +
		       ZLLM_APPFS_ARENA_SRC_CAP +
		       (ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn));
	}
	return g_static_active_data;
}

static struct zllm_tinyc_insn *stage_code_ptr(void)
{
	if (g_using_arena) {
		size_t stride = ZLLM_APPFS_ARENA_SRC_CAP +
				(ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) +
				ZLLM_TINYC_DATA_TOTAL;

		return (struct zllm_tinyc_insn *)(void *)(g_arena_base +
							  ZLLM_APPFS_MAX_SLOTS * stride);
	}
	return g_static_stage_code;
}

static uint8_t *stage_data_ptr(void)
{
	if (g_using_arena) {
		size_t stride = ZLLM_APPFS_ARENA_SRC_CAP +
				(ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) +
				ZLLM_TINYC_DATA_TOTAL;

		return g_arena_base + ZLLM_APPFS_MAX_SLOTS * stride +
		       (ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn));
	}
	return g_static_stage_data;
}

static const char *lang_str(enum zllm_app_lang lang)
{
	switch (lang) {
	case APP_LANG_C:
		return "c";
	case APP_LANG_WEB:
		return "web";
	case APP_LANG_ASM:
		return "asm";
	default:
		return "none";
	}
}

static const char *status_str(enum zllm_app_status st)
{
	switch (st) {
	case APP_STATUS_READY:
		return "ready";
	case APP_STATUS_ERROR:
		return "error";
	case APP_STATUS_FAULT:
		return "fault";
	default:
		return "empty";
	}
}

int zllm_appfs_reset_defaults(void)
{
	memset(g_slots, 0, sizeof(g_slots));
	memset(g_slot_inited, 0, sizeof(g_slot_inited));
	g_active_slot = -1;
	g_loaded_slot = -1;

	char err[ZLLM_APPFS_ERR_MAX];

	(void)zllm_appfs_write("sysmon", k_app_sysmon, strlen(k_app_sysmon),
			       APP_LANG_C, true, err, sizeof(err));
	(void)zllm_appfs_write("cube3d", k_app_cube3d, strlen(k_app_cube3d),
			       APP_LANG_C, false, err, sizeof(err));
	(void)zllm_appfs_write("arkanoid", k_app_arkanoid, strlen(k_app_arkanoid),
			       APP_LANG_C, false, err, sizeof(err));

	/* Phase-06 Zero-App self-healing presets (compile-valid runtime traps + syntax trap). */
	(void)zllm_appfs_write("fault_div0", k_preset_fault_div0, strlen(k_preset_fault_div0),
			       APP_LANG_C, false, err, sizeof(err));
	(void)zllm_appfs_write("fault_oob", k_preset_fault_oob, strlen(k_preset_fault_oob),
			       APP_LANG_C, false, err, sizeof(err));
	(void)zllm_appfs_write("fault_loop", k_preset_fault_loop, strlen(k_preset_fault_loop),
			       APP_LANG_C, false, err, sizeof(err));
	(void)zllm_appfs_write("fault_syntax", k_preset_fault_syntax, strlen(k_preset_fault_syntax),
			       APP_LANG_C, false, err, sizeof(err));

	g_active_slot = zllm_appfs_find("sysmon");
	return 0;
}

int zllm_appfs_init(void *arena_zone_a, size_t arena_bytes)
{
	if (arena_zone_a != NULL && arena_bytes >= ZLLM_APPFS_ARENA_REQUIRED) {
		g_using_arena = true;
		g_arena_base = (uint8_t *)arena_zone_a;
		g_src_cap = ZLLM_APPFS_ARENA_SRC_CAP;
	} else {
		g_using_arena = false;
		g_arena_base = NULL;
		g_src_cap = ZLLM_APPFS_STATIC_SRC_CAP;
	}
	g_appfs_ready = true;
	return zllm_appfs_reset_defaults();
}

int zllm_appfs_find(const char *name)
{
	if (!name || !*name) {
		return -EINVAL;
	}
	for (uint32_t i = 0U; i < ZLLM_APPFS_MAX_SLOTS; ++i) {
		if (g_slots[i].lang != APP_LANG_NONE &&
		    strcmp(g_slots[i].name, name) == 0) {
			return (int)i;
		}
	}
	return -ENOENT;
}

const struct zllm_app_slot_info *zllm_appfs_slot_info(int slot)
{
	if (slot < 0 || slot >= (int)ZLLM_APPFS_MAX_SLOTS) {
		return NULL;
	}
	return &g_slots[slot];
}

int zllm_appfs_active_slot(void)
{
	return g_active_slot;
}

int zllm_appfs_write(const char *name, const char *code, size_t code_len,
		     enum zllm_app_lang lang, bool open_after,
		     char *err_out, size_t err_cap)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	if (err_out && err_cap > 0U) {
		err_out[0] = '\0';
	}
	if (!name || !*name || !code) {
		if (err_out && err_cap > 0U) {
			(void)snprintf(err_out, err_cap, "Invalid app name or source");
		}
		return -EINVAL;
	}
	if (lang == APP_LANG_ASM) {
		/* Explicitly reject raw x86/native assembly payloads in Zephyr sandbox. */
		if (err_out && err_cap > 0U) {
			(void)snprintf(err_out, err_cap,
				       "APP_LANG_ASM is forbidden in sandbox; use APP_LANG_C");
		}
		return -ENOTSUP;
	}
	if (lang != APP_LANG_C && lang != APP_LANG_WEB) {
		if (err_out && err_cap > 0U) {
			(void)snprintf(err_out, err_cap, "Unsupported app language");
		}
		return -EINVAL;
	}
	if (code_len >= g_src_cap) {
		if (err_out && err_cap > 0U) {
			(void)snprintf(err_out, err_cap, "Source exceeds %u-byte slot limit",
				       (unsigned)g_src_cap);
		}
		return -ENOSPC;
	}

	int slot = zllm_appfs_find(name);

	if (slot < 0) {
		for (uint32_t i = 0U; i < ZLLM_APPFS_MAX_SLOTS; ++i) {
			if (g_slots[i].lang == APP_LANG_NONE) {
				slot = (int)i;
				break;
			}
		}
		if (slot < 0) {
			if (err_out && err_cap > 0U) {
				(void)snprintf(err_out, err_cap,
					       "App RAM-FS full (max %u slots)",
					       (unsigned)ZLLM_APPFS_MAX_SLOTS);
			}
			return -ENOSPC;
		}
	}

	struct zllm_app_slot_info *meta = &g_slots[slot];

	if (lang == APP_LANG_C) {
		struct zllm_tinyc_meta staged_meta;
		char comp_err[ZLLM_APPFS_ERR_MAX];

		int rc = zllm_tinyc_compile(code, code_len,
					    stage_code_ptr(), stage_data_ptr(),
					    &staged_meta, comp_err, sizeof(comp_err));

		if (rc != 0) {
			if (err_out && err_cap > 0U) {
				(void)snprintf(err_out, err_cap, "%s", comp_err);
			}
			/*
			 * Atomic preservation: if this slot already holds valid code,
			 * NEVER clobber its working source or bytecode!
			 */
			if (meta->has_valid_code) {
				return -EINVAL;
			}
			(void)snprintf(meta->name, sizeof(meta->name), "%s", name);
			meta->lang = APP_LANG_C;
			meta->status = APP_STATUS_ERROR;
			meta->src_len = (uint32_t)code_len;
			memcpy(slot_src_ptr(slot), code, code_len);
			slot_src_ptr(slot)[code_len] = '\0';
			(void)snprintf(meta->last_err, sizeof(meta->last_err), "%s", comp_err);
			return -EINVAL;
		}

		/* Atomic commit of verified source, bytecode, and initialized data image. */
		(void)snprintf(meta->name, sizeof(meta->name), "%s", name);
		meta->lang = APP_LANG_C;
		meta->status = APP_STATUS_READY;
		meta->has_valid_code = true;
		meta->src_len = (uint32_t)code_len;
		meta->tc_meta = staged_meta;
		meta->last_err[0] = '\0';

		memcpy(slot_src_ptr(slot), code, code_len);
		slot_src_ptr(slot)[code_len] = '\0';
		memcpy(slot_code_ptr(slot), stage_code_ptr(),
		       (size_t)staged_meta.code_len * sizeof(struct zllm_tinyc_insn));
		memcpy(slot_data_ptr(slot), stage_data_ptr(), ZLLM_TINYC_DATA_TOTAL);
		g_loaded_slot = slot;
		g_slot_inited[slot] = false;

		if (staged_meta.pc_init >= 0) {
			struct zllm_tinyc_run_result r;

			if (zllm_tinyc_exec(slot_code_ptr(slot), slot_data_ptr(slot),
					    &meta->tc_meta, staged_meta.pc_init,
					    0, false, NULL, &r) != 0) {
				meta->status = APP_STATUS_FAULT;
				(void)snprintf(meta->last_err, sizeof(meta->last_err),
					       "%s", r.fault_msg);
				if (err_out && err_cap > 0U) {
					(void)snprintf(err_out, err_cap, "%s", r.fault_msg);
				}
			} else {
				g_slot_inited[slot] = true;
			}
		} else {
			g_slot_inited[slot] = true;
		}
	} else {
		/* APP_LANG_WEB snippet commit. */
		(void)snprintf(meta->name, sizeof(meta->name), "%s", name);
		meta->lang = APP_LANG_WEB;
		meta->status = APP_STATUS_READY;
		meta->has_valid_code = false;
		meta->src_len = (uint32_t)code_len;
		meta->last_err[0] = '\0';
		memcpy(slot_src_ptr(slot), code, code_len);
		slot_src_ptr(slot)[code_len] = '\0';
	}

	if (open_after) {
		g_active_slot = slot;
	}
	return slot;
}

int zllm_appfs_read(const char *name, char *code_out, size_t code_cap,
		    enum zllm_app_lang *lang_out)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	if (!name || !code_out || code_cap == 0U) {
		return -EINVAL;
	}
	int slot = zllm_appfs_find(name);

	if (slot < 0) {
		return -ENOENT;
	}
	const struct zllm_app_slot_info *meta = &g_slots[slot];
	size_t n = meta->src_len;

	if (n >= code_cap) {
		n = code_cap - 1U;
	}
	memcpy(code_out, slot_src_ptr(slot), n);
	code_out[n] = '\0';
	if (lang_out) {
		*lang_out = meta->lang;
	}
	return (int)n;
}

size_t zllm_appfs_list(char *out, size_t cap, bool as_json)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	if (!out || cap == 0U) {
		return 0U;
	}
	size_t pos = 0U;

	out[0] = '\0';
	if (as_json) {
		int w = snprintf(out, cap, "{\"apps\":[");

		if (w > 0) {
			pos = ((size_t)w < cap) ? (size_t)w : (cap - 1U);
		}
		bool first = true;

		for (uint32_t i = 0U; i < ZLLM_APPFS_MAX_SLOTS && pos + 2U < cap; ++i) {
			if (g_slots[i].lang == APP_LANG_NONE) {
				continue;
			}
			w = snprintf(out + pos, cap - pos,
				     "%s{\"slot\":%u,\"name\":\"%s\",\"lang\":\"%s\","
				     "\"status\":\"%s\",\"bytes\":%u,\"active\":%s}",
				     first ? "" : ",",
				     (unsigned)i,
				     g_slots[i].name,
				     lang_str(g_slots[i].lang),
				     status_str(g_slots[i].status),
				     (unsigned)g_slots[i].src_len,
				     ((int)i == g_active_slot) ? "true" : "false");
			first = false;
			if (w > 0) {
				pos += ((size_t)w < cap - pos) ? (size_t)w : (cap - pos - 1U);
			}
		}
		if (pos + 2U < cap) {
			int e = snprintf(out + pos, cap - pos, "]}");

			if (e > 0) {
				pos += ((size_t)e < cap - pos) ? (size_t)e : (cap - pos - 1U);
			}
		}
		return pos;
	}

	for (uint32_t i = 0U; i < ZLLM_APPFS_MAX_SLOTS && pos + 2U < cap; ++i) {
		if (g_slots[i].lang == APP_LANG_NONE) {
			continue;
		}
		int w = snprintf(out + pos, cap - pos, "[%02u] %-14s %-3s %-5s (%u B)%s\n",
				 (unsigned)i, g_slots[i].name,
				 lang_str(g_slots[i].lang), status_str(g_slots[i].status),
				 (unsigned)g_slots[i].src_len,
				 ((int)i == g_active_slot) ? " *" : "");

		if (w > 0) {
			pos += ((size_t)w < cap - pos) ? (size_t)w : (cap - pos - 1U);
		}
	}
	return pos;
}

static int ensure_slot_loaded(int slot)
{
	struct zllm_app_slot_info *meta = &g_slots[slot];

	if (g_using_arena || g_loaded_slot == slot) {
		return 0;
	}
	char err[ZLLM_APPFS_ERR_MAX];
	struct zllm_tinyc_meta compiled;

	int rc = zllm_tinyc_compile(slot_src_ptr(slot), meta->src_len,
				    slot_code_ptr(slot), slot_data_ptr(slot),
				    &compiled, err, sizeof(err));
	if (rc != 0) {
		meta->status = APP_STATUS_ERROR;
		(void)snprintf(meta->last_err, sizeof(meta->last_err), "%s", err);
		return rc;
	}
	meta->tc_meta = compiled;
	g_loaded_slot = slot;
	g_slot_inited[slot] = false;
	return 0;
}

int zllm_appfs_run(const char *name, int32_t frames, int32_t key_input,
		   struct zllm_tinyc_host_env *env,
		   struct zllm_tinyc_run_result *res_out)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	struct zllm_tinyc_run_result local_res;
	struct zllm_tinyc_run_result *res = res_out ? res_out : &local_res;

	memset(res, 0, sizeof(*res));

	int slot = zllm_appfs_find(name);

	if (slot < 0) {
		(void)snprintf(res->fault_msg, sizeof(res->fault_msg), "App not found");
		return -ENOENT;
	}
	struct zllm_app_slot_info *meta = &g_slots[slot];

	if (meta->lang != APP_LANG_C || !meta->has_valid_code) {
		(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
			       "%s", meta->last_err[0] ? meta->last_err : "App not executable");
		return -EINVAL;
	}

	int lrc = ensure_slot_loaded(slot);

	if (lrc != 0) {
		(void)snprintf(res->fault_msg, sizeof(res->fault_msg), "%s", meta->last_err);
		return lrc;
	}

	g_active_slot = slot;
	struct zllm_tinyc_insn *code = slot_code_ptr(slot);
	uint8_t *data = slot_data_ptr(slot);

	if (!g_slot_inited[slot] && meta->tc_meta.pc_init >= 0) {
		int rc = zllm_tinyc_exec(code, data, &meta->tc_meta,
					 meta->tc_meta.pc_init, 0, false, env, res);
		if (rc != 0) {
			meta->status = APP_STATUS_FAULT;
			(void)snprintf(meta->last_err, sizeof(meta->last_err), "%s", res->fault_msg);
			return rc;
		}
		g_slot_inited[slot] = true;
	}

	if (key_input != 0 && meta->tc_meta.pc_key >= 0) {
		int rc = zllm_tinyc_exec(code, data, &meta->tc_meta,
					 meta->tc_meta.pc_key, key_input, true, env, res);
		if (rc != 0) {
			meta->status = APP_STATUS_FAULT;
			(void)snprintf(meta->last_err, sizeof(meta->last_err), "%s", res->fault_msg);
			return rc;
		}
	}

	if (frames <= 0) {
		frames = 1;
	}

	/* If app defines main() without on_draw(), run main() directly. */
	if (meta->tc_meta.pc_draw < 0 && meta->tc_meta.pc_main >= 0) {
		int rc = zllm_tinyc_exec(code, data, &meta->tc_meta,
					 meta->tc_meta.pc_main, 0, false, env, res);
		if (rc != 0) {
			meta->status = APP_STATUS_FAULT;
			(void)snprintf(meta->last_err, sizeof(meta->last_err), "%s", res->fault_msg);
		}
		return rc;
	}

	uint32_t total_steps = 0U;

	for (int32_t f = 0; f < frames; ++f) {
		if (meta->tc_meta.pc_tick >= 0) {
			int rc = zllm_tinyc_exec(code, data, &meta->tc_meta,
						 meta->tc_meta.pc_tick, 0, false, env, res);
			total_steps += res->steps_used;
			if (rc != 0) {
				res->steps_used = total_steps;
				meta->status = APP_STATUS_FAULT;
				(void)snprintf(meta->last_err, sizeof(meta->last_err),
					       "%s", res->fault_msg);
				return rc;
			}
		}
		if (meta->tc_meta.pc_draw >= 0) {
			int rc = zllm_tinyc_exec(code, data, &meta->tc_meta,
						 meta->tc_meta.pc_draw, 0, false, env, res);
			total_steps += res->steps_used;
			if (rc != 0) {
				res->steps_used = total_steps;
				meta->status = APP_STATUS_FAULT;
				(void)snprintf(meta->last_err, sizeof(meta->last_err),
					       "%s", res->fault_msg);
				return rc;
			}
		}
	}

	res->steps_used = total_steps;
	meta->status = APP_STATUS_READY;
	meta->last_err[0] = '\0';
	return 0;
}

int zllm_appfs_delete(const char *name)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	int slot = zllm_appfs_find(name);

	if (slot < 0) {
		return -ENOENT;
	}
	memset(&g_slots[slot], 0, sizeof(g_slots[slot]));
	g_slot_inited[slot] = false;
	if (g_active_slot == slot) {
		g_active_slot = -1;
	}
	if (g_loaded_slot == slot) {
		g_loaded_slot = -1;
	}
	return 0;
}

int zllm_appfs_heal_demo(const char *preset_name, char *report_out, size_t report_cap)
{
	if (!g_appfs_ready) {
		(void)zllm_appfs_init(NULL, 0U);
	}
	if (!preset_name) {
		preset_name = "fault_div0";
	}

	const char *repaired_src = NULL;
	enum zllm_tinyc_fault expected_fault = TINYC_FAULT_NONE;

	if (strcmp(preset_name, "fault_div0") == 0) {
		repaired_src = k_repaired_div0;
		expected_fault = TINYC_FAULT_DIV0;
	} else if (strcmp(preset_name, "fault_oob") == 0) {
		repaired_src = k_repaired_oob;
		expected_fault = TINYC_FAULT_OOB;
	} else if (strcmp(preset_name, "fault_loop") == 0) {
		repaired_src = k_repaired_loop;
		expected_fault = TINYC_FAULT_TIMEOUT;
	} else if (strcmp(preset_name, "fault_syntax") == 0) {
		repaired_src = k_repaired_syntax;
		expected_fault = TINYC_FAULT_NONE;
	} else {
		return -ENOENT;
	}

	struct zllm_tinyc_run_result trap_res;
	int trap_rc = zllm_appfs_run(preset_name, 1, 0, NULL, &trap_res);

	if (trap_rc == 0) {
		return -EIO;
	}
	if (expected_fault != TINYC_FAULT_NONE && trap_res.fault != expected_fault) {
		return -EIO;
	}

	char err[ZLLM_APPFS_ERR_MAX];
	int wrc = zllm_appfs_write(preset_name, repaired_src, strlen(repaired_src),
				   APP_LANG_C, true, err, sizeof(err));
	if (wrc < 0) {
		return wrc;
	}

	struct zllm_tinyc_run_result heal_res;
	int hrc = zllm_appfs_run(preset_name, 1, 0, NULL, &heal_res);

	if (hrc != 0 || heal_res.fault != TINYC_FAULT_NONE) {
		return -EIO;
	}
	uint32_t drawn = zllm_canvas_count_nonbg(zllm_canvas_default(), 0x090d14U);

	if (report_out && report_cap > 0U) {
		(void)snprintf(report_out, report_cap,
			       "preset=%s trapped=%s (%s) -> patched & healed (drawn_px=%u)",
			       preset_name,
			       expected_fault ? zllm_tinyc_fault_name(trap_res.fault) : "COMPILE_ERR",
			       trap_res.fault_msg, (unsigned)drawn);
	}
	return (drawn > 0U) ? 0 : -EIO;
}
