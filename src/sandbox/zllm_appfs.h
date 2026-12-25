/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_OS_APPFS_H
#define ZLLM_OS_APPFS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zllm_tinyc.h"

#define ZLLM_APPFS_MAX_SLOTS      16U
#define ZLLM_APPFS_NAME_MAX       32U
#define ZLLM_APPFS_ERR_MAX        128U
#define ZLLM_APPFS_ARENA_SRC_CAP  16384U
#define ZLLM_APPFS_STATIC_SRC_CAP 3072U

/* Minimum Arena Zone A bytes for full 16-slot dedicated code+data+16K-src backing. */
#define ZLLM_APPFS_ARENA_REQUIRED \
	((ZLLM_APPFS_MAX_SLOTS * (ZLLM_APPFS_ARENA_SRC_CAP + \
				  (ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) + \
				  ZLLM_TINYC_DATA_TOTAL)) + \
	 (ZLLM_TINYC_MAX_CODE * sizeof(struct zllm_tinyc_insn)) + ZLLM_TINYC_DATA_TOTAL)

enum zllm_app_lang {
	APP_LANG_NONE = 0,
	APP_LANG_C    = 1,
	APP_LANG_WEB  = 2,
	APP_LANG_ASM  = 3, /* Rejected on Zephyr ARM64 sandbox */
};

enum zllm_app_status {
	APP_STATUS_EMPTY = 0,
	APP_STATUS_READY = 1,
	APP_STATUS_ERROR = 2,
	APP_STATUS_FAULT = 3,
};

struct zllm_app_slot_info {
	char                   name[ZLLM_APPFS_NAME_MAX];
	enum zllm_app_lang     lang;
	enum zllm_app_status   status;
	uint32_t               src_len;
	bool                   has_valid_code;
	struct zllm_tinyc_meta tc_meta;
	char                   last_err[ZLLM_APPFS_ERR_MAX];
};

/*
 * Initialize 16-slot atomic RAM-FS and preload built-in demos (sysmon, cube3d, arkanoid)
 * plus Phase-06 self-healing broken presets (fault_div0, fault_oob, fault_loop, fault_syntax).
 * Pass arena_zone_a == NULL to use compact static .bss pool (< 180 KiB).
 */
int zllm_appfs_init(void *arena_zone_a, size_t arena_bytes);

/* Reset RAM-FS back to factory built-in demo apps & presets. */
int zllm_appfs_reset_defaults(void);

/*
 * Atomically write and (for APP_LANG_C) compile an app before commit.
 * Compile errors return -EINVAL with exact "Line N: ..." in err_out and NEVER clobber
 * an already working slot!
 */
int zllm_appfs_write(const char *name, const char *code, size_t code_len,
		     enum zllm_app_lang lang, bool open_after,
		     char *err_out, size_t err_cap);

/* Read source code of an installed app by name. */
int zllm_appfs_read(const char *name, char *code_out, size_t code_cap,
		    enum zllm_app_lang *lang_out);

/* List installed apps as JSON (as_json=true) or human text (as_json=false). */
size_t zllm_appfs_list(char *out, size_t cap, bool as_json);

/* Run an installed APP_LANG_C app for `frames` ticks/draws with optional key input. */
int zllm_appfs_run(const char *name, int32_t frames, int32_t key_input,
		   struct zllm_tinyc_host_env *env,
		   struct zllm_tinyc_run_result *res_out);

/* Delete an app slot by name. */
int zllm_appfs_delete(const char *name);

/* Find slot index (0..15) by name, or -ENOENT. */
int zllm_appfs_find(const char *name);

/* Inspect slot metadata (returns NULL if index out of range). */
const struct zllm_app_slot_info *zllm_appfs_slot_info(int slot);

/* Return active slot index (0..15) or -1. */
int zllm_appfs_active_slot(void);

/* Run a Phase-06 self-healing demonstration on a broken preset (fault_div0/oob/loop/syntax). */
int zllm_appfs_heal_demo(const char *preset_name, char *report_out, size_t report_cap);

#endif /* ZLLM_OS_APPFS_H */
