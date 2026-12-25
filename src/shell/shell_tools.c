/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_arena.h"
#endif
#ifdef CONFIG_ZLLM_TRAIN
#include "zllm_train.h"
#include "zllm_train_tui.h"
#endif
#ifdef CONFIG_ZLLM_SURGEON
#include "zllm_surgeon.h"
#endif
#ifdef CONFIG_ZLLM_JEV
#include "zllm_jev.h"
#endif
#ifdef CONFIG_ZLLM_SANDBOX
#include "zllm_agent.h"
#include "zllm_appfs.h"
#include "zllm_canvas.h"
#include "zllm_theme.h"
#endif

#ifdef CONFIG_ZLLM_TRAIN
static int cmd_train_run(const struct shell *sh, size_t argc, char **argv)
{
	struct zllm_train_cfg cfg;
	bool use_tui = true;
	bool use_npu = false;
	bool full_preset = false;
	uint32_t steps = 40U;

	for (size_t i = 1U; i < argc; ++i) {
		if (!strcmp(argv[i], "run")) {
			continue;
		} else if (!strcmp(argv[i], "plain")) {
			use_tui = false;
		} else if (!strcmp(argv[i], "tui")) {
			use_tui = true;
		} else if (!strcmp(argv[i], "npu")) {
			use_npu = true;
		} else if (!strcmp(argv[i], "cpu")) {
			use_npu = false;
		} else if (!strcmp(argv[i], "full")) {
			full_preset = true;
		} else {
			int err = 0;
			unsigned long v = shell_strtoul(argv[i], 10, &err);

			if (!err && v > 0UL && v <= 5000UL) {
				steps = (uint32_t)v;
			}
		}
	}

	if (full_preset) {
		zllm_train_cfg_default_rk3588(&cfg);
	} else {
		zllm_train_cfg_default_tiny(&cfg);
	}
	cfg.steps = steps;
	cfg.use_tui = use_tui;
	cfg.use_npu = use_npu;

	size_t corpus_len = 0U;

	(void)zllm_train_corpus_get(&corpus_len, NULL);
	size_t ws_need = zllm_train_workspace_bytes(&cfg, 96U, corpus_len, false);
	void *ws = NULL;

#ifdef CONFIG_ZLLM_MULTI_MODEL
	if (!zllm_arena_zone_base(ZLLM_ARENA_SCRATCH)) {
		zllm_arena_init_default();
	}
	if (zllm_arena_scratch_acquire(SCRATCH_TRAIN) == 0) {
		ws = zllm_arena_scratch_alloc(ws_need, 64U);
	}
#endif
	if (!ws) {
		shell_error(sh, "Training workspace unavailable (%zu B needed)", ws_need);
#ifdef CONFIG_ZLLM_MULTI_MODEL
		zllm_arena_scratch_release(SCRATCH_TRAIN);
#endif
		return -ENOMEM;
	}

	struct zllm_train_metrics metrics = { 0 };
	int rc = zllm_train_run(ws, ws_need, &cfg, NULL, 0U, NULL, NULL, 0U, sh, &metrics);

	if (rc == 0) {
		shell_print(sh, "[train] done step=%u loss=%.4f val=%.4f best=%.4f %.1f tok/s",
			    metrics.step, (double)metrics.train_loss,
			    (double)metrics.val_loss, (double)metrics.best_val_loss,
			    (double)metrics.tok_per_sec);
	}
#ifdef CONFIG_ZLLM_MULTI_MODEL
	zllm_arena_scratch_release(SCRATCH_TRAIN);
#endif
	return rc;
}

ZLLM_SHELL_DEFINE_WRAPPER(train_run)

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_train,
	SHELL_CMD_ARG(run, NULL, "Run Mini-GPT trainer: [steps] [tui|plain] [cpu|npu] [full]",
		      ZLLM_SHELL_HANDLER(train_run), 1, 4),
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), train, &sub_train,
		 "On-device Mini-GPT trainer: zllm train [run] [steps] [tui|plain] [cpu|npu] [full]",
		 ZLLM_SHELL_HANDLER(train_run), 1, 4);
#endif

#if defined(CONFIG_ZLLM_JEV) || defined(CONFIG_ZLLM_SURGEON)
#ifdef CONFIG_ZLLM_JEV
static int cmd_guard_jev(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2 && !strcmp(argv[1], "bench")) {
		uint32_t iters = 10000U;
		int64_t avg_ns = zllm_jev_bench(iters);

		if (avg_ns < 0) {
			return (int)avg_ns;
		}
		shell_print(sh, "[jev] %u evals: avg=%lld ns/eval",
			    iters, (long long)avg_ns);
		return 0;
	}
	if (argc >= 2 && (!strcmp(argv[1], "demo") || !strcmp(argv[1], "test"))) {
		return zllm_jev_selftest(sh);
	}
	if (argc < 2 || !strcmp(argv[1], "status")) {
		struct zllm_jev_stats st;

		zllm_jev_get_stats(&st);
		shell_print(sh, "[jev] mode=%u gen=%u evals=%llu denies=%llu swaps=%llu",
			    (unsigned int)st.mode, st.active_model_gen,
			    (unsigned long long)st.total_evals,
			    (unsigned long long)st.total_denies,
			    (unsigned long long)st.total_hotswaps);
		return 0;
	}
	shell_error(sh, "Usage: zllm guard jev [status|bench|demo]");
	return -EINVAL;
}

ZLLM_SHELL_DEFINE_WRAPPER(guard_jev)
#endif

#ifdef CONFIG_ZLLM_SURGEON
static int cmd_guard_surgeon(const struct shell *sh, size_t argc, char **argv)
{
	const char *scen = (argc >= 2) ? argv[1] : "udf";

	return zllm_surgeon_demo(sh, scen);
}

ZLLM_SHELL_DEFINE_WRAPPER(guard_surgeon)
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_guard,
#ifdef CONFIG_ZLLM_JEV
	SHELL_CMD_ARG(jev, NULL, "Zero-float JEV1 INT8 guard: status | bench | demo",
		      ZLLM_SHELL_HANDLER(guard_jev), 1, 1),
#endif
#ifdef CONFIG_ZLLM_SURGEON
	SHELL_CMD_ARG(surgeon, NULL, "Kernel Fault Surgeon verifier [udf|div0|spinlock]",
		      ZLLM_SHELL_HANDLER(guard_surgeon), 1, 1),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), guard, &sub_guard, "Runtime security guard & fault surgeon", NULL, 0, 0);
#endif

#ifdef CONFIG_ZLLM_SANDBOX
static bool g_sandbox_inited;
static char g_app_out_buf[2048];

static void ensure_sandbox_init(void)
{
	if (!g_sandbox_inited) {
		void *zone_a = NULL;
		size_t zone_a_sz = 0U;
#ifdef CONFIG_ZLLM_MULTI_MODEL
		if (!zllm_arena_zone_base(ZLLM_ARENA_PERSIST)) {
			zllm_arena_init_default();
		}
		zone_a = zllm_arena_alloc(ZLLM_ARENA_PERSIST, ZLLM_APPFS_ARENA_REQUIRED, 64U);
		if (zone_a) {
			zone_a_sz = ZLLM_APPFS_ARENA_REQUIRED;
		}
#endif
		(void)zllm_agent_init(zone_a, zone_a_sz);
		g_sandbox_inited = true;
	}
}

static int cmd_app_list(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	ensure_sandbox_init();
	zllm_appfs_list(g_app_out_buf, sizeof(g_app_out_buf), false);
	shell_print(sh, "%s", g_app_out_buf);
	return 0;
}

static int cmd_app_run(const struct shell *sh, size_t argc, char **argv)
{
	bool ansi = false;
	uint32_t frames = 1U;

	ensure_sandbox_init();
	for (size_t i = 2U; i < argc; ++i) {
		if (!strcmp(argv[i], "ansi")) {
			ansi = true;
		} else if (!strcmp(argv[i], "ascii")) {
			ansi = false;
		} else {
			int err = 0;
			unsigned long v = shell_strtoul(argv[i], 10, &err);

			if (!err && v > 0UL && v <= 120UL) {
				frames = (uint32_t)v;
			}
		}
	}

	struct zllm_tinyc_run_result res = { 0 };
	struct zllm_tinyc_host_env env = {
		.canvas = zllm_canvas_default(),
		.ticks_ms = (uint32_t)k_uptime_get(),
		.last_tps = 45,
		.vram_used_mib = 512,
		.vram_total_mib = 1920,
		.gpu_temp_c = 45,
	};

	for (uint32_t f = 0U; f < frames; ++f) {
		env.ticks_ms = (uint32_t)k_uptime_get();
		int rc = zllm_appfs_run(argv[1], 1, 0, &env, &res);

		if (rc != 0) {
			shell_error(sh, "app %s failed (%d, fault=%s)",
				    argv[1], rc, zllm_tinyc_fault_name(res.fault));
			return rc;
		}
		if (frames > 1U) {
			shell_fprintf(sh, SHELL_NORMAL,
				      (f == 0U) ? "\x1b[2J\x1b[H" : "\x1b[H");
		}
		zllm_canvas_print(zllm_canvas_default(), sh, ansi);
		if (frames > 1U && f + 1U < frames) {
			k_msleep(50);
		}
	}
	shell_print(sh, "[app] %s ran %u steps (%u frame%s), nonbg=%u, crc=0x%08x",
		    argv[1], res.steps_used, frames, (frames == 1U) ? "" : "s",
		    zllm_canvas_count_nonbg(zllm_canvas_default(),
					    zllm_theme_current()->bg),
		    zllm_canvas_checksum(zllm_canvas_default()));
	return 0;
}

static int cmd_app_theme(const struct shell *sh, size_t argc, char **argv)
{
	ensure_sandbox_init();
	if (argc >= 2) {
		int rc = zllm_theme_set_preset(argv[1]);

		if (rc != 0) {
			shell_error(sh, "Unknown theme: %s", argv[1]);
			return rc;
		}
	}
	zllm_theme_info(g_app_out_buf, sizeof(g_app_out_buf));
	shell_print(sh, "%s", g_app_out_buf);
	return 0;
}

static int cmd_app_heal(const struct shell *sh, size_t argc, char **argv)
{
	ensure_sandbox_init();
	const char *preset = (argc >= 2) ? argv[1] : "fault_div0";
	int rc = zllm_appfs_heal_demo(preset, g_app_out_buf, sizeof(g_app_out_buf));

	shell_print(sh, "%s", g_app_out_buf);
	return rc;
}

static int cmd_app_tool(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ensure_sandbox_init();
	int rc = zllm_agent_dispatch_tool(argv[1], g_app_out_buf, sizeof(g_app_out_buf));

	shell_print(sh, "%s", g_app_out_buf);
	return rc;
}

ZLLM_SHELL_DEFINE_WRAPPER(app_list)
ZLLM_SHELL_DEFINE_WRAPPER(app_run)
ZLLM_SHELL_DEFINE_WRAPPER(app_theme)
ZLLM_SHELL_DEFINE_WRAPPER(app_heal)
ZLLM_SHELL_DEFINE_WRAPPER(app_tool)

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_app,
	SHELL_CMD_ARG(list, NULL, "List Tiny-C apps in RAM-FS",
		      ZLLM_SHELL_HANDLER(app_list), 1, 0),
	SHELL_CMD_ARG(run, NULL, "Run sandbox app: run <name> [ansi|ascii] [frames]",
		      ZLLM_SHELL_HANDLER(app_run), 2, 2),
	SHELL_CMD_ARG(heal, NULL, "Demonstrate fault trap & self-heal [preset]",
		      ZLLM_SHELL_HANDLER(app_heal), 1, 1),
	SHELL_CMD_ARG(theme, NULL, "Show or set canvas theme [preset]",
		      ZLLM_SHELL_HANDLER(app_theme), 1, 1),
	SHELL_CMD_ARG(tool, NULL, "Dispatch JSON/XML agent tool call: tool <payload>",
		      ZLLM_SHELL_HANDLER(app_tool), 2, 0),
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), app, &sub_app, "Tiny-C sandbox apps & agent tools", NULL, 0, 0);
#endif
