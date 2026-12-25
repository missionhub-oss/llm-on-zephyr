/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#ifdef CONFIG_LLM_RKNPU
#include "rknpu_device.h"
#endif
#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_graph.h"
#endif

static int cmd_model_load(const struct shell *sh, size_t argc, char **argv)
{
	enum zllm_backend backend = ZLLM_BACKEND_AUTO;
	uint32_t req_threads = arch_num_cpus();
	const char *size_hint = NULL;

	for (size_t i = 1U; i < argc; ++i) {
		if (!strcmp(argv[i], "auto")) {
			backend = ZLLM_BACKEND_AUTO;
		} else if (!strcmp(argv[i], "cpu")) {
			backend = ZLLM_BACKEND_CPU;
		} else if (!strcmp(argv[i], "npu")) {
			backend = ZLLM_BACKEND_RKNPU;
		} else if (!strncmp(argv[i], "0x", 2U) || strlen(argv[i]) > 3U) {
			size_hint = argv[i];
		} else {
			uint32_t n = zllm_parse_threads(argv[i]);

			if (n == 0U) {
				shell_error(sh, "Invalid argument: %s", argv[i]);
				return -EINVAL;
			}
			req_threads = n;
		}
	}
	return zllm_engine_load(backend, req_threads, size_hint);
}

static int cmd_model_info(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	zllm_engine_print_info(sh);
	return 0;
}

static int cmd_model_unload(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	zllm_engine_unload();
	shell_print(sh, "model unloaded");
	return 0;
}

#ifdef CONFIG_ZLLM_MULTI_MODEL
static int cmd_model_verify(const struct shell *sh, size_t argc, char **argv)
{
	bool test_npu = (argc >= 2 && !strcmp(argv[1], "npu"));
#ifdef CONFIG_LLM_RKNPU
	if (argc < 2) {
		test_npu = (rknpu_device_init() == 0);
	}
#endif
	return zllm_models_selftest(sh, test_npu);
}
#endif

ZLLM_SHELL_DEFINE_WRAPPER(model_load)
ZLLM_SHELL_DEFINE_WRAPPER(model_info)
ZLLM_SHELL_DEFINE_WRAPPER(model_unload)
#ifdef CONFIG_ZLLM_MULTI_MODEL
ZLLM_SHELL_DEFINE_WRAPPER(model_verify)
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_model,
	SHELL_CMD_ARG(load, NULL, "Load preloaded model: [auto|cpu|npu] [threads] [size]",
		      ZLLM_SHELL_HANDLER(model_load), 1, 3),
	SHELL_CMD_ARG(info, NULL, "Show active model and context status",
		      ZLLM_SHELL_HANDLER(model_info), 1, 0),
	SHELL_CMD_ARG(unload, NULL, "Unload active model and release arena/NPU caches",
		      ZLLM_SHELL_HANDLER(model_unload), 1, 0),
#ifdef CONFIG_ZLLM_MULTI_MODEL
	SHELL_CMD_ARG(verify, NULL, "Verify all model architectures & quant formats [npu]",
		      ZLLM_SHELL_HANDLER(model_verify), 1, 1),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), model, &sub_model, "Model lifecycle: load | info | unload | verify",
		 NULL, 0, 0);
