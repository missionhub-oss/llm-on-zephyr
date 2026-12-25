/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_SHELL_COMMON_H
#define ZLLM_SHELL_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <zephyr/shell/shell.h>

#include "zllm_engine.h"

#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#define ZLLM_SHELL_DEFINE_WRAPPER(name)                                             \
	static int zllm_sh_##name(const struct shell *sh, size_t argc, char **argv) \
	{                                                                           \
		return llm_rk3588_run(cmd_##name, sh, argc, argv);                  \
	}
#define ZLLM_SHELL_HANDLER(name) zllm_sh_##name
#define ZLLM_SHELL_RUN(fn, sh, argc, argv) llm_rk3588_run((fn), (sh), (argc), (argv))
#else
#define ZLLM_SHELL_DEFINE_WRAPPER(name)
#define ZLLM_SHELL_HANDLER(name) cmd_##name
#define ZLLM_SHELL_RUN(fn, sh, argc, argv) ((fn)((sh), (argc), (argv)))
#endif

uint32_t zllm_parse_threads(const char *arg);
const char *zllm_extract_prompt_arg(char *arg);
int zllm_base64_decode(const char *in, size_t in_len, char *out, size_t out_cap,
		       size_t *out_len);

#ifdef CONFIG_LLM_RKNPU
int zllm_cmd_npu(const struct shell *sh, size_t argc, char **argv);
#endif

#endif /* ZLLM_SHELL_COMMON_H */
