/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/shell/shell.h>

SHELL_SUBCMD_SET_CREATE(zllm_cmds, (zllm));
SHELL_CMD_REGISTER(zllm, &zllm_cmds, "zLLM inference engine and on-device runtime", NULL);
