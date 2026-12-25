/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RK3588_H
#define LLM_ON_ZEPHYR_RK3588_H

#include <zephyr/shell/shell.h>

#define LLM_RK3588_A76_COUNT    4U
#define LLM_RK3588_VM2_A55_SLOT 5U

int llm_rk3588_init(void);
int llm_rk3588_cpu(unsigned int slot);
int llm_rk3588_run(shell_cmd_handler handler, const struct shell *sh, size_t argc, char **argv);
void llm_rk3588_set_vm2_sim(bool enable);
bool llm_rk3588_get_vm2_sim(void);

#endif
