/* SPDX-License-Identifier: Apache-2.0 */

#ifndef LLM_ON_ZEPHYR_RK3588_H
#define LLM_ON_ZEPHYR_RK3588_H

#include <zephyr/shell/shell.h>

#define LLM_RK3588_A76_COUNT 4U

int llm_rk3588_init(void);
int llm_rk3588_cpu(unsigned int slot);
int llm_rk3588_run(shell_cmd_handler handler, const struct shell *sh, size_t argc, char **argv);

#endif
