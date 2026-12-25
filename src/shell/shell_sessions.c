/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/shell/shell.h>

#include "llm_sessions.h"
#ifdef CONFIG_ZLLM_RUNTIME
#include "zllm_tlog.h"
#endif

static int cmd_session_list(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	llm_sessions_list();
	return 0;
}

static int cmd_session_attach(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	int err = 0;
	unsigned long slot = shell_strtoul(argv[1], 10, &err);

	if (err || slot >= LLM_NUM_SESSIONS) {
		shell_error(sh, "Invalid slot (expected 0..%u)", LLM_NUM_SESSIONS - 1U);
		return -EINVAL;
	}
	return llm_sessions_attach((uint32_t)slot);
}

static int cmd_session_detach(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	llm_sessions_detach();
	return 0;
}

#ifdef CONFIG_ZLLM_RUNTIME
static int cmd_session_log(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2 && !strcmp(argv[1], "clear")) {
		zllm_tlog_clear();
		shell_print(sh, "telemetry ring cleared");
		return 0;
	}
	size_t limit = 32U;

	if (argc >= 3 && !strcmp(argv[1], "dump")) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[2], 10, &err);

		if (!err && v > 0UL) {
			limit = (size_t)v;
		}
	}
	zllm_tlog_dump(sh, limit);
	return 0;
}
#endif

ZLLM_SHELL_DEFINE_WRAPPER(session_list)
ZLLM_SHELL_DEFINE_WRAPPER(session_attach)
ZLLM_SHELL_DEFINE_WRAPPER(session_detach)
#ifdef CONFIG_ZLLM_RUNTIME
ZLLM_SHELL_DEFINE_WRAPPER(session_log)
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_session,
	SHELL_CMD_ARG(list, NULL, "List KV session slots",
		      ZLLM_SHELL_HANDLER(session_list), 1, 0),
	SHELL_CMD_ARG(attach, NULL, "Attach KV slot: attach <0|1|2>",
		      ZLLM_SHELL_HANDLER(session_attach), 2, 0),
	SHELL_CMD_ARG(detach, NULL, "Detach slot back to full-context mode",
		      ZLLM_SHELL_HANDLER(session_detach), 1, 0),
#ifdef CONFIG_ZLLM_RUNTIME
	SHELL_CMD_ARG(log, NULL, "Telemetry ring: dump [n] | clear",
		      ZLLM_SHELL_HANDLER(session_log), 1, 2),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), session, &sub_session, "Multi-slot KV sessions & telemetry log", NULL, 0, 0);

#ifdef CONFIG_ZLLM_HYPERVISOR_SHELL
static int cmd_vm_status(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	llm_vm_print_status();
	return 0;
}

static int cmd_vm_action(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	return llm_vm_action(argv[1], argv[2]);
}

static int cmd_vm_fault(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	return llm_fault_inject(argv[1], argv[2]);
}

static int cmd_vm_mailbox(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	llm_mailbox_read();
	return 0;
}

ZLLM_SHELL_DEFINE_WRAPPER(vm_status)
ZLLM_SHELL_DEFINE_WRAPPER(vm_action)
ZLLM_SHELL_DEFINE_WRAPPER(vm_fault)
ZLLM_SHELL_DEFINE_WRAPPER(vm_mailbox)

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_vm,
	SHELL_CMD_ARG(status, NULL, "Show VM status and fault state",
		      ZLLM_SHELL_HANDLER(vm_status), 1, 0),
	SHELL_CMD_ARG(action, NULL, "Run VM action: <linux|zephyr> <act>",
		      ZLLM_SHELL_HANDLER(vm_action), 3, 0),
	SHELL_CMD_ARG(fault, NULL, "Inject fault: <linux|zephyr> <oom|lockup|pcie|irq_storm|deadlock|clear>",
		      ZLLM_SHELL_HANDLER(vm_fault), 3, 0),
	SHELL_CMD_ARG(mailbox, NULL, "Read inter-VM mailbox",
		      ZLLM_SHELL_HANDLER(vm_mailbox), 1, 0),
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), vm, &sub_vm, "Hypervisor VM control, fault injection & mailbox", NULL, 0, 0);
#endif
