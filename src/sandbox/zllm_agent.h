/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_OS_AGENT_H
#define ZLLM_OS_AGENT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

#define ZLLM_AGENT_MAX_KV       12U
#define ZLLM_AGENT_KEY_MAX      24U
#define ZLLM_AGENT_VAL_MAX      128U
#define ZLLM_AGENT_CODE_MAX     3072U

enum zllm_agent_effort {
	AGENT_EFFORT_OFF   = 0,
	AGENT_EFFORT_LOW   = 1,
	AGENT_EFFORT_HIGH  = 2,
	AGENT_EFFORT_XHIGH = 3,
};

enum zllm_agent_pane {
	AGENT_PANE_HUD  = 0,
	AGENT_PANE_APPS = 1,
	AGENT_PANE_APP  = 2,
};

struct zllm_agent_kv {
	char key[ZLLM_AGENT_KEY_MAX];
	char val[ZLLM_AGENT_VAL_MAX];
};

struct zllm_agent_tool_call {
	char                 tool[32];
	char                 name_arg[32];
	char                 lang_arg[12];
	bool                 open_arg;
	bool                 has_code;
	char                 code_arg[ZLLM_AGENT_CODE_MAX];
	struct zllm_agent_kv kvs[ZLLM_AGENT_MAX_KV];
	uint32_t             kv_count;
};

struct zllm_agent_state {
	enum zllm_agent_effort effort;
	enum zllm_agent_pane   right_pane;
	bool                   think_enabled;
	bool                   tools_enabled;
	uint32_t               tool_calls_ok;
	uint32_t               tool_calls_err;
	uint32_t               turns_cleared;
};

/* Initialize OS Agent Harness (theme, canvas, 16-slot RAM-FS, slash/tool state). */
int zllm_agent_init(void *arena_zone_a, size_t arena_bytes);

/* Read current agent runtime state. */
const struct zllm_agent_state *zllm_agent_get_state(void);

/*
 * Parse a tool call from either JSON ({"tool":...,"args":...} or {"name":...,"arguments":...})
 * or Qwen-XML (<tool_call><function=...><parameter=...>...</parameter></function></tool_call>).
 * Returns 0 on success, or -EINVAL if no valid tool call is present.
 */
int zllm_agent_parse_tool_call(const char *input, struct zllm_agent_tool_call *out);

/*
 * Parse and execute a tool call string (JSON or Qwen-XML), writing JSON tool response to out.
 * Supported tools: inspect_os, set_theme, app_write, app_read, app_list, app_run.
 */
int zllm_agent_dispatch_tool(const char *input, char *resp_out, size_t resp_cap);

/*
 * Dispatch interactive OS slash commands:
 *   /effort, /think, /clear, /reset, /tools, /apps, /hud, /stats, /help.
 * Returns 0 if handled, -ENOENT if unknown slash command, -EINVAL if not a slash command.
 */
int zllm_agent_handle_slash(const char *cmd_line, char *out, size_t out_cap);

/* Comprehensive Phase 06 + 00-OS self-test suite. Returns 0 on all-pass, -EIO on failure. */
int zllm_os_selftest(const struct shell *sh);

#endif /* ZLLM_OS_AGENT_H */
