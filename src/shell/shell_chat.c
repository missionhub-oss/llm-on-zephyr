/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#include "llm_engine.h"

static char g_b64_scratch[4096];
static char g_prompt_buf[8192];
static size_t g_prompt_buf_len;
static char g_repl_line[1024];

static int b64_val(unsigned char c)
{
	if (c >= 'A' && c <= 'Z') {
		return (int)(c - 'A');
	}
	if (c >= 'a' && c <= 'z') {
		return (int)(c - 'a') + 26;
	}
	if (c >= '0' && c <= '9') {
		return (int)(c - '0') + 52;
	}
	if (c == '+' || c == '-') {
		return 62;
	}
	if (c == '/' || c == '_') {
		return 63;
	}
	return -1;
}

int zllm_base64_decode(const char *in, size_t in_len, char *out, size_t out_cap,
		       size_t *out_len)
{
	if (!in || !out || out_cap == 0U || !out_len) {
		return -EINVAL;
	}
	uint32_t acc = 0U;
	uint32_t bits = 0U;
	size_t w = 0U;
	bool saw_pad = false;

	for (size_t i = 0U; i < in_len; ++i) {
		unsigned char c = (unsigned char)in[i];

		if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
			continue;
		}
		if (c == '=') {
			saw_pad = true;
			continue;
		}
		if (saw_pad) {
			return -EINVAL;
		}
		int v = b64_val(c);

		if (v < 0) {
			return -EINVAL;
		}
		acc = (acc << 6) | (uint32_t)v;
		bits += 6U;
		if (bits >= 8U) {
			bits -= 8U;
			if (w + 1U >= out_cap) {
				return -ENOSPC;
			}
			out[w++] = (char)((acc >> bits) & 0xffU);
		}
	}
	out[w] = '\0';
	*out_len = w;
	return 0;
}

uint32_t zllm_parse_threads(const char *arg)
{
	int err = 0;
	unsigned long n = shell_strtoul(arg, 10, &err);

	if (err || n == 0UL || n > arch_num_cpus()) {
		printf("[device] invalid thread count: %s\n", arg);
		return 0U;
	}
	return (uint32_t)n;
}

const char *zllm_extract_prompt_arg(char *arg)
{
	while (*arg == ' ' || *arg == '\t') {
		arg++;
	}
	size_t len = strlen(arg);

	while (len > 0U && (arg[len - 1U] == ' ' || arg[len - 1U] == '\t')) {
		arg[--len] = '\0';
	}
	if (len >= 2U && ((arg[0] == '"' && arg[len - 1U] == '"') ||
			  (arg[0] == '\'' && arg[len - 1U] == '\''))) {
		arg[len - 1U] = '\0';
		arg++;
	}
	return arg;
}

static char *trim_line(char *s)
{
	while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') {
		s++;
	}
	size_t len = strlen(s);

	while (len > 0U && (s[len - 1U] == ' ' || s[len - 1U] == '\t' ||
			    s[len - 1U] == '\r' || s[len - 1U] == '\n')) {
		s[--len] = '\0';
	}
	return s;
}

static int run_turn_worker(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 1 || !argv[0] || argv[0][0] == '\0') {
		return -EINVAL;
	}
	return zllm_engine_generate(argv[0], zllm_engine_get_maxgen(), false, false, false, true);
}

static int ensure_ready_worker(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	if (zllm_engine_ready()) {
		return 0;
	}
	return zllm_engine_load(ZLLM_BACKEND_AUTO, arch_num_cpus(), NULL);
}

static void print_repl_help(const struct shell *sh)
{
	shell_print(sh, "Interactive chat commands:");
	shell_print(sh, "  /clear                        Clear conversation KV cache");
	shell_print(sh, "  /effort [off|low|high|xhigh]  Set/show thinking effort (keeps KV)");
	shell_print(sh, "  /think [0|1]                  Alias for /effort off | low");
	shell_print(sh, "  /maxgen [n]                   Set/show max generation tokens (0=unlimited)");
	shell_print(sh, "  /stats                        Show engine, KV usage, and throughput");
	shell_print(sh, "  /help                         Show this help");
	shell_print(sh, "  /exit | /quit | Ctrl+C        Leave interactive chat");
}

/* Return 1 to exit REPL, 0 to continue. */
static int handle_repl_slash(const struct shell *sh, const char *line)
{
	if (!strcmp(line, "/exit") || !strcmp(line, "/quit") || !strcmp(line, "/q")) {
		return 1;
	}
	if (!strcmp(line, "/help") || !strcmp(line, "/?")) {
		print_repl_help(sh);
		return 0;
	}
	if (!strcmp(line, "/clear") || !strcmp(line, "/reset")) {
		zllm_engine_clear_kv();
		shell_print(sh, "[chat] KV cache cleared");
		return 0;
	}
	if (!strcmp(line, "/stats")) {
		zllm_engine_print_stats(sh);
		return 0;
	}
	if (!strncmp(line, "/effort", 7U) && (line[7] == '\0' || line[7] == ' ')) {
		const char *arg = line + 7;

		while (*arg == ' ') {
			arg++;
		}
		if (*arg != '\0') {
			enum zllm_effort_level lvl;

			if (zllm_engine_parse_effort(arg, &lvl) != 0) {
				shell_error(sh, "Usage: /effort [off|low|high|xhigh]");
				return 0;
			}
			(void)zllm_engine_set_effort(lvl);
		}
		shell_print(sh, "[chat] effort=%s (KV preserved)",
			    zllm_engine_effort_name(zllm_engine_get_effort()));
		return 0;
	}
	if (!strncmp(line, "/think", 6U) && (line[6] == '\0' || line[6] == ' ')) {
		const char *arg = line + 6;

		while (*arg == ' ') {
			arg++;
		}
		if (*arg == '\0') {
			enum zllm_effort_level cur = zllm_engine_get_effort();

			(void)zllm_engine_set_effort(cur == ZLLM_EFFORT_OFF ?
						     ZLLM_EFFORT_LOW : ZLLM_EFFORT_OFF);
		} else {
			(void)zllm_engine_set_effort(atoi(arg) != 0 ?
						     ZLLM_EFFORT_LOW : ZLLM_EFFORT_OFF);
		}
		shell_print(sh, "[chat] effort=%s (KV preserved)",
			    zllm_engine_effort_name(zllm_engine_get_effort()));
		return 0;
	}
	if (!strncmp(line, "/maxgen", 7U) && (line[7] == '\0' || line[7] == ' ')) {
		const char *arg = line + 7;

		while (*arg == ' ') {
			arg++;
		}
		if (*arg != '\0') {
			int err = 0;
			unsigned long v = shell_strtoul(arg, 10, &err);

			if (err || v > MAX_GEN_TOKENS) {
				shell_error(sh, "Usage: /maxgen [0..%u]", MAX_GEN_TOKENS);
				return 0;
			}
			zllm_engine_set_maxgen((uint32_t)v);
		}
		shell_print(sh, "[chat] maxgen=%u", zllm_engine_get_maxgen());
		return 0;
	}
	shell_error(sh, "Unknown chat command: %s (type /help)", line);
	return 0;
}

static int run_chat_repl(const struct shell *sh)
{
	if (!zllm_engine_ready()) {
		int rc = ZLLM_SHELL_RUN(ensure_ready_worker, sh, 0, NULL);

		if (rc != 0) {
			shell_print(sh, "No model loaded; load one first with 'zllm model load'.");
			return rc;
		}
	}
	shell_print(sh, "Entering interactive chat (type /help for commands, /exit or Ctrl+C to leave).");

	for (;;) {
		shell_readline_prompt_set(sh, "you> ");
		int n = shell_readline(sh, (uint8_t *)g_repl_line, sizeof(g_repl_line), K_FOREVER);

		if (n < 0) {
			/* Ctrl+C cancels readline and exits interactive chat cleanly. */
			break;
		}
		char *line = trim_line(g_repl_line);

		if (line[0] == '\0') {
			continue;
		}
		if (line[0] == '/') {
			if (handle_repl_slash(sh, line) != 0) {
				break;
			}
			continue;
		}
		char *turn_argv[1] = { line };

		(void)ZLLM_SHELL_RUN(run_turn_worker, sh, 1, turn_argv);
	}

	shell_print(sh, "Left interactive chat.");
	return 0;
}

/* Root handler: 'chat' enters interactive REPL; 'chat "<text>"' runs one multi-turn exchange. */
static int cmd_chat_root(const struct shell *sh, size_t argc, char **argv)
{
	if (argc < 2) {
		return run_chat_repl(sh);
	}
	/* Rejoin unquoted multi-word prompt if needed. */
	if (argc == 2) {
		const char *text = zllm_extract_prompt_arg(argv[1]);

		if (text[0] == '\0') {
			return run_chat_repl(sh);
		}
		char *turn_argv[1] = { (char *)text };

		return ZLLM_SHELL_RUN(run_turn_worker, sh, 1, turn_argv);
	}
	size_t pos = 0U;

	for (size_t i = 1U; i < argc && pos + 2U < sizeof(g_repl_line); ++i) {
		if (i > 1U) {
			g_repl_line[pos++] = ' ';
		}
		size_t l = strlen(argv[i]);

		if (pos + l >= sizeof(g_repl_line)) {
			l = sizeof(g_repl_line) - pos - 1U;
		}
		memcpy(g_repl_line + pos, argv[i], l);
		pos += l;
	}
	g_repl_line[pos] = '\0';
	char *turn_argv[1] = { g_repl_line };

	return ZLLM_SHELL_RUN(run_turn_worker, sh, 1, turn_argv);
}

static int cmd_chat_prompt(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || argv[1][0] == '\0') {
		printf("Usage: zllm chat prompt \"<text>\"\n");
		return -EINVAL;
	}
	const char *text = zllm_extract_prompt_arg(argv[1]);

	if (text[0] == '\0') {
		return -EINVAL;
	}
	return zllm_engine_generate(text, zllm_engine_get_maxgen(), false, true, false, true);
}

static int cmd_chat_clear(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	zllm_engine_clear_kv();
	shell_print(sh, "KV-cache cleared.");
	return 0;
}

static int cmd_chat_effort(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2) {
		enum zllm_effort_level lvl;

		if (zllm_engine_parse_effort(argv[1], &lvl) != 0) {
			shell_error(sh, "Usage: zllm chat effort [off|low|high|xhigh]");
			return -EINVAL;
		}
		(void)zllm_engine_set_effort(lvl);
	}
	shell_print(sh, "effort=%s (KV preserved)",
		    zllm_engine_effort_name(zllm_engine_get_effort()));
	return 0;
}

static int cmd_chat_maxgen(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v > MAX_GEN_TOKENS) {
			shell_error(sh, "Usage: zllm chat maxgen [0..%u]", MAX_GEN_TOKENS);
			return -EINVAL;
		}
		zllm_engine_set_maxgen((uint32_t)v);
	}
	uint32_t m = zllm_engine_get_maxgen();

	shell_print(sh, "maxgen=%u (%s)", m,
		    m == 0U ? "unlimited until EOS" : "fixed limit");
	return 0;
}

static int cmd_chat_b64(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || !argv[1][0]) {
		printf("Usage: zllm chat b64 <base64_utf8>\n");
		return -EINVAL;
	}
	size_t dec_len = 0U;
	int rc = zllm_base64_decode(argv[1], strlen(argv[1]), g_b64_scratch,
				    sizeof(g_b64_scratch), &dec_len);

	if (rc != 0 || dec_len == 0U) {
		printf("[chat] invalid base64 payload (%d)\n", rc);
		return rc ? rc : -EINVAL;
	}
	return zllm_engine_generate_ex(g_b64_scratch, zllm_engine_get_maxgen(), false,
				       false, false, true, true, false);
}

static int cmd_chat_buf(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2) {
		printf("Usage: zllm chat buf clear | append <b64> | run | bench <max_tok>\n");
		return -EINVAL;
	}
	if (!strcmp(argv[1], "clear")) {
		g_prompt_buf_len = 0U;
		g_prompt_buf[0] = '\0';
		printf("[chat] prompt buffer cleared\n");
		return 0;
	}
	if (!strcmp(argv[1], "append")) {
		if (argc < 3 || !argv[2][0]) {
			printf("Usage: zllm chat buf append <base64_chunk>\n");
			return -EINVAL;
		}
		size_t dec_len = 0U;
		int rc = zllm_base64_decode(argv[2], strlen(argv[2]),
					    g_prompt_buf + g_prompt_buf_len,
					    sizeof(g_prompt_buf) - g_prompt_buf_len, &dec_len);

		if (rc != 0) {
			printf("[chat] buf append failed (%d)\n", rc);
			return rc;
		}
		g_prompt_buf_len += dec_len;
		printf("[chat] buf_len=%zu\n", g_prompt_buf_len);
		return 0;
	}
	if (!strcmp(argv[1], "run") || !strcmp(argv[1], "chat")) {
		if (g_prompt_buf_len == 0U) {
			printf("[chat] prompt buffer is empty\n");
			return -EINVAL;
		}
		return zllm_engine_generate_ex(g_prompt_buf, zllm_engine_get_maxgen(), false,
					       false, false, true, true, false);
	}
	if (!strcmp(argv[1], "bench")) {
		if (g_prompt_buf_len == 0U) {
			printf("[chat] prompt buffer is empty\n");
			return -EINVAL;
		}
		uint32_t max_tok = CONFIG_LLM_BENCH_TOKENS;

		if (argc >= 3) {
			int err = 0;
			unsigned long v = shell_strtoul(argv[2], 10, &err);

			if (err || v > MAX_GEN_TOKENS) {
				printf("[chat] invalid generation length\n");
				return -EINVAL;
			}
			max_tok = (uint32_t)v;
		}
		return zllm_engine_generate_ex(g_prompt_buf, max_tok, false,
					       true, false, true, true, true);
	}
	printf("Usage: zllm chat buf clear | append <b64> | run | bench <max_tok>\n");
	return -EINVAL;
}

ZLLM_SHELL_DEFINE_WRAPPER(chat_prompt)
ZLLM_SHELL_DEFINE_WRAPPER(chat_clear)
ZLLM_SHELL_DEFINE_WRAPPER(chat_effort)
ZLLM_SHELL_DEFINE_WRAPPER(chat_maxgen)
ZLLM_SHELL_DEFINE_WRAPPER(chat_b64)
ZLLM_SHELL_DEFINE_WRAPPER(chat_buf)

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_chat,
	SHELL_CMD_ARG(prompt, NULL, "Single stateless generation: prompt \"<text>\"",
		      ZLLM_SHELL_HANDLER(chat_prompt), 2, 0),
	SHELL_CMD_ARG(clear, NULL, "Clear active conversation KV cache",
		      ZLLM_SHELL_HANDLER(chat_clear), 1, 0),
	SHELL_CMD_ARG(effort, NULL, "Set/show thinking effort [off|low|high|xhigh] (keeps KV)",
		      ZLLM_SHELL_HANDLER(chat_effort), 1, 1),
	SHELL_CMD_ARG(maxgen, NULL, "Set/show max generated tokens (0=unlimited)",
		      ZLLM_SHELL_HANDLER(chat_maxgen), 1, 1),
	SHELL_CMD_ARG(b64, NULL, "Streaming UTF-8 turn from Base64 payload",
		      ZLLM_SHELL_HANDLER(chat_b64), 2, 0),
	SHELL_CMD_ARG(buf, NULL, "Long prompt buffer: clear | append <b64> | run | bench <n>",
		      ZLLM_SHELL_HANDLER(chat_buf), 2, 2),
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), chat, &sub_chat,
		 "Interactive multi-turn chat (no args) or single turn: zllm chat [\"<text>\"]",
		 cmd_chat_root, 1, SHELL_OPT_ARG_CHECK_SKIP);
