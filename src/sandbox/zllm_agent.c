/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_agent.h"

#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

#include "zllm_appfs.h"
#include "zllm_canvas.h"
#include "zllm_theme.h"
#include "zllm_tinyc.h"

static struct zllm_agent_state g_agent;
static bool g_agent_inited;
/* Static tool-call scratch (~5 KiB) to keep Zephyr shell thread stacks small. */
static struct zllm_agent_tool_call g_tc_scratch;
static char g_code_scratch[ZLLM_AGENT_CODE_MAX];

static void os_log(const struct shell *sh, const char *fmt, ...)
{
	char line[256];
	va_list ap;

	va_start(ap, fmt);
	(void)vsnprintf(line, sizeof(line), fmt, ap);
	va_end(ap);

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	printf("%s\n", line);
}

static const char *effort_str(enum zllm_agent_effort e)
{
	switch (e) {
	case AGENT_EFFORT_OFF:
		return "off";
	case AGENT_EFFORT_LOW:
		return "low";
	case AGENT_EFFORT_HIGH:
		return "high";
	case AGENT_EFFORT_XHIGH:
		return "xhigh";
	default:
		return "off";
	}
}

static const char *pane_str(enum zllm_agent_pane p)
{
	switch (p) {
	case AGENT_PANE_HUD:
		return "hud";
	case AGENT_PANE_APPS:
		return "apps";
	case AGENT_PANE_APP:
		return "app";
	default:
		return "hud";
	}
}

int zllm_agent_init(void *arena_zone_a, size_t arena_bytes)
{
	zllm_theme_init();
	zllm_canvas_init(zllm_canvas_default());
	(void)zllm_appfs_init(arena_zone_a, arena_bytes);

	memset(&g_agent, 0, sizeof(g_agent));
	g_agent.effort = AGENT_EFFORT_LOW;
	g_agent.right_pane = AGENT_PANE_HUD;
	g_agent.think_enabled = true;
	g_agent.tools_enabled = true;
	g_agent_inited = true;
	return 0;
}

const struct zllm_agent_state *zllm_agent_get_state(void)
{
	if (!g_agent_inited) {
		(void)zllm_agent_init(NULL, 0U);
	}
	return &g_agent;
}

static void store_arg_kv(struct zllm_agent_tool_call *out,
			 const char *key, const char *val, size_t val_len)
{
	if (strcmp(key, "name") == 0) {
		size_t n = (val_len < sizeof(out->name_arg) - 1U) ?
			   val_len : (sizeof(out->name_arg) - 1U);
		memcpy(out->name_arg, val, n);
		out->name_arg[n] = '\0';
		return;
	}
	if (strcmp(key, "lang") == 0) {
		size_t n = (val_len < sizeof(out->lang_arg) - 1U) ?
			   val_len : (sizeof(out->lang_arg) - 1U);
		memcpy(out->lang_arg, val, n);
		out->lang_arg[n] = '\0';
		return;
	}
	if (strcmp(key, "open") == 0) {
		out->open_arg = !(val_len > 0U &&
				  (val[0] == 'f' || val[0] == 'F' || val[0] == '0'));
		return;
	}
	if (strcmp(key, "code") == 0 || strcmp(key, "html") == 0) {
		size_t n = (val_len < sizeof(out->code_arg) - 1U) ?
			   val_len : (sizeof(out->code_arg) - 1U);
		memcpy(out->code_arg, val, n);
		out->code_arg[n] = '\0';
		out->has_code = true;
		return;
	}
	if (out->kv_count < ZLLM_AGENT_MAX_KV) {
		struct zllm_agent_kv *kv = &out->kvs[out->kv_count++];
		size_t kn = strlen(key);
		size_t vn = val_len;

		if (kn >= sizeof(kv->key)) {
			kn = sizeof(kv->key) - 1U;
		}
		if (vn >= sizeof(kv->val)) {
			vn = sizeof(kv->val) - 1U;
		}
		memcpy(kv->key, key, kn);
		kv->key[kn] = '\0';
		memcpy(kv->val, val, vn);
		kv->val[vn] = '\0';
	}
}

static const char *skip_ws(const char *p, const char *end)
{
	while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
		p++;
	}
	return p;
}

static const char *parse_json_string(const char *p, const char *end,
				     char *dst, size_t dst_cap, size_t *out_len)
{
	if (p >= end || *p != '"') {
		return NULL;
	}
	p++;
	size_t w = 0U;

	while (p < end && *p != '"') {
		char ch = *p++;

		if (ch == '\\' && p < end) {
			char esc = *p++;

			switch (esc) {
			case 'n':
				ch = '\n';
				break;
			case 'r':
				ch = '\r';
				break;
			case 't':
				ch = '\t';
				break;
			case '"':
				ch = '"';
				break;
			case '\\':
				ch = '\\';
				break;
			case '/':
				ch = '/';
				break;
			default:
				ch = esc;
				break;
			}
		}
		if (w + 1U < dst_cap) {
			dst[w++] = ch;
		}
	}
	if (p >= end || *p != '"') {
		return NULL;
	}
	dst[w] = '\0';
	if (out_len) {
		*out_len = w;
	}
	return p + 1;
}

static const char *parse_json_obj_kvs(const char *p, const char *end,
				      struct zllm_agent_tool_call *out,
				      bool is_top_level)
{
	p = skip_ws(p, end);
	if (p >= end || *p != '{') {
		return NULL;
	}
	p++;
	while (p < end) {
		p = skip_ws(p, end);
		if (p >= end) {
			return NULL;
		}
		if (*p == '}') {
			return p + 1;
		}

		char key[32];
		size_t klen = 0U;

		p = parse_json_string(p, end, key, sizeof(key), &klen);
		if (!p) {
			return NULL;
		}
		p = skip_ws(p, end);
		if (p >= end || *p != ':') {
			return NULL;
		}
		p = skip_ws(p + 1, end);
		if (p >= end) {
			return NULL;
		}

		if (*p == '{') {
			/* Nested arguments / args object */
			p = parse_json_obj_kvs(p, end, out, false);
			if (!p) {
				return NULL;
			}
		} else if (*p == '"') {
			size_t vlen = 0U;

			p = parse_json_string(p, end, g_code_scratch, sizeof(g_code_scratch), &vlen);
			if (!p) {
				return NULL;
			}
			if (is_top_level && (strcmp(key, "tool") == 0 || strcmp(key, "name") == 0)) {
				size_t tn = (vlen < sizeof(out->tool) - 1U) ?
					    vlen : (sizeof(out->tool) - 1U);
				memcpy(out->tool, g_code_scratch, tn);
				out->tool[tn] = '\0';
			} else {
				store_arg_kv(out, key, g_code_scratch, vlen);
			}
		} else {
			/* Primitive value (number / bool / null) */
			const char *vs = p;

			while (p < end && *p != ',' && *p != '}' &&
			       *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
				p++;
			}
			store_arg_kv(out, key, vs, (size_t)(p - vs));
		}

		p = skip_ws(p, end);
		if (p < end && *p == ',') {
			p++;
			continue;
		}
		if (p < end && *p == '}') {
			return p + 1;
		}
		return NULL;
	}
	return NULL;
}

static int parse_qwen_xml(const char *s, const char *end, struct zllm_agent_tool_call *out)
{
	const char *fn = strstr(s, "<function=");

	if (!fn || fn >= end) {
		return -EINVAL;
	}
	fn += 10;
	const char *gt = strchr(fn, '>');

	if (!gt || gt >= end) {
		return -EINVAL;
	}
	size_t tlen = (size_t)(gt - fn);

	if (tlen == 0U) {
		return -EINVAL;
	}
	if (tlen >= sizeof(out->tool)) {
		tlen = sizeof(out->tool) - 1U;
	}
	memcpy(out->tool, fn, tlen);
	out->tool[tlen] = '\0';

	const char *p = gt + 1;

	while (p < end) {
		const char *pt = strstr(p, "<parameter=");

		if (!pt || pt >= end) {
			break;
		}
		pt += 11;
		const char *pgt = strchr(pt, '>');

		if (!pgt || pgt >= end) {
			break;
		}
		char key[32];
		size_t kl = (size_t)(pgt - pt);

		if (kl >= sizeof(key)) {
			kl = sizeof(key) - 1U;
		}
		memcpy(key, pt, kl);
		key[kl] = '\0';

		const char *vs = pgt + 1;
		const char *ve = strstr(vs, "</parameter>");

		if (!ve || ve > end) {
			return -EINVAL;
		}
		/* Trim a single leading/trailing newline around XML parameter body. */
		if (vs < ve && *vs == '\n') {
			vs++;
		}
		while (ve > vs && (ve[-1] == '\n' || ve[-1] == '\r')) {
			ve--;
		}
		store_arg_kv(out, key, vs, (size_t)(ve - vs));
		p = ve + 12;
	}

	return (out->tool[0] != '\0') ? 0 : -EINVAL;
}

int zllm_agent_parse_tool_call(const char *input, struct zllm_agent_tool_call *out)
{
	if (!input || !out) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));
	out->open_arg = true;

	const char *start = input;
	const char *end = input + strlen(input);

	/* Unwrap optional <tool_call>...</tool_call> envelope. */
	const char *tc_open = strstr(input, "<tool_call>");

	if (tc_open) {
		start = tc_open + 11;
		const char *tc_close = strstr(start, "</tool_call>");

		if (tc_close) {
			end = tc_close;
		}
	}

	start = skip_ws(start, end);
	if (start >= end) {
		return -EINVAL;
	}

	/* Check Qwen XML <function=...> format first. */
	const char *fn_tag = strstr(start, "<function=");

	if (fn_tag && fn_tag < end) {
		return parse_qwen_xml(start, end, out);
	}

	/* Otherwise parse JSON payload. */
	const char *brace = strchr(start, '{');

	if (!brace || brace >= end) {
		return -EINVAL;
	}
	const char *after = parse_json_obj_kvs(brace, end, out, true);

	if (!after || out->tool[0] == '\0') {
		return -EINVAL;
	}
	return 0;
}

static size_t json_escape_copy(char *dst, size_t dst_cap, const char *src)
{
	size_t w = 0U;

	if (!dst || dst_cap == 0U || !src) {
		return 0U;
	}
	for (const char *p = src; *p != '\0' && w + 3U < dst_cap; ++p) {
		if (*p == '"' || *p == '\\') {
			dst[w++] = '\\';
			dst[w++] = *p;
		} else if (*p == '\n') {
			dst[w++] = '\\';
			dst[w++] = 'n';
		} else if (*p == '\r') {
			dst[w++] = '\\';
			dst[w++] = 'r';
		} else if (*p == '\t') {
			dst[w++] = '\\';
			dst[w++] = 't';
		} else if ((unsigned char)*p >= 0x20U) {
			dst[w++] = *p;
		}
	}
	dst[w] = '\0';
	return w;
}

int zllm_agent_dispatch_tool(const char *input, char *resp_out, size_t resp_cap)
{
	if (!g_agent_inited) {
		(void)zllm_agent_init(NULL, 0U);
	}
	if (!input || !resp_out || resp_cap == 0U) {
		return -EINVAL;
	}

	if (zllm_agent_parse_tool_call(input, &g_tc_scratch) != 0) {
		g_agent.tool_calls_err++;
		(void)snprintf(resp_out, resp_cap,
			       "{\"ok\":false,\"error\":\"Invalid tool call format\"}");
		return -EINVAL;
	}

	const struct zllm_agent_tool_call *tc = &g_tc_scratch;

	if (strcmp(tc->tool, "inspect_os") == 0) {
		char theme_json[256];
		char apps_json[512];
		const struct zllm_app_slot_info *act =
			zllm_appfs_slot_info(zllm_appfs_active_slot());

		(void)zllm_theme_info(theme_json, sizeof(theme_json));
		(void)zllm_appfs_list(apps_json, sizeof(apps_json), true);
		(void)snprintf(resp_out, resp_cap,
			       "{\"ok\":true,\"os\":\"zLLM-OS\",\"canvas\":\"%ux%u\","
			       "\"pane\":\"%s\",\"active_app\":\"%s\","
			       "\"effort\":\"%s\",\"think\":%s,\"tools\":%s,"
			       "\"theme\":%s,\"registry\":%s}",
			       (unsigned)ZLLM_CANVAS_W, (unsigned)ZLLM_CANVAS_H,
			       pane_str(g_agent.right_pane),
			       (act && act->lang != APP_LANG_NONE) ? act->name : "",
			       effort_str(g_agent.effort),
			       g_agent.think_enabled ? "true" : "false",
			       g_agent.tools_enabled ? "true" : "false",
			       theme_json, apps_json);
		g_agent.tool_calls_ok++;
		return 0;
	}

	if (strcmp(tc->tool, "set_theme") == 0) {
		bool applied = false;

		if (tc->name_arg[0] != '\0' &&
		    zllm_theme_set_preset(tc->name_arg) == 0) {
			applied = true;
		}
		for (uint32_t i = 0U; i < tc->kv_count; ++i) {
			if (zllm_theme_set_custom(tc->kvs[i].key, tc->kvs[i].val) == 0) {
				applied = true;
			}
		}
		if (!applied) {
			g_agent.tool_calls_err++;
			(void)snprintf(resp_out, resp_cap,
				       "{\"ok\":false,\"error\":\"Invalid theme preset or color\"}");
			return -EINVAL;
		}
		char theme_json[256];

		(void)zllm_theme_info(theme_json, sizeof(theme_json));
		(void)snprintf(resp_out, resp_cap, "{\"ok\":true,\"theme\":%s}", theme_json);
		g_agent.tool_calls_ok++;
		return 0;
	}

	if (strcmp(tc->tool, "app_list") == 0) {
		(void)zllm_appfs_list(resp_out, resp_cap, true);
		g_agent.tool_calls_ok++;
		return 0;
	}

	if (strcmp(tc->tool, "app_read") == 0) {
		enum zllm_app_lang lang = APP_LANG_NONE;
		int len = zllm_appfs_read(tc->name_arg, g_code_scratch,
					  sizeof(g_code_scratch), &lang);
		if (len < 0) {
			g_agent.tool_calls_err++;
			(void)snprintf(resp_out, resp_cap,
				       "{\"ok\":false,\"error\":\"App not found\"}");
			return len;
		}
		char escaped[1024];

		(void)json_escape_copy(escaped, sizeof(escaped), g_code_scratch);
		(void)snprintf(resp_out, resp_cap,
			       "{\"ok\":true,\"name\":\"%s\",\"lang\":\"%s\","
			       "\"bytes\":%d,\"code\":\"%s\"}",
			       tc->name_arg, (lang == APP_LANG_WEB) ? "web" : "c",
			       len, escaped);
		g_agent.tool_calls_ok++;
		return 0;
	}

	if (strcmp(tc->tool, "app_write") == 0) {
		enum zllm_app_lang lang = APP_LANG_C;

		if (strcmp(tc->lang_arg, "web") == 0) {
			lang = APP_LANG_WEB;
		} else if (strcmp(tc->lang_arg, "asm") == 0) {
			lang = APP_LANG_ASM;
		}
		char err[ZLLM_APPFS_ERR_MAX];
		int slot = zllm_appfs_write(tc->name_arg, tc->code_arg,
					    strlen(tc->code_arg), lang,
					    tc->open_arg, err, sizeof(err));
		if (slot < 0) {
			g_agent.tool_calls_err++;
			char esc_err[192];

			(void)json_escape_copy(esc_err, sizeof(esc_err), err);
			(void)snprintf(resp_out, resp_cap,
				       "{\"ok\":false,\"error\":\"%s\"}", esc_err);
			return slot;
		}
		if (tc->open_arg && lang == APP_LANG_C) {
			g_agent.right_pane = AGENT_PANE_APP;
		}
		const struct zllm_app_slot_info *info = zllm_appfs_slot_info(slot);

		(void)snprintf(resp_out, resp_cap,
			       "{\"ok\":true,\"slot\":%d,\"name\":\"%s\",\"ops\":%d}",
			       slot, tc->name_arg,
			       info ? (int)info->tc_meta.code_len : 0);
		g_agent.tool_calls_ok++;
		return 0;
	}

	if (strcmp(tc->tool, "app_run") == 0) {
		int32_t frames = 1;
		int32_t key = 0;

		for (uint32_t i = 0U; i < tc->kv_count; ++i) {
			if (strcmp(tc->kvs[i].key, "frames") == 0) {
				frames = (int32_t)strtol(tc->kvs[i].val, NULL, 10);
			} else if (strcmp(tc->kvs[i].key, "key") == 0) {
				key = (int32_t)strtol(tc->kvs[i].val, NULL, 10);
			}
		}
		struct zllm_tinyc_run_result res;
		int rc = zllm_appfs_run(tc->name_arg, frames, key, NULL, &res);

		if (rc != 0) {
			g_agent.tool_calls_err++;
			char esc_err[192];

			(void)json_escape_copy(esc_err, sizeof(esc_err), res.fault_msg);
			(void)snprintf(resp_out, resp_cap,
				       "{\"ok\":false,\"fault\":\"%s\",\"error\":\"%s\"}",
				       zllm_tinyc_fault_name(res.fault), esc_err);
			return rc;
		}
		g_agent.right_pane = AGENT_PANE_APP;
		uint32_t px = zllm_canvas_count_nonbg(zllm_canvas_default(), 0U);

		(void)snprintf(resp_out, resp_cap,
			       "{\"ok\":true,\"name\":\"%s\",\"steps\":%u,\"pixels\":%u}",
			       tc->name_arg, (unsigned)res.steps_used, (unsigned)px);
		g_agent.tool_calls_ok++;
		return 0;
	}

	g_agent.tool_calls_err++;
	(void)snprintf(resp_out, resp_cap, "{\"ok\":false,\"error\":\"Unknown tool\"}");
	return -ENOENT;
}

int zllm_agent_handle_slash(const char *cmd_line, char *out, size_t out_cap)
{
	if (!g_agent_inited) {
		(void)zllm_agent_init(NULL, 0U);
	}
	if (!cmd_line || cmd_line[0] != '/' || !out || out_cap == 0U) {
		return -EINVAL;
	}

	/* Split command word and optional argument. */
	char cmd[24];
	const char *p = cmd_line;
	size_t ci = 0U;

	while (*p != '\0' && *p != ' ' && *p != '\t' && ci + 1U < sizeof(cmd)) {
		cmd[ci++] = (char)tolower((unsigned char)*p++);
	}
	cmd[ci] = '\0';
	while (*p == ' ' || *p == '\t') {
		p++;
	}

	if (strcmp(cmd, "/effort") == 0) {
		if (*p == '\0') {
			(void)snprintf(out, out_cap, "[Reasoning effort: %s]",
				       effort_str(g_agent.effort));
			return 0;
		}
		if (strncmp(p, "off", 3U) == 0) {
			g_agent.effort = AGENT_EFFORT_OFF;
			g_agent.think_enabled = false;
		} else if (strncmp(p, "low", 3U) == 0) {
			g_agent.effort = AGENT_EFFORT_LOW;
			g_agent.think_enabled = true;
		} else if (strncmp(p, "high", 4U) == 0) {
			g_agent.effort = AGENT_EFFORT_HIGH;
			g_agent.think_enabled = true;
		} else if (strncmp(p, "xhigh", 5U) == 0) {
			g_agent.effort = AGENT_EFFORT_XHIGH;
			g_agent.think_enabled = true;
		} else {
			(void)snprintf(out, out_cap, "Usage: /effort off|low|high|xhigh");
			return -EINVAL;
		}
		(void)snprintf(out, out_cap, "[Reasoning effort: %s]", effort_str(g_agent.effort));
		return 0;
	}

	if (strcmp(cmd, "/think") == 0) {
		if (strncmp(p, "on", 2U) == 0) {
			g_agent.think_enabled = true;
		} else if (strncmp(p, "off", 3U) == 0) {
			g_agent.think_enabled = false;
		} else {
			g_agent.think_enabled = !g_agent.think_enabled;
		}
		g_agent.effort = g_agent.think_enabled ? AGENT_EFFORT_LOW : AGENT_EFFORT_OFF;
		(void)snprintf(out, out_cap, "[Thinking: %s]",
			       g_agent.think_enabled ? "ON" : "OFF");
		return 0;
	}

	if (strcmp(cmd, "/clear") == 0) {
		g_agent.turns_cleared++;
		zllm_canvas_cls(zllm_canvas_default(), zllm_theme_current()->bg);
		(void)snprintf(out, out_cap, "[Conversation & canvas cleared]");
		return 0;
	}

	if (strcmp(cmd, "/reset") == 0) {
		zllm_theme_init();
		zllm_canvas_init(zllm_canvas_default());
		(void)zllm_appfs_reset_defaults();
		g_agent.effort = AGENT_EFFORT_LOW;
		g_agent.right_pane = AGENT_PANE_HUD;
		g_agent.think_enabled = true;
		g_agent.tools_enabled = true;
		(void)snprintf(out, out_cap, "[OS reset to factory defaults]");
		return 0;
	}

	if (strcmp(cmd, "/tools") == 0) {
		if (strncmp(p, "on", 2U) == 0) {
			g_agent.tools_enabled = true;
		} else if (strncmp(p, "off", 3U) == 0) {
			g_agent.tools_enabled = false;
		} else {
			g_agent.tools_enabled = !g_agent.tools_enabled;
		}
		(void)snprintf(out, out_cap, "[Agent Tools: %s]",
			       g_agent.tools_enabled ? "ON" : "OFF");
		return 0;
	}

	if (strcmp(cmd, "/apps") == 0) {
		g_agent.right_pane = AGENT_PANE_APPS;
		(void)zllm_appfs_list(out, out_cap, false);
		return 0;
	}

	if (strcmp(cmd, "/hud") == 0) {
		g_agent.right_pane = AGENT_PANE_HUD;
		(void)zllm_appfs_run("sysmon", 1, 0, NULL, NULL);
		(void)snprintf(out, out_cap, "[Right pane: HUD (sysmon refreshed)]");
		return 0;
	}

	if (strcmp(cmd, "/stats") == 0) {
		const struct zllm_theme_palette *th = zllm_theme_current();
		const struct zllm_canvas *cv = zllm_canvas_default();

		(void)snprintf(out, out_cap,
			       "[theme=%s | pane=%s | effort=%s | think=%s | tools=%s | "
			       "frames=%u | tool_ok=%u | tool_err=%u]",
			       th->name, pane_str(g_agent.right_pane),
			       effort_str(g_agent.effort),
			       g_agent.think_enabled ? "on" : "off",
			       g_agent.tools_enabled ? "on" : "off",
			       (unsigned)cv->frame_count,
			       (unsigned)g_agent.tool_calls_ok,
			       (unsigned)g_agent.tool_calls_err);
		return 0;
	}

	if (strcmp(cmd, "/help") == 0) {
		(void)snprintf(out, out_cap,
			       "Cmds: /effort off|low|high|xhigh /think /clear /reset "
			       "/tools /apps /hud /stats /help\n"
			       "Tools: inspect_os set_theme app_write app_read app_list app_run");
		return 0;
	}

	(void)snprintf(out, out_cap, "Unknown command '%s'. Try /help.", cmd);
	return -ENOENT;
}

int zllm_os_selftest(const struct shell *sh)
{
	int failures = 0;
	char resp[1024];
	char err[ZLLM_APPFS_ERR_MAX];

	(void)zllm_agent_init(NULL, 0U);

	/* 1. Tiny-C compile + exec language coverage (recursion, arrays, pointers, ops). */
	static const char k_lang_test[] =
		"#include <os.h>\n"
		"int g_arr[4] = { 3, 5, 7, 11 };\n"
		"int fact(int n) { return (n <= 1) ? 1 : (n * fact(n - 1)); }\n"
		"int main() {\n"
		"  int sum = 0;\n"
		"  int *p = &g_arr[0];\n"
		"  for (int i = 0; i < 4; i++) {\n"
		"    if (i == 2) continue;\n"
		"    sum += *(p + i);\n"
		"  }\n"
		"  int f = fact(5);\n"
		"  char buf[16];\n"
		"  strcpy(buf, \"zllm\");\n"
		"  int sl = strlen(buf);\n"
		"  print(\"OK\");\n"
		"  return f + sum + sl;\n" /* 120 + (3+5+11) + 4 = 143 */
		"}\n";

	char print_cap[64] = { 0 };
	struct zllm_tinyc_host_env env = {
		.canvas = zllm_canvas_default(),
		.print_buf = print_cap,
		.print_cap = sizeof(print_cap),
	};
	struct zllm_tinyc_run_result r;

	if (zllm_appfs_write("lang_test", k_lang_test, strlen(k_lang_test),
			     APP_LANG_C, false, err, sizeof(err)) < 0 ||
	    zllm_appfs_run("lang_test", 1, 0, &env, &r) != 0 ||
	    r.fault != TINYC_FAULT_NONE || r.ret_val != 143 ||
	    strcmp(print_cap, "OK") != 0) {
		os_log(sh, "[os-test] FAIL tinyc_lang ret=%d fault=%s err=%s",
		       (int)r.ret_val, zllm_tinyc_fault_name(r.fault), err);
		failures++;
	} else {
		os_log(sh, "[os-test] PASS tinyc_lang (ret=143, steps=%u)",
		       (unsigned)r.steps_used);
	}
	(void)zllm_appfs_delete("lang_test");

	/* 2. Fault traps: DIV0, OOB, TIMEOUT (500k steps), and atomic compile preservation. */
	if (zllm_appfs_run("fault_div0", 1, 0, NULL, &r) == 0 || r.fault != TINYC_FAULT_DIV0) {
		os_log(sh, "[os-test] FAIL trap_div0 fault=%s", zllm_tinyc_fault_name(r.fault));
		failures++;
	} else {
		os_log(sh, "[os-test] PASS trap_div0 (%s)", r.fault_msg);
	}

	if (zllm_appfs_run("fault_oob", 1, 0, NULL, &r) == 0 || r.fault != TINYC_FAULT_OOB) {
		os_log(sh, "[os-test] FAIL trap_oob fault=%s", zllm_tinyc_fault_name(r.fault));
		failures++;
	} else {
		os_log(sh, "[os-test] PASS trap_oob (%s)", r.fault_msg);
	}

	if (zllm_appfs_run("fault_loop", 1, 0, NULL, &r) == 0 ||
	    r.fault != TINYC_FAULT_TIMEOUT || r.steps_used != ZLLM_TINYC_MAX_STEPS) {
		os_log(sh, "[os-test] FAIL trap_timeout fault=%s steps=%u",
		       zllm_tinyc_fault_name(r.fault), (unsigned)r.steps_used);
		failures++;
	} else {
		os_log(sh, "[os-test] PASS trap_timeout (steps=%u)", (unsigned)r.steps_used);
	}

	/* Atomic compile-before-commit: broken overwrite MUST NOT clobber working sysmon! */
	const char *bad_src = "void on_draw() { int x = ; }\n";
	int bad_rc = zllm_appfs_write("sysmon", bad_src, strlen(bad_src),
				      APP_LANG_C, false, err, sizeof(err));

	if (bad_rc >= 0 || strstr(err, "Line ") == NULL ||
	    zllm_appfs_run("sysmon", 1, 0, NULL, &r) != 0) {
		os_log(sh, "[os-test] FAIL atomic_preserve rc=%d err=%s", bad_rc, err);
		failures++;
	} else {
		os_log(sh, "[os-test] PASS atomic_preserve (rejected '%s', sysmon intact)", err);
	}

	/* APP_LANG_ASM must be rejected cleanly. */
	if (zllm_appfs_write("bad_asm", "nop", 3U, APP_LANG_ASM, false, err, sizeof(err)) != -ENOTSUP) {
		os_log(sh, "[os-test] FAIL reject_asm");
		failures++;
	}

	/* Phase-06 self-healing demo across all 4 broken presets. */
	static const char *const k_presets[] = {
		"fault_div0", "fault_oob", "fault_loop", "fault_syntax"
	};
	for (size_t i = 0U; i < 4U; ++i) {
		if (zllm_appfs_heal_demo(k_presets[i], resp, sizeof(resp)) != 0) {
			os_log(sh, "[os-test] FAIL heal_demo %s", k_presets[i]);
			failures++;
		}
	}
	(void)zllm_appfs_reset_defaults();

	/* 3. Built-in demo apps: sysmon, cube3d, arkanoid + animation + ANSI/ASCII render. */
	static const char *const k_demos[] = { "sysmon", "cube3d", "arkanoid" };
	static const uint32_t k_demo_bgs[] = { 0x090d14U, 0x090d14U, 0x0b0618U };

	for (size_t i = 0U; i < 3U; ++i) {
		zllm_canvas_init(zllm_canvas_default());
		if (zllm_appfs_run(k_demos[i], 1, 0, NULL, &r) != 0 ||
		    r.fault != TINYC_FAULT_NONE) {
			os_log(sh, "[os-test] FAIL demo %s (%s)", k_demos[i], r.fault_msg);
			failures++;
			continue;
		}
		uint32_t nonbg = zllm_canvas_count_nonbg(zllm_canvas_default(), k_demo_bgs[i]);
		uint32_t csum0 = zllm_canvas_checksum(zllm_canvas_default());

		(void)zllm_appfs_run(k_demos[i], 3, 0, NULL, &r);
		uint32_t csum1 = zllm_canvas_checksum(zllm_canvas_default());

		if (nonbg < 100U || csum0 == csum1) {
			os_log(sh, "[os-test] FAIL demo_render %s nonbg=%u c0=%u c1=%u",
			       k_demos[i], (unsigned)nonbg, (unsigned)csum0, (unsigned)csum1);
			failures++;
		} else {
			os_log(sh, "[os-test] PASS demo %s (nonbg=%u, animated)",
			       k_demos[i], (unsigned)nonbg);
		}
	}

	/* Verify ANSI half-block TrueColor & ASCII canvas rendering. */
	static char ansi_buf[4096];
	size_t alen = zllm_canvas_render_ansi(zllm_canvas_default(), ansi_buf,
					      sizeof(ansi_buf), 4U, 4U);
	size_t clen = zllm_canvas_render_ascii(zllm_canvas_default(), resp,
					       sizeof(resp), 32U, 8U);

	if (alen == 0U || !strstr(ansi_buf, "\x1b[38;2;") ||
	    !strstr(ansi_buf, "\xE2\x96\x80") || clen == 0U) {
		os_log(sh, "[os-test] FAIL canvas_render alen=%zu clen=%zu", alen, clen);
		failures++;
	} else {
		os_log(sh, "[os-test] PASS canvas_render (ansi=%zu B, ascii=%zu B)", alen, clen);
	}

	/* 4. All 6 live themes + custom RGB update. */
	for (uint32_t i = 0U; i < ZLLM_THEME_PRESET_COUNT; ++i) {
		const char *pn = zllm_theme_preset_name(i);

		if (!pn || zllm_theme_set_preset(pn) != 0 ||
		    strcmp(zllm_theme_current()->name, pn) != 0) {
			os_log(sh, "[os-test] FAIL theme_preset %u", (unsigned)i);
			failures++;
		}
	}
	if (zllm_theme_set_preset("nonexistent") != -ENOENT ||
	    zllm_theme_set_custom("accent", "#ff00aa") != 0 ||
	    zllm_theme_current()->accent != 0xff00aaU) {
		os_log(sh, "[os-test] FAIL theme_custom");
		failures++;
	} else {
		os_log(sh, "[os-test] PASS themes (6 presets + custom RGB)");
	}

	/* 5. Agent dual-format (JSON + Qwen-XML) tool dispatch & slash commands. */
	if (zllm_agent_dispatch_tool("{\"tool\":\"inspect_os\",\"args\":{}}",
				     resp, sizeof(resp)) != 0 ||
	    !strstr(resp, "\"ok\":true")) {
		os_log(sh, "[os-test] FAIL tool_inspect_os");
		failures++;
	}

	if (zllm_agent_dispatch_tool(
		"<tool_call><function=set_theme><parameter=preset>cyberpunk</parameter></function></tool_call>",
		resp, sizeof(resp)) != 0 ||
	    strcmp(zllm_theme_current()->name, "cyberpunk") != 0) {
		os_log(sh, "[os-test] FAIL tool_xml_set_theme");
		failures++;
	}

	if (zllm_agent_dispatch_tool(
		"<tool_call>{\"name\":\"app_write\",\"arguments\":{\"name\":\"ai_box\","
		"\"code\":\"#include <os.h>\\nvoid on_draw(){cls(0x000000);rect(10,10,40,20,0x00ff88);}\","
		"\"lang\":\"c\",\"open\":true}}</tool_call>",
		resp, sizeof(resp)) != 0 ||
	    !strstr(resp, "\"ok\":true")) {
		os_log(sh, "[os-test] FAIL tool_app_write resp=%s", resp);
		failures++;
	}

	if (zllm_agent_dispatch_tool(
		"{\"tool\":\"app_run\",\"args\":{\"name\":\"ai_box\",\"frames\":1}}",
		resp, sizeof(resp)) != 0 ||
	    !strstr(resp, "\"pixels\":800")) {
		os_log(sh, "[os-test] FAIL tool_app_run resp=%s", resp);
		failures++;
	} else {
		os_log(sh, "[os-test] PASS agent_tools (JSON + Qwen-XML + app_write/app_run)");
	}

	static const char *const k_slashes[] = {
		"/effort high", "/think", "/tools", "/apps", "/hud", "/stats", "/help", "/clear", "/reset"
	};
	for (size_t i = 0U; i < sizeof(k_slashes) / sizeof(k_slashes[0]); ++i) {
		if (zllm_agent_handle_slash(k_slashes[i], resp, sizeof(resp)) != 0) {
			os_log(sh, "[os-test] FAIL slash %s", k_slashes[i]);
			failures++;
		}
	}

	if (failures == 0) {
		os_log(sh, "[os-test] PASS all Self-Evolving OS checks");
		return 0;
	}
	os_log(sh, "[os-test] FAIL total=%d", failures);
	return -EIO;
}
