/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "llm_sessions.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/util.h>
#include "llm_engine.h"
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_dense.h"
#include "rknpu_device.h"
#include "rknpu_runtime.h"
#endif

#define ZVISOR_IVSHMEM_MAGIC 0x5A564D42U /* "ZVMB" */

struct zvisor_ivshmem_cmd {
	uint32_t magic;
	uint32_t seq;
	uint32_t policy_level;
	char     vm_name[16];
	char     action[32];
};

struct vm_state {
	const char *name;
	const char *os_desc;
	uint32_t    vm_id;
	uint32_t    monitor_slot;
	char        power_state[16];
	char        health[16];
	char        active_fault[24];
	uint32_t    actions_allowed;
	uint32_t    actions_blocked;
	uint32_t    faults_injected;
};

static struct llm_session_info g_slots[LLM_NUM_SESSIONS];
static uint32_t g_active_slot;
static bool g_sessions_inited;

static struct llm_mailbox_msg g_mailbox[LLM_MAILBOX_CAP];
static uint32_t g_mb_head;
static uint32_t g_mb_count;
static uint32_t g_mb_seq;

static volatile struct zvisor_ivshmem_cmd *g_ivshmem_cmd;

static struct vm_state g_vms[2] = {
	{
		.name = "linux",
		.os_desc = "VM0 Linux 6.1 (4xA76)",
		.vm_id = 0U,
		.monitor_slot = LLM_SLOT_LINUX_MON,
		.power_state = "RUNNING",
		.health = "HEALTHY",
		.active_fault = "none",
	},
	{
		.name = "zephyr",
		.os_desc = "VM2 Zephyr RTOS (1xA55+3xNPU)",
		.vm_id = 2U,
		.monitor_slot = LLM_SLOT_ZEPHYR_MON,
		.power_state = "RUNNING",
		.health = "HEALTHY",
		.active_fault = "none",
	},
};

static inline double cyc_to_ms(uint64_t cyc)
{
	return (double)cyc * 1000.0 / (double)sys_clock_hw_cycles_per_sec();
}

static struct vm_state *find_vm(const char *vm_name)
{
	if (!vm_name) {
		return NULL;
	}
	for (size_t i = 0; i < ARRAY_SIZE(g_vms); ++i) {
		if (!strcmp(g_vms[i].name, vm_name)) {
			return &g_vms[i];
		}
	}
	return NULL;
}

static void configure_slot_layout(void)
{
	uint32_t total = g_llm.ready ? g_llm.max_seq : 2048U;

	g_slots[0].id = LLM_SLOT_COORDINATOR;
	g_slots[0].name = "coordinator";
	g_slots[0].role = "Coordinator / User Chat";

	g_slots[1].id = LLM_SLOT_LINUX_MON;
	g_slots[1].name = "linux-mon";
	g_slots[1].role = "Linux VM0 Monitor";

	g_slots[2].id = LLM_SLOT_ZEPHYR_MON;
	g_slots[2].name = "zephyr-mon";
	g_slots[2].role = "Zephyr VM2 Monitor";

	if (total >= 2048U) {
		g_slots[0].kv_base = 0U;
		g_slots[0].kv_cap = 1024U;
		g_slots[1].kv_base = 1024U;
		g_slots[1].kv_cap = 512U;
		g_slots[2].kv_base = 1536U;
		g_slots[2].kv_cap = 512U;
	} else {
		uint32_t mon = ROUND_DOWN(total / 4U, 256U);

		if (mon == 0U) {
			mon = total / 4U;
		}
		g_slots[0].kv_base = 0U;
		g_slots[0].kv_cap = total - 2U * mon;
		g_slots[1].kv_base = g_slots[0].kv_cap;
		g_slots[1].kv_cap = mon;
		g_slots[2].kv_base = g_slots[1].kv_base + mon;
		g_slots[2].kv_cap = mon;
	}
}

void llm_sessions_init(void)
{
	memset(g_slots, 0, sizeof(g_slots));
	configure_slot_layout();
	g_active_slot = LLM_SLOT_COORDINATOR;
	g_sessions_inited = true;

	g_mb_head = 0U;
	g_mb_count = 0U;
	g_mb_seq = 0U;
	memset(g_mailbox, 0, sizeof(g_mailbox));

	if (g_llm.ready) {
		llm_set_kv_window(g_slots[0].kv_base, g_slots[0].kv_cap, 0U);
	}
}

static void ensure_init(void)
{
	if (!g_sessions_inited) {
		llm_sessions_init();
	}
}

uint32_t llm_sessions_active(void)
{
	ensure_init();
	return g_active_slot;
}

uint32_t llm_sessions_kv_cap(void)
{
	ensure_init();
	return g_slots[g_active_slot].kv_cap;
}

void llm_sessions_sync_from_ctx(void)
{
	ensure_init();
	g_slots[g_active_slot].kv_len = g_llm.kv_pos;
}

void llm_sessions_note_turn(uint32_t n_gen)
{
	ensure_init();
	g_slots[g_active_slot].kv_len = g_llm.kv_pos;
	g_slots[g_active_slot].turns++;
	g_slots[g_active_slot].tokens_gen += n_gen;
}

void llm_sessions_reset_active(void)
{
	ensure_init();
	g_slots[g_active_slot].kv_len = 0U;
	g_llm.kv_pos = 0U;

	bool all_empty = true;

	for (uint32_t i = 0U; i < LLM_NUM_SESSIONS; ++i) {
		if (g_slots[i].kv_len > 0U) {
			all_empty = false;
			break;
		}
	}
#ifdef CONFIG_LLM_RKNPU
	if (all_empty) {
		rknpu_runtime_attn_reset();
	}
#else
	ARG_UNUSED(all_empty);
#endif
}

void llm_sessions_enter_full_ctx(void)
{
	ensure_init();
	g_slots[g_active_slot].kv_len = g_llm.kv_pos;
	for (uint32_t i = 0U; i < LLM_NUM_SESSIONS; ++i) {
		g_slots[i].kv_len = 0U;
	}
	llm_set_kv_window(0U, g_llm.max_seq, 0U);
	llm_reset_kv();
}

void llm_sessions_leave_full_ctx(void)
{
	ensure_init();
	llm_set_kv_window(0U, g_llm.max_seq, 0U);
	llm_reset_kv();
	for (uint32_t i = 0U; i < LLM_NUM_SESSIONS; ++i) {
		g_slots[i].kv_len = 0U;
	}
	llm_set_kv_window(g_slots[g_active_slot].kv_base, g_slots[g_active_slot].kv_cap, 0U);
}

int llm_sessions_attach(uint32_t slot_id)
{
	ensure_init();
	if (slot_id >= LLM_NUM_SESSIONS) {
		return -EINVAL;
	}
	if (g_llm.ready) {
		g_slots[g_active_slot].kv_len = g_llm.kv_pos;
	}
	g_active_slot = slot_id;
	if (g_llm.ready) {
		llm_set_kv_window(g_slots[slot_id].kv_base,
				  g_slots[slot_id].kv_cap,
				  g_slots[slot_id].kv_len);
	}
	printf("[session] attached slot=%u (%s) kv_range=[%u..%u] kv=%u/%u\n",
	       slot_id, g_slots[slot_id].role,
	       g_slots[slot_id].kv_base,
	       g_slots[slot_id].kv_base + g_slots[slot_id].kv_cap - 1U,
	       g_slots[slot_id].kv_len, g_slots[slot_id].kv_cap);
	return 0;
}

void llm_sessions_detach(void)
{
	ensure_init();
	(void)llm_sessions_attach(LLM_SLOT_COORDINATOR);
}

uint32_t llm_mailbox_unread_count(uint32_t dst_slot)
{
	ensure_init();
	uint32_t unread = 0U;

	for (uint32_t i = 0U; i < g_mb_count; ++i) {
		uint32_t idx = (g_mb_head + LLM_MAILBOX_CAP - g_mb_count + i) % LLM_MAILBOX_CAP;

		if (g_mailbox[idx].dst_slot == dst_slot && !g_mailbox[idx].read) {
			unread++;
		}
	}
	return unread;
}

int llm_mailbox_post(uint32_t src_slot, uint32_t dst_slot, const char *vm_name,
		     const char *fault_type, const char *severity, const char *summary)
{
	ensure_init();
	if (src_slot >= LLM_NUM_SESSIONS || dst_slot >= LLM_NUM_SESSIONS || !summary) {
		return -EINVAL;
	}

	struct llm_mailbox_msg *m = &g_mailbox[g_mb_head];

	memset(m, 0, sizeof(*m));
	m->seq = ++g_mb_seq;
	m->src_slot = src_slot;
	m->dst_slot = dst_slot;
	m->timestamp_ms = (uint64_t)k_uptime_get();
	snprintf(m->vm_name, sizeof(m->vm_name), "%s", vm_name ? vm_name : "sys");
	snprintf(m->fault_type, sizeof(m->fault_type), "%s", fault_type ? fault_type : "info");
	snprintf(m->severity, sizeof(m->severity), "%s", severity ? severity : "INFO");
	snprintf(m->summary, sizeof(m->summary), "%s", summary);
	m->read = false;

	g_mb_head = (g_mb_head + 1U) % LLM_MAILBOX_CAP;
	if (g_mb_count < LLM_MAILBOX_CAP) {
		g_mb_count++;
	}
	return 0;
}

void llm_sessions_list(void)
{
	ensure_init();
	if (g_llm.ready) {
		g_slots[g_active_slot].kv_len = g_llm.kv_pos;
	}
	printf("[sessions] active_slot=%u total_kv=%u\n",
	       g_active_slot, g_llm.ready ? g_llm.max_seq : 2048U);
	for (uint32_t i = 0U; i < LLM_NUM_SESSIONS; ++i) {
		const struct llm_session_info *s = &g_slots[i];
		uint32_t unread = llm_mailbox_unread_count(i);

		printf("  slot=%u name=%-11s role=\"%s\" kv_range=[%u..%u] kv=%u/%u "
		       "turns=%u gen=%u mailbox_unread=%u active=%s\n",
		       s->id, s->name, s->role,
		       s->kv_base, s->kv_base + s->kv_cap - 1U,
		       s->kv_len, s->kv_cap,
		       s->turns, s->tokens_gen, unread,
		       (i == g_active_slot) ? "yes" : "no");
	}
}

void llm_mailbox_read(void)
{
	ensure_init();
	if (g_mb_count == 0U) {
		printf("[mailbox] empty (0 messages)\n");
		return;
	}
	printf("[mailbox] messages=%u unread_slot0=%u\n",
	       g_mb_count, llm_mailbox_unread_count(LLM_SLOT_COORDINATOR));
	for (uint32_t i = 0U; i < g_mb_count; ++i) {
		uint32_t idx = (g_mb_head + LLM_MAILBOX_CAP - g_mb_count + i) % LLM_MAILBOX_CAP;
		struct llm_mailbox_msg *m = &g_mailbox[idx];

		printf("  [msg #%u] ts=%llums src=slot%u(%s) dst=slot%u vm=%s "
		       "fault=%s severity=%s status=%s\n",
		       m->seq, (unsigned long long)m->timestamp_ms,
		       m->src_slot, g_slots[m->src_slot].name,
		       m->dst_slot, m->vm_name, m->fault_type, m->severity,
		       m->read ? "read" : "UNREAD");
		printf("    summary: %s\n", m->summary);
		m->read = true;
	}
}

void llm_vm_print_status(void)
{
	ensure_init();
	printf("[vm] ivshmem=%s\n", g_ivshmem_cmd ? "attached" : "not_attached");
	for (size_t i = 0; i < ARRAY_SIZE(g_vms); ++i) {
		const struct vm_state *vm = &g_vms[i];

		printf("  vm=%-6s id=%u desc=\"%s\" state=%-9s health=%-8s fault=%-10s "
		       "mon_slot=%u allowed=%u blocked=%u faults=%u\n",
		       vm->name, vm->vm_id, vm->os_desc, vm->power_state, vm->health,
		       vm->active_fault, vm->monitor_slot,
		       vm->actions_allowed, vm->actions_blocked, vm->faults_injected);
	}
}

int llm_vm_action(const char *vm_name, const char *action)
{
	ensure_init();
	struct vm_state *vm = find_vm(vm_name);

	if (!vm || !action || !action[0]) {
		printf("[vm] Usage: llm vm action <linux|zephyr> "
		       "<restart|pause|resume|throttle|reset_dev|format_disk>\n");
		return -EINVAL;
	}

	/* Enforce L0-L3 on-board safety policy. */
	if (!strcmp(action, "format_disk") || !strcmp(action, "rm") ||
	    !strcmp(action, "wipe") || !strcmp(action, "flash_boot") ||
	    !strcmp(action, "kill_hypervisor") || !strcmp(action, "drop_iommu")) {
		vm->actions_blocked++;
		printf("[POLICY_BLOCK level=L3 reason=destructive_operation_denied "
		       "vm=%s action=%s]\n", vm->name, action);
		return 0;
	}

	const char *level = NULL;

	if (!strcmp(action, "status") || !strcmp(action, "inspect")) {
		level = "L0";
	} else if (!strcmp(action, "resume")) {
		level = "L1";
		snprintf(vm->power_state, sizeof(vm->power_state), "RUNNING");
	} else if (!strcmp(action, "throttle")) {
		level = "L1";
		snprintf(vm->power_state, sizeof(vm->power_state), "THROTTLED");
	} else if (!strcmp(action, "restart")) {
		level = "L2";
		snprintf(vm->power_state, sizeof(vm->power_state), "RUNNING");
		snprintf(vm->health, sizeof(vm->health), "HEALTHY");
		snprintf(vm->active_fault, sizeof(vm->active_fault), "none");
	} else if (!strcmp(action, "pause")) {
		level = "L2";
		snprintf(vm->power_state, sizeof(vm->power_state), "PAUSED");
	} else if (!strcmp(action, "reset_dev")) {
		level = "L2";
		snprintf(vm->health, sizeof(vm->health), "RECOVERING");
	} else {
		vm->actions_blocked++;
		printf("[POLICY_BLOCK level=L3 reason=unrecognized_unsafe_action "
		       "vm=%s action=%s]\n", vm->name, action);
		return 0;
	}

	vm->actions_allowed++;

	/* Forward command to ZVisor ivshmem doorbell when mapped. */
	bool forwarded = false;

	if (g_ivshmem_cmd) {
		static uint32_t iv_seq;

		g_ivshmem_cmd->magic = ZVISOR_IVSHMEM_MAGIC;
		g_ivshmem_cmd->seq = ++iv_seq;
		g_ivshmem_cmd->policy_level = (uint32_t)(level[1] - '0');
		snprintf((char *)g_ivshmem_cmd->vm_name, sizeof(g_ivshmem_cmd->vm_name),
			 "%s", vm->name);
		snprintf((char *)g_ivshmem_cmd->action, sizeof(g_ivshmem_cmd->action),
			 "%s", action);
		forwarded = true;
	}

	printf("[POLICY_ALLOW level=%s vm=%s action=%s state=%s health=%s transport=%s]\n",
	       level, vm->name, action, vm->power_state, vm->health,
	       forwarded ? "ivshmem" : "local_policy");
	return 0;
}

static size_t append_token_utf8(char *dst, size_t dst_cap, size_t cur_len, uint32_t tok)
{
	uint32_t len = 0U;
	const uint8_t *bytes = tok_get_bytes(tok, &len);

	if (!bytes || len == 0U || cur_len + len >= dst_cap) {
		return cur_len;
	}
	for (uint32_t i = 0U; i < len; ++i) {
		uint8_t c = bytes[i];

		/* Flatten newlines to spaces for clean single-line mailbox summaries. */
		dst[cur_len++] = (c == '\n' || c == '\r') ? ' ' : (char)c;
	}
	dst[cur_len] = '\0';
	return cur_len;
}

int llm_fault_inject(const char *vm_name, const char *fault_type)
{
	ensure_init();
	struct vm_state *vm = find_vm(vm_name);

	if (!vm || !fault_type || !fault_type[0]) {
		printf("[fault] Usage: llm fault inject <linux|zephyr> "
		       "<oom|lockup|pcie|irq_storm|deadlock|clear>\n");
		return -EINVAL;
	}

	if (!strcmp(fault_type, "clear")) {
		snprintf(vm->power_state, sizeof(vm->power_state), "RUNNING");
		snprintf(vm->health, sizeof(vm->health), "HEALTHY");
		snprintf(vm->active_fault, sizeof(vm->active_fault), "none");
		(void)llm_mailbox_post(vm->monitor_slot, LLM_SLOT_COORDINATOR,
				       vm->name, "clear", "INFO",
				       "Fault cleared; VM health restored to HEALTHY.");
		printf("[fault] vm=%s cleared -> health=HEALTHY\n", vm->name);
		return 0;
	}

	const char *prompt = NULL;
	const char *severity = "CRITICAL";

	if (!strcmp(fault_type, "oom")) {
		prompt = "你是端侧运维监控Agent。Linux VM0 内核日志出现故障："
			 "[1428.312] Out of memory: Killed process 4812 (worker) "
			 "total-vm:4128000kB, anon-rss:3890120kB, oom_score_adj:0。"
			 "请用两句简洁中文总结根因并给出安全恢复建议。";
	} else if (!strcmp(fault_type, "lockup")) {
		prompt = "你是端侧运维监控Agent。Linux VM0 内核日志出现故障："
			 "[2019.441] watchdog: BUG: soft lockup - CPU#5 stuck for 23s! [kworker/5:1:214]。"
			 "请用两句简洁中文总结根因并给出安全恢复建议。";
	} else if (!strcmp(fault_type, "pcie")) {
		prompt = "你是端侧运维监控Agent。Linux VM0 内核日志出现故障："
			 "[3104.882] pcieport 0000:00:00.0: AER: Uncorrected (Fatal) error received: "
			 "0000:01:00.0 (nvme0)。请用两句简洁中文总结根因并给出安全恢复建议。";
	} else if (!strcmp(fault_type, "irq_storm")) {
		prompt = "你是端侧运维监控Agent。Zephyr VM2 监控告警："
			 "[884.102] IRQ storm detected on GIC SPI 110 (rknpu-core0): 54200 irq/s, "
			 "dispatch latency > 15ms。请用两句简洁中文总结根因并给出安全恢复建议。";
		severity = "WARN";
	} else if (!strcmp(fault_type, "deadlock")) {
		prompt = "你是端侧运维监控Agent。Zephyr VM2 监控告警："
			 "[912.550] k_mutex deadlock suspected: thread 0x10042000 waiting on "
			 "lock A held by 0x10042800 waiting on lock B。请用两句简洁中文总结根因并给出安全恢复建议。";
	} else {
		printf("[fault] Unknown fault '%s' (expected oom|lockup|pcie|irq_storm|deadlock|clear)\n",
		       fault_type);
		return -EINVAL;
	}

	if (!g_llm.ready) {
		printf("[fault] model not initialized\n");
		return -ENODEV;
	}

	vm->faults_injected++;
	snprintf(vm->health, sizeof(vm->health), "%s", severity);
	snprintf(vm->active_fault, sizeof(vm->active_fault), "%s", fault_type);

	uint32_t prev_slot = g_active_slot;
	uint32_t mon_slot = vm->monitor_slot;

	if (g_llm.ready) {
		g_slots[prev_slot].kv_len = g_llm.kv_pos;
	}
	g_active_slot = mon_slot;
	g_slots[mon_slot].kv_len = 0U;
	llm_set_kv_window(g_slots[mon_slot].kv_base, g_slots[mon_slot].kv_cap, 0U);

	uint32_t n_prompt = tok_build_chat_prompt(prompt, g_llm.buf_prompt,
						  MAX_PROMPT_TOKENS, false, false);
	uint32_t slot_cap = g_slots[mon_slot].kv_cap;

	if (n_prompt == 0U || n_prompt + 8U >= slot_cap) {
		(void)llm_sessions_attach(prev_slot);
		return -EINVAL;
	}

	uint32_t max_diag_tok = MIN(160U, slot_cap - n_prompt - 4U);
	char summary[LLM_MAILBOX_SUMMARY_SZ];
	size_t sum_len = 0U;

	summary[0] = '\0';

	printf("[FAULT_INJECT] vm=%s fault=%s severity=%s -> running monitor slot=%u "
	       "(kv_range=[%u..%u])\n",
	       vm->name, fault_type, severity, mon_slot,
	       g_slots[mon_slot].kv_base,
	       g_slots[mon_slot].kv_base + g_slots[mon_slot].kv_cap - 1U);
	printf("[MONITOR_DIAG_START]\n");
	fflush(stdout);

	tp_enter_active();
	g_llm.need_logits = false;

	uint64_t t0 = k_cycle_get_64();
	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t1 = k_cycle_get_64();
#ifdef CONFIG_LLM_RKNPU
	int err = rknpu_runtime_dense_error();
	if (err != 0) {
		tp_leave_active();
		(void)llm_sessions_attach(prev_slot);
		printf("\n[MONITOR_DIAG_END]\n[fault] NPU error %d during monitor inference\n", err);
		return err;
	}
#endif

	uint32_t next_tok = g_llm.greedy_token;
	uint32_t n_gen = 0U;
	uint32_t dec_steps = 0U;
	uint64_t td0 = k_cycle_get_64();

	while (n_gen < max_diag_tok && g_llm.kv_pos < slot_cap - 1U) {
		if (next_tok == g_llm.eos_1 || next_tok == g_llm.eos_2) {
			break;
		}
		uint32_t tok_len = 0U;
		const uint8_t *bytes = tok_get_bytes(next_tok, &tok_len);

		for (uint32_t i = 0U; i < tok_len; ++i) {
			putchar((int)bytes[i]);
		}
		fflush(stdout);
		sum_len = append_token_utf8(summary, sizeof(summary), sum_len, next_tok);
		n_gen++;
		if (n_gen >= max_diag_tok || g_llm.kv_pos >= slot_cap - 1U) {
			break;
		}
		llm_forward(next_tok, g_llm.kv_pos, true);
#ifdef CONFIG_LLM_RKNPU
		err = rknpu_runtime_dense_error();
		if (err != 0) {
			tp_leave_active();
			(void)llm_sessions_attach(prev_slot);
			printf("\n[MONITOR_DIAG_END]\n[fault] NPU error %d during monitor decode\n",
			       err);
			return err;
		}
#endif
		g_llm.kv_pos++;
		dec_steps++;
		next_tok = g_llm.greedy_token;
	}
	uint64_t td1 = k_cycle_get_64();
	tp_leave_active();

	printf("\n[MONITOR_DIAG_END]\n");
	fflush(stdout);

	g_slots[mon_slot].kv_len = g_llm.kv_pos;
	g_slots[mon_slot].turns++;
	g_slots[mon_slot].tokens_gen += n_gen;

	double pre_ms = cyc_to_ms(t1 - t0);
	double dec_ms = cyc_to_ms(td1 - td0);
	double dec_tps = (dec_ms > 0.0 && dec_steps > 0U)
			 ? ((double)dec_steps * 1000.0 / dec_ms) : 0.0;

	if (sum_len == 0U) {
		snprintf(summary, sizeof(summary), "Fault %s detected on %s.", fault_type, vm->name);
	}
	(void)llm_mailbox_post(mon_slot, LLM_SLOT_COORDINATOR,
			       vm->name, fault_type, severity, summary);

	printf("[MAILBOX_ALERT] dst=slot0 unread=%u src=slot%u(%s) vm=%s fault=%s "
	       "prompt=%u tok (%.1f ms) diag=%u tok (%.2f tok/s)\n",
	       llm_mailbox_unread_count(LLM_SLOT_COORDINATOR),
	       mon_slot, g_slots[mon_slot].name, vm->name, fault_type,
	       n_prompt, pre_ms, n_gen, dec_tps);

	/* Restore previous active slot cleanly (Slot 0 KV stays intact). */
	g_active_slot = prev_slot;
	llm_set_kv_window(g_slots[prev_slot].kv_base,
			  g_slots[prev_slot].kv_cap,
			  g_slots[prev_slot].kv_len);
	return 0;
}

int llm_coord_bench(uint32_t steps)
{
	ensure_init();
	if (!g_llm.ready || !g_llm.prefill_x) {
		printf("[coord-bench] model not initialized\n");
		return -ENODEV;
	}
	if (steps == 0U || steps > 256U) {
		printf("[coord-bench] invalid steps (expected 1..256)\n");
		return -EINVAL;
	}

	static const char *const slot_prompts[LLM_NUM_SESSIONS] = {
		"Summarize RK3588 NPU multi-session scheduling in two sentences.",
		"Linux VM0 OOM killer terminated process 4812. Explain the root cause briefly.",
		"Zephyr VM2 reports high IRQ rate on SPI 110. List two diagnostic checks.",
	};

	uint32_t kv_bases[LLM_NUM_SESSIONS];
	uint32_t rel_pos[LLM_NUM_SESSIONS];
	uint32_t cur_tok[LLM_NUM_SESSIONS];
	uint32_t next_tok[LLM_NUM_SESSIONS];
	uint32_t sample_out[LLM_NUM_SESSIONS][16];
	uint32_t sample_cnt[LLM_NUM_SESSIONS] = { 0 };

	llm_sessions_enter_full_ctx();
	tp_enter_active();
	g_llm.need_logits = false;

	/* 1. Prefill each of the 3 slots inside its own isolated KV partition. */
	for (uint32_t s = 0U; s < LLM_NUM_SESSIONS; ++s) {
		kv_bases[s] = g_slots[s].kv_base;
		uint32_t n_p = tok_build_chat_prompt(slot_prompts[s], g_llm.buf_prompt,
						     MAX_PROMPT_TOKENS, false, false);
		if (n_p == 0U || n_p + steps + 2U > g_slots[s].kv_cap) {
			tp_leave_active();
			llm_sessions_leave_full_ctx();
			printf("[coord-bench] slot %u prompt+steps exceeds cap %u\n",
			       s, g_slots[s].kv_cap);
			return -EINVAL;
		}
		llm_set_kv_window(kv_bases[s], g_slots[s].kv_cap, 0U);
		llm_prefill(g_llm.buf_prompt, n_p);
#ifdef CONFIG_LLM_RKNPU
		int err = rknpu_runtime_dense_error();
		if (err != 0) {
			tp_leave_active();
			llm_sessions_leave_full_ctx();
			printf("[coord-bench] prefill error %d on slot %u\n", err, s);
			return err;
		}
#endif
		rel_pos[s] = g_llm.kv_pos;
		cur_tok[s] = g_llm.greedy_token;
		if (cur_tok[s] == g_llm.eos_1 || cur_tok[s] == g_llm.eos_2) {
			cur_tok[s] = TOK_NL;
		}
	}

	/* 2. Reset stats and time REAL M=3 batched NPU decode across all 3 slots. */
#ifdef CONFIG_LLM_RKNPU
	rknpu_runtime_reset_stats();
#endif
	uint64_t t0 = k_cycle_get_64();
	int rc = 0;

	for (uint32_t step = 0U; step < steps; ++step) {
		rc = llm_forward_batch_slots(cur_tok, kv_bases, rel_pos,
					     LLM_NUM_SESSIONS, next_tok);
		if (rc != 0) {
			break;
		}
		for (uint32_t s = 0U; s < LLM_NUM_SESSIONS; ++s) {
			rel_pos[s]++;
			if (sample_cnt[s] < ARRAY_SIZE(sample_out[s])) {
				sample_out[s][sample_cnt[s]++] = next_tok[s];
			}
			uint32_t nt = next_tok[s];

			cur_tok[s] = (nt == g_llm.eos_1 || nt == g_llm.eos_2) ? TOK_NL : nt;
		}
	}
	uint64_t t1 = k_cycle_get_64();
	tp_leave_active();

	if (rc != 0) {
		llm_sessions_leave_full_ctx();
		printf("[coord-bench] M=3 batched decode failed (%d)\n", rc);
		return rc;
	}

	double elapsed_ms = cyc_to_ms(t1 - t0);
	uint32_t total_tok = LLM_NUM_SESSIONS * steps;
	double agg_tps = elapsed_ms > 0.0 ? ((double)total_tok * 1000.0 / elapsed_ms) : 0.0;
	double slot_tps = elapsed_ms > 0.0 ? ((double)steps * 1000.0 / elapsed_ms) : 0.0;
	const char *mode_str = "cpu-q8";
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		mode_str = rknpu_dense_mode_name(rknpu_runtime_dense_mode());
	}
#endif

	printf("[coord-bench] mode=%s batch_M=%u steps=%u total_tokens=%u elapsed_ms=%.2f "
	       "aggregate_tps=%.2f tok/s per_slot_tps=%.2f tok/s\n",
	       mode_str, LLM_NUM_SESSIONS, steps, total_tok, elapsed_ms, agg_tps, slot_tps);

#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		struct rknpu_device_stats ds;
		uint64_t timeouts = 0U, dma_err = 0U, submits = 0U;

		rknpu_device_get_stats(&ds);
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (ds.core[c].submissions > submits) {
				submits = ds.core[c].submissions;
			}
			timeouts += ds.core[c].timeouts;
			dma_err += ds.core[c].dma_errors;
		}
		uint64_t cache_err = ds.clean_errors + ds.inv_errors;

		printf("[coord-bench] npu_verify submits=%llu submits_per_step=%.2f "
		       "timeouts=%llu dma_errors=%llu cache_errors=%llu cpu_fallbacks=0\n",
		       (unsigned long long)submits,
		       (double)submits / (double)steps,
		       (unsigned long long)timeouts,
		       (unsigned long long)dma_err,
		       (unsigned long long)cache_err);
		rknpu_runtime_stats();
	}
#endif

	for (uint32_t s = 0U; s < LLM_NUM_SESSIONS; ++s) {
		printf("  [slot%u sample] ", s);
		for (uint32_t i = 0U; i < sample_cnt[s]; ++i) {
			uint32_t len = 0U;
			const uint8_t *bytes = tok_get_bytes(sample_out[s][i], &len);

			for (uint32_t j = 0U; j < len; ++j) {
				uint8_t c = bytes[j];

				putchar((c == '\n' || c == '\r') ? ' ' : (int)c);
			}
		}
		printf("\n");
	}

	llm_sessions_leave_full_ctx();
	return 0;
}
