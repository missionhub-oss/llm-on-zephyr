/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_SESSIONS_H
#define LLM_SESSIONS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LLM_NUM_SESSIONS       3U
#define LLM_SLOT_COORDINATOR   0U
#define LLM_SLOT_LINUX_MON     1U
#define LLM_SLOT_ZEPHYR_MON    2U

#define LLM_MAILBOX_CAP        16U
#define LLM_MAILBOX_SUMMARY_SZ 512U

struct llm_mailbox_msg {
	uint32_t seq;
	uint32_t src_slot;
	uint32_t dst_slot;
	uint64_t timestamp_ms;
	char     vm_name[16];
	char     fault_type[24];
	char     severity[12];
	char     summary[LLM_MAILBOX_SUMMARY_SZ];
	bool     read;
};

struct llm_session_info {
	uint32_t    id;
	const char *name;
	const char *role;
	uint32_t    kv_base;
	uint32_t    kv_cap;
	uint32_t    kv_len;
	uint32_t    turns;
	uint32_t    tokens_gen;
};

void llm_sessions_init(void);
uint32_t llm_sessions_active(void);
uint32_t llm_sessions_kv_cap(void);
void llm_sessions_sync_from_ctx(void);
void llm_sessions_note_turn(uint32_t n_gen);
void llm_sessions_reset_active(void);
void llm_sessions_enter_full_ctx(void);
void llm_sessions_leave_full_ctx(void);

int llm_sessions_attach(uint32_t slot_id);
void llm_sessions_detach(void);
void llm_sessions_list(void);

void llm_mailbox_read(void);
uint32_t llm_mailbox_unread_count(uint32_t dst_slot);
int llm_mailbox_post(uint32_t src_slot, uint32_t dst_slot, const char *vm_name,
		     const char *fault_type, const char *severity, const char *summary);

void llm_vm_print_status(void);
int llm_vm_action(const char *vm_name, const char *action);
int llm_fault_inject(const char *vm_name, const char *fault_type);
int llm_coord_bench(uint32_t steps);

#endif /* LLM_SESSIONS_H */
