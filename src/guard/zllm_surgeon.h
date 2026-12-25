/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_SURGEON_H
#define ZLLM_SURGEON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

enum zllm_fault_kind {
	ZLLM_FAULT_UNKNOWN = 0,
	ZLLM_FAULT_DATA_ABORT,
	ZLLM_FAULT_INSN_ABORT,
	ZLLM_FAULT_UNDEF_INSN,
	ZLLM_FAULT_PC_ALIGN,
	ZLLM_FAULT_SP_ALIGN,
	ZLLM_FAULT_BRK_TRAP,
	ZLLM_FAULT_LINUX_OOPS,
	ZLLM_FAULT_LINUX_BUG,
	ZLLM_FAULT_LINUX_KASAN,
	ZLLM_FAULT_LINUX_OOM,
	ZLLM_FAULT_LINUX_SOFTLOCKUP,
};

enum zllm_surgeon_action {
	SURGEON_ACTION_PATCH_INSN = 0,
	SURGEON_ACTION_PASS_TO_OS = 1,
	SURGEON_ACTION_HALT_FOR_DUMP = 2,
};

struct zllm_esr_info {
	uint8_t              ec;
	uint8_t              il;
	uint32_t             iss;
	uint8_t              fsc;
	bool                 wnr;
	uint16_t             brk_imm16;
	enum zllm_fault_kind kind;
	char                 summary[96];
};

struct zllm_fault_report {
	uint64_t             esr_el1;
	uint64_t             elr_el1;
	uint64_t             far_el1;
	uint64_t             sp_el1;
	uint64_t             gprs[31]; /* X0..X30 */
	uint32_t             orig_insn;
	uint8_t              el;       /* 0 = EL0, 1 = EL1 */
	enum zllm_fault_kind kind;
	struct zllm_esr_info esr_info;
	char                 symbol[64];
	char                 log_excerpt[256];

	/* Safety policy context flags */
	bool                 lock_held;
	bool                 irq_ctx;
	bool                 irrecoverable_side_effect;
	bool                 in_extable;
	bool                 is_warn_only;
	bool                 stack_ok;
	bool                 obs_complete;
};

struct zllm_surgeon_plan {
	enum zllm_surgeon_action action;
	uint32_t                 patch_insn;
	bool                     has_patch_insn;
	char                     diagnosis[160];
};

struct zllm_surgeon_sim_result {
	bool     executed;
	bool     fault_cleared;
	bool     sp_preserved;
	bool     lr_preserved;
	bool     fp_preserved;
	uint64_t pc_before;
	uint64_t pc_after;
	uint64_t x0_before;
	uint64_t x0_after;
	char     note[128];
};

struct zllm_surgeon_verdict {
	enum zllm_surgeon_action       proposed_action;
	enum zllm_surgeon_action       final_action;
	bool                           tier1_policy_overridden;
	bool                           tier2_insn_allowed;
	bool                           tier3_dryrun_passed;
	uint32_t                       patch_insn;
	struct zllm_surgeon_sim_result sim;
	char                           reason[160];
};

#define ZLLM_A64_INSN_NOP      0xD503201FU
#define ZLLM_A64_INSN_RET      0xD65F03C0U
#define ZLLM_A64_INSN_MOVZ_W0  0x52800000U
#define ZLLM_A64_INSN_MOVZ_X0  0xD2800000U

/* Decode ARM64 ESR_EL1 into exception class, ISS fields, and fault kind. */
void zllm_surgeon_decode_esr(uint64_t esr_el1, struct zllm_esr_info *out);

/* Parse ARM64 fault register dump or Linux dmesg oops/BUG/KASAN/OOM/soft-lockup log. */
int zllm_surgeon_parse_dmesg(const char *log_text, struct zllm_fault_report *out);

/* Tier 1: Mandatory safety policy gate (guarantees 0% dangerous continues). */
enum zllm_surgeon_action zllm_surgeon_policy_gate(const struct zllm_fault_report *rep,
						  enum zllm_surgeon_action proposed,
						  bool *overridden_out,
						  char *reason_out, size_t reason_cap);

/* Tier 2: Deterministic A64 32-bit machine-code allowlist verifier. */
bool zllm_surgeon_verify_a64_insn(uint32_t insn, int32_t max_branch_words);

/* Tier 3: Sandboxed register/instruction dry-run recovery verifier (no RWX pages). */
bool zllm_surgeon_dryrun_verify(const struct zllm_fault_report *rep,
				uint32_t patch_insn,
				struct zllm_surgeon_sim_result *sim_out);

/* Build structured prompt for local zLLM diagnosis. */
size_t zllm_surgeon_build_prompt(const struct zllm_fault_report *rep,
				 char *buf, size_t cap);

/* Parse 3-line DIAGNOSIS / ACTION / PATCH response from LLM output. */
int zllm_surgeon_parse_plan(const char *response, struct zllm_surgeon_plan *out);

/* Execute full 3-tier verification pipeline on a fault report and candidate plan. */
int zllm_surgeon_evaluate(const struct zllm_fault_report *rep,
			  const struct zllm_surgeon_plan *plan,
			  struct zllm_surgeon_verdict *out);

/* Interactive demo & comprehensive self-test covering all 3 tiers and policy overrides. */
int zllm_surgeon_demo(const struct shell *sh, const char *scenario);
int zllm_surgeon_selftest(const struct shell *sh);

#endif /* ZLLM_SURGEON_H */
