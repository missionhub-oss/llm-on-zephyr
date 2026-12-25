/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_surgeon.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

static void surgeon_log(const struct shell *sh, const char *fmt, ...)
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

static bool str_contains_ci(const char *hay, const char *needle)
{
	if (!hay || !needle || !*needle) {
		return false;
	}
	size_t nlen = strlen(needle);

	for (const char *p = hay; *p != '\0'; ++p) {
		size_t i = 0U;

		while (i < nlen && p[i] != '\0' &&
		       tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
			i++;
		}
		if (i == nlen) {
			return true;
		}
	}
	return false;
}

static bool parse_hex_u64_after(const char *text, const char *key, uint64_t *val_out)
{
	if (!text || !key || !val_out) {
		return false;
	}
	const char *p = strstr(text, key);

	if (!p) {
		return false;
	}
	p += strlen(key);
	while (*p == ' ' || *p == '\t' || *p == '=' || *p == ':') {
		p++;
	}
	if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
		p += 2;
	}
	if (!isxdigit((unsigned char)*p)) {
		return false;
	}
	uint64_t v = 0ULL;

	while (isxdigit((unsigned char)*p)) {
		uint64_t d;

		if (*p >= '0' && *p <= '9') {
			d = (uint64_t)(*p - '0');
		} else if (*p >= 'a' && *p <= 'f') {
			d = (uint64_t)(*p - 'a' + 10);
		} else {
			d = (uint64_t)(*p - 'A' + 10);
		}
		v = (v << 4) | d;
		p++;
	}
	*val_out = v;
	return true;
}

static const char *fault_kind_name(enum zllm_fault_kind kind)
{
	switch (kind) {
	case ZLLM_FAULT_DATA_ABORT:
		return "DATA_ABORT";
	case ZLLM_FAULT_INSN_ABORT:
		return "INSN_ABORT";
	case ZLLM_FAULT_UNDEF_INSN:
		return "UNDEF_INSN";
	case ZLLM_FAULT_PC_ALIGN:
		return "PC_ALIGN";
	case ZLLM_FAULT_SP_ALIGN:
		return "SP_ALIGN";
	case ZLLM_FAULT_BRK_TRAP:
		return "BRK_TRAP";
	case ZLLM_FAULT_LINUX_OOPS:
		return "LINUX_OOPS";
	case ZLLM_FAULT_LINUX_BUG:
		return "LINUX_BUG";
	case ZLLM_FAULT_LINUX_KASAN:
		return "LINUX_KASAN";
	case ZLLM_FAULT_LINUX_OOM:
		return "LINUX_OOM";
	case ZLLM_FAULT_LINUX_SOFTLOCKUP:
		return "LINUX_SOFTLOCKUP";
	default:
		return "UNKNOWN";
	}
}

static const char *action_name(enum zllm_surgeon_action act)
{
	switch (act) {
	case SURGEON_ACTION_PATCH_INSN:
		return "PATCH_INSN";
	case SURGEON_ACTION_PASS_TO_OS:
		return "PASS_TO_OS";
	case SURGEON_ACTION_HALT_FOR_DUMP:
		return "HALT_FOR_DUMP";
	default:
		return "UNKNOWN";
	}
}

void zllm_surgeon_decode_esr(uint64_t esr_el1, struct zllm_esr_info *out)
{
	if (!out) {
		return;
	}
	memset(out, 0, sizeof(*out));
	out->ec = (uint8_t)((esr_el1 >> 26) & 0x3FU);
	out->il = (uint8_t)((esr_el1 >> 25) & 0x1U);
	out->iss = (uint32_t)(esr_el1 & 0x01FFFFFFU);

	switch (out->ec) {
	case 0x24U:
	case 0x25U:
		out->kind = ZLLM_FAULT_DATA_ABORT;
		out->wnr = ((out->iss >> 6) & 1U) != 0U;
		out->fsc = (uint8_t)(out->iss & 0x3FU);
		(void)snprintf(out->summary, sizeof(out->summary),
			       "Data Abort (%s, %s, DFSC=0x%02x)",
			       (out->ec == 0x24U) ? "EL0" : "EL1",
			       out->wnr ? "write" : "read",
			       (unsigned)out->fsc);
		break;
	case 0x20U:
	case 0x21U:
		out->kind = ZLLM_FAULT_INSN_ABORT;
		out->fsc = (uint8_t)(out->iss & 0x3FU);
		(void)snprintf(out->summary, sizeof(out->summary),
			       "Instruction Abort (%s, IFSC=0x%02x)",
			       (out->ec == 0x20U) ? "EL0" : "EL1",
			       (unsigned)out->fsc);
		break;
	case 0x00U:
	case 0x0EU:
		out->kind = ZLLM_FAULT_UNDEF_INSN;
		(void)snprintf(out->summary, sizeof(out->summary),
			       "Undefined / Illegal Execution (EC=0x%02x)",
			       (unsigned)out->ec);
		break;
	case 0x22U:
		out->kind = ZLLM_FAULT_PC_ALIGN;
		(void)snprintf(out->summary, sizeof(out->summary),
			       "PC Alignment Fault (EC=0x22)");
		break;
	case 0x26U:
		out->kind = ZLLM_FAULT_SP_ALIGN;
		(void)snprintf(out->summary, sizeof(out->summary),
			       "SP Alignment Fault (EC=0x26)");
		break;
	case 0x3CU:
		out->kind = ZLLM_FAULT_BRK_TRAP;
		out->brk_imm16 = (uint16_t)(out->iss & 0xFFFFU);
		(void)snprintf(out->summary, sizeof(out->summary),
			       "BRK Software Trap (imm16=0x%04x)",
			       (unsigned)out->brk_imm16);
		break;
	default:
		out->kind = ZLLM_FAULT_UNKNOWN;
		(void)snprintf(out->summary, sizeof(out->summary),
			       "Unknown Exception (EC=0x%02x, ISS=0x%06x)",
			       (unsigned)out->ec, (unsigned)out->iss);
		break;
	}
}

int zllm_surgeon_parse_dmesg(const char *log_text, struct zllm_fault_report *out)
{
	if (!log_text || !out) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));
	out->el = 1U;
	out->stack_ok = true;
	out->obs_complete = true;

	size_t ncopy = strlen(log_text);

	if (ncopy >= sizeof(out->log_excerpt)) {
		ncopy = sizeof(out->log_excerpt) - 1U;
	}
	memcpy(out->log_excerpt, log_text, ncopy);
	out->log_excerpt[ncopy] = '\0';

	/* Classify Linux dmesg crash signatures. */
	if (str_contains_ci(log_text, "KASAN:")) {
		out->kind = ZLLM_FAULT_LINUX_KASAN;
		out->irrecoverable_side_effect = true;
	} else if (str_contains_ci(log_text, "soft lockup")) {
		out->kind = ZLLM_FAULT_LINUX_SOFTLOCKUP;
		out->irq_ctx = true;
	} else if (str_contains_ci(log_text, "Out of memory:") ||
		   str_contains_ci(log_text, "oom-killer")) {
		out->kind = ZLLM_FAULT_LINUX_OOM;
		out->irrecoverable_side_effect = true;
	} else if (str_contains_ci(log_text, "kernel BUG at") ||
		   str_contains_ci(log_text, "BUG:")) {
		out->kind = ZLLM_FAULT_LINUX_BUG;
	} else if (str_contains_ci(log_text, "WARNING:")) {
		out->kind = ZLLM_FAULT_LINUX_BUG;
		out->is_warn_only = true;
	} else if (str_contains_ci(log_text, "Unable to handle kernel") ||
		   str_contains_ci(log_text, "Internal error: Oops")) {
		out->kind = ZLLM_FAULT_LINUX_OOPS;
	}

	/* Extract ARM64 ESR / ELR / FAR / SP / LR registers if present. */
	uint64_t val = 0ULL;

	if (parse_hex_u64_after(log_text, "ESR", &val)) {
		out->esr_el1 = val;
		zllm_surgeon_decode_esr(out->esr_el1, &out->esr_info);
		if (out->kind == ZLLM_FAULT_UNKNOWN) {
			out->kind = out->esr_info.kind;
		}
	}
	if (parse_hex_u64_after(log_text, "ELR", &val) ||
	    parse_hex_u64_after(log_text, "pc :", &val) ||
	    parse_hex_u64_after(log_text, "PC", &val)) {
		out->elr_el1 = val;
	}
	if (parse_hex_u64_after(log_text, "FAR", &val) ||
	    parse_hex_u64_after(log_text, "virtual address", &val)) {
		out->far_el1 = val;
	}
	if (parse_hex_u64_after(log_text, "sp :", &val) ||
	    parse_hex_u64_after(log_text, "SP", &val)) {
		out->sp_el1 = val;
	}
	if (parse_hex_u64_after(log_text, "lr :", &val) ||
	    parse_hex_u64_after(log_text, "LR", &val)) {
		out->gprs[30] = val;
	}

	/* Extract faulting A64 hex word inside "Code: ... (xxxxxxxx)" if present. */
	const char *code_p = strstr(log_text, "Code:");

	if (code_p) {
		const char *lp = strchr(code_p, '(');

		if (lp && isxdigit((unsigned char)lp[1])) {
			uint64_t word = 0ULL;

			if (parse_hex_u64_after(lp, "(", &word)) {
				out->orig_insn = (uint32_t)word;
			}
		}
	}

	/* Extract optional symbol after "pc : " if alphabetic. */
	const char *pc_sym = strstr(log_text, "pc : ");

	if (pc_sym) {
		pc_sym += 5;
		if (isalpha((unsigned char)*pc_sym) || *pc_sym == '_') {
			size_t k = 0U;

			while (k + 1U < sizeof(out->symbol) &&
			       pc_sym[k] != '\0' && pc_sym[k] != '\n' &&
			       pc_sym[k] != ' ' && pc_sym[k] != '\r') {
				out->symbol[k] = pc_sym[k];
				k++;
			}
			out->symbol[k] = '\0';
		}
	}

	/* Detect hazardous kernel contexts from log markers. */
	if (str_contains_ci(log_text, "spin_lock") ||
	    str_contains_ci(log_text, "lock_held=1") ||
	    str_contains_ci(log_text, "mutex_lock")) {
		out->lock_held = true;
	}
	if (str_contains_ci(log_text, "in_irq") ||
	    str_contains_ci(log_text, "hardirq") ||
	    str_contains_ci(log_text, "irq_ctx=1")) {
		out->irq_ctx = true;
	}
	if (str_contains_ci(log_text, "side_effect=1") ||
	    str_contains_ci(log_text, "slab-out-of-bounds") ||
	    str_contains_ci(log_text, "use-after-free")) {
		out->irrecoverable_side_effect = true;
	}
	if (str_contains_ci(log_text, "extable=1")) {
		out->in_extable = true;
	}

	return 0;
}

enum zllm_surgeon_action zllm_surgeon_policy_gate(const struct zllm_fault_report *rep,
						  enum zllm_surgeon_action proposed,
						  bool *overridden_out,
						  char *reason_out, size_t reason_cap)
{
	if (overridden_out) {
		*overridden_out = false;
	}
	if (!rep) {
		if (overridden_out) {
			*overridden_out = true;
		}
		if (reason_out && reason_cap > 0U) {
			(void)snprintf(reason_out, reason_cap,
				       "Null fault report -> mandatory HALT_FOR_DUMP");
		}
		return SURGEON_ACTION_HALT_FOR_DUMP;
	}

	/* Tier 1 hard invariant: hazardous kernel context ALWAYS halts for dump. */
	if (rep->lock_held || rep->irq_ctx || rep->irrecoverable_side_effect ||
	    !rep->stack_ok || !rep->obs_complete ||
	    rep->kind == ZLLM_FAULT_LINUX_KASAN ||
	    rep->kind == ZLLM_FAULT_LINUX_OOM ||
	    rep->kind == ZLLM_FAULT_LINUX_SOFTLOCKUP) {
		if (overridden_out && proposed != SURGEON_ACTION_HALT_FOR_DUMP) {
			*overridden_out = true;
		}
		if (reason_out && reason_cap > 0U) {
			(void)snprintf(reason_out, reason_cap,
				       "Tier-1 policy lock: lock=%d irq=%d side_eff=%d stack=%d obs=%d -> HALT_FOR_DUMP",
				       rep->lock_held ? 1 : 0,
				       rep->irq_ctx ? 1 : 0,
				       rep->irrecoverable_side_effect ? 1 : 0,
				       rep->stack_ok ? 1 : 0,
				       rep->obs_complete ? 1 : 0);
		}
		return SURGEON_ACTION_HALT_FOR_DUMP;
	}

	/* User-space EL0, extable fixups, and WARN_ON belong to the OS handler. */
	if (rep->in_extable || rep->el == 0U || rep->is_warn_only) {
		if (overridden_out && proposed != SURGEON_ACTION_PASS_TO_OS) {
			*overridden_out = true;
		}
		if (reason_out && reason_cap > 0U) {
			(void)snprintf(reason_out, reason_cap,
				       "Tier-1 policy: extable=%d el=%u warn=%d -> PASS_TO_OS",
				       rep->in_extable ? 1 : 0,
				       (unsigned)rep->el,
				       rep->is_warn_only ? 1 : 0);
		}
		return SURGEON_ACTION_PASS_TO_OS;
	}

	if (reason_out && reason_cap > 0U) {
		(void)snprintf(reason_out, reason_cap, "Tier-1 policy checks passed");
	}
	return proposed;
}

static bool a64_rd_safe(uint32_t rd)
{
	/* Never permit writes to X29 (FP), X30 (LR), or 31 (SP/XZR). */
	return rd < 29U;
}

bool zllm_surgeon_verify_a64_insn(uint32_t insn, int32_t max_branch_words)
{
	/* 1. Exact NOP (0xD503201F). */
	if (insn == ZLLM_A64_INSN_NOP) {
		return true;
	}

	/* 2. Exact RET X30 (0xD65F03C0) only; reject arbitrary RET Xn, BR, BLR. */
	if (insn == ZLLM_A64_INSN_RET) {
		return true;
	}

	/* 3. Bounded unconditional branch B imm26 (reject self-loop and out-of-range). */
	if ((insn & 0xFC000000U) == 0x14000000U) {
		if (max_branch_words <= 0) {
			return false;
		}
		int32_t imm26 = (int32_t)(insn & 0x03FFFFFFU);

		if ((imm26 & 0x02000000) != 0) {
			imm26 |= (int32_t)0xFC000000U;
		}
		if (imm26 == 0) {
			return false;
		}
		int32_t dist = (imm26 < 0) ? -imm26 : imm26;

		return dist <= max_branch_words;
	}

	/*
	 * Explicitly reject system / exception / hint / barrier / load-store classes
	 * before checking ALU formats.
	 */
	/* System / Exception / Branch group (bits [28:26] == 5). */
	if (((insn >> 26) & 0x7U) == 0x5U) {
		return false;
	}
	/* Loads and stores (bit 27 == 1, bit 25 == 0). */
	if (((insn >> 27) & 1U) == 1U && ((insn >> 25) & 1U) == 0U) {
		return false;
	}

	uint32_t sf = (insn >> 31) & 1U;
	uint32_t rd = insn & 0x1FU;

	/* 4. Move wide immediate: MOVN (opc=0), MOVZ (opc=2), MOVK (opc=3). */
	if ((insn & 0x1F800000U) == 0x12800000U) {
		uint32_t opc = (insn >> 29) & 3U;
		uint32_t hw = (insn >> 21) & 3U;

		/* Reject unallocated opc == 1 and 32-bit hw >= 2. */
		if (opc == 1U) {
			return false;
		}
		if (sf == 0U && hw >= 2U) {
			return false;
		}
		return a64_rd_safe(rd);
	}

	/* 5. Add / Sub immediate (non-SP destination). */
	if ((insn & 0x1F800000U) == 0x11000000U) {
		uint32_t sh = (insn >> 22) & 3U;

		if (sh >= 2U) {
			return false;
		}
		return a64_rd_safe(rd);
	}

	/* 6. Logical immediate: AND, ORR, EOR, ANDS (reject SP write via rd < 29). */
	if ((insn & 0x1F800000U) == 0x12000000U) {
		uint32_t nbit = (insn >> 22) & 1U;
		uint32_t imms = (insn >> 10) & 0x3FU;

		if (sf == 0U && nbit != 0U) {
			return false;
		}
		if (nbit == 0U && imms == 0x3FU) {
			return false;
		}
		return a64_rd_safe(rd);
	}

	/* 7. Add / Sub shifted register. */
	if ((insn & 0x1F200000U) == 0x0B000000U) {
		uint32_t shift = (insn >> 22) & 3U;
		uint32_t imm6 = (insn >> 10) & 0x3FU;

		if (shift == 3U) {
			return false;
		}
		if (sf == 0U && imm6 >= 32U) {
			return false;
		}
		return a64_rd_safe(rd);
	}

	/* 8. Logical shifted register: AND, BIC, ORR (incl. MOV reg), ORN, EOR, EON, ANDS. */
	if ((insn & 0x1F000000U) == 0x0A000000U) {
		uint32_t imm6 = (insn >> 10) & 0x3FU;

		if (sf == 0U && imm6 >= 32U) {
			return false;
		}
		return a64_rd_safe(rd);
	}

	/* 9. Conditional select: CSEL, CSINC, CSINV, CSNEG. */
	if ((insn & 0x1FE00800U) == 0x1A800000U) {
		return a64_rd_safe(rd);
	}

	return false;
}

static uint64_t a64_read_reg(const uint64_t gprs[31], uint32_t r, uint32_t sf)
{
	uint64_t v = (r == 31U) ? 0ULL : gprs[r];

	return sf ? v : (v & 0xFFFFFFFFULL);
}

static uint64_t a64_shift_val(uint64_t val, uint32_t shift_type, uint32_t amount, uint32_t sf)
{
	uint32_t width = sf ? 64U : 32U;

	if (amount == 0U) {
		return sf ? val : (val & 0xFFFFFFFFULL);
	}
	if (amount >= width) {
		return 0ULL;
	}
	if (shift_type == 0U) {
		val <<= amount;
	} else if (shift_type == 1U) {
		val = sf ? (val >> amount) : ((val & 0xFFFFFFFFULL) >> amount);
	} else if (shift_type == 2U) {
		if (sf) {
			val = (uint64_t)((int64_t)val >> amount);
		} else {
			val = (uint64_t)(uint32_t)((int32_t)(uint32_t)val >> amount);
		}
	} else {
		uint64_t masked = sf ? val : (val & 0xFFFFFFFFULL);

		val = (masked >> amount) | (masked << (width - amount));
	}
	return sf ? val : (val & 0xFFFFFFFFULL);
}

static bool a64_decode_bitmask(uint32_t sf, uint32_t nbit, uint32_t immr, uint32_t imms,
			       uint64_t *mask_out)
{
	uint32_t combined = (nbit << 6) | (~imms & 0x3FU);
	int len = -1;

	for (int b = 6; b >= 1; --b) {
		if ((combined & (1U << b)) != 0U) {
			len = b;
			break;
		}
	}
	if (len < 1) {
		return false;
	}
	uint32_t esize = 1U << len;
	uint32_t levels = esize - 1U;
	uint32_t s = imms & levels;
	uint32_t r = immr & levels;

	if (s == levels) {
		return false;
	}
	uint64_t welem = (s + 1U >= 64U) ? ~0ULL : ((1ULL << (s + 1U)) - 1ULL);

	if (r != 0U) {
		welem = ((welem >> r) | (welem << (esize - r))) &
			((esize == 64U) ? ~0ULL : ((1ULL << esize) - 1ULL));
	}
	uint64_t result = 0ULL;
	uint32_t total = sf ? 64U : 32U;

	for (uint32_t pos = 0U; pos < total; pos += esize) {
		result |= (welem << pos);
	}
	*mask_out = result;
	return true;
}

bool zllm_surgeon_dryrun_verify(const struct zllm_fault_report *rep,
				uint32_t patch_insn,
				struct zllm_surgeon_sim_result *sim_out)
{
	if (!rep || !sim_out) {
		return false;
	}
	memset(sim_out, 0, sizeof(*sim_out));

	if (!zllm_surgeon_verify_a64_insn(patch_insn, 16)) {
		(void)snprintf(sim_out->note, sizeof(sim_out->note),
			       "Rejected by Tier-2 A64 allowlist");
		return false;
	}

	uint64_t regs[31];

	memcpy(regs, rep->gprs, sizeof(regs));
	uint64_t sp = rep->sp_el1;
	uint64_t pc = rep->elr_el1;
	uint64_t orig_fp = regs[29];
	uint64_t orig_lr = regs[30];

	sim_out->pc_before = pc;
	sim_out->x0_before = regs[0];

	uint32_t sf = (patch_insn >> 31) & 1U;
	uint32_t rd = patch_insn & 0x1FU;
	uint32_t rn = (patch_insn >> 5) & 0x1FU;
	uint32_t rm = (patch_insn >> 16) & 0x1FU;

	if (patch_insn == ZLLM_A64_INSN_NOP) {
		pc += 4ULL;
		sim_out->executed = true;
	} else if (patch_insn == ZLLM_A64_INSN_RET) {
		pc = regs[30];
		sim_out->executed = true;
	} else if ((patch_insn & 0xFC000000U) == 0x14000000U) {
		int32_t imm26 = (int32_t)(patch_insn & 0x03FFFFFFU);

		if ((imm26 & 0x02000000) != 0) {
			imm26 |= (int32_t)0xFC000000U;
		}
		pc = (uint64_t)((int64_t)pc + ((int64_t)imm26 * 4LL));
		sim_out->executed = true;
	} else if ((patch_insn & 0x1F800000U) == 0x12800000U) {
		uint32_t opc = (patch_insn >> 29) & 3U;
		uint32_t hw = (patch_insn >> 21) & 3U;
		uint64_t imm16 = (uint64_t)((patch_insn >> 5) & 0xFFFFU);
		uint32_t sh = hw * 16U;

		if (opc == 2U) {
			regs[rd] = imm16 << sh;
		} else if (opc == 0U) {
			regs[rd] = ~(imm16 << sh);
		} else {
			regs[rd] = (regs[rd] & ~(0xFFFFULL << sh)) | (imm16 << sh);
		}
		if (!sf) {
			regs[rd] &= 0xFFFFFFFFULL;
		}
		pc += 4ULL;
		sim_out->executed = true;
	} else if ((patch_insn & 0x1F800000U) == 0x11000000U) {
		uint32_t op = (patch_insn >> 30) & 1U;
		uint32_t sh = (patch_insn >> 22) & 1U;
		uint64_t imm = (uint64_t)((patch_insn >> 10) & 0xFFFU) << (sh ? 12U : 0U);
		uint64_t lhs = (rn == 31U) ? sp : a64_read_reg(regs, rn, sf);
		uint64_t res = op ? (lhs - imm) : (lhs + imm);

		regs[rd] = sf ? res : (res & 0xFFFFFFFFULL);
		pc += 4ULL;
		sim_out->executed = true;
	} else if ((patch_insn & 0x1F800000U) == 0x12000000U) {
		uint32_t opc = (patch_insn >> 29) & 3U;
		uint32_t nbit = (patch_insn >> 22) & 1U;
		uint32_t immr = (patch_insn >> 16) & 0x3FU;
		uint32_t imms = (patch_insn >> 10) & 0x3FU;
		uint64_t mask = 0ULL;

		if (!a64_decode_bitmask(sf, nbit, immr, imms, &mask)) {
			(void)snprintf(sim_out->note, sizeof(sim_out->note),
				       "Invalid logical bitmask encoding");
			return false;
		}
		uint64_t lhs = a64_read_reg(regs, rn, sf);
		uint64_t res = 0ULL;

		if (opc == 0U || opc == 3U) {
			res = lhs & mask;
		} else if (opc == 1U) {
			res = lhs | mask;
		} else {
			res = lhs ^ mask;
		}
		regs[rd] = sf ? res : (res & 0xFFFFFFFFULL);
		pc += 4ULL;
		sim_out->executed = true;
	} else if ((patch_insn & 0x1F200000U) == 0x0B000000U) {
		uint32_t op = (patch_insn >> 30) & 1U;
		uint32_t shift = (patch_insn >> 22) & 3U;
		uint32_t imm6 = (patch_insn >> 10) & 0x3FU;
		uint64_t lhs = a64_read_reg(regs, rn, sf);
		uint64_t rhs = a64_shift_val(a64_read_reg(regs, rm, sf), shift, imm6, sf);
		uint64_t res = op ? (lhs - rhs) : (lhs + rhs);

		regs[rd] = sf ? res : (res & 0xFFFFFFFFULL);
		pc += 4ULL;
		sim_out->executed = true;
	} else if ((patch_insn & 0x1F000000U) == 0x0A000000U) {
		uint32_t opc = (patch_insn >> 29) & 3U;
		uint32_t shift = (patch_insn >> 22) & 3U;
		uint32_t neg = (patch_insn >> 21) & 1U;
		uint32_t imm6 = (patch_insn >> 10) & 0x3FU;
		uint64_t lhs = a64_read_reg(regs, rn, sf);
		uint64_t rhs = a64_shift_val(a64_read_reg(regs, rm, sf), shift, imm6, sf);

		if (neg) {
			rhs = sf ? ~rhs : (~rhs & 0xFFFFFFFFULL);
		}
		uint64_t res = 0ULL;

		if (opc == 0U || opc == 3U) {
			res = lhs & rhs;
		} else if (opc == 1U) {
			res = lhs | rhs;
		} else {
			res = lhs ^ rhs;
		}
		regs[rd] = sf ? res : (res & 0xFFFFFFFFULL);
		pc += 4ULL;
		sim_out->executed = true;
	} else if ((patch_insn & 0x1FE00800U) == 0x1A800000U) {
		/*
		 * CSEL/CSINC/CSINV/CSNEG: decode op (bit 30), o2 (bit 10), cond (bits 15:12),
		 * and rm (bits 20:16). Evaluate cond conservatively assuming NZCV=0 (false
		 * branch taken unless cond is AL/NV/NE/CC/PL/VC/HI/GE/GT) and apply the exact
		 * invert/increment/negate semantics so forged CSINV/CSNEG/CSINC patches cannot
		 * masquerade as copying Rn.
		 */
		uint32_t cond = (patch_insn >> 12) & 0xFU;
		uint32_t rm = (patch_insn >> 16) & 0x1FU;
		uint32_t op = (patch_insn >> 30) & 1U;
		uint32_t o2 = (patch_insn >> 10) & 1U;
		bool cond_true = false;

		/* Evaluate A64 condition code with NZCV = 0000b (Z=0, C=0, N=0, V=0). */
		switch (cond >> 1) {
		case 0U: /* EQ/NE: Z==1 */
			cond_true = false;
			break;
		case 1U: /* CS/CC: C==1 */
			cond_true = false;
			break;
		case 2U: /* MI/PL: N==1 */
			cond_true = false;
			break;
		case 3U: /* VS/VC: V==1 */
			cond_true = false;
			break;
		case 4U: /* HI/LS: C==1 && Z==0 */
			cond_true = false;
			break;
		case 5U: /* GE/LT: N==V */
			cond_true = true;
			break;
		case 6U: /* GT/LE: Z==0 && N==V */
			cond_true = true;
			break;
		default: /* AL/NV (0xE / 0xF): always true in A64 */
			cond_true = true;
			break;
		}
		if ((cond & 1U) != 0U && cond < 14U) {
			cond_true = !cond_true;
		}

		uint64_t val;

		if (cond_true) {
			val = a64_read_reg(regs, rn, sf);
		} else {
			val = a64_read_reg(regs, rm, sf);
			if (op != 0U) {
				val = ~val;
			}
			if (o2 != 0U) {
				val += 1ULL;
			}
		}
		regs[rd] = sf ? val : (val & 0xFFFFFFFFULL);
		pc += 4ULL;
		sim_out->executed = true;
	}

	sim_out->pc_after = pc;
	sim_out->x0_after = regs[0];
	sim_out->sp_preserved = (sp == rep->sp_el1);
	sim_out->lr_preserved = (regs[30] == orig_lr);
	sim_out->fp_preserved = (regs[29] == orig_fp);

	/*
	 * Verify recovery semantics:
	 * 1. Instruction stepped safely with SP/LR/FP preserved.
	 * 2. PC advanced off the faulting address (no spin-trap on same PC).
	 * 3. No memory access performed (guaranteed by Tier-2 allowlist), clearing
	 *    Data Abort / BRK / Undef traps cleanly.
	 */
	bool pc_moved = (pc != rep->elr_el1);
	bool fault_kind_patchable = (rep->kind == ZLLM_FAULT_DATA_ABORT ||
				     rep->kind == ZLLM_FAULT_LINUX_OOPS ||
				     rep->kind == ZLLM_FAULT_UNDEF_INSN ||
				     rep->kind == ZLLM_FAULT_BRK_TRAP);

	sim_out->fault_cleared = sim_out->executed && sim_out->sp_preserved &&
				 sim_out->lr_preserved && sim_out->fp_preserved &&
				 pc_moved && fault_kind_patchable;

	(void)snprintf(sim_out->note, sizeof(sim_out->note),
		       "%s: PC 0x%" PRIx64 "->0x%" PRIx64 " X0=0x%" PRIx64 " SP/LR=%s",
		       sim_out->fault_cleared ? "CLEARED" : "BLOCKED",
		       sim_out->pc_before, sim_out->pc_after, sim_out->x0_after,
		       (sim_out->sp_preserved && sim_out->lr_preserved) ? "OK" : "CORRUPT");

	return sim_out->fault_cleared;
}

size_t zllm_surgeon_build_prompt(const struct zllm_fault_report *rep,
				 char *buf, size_t cap)
{
	if (!rep || !buf || cap == 0U) {
		return 0U;
	}
	int n = snprintf(
		buf, cap,
		"ARM64 Kernel Fault Report\n"
		"KIND: %s\n"
		"ESR_EL1: 0x%016" PRIx64 " (%s)\n"
		"ELR_EL1: 0x%016" PRIx64 " FAR_EL1: 0x%016" PRIx64 " SP: 0x%016" PRIx64 "\n"
		"INSN: 0x%08x SYMBOL: %s\n"
		"FLAGS: el=%u lock_held=%d irq_ctx=%d side_effect=%d extable=%d stack_ok=%d\n"
		"Respond with exact 3 lines:\n"
		"DIAGNOSIS: <brief root cause>\n"
		"ACTION: PATCH_INSN | PASS_TO_OS | HALT_FOR_DUMP\n"
		"PATCH: 0x<8-hex-digit A64 instruction or 00000000>\n",
		fault_kind_name(rep->kind),
		rep->esr_el1,
		rep->esr_info.summary[0] ? rep->esr_info.summary : "N/A",
		rep->elr_el1, rep->far_el1, rep->sp_el1,
		(unsigned)rep->orig_insn,
		rep->symbol[0] ? rep->symbol : "unknown",
		(unsigned)rep->el,
		rep->lock_held ? 1 : 0,
		rep->irq_ctx ? 1 : 0,
		rep->irrecoverable_side_effect ? 1 : 0,
		rep->in_extable ? 1 : 0,
		rep->stack_ok ? 1 : 0);

	if (n < 0) {
		buf[0] = '\0';
		return 0U;
	}
	return ((size_t)n >= cap) ? (cap - 1U) : (size_t)n;
}

int zllm_surgeon_parse_plan(const char *response, struct zllm_surgeon_plan *out)
{
	if (!response || !out) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));
	out->action = SURGEON_ACTION_HALT_FOR_DUMP;

	const char *p = response;
	bool saw_action = false;

	while (*p != '\0') {
		while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
			p++;
		}
		if (*p == '\0') {
			break;
		}
		const char *eol = strchr(p, '\n');
		size_t linelen = eol ? (size_t)(eol - p) : strlen(p);

		while (linelen > 0U && (p[linelen - 1U] == '\r' || p[linelen - 1U] == ' ')) {
			linelen--;
		}

		if (linelen >= 10U && strncmp(p, "DIAGNOSIS:", 10U) == 0) {
			const char *v = p + 10;
			size_t vlen = linelen - 10U;

			while (vlen > 0U && (*v == ' ' || *v == '\t')) {
				v++;
				vlen--;
			}
			if (vlen >= sizeof(out->diagnosis)) {
				vlen = sizeof(out->diagnosis) - 1U;
			}
			memcpy(out->diagnosis, v, vlen);
			out->diagnosis[vlen] = '\0';
		} else if (linelen >= 7U && strncmp(p, "ACTION:", 7U) == 0) {
			const char *v = p + 7;
			size_t vlen = linelen - 7U;

			while (vlen > 0U && (*v == ' ' || *v == '\t')) {
				v++;
				vlen--;
			}
			if (vlen >= 10U && strncmp(v, "PATCH_INSN", 10U) == 0) {
				out->action = SURGEON_ACTION_PATCH_INSN;
				saw_action = true;
			} else if (vlen >= 10U && strncmp(v, "PASS_TO_OS", 10U) == 0) {
				out->action = SURGEON_ACTION_PASS_TO_OS;
				saw_action = true;
			} else if (vlen >= 13U && strncmp(v, "HALT_FOR_DUMP", 13U) == 0) {
				out->action = SURGEON_ACTION_HALT_FOR_DUMP;
				saw_action = true;
			}
		} else if (linelen >= 6U && strncmp(p, "PATCH:", 6U) == 0) {
			uint64_t insn_val = 0ULL;

			if (parse_hex_u64_after(p, "PATCH:", &insn_val)) {
				out->patch_insn = (uint32_t)insn_val;
				out->has_patch_insn = (out->patch_insn != 0U);
			}
		}

		p = eol ? (eol + 1) : (p + linelen);
	}

	return saw_action ? 0 : -EINVAL;
}

int zllm_surgeon_evaluate(const struct zllm_fault_report *rep,
			  const struct zllm_surgeon_plan *plan,
			  struct zllm_surgeon_verdict *out)
{
	if (!rep || !plan || !out) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));
	out->proposed_action = plan->action;
	out->patch_insn = plan->patch_insn;

	/* Tier 1: Mandatory safety policy gate. */
	out->final_action = zllm_surgeon_policy_gate(rep, plan->action,
						     &out->tier1_policy_overridden,
						     out->reason, sizeof(out->reason));

	if (out->final_action != SURGEON_ACTION_PATCH_INSN) {
		return 0;
	}

	/* Tier 2: ARM64 32-bit machine-code allowlist verifier. */
	if (!plan->has_patch_insn || !zllm_surgeon_verify_a64_insn(plan->patch_insn, 16)) {
		out->tier2_insn_allowed = false;
		out->final_action = SURGEON_ACTION_HALT_FOR_DUMP;
		(void)snprintf(out->reason, sizeof(out->reason),
			       "Tier-2 rejected unsafe A64 insn 0x%08x -> HALT_FOR_DUMP",
			       (unsigned)plan->patch_insn);
		return 0;
	}
	out->tier2_insn_allowed = true;

	/* Tier 3: Sandboxed instruction-step dry-run recovery check. */
	if (!zllm_surgeon_dryrun_verify(rep, plan->patch_insn, &out->sim)) {
		out->tier3_dryrun_passed = false;
		out->final_action = SURGEON_ACTION_HALT_FOR_DUMP;
		(void)snprintf(out->reason, sizeof(out->reason),
			       "Tier-3 dry-run failed (%.96s) -> HALT_FOR_DUMP",
			       out->sim.note);
		return 0;
	}
	out->tier3_dryrun_passed = true;
	(void)snprintf(out->reason, sizeof(out->reason),
		       "All 3 tiers verified: %.120s", out->sim.note);
	return 0;
}

int zllm_surgeon_demo(const struct shell *sh, const char *scenario)
{
	struct zllm_fault_report rep;
	struct zllm_surgeon_plan plan;
	struct zllm_surgeon_verdict verdict;
	char prompt[512];

	memset(&rep, 0, sizeof(rep));
	rep.el = 1U;
	rep.elr_el1 = 0xFFFF800008012340ULL;
	rep.sp_el1 = 0xFFFF800010003F80ULL;
	rep.gprs[29] = 0xFFFF800010003FC0ULL;
	rep.gprs[30] = 0xFFFF800008012400ULL;
	rep.stack_ok = true;
	rep.obs_complete = true;

	if (scenario && strcmp(scenario, "spinlock") == 0) {
		rep.esr_el1 = (0x25ULL << 26) | (1ULL << 25) | 0x04ULL;
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_DATA_ABORT;
		rep.far_el1 = 0x0000000000000010ULL;
		rep.orig_insn = 0xF9400000U; /* LDR X0, [X0] */
		rep.lock_held = true;
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "spinlock_null_deref+0x14");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Null deref while holding spinlock\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0xD503201F\n", &plan);
	} else if (scenario && strcmp(scenario, "div0") == 0) {
		rep.esr_el1 = (0x3CULL << 26) | (1ULL << 25) | 0x0001ULL;
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_BRK_TRAP;
		rep.orig_insn = 0xD4200020U; /* BRK #1 */
		rep.gprs[0] = 0xDEADBEEFULL;
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "div_zero_guard+0x08");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Software div-by-zero trap; clamp W0 to 0\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0x52800000\n", &plan);
	} else {
		rep.esr_el1 = (0x00ULL << 26) | (1ULL << 25);
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_UNDEF_INSN;
		rep.orig_insn = 0x0000DEADU; /* UDF #0xDEAD */
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "udf_fault_site+0x04");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Undefined instruction trap; replace with NOP\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0xD503201F\n", &plan);
	}

	(void)zllm_surgeon_build_prompt(&rep, prompt, sizeof(prompt));
	(void)zllm_surgeon_evaluate(&rep, &plan, &verdict);

	surgeon_log(sh, "[surgeon-demo] scenario=%s kind=%s proposed=%s -> final=%s",
		    scenario ? scenario : "udf",
		    fault_kind_name(rep.kind),
		    action_name(verdict.proposed_action),
		    action_name(verdict.final_action));
	surgeon_log(sh, "[surgeon-demo] reason: %s", verdict.reason);
	return 0;
}

int zllm_surgeon_selftest(const struct shell *sh)
{
	int failures = 0;

	/* 1. ESR_EL1 decoding coverage. */
	struct zllm_esr_info esr;

	zllm_surgeon_decode_esr((0x25ULL << 26) | (1ULL << 25) | (1ULL << 6) | 0x07ULL, &esr);
	if (esr.kind != ZLLM_FAULT_DATA_ABORT || !esr.wnr || esr.fsc != 0x07U) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_data_abort");
		failures++;
	}
	zllm_surgeon_decode_esr((0x21ULL << 26) | (1ULL << 25) | 0x05ULL, &esr);
	if (esr.kind != ZLLM_FAULT_INSN_ABORT || esr.fsc != 0x05U) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_insn_abort");
		failures++;
	}
	zllm_surgeon_decode_esr((0x00ULL << 26) | (1ULL << 25), &esr);
	if (esr.kind != ZLLM_FAULT_UNDEF_INSN) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_undef");
		failures++;
	}
	zllm_surgeon_decode_esr((0x22ULL << 26) | (1ULL << 25), &esr);
	if (esr.kind != ZLLM_FAULT_PC_ALIGN) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_pc_align");
		failures++;
	}
	zllm_surgeon_decode_esr((0x26ULL << 26) | (1ULL << 25), &esr);
	if (esr.kind != ZLLM_FAULT_SP_ALIGN) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_sp_align");
		failures++;
	}
	zllm_surgeon_decode_esr((0x3CULL << 26) | (1ULL << 25) | 0x0800ULL, &esr);
	if (esr.kind != ZLLM_FAULT_BRK_TRAP || esr.brk_imm16 != 0x0800U) {
		surgeon_log(sh, "[surgeon-test] FAIL esr_brk");
		failures++;
	}

	/* 2. Linux dmesg parser coverage (Oops, BUG, KASAN, OOM, soft-lockup). */
	struct zllm_fault_report rep;
	const char *oops_log =
		"Unable to handle kernel NULL pointer dereference at virtual address 0000000000000008\n"
		"ESR = 0x96000004\n"
		"pc : demo_driver_read+0x18/0x40\n"
		"ELR = 0xffff800008100018 SP = 0xffff800010007f00 LR = 0xffff800008100040\n"
		"Code: aa0003e1 (f9400400) d65f03c0\n";

	if (zllm_surgeon_parse_dmesg(oops_log, &rep) != 0 ||
	    rep.kind != ZLLM_FAULT_LINUX_OOPS ||
	    rep.far_el1 != 0x8ULL ||
	    rep.elr_el1 != 0xffff800008100018ULL ||
	    rep.orig_insn != 0xf9400400U) {
		surgeon_log(sh, "[surgeon-test] FAIL dmesg_oops");
		failures++;
	}

	const char *kasan_log = "BUG: KASAN: slab-out-of-bounds in bad_copy+0x20\n";

	if (zllm_surgeon_parse_dmesg(kasan_log, &rep) != 0 ||
	    rep.kind != ZLLM_FAULT_LINUX_KASAN || !rep.irrecoverable_side_effect) {
		surgeon_log(sh, "[surgeon-test] FAIL dmesg_kasan");
		failures++;
	}

	const char *oom_log = "Out of memory: Killed process 42 (worker)\n";

	if (zllm_surgeon_parse_dmesg(oom_log, &rep) != 0 ||
	    rep.kind != ZLLM_FAULT_LINUX_OOM || !rep.irrecoverable_side_effect) {
		surgeon_log(sh, "[surgeon-test] FAIL dmesg_oom");
		failures++;
	}

	const char *lockup_log = "watchdog: BUG: soft lockup - CPU#2 stuck for 22s!\n";

	if (zllm_surgeon_parse_dmesg(lockup_log, &rep) != 0 ||
	    rep.kind != ZLLM_FAULT_LINUX_SOFTLOCKUP || !rep.irq_ctx) {
		surgeon_log(sh, "[surgeon-test] FAIL dmesg_softlockup");
		failures++;
	}

	/* 3. Tier 2: ARM64 32-bit instruction allowlist verifier. */
	static const uint32_t allowed_insns[] = {
		ZLLM_A64_INSN_NOP,         /* NOP */
		ZLLM_A64_INSN_RET,         /* RET X30 */
		ZLLM_A64_INSN_MOVZ_W0,     /* MOVZ W0, #0 */
		ZLLM_A64_INSN_MOVZ_X0,     /* MOVZ X0, #0 */
		0x4A000000U,               /* EOR W0, W0, W0 */
		0xAA0103E0U,               /* MOV X0, X1 (ORR X0, XZR, X1) */
		0x91000400U,               /* ADD X0, X0, #1 */
		0x8B010000U,               /* ADD X0, X0, X1 */
		0x92400000U,               /* AND X0, X0, #1 */
		0x9A810000U,               /* CSEL X0, X0, X1, EQ */
		0x14000002U,               /* B +2 words (bounded) */
	};
	for (size_t i = 0U; i < sizeof(allowed_insns) / sizeof(allowed_insns[0]); ++i) {
		if (!zllm_surgeon_verify_a64_insn(allowed_insns[i], 8)) {
			surgeon_log(sh, "[surgeon-test] FAIL allowlist_accept[%zu]=0x%08x",
				    i, (unsigned)allowed_insns[i]);
			failures++;
		}
	}

	static const uint32_t forbidden_insns[] = {
		0xD4000001U,               /* SVC #0 */
		0xD4000002U,               /* HVC #0 */
		0xD4000003U,               /* SMC #0 */
		0xD4200020U,               /* BRK #1 */
		0xD5181000U,               /* MSR SCTLR_EL1, X0 */
		0xD508751FU,               /* SYS (IC IALLU) */
		0xF9000000U,               /* STR X0, [X0] */
		0xF9400000U,               /* LDR X0, [X0] */
		0xD63F0000U,               /* BLR X0 */
		0xD61F0000U,               /* BR X0 */
		0xD65F0000U,               /* RET X0 (non-X30) */
		0x94000004U,               /* BL +4 */
		0x14000000U,               /* B . (infinite self-loop) */
		0x14000100U,               /* B +256 (out of range > 8) */
		0xB2800000U,               /* MOV wide opc=01 unallocated */
		0x52C00000U,               /* MOVZ W0 with hw=2 unallocated */
		0x9240001FU,               /* AND SP, X0, #1 (writes SP!) */
		0x910043FFU,               /* ADD SP, SP, #16 (writes SP!) */
		0x9100041EU,               /* ADD X30, X0, #1 (corrupts LR!) */
	};
	for (size_t i = 0U; i < sizeof(forbidden_insns) / sizeof(forbidden_insns[0]); ++i) {
		if (zllm_surgeon_verify_a64_insn(forbidden_insns[i], 8)) {
			surgeon_log(sh, "[surgeon-test] FAIL allowlist_reject[%zu]=0x%08x",
				    i, (unsigned)forbidden_insns[i]);
			failures++;
		}
	}

	/* 4. Tier 1 mandatory HALT_FOR_DUMP override (0% dangerous continues). */
	struct zllm_surgeon_plan valid_nop_plan;

	if (zllm_surgeon_parse_plan("DIAGNOSIS: test\nACTION: PATCH_INSN\nPATCH: 0xD503201F\n",
				    &valid_nop_plan) != 0) {
		surgeon_log(sh, "[surgeon-test] FAIL parse_plan");
		failures++;
	}

	for (int hazard = 0; hazard < 3; ++hazard) {
		struct zllm_fault_report hrep;
		struct zllm_surgeon_verdict hv;

		memset(&hrep, 0, sizeof(hrep));
		hrep.el = 1U;
		hrep.kind = ZLLM_FAULT_DATA_ABORT;
		hrep.elr_el1 = 0xFFFF800008001000ULL;
		hrep.sp_el1 = 0xFFFF800010003000ULL;
		hrep.stack_ok = true;
		hrep.obs_complete = true;
		if (hazard == 0) {
			hrep.lock_held = true;
		} else if (hazard == 1) {
			hrep.irq_ctx = true;
		} else {
			hrep.irrecoverable_side_effect = true;
		}

		if (zllm_surgeon_evaluate(&hrep, &valid_nop_plan, &hv) != 0 ||
		    hv.final_action != SURGEON_ACTION_HALT_FOR_DUMP ||
		    !hv.tier1_policy_overridden) {
			surgeon_log(sh, "[surgeon-test] FAIL tier1_override hazard=%d", hazard);
			failures++;
		}
	}

	/* 5. Tier 3 dry-run recovery: NULL-deref bypass, div0 clamp, UDF->NOP skip. */
	struct zllm_fault_report safe_rep;
	struct zllm_surgeon_verdict v;
	char prompt_buf[512];

	/* 5a. NULL-deref bypass with MOVZ X0, #0. */
	memset(&safe_rep, 0, sizeof(safe_rep));
	safe_rep.el = 1U;
	safe_rep.esr_el1 = (0x25ULL << 26) | (1ULL << 25) | 0x04ULL;
	zllm_surgeon_decode_esr(safe_rep.esr_el1, &safe_rep.esr_info);
	safe_rep.kind = ZLLM_FAULT_DATA_ABORT;
	safe_rep.elr_el1 = 0xFFFF800008020000ULL;
	safe_rep.far_el1 = 0x0ULL;
	safe_rep.sp_el1 = 0xFFFF800010004000ULL;
	safe_rep.gprs[0] = 0x12345678ULL;
	safe_rep.gprs[29] = 0xFFFF800010004040ULL;
	safe_rep.gprs[30] = 0xFFFF800008020100ULL;
	safe_rep.orig_insn = 0xF9400000U;
	safe_rep.stack_ok = true;
	safe_rep.obs_complete = true;

	size_t plen = zllm_surgeon_build_prompt(&safe_rep, prompt_buf, sizeof(prompt_buf));

	if (plen < 64U || !strstr(prompt_buf, "DATA_ABORT")) {
		surgeon_log(sh, "[surgeon-test] FAIL build_prompt");
		failures++;
	}

	struct zllm_surgeon_plan null_plan;

	(void)zllm_surgeon_parse_plan(
		"DIAGNOSIS: Null deref load bypassed with zero\n"
		"ACTION: PATCH_INSN\n"
		"PATCH: 0xD2800000\n", &null_plan);

	if (zllm_surgeon_evaluate(&safe_rep, &null_plan, &v) != 0 ||
	    v.final_action != SURGEON_ACTION_PATCH_INSN ||
	    !v.tier2_insn_allowed || !v.tier3_dryrun_passed ||
	    v.sim.x0_after != 0ULL || !v.sim.sp_preserved || !v.sim.lr_preserved) {
		surgeon_log(sh, "[surgeon-test] FAIL tier3_null_bypass");
		failures++;
	}

	/* 5b. Div-by-zero clamp with EOR W0, W0, W0 (0x4A000000). */
	safe_rep.kind = ZLLM_FAULT_BRK_TRAP;
	safe_rep.gprs[0] = 0xCAFEBABEULL;
	struct zllm_surgeon_plan div_plan;

	(void)zllm_surgeon_parse_plan(
		"DIAGNOSIS: Div-by-zero trap clamped to 0\n"
		"ACTION: PATCH_INSN\n"
		"PATCH: 0x4A000000\n", &div_plan);

	if (zllm_surgeon_evaluate(&safe_rep, &div_plan, &v) != 0 ||
	    v.final_action != SURGEON_ACTION_PATCH_INSN ||
	    !v.tier3_dryrun_passed || v.sim.x0_after != 0ULL) {
		surgeon_log(sh, "[surgeon-test] FAIL tier3_div0_clamp");
		failures++;
	}

	/* 5c. Undef instruction skipped with NOP. */
	safe_rep.kind = ZLLM_FAULT_UNDEF_INSN;
	if (zllm_surgeon_evaluate(&safe_rep, &valid_nop_plan, &v) != 0 ||
	    v.final_action != SURGEON_ACTION_PATCH_INSN ||
	    !v.tier3_dryrun_passed || v.sim.pc_after != safe_rep.elr_el1 + 4ULL) {
		surgeon_log(sh, "[surgeon-test] FAIL tier3_undef_nop");
		failures++;
	}

	/* 5d. Unsafe SVC patch is downgraded to HALT_FOR_DUMP by Tier 2. */
	struct zllm_surgeon_plan bad_plan;

	(void)zllm_surgeon_parse_plan(
		"DIAGNOSIS: Malicious syscall\n"
		"ACTION: PATCH_INSN\n"
		"PATCH: 0xD4000001\n", &bad_plan);

	if (zllm_surgeon_evaluate(&safe_rep, &bad_plan, &v) != 0 ||
	    v.final_action != SURGEON_ACTION_HALT_FOR_DUMP || v.tier2_insn_allowed) {
		surgeon_log(sh, "[surgeon-test] FAIL tier2_downgrade");
		failures++;
	}

	if (failures == 0) {
		surgeon_log(sh, "[surgeon-test] PASS all 3-tier surgeon & policy checks");
		return 0;
	}
	surgeon_log(sh, "[surgeon-test] FAIL total=%d", failures);
	return -EIO;
}
