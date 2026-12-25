/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 Tiny-C compiler and bytecode VM.
 * Interoperates with the 41-opcode 8-byte bytecode instruction set
 * originated by alesha-pro/llm.asm (see NOTICE).
 */

#ifndef ZLLM_OS_TINYC_H
#define ZLLM_OS_TINYC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "zllm_canvas.h"

#define ZLLM_TINYC_MAX_CODE        4096U  /* 4096 * 8 B = 32 KiB bytecode */
#define ZLLM_TINYC_DATA_GUARD      16U    /* [0..15] NULL pointer guard page */
#define ZLLM_TINYC_DATA_STATIC_MAX 24576U /* [16..24575] globals & strings (24 KiB) */
#define ZLLM_TINYC_DATA_TOTAL      32768U /* [24576..32767] local call frames (8 KiB) */
#define ZLLM_TINYC_MAX_STEPS       500000U
#define ZLLM_TINYC_MAX_CALL_DEPTH  64U
#define ZLLM_TINYC_MAX_EVAL_DEPTH  512U

/* Exact 41-opcode 8-byte instruction set matching llm.asm tiny_c.inc. */
enum zllm_tinyc_op {
	TC_OP_HALT = 0,
	TC_OP_IMM,
	TC_OP_LEA_G,
	TC_OP_LEA_L,
	TC_OP_PUSH,
	TC_OP_LI,
	TC_OP_LC,
	TC_OP_LBU,
	TC_OP_SI,
	TC_OP_SC,
	TC_OP_JMP,
	TC_OP_JZ,
	TC_OP_JNZ,
	TC_OP_ENT,
	TC_OP_POP_ARG,
	TC_OP_CALL,
	TC_OP_RET,
	TC_OP_SYS,
	TC_OP_OR,
	TC_OP_XOR,
	TC_OP_AND,
	TC_OP_EQ,
	TC_OP_NE,
	TC_OP_LT,
	TC_OP_GT,
	TC_OP_LE,
	TC_OP_GE,
	TC_OP_SHL,
	TC_OP_SHR,
	TC_OP_ADD,
	TC_OP_SUB,
	TC_OP_MUL,
	TC_OP_DIV,
	TC_OP_MOD,
	TC_OP_NEG,
	TC_OP_NOT,
	TC_OP_BNOT,
	TC_OP_PRE_ADD_I,
	TC_OP_POST_ADD_I,
	TC_OP_PRE_ADD_C,
	TC_OP_POST_ADD_C,
	TC_OP_COUNT /* 41 */
};

enum zllm_tinyc_fault {
	TINYC_FAULT_NONE    = 0,
	TINYC_FAULT_TIMEOUT = 1, /* 500,000-step watchdog exceeded */
	TINYC_FAULT_DIV0    = 2, /* Division or modulo by zero */
	TINYC_FAULT_OOB     = 3, /* Out-of-bounds or [0..15] NULL guard access */
	TINYC_FAULT_STACK   = 4, /* Call depth or local frame overflow */
	TINYC_FAULT_BADPC   = 5, /* Invalid program counter */
};

struct zllm_tinyc_insn {
	int32_t op;
	int32_t imm;
};

_Static_assert(sizeof(struct zllm_tinyc_insn) == 8U, "Tiny-C instruction must be 8 bytes");
_Static_assert(TC_OP_COUNT == 41, "Tiny-C ISA must define exactly 41 opcodes");

struct zllm_tinyc_meta {
	int32_t  code_len;
	int32_t  data_end;
	int32_t  pc_init;
	int32_t  pc_key;
	int32_t  pc_tick;
	int32_t  pc_draw;
	int32_t  pc_main;
	int32_t  pc_mouse;
	uint32_t rng_seed;
};

struct zllm_tinyc_host_env {
	struct zllm_canvas *canvas;
	int32_t             key_code;
	uint32_t            ticks_ms;
	int32_t             gpu_temp_c;
	int32_t             vram_used_mib;
	int32_t             vram_total_mib;
	int32_t             last_tps;
	char               *print_buf;
	size_t              print_cap;
	size_t              print_len;
};

struct zllm_tinyc_run_result {
	int32_t               ret_val;
	enum zllm_tinyc_fault fault;
	uint32_t              steps_used;
	int32_t               fault_pc;
	char                  fault_msg[128];
};

/*
 * Compile Standard-C subset source into 32 KiB bytecode + 32 KiB initialized data image.
 * Returns 0 on success, or -EINVAL on syntax/semantic error (exact "Line N: ..." in err_out).
 */
int zllm_tinyc_compile(const char *src, size_t src_len,
		       struct zllm_tinyc_insn *code_out,
		       uint8_t *data_out,
		       struct zllm_tinyc_meta *meta_out,
		       char *err_out, size_t err_cap);

/*
 * Execute a compiled Tiny-C entry point inside the bounds-checked sandbox VM.
 * Never crashes host memory on any buggy bytecode or program fault.
 */
int zllm_tinyc_exec(const struct zllm_tinyc_insn *code,
		    uint8_t *data_mem,
		    struct zllm_tinyc_meta *meta,
		    int32_t entry_pc,
		    int32_t arg0,
		    bool has_arg0,
		    struct zllm_tinyc_host_env *env,
		    struct zllm_tinyc_run_result *res_out);

/* Fixed-point sine/cosine over 256-step circle returning [-256..+256]. */
int32_t zllm_tinyc_sin256(int32_t angle);
int32_t zllm_tinyc_cos256(int32_t angle);

/* Human-readable fault name. */
const char *zllm_tinyc_fault_name(enum zllm_tinyc_fault fault);

#endif /* ZLLM_OS_TINYC_H */
