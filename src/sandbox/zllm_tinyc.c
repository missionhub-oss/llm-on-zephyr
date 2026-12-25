/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_tinyc.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#ifdef __ZEPHYR__
#include <zephyr/kernel.h>
#endif

/* Compiler limits (kept lean for static .bss budget). */
#define TC_MAX_DEFS         64U
#define TC_MAX_GLOBS        96U
#define TC_MAX_LOCS         48U
#define TC_MAX_FUNCS        48U
#define TC_MAX_LOOPS        16U
#define TC_MAX_CASES        64U
#define TC_MAX_PARSE_DEPTH  48U
#define TC_NAME_LEN         28U

/* Type encoding */
#define TY_VOID             0U
#define TY_CHAR             1U
#define TY_UCHAR            2U
#define TY_INT              3U
#define TY_BASE_MASK        0x0FU
#define TY_PTR_SHIFT        4U
#define TY_PTR_MASK         0xF0U
#define TY_IS_ARRAY         0x100U

/* Builtin syscall IDs */
enum tc_sys_id {
	SYS_CLS = 0,
	SYS_RECT,
	SYS_BOX,
	SYS_PIXEL,
	SYS_LINE,
	SYS_TEXT,
	SYS_NUM,
	SYS_KEY,
	SYS_TICKS,
	SYS_RAND,
	SYS_SIN256,
	SYS_COS256,
	SYS_PRINT,
	SYS_PRINT_INT,
	SYS_RGB,
	SYS_ABS,
	SYS_WIN_W,
	SYS_WIN_H,
	SYS_GPU_TEMP,
	SYS_VRAM_USED,
	SYS_VRAM_TOTAL,
	SYS_LAST_TPS,
	SYS_STRLEN,
	SYS_STRCMP,
	SYS_STRCPY,
	SYS_MEMSET,
	SYS_ITOA,
	SYS_MOUSE_X,
	SYS_MOUSE_Y,
	SYS_MOUSE_B,
	SYS_COUNT
};

/* Token types */
enum tc_tok {
	TK_EOF = 0,
	TK_NUM = 128,
	TK_STR,
	TK_ID,
	TK_INT,
	TK_CHAR,
	TK_VOID,
	TK_IF,
	TK_ELSE,
	TK_WHILE,
	TK_FOR,
	TK_DO,
	TK_SWITCH,
	TK_CASE,
	TK_DEFAULT,
	TK_BREAK,
	TK_CONTINUE,
	TK_RETURN,
	TK_SIZEOF,
	TK_UNSIGNED,
	TK_SIGNED,
	TK_CONST,
	TK_STATIC,
	TK_LONG,
	TK_SHORT,
	TK_BOOL,
	TK_EQ,
	TK_NE,
	TK_LE,
	TK_GE,
	TK_LAND,
	TK_LOR,
	TK_SHL,
	TK_SHR,
	TK_INC,
	TK_DEC,
	TK_ADDEQ,
	TK_SUBEQ,
	TK_MULEQ,
	TK_DIVEQ,
	TK_MODEQ,
	TK_ANDEQ,
	TK_OREQ,
	TK_XOREQ,
	TK_SHLEQ,
	TK_SHREQ,
};

struct tc_def {
	char    name[TC_NAME_LEN];
	int32_t val;
};

struct tc_sym {
	char     name[TC_NAME_LEN];
	int32_t  off;
	uint32_t ty;
	int32_t  size;
	int32_t  dim2;
};

struct tc_func {
	char     name[TC_NAME_LEN];
	int32_t  pc;
	int32_t  nparams;
	uint32_t ret_ty;
	int32_t  patch_head;
	int32_t  first_line;
};

struct tc_loop {
	bool    is_switch;
	int32_t brk_head;
	int32_t cont_head;
	int32_t cont_pc;
	int32_t sw_tmp_off;
};

struct tc_expr {
	uint32_t ty;
	int32_t  dim2;
	bool     is_lval;
};

struct tc_compiler {
	const char             *src;
	size_t                  len;
	size_t                  pos;
	int32_t                 line;

	int32_t                 tok;
	int32_t                 tok_num;
	char                    tok_id[TC_NAME_LEN];
	int32_t                 tok_str_off;

	struct zllm_tinyc_insn *code;
	uint8_t                *data;
	int32_t                 code_len;
	int32_t                 data_end;

	struct tc_def           defs[TC_MAX_DEFS];
	uint32_t                n_defs;
	struct tc_sym           globs[TC_MAX_GLOBS];
	uint32_t                n_globs;
	struct tc_sym           locs[TC_MAX_LOCS];
	uint32_t                n_locs;
	struct tc_func          funcs[TC_MAX_FUNCS];
	uint32_t                n_funcs;
	struct tc_loop          loops[TC_MAX_LOOPS];
	uint32_t                n_loops;

	int32_t                 frame_size;
	uint32_t                parse_depth;
	bool                    has_err;
	char                   *err_buf;
	size_t                  err_cap;
};

/* Static compiler scratch (~11 KiB) + VM eval stack (2 KiB) to avoid thread stack bloat. */
static struct tc_compiler g_tc;
static int32_t g_vm_eval[ZLLM_TINYC_MAX_EVAL_DEPTH];

/* Exact quarter-wave sine LUT (angles 0..64 -> 0..256). */
static const int16_t k_sin_q[65] = {
	0,   6,   13,  19,  25,  31,  38,  44,
	50,  56,  62,  68,  74,  80,  86,  92,
	98,  104, 109, 115, 121, 126, 132, 137,
	142, 147, 152, 157, 162, 167, 172, 177,
	181, 185, 190, 194, 198, 202, 206, 209,
	213, 216, 220, 223, 226, 229, 231, 234,
	237, 239, 241, 243, 245, 247, 248, 250,
	251, 252, 253, 254, 255, 255, 256, 256,
	256,
};

int32_t zllm_tinyc_sin256(int32_t angle)
{
	uint32_t a = (uint32_t)angle & 255U;

	if (a <= 64U) {
		return (int32_t)k_sin_q[a];
	}
	if (a <= 128U) {
		return (int32_t)k_sin_q[128U - a];
	}
	if (a <= 192U) {
		return -(int32_t)k_sin_q[a - 128U];
	}
	return -(int32_t)k_sin_q[256U - a];
}

int32_t zllm_tinyc_cos256(int32_t angle)
{
	return zllm_tinyc_sin256(angle + 64);
}

const char *zllm_tinyc_fault_name(enum zllm_tinyc_fault fault)
{
	switch (fault) {
	case TINYC_FAULT_NONE:
		return "NONE";
	case TINYC_FAULT_TIMEOUT:
		return "TIMEOUT";
	case TINYC_FAULT_DIV0:
		return "DIV0";
	case TINYC_FAULT_OOB:
		return "OOB";
	case TINYC_FAULT_STACK:
		return "STACK";
	case TINYC_FAULT_BADPC:
		return "BADPC";
	default:
		return "UNKNOWN";
	}
}

static void tc_error(struct tc_compiler *c, const char *fmt, ...)
{
	if (c->has_err) {
		return;
	}
	c->has_err = true;
	if (!c->err_buf || c->err_cap == 0U) {
		return;
	}
	int n = snprintf(c->err_buf, c->err_cap, "Line %d: ", (int)c->line);

	if (n < 0 || (size_t)n >= c->err_cap) {
		return;
	}
	va_list ap;

	va_start(ap, fmt);
	(void)vsnprintf(c->err_buf + n, c->err_cap - (size_t)n, fmt, ap);
	va_end(ap);
}

static int32_t tc_emit(struct tc_compiler *c, int32_t op, int32_t imm)
{
	if (c->has_err) {
		return 0;
	}
	if (c->code_len >= (int32_t)ZLLM_TINYC_MAX_CODE) {
		tc_error(c, "bytecode exceeds 4096 instructions");
		return 0;
	}
	int32_t pc = c->code_len++;

	c->code[pc].op = op;
	c->code[pc].imm = imm;
	return pc;
}

static void tc_patch_chain(struct tc_compiler *c, int32_t head, int32_t target)
{
	while (head >= 0 && head < c->code_len) {
		int32_t next = c->code[head].imm;

		c->code[head].imm = target;
		head = next;
	}
}

static uint32_t ty_ptr_depth(uint32_t ty)
{
	return (ty & TY_PTR_MASK) >> TY_PTR_SHIFT;
}

static uint32_t ty_elem_size(uint32_t ty)
{
	if (ty_ptr_depth(ty) > 0U) {
		return 4U;
	}
	uint32_t base = ty & TY_BASE_MASK;

	if (base == TY_CHAR || base == TY_UCHAR) {
		return 1U;
	}
	return 4U;
}

static uint32_t ty_pointee_size(uint32_t ty)
{
	if ((ty & TY_IS_ARRAY) != 0U) {
		return ty_elem_size(ty & ~TY_IS_ARRAY);
	}
	uint32_t depth = ty_ptr_depth(ty);

	if (depth == 0U) {
		return 1U;
	}
	if (depth > 1U) {
		return 4U;
	}
	uint32_t base = ty & TY_BASE_MASK;

	return (base == TY_CHAR || base == TY_UCHAR) ? 1U : 4U;
}

static uint32_t ty_deref(uint32_t ty)
{
	if ((ty & TY_IS_ARRAY) != 0U) {
		return ty & ~TY_IS_ARRAY;
	}
	uint32_t depth = ty_ptr_depth(ty);

	if (depth > 0U) {
		return (ty & ~TY_PTR_MASK) | ((depth - 1U) << TY_PTR_SHIFT);
	}
	return TY_INT;
}

static uint32_t ty_add_ptr(uint32_t ty)
{
	uint32_t depth = ty_ptr_depth(ty);

	if (depth < 14U) {
		depth++;
	}
	return (ty & ~(TY_PTR_MASK | TY_IS_ARRAY)) | (depth << TY_PTR_SHIFT);
}

static void tc_write_i32_le(uint8_t *buf, int32_t off, int32_t val)
{
	uint32_t u = (uint32_t)val;

	buf[off + 0] = (uint8_t)(u & 0xFFU);
	buf[off + 1] = (uint8_t)((u >> 8) & 0xFFU);
	buf[off + 2] = (uint8_t)((u >> 16) & 0xFFU);
	buf[off + 3] = (uint8_t)((u >> 24) & 0xFFU);
}

static int32_t tc_read_i32_le(const uint8_t *buf, int32_t off)
{
	uint32_t u = ((uint32_t)buf[off + 0]) |
		     ((uint32_t)buf[off + 1] << 8) |
		     ((uint32_t)buf[off + 2] << 16) |
		     ((uint32_t)buf[off + 3] << 24);

	return (int32_t)u;
}

static int32_t tc_alloc_static(struct tc_compiler *c, int32_t size, int32_t align)
{
	if (align > 1) {
		int32_t rem = c->data_end % align;

		if (rem != 0) {
			c->data_end += (align - rem);
		}
	}
	if (size < 0 || c->data_end + size > (int32_t)ZLLM_TINYC_DATA_STATIC_MAX) {
		tc_error(c, "static data exceeds 24 KiB sandbox limit");
		return (int32_t)ZLLM_TINYC_DATA_GUARD;
	}
	int32_t off = c->data_end;

	c->data_end += size;
	return off;
}

static int32_t tc_alloc_local(struct tc_compiler *c, int32_t size)
{
	if (size < 4) {
		size = 4;
	}
	size = (size + 3) & ~3;
	int32_t off = c->frame_size;

	c->frame_size += size;
	if (c->frame_size > (int32_t)(ZLLM_TINYC_DATA_TOTAL - ZLLM_TINYC_DATA_STATIC_MAX)) {
		tc_error(c, "local frame exceeds 8 KiB limit");
		return 0;
	}
	return off;
}

static int32_t tc_unescape(struct tc_compiler *c)
{
	if (c->pos >= c->len) {
		return 0;
	}
	char ch = c->src[c->pos++];

	switch (ch) {
	case 'n':
		return '\n';
	case 'r':
		return '\r';
	case 't':
		return '\t';
	case '0':
		return '\0';
	case '\\':
		return '\\';
	case '\'':
		return '\'';
	case '"':
		return '"';
	default:
		return (unsigned char)ch;
	}
}

static int32_t tc_eval_define_rhs(const char *s, size_t len)
{
	size_t i = 0U;

	while (i < len && (s[i] == ' ' || s[i] == '\t')) {
		i++;
	}
	int32_t sign = 1;

	if (i < len && s[i] == '-') {
		sign = -1;
		i++;
	} else if (i < len && s[i] == '+') {
		i++;
	}
	uint32_t v = 0U;

	if (i + 1U < len && s[i] == '0' && (s[i + 1U] == 'x' || s[i + 1U] == 'X')) {
		i += 2U;
		while (i < len && isxdigit((unsigned char)s[i])) {
			char ch = s[i++];
			uint32_t d = (ch <= '9') ? (uint32_t)(ch - '0') :
				     (uint32_t)(tolower((unsigned char)ch) - 'a' + 10);

			v = (v << 4) | d;
		}
	} else {
		while (i < len && isdigit((unsigned char)s[i])) {
			v = v * 10U + (uint32_t)(s[i++] - '0');
		}
	}
	return sign * (int32_t)v;
}

static int tc_find_def(const struct tc_compiler *c, const char *name, int32_t *val_out)
{
	for (uint32_t i = 0U; i < c->n_defs; ++i) {
		if (strcmp(c->defs[i].name, name) == 0) {
			*val_out = c->defs[i].val;
			return 1;
		}
	}
	return 0;
}

static void tc_next(struct tc_compiler *c)
{
	while (c->pos < c->len && !c->has_err) {
		char ch = c->src[c->pos];

		if (ch == ' ' || ch == '\t' || ch == '\r') {
			c->pos++;
			continue;
		}
		if (ch == '\n') {
			c->line++;
			c->pos++;
			continue;
		}
		/* Line comment */
		if (ch == '/' && c->pos + 1U < c->len && c->src[c->pos + 1U] == '/') {
			c->pos += 2U;
			while (c->pos < c->len && c->src[c->pos] != '\n') {
				c->pos++;
			}
			continue;
		}
		/* Block comment */
		if (ch == '/' && c->pos + 1U < c->len && c->src[c->pos + 1U] == '*') {
			c->pos += 2U;
			while (c->pos + 1U < c->len &&
			       !(c->src[c->pos] == '*' && c->src[c->pos + 1U] == '/')) {
				if (c->src[c->pos] == '\n') {
					c->line++;
				}
				c->pos++;
			}
			if (c->pos + 1U >= c->len) {
				tc_error(c, "unterminated block comment");
				c->tok = TK_EOF;
				return;
			}
			c->pos += 2U;
			continue;
		}
		/* Preprocessor directives (#include, #define) */
		if (ch == '#') {
			c->pos++;
			while (c->pos < c->len && (c->src[c->pos] == ' ' || c->src[c->pos] == '\t')) {
				c->pos++;
			}
			size_t dir_s = c->pos;

			while (c->pos < c->len && isalpha((unsigned char)c->src[c->pos])) {
				c->pos++;
			}
			size_t dir_len = c->pos - dir_s;

			if (dir_len == 6U && strncmp(c->src + dir_s, "define", 6U) == 0) {
				while (c->pos < c->len &&
				       (c->src[c->pos] == ' ' || c->src[c->pos] == '\t')) {
					c->pos++;
				}
				size_t nm_s = c->pos;

				while (c->pos < c->len &&
				       (isalnum((unsigned char)c->src[c->pos]) ||
					c->src[c->pos] == '_')) {
					c->pos++;
				}
				size_t nm_len = c->pos - nm_s;
				size_t val_s = c->pos;

				while (c->pos < c->len && c->src[c->pos] != '\n') {
					c->pos++;
				}
				if (nm_len > 0U && nm_len < TC_NAME_LEN && c->n_defs < TC_MAX_DEFS) {
					struct tc_def *d = &c->defs[c->n_defs++];

					memcpy(d->name, c->src + nm_s, nm_len);
					d->name[nm_len] = '\0';
					d->val = tc_eval_define_rhs(c->src + val_s, c->pos - val_s);
				}
			} else {
				while (c->pos < c->len && c->src[c->pos] != '\n') {
					c->pos++;
				}
			}
			continue;
		}

		/* Identifier or keyword */
		if (isalpha((unsigned char)ch) || ch == '_') {
			size_t s = c->pos;

			while (c->pos < c->len &&
			       (isalnum((unsigned char)c->src[c->pos]) || c->src[c->pos] == '_')) {
				c->pos++;
			}
			size_t n = c->pos - s;

			if (n >= TC_NAME_LEN) {
				n = TC_NAME_LEN - 1U;
			}
			memcpy(c->tok_id, c->src + s, n);
			c->tok_id[n] = '\0';

			if (strcmp(c->tok_id, "int") == 0) {
				c->tok = TK_INT;
			} else if (strcmp(c->tok_id, "char") == 0) {
				c->tok = TK_CHAR;
			} else if (strcmp(c->tok_id, "void") == 0) {
				c->tok = TK_VOID;
			} else if (strcmp(c->tok_id, "if") == 0) {
				c->tok = TK_IF;
			} else if (strcmp(c->tok_id, "else") == 0) {
				c->tok = TK_ELSE;
			} else if (strcmp(c->tok_id, "while") == 0) {
				c->tok = TK_WHILE;
			} else if (strcmp(c->tok_id, "for") == 0) {
				c->tok = TK_FOR;
			} else if (strcmp(c->tok_id, "do") == 0) {
				c->tok = TK_DO;
			} else if (strcmp(c->tok_id, "switch") == 0) {
				c->tok = TK_SWITCH;
			} else if (strcmp(c->tok_id, "case") == 0) {
				c->tok = TK_CASE;
			} else if (strcmp(c->tok_id, "default") == 0) {
				c->tok = TK_DEFAULT;
			} else if (strcmp(c->tok_id, "break") == 0) {
				c->tok = TK_BREAK;
			} else if (strcmp(c->tok_id, "continue") == 0) {
				c->tok = TK_CONTINUE;
			} else if (strcmp(c->tok_id, "return") == 0) {
				c->tok = TK_RETURN;
			} else if (strcmp(c->tok_id, "sizeof") == 0) {
				c->tok = TK_SIZEOF;
			} else if (strcmp(c->tok_id, "unsigned") == 0) {
				c->tok = TK_UNSIGNED;
			} else if (strcmp(c->tok_id, "signed") == 0) {
				c->tok = TK_SIGNED;
			} else if (strcmp(c->tok_id, "const") == 0) {
				c->tok = TK_CONST;
			} else if (strcmp(c->tok_id, "static") == 0) {
				c->tok = TK_STATIC;
			} else if (strcmp(c->tok_id, "long") == 0) {
				c->tok = TK_LONG;
			} else if (strcmp(c->tok_id, "short") == 0) {
				c->tok = TK_SHORT;
			} else if (strcmp(c->tok_id, "bool") == 0) {
				c->tok = TK_BOOL;
			} else if (strcmp(c->tok_id, "true") == 0) {
				c->tok = TK_NUM;
				c->tok_num = 1;
			} else if (strcmp(c->tok_id, "false") == 0 ||
				   strcmp(c->tok_id, "NULL") == 0) {
				c->tok = TK_NUM;
				c->tok_num = 0;
			} else if (tc_find_def(c, c->tok_id, &c->tok_num)) {
				c->tok = TK_NUM;
			} else {
				c->tok = TK_ID;
			}
			return;
		}

		/* Numeric literal (dec or 0x hex) */
		if (isdigit((unsigned char)ch)) {
			uint32_t v = 0U;

			if (ch == '0' && c->pos + 1U < c->len &&
			    (c->src[c->pos + 1U] == 'x' || c->src[c->pos + 1U] == 'X')) {
				c->pos += 2U;
				while (c->pos < c->len && isxdigit((unsigned char)c->src[c->pos])) {
					char hc = c->src[c->pos++];
					uint32_t d = (hc <= '9') ? (uint32_t)(hc - '0') :
						     (uint32_t)(tolower((unsigned char)hc) - 'a' + 10);

					v = (v << 4) | d;
				}
			} else {
				while (c->pos < c->len && isdigit((unsigned char)c->src[c->pos])) {
					v = v * 10U + (uint32_t)(c->src[c->pos++] - '0');
				}
			}
			while (c->pos < c->len &&
			       (c->src[c->pos] == 'u' || c->src[c->pos] == 'U' ||
				c->src[c->pos] == 'l' || c->src[c->pos] == 'L')) {
				c->pos++;
			}
			c->tok = TK_NUM;
			c->tok_num = (int32_t)v;
			return;
		}

		/* Character literal */
		if (ch == '\'') {
			c->pos++;
			int32_t v = 0;

			if (c->pos < c->len && c->src[c->pos] == '\\') {
				c->pos++;
				v = tc_unescape(c);
			} else if (c->pos < c->len) {
				v = (unsigned char)c->src[c->pos++];
			}
			if (c->pos >= c->len || c->src[c->pos] != '\'') {
				tc_error(c, "unterminated char literal");
				c->tok = TK_EOF;
				return;
			}
			c->pos++;
			c->tok = TK_NUM;
			c->tok_num = v;
			return;
		}

		/* String literal placed in static data sandbox */
		if (ch == '"') {
			c->pos++;
			int32_t start = c->data_end;

			while (c->pos < c->len && c->src[c->pos] != '"') {
				int32_t b;

				if (c->src[c->pos] == '\n') {
					tc_error(c, "unterminated string literal");
					c->tok = TK_EOF;
					return;
				}
				if (c->src[c->pos] == '\\') {
					c->pos++;
					b = tc_unescape(c);
				} else {
					b = (unsigned char)c->src[c->pos++];
				}
				if (c->data_end + 1 >= (int32_t)ZLLM_TINYC_DATA_STATIC_MAX) {
					tc_error(c, "string pool overflow");
					c->tok = TK_EOF;
					return;
				}
				c->data[c->data_end++] = (uint8_t)b;
			}
			if (c->pos >= c->len) {
				tc_error(c, "unterminated string literal");
				c->tok = TK_EOF;
				return;
			}
			c->pos++;
			c->data[c->data_end++] = 0U;
			c->tok = TK_STR;
			c->tok_str_off = start;
			return;
		}

		/* Multi-character & single-character operators */
		c->pos++;
		char nx = (c->pos < c->len) ? c->src[c->pos] : '\0';
		char nx2 = (c->pos + 1U < c->len) ? c->src[c->pos + 1U] : '\0';

		if (ch == '=' && nx == '=') {
			c->pos++;
			c->tok = TK_EQ;
		} else if (ch == '!' && nx == '=') {
			c->pos++;
			c->tok = TK_NE;
		} else if (ch == '<' && nx == '<' && nx2 == '=') {
			c->pos += 2U;
			c->tok = TK_SHLEQ;
		} else if (ch == '>' && nx == '>' && nx2 == '=') {
			c->pos += 2U;
			c->tok = TK_SHREQ;
		} else if (ch == '<' && nx == '=') {
			c->pos++;
			c->tok = TK_LE;
		} else if (ch == '>' && nx == '=') {
			c->pos++;
			c->tok = TK_GE;
		} else if (ch == '<' && nx == '<') {
			c->pos++;
			c->tok = TK_SHL;
		} else if (ch == '>' && nx == '>') {
			c->pos++;
			c->tok = TK_SHR;
		} else if (ch == '&' && nx == '&') {
			c->pos++;
			c->tok = TK_LAND;
		} else if (ch == '|' && nx == '|') {
			c->pos++;
			c->tok = TK_LOR;
		} else if (ch == '+' && nx == '+') {
			c->pos++;
			c->tok = TK_INC;
		} else if (ch == '-' && nx == '-') {
			c->pos++;
			c->tok = TK_DEC;
		} else if (ch == '+' && nx == '=') {
			c->pos++;
			c->tok = TK_ADDEQ;
		} else if (ch == '-' && nx == '=') {
			c->pos++;
			c->tok = TK_SUBEQ;
		} else if (ch == '*' && nx == '=') {
			c->pos++;
			c->tok = TK_MULEQ;
		} else if (ch == '/' && nx == '=') {
			c->pos++;
			c->tok = TK_DIVEQ;
		} else if (ch == '%' && nx == '=') {
			c->pos++;
			c->tok = TK_MODEQ;
		} else if (ch == '&' && nx == '=') {
			c->pos++;
			c->tok = TK_ANDEQ;
		} else if (ch == '|' && nx == '=') {
			c->pos++;
			c->tok = TK_OREQ;
		} else if (ch == '^' && nx == '=') {
			c->pos++;
			c->tok = TK_XOREQ;
		} else {
			c->tok = (unsigned char)ch;
		}
		return;
	}
	c->tok = TK_EOF;
}

static bool tc_expect(struct tc_compiler *c, int32_t tk)
{
	if (c->tok != tk) {
		if (tk < 128) {
			tc_error(c, "expected '%c'", (char)tk);
		} else {
			tc_error(c, "unexpected token");
		}
		return false;
	}
	tc_next(c);
	return true;
}

static bool tc_is_type_tok(int32_t tk)
{
	return tk == TK_INT || tk == TK_CHAR || tk == TK_VOID ||
	       tk == TK_UNSIGNED || tk == TK_SIGNED || tk == TK_CONST ||
	       tk == TK_STATIC || tk == TK_LONG || tk == TK_SHORT || tk == TK_BOOL;
}

static uint32_t tc_parse_type(struct tc_compiler *c)
{
	bool is_unsigned = false;
	uint32_t base = TY_INT;
	bool saw_any = false;

	while (tc_is_type_tok(c->tok)) {
		saw_any = true;
		if (c->tok == TK_UNSIGNED) {
			is_unsigned = true;
		} else if (c->tok == TK_CHAR) {
			base = is_unsigned ? TY_UCHAR : TY_CHAR;
		} else if (c->tok == TK_VOID) {
			base = TY_VOID;
		} else if (c->tok == TK_INT || c->tok == TK_BOOL) {
			base = TY_INT;
		}
		tc_next(c);
	}
	if (!saw_any) {
		tc_error(c, "expected type specifier");
		return TY_INT;
	}
	if (is_unsigned && base == TY_CHAR) {
		base = TY_UCHAR;
	}
	uint32_t ptrs = 0U;

	while (c->tok == '*') {
		ptrs++;
		tc_next(c);
	}
	return base | (ptrs << TY_PTR_SHIFT);
}

static int tc_lookup_builtin(const char *name)
{
	struct builtin_entry {
		const char *name;
		int         id;
	};
	static const struct builtin_entry k_builtins[] = {
		{ "cls",        SYS_CLS },
		{ "clear",      SYS_CLS },
		{ "rect",       SYS_RECT },
		{ "box",        SYS_BOX },
		{ "pixel",      SYS_PIXEL },
		{ "line",       SYS_LINE },
		{ "text",       SYS_TEXT },
		{ "text2",      SYS_TEXT },
		{ "num",        SYS_NUM },
		{ "num2",       SYS_NUM },
		{ "key",        SYS_KEY },
		{ "ticks",      SYS_TICKS },
		{ "time_ms",    SYS_TICKS },
		{ "rand",       SYS_RAND },
		{ "sin256",     SYS_SIN256 },
		{ "cos256",     SYS_COS256 },
		{ "print",      SYS_PRINT },
		{ "print_int",  SYS_PRINT_INT },
		{ "rgb",        SYS_RGB },
		{ "abs",        SYS_ABS },
		{ "win_w",      SYS_WIN_W },
		{ "win_h",      SYS_WIN_H },
		{ "gpu_temp",   SYS_GPU_TEMP },
		{ "vram_used",  SYS_VRAM_USED },
		{ "vram_total", SYS_VRAM_TOTAL },
		{ "last_tps",   SYS_LAST_TPS },
		{ "strlen",     SYS_STRLEN },
		{ "strcmp",     SYS_STRCMP },
		{ "strcpy",     SYS_STRCPY },
		{ "memset",     SYS_MEMSET },
		{ "itoa",       SYS_ITOA },
		{ "mouse_x",    SYS_MOUSE_X },
		{ "mouse_y",    SYS_MOUSE_Y },
		{ "mouse_b",    SYS_MOUSE_B },
	};

	for (size_t i = 0U; i < sizeof(k_builtins) / sizeof(k_builtins[0]); ++i) {
		if (strcmp(name, k_builtins[i].name) == 0) {
			return k_builtins[i].id;
		}
	}
	return -1;
}

static struct tc_func *tc_get_or_add_func(struct tc_compiler *c, const char *name)
{
	for (uint32_t i = 0U; i < c->n_funcs; ++i) {
		if (strcmp(c->funcs[i].name, name) == 0) {
			return &c->funcs[i];
		}
	}
	if (c->n_funcs >= TC_MAX_FUNCS) {
		tc_error(c, "too many functions");
		return NULL;
	}
	struct tc_func *fn = &c->funcs[c->n_funcs++];

	memset(fn, 0, sizeof(*fn));
	(void)snprintf(fn->name, sizeof(fn->name), "%s", name);
	fn->pc = -1;
	fn->nparams = -1;
	fn->ret_ty = TY_INT;
	fn->patch_head = -1;
	fn->first_line = c->line;
	return fn;
}

static const struct tc_sym *tc_find_sym(const struct tc_compiler *c, const char *name,
					bool *is_local_out)
{
	for (int32_t i = (int32_t)c->n_locs - 1; i >= 0; --i) {
		if (strcmp(c->locs[i].name, name) == 0) {
			*is_local_out = true;
			return &c->locs[i];
		}
	}
	for (int32_t i = (int32_t)c->n_globs - 1; i >= 0; --i) {
		if (strcmp(c->globs[i].name, name) == 0) {
			*is_local_out = false;
			return &c->globs[i];
		}
	}
	return NULL;
}

static void tc_emit_load(struct tc_compiler *c, uint32_t ty)
{
	if ((ty & TY_IS_ARRAY) != 0U) {
		return;
	}
	if (ty_ptr_depth(ty) == 0U && (ty & TY_BASE_MASK) == TY_CHAR) {
		(void)tc_emit(c, TC_OP_LC, 0);
	} else if (ty_ptr_depth(ty) == 0U && (ty & TY_BASE_MASK) == TY_UCHAR) {
		(void)tc_emit(c, TC_OP_LBU, 0);
	} else {
		(void)tc_emit(c, TC_OP_LI, 0);
	}
}

static void tc_emit_store(struct tc_compiler *c, uint32_t ty)
{
	if (ty_ptr_depth(ty) == 0U &&
	    ((ty & TY_BASE_MASK) == TY_CHAR || (ty & TY_BASE_MASK) == TY_UCHAR)) {
		(void)tc_emit(c, TC_OP_SC, 0);
	} else {
		(void)tc_emit(c, TC_OP_SI, 0);
	}
}

static void tc_rvalue(struct tc_compiler *c, struct tc_expr *e)
{
	if (e->is_lval) {
		if ((e->ty & TY_IS_ARRAY) == 0U) {
			tc_emit_load(c, e->ty);
		}
		e->is_lval = false;
	}
}

/* Forward declarations for recursive-descent expression & statement parser. */
static struct tc_expr tc_parse_assign(struct tc_compiler *c);
static struct tc_expr tc_parse_expr(struct tc_compiler *c);
static void tc_parse_stmt(struct tc_compiler *c);

static int32_t tc_parse_const_int(struct tc_compiler *c)
{
	int32_t sign = 1;

	if (c->tok == '-') {
		sign = -1;
		tc_next(c);
	} else if (c->tok == '+') {
		tc_next(c);
	}
	if (c->tok != TK_NUM) {
		tc_error(c, "expected integer constant");
		return 0;
	}
	int32_t v = c->tok_num;

	tc_next(c);
	return sign * v;
}

static struct tc_expr tc_parse_primary(struct tc_compiler *c)
{
	struct tc_expr e = { .ty = TY_INT, .dim2 = 0, .is_lval = false };

	if (c->has_err) {
		return e;
	}
	if (c->tok == TK_NUM) {
		(void)tc_emit(c, TC_OP_IMM, c->tok_num);
		tc_next(c);
		return e;
	}
	if (c->tok == TK_STR) {
		(void)tc_emit(c, TC_OP_LEA_G, c->tok_str_off);
		e.ty = TY_CHAR | (1U << TY_PTR_SHIFT);
		tc_next(c);
		return e;
	}
	if (c->tok == '(') {
		tc_next(c);
		e = tc_parse_expr(c);
		(void)tc_expect(c, ')');
		return e;
	}
	if (c->tok == TK_ID) {
		char name[TC_NAME_LEN];

		memcpy(name, c->tok_id, sizeof(name));
		tc_next(c);

		/* Function or builtin call */
		if (c->tok == '(') {
			tc_next(c);
			int32_t nargs = 0;

			if (c->tok != ')') {
				for (;;) {
					struct tc_expr arg = tc_parse_assign(c);

					tc_rvalue(c, &arg);
					(void)tc_emit(c, TC_OP_PUSH, 0);
					nargs++;
					if (c->tok == ',') {
						tc_next(c);
						continue;
					}
					break;
				}
			}
			(void)tc_expect(c, ')');

			int sys_id = tc_lookup_builtin(name);

			if (sys_id >= 0) {
				(void)tc_emit(c, TC_OP_SYS, ((nargs & 0xFF) << 8) | (sys_id & 0xFF));
				e.ty = TY_INT;
				return e;
			}

			struct tc_func *fn = tc_get_or_add_func(c, name);

			if (!fn) {
				return e;
			}
			if (fn->pc >= 0) {
				(void)tc_emit(c, TC_OP_CALL, fn->pc);
			} else {
				int32_t site = tc_emit(c, TC_OP_CALL, fn->patch_head);

				fn->patch_head = site;
			}
			e.ty = fn->ret_ty;
			return e;
		}

		/* Variable reference */
		bool is_loc = false;
		const struct tc_sym *sym = tc_find_sym(c, name, &is_loc);

		if (!sym) {
			tc_error(c, "undeclared identifier '%s'", name);
			return e;
		}
		(void)tc_emit(c, is_loc ? TC_OP_LEA_L : TC_OP_LEA_G, sym->off);
		e.ty = sym->ty;
		e.dim2 = sym->dim2;
		e.is_lval = true;
		return e;
	}

	tc_error(c, "unexpected token in expression");
	return e;
}

static struct tc_expr tc_parse_postfix(struct tc_compiler *c)
{
	struct tc_expr e = tc_parse_primary(c);

	while (!c->has_err) {
		if (c->tok == '[') {
			tc_next(c);
			if ((e.ty & TY_IS_ARRAY) != 0U) {
				/* Base address already in ax. */
				(void)tc_emit(c, TC_OP_PUSH, 0);
				struct tc_expr idx = tc_parse_expr(c);

				tc_rvalue(c, &idx);
				(void)tc_expect(c, ']');

				int32_t stride;

				if (e.dim2 > 0) {
					stride = e.dim2 * (int32_t)ty_elem_size(e.ty & ~TY_IS_ARRAY);
					e.dim2 = 0;
					/* Still a 1D row array. */
				} else {
					stride = (int32_t)ty_elem_size(e.ty & ~TY_IS_ARRAY);
					e.ty = e.ty & ~TY_IS_ARRAY;
				}
				if (stride > 1) {
					(void)tc_emit(c, TC_OP_PUSH, 0);
					(void)tc_emit(c, TC_OP_IMM, stride);
					(void)tc_emit(c, TC_OP_MUL, 0);
				}
				(void)tc_emit(c, TC_OP_ADD, 0);
				e.is_lval = true;
			} else if (ty_ptr_depth(e.ty) > 0U) {
				tc_rvalue(c, &e);
				(void)tc_emit(c, TC_OP_PUSH, 0);
				struct tc_expr idx = tc_parse_expr(c);

				tc_rvalue(c, &idx);
				(void)tc_expect(c, ']');

				int32_t stride = (int32_t)ty_pointee_size(e.ty);

				if (stride > 1) {
					(void)tc_emit(c, TC_OP_PUSH, 0);
					(void)tc_emit(c, TC_OP_IMM, stride);
					(void)tc_emit(c, TC_OP_MUL, 0);
				}
				(void)tc_emit(c, TC_OP_ADD, 0);
				e.ty = ty_deref(e.ty);
				e.is_lval = true;
			} else {
				tc_error(c, "subscripted value is neither array nor pointer");
				return e;
			}
		} else if (c->tok == TK_INC || c->tok == TK_DEC) {
			bool is_inc = (c->tok == TK_INC);

			tc_next(c);
			if (!e.is_lval || (e.ty & TY_IS_ARRAY) != 0U) {
				tc_error(c, "lvalue required for postfix ++/--");
				return e;
			}
			int32_t step = (ty_ptr_depth(e.ty) > 0U) ?
				       (int32_t)ty_pointee_size(e.ty) : 1;
			if (!is_inc) {
				step = -step;
			}
			bool is_byte = (ty_ptr_depth(e.ty) == 0U &&
					((e.ty & TY_BASE_MASK) == TY_CHAR ||
					 (e.ty & TY_BASE_MASK) == TY_UCHAR));
			(void)tc_emit(c, is_byte ? TC_OP_POST_ADD_C : TC_OP_POST_ADD_I, step);
			e.is_lval = false;
		} else {
			break;
		}
	}
	return e;
}

static struct tc_expr tc_parse_unary(struct tc_compiler *c)
{
	struct tc_expr e = { .ty = TY_INT, .dim2 = 0, .is_lval = false };

	if (c->has_err) {
		return e;
	}
	if (++c->parse_depth > TC_MAX_PARSE_DEPTH) {
		tc_error(c, "expression nesting too deep");
		return e;
	}

	if (c->tok == '+') {
		tc_next(c);
		e = tc_parse_unary(c);
		tc_rvalue(c, &e);
	} else if (c->tok == '-') {
		tc_next(c);
		e = tc_parse_unary(c);
		tc_rvalue(c, &e);
		(void)tc_emit(c, TC_OP_NEG, 0);
		e.ty = TY_INT;
	} else if (c->tok == '!') {
		tc_next(c);
		e = tc_parse_unary(c);
		tc_rvalue(c, &e);
		(void)tc_emit(c, TC_OP_NOT, 0);
		e.ty = TY_INT;
	} else if (c->tok == '~') {
		tc_next(c);
		e = tc_parse_unary(c);
		tc_rvalue(c, &e);
		(void)tc_emit(c, TC_OP_BNOT, 0);
		e.ty = TY_INT;
	} else if (c->tok == '&') {
		tc_next(c);
		e = tc_parse_unary(c);
		if (!e.is_lval) {
			tc_error(c, "lvalue required for '&'");
		} else {
			e.ty = ty_add_ptr(e.ty);
			e.dim2 = 0;
			e.is_lval = false;
		}
	} else if (c->tok == '*') {
		tc_next(c);
		e = tc_parse_unary(c);
		tc_rvalue(c, &e);
		if (ty_ptr_depth(e.ty) == 0U && (e.ty & TY_IS_ARRAY) == 0U) {
			tc_error(c, "cannot dereference non-pointer");
		} else {
			e.ty = ty_deref(e.ty);
			e.dim2 = 0;
			e.is_lval = true;
		}
	} else if (c->tok == TK_INC || c->tok == TK_DEC) {
		bool is_inc = (c->tok == TK_INC);

		tc_next(c);
		e = tc_parse_unary(c);
		if (!e.is_lval || (e.ty & TY_IS_ARRAY) != 0U) {
			tc_error(c, "lvalue required for prefix ++/--");
		} else {
			int32_t step = (ty_ptr_depth(e.ty) > 0U) ?
				       (int32_t)ty_pointee_size(e.ty) : 1;
			if (!is_inc) {
				step = -step;
			}
			bool is_byte = (ty_ptr_depth(e.ty) == 0U &&
					((e.ty & TY_BASE_MASK) == TY_CHAR ||
					 (e.ty & TY_BASE_MASK) == TY_UCHAR));
			(void)tc_emit(c, is_byte ? TC_OP_PRE_ADD_C : TC_OP_PRE_ADD_I, step);
			e.is_lval = false;
		}
	} else if (c->tok == TK_SIZEOF) {
		tc_next(c);
		(void)tc_expect(c, '(');
		int32_t sz = 4;

		if (tc_is_type_tok(c->tok)) {
			uint32_t ty = tc_parse_type(c);

			sz = (int32_t)ty_elem_size(ty);
		} else if (c->tok == TK_ID) {
			bool is_loc = false;
			const struct tc_sym *sym = tc_find_sym(c, c->tok_id, &is_loc);

			if (sym) {
				sz = sym->size;
			}
			tc_next(c);
		}
		(void)tc_expect(c, ')');
		(void)tc_emit(c, TC_OP_IMM, sz);
		e.ty = TY_INT;
	} else {
		e = tc_parse_postfix(c);
	}

	c->parse_depth--;
	return e;
}

static int tc_bin_prec(int32_t tk)
{
	switch (tk) {
	case '*':
	case '/':
	case '%':
		return 10;
	case '+':
	case '-':
		return 9;
	case TK_SHL:
	case TK_SHR:
		return 8;
	case '<':
	case '>':
	case TK_LE:
	case TK_GE:
		return 7;
	case TK_EQ:
	case TK_NE:
		return 6;
	case '&':
		return 5;
	case '^':
		return 4;
	case '|':
		return 3;
	case TK_LAND:
		return 2;
	case TK_LOR:
		return 1;
	default:
		return 0;
	}
}

static int32_t tc_bin_opcode(int32_t tk)
{
	switch (tk) {
	case '*':
		return TC_OP_MUL;
	case '/':
		return TC_OP_DIV;
	case '%':
		return TC_OP_MOD;
	case '+':
		return TC_OP_ADD;
	case '-':
		return TC_OP_SUB;
	case TK_SHL:
		return TC_OP_SHL;
	case TK_SHR:
		return TC_OP_SHR;
	case '<':
		return TC_OP_LT;
	case '>':
		return TC_OP_GT;
	case TK_LE:
		return TC_OP_LE;
	case TK_GE:
		return TC_OP_GE;
	case TK_EQ:
		return TC_OP_EQ;
	case TK_NE:
		return TC_OP_NE;
	case '&':
		return TC_OP_AND;
	case '^':
		return TC_OP_XOR;
	case '|':
		return TC_OP_OR;
	default:
		return TC_OP_HALT;
	}
}

static struct tc_expr tc_parse_binary(struct tc_compiler *c, int min_prec)
{
	struct tc_expr lhs = tc_parse_unary(c);

	while (!c->has_err) {
		int prec = tc_bin_prec(c->tok);

		if (prec < min_prec) {
			break;
		}
		int32_t op_tk = c->tok;

		tc_rvalue(c, &lhs);
		tc_next(c);

		if (op_tk == TK_LAND || op_tk == TK_LOR) {
			/* Short-circuit evaluation returning normalized 0 or 1. */
			int32_t j_short = tc_emit(c, (op_tk == TK_LAND) ? TC_OP_JZ : TC_OP_JNZ, -1);
			struct tc_expr rhs = tc_parse_binary(c, prec + 1);

			tc_rvalue(c, &rhs);
			(void)tc_emit(c, TC_OP_NOT, 0);
			(void)tc_emit(c, TC_OP_NOT, 0);
			int32_t j_end = tc_emit(c, TC_OP_JMP, -1);

			tc_patch_chain(c, j_short, c->code_len);
			(void)tc_emit(c, TC_OP_IMM, (op_tk == TK_LAND) ? 0 : 1);
			tc_patch_chain(c, j_end, c->code_len);
			lhs.ty = TY_INT;
			lhs.is_lval = false;
			continue;
		}

		(void)tc_emit(c, TC_OP_PUSH, 0);
		struct tc_expr rhs = tc_parse_binary(c, prec + 1);

		tc_rvalue(c, &rhs);

		/* Pointer +/- integer scaling */
		if ((op_tk == '+' || op_tk == '-') &&
		    (ty_ptr_depth(lhs.ty) > 0U || (lhs.ty & TY_IS_ARRAY) != 0U) &&
		    ty_ptr_depth(rhs.ty) == 0U && (rhs.ty & TY_IS_ARRAY) == 0U) {
			int32_t scale = (int32_t)ty_pointee_size(lhs.ty);

			if (scale > 1) {
				(void)tc_emit(c, TC_OP_PUSH, 0);
				(void)tc_emit(c, TC_OP_IMM, scale);
				(void)tc_emit(c, TC_OP_MUL, 0);
			}
			(void)tc_emit(c, (op_tk == '+') ? TC_OP_ADD : TC_OP_SUB, 0);
		} else {
			(void)tc_emit(c, tc_bin_opcode(op_tk), 0);
			lhs.ty = TY_INT;
		}
		lhs.is_lval = false;
	}
	return lhs;
}

static struct tc_expr tc_parse_ternary(struct tc_compiler *c)
{
	struct tc_expr cond = tc_parse_binary(c, 1);

	if (c->tok == '?' && !c->has_err) {
		tc_rvalue(c, &cond);
		tc_next(c);
		int32_t j_false = tc_emit(c, TC_OP_JZ, -1);
		struct tc_expr t_br = tc_parse_expr(c);

		tc_rvalue(c, &t_br);
		(void)tc_expect(c, ':');
		int32_t j_end = tc_emit(c, TC_OP_JMP, -1);

		tc_patch_chain(c, j_false, c->code_len);
		struct tc_expr f_br = tc_parse_ternary(c);

		tc_rvalue(c, &f_br);
		tc_patch_chain(c, j_end, c->code_len);
		cond.ty = t_br.ty;
		cond.is_lval = false;
	}
	return cond;
}

static int32_t tc_compound_op(int32_t tk)
{
	switch (tk) {
	case TK_ADDEQ:
		return TC_OP_ADD;
	case TK_SUBEQ:
		return TC_OP_SUB;
	case TK_MULEQ:
		return TC_OP_MUL;
	case TK_DIVEQ:
		return TC_OP_DIV;
	case TK_MODEQ:
		return TC_OP_MOD;
	case TK_ANDEQ:
		return TC_OP_AND;
	case TK_OREQ:
		return TC_OP_OR;
	case TK_XOREQ:
		return TC_OP_XOR;
	case TK_SHLEQ:
		return TC_OP_SHL;
	case TK_SHREQ:
		return TC_OP_SHR;
	default:
		return 0;
	}
}

static struct tc_expr tc_parse_assign(struct tc_compiler *c)
{
	struct tc_expr lhs = tc_parse_ternary(c);

	if (c->has_err) {
		return lhs;
	}
	if (c->tok == '=') {
		if (!lhs.is_lval || (lhs.ty & TY_IS_ARRAY) != 0U) {
			tc_error(c, "lvalue required as left operand of assignment");
			return lhs;
		}
		tc_next(c);
		(void)tc_emit(c, TC_OP_PUSH, 0);
		struct tc_expr rhs = tc_parse_assign(c);

		tc_rvalue(c, &rhs);
		tc_emit_store(c, lhs.ty);
		lhs.is_lval = false;
		return lhs;
	}

	int32_t cop = tc_compound_op(c->tok);

	if (cop != 0) {
		if (!lhs.is_lval || (lhs.ty & TY_IS_ARRAY) != 0U) {
			tc_error(c, "lvalue required for compound assignment");
			return lhs;
		}
		tc_next(c);
		/* Save lvalue address in a dedicated local temp slot for re-entrant eval. */
		int32_t tmp = tc_alloc_local(c, 4);

		(void)tc_emit(c, TC_OP_PUSH, 0);
		(void)tc_emit(c, TC_OP_LEA_L, tmp);
		/* Swap via second temp: store addr -> push addr -> load old val. */
		int32_t saved_pc = c->code_len - 2;

		/* Rewrite: actually simpler to save ax via LEA_L before we lost it.
		 * Instead, emit: PUSH (addr on stack), LEA_L tmp -> nope, SI pops addr!
		 * Clean 0-swap sequence using a static/local temp isn't needed if we
		 * evaluate addr AFTER pushing &tmp, or just use a 2-word sequence:
		 * Wait: addr is ALREADY in ax right now! We can't put &tmp underneath ax.
		 * Wait: we CAN! Just pop into tmp using POP_ARG!
		 */
		c->code_len = saved_pc;
		(void)tc_emit(c, TC_OP_PUSH, 0);
		(void)tc_emit(c, TC_OP_POP_ARG, tmp); /* tmp = addr */

		/* Push addr for final store, then push old value for binary op. */
		(void)tc_emit(c, TC_OP_LEA_L, tmp);
		(void)tc_emit(c, TC_OP_LI, 0);
		(void)tc_emit(c, TC_OP_PUSH, 0); /* stack: addr */
		(void)tc_emit(c, TC_OP_LEA_L, tmp);
		(void)tc_emit(c, TC_OP_LI, 0);
		tc_emit_load(c, lhs.ty);
		(void)tc_emit(c, TC_OP_PUSH, 0); /* stack: addr, old_val */

		struct tc_expr rhs = tc_parse_assign(c);

		tc_rvalue(c, &rhs);
		(void)tc_emit(c, cop, 0);
		tc_emit_store(c, lhs.ty);
		lhs.is_lval = false;
	}
	return lhs;
}

static struct tc_expr tc_parse_expr(struct tc_compiler *c)
{
	return tc_parse_assign(c);
}

static void tc_parse_local_decl(struct tc_compiler *c)
{
	uint32_t base_ty = tc_parse_type(c);

	for (;;) {
		uint32_t ty = base_ty;

		while (c->tok == '*') {
			ty = ty_add_ptr(ty);
			tc_next(c);
		}
		if (c->tok != TK_ID) {
			tc_error(c, "expected variable name");
			return;
		}
		char name[TC_NAME_LEN];

		memcpy(name, c->tok_id, sizeof(name));
		tc_next(c);

		int32_t dim1 = 0;
		int32_t dim2 = 0;

		if (c->tok == '[') {
			tc_next(c);
			dim1 = tc_parse_const_int(c);
			(void)tc_expect(c, ']');
			if (dim1 <= 0) {
				tc_error(c, "array size must be positive");
				return;
			}
			if (c->tok == '[') {
				tc_next(c);
				dim2 = tc_parse_const_int(c);
				(void)tc_expect(c, ']');
				if (dim2 <= 0) {
					tc_error(c, "array 2nd dim must be positive");
					return;
				}
			}
			ty |= TY_IS_ARRAY;
		}

		uint64_t esz_u64 = (uint64_t)ty_elem_size(ty & ~TY_IS_ARRAY);
		uint64_t d1_u64 = (dim1 > 0) ? (uint64_t)dim1 : 1ULL;
		uint64_t d2_u64 = (dim2 > 0) ? (uint64_t)dim2 : 1ULL;

		if (d1_u64 > (uint64_t)ZLLM_TINYC_DATA_TOTAL ||
		    d2_u64 > (uint64_t)ZLLM_TINYC_DATA_TOTAL ||
		    (d1_u64 * d2_u64) > ((uint64_t)ZLLM_TINYC_DATA_TOTAL / esz_u64)) {
			tc_error(c, "local array size overflow");
			return;
		}
		int32_t total_sz = (int32_t)(d1_u64 * d2_u64 * esz_u64);
		int32_t off = tc_alloc_local(c, total_sz);

		if (c->n_locs >= TC_MAX_LOCS) {
			tc_error(c, "too many local variables");
			return;
		}
		struct tc_sym *sym = &c->locs[c->n_locs++];

		(void)snprintf(sym->name, sizeof(sym->name), "%s", name);
		sym->off = off;
		sym->ty = ty;
		sym->size = total_sz;
		sym->dim2 = dim2;

		if (c->tok == '=') {
			tc_next(c);
			if ((ty & TY_IS_ARRAY) != 0U) {
				tc_error(c, "local array initializer not supported");
				return;
			}
			(void)tc_emit(c, TC_OP_LEA_L, off);
			(void)tc_emit(c, TC_OP_PUSH, 0);
			struct tc_expr init = tc_parse_assign(c);

			tc_rvalue(c, &init);
			tc_emit_store(c, ty);
		}

		if (c->tok == ',') {
			tc_next(c);
			continue;
		}
		break;
	}
	(void)tc_expect(c, ';');
}

static void tc_parse_block(struct tc_compiler *c)
{
	uint32_t saved_locs = c->n_locs;

	(void)tc_expect(c, '{');
	while (c->tok != '}' && c->tok != TK_EOF && !c->has_err) {
		if (tc_is_type_tok(c->tok)) {
			tc_parse_local_decl(c);
		} else {
			tc_parse_stmt(c);
		}
	}
	(void)tc_expect(c, '}');
	c->n_locs = saved_locs;
}

static void tc_parse_stmt(struct tc_compiler *c)
{
	if (c->has_err) {
		return;
	}
	if (++c->parse_depth > TC_MAX_PARSE_DEPTH) {
		tc_error(c, "statement nesting too deep");
		return;
	}

	if (c->tok == '{') {
		tc_parse_block(c);
	} else if (c->tok == ';') {
		tc_next(c);
	} else if (c->tok == TK_IF) {
		tc_next(c);
		(void)tc_expect(c, '(');
		struct tc_expr cond = tc_parse_expr(c);

		tc_rvalue(c, &cond);
		(void)tc_expect(c, ')');
		int32_t j_else = tc_emit(c, TC_OP_JZ, -1);

		tc_parse_stmt(c);
		if (c->tok == TK_ELSE) {
			tc_next(c);
			int32_t j_end = tc_emit(c, TC_OP_JMP, -1);

			tc_patch_chain(c, j_else, c->code_len);
			tc_parse_stmt(c);
			tc_patch_chain(c, j_end, c->code_len);
		} else {
			tc_patch_chain(c, j_else, c->code_len);
		}
	} else if (c->tok == TK_WHILE) {
		tc_next(c);
		int32_t pc_cond = c->code_len;

		(void)tc_expect(c, '(');
		struct tc_expr cond = tc_parse_expr(c);

		tc_rvalue(c, &cond);
		(void)tc_expect(c, ')');
		int32_t j_out = tc_emit(c, TC_OP_JZ, -1);

		if (c->n_loops >= TC_MAX_LOOPS) {
			tc_error(c, "loop nesting too deep");
			c->parse_depth--;
			return;
		}
		struct tc_loop *lp = &c->loops[c->n_loops++];

		lp->is_switch = false;
		lp->brk_head = j_out;
		lp->cont_head = -1;
		lp->cont_pc = pc_cond;
		tc_parse_stmt(c);
		(void)tc_emit(c, TC_OP_JMP, pc_cond);
		tc_patch_chain(c, lp->brk_head, c->code_len);
		tc_patch_chain(c, lp->cont_head, pc_cond);
		c->n_loops--;
	} else if (c->tok == TK_DO) {
		tc_next(c);
		int32_t pc_body = c->code_len;

		if (c->n_loops >= TC_MAX_LOOPS) {
			tc_error(c, "loop nesting too deep");
			c->parse_depth--;
			return;
		}
		struct tc_loop *lp = &c->loops[c->n_loops++];

		lp->is_switch = false;
		lp->brk_head = -1;
		lp->cont_head = -1;
		lp->cont_pc = -1;
		tc_parse_stmt(c);
		int32_t pc_cond = c->code_len;

		tc_patch_chain(c, lp->cont_head, pc_cond);
		(void)tc_expect(c, TK_WHILE);
		(void)tc_expect(c, '(');
		struct tc_expr cond = tc_parse_expr(c);

		tc_rvalue(c, &cond);
		(void)tc_expect(c, ')');
		(void)tc_expect(c, ';');
		(void)tc_emit(c, TC_OP_JNZ, pc_body);
		tc_patch_chain(c, lp->brk_head, c->code_len);
		c->n_loops--;
	} else if (c->tok == TK_FOR) {
		uint32_t saved_locs = c->n_locs;

		tc_next(c);
		(void)tc_expect(c, '(');
		if (tc_is_type_tok(c->tok)) {
			tc_parse_local_decl(c);
		} else if (c->tok != ';') {
			struct tc_expr init = tc_parse_expr(c);

			tc_rvalue(c, &init);
			(void)tc_expect(c, ';');
		} else {
			tc_next(c);
		}

		int32_t pc_cond = c->code_len;
		int32_t j_out = -1;

		if (c->tok != ';') {
			struct tc_expr cond = tc_parse_expr(c);

			tc_rvalue(c, &cond);
			j_out = tc_emit(c, TC_OP_JZ, -1);
		}
		(void)tc_expect(c, ';');

		int32_t j_body = tc_emit(c, TC_OP_JMP, -1);
		int32_t pc_step = c->code_len;

		if (c->tok != ')') {
			struct tc_expr step = tc_parse_expr(c);

			tc_rvalue(c, &step);
		}
		(void)tc_expect(c, ')');
		(void)tc_emit(c, TC_OP_JMP, pc_cond);

		tc_patch_chain(c, j_body, c->code_len);
		if (c->n_loops >= TC_MAX_LOOPS) {
			tc_error(c, "loop nesting too deep");
			c->parse_depth--;
			return;
		}
		struct tc_loop *lp = &c->loops[c->n_loops++];

		lp->is_switch = false;
		lp->brk_head = j_out;
		lp->cont_head = -1;
		lp->cont_pc = pc_step;
		tc_parse_stmt(c);
		(void)tc_emit(c, TC_OP_JMP, pc_step);
		tc_patch_chain(c, lp->brk_head, c->code_len);
		tc_patch_chain(c, lp->cont_head, pc_step);
		c->n_loops--;
		c->n_locs = saved_locs;
	} else if (c->tok == TK_SWITCH) {
		tc_next(c);
		(void)tc_expect(c, '(');
		int32_t sw_tmp = tc_alloc_local(c, 4);

		(void)tc_emit(c, TC_OP_LEA_L, sw_tmp);
		(void)tc_emit(c, TC_OP_PUSH, 0);
		struct tc_expr sv = tc_parse_expr(c);

		tc_rvalue(c, &sv);
		(void)tc_emit(c, TC_OP_SI, 0);
		(void)tc_expect(c, ')');
		(void)tc_expect(c, '{');

		int32_t j_dispatch = tc_emit(c, TC_OP_JMP, -1);

		if (c->n_loops >= TC_MAX_LOOPS) {
			tc_error(c, "switch nesting too deep");
			c->parse_depth--;
			return;
		}
		struct tc_loop *lp = &c->loops[c->n_loops++];

		lp->is_switch = true;
		lp->brk_head = -1;
		lp->cont_head = -1;
		lp->cont_pc = -1;
		lp->sw_tmp_off = sw_tmp;

		int32_t case_vals[TC_MAX_CASES];
		int32_t case_pcs[TC_MAX_CASES];
		uint32_t n_cases = 0U;
		int32_t default_pc = -1;

		while (c->tok != '}' && c->tok != TK_EOF && !c->has_err) {
			if (c->tok == TK_CASE) {
				tc_next(c);
				int32_t cv = tc_parse_const_int(c);

				(void)tc_expect(c, ':');
				if (n_cases < TC_MAX_CASES) {
					case_vals[n_cases] = cv;
					case_pcs[n_cases] = c->code_len;
					n_cases++;
				}
			} else if (c->tok == TK_DEFAULT) {
				tc_next(c);
				(void)tc_expect(c, ':');
				default_pc = c->code_len;
			} else {
				tc_parse_stmt(c);
			}
		}
		(void)tc_expect(c, '}');
		int32_t j_after = tc_emit(c, TC_OP_JMP, -1);

		tc_patch_chain(c, j_dispatch, c->code_len);
		for (uint32_t i = 0U; i < n_cases; ++i) {
			(void)tc_emit(c, TC_OP_LEA_L, sw_tmp);
			(void)tc_emit(c, TC_OP_LI, 0);
			(void)tc_emit(c, TC_OP_PUSH, 0);
			(void)tc_emit(c, TC_OP_IMM, case_vals[i]);
			(void)tc_emit(c, TC_OP_EQ, 0);
			(void)tc_emit(c, TC_OP_JNZ, case_pcs[i]);
		}
		if (default_pc >= 0) {
			(void)tc_emit(c, TC_OP_JMP, default_pc);
		}
		tc_patch_chain(c, j_after, c->code_len);
		tc_patch_chain(c, lp->brk_head, c->code_len);
		c->n_loops--;
	} else if (c->tok == TK_BREAK) {
		tc_next(c);
		(void)tc_expect(c, ';');
		if (c->n_loops == 0U) {
			tc_error(c, "'break' outside loop or switch");
		} else {
			struct tc_loop *lp = &c->loops[c->n_loops - 1U];

			lp->brk_head = tc_emit(c, TC_OP_JMP, lp->brk_head);
		}
	} else if (c->tok == TK_CONTINUE) {
		tc_next(c);
		(void)tc_expect(c, ';');
		int32_t idx = (int32_t)c->n_loops - 1;

		while (idx >= 0 && c->loops[idx].is_switch) {
			idx--;
		}
		if (idx < 0) {
			tc_error(c, "'continue' outside loop");
		} else if (c->loops[idx].cont_pc >= 0) {
			(void)tc_emit(c, TC_OP_JMP, c->loops[idx].cont_pc);
		} else {
			c->loops[idx].cont_head = tc_emit(c, TC_OP_JMP, c->loops[idx].cont_head);
		}
	} else if (c->tok == TK_RETURN) {
		tc_next(c);
		if (c->tok != ';') {
			struct tc_expr rv = tc_parse_expr(c);

			tc_rvalue(c, &rv);
		} else {
			(void)tc_emit(c, TC_OP_IMM, 0);
		}
		(void)tc_expect(c, ';');
		(void)tc_emit(c, TC_OP_RET, 0);
	} else {
		struct tc_expr ex = tc_parse_expr(c);

		tc_rvalue(c, &ex);
		(void)tc_expect(c, ';');
	}

	c->parse_depth--;
}

static void tc_parse_toplevel(struct tc_compiler *c)
{
	uint32_t ty = tc_parse_type(c);

	if (c->has_err) {
		return;
	}
	if (c->tok != TK_ID) {
		tc_error(c, "expected identifier at top level");
		return;
	}
	char name[TC_NAME_LEN];

	memcpy(name, c->tok_id, sizeof(name));
	tc_next(c);

	/* Function definition or prototype */
	if (c->tok == '(') {
		tc_next(c);
		c->n_locs = 0U;
		c->frame_size = 0;

		int32_t param_offs[16];
		int32_t nparams = 0;

		if (c->tok == TK_VOID) {
			tc_next(c);
		} else if (c->tok != ')') {
			for (;;) {
				uint32_t pty = tc_parse_type(c);

				if (c->tok != TK_ID) {
					tc_error(c, "expected parameter name");
					return;
				}
				char pname[TC_NAME_LEN];

				memcpy(pname, c->tok_id, sizeof(pname));
				tc_next(c);
				if (c->tok == '[') {
					tc_next(c);
					if (c->tok == TK_NUM) {
						tc_next(c);
					}
					(void)tc_expect(c, ']');
					pty = ty_add_ptr(pty);
				}

				int32_t poff = tc_alloc_local(c, 4);

				if (nparams < 16) {
					param_offs[nparams++] = poff;
				}
				if (c->n_locs < TC_MAX_LOCS) {
					struct tc_sym *ps = &c->locs[c->n_locs++];

					(void)snprintf(ps->name, sizeof(ps->name), "%s", pname);
					ps->off = poff;
					ps->ty = pty;
					ps->size = 4;
					ps->dim2 = 0;
				}
				if (c->tok == ',') {
					tc_next(c);
					continue;
				}
				break;
			}
		}
		(void)tc_expect(c, ')');

		struct tc_func *fn = tc_get_or_add_func(c, name);

		if (!fn) {
			return;
		}
		fn->ret_ty = ty;
		fn->nparams = nparams;

		if (c->tok == ';') {
			tc_next(c);
			return;
		}

		fn->pc = c->code_len;
		tc_patch_chain(c, fn->patch_head, fn->pc);
		fn->patch_head = -1;

		int32_t ent_pc = tc_emit(c, TC_OP_ENT, 0);

		for (int32_t i = nparams - 1; i >= 0; --i) {
			(void)tc_emit(c, TC_OP_POP_ARG, param_offs[i]);
		}

		tc_parse_block(c);
		(void)tc_emit(c, TC_OP_IMM, 0);
		(void)tc_emit(c, TC_OP_RET, 0);

		if (ent_pc >= 0 && ent_pc < c->code_len) {
			c->code[ent_pc].imm = c->frame_size;
		}
		return;
	}

	/* Global variable or array declaration */
	for (;;) {
		int32_t dim1 = 0;
		int32_t dim2 = 0;
		uint32_t vty = ty;

		if (c->tok == '[') {
			tc_next(c);
			dim1 = tc_parse_const_int(c);
			(void)tc_expect(c, ']');
			if (dim1 <= 0) {
				tc_error(c, "global array size must be positive");
				return;
			}
			if (c->tok == '[') {
				tc_next(c);
				dim2 = tc_parse_const_int(c);
				(void)tc_expect(c, ']');
				if (dim2 <= 0) {
					tc_error(c, "global array 2nd dim must be positive");
					return;
				}
			}
			vty |= TY_IS_ARRAY;
		}

		int32_t esz = (int32_t)ty_elem_size(vty & ~TY_IS_ARRAY);
		int32_t total_elems = (dim1 > 0) ? (dim1 * ((dim2 > 0) ? dim2 : 1)) : 1;
		int32_t total_sz = total_elems * esz;
		int32_t off = tc_alloc_static(c, total_sz, (esz >= 4) ? 4 : 1);

		if (c->n_globs >= TC_MAX_GLOBS) {
			tc_error(c, "too many global variables");
			return;
		}
		struct tc_sym *gs = &c->globs[c->n_globs++];

		(void)snprintf(gs->name, sizeof(gs->name), "%s", name);
		gs->off = off;
		gs->ty = vty;
		gs->size = total_sz;
		gs->dim2 = dim2;

		if (c->tok == '=') {
			tc_next(c);
			if ((vty & TY_IS_ARRAY) != 0U && c->tok == '{') {
				tc_next(c);
				int32_t idx = 0;

				while (c->tok != '}' && c->tok != TK_EOF && !c->has_err) {
					int32_t iv = tc_parse_const_int(c);

					if (idx < total_elems) {
						if (esz == 1) {
							c->data[off + idx] = (uint8_t)iv;
						} else {
							tc_write_i32_le(c->data, off + idx * 4, iv);
						}
						idx++;
					}
					if (c->tok == ',') {
						tc_next(c);
					}
				}
				(void)tc_expect(c, '}');
			} else if (c->tok == TK_STR && ty_ptr_depth(vty) > 0U) {
				tc_write_i32_le(c->data, off, c->tok_str_off);
				tc_next(c);
			} else {
				int32_t iv = tc_parse_const_int(c);

				if (esz == 1) {
					c->data[off] = (uint8_t)iv;
				} else {
					tc_write_i32_le(c->data, off, iv);
				}
			}
		}

		if (c->tok == ',') {
			tc_next(c);
			if (c->tok != TK_ID) {
				tc_error(c, "expected global variable name");
				return;
			}
			memcpy(name, c->tok_id, sizeof(name));
			tc_next(c);
			continue;
		}
		break;
	}
	(void)tc_expect(c, ';');
}

int zllm_tinyc_compile(const char *src, size_t src_len,
		       struct zllm_tinyc_insn *code_out,
		       uint8_t *data_out,
		       struct zllm_tinyc_meta *meta_out,
		       char *err_out, size_t err_cap)
{
	if (!src || !code_out || !data_out || !meta_out) {
		return -EINVAL;
	}
	if (err_out && err_cap > 0U) {
		err_out[0] = '\0';
	}

	memset(&g_tc, 0, sizeof(g_tc));
	memset(data_out, 0, ZLLM_TINYC_DATA_TOTAL);
	memset(meta_out, 0, sizeof(*meta_out));

	g_tc.src = src;
	g_tc.len = src_len;
	g_tc.line = 1;
	g_tc.code = code_out;
	g_tc.data = data_out;
	g_tc.data_end = (int32_t)ZLLM_TINYC_DATA_GUARD;
	g_tc.err_buf = err_out;
	g_tc.err_cap = err_cap;

	tc_next(&g_tc);
	while (g_tc.tok != TK_EOF && !g_tc.has_err) {
		tc_parse_toplevel(&g_tc);
	}

	/* Verify all called user functions were defined. */
	if (!g_tc.has_err) {
		for (uint32_t i = 0U; i < g_tc.n_funcs; ++i) {
			if (g_tc.funcs[i].pc < 0) {
				g_tc.line = g_tc.funcs[i].first_line;
				tc_error(&g_tc, "undefined function '%s'", g_tc.funcs[i].name);
				break;
			}
		}
	}

	if (g_tc.has_err) {
		return -EINVAL;
	}

	meta_out->code_len = g_tc.code_len;
	meta_out->data_end = g_tc.data_end;
	meta_out->pc_init = -1;
	meta_out->pc_key = -1;
	meta_out->pc_tick = -1;
	meta_out->pc_draw = -1;
	meta_out->pc_main = -1;
	meta_out->pc_mouse = -1;
	meta_out->rng_seed = 0x12345678U;

	for (uint32_t i = 0U; i < g_tc.n_funcs; ++i) {
		const struct tc_func *fn = &g_tc.funcs[i];

		if (strcmp(fn->name, "on_init") == 0) {
			meta_out->pc_init = fn->pc;
		} else if (strcmp(fn->name, "on_key") == 0) {
			meta_out->pc_key = fn->pc;
		} else if (strcmp(fn->name, "on_tick") == 0) {
			meta_out->pc_tick = fn->pc;
		} else if (strcmp(fn->name, "on_draw") == 0) {
			meta_out->pc_draw = fn->pc;
		} else if (strcmp(fn->name, "main") == 0) {
			meta_out->pc_main = fn->pc;
		} else if (strcmp(fn->name, "on_mouse") == 0) {
			meta_out->pc_mouse = fn->pc;
		}
	}

	return 0;
}

static bool vm_addr_valid(int32_t addr, int32_t width)
{
	return addr >= (int32_t)ZLLM_TINYC_DATA_GUARD &&
	       width > 0 &&
	       addr <= (int32_t)ZLLM_TINYC_DATA_TOTAL - width;
}

static const char *vm_cstr(const uint8_t *data, int32_t addr, bool *ok_out)
{
	if (addr < (int32_t)ZLLM_TINYC_DATA_GUARD || addr >= (int32_t)ZLLM_TINYC_DATA_TOTAL) {
		*ok_out = false;
		return NULL;
	}
	for (int32_t p = addr; p < (int32_t)ZLLM_TINYC_DATA_TOTAL; ++p) {
		if (data[p] == 0U) {
			*ok_out = true;
			return (const char *)(data + addr);
		}
	}
	*ok_out = false;
	return NULL;
}

static int32_t vm_dispatch_sys(int32_t fn_id, const int32_t args[8], int32_t nargs,
			       uint8_t *data, struct zllm_tinyc_meta *meta,
			       struct zllm_tinyc_host_env *env,
			       enum zllm_tinyc_fault *fault_out)
{
	struct zllm_canvas *cv = (env && env->canvas) ? env->canvas : zllm_canvas_default();
	bool ok = true;

	switch (fn_id) {
	case SYS_CLS:
		zllm_canvas_cls(cv, (nargs >= 1) ? (uint32_t)args[0] : 0U);
		return 0;
	case SYS_RECT:
		if (nargs >= 5) {
			zllm_canvas_rect(cv, args[0], args[1], args[2], args[3], (uint32_t)args[4]);
		}
		return 0;
	case SYS_BOX:
		if (nargs >= 6) {
			zllm_canvas_box(cv, args[0], args[1], args[2], args[3],
					(uint32_t)args[4], (uint32_t)args[5]);
		}
		return 0;
	case SYS_PIXEL:
		if (nargs >= 3) {
			zllm_canvas_pixel(cv, args[0], args[1], (uint32_t)args[2]);
		}
		return 0;
	case SYS_LINE:
		if (nargs >= 5) {
			zllm_canvas_line(cv, args[0], args[1], args[2], args[3], (uint32_t)args[4]);
		}
		return 0;
	case SYS_TEXT:
		if (nargs >= 4) {
			const char *s = vm_cstr(data, args[2], &ok);

			if (!ok) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			zllm_canvas_text(cv, args[0], args[1], s, (uint32_t)args[3]);
		}
		return 0;
	case SYS_NUM:
		if (nargs >= 4) {
			zllm_canvas_num(cv, args[0], args[1], args[2], (uint32_t)args[3]);
		}
		return 0;
	case SYS_KEY:
		return env ? env->key_code : 0;
	case SYS_TICKS:
		if (env && env->ticks_ms != 0U) {
			return (int32_t)env->ticks_ms;
		}
#ifdef __ZEPHYR__
		return (int32_t)k_uptime_get_32();
#else
		return 1000;
#endif
	case SYS_RAND: {
		uint32_t x = meta->rng_seed ? meta->rng_seed : 0x2468ACE1U;

		x = x * 1664525U + 1013904223U;
		meta->rng_seed = x;
		return (int32_t)((x >> 16) & 0x7FFFU);
	}
	case SYS_SIN256:
		return (nargs >= 1) ? zllm_tinyc_sin256(args[0]) : 0;
	case SYS_COS256:
		return (nargs >= 1) ? zllm_tinyc_cos256(args[0]) : 256;
	case SYS_PRINT:
		if (nargs >= 1) {
			const char *s = vm_cstr(data, args[0], &ok);

			if (!ok) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			if (env && env->print_buf && env->print_cap > 0U) {
				size_t sl = strlen(s);
				size_t rem = (env->print_cap > env->print_len + 1U) ?
					     (env->print_cap - env->print_len - 1U) : 0U;

				if (sl > rem) {
					sl = rem;
				}
				memcpy(env->print_buf + env->print_len, s, sl);
				env->print_len += sl;
				env->print_buf[env->print_len] = '\0';
			}
		}
		return 0;
	case SYS_PRINT_INT:
		if (nargs >= 1 && env && env->print_buf && env->print_cap > env->print_len + 1U) {
			int w = snprintf(env->print_buf + env->print_len,
					 env->print_cap - env->print_len, "%d", (int)args[0]);

			if (w > 0) {
				size_t add = (size_t)w;

				if (env->print_len + add >= env->print_cap) {
					env->print_len = env->print_cap - 1U;
				} else {
					env->print_len += add;
				}
			}
		}
		return 0;
	case SYS_RGB:
		if (nargs >= 3) {
			uint32_t r = (uint32_t)args[0] & 0xFFU;
			uint32_t g = (uint32_t)args[1] & 0xFFU;
			uint32_t b = (uint32_t)args[2] & 0xFFU;

			return (int32_t)((r << 16) | (g << 8) | b);
		}
		return 0;
	case SYS_ABS:
		if (nargs >= 1) {
			int32_t v = args[0];

			return (v < 0 && v != INT32_MIN) ? -v : v;
		}
		return 0;
	case SYS_WIN_W:
		return (int32_t)ZLLM_CANVAS_W;
	case SYS_WIN_H:
		return (int32_t)ZLLM_CANVAS_H;
	case SYS_GPU_TEMP:
		return (env && env->gpu_temp_c > 0) ? env->gpu_temp_c : 46;
	case SYS_VRAM_USED:
		return (env && env->vram_used_mib > 0) ? env->vram_used_mib : 614;
	case SYS_VRAM_TOTAL:
		return (env && env->vram_total_mib > 0) ? env->vram_total_mib : 1920;
	case SYS_LAST_TPS:
		return (env && env->last_tps > 0) ? env->last_tps : 28;
	case SYS_STRLEN:
		if (nargs >= 1) {
			const char *s = vm_cstr(data, args[0], &ok);

			if (!ok) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			return (int32_t)strlen(s);
		}
		return 0;
	case SYS_STRCMP:
		if (nargs >= 2) {
			const char *a = vm_cstr(data, args[0], &ok);
			bool ok2 = true;
			const char *b = vm_cstr(data, args[1], &ok2);

			if (!ok || !ok2) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			return (int32_t)strcmp(a, b);
		}
		return 0;
	case SYS_STRCPY:
		if (nargs >= 2) {
			const char *s = vm_cstr(data, args[1], &ok);

			if (!ok) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			int32_t slen = (int32_t)strlen(s) + 1;

			if (!vm_addr_valid(args[0], slen)) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			memcpy(data + args[0], s, (size_t)slen);
			return args[0];
		}
		return 0;
	case SYS_MEMSET:
		if (nargs >= 3) {
			if (args[2] < 0 || (args[2] > 0 && !vm_addr_valid(args[0], args[2]))) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			if (args[2] > 0) {
				memset(data + args[0], args[1] & 0xFF, (size_t)args[2]);
			}
			return args[0];
		}
		return 0;
	case SYS_ITOA:
		if (nargs >= 2) {
			char tmp[16];
			int n = snprintf(tmp, sizeof(tmp), "%d", (int)args[0]);

			if (n < 0 || !vm_addr_valid(args[1], n + 1)) {
				*fault_out = TINYC_FAULT_OOB;
				return 0;
			}
			memcpy(data + args[1], tmp, (size_t)(n + 1));
			return args[1];
		}
		return 0;
	case SYS_MOUSE_X:
	case SYS_MOUSE_Y:
		return -1;
	case SYS_MOUSE_B:
		return 0;
	default:
		return 0;
	}
}

struct vm_frame {
	int32_t ret_pc;
	int32_t caller_fp;
	int32_t caller_top;
};

int zllm_tinyc_exec(const struct zllm_tinyc_insn *code,
		    uint8_t *data_mem,
		    struct zllm_tinyc_meta *meta,
		    int32_t entry_pc,
		    int32_t arg0,
		    bool has_arg0,
		    struct zllm_tinyc_host_env *env,
		    struct zllm_tinyc_run_result *res_out)
{
	struct zllm_tinyc_run_result local_res;
	struct zllm_tinyc_run_result *res = res_out ? res_out : &local_res;

	memset(res, 0, sizeof(*res));
	if (!code || !data_mem || !meta) {
		res->fault = TINYC_FAULT_BADPC;
		(void)snprintf(res->fault_msg, sizeof(res->fault_msg), "Null VM arguments");
		return -EINVAL;
	}
	if (entry_pc < 0 || entry_pc >= meta->code_len) {
		res->fault = TINYC_FAULT_BADPC;
		res->fault_pc = entry_pc;
		(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
			       "Invalid entry PC %d", (int)entry_pc);
		return -EFAULT;
	}

	struct vm_frame frames[ZLLM_TINYC_MAX_CALL_DEPTH];
	uint32_t call_depth = 0U;
	uint32_t sp = 0U;
	int32_t fp = (int32_t)ZLLM_TINYC_DATA_STATIC_MAX;
	int32_t frame_top = (int32_t)ZLLM_TINYC_DATA_STATIC_MAX;
	int32_t pc = entry_pc;
	int32_t ax = 0;

	/* Sentinel return frame so top-level RET exits cleanly. */
	frames[call_depth].ret_pc = -1;
	frames[call_depth].caller_fp = fp;
	frames[call_depth].caller_top = frame_top;
	call_depth++;

	if (has_arg0) {
		g_vm_eval[sp++] = arg0;
	}

	uint32_t steps = 0U;

	while (steps < ZLLM_TINYC_MAX_STEPS) {
		if (pc < 0 || pc >= meta->code_len) {
			res->fault = TINYC_FAULT_BADPC;
			res->fault_pc = pc;
			res->steps_used = steps;
			(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
				       "BADPC at pc=%d", (int)pc);
			return -EFAULT;
		}
		int32_t op = code[pc].op;
		int32_t imm = code[pc].imm;
		int32_t cur_pc = pc++;

		steps++;

		switch (op) {
		case TC_OP_HALT:
			res->ret_val = ax;
			res->steps_used = steps;
			return 0;

		case TC_OP_IMM:
			ax = imm;
			break;

		case TC_OP_LEA_G:
			ax = imm;
			break;

		case TC_OP_LEA_L:
			ax = fp + imm;
			break;

		case TC_OP_PUSH:
			if (sp >= ZLLM_TINYC_MAX_EVAL_DEPTH) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "Eval stack overflow at pc=%d", (int)cur_pc);
				return -EFAULT;
			}
			g_vm_eval[sp++] = ax;
			break;

		case TC_OP_LI:
			if (!vm_addr_valid(ax, 4)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "OOB int load at addr=%d pc=%d", (int)ax, (int)cur_pc);
				return -EFAULT;
			}
			ax = tc_read_i32_le(data_mem, ax);
			break;

		case TC_OP_LC:
			if (!vm_addr_valid(ax, 1)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "OOB char load at addr=%d pc=%d", (int)ax, (int)cur_pc);
				return -EFAULT;
			}
			ax = (int32_t)(int8_t)data_mem[ax];
			break;

		case TC_OP_LBU:
			if (!vm_addr_valid(ax, 1)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "OOB byte load at addr=%d pc=%d", (int)ax, (int)cur_pc);
				return -EFAULT;
			}
			ax = (int32_t)data_mem[ax];
			break;

		case TC_OP_SI: {
			if (sp == 0U) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t addr = g_vm_eval[--sp];

			if (!vm_addr_valid(addr, 4)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "OOB int store at addr=%d pc=%d", (int)addr, (int)cur_pc);
				return -EFAULT;
			}
			tc_write_i32_le(data_mem, addr, ax);
			break;
		}

		case TC_OP_SC: {
			if (sp == 0U) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t addr = g_vm_eval[--sp];

			if (!vm_addr_valid(addr, 1)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "OOB char store at addr=%d pc=%d", (int)addr, (int)cur_pc);
				return -EFAULT;
			}
			data_mem[addr] = (uint8_t)ax;
			break;
		}

		case TC_OP_JMP:
			pc = imm;
			break;

		case TC_OP_JZ:
			if (ax == 0) {
				pc = imm;
			}
			break;

		case TC_OP_JNZ:
			if (ax != 0) {
				pc = imm;
			}
			break;

		case TC_OP_ENT:
			if (imm < 0 ||
			    ((int64_t)frame_top + (int64_t)imm) > (int64_t)ZLLM_TINYC_DATA_TOTAL) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "Local frame overflow at pc=%d", (int)cur_pc);
				return -EFAULT;
			}
			fp = frame_top;
			frame_top += imm;
			break;

		case TC_OP_POP_ARG: {
			if (sp == 0U) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t val = g_vm_eval[--sp];
			int32_t addr = fp + imm;

			if (!vm_addr_valid(addr, 4)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			tc_write_i32_le(data_mem, addr, val);
			break;
		}

		case TC_OP_CALL:
			if (call_depth >= ZLLM_TINYC_MAX_CALL_DEPTH) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "Call stack overflow (>%u) at pc=%d",
					       (unsigned)ZLLM_TINYC_MAX_CALL_DEPTH, (int)cur_pc);
				return -EFAULT;
			}
			frames[call_depth].ret_pc = pc;
			frames[call_depth].caller_fp = fp;
			frames[call_depth].caller_top = frame_top;
			call_depth++;
			pc = imm;
			break;

		case TC_OP_RET:
			if (call_depth == 0U) {
				res->ret_val = ax;
				res->steps_used = steps;
				return 0;
			}
			call_depth--;
			pc = frames[call_depth].ret_pc;
			fp = frames[call_depth].caller_fp;
			frame_top = frames[call_depth].caller_top;
			if (pc < 0) {
				res->ret_val = ax;
				res->steps_used = steps;
				return 0;
			}
			break;

		case TC_OP_SYS: {
			int32_t fn_id = imm & 0xFF;
			int32_t nargs = (imm >> 8) & 0xFF;
			int32_t sargs[8] = { 0 };

			if (nargs < 0 || nargs > 8 || sp < (uint32_t)nargs) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			for (int32_t i = nargs - 1; i >= 0; --i) {
				sargs[i] = g_vm_eval[--sp];
			}
			enum zllm_tinyc_fault sf = TINYC_FAULT_NONE;

			ax = vm_dispatch_sys(fn_id, sargs, nargs, data_mem, meta, env, &sf);
			if (sf != TINYC_FAULT_NONE) {
				res->fault = sf;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
					       "Syscall %d fault (%s) at pc=%d",
					       (int)fn_id, zllm_tinyc_fault_name(sf), (int)cur_pc);
				return -EFAULT;
			}
			break;
		}

		case TC_OP_NEG:
			ax = (ax == INT32_MIN) ? INT32_MIN : -ax;
			break;

		case TC_OP_NOT:
			ax = (ax == 0) ? 1 : 0;
			break;

		case TC_OP_BNOT:
			ax = (int32_t)(~(uint32_t)ax);
			break;

		case TC_OP_PRE_ADD_I:
		case TC_OP_POST_ADD_I: {
			if (!vm_addr_valid(ax, 4)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t oldv = tc_read_i32_le(data_mem, ax);
			int32_t newv = (int32_t)((uint32_t)oldv + (uint32_t)imm);

			tc_write_i32_le(data_mem, ax, newv);
			ax = (op == TC_OP_PRE_ADD_I) ? newv : oldv;
			break;
		}

		case TC_OP_PRE_ADD_C:
		case TC_OP_POST_ADD_C: {
			if (!vm_addr_valid(ax, 1)) {
				res->fault = TINYC_FAULT_OOB;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t oldv = (int32_t)(int8_t)data_mem[ax];
			int32_t newv = (int32_t)(int8_t)((uint8_t)oldv + (uint8_t)imm);

			data_mem[ax] = (uint8_t)newv;
			ax = (op == TC_OP_PRE_ADD_C) ? newv : oldv;
			break;
		}

		default: {
			/* Binary ALU operations */
			if (sp == 0U) {
				res->fault = TINYC_FAULT_STACK;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			int32_t lhs = g_vm_eval[--sp];
			int32_t rhs = ax;

			switch (op) {
			case TC_OP_OR:
				ax = (int32_t)((uint32_t)lhs | (uint32_t)rhs);
				break;
			case TC_OP_XOR:
				ax = (int32_t)((uint32_t)lhs ^ (uint32_t)rhs);
				break;
			case TC_OP_AND:
				ax = (int32_t)((uint32_t)lhs & (uint32_t)rhs);
				break;
			case TC_OP_EQ:
				ax = (lhs == rhs) ? 1 : 0;
				break;
			case TC_OP_NE:
				ax = (lhs != rhs) ? 1 : 0;
				break;
			case TC_OP_LT:
				ax = (lhs < rhs) ? 1 : 0;
				break;
			case TC_OP_GT:
				ax = (lhs > rhs) ? 1 : 0;
				break;
			case TC_OP_LE:
				ax = (lhs <= rhs) ? 1 : 0;
				break;
			case TC_OP_GE:
				ax = (lhs >= rhs) ? 1 : 0;
				break;
			case TC_OP_SHL:
				ax = (int32_t)((uint32_t)lhs << ((uint32_t)rhs & 31U));
				break;
			case TC_OP_SHR:
				ax = (int32_t)((int32_t)lhs >> ((uint32_t)rhs & 31U));
				break;
			case TC_OP_ADD:
				ax = (int32_t)((uint32_t)lhs + (uint32_t)rhs);
				break;
			case TC_OP_SUB:
				ax = (int32_t)((uint32_t)lhs - (uint32_t)rhs);
				break;
			case TC_OP_MUL:
				ax = (int32_t)((uint32_t)lhs * (uint32_t)rhs);
				break;
			case TC_OP_DIV:
				if (rhs == 0 || (lhs == INT32_MIN && rhs == -1)) {
					res->fault = TINYC_FAULT_DIV0;
					res->fault_pc = cur_pc;
					res->steps_used = steps;
					(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
						       "Division by zero at pc=%d", (int)cur_pc);
					return -EFAULT;
				}
				ax = lhs / rhs;
				break;
			case TC_OP_MOD:
				if (rhs == 0 || (lhs == INT32_MIN && rhs == -1)) {
					res->fault = TINYC_FAULT_DIV0;
					res->fault_pc = cur_pc;
					res->steps_used = steps;
					(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
						       "Modulo by zero at pc=%d", (int)cur_pc);
					return -EFAULT;
				}
				ax = lhs % rhs;
				break;
			default:
				res->fault = TINYC_FAULT_BADPC;
				res->fault_pc = cur_pc;
				res->steps_used = steps;
				return -EFAULT;
			}
			break;
		}
		}
	}

	res->fault = TINYC_FAULT_TIMEOUT;
	res->fault_pc = pc;
	res->steps_used = steps;
	(void)snprintf(res->fault_msg, sizeof(res->fault_msg),
		       "Watchdog timeout after %u steps at pc=%d",
		       (unsigned)ZLLM_TINYC_MAX_STEPS, (int)pc);
	return -ETIMEDOUT;
}
