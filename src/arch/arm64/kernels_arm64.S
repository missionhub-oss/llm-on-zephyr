/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hand-tuned AArch64 NEON + DotProd (SDOT) + FP16 (FCVTL) kernels
 * for Qwen3-0.6B .asmbin v2 (per-row split Q8_0 with FP16 block scales).
 */

#include <zephyr/toolchain.h>
#include <zephyr/linker/sections.h>

_ASM_FILE_PROLOGUE
	.arch armv8.2-a+dotprod+fp16

/* ----------------------------------------------------------------------------
 * void quantize_x_q8_0_arm64(const float *x, int8_t *xq, float *xs, uint64_t K)
 * x0 = x, x1 = xq, x2 = xs, x3 = K (multiple of 32)
 * Uses only caller-saved registers (v0-v7, v16-v31).
 * ---------------------------------------------------------------------------- */
GTEXT(quantize_x_q8_0_arm64)
SECTION_FUNC(TEXT, quantize_x_q8_0_arm64)
	lsr	x3, x3, #5			/* nb = K / 32 */
	cbz	x3, .Lqx_done

	adrp	x4, .Lqx_consts
	add	x4, x4, :lo12:.Lqx_consts
	ldr	s24, [x4, #0]			/* 127.0f */
	ldr	s25, [x4, #4]			/* 1.0f / 127.0f */
	movi	v26.16b, #0x81			/* -127 signed int8 */

.Lqx_loop:
	ldp	q0, q1, [x0], #32
	ldp	q2, q3, [x0], #32
	ldp	q4, q5, [x0], #32
	ldp	q6, q7, [x0], #32

	fabs	v16.4s, v0.4s
	fabs	v17.4s, v1.4s
	fabs	v18.4s, v2.4s
	fabs	v19.4s, v3.4s
	fabs	v20.4s, v4.4s
	fabs	v21.4s, v5.4s
	fabs	v22.4s, v6.4s
	fabs	v23.4s, v7.4s

	fmax	v16.4s, v16.4s, v17.4s
	fmax	v18.4s, v18.4s, v19.4s
	fmax	v20.4s, v20.4s, v21.4s
	fmax	v22.4s, v22.4s, v23.4s
	fmax	v16.4s, v16.4s, v18.4s
	fmax	v20.4s, v20.4s, v22.4s
	fmax	v16.4s, v16.4s, v20.4s
	fmaxv	s16, v16.4s			/* max_abs */

	fmul	s17, s16, s25			/* scale = max_abs / 127.0f */
	str	s17, [x2], #4

	fcmp	s16, #0.0
	b.le	.Lqx_zero
	fdiv	s18, s24, s16			/* inv_scale = 127.0f / max_abs */
	b	.Lqx_scale
.Lqx_zero:
	fmov	s18, wzr
.Lqx_scale:
	dup	v18.4s, v18.s[0]

	fmul	v0.4s, v0.4s, v18.4s
	fmul	v1.4s, v1.4s, v18.4s
	fmul	v2.4s, v2.4s, v18.4s
	fmul	v3.4s, v3.4s, v18.4s
	fmul	v4.4s, v4.4s, v18.4s
	fmul	v5.4s, v5.4s, v18.4s
	fmul	v6.4s, v6.4s, v18.4s
	fmul	v7.4s, v7.4s, v18.4s

	/* Round to nearest-even (matches x86 vcvtps2dq & NumPy rint) */
	fcvtns	v0.4s, v0.4s
	fcvtns	v1.4s, v1.4s
	fcvtns	v2.4s, v2.4s
	fcvtns	v3.4s, v3.4s
	fcvtns	v4.4s, v4.4s
	fcvtns	v5.4s, v5.4s
	fcvtns	v6.4s, v6.4s
	fcvtns	v7.4s, v7.4s

	sqxtn	v0.4h, v0.4s
	sqxtn2	v0.8h, v1.4s
	sqxtn	v2.4h, v2.4s
	sqxtn2	v2.8h, v3.4s
	sqxtn	v0.8b, v0.8h
	sqxtn2	v0.16b, v2.8h

	sqxtn	v4.4h, v4.4s
	sqxtn2	v4.8h, v5.4s
	sqxtn	v6.4h, v6.4s
	sqxtn2	v6.8h, v7.4s
	sqxtn	v4.8b, v4.8h
	sqxtn2	v4.16b, v6.8h

	/* Clamp >= -127 */
	smax	v0.16b, v0.16b, v26.16b
	smax	v4.16b, v4.16b, v26.16b

	stp	q0, q4, [x1], #32

	subs	x3, x3, #1
	b.ne	.Lqx_loop

.Lqx_done:
	ret
	.size quantize_x_q8_0_arm64, .-quantize_x_q8_0_arm64

/* ----------------------------------------------------------------------------
 * void dequant_row_q8_0_arm64(const void *row_ptr, float *out, uint64_t K, uint32_t is_fp16)
 * x0 = row_ptr, x1 = out, x2 = K (multiple of 32), w3 = is_fp16
 * ---------------------------------------------------------------------------- */
GTEXT(dequant_row_q8_0_arm64)
SECTION_FUNC(TEXT, dequant_row_q8_0_arm64)
	add	x4, x0, x2			/* scales_ptr = row_ptr + K */
	lsr	x5, x2, #5			/* nb = K / 32 */
	cbz	x5, .Ldq_done

.Ldq_loop:
	cbz	w3, .Ldq_f32
	ldr	h6, [x4], #2
	fcvt	s6, h6
	b	.Ldq_body
.Ldq_f32:
	ldr	s6, [x4], #4
.Ldq_body:
	dup	v6.4s, v6.s[0]
	ldp	q0, q1, [x0], #32

	sxtl	v2.8h, v0.8b
	sxtl2	v3.8h, v0.16b
	sxtl	v4.4s, v2.4h
	sxtl2	v5.4s, v2.8h
	sxtl	v16.4s, v3.4h
	sxtl2	v17.4s, v3.8h
	scvtf	v4.4s, v4.4s
	scvtf	v5.4s, v5.4s
	scvtf	v16.4s, v16.4s
	scvtf	v17.4s, v17.4s
	fmul	v4.4s, v4.4s, v6.4s
	fmul	v5.4s, v5.4s, v6.4s
	fmul	v16.4s, v16.4s, v6.4s
	fmul	v17.4s, v17.4s, v6.4s
	stp	q4, q5, [x1], #32
	stp	q16, q17, [x1], #32

	sxtl	v2.8h, v1.8b
	sxtl2	v3.8h, v1.16b
	sxtl	v4.4s, v2.4h
	sxtl2	v5.4s, v2.8h
	sxtl	v16.4s, v3.4h
	sxtl2	v17.4s, v3.8h
	scvtf	v4.4s, v4.4s
	scvtf	v5.4s, v5.4s
	scvtf	v16.4s, v16.4s
	scvtf	v17.4s, v17.4s
	fmul	v4.4s, v4.4s, v6.4s
	fmul	v5.4s, v5.4s, v6.4s
	fmul	v16.4s, v16.4s, v6.4s
	fmul	v17.4s, v17.4s, v6.4s
	stp	q4, q5, [x1], #32
	stp	q16, q17, [x1], #32

	subs	x5, x5, #1
	b.ne	.Ldq_loop

.Ldq_done:
	ret
	.size dequant_row_q8_0_arm64, .-dequant_row_q8_0_arm64

/* Helper macro: 4 rows x 1 block (32 int8 weights each) using interleaved SDOT */
.macro SDOT_4ROW_1BLK lane
	ldp	q16, q17, [x16], #32
	movi	v4.4s, #0
	movi	v5.4s, #0
	movi	v6.4s, #0
	movi	v7.4s, #0

	ldp	q18, q19, [x8], #32
	ldp	q20, q21, [x9], #32
	ldp	q22, q23, [x10], #32
	ldp	q25, q26, [x11], #32

	/* Issue all 4 first-half SDOTs before second-half to hide pipeline latency */
	sdot	v4.4s, v18.16b, v16.16b
	sdot	v5.4s, v20.16b, v16.16b
	sdot	v6.4s, v22.16b, v16.16b
	sdot	v7.4s, v25.16b, v16.16b

	sdot	v4.4s, v19.16b, v17.16b
	sdot	v5.4s, v21.16b, v17.16b
	sdot	v6.4s, v23.16b, v17.16b
	sdot	v7.4s, v26.16b, v17.16b

	scvtf	v4.4s, v4.4s
	scvtf	v5.4s, v5.4s
	scvtf	v6.4s, v6.4s
	scvtf	v7.4s, v7.4s
	fmla	v0.4s, v4.4s, v28.s[\lane]
	fmla	v1.4s, v5.4s, v29.s[\lane]
	fmla	v2.4s, v6.4s, v30.s[\lane]
	fmla	v3.4s, v7.4s, v31.s[\lane]
.endm

/* Helper macro: 1 row x 1 block (32 int8 weights) using SDOT */
.macro SDOT_1ROW_1BLK lane
	ldp	q16, q17, [x16], #32
	ldp	q18, q19, [x8], #32
	movi	v4.4s, #0
	sdot	v4.4s, v18.16b, v16.16b
	sdot	v4.4s, v19.16b, v17.16b
	scvtf	v4.4s, v4.4s
	fmla	v0.4s, v4.4s, v28.s[\lane]
.endm

/* ----------------------------------------------------------------------------
 * void matmul_q8_0_v2_range_arm64(const void *W, const int8_t *xq,
 *                                 const float *xs, float *out,
 *                                 uint64_t K, uint64_t r0, uint64_t r1)
 * x0 = W, x1 = xq, x2 = xs, x3 = out, x4 = K (multiple of 128), x5 = r0, x6 = r1
 * 4-row unrolled SDOT + FCVTL kernel; uses only caller-saved SIMD regs (v0-v7, v16-v31).
 * ---------------------------------------------------------------------------- */
GTEXT(matmul_q8_0_v2_range_arm64)
SECTION_FUNC(TEXT, matmul_q8_0_v2_range_arm64)
	cmp	x5, x6
	b.hs	.Lmm2_early_ret
	lsr	x8, x4, #7			/* n_quads = K / 128 */
	cbz	x8, .Lmm2_early_ret

	stp	x19, x20, [sp, #-48]!
	stp	x21, x22, [sp, #16]
	stp	x23, x24, [sp, #32]

	add	x7, x4, x4, lsr #4		/* row_stride = K + (K >> 4) */
	madd	x20, x5, x7, x0			/* w_cur = W + r0 * row_stride */
	add	x21, x3, x5, lsl #2		/* out_cur = out + r0 */
	sub	x22, x6, x5			/* rows_left = r1 - r0 */
	mov	x23, x8				/* n_quads = K / 128 */
	lsl	x24, x7, #2			/* stride4 = 4 * row_stride */

	cmp	x22, #4
	b.lo	.Lmm2_tail_check

.Lmm2_row4:
	mov	x8, x20
	add	x9, x8, x7
	add	x10, x9, x7
	add	x11, x10, x7
	add	x12, x8, x4
	add	x13, x9, x4
	add	x14, x10, x4
	add	x15, x11, x4

	movi	v0.4s, #0
	movi	v1.4s, #0
	movi	v2.4s, #0
	movi	v3.4s, #0

	mov	x16, x1
	mov	x17, x2
	mov	x19, x23

.Lmm2_blk4:
	ldr	q24, [x17], #16			/* xs[b..b+3] */
	ldr	d28, [x12], #8
	ldr	d29, [x13], #8
	ldr	d30, [x14], #8
	ldr	d31, [x15], #8
	fcvtl	v28.4s, v28.4h
	fcvtl	v29.4s, v29.4h
	fcvtl	v30.4s, v30.4h
	fcvtl	v31.4s, v31.4h
	fmul	v28.4s, v28.4s, v24.4s
	fmul	v29.4s, v29.4s, v24.4s
	fmul	v30.4s, v30.4s, v24.4s
	fmul	v31.4s, v31.4s, v24.4s

	SDOT_4ROW_1BLK 0
	SDOT_4ROW_1BLK 1
	SDOT_4ROW_1BLK 2
	SDOT_4ROW_1BLK 3

	subs	x19, x19, #1
	b.ne	.Lmm2_blk4

	faddp	v0.4s, v0.4s, v1.4s
	faddp	v2.4s, v2.4s, v3.4s
	faddp	v0.4s, v0.4s, v2.4s
	str	q0, [x21], #16

	add	x20, x20, x24
	sub	x22, x22, #4
	cmp	x22, #4
	b.hs	.Lmm2_row4

.Lmm2_tail_check:
	cbz	x22, .Lmm2_done

.Lmm2_row1:
	mov	x8, x20
	add	x12, x8, x4
	movi	v0.4s, #0
	mov	x16, x1
	mov	x17, x2
	mov	x19, x23

.Lmm2_blk1:
	ldr	q24, [x17], #16
	ldr	d28, [x12], #8
	fcvtl	v28.4s, v28.4h
	fmul	v28.4s, v28.4s, v24.4s

	SDOT_1ROW_1BLK 0
	SDOT_1ROW_1BLK 1
	SDOT_1ROW_1BLK 2
	SDOT_1ROW_1BLK 3

	subs	x19, x19, #1
	b.ne	.Lmm2_blk1

	faddp	v0.4s, v0.4s, v0.4s
	faddp	s0, v0.2s
	str	s0, [x21], #4

	add	x20, x20, x7
	subs	x22, x22, #1
	b.ne	.Lmm2_row1

.Lmm2_done:
	ldp	x23, x24, [sp, #32]
	ldp	x21, x22, [sp, #16]
	ldp	x19, x20, [sp], #48
.Lmm2_early_ret:
	ret
	.size matmul_q8_0_v2_range_arm64, .-matmul_q8_0_v2_range_arm64

/*
 * Packed 4-row tile layout (544 B per 128 columns): four 128 B blocks, each holding
 * eight SDOT operands of 4 rows x 4 int8, followed by 4 blocks x 4 rows FP16 scales.
 * Lanes are rows. Partial j of a block covers columns 4j..4j+3 and 16+4j..19+4j and
 * accumulates into FP32 accumulator v<j>, matching the row-major kernel's FMA order
 * (a single INT32 block sum flips a near-tie token in the Chinese check).
 */
.macro SDOT_PACKED_BLOCK off, lane, scale
	ldp	q16, q17, [x12], #32
	ldp	q18, q19, [x8, #\off]
	ldp	q20, q21, [x8, #(\off + 32)]
	ldp	q22, q23, [x8, #(\off + 64)]
	ldp	q25, q26, [x8, #(\off + 96)]

	movi	v4.4s, #0
	movi	v5.4s, #0
	movi	v6.4s, #0
	movi	v7.4s, #0
	sdot	v4.4s, v18.16b, v16.4b[0]
	sdot	v5.4s, v19.16b, v16.4b[1]
	sdot	v6.4s, v20.16b, v16.4b[2]
	sdot	v7.4s, v21.16b, v16.4b[3]
	sdot	v4.4s, v22.16b, v17.4b[0]
	sdot	v5.4s, v23.16b, v17.4b[1]
	sdot	v6.4s, v25.16b, v17.4b[2]
	sdot	v7.4s, v26.16b, v17.4b[3]

	fmul	v\scale\().4s, v\scale\().4s, v24.s[\lane]
#if defined(CONFIG_LLM_BLOCK_DOT) && defined(CONFIG_LLM_DECODE_EXPERIMENTS)
	/* Use the same rounding order for batched verification and decoding. */
	add	v4.4s, v4.4s, v5.4s
	add	v6.4s, v6.4s, v7.4s
	add	v4.4s, v4.4s, v6.4s
	scvtf	v4.4s, v4.4s
	fmla	v0.4s, v4.4s, v\scale\().4s
#else
	scvtf	v4.4s, v4.4s
	scvtf	v5.4s, v5.4s
	scvtf	v6.4s, v6.4s
	scvtf	v7.4s, v7.4s
	fmla	v0.4s, v4.4s, v\scale\().4s
	fmla	v1.4s, v5.4s, v\scale\().4s
	fmla	v2.4s, v6.4s, v\scale\().4s
	fmla	v3.4s, v7.4s, v\scale\().4s
#endif
.endm

/*
 * void matmul_q8_0_v2_packed_arm64(const void *W, const int8_t *xq, const float *xs,
 *                                  float *out, uint64_t K, uint64_t r0, uint64_t r1)
 * W is the packed copy; r0 and r1 are multiples of 4, K is a multiple of 128.
 */
GTEXT(matmul_q8_0_v2_packed_arm64)
SECTION_FUNC(TEXT, matmul_q8_0_v2_packed_arm64)
	cmp	x5, x6
	b.hs	.Lpacked_ret
	lsr	x9, x4, #7
	cbz	x9, .Lpacked_ret
	add	x7, x4, x4, lsr #4
	madd	x8, x5, x7, x0
	add	x3, x3, x5, lsl #2

.Lpacked_row4:
	movi	v0.4s, #0
	movi	v1.4s, #0
	movi	v2.4s, #0
	movi	v3.4s, #0
	mov	x12, x1
	mov	x13, x2
	mov	x14, x9
.Lpacked_quad:
	ldr	q24, [x13], #16
	ldp	q28, q30, [x8, #512]
	fcvtl2	v29.4s, v28.8h
	fcvtl2	v31.4s, v30.8h
	fcvtl	v28.4s, v28.4h
	fcvtl	v30.4s, v30.4h

	SDOT_PACKED_BLOCK 0, 0, 28
	SDOT_PACKED_BLOCK 128, 1, 29
	SDOT_PACKED_BLOCK 256, 2, 30
	SDOT_PACKED_BLOCK 384, 3, 31
	add	x8, x8, #544
	subs	x14, x14, #1
	b.ne	.Lpacked_quad

	fadd	v0.4s, v0.4s, v1.4s
	fadd	v2.4s, v2.4s, v3.4s
	fadd	v0.4s, v0.4s, v2.4s
	str	q0, [x3], #16
	add	x5, x5, #4
	cmp	x5, x6
	b.lo	.Lpacked_row4
.Lpacked_ret:
	ret
	.size matmul_q8_0_v2_packed_arm64, .-matmul_q8_0_v2_packed_arm64

/*
 * One token of a batched block. The four partials, the scale product and the
 * per-partial FMAs match SDOT_PACKED_BLOCK exactly, so results equal the decode kernel.
 */
.macro B4_TOKEN ptr, tok, a0, a1, a2, a3
	ldp	q24, q25, [\ptr], #32
	movi	v26.4s, #0
	movi	v27.4s, #0
	movi	v28.4s, #0
	movi	v29.4s, #0
	sdot	v26.4s, v16.16b, v24.4b[0]
	sdot	v27.4s, v17.16b, v24.4b[1]
	sdot	v28.4s, v18.16b, v24.4b[2]
	sdot	v29.4s, v19.16b, v24.4b[3]
	sdot	v26.4s, v20.16b, v25.4b[0]
	sdot	v27.4s, v21.16b, v25.4b[1]
	sdot	v28.4s, v22.16b, v25.4b[2]
	sdot	v29.4s, v23.16b, v25.4b[3]
	fmul	v24.4s, v30.4s, v31.s[\tok]
	scvtf	v26.4s, v26.4s
	scvtf	v27.4s, v27.4s
	scvtf	v28.4s, v28.4s
	scvtf	v29.4s, v29.4s
	fmla	v\a0\().4s, v26.4s, v24.4s
	fmla	v\a1\().4s, v27.4s, v24.4s
	fmla	v\a2\().4s, v28.4s, v24.4s
	fmla	v\a3\().4s, v29.4s, v24.4s
.endm

#ifdef CONFIG_LLM_BLOCK_DOT
.macro B4_DOT w, l, a, b, c, d
	sdot	v24.4s, v\w\().16b, v\a\().4b[\l]
	sdot	v25.4s, v\w\().16b, v\b\().4b[\l]
	sdot	v26.4s, v\w\().16b, v\c\().4b[\l]
	sdot	v27.4s, v\w\().16b, v\d\().4b[\l]
.endm
#endif

/* Load a block of four rows once and apply it to four tokens. */
.macro B4_BLOCK b
	ldp	q16, q17, [x8, #(\b * 128)]
	ldp	q18, q19, [x8, #(\b * 128 + 32)]
	ldp	q20, q21, [x8, #(\b * 128 + 64)]
	ldp	q22, q23, [x8, #(\b * 128 + 96)]
	ldr	d30, [x8, #(512 + \b * 8)]
	ldr	q31, [x19], #16
	fcvtl	v30.4s, v30.4h
#ifdef CONFIG_LLM_BLOCK_DOT
	/* Interleave four independent integer dots before applying block scales. */
	ldp	q8, q9, [x12], #32
	ldp	q10, q11, [x13], #32
	ldp	q12, q13, [x14], #32
	ldp	q14, q15, [x15], #32
	movi	v24.4s, #0
	movi	v25.4s, #0
	movi	v26.4s, #0
	movi	v27.4s, #0
	B4_DOT 16, 0, 8, 10, 12, 14
	B4_DOT 17, 1, 8, 10, 12, 14
	B4_DOT 18, 2, 8, 10, 12, 14
	B4_DOT 19, 3, 8, 10, 12, 14
	fmul	v16.4s, v30.4s, v31.s[0]
	fmul	v17.4s, v30.4s, v31.s[1]
	fmul	v18.4s, v30.4s, v31.s[2]
	fmul	v19.4s, v30.4s, v31.s[3]
	B4_DOT 20, 0, 9, 11, 13, 15
	B4_DOT 21, 1, 9, 11, 13, 15
	B4_DOT 22, 2, 9, 11, 13, 15
	B4_DOT 23, 3, 9, 11, 13, 15
	scvtf	v24.4s, v24.4s
	scvtf	v25.4s, v25.4s
	scvtf	v26.4s, v26.4s
	scvtf	v27.4s, v27.4s
	fmla	v0.4s, v24.4s, v16.4s
	fmla	v1.4s, v25.4s, v17.4s
	fmla	v2.4s, v26.4s, v18.4s
	fmla	v3.4s, v27.4s, v19.4s
#else
	B4_TOKEN x12, 0, 0, 1, 2, 3
	B4_TOKEN x13, 1, 4, 5, 6, 7
	B4_TOKEN x14, 2, 8, 9, 10, 11
	B4_TOKEN x15, 3, 12, 13, 14, 15
#endif
.endm

/*
 * xq holds token t at xq + t * K, xs4 holds [block][4] scales,
 * and token t writes out + t * ldo.
 */
GTEXT(matmul_q8_0_packed_b4_arm64)
SECTION_FUNC(TEXT, matmul_q8_0_packed_b4_arm64)
	cmp	x5, x6
	b.hs	.Lb4_ret
	lsr	x10, x4, #7
	cbz	x10, .Lb4_ret
	stp	d8, d9, [sp, #-80]!
	stp	d10, d11, [sp, #16]
	stp	d12, d13, [sp, #32]
	stp	d14, d15, [sp, #48]
	stp	x19, x20, [sp, #64]
	add	x9, x4, x4, lsr #4
	madd	x8, x5, x9, x0
	add	x3, x3, x5, lsl #2
	lsl	x7, x7, #2
	add	x16, x1, x4
	add	x17, x16, x4
	add	x11, x17, x4
.Lb4_tile:
#ifdef CONFIG_LLM_BLOCK_DOT
	.irp	a,0,1,2,3
#else
	.irp	a,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
#endif
	movi	v\a\().4s, #0
	.endr
	mov	x12, x1
	mov	x13, x16
	mov	x14, x17
	mov	x15, x11
	mov	x19, x2
	mov	x20, x10
.Lb4_quad:
	B4_BLOCK 0
	B4_BLOCK 1
	B4_BLOCK 2
	B4_BLOCK 3
	add	x8, x8, #544
	subs	x20, x20, #1
	b.ne	.Lb4_quad

#ifdef CONFIG_LLM_BLOCK_DOT
	str	q0, [x3]
	add	x12, x3, x7
	str	q1, [x12]
	add	x12, x12, x7
	str	q2, [x12]
	str	q3, [x12, x7]
#else
	fadd	v0.4s, v0.4s, v1.4s
	fadd	v2.4s, v2.4s, v3.4s
	fadd	v4.4s, v4.4s, v5.4s
	fadd	v6.4s, v6.4s, v7.4s
	fadd	v8.4s, v8.4s, v9.4s
	fadd	v10.4s, v10.4s, v11.4s
	fadd	v12.4s, v12.4s, v13.4s
	fadd	v14.4s, v14.4s, v15.4s
	fadd	v0.4s, v0.4s, v2.4s
	fadd	v4.4s, v4.4s, v6.4s
	fadd	v8.4s, v8.4s, v10.4s
	fadd	v12.4s, v12.4s, v14.4s
	str	q0, [x3]
	add	x19, x3, x7
	str	q4, [x19]
	add	x19, x19, x7
	str	q8, [x19]
	add	x19, x19, x7
	str	q12, [x19]
#endif
	add	x3, x3, #16
	add	x5, x5, #4
	cmp	x5, x6
	b.lo	.Lb4_tile
	ldp	x19, x20, [sp, #64]
	ldp	d14, d15, [sp, #48]
	ldp	d12, d13, [sp, #32]
	ldp	d10, d11, [sp, #16]
	ldp	d8, d9, [sp], #80
.Lb4_ret:
	ret
	.size matmul_q8_0_packed_b4_arm64, .-matmul_q8_0_packed_b4_arm64

/* ----------------------------------------------------------------------------
 * void matmul_q8_0_v1_range_arm64(const void *W, const int8_t *xq,
 *                                 const float *xs, float *out,
 *                                 uint64_t K, uint64_t r0, uint64_t r1)
 * Legacy v1 FP32 scales support.
 * ---------------------------------------------------------------------------- */
GTEXT(matmul_q8_0_v1_range_arm64)
SECTION_FUNC(TEXT, matmul_q8_0_v1_range_arm64)
	cmp	x5, x6
	b.hs	.Lmm1_early_ret
	lsr	x8, x4, #7
	cbz	x8, .Lmm1_early_ret

	stp	x19, x20, [sp, #-48]!
	stp	x21, x22, [sp, #16]
	stp	x23, x24, [sp, #32]

	add	x7, x4, x4, lsr #3		/* row_stride = K + (K >> 3) */
	madd	x20, x5, x7, x0
	add	x21, x3, x5, lsl #2
	sub	x22, x6, x5
	mov	x23, x8
	lsl	x24, x7, #2

	cmp	x22, #4
	b.lo	.Lmm1_tail_check

.Lmm1_row4:
	mov	x8, x20
	add	x9, x8, x7
	add	x10, x9, x7
	add	x11, x10, x7
	add	x12, x8, x4
	add	x13, x9, x4
	add	x14, x10, x4
	add	x15, x11, x4

	movi	v0.4s, #0
	movi	v1.4s, #0
	movi	v2.4s, #0
	movi	v3.4s, #0

	mov	x16, x1
	mov	x17, x2
	mov	x19, x23

.Lmm1_blk4:
	ldr	q24, [x17], #16
	ldr	q28, [x12], #16
	ldr	q29, [x13], #16
	ldr	q30, [x14], #16
	ldr	q31, [x15], #16
	fmul	v28.4s, v28.4s, v24.4s
	fmul	v29.4s, v29.4s, v24.4s
	fmul	v30.4s, v30.4s, v24.4s
	fmul	v31.4s, v31.4s, v24.4s

	SDOT_4ROW_1BLK 0
	SDOT_4ROW_1BLK 1
	SDOT_4ROW_1BLK 2
	SDOT_4ROW_1BLK 3

	subs	x19, x19, #1
	b.ne	.Lmm1_blk4

	faddp	v0.4s, v0.4s, v1.4s
	faddp	v2.4s, v2.4s, v3.4s
	faddp	v0.4s, v0.4s, v2.4s
	str	q0, [x21], #16

	add	x20, x20, x24
	sub	x22, x22, #4
	cmp	x22, #4
	b.hs	.Lmm1_row4

.Lmm1_tail_check:
	cbz	x22, .Lmm1_done

.Lmm1_row1:
	mov	x8, x20
	add	x12, x8, x4
	movi	v0.4s, #0
	mov	x16, x1
	mov	x17, x2
	mov	x19, x23

.Lmm1_blk1:
	ldr	q24, [x17], #16
	ldr	q28, [x12], #16
	fmul	v28.4s, v28.4s, v24.4s

	SDOT_1ROW_1BLK 0
	SDOT_1ROW_1BLK 1
	SDOT_1ROW_1BLK 2
	SDOT_1ROW_1BLK 3

	subs	x19, x19, #1
	b.ne	.Lmm1_blk1

	faddp	v0.4s, v0.4s, v0.4s
	faddp	s0, v0.2s
	str	s0, [x21], #4

	add	x20, x20, x7
	subs	x22, x22, #1
	b.ne	.Lmm1_row1

.Lmm1_done:
	ldp	x23, x24, [sp, #32]
	ldp	x21, x22, [sp, #16]
	ldp	x19, x20, [sp], #48
.Lmm1_early_ret:
	ret
	.size matmul_q8_0_v1_range_arm64, .-matmul_q8_0_v1_range_arm64

/* ----------------------------------------------------------------------------
 * float dot_f32_arm64(const float *a, const float *b, uint64_t n)
 * n is multiple of 16 (head_dim = 128)
 * ---------------------------------------------------------------------------- */
GTEXT(dot_f32_arm64)
SECTION_FUNC(TEXT, dot_f32_arm64)
	movi	v0.4s, #0
	movi	v1.4s, #0
	movi	v2.4s, #0
	movi	v3.4s, #0
	lsr	x3, x2, #4
	cbz	x3, .Ldot_red
.Ldot_lp:
	ldp	q4, q5, [x0], #32
	ldp	q6, q7, [x1], #32
	fmla	v0.4s, v4.4s, v6.4s
	fmla	v1.4s, v5.4s, v7.4s
	ldp	q16, q17, [x0], #32
	ldp	q18, q19, [x1], #32
	fmla	v2.4s, v16.4s, v18.4s
	fmla	v3.4s, v17.4s, v19.4s
	subs	x3, x3, #1
	b.ne	.Ldot_lp
.Ldot_red:
	fadd	v0.4s, v0.4s, v1.4s
	fadd	v2.4s, v2.4s, v3.4s
	fadd	v0.4s, v0.4s, v2.4s
	faddp	v0.4s, v0.4s, v0.4s
	faddp	s0, v0.2s
	ret
	.size dot_f32_arm64, .-dot_f32_arm64

/* ----------------------------------------------------------------------------
 * void saxpy_f32_arm64(float *dst, const float *src, uint64_t n, float alpha)
 * x0 = dst, x1 = src, x2 = n (multiple of 16), s0 = alpha
 * ---------------------------------------------------------------------------- */
GTEXT(saxpy_f32_arm64)
SECTION_FUNC(TEXT, saxpy_f32_arm64)
	dup	v7.4s, v0.s[0]
	lsr	x3, x2, #4
	cbz	x3, .Lsax_done
.Lsax_lp:
	ldp	q1, q2, [x0]
	ldp	q3, q4, [x1], #32
	fmla	v1.4s, v3.4s, v7.4s
	fmla	v2.4s, v4.4s, v7.4s
	stp	q1, q2, [x0], #32

	ldp	q1, q2, [x0]
	ldp	q3, q4, [x1], #32
	fmla	v1.4s, v3.4s, v7.4s
	fmla	v2.4s, v4.4s, v7.4s
	stp	q1, q2, [x0], #32

	subs	x3, x3, #1
	b.ne	.Lsax_lp
.Lsax_done:
	ret
	.size saxpy_f32_arm64, .-saxpy_f32_arm64

/* Accumulate consecutive values in registers, preserving each lane's FMA order. */
.macro ATTN_ACCUM off, a, b
	ldp	q25, q26, [x5, #\off]
	fmla	v\a\().4s, v25.4s, v24.s[0]
	fmla	v\b\().4s, v26.4s, v24.s[0]
.endm

GTEXT(attention_values_128_arm64)
SECTION_FUNC(TEXT, attention_values_128_arm64)
	cbz	x3, .Lattn_zero
	add	x4, x0, #512
.Lattn_slice:
	movi	v0.4s, #0
	movi	v1.4s, #0
	movi	v2.4s, #0
	movi	v3.4s, #0
	movi	v4.4s, #0
	movi	v5.4s, #0
	movi	v6.4s, #0
	movi	v7.4s, #0
	movi	v16.4s, #0
	movi	v17.4s, #0
	movi	v18.4s, #0
	movi	v19.4s, #0
	movi	v20.4s, #0
	movi	v21.4s, #0
	movi	v22.4s, #0
	movi	v23.4s, #0
	mov	x5, x1
	mov	x6, x2
	mov	x7, x3

.Lattn_value:
	ldr	s24, [x6], #4
	ATTN_ACCUM 0, 0, 1
	ATTN_ACCUM 32, 2, 3
	ATTN_ACCUM 64, 4, 5
	ATTN_ACCUM 96, 6, 7
	ATTN_ACCUM 128, 16, 17
	ATTN_ACCUM 160, 18, 19
	ATTN_ACCUM 192, 20, 21
	ATTN_ACCUM 224, 22, 23
	add	x5, x5, #512
	subs	x7, x7, #1
	b.ne	.Lattn_value

	stp	q0, q1, [x0, #0]
	stp	q2, q3, [x0, #32]
	stp	q4, q5, [x0, #64]
	stp	q6, q7, [x0, #96]
	stp	q16, q17, [x0, #128]
	stp	q18, q19, [x0, #160]
	stp	q20, q21, [x0, #192]
	stp	q22, q23, [x0, #224]
	add	x0, x0, #256
	add	x1, x1, #256
	cmp	x0, x4
	b.lo	.Lattn_slice
	ret
.Lattn_zero:
	movi	v0.4s, #0
	mov	x5, #512
.Lattn_zlp:
	stp	q0, q0, [x0], #32
	subs	x5, x5, #32
	b.ne	.Lattn_zlp
	ret
	.size attention_values_128_arm64, .-attention_values_128_arm64

/* ----------------------------------------------------------------------------
 * void vec_add_arm64(float *dst, const float *src, uint64_t n)
 * ---------------------------------------------------------------------------- */
GTEXT(vec_add_arm64)
SECTION_FUNC(TEXT, vec_add_arm64)
	lsr	x3, x2, #4
	cbz	x3, .Lva_done
.Lva_lp:
	ldp	q0, q1, [x0]
	ldp	q2, q3, [x1], #32
	fadd	v0.4s, v0.4s, v2.4s
	fadd	v1.4s, v1.4s, v3.4s
	stp	q0, q1, [x0], #32

	ldp	q0, q1, [x0]
	ldp	q2, q3, [x1], #32
	fadd	v0.4s, v0.4s, v2.4s
	fadd	v1.4s, v1.4s, v3.4s
	stp	q0, q1, [x0], #32

	subs	x3, x3, #1
	b.ne	.Lva_lp
.Lva_done:
	ret
	.size vec_add_arm64, .-vec_add_arm64

.macro RMSNORM_REDUCE_APPLY lbl_apply, lbl_done
	fadd	v1.4s, v1.4s, v2.4s
	faddp	v1.4s, v1.4s, v1.4s
	faddp	s1, v1.2s			/* sum_sq */

	ucvtf	s2, x3				/* (float)n */
	fdiv	s1, s1, s2			/* mean_sq */
	fadd	s1, s1, s0			/* mean_sq + eps */
	fsqrt	s1, s1
	fmov	s3, #1.0
	fdiv	s1, s3, s1			/* inv_rms */
	dup	v7.4s, v1.s[0]

	lsr	x5, x3, #4
\lbl_apply:
	ldp	q1, q2, [x1], #32
	ldp	q3, q4, [x2], #32
	fmul	v1.4s, v1.4s, v7.4s
	fmul	v2.4s, v2.4s, v7.4s
	fmul	v1.4s, v1.4s, v3.4s
	fmul	v2.4s, v2.4s, v4.4s
	stp	q1, q2, [x0], #32

	ldp	q1, q2, [x1], #32
	ldp	q3, q4, [x2], #32
	fmul	v1.4s, v1.4s, v7.4s
	fmul	v2.4s, v2.4s, v7.4s
	fmul	v1.4s, v1.4s, v3.4s
	fmul	v2.4s, v2.4s, v4.4s
	stp	q1, q2, [x0], #32

	subs	x5, x5, #1
	b.ne	\lbl_apply
\lbl_done:
	ret
.endm

GTEXT(rmsnorm_add_arm64)
SECTION_FUNC(TEXT, rmsnorm_add_arm64)
	movi	v1.4s, #0
	movi	v2.4s, #0
	mov	x6, x1
	lsr	x5, x3, #4
	cbz	x5, .Lrms_add_done
.Lrms_add_sum:
	ldp	q3, q4, [x6]
	ldp	q5, q6, [x4], #32
	fadd	v3.4s, v3.4s, v5.4s
	fadd	v4.4s, v4.4s, v6.4s
	stp	q3, q4, [x6], #32
	fmla	v1.4s, v3.4s, v3.4s
	fmla	v2.4s, v4.4s, v4.4s
	ldp	q3, q4, [x6]
	ldp	q5, q6, [x4], #32
	fadd	v3.4s, v3.4s, v5.4s
	fadd	v4.4s, v4.4s, v6.4s
	stp	q3, q4, [x6], #32
	fmla	v1.4s, v3.4s, v3.4s
	fmla	v2.4s, v4.4s, v4.4s
	subs	x5, x5, #1
	b.ne	.Lrms_add_sum
	RMSNORM_REDUCE_APPLY .Lrms_add_apply, .Lrms_add_done
	.size rmsnorm_add_arm64, .-rmsnorm_add_arm64

/* ----------------------------------------------------------------------------
 * void rmsnorm_arm64(float *out, const float *x, const float *w, uint64_t n, float eps)
 * x0 = out, x1 = x, x2 = w, x3 = n (multiple of 16), s0 = eps
 * ---------------------------------------------------------------------------- */
GTEXT(rmsnorm_arm64)
SECTION_FUNC(TEXT, rmsnorm_arm64)
	movi	v1.4s, #0
	movi	v2.4s, #0
	mov	x4, x1
	lsr	x5, x3, #4
	cbz	x5, .Lrms_done
.Lrms_sum:
	ldp	q3, q4, [x4], #32
	fmla	v1.4s, v3.4s, v3.4s
	fmla	v2.4s, v4.4s, v4.4s
	ldp	q5, q6, [x4], #32
	fmla	v1.4s, v5.4s, v5.4s
	fmla	v2.4s, v6.4s, v6.4s
	subs	x5, x5, #1
	b.ne	.Lrms_sum
	RMSNORM_REDUCE_APPLY .Lrms_apply, .Lrms_done
	.size rmsnorm_arm64, .-rmsnorm_arm64

	.section .rodata.quantize_x_q8_0_arm64, "a", %progbits
	.p2align 4
.Lqx_consts:
	.float 127.0
	.float 0.007874015748031496		/* 1.0f / 127.0f */
