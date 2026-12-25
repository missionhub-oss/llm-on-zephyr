/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * AArch64 NEON + DotProd batched verification kernel (8 rows x 4 tokens).
 */

#include <zephyr/toolchain.h>
#include <zephyr/linker/sections.h>

_ASM_FILE_PROLOGUE
	.arch armv8.2-a+dotprod+fp16

/* Four tokens share two adjacent four-row weight tiles. Eight independent
 * integer accumulators cover the SDOT latency on Cortex-A76.
 */
.macro VERIFY_DOT w0, w1, a, b, c, d, lane
	sdot	v8.4s, v\w0\().16b, v\a\().4b[\lane]
	sdot	v9.4s, v\w1\().16b, v\a\().4b[\lane]
	sdot	v10.4s, v\w0\().16b, v\b\().4b[\lane]
	sdot	v11.4s, v\w1\().16b, v\b\().4b[\lane]
	sdot	v12.4s, v\w0\().16b, v\c\().4b[\lane]
	sdot	v13.4s, v\w1\().16b, v\c\().4b[\lane]
	sdot	v14.4s, v\w0\().16b, v\d\().4b[\lane]
	sdot	v15.4s, v\w1\().16b, v\d\().4b[\lane]
.endm

.macro VERIFY_BLOCK b
	ldp	q24, q25, [x8, #(\b * 128)]
	ldp	q26, q27, [x9, #(\b * 128)]
	ldp	q16, q17, [x10, #(\b * 32)]
	ldp	q18, q19, [x11, #(\b * 32)]
	ldp	q20, q21, [x12, #(\b * 32)]
	ldp	q22, q23, [x13, #(\b * 32)]
	movi	v8.4s, #0
	movi	v9.4s, #0
	movi	v10.4s, #0
	movi	v11.4s, #0
	movi	v12.4s, #0
	movi	v13.4s, #0
	movi	v14.4s, #0
	movi	v15.4s, #0
	VERIFY_DOT 24, 26, 16, 18, 20, 22, 0
	ldp	q28, q29, [x8, #(\b * 128 + 32)]
	ldp	q30, q31, [x9, #(\b * 128 + 32)]
	VERIFY_DOT 25, 27, 16, 18, 20, 22, 1
	ldp	q24, q25, [x8, #(\b * 128 + 64)]
	ldp	q26, q27, [x9, #(\b * 128 + 64)]
	VERIFY_DOT 28, 30, 16, 18, 20, 22, 2
	ldr	d28, [x8, #(512 + \b * 8)]
	ldr	d30, [x9, #(512 + \b * 8)]
	VERIFY_DOT 29, 31, 16, 18, 20, 22, 3
	ldr	q16, [x14, #(\b * 16)]
	fcvtl	v28.4s, v28.4h
	fcvtl	v30.4s, v30.4h
	VERIFY_DOT 24, 26, 17, 19, 21, 23, 0
	ldp	q24, q29, [x8, #(\b * 128 + 96)]
	ldp	q26, q31, [x9, #(\b * 128 + 96)]
	fmul	v18.4s, v28.4s, v16.s[0]
	fmul	v20.4s, v30.4s, v16.s[0]
	VERIFY_DOT 25, 27, 17, 19, 21, 23, 1
	fmul	v25.4s, v28.4s, v16.s[1]
	fmul	v27.4s, v30.4s, v16.s[1]
	VERIFY_DOT 24, 26, 17, 19, 21, 23, 2
	fmul	v24.4s, v28.4s, v16.s[2]
	fmul	v26.4s, v30.4s, v16.s[2]
	fmul	v28.4s, v28.4s, v16.s[3]
	fmul	v30.4s, v30.4s, v16.s[3]
	VERIFY_DOT 29, 31, 17, 19, 21, 23, 3
	scvtf	v8.4s, v8.4s
	scvtf	v9.4s, v9.4s
	scvtf	v10.4s, v10.4s
	scvtf	v11.4s, v11.4s
	scvtf	v12.4s, v12.4s
	scvtf	v13.4s, v13.4s
	scvtf	v14.4s, v14.4s
	scvtf	v15.4s, v15.4s
	fmla	v0.4s, v8.4s, v18.4s
	fmla	v1.4s, v9.4s, v20.4s
	fmla	v2.4s, v10.4s, v25.4s
	fmla	v3.4s, v11.4s, v27.4s
	fmla	v4.4s, v12.4s, v24.4s
	fmla	v5.4s, v13.4s, v26.4s
	fmla	v6.4s, v14.4s, v28.4s
	fmla	v7.4s, v15.4s, v30.4s
.endm

/* Same ABI as matmul_q8_0_packed_b4_arm64. K is a multiple of 128,
 * r0 and r1 are four-row aligned. The scale order is [block][token].
 */
GTEXT(verification_b4_arm64)
SECTION_FUNC(TEXT, verification_b4_arm64)
	cmp	x5, x6
	b.hs	.Lverify_ret
	lsr	x15, x4, #7
	cbz	x15, .Lverify_ret
	sub	x17, x6, x5
	tst	x17, #3
	b.ne	.Lverify_ret
	stp	d8, d9, [sp, #-64]!
	stp	d10, d11, [sp, #16]
	stp	d12, d13, [sp, #32]
	stp	d14, d15, [sp, #48]
	add	x16, x4, x4, lsr #4
	madd	x8, x5, x16, x0
	lsl	x16, x16, #2
	add	x3, x3, x5, lsl #2
	lsl	x7, x7, #2
.Lverify_tile:
	sub	x17, x6, x5
	add	x9, x8, x16
	cmp	x17, #8
	csel	x9, x9, x8, hs
	mov	x10, x1
	add	x11, x10, x4
	add	x12, x11, x4
	add	x13, x12, x4
	mov	x14, x2
	lsr	x15, x4, #7
	.irp n,0,1,2,3,4,5,6,7
	movi	v\n\().4s, #0
	.endr
	.p2align 5
.Lverify_quad:
	VERIFY_BLOCK 0
	VERIFY_BLOCK 1
	VERIFY_BLOCK 2
	VERIFY_BLOCK 3
	add	x8, x8, #544
	add	x9, x9, #544
	add	x10, x10, #128
	add	x11, x11, #128
	add	x12, x12, #128
	add	x13, x13, #128
	add	x14, x14, #64
	subs	x15, x15, #1
	b.ne	.Lverify_quad
	add	x10, x3, x7
	add	x11, x10, x7
	add	x12, x11, x7
	cmp	x17, #8
	b.lo	.Lverify_tail
	stp	q0, q1, [x3]
	stp	q2, q3, [x10]
	stp	q4, q5, [x11]
	stp	q6, q7, [x12]
	mov	x8, x9
	add	x3, x3, #32
	add	x5, x5, #8
	cmp	x5, x6
	b.lo	.Lverify_tile
	b	.Lverify_done
.Lverify_tail:
	str	q0, [x3]
	str	q2, [x10]
	str	q4, [x11]
	str	q6, [x12]
.Lverify_done:
	ldp	d14, d15, [sp, #48]
	ldp	d12, d13, [sp, #32]
	ldp	d10, d11, [sp, #16]
	ldp	d8, d9, [sp], #64
.Lverify_ret:
	ret
	.size verification_b4_arm64, .-verification_b4_arm64
