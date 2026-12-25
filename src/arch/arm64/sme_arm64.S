/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * AArch64 SME2 batched prefill kernels for Q8_0 v2 packed weights.
 */

#include <zephyr/toolchain.h>
#include <zephyr/linker/sections.h>

_ASM_FILE_PROLOGUE
	.arch armv9.2-a+sme2

.macro ENABLE_SMEN reg, field
	mrs	\reg, cpacr_el1
	ubfx	\field, \reg, #24, #2
	cmp	\field, #3
	b.eq	99f
	orr	\reg, \reg, #(3 << 24)
	msr	cpacr_el1, \reg
	isb
99:
.endm

GTEXT(sme_enable_arm64)
SECTION_FUNC(TEXT, sme_enable_arm64)
	mrs	x1, id_aa64pfr1_el1
	ubfx	x1, x1, #24, #4
	cmp	x1, #2
	b.lo	.Lsme_unavailable
	mrs	x1, s3_0_c0_c4_5		/* ID_AA64SMFR0_EL1 */
	tbz	x1, #32, .Lsme_unavailable	/* F32F32 required for FP32 ZA accumulators */
	ubfx	x1, x1, #36, #4
	cmp	x1, #15
	b.ne	.Lsme_unavailable
	mrs	x3, daif
	msr	daifset, #3
	ENABLE_SMEN x1, x2
	rdsvl	x1, #1
	msr	daif, x3
	cmp	x1, #64
	cset	w0, eq
	ret
.Lsme_unavailable:
	mov	w0, wzr
	ret
	.size sme_enable_arm64, .-sme_enable_arm64

/* Token scales times one row scale; every 128-bit segment of z\src holds the 4 row scales */
.macro SME_SCALE reg, src, off
	fmul	z\reg\().s, z19.s, z\src\().s[\off]
.endm

.macro SME_ACCUM tile, slice, group, off
	mova	{z20.s-z23.s}, za\tile\()h.s[\slice, 0:3]
	scvtf	{z20.s-z23.s}, {z20.s-z23.s}
	fmla	za.s[\group, \off, vgx4], {z20.s-z23.s}, {z24.s-z27.s}
.endm

.macro SME_REDUCE a, b, c, d
	fadd	z\a\().s, z\a\().s, z\b\().s
	fadd	z\c\().s, z\c\().s, z\d\().s
	fadd	z\a\().s, z\a\().s, z\c\().s
.endm

.macro SME_WRITE_PART group0, group1
	mova	{z0.s-z3.s}, za.s[\group0, 0, vgx4]
	mova	{z4.s-z7.s}, za.s[\group0, 4, vgx4]
	mova	{z8.s-z11.s}, za.s[\group1, 0, vgx4]
	mova	{z12.s-z15.s}, za.s[\group1, 4, vgx4]
	SME_REDUCE 0, 4, 8, 12
	SME_REDUCE 1, 5, 9, 13
	SME_REDUCE 2, 6, 10, 14
	SME_REDUCE 3, 7, 11, 15
	st4w	{z0.s-z3.s}, p0, [x2]
	add	x2, x2, #256
.endm

/*
 * Eight weight rows by up to 16 tokens. Interleave the neighboring four-row
 * SDOT tiles as pairs of rows. ZA0/ZA1 hold integer partials; ZA2/ZA3 retain
 * their four independent FP32 accumulators. Store [pair group][token][4].
 * The caller limits each call to 32 rows to bound the interrupt-masked region.
 */
GTEXT(matmul_q8_0_sme_arm64)
SECTION_FUNC(TEXT, matmul_q8_0_sme_arm64)
	lsr	x7, x3, #7
	cbz	x7, .Lsme_early_ret
	cbz	x4, .Lsme_early_ret
	tst	x4, #7
	b.ne	.Lsme_early_ret
	stp	d8, d9, [sp, #-64]!
	stp	d10, d11, [sp, #16]
	stp	d12, d13, [sp, #32]
	stp	d14, d15, [sp, #48]
	stp	x19, x20, [sp, #-32]!
	stp	x21, x22, [sp, #16]
	mrs	x5, daif
	msr	daifset, #3
	ENABLE_SMEN x6, x7
	smstart
	ptrue	p0.b
	ptrue	pn8.b
	ptrue	p1.b, vl32
	bic	p2.b, p0/z, p0.b, p1.b
	lsr	x7, x3, #7
	add	x22, x3, x3, lsr #4
	lsl	x22, x22, #2
	mov	w8, #2
	mov	w9, #10
	mov	w10, #3
	mov	w11, #11
	mov	w12, wzr
	mov	w13, #4
	mov	w14, #8
	mov	w15, #12

.Lsme_rows:
	zero	{za}
	mov	x6, x1
	mov	x21, x7
	add	x20, x0, x22
.Lsme_quad:
	add	x3, x0, #512
	add	x19, x20, #512
	mov	x16, #4
.Lsme_block:
	zero	{za0.s, za1.s}
	ld1b	{z28.b-z29.b}, pn8/z, [x0]
	ld1b	{z30.b-z31.b}, pn8/z, [x20]
	zip1	z16.d, z28.d, z30.d
	zip1	z17.d, z29.d, z31.d
	zip2	z18.d, z28.d, z30.d
	zip2	z19.d, z29.d, z31.d
	ld1b	{z0.b-z3.b}, pn8/z, [x6]
	ld1b	{z4.b-z7.b}, pn8/z, [x6, #4, mul vl]
	smopa	za0.s, p1/m, p0/m, z16.b, z0.b
	smopa	za1.s, p1/m, p0/m, z18.b, z2.b
	smopa	za0.s, p2/m, p0/m, z16.b, z1.b
	smopa	za1.s, p2/m, p0/m, z18.b, z3.b
	smopa	za0.s, p1/m, p0/m, z17.b, z4.b
	smopa	za1.s, p1/m, p0/m, z19.b, z6.b
	smopa	za0.s, p2/m, p0/m, z17.b, z5.b
	smopa	za1.s, p2/m, p0/m, z19.b, z7.b
	/* Row scales go to z0/z1, free after the SMOPAs, as indexed FMUL needs z0-z7 */
	add	x17, x6, #512
	ld1w	{z19.s}, p0/z, [x17]
	ld1rd	{z0.d}, p0/z, [x3]
	ld1rd	{z1.d}, p0/z, [x19]
	uunpklo	z0.s, z0.h
	uunpklo	z1.s, z1.h
	fcvt	z0.s, p0/m, z0.h
	fcvt	z1.s, p0/m, z1.h
	SME_SCALE 24, 0, 0
	SME_SCALE 25, 0, 1
	SME_SCALE 26, 1, 0
	SME_SCALE 27, 1, 1
	SME_ACCUM 0, w12, w8, 0
	SME_ACCUM 0, w14, w8, 4
	SME_ACCUM 1, w12, w9, 0
	SME_ACCUM 1, w14, w9, 4
	SME_SCALE 24, 0, 2
	SME_SCALE 25, 0, 3
	SME_SCALE 26, 1, 2
	SME_SCALE 27, 1, 3
	SME_ACCUM 0, w13, w10, 0
	SME_ACCUM 0, w15, w10, 4
	SME_ACCUM 1, w13, w11, 0
	SME_ACCUM 1, w15, w11, 4
	add	x6, x6, #576
	add	x0, x0, #128
	add	x20, x20, #128
	add	x3, x3, #8
	add	x19, x19, #8
	subs	x16, x16, #1
	b.ne	.Lsme_block
	add	x0, x0, #32
	add	x20, x20, #32
	subs	x21, x21, #1
	b.ne	.Lsme_quad

	SME_WRITE_PART w8, w9
	SME_WRITE_PART w10, w11
	mov	x0, x20
	subs	x4, x4, #8
	b.ne	.Lsme_rows
	smstop
	ldp	x21, x22, [sp, #16]
	ldp	x19, x20, [sp], #32
	ldp	d14, d15, [sp, #48]
	ldp	d12, d13, [sp, #32]
	ldp	d10, d11, [sp, #16]
	ldp	d8, d9, [sp], #64
	msr	daif, x5
.Lsme_early_ret:
	ret
	.size matmul_q8_0_sme_arm64, .-matmul_q8_0_sme_arm64
