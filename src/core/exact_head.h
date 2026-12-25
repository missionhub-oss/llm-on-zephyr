/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_EXACT_HEAD_H
#define LLM_EXACT_HEAD_H

#include <stdbool.h>

/* Compute bounds after packing W4. */
bool exact_head_prepare(void);

/* Greedy only. On success greedy_token is exact but buf_logits is partial. */
bool exact_head_run(const float *x);
void exact_head_stats(void);

#endif
