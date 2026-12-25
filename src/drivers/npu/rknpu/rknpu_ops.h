/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_RKNPU_OPS_H
#define ZLLM_RKNPU_OPS_H

#include <stdbool.h>
#include <stdint.h>

#include "zllm_ops.h"

bool zllm_rknpu_ops_available(void);
void zllm_rknpu_cache_reset(void);
uint32_t zllm_rknpu_cache_entries(void);
uint64_t zllm_rknpu_cache_hits(void);
uint64_t zllm_rknpu_cache_misses(void);

int zllm_rknpu_linear_exec(const struct zllm_tensor *w,
			   const float *x, uint32_t ldx,
			   float *out, uint32_t ldo,
			   uint32_t m, bool add_residual);

#endif /* ZLLM_RKNPU_OPS_H */
