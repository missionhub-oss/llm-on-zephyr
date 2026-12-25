/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_ops.h"

#include <errno.h>

bool zllm_rknpu_ops_available(void)
{
	return false;
}

void zllm_rknpu_cache_reset(void)
{
}

uint32_t zllm_rknpu_cache_entries(void)
{
	return 0U;
}

uint64_t zllm_rknpu_cache_hits(void)
{
	return 0ULL;
}

uint64_t zllm_rknpu_cache_misses(void)
{
	return 0ULL;
}

int zllm_rknpu_linear_exec(const struct zllm_tensor *w,
			   const float *x, uint32_t ldx,
			   float *out, uint32_t ldo,
			   uint32_t m, bool add_residual)
{
	(void)w;
	(void)x;
	(void)ldx;
	(void)out;
	(void)ldo;
	(void)m;
	(void)add_residual;
	return -ENOTSUP;
}
