/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_ARENA_H
#define ZLLM_ARENA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed zone reservations when total arena >= 128 MiB. */
#define ZLLM_ARENA_PERSIST_DEFAULT_BYTES (16ULL * 1024ULL * 1024ULL)
#define ZLLM_ARENA_SCRATCH_DEFAULT_BYTES (64ULL * 1024ULL * 1024ULL)
#define ZLLM_ARENA_DEFAULT_ALIGN         64U
#define ZLLM_ARENA_DMA_LIMIT_ADDR        0x100000000ULL

enum zllm_arena_zone {
	ZLLM_ARENA_PERSIST = 0, /* Zone A: 16 MiB fixed at top of arena, survives model reload */
	ZLLM_ARENA_MODEL   = 1, /* Zone B: bulk < 4 GiB DMA-safe bump region, reset on reload */
	ZLLM_ARENA_SCRATCH = 2, /* Zone C: 64 MiB below Zone A, mutually exclusive owner */
};

enum zllm_scratch_owner {
	SCRATCH_NONE  = 0,
	SCRATCH_INFER = 1,
	SCRATCH_TRAIN = 2,
};

struct zllm_arena_stats {
	uintptr_t base_addr;
	size_t    total_bytes;

	uintptr_t persist_base;
	size_t    persist_cap;
	size_t    persist_used;

	uintptr_t model_base;
	size_t    model_cap;
	size_t    model_used;

	uintptr_t scratch_base;
	size_t    scratch_cap;
	size_t    scratch_used;
	enum zllm_scratch_owner scratch_owner;

	bool      initialized;
	bool      dma_safe;
};

/*
 * Initialize the 3-zone arena over [base, base + total_size).
 * Layout (low to high):
 *   [Zone B: MODEL (bulk)] [Zone C: SCRATCH (64 MiB)] [Zone A: PERSIST (16 MiB)]
 * If total_size < 128 MiB (e.g., compact test buffer), Zone A and Zone C scale
 * down proportionally so Zone B always retains usable bulk capacity.
 */
int zllm_arena_init(void *base, size_t total_size);

/*
 * Force re-initialization over a new backing region (intended for tests).
 */
int zllm_arena_reinit(void *base, size_t total_size);

/*
 * Safe lazy initializer binding to CONFIG_LLM_ARENA_PHYS_ADDR / MAX_SIZE when
 * available, or to a static fallback buffer otherwise. Safe to call repeatedly.
 */
int zllm_arena_init_default(void);

/*
 * Allocate bytes from a specific zone with power-of-two alignment (min 64 B).
 * For ZLLM_ARENA_SCRATCH, an active scratch owner must be held.
 */
void *zllm_arena_alloc(enum zllm_arena_zone zone, size_t bytes, size_t align);

/* Allocate and zero-initialize memory from a zone. */
void *zllm_arena_zalloc(enum zllm_arena_zone zone, size_t bytes, size_t align);

/* Reset Zone B (MODEL) bump pointer without touching Zone A (PERSIST) or Zone C. */
void zllm_arena_reset_model(void);

/* Save and restore Zone B (MODEL) bump watermark. */
size_t zllm_arena_model_mark(void);
void   zllm_arena_model_rewind(size_t mark);

/*
 * Acquire exclusive ownership of Zone C (SCRATCH) for SCRATCH_INFER or SCRATCH_TRAIN.
 * Resets the scratch bump pointer on acquisition and returns 0 on success, -EBUSY if
 * currently held by a different owner, or -EINVAL for invalid owner.
 */
int zllm_arena_scratch_acquire(enum zllm_scratch_owner owner);

/*
 * Release ownership of Zone C (SCRATCH) held by owner and reset scratch cursor.
 */
int zllm_arena_scratch_release(enum zllm_scratch_owner owner);

/* Query current Zone C owner. */
enum zllm_scratch_owner zllm_arena_scratch_owner(void);

/* Scratch bump helpers (require active scratch owner). */
void  *zllm_arena_scratch_alloc(size_t bytes, size_t align);
void  *zllm_arena_scratch_zalloc(size_t bytes, size_t align);
void   zllm_arena_scratch_reset(void);
size_t zllm_arena_scratch_mark(void);
void   zllm_arena_scratch_rewind(size_t mark);

/* Inspect zone base pointers, capacities, and remaining bytes. */
void  *zllm_arena_zone_base(enum zllm_arena_zone zone);
size_t zllm_arena_zone_capacity(enum zllm_arena_zone zone);
size_t zllm_arena_zone_used(enum zllm_arena_zone zone);
size_t zllm_arena_zone_remaining(enum zllm_arena_zone zone);
void   zllm_arena_get_stats(struct zllm_arena_stats *out);

/* Verify a [ptr, ptr + bytes) span lies completely inside 32-bit DMA space (< 4 GiB). */
bool zllm_arena_is_dma_safe(const void *ptr, size_t bytes);

/* Pre-load budget check for model (Zone B) and scratch (Zone C) requirements. */
int zllm_arena_plan_check(size_t model_need, size_t scratch_need);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_ARENA_H */
