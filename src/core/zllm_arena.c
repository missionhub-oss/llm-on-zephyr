/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_arena.h"

#include <errno.h>
#include <string.h>

#include "rknpu_ops.h"

#ifdef __ZEPHYR__
#include <zephyr/kernel.h>
#endif

struct zllm_arena_state {
	uint8_t                *base;
	size_t                  total_bytes;

	uint8_t                *persist_base;
	size_t                  persist_cap;
	size_t                  persist_used;

	uint8_t                *model_base;
	size_t                  model_cap;
	size_t                  model_used;

	uint8_t                *scratch_base;
	size_t                  scratch_cap;
	size_t                  scratch_used;
	enum zllm_scratch_owner scratch_owner;

	bool                    initialized;
};

static struct zllm_arena_state g_arena;

#ifdef __ZEPHYR__
static K_MUTEX_DEFINE(g_arena_lock);
#endif

#if !defined(CONFIG_LLM_ARENA_PHYS_ADDR) || (CONFIG_LLM_ARENA_PHYS_ADDR == 0) || \
	!defined(CONFIG_LLM_ARENA_MAX_SIZE) || (CONFIG_LLM_ARENA_MAX_SIZE == 0)
#define ZLLM_ARENA_USE_FALLBACK 1
#define ZLLM_ARENA_FALLBACK_BYTES (24U * 1024U * 1024U)
static uint8_t g_arena_fallback_buf[ZLLM_ARENA_FALLBACK_BYTES] __attribute__((aligned(64)));
#else
#define ZLLM_ARENA_USE_FALLBACK 0
#endif

static inline void arena_lock(void)
{
#ifdef __ZEPHYR__
	(void)k_mutex_lock(&g_arena_lock, K_FOREVER);
#endif
}

static inline void arena_unlock(void)
{
#ifdef __ZEPHYR__
	(void)k_mutex_unlock(&g_arena_lock);
#endif
}

static size_t align_up_size(size_t val, size_t align)
{
	return (val + (align - 1U)) & ~(align - 1U);
}

static uintptr_t align_up_ptr(uintptr_t val, size_t align)
{
	return (val + (uintptr_t)(align - 1U)) & ~(uintptr_t)(align - 1U);
}

static size_t align_down_size(size_t val, size_t align)
{
	return val & ~(align - 1U);
}

static bool arena_is_pow2(size_t x)
{
	return x != 0U && (x & (x - 1U)) == 0U;
}

static int arena_setup_locked(void *base, size_t total_size)
{
	if (!base || total_size < 4096U) {
		return -EINVAL;
	}

	uintptr_t raw_start = (uintptr_t)base;
	uintptr_t aligned_start = align_up_ptr(raw_start, ZLLM_ARENA_DEFAULT_ALIGN);
	size_t lead_pad = (size_t)(aligned_start - raw_start);

	if (lead_pad >= total_size) {
		return -EINVAL;
	}

	size_t usable = align_down_size(total_size - lead_pad, ZLLM_ARENA_DEFAULT_ALIGN);

	if (usable < 4096U) {
		return -EINVAL;
	}

	size_t persist_cap;
	size_t scratch_cap;
	size_t model_cap;

	if (usable >= (128ULL * 1024ULL * 1024ULL)) {
		persist_cap = (size_t)ZLLM_ARENA_PERSIST_DEFAULT_BYTES;
		scratch_cap = (size_t)ZLLM_ARENA_SCRATCH_DEFAULT_BYTES;
		model_cap = usable - persist_cap - scratch_cap;
	} else {
		/* Compact test or constrained board fallback: 1/8 persist, 3/8 scratch, 1/2 model. */
		persist_cap = align_down_size(usable / 8U, ZLLM_ARENA_DEFAULT_ALIGN);
		scratch_cap = align_down_size((usable * 3U) / 8U, ZLLM_ARENA_DEFAULT_ALIGN);
		if (persist_cap < 1024U) {
			persist_cap = 1024U;
		}
		if (scratch_cap < 1024U) {
			scratch_cap = 1024U;
		}
		if (persist_cap + scratch_cap >= usable) {
			return -EINVAL;
		}
		model_cap = align_down_size(usable - persist_cap - scratch_cap,
					    ZLLM_ARENA_DEFAULT_ALIGN);
	}

	uint8_t *p = (uint8_t *)aligned_start;

	g_arena.base = p;
	g_arena.total_bytes = model_cap + scratch_cap + persist_cap;

	/* Low -> High: Zone B (MODEL), Zone C (SCRATCH), Zone A (PERSIST at top). */
	g_arena.model_base = p;
	g_arena.model_cap = model_cap;
	g_arena.model_used = 0U;

	g_arena.scratch_base = p + model_cap;
	g_arena.scratch_cap = scratch_cap;
	g_arena.scratch_used = 0U;
	g_arena.scratch_owner = SCRATCH_NONE;

	g_arena.persist_base = p + model_cap + scratch_cap;
	g_arena.persist_cap = persist_cap;
	g_arena.persist_used = 0U;

	g_arena.initialized = true;
	return 0;
}

int zllm_arena_init(void *base, size_t total_size)
{
	arena_lock();
	if (g_arena.initialized) {
		arena_unlock();
		return 0;
	}
	int rc = arena_setup_locked(base, total_size);

	arena_unlock();
	return rc;
}

int zllm_arena_reinit(void *base, size_t total_size)
{
	arena_lock();
	int rc = arena_setup_locked(base, total_size);

	arena_unlock();
	zllm_rknpu_cache_reset();
	return rc;
}

int zllm_arena_init_default(void)
{
	arena_lock();
	if (g_arena.initialized) {
		arena_unlock();
		return 0;
	}

#if !ZLLM_ARENA_USE_FALLBACK
	void *base = (void *)(uintptr_t)CONFIG_LLM_ARENA_PHYS_ADDR;
	size_t size = (size_t)CONFIG_LLM_ARENA_MAX_SIZE;
#else
	void *base = g_arena_fallback_buf;
	size_t size = sizeof(g_arena_fallback_buf);
#endif
	int rc = arena_setup_locked(base, size);

	arena_unlock();
	return rc;
}

static void *arena_alloc_locked(enum zllm_arena_zone zone, size_t bytes, size_t align)
{
	if (!g_arena.initialized) {
#if !ZLLM_ARENA_USE_FALLBACK
		if (arena_setup_locked((void *)(uintptr_t)CONFIG_LLM_ARENA_PHYS_ADDR,
				       (size_t)CONFIG_LLM_ARENA_MAX_SIZE) != 0) {
			return NULL;
		}
#else
		if (arena_setup_locked(g_arena_fallback_buf, sizeof(g_arena_fallback_buf)) != 0) {
			return NULL;
		}
#endif
	}

	if (align < ZLLM_ARENA_DEFAULT_ALIGN) {
		align = ZLLM_ARENA_DEFAULT_ALIGN;
	}
	if (!arena_is_pow2(align)) {
		return NULL;
	}

	uint8_t *zbase = NULL;
	size_t zcap = 0U;
	size_t *zused = NULL;

	switch (zone) {
	case ZLLM_ARENA_PERSIST:
		zbase = g_arena.persist_base;
		zcap = g_arena.persist_cap;
		zused = &g_arena.persist_used;
		break;
	case ZLLM_ARENA_MODEL:
		zbase = g_arena.model_base;
		zcap = g_arena.model_cap;
		zused = &g_arena.model_used;
		break;
	case ZLLM_ARENA_SCRATCH:
		if (g_arena.scratch_owner == SCRATCH_NONE) {
			return NULL;
		}
		zbase = g_arena.scratch_base;
		zcap = g_arena.scratch_cap;
		zused = &g_arena.scratch_used;
		break;
	default:
		return NULL;
	}

	uintptr_t cur = (uintptr_t)zbase + *zused;
	uintptr_t aligned = align_up_ptr(cur, align);
	size_t offset = (size_t)(aligned - (uintptr_t)zbase);
	size_t alloc_bytes = (bytes == 0U) ? ZLLM_ARENA_DEFAULT_ALIGN : bytes;

	if (offset > zcap || alloc_bytes > (zcap - offset)) {
		return NULL;
	}

	*zused = align_up_size(offset + alloc_bytes, ZLLM_ARENA_DEFAULT_ALIGN);
	if (*zused > zcap) {
		*zused = offset + alloc_bytes;
	}
	return (void *)aligned;
}

void *zllm_arena_alloc(enum zllm_arena_zone zone, size_t bytes, size_t align)
{
	arena_lock();
	void *p = arena_alloc_locked(zone, bytes, align);

	arena_unlock();
	return p;
}

void *zllm_arena_zalloc(enum zllm_arena_zone zone, size_t bytes, size_t align)
{
	void *p = zllm_arena_alloc(zone, bytes, align);

	if (p && bytes > 0U) {
		memset(p, 0, bytes);
	}
	return p;
}

void zllm_arena_reset_model(void)
{
	arena_lock();
	if (g_arena.initialized) {
		g_arena.model_used = 0U;
	}
	arena_unlock();
	zllm_rknpu_cache_reset();
}

size_t zllm_arena_model_mark(void)
{
	arena_lock();
	size_t mark = g_arena.initialized ? g_arena.model_used : 0U;

	arena_unlock();
	return mark;
}

void zllm_arena_model_rewind(size_t mark)
{
	arena_lock();
	if (g_arena.initialized && mark <= g_arena.model_used) {
		g_arena.model_used = mark;
	}
	arena_unlock();
	zllm_rknpu_cache_reset();
}

int zllm_arena_scratch_acquire(enum zllm_scratch_owner owner)
{
	if (owner != SCRATCH_INFER && owner != SCRATCH_TRAIN) {
		return -EINVAL;
	}

	if (zllm_arena_init_default() != 0) {
		return -ENOMEM;
	}

	arena_lock();
	if (g_arena.scratch_owner != SCRATCH_NONE && g_arena.scratch_owner != owner) {
		arena_unlock();
		return -EBUSY;
	}
	g_arena.scratch_owner = owner;
	g_arena.scratch_used = 0U;
	arena_unlock();
	return 0;
}

int zllm_arena_scratch_release(enum zllm_scratch_owner owner)
{
	if (owner == SCRATCH_NONE) {
		return -EINVAL;
	}

	arena_lock();
	if (g_arena.scratch_owner != owner) {
		arena_unlock();
		return -EPERM;
	}
	g_arena.scratch_owner = SCRATCH_NONE;
	g_arena.scratch_used = 0U;
	arena_unlock();
	return 0;
}

enum zllm_scratch_owner zllm_arena_scratch_owner(void)
{
	arena_lock();
	enum zllm_scratch_owner owner = g_arena.scratch_owner;

	arena_unlock();
	return owner;
}

void *zllm_arena_scratch_alloc(size_t bytes, size_t align)
{
	return zllm_arena_alloc(ZLLM_ARENA_SCRATCH, bytes, align);
}

void *zllm_arena_scratch_zalloc(size_t bytes, size_t align)
{
	return zllm_arena_zalloc(ZLLM_ARENA_SCRATCH, bytes, align);
}

void zllm_arena_scratch_reset(void)
{
	arena_lock();
	if (g_arena.initialized && g_arena.scratch_owner != SCRATCH_NONE) {
		g_arena.scratch_used = 0U;
	}
	arena_unlock();
}

size_t zllm_arena_scratch_mark(void)
{
	arena_lock();
	size_t mark = g_arena.initialized ? g_arena.scratch_used : 0U;

	arena_unlock();
	return mark;
}

void zllm_arena_scratch_rewind(size_t mark)
{
	arena_lock();
	if (g_arena.initialized && g_arena.scratch_owner != SCRATCH_NONE &&
	    mark <= g_arena.scratch_used) {
		g_arena.scratch_used = mark;
	}
	arena_unlock();
}

void *zllm_arena_zone_base(enum zllm_arena_zone zone)
{
	(void)zllm_arena_init_default();
	arena_lock();
	void *p = NULL;

	switch (zone) {
	case ZLLM_ARENA_PERSIST:
		p = g_arena.persist_base;
		break;
	case ZLLM_ARENA_MODEL:
		p = g_arena.model_base;
		break;
	case ZLLM_ARENA_SCRATCH:
		p = g_arena.scratch_base;
		break;
	default:
		break;
	}
	arena_unlock();
	return p;
}

size_t zllm_arena_zone_capacity(enum zllm_arena_zone zone)
{
	(void)zllm_arena_init_default();
	arena_lock();
	size_t cap = 0U;

	switch (zone) {
	case ZLLM_ARENA_PERSIST:
		cap = g_arena.persist_cap;
		break;
	case ZLLM_ARENA_MODEL:
		cap = g_arena.model_cap;
		break;
	case ZLLM_ARENA_SCRATCH:
		cap = g_arena.scratch_cap;
		break;
	default:
		break;
	}
	arena_unlock();
	return cap;
}

size_t zllm_arena_zone_used(enum zllm_arena_zone zone)
{
	(void)zllm_arena_init_default();
	arena_lock();
	size_t used = 0U;

	switch (zone) {
	case ZLLM_ARENA_PERSIST:
		used = g_arena.persist_used;
		break;
	case ZLLM_ARENA_MODEL:
		used = g_arena.model_used;
		break;
	case ZLLM_ARENA_SCRATCH:
		used = g_arena.scratch_used;
		break;
	default:
		break;
	}
	arena_unlock();
	return used;
}

size_t zllm_arena_zone_remaining(enum zllm_arena_zone zone)
{
	(void)zllm_arena_init_default();
	arena_lock();
	size_t rem = 0U;

	switch (zone) {
	case ZLLM_ARENA_PERSIST:
		rem = g_arena.persist_cap - g_arena.persist_used;
		break;
	case ZLLM_ARENA_MODEL:
		rem = g_arena.model_cap - g_arena.model_used;
		break;
	case ZLLM_ARENA_SCRATCH:
		rem = g_arena.scratch_cap - g_arena.scratch_used;
		break;
	default:
		break;
	}
	arena_unlock();
	return rem;
}

bool zllm_arena_is_dma_safe(const void *ptr, size_t bytes)
{
	if (!ptr) {
		return false;
	}
	uint64_t start = (uint64_t)(uintptr_t)ptr;
	uint64_t end = start + (uint64_t)bytes;

	if (end < start) {
		return false;
	}
	return end <= ZLLM_ARENA_DMA_LIMIT_ADDR;
}

void zllm_arena_get_stats(struct zllm_arena_stats *out)
{
	if (!out) {
		return;
	}
	(void)zllm_arena_init_default();
	arena_lock();
	out->base_addr = (uintptr_t)g_arena.base;
	out->total_bytes = g_arena.total_bytes;
	out->persist_base = (uintptr_t)g_arena.persist_base;
	out->persist_cap = g_arena.persist_cap;
	out->persist_used = g_arena.persist_used;
	out->model_base = (uintptr_t)g_arena.model_base;
	out->model_cap = g_arena.model_cap;
	out->model_used = g_arena.model_used;
	out->scratch_base = (uintptr_t)g_arena.scratch_base;
	out->scratch_cap = g_arena.scratch_cap;
	out->scratch_used = g_arena.scratch_used;
	out->scratch_owner = g_arena.scratch_owner;
	out->initialized = g_arena.initialized;
	out->dma_safe = zllm_arena_is_dma_safe(g_arena.base, g_arena.total_bytes);
	arena_unlock();
}

int zllm_arena_plan_check(size_t model_need, size_t scratch_need)
{
	int rc = zllm_arena_init_default();

	if (rc != 0) {
		return rc;
	}
	arena_lock();
	bool ok = (model_need <= g_arena.model_cap) && (scratch_need <= g_arena.scratch_cap);

	arena_unlock();
	return ok ? 0 : -ENOMEM;
}
