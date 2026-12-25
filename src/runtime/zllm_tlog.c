/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_tlog.h"

#include <errno.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __ZEPHYR__
#include <zephyr/kernel.h>
#ifdef CONFIG_SHELL
#include <zephyr/shell/shell.h>
#endif
#endif

_Static_assert(sizeof(struct zllm_tlog_header) == 32U,
	       "zllm_tlog_header wire size must be 32 bytes");
_Static_assert(sizeof(struct zllm_tlog_entry) == 32U,
	       "zllm_tlog_entry wire size must be 32 bytes");

static const char *const g_tlog_event_names[ZLLM_TLOG_EVT_COUNT] = {
	[ZLLM_TLOG_EVT_BOOT]       = "BOOT",
	[ZLLM_TLOG_EVT_MODEL_LOAD] = "MODEL_LOAD",
	[ZLLM_TLOG_EVT_PREFILL]    = "PREFILL",
	[ZLLM_TLOG_EVT_DECODE]     = "DECODE",
	[ZLLM_TLOG_EVT_SPEC_STEP]  = "SPEC_STEP",
	[ZLLM_TLOG_EVT_NPU_STAT]   = "NPU_STAT",
	[ZLLM_TLOG_EVT_FAULT]      = "FAULT",
	[ZLLM_TLOG_EVT_SURGEON]    = "SURGEON",
	[ZLLM_TLOG_EVT_JEV_ALERT]  = "JEV_ALERT",
	[ZLLM_TLOG_EVT_APP_RUN]    = "APP_RUN",
};

/* Static fallback buffer (32 + 128 * 32 = 4128 bytes) in BSS; zero heap. */
static union {
	struct zllm_tlog_header hdr;
	uint8_t bytes[sizeof(struct zllm_tlog_header) +
		      ZLLM_TLOG_STATIC_CAP * sizeof(struct zllm_tlog_entry)];
} g_tlog_static_buf;

static struct zllm_tlog_ring g_tlog_default;
#ifndef __ZEPHYR__
static uint64_t g_tlog_fallback_us;
#endif

uint64_t zllm_tlog_now_us(void)
{
#ifdef __ZEPHYR__
	uint64_t cyc = k_cycle_get_64();
	uint64_t freq = (uint64_t)sys_clock_hw_cycles_per_sec();

	if (freq > 0ULL) {
		uint64_t sec = cyc / freq;
		uint64_t rem = cyc % freq;

		return sec * 1000000ULL + (rem * 1000000ULL) / freq;
	}
	return (uint64_t)k_uptime_get() * 1000ULL;
#else
	g_tlog_fallback_us += 10ULL;
	return g_tlog_fallback_us;
#endif
}

const char *zllm_tlog_event_name(enum zllm_tlog_event_type type)
{
	if ((uint32_t)type >= (uint32_t)ZLLM_TLOG_EVT_COUNT) {
		return "UNKNOWN";
	}
	return g_tlog_event_names[type];
}

size_t zllm_tlog_buffer_bytes(uint32_t capacity)
{
	if (capacity == 0U) {
		return sizeof(struct zllm_tlog_header);
	}
	return sizeof(struct zllm_tlog_header) +
	       (size_t)capacity * sizeof(struct zllm_tlog_entry);
}

int zllm_tlog_ring_bind(struct zllm_tlog_ring *ring, void *buf, size_t buf_bytes,
			bool wrap, bool preserve_existing)
{
	if (!ring || !buf || buf_bytes < zllm_tlog_buffer_bytes(1U)) {
		return -EINVAL;
	}
	if (((uintptr_t)buf & 7U) != 0U) {
		return -EINVAL;
	}

	size_t avail = buf_bytes - sizeof(struct zllm_tlog_header);
	uint32_t cap = (uint32_t)(avail / sizeof(struct zllm_tlog_entry));

	if (cap == 0U) {
		return -EINVAL;
	}

	struct zllm_tlog_header *hdr = (struct zllm_tlog_header *)buf;
	struct zllm_tlog_entry *entries =
		(struct zllm_tlog_entry *)((uint8_t *)buf + sizeof(struct zllm_tlog_header));

	bool valid_existing = preserve_existing &&
			      hdr->magic == ZLLM_TLOG_MAGIC &&
			      hdr->version == ZLLM_TLOG_VERSION &&
			      hdr->entry_size == (uint16_t)sizeof(struct zllm_tlog_entry) &&
			      hdr->capacity > 0U && hdr->capacity <= cap &&
			      hdr->head < hdr->capacity;

	if (!valid_existing) {
		memset(hdr, 0, sizeof(*hdr));
		hdr->magic = ZLLM_TLOG_MAGIC;
		hdr->version = ZLLM_TLOG_VERSION;
		hdr->entry_size = (uint16_t)sizeof(struct zllm_tlog_entry);
		hdr->capacity = cap;
		hdr->head = 0U;
		hdr->total_recorded = 0ULL;
		hdr->dropped = 0ULL;
	}

	ring->hdr = hdr;
	ring->entries = entries;
	ring->headroom = (hdr->capacity >= 8U) ? (hdr->capacity / 8U) : 1U;
	ring->warned = 0U;
	ring->wrap = wrap;
	ring->external_arena = (buf != (void *)g_tlog_static_buf.bytes);
	ring->ready = true;
	return 0;
}

static uint32_t ring_kept_count(const struct zllm_tlog_ring *ring)
{
	if (!ring || !ring->ready || !ring->hdr) {
		return 0U;
	}
	uint64_t total = ring->hdr->total_recorded;
	uint64_t cap = (uint64_t)ring->hdr->capacity;

	return (total < cap) ? (uint32_t)total : (uint32_t)cap;
}

uint32_t zllm_tlog_ring_push(struct zllm_tlog_ring *ring,
			     enum zllm_tlog_event_type type,
			     uint8_t session_id, uint8_t flags,
			     uint32_t arg0, uint32_t arg1,
			     uint32_t arg2, uint32_t arg3,
			     uint64_t timestamp_us_override)
{
	if (!ring || !ring->ready || !ring->hdr || !ring->entries || ring->hdr->capacity == 0U) {
		return 0U;
	}

	struct zllm_tlog_header *hdr = ring->hdr;
	uint32_t notices = 0U;

	if (hdr->total_recorded >= (uint64_t)hdr->capacity) {
		if (!ring->wrap) {
			hdr->dropped++;
			if ((ring->warned & ZLLM_TLOG_NOTE_STOP) == 0U) {
				ring->warned |= ZLLM_TLOG_NOTE_STOP;
				notices |= ZLLM_TLOG_NOTE_STOP;
			}
			return notices;
		}
		if ((ring->warned & ZLLM_TLOG_NOTE_OVER) == 0U) {
			ring->warned |= ZLLM_TLOG_NOTE_OVER;
			notices |= ZLLM_TLOG_NOTE_OVER;
		}
	}

	struct zllm_tlog_entry *slot = &ring->entries[hdr->head];

	slot->timestamp_us = (timestamp_us_override != 0ULL)
			     ? timestamp_us_override
			     : zllm_tlog_now_us();
	slot->seq = (uint32_t)hdr->total_recorded;
	slot->type = (uint16_t)type;
	slot->session_id = session_id;
	slot->flags = flags;
	slot->arg0 = arg0;
	slot->arg1 = arg1;
	slot->arg2 = arg2;
	slot->arg3 = arg3;

	hdr->head++;
	if (hdr->head >= hdr->capacity) {
		hdr->head = 0U;
	}
	hdr->total_recorded++;

	if (!ring->wrap && (ring->warned & ZLLM_TLOG_NOTE_NEAR) == 0U &&
	    hdr->total_recorded < (uint64_t)hdr->capacity) {
		uint64_t left = (uint64_t)hdr->capacity - hdr->total_recorded;
		uint64_t hr = (uint64_t)ring->headroom;
		uint64_t half_cap = (uint64_t)(hdr->capacity / 2U);

		if (hr > half_cap) {
			hr = half_cap;
		}
		if (left <= hr) {
			ring->warned |= ZLLM_TLOG_NOTE_NEAR;
			notices |= ZLLM_TLOG_NOTE_NEAR;
		}
	}
	return notices;
}

uint32_t zllm_tlog_ring_clear(struct zllm_tlog_ring *ring)
{
	if (!ring || !ring->ready || !ring->hdr) {
		return 0U;
	}
	uint32_t kept = ring_kept_count(ring);

	ring->hdr->head = 0U;
	ring->hdr->total_recorded = 0ULL;
	ring->hdr->dropped = 0ULL;
	ring->warned = 0U;
	return kept;
}

void zllm_tlog_ring_stats(const struct zllm_tlog_ring *ring, struct zllm_tlog_stats *out)
{
	if (!out) {
		return;
	}
	memset(out, 0, sizeof(*out));
	if (!ring || !ring->ready || !ring->hdr) {
		return;
	}
	out->capacity = ring->hdr->capacity;
	out->kept = ring_kept_count(ring);
	out->total_recorded = ring->hdr->total_recorded;
	out->dropped = ring->hdr->dropped;
	out->wrap = ring->wrap;
	out->external_arena = ring->external_arena;
}

bool zllm_tlog_ring_get(const struct zllm_tlog_ring *ring, uint32_t index,
			struct zllm_tlog_entry *out)
{
	if (!ring || !ring->ready || !ring->hdr || !ring->entries || !out) {
		return false;
	}
	uint32_t kept = ring_kept_count(ring);

	if (index >= kept) {
		return false;
	}
	uint32_t oldest = (ring->hdr->total_recorded < (uint64_t)ring->hdr->capacity)
			  ? 0U
			  : ring->hdr->head;
	uint32_t pos = oldest + index;

	if (pos >= ring->hdr->capacity) {
		pos -= ring->hdr->capacity;
	}
	*out = ring->entries[pos];
	return true;
}

size_t zllm_tlog_ring_export(const struct zllm_tlog_ring *ring, void *dst, size_t dst_bytes)
{
	if (!ring || !ring->ready || !ring->hdr || !dst ||
	    dst_bytes < sizeof(struct zllm_tlog_header)) {
		return 0U;
	}

	uint32_t kept = ring_kept_count(ring);
	uint32_t max_copy = (uint32_t)((dst_bytes - sizeof(struct zllm_tlog_header)) /
				       sizeof(struct zllm_tlog_entry));
	uint32_t to_copy = (kept < max_copy) ? kept : max_copy;
	uint32_t start_idx = kept - to_copy;

	struct zllm_tlog_header exp_hdr;

	exp_hdr.magic = ZLLM_TLOG_MAGIC;
	exp_hdr.version = ZLLM_TLOG_VERSION;
	exp_hdr.entry_size = (uint16_t)sizeof(struct zllm_tlog_entry);
	exp_hdr.capacity = to_copy;
	exp_hdr.head = 0U;
	exp_hdr.total_recorded = ring->hdr->total_recorded;
	exp_hdr.dropped = ring->hdr->dropped;
	memcpy(dst, &exp_hdr, sizeof(exp_hdr));

	struct zllm_tlog_entry *out_entries =
		(struct zllm_tlog_entry *)((uint8_t *)dst + sizeof(exp_hdr));

	for (uint32_t i = 0U; i < to_copy; ++i) {
		struct zllm_tlog_entry rec;

		if (zllm_tlog_ring_get(ring, start_idx + i, &rec)) {
			out_entries[i] = rec;
		}
	}
	return sizeof(exp_hdr) + (size_t)to_copy * sizeof(struct zllm_tlog_entry);
}

/* ============================================================================
 * Default Global Ring & Shell Formatter
 * ============================================================================ */

static void ensure_default_ready(void)
{
	if (!g_tlog_default.ready) {
		(void)zllm_tlog_ring_bind(&g_tlog_default, g_tlog_static_buf.bytes,
					  sizeof(g_tlog_static_buf.bytes), true, false);
	}
}

int zllm_tlog_init(void *arena_zone_a, size_t arena_bytes, bool wrap)
{
	if (arena_zone_a != NULL && arena_bytes >= zllm_tlog_buffer_bytes(1U)) {
		return zllm_tlog_ring_bind(&g_tlog_default, arena_zone_a, arena_bytes,
					   wrap, true);
	}
	return zllm_tlog_ring_bind(&g_tlog_default, g_tlog_static_buf.bytes,
				   sizeof(g_tlog_static_buf.bytes), wrap, false);
}

struct zllm_tlog_ring *zllm_tlog_default(void)
{
	ensure_default_ready();
	return &g_tlog_default;
}

uint32_t zllm_tlog_record(enum zllm_tlog_event_type type,
			  uint8_t session_id, uint8_t flags,
			  uint32_t arg0, uint32_t arg1,
			  uint32_t arg2, uint32_t arg3)
{
	ensure_default_ready();
	return zllm_tlog_ring_push(&g_tlog_default, type, session_id, flags,
				   arg0, arg1, arg2, arg3, 0ULL);
}

void zllm_tlog_set_wrap(bool wrap)
{
	ensure_default_ready();
	g_tlog_default.wrap = wrap;
}

uint32_t zllm_tlog_clear(void)
{
	ensure_default_ready();
	return zllm_tlog_ring_clear(&g_tlog_default);
}

void zllm_tlog_get_stats(struct zllm_tlog_stats *out)
{
	ensure_default_ready();
	zllm_tlog_ring_stats(&g_tlog_default, out);
}

static void tlog_emit_line(const struct shell *sh, const char *line)
{
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	printf("%s\n", line);
}

int zllm_tlog_dump_ring(const struct zllm_tlog_ring *ring,
			const struct shell *sh, size_t max_entries)
{
	if (!ring || !ring->ready || !ring->hdr) {
		return -EINVAL;
	}

	struct zllm_tlog_stats st;
	char line[160];

	zllm_tlog_ring_stats(ring, &st);
	snprintf(line, sizeof(line),
		 "TLG1 ring (%s): kept=%u/%u recorded=%" PRIu64 " dropped=%" PRIu64 " wrap=%s",
		 st.external_arena ? "arena" : "static",
		 st.kept, st.capacity, st.total_recorded, st.dropped,
		 st.wrap ? "on" : "off");
	tlog_emit_line(sh, line);

	uint32_t show = st.kept;

	if (max_entries > 0U && max_entries < (size_t)show) {
		show = (uint32_t)max_entries;
	}
	uint32_t start = st.kept - show;

	for (uint32_t i = 0U; i < show; ++i) {
		struct zllm_tlog_entry e;

		if (!zllm_tlog_ring_get(ring, start + i, &e)) {
			break;
		}
		snprintf(line, sizeof(line),
			 "  #%-6u t=%" PRIu64 "us %-10s s=%u fl=0x%02x args=[%u,%u,%u,%u]",
			 e.seq, e.timestamp_us,
			 zllm_tlog_event_name((enum zllm_tlog_event_type)e.type),
			 (unsigned int)e.session_id, (unsigned int)e.flags,
			 e.arg0, e.arg1, e.arg2, e.arg3);
		tlog_emit_line(sh, line);
	}
	return 0;
}

int zllm_tlog_dump(const struct shell *sh, size_t max_entries)
{
	ensure_default_ready();
	return zllm_tlog_dump_ring(&g_tlog_default, sh, max_entries);
}

/* ============================================================================
 * Self-Test
 * ============================================================================ */

static union {
	uint64_t align;
	uint8_t  buf[sizeof(struct zllm_tlog_header) + 8U * sizeof(struct zllm_tlog_entry)];
} g_st_tlog_arena;

static union {
	uint64_t align;
	uint8_t  buf[sizeof(struct zllm_tlog_header) + 8U * sizeof(struct zllm_tlog_entry)];
} g_st_tlog_export;

int zllm_tlog_selftest(void)
{
	struct zllm_tlog_ring r;
	struct zllm_tlog_stats st;
	struct zllm_tlog_entry e;

	/* 1. Bind an 8-entry Arena Zone A ring with wrap=true and push all 10 event types. */
	if (zllm_tlog_ring_bind(&r, g_st_tlog_arena.buf, sizeof(g_st_tlog_arena.buf),
				true, false) != 0) {
		return -1;
	}
	if (r.hdr->magic != ZLLM_TLOG_MAGIC || r.hdr->capacity != 8U || !r.external_arena) {
		return -2;
	}

	uint32_t over_notices = 0U;

	for (uint32_t i = 0U; i < (uint32_t)ZLLM_TLOG_EVT_COUNT; ++i) {
		uint32_t note = zllm_tlog_ring_push(&r, (enum zllm_tlog_event_type)i,
						    (uint8_t)(i & 3U), 0xA5U,
						    i * 10U, i * 10U + 1U,
						    i * 10U + 2U, i * 10U + 3U,
						    1000ULL + (uint64_t)i * 50ULL);
		if ((note & ZLLM_TLOG_NOTE_OVER) != 0U) {
			over_notices++;
		}
	}
	/* Pushing 10 into cap 8 wraps twice, raising the one-shot overwrite notice once. */
	if (over_notices != 1U) {
		return -3;
	}

	zllm_tlog_ring_stats(&r, &st);
	if (st.kept != 8U || st.total_recorded != 10ULL || st.dropped != 0ULL) {
		return -4;
	}

	/* Chronological order check: oldest kept must be seq=2 (PREFILL), newest seq=9 (APP_RUN). */
	if (!zllm_tlog_ring_get(&r, 0U, &e) || e.seq != 2U ||
	    e.type != (uint16_t)ZLLM_TLOG_EVT_PREFILL || e.timestamp_us != 1100ULL) {
		return -5;
	}
	if (!zllm_tlog_ring_get(&r, 7U, &e) || e.seq != 9U ||
	    e.type != (uint16_t)ZLLM_TLOG_EVT_APP_RUN || e.arg0 != 90U) {
		return -6;
	}

	/* 2. Re-bind with preserve_existing=true and verify TLG1 state survives. */
	struct zllm_tlog_ring r2;

	if (zllm_tlog_ring_bind(&r2, g_st_tlog_arena.buf, sizeof(g_st_tlog_arena.buf),
				true, true) != 0) {
		return -7;
	}
	if (!zllm_tlog_ring_get(&r2, 0U, &e) || e.seq != 2U) {
		return -8;
	}

	/* 3. Binary export check: magic + chronological entries. */
	size_t exp_bytes = zllm_tlog_ring_export(&r2, g_st_tlog_export.buf,
						 sizeof(g_st_tlog_export.buf));
	if (exp_bytes != zllm_tlog_buffer_bytes(8U)) {
		return -9;
	}
	const struct zllm_tlog_header *eh = (const struct zllm_tlog_header *)g_st_tlog_export.buf;
	const struct zllm_tlog_entry *ee =
		(const struct zllm_tlog_entry *)(g_st_tlog_export.buf + sizeof(*eh));

	if (eh->magic != ZLLM_TLOG_MAGIC || eh->capacity != 8U ||
	    ee[0].seq != 2U || ee[7].seq != 9U) {
		return -10;
	}

	/* 4. Stop-mode drop accounting and clear. */
	if (zllm_tlog_ring_bind(&r, g_st_tlog_arena.buf, sizeof(g_st_tlog_arena.buf),
				false, false) != 0) {
		return -11;
	}
	uint32_t stop_notices = 0U;
	uint32_t near_notices = 0U;

	for (uint32_t i = 0U; i < 11U; ++i) {
		uint32_t note = zllm_tlog_ring_push(&r, ZLLM_TLOG_EVT_DECODE, 0U, 0U,
						    i, 0U, 0U, 0U, 2000ULL + i);
		if ((note & ZLLM_TLOG_NOTE_STOP) != 0U) {
			stop_notices++;
		}
		if ((note & ZLLM_TLOG_NOTE_NEAR) != 0U) {
			near_notices++;
		}
	}
	zllm_tlog_ring_stats(&r, &st);
	if (st.kept != 8U || st.total_recorded != 8ULL || st.dropped != 3ULL ||
	    stop_notices != 1U || near_notices != 1U) {
		return -12;
	}
	if (zllm_tlog_ring_clear(&r) != 8U) {
		return -13;
	}
	zllm_tlog_ring_stats(&r, &st);
	if (st.kept != 0U || st.total_recorded != 0ULL || st.dropped != 0ULL) {
		return -14;
	}

	/* 5. Default static fallback ring smoke test. */
	if (zllm_tlog_init(NULL, 0U, true) != 0) {
		return -15;
	}
	(void)zllm_tlog_clear();
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_BOOT, 0U, 0U, 1U, 2U, 3U, 4U);
	(void)zllm_tlog_record(ZLLM_TLOG_EVT_NPU_STAT, 0U, 0U, 1000U, 7U, 0U, 0U);
	zllm_tlog_get_stats(&st);
	if (st.kept != 2U || st.external_arena) {
		return -16;
	}
	return 0;
}
