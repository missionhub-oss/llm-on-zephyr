/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 binary telemetry ring definitions.
 * Interoperates with the TLG1 telemetry header format originated by
 * alesha-pro/llm.asm (see NOTICE).
 */

#ifndef ZLLM_TLOG_H
#define ZLLM_TLOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct shell;

/* Binary ring magic: "TLG1" little-endian. */
#define ZLLM_TLOG_MAGIC           0x31474C54U
#define ZLLM_TLOG_VERSION         1U
#define ZLLM_TLOG_STATIC_CAP      128U

/* One-shot ring capacity notice bits returned by zllm_tlog_push(). */
#define ZLLM_TLOG_NOTE_STOP       (1U << 0) /* Full with wrap disabled: events dropped */
#define ZLLM_TLOG_NOTE_OVER       (1U << 1) /* Full with wrap enabled: overwriting oldest */
#define ZLLM_TLOG_NOTE_NEAR       (1U << 2) /* Wrap disabled and remaining slots < headroom */

enum zllm_tlog_event_type {
	ZLLM_TLOG_EVT_BOOT       = 0,
	ZLLM_TLOG_EVT_MODEL_LOAD = 1,
	ZLLM_TLOG_EVT_PREFILL    = 2,
	ZLLM_TLOG_EVT_DECODE     = 3,
	ZLLM_TLOG_EVT_SPEC_STEP  = 4,
	ZLLM_TLOG_EVT_NPU_STAT   = 5,
	ZLLM_TLOG_EVT_FAULT      = 6,
	ZLLM_TLOG_EVT_SURGEON    = 7,
	ZLLM_TLOG_EVT_JEV_ALERT  = 8,
	ZLLM_TLOG_EVT_APP_RUN    = 9,
	ZLLM_TLOG_EVT_COUNT      = 10,
};

/* 32-byte binary wire header placed at the start of the Arena Zone A buffer. */
struct zllm_tlog_header {
	uint32_t magic;
	uint16_t version;
	uint16_t entry_size;
	uint32_t capacity;
	uint32_t head;
	uint64_t total_recorded;
	uint64_t dropped;
};

/* 32-byte fixed-size microsecond telemetry record. */
struct zllm_tlog_entry {
	uint64_t timestamp_us;
	uint32_t seq;
	uint16_t type;
	uint8_t  session_id;
	uint8_t  flags;
	uint32_t arg0;
	uint32_t arg1;
	uint32_t arg2;
	uint32_t arg3;
};

/* Handle wrapping either an Arena Zone A region or the static fallback buffer. */
struct zllm_tlog_ring {
	struct zllm_tlog_header *hdr;
	struct zllm_tlog_entry  *entries;
	uint32_t                 headroom;
	uint8_t                  warned;
	bool                     wrap;
	bool                     external_arena;
	bool                     ready;
};

struct zllm_tlog_stats {
	uint32_t capacity;
	uint32_t kept;
	uint64_t total_recorded;
	uint64_t dropped;
	bool     wrap;
	bool     external_arena;
};

/* Monotonic microsecond clock helper. */
uint64_t zllm_tlog_now_us(void);

/* Human-readable event type name. */
const char *zllm_tlog_event_name(enum zllm_tlog_event_type type);

/* Minimum byte size needed in Arena Zone A to store `capacity` events. */
size_t zllm_tlog_buffer_bytes(uint32_t capacity);

/*
 * Bind a ring handle to a caller-provided Arena Zone A buffer.
 * If `buf == NULL` or `buf_bytes < zllm_tlog_buffer_bytes(1)`, returns -EINVAL.
 */
int zllm_tlog_ring_bind(struct zllm_tlog_ring *ring, void *buf, size_t buf_bytes,
			bool wrap, bool preserve_existing);

/* Push a typed event into a specific ring (returns bitmask of ZLLM_TLOG_NOTE_*). */
uint32_t zllm_tlog_ring_push(struct zllm_tlog_ring *ring,
			     enum zllm_tlog_event_type type,
			     uint8_t session_id, uint8_t flags,
			     uint32_t arg0, uint32_t arg1,
			     uint32_t arg2, uint32_t arg3,
			     uint64_t timestamp_us_override);

uint32_t zllm_tlog_ring_clear(struct zllm_tlog_ring *ring);
void     zllm_tlog_ring_stats(const struct zllm_tlog_ring *ring,
			      struct zllm_tlog_stats *out);

/* Read kept entry `index` (0 = oldest kept, kept - 1 = newest kept). */
bool zllm_tlog_ring_get(const struct zllm_tlog_ring *ring, uint32_t index,
			struct zllm_tlog_entry *out);

/* Export valid "TLG1" header + chronological entries into `dst`. Returns bytes written. */
size_t zllm_tlog_ring_export(const struct zllm_tlog_ring *ring,
			     void *dst, size_t dst_bytes);

/* Global default telemetry ring (auto-uses static fallback until bound to Arena Zone A). */
int  zllm_tlog_init(void *arena_zone_a, size_t arena_bytes, bool wrap);
struct zllm_tlog_ring *zllm_tlog_default(void);
uint32_t zllm_tlog_record(enum zllm_tlog_event_type type,
			  uint8_t session_id, uint8_t flags,
			  uint32_t arg0, uint32_t arg1,
			  uint32_t arg2, uint32_t arg3);
void zllm_tlog_set_wrap(bool wrap);
uint32_t zllm_tlog_clear(void);
void zllm_tlog_get_stats(struct zllm_tlog_stats *out);

/* Shell formatter dumping header and up to max_entries newest records (0 = all). */
int zllm_tlog_dump_ring(const struct zllm_tlog_ring *ring,
			const struct shell *sh, size_t max_entries);
int zllm_tlog_dump(const struct shell *sh, size_t max_entries);

/* Built-in self-test verifying TLG1 binary ring, wrap/stop modes, export, and dump. */
int zllm_tlog_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_TLOG_H */
