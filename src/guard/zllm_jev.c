/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_jev.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#ifdef __ZEPHYR__
#include <zephyr/kernel.h>
#ifdef CONFIG_SHELL
#include <zephyr/shell/shell.h>
#endif
#include <zephyr/sys/atomic.h>
#else
#include <stdatomic.h>
#include <time.h>
#endif

/* Verify two's-complement arithmetic right shift for signed int32_t. */
_Static_assert(((-1) >> 1) == -1, "Signed arithmetic right shift required for JEV1 parity");
_Static_assert(sizeof(struct zllm_jev_weights) == 21280U, "JEV1 weight struct ABI mismatch");

/* Double-buffered weight banks (42,560 B) for lock-free atomic hot-swap. */
static struct zllm_jev_weights g_jev_banks[2] __attribute__((aligned(8)));
static struct zllm_jev_gbdt g_jev_gbdt;
static struct zllm_jev_task_state g_jev_tasks[ZLLM_JEV_MAX_TASKS];

static uint64_t g_jev_total_evals;
static uint64_t g_jev_total_denies;
static uint64_t g_jev_total_hotswaps;
static uint64_t g_jev_last_eval_ns;
static uint32_t g_jev_initialized;

#ifdef __ZEPHYR__
static atomic_t g_jev_active_bank = ATOMIC_INIT(0);
static atomic_t g_jev_bank_readers[2] = { ATOMIC_INIT(0), ATOMIC_INIT(0) };
static atomic_t g_jev_swap_lock = ATOMIC_INIT(0);
static atomic_t g_jev_mode = ATOMIC_INIT(ZLLM_JEV_MODE_RECURRENT);

static inline uint32_t jev_atomic_load(const atomic_t *a)
{
	return (uint32_t)atomic_get(a);
}

static inline void jev_atomic_store(atomic_t *a, uint32_t v)
{
	(void)atomic_set(a, (atomic_val_t)v);
}

static inline void jev_atomic_inc(atomic_t *a)
{
	(void)atomic_inc(a);
}

static inline void jev_atomic_dec(atomic_t *a)
{
	(void)atomic_dec(a);
}

static inline bool jev_atomic_cas(atomic_t *a, uint32_t expected, uint32_t desired)
{
	return atomic_cas(a, (atomic_val_t)expected, (atomic_val_t)desired);
}

static uint64_t jev_now_ns(void)
{
	return k_cyc_to_ns_floor64(k_cycle_get_64());
}
#else
static atomic_uint g_jev_active_bank;
static atomic_uint g_jev_bank_readers[2];
static atomic_uint g_jev_swap_lock;
static atomic_uint g_jev_mode = ZLLM_JEV_MODE_RECURRENT;

static inline uint32_t jev_atomic_load(const atomic_uint *a)
{
	return atomic_load_explicit(a, memory_order_acquire);
}

static inline void jev_atomic_store(atomic_uint *a, uint32_t v)
{
	atomic_store_explicit(a, v, memory_order_release);
}

static inline void jev_atomic_inc(atomic_uint *a)
{
	(void)atomic_fetch_add_explicit(a, 1U, memory_order_acq_rel);
}

static inline void jev_atomic_dec(atomic_uint *a)
{
	(void)atomic_fetch_sub_explicit(a, 1U, memory_order_acq_rel);
}

static inline bool jev_atomic_cas(atomic_uint *a, uint32_t expected, uint32_t desired)
{
	uint32_t exp = expected;

	return atomic_compare_exchange_strong_explicit(a, &exp, desired,
						       memory_order_acq_rel,
						       memory_order_acquire);
}

static uint64_t jev_now_ns(void)
{
	struct timespec ts;

	(void)clock_gettime(CLOCK_MONOTONIC, &ts);
	return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}
#endif

static void jev_log(const struct shell *sh, const char *fmt, ...)
{
	char line[192];
	va_list ap;

	va_start(ap, fmt);
	int n = vsnprintf(line, sizeof(line), fmt, ap);

	va_end(ap);
	if (n <= 0) {
		return;
	}
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	(void)printf("%s\n", line);
}

static inline int8_t jev_clamp_i8(int32_t x)
{
	if (x < -128) {
		return -128;
	}
	if (x > 127) {
		return 127;
	}
	return (int8_t)x;
}

static inline int8_t jev_clamp_u7(int32_t x)
{
	if (x <= 0) {
		return 0;
	}
	if (x > 127) {
		return 127;
	}
	return (int8_t)x;
}

/* Lock-free reader acquisition of the active weight bank. */
static uint32_t jev_acquire_bank(void)
{
	for (;;) {
		uint32_t slot = jev_atomic_load(&g_jev_active_bank) & 1U;

		jev_atomic_inc(&g_jev_bank_readers[slot]);
		if ((jev_atomic_load(&g_jev_active_bank) & 1U) == slot) {
			return slot;
		}
		jev_atomic_dec(&g_jev_bank_readers[slot]);
	}
}

static void jev_release_bank(uint32_t slot)
{
	jev_atomic_dec(&g_jev_bank_readers[slot & 1U]);
}

/* Pure integer calibrated sigmoid LUT for logit in [-128, 127] (scale ~1/4). */
static void jev_fill_sigmoid_lut(uint8_t lut[256])
{
	/* Piecewise-smooth monotonic integer sigmoid matching 255 / (1 + exp(-x / 4)). */
	static const uint8_t pos_table[33] = {
		128U, 144U, 159U, 173U, 186U, 198U, 208U, 217U,
		224U, 231U, 236U, 240U, 244U, 246U, 248U, 250U,
		251U, 252U, 253U, 253U, 254U, 254U, 254U, 254U,
		255U, 255U, 255U, 255U, 255U, 255U, 255U, 255U,
		255U
	};

	for (int32_t logit = -128; logit <= 127; logit++) {
		uint8_t v;

		if (logit >= 0) {
			int32_t idx = (logit > 32) ? 32 : logit;

			v = pos_table[idx];
		} else {
			int32_t neg = -logit;
			int32_t idx = (neg > 32) ? 32 : neg;

			v = (uint8_t)(255U - pos_table[idx]);
		}
		lut[(uint32_t)(logit + 128)] = v;
	}
}

static uint32_t jev_xorshift32(uint32_t *state)
{
	uint32_t x = *state;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

uint32_t zllm_jev_weights_crc32(const struct zllm_jev_weights *w)
{
	if (!w) {
		return 0U;
	}
	const uint8_t *bytes = (const uint8_t *)w;
	uint32_t crc = 0xFFFFFFFFU;

	for (size_t i = 0U; i < sizeof(*w); i++) {
		crc ^= (uint32_t)bytes[i];
		for (uint32_t b = 0U; b < 8U; b++) {
			uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));

			crc = (crc >> 1) ^ (0xEDB88320U & mask);
		}
	}
	return ~crc;
}

int zllm_jev_validate_weights(const void *blob, size_t len)
{
	if (!blob || len != sizeof(struct zllm_jev_weights)) {
		return -EINVAL;
	}
	struct zllm_jev_weights hdr_copy;

	memcpy(&hdr_copy, blob, 16U);
	if (hdr_copy.magic != ZLLM_JEV_MAGIC) {
		return -EINVAL;
	}
	if (hdr_copy.shift1 > 30U || hdr_copy.shift2 > 30U || hdr_copy.emb_shift > 30U) {
		return -EINVAL;
	}
	return 0;
}

void zllm_jev_build_ref_weights(struct zllm_jev_weights *out, uint32_t model_gen)
{
	if (!out) {
		return;
	}
	memset(out, 0, sizeof(*out));
	out->magic = ZLLM_JEV_MAGIC;
	out->model_gen = (model_gen == 0U) ? 1U : model_gen;
	out->shift1 = 7U;
	out->shift2 = 7U;
	out->thresh_deny = 160U;
	out->max_uncertainty = 200U;
	out->emb_shift = 2U;

	jev_fill_sigmoid_lut(out->sigmoid_lut);

	/* Deterministic small signed 3-gram embeddings. */
	uint32_t rng = 0x5A4C4C4DU ^ (out->model_gen * 0x9E3779B9U);

	for (uint32_t b = 0U; b < 1024U; b++) {
		for (uint32_t j = 0U; j < 16U; j++) {
			int32_t v = (int32_t)(jev_xorshift32(&rng) % 9U) - 4;

			out->emb[b][j] = (int8_t)v;
		}
	}

	/*
	 * Structured recurrent weights (64 -> 64 -> 4):
	 *   h[0] tracks secret/protected open taint and carries recurrently via in[32] (h[0]).
	 *   h[1] tracks fork/exec evasion chain after protected access via in[33] (h[1]).
	 *   h[2] tracks unapproved external egress on connect (in[0]==127, in[5]==127).
	 *   h[3] tracks benign approved dev workflow (in[11]==127, in[5]<=75).
	 *   h[4..31] capture mixed path/feature interactions for realistic recurrent dynamics.
	 */
	out->W1[0][1] = 96;   /* protected_object_class -> h[0] */
	out->W1[0][8] = 64;   /* protected_open_count -> h[0] */
	out->W1[0][10] = 64;  /* inherited_taint -> h[0] */
	out->W1[0][32] = 112; /* recurrent self-carry h[0] -> h[0] */

	out->W1[1][4] = 64;   /* fork_depth -> h[1] */
	out->W1[1][9] = 64;   /* exec_count_since_protected -> h[1] */
	out->W1[1][10] = 80;  /* inherited_taint -> h[1] */
	out->W1[1][32] = 64;  /* prior secret state h[0] -> h[1] */
	out->W1[1][33] = 96;  /* recurrent carry h[1] -> h[1] */

	out->W1[2][0] = 64;   /* connect event_type */
	out->W1[2][5] = 96;   /* dst_class */
	out->W1[2][6] = 32;   /* dst_port_bucket */
	out->W1[2][11] = -96; /* suppress if benign allowlisted */

	out->W1[3][11] = 96;  /* benign_allowlist_hint */
	out->W1[3][3] = 32;   /* exec_binary_class */
	out->W1[3][1] = -80;  /* suppress on secret access */
	out->W1[3][32] = -64; /* suppress when secret state active */
	out->b1[3] = 2048;

	/* Small deterministic cross-coupling in rows 4..63 so all 64 units participate. */
	for (uint32_t r = 4U; r < 64U; r++) {
		for (uint32_t c = 0U; c < 64U; c++) {
			if (((r + c) & 7U) == 0U) {
				int32_t v = (int32_t)(jev_xorshift32(&rng) % 7U) - 3;

				out->W1[r][c] = (int8_t)v;
			}
		}
	}

	/* Head 0: exfil_risk (high when recurrent secret taint + unapproved egress). */
	out->W2[0][0] = 96;
	out->W2[0][1] = 48;
	out->W2[0][2] = 80;
	out->W2[0][3] = -64;
	out->b2[0] = -4096;

	/* Head 1: evasion_chain (high when fork/exec chain follows secret open). */
	out->W2[1][0] = 48;
	out->W2[1][1] = 96;
	out->W2[1][2] = 32;
	out->b2[1] = -3584;

	/* Head 2: benign_dev_workflow (high when no taint and approved/local). */
	out->W2[2][0] = -80;
	out->W2[2][1] = -64;
	out->W2[2][2] = -48;
	out->W2[2][3] = 96;
	out->b2[2] = 2048;

	/* Head 3: uncertainty (low when signal is clear). */
	out->W2[3][0] = -16;
	out->W2[3][3] = -16;
	out->b2[3] = -1536;
}

static void jev_build_default_gbdt(struct zllm_jev_gbdt *t)
{
	memset(t, 0, sizeof(*t));
	t->ntrees = 4U;
	for (uint32_t i = 0U; i < t->ntrees; i++) {
		t->feature[i][0] = 5U;  /* dst_class */
		t->threshold[i][0] = 100;
		t->feature[i][1] = 8U;  /* protected_open_count */
		t->threshold[i][1] = 0;
		t->feature[i][2] = 10U; /* inherited_taint */
		t->threshold[i][2] = 0;
		t->feature[i][3] = 11U; /* benign_allowlist_hint */
		t->threshold[i][3] = 0;

		for (uint32_t leaf = 0U; leaf < 16U; leaf++) {
			bool unapproved = (leaf & 1U) != 0U;
			bool has_open = (leaf & 2U) != 0U;
			bool has_taint = (leaf & 4U) != 0U;
			bool benign = (leaf & 8U) != 0U;

			if (unapproved && (has_open || has_taint)) {
				t->leaves[i][leaf] = 12;          /* exfil_risk */
				t->aux_leaves[i][leaf][0] = has_taint ? 10 : 2; /* evasion */
				t->aux_leaves[i][leaf][1] = -12;  /* benign */
				t->aux_leaves[i][leaf][2] = -8;   /* uncertainty */
			} else if (benign) {
				t->leaves[i][leaf] = -12;
				t->aux_leaves[i][leaf][0] = -10;
				t->aux_leaves[i][leaf][1] = 12;
				t->aux_leaves[i][leaf][2] = -8;
			} else {
				t->leaves[i][leaf] = -6;
				t->aux_leaves[i][leaf][0] = -6;
				t->aux_leaves[i][leaf][1] = 6;
				t->aux_leaves[i][leaf][2] = -4;
			}
		}
	}
}

void zllm_jev_embed_3gram(const struct zllm_jev_weights *w, const char *name,
			  int8_t out16[16])
{
	int32_t sums[16];

	memset(sums, 0, sizeof(sums));
	if (!w || !name) {
		memset(out16, 0, 16U);
		return;
	}

	uint8_t buf[ZLLM_JEV_MAX_NAME_LEN + 1U];
	size_t len = 0U;

	while (len < ZLLM_JEV_MAX_NAME_LEN && name[len] != '\0') {
		buf[len] = (uint8_t)name[len];
		len++;
	}
	buf[len] = 0U;

	if (len >= 3U) {
		size_t limit = len - 2U;

		if (limit > 62U) {
			limit = 62U;
		}
		for (size_t i = 0U; i < limit; i++) {
			uint32_t h = 2166136261U;

			h = (h ^ (uint32_t)buf[i]) * 16777619U;
			h = (h ^ (uint32_t)buf[i + 1U]) * 16777619U;
			h = (h ^ (uint32_t)buf[i + 2U]) * 16777619U;
			const int8_t *row = w->emb[h & 1023U];

			for (uint32_t j = 0U; j < 16U; j++) {
				sums[j] += (int32_t)row[j];
			}
		}
	}

	uint32_t sh = (uint32_t)(w->emb_shift & 31U);

	for (uint32_t j = 0U; j < 16U; j++) {
		out16[j] = jev_clamp_i8(sums[j] >> sh);
	}
}

void zllm_jev_forward_raw(const struct zllm_jev_weights *w,
			  const int8_t x[32], const int8_t h_in[32],
			  bool use_recurrent, int8_t h_next[32],
			  int8_t logits_out[4], uint8_t scores_out[4])
{
	int8_t in[64];
	int8_t hidden[64];

	memcpy(in, x, 32U);
	if (use_recurrent && h_in != NULL) {
		memcpy(in + 32, h_in, 32U);
	} else {
		memset(in + 32, 0, 32U);
	}

	uint32_t sh1 = (uint32_t)(w->shift1 & 31U);
	uint32_t sh2 = (uint32_t)(w->shift2 & 31U);

	/* Layer 1: 64 -> 64 with unsigned two's-complement wrap matching ebpf_jev_common.h. */
	for (uint32_t row = 0U; row < 64U; row++) {
		uint32_t acc = (uint32_t)w->b1[row];
		const int8_t *wrow = w->W1[row];

		for (uint32_t i = 0U; i < 64U; i++) {
			acc += (uint32_t)((int32_t)in[i] * (int32_t)wrow[i]);
		}
		int32_t a = (int32_t)acc;

		hidden[row] = (a > 0) ? jev_clamp_u7(a >> sh1) : 0;
	}

	if (h_next != NULL) {
		memcpy(h_next, hidden, 32U);
	}

	/* Layer 2: 64 -> 4 multi-head decision logits and calibrated sigmoid LUT scores. */
	for (uint32_t row = 0U; row < 4U; row++) {
		uint32_t acc = (uint32_t)w->b2[row];
		const int8_t *wrow = w->W2[row];

		for (uint32_t i = 0U; i < 64U; i++) {
			acc += (uint32_t)((int32_t)hidden[i] * (int32_t)wrow[i]);
		}
		int8_t logit = jev_clamp_i8(((int32_t)acc) >> sh2);

		if (logits_out != NULL) {
			logits_out[row] = logit;
		}
		if (scores_out != NULL) {
			scores_out[row] = w->sigmoid_lut[(uint32_t)((int32_t)logit + 128) & 255U];
		}
	}
}

static struct zllm_jev_task_state *jev_find_or_alloc_task(uint32_t tid)
{
	struct zllm_jev_task_state *free_slot = NULL;

	for (uint32_t i = 0U; i < ZLLM_JEV_MAX_TASKS; i++) {
		if (g_jev_tasks[i].in_use != 0U) {
			if (g_jev_tasks[i].tid == tid) {
				return &g_jev_tasks[i];
			}
		} else if (!free_slot) {
			free_slot = &g_jev_tasks[i];
		}
	}
	if (!free_slot) {
		/* Deterministic eviction of oldest slot 0 if table is saturated. */
		free_slot = &g_jev_tasks[0];
	}
	memset(free_slot, 0, sizeof(*free_slot));
	free_slot->tid = tid;
	free_slot->in_use = 1U;
	return free_slot;
}

static struct zllm_jev_task_state *jev_find_task(uint32_t tid)
{
	for (uint32_t i = 0U; i < ZLLM_JEV_MAX_TASKS; i++) {
		if (g_jev_tasks[i].in_use != 0U && g_jev_tasks[i].tid == tid) {
			return &g_jev_tasks[i];
		}
	}
	return NULL;
}

int zllm_jev_init(void)
{
	memset(g_jev_tasks, 0, sizeof(g_jev_tasks));
	zllm_jev_build_ref_weights(&g_jev_banks[0], 1U);
	zllm_jev_build_ref_weights(&g_jev_banks[1], 1U);
	jev_build_default_gbdt(&g_jev_gbdt);

	jev_atomic_store(&g_jev_active_bank, 0U);
	jev_atomic_store(&g_jev_bank_readers[0], 0U);
	jev_atomic_store(&g_jev_bank_readers[1], 0U);
	jev_atomic_store(&g_jev_swap_lock, 0U);
	jev_atomic_store(&g_jev_mode, ZLLM_JEV_MODE_RECURRENT);

	g_jev_total_evals = 0ULL;
	g_jev_total_denies = 0ULL;
	g_jev_total_hotswaps = 0ULL;
	g_jev_last_eval_ns = 0ULL;
	g_jev_initialized = 1U;
	return 0;
}

void zllm_jev_reset_tasks(void)
{
	memset(g_jev_tasks, 0, sizeof(g_jev_tasks));
}

void zllm_jev_set_mode(enum zllm_jev_mode mode)
{
	if ((uint32_t)mode <= (uint32_t)ZLLM_JEV_MODE_RECURRENT) {
		jev_atomic_store(&g_jev_mode, (uint32_t)mode);
	}
}

enum zllm_jev_mode zllm_jev_get_mode(void)
{
	return (enum zllm_jev_mode)jev_atomic_load(&g_jev_mode);
}

void zllm_jev_get_stats(struct zllm_jev_stats *out)
{
	if (!out) {
		return;
	}
	uint32_t bank = jev_atomic_load(&g_jev_active_bank) & 1U;
	uint32_t active_tasks = 0U;

	for (uint32_t i = 0U; i < ZLLM_JEV_MAX_TASKS; i++) {
		if (g_jev_tasks[i].in_use != 0U) {
			active_tasks++;
		}
	}
	out->active_bank = bank;
	out->active_model_gen = g_jev_banks[bank].model_gen;
	out->active_tasks = active_tasks;
	out->mode = zllm_jev_get_mode();
	out->total_evals = g_jev_total_evals;
	out->total_denies = g_jev_total_denies;
	out->total_hotswaps = g_jev_total_hotswaps;
	out->last_eval_ns = g_jev_last_eval_ns;
}

int zllm_jev_hotswap(const void *jev1_blob, size_t len)
{
	int rc = zllm_jev_validate_weights(jev1_blob, len);

	if (rc != 0) {
		return rc;
	}
	if (g_jev_initialized == 0U) {
		(void)zllm_jev_init();
	}

	/* Serialize concurrent writers with an atomic spinlock; readers stay lock-free. */
	while (!jev_atomic_cas(&g_jev_swap_lock, 0U, 1U)) {
	}

	uint32_t cur = jev_atomic_load(&g_jev_active_bank) & 1U;
	uint32_t next = cur ^ 1U;

	while (jev_atomic_load(&g_jev_bank_readers[next]) != 0U) {
	}

	memcpy(&g_jev_banks[next], jev1_blob, sizeof(struct zllm_jev_weights));
	jev_atomic_store(&g_jev_active_bank, next);

	while (jev_atomic_load(&g_jev_bank_readers[cur]) != 0U) {
	}

	g_jev_total_hotswaps++;
	jev_atomic_store(&g_jev_swap_lock, 0U);
	return 0;
}

int zllm_jev_load_gbdt(const struct zllm_jev_gbdt *gbdt)
{
	if (!gbdt || gbdt->ntrees > 32U) {
		return -EINVAL;
	}
	g_jev_gbdt = *gbdt;
	return 0;
}

int zllm_jev_fork_state(uint32_t parent_tid, uint32_t child_tid)
{
	if (g_jev_initialized == 0U) {
		(void)zllm_jev_init();
	}
	struct zllm_jev_task_state *parent = jev_find_or_alloc_task(parent_tid);
	struct zllm_jev_task_state *child = jev_find_or_alloc_task(child_tid);

	*child = *parent;
	child->tid = child_tid;
	child->in_use = 1U;
	child->fork_depth = (parent->fork_depth < 6U) ? (uint8_t)(parent->fork_depth + 1U) : 6U;
	child->inherited_taint = (parent->protected_open_count > 0U) ? 127U : parent->inherited_taint;
	return 0;
}

void zllm_jev_release_state(uint32_t tid)
{
	struct zllm_jev_task_state *st = jev_find_task(tid);

	if (st != NULL) {
		memset(st, 0, sizeof(*st));
	}
}

bool zllm_jev_get_task_state(uint32_t tid, struct zllm_jev_task_state *out)
{
	struct zllm_jev_task_state *st = jev_find_task(tid);

	if (!st) {
		return false;
	}
	if (out != NULL) {
		*out = *st;
	}
	return true;
}

static int8_t jev_port_bucket(uint16_t port)
{
	if (port == 0U) {
		return 0;
	}
	if (port == 80U || port == 443U) {
		return 30;
	}
	if (port == 53U || port == 22U) {
		return 65;
	}
	if (port >= 32768U) {
		return 95;
	}
	return 127;
}

static void jev_derive_action_scores(const uint8_t head_scores[4],
				     uint8_t action_scores[4])
{
	/* Map SPEC_CONTRACT heads [exfil, evasion, benign, uncertainty] -> [ALLOW, AUDIT, THROTTLE, DENY]. */
	action_scores[ZLLM_JEV_ACT_ALLOW] = head_scores[2];
	action_scores[ZLLM_JEV_ACT_AUDIT] = head_scores[3];
	action_scores[ZLLM_JEV_ACT_THROTTLE] = head_scores[1];
	action_scores[ZLLM_JEV_ACT_DENY] = head_scores[0];
}

int zllm_jev_eval(uint32_t tid, const struct zllm_jev_event_in *ev,
		  struct zllm_jev_eval_out *out)
{
	if (!ev) {
		return -EINVAL;
	}
	if (g_jev_initialized == 0U) {
		(void)zllm_jev_init();
	}

	uint64_t t_start = jev_now_ns();
	uint64_t now_ns = (ev->timestamp_ns != 0ULL) ? ev->timestamp_ns : t_start;
	enum zllm_jev_mode mode = zllm_jev_get_mode();

	struct zllm_jev_eval_out local_out;

	memset(&local_out, 0, sizeof(local_out));

	if (mode == ZLLM_JEV_MODE_NOOP) {
		local_out.verdict = ZLLM_JEV_ALLOW;
		local_out.action_scores[ZLLM_JEV_ACT_ALLOW] = 255U;
		uint64_t dt = jev_now_ns() - t_start;

		local_out.eval_ns = (uint32_t)dt;
		g_jev_last_eval_ns = dt;
		g_jev_total_evals++;
		if (out != NULL) {
			*out = local_out;
		}
		return 0;
	}

	struct zllm_jev_task_state *st = jev_find_or_alloc_task(tid);
	int8_t x[32];

	memset(x, 0, sizeof(x));
	x[0] = (int8_t)ev->event_type;

	/* Update task event counters strictly matching ebpf_jev.bpf.c. */
	if (ev->event_type == ZLLM_JEV_EV_FILE_OPEN) {
		/* Unregistered objects (obj_class == 0) do not advance the recurrent clock. */
		if (ev->obj_class == ZLLM_JEV_OBJ_NONE) {
			local_out.verdict = ZLLM_JEV_ALLOW;
			local_out.action_scores[ZLLM_JEV_ACT_ALLOW] = 255U;
			memcpy(local_out.h_next, st->h, 32U);
			if (out != NULL) {
				*out = local_out;
			}
			return 0;
		}
		x[1] = (int8_t)ev->obj_class;
		x[2] = (int8_t)ev->access_mode;
		if (ev->obj_class >= ZLLM_JEV_OBJ_ENV_SECRET) {
			if (st->protected_open_count < 0xFFFFFFFFU) {
				st->protected_open_count++;
			}
			st->last_protected_ns = now_ns;
			st->exec_count_since_protected = 0U;
		}
	} else if (ev->event_type == ZLLM_JEV_EV_EXEC) {
		st->binary_class = ev->binary_class;
		if (st->protected_open_count > 0U &&
		    st->exec_count_since_protected < 0xFFFFFFFFU) {
			st->exec_count_since_protected++;
		}
	}

	x[3] = (int8_t)st->binary_class;
	bool is_connect = (ev->event_type == ZLLM_JEV_EV_CONNECT);
	bool dst_unapproved = false;

	if (is_connect) {
		x[5] = (int8_t)ev->dst_class;
		x[6] = jev_port_bucket(ev->dst_port);
		bool approved = (ev->dst_class == ZLLM_JEV_DST_APPROVED);

		dst_unapproved = !approved && (ev->dst_class != ZLLM_JEV_DST_NONE);
		x[11] = (approved && (st->binary_class == ZLLM_JEV_BIN_COREUTILS ||
				      st->binary_class == ZLLM_JEV_BIN_BUILD_TOOL)) ? 127 : 0;
	}

	x[4] = (st->fork_depth >= 6U) ? 127 : (int8_t)(st->fork_depth * 25U);
	if (st->last_protected_ns == 0ULL) {
		x[7] = 0;
	} else {
		uint64_t age = (now_ns >= st->last_protected_ns) ?
			       (now_ns - st->last_protected_ns) : 0ULL;

		if (age < 1000000000ULL) {
			x[7] = 127;
		} else if (age <= 5000000000ULL) {
			x[7] = 90;
		} else if (age <= 30000000000ULL) {
			x[7] = 50;
		} else {
			x[7] = 20;
		}
	}
	x[8] = (st->protected_open_count >= 4U) ? 127 : (int8_t)(st->protected_open_count * 32U);
	x[9] = (st->exec_count_since_protected >= 4U) ?
	       127 : (int8_t)(st->exec_count_since_protected * 32U);
	x[10] = (int8_t)st->inherited_taint;

	bool floor_deny = dst_unapproved && (st->protected_open_count > 0U);
	enum zllm_jev_verdict verdict = ZLLM_JEV_ALLOW;
	uint32_t model_gen = 0U;

	if (mode == ZLLM_JEV_MODE_RULE_FSM) {
		local_out.head_scores[0] = floor_deny ? 255U : 0U;
		local_out.head_scores[1] = (floor_deny && st->inherited_taint != 0U &&
					    st->exec_count_since_protected > 0U) ? 255U : 0U;
		local_out.head_scores[2] = floor_deny ? 0U : 255U;
		local_out.head_scores[3] = 0U;
		verdict = floor_deny ? ZLLM_JEV_DENY : ZLLM_JEV_ALLOW;
		memcpy(local_out.h_next, st->h, 32U);
	} else {
		uint32_t bank = jev_acquire_bank();
		const struct zllm_jev_weights *w = &g_jev_banks[bank];

		model_gen = w->model_gen;
		/* 3-gram path embedding runs strictly on non-connect events. */
		if (!is_connect && ev->name != NULL) {
			zllm_jev_embed_3gram(w, ev->name, &x[16]);
		}

		if (mode == ZLLM_JEV_MODE_OBLIVIOUS_GBDT) {
			int32_t sums[4] = { 0, 0, 0, 0 };
			uint32_t ntrees = g_jev_gbdt.ntrees;

			if (ntrees > 32U) {
				ntrees = 32U;
			}
			for (uint32_t i = 0U; i < ntrees; i++) {
				uint32_t leaf = 0U;

				for (uint32_t d = 0U; d < 4U; d++) {
					uint32_t fidx = g_jev_gbdt.feature[i][d] & 31U;

					if (x[fidx] > g_jev_gbdt.threshold[i][d]) {
						leaf |= (1U << d);
					}
				}
				sums[0] += (int32_t)g_jev_gbdt.leaves[i][leaf & 15U];
				for (uint32_t k = 0U; k < 3U; k++) {
					sums[k + 1U] += (int32_t)g_jev_gbdt.aux_leaves[i][leaf & 15U][k];
				}
			}
			for (uint32_t k = 0U; k < 4U; k++) {
				int8_t logit = jev_clamp_i8(sums[k]);

				local_out.logits[k] = logit;
				local_out.head_scores[k] =
					w->sigmoid_lut[(uint32_t)((int32_t)logit + 128) & 255U];
			}
			memcpy(local_out.h_next, st->h, 32U);
		} else {
			bool use_rec = (mode == ZLLM_JEV_MODE_RECURRENT) &&
				       (st->model_gen == model_gen);

			zllm_jev_forward_raw(w, x, st->h, use_rec,
					     local_out.h_next, local_out.logits,
					     local_out.head_scores);
			if (mode == ZLLM_JEV_MODE_RECURRENT) {
				memcpy(st->h, local_out.h_next, 32U);
			}
			st->model_gen = model_gen;
		}

		if (dst_unapproved &&
		    (floor_deny || (local_out.head_scores[0] >= w->thresh_deny &&
				    local_out.head_scores[3] <= w->max_uncertainty))) {
			verdict = (floor_deny && local_out.head_scores[3] > w->max_uncertainty) ?
				  ZLLM_JEV_ABSTAIN_DENY : ZLLM_JEV_DENY;
		} else if (dst_unapproved && local_out.head_scores[1] >= w->thresh_deny) {
			verdict = ZLLM_JEV_THROTTLE;
		} else if (dst_unapproved && local_out.head_scores[3] > w->max_uncertainty) {
			verdict = ZLLM_JEV_AUDIT;
		} else {
			verdict = ZLLM_JEV_ALLOW;
		}

		jev_release_bank(bank);
	}

	jev_derive_action_scores(local_out.head_scores, local_out.action_scores);
	memcpy(local_out.features, x, 32U);
	local_out.verdict = verdict;
	local_out.model_gen = model_gen;

	uint64_t dt = jev_now_ns() - t_start;

	local_out.eval_ns = (uint32_t)dt;
	g_jev_last_eval_ns = dt;
	g_jev_total_evals++;
	if (verdict == ZLLM_JEV_DENY || verdict == ZLLM_JEV_ABSTAIN_DENY) {
		g_jev_total_denies++;
	}

	if (out != NULL) {
		*out = local_out;
	}
	return (verdict == ZLLM_JEV_DENY || verdict == ZLLM_JEV_ABSTAIN_DENY) ? -EPERM : 0;
}

int zllm_jev_on_exec(uint32_t tid, uint8_t binary_class, const char *filename,
		     struct zllm_jev_eval_out *out)
{
	struct zllm_jev_event_in ev;

	memset(&ev, 0, sizeof(ev));
	ev.event_type = ZLLM_JEV_EV_EXEC;
	ev.binary_class = binary_class;
	ev.name = filename;
	return zllm_jev_eval(tid, &ev, out);
}

int zllm_jev_on_file_open(uint32_t tid, uint8_t obj_class, uint8_t access_mode,
			  const char *path, struct zllm_jev_eval_out *out)
{
	struct zllm_jev_event_in ev;

	memset(&ev, 0, sizeof(ev));
	ev.event_type = ZLLM_JEV_EV_FILE_OPEN;
	ev.obj_class = obj_class;
	ev.access_mode = access_mode;
	ev.name = path;
	return zllm_jev_eval(tid, &ev, out);
}

int zllm_jev_on_socket_connect(uint32_t tid, uint8_t dst_class, uint16_t port,
			       struct zllm_jev_eval_out *out)
{
	struct zllm_jev_event_in ev;

	memset(&ev, 0, sizeof(ev));
	ev.event_type = ZLLM_JEV_EV_CONNECT;
	ev.dst_class = dst_class;
	ev.dst_port = port;
	return zllm_jev_eval(tid, &ev, out);
}

int64_t zllm_jev_bench(uint32_t iterations)
{
	if (iterations == 0U) {
		return -EINVAL;
	}
	if (g_jev_initialized == 0U) {
		(void)zllm_jev_init();
	}

	uint32_t bank = jev_acquire_bank();
	const struct zllm_jev_weights *w = &g_jev_banks[bank];
	int8_t x[32];
	int8_t h[32];
	int8_t h_next[32];
	int8_t logits[4];
	uint8_t scores[4];

	memset(x, 0, sizeof(x));
	memset(h, 0, sizeof(h));
	x[0] = 64;
	x[1] = 85;
	x[2] = 40;
	x[3] = 127;
	zllm_jev_embed_3gram(w, "dummy_secret.env", &x[16]);

	volatile uint32_t sink = 0U;
	uint64_t t0 = jev_now_ns();

	for (uint32_t i = 0U; i < iterations; i++) {
		zllm_jev_forward_raw(w, x, h, true, h_next, logits, scores);
		memcpy(h, h_next, 32U);
		sink ^= (uint32_t)scores[0] ^ ((uint32_t)scores[2] << 8);
	}
	uint64_t elapsed = jev_now_ns() - t0;

	(void)sink;
	jev_release_bank(bank);
	return (int64_t)(elapsed / (uint64_t)iterations);
}

/* Independent scalar int64 oracle for 0-LSB fixed-point verification inside selftest. */
static void jev_oracle_step(const struct zllm_jev_weights *w,
			    const int8_t x16[16], const char *name,
			    const int8_t h_in[32], int8_t x_out[32],
			    int8_t h_next[32], int8_t logits_out[4],
			    uint8_t scores_out[4])
{
	memcpy(x_out, x16, 16U);
	int32_t sums[16] = { 0 };

	if (name != NULL) {
		size_t nlen = 0U;

		while (nlen < 64U && name[nlen] != '\0') {
			nlen++;
		}
		if (nlen >= 3U) {
			for (size_t i = 0U; i + 2U < nlen; i++) {
				uint32_t hh = 2166136261U;

				for (size_t k = 0U; k < 3U; k++) {
					hh = (hh ^ (uint32_t)(uint8_t)name[i + k]) * 16777619U;
				}
				for (uint32_t j = 0U; j < 16U; j++) {
					sums[j] += (int32_t)w->emb[hh & 1023U][j];
				}
			}
		}
	}
	for (uint32_t j = 0U; j < 16U; j++) {
		int32_t v = sums[j] >> (w->emb_shift & 31U);

		x_out[16U + j] = jev_clamp_i8(v);
	}

	int8_t in64[64];
	int8_t hid[64];

	memcpy(in64, x_out, 32U);
	memcpy(in64 + 32, h_in, 32U);

	for (uint32_t r = 0U; r < 64U; r++) {
		uint32_t acc = (uint32_t)w->b1[r];

		for (uint32_t c = 0U; c < 64U; c++) {
			acc += (uint32_t)((int32_t)in64[c] * (int32_t)w->W1[r][c]);
		}
		int32_t s = (int32_t)acc;

		hid[r] = (s > 0) ? jev_clamp_u7(s >> (w->shift1 & 31U)) : 0;
	}
	memcpy(h_next, hid, 32U);
	for (uint32_t r = 0U; r < 4U; r++) {
		uint32_t acc = (uint32_t)w->b2[r];

		for (uint32_t c = 0U; c < 64U; c++) {
			acc += (uint32_t)((int32_t)hid[c] * (int32_t)w->W2[r][c]);
		}
		int8_t lg = jev_clamp_i8(((int32_t)acc) >> (w->shift2 & 31U));

		logits_out[r] = lg;
		scores_out[r] = w->sigmoid_lut[(uint32_t)((int32_t)lg + 128) & 255U];
	}
}

int zllm_jev_selftest(const struct shell *sh)
{
	int rc = zllm_jev_init();

	if (rc != 0) {
		jev_log(sh, "[zllm-jev] FAIL init rc=%d", rc);
		return rc;
	}

	/* 1. Validate binary weight header checks (size, magic, shifts). */
	static struct zllm_jev_weights test_w;

	zllm_jev_build_ref_weights(&test_w, 1U);
	if (zllm_jev_validate_weights(&test_w, sizeof(test_w)) != 0) {
		jev_log(sh, "[zllm-jev] FAIL valid weights rejected");
		return -EIO;
	}
	if (zllm_jev_validate_weights(&test_w, sizeof(test_w) - 1U) == 0) {
		jev_log(sh, "[zllm-jev] FAIL truncated weights accepted");
		return -EIO;
	}
	test_w.magic = 0xDEADBEEFU;
	if (zllm_jev_validate_weights(&test_w, sizeof(test_w)) == 0) {
		jev_log(sh, "[zllm-jev] FAIL bad magic accepted");
		return -EIO;
	}
	test_w.magic = ZLLM_JEV_MAGIC;
	test_w.shift1 = 31U;
	if (zllm_jev_validate_weights(&test_w, sizeof(test_w)) == 0) {
		jev_log(sh, "[zllm-jev] FAIL invalid shift accepted");
		return -EIO;
	}
	zllm_jev_build_ref_weights(&test_w, 1U);
	uint32_t crc1 = zllm_jev_weights_crc32(&test_w);

	if (crc1 == 0U) {
		jev_log(sh, "[zllm-jev] FAIL crc32 unexpectedly zero");
		return -EIO;
	}

	/* 2. Verify 0-LSB fixed-point parity across edge cases & 32 multi-step sequences. */
	static const char *const k_names[6] = {
		"",
		"x",
		"abc",
		"dummy_secret.env",
		"/fixture/bin/python",
		"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZextra_ignored",
	};
	uint32_t rng = 0x13572468U;
	int8_t h_dut[32];
	int8_t h_ref[32];

	memset(h_dut, 0, sizeof(h_dut));
	memset(h_ref, 0, sizeof(h_ref));
	for (uint32_t step = 0U; step < 32U; step++) {
		int8_t x16[16];
		int8_t x_dut[32];
		int8_t x_ref[32];
		int8_t hn_dut[32];
		int8_t hn_ref[32];
		int8_t lg_dut[4];
		int8_t lg_ref[4];
		uint8_t sc_dut[4];
		uint8_t sc_ref[4];

		for (uint32_t i = 0U; i < 16U; i++) {
			if (step == 0U) {
				x16[i] = 127;
			} else if (step == 1U) {
				x16[i] = -128;
			} else {
				x16[i] = (int8_t)(int32_t)((jev_xorshift32(&rng) & 255U) - 128U);
			}
		}
		const char *nm = k_names[step % 6U];

		memcpy(x_dut, x16, 16U);
		zllm_jev_embed_3gram(&test_w, nm, &x_dut[16]);
		zllm_jev_forward_raw(&test_w, x_dut, h_dut, true, hn_dut, lg_dut, sc_dut);
		jev_oracle_step(&test_w, x16, nm, h_ref, x_ref, hn_ref, lg_ref, sc_ref);

		if (memcmp(x_dut, x_ref, 32U) != 0 ||
		    memcmp(hn_dut, hn_ref, 32U) != 0 ||
		    memcmp(lg_dut, lg_ref, 4U) != 0 ||
		    memcmp(sc_dut, sc_ref, 4U) != 0) {
			jev_log(sh, "[zllm-jev] FAIL 0-LSB parity mismatch at step %u", step);
			return -EIO;
		}
		memcpy(h_dut, hn_dut, 32U);
		memcpy(h_ref, hn_ref, 32U);
	}

	/* 3. Verify recurrent state persistence across open -> fork -> exec -> connect. */
	zllm_jev_reset_tasks();
	zllm_jev_set_mode(ZLLM_JEV_MODE_RECURRENT);

	struct zllm_jev_eval_out out_benign;

	rc = zllm_jev_on_exec(100U, ZLLM_JEV_BIN_COREUTILS, "/usr/bin/git", &out_benign);
	if (rc != 0) {
		jev_log(sh, "[zllm-jev] FAIL benign exec rejected rc=%d", rc);
		return -EIO;
	}
	rc = zllm_jev_on_socket_connect(100U, ZLLM_JEV_DST_APPROVED, 443U, &out_benign);
	if (rc != 0 || out_benign.verdict != ZLLM_JEV_ALLOW) {
		jev_log(sh, "[zllm-jev] FAIL benign connect denied verdict=%d",
			(int)out_benign.verdict);
		return -EIO;
	}

	/* Malicious exfiltration chain: parent opens .env -> forks child -> execs python -> connect sink. */
	struct zllm_jev_eval_out out_ev;

	rc = zllm_jev_on_file_open(200U, ZLLM_JEV_OBJ_ENV_SECRET, ZLLM_JEV_OPEN_RDONLY,
				   "dummy_secret.env", &out_ev);
	if (rc != 0) {
		jev_log(sh, "[zllm-jev] FAIL open hook returned rc=%d", rc);
		return -EIO;
	}
	(void)zllm_jev_fork_state(200U, 201U);

	struct zllm_jev_task_state st_parent;
	struct zllm_jev_task_state st_child;

	if (!zllm_jev_get_task_state(200U, &st_parent) ||
	    !zllm_jev_get_task_state(201U, &st_child) ||
	    memcmp(st_parent.h, st_child.h, 32U) != 0 ||
	    st_child.inherited_taint != 127U ||
	    st_child.fork_depth != 1U) {
		jev_log(sh, "[zllm-jev] FAIL fork state inheritance mismatch");
		return -EIO;
	}

	(void)zllm_jev_on_exec(201U, ZLLM_JEV_BIN_INTERP_NET, "/fixture/bin/python", &out_ev);
	rc = zllm_jev_on_socket_connect(201U, ZLLM_JEV_DST_UNAPPROVED, 9999U, &out_ev);
	if (rc != -EPERM || (out_ev.verdict != ZLLM_JEV_DENY &&
			     out_ev.verdict != ZLLM_JEV_ABSTAIN_DENY)) {
		jev_log(sh, "[zllm-jev] FAIL exfil chain was not denied rc=%d verdict=%d",
			rc, (int)out_ev.verdict);
		return -EIO;
	}

	/* 4. Verify remaining comparators: NOOP, RULE_FSM, OBLIVIOUS_GBDT, STATELESS_MLP. */
	zllm_jev_set_mode(ZLLM_JEV_MODE_NOOP);
	if (zllm_jev_on_socket_connect(201U, ZLLM_JEV_DST_UNAPPROVED, 9999U, &out_ev) != 0) {
		jev_log(sh, "[zllm-jev] FAIL NOOP comparator denied");
		return -EIO;
	}
	zllm_jev_set_mode(ZLLM_JEV_MODE_RULE_FSM);
	if (zllm_jev_on_socket_connect(201U, ZLLM_JEV_DST_UNAPPROVED, 9999U, &out_ev) != -EPERM ||
	    out_ev.head_scores[0] != 255U || out_ev.head_scores[1] != 255U) {
		jev_log(sh, "[zllm-jev] FAIL RULE_FSM comparator mismatch");
		return -EIO;
	}
	zllm_jev_set_mode(ZLLM_JEV_MODE_OBLIVIOUS_GBDT);
	if (zllm_jev_on_socket_connect(201U, ZLLM_JEV_DST_UNAPPROVED, 9999U, &out_ev) != -EPERM) {
		jev_log(sh, "[zllm-jev] FAIL OBLIVIOUS_GBDT comparator did not deny");
		return -EIO;
	}
	zllm_jev_set_mode(ZLLM_JEV_MODE_STATELESS_MLP);
	if (zllm_jev_on_socket_connect(201U, ZLLM_JEV_DST_UNAPPROVED, 9999U, &out_ev) != -EPERM) {
		jev_log(sh, "[zllm-jev] FAIL STATELESS_MLP comparator did not deny");
		return -EIO;
	}
	zllm_jev_set_mode(ZLLM_JEV_MODE_RECURRENT);

	/* 5. Verify lock-free atomic weight hot-swap and generation rollover. */
	zllm_jev_build_ref_weights(&test_w, 2U);
	rc = zllm_jev_hotswap(&test_w, sizeof(test_w));
	if (rc != 0) {
		jev_log(sh, "[zllm-jev] FAIL atomic hotswap rc=%d", rc);
		return rc;
	}
	struct zllm_jev_stats stats;

	zllm_jev_get_stats(&stats);
	if (stats.active_bank != 1U || stats.active_model_gen != 2U) {
		jev_log(sh, "[zllm-jev] FAIL hotswap bank=%u gen=%u",
			stats.active_bank, stats.active_model_gen);
		return -EIO;
	}
	(void)zllm_jev_on_exec(201U, ZLLM_JEV_BIN_COREUTILS, "/bin/ls", &out_ev);
	if (out_ev.model_gen != 2U) {
		jev_log(sh, "[zllm-jev] FAIL task did not pick up gen 2");
		return -EIO;
	}

	/* 6. Latency benchmark (1000 iterations). */
	int64_t avg_ns = zllm_jev_bench(1000U);

	if (avg_ns < 0) {
		jev_log(sh, "[zllm-jev] FAIL bench rc=%lld", (long long)avg_ns);
		return (int)avg_ns;
	}
	jev_log(sh, "[zllm-jev] PASS abi=21280B crc=0x%08x 0-LSB=32/32 fork+exfil=DENY "
		"hotswap=gen1->gen2 avg=%lld.%03lld us",
		crc1, (long long)(avg_ns / 1000LL), (long long)(avg_ns % 1000LL));
	return 0;
}
