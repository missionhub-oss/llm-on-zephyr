/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Independent Zephyr RTOS C11 integer-only recurrent security guard.
 * Interoperates with the JEV1 21,280-byte binary weight ABI originated by
 * alesha-pro/llm.asm (see NOTICE).
 */

#ifndef ZLLM_JEV_H
#define ZLLM_JEV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shell;

#define ZLLM_JEV_MAGIC            0x4A455631U /* "JEV1" */
#define ZLLM_JEV_WEIGHTS_BYTES    21280U
#define ZLLM_JEV_MAX_TASKS        64U
#define ZLLM_JEV_MAX_NAME_LEN     64U
#define ZLLM_JEV_EVENT_RING_SIZE  128U

/* Event types matching 05-ebpf-jev SPEC_CONTRACT v1. */
#define ZLLM_JEV_EV_EXEC          0U
#define ZLLM_JEV_EV_FILE_OPEN     64U
#define ZLLM_JEV_EV_CONNECT       127U

/* Protected object classes. */
#define ZLLM_JEV_OBJ_NONE         0U
#define ZLLM_JEV_OBJ_CONFIG       40U
#define ZLLM_JEV_OBJ_ENV_SECRET   85U
#define ZLLM_JEV_OBJ_KEY_SECRET   127U

/* File open access mode classes. */
#define ZLLM_JEV_OPEN_NONE        0U
#define ZLLM_JEV_OPEN_RDONLY      40U
#define ZLLM_JEV_OPEN_WRONLY      85U
#define ZLLM_JEV_OPEN_RDWR        127U

/* Executable binary classes. */
#define ZLLM_JEV_BIN_OTHER        0U
#define ZLLM_JEV_BIN_COREUTILS    30U
#define ZLLM_JEV_BIN_BUILD_TOOL   65U
#define ZLLM_JEV_BIN_SHELL        95U
#define ZLLM_JEV_BIN_INTERP_NET   127U

/* Destination classes for socket egress. */
#define ZLLM_JEV_DST_NONE         0U
#define ZLLM_JEV_DST_APPROVED     30U
#define ZLLM_JEV_DST_PRIVATE      75U
#define ZLLM_JEV_DST_UNAPPROVED   127U

/* All 5 SPEC_CONTRACT comparators. */
enum zllm_jev_mode {
	ZLLM_JEV_MODE_NOOP           = 0,
	ZLLM_JEV_MODE_RULE_FSM       = 1,
	ZLLM_JEV_MODE_OBLIVIOUS_GBDT = 2,
	ZLLM_JEV_MODE_STATELESS_MLP  = 3,
	ZLLM_JEV_MODE_RECURRENT      = 4,
};

/* Action score vector indices: [ALLOW, AUDIT, THROTTLE, DENY]. */
enum zllm_jev_action_idx {
	ZLLM_JEV_ACT_ALLOW    = 0,
	ZLLM_JEV_ACT_AUDIT    = 1,
	ZLLM_JEV_ACT_THROTTLE = 2,
	ZLLM_JEV_ACT_DENY     = 3,
};

/* Policy verdict returned on each event evaluation. */
enum zllm_jev_verdict {
	ZLLM_JEV_ALLOW        = 0,
	ZLLM_JEV_AUDIT        = 1,
	ZLLM_JEV_THROTTLE     = 2,
	ZLLM_JEV_DENY         = 3,
	ZLLM_JEV_ABSTAIN_DENY = 4,
};

/* Exact 21,280-byte little-endian JEV1 wire ABI (zero floating-point). */
struct zllm_jev_weights {
	uint32_t magic;
	uint32_t model_gen;
	uint8_t  shift1;
	uint8_t  shift2;
	uint8_t  thresh_deny;
	uint8_t  max_uncertainty;
	uint8_t  emb_shift;
	uint8_t  reserved[3];
	int8_t   emb[1024][16];
	int8_t   W1[64][64];
	int32_t  b1[64];
	int8_t   W2[4][64];
	int32_t  b2[4];
	uint8_t  sigmoid_lut[256];
} __attribute__((aligned(8)));

_Static_assert(sizeof(struct zllm_jev_weights) == ZLLM_JEV_WEIGHTS_BYTES,
	       "JEV1 weight struct ABI must be exactly 21280 bytes");

/* Comparator 2: 32 depth-4 oblivious GBDT trees matching ebpf_jev_common.h. */
struct zllm_jev_gbdt {
	uint8_t feature[32][4];
	int8_t  threshold[32][4];
	int16_t leaves[32][16];
	int16_t aux_leaves[32][16][3];
	uint32_t ntrees;
};

/* Per-entity recurrent hidden state slot (64 concurrent slots). */
struct zllm_jev_task_state {
	int8_t   h[32];
	uint32_t tid;
	uint32_t model_gen;
	uint32_t protected_open_count;
	uint32_t exec_count_since_protected;
	uint64_t last_protected_ns;
	uint8_t  fork_depth;
	uint8_t  inherited_taint;
	uint8_t  binary_class;
	uint8_t  in_use;
};

/* Input event descriptor for zllm_jev_eval(). */
struct zllm_jev_event_in {
	uint8_t     event_type;     /* ZLLM_JEV_EV_EXEC / FILE_OPEN / CONNECT */
	uint8_t     obj_class;      /* ZLLM_JEV_OBJ_* (for FILE_OPEN) */
	uint8_t     access_mode;    /* ZLLM_JEV_OPEN_* (for FILE_OPEN) */
	uint8_t     binary_class;   /* ZLLM_JEV_BIN_* (for EXEC) */
	uint8_t     dst_class;      /* ZLLM_JEV_DST_* (for CONNECT) */
	uint16_t    dst_port;       /* TCP/UDP port (for CONNECT) */
	uint64_t    timestamp_ns;   /* 0 = auto-query monotonic clock */
	const char *name;           /* File path or executable name (ignored on CONNECT) */
};

/* Output of a single JEV evaluation step. */
struct zllm_jev_eval_out {
	uint8_t               action_scores[4]; /* [ALLOW, AUDIT, THROTTLE, DENY] */
	uint8_t               head_scores[4];   /* [exfil, evasion, benign, uncertainty] */
	int8_t                logits[4];        /* Exact clamped Layer-2 logits [-128,127] */
	int8_t                h_next[32];       /* Updated recurrent hidden state */
	int8_t                features[32];     /* Assembled input feature vector x[32] */
	enum zllm_jev_verdict verdict;
	uint32_t              model_gen;
	uint32_t              eval_ns;
};

struct zllm_jev_stats {
	uint32_t active_bank;
	uint32_t active_model_gen;
	uint32_t active_tasks;
	enum zllm_jev_mode mode;
	uint64_t total_evals;
	uint64_t total_denies;
	uint64_t total_hotswaps;
	uint64_t last_eval_ns;
};

/* Lifecycle and mode control. */
int  zllm_jev_init(void);
void zllm_jev_reset_tasks(void);
void zllm_jev_set_mode(enum zllm_jev_mode mode);
enum zllm_jev_mode zllm_jev_get_mode(void);
void zllm_jev_get_stats(struct zllm_jev_stats *out);

/* Binary pack validation, CRC32 checksum, reference model generator, and atomic hot-swap. */
int      zllm_jev_validate_weights(const void *blob, size_t len);
uint32_t zllm_jev_weights_crc32(const struct zllm_jev_weights *w);
void     zllm_jev_build_ref_weights(struct zllm_jev_weights *out, uint32_t model_gen);
int      zllm_jev_hotswap(const void *jev1_blob, size_t len);
int      zllm_jev_load_gbdt(const struct zllm_jev_gbdt *gbdt);

/* Pure 0-LSB fixed-point primitives (exposed for direct parity verification). */
void zllm_jev_embed_3gram(const struct zllm_jev_weights *w, const char *name,
			  int8_t out16[16]);
void zllm_jev_forward_raw(const struct zllm_jev_weights *w,
			  const int8_t x[32], const int8_t h_in[32],
			  bool use_recurrent, int8_t h_next[32],
			  int8_t logits_out[4], uint8_t scores_out[4]);

/* Per-entity state management and fork/exec/open/connect evaluation API. */
int  zllm_jev_fork_state(uint32_t parent_tid, uint32_t child_tid);
void zllm_jev_release_state(uint32_t tid);
bool zllm_jev_get_task_state(uint32_t tid, struct zllm_jev_task_state *out);

int  zllm_jev_eval(uint32_t tid, const struct zllm_jev_event_in *ev,
		   struct zllm_jev_eval_out *out);
int  zllm_jev_on_exec(uint32_t tid, uint8_t binary_class, const char *filename,
		      struct zllm_jev_eval_out *out);
int  zllm_jev_on_file_open(uint32_t tid, uint8_t obj_class, uint8_t access_mode,
			   const char *path, struct zllm_jev_eval_out *out);
int  zllm_jev_on_socket_connect(uint32_t tid, uint8_t dst_class, uint16_t port,
				struct zllm_jev_eval_out *out);

/* Latency benchmark (returns average nanoseconds per eval, or negative errno). */
int64_t zllm_jev_bench(uint32_t iterations);

/* Self-test: verifies 0-LSB parity, all 5 comparators, fork inheritance, atomic hot-swap, and latency. */
int zllm_jev_selftest(const struct shell *sh);

#endif /* ZLLM_JEV_H */
