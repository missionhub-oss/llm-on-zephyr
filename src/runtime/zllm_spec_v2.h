/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_SPEC_V2_H
#define ZLLM_SPEC_V2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Draft and batch bounds (M = K + 1 <= 16). */
#define ZLLM_SPEC_MAX_K            15U
#define ZLLM_SPEC_MAX_M            (ZLLM_SPEC_MAX_K + 1U)
#define ZLLM_SPEC_PLD_MAX_K        8U
#define ZLLM_SPEC_TREE_MAX_NODES   16U

/* Integer probability mass scale (2^24 = 16,777,216) for exact rejection sampling. */
#define ZLLM_SPEC_MASS_SCALE       (1U << 24)

/* O(1) 2-way set-associative PLD n-gram table sizing (512 sets x 2 ways). */
#define ZLLM_PLD_SET_BITS          9U
#define ZLLM_PLD_SETS              (1U << ZLLM_PLD_SET_BITS)
#define ZLLM_PLD_SET_MASK          (ZLLM_PLD_SETS - 1U)
#define ZLLM_PLD_WAYS              2U

/* 1/64 Randomized-phase hardware reference Judge period. */
#define ZLLM_JUDGE_PERIOD          64U
#define ZLLM_JUDGE_PERIOD_MASK     (ZLLM_JUDGE_PERIOD - 1U)

enum zllm_draft_mode {
	ZLLM_DRAFT_NONE    = 0,
	ZLLM_DRAFT_PLD     = 1, /* O(1) n-gram prompt lookup (up to 8 tokens) */
	ZLLM_DRAFT_MTP     = 2, /* Qwen4 MTP nextn head callback */
	ZLLM_DRAFT_FAST_W4 = 3, /* Fast W4 / layer-skip draft callback */
	ZLLM_DRAFT_TREE    = 4, /* Branching draft tree flattened for M = K + 1 verify */
	ZLLM_DRAFT_AUTO    = 5, /* PLD -> MTP -> Fast-W4 fallback chain */
};

/* Callback signatures keeping spec_v2 completely decoupled from model internals. */
typedef uint32_t (*zllm_spec_mtp_draft_fn)(uint32_t anchor_tok,
					   const float *hidden_state,
					   uint32_t k_max,
					   uint32_t *draft_out,
					   float *probs_out,
					   void *user);

typedef uint32_t (*zllm_spec_fast_draft_fn)(uint32_t anchor_tok,
					    uint32_t kv_pos,
					    uint32_t k_max,
					    uint32_t *draft_out,
					    float *probs_out,
					    void *user);

/* PLD suffix hash table slot & index (static/caller-owned, zero heap). */
struct zllm_pld_slot {
	uint32_t tag;
	uint32_t next_pos; /* Continuation index in history (0 = empty) */
};

struct zllm_pld_index {
	struct zllm_pld_slot gram3[ZLLM_PLD_SETS][ZLLM_PLD_WAYS];
	struct zllm_pld_slot gram2[ZLLM_PLD_SETS][ZLLM_PLD_WAYS];
	uint32_t             indexed_end;
	uint32_t             prompt_len;
	uint32_t             prompt_sig;
};

/* Flattened branching draft tree for batched M = K + 1 verification. */
struct zllm_draft_tree_node {
	uint32_t token_id;
	int16_t  parent_idx;    /* -1 for root anchor at index 0 */
	uint16_t depth;         /* 0 for root anchor */
	uint16_t ancestor_mask; /* Bitmask of ancestors including self (for causal mask) */
	float    draft_prob;
};

struct zllm_draft_tree {
	uint32_t                    n_nodes; /* 1..ZLLM_SPEC_TREE_MAX_NODES */
	struct zllm_draft_tree_node nodes[ZLLM_SPEC_TREE_MAX_NODES];
};

/*
 * Active-Prefix Mind-Git rollback (Opus P1-4 compliant):
 * Holds ONE recurrent state snapshot + lightweight accepted-step replay journal
 * instead of (K + 1) full recurrent state copies.
 */
struct zllm_mindgit_ops {
	int (*kv_truncate)(uint32_t new_kv_len, void *user);
	int (*state_snapshot)(void *snap_buf, size_t snap_bytes, void *user);
	int (*state_restore)(const void *snap_buf, size_t snap_bytes, void *user);
	int (*state_replay_step)(uint32_t step_idx, uint32_t token_id,
				 const void *step_payload, size_t payload_bytes,
				 void *user);
};

struct zllm_mindgit_step_rec {
	uint32_t token_id;
	uint32_t kv_pos;
	uint32_t payload_off;
	uint32_t payload_len;
};

struct zllm_mindgit {
	struct zllm_mindgit_ops      ops;
	void                        *user;
	void                        *snap_buf;
	size_t                       snap_bytes;
	uint8_t                     *replay_buf;
	size_t                       replay_cap;
	size_t                       replay_used;
	uint32_t                     snap_kv_pos;
	uint32_t                     snap_step_id;
	uint32_t                     journal_len;
	bool                         snap_valid;
	struct zllm_mindgit_step_rec journal[ZLLM_SPEC_MAX_M];
	/* Lifetime telemetry counters. */
	uint32_t                     snapshots_taken;
	uint32_t                     commits_fast;
	uint32_t                     rollbacks;
	uint32_t                     replayed_steps;
};

/* 1/64 Randomized-phase Hardware Reference Judge. */
struct zllm_spec_judge {
	uint64_t rng_state;
	uint32_t epoch_idx;
	uint32_t epoch_phase;        /* Randomized offset in [0, 63] */
	float    cosine_threshold;   /* Default 0.995f */
	bool     require_tok_match;
	uint32_t checks;
	uint32_t agreements;
	uint32_t mismatches;
	uint32_t nan_faults;
	uint32_t drift_faults;
	uint32_t consecutive_faults;
	uint32_t agreement_rate_q16; /* Fixed-point Q16: 65536 = 100.0% */
	float    min_cosine_seen;
	bool     last_fault;
};

/* Online ABBA / BAAB draft-length K auto-tuner. */
struct zllm_spec_autotune {
	uint32_t min_k;
	uint32_t max_k;
	uint32_t cur_k;
	uint32_t cand_k;
	int32_t  search_dir;      /* +1 or -1 */
	uint32_t round_idx;       /* Even = ABBA, odd = BAAB */
	uint32_t slot_in_round;   /* 0..3 within current 4-slot block */
	uint64_t a_tokens;
	uint64_t a_us;
	uint64_t b_tokens;
	uint64_t b_us;
	uint32_t promotions;
	uint32_t rounds_done;
	uint32_t stable_rounds;
	float    improve_margin;  /* Default 0.02f (2% gain to switch) */
};

/* Aggregate speculative decoding counters. */
struct zllm_spec_v2_stats {
	uint32_t batches;
	uint32_t single_steps;
	uint32_t proposed;
	uint32_t accepted;
	uint32_t pld_hits;
	uint32_t mtp_hits;
	uint32_t fast_w4_hits;
	uint32_t tree_hits;
	uint32_t judge_faults;
};

/* PLD n-gram drafter. */
void     zllm_pld_reset(struct zllm_pld_index *idx);
uint32_t zllm_pld_draft(struct zllm_pld_index *idx,
			const uint32_t *prompt, uint32_t n_prompt,
			const uint32_t *gen, uint32_t n_gen,
			uint32_t eos_1, uint32_t eos_2,
			uint32_t k_max, uint32_t *draft_out,
			uint32_t *best_match_out);

/* Unified multi-source draft proposal. */
uint32_t zllm_spec_propose(enum zllm_draft_mode mode,
			   struct zllm_pld_index *pld,
			   zllm_spec_mtp_draft_fn mtp_fn, void *mtp_user,
			   zllm_spec_fast_draft_fn fast_fn, void *fast_user,
			   const uint32_t *prompt, uint32_t n_prompt,
			   const uint32_t *gen, uint32_t n_gen,
			   const float *last_hidden, uint32_t kv_pos,
			   uint32_t eos_1, uint32_t eos_2, uint32_t k_max,
			   uint32_t *draft_out, float *probs_out,
			   enum zllm_draft_mode *chosen_out);

/* Draft tree construction and flattened verification. */
void zllm_draft_tree_init(struct zllm_draft_tree *tree, uint32_t root_token);
int  zllm_draft_tree_add(struct zllm_draft_tree *tree, int16_t parent_idx,
			 uint32_t token_id, float draft_prob);
uint32_t zllm_draft_tree_flatten(const struct zllm_draft_tree *tree,
				 uint32_t *tokens_out, uint16_t *anc_masks_out,
				 uint32_t max_nodes);
uint32_t zllm_spec_verify_tree_greedy(const struct zllm_draft_tree *tree,
				      const uint32_t *target_greedy,
				      uint32_t *accepted_path_out,
				      uint32_t *node_path_out,
				      uint32_t max_path,
				      uint32_t *bonus_or_corr_out);

/* Exact lossless greedy verification. */
uint32_t zllm_spec_verify_greedy(const uint32_t *draft_tokens,
				 const uint32_t *target_greedy,
				 uint32_t k,
				 uint32_t *accepted_out,
				 uint32_t *bonus_or_corr_out);

/* Exact integer-mass conversion & unbiased stochastic rejection sampling. */
int zllm_spec_logits_to_mass(const float *logits, uint32_t vocab_size,
			     float temperature, uint32_t *mass_out);
uint32_t zllm_spec_verify_stochastic(const uint32_t *draft_tokens,
				     const uint32_t *target_masses,
				     const uint32_t *draft_masses,
				     uint32_t k, uint32_t vocab_size,
				     uint64_t *rng_state,
				     uint32_t *accepted_out,
				     uint32_t *bonus_or_corr_out);

/* Active-Prefix Mind-Git single-snapshot + accepted-step replay rollback. */
void zllm_mindgit_init(struct zllm_mindgit *mg,
		       const struct zllm_mindgit_ops *ops, void *user,
		       void *snap_buf, size_t snap_bytes,
		       void *replay_buf, size_t replay_cap);
int  zllm_mindgit_begin_batch(struct zllm_mindgit *mg, uint32_t kv_pos, uint32_t step_id);
int  zllm_mindgit_record_step(struct zllm_mindgit *mg, uint32_t token_id,
			      uint32_t kv_pos, const void *step_payload,
			      size_t payload_bytes);
int  zllm_mindgit_commit_or_rollback(struct zllm_mindgit *mg,
				     uint32_t accepted_steps,
				     uint32_t total_steps);
int  zllm_mindgit_rollback_to_snapshot(struct zllm_mindgit *mg,
				       uint32_t *discarded_steps_out);

/* 1/64 Hardware Reference Judge. */
void zllm_spec_judge_init(struct zllm_spec_judge *judge, uint64_t seed,
			  float cosine_threshold, bool require_tok_match);
bool zllm_spec_judge_should_check(struct zllm_spec_judge *judge, uint32_t step_idx);
bool zllm_spec_judge_record(struct zllm_spec_judge *judge,
			    uint32_t fast_tok, uint32_t ref_tok,
			    float cosine_sim, bool has_nan);

/* Online ABBA / BAAB draft-length K auto-tuner. */
void     zllm_spec_autotune_init(struct zllm_spec_autotune *tuner,
				 uint32_t min_k, uint32_t max_k, uint32_t init_k);
uint32_t zllm_spec_autotune_next_k(const struct zllm_spec_autotune *tuner);
uint32_t zllm_spec_autotune_update(struct zllm_spec_autotune *tuner,
				   uint32_t used_k, uint32_t emitted_tokens,
				   uint64_t elapsed_us);

/* Built-in self-test verifying PLD, greedy/stochastic verify, Mind-Git, Judge, ABBA tuner. */
int zllm_spec_v2_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_SPEC_V2_H */
