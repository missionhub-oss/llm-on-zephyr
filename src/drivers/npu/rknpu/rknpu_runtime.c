/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rknpu_runtime.h"

#ifdef CONFIG_LLM_RKNPU

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/util.h>
#include "llm_engine.h"
#include "rknpu_attn.h"
#include "rknpu_matmul.h"
#include "rknpu_int8.h"
#include "rknpu_w4a8.h"
#include "rknpu_dense.h"
#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"
#include "rknpu_trace.h"

/* The first calls are always validated, later ones periodically */
#define VALIDATE_FIRST_CALLS 8U
#define VALIDATE_PERIOD      32U
/* Offloading stops after this many consecutive rejected or failed calls */
#define MAX_CONSECUTIVE_FAILS 3U

/* Acceptance thresholds against the CPU Q8_0 result */
#define TOL_REL_RMSE 0.035
#define TOL_REL_MAX  0.05
#define TOL_COSINE   0.999

/* Streamed weight tiles hold a multiple of this many output rows */
#define STREAM_N_ALIGN 128U

#ifndef CONFIG_LLM_RKNPU_CORES
#define CONFIG_LLM_RKNPU_CORES 3
#endif

struct rknpu_err {
	double rel_rmse;
	double rel_max;
	double cosine;
	double max_abs;
};

struct rknpu_stats {
	uint64_t requests;
	uint64_t npu_calls;
	uint64_t accepted;
	uint64_t fb_unavailable;
	uint64_t fb_shape;
	uint64_t fb_input;
	uint64_t fb_npu_error;
	uint64_t fb_nonfinite;
	uint64_t fb_rejected;
	uint64_t fb_unverified;
	uint64_t validated;
	uint64_t validation_failed;
	uint64_t weight_loads;
	uint64_t npu_tiles;
	uint64_t npu_cycles;
	uint64_t load_cycles;
	uint64_t rows;
	int      last_rc;
	double   sum_rel_rmse;
	double   worst_rel_rmse;
	double   worst_rel_max;
	double   worst_max_abs;
	double   min_cosine;
};

/* Streaming layout for the all-layer QKV mode inside the first RKNPU_STREAM_SCRATCH_BYTES */
struct rknpu_stream {
	bool     ready;
	uint32_t n;        /* QKV output rows */
	uint32_t n_layers;
	uint32_t tile_n;   /* weight rows per NPU call */
	uint64_t bytes;    /* scratch bytes used by the layout */
	float   *a;        /* [max_m, k] */
	float   *out;      /* [max_m, n] */
	float   *tile_out; /* [max_m, tile_n] */
	float   *b;        /* [tile_n, k] */
};

static struct {
	volatile bool enabled;
	volatile bool all_layers;
	bool          q8;
	bool          dense;
	bool          dense_suspended;
	enum rknpu_dense_mode dense_mode;
	int           dense_error;
	uint64_t      dense_steps;
	uint64_t      dense_batches;
	uint64_t      op_cycles[RKNPU_OP_COUNT];
	uint32_t      core_mask_cfg;
	bool          poll_mode;
	bool          attn_enabled;
	bool          attached;
	bool          tripped;
	bool          pending;
	bool          pending_validate;
	bool          pending_first;
	uint32_t      consecutive_fails;
	uint32_t      layer;
	uint32_t      max_m;
	uint32_t      k;
	uint32_t      n;
	uint32_t      pending_m;
	uint32_t      pending_n;
	uint32_t      pending_layer;
	uint8_t      *scratch;
	uint64_t      scratch_bytes;
	float        *b;
	float        *a;
	float        *out;
	float        *pending_out;
	const uint8_t *loaded_src;
	struct rknpu_stream sm;
	/* All-layer first pass: every layer must pass a CPU comparison before it is trusted */
	uint32_t      verified_layers;
	bool          first_pass_done;
	bool          layer_ok[RKNPU_MAX_LAYERS];
	uint16_t     *packed;
	uint64_t      packed_bytes;
	uint32_t      cached_layers;
	bool          packed_ready[RKNPU_MAX_LAYERS];
	uint32_t      warmup_left;
	struct rknpu_stats st;
} g_rt = {
	.dense_mode = RKNPU_DENSE_W4A8_MIXED,
	.poll_mode = true,
	.attn_enabled = true,
};

struct dequant_job {
	const uint8_t *src;
	float         *dst;
	uint64_t       stride;
	uint64_t       k;
	uint32_t       rows;
	uint32_t       fp16;
};

static inline uint64_t align128(uint64_t v)
{
	return (v + 127ULL) & ~127ULL;
}

static double cycles_to_ms(uint64_t cyc)
{
	return (double)cyc * 1000.0 / (double)sys_clock_hw_cycles_per_sec();
}

static uint32_t default_core_mask(void)
{
	if (CONFIG_LLM_RKNPU_CORES >= 3) {
		return RKNPU_CORE_MASK_ALL;
	}
	if (CONFIG_LLM_RKNPU_CORES == 2) {
		return RKNPU_CORE_MASK_01;
	}
	return RKNPU_CORE_MASK_0;
}

static bool valid_core_mask(uint32_t mask)
{
	return mask == RKNPU_CORE_MASK_0 || mask == RKNPU_CORE_MASK_1 ||
	       mask == RKNPU_CORE_MASK_2 || mask == RKNPU_CORE_MASK_01 ||
	       mask == RKNPU_CORE_MASK_ALL;
}

uint32_t rknpu_runtime_get_core_mask(void)
{
	uint32_t hw = rknpu_active_core_mask();
	uint32_t req = g_rt.core_mask_cfg ? g_rt.core_mask_cfg : default_core_mask();

	if (hw == 0U) {
		return req;
	}
	uint32_t eff = req & hw;

	if (!valid_core_mask(eff)) {
		return hw;
	}
	return eff;
}

int rknpu_runtime_set_core_mask(uint32_t mask)
{
	if (!valid_core_mask(mask)) {
		return -EINVAL;
	}
	int rc = rknpu_device_init();

	if (rc != 0) {
		return rc;
	}
	uint32_t hw = rknpu_active_core_mask();

	if ((mask & hw) != mask) {
		return -ENOTSUP;
	}
	g_rt.core_mask_cfg = mask;
	return 0;
}

bool rknpu_runtime_get_poll(void)
{
	return g_rt.poll_mode;
}

void rknpu_runtime_set_poll(bool poll)
{
	g_rt.poll_mode = poll;
}

uint32_t rknpu_runtime_submit_flags(void)
{
	return g_rt.poll_mode ? RKNPU_SUBMIT_POLL : RKNPU_SUBMIT_IRQ;
}

uint64_t rknpu_runtime_scratch_bytes(uint32_t max_m, uint32_t k, uint32_t n)
{
	return align128((uint64_t)n * k * sizeof(float)) +
	       align128((uint64_t)max_m * k * sizeof(float)) +
	       align128((uint64_t)max_m * n * sizeof(float));
}

int rknpu_runtime_attach(void *scratch, uint64_t scratch_bytes, uint32_t max_m, uint32_t k,
			 uint32_t n, uint32_t layer)
{
	rknpu_runtime_detach();

	if (!scratch || !max_m || max_m > PREFILL_BATCH || !k || k % 32 || !n ||
	    ((uintptr_t)scratch & 127U) != 0U ||
	    scratch_bytes < rknpu_runtime_scratch_bytes(max_m, k, n)) {
		return -EINVAL;
	}

	uint8_t *p = scratch;
	g_rt.scratch = scratch;
	g_rt.scratch_bytes = scratch_bytes;
	g_rt.b = (float *)p;
	p += align128((uint64_t)n * k * sizeof(float));
	g_rt.a = (float *)p;
	p += align128((uint64_t)max_m * k * sizeof(float));
	g_rt.out = (float *)p;
	g_rt.max_m = max_m;
	g_rt.k = k;
	g_rt.n = n;
	g_rt.layer = layer;
	g_rt.attached = true;
	return 0;
}

int rknpu_runtime_attach_qkv(uint32_t n_qkv, uint32_t n_layers)
{
	struct rknpu_stream *sm = &g_rt.sm;

	sm->ready = false;
	if (!g_rt.attached || !n_qkv || !n_layers || n_layers > RKNPU_MAX_LAYERS) {
		return -EINVAL;
	}

	uint64_t k = g_rt.k, max_m = g_rt.max_m;
	uint64_t budget = MIN(g_rt.scratch_bytes, (uint64_t)RKNPU_STREAM_SCRATCH_BYTES);
	uint64_t fixed = align128(max_m * k * sizeof(float)) +
			 align128(max_m * n_qkv * sizeof(float));
	/* Two align128() paddings for the tile buffers */
	uint64_t row_bytes = (k + max_m) * sizeof(float);

	if (fixed + 256ULL >= budget) {
		return -ENOMEM;
	}

	uint64_t tile_max = (budget - fixed - 256ULL) / row_bytes;
	uint64_t tile_n;

	if (tile_max >= n_qkv) {
		tile_n = n_qkv;
	} else {
		tile_max = ROUND_DOWN(tile_max, STREAM_N_ALIGN);
		if (tile_max == 0U) {
			return -ENOMEM;
		}
		/* Balance the tiles so the last NPU call is not a small remainder */
		uint64_t tiles = DIV_ROUND_UP(n_qkv, tile_max);

		tile_n = ROUND_UP(DIV_ROUND_UP(n_qkv, tiles), STREAM_N_ALIGN);
	}

	uint8_t *p = g_rt.scratch;

	sm->a = (float *)p;
	p += align128(max_m * k * sizeof(float));
	sm->out = (float *)p;
	p += align128(max_m * n_qkv * sizeof(float));
	sm->tile_out = (float *)p;
	p += align128(max_m * tile_n * sizeof(float));
	sm->b = (float *)p;
	p += align128(tile_n * k * sizeof(float));

	sm->bytes = (uint64_t)(p - g_rt.scratch);
	if (sm->bytes > budget) {
		return -ENOMEM;
	}
	sm->n = n_qkv;
	sm->n_layers = n_layers;
	sm->tile_n = (uint32_t)tile_n;
	sm->ready = true;
	return 0;
}

void rknpu_runtime_detach(void)
{
	uint32_t saved_mask = g_rt.core_mask_cfg;
	bool saved_poll = g_rt.poll_mode;
	bool saved_attn = g_rt.attn_enabled;

	memset(&g_rt, 0, sizeof(g_rt));
	g_rt.dense_mode = RKNPU_DENSE_W4A8_MIXED;
	g_rt.core_mask_cfg = saved_mask;
	g_rt.poll_mode = saved_poll;
	g_rt.attn_enabled = saved_attn;
	rknpu_dense_attach(NULL, 0, NULL, 0);
}

uint64_t rknpu_runtime_cache_weights(void *base, uint64_t available)
{
	if (!g_rt.sm.ready || g_rt.k != 1024 || g_rt.sm.n % STREAM_N_ALIGN ||
	    g_rt.n % STREAM_N_ALIGN || !base || !IS_ALIGNED((uintptr_t)base, 128)) {
		return 0;
	}
	uint64_t bytes = (uint64_t)g_rt.sm.n * g_rt.k * sizeof(uint16_t);
	uint64_t dense_cap = g_llm.fp16_scales ? ROUND_DOWN(available, 64ULL) : 0ULL;

	/* Reserve all remaining arena for resident dense weight packing and FP16 cache. */
	rknpu_dense_attach(base, dense_cap, g_rt.scratch, g_rt.scratch_bytes);
	g_rt.cached_layers = MIN(available / bytes, g_rt.sm.n_layers);
	g_rt.packed = base;
	g_rt.packed_bytes = dense_cap;
	return MAX(dense_cap, bytes * g_rt.cached_layers);
}

static void reset_first_pass(void)
{
	memset(g_rt.layer_ok, 0, sizeof(g_rt.layer_ok));
	g_rt.verified_layers = 0;
	g_rt.first_pass_done = false;
	g_rt.warmup_left = VALIDATE_FIRST_CALLS;
}

static void print_mode(const char *what)
{
	const struct rknpu_stream *sm = &g_rt.sm;

	if (!g_rt.all_layers) {
		printf("[rknpu] %s: layer %u Q projection, prefill\n", what, g_rt.layer);
	} else if (sm->ready) {
		printf("[rknpu] %s: %s, all %u layers full QKV [%u x %u], prefill, "
		       "%u-row tiles in %llu KiB scratch; every layer is checked on the first pass\n",
		       what, g_rt.q8 ? "INT8" : "FP16", sm->n_layers, sm->n, g_rt.k, sm->tile_n,
		       (unsigned long long)(sm->bytes >> 10));
	} else {
		printf("[rknpu] %s: all layers full QKV, prefill; streaming scratch not attached, "
		       "projections use the CPU\n", what);
	}
}

void rknpu_runtime_enable(bool enable)
{
	if (enable) {
		g_rt.tripped = false;
		g_rt.consecutive_fails = 0;
		reset_first_pass();
	}
	g_rt.enabled = enable;
	print_mode(enable ? "runtime enabled" : "runtime disabled");
}

bool rknpu_runtime_ready(bool all)
{
	return g_rt.attached && (!all || g_rt.sm.ready);
}

void rknpu_runtime_set_mode(bool all_layers, bool q8)
{
	rknpu_device_profile_reset();
	if (g_rt.all_layers != all_layers || g_rt.q8 != q8) {
		rknpu_runtime_reset_stats();
	}
	/* The streaming layout and the single projection share scratch. */
	g_rt.loaded_src = NULL;
	g_rt.tripped = false;
	g_rt.consecutive_fails = 0;
	reset_first_pass();
	g_rt.all_layers = all_layers;
	g_rt.q8 = q8;
}

void rknpu_runtime_reset_stats(void)
{
	memset(&g_rt.st, 0, sizeof(g_rt.st));
	memset(g_rt.op_cycles, 0, sizeof(g_rt.op_cycles));
	g_rt.dense_steps = 0;
	g_rt.dense_batches = 0;
	rknpu_w4a8_cert_reset_stats();
	rknpu_attn_reset_stats();
	rknpu_device_profile_reset();
}

bool rknpu_runtime_dense(void)
{
	return g_rt.dense && !g_rt.dense_suspended;
}

bool rknpu_runtime_dense_wants_f32(void)
{
	return rknpu_runtime_dense() && rknpu_dense_mode_wants_f32(g_rt.dense_mode);
}

bool rknpu_runtime_dense_has_ffn(void)
{
	return rknpu_runtime_dense() && rknpu_dense_mode_has_ffn(g_rt.dense_mode);
}

bool rknpu_runtime_dense_has_ffn_layer(uint32_t layer)
{
	return rknpu_runtime_dense() && rknpu_dense_mode_has_ffn_layer(g_rt.dense_mode, layer);
}

bool rknpu_runtime_dense_has_ffn_layer_m(uint32_t layer, uint32_t m)
{
	return rknpu_runtime_dense() && rknpu_dense_mode_has_ffn_layer_m(g_rt.dense_mode, layer, m);
}

bool rknpu_runtime_has_lmhead_argmax(void)
{
	return rknpu_runtime_dense() && rknpu_dense_mode_has_lmhead_argmax(g_rt.dense_mode);
}

enum rknpu_dense_mode rknpu_runtime_dense_mode(void)
{
	return g_rt.dense_mode;
}

void rknpu_runtime_dense_suspend(bool suspend)
{
	g_rt.dense_suspended = suspend;
}

int rknpu_runtime_dense_enable_mode(enum rknpu_dense_mode mode)
{
	if (!rknpu_dense_ready()) {
		return -ENOMEM;
	}
	int rc = rknpu_device_init();

	if (rc != 0) {
		return rc;
	}
	uint32_t mask = rknpu_runtime_get_core_mask();

	memset(g_rt.packed_ready, 0, sizeof(g_rt.packed_ready));
	rc = rknpu_dense_prepare(mode, mask);
	if (rc != 0) {
		return rc;
	}

	g_rt.enabled = false;
	g_rt.dense = true;
	g_rt.dense_suspended = false;
	g_rt.dense_mode = mode;
	g_rt.dense_error = 0;
	rknpu_runtime_reset_stats();
	return 0;
}

int rknpu_runtime_dense_enable(bool enable)
{
	if (enable) {
		return rknpu_runtime_dense_enable_mode(RKNPU_DENSE_W4A8_MIXED);
	}
	g_rt.enabled = false;
	g_rt.dense = false;
	g_rt.dense_suspended = false;
	g_rt.dense_error = 0;
	rknpu_runtime_reset_stats();
	return 0;
}

int rknpu_runtime_dense_error(void)
{
	return g_rt.dense_error;
}

void rknpu_runtime_linear(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
			  uint32_t m, uint32_t k, uint32_t n, uint32_t ldo)
{
	if (g_rt.dense_error) {
		return;
	}
	enum rknpu_layer_op op = RKNPU_OP_QKV;
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run(w, xq, xs, out, m, k, n, ldo,
				 rknpu_runtime_get_core_mask(),
				 rknpu_runtime_submit_flags(), &op);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	if (op < RKNPU_OP_COUNT) {
		g_rt.op_cycles[op] += elapsed;
	}
	g_rt.st.npu_calls++;
	if (rc) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense error %d at M=%u K=%u N=%u\n", rc, m, k, n);
		return;
	}
	if (m == 1) {
		g_rt.dense_steps++;
	} else {
		g_rt.dense_batches++;
	}
	g_rt.st.accepted++;
}

void rknpu_runtime_linear_f32(const uint8_t *w, const float *a, uint32_t lda, float *out,
			      uint32_t m, uint32_t k, uint32_t n, uint32_t ldo,
			      bool add_residual)
{
	if (g_rt.dense_error) {
		return;
	}
	enum rknpu_layer_op op = RKNPU_OP_QKV;
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_f32(w, a, lda, out, m, k, n, ldo,
				     rknpu_runtime_get_core_mask(),
				     rknpu_runtime_submit_flags(),
				     add_residual, &op);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	if (op < RKNPU_OP_COUNT) {
		g_rt.op_cycles[op] += elapsed;
	}
	g_rt.st.npu_calls++;
	if (rc) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense error %d at M=%u K=%u N=%u\n", rc, m, k, n);
		return;
	}
	if (m == 1) {
		g_rt.dense_steps++;
	} else {
		g_rt.dense_batches++;
	}
	g_rt.st.accepted++;
}

void rknpu_runtime_ffn(const uint8_t *w_gate_up, const uint8_t *w_down,
		       const float *x, uint32_t ldx, float *out, uint32_t ldo,
		       uint32_t m, uint32_t dim, uint32_t hidden_dim, bool add_residual)
{
	if (g_rt.dense_error) {
		return;
	}
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_ffn_f32(w_gate_up, w_down, x, ldx, out, ldo, m,
					 dim, hidden_dim,
					 rknpu_runtime_get_core_mask(),
					 rknpu_runtime_submit_flags(),
					 add_residual);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	g_rt.op_cycles[RKNPU_OP_FFN] += elapsed;
	/* Count Gate+Up and Down as 2 linear projections in dense stats. */
	g_rt.st.npu_calls += 2U;
	if (rc) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense FFN error %d at M=%u dim=%u hidden=%u\n",
		       rc, m, dim, hidden_dim);
		return;
	}
	if (m == 1) {
		g_rt.dense_steps += 2U;
	} else {
		g_rt.dense_batches += 2U;
	}
	g_rt.st.accepted += 2U;
}

int rknpu_runtime_lmhead_argmax_seeded(const float *x, uint32_t m, uint32_t lda,
				       const uint32_t *draft_seeds, uint32_t *argmax_out)
{
	if (g_rt.dense_error) {
		return g_rt.dense_error;
	}
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_lmhead_argmax_seeded(x, m, lda, draft_seeds, argmax_out);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	g_rt.op_cycles[RKNPU_OP_LMHEAD] += elapsed;
	g_rt.st.npu_calls++;
	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense lmhead argmax error %d at M=%u\n", rc, m);
		return rc;
	}
	if (m == 1U) {
		g_rt.dense_steps++;
	} else {
		g_rt.dense_batches++;
	}
	g_rt.st.accepted++;
	return 0;
}

int rknpu_runtime_lmhead_argmax(const float *x, uint32_t m, uint32_t lda,
				uint32_t *argmax_out)
{
	return rknpu_runtime_lmhead_argmax_seeded(x, m, lda, NULL, argmax_out);
}

void rknpu_runtime_rmsnorm_linear_f32(const uint8_t *w, const float *x_raw,
				      const float *norm_w, float rms_eps, float *out,
				      uint32_t k, uint32_t n, uint32_t ldo, bool add_residual)
{
	if (g_rt.dense_error) {
		return;
	}
	enum rknpu_layer_op op = RKNPU_OP_QKV;
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_rmsnorm_f32(w, x_raw, norm_w, rms_eps, out, k, n, ldo,
					     rknpu_runtime_get_core_mask(),
					     rknpu_runtime_submit_flags(),
					     add_residual, &op);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	if (op < RKNPU_OP_COUNT) {
		g_rt.op_cycles[op] += elapsed;
	}
	g_rt.st.npu_calls++;
	if (rc) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense rmsnorm linear error %d at K=%u N=%u\n", rc, k, n);
		return;
	}
	g_rt.dense_steps++;
	g_rt.st.accepted++;
}

void rknpu_runtime_rmsnorm_ffn(const uint8_t *w_gate_up, const uint8_t *w_down,
			       const float *x_raw, const float *norm_w, float rms_eps,
			       float *out, uint32_t ldo, uint32_t dim, uint32_t hidden_dim,
			       bool add_residual)
{
	if (g_rt.dense_error) {
		return;
	}
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_rmsnorm_ffn_f32(w_gate_up, w_down, x_raw, norm_w, rms_eps,
						 out, ldo, dim, hidden_dim,
						 rknpu_runtime_get_core_mask(),
						 rknpu_runtime_submit_flags(),
						 add_residual);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	g_rt.op_cycles[RKNPU_OP_FFN] += elapsed;
	g_rt.st.npu_calls += 2U;
	if (rc) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense rmsnorm FFN error %d at dim=%u hidden=%u\n",
		       rc, dim, hidden_dim);
		return;
	}
	g_rt.dense_steps += 2U;
	g_rt.st.accepted += 2U;
}

int rknpu_runtime_rmsnorm_lmhead_argmax(const float *x_raw, const float *norm_w,
					float rms_eps, uint32_t *argmax_out)
{
	if (g_rt.dense_error) {
		return g_rt.dense_error;
	}
	uint64_t start = k_cycle_get_64();
	int rc = rknpu_dense_run_rmsnorm_lmhead_argmax(x_raw, norm_w, rms_eps, argmax_out);
	uint64_t elapsed = k_cycle_get_64() - start;

	g_rt.st.npu_cycles += elapsed;
	g_rt.op_cycles[RKNPU_OP_LMHEAD] += elapsed;
	g_rt.st.npu_calls++;
	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] dense rmsnorm lmhead argmax error %d\n", rc);
		return rc;
	}
	g_rt.dense_steps++;
	g_rt.st.accepted++;
	return 0;
}

bool rknpu_runtime_attn_enabled(void)
{
	return rknpu_runtime_dense_wants_f32() && g_rt.attn_enabled && rknpu_dense_attn_ready();
}

bool rknpu_runtime_get_attn(void)
{
	return g_rt.attn_enabled;
}

void rknpu_runtime_set_attn(bool enable)
{
	g_rt.attn_enabled = enable;
}

void rknpu_runtime_attn_reset(void)
{
	rknpu_dense_attn_reset();
}

void rknpu_runtime_attn_truncate(uint32_t new_len)
{
	int rc = rknpu_dense_attn_truncate(new_len);

	if (rc != 0 && !g_rt.dense_error) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn KV truncate(%u) error %d\n", new_len, rc);
	}
}

void rknpu_runtime_attn_kv_append(uint32_t layer, uint32_t pos, uint32_t m,
				  const float *k_f32, uint32_t ldk,
				  const float *v_f32, uint32_t ldv)
{
	if (g_rt.dense_error) {
		return;
	}
	int rc = rknpu_dense_attn_kv_append(layer, pos, m, k_f32, ldk, v_f32, ldv);

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn KV append error %d (layer=%u pos=%u m=%u)\n",
		       rc, layer, pos, m);
	}
}

void rknpu_runtime_attn_prefill(uint32_t layer, uint32_t pos, uint32_t m,
				const float *q_f32, uint32_t ldq,
				float *out_f32, uint32_t ldo)
{
	if (g_rt.dense_error) {
		return;
	}
	rknpu_trace_npu(OP_NPU_ATTN);
	int rc = rknpu_dense_attn_prefill(layer, pos, m, q_f32, ldq, out_f32, ldo,
					  rknpu_runtime_get_core_mask(),
					  rknpu_runtime_submit_flags());

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn NPU prefill error %d (layer=%u pos=%u m=%u)\n",
		       rc, layer, pos, m);
	}
}

void rknpu_runtime_attn_decode(uint32_t layer, uint32_t pos,
			       const float *q_f32, float *out_f32)
{
	if (g_rt.dense_error) {
		return;
	}
	int rc = rknpu_dense_attn_decode(layer, pos, q_f32, out_f32);

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn FP16 decode error %d (layer=%u pos=%u)\n",
		       rc, layer, pos);
	}
}

void rknpu_runtime_attn_decode_batch(uint32_t layer, uint32_t pos, uint32_t m,
				     const float *q_f32, uint32_t ldq,
				     float *out_f32, uint32_t ldo)
{
	if (g_rt.dense_error) {
		return;
	}
	int rc = rknpu_dense_attn_decode_batch(layer, pos, m, q_f32, ldq, out_f32, ldo);

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn FP16 decode_batch error %d (layer=%u pos=%u m=%u)\n",
		       rc, layer, pos, m);
	}
}

int rknpu_runtime_attn_kv_append_decode_heads(uint32_t layer, uint32_t pos,
					      uint32_t h_start, uint32_t h_end,
					      const float *q_f32, const float *k_f32,
					      const float *v_f32, float *out_f32)
{
	if (g_rt.dense_error) {
		return g_rt.dense_error;
	}
	return rknpu_dense_attn_kv_append_decode_heads(layer, pos, h_start, h_end,
						       q_f32, k_f32, v_f32, out_f32);
}

void rknpu_runtime_attn_kv_commit(uint32_t layer, uint32_t pos, uint32_t end_pos)
{
	rknpu_dense_attn_kv_commit(layer, pos, end_pos);
}

void rknpu_runtime_attn_prefill_range(uint32_t layer, uint32_t kv_base,
				      uint32_t rel_pos, uint32_t m,
				      const float *q_f32, uint32_t ldq,
				      float *out_f32, uint32_t ldo)
{
	if (g_rt.dense_error) {
		return;
	}
	rknpu_trace_npu(OP_NPU_ATTN);
	int rc = rknpu_dense_attn_prefill_range(layer, kv_base, rel_pos, m,
						q_f32, ldq, out_f32, ldo,
						rknpu_runtime_get_core_mask(),
						rknpu_runtime_submit_flags());

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn NPU prefill_range error %d (layer=%u base=%u pos=%u m=%u)\n",
		       rc, layer, kv_base, rel_pos, m);
	}
}

void rknpu_runtime_attn_decode_range(uint32_t layer, uint32_t kv_base,
				     uint32_t rel_pos,
				     const float *q_f32, float *out_f32)
{
	if (g_rt.dense_error) {
		return;
	}
	int rc = rknpu_dense_attn_decode_range(layer, kv_base, rel_pos, q_f32, out_f32);

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn FP16 decode_range error %d (layer=%u base=%u pos=%u)\n",
		       rc, layer, kv_base, rel_pos);
	}
}

void rknpu_runtime_attn_decode_batch_range(uint32_t layer, uint32_t kv_base,
					   uint32_t rel_pos, uint32_t m,
					   const float *q_f32, uint32_t ldq,
					   float *out_f32, uint32_t ldo)
{
	if (g_rt.dense_error) {
		return;
	}
	int rc = rknpu_dense_attn_decode_batch_range(layer, kv_base, rel_pos, m,
						     q_f32, ldq, out_f32, ldo);

	if (rc != 0) {
		g_rt.dense_error = rc;
		printk("[rknpu] attn FP16 decode_batch_range error %d (layer=%u base=%u pos=%u m=%u)\n",
		       rc, layer, kv_base, rel_pos, m);
	}
}

int rknpu_runtime_attn_kv_append_decode_heads_range(uint32_t layer, uint32_t kv_base,
						    uint32_t rel_pos,
						    uint32_t h_start, uint32_t h_end,
						    const float *q_f32, const float *k_f32,
						    const float *v_f32, float *out_f32)
{
	if (g_rt.dense_error) {
		return g_rt.dense_error;
	}
	return rknpu_dense_attn_kv_append_decode_heads_range(layer, kv_base, rel_pos,
							     h_start, h_end,
							     q_f32, k_f32, v_f32, out_f32);
}

static void note_failure(void)
{
	if (++g_rt.consecutive_fails >= MAX_CONSECUTIVE_FAILS && !g_rt.tripped) {
		g_rt.tripped = true;
		printf("[rknpu] %u consecutive failures, offload stopped; "
		       "call rknpu_runtime_enable(true) to retry\n", g_rt.consecutive_fails);
	}
}

/* A layer that fails before its first verified result stops the offload at once */
static void note_first_pass_failure(uint32_t layer, const char *reason)
{
	g_rt.consecutive_fails++;
	if (!g_rt.tripped) {
		g_rt.tripped = true;
		printf("[rknpu] all-layer QKV first pass failed at layer %u (%s), offload stopped; "
		       "call rknpu_runtime_enable(true) to retry\n", layer, reason);
	}
}

static void dequant_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct dequant_job *job = arg;
	uint32_t r0 = (uint32_t)((uint64_t)job->rows * tid / nt);
	uint32_t r1 = (uint32_t)((uint64_t)job->rows * (tid + 1U) / nt);

	for (uint32_t r = r0; r < r1; r++) {
		dequant_row_q8_0_arm64(job->src + (uint64_t)r * job->stride,
				       job->dst + (uint64_t)r * job->k, job->k, job->fp16);
	}
}

static void dequant_rows(const uint8_t *src, float *dst, uint32_t rows, bool fp16_scales)
{
	uint64_t t0 = k_cycle_get_64();
	struct dequant_job job = {
		.src = src,
		.dst = dst,
		.k = g_rt.k,
		.stride = (uint64_t)g_rt.k + (g_rt.k >> (fp16_scales ? 4U : 3U)),
		.rows = rows,
		.fp16 = fp16_scales ? 1U : 0U,
	};

	RKNPU_TRACE_CPU(OP_DEQUANT, rows, tp_run_parallel(dequant_work, &job));
	g_rt.st.weight_loads++;
	g_rt.st.load_cycles += k_cycle_get_64() - t0;
}

static void load_weights(const uint8_t *w_rows, bool fp16_scales)
{
	if (g_rt.loaded_src == w_rows) {
		return;
	}
	dequant_rows(w_rows, g_rt.b, g_rt.n, fp16_scales);
	g_rt.loaded_src = w_rows;
}

static int timed_matmul(const float *a, const float *b, float *out, uint32_t m, uint32_t n)
{
	uint64_t t0 = k_cycle_get_64();
	int rc = rknpu_matmul(a, b, out, (int)m, (int)g_rt.k, (int)n);

	g_rt.st.npu_cycles += k_cycle_get_64() - t0;
	g_rt.st.npu_tiles++;
	return rc;
}

/* Full QKV through the bounded scratch: dequantize one weight tile, multiply, scatter */
static int run_stream(const uint8_t *w_rows, bool fp16_scales, uint32_t m)
{
	const struct rknpu_stream *sm = &g_rt.sm;
	uint64_t stride = (uint64_t)g_rt.k + (g_rt.k >> (fp16_scales ? 4U : 3U));

	/* The tiles overlay the cached layer-0 Q weights */
	g_rt.loaded_src = NULL;

	for (uint32_t n0 = 0; n0 < sm->n; n0 += sm->tile_n) {
		uint32_t cn = MIN(sm->tile_n, sm->n - n0);

		dequant_rows(w_rows + (uint64_t)n0 * stride, sm->b, cn, fp16_scales);

		int rc = timed_matmul(sm->a, sm->b, sm->tile_out, m, cn);

		if (rc != 0) {
			return rc;
		}
		for (uint32_t t = 0; t < m; t++) {
			memcpy(sm->out + (uint64_t)t * sm->n + n0, sm->tile_out + (uint64_t)t * cn,
			       (size_t)cn * sizeof(float));
		}
	}
	return 0;
}

/* Q rows are the prefix of the same layer's QKV matrix in both modes. */
static int run_cached(uint32_t layer, const uint8_t *weights, bool fp16, uint32_t m)
{
	const struct rknpu_stream *sm = &g_rt.sm;
	uint16_t *packed = g_rt.packed + (uint64_t)layer * sm->n * g_rt.k;
	uint64_t stride = g_rt.k + (g_rt.k >> (fp16 ? 4U : 3U));

	if (!g_rt.packed_ready[layer]) {
		g_rt.loaded_src = NULL;
		for (uint32_t row = 0; row < sm->n; row += sm->tile_n) {
			uint32_t rows = MIN(sm->tile_n, sm->n - row);
			dequant_rows(weights + row * stride, sm->b, rows, fp16);
			int rc = rknpu_pack_weights(sm->b, packed + (uint64_t)row * g_rt.k,
						    g_rt.k, rows);
			if (rc) {
				return rc;
			}
		}
		g_rt.packed_ready[layer] = true;
	}

	uint32_t cols = g_rt.all_layers ? sm->n : g_rt.n;
	uint32_t mask = rknpu_runtime_get_core_mask();
	uint32_t flags = rknpu_runtime_submit_flags();
	int rc = 0;
	uint64_t start = k_cycle_get_64();

	for (uint32_t m0 = 0; m0 < m && rc == 0; m0 += 16U) {
		uint32_t mc = MIN(16U, m - m0);

		rc = rknpu_matmul_packed_masked(sm->a + (size_t)m0 * g_rt.k, packed,
						sm->out + (size_t)m0 * cols,
						(int)mc, (int)g_rt.k, (int)cols, mask, flags);
	}
	g_rt.st.npu_cycles += k_cycle_get_64() - start;
	g_rt.st.npu_tiles++;
	return rc;
}

/*
 * Q8_0 has a separate scale per 32 coefficients. Accumulate each block
 * only after applying both scales, never one global scale for the row.
 */
static int run_q8(const uint8_t *weights, bool fp16, uint32_t m)
{
	enum { block = 32, columns = RKNPU_INT8_BLOCK_COLUMNS };
	const struct rknpu_stream *sm = &g_rt.sm;
	const uint32_t k = g_rt.k;
	const uint32_t blocks = k / block;
	const uint32_t scale_size = fp16 ? sizeof(__fp16) : sizeof(float);
	const uint32_t stride = k + blocks * scale_size;
	static int8_t input[PREFILL_BATCH][block];
	static int8_t rows[columns][block];
	static int32_t dots[PREFILL_BATCH * columns];

	if (k != 1024 || sm->n % STREAM_N_ALIGN) {
		return -ENOTSUP;
	}
	uint64_t trace = rknpu_trace_start();
	for (uint32_t t = 0; t < m; ++t) {
		quantize_x_q8_0_arm64(sm->a + t * k, g_llm.prefill_xq + t * k,
				      g_llm.prefill_xs + t * blocks, k);
	}
	rknpu_trace_end(trace, RKNPU_TRK_CPU, OP_QUANT, m);
	memset(sm->out, 0, (size_t)m * sm->n * sizeof(float));
	for (uint32_t b = 0; b < blocks; ++b) {
		for (uint32_t t = 0; t < m; ++t) {
			memcpy(input[t], g_llm.prefill_xq + t * k + b * block, block);
		}
		for (uint32_t col = 0; col < sm->n; col += columns) {
			static float scales[columns];
			uint32_t width = MIN(columns, sm->n - col);

			for (uint32_t j = 0; j < width; ++j) {
				const uint8_t *row = weights + (size_t)(col + j) * stride;
				const uint8_t *scale = row + k + b * scale_size;

				memcpy(rows[j], row + b * block, block);
				if (fp16) {
					__fp16 value;
					memcpy(&value, scale, sizeof(value));
					scales[j] = value;
				} else {
					memcpy(&scales[j], scale, sizeof(float));
				}
			}
			uint64_t start = k_cycle_get_64();
			int rc = rknpu_int8_matmul(input[0], rows[0], dots, m, block, width);

			g_rt.st.npu_cycles += k_cycle_get_64() - start;
			g_rt.st.npu_tiles++;
			if (rc) {
				return rc;
			}
			trace = rknpu_trace_start();
			for (uint32_t t = 0; t < m; ++t) {
				float xs = g_llm.prefill_xs[t * blocks + b];
				float *out = sm->out + (size_t)t * sm->n + col;

				for (uint32_t j = 0; j < width; ++j) {
					out[j] = fmaf((float)dots[t * width + j], xs * scales[j], out[j]);
				}
			}
			rknpu_trace_end(trace, RKNPU_TRK_CPU, OP_DEQUANT, m);
		}
	}
	return 0;
}

static bool all_finite(const float *x, uint64_t count)
{
	for (uint64_t i = 0; i < count; i++) {
		if (!isfinite(x[i])) {
			return false;
		}
	}
	return true;
}

bool rknpu_runtime_run(uint32_t layer, const uint8_t *w_rows, bool fp16_scales, const float *a,
		       uint64_t lda, uint32_t m)
{
	g_rt.pending = false;
	g_rt.pending_validate = false;
	g_rt.pending_first = false;

	bool all = g_rt.all_layers;

	if (!g_rt.enabled || (!all && layer != g_rt.layer)) {
		return false;
	}

	struct rknpu_stats *st = &g_rt.st;
	const struct rknpu_stream *sm = &g_rt.sm;

	st->requests++;
	if (!g_rt.attached || g_rt.tripped || (all && !sm->ready)) {
		st->fb_unavailable++;
		return false;
	}
	if (!a || !w_rows || lda < g_rt.k || m < 2U || m > g_rt.max_m || (all && layer >= sm->n_layers)) {
		st->fb_shape++;
		return false;
	}

	bool cached = layer < g_rt.cached_layers;
	float *a_buf = all || cached ? sm->a : g_rt.a;

	for (uint32_t t = 0; t < m; t++) {
		memcpy(a_buf + (uint64_t)t * g_rt.k, a + (uint64_t)t * lda,
		       (size_t)g_rt.k * sizeof(float));
	}
	/* A nonfinite activation is not an NPU fault; the CPU path handles it as before */
	if (!all_finite(a_buf, (uint64_t)m * g_rt.k)) {
		st->fb_input++;
		return false;
	}

	bool first = all && !g_rt.layer_ok[layer];
	bool validate = first || g_rt.warmup_left || st->npu_calls % VALIDATE_PERIOD == 0;
	int rc;

	if (g_rt.q8) {
		rc = run_q8(w_rows, fp16_scales, m);
	} else if (cached) {
		rc = run_cached(layer, w_rows, fp16_scales, m);
	} else if (all) {
		rc = run_stream(w_rows, fp16_scales, m);
	} else {
		load_weights(w_rows, fp16_scales);
		rc = timed_matmul(g_rt.a, g_rt.b, g_rt.out, m, g_rt.n);
	}

	st->npu_calls++;
	st->last_rc = rc;
	if (rc != 0) {
		st->fb_npu_error++;
		if (first) {
			note_first_pass_failure(layer, "NPU error");
		} else {
			note_failure();
		}
		return false;
	}

	g_rt.pending = true;
	g_rt.pending_validate = validate;
	g_rt.pending_first = first;
	g_rt.pending_m = m;
	g_rt.pending_n = all ? sm->n : g_rt.n;
	g_rt.pending_out = all || cached ? sm->out : g_rt.out;
	g_rt.pending_layer = layer;
	return true;
}

bool rknpu_runtime_validating(void)
{
	return g_rt.pending && g_rt.pending_validate;
}

uint32_t rknpu_runtime_pending_cols(void)
{
	return g_rt.pending ? g_rt.pending_n : 0U;
}

static void measure(const float *got, const float *ref, uint64_t ldr, uint32_t m, uint32_t n,
		    struct rknpu_err *e)
{
	/* Keep outlier tokens from masking errors in lower-energy rows. */
	*e = (struct rknpu_err){.cosine = 1.0};
	for (uint32_t i = 0; i < m; i++) {
		double sum_e2 = 0.0, sum_r2 = 0.0, sum_g2 = 0.0, dot = 0.0;
		double max_abs = 0.0, ref_max = 0.0;
		const float *g = got + (uint64_t)i * n;
		const float *r = ref + (uint64_t)i * ldr;

		if (!all_finite(r, n)) {
			e->cosine = -1.0;
			return;
		}
		for (uint32_t j = 0; j < n; j++) {
			double gv = g[j], rv = r[j], d = gv - rv;

			sum_e2 += d * d;
			sum_r2 += rv * rv;
			sum_g2 += gv * gv;
			dot += gv * rv;
			if (fabs(d) > max_abs) {
				max_abs = fabs(d);
			}
			if (fabs(rv) > ref_max) {
				ref_max = fabs(rv);
			}
		}
		double cosine = sum_g2 && sum_r2 ? dot / sqrt(sum_g2 * sum_r2)
						  : (sum_g2 == sum_r2 ? 1.0 : 0.0);
		e->max_abs = fmax(e->max_abs, max_abs);
		e->rel_max = fmax(e->rel_max, max_abs / fmax(ref_max, 1e-12));
		e->rel_rmse = fmax(e->rel_rmse, sqrt(sum_e2 / fmax(sum_r2, 1e-24)));
		e->cosine = fmin(e->cosine, cosine);
	}
}

bool rknpu_runtime_commit(float *dst, uint64_t ldd, const float *ref, uint64_t ldr)
{
	if (!g_rt.pending) {
		return false;
	}
	g_rt.pending = false;

	struct rknpu_stats *st = &g_rt.st;
	uint32_t m = g_rt.pending_m, n = g_rt.pending_n, layer = g_rt.pending_layer;
	const float *out = g_rt.pending_out;
	bool first = g_rt.pending_first;
	const char *reason = NULL;

	if (!dst || ldd < n || (ref && ldr < n)) {
		st->fb_shape++;
		return false;
	}
	if (!all_finite(out, (uint64_t)m * n)) {
		st->fb_nonfinite++;
		reason = "nonfinite output";
	} else if (ref) {
		struct rknpu_err e;

		measure(out, ref, ldr, m, n, &e);
		st->validated++;
		st->sum_rel_rmse += e.rel_rmse;
		st->worst_rel_rmse = fmax(st->worst_rel_rmse, e.rel_rmse);
		st->worst_rel_max = fmax(st->worst_rel_max, e.rel_max);
		st->worst_max_abs = fmax(st->worst_max_abs, e.max_abs);
		st->min_cosine = st->validated == 1 ? e.cosine : fmin(st->min_cosine, e.cosine);
		if (!(e.rel_rmse <= TOL_REL_RMSE && e.rel_max <= TOL_REL_MAX && e.cosine >= TOL_COSINE)) {
			st->validation_failed++;
			st->fb_rejected++;
			reason = "CPU comparison rejected";
			if (first) {
				printf("[rknpu] layer %u QKV: rel_rmse=%.3e rel_max=%.3e "
				       "cosine=%.6f\n", layer, e.rel_rmse, e.rel_max, e.cosine);
			}
		}
	} else if (g_rt.pending_validate) {
		/* A result that had to be checked is never accepted unchecked */
		st->fb_unverified++;
		reason = "no CPU reference";
	}

	if (reason) {
		if (first) {
			note_first_pass_failure(layer, reason);
		} else {
			note_failure();
		}
		return false;
	}

	for (uint32_t t = 0; t < m; t++) {
		memcpy(dst + (uint64_t)t * ldd, out + (uint64_t)t * n, (size_t)n * sizeof(float));
	}
	st->accepted++;
	if (g_rt.warmup_left) {
		g_rt.warmup_left--;
	}
	st->rows += m;
	g_rt.consecutive_fails = 0;

	if (first && !g_rt.layer_ok[layer]) {
		g_rt.layer_ok[layer] = true;
		if (++g_rt.verified_layers == g_rt.sm.n_layers && !g_rt.first_pass_done) {
			g_rt.first_pass_done = true;
			printf("[rknpu] all-layer QKV first pass verified on all %u layers "
			       "(worst rel_rmse=%.3e, min cosine=%.6f)\n", g_rt.verified_layers,
			       st->worst_rel_rmse, st->min_cosine);
		}
	}
	return true;
}

void rknpu_runtime_stats(void)
{
	const struct rknpu_stats *st = &g_rt.st;
	const struct rknpu_stream *sm = &g_rt.sm;
	uint64_t fallbacks = st->fb_unavailable + st->fb_shape + st->fb_input + st->fb_npu_error +
			     st->fb_nonfinite + st->fb_rejected + st->fb_unverified;
	const char *state = g_rt.enabled ? "enabled" : "disabled";
	const char *stopped = g_rt.tripped ? " (stopped)" : "";
	const char *scratch = g_rt.attached ? "scratch attached" : "no scratch";
	struct rknpu_device_stats ds;

	rknpu_device_get_stats(&ds);
	const char *mode_str = g_rt.dense
			       ? rknpu_dense_mode_name(g_rt.dense_mode)
			       : (g_rt.all_layers ? (g_rt.q8 ? "all-q8" : "all-fp16") : "layer0-q");

	printf("[rknpu] config mode=%s clock_mhz=%u clock_src=%s core_mask=0x%x submit_mode=%s dpu=%s\n",
	       mode_str, ds.clock_mhz, ds.clock_scmi ? "scmi" : "cru",
	       rknpu_runtime_get_core_mask(), g_rt.poll_mode ? "poll" : "irq",
	       rknpu_dpu_policy_name(rknpu_dpu_get_policy()));

	rknpu_device_profile_print();
	if (!st->npu_calls) {
		printf("[rknpu] no NPU calls\n");
	} else if (!st->accepted) {
		printf("[rknpu] no NPU result used\n");
	}
	if (g_rt.dense) {
		uint64_t submits = 0U;
		uint64_t chained_tasks = 0U;
		uint64_t wait_cyc = 0U;

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (ds.core[c].submissions > submits) {
				submits = ds.core[c].submissions;
			}
			chained_tasks += ds.core[c].chained_tasks;
			if (ds.core[c].wait_cycles > wait_cyc) {
				wait_cyc = ds.core[c].wait_cycles;
			}
		}

		uint64_t total_us = k_cyc_to_us_floor64(st->npu_cycles);
		uint64_t npu_us = k_cyc_to_us_floor64(wait_cyc);
		uint64_t dequant_us = total_us > npu_us ? (total_us - npu_us) : 0U;
		double avg_tasks = submits ? ((double)chained_tasks / (double)submits) : 0.0;

		printf("[rknpu] dense linear: mode=%s single=%llu batched=%llu submits=%llu "
		       "chained_tasks=%llu avg_tasks_per_submit=%.2f pack_us=%llu npu_us=%llu "
		       "dequant_us=%llu error=%d (CPU fallback disabled)\n",
		       rknpu_dense_mode_name(g_rt.dense_mode),
		       (unsigned long long)g_rt.dense_steps,
		       (unsigned long long)g_rt.dense_batches,
		       (unsigned long long)submits,
		       (unsigned long long)chained_tasks,
		       avg_tasks,
		       (unsigned long long)rknpu_dense_pack_us(),
		       (unsigned long long)npu_us,
		       (unsigned long long)dequant_us,
		       g_rt.dense_error);

		double qkv_ms = cycles_to_ms(g_rt.op_cycles[RKNPU_OP_QKV]);
		double oproj_ms = cycles_to_ms(g_rt.op_cycles[RKNPU_OP_OPROJ]);
		double ffn_ms = cycles_to_ms(g_rt.op_cycles[RKNPU_OP_FFN]);
		double lmhead_ms = cycles_to_ms(g_rt.op_cycles[RKNPU_OP_LMHEAD]);
		double total_ms = qkv_ms + oproj_ms + ffn_ms + lmhead_ms;

		printf("[rknpu] layers total_ms=%.3f qkv_ms=%.3f oproj_ms=%.3f "
		       "ffn_ms=%.3f lmhead_ms=%.3f\n",
		       total_ms, qkv_ms, oproj_ms, ffn_ms, lmhead_ms);
		{
			struct rknpu_attn_stats as;

			rknpu_attn_get_stats(&as);
			printf("[rknpu] attn enabled=%u ready=%u prefill_calls=%llu "
			       "prefill_tokens=%llu decode_calls=%llu qk_ms=%.3f pv_ms=%.3f "
			       "kv_append_ms=%.3f\n",
			       g_rt.attn_enabled ? 1U : 0U,
			       rknpu_dense_attn_ready() ? 1U : 0U,
			       (unsigned long long)as.prefill_calls,
			       (unsigned long long)as.prefill_tokens,
			       (unsigned long long)as.decode_calls,
			       (double)as.qk_hw_ns / 1e6,
			       (double)as.pv_hw_ns / 1e6,
			       cycles_to_ms(as.kv_append_cyc));
		}
		if (g_rt.dense_mode == RKNPU_DENSE_W4A8_CERT ||
		    g_rt.dense_mode == RKNPU_DENSE_W4A8_HQ) {
			struct rknpu_w4a8_cert_stats cs;

			rknpu_w4a8_cert_get_stats(&cs);
			double avg_surv = cs.rows_total
					  ? ((double)cs.survivors / (double)cs.rows_total) : 0.0;
			printf("[rknpu] cert_head calls=%llu rows=%llu avg_survivors=%.1f "
			       "corrected=%llu full_fallbacks=%llu\n",
			       (unsigned long long)cs.calls,
			       (unsigned long long)cs.rows_total,
			       avg_surv,
			       (unsigned long long)cs.corrected,
			       (unsigned long long)cs.full_fallbacks);
		}
		return;
	}
	printf("[rknpu] native FP16 cache capacity: %u layers\n", g_rt.cached_layers);

	if (!g_rt.all_layers) {
		printf("[rknpu] state: %s%s, %s, layer %u Q projection [%u x %u], max batch %u\n",
		       state, stopped, scratch, g_rt.layer, g_rt.n, g_rt.k, g_rt.max_m);
	} else if (sm->ready) {
		printf("[rknpu] state: %s%s, %s, %s, all %u layers full QKV [%u x %u], "
		       "max batch %u\n", state, stopped, scratch, g_rt.q8 ? "INT8" : "FP16",
		       sm->n_layers, sm->n, g_rt.k, g_rt.max_m);
		printf("[rknpu] first pass: %u/%u layers verified%s\n", g_rt.verified_layers,
		       sm->n_layers, g_rt.first_pass_done ? " (complete)" : "");
	} else {
		printf("[rknpu] state: %s%s, %s, all layers full QKV, streaming scratch not "
		       "attached (CPU only)\n", state, stopped, scratch);
	}
	printf("[rknpu] requests=%llu npu_calls=%llu npu_tiles=%llu accepted=%llu (%llu rows) "
	       "cpu_fallbacks=%llu\n",
	       (unsigned long long)st->requests, (unsigned long long)st->npu_calls,
	       (unsigned long long)st->npu_tiles, (unsigned long long)st->accepted,
	       (unsigned long long)st->rows, (unsigned long long)fallbacks);
	printf("[rknpu] fallback reasons: unavailable=%llu shape=%llu input=%llu npu_error=%llu "
	       "nonfinite=%llu rejected=%llu unverified=%llu (last rc=%d)\n",
	       (unsigned long long)st->fb_unavailable, (unsigned long long)st->fb_shape,
	       (unsigned long long)st->fb_input, (unsigned long long)st->fb_npu_error,
	       (unsigned long long)st->fb_nonfinite, (unsigned long long)st->fb_rejected,
	       (unsigned long long)st->fb_unverified, st->last_rc);
	printf("[rknpu] time: matmul calls=%.3f ms, weight dequant=%.3f ms (%llu loads)\n",
	       cycles_to_ms(st->npu_cycles), cycles_to_ms(st->load_cycles),
	       (unsigned long long)st->weight_loads);
	if (st->validated) {
		printf("[rknpu] validation vs CPU Q8_0: %llu checked, %llu failed | "
		       "rel_rmse mean=%.3e worst=%.3e | rel_max worst=%.3e | "
		       "max_abs worst=%.3e | cosine min=%.6f\n",
		       (unsigned long long)st->validated,
		       (unsigned long long)st->validation_failed,
		       st->sum_rel_rmse / (double)st->validated, st->worst_rel_rmse,
		       st->worst_rel_max, st->worst_max_abs, st->min_cosine);
	} else {
		printf("[rknpu] validation: no samples\n");
	}
	printf("[rknpu] thresholds: rel_rmse<=%.3f rel_max<=%.2f cosine>=%.3f; validated %s"
	       "first %u calls then every %u\n", TOL_REL_RMSE, TOL_REL_MAX, TOL_COSINE,
	       g_rt.all_layers ? "every layer on the first pass, " : "",
	       VALIDATE_FIRST_CALLS, VALIDATE_PERIOD);
}

#endif /* CONFIG_LLM_RKNPU */
