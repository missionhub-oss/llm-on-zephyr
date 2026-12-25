/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LLM_RKNPU_TRACE_H
#define LLM_RKNPU_TRACE_H

#include <zephyr/kernel.h>

struct rknpu_trace_ev {
	uint64_t ts_cyc;
	uint32_t dur_cyc;
	uint8_t track;
	uint8_t op;
	uint8_t layer;
	uint8_t flags;
	uint32_t arg;
};

enum rknpu_trace_track {
	RKNPU_TRK_NPU = 0,
	RKNPU_TRK_CPU = 1,
	RKNPU_TRK_DMA = 2,
};

/* Numeric IDs are part of the serial trace format. */
enum rknpu_trace_op {
	OP_RMSNORM, OP_QUANT, OP_NPU_QKV, OP_QKV_PREP, OP_CPU_ATTN, OP_NPU_ATTN,
	OP_NPU_OPROJ, OP_NPU_GATE_UP, OP_SWIGLU, OP_NPU_DOWN, OP_NPU_LMHEAD,
	OP_DEQUANT, OP_ARGMAX, OP_CERT_REFINE, OP_CACHE_CLEAN, OP_CACHE_INV,
	OP_STEP_BEGIN, OP_STEP_END, OP_COUNT
};

#ifdef CONFIG_LLM_RKNPU
struct shell;
extern volatile bool g_rknpu_trace_en;
extern uint8_t g_rknpu_trace_layer;
extern uint8_t g_rknpu_trace_op;

void rknpu_trace_record(uint64_t start, uint64_t duration, uint8_t track, uint8_t op,
			uint32_t arg);
int rknpu_trace_cmd(const struct shell *sh, size_t argc, char **argv);

static inline uint64_t rknpu_trace_start(void)
{
	return unlikely(g_rknpu_trace_en) ? k_cycle_get_64() : 0;
}

static inline void rknpu_trace_end(uint64_t start, uint8_t track, uint8_t op, uint32_t arg)
{
	if (unlikely(start != 0)) {
		rknpu_trace_record(start, k_cycle_get_64() - start, track, op, arg);
	}
}

static inline void rknpu_trace_step(uint8_t marker, uint32_t pos)
{
	if (unlikely(g_rknpu_trace_en)) {
		g_rknpu_trace_layer = UINT8_MAX;
		rknpu_trace_record(k_cycle_get_64(), 0, RKNPU_TRK_CPU, marker, pos);
	}
}

static inline void rknpu_trace_layer(uint8_t layer)
{
	if (unlikely(g_rknpu_trace_en)) {
		g_rknpu_trace_layer = layer;
		g_rknpu_trace_op = OP_NPU_QKV;
	}
}

static inline void rknpu_trace_npu(uint8_t op)
{
	if (unlikely(g_rknpu_trace_en)) {
		g_rknpu_trace_op = op;
	}
}
#define RKNPU_TRACE_CPU(op, arg, statement) do { \
	if (unlikely(g_rknpu_trace_en)) { \
		uint64_t trace_begin_ = k_cycle_get_64(); \
		statement; \
		rknpu_trace_record(trace_begin_, k_cycle_get_64() - trace_begin_, \
				   RKNPU_TRK_CPU, op, arg); \
	} else { \
		statement; \
	} \
} while (0)

#else
#define rknpu_trace_start() 0ULL
#define rknpu_trace_end(start, track, op, arg) ((void)(start))
#define rknpu_trace_step(marker, pos) ((void)0)
#define rknpu_trace_layer(layer) ((void)0)
#define rknpu_trace_npu(op) ((void)0)
#define RKNPU_TRACE_CPU(op, arg, statement) do { statement; } while (0)
#endif

#endif
