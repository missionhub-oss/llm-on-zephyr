/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#ifdef CONFIG_SHELL
#include <zephyr/shell/shell.h>
#endif
#include "rknpu_trace.h"

#define CAPACITY 4096U

volatile bool g_rknpu_trace_en;
uint8_t g_rknpu_trace_layer;
uint8_t g_rknpu_trace_op;

static struct rknpu_trace_ev ring[CAPACITY];
static uint64_t written;
static struct k_spinlock trace_lock;

static const char *const names[] = {
	"rmsnorm", "quant", "npu_qkv", "qkv_prep", "cpu_attn", "npu_attn",
	"npu_oproj", "npu_gate_up", "swiglu", "npu_down", "npu_lmhead",
	"dequant", "argmax", "cert_refine", "cache_clean", "cache_inv",
	"step_begin", "step_end",
};
BUILD_ASSERT(ARRAY_SIZE(names) == OP_COUNT);

void rknpu_trace_record(uint64_t start, uint64_t duration, uint8_t track, uint8_t op,
			uint32_t arg)
{
	struct rknpu_trace_ev ev = {
		.ts_cyc = start, .dur_cyc = duration, .track = track, .op = op,
		.layer = g_rknpu_trace_layer, .arg = arg,
	};

	/* Workers finish in parallel. The inference queue serializes shell readers. */
	k_spinlock_key_t key = k_spin_lock(&trace_lock);

	ring[written++ % CAPACITY] = ev;
	k_spin_unlock(&trace_lock, key);
}

#ifdef CONFIG_SHELL
/* Sort endpoints only during summary. Bit zero distinguishes start and end. */
static uint16_t edges[2 * CAPACITY];

static uint64_t edge_time(uint16_t edge)
{
	const struct rknpu_trace_ev *ev = &ring[edge >> 1];

	return ev->ts_cyc + ((edge & 1U) ? ev->dur_cyc : 0);
}

static int compare_edges(const void *a, const void *b)
{
	uint64_t x = edge_time(*(const uint16_t *)a);
	uint64_t y = edge_time(*(const uint16_t *)b);

	return (x > y) - (x < y);
}

#define US_FMT "%llu.%03u"
#define US_ARGS(c) (unsigned long long)k_cyc_to_us_floor64(c), \
		   (unsigned int)(k_cyc_to_ns_floor64(c) % 1000U)

static void report_step(const struct shell *sh, uint32_t pos, size_t count, bool partial)
{
	uint64_t active = 0, overlap = 0, gap = 0, prev = 0;
	uint64_t coverage[OP_COUNT] = {0};
	uint16_t running[OP_COUNT] = {0};
	uint16_t npu = 0, cpu = 0;
	uint64_t unattributed = 0;
	uint64_t first = UINT64_MAX, last = 0;

	for (size_t i = 0; i < count; i += 2) {
		if (ring[edges[i] >> 1].track == RKNPU_TRK_NPU) {
			first = MIN(first, edge_time(edges[i]));
			last = MAX(last, edge_time(edges[i + 1]));
		}
	}

	qsort(edges, count, sizeof(edges[0]), compare_edges);
	for (size_t i = 0; i < count; ++i) {
		uint16_t edge = edges[i];
		const struct rknpu_trace_ev *ev = &ring[edge >> 1];
		uint64_t now = edge_time(edge);
		uint64_t dt = now - prev;
		int delta = (edge & 1U) ? -1 : 1;

		if (npu) {
			active += dt;
			if (cpu) {
				overlap += dt;
			}
		} else if (prev >= first && now <= last) {
			gap += dt;
			if (!cpu && !running[OP_CACHE_CLEAN] && !running[OP_CACHE_INV]) {
				unattributed += dt;
			}
			for (size_t op = 0; op < OP_COUNT; ++op) {
				if (running[op]) {
					coverage[op] += dt;
				}
			}
		}
		if (ev->track == RKNPU_TRK_NPU) {
			npu += delta;
		} else if (ev->track == RKNPU_TRK_CPU) {
			cpu += delta;
		}
		running[ev->op] += delta;
		prev = now;
	}

	uint64_t span = active + gap;
	unsigned int pct = span ? (gap * 10000ULL + span / 2) / span : 0;

	shell_print(sh, "%sstep=%u npu_active_us=" US_FMT " bubble_us=" US_FMT
		    " bubble=%u.%02u%% cpu_overlap_us=" US_FMT,
		    partial ? "partial " : "", pos, US_ARGS(active), US_ARGS(gap),
		    pct / 100, pct % 100, US_ARGS(overlap));
	for (size_t op = 0; op < OP_COUNT; ++op) {
		if (coverage[op]) {
			shell_print(sh, "  %s gap_us=" US_FMT, names[op], US_ARGS(coverage[op]));
		}
	}
	if (unattributed) {
		shell_print(sh, "  unattributed gap_us=" US_FMT, US_ARGS(unattributed));
	}
}

static void summary(const struct shell *sh, uint64_t oldest)
{
	bool inside = false;
	bool partial = oldest != 0;
	uint32_t pos = 0, steps = 0;
	size_t count = 0;

	for (uint64_t i = oldest; i < written; ++i) {
		uint16_t index = i % CAPACITY;
		const struct rknpu_trace_ev *ev = &ring[index];

		if (ev->op == OP_STEP_BEGIN) {
			partial = false;
			inside = true;
			pos = ev->arg;
			count = 0;
		} else if (ev->op == OP_STEP_END) {
			if (inside && ev->arg == pos) {
				report_step(sh, pos, count, false);
				steps++;
			} else if (partial && count) {
				report_step(sh, ev->arg, count, true);
			}
			partial = false;
			inside = false;
		} else if ((inside || partial) && ev->dur_cyc) {
			edges[count++] = index * 2U;
			edges[count++] = index * 2U + 1U;
		}
	}
	shell_print(sh, "complete_steps=%u overwritten_events=%llu", steps,
		    (unsigned long long)oldest);
}

int rknpu_trace_cmd(const struct shell *sh, size_t argc, char **argv)
{
	uint64_t oldest = written > CAPACITY ? written - CAPACITY : 0;

	if (argc == 1 && !strcmp(argv[0], "on")) {
		written = 0;
		g_rknpu_trace_layer = UINT8_MAX;
		g_rknpu_trace_op = OP_NPU_QKV;
		g_rknpu_trace_en = true;
		shell_print(sh, "trace on");
		return 0;
	}
	if (argc == 1 && !strcmp(argv[0], "off")) {
		g_rknpu_trace_en = false;
		shell_print(sh, "trace off");
		return 0;
	}
	if (argc == 1 && !strcmp(argv[0], "status")) {
		uint64_t buffered = written - oldest;

		shell_print(sh, "enabled=%u buffered=%llu/%u written=%llu overwritten=%llu",
			    g_rknpu_trace_en ? 1U : 0U,
			    (unsigned long long)buffered, CAPACITY,
			    (unsigned long long)written,
			    (unsigned long long)oldest);
		return 0;
	}
	if (argc == 1 && !strcmp(argv[0], "clear")) {
		k_spinlock_key_t key = k_spin_lock(&trace_lock);

		written = 0;
		k_spin_unlock(&trace_lock, key);
		shell_print(sh, "trace cleared");
		return 0;
	}
	if (argc == 1 && !strcmp(argv[0], "summary")) {
		summary(sh, oldest);
		return 0;
	}
	if ((argc == 1 || argc == 2) && !strcmp(argv[0], "dump")) {
		if (argc == 2) {
			int err = 0;
			unsigned long limit = shell_strtoul(argv[1], 10, &err);

			if (err || !limit || limit > CAPACITY) {
				shell_error(sh, "max_events must be 1..%u", CAPACITY);
				return -EINVAL;
			}
			if (written - oldest > limit) {
				oldest = written - limit;
			}
		}
		for (uint64_t i = oldest; i < written; ++i) {
			const struct rknpu_trace_ev *ev = &ring[i % CAPACITY];

			shell_print(sh, "TR " US_FMT " " US_FMT " %u %u %u %u",
				    US_ARGS(ev->ts_cyc), US_ARGS(ev->dur_cyc),
				    ev->track, ev->op, ev->layer, ev->arg);
		}
		return 0;
	}
	shell_error(sh, "Usage: npu trace on|off|status|clear|summary|dump [max_events]");
	return -EINVAL;
}
#else
int rknpu_trace_cmd(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	return -ENOTSUP;
}
#endif
