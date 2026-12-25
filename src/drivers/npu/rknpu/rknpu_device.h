/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_DEVICE_H
#define LLM_ON_ZEPHYR_RKNPU_DEVICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Upper bound for one rknpu_submit() poll, in microseconds. */
#ifndef RKNPU_SUBMIT_TIMEOUT_US
#define RKNPU_SUBMIT_TIMEOUT_US 1000000U
#endif

/* PC_TASK_CON.task_pp_en; the Rockchip runtime submits GEMM/DPU lists with it set. */
#ifndef RKNPU_PC_PINGPONG
#define RKNPU_PC_PINGPONG 1U
#endif

/* Number of 64-bit entries in the PC tail that terminates every register list. */
#define RKNPU_PC_TAIL_COUNT 4U

/* PC_REGISTER_AMOUNTS is 16 bits wide in units of two entries. */
#define RKNPU_REGCMD_MAX_COUNT 0x20000U

#define RKNPU_MAX_CORES          3U
#define RKNPU_CORE_MASK_0        0x1U
#define RKNPU_CORE_MASK_1        0x2U
#define RKNPU_CORE_MASK_2        0x4U
#define RKNPU_CORE_MASK_01       0x3U
#define RKNPU_CORE_MASK_ALL      0x7U
#define RKNPU_MAX_CHAIN_TASKS    4095U

#define RKNPU_SUBMIT_POLL        (1U << 0) /* Busy-poll completion (lowest latency for decode) */
#define RKNPU_SUBMIT_IRQ         (1U << 1) /* Sleep on GIC SPI 110/111/112 when available */
#define RKNPU_SUBMIT_NO_PP       (1U << 2) /* Disable PC ping-pong (e.g. standalone LUT load) */
#define RKNPU_SUBMIT_NO_CLEAN    (1U << 3) /* Caller already cache-cleaned regcmd buffer(s) */

/* Interrupt completion masks for struct rknpu_core_chain.done_mask. */
#define RKNPU_INT_DPU_DONE       0x300U
#define RKNPU_INT_PPU_DONE       0xc00U

struct rknpu_core_chain {
	uint32_t first_addr;    /* 16B-aligned phys addr of task 0 on this core */
	uint32_t first_qwords;  /* qwords of task 0 INCLUDING 4-qword PC tail */
	uint32_t task_count;    /* 1..4095 chained tasks on this core */
	uint32_t clean_addr;    /* Start of regcmd span to cache-clean (0 = skip if NO_CLEAN) */
	uint32_t clean_bytes;   /* Total regcmd span bytes for this core */
	uint32_t done_mask;     /* INT_DPU_DONE (0x300) or INT_PPU_DONE (0xc00) */
};

struct rknpu_async_job {
	uint32_t core_mask;
	uint32_t flags;
	uint32_t done_mask[RKNPU_MAX_CORES];
	uint32_t task_count[RKNPU_MAX_CORES];
	uint64_t start_cyc;
	uint32_t timeout_us;
	bool     active;
};

struct rknpu_core_profile {
	uint64_t submissions;
	uint64_t chained_tasks;
	uint64_t irq_wakes;
	uint64_t wait_cycles;
	uint64_t max_wait_cycles;
	uint64_t timeouts;
	uint64_t dma_errors;
};

struct rknpu_device_stats {
	uint32_t active_core_mask;
	uint32_t clock_mhz;
	bool     clock_scmi;
	struct rknpu_core_profile core[RKNPU_MAX_CORES];
	uint64_t clean_calls, clean_bytes, clean_cycles, clean_errors;
	uint64_t inv_calls, inv_bytes, inv_cycles, inv_errors;
};

/*
 * Bring up RK3588 NPU cores 0..2: VD_NPU, PD_NPUTOP, PD_NPU1, PD_NPU2 power,
 * CRU/SCMI clocks, per-core A/H soft reset, and IOMMU bypass (2 IOMMUs on core 0,
 * 1 IOMMU at +0xa000 on cores 1 and 2). Safe to call more than once.
 */
int rknpu_device_init(void);

/*
 * Legacy single-task core 0 submit wrapper.
 * Executes one PC register list on core 0 using rknpu_submit_chain().
 */
int rknpu_submit(uint32_t addr, uint32_t count);

/*
 * Execute chained PC register lists concurrently across cores in core_mask.
 * Valid core_mask values: 0x1, 0x2, 0x4, 0x3, 0x7.
 */
int rknpu_submit_chain(uint32_t core_mask,
		       const struct rknpu_core_chain chains[RKNPU_MAX_CORES],
		       uint32_t flags, uint32_t timeout_us, uint64_t *hw_ns_out);

/* Split async API for CPU-NPU double-buffered wave pipelining. */
int rknpu_submit_chain_start(uint32_t core_mask,
			     const struct rknpu_core_chain chains[RKNPU_MAX_CORES],
			     uint32_t flags, uint32_t timeout_us,
			     struct rknpu_async_job *job);
int rknpu_submit_chain_wait(struct rknpu_async_job *job, uint64_t *hw_ns_out);

/* Clock & core-mask control. */
uint32_t rknpu_active_core_mask(void);
int      rknpu_set_clock_mhz(uint32_t mhz, bool prefer_scmi);
uint32_t rknpu_get_clock_mhz(bool *is_scmi);
void     rknpu_device_get_stats(struct rknpu_device_stats *out);

/* Aggregate completed submissions and DMA cache operations across all cores. */
void rknpu_device_profile_reset(void);
void rknpu_device_profile_print(void);

/* Write back CPU cache lines covering [addr, addr + size) before NPU reads. */
int rknpu_cache_clean(uint32_t addr, size_t size);

/*
 * Invalidate CPU cache lines covering [addr, addr + size) after NPU writes.
 * addr and size must be multiples of the 64-byte cache line.
 */
int rknpu_cache_invalidate(uint32_t addr, size_t size);

/* Print CRU, PMU, PC, interrupt, block status and IOMMU registers of all 3 cores. */
void rknpu_dump_state(void);

#endif
