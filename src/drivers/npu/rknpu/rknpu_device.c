/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/cache.h>
#include <zephyr/devicetree.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/barrier.h>
#include <zephyr/sys/device_mmio.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/sys_io.h>
#include <zephyr/sys/util.h>
#include <errno.h>
#include <stdbool.h>

#if DT_NODE_HAS_STATUS(DT_NODELABEL(llm_scmi_clk), okay) && defined(CONFIG_CLOCK_CONTROL_ARM_SCMI)
#include <zephyr/drivers/clock_control.h>
#define RKNPU_HAS_SCMI 1
#define SCMI_CLK_NPU   6U
#else
#define RKNPU_HAS_SCMI 0
#endif

#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"
#include "rknpu_trace.h"

BUILD_ASSERT(IS_ENABLED(CONFIG_CACHE_MANAGEMENT) && IS_ENABLED(CONFIG_DCACHE),
	     "RKNPU DMA is not cache coherent; CONFIG_CACHE_MANAGEMENT and CONFIG_DCACHE are required");

#ifndef CONFIG_LLM_RKNPU_CLOCK_MHZ
#define CONFIG_LLM_RKNPU_CLOCK_MHZ 594U
#endif

/* RK3588 TRM Part 1: CRU, PMU1 and RKNN chapters. */
#define CRU_PHYS             0xfd7c0000UL
#define CRU_SIZE             0x1000U
#define CRU_CLKSEL_CON(n)    (0x300U + 4U * (n))
#define CRU_GATE_CON(n)      (0x800U + 4U * (n))
#define CRU_SOFTRST_CON(n)   (0xa00U + 4U * (n))

/* CLKSEL_CON73: clk_rknn_dsu0_src_t mux [9:7] and divider [6:2]. */
#define CLKSEL73_DSU0_SRC_MASK   GENMASK(9, 7)
#define CLKSEL73_DSU0_DIV_MASK   GENMASK(6, 2)
/* CLKSEL_CON74 bit 0: 0 = CRU clk_rknn_dsu0_src_t, 1 = PVTPLL. */
#define CLKSEL74_DSU0_FROM_PVTPLL BIT(0)

/* CRU clock gate clear masks (0 = ungate). */
#define GATE27_CORE1_CLOCKS  (BIT(0) | BIT(1) | BIT(2) | BIT(3))
#define GATE28_CORE2_CLOCKS  (BIT(0) | BIT(1) | BIT(2) | BIT(3))
#define GATE29_NPUTOP_CLOCKS (BIT(0) | BIT(1) | BIT(3) | BIT(4) | BIT(5))
#define GATE30_PVTPLL_EN     BIT(0)
#define GATE30_CORE0_CLOCKS  (GATE30_PVTPLL_EN | BIT(1) | BIT(6) | BIT(7) | BIT(8) | BIT(9))

/* Per-core A/H soft reset masks. */
#define SOFTRST27_CORE1      (BIT(0) | BIT(2))
#define SOFTRST28_CORE2      (BIT(0) | BIT(2))
#define SOFTRST30_CORE0      (BIT(6) | BIT(8))

#define PMU1_PHYS                0xfd8d8000UL
#define PMU1_SIZE                0x1000U
#define PMU_BIU_IDLE_SFTCON0     0x10cU
#define PMU_BIU_IDLE_ACK_STS0    0x118U
#define PMU_BIU_IDLE_STS0        0x120U
#define PMU_PWR_GATE_SFTCON0     0x14cU
#define PMU_PWR_GATE_STS0        0x180U
#define PMU_MEM_PWR_GATE_SFTCON0 0x1a0U
#define PMU_PWR_CHAIN1_STS0      0x1f0U
#define PMU_PWR_MEM_STS0         0x1f8U
#define PMU_BISR_STS4            0x290U

#define PD_VD_NPU_PWR       BIT(1)
#define PMU_POLL_US         10000U

#define NPU0_PHYS        0xfdab0000UL
#define NPU1_PHYS        0xfdac0000UL
#define NPU2_PHYS        0xfdad0000UL
#define NPU_CORE_SIZE    0x10000U

#define NPU_VERSION        0x0000U
#define NPU_VERSION_NUM    0x0004U
#define NPU_PC_OP_EN       0x0008U
#define NPU_PC_DATA_ADDR   0x0010U
#define NPU_PC_DATA_AMOUNT 0x0014U
#define NPU_INT_MASK       0x0020U
#define NPU_INT_CLEAR      0x0024U
#define NPU_INT_STATUS     0x0028U
#define NPU_INT_RAW        0x002cU
#define NPU_PC_TASK_CON    0x0030U
#define NPU_PC_DMA_BASE    0x0034U
#define NPU_PC_TASK_STATUS 0x003cU
#define NPU_CNA_S_STATUS   0x1000U
#define NPU_CNA_S_POINTER  0x1004U
#define NPU_CORE_S_STATUS  0x3000U
#define NPU_CORE_S_POINTER 0x3004U
#define NPU_DPU_S_STATUS   0x4000U
#define NPU_PPU_S_STATUS   0x6000U
#define NPU_ENABLE_MASK    0xf008U

#define PC_DATA_ADDR_SLAVE   BIT(0)
#define PC_TASK_COUNT_CLEAR  BIT(13)
/* Bit 14 is reserved in the TRM; the vendor runtime always sets it with counter clear. */
#define PC_TASK_CON_BIT14    BIT(14)
#define PC_TASK_PP_EN        BIT(12)
/* pointer_pp_en | executer_pp_en | pointer_pp_mode; bits [31:28] carry core index. */
#define S_POINTER_PINGPONG   0xeU

#define INT_ALL           GENMASK(16, 0)
#define INT_DPU_DONE      RKNPU_INT_DPU_DONE
#define INT_PPU_DONE      RKNPU_INT_PPU_DONE
#define INT_DMA_RD_ERR    BIT(12)
#define INT_DMA_WR_ERR    BIT(13)

/* Core 0 has two IOMMUs (+0x9000 and +0xa000); Cores 1 and 2 have only +0xa000. */
#define MMU0_OFFSET   0x9000U
#define MMU1_OFFSET   0xa000U
#define MMU_DTE_ADDR  0x00U
#define MMU_STATUS    0x04U
#define MMU_COMMAND   0x08U
#define MMU_FAULT_ADDR 0x0cU
#define MMU_INT_RAW   0x14U
#define MMU_INT_CLEAR 0x18U
#define MMU_INT_MASK  0x1cU
#define MMU_ST_PAGING BIT(0)
#define MMU_ST_STALL  BIT(2)
#define MMU_CMD_DISABLE_PAGING 1U
#define MMU_CMD_ENABLE_STALL   2U
#define MMU_CMD_DISABLE_STALL  3U
#define MMU_POLL_US   1000U

/* Register list entry: target [63:48], value [47:16], offset [15:0]. */
#define RC_TARGET(q) ((uint32_t)((q) >> 48))
#define RC_VALUE(q)  ((uint32_t)((q) >> 16))
#define RC_OFFSET(q) ((uint32_t)((q) & 0xffffU))
#define RC_TARGET_PC      0x0101U
#define RC_TARGET_VERSION 0x0041U
#define RC_TARGET_OP_EN   0x0081U
#define RC_PC_BASE_ADDR   0x0010U
#define RC_PC_AMOUNTS     0x0014U
#define RC_OP_EN          0x0008U
#define OP_EN_DPU         (BIT(3) | BIT(4))
#define OP_EN_PPU         (BIT(5) | BIT(6))

#define CACHE_LINE 64U

struct ram_window {
	uint64_t base;
	uint64_t size;
};

/* Regions that Zephyr maps 1:1 as normal memory on this board. */
static const struct ram_window ram_windows[] = {
	{DT_REG_ADDR(DT_CHOSEN(zephyr_sram)), DT_REG_SIZE(DT_CHOSEN(zephyr_sram))},
#if DT_NODE_EXISTS(DT_NODELABEL(llm_arena))
	{DT_REG_ADDR(DT_NODELABEL(llm_arena)), DT_REG_SIZE(DT_NODELABEL(llm_arena))},
#endif
#if DT_NODE_EXISTS(DT_NODELABEL(llm_model))
	{DT_REG_ADDR(DT_NODELABEL(llm_model)), DT_REG_SIZE(DT_NODELABEL(llm_model))},
#endif
};

struct bisr_domain {
	const char *name;
	uint32_t pwr_bit;
	uint32_t mem_bit;
	uint32_t repair_bit;
	uint32_t idle_bit;
};

static const struct bisr_domain npu_domains[RKNPU_MAX_CORES] = {
	{ "PD_NPUTOP", BIT(3), BIT(11), BIT(2), BIT(1) },
	{ "PD_NPU1",   BIT(4), BIT(12), BIT(3), BIT(2) },
	{ "PD_NPU2",   BIT(5), BIT(13), BIT(4), BIT(3) },
};

static const uintptr_t npu_phys[RKNPU_MAX_CORES] = {
	NPU0_PHYS, NPU1_PHYS, NPU2_PHYS,
};

struct core_reset_cfg {
	uint32_t reg_idx;
	uint32_t mask;
};

static const struct core_reset_cfg core_resets[RKNPU_MAX_CORES] = {
	{ 30U, SOFTRST30_CORE0 },
	{ 27U, SOFTRST27_CORE1 },
	{ 28U, SOFTRST28_CORE2 },
};

struct cru_clock_entry {
	uint32_t mhz;
	uint8_t src;
	uint8_t div;
	const char *label;
};

/* Verified RK3588 CRU PLL dividers for clk_rknn_dsu0_src_t. */
static const struct cru_clock_entry cru_clock_table[] = {
	{ 198U, 0U, 5U, "GPLL/6" },
	{ 297U, 0U, 3U, "GPLL/4" },
	{ 396U, 0U, 2U, "GPLL/3" },
	{ 500U, 1U, 2U, "CPLL/3" },
	{ 594U, 0U, 1U, "GPLL/2" },
	{ 702U, 4U, 0U, "SPLL/1" },
	{ 750U, 1U, 1U, "CPLL/2" },
	{ 850U, 3U, 0U, "NPLL/1" },
};

static K_MUTEX_DEFINE(rknpu_lock);
/* Serializes hardware ownership across async start..wait and clock changes. */
static K_SEM_DEFINE(hw_busy_sem, 1, 1);

static mm_reg_t cru;
static mm_reg_t pmu;
static mm_reg_t npu[RKNPU_MAX_CORES];
static bool mapped;
static bool ready;
static uint32_t active_core_mask;
static uint32_t current_clock_mhz;
static bool current_clock_scmi;

struct cache_profile {
	uint64_t calls;
	uint64_t bytes;
	uint64_t cycles;
	uint64_t errors;
};

struct device_profile {
	struct rknpu_core_profile core[RKNPU_MAX_CORES];
	struct cache_profile clean;
	struct cache_profile invalidate;
};

/* Cache helpers and stats getters can run on other CPUs outside rknpu_lock. */
static struct k_spinlock profile_lock;
static struct device_profile profile;
static uint32_t cached_core_mask;
static uint32_t cached_clock_mhz;
static bool cached_clock_scmi;

#ifdef CONFIG_LLM_RKNPU_IRQ
#define RKNPU_IRQ_CORE0 (32 + 110)
#define RKNPU_IRQ_CORE1 (32 + 111)
#define RKNPU_IRQ_CORE2 (32 + 112)

static const unsigned int core_irq[RKNPU_MAX_CORES] = {
	RKNPU_IRQ_CORE0, RKNPU_IRQ_CORE1, RKNPU_IRQ_CORE2,
};
static struct k_sem core_sem[RKNPU_MAX_CORES];
static atomic_t core_irq_status[RKNPU_MAX_CORES];
static bool irq_available[RKNPU_MAX_CORES];
static bool irq_armed[RKNPU_MAX_CORES];
#endif

static inline uint32_t rd(mm_reg_t base, uint32_t off)
{
	return sys_read32(base + off);
}

static inline void wr(mm_reg_t base, uint32_t off, uint32_t val)
{
	sys_write32(val, base + off);
}

/* Rockchip CRU/PMU registers latch only bits whose write-enable in [31:16] is set. */
static inline void wr_masked(mm_reg_t base, uint32_t off, uint32_t mask, uint32_t val)
{
	sys_write32((mask << 16) | (val & mask), base + off);
}

static void publish_runtime_state(void)
{
	k_spinlock_key_t key = k_spin_lock(&profile_lock);

	cached_core_mask = active_core_mask;
	cached_clock_mhz = current_clock_mhz;
	cached_clock_scmi = current_clock_scmi;
	k_spin_unlock(&profile_lock, key);
}

void rknpu_device_profile_reset(void)
{
	k_spinlock_key_t key = k_spin_lock(&profile_lock);

	profile = (struct device_profile){0};
	k_spin_unlock(&profile_lock, key);
}

static void print_cache_profile(const char *op, const struct cache_profile *p)
{
	printk("[rknpu] %s calls=%llu bytes=%llu time_us=%llu errors=%llu\n", op,
	       (unsigned long long)p->calls, (unsigned long long)p->bytes,
	       (unsigned long long)k_cyc_to_us_floor64(p->cycles),
	       (unsigned long long)p->errors);
}

void rknpu_device_profile_print(void)
{
	k_spinlock_key_t key = k_spin_lock(&profile_lock);
	struct device_profile p = profile;
	uint32_t mask = cached_core_mask;

	k_spin_unlock(&profile_lock, key);

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (c > 0U && !(mask & BIT(c)) && p.core[c].submissions == 0U) {
			continue;
		}
		printk("[rknpu] core%u submissions=%llu tasks=%llu irq_wakes=%llu wait_us=%llu "
		       "max_wait_us=%llu timeouts=%llu dma_errors=%llu\n",
		       c, (unsigned long long)p.core[c].submissions,
		       (unsigned long long)p.core[c].chained_tasks,
		       (unsigned long long)p.core[c].irq_wakes,
		       (unsigned long long)k_cyc_to_us_floor64(p.core[c].wait_cycles),
		       (unsigned long long)k_cyc_to_us_floor64(p.core[c].max_wait_cycles),
		       (unsigned long long)p.core[c].timeouts,
		       (unsigned long long)p.core[c].dma_errors);
	}
	print_cache_profile("clean", &p.clean);
	print_cache_profile("invalidate", &p.invalidate);
}

void rknpu_device_get_stats(struct rknpu_device_stats *out)
{
	if (!out) {
		return;
	}

	k_spinlock_key_t key = k_spin_lock(&profile_lock);

	out->active_core_mask = cached_core_mask;
	out->clock_mhz = cached_clock_mhz;
	out->clock_scmi = cached_clock_scmi;
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		out->core[c] = profile.core[c];
	}
	out->clean_calls = profile.clean.calls;
	out->clean_bytes = profile.clean.bytes;
	out->clean_cycles = profile.clean.cycles;
	out->clean_errors = profile.clean.errors;
	out->inv_calls = profile.invalidate.calls;
	out->inv_bytes = profile.invalidate.bytes;
	out->inv_cycles = profile.invalidate.cycles;
	out->inv_errors = profile.invalidate.errors;
	k_spin_unlock(&profile_lock, key);
}

uint32_t rknpu_active_core_mask(void)
{
	k_spinlock_key_t key = k_spin_lock(&profile_lock);
	uint32_t mask = cached_core_mask;

	k_spin_unlock(&profile_lock, key);
	return mask;
}

uint32_t rknpu_get_clock_mhz(bool *is_scmi)
{
	k_spinlock_key_t key = k_spin_lock(&profile_lock);
	uint32_t mhz = cached_clock_mhz;
	bool scmi = cached_clock_scmi;

	k_spin_unlock(&profile_lock, key);
	if (is_scmi) {
		*is_scmi = scmi;
	}
	return mhz;
}

static int record_cache(struct cache_profile *p, uint64_t start, size_t size, int rc)
{
	uint64_t elapsed = k_cycle_get_64() - start;
	if (unlikely(g_rknpu_trace_en)) {
		rknpu_trace_record(start, elapsed, RKNPU_TRK_DMA,
				    p == &profile.clean ? OP_CACHE_CLEAN : OP_CACHE_INV, size);
	}
	k_spinlock_key_t key = k_spin_lock(&profile_lock);

	p->calls++;
	p->bytes += size;
	p->cycles += elapsed;
	p->errors += rc != 0;
	k_spin_unlock(&profile_lock, key);
	return rc;
}

static int poll_bits(mm_reg_t base, uint32_t off, uint32_t mask, uint32_t want,
		     uint32_t timeout_us, uint32_t *last)
{
	uint32_t val;

	for (uint32_t waited = 0U;; ++waited) {
		val = rd(base, off);
		if ((val & mask) == want) {
			break;
		}
		if (waited >= timeout_us) {
			if (last) {
				*last = val;
			}
			return -ETIMEDOUT;
		}
		k_busy_wait(1);
	}
	if (last) {
		*last = val;
	}
	return 0;
}

static bool in_ram(uint64_t addr, uint64_t size)
{
	if (size == 0U) {
		return false;
	}
	for (size_t i = 0U; i < ARRAY_SIZE(ram_windows); ++i) {
		const struct ram_window *w = &ram_windows[i];

		if (addr >= w->base && size <= w->size && addr - w->base <= w->size - size) {
			return true;
		}
	}
	return false;
}

static bool valid_core_mask(uint32_t mask)
{
	return mask == RKNPU_CORE_MASK_0 || mask == RKNPU_CORE_MASK_1 ||
	       mask == RKNPU_CORE_MASK_2 || mask == RKNPU_CORE_MASK_01 ||
	       mask == RKNPU_CORE_MASK_ALL;
}

static void map_registers(void)
{
	if (mapped) {
		return;
	}
	device_map(&cru, CRU_PHYS, CRU_SIZE, K_MEM_CACHE_NONE);
	device_map(&pmu, PMU1_PHYS, PMU1_SIZE, K_MEM_CACHE_NONE);
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		device_map(&npu[c], npu_phys[c], NPU_CORE_SIZE, K_MEM_CACHE_NONE);
	}
	mapped = true;
}

static int set_clock_cru_locked(uint32_t mhz)
{
	const struct cru_clock_entry *best = NULL;

	if (mhz < cru_clock_table[0].mhz) {
		return -EINVAL;
	}
	if (mhz > cru_clock_table[ARRAY_SIZE(cru_clock_table) - 1U].mhz) {
		return -ENOTSUP;
	}
	for (size_t i = 0U; i < ARRAY_SIZE(cru_clock_table); ++i) {
		if (cru_clock_table[i].mhz <= mhz) {
			best = &cru_clock_table[i];
		}
	}
	if (!best) {
		return -EINVAL;
	}

	/* Configure clk_rknn_dsu0_src_t before switching CLKSEL_CON74 away from PVTPLL. */
	wr_masked(cru, CRU_CLKSEL_CON(73), CLKSEL73_DSU0_SRC_MASK | CLKSEL73_DSU0_DIV_MASK,
		  FIELD_PREP(CLKSEL73_DSU0_SRC_MASK, best->src) |
			  FIELD_PREP(CLKSEL73_DSU0_DIV_MASK, best->div));
	barrier_dsync_fence_full();
	wr_masked(cru, CRU_CLKSEL_CON(74), CLKSEL74_DSU0_FROM_PVTPLL, 0U);
	wr_masked(cru, CRU_GATE_CON(30), GATE30_PVTPLL_EN, 0U);
	barrier_dsync_fence_full();
	k_busy_wait(5);

	current_clock_mhz = best->mhz;
	current_clock_scmi = false;
	publish_runtime_state();
	return 0;
}

#if RKNPU_HAS_SCMI
static int set_clock_scmi_locked(uint32_t mhz)
{
	const struct device *dev = DEVICE_DT_GET(DT_NODELABEL(llm_scmi_clk));
	uint32_t actual_hz = 0U;
	int rc;

	if (!device_is_ready(dev)) {
		return -ENODEV;
	}

	/* Preserve clk_npu_pvtpll_en; do not overwrite CLKSEL_CON73/74 after SCMI call. */
	wr_masked(cru, CRU_GATE_CON(30), GATE30_PVTPLL_EN, 0U);
	barrier_dsync_fence_full();

	rc = clock_control_set_rate(dev, UINT_TO_POINTER(SCMI_CLK_NPU),
				    UINT_TO_POINTER(mhz * 1000000U));
	if (rc != 0) {
		return rc;
	}

	if (clock_control_get_rate(dev, UINT_TO_POINTER(SCMI_CLK_NPU), &actual_hz) == 0 &&
	    actual_hz > 0U) {
		current_clock_mhz = (actual_hz + 500000U) / 1000000U;
	} else {
		current_clock_mhz = mhz;
	}
	current_clock_scmi = true;
	publish_runtime_state();
	return 0;
}
#endif

static void setup_clocks_locked(void)
{
	uint32_t boot_mhz = CLAMP((uint32_t)CONFIG_LLM_RKNPU_CLOCK_MHZ,
				  cru_clock_table[0].mhz,
				  cru_clock_table[ARRAY_SIZE(cru_clock_table) - 1U].mhz);

	/* Ungate all NPU top and core 0/1/2 clocks before PMU power-on. */
	wr_masked(cru, CRU_GATE_CON(29), GATE29_NPUTOP_CLOCKS, 0U);
	wr_masked(cru, CRU_GATE_CON(30), GATE30_CORE0_CLOCKS, 0U);
	wr_masked(cru, CRU_GATE_CON(27), GATE27_CORE1_CLOCKS, 0U);
	wr_masked(cru, CRU_GATE_CON(28), GATE28_CORE2_CLOCKS, 0U);
	(void)set_clock_cru_locked(boot_mhz);
}

static bool pmu_is_unimplemented(void)
{
	uint32_t g = rd(pmu, PMU_PWR_GATE_STS0);
	uint32_t b = rd(pmu, PMU_BISR_STS4);
	uint32_t c = rd(pmu, PMU_PWR_CHAIN1_STS0);
	uint32_t m = rd(pmu, PMU_PWR_MEM_STS0);

	return (g == 0U && b == 0U && c == 0U && m == 0U) ||
	       (g == 0xffffffffU && b == 0xffffffffU && c == 0xffffffffU && m == 0xffffffffU);
}

static int power_on_vd_npu(void)
{
	uint32_t st;
	int err;

	if (pmu_is_unimplemented() || !(rd(pmu, PMU_PWR_GATE_STS0) & PD_VD_NPU_PWR)) {
		return 0;
	}
	wr_masked(pmu, PMU_PWR_GATE_SFTCON0, PD_VD_NPU_PWR, 0U);
	barrier_dsync_fence_full();
	err = poll_bits(pmu, PMU_PWR_GATE_STS0, PD_VD_NPU_PWR, 0U, PMU_POLL_US, &st);
	if (err) {
		printk("[rknpu] VD_NPU power-up timeout, PWR_GATE_STS0=0x%08x\n", st);
	}
	return err;
}

static int bisr_mem_reset(const struct bisr_domain *d)
{
	uint32_t st;

	if (poll_bits(pmu, PMU_PWR_CHAIN1_STS0, d->mem_bit, d->mem_bit, PMU_POLL_US, &st)) {
		printk("[rknpu] %s chain timeout, PWR_CHAIN1_STS0=0x%08x\n", d->name, st);
		return -ETIMEDOUT;
	}
	k_busy_wait(60);
	wr_masked(pmu, PMU_MEM_PWR_GATE_SFTCON0, d->pwr_bit, d->pwr_bit);
	barrier_dsync_fence_full();
	if (poll_bits(pmu, PMU_PWR_MEM_STS0, d->mem_bit, d->mem_bit, PMU_POLL_US, &st)) {
		printk("[rknpu] %s memory power-down timeout, PWR_MEM_STS0=0x%08x\n", d->name, st);
		return -ETIMEDOUT;
	}
	wr_masked(pmu, PMU_MEM_PWR_GATE_SFTCON0, d->pwr_bit, 0U);
	barrier_dsync_fence_full();
	if (poll_bits(pmu, PMU_PWR_MEM_STS0, d->mem_bit, 0U, PMU_POLL_US, &st)) {
		printk("[rknpu] %s memory power-up timeout, PWR_MEM_STS0=0x%08x\n", d->name, st);
		return -ETIMEDOUT;
	}
	return 0;
}

static int power_on_bisr_domain(const struct bisr_domain *d)
{
	uint32_t st;
	int err;

	if (pmu_is_unimplemented()) {
		return 0;
	}

	if (!(rd(pmu, PMU_BISR_STS4) & d->repair_bit)) {
		/* Memories still marked powered from an earlier cycle need the repair sequence. */
		bool mem_was_on = !(rd(pmu, PMU_PWR_MEM_STS0) & d->mem_bit);

		wr_masked(pmu, PMU_PWR_GATE_SFTCON0, d->pwr_bit, 0U);
		barrier_dsync_fence_full();
		if (mem_was_on) {
			err = bisr_mem_reset(d);
			if (err) {
				return err;
			}
		}
		err = poll_bits(pmu, PMU_BISR_STS4, d->repair_bit, d->repair_bit,
				PMU_POLL_US, &st);
		if (err) {
			printk("[rknpu] %s power-up timeout, BISR_STS4=0x%08x "
			       "PWR_GATE_STS0=0x%08x\n",
			       d->name, st, rd(pmu, PMU_PWR_GATE_STS0));
			return err;
		}
	}

	/* Release the domain BIU from idle so AHB/AXI ports accept traffic. */
	wr_masked(pmu, PMU_BIU_IDLE_SFTCON0, d->idle_bit, 0U);
	barrier_dsync_fence_full();
	err = poll_bits(pmu, PMU_BIU_IDLE_ACK_STS0, d->idle_bit, 0U, PMU_POLL_US, &st);
	if (err) {
		printk("[rknpu] %s idle-ack release timeout, BIU_IDLE_ACK_STS0=0x%08x\n",
		       d->name, st);
		return err;
	}
	err = poll_bits(pmu, PMU_BIU_IDLE_STS0, d->idle_bit, 0U, PMU_POLL_US, &st);
	if (err) {
		printk("[rknpu] %s idle release timeout, BIU_IDLE_STS0=0x%08x\n", d->name, st);
	}
	return err;
}

static int mmu_command(uint32_t core, uint32_t mmu_off, uint32_t cmd, uint32_t mask, uint32_t want)
{
	mm_reg_t mmu = npu[core] + mmu_off;
	uint32_t st;

	wr(mmu, MMU_COMMAND, cmd);
	if (poll_bits(mmu, MMU_STATUS, mask, want, MMU_POLL_US, &st)) {
		printk("[rknpu] core%u IOMMU@0x%lx command %u timeout, STATUS=0x%08x\n",
		       core, (unsigned long)(npu_phys[core] + mmu_off), cmd, st);
		return -ETIMEDOUT;
	}
	return 0;
}

/* With paging off the IOMMU forwards the 32-bit NPU address unchanged to the bus. */
static int mmu_bypass(uint32_t core, uint32_t mmu_off)
{
	mm_reg_t mmu = npu[core] + mmu_off;
	int err = 0;

	if (rd(mmu, MMU_STATUS) & MMU_ST_PAGING) {
		err = mmu_command(core, mmu_off, MMU_CMD_ENABLE_STALL, MMU_ST_STALL, MMU_ST_STALL);
		if (!err) {
			err = mmu_command(core, mmu_off, MMU_CMD_DISABLE_PAGING, MMU_ST_PAGING, 0U);
		}
	}
	wr(mmu, MMU_INT_MASK, 0U);
	wr(mmu, MMU_DTE_ADDR, 0U);
	wr(mmu, MMU_INT_CLEAR, rd(mmu, MMU_INT_RAW));
	if (rd(mmu, MMU_STATUS) & MMU_ST_STALL) {
		int stall_err = mmu_command(core, mmu_off, MMU_CMD_DISABLE_STALL, MMU_ST_STALL, 0U);

		err = err ? err : stall_err;
	}
	if (!err && (rd(mmu, MMU_STATUS) & MMU_ST_PAGING)) {
		err = -EIO;
	}
	return err;
}

static int iommu_bypass_core(uint32_t core)
{
	/* Core 0 has IOMMUs at +0x9000 and +0xa000; Cores 1 and 2 have ONLY +0xa000. */
	if (core == 0U) {
		int err0 = mmu_bypass(0U, MMU0_OFFSET);
		int err1 = mmu_bypass(0U, MMU1_OFFSET);

		return err0 ? err0 : err1;
	}
	return mmu_bypass(core, MMU1_OFFSET);
}

static void soft_reset_core(uint32_t core)
{
	uint32_t reg_idx = core_resets[core].reg_idx;
	uint32_t mask = core_resets[core].mask;

	/* Hold A/H resets for >= 32 cycles of the slower clock, then release together. */
	wr_masked(cru, CRU_SOFTRST_CON(reg_idx), mask, mask);
	barrier_dsync_fence_full();
	k_busy_wait(10);
	wr_masked(cru, CRU_SOFTRST_CON(reg_idx), mask, 0U);
	barrier_dsync_fence_full();
	k_busy_wait(10);
	rknpu_dpu_invalidate_silu_lut_core(core);
}

static int reset_and_bypass_core(uint32_t core)
{
	soft_reset_core(core);
	return iommu_bypass_core(core);
}

static void dump_core_locked(uint32_t c)
{
	const struct bisr_domain *d = &npu_domains[c];

	if (!pmu_is_unimplemented() &&
	    (!(rd(pmu, PMU_BISR_STS4) & d->repair_bit) ||
	     (rd(pmu, PMU_BIU_IDLE_STS0) & d->idle_bit))) {
		printk("[rknpu] core%u (%s) is down or idle; registers not read\n", c, d->name);
		return;
	}
	printk("[rknpu] core%u PC VERSION=0x%08x NUM=0x%08x DATA_ADDR=0x%08x AMOUNT=0x%08x "
	       "TASK_CON=0x%08x TASK_STATUS=0x%08x\n",
	       c, rd(npu[c], NPU_VERSION), rd(npu[c], NPU_VERSION_NUM),
	       rd(npu[c], NPU_PC_DATA_ADDR), rd(npu[c], NPU_PC_DATA_AMOUNT),
	       rd(npu[c], NPU_PC_TASK_CON), rd(npu[c], NPU_PC_TASK_STATUS));
	printk("[rknpu] core%u INT MASK=0x%08x STATUS=0x%08x RAW=0x%08x ENABLE_MASK=0x%08x\n",
	       c, rd(npu[c], NPU_INT_MASK), rd(npu[c], NPU_INT_STATUS), rd(npu[c], NPU_INT_RAW),
	       rd(npu[c], NPU_ENABLE_MASK));
	printk("[rknpu] core%u S_STATUS CNA=0x%08x CORE=0x%08x DPU=0x%08x PPU=0x%08x\n",
	       c, rd(npu[c], NPU_CNA_S_STATUS), rd(npu[c], NPU_CORE_S_STATUS),
	       rd(npu[c], NPU_DPU_S_STATUS), rd(npu[c], NPU_PPU_S_STATUS));

	if (c == 0U) {
		mm_reg_t m0 = npu[0] + MMU0_OFFSET;

		printk("[rknpu] core0 IOMMU@0x%lx STATUS=0x%08x DTE=0x%08x FAULT=0x%08x RAW=0x%08x\n",
		       (unsigned long)(npu_phys[0] + MMU0_OFFSET), rd(m0, MMU_STATUS),
		       rd(m0, MMU_DTE_ADDR), rd(m0, MMU_FAULT_ADDR), rd(m0, MMU_INT_RAW));
	}
	mm_reg_t m1 = npu[c] + MMU1_OFFSET;

	printk("[rknpu] core%u IOMMU@0x%lx STATUS=0x%08x DTE=0x%08x FAULT=0x%08x RAW=0x%08x\n",
	       c, (unsigned long)(npu_phys[c] + MMU1_OFFSET), rd(m1, MMU_STATUS),
	       rd(m1, MMU_DTE_ADDR), rd(m1, MMU_FAULT_ADDR), rd(m1, MMU_INT_RAW));
}

static void dump_state_locked(void)
{
	printk("[rknpu] CRU CLKSEL73=0x%08x CLKSEL74=0x%08x GATE27=0x%08x GATE28=0x%08x "
	       "GATE29=0x%08x GATE30=0x%08x\n",
	       rd(cru, CRU_CLKSEL_CON(73)), rd(cru, CRU_CLKSEL_CON(74)),
	       rd(cru, CRU_GATE_CON(27)), rd(cru, CRU_GATE_CON(28)),
	       rd(cru, CRU_GATE_CON(29)), rd(cru, CRU_GATE_CON(30)));
	printk("[rknpu] CRU SOFTRST27=0x%08x SOFTRST28=0x%08x SOFTRST30=0x%08x "
	       "clock=%u MHz (%s) active_mask=0x%x\n",
	       rd(cru, CRU_SOFTRST_CON(27)), rd(cru, CRU_SOFTRST_CON(28)),
	       rd(cru, CRU_SOFTRST_CON(30)), current_clock_mhz,
	       current_clock_scmi ? "scmi" : "cru", active_core_mask);
	printk("[rknpu] PMU PWR_GATE_STS0=0x%08x BISR_STS4=0x%08x MEM_STS0=0x%08x "
	       "IDLE_ACK=0x%08x IDLE=0x%08x\n",
	       rd(pmu, PMU_PWR_GATE_STS0), rd(pmu, PMU_BISR_STS4), rd(pmu, PMU_PWR_MEM_STS0),
	       rd(pmu, PMU_BIU_IDLE_ACK_STS0), rd(pmu, PMU_BIU_IDLE_STS0));

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		dump_core_locked(c);
	}
}

void rknpu_dump_state(void)
{
	k_mutex_lock(&rknpu_lock, K_FOREVER);
	map_registers();
	dump_state_locked();
	k_mutex_unlock(&rknpu_lock);
}

#ifdef CONFIG_LLM_RKNPU_IRQ
static void rknpu_irq_handler(const void *arg)
{
	uint32_t c = POINTER_TO_UINT(arg);
	uint32_t st = rd(npu[c], NPU_INT_STATUS);

	atomic_or(&core_irq_status[c], (atomic_val_t)st);
	wr(npu[c], NPU_INT_MASK, 0U);
	barrier_dsync_fence_full();
	k_sem_give(&core_sem[c]);
}
#endif

static int bringup_core_locked(uint32_t c, uint32_t *ver_out, uint32_t *ver_num_out)
{
	int err = power_on_bisr_domain(&npu_domains[c]);

	if (err) {
		return err;
	}
	err = reset_and_bypass_core(c);
	if (err) {
		return err;
	}

	uint32_t version = rd(npu[c], NPU_VERSION);
	uint32_t version_num = rd(npu[c], NPU_VERSION_NUM);

	if (version == 0xffffffffU || version == 0U) {
		printk("[rknpu] core%u register file not responding (VERSION=0x%08x)\n", c, version);
		return -EIO;
	}
	wr(npu[c], NPU_INT_MASK, 0U);
	wr(npu[c], NPU_INT_CLEAR, INT_ALL);
	if (ver_out) {
		*ver_out = version;
	}
	if (ver_num_out) {
		*ver_num_out = version_num;
	}
	return 0;
}

int rknpu_device_init(void)
{
	uint32_t versions[RKNPU_MAX_CORES] = { 0 };
	uint32_t version_nums[RKNPU_MAX_CORES] = { 0 };
	uint32_t online_mask = 0U;
	int err;

	k_mutex_lock(&rknpu_lock, K_FOREVER);
	if (ready) {
		k_mutex_unlock(&rknpu_lock);
		return 0;
	}

	map_registers();
	setup_clocks_locked();

	err = power_on_vd_npu();
	if (!err) {
		err = bringup_core_locked(0U, &versions[0], &version_nums[0]);
	}
	if (err) {
		dump_state_locked();
		k_mutex_unlock(&rknpu_lock);
		return err;
	}
	online_mask = RKNPU_CORE_MASK_0;

	/* Bring up secondary cores 1 and 2; fall back gracefully to core 0 if either fails. */
	for (uint32_t c = 1U; c < RKNPU_MAX_CORES; ++c) {
		int sec_err = bringup_core_locked(c, &versions[c], &version_nums[c]);

		if (sec_err == 0) {
			online_mask |= BIT(c);
		} else {
			printk("[rknpu] core%u bring-up failed (%d)\n", c, sec_err);
		}
	}

	if (online_mask == RKNPU_CORE_MASK_ALL) {
		active_core_mask = RKNPU_CORE_MASK_ALL;
	} else {
		active_core_mask = RKNPU_CORE_MASK_0;
		printk("[rknpu] secondary core bring-up incomplete (online=0x%x); "
		       "falling back to core0 only (0x1)\n",
		       online_mask);
	}

#if RKNPU_HAS_SCMI
	/* PD_NPUTOP (containing PVTPLL_NPU) is now up; try SCMI if boot rate needs it. */
	if (CONFIG_LLM_RKNPU_CLOCK_MHZ != current_clock_mhz) {
		int scmi_rc = set_clock_scmi_locked(CONFIG_LLM_RKNPU_CLOCK_MHZ);

		if (scmi_rc != 0) {
			printk("[rknpu] SCMI clock %u MHz failed (%d); staying at %u MHz (cru)\n",
			       (unsigned int)CONFIG_LLM_RKNPU_CLOCK_MHZ, scmi_rc,
			       current_clock_mhz);
		}
	}
#endif

#ifdef CONFIG_LLM_RKNPU_IRQ
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		k_sem_init(&core_sem[c], 0, 1);
		atomic_set(&core_irq_status[c], 0);
		irq_available[c] = false;
		irq_armed[c] = false;
	}
	IRQ_CONNECT(RKNPU_IRQ_CORE0, 0xa0, rknpu_irq_handler, UINT_TO_POINTER(0U), 0);
	IRQ_CONNECT(RKNPU_IRQ_CORE1, 0xa0, rknpu_irq_handler, UINT_TO_POINTER(1U), 0);
	IRQ_CONNECT(RKNPU_IRQ_CORE2, 0xa0, rknpu_irq_handler, UINT_TO_POINTER(2U), 0);
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (active_core_mask & BIT(c)) {
			irq_available[c] = true;
			irq_enable(core_irq[c]);
			irq_armed[c] = true;
		}
	}
#endif

	ready = true;
	publish_runtime_state();

	printk("[rknpu] ready: core_mask=0x%x version=0x%08x/0x%04x clock=%u MHz (%s) "
	       "IOMMU bypass\n",
	       active_core_mask, versions[0], version_nums[0] & 0xffffU,
	       current_clock_mhz, current_clock_scmi ? "scmi" : "cru");
	k_mutex_unlock(&rknpu_lock);
	return 0;
}

int rknpu_set_clock_mhz(uint32_t mhz, bool prefer_scmi)
{
	int err;

	if (mhz < 198U || mhz > 1000U) {
		return -EINVAL;
	}
	if (!ready) {
		err = rknpu_device_init();
		if (err) {
			return err;
		}
	}

	k_sem_take(&hw_busy_sem, K_FOREVER);
	k_mutex_lock(&rknpu_lock, K_FOREVER);

#if RKNPU_HAS_SCMI
	if (prefer_scmi) {
		err = set_clock_scmi_locked(mhz);
		if (err == 0) {
			goto out;
		}
		printk("[rknpu] SCMI clock %u MHz failed (%d); trying CRU fallback\n", mhz, err);
	}
#else
	ARG_UNUSED(prefer_scmi);
#endif
	err = set_clock_cru_locked(mhz);

#if RKNPU_HAS_SCMI
out:
#endif
	k_mutex_unlock(&rknpu_lock);
	k_sem_give(&hw_busy_sem);
	return err;
}

static uint32_t group_status(uint32_t st)
{
	uint32_t out = 0U;

	/* Each unit raises one of two ping-pong group bits; either one means the unit finished. */
	for (uint32_t pair = 0x3U; pair <= INT_PPU_DONE; pair <<= 2) {
		if (st & pair) {
			out |= pair;
		}
	}
	return out;
}

static int check_single_regcmd(uint32_t addr, uint32_t count, uint32_t *done_mask)
{
	const volatile uint64_t *list = (const volatile uint64_t *)(uintptr_t)addr;
	uint64_t amounts = list[count - 3U];
	uint64_t version = list[count - 2U];
	uint64_t op_en = list[count - 1U];

	if (RC_TARGET(op_en) != RC_TARGET_OP_EN || RC_OFFSET(op_en) != RC_OP_EN) {
		printk("[rknpu] last entry 0x%016llx is not op_en\n", (unsigned long long)op_en);
		return -EINVAL;
	}
	if (RC_TARGET(version) != RC_TARGET_VERSION) {
		printk("[rknpu] entry before op_en 0x%016llx is not 0x0041\n",
		       (unsigned long long)version);
		return -EINVAL;
	}
	if (RC_TARGET(amounts) != RC_TARGET_PC || RC_OFFSET(amounts) != RC_PC_AMOUNTS ||
	    RC_VALUE(amounts) != 0U) {
		printk("[rknpu] tail 0x%016llx does not end the PC chain\n",
		       (unsigned long long)amounts);
		return -EINVAL;
	}

	uint32_t units = RC_VALUE(op_en);

	if (units & OP_EN_PPU) {
		*done_mask = INT_PPU_DONE;
	} else if (units & OP_EN_DPU) {
		*done_mask = INT_DPU_DONE;
	} else {
		printk("[rknpu] op_en 0x%x enables neither DPU nor PPU\n", units);
		return -EINVAL;
	}
	return 0;
}

static int check_chain_light(const struct rknpu_core_chain *ch)
{
	if (ch->task_count == 0U || ch->task_count > RKNPU_MAX_CHAIN_TASKS) {
		return -EINVAL;
	}
	if (ch->first_addr == 0U || (ch->first_addr & 0xfU) != 0U) {
		return -EINVAL;
	}
	if (ch->first_qwords < RKNPU_PC_TAIL_COUNT || ch->first_qwords > RKNPU_REGCMD_MAX_COUNT) {
		return -EINVAL;
	}
	if (ch->done_mask == 0U || (ch->done_mask & ~(INT_DPU_DONE | INT_PPU_DONE)) != 0U) {
		return -EINVAL;
	}

	uint64_t first_bytes = (uint64_t)ch->first_qwords * sizeof(uint64_t);

	if (!in_ram(ch->first_addr, first_bytes)) {
		return -EFAULT;
	}

	const volatile uint64_t *list = (const volatile uint64_t *)(uintptr_t)ch->first_addr;
	uint64_t next_word = list[ch->first_qwords - 4U];
	uint64_t amounts = list[ch->first_qwords - 3U];
	uint64_t version = list[ch->first_qwords - 2U];
	uint64_t op_en = list[ch->first_qwords - 1U];

	if (RC_TARGET(op_en) != RC_TARGET_OP_EN || RC_OFFSET(op_en) != RC_OP_EN ||
	    RC_TARGET(version) != RC_TARGET_VERSION ||
	    RC_TARGET(amounts) != RC_TARGET_PC || RC_OFFSET(amounts) != RC_PC_AMOUNTS) {
		return -EINVAL;
	}
	if (ch->task_count == 1U) {
		if (RC_VALUE(amounts) != 0U) {
			return -EINVAL;
		}
	} else {
		uint32_t next_addr = RC_VALUE(next_word);

		if (RC_VALUE(amounts) == 0U ||
		    RC_TARGET(next_word) != RC_TARGET_PC ||
		    RC_OFFSET(next_word) != RC_PC_BASE_ADDR ||
		    next_addr == 0U || (next_addr & 0xfU) != 0U ||
		    !in_ram(next_addr, RKNPU_PC_TAIL_COUNT * sizeof(uint64_t))) {
			return -EINVAL;
		}
	}
	return 0;
}

static bool span_covered(uint64_t addr, uint64_t bytes,
			 const uint64_t cleaned_addr[RKNPU_MAX_CORES],
			 const uint64_t cleaned_bytes[RKNPU_MAX_CORES], uint32_t count)
{
	for (uint32_t i = 0U; i < count; ++i) {
		if (addr >= cleaned_addr[i] && bytes <= cleaned_bytes[i] &&
		    addr - cleaned_addr[i] <= cleaned_bytes[i] - bytes) {
			return true;
		}
	}
	return false;
}

static int clean_chain_buffers(uint32_t core_mask,
			       const struct rknpu_core_chain chains[RKNPU_MAX_CORES],
			       uint32_t flags)
{
	uint64_t cleaned_addr[RKNPU_MAX_CORES] = { 0 };
	uint64_t cleaned_bytes[RKNPU_MAX_CORES] = { 0 };
	uint32_t cleaned_cnt = 0U;

	if (flags & RKNPU_SUBMIT_NO_CLEAN) {
		return 0;
	}

	/* First pass: clean explicit spans provided by caller (deduplicating overlaps). */
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c)) || chains[c].clean_bytes == 0U) {
			continue;
		}
		uint32_t addr = chains[c].clean_addr;
		uint32_t bytes = chains[c].clean_bytes;

		if (addr == 0U) {
			return -EINVAL;
		}
		if (span_covered(addr, bytes, cleaned_addr, cleaned_bytes, cleaned_cnt)) {
			continue;
		}
		int err = rknpu_cache_clean(addr, bytes);

		if (err) {
			return err;
		}
		cleaned_addr[cleaned_cnt] = addr;
		cleaned_bytes[cleaned_cnt] = bytes;
		cleaned_cnt++;
	}

	/* Second pass: handle cores whose clean_bytes == 0. */
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c)) || chains[c].clean_bytes != 0U) {
			continue;
		}
		uint64_t first_bytes = (uint64_t)chains[c].first_qwords * sizeof(uint64_t);

		if (span_covered(chains[c].first_addr, first_bytes,
				 cleaned_addr, cleaned_bytes, cleaned_cnt)) {
			continue;
		}
		if (chains[c].task_count > 1U) {
			return -EINVAL;
		}
		int err = rknpu_cache_clean(chains[c].first_addr, (size_t)first_bytes);

		if (err) {
			return err;
		}
		cleaned_addr[cleaned_cnt] = chains[c].first_addr;
		cleaned_bytes[cleaned_cnt] = first_bytes;
		cleaned_cnt++;
	}

	return 0;
}

int rknpu_submit_chain_start(uint32_t core_mask,
			     const struct rknpu_core_chain chains[RKNPU_MAX_CORES],
			     uint32_t flags, uint32_t timeout_us,
			     struct rknpu_async_job *job)
{
	int err;

	if (!chains || !job || !valid_core_mask(core_mask)) {
		return -EINVAL;
	}

	k_sem_take(&hw_busy_sem, K_FOREVER);
	k_mutex_lock(&rknpu_lock, K_FOREVER);

	if (!ready || (core_mask & active_core_mask) != core_mask) {
		err = -ENODEV;
		goto err_unlock;
	}

	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c))) {
			continue;
		}
		err = check_chain_light(&chains[c]);
		if (err) {
			goto err_unlock;
		}
	}

	err = clean_chain_buffers(core_mask, chains, flags);
	if (err) {
		goto err_unlock;
	}
	barrier_dsync_fence_full();

	bool use_irq_job = false;
#ifdef CONFIG_LLM_RKNPU_IRQ
	if (!(flags & RKNPU_SUBMIT_POLL)) {
		use_irq_job = true;
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if ((core_mask & BIT(c)) && !irq_available[c]) {
				use_irq_job = false;
				break;
			}
		}
	}
#endif

	uint32_t pp_bit = (flags & RKNPU_SUBMIT_NO_PP) ? 0U : PC_TASK_PP_EN;

	/* Program all active cores before launching them back-to-back. */
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (!(core_mask & BIT(c))) {
			continue;
		}
		const struct rknpu_core_chain *ch = &chains[c];
		uint32_t s_ptr = S_POINTER_PINGPONG + (c << 28);

#ifdef CONFIG_LLM_RKNPU_IRQ
		if (use_irq_job) {
			atomic_set(&core_irq_status[c], 0);
			k_sem_reset(&core_sem[c]);
			if (!irq_armed[c]) {
				irq_enable(core_irq[c]);
				irq_armed[c] = true;
			}
		} else if (irq_armed[c]) {
			/* Keep GIC IRQ masked during polling while NPU_INT_MASK tracks completion. */
			irq_disable(core_irq[c]);
			irq_armed[c] = false;
		}
#endif
		wr(npu[c], NPU_PC_DATA_ADDR, PC_DATA_ADDR_SLAVE);
		wr(npu[c], NPU_CNA_S_POINTER, s_ptr);
		wr(npu[c], NPU_CORE_S_POINTER, s_ptr);
		wr(npu[c], NPU_INT_CLEAR, INT_ALL);
		wr(npu[c], NPU_PC_DATA_ADDR, ch->first_addr);
		wr(npu[c], NPU_PC_DATA_AMOUNT, DIV_ROUND_UP(ch->first_qwords, 2U) - 1U);
		wr(npu[c], NPU_INT_MASK, ch->done_mask);
		wr(npu[c], NPU_INT_CLEAR, ch->done_mask);
		wr(npu[c], NPU_PC_TASK_CON,
		   PC_TASK_CON_BIT14 | PC_TASK_COUNT_CLEAR | pp_bit | (ch->task_count & 0xfffU));
		wr(npu[c], NPU_PC_DMA_BASE, 0U);

		job->done_mask[c] = ch->done_mask;
		job->task_count[c] = ch->task_count;
	}

	job->core_mask = core_mask;
	job->flags = (flags & ~(RKNPU_SUBMIT_POLL | RKNPU_SUBMIT_IRQ)) |
		     (use_irq_job ? RKNPU_SUBMIT_IRQ : RKNPU_SUBMIT_POLL);
	job->timeout_us = (timeout_us != 0U) ? timeout_us : RKNPU_SUBMIT_TIMEOUT_US;
	job->active = true;

	barrier_dsync_fence_full();
	job->start_cyc = k_cycle_get_64();

	/* Back-to-back PC kick across all active cores. */
	for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
		if (core_mask & BIT(c)) {
			wr(npu[c], NPU_PC_OP_EN, 1U);
			wr(npu[c], NPU_PC_OP_EN, 0U);
		}
	}

	k_mutex_unlock(&rknpu_lock);
	return 0;

err_unlock:
	k_mutex_unlock(&rknpu_lock);
	k_sem_give(&hw_busy_sem);
	return err;
}

int rknpu_submit_chain_wait(struct rknpu_async_job *job, uint64_t *hw_ns_out)
{
	if (!job || !job->active) {
		return -EINVAL;
	}

	uint32_t core_mask = job->core_mask;
	uint32_t pending = core_mask;
	bool woke[RKNPU_MAX_CORES] = { false, false, false };
	uint64_t limit = k_us_to_cyc_ceil64(job->timeout_us);
	int err = 0;
	uint32_t err_core = 0U;
	uint32_t err_raw = 0U;
	uint32_t err_st = 0U;

#ifdef CONFIG_LLM_RKNPU_IRQ
	if (job->flags & RKNPU_SUBMIT_IRQ) {
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(pending & BIT(c))) {
				continue;
			}
			uint64_t now = k_cycle_get_64();
			uint64_t elapsed_so_far = now - job->start_cyc;
			k_timeout_t wait_to = (elapsed_so_far >= limit)
						      ? K_NO_WAIT
						      : K_USEC(k_cyc_to_us_ceil64(limit -
										  elapsed_so_far));
			int sem_rc = k_sem_take(&core_sem[c], wait_to);
			uint32_t raw = rd(npu[c], NPU_INT_RAW);
			uint32_t st = (uint32_t)atomic_get(&core_irq_status[c]) |
				      rd(npu[c], NPU_INT_STATUS);

			if (raw & (INT_DMA_RD_ERR | INT_DMA_WR_ERR)) {
				err = -EIO;
				err_core = c;
				err_raw = raw;
				err_st = st;
				goto wait_done;
			}
			if ((group_status(st) & job->done_mask[c]) == job->done_mask[c]) {
				if (sem_rc == 0) {
					woke[c] = true;
				} else {
					/* Hardware completed without delivering GIC IRQ. */
					irq_disable(core_irq[c]);
					irq_armed[c] = false;
					irq_available[c] = false;
					printk("[rknpu] core%u no completion IRQ, "
					       "disabling IRQ for core%u\n",
					       c, c);
				}
				pending &= ~BIT(c);
			} else if (sem_rc == 0) {
				/* Early/spurious wake; mask GIC IRQ and finish in poll loop. */
				irq_disable(core_irq[c]);
				irq_armed[c] = false;
				wr(npu[c], NPU_INT_MASK, job->done_mask[c]);
			} else {
				err = -ETIMEDOUT;
				err_core = c;
				err_raw = raw;
				err_st = st;
				goto wait_done;
			}
		}
	}
#endif

	/* Low-latency concurrent poll across all remaining active cores. */
	while (pending != 0U) {
		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(pending & BIT(c))) {
				continue;
			}
			uint32_t st = rd(npu[c], NPU_INT_STATUS);
#ifdef CONFIG_LLM_RKNPU_IRQ
			if (job->flags & RKNPU_SUBMIT_IRQ) {
				st |= (uint32_t)atomic_get(&core_irq_status[c]);
			}
#endif
			uint32_t raw = rd(npu[c], NPU_INT_RAW);

			if (raw & (INT_DMA_RD_ERR | INT_DMA_WR_ERR)) {
				err = -EIO;
				err_core = c;
				err_raw = raw;
				err_st = st;
				goto wait_done;
			}
			if ((group_status(st) & job->done_mask[c]) == job->done_mask[c]) {
				pending &= ~BIT(c);
			}
		}
		if (pending != 0U && (k_cycle_get_64() - job->start_cyc) > limit) {
			err = -ETIMEDOUT;
			for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
				if (pending & BIT(c)) {
					err_core = c;
					err_st = rd(npu[c], NPU_INT_STATUS);
#ifdef CONFIG_LLM_RKNPU_IRQ
					if (job->flags & RKNPU_SUBMIT_IRQ) {
						err_st |= (uint32_t)atomic_get(&core_irq_status[c]);
					}
#endif
					err_raw = rd(npu[c], NPU_INT_RAW);
					break;
				}
			}
			goto wait_done;
		}
	}

wait_done:
	{
		uint64_t elapsed = k_cycle_get_64() - job->start_cyc;
		if (unlikely(g_rknpu_trace_en)) {
			rknpu_trace_record(job->start_cyc, elapsed, RKNPU_TRK_NPU,
					    g_rknpu_trace_op, core_mask);
		}
		k_spinlock_key_t key = k_spin_lock(&profile_lock);

		for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
			if (!(core_mask & BIT(c))) {
				continue;
			}
			profile.core[c].submissions++;
			profile.core[c].chained_tasks += job->task_count[c];
			profile.core[c].irq_wakes += woke[c] ? 1U : 0U;
			profile.core[c].wait_cycles += elapsed;
			profile.core[c].max_wait_cycles =
				MAX(profile.core[c].max_wait_cycles, elapsed);
			if (err == -ETIMEDOUT && c == err_core) {
				profile.core[c].timeouts++;
			} else if (err == -EIO && c == err_core) {
				profile.core[c].dma_errors++;
			}
		}
		k_spin_unlock(&profile_lock, key);

		if (hw_ns_out) {
			*hw_ns_out = k_cyc_to_ns_floor64(elapsed);
		}

		k_mutex_lock(&rknpu_lock, K_FOREVER);

		if (err) {
			printk("[rknpu] chain mask=0x%x core%u %s after %llu us: "
			       "st=0x%05x raw=0x%05x mask=0x%03x task_counter=%u/%u\n",
			       core_mask, err_core, err == -EIO ? "DMA error" : "timeout",
			       (unsigned long long)k_cyc_to_us_floor64(elapsed),
			       err_st, err_raw, job->done_mask[err_core],
			       rd(npu[err_core], NPU_PC_TASK_STATUS) & 0xfffU,
			       job->task_count[err_core]);
			dump_state_locked();
			for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
				if (!(core_mask & BIT(c))) {
					continue;
				}
				wr(npu[c], NPU_INT_MASK, 0U);
				wr(npu[c], NPU_INT_CLEAR, INT_ALL);
				if (reset_and_bypass_core(c)) {
					printk("[rknpu] core%u recovery failed\n", c);
					if (c == 0U) {
						ready = false;
						active_core_mask = 0U;
					} else {
						active_core_mask = RKNPU_CORE_MASK_0;
					}
					publish_runtime_state();
				}
			}
		} else {
			for (uint32_t c = 0U; c < RKNPU_MAX_CORES; ++c) {
				if (!(core_mask & BIT(c))) {
					continue;
				}
				wr(npu[c], NPU_INT_MASK, 0U);
				wr(npu[c], NPU_INT_CLEAR, INT_ALL);
			}
		}

		job->active = false;
		k_mutex_unlock(&rknpu_lock);
		k_sem_give(&hw_busy_sem);
	}

	if (!err) {
		/* Order hardware completion before CPU reads of NPU output buffers. */
		barrier_dmem_fence_full();
	}
	return err;
}

int rknpu_submit_chain(uint32_t core_mask,
		       const struct rknpu_core_chain chains[RKNPU_MAX_CORES],
		       uint32_t flags, uint32_t timeout_us, uint64_t *hw_ns_out)
{
	struct rknpu_async_job job = { 0 };
	int err = rknpu_submit_chain_start(core_mask, chains, flags, timeout_us, &job);

	if (err) {
		return err;
	}
	return rknpu_submit_chain_wait(&job, hw_ns_out);
}

int rknpu_submit(uint32_t addr, uint32_t count)
{
	uint64_t bytes = (uint64_t)count * sizeof(uint64_t);
	uint32_t done_mask;
	struct rknpu_core_chain chains[RKNPU_MAX_CORES] = { 0 };
	uint32_t flags = RKNPU_PC_PINGPONG ? 0U : RKNPU_SUBMIT_NO_PP;
	int err;

	if (count < RKNPU_PC_TAIL_COUNT || count > RKNPU_REGCMD_MAX_COUNT || (addr & 0xfU) ||
	    addr == 0U) {
		return -EINVAL;
	}
	if (!in_ram(addr, bytes)) {
		return -EFAULT;
	}
	if (!ready) {
		return -ENODEV;
	}

	err = check_single_regcmd(addr, count, &done_mask);
	if (err) {
		return err;
	}

	chains[0].first_addr = addr;
	chains[0].first_qwords = count;
	chains[0].task_count = 1U;
	chains[0].clean_addr = addr;
	chains[0].clean_bytes = (uint32_t)bytes;
	chains[0].done_mask = done_mask;

	return rknpu_submit_chain(RKNPU_CORE_MASK_0, chains, flags, RKNPU_SUBMIT_TIMEOUT_US, NULL);
}

int rknpu_cache_clean(uint32_t addr, size_t size)
{
	if (!in_ram(addr, size)) {
		return -EFAULT;
	}
	uint64_t start = k_cycle_get_64();
	int rc = sys_cache_data_flush_range((void *)(uintptr_t)addr, size);

	return record_cache(&profile.clean, start, size, rc);
}

int rknpu_cache_invalidate(uint32_t addr, size_t size)
{
	if ((addr | size) & (CACHE_LINE - 1U)) {
		return -EINVAL;
	}
	if (!in_ram(addr, size)) {
		return -EFAULT;
	}
	uint64_t start = k_cycle_get_64();
	int rc = sys_cache_data_invd_range((void *)(uintptr_t)addr, size);

	return record_cache(&profile.invalidate, start, size, rc);
}
