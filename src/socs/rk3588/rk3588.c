/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/arch/arm64/cpu.h>
#include <zephyr/arch/arm64/cache.h>
#include <zephyr/devicetree.h>
#include <zephyr/kernel.h>
#include <errno.h>
#include <stdio.h>

#include "rk3588.h"

/* The application Kconfig reads both regions directly from the board overlay. */
#define ARENA_END (CONFIG_LLM_ARENA_PHYS_ADDR + (uint64_t)CONFIG_LLM_ARENA_MAX_SIZE)
#define MODEL_END (CONFIG_LLM_MODEL_PHYS_ADDR + (uint64_t)CONFIG_LLM_MODEL_MAX_SIZE)

BUILD_ASSERT(IS_ALIGNED(CONFIG_LLM_ARENA_PHYS_ADDR | CONFIG_LLM_ARENA_MAX_SIZE |
			 CONFIG_LLM_MODEL_PHYS_ADDR | CONFIG_LLM_MODEL_MAX_SIZE, BIT(21)),
	     "LLM regions must be 2 MiB aligned");
BUILD_ASSERT(CONFIG_LLM_ARENA_MAX_SIZE && CONFIG_LLM_MODEL_MAX_SIZE &&
	     DT_REG_ADDR(DT_CHOSEN(zephyr_sram)) + DT_REG_SIZE(DT_CHOSEN(zephyr_sram)) <=
		     CONFIG_LLM_ARENA_PHYS_ADDR &&
	     ARENA_END <= CONFIG_LLM_MODEL_PHYS_ADDR && MODEL_END <= BIT64(32),
	     "Expected separate Zephyr RAM, arena and model regions in low DDR");

#define ID_AA64ISAR0_DP_MASK     GENMASK64(47, 44)
#define MIDR_PARTNUM_MASK        GENMASK64(15, 4)
#define ID_AA64ISAR0_ATOMIC_MASK GENMASK64(23, 20)
#define CORTEX_A55_PART 0xd05U
#define CORTEX_A76_PART 0xd0bU

/* Slot order is independent of the order in which Zephyr brings CPUs up. */
static const uint64_t slot_affinity[] = {
	DT_REG_ADDR(DT_NODELABEL(a76_cpu0)), DT_REG_ADDR(DT_NODELABEL(a76_cpu1)),
	DT_REG_ADDR(DT_NODELABEL(a76_cpu2)), DT_REG_ADDR(DT_NODELABEL(a76_cpu3)),
	DT_REG_ADDR(DT_NODELABEL(a55_cpu0)), DT_REG_ADDR(DT_NODELABEL(a55_cpu1)),
	DT_REG_ADDR(DT_NODELABEL(a55_cpu2)), DT_REG_ADDR(DT_NODELABEL(a55_cpu3)),
};

BUILD_ASSERT(ARRAY_SIZE(slot_affinity) == CONFIG_MP_MAX_NUM_CPUS,
	     "The RK3588 inference engine requires all eight CPUs");
static int slot_to_cpu[ARRAY_SIZE(slot_affinity)];

struct cpu_sample {
	uint64_t mpidr;
	uint64_t midr;
	uint64_t isar0;
	uint64_t ctr;
	int cpu;
};

static struct k_thread probe_thread;
K_THREAD_STACK_DEFINE(probe_stack, 2048);

static void sample_cpu(void *arg, void *unused1, void *unused2)
{
	struct cpu_sample *sample = arg;

	ARG_UNUSED(unused1);
	ARG_UNUSED(unused2);
	sample->cpu = arch_curr_cpu()->id;
	sample->mpidr = GET_MPIDR();
	sample->midr = read_sysreg(midr_el1);
	sample->isar0 = read_sysreg(id_aa64isar0_el1);
	sample->ctr = read_sysreg(ctr_el0);
}

struct llm_request {
	shell_cmd_handler handler;
	const struct shell *sh;
	size_t argc;
	char **argv;
	struct k_sem done;
	int result;
};

static struct k_thread inference_thread;
K_THREAD_STACK_DEFINE(inference_stack, 32768);
K_MSGQ_DEFINE_STATIC_TYPE(inference_queue, struct llm_request *, 1);
static atomic_t inference_ready;
static atomic_t vm2_sim_enabled;
static atomic_t vm2_sim_dirty;

static void inference_loop(void *unused1, void *unused2, void *unused3)
{
	ARG_UNUSED(unused1);
	ARG_UNUSED(unused2);
	ARG_UNUSED(unused3);

	for (;;) {
		struct llm_request *request;

		k_msgq_get(&inference_queue, &request, K_FOREVER);
		request->result = request->handler(request->sh, request->argc, request->argv);
		k_sem_give(&request->done);
	}
}

int llm_rk3588_init(void)
{
	unsigned int seen = 0;

	for (int cpu = 0; cpu < CONFIG_MP_MAX_NUM_CPUS; ++cpu) {
		struct cpu_sample sample = {0};
		k_tid_t thread = k_thread_create(&probe_thread, probe_stack,
						 K_THREAD_STACK_SIZEOF(probe_stack), sample_cpu,
						 &sample, NULL, NULL, K_PRIO_COOP(2), 0, K_FOREVER);
		int err = k_thread_cpu_pin(thread, cpu);

		if (err) {
			k_thread_abort(thread);
			return err;
		}
		k_thread_start(thread);
		err = k_thread_join(thread, K_SECONDS(2));
		if (err) {
			k_thread_abort(thread);
			printf("[cpu] probe did not finish on CPU %d (%d)\n", cpu, err);
			return err;
		}

		uint64_t affinity = MPIDR_TO_CORE(sample.mpidr);
		unsigned int part = FIELD_GET(MIDR_PARTNUM_MASK, sample.midr);
		unsigned int dotprod = FIELD_GET(ID_AA64ISAR0_DP_MASK, sample.isar0);
		unsigned int lse = FIELD_GET(ID_AA64ISAR0_ATOMIC_MASK, sample.isar0);
		unsigned int dminline = (sample.ctr >> CTR_EL0_DMINLINE_SHIFT) &
					CTR_EL0_DMINLINE_MASK;
		unsigned int dcache_line = 4U << dminline;
		unsigned int slot = 0;

		while (slot < ARRAY_SIZE(slot_affinity) && slot_affinity[slot] != affinity) {
			++slot;
		}
		printf("[cpu] logical=%d MPIDR=0x%llx MIDR=0x%llx part=0x%x "
		       "DotProd=%u Atomic=%u D-cache-line=%uB\n",
		       sample.cpu, (unsigned long long)sample.mpidr,
		       (unsigned long long)sample.midr, part, dotprod, lse, dcache_line);
		unsigned int expected_part = slot < LLM_RK3588_A76_COUNT ?
					     CORTEX_A76_PART : CORTEX_A55_PART;
		if (sample.cpu != cpu || slot == ARRAY_SIZE(slot_affinity) || (seen & BIT(slot)) ||
		    part != expected_part || dotprod != 1U || lse < 2U) {
			return -ENODEV;
		}
		seen |= BIT(slot);
		slot_to_cpu[slot] = cpu;
	}

	k_tid_t thread = k_thread_create(&inference_thread, inference_stack,
					 K_THREAD_STACK_SIZEOF(inference_stack), inference_loop,
					 NULL, NULL, NULL, K_PRIO_COOP(2), 0, K_FOREVER);
	int err = k_thread_cpu_pin(thread, slot_to_cpu[0]);

	if (err) {
		k_thread_abort(thread);
		return err;
	}
	k_thread_start(thread);
	atomic_set(&inference_ready, 1);
	return 0;
}

int llm_rk3588_cpu(unsigned int slot)
{
	return slot_to_cpu[slot];
}

void llm_rk3588_set_vm2_sim(bool enable)
{
	atomic_set(&vm2_sim_enabled, enable ? 1 : 0);
	atomic_set(&vm2_sim_dirty, 1);
}

bool llm_rk3588_get_vm2_sim(void)
{
	return atomic_get(&vm2_sim_enabled) != 0;
}

static int apply_vm2_pin(void)
{
	if (!atomic_cas(&vm2_sim_dirty, 1, 0)) {
		return 0;
	}
	int target_cpu = atomic_get(&vm2_sim_enabled) ? slot_to_cpu[LLM_RK3588_VM2_A55_SLOT]
						      : slot_to_cpu[0];

	k_thread_suspend(&inference_thread);
	int err = k_thread_cpu_pin(&inference_thread, target_cpu);

	k_thread_resume(&inference_thread);
	if (err != 0) {
		printk("[cpu] failed to pin inference thread to CPU %d (%d)\n", target_cpu, err);
	}
	return err;
}

int llm_rk3588_run(shell_cmd_handler handler, const struct shell *sh, size_t argc, char **argv)
{
	if (!atomic_get(&inference_ready)) {
		return -ENODEV;
	}

	int pin_err = apply_vm2_pin();
	if (pin_err != 0) {
		return pin_err;
	}

	struct llm_request request = {
		.handler = handler,
		.sh = sh,
		.argc = argc,
		.argv = argv,
	};
	struct llm_request *queued = &request;

	/* The shell argument buffer and request stay live until the handler finishes. */
	k_sem_init(&request.done, 0, 1);
	int err = k_msgq_put(&inference_queue, &queued, K_FOREVER);

	if (err) {
		return err;
	}
	k_sem_take(&request.done, K_FOREVER);

	pin_err = apply_vm2_pin();
	if (pin_err != 0 && request.result == 0) {
		return pin_err;
	}
	return request.result;
}
