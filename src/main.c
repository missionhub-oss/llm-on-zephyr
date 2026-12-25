/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/poweroff.h>

#include "llm_engine.h"
#include "shell_common.h"
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif

static void print_zephyr_logo(void)
{
	printf("\n");
	printf("         ██╗     ██╗     ███╗   ███╗\n");
	printf("███████╗ ██║     ██║     ████╗ ████║\n");
	printf("╚══███╔╝ ██║     ██║     ██╔████╔██║\n");
	printf(" ███╔═╝  ██║     ██║     ██║╚██╔╝██║\n");
	printf("███████╗ ███████╗███████╗██║ ╚═╝ ██║\n");
	printf("╚══════╝ ╚══════╝╚══════╝╚═╝     ╚═╝\n");
	printf("\n");
}

static int run_app(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);

	uint64_t t_boot = k_cycle_get_64();

	if (!IS_ENABLED(CONFIG_LLM_HVF)) {
		printf("os      : Zephyr RTOS %s (%u CPUs, timer=%u Hz)\n",
		       CONFIG_BOARD, arch_num_cpus(), sys_clock_hw_cycles_per_sec());
	} else if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		printf("\n============================================================\n");
		printf(" zLLM on Zephyr RTOS (ARM64 / x86-64 / RK3588 RKNPU2)\n");
		printf("============================================================\n");
		printf("[boot] ready in %.2f ms | cpus=%u | cntfrq=%u Hz\n",
		       zllm_cycles_to_ms(t_boot), arch_num_cpus(),
		       sys_clock_hw_cycles_per_sec());
	} else {
		print_zephyr_logo();
		printf("os      : Zephyr RTOS ARM64 HVF (%u vCPU, %.2f ms boot)\n",
		       arch_num_cpus(), zllm_cycles_to_ms(t_boot));
	}

	if (IS_ENABLED(CONFIG_LLM_AUTO_LOAD) || IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		int rc = zllm_engine_load(ZLLM_BACKEND_AUTO, arch_num_cpus(), NULL);

		if (rc != 0) {
			return rc;
		}
	}

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		const char *bench_prompt = "Explain how a CPU cache works in 3 concise sentences.";
		uint32_t max_cpus = arch_num_cpus();

		printf("\n--- PARITY CHECK (threads=%u) ---\n", max_cpus);
		tp_set_threads(max_cpus);
		zllm_engine_generate(bench_prompt, CONFIG_LLM_BENCH_TOKENS,
				     false, true, true, false);

		printf("\n--- PP34 / TG64 SWEEP (warm) ---\n");
		static const uint32_t sweep[] = { 1, 2, 4, 6, 8, 12, 16 };

		for (size_t s = 0; s < ARRAY_SIZE(sweep); s++) {
			if (sweep[s] > max_cpus) {
				break;
			}
			tp_set_threads(sweep[s]);
			zllm_engine_bench_pp_tg(34, 64, false);
		}
		printf("\n--- %u-CORE PROFILE RUN (pp34/tg64) ---\n", max_cpus);
		tp_set_threads(max_cpus);
		zllm_engine_bench_pp_tg(34, 64, true);

		printf("\n--- MULTI-TURN & CHINESE UTF-8 CHECK ---\n");
		tp_set_threads(max_cpus);
		zllm_engine_generate("My favorite number is 42. Reply with OK.", 16,
				     false, true, false, false);
		zllm_engine_generate("What is my favorite number?", 24,
				     false, false, false, false);
		zllm_engine_generate("用两句话解释什么是实时操作系统RTOS。", 64,
				     false, true, false, false);

		printf("\n--- AUTO BENCH COMPLETE ---\n");
		k_msleep(50);
		sys_poweroff();
	}

	printf("commands: zllm <model|chat|device|bench|train|guard|app|session> | help\n\n");
	return 0;
}

int main(void)
{
#ifdef CONFIG_LLM_RK3588
	int rc = llm_rk3588_init();

	if (rc) {
		printf("[err] RK3588 CPU setup failed: %d\n", rc);
		return rc;
	}
	printf("[cpu] verified %u cores, inference entry on CPU %d (A76)\n",
	       arch_num_cpus(), llm_rk3588_cpu(0));
	return llm_rk3588_run(run_app, NULL, 0, NULL);
#else
	return run_app(NULL, 0, NULL);
#endif
}
