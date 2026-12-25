/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <arm_neon.h>
#include <errno.h>
#include <zephyr/kernel.h>
#ifdef CONFIG_ARM64_PMUV3
#include <zephyr/arch/pmu.h>
#endif

#include "llm_engine.h"
#include "rk3588.h"
#include "rk_perf.h"

#if DT_NODE_HAS_STATUS(DT_NODELABEL(llm_scmi_clk), okay) && defined(CONFIG_CLOCK_CONTROL_ARM_SCMI)
#include <zephyr/drivers/clock_control.h>
#include <string.h>

/* SCMI adjusts DSU together with the little cluster. Leave DDR untouched. */
static int rk_clocks(const struct shell *sh, size_t argc, char **argv)
{
	const struct device *dev = DEVICE_DT_GET(DT_NODELABEL(llm_scmi_clk));
	const uint32_t ids[] = {0, 2, 3};
	const uint32_t rates[] = {1008000000U, 1416000000U, 1416000000U};
	uint32_t previous[ARRAY_SIZE(ids)];

	if (!device_is_ready(dev)) {
		return -ENODEV;
	}
	for (size_t i = 0; i < ARRAY_SIZE(ids); i++) {
		int rc = clock_control_get_rate(dev, UINT_TO_POINTER(ids[i]), &previous[i]);

		if (rc) {
			return rc;
		}
		shell_print(sh, "SCMI clock %u: %u Hz", ids[i], previous[i]);
	}
	uint32_t npu_rate = 0U;
	int npu_rc = clock_control_get_rate(dev, UINT_TO_POINTER(6U), &npu_rate);

	if (npu_rc == 0) {
		shell_print(sh, "SCMI clock 6 (NPU): %u Hz", npu_rate);
	} else {
		shell_print(sh, "SCMI clock 6 (NPU): unavailable (%d)", npu_rc);
	}
	if (argc == 1) {
		return 0;
	}
	bool bench = !strcmp(argv[1], "bench");

	if (!bench && strcmp(argv[1], "816")) {
		return -EINVAL;
	}
	for (size_t i = 0; i < ARRAY_SIZE(ids); i++) {
		if (previous[i] != 816000000U && previous[i] != rates[i]) {
			return -ENOTSUP;
		}
	}
	for (size_t i = 0; i < ARRAY_SIZE(ids); i++) {
		uint32_t hz = bench ? rates[i] : 816000000U;
		int rc = clock_control_set_rate(dev, UINT_TO_POINTER(ids[i]), UINT_TO_POINTER(hz));

		if (rc) {
			while (i > 0) {
				--i;
				int err = clock_control_set_rate(dev, UINT_TO_POINTER(ids[i]),
								 UINT_TO_POINTER(previous[i]));
				if (err) {
					shell_error(sh, "Clock %u restore failed (%d)", ids[i], err);
				}
			}
			return rc;
		}
	}
	return 0;
}

SHELL_CMD_ARG_REGISTER(rk_clocks, NULL, "Show CPU rates or select bench/816 on a verified board",
		       rk_clocks, 1, 1);
#endif

struct sample {
	uint32_t mhz;
	uint32_t checksum;
};

static void calibrate(void *arg, uint32_t tid, uint32_t nt)
{
#ifdef CONFIG_ARM64_PMUV3
	struct sample *samples = arg;

	if (arch_pmu_init() == 0) {
		arch_pmu_start();
		uint64_t t = k_cycle_get_64();
		uint64_t c = arch_pmu_cycle_count();
		k_busy_wait(5000);
		c = arch_pmu_cycle_count() - c;
		t = k_cycle_get_64() - t;
		arch_pmu_stop();
		if (t) {
			samples[tid].mhz = c * sys_clock_hw_cycles_per_sec() / t / 1000000;
		}
	}
#endif
}

static void read_model(void *arg, uint32_t tid, uint32_t nt)
{
	struct sample *samples = arg;
	uint64_t lines = g_llm.model_size / 64;
	const uint8_t *p = g_llm.model_base + (lines * tid / nt) * 64;
	const uint8_t *end = g_llm.model_base + (lines * (tid + 1) / nt) * 64;
	uint8x16_t a = vdupq_n_u8(0), b = a, c = a, d = a;

	for (; p < end; p += 64) {
		a = veorq_u8(a, vld1q_u8(p));
		b = veorq_u8(b, vld1q_u8(p + 16));
		c = veorq_u8(c, vld1q_u8(p + 32));
		d = veorq_u8(d, vld1q_u8(p + 48));
	}
	uint32x4_t v = vreinterpretq_u32_u8(veorq_u8(veorq_u8(a, b), veorq_u8(c, d)));

	samples[tid].checksum = vgetq_lane_u32(v, 0) ^ vgetq_lane_u32(v, 1) ^
				vgetq_lane_u32(v, 2) ^ vgetq_lane_u32(v, 3);
}

static int measure(const struct shell *sh, size_t argc, char **argv)
{
	struct sample samples[LLM_MAX_THREADS] = {0};
	uint32_t check = 0;

	if (!g_llm.ready) {
		shell_error(sh, "Run llm start first");
		return -ENODEV;
	}
	tp_enter_active();
	tp_run_parallel(calibrate, samples);
	uint64_t start = k_cycle_get_64();

	tp_run_parallel(read_model, samples);
	uint64_t elapsed = k_cycle_get_64() - start;

	tp_leave_active();
	if (!elapsed) {
		return -EIO;
	}
	for (uint32_t i = 0; i < tp_get_threads(); i++) {
		check ^= samples[i].checksum;
		if (samples[i].mhz) {
			shell_print(sh, "CPU %d PMUv3 calibration: %u MHz",
				    llm_rk3588_cpu(i), samples[i].mhz);
		} else {
			shell_print(sh, "CPU %d PMUv3 unavailable", llm_rk3588_cpu(i));
		}
	}
	uint64_t bytes = g_llm.model_size / 64 * 64;
	uint64_t rate = bytes * sys_clock_hw_cycles_per_sec() / elapsed;

	shell_print(sh, "Model read: %u workers, %llu bytes, %llu MB/s, xor=%08x",
		    tp_get_threads(), (unsigned long long)bytes,
		    (unsigned long long)(rate / 1000000), check);
	return 0;
}

int rk_perf(const struct shell *sh, size_t argc, char **argv)
{
	return llm_rk3588_run(measure, sh, argc, argv);
}

SHELL_CMD_REGISTER(rk_perf, NULL, "Measure CPU calibration and model read bandwidth", rk_perf);
