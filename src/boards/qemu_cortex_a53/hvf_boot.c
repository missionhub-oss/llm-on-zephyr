/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/kernel.h>
#include <zephyr/sys/barrier.h>

extern void z_arm64_el_highest_plat_init(void);

/*
 * Apple Silicon Hypervisor.framework (HVF) traps guest writes to CNTFRQ_EL0
 * even when ID_AA64PFR0_EL1 reports EL1 as the highest implemented EL.
 * Skip write_cntfrq_el0() and let CONFIG_TIMER_READS_ITS_FREQUENCY_AT_RUNTIME
 * read the host-provided 24 MHz counter frequency.
 */
void __wrap_z_arm64_el_highest_init(void)
{
	z_arm64_el_highest_plat_init();
	barrier_isync_fence_full();
}
