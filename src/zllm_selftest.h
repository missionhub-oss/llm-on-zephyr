/* SPDX-License-Identifier: Apache-2.0 */

#ifndef ZLLM_SELFTEST_H
#define ZLLM_SELFTEST_H

#include <stdint.h>

enum zllm_selftest_scope {
	ZLLM_SELFTEST_ALL = 0,
	ZLLM_SELFTEST_CPU = 1,
	ZLLM_SELFTEST_NPU = 2,
};

struct zllm_selftest_summary {
	uint32_t passed;
	uint32_t failed;
	uint32_t skipped;
};

/*
 * Run built-in operator correctness self-tests.
 * Returns 0 if every executed test passed, or -EIO if any test failed.
 */
int zllm_selftest_run(enum zllm_selftest_scope scope,
		      struct zllm_selftest_summary *summary_out);

#endif /* ZLLM_SELFTEST_H */
