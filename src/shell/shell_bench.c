/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#include "llm_engine.h"
#include "llm_sessions.h"
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_device.h"
#include "rknpu_runtime.h"
#endif
#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_graph.h"
#endif

static char g_bench_b64_scratch[4096];

static int cmd_bench_decode(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	uint32_t max_tok = CONFIG_LLM_BENCH_TOKENS;

	if (argc >= 2) {
		int err = 0;
		unsigned long n = shell_strtoul(argv[1], 10, &err);

		if (err || !n || n > MAX_GEN_TOKENS) {
			printf("[bench] invalid generation length\n");
			return -EINVAL;
		}
		max_tok = (uint32_t)n;
	}
	const char *bench_prompt = argc == 3 ? zllm_extract_prompt_arg(argv[2])
					     : "Explain how a CPU cache works in 3 concise sentences.";
	if (!*bench_prompt) {
		return -EINVAL;
	}
	printf("Running decode benchmark (threads=%u, gen=%u, greedy)...\n",
	       tp_get_threads(), max_tok);
	return zllm_engine_generate(bench_prompt, max_tok, false, true, true, false);
}

static int cmd_bench_b64(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 3 || !argv[2][0]) {
		printf("Usage: zllm bench b64 <max_tok> <base64_utf8>\n");
		return -EINVAL;
	}
	int err = 0;
	unsigned long max_tok = shell_strtoul(argv[1], 10, &err);

	if (err || max_tok > MAX_GEN_TOKENS) {
		printf("[bench] invalid generation length\n");
		return -EINVAL;
	}
	size_t dec_len = 0U;
	int rc = zllm_base64_decode(argv[2], strlen(argv[2]), g_bench_b64_scratch,
				    sizeof(g_bench_b64_scratch), &dec_len);

	if (rc != 0 || dec_len == 0U) {
		printf("[bench] invalid base64 payload (%d)\n", rc);
		return rc ? rc : -EINVAL;
	}
	return zllm_engine_generate_ex(g_bench_b64_scratch, (uint32_t)max_tok, false,
				       true, false, true, true, true);
}

static int cmd_bench_measure(const struct shell *sh, size_t argc, char **argv)
{
	uint32_t pp = 34U;
	uint32_t tg = 64U;

	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v == 0UL || v > MAX_PROMPT_TOKENS) {
			shell_error(sh, "Usage: zllm bench measure [pp 1..%u] [tg 0..%u]",
				    MAX_PROMPT_TOKENS, MAX_GEN_TOKENS);
			return -EINVAL;
		}
		pp = (uint32_t)v;
		tg = 0U;
	}
	if (argc >= 3) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[2], 10, &err);

		if (err || v > MAX_GEN_TOKENS) {
			shell_error(sh, "Usage: zllm bench measure [pp 1..%u] [tg 0..%u]",
				    MAX_PROMPT_TOKENS, MAX_GEN_TOKENS);
			return -EINVAL;
		}
		tg = (uint32_t)v;
	}
	return zllm_engine_bench_pp_tg(pp, tg, false);
}

static int cmd_bench_prefill(const struct shell *sh, size_t argc, char **argv)
{
	uint32_t n_prompt = 512U;

	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v == 0UL || v > MAX_PROMPT_TOKENS) {
			shell_error(sh, "Usage: zllm bench prefill [1..%u]", MAX_PROMPT_TOKENS);
			return -EINVAL;
		}
		n_prompt = (uint32_t)v;
	}
	return zllm_engine_bench_pp_tg(n_prompt, 0U, false);
}

static int cmd_bench_sweep(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	static const uint32_t sweep[] = { 1, 2, 4, 6, 8, 12, 16 };
	uint32_t max_cpus = arch_num_cpus();
	uint32_t saved = tp_get_threads();

	for (size_t s = 0; s < ARRAY_SIZE(sweep); s++) {
		if (sweep[s] > max_cpus) {
			break;
		}
		tp_set_threads(sweep[s]);
		int err = zllm_engine_bench_pp_tg(34, 64, sweep[s] == max_cpus);

		if (err) {
			tp_set_threads(saved);
			return err;
		}
	}
	tp_set_threads(saved);
	return 0;
}

static int cmd_bench_profile(const struct shell *sh, size_t argc, char **argv)
{
	int err = 0;
	unsigned long runs = argc == 2 ? shell_strtoul(argv[1], 10, &err) : 3;

	if (err || runs < 1 || runs > 20) {
		shell_error(sh, "Usage: zllm bench profile [1..20]");
		return -EINVAL;
	}
	const char *decode = "CPU Q8";
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	decode = g_llm.w4_enabled ? "CPU W4" : g_llm.exact_enabled ? "CPU Q8 refined" : "CPU Q8";
#endif
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		decode = "NPU dense";
	}
#endif
	printf("[profile] serial decode=%s, no speculative drafts, KV reset per run\n", decode);
	for (unsigned long run = 1; run <= runs; run++) {
		printf("[profile] round=%lu/%lu\n", run, runs);
#ifdef CONFIG_LLM_RKNPU
		rknpu_runtime_reset_stats();
#endif
		err = zllm_engine_bench_pp_tg(34, 64, true);
#ifdef CONFIG_LLM_RKNPU
		rknpu_runtime_stats();
#else
		printf("[profile] CPU-only build, no NPU submissions\n");
#endif
		if (err) {
			return err;
		}
	}
	return 0;
}

#ifdef CONFIG_ZLLM_MULTI_MODEL
static int cmd_bench_ops(const struct shell *sh, size_t argc, char **argv)
{
	bool test_npu = (argc >= 2 && !strcmp(argv[1], "npu"));
#ifdef CONFIG_LLM_RKNPU
	if (argc < 2) {
		test_npu = (rknpu_device_init() == 0);
	}
#endif
	return zllm_models_bench(sh, test_npu);
}
#endif

static int cmd_bench_batch(const struct shell *sh, size_t argc, char **argv)
{
	uint32_t steps = 64U;

	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v == 0UL || v > 256UL) {
			shell_error(sh, "Usage: zllm bench batch [1..256]");
			return -EINVAL;
		}
		steps = (uint32_t)v;
	}
	return llm_coord_bench(steps);
}

ZLLM_SHELL_DEFINE_WRAPPER(bench_decode)
ZLLM_SHELL_DEFINE_WRAPPER(bench_b64)
ZLLM_SHELL_DEFINE_WRAPPER(bench_measure)
ZLLM_SHELL_DEFINE_WRAPPER(bench_prefill)
ZLLM_SHELL_DEFINE_WRAPPER(bench_sweep)
ZLLM_SHELL_DEFINE_WRAPPER(bench_profile)
#ifdef CONFIG_ZLLM_MULTI_MODEL
ZLLM_SHELL_DEFINE_WRAPPER(bench_ops)
#endif
ZLLM_SHELL_DEFINE_WRAPPER(bench_batch)

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_bench,
	SHELL_CMD_ARG(decode, NULL, "Greedy decode benchmark [tokens] [quoted prompt]",
		      ZLLM_SHELL_HANDLER(bench_decode), 1, 2),
	SHELL_CMD_ARG(b64, NULL, "Fixed-length UTF-8 benchmark <max_tok> <base64>",
		      ZLLM_SHELL_HANDLER(bench_b64), 3, 0),
	SHELL_CMD_ARG(measure, NULL, "Run pp/tg throughput bench [pp=34] [tg=64]",
		      ZLLM_SHELL_HANDLER(bench_measure), 1, 2),
	SHELL_CMD_ARG(prefill, NULL, "Measure prefill throughput [tokens=512]",
		      ZLLM_SHELL_HANDLER(bench_prefill), 1, 1),
	SHELL_CMD_ARG(sweep, NULL, "Run pp34/tg64 thread scaling sweep",
		      ZLLM_SHELL_HANDLER(bench_sweep), 1, 0),
	SHELL_CMD_ARG(profile, NULL, "Profile pp34/tg64 [rounds 1..20, default 3]",
		      ZLLM_SHELL_HANDLER(bench_profile), 1, 1),
#ifdef CONFIG_ZLLM_MULTI_MODEL
	SHELL_CMD_ARG(ops, NULL, "Per-quantization SIMD/NPU kernel micro-benchmarks [npu]",
		      ZLLM_SHELL_HANDLER(bench_ops), 1, 1),
#endif
	SHELL_CMD_ARG(batch, NULL, "M=3 batched NPU coordinator benchmark [steps=64]",
		      ZLLM_SHELL_HANDLER(bench_batch), 1, 1),
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), bench, &sub_bench, "Throughput & kernel benchmarks", NULL, 0, 0);
