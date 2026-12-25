/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#include "llm_engine.h"
#include "llm_sessions.h"
#include "rknpu_attn.h"
#include "rknpu_dense.h"
#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"
#include "rknpu_int8.h"
#include "rknpu_matmul.h"
#include "rknpu_runtime.h"
#include "rknpu_trace.h"
#include "rknpu_w4a8.h"

static int parse_dense_mode(const char *name, enum rknpu_dense_mode *out)
{
	if (!name || !strcmp(name, "w4a8-mix")) {
		*out = RKNPU_DENSE_W4A8_MIXED;
		return 0;
	}
	if (!strcmp(name, "w4a8")) {
		*out = RKNPU_DENSE_W4A8;
		return 0;
	}
	if (!strcmp(name, "w4a8-cert")) {
		*out = RKNPU_DENSE_W4A8_CERT;
		return 0;
	}
	if (!strcmp(name, "w4a8-hq")) {
		*out = RKNPU_DENSE_W4A8_HQ;
		return 0;
	}
	if (!strcmp(name, "w8a8")) {
		*out = RKNPU_DENSE_W8A8;
		return 0;
	}
	if (!strcmp(name, "q8")) {
		*out = RKNPU_DENSE_Q8_EXACT;
		return 0;
	}
	return -EINVAL;
}

static int cmd_npu_clock(const struct shell *sh, size_t argc, char **argv)
{
	int rc = rknpu_device_init();

	if (rc != 0) {
		shell_error(sh, "RKNPU init failed (%d)", rc);
		return rc;
	}
	bool cur_scmi = false;
	uint32_t cur_mhz = rknpu_get_clock_mhz(&cur_scmi);

	if (argc == 2) {
		shell_print(sh, "[rknpu] clock=%u MHz (%s)", cur_mhz, cur_scmi ? "scmi" : "cru");
		return 0;
	}

	bool prefer_scmi = false;
	const char *mhz_str = argv[2];

	if (!strcmp(argv[2], "scmi")) {
		if (argc < 4) {
			shell_error(sh, "Usage: npu clock [mhz|scmi <mhz>]");
			return -EINVAL;
		}
		prefer_scmi = true;
		mhz_str = argv[3];
	}

	int err = 0;
	unsigned long req_mhz = shell_strtoul(mhz_str, 10, &err);

	if (err || req_mhz < 198UL || req_mhz > 1000UL) {
		shell_error(sh, "Invalid clock MHz (198..1000): %s", mhz_str);
		return -EINVAL;
	}

	rc = rknpu_set_clock_mhz((uint32_t)req_mhz, prefer_scmi);
	if (rc != 0) {
		shell_error(sh, "Failed to set NPU clock to %lu MHz (%d)", req_mhz, rc);
		return rc;
	}

	uint32_t mask = rknpu_active_core_mask();
	int test_rc = rknpu_w8a8_selftest(mask, RKNPU_SUBMIT_POLL);

	if (test_rc != 0) {
		shell_error(sh, "Clock %lu MHz failed 3-core sanity check (%d); reverting to %u MHz",
			    req_mhz, test_rc, cur_mhz);
		(void)rknpu_set_clock_mhz(cur_mhz, cur_scmi);
		return test_rc;
	}

	bool new_scmi = false;
	uint32_t new_mhz = rknpu_get_clock_mhz(&new_scmi);

	shell_print(sh, "[rknpu] clock=%u MHz (%s), 3-core sanity check passed",
		    new_mhz, new_scmi ? "scmi" : "cru");
	return 0;
}

static int cmd_npu_cores(const struct shell *sh, size_t argc, char **argv)
{
	int rc = rknpu_device_init();

	if (rc != 0) {
		shell_error(sh, "RKNPU init failed (%d)", rc);
		return rc;
	}
	if (argc == 2) {
		shell_print(sh, "[rknpu] core_mask=0x%x (hw_active=0x%x)",
			    rknpu_runtime_get_core_mask(), rknpu_active_core_mask());
		return 0;
	}

	const char *arg = argv[2];
	uint32_t mask = 0U;

	if (!strcmp(arg, "1")) {
		mask = RKNPU_CORE_MASK_0;
	} else if (!strcmp(arg, "2")) {
		mask = RKNPU_CORE_MASK_01;
	} else if (!strcmp(arg, "3")) {
		mask = RKNPU_CORE_MASK_ALL;
	} else {
		int err = 0;
		unsigned long v = shell_strtoul(arg, 0, &err);

		if (err || v == 0UL || v > RKNPU_CORE_MASK_ALL) {
			shell_error(sh, "Usage: npu cores [1|2|3|0x1|0x2|0x4|0x3|0x7]");
			return -EINVAL;
		}
		mask = (uint32_t)v;
	}

	rc = rknpu_runtime_set_core_mask(mask);
	if (rc != 0) {
		shell_error(sh, "Invalid or unavailable core mask 0x%x (hw=0x%x, rc=%d)",
			    mask, rknpu_active_core_mask(), rc);
		return rc;
	}
	shell_print(sh, "[rknpu] core_mask=0x%x", rknpu_runtime_get_core_mask());
	return 0;
}

static int cmd_npu_poll(const struct shell *sh, size_t argc, char **argv)
{
	if (argc == 2) {
		shell_print(sh, "[rknpu] submit_mode=%s",
			    rknpu_runtime_get_poll() ? "poll" : "irq");
		return 0;
	}
	int err = 0;
	unsigned long v = shell_strtoul(argv[2], 10, &err);

	if (err || v > 1UL) {
		shell_error(sh, "Usage: npu poll [0|1]");
		return -EINVAL;
	}
	rknpu_runtime_set_poll(v != 0UL);
	shell_print(sh, "[rknpu] submit_mode=%s",
		    rknpu_runtime_get_poll() ? "poll" : "irq");
	return 0;
}

static int cmd_npu_attn(const struct shell *sh, size_t argc, char **argv)
{
	if (argc == 2) {
		shell_print(sh, "[rknpu] attn=%s (ready=%s, active=%s)",
			    rknpu_runtime_get_attn() ? "on" : "off",
			    rknpu_dense_attn_ready() ? "yes" : "no",
			    rknpu_runtime_attn_enabled() ? "yes" : "no");
		return 0;
	}
	int err = 0;
	unsigned long v = shell_strtoul(argv[2], 10, &err);

	if (err || v > 1UL) {
		shell_error(sh, "Usage: npu attn [0|1]");
		return -EINVAL;
	}
	rknpu_runtime_set_attn(v != 0UL);
	if (g_llm.ready) {
		llm_sessions_leave_full_ctx();
	}
	shell_print(sh, "[rknpu] attn=%s (ready=%s), context cleared",
		    rknpu_runtime_get_attn() ? "on" : "off",
		    rknpu_dense_attn_ready() ? "yes" : "no");
	return 0;
}

static int cmd_npu_vm2_sim(const struct shell *sh, size_t argc, char **argv)
{
	if (argc == 2) {
		shell_print(sh, "[rknpu] vm2_sim=%s (threads=%u, curr_cpu=%d, a55_cpu=%d, a76_cpu0=%d)",
			    llm_rk3588_get_vm2_sim() ? "on" : "off",
			    tp_get_threads(), arch_curr_cpu()->id,
			    llm_rk3588_cpu(LLM_RK3588_VM2_A55_SLOT),
			    llm_rk3588_cpu(0));
		return 0;
	}
	int err = 0;
	unsigned long v = shell_strtoul(argv[2], 10, &err);

	if (err || v > 1UL) {
		shell_error(sh, "Usage: npu vm2_sim [0|1]");
		return -EINVAL;
	}

	bool enable = (v != 0UL);

	tp_leave_active();
	if (enable) {
		tp_set_threads(1U);
		llm_rk3588_set_vm2_sim(true);
		shell_print(sh, "[rknpu] vm2_sim=on: 1x Cortex-A55 (CPU %d) + 3-Core NPU",
			    llm_rk3588_cpu(LLM_RK3588_VM2_A55_SLOT));
	} else {
		tp_set_threads(LLM_RK3588_A76_COUNT);
		llm_rk3588_set_vm2_sim(false);
		shell_print(sh, "[rknpu] vm2_sim=off: %ux Cortex-A76 (CPU %d-%d) + 3-Core NPU",
			    LLM_RK3588_A76_COUNT,
			    llm_rk3588_cpu(0),
			    llm_rk3588_cpu(LLM_RK3588_A76_COUNT - 1U));
	}
	return 0;
}

static int cmd_npu_dpu(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 3) {
		if (!strcmp(argv[2], "auto")) {
			rknpu_dpu_set_policy(RKNPU_DPU_POLICY_AUTO);
		} else if (!strcmp(argv[2], "on")) {
			rknpu_dpu_set_policy(RKNPU_DPU_POLICY_ON);
		} else if (!strcmp(argv[2], "off")) {
			rknpu_dpu_set_policy(RKNPU_DPU_POLICY_OFF);
		} else {
			shell_error(sh, "Usage: npu dpu [auto|on|off]");
			return -EINVAL;
		}
	}
	shell_print(sh, "[rknpu] dpu=%s (low_cpu=%s, w8_m1=%s, w8_silu=%s, w4_m1=%s, w4_silu=%s)",
		    rknpu_dpu_policy_name(rknpu_dpu_get_policy()),
		    rknpu_dpu_is_low_cpu() ? "yes" : "no",
		    rknpu_dpu_should_use_w8_linear(1U, 4096U) ? "dpu" : "cpu",
		    rknpu_dpu_should_use_w8_silu(1U) ? "dpu" : "cpu",
		    rknpu_dpu_should_use_w4_linear(1U, 4096U, 1U) ? "dpu" : "cpu",
		    rknpu_dpu_should_use_w4_silu(1U) ? "dpu" : "cpu");
	return 0;
}

static int cmd_npu_test(const struct shell *sh)
{
	int rc = rknpu_device_init();

	if (rc != 0) {
		shell_error(sh, "RKNPU device init failed (%d)", rc);
		return rc;
	}
	uint32_t mask = rknpu_runtime_get_core_mask();
	uint32_t flags = rknpu_runtime_submit_flags();

	rc = rknpu_selftest_flags(flags);
	if (rc != 0) {
		shell_error(sh, "RKNPU FP16 self-test failed (%d)", rc);
		return rc;
	}
	rc = rknpu_int8_selftest();
	if (rc != 0) {
		shell_error(sh, "RKNPU INT8 self-test failed (%d)", rc);
		return rc;
	}
	rc = rknpu_w8a8_selftest(mask, flags);
	if (rc != 0) {
		shell_error(sh, "RKNPU W8A8 self-test failed (%d)", rc);
		return rc;
	}
	rc = rknpu_w4a8_selftest(mask, flags);
	if (rc != 0) {
		shell_error(sh, "RKNPU W4A8 + SwiGLU self-test failed (%d)", rc);
		return rc;
	}
	rc = rknpu_attn_selftest(mask, flags);
	if (rc != 0) {
		shell_error(sh, "RKNPU FP16 Attention self-test failed (%d)", rc);
		return rc;
	}
	rc = rknpu_dpu_selftest(mask, flags);
	if (rc != 0) {
		shell_error(sh, "RKNPU DPU hardware dequant/SiLU self-test failed (%d)", rc);
		return rc;
	}
	shell_print(sh, "RKNPU self-tests passed (core_mask=0x%x, submit=%s)",
		    mask, rknpu_runtime_get_poll() ? "poll" : "irq");
	return 0;
}

static int cmd_npu_verify(const struct shell *sh)
{
	enum { VERIFY_GEN = 16U };
	static const char verify_prompt[] = "Explain how a CPU cache works in 3 concise sentences.";
	uint32_t cpu_gen[VERIFY_GEN];
	uint32_t npu_gen[VERIFY_GEN];

	if (!g_llm.ready) {
		shell_error(sh, "Load model first");
		return -ENODEV;
	}
	if (!rknpu_runtime_dense()) {
		shell_error(sh, "Enable dense NPU mode first (e.g. npu dense w4a8-mix)");
		return -EINVAL;
	}

	uint32_t n_prompt = tok_build_chat_prompt(verify_prompt, g_llm.buf_prompt,
						  MAX_PROMPT_TOKENS, false, false);

	if (n_prompt == 0U || g_llm.max_seq < n_prompt + VERIFY_GEN) {
		shell_error(sh, "Verify prompt (%u tokens) + %u gen exceeds context %u",
			    n_prompt, (unsigned int)VERIFY_GEN, g_llm.max_seq);
		return -EINVAL;
	}

	uint32_t orig_mask = rknpu_runtime_get_core_mask();

	llm_sessions_enter_full_ctx();

	rknpu_runtime_dense_suspend(true);
	llm_reset_kv();
	tp_enter_active();
	g_llm.need_logits = true;
	llm_prefill(g_llm.buf_prompt, n_prompt);
	memcpy(g_llm.buf_probs, g_llm.buf_logits, (size_t)g_llm.vocab_size * sizeof(float));
	g_llm.need_logits = false;
	uint32_t tok = g_llm.greedy_token;

	for (uint32_t i = 0; i < VERIFY_GEN; ++i) {
		cpu_gen[i] = tok;
		if (i + 1U < VERIFY_GEN) {
			llm_forward(tok, g_llm.kv_pos, true);
			g_llm.kv_pos++;
			tok = g_llm.greedy_token;
		}
	}
	tp_leave_active();

	rknpu_runtime_dense_suspend(false);
	rknpu_runtime_reset_stats();
	llm_reset_kv();
	tp_enter_active();
	g_llm.need_logits = true;
	llm_prefill(g_llm.buf_prompt, n_prompt);
	int err = zllm_dense_error();

	if (err != 0) {
		return zllm_abort_inference(err);
	}

	double dot = 0.0, norm_ref = 0.0, norm_got = 0.0, max_abs = 0.0;

	for (uint32_t i = 0; i < g_llm.vocab_size; ++i) {
		double r = (double)g_llm.buf_probs[i];
		double g = (double)g_llm.buf_logits[i];
		double d = fabs(g - r);

		dot += g * r;
		norm_ref += r * r;
		norm_got += g * g;
		if (d > max_abs) {
			max_abs = d;
		}
	}
	double cosine = (norm_ref > 0.0 && norm_got > 0.0)
			? (dot / sqrt(norm_ref * norm_got)) : 0.0;

	bool check_1v3 = (orig_mask == RKNPU_CORE_MASK_ALL);

	if (check_1v3) {
		memcpy(g_llm.buf_probs, g_llm.buf_logits,
		       (size_t)g_llm.vocab_size * sizeof(float));
	}

	g_llm.need_logits = false;
	tok = g_llm.greedy_token;
	for (uint32_t i = 0; i < VERIFY_GEN; ++i) {
		npu_gen[i] = tok;
		if (i + 1U < VERIFY_GEN) {
			llm_forward(tok, g_llm.kv_pos, true);
			err = zllm_dense_error();
			if (err != 0) {
				return zllm_abort_inference(err);
			}
			g_llm.kv_pos++;
			tok = g_llm.greedy_token;
		}
	}
	tp_leave_active();

	if (check_1v3 && rknpu_runtime_set_core_mask(RKNPU_CORE_MASK_0) == 0) {
		uint32_t npu1_gen[VERIFY_GEN];

		llm_reset_kv();
		tp_enter_active();
		g_llm.need_logits = true;
		llm_prefill(g_llm.buf_prompt, n_prompt);
		err = zllm_dense_error();
		if (err != 0) {
			(void)rknpu_runtime_set_core_mask(orig_mask);
			return zllm_abort_inference(err);
		}

		bool bit_exact = (memcmp(g_llm.buf_probs, g_llm.buf_logits,
					 (size_t)g_llm.vocab_size * sizeof(float)) == 0);
		double max_1v3_diff = 0.0;

		if (!bit_exact) {
			for (uint32_t i = 0; i < g_llm.vocab_size; ++i) {
				double d = fabs((double)g_llm.buf_logits[i] -
						(double)g_llm.buf_probs[i]);
				if (d > max_1v3_diff) {
					max_1v3_diff = d;
				}
			}
		}

		g_llm.need_logits = false;
		tok = g_llm.greedy_token;
		for (uint32_t i = 0; i < VERIFY_GEN; ++i) {
			npu1_gen[i] = tok;
			if (i + 1U < VERIFY_GEN) {
				llm_forward(tok, g_llm.kv_pos, true);
				err = zllm_dense_error();
				if (err != 0) {
					(void)rknpu_runtime_set_core_mask(orig_mask);
					return zllm_abort_inference(err);
				}
				g_llm.kv_pos++;
				tok = g_llm.greedy_token;
			}
		}
		tp_leave_active();
		(void)rknpu_runtime_set_core_mask(orig_mask);

		uint32_t match_1v3 = 0U;

		for (uint32_t i = 0; i < VERIFY_GEN; ++i) {
			if (npu1_gen[i] == npu_gen[i]) {
				match_1v3++;
			}
		}
		printf("[rknpu-verify] 1core_vs_3core: logits_bit_exact=%s "
		       "max_abs_diff=%.6e token_match=%u/%u\n",
		       bit_exact ? "yes" : "no", max_1v3_diff,
		       match_1v3, (unsigned int)VERIFY_GEN);
	}

	g_llm.need_logits = false;
	llm_sessions_leave_full_ctx();

	uint32_t matches = 0U;

	for (uint32_t i = 0; i < VERIFY_GEN; ++i) {
		if (npu_gen[i] == cpu_gen[i]) {
			matches++;
		}
	}

	printf("[rknpu-verify] mode=%s cosine_sim=%.6f max_abs_diff=%.6f "
	       "top1_match=%u/%u final_token=%u cpu_token=%u\n",
	       rknpu_dense_mode_name(rknpu_runtime_dense_mode()),
	       cosine, max_abs, matches, (unsigned int)VERIFY_GEN,
	       npu_gen[VERIFY_GEN - 1U], cpu_gen[VERIFY_GEN - 1U]);
	return 0;
}

int zllm_cmd_npu(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2 && !strcmp(argv[1], "trace")) {
		return rknpu_trace_cmd(sh, argc - 2, argv + 2);
	}
	if (argc == 1 || !strcmp(argv[1], "stats")) {
		rknpu_runtime_stats();
		return 0;
	}
	if (!strcmp(argv[1], "off")) {
		return zllm_disable_npu_offload();
	}
	if (!strcmp(argv[1], "reset")) {
		rknpu_runtime_reset_stats();
		return 0;
	}
	if (!strcmp(argv[1], "clock")) {
		return cmd_npu_clock(sh, argc, argv);
	}
	if (!strcmp(argv[1], "cores")) {
		return cmd_npu_cores(sh, argc, argv);
	}
	if (!strcmp(argv[1], "poll")) {
		return cmd_npu_poll(sh, argc, argv);
	}
	if (!strcmp(argv[1], "attn")) {
		return cmd_npu_attn(sh, argc, argv);
	}
	if (!strcmp(argv[1], "vm2_sim")) {
		return cmd_npu_vm2_sim(sh, argc, argv);
	}
	if (!strcmp(argv[1], "dpu")) {
		return cmd_npu_dpu(sh, argc, argv);
	}
	if (!strcmp(argv[1], "test")) {
		return cmd_npu_test(sh);
	}
	if (!strcmp(argv[1], "verify")) {
		return cmd_npu_verify(sh);
	}
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (!strcmp(argv[1], "spec")) {
		if (!g_llm.ready || (!g_llm.verify_logits && !rknpu_runtime_has_lmhead_argmax())) {
			shell_error(sh, "Model or verify buffer unavailable");
			return -ENOMEM;
		}
		if (argc == 2) {
			shell_print(sh, "[rknpu] spec_verify=%s", g_llm.spec_enabled ? "on" : "off");
			return 0;
		}
		int err = 0;
		unsigned long v = shell_strtoul(argv[2], 10, &err);

		if (err || v > 1UL) {
			shell_error(sh, "Usage: npu spec [0|1]");
			return -EINVAL;
		}
		g_llm.spec_enabled = (v != 0UL);
		shell_print(sh, "[rknpu] spec_verify=%s", g_llm.spec_enabled ? "on" : "off");
		return 0;
	}
#endif

	bool q8 = !strcmp(argv[1], "q8");
	bool dense = !strcmp(argv[1], "dense");
	bool all = q8 || !strcmp(argv[1], "all");
	bool enable = dense || all || !strcmp(argv[1], "on");

	if (!enable) {
		shell_error(sh, "Usage: npu [dense [w4a8-mix|w4a8|w4a8-cert|w4a8-hq|w8a8|q8]"
			    "|dpu [auto|on|off]|attn [0|1]|vm2_sim [0|1]|trace|clock|cores|poll|test|verify|spec|on|all|q8|off|stats|reset]");
		return -EINVAL;
	}
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (enable && (g_llm.w4_enabled || g_llm.exact_enabled)) {
		shell_error(sh, "Select decode q8 first");
		return -EINVAL;
	}
#endif
	if (!g_llm.ready || (!dense && !rknpu_runtime_ready(all))) {
		shell_error(sh, "Load the model with sufficient arena space before enabling offload");
		return -ENODEV;
	}

	if (dense) {
		enum rknpu_dense_mode mode = RKNPU_DENSE_W4A8_MIXED;

		if (argc >= 3 && parse_dense_mode(argv[2], &mode) != 0) {
			shell_error(sh, "Unknown dense mode: %s (expected w4a8-mix|w4a8|w4a8-cert|w4a8-hq|w8a8|q8)",
				    argv[2]);
			return -EINVAL;
		}
		int rc = zllm_disable_npu_offload();

		if (rc != 0) {
			return rc;
		}
		rc = rknpu_device_init();
		if (rc != 0) {
			shell_error(sh, "RKNPU device init failed (%d)", rc);
			return rc;
		}
		uint32_t mask = rknpu_runtime_get_core_mask();
		uint32_t flags = rknpu_runtime_submit_flags();

		if (mode == RKNPU_DENSE_W4A8_MIXED || mode == RKNPU_DENSE_W4A8_HQ) {
			rc = rknpu_w4a8_selftest(mask, flags);
			if (rc == 0) {
				rc = rknpu_w8a8_selftest(mask, flags);
			}
		} else if (mode == RKNPU_DENSE_W4A8 || mode == RKNPU_DENSE_W4A8_CERT) {
			rc = rknpu_w4a8_selftest(mask, flags);
		} else if (mode == RKNPU_DENSE_W8A8) {
			rc = rknpu_w8a8_selftest(mask, flags);
		} else if (mode == RKNPU_DENSE_Q8_EXACT) {
			rc = rknpu_int8_selftest();
		}
		if (rc != 0) {
			shell_error(sh, "RKNPU %s self-test failed (%d), using CPU",
				    rknpu_dense_mode_name(mode), rc);
			return rc;
		}
		llm_sessions_leave_full_ctx();
		rc = rknpu_runtime_dense_enable_mode(mode);
		if (rc != 0) {
			shell_error(sh, "RKNPU dense setup failed (%d)", rc);
			return rc;
		}
		bool scmi = false;
		uint32_t mhz = rknpu_get_clock_mhz(&scmi);

		shell_print(sh, "RKNPU dense=%s enabled (clock=%u MHz %s, core_mask=0x%x, submit=%s), context cleared",
			    rknpu_dense_mode_name(mode), mhz, scmi ? "scmi" : "cru",
			    rknpu_runtime_get_core_mask(),
			    rknpu_runtime_get_poll() ? "poll" : "irq");
		return 0;
	}

	int rc = zllm_disable_npu_offload();

	if (rc) {
		return rc;
	}
	rc = q8 ? rknpu_int8_selftest() : rknpu_selftest();
	if (rc != 0) {
		shell_error(sh, "RKNPU self-test failed (%d), using CPU", rc);
		return rc;
	}
	rknpu_runtime_set_mode(all, q8);
	rknpu_runtime_enable(true);
	shell_print(sh, "RKNPU self-test passed, offload on");
	return 0;
}
