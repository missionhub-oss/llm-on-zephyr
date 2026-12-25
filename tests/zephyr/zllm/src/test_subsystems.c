/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/kernel.h>
#include <zephyr/ztest.h>

#ifdef CONFIG_LLM_RKNPU
#include "rknpu_device.h"
#endif
#ifdef CONFIG_ZLLM_MULTI_MODEL
#include "zllm_graph.h"
#endif
#ifdef CONFIG_ZLLM_RUNTIME
#include "zllm_chat.h"
#include "zllm_ctxshift.h"
#include "zllm_tlog.h"
#endif
#ifdef CONFIG_ZLLM_SPEC_V2
#include "zllm_spec_v2.h"
#endif
#ifdef CONFIG_ZLLM_TRAIN
#include "zllm_train.h"
#endif
#ifdef CONFIG_ZLLM_SURGEON
#include "zllm_surgeon.h"
#endif
#ifdef CONFIG_ZLLM_JEV
#include "zllm_jev.h"
#endif
#ifdef CONFIG_ZLLM_SANDBOX
#include "zllm_agent.h"
#endif

ZTEST_SUITE(zllm_subsystems, NULL, NULL, NULL, NULL, NULL);

#ifdef CONFIG_ZLLM_MULTI_MODEL
ZTEST(zllm_subsystems, test_multi_model_engine)
{
	bool test_npu = false;
#ifdef CONFIG_LLM_RKNPU
	test_npu = (rknpu_device_init() == 0);
#endif
	zassert_equal(zllm_models_selftest(NULL, test_npu), 0,
		      "Multi-model & quantization suite failed");
}
#endif

#ifdef CONFIG_ZLLM_RUNTIME
ZTEST(zllm_subsystems, test_chat_effort_pretok)
{
	zassert_equal(zllm_chat_selftest(), 0, "Chat families / effort / pretok failed");
}

ZTEST(zllm_subsystems, test_ctxshift_rope)
{
	zassert_equal(zllm_ctxshift_selftest(), 0, "Model-aware ctxshift inverse-RoPE failed");
}

ZTEST(zllm_subsystems, test_tlog_ring)
{
	zassert_equal(zllm_tlog_selftest(), 0, "TLG1 telemetry ring failed");
}
#endif

#ifdef CONFIG_ZLLM_TRAIN
ZTEST(zllm_subsystems, test_minigpt_train_tui)
{
	zassert_equal(zllm_train_selftest(NULL), 0, "Mini-GPT trainer / TUI / ckpt failed");
}
#endif

#ifdef CONFIG_ZLLM_SURGEON
ZTEST(zllm_subsystems, test_kernel_surgeon)
{
	zassert_equal(zllm_surgeon_selftest(NULL), 0, "ARM64 Kernel Surgeon verifier failed");
}
#endif

#ifdef CONFIG_ZLLM_JEV
ZTEST(zllm_subsystems, test_jev1_int8_guard)
{
	zassert_equal(zllm_jev_selftest(NULL), 0, "Zero-float JEV1 INT8 guard failed");
}
#endif

#ifdef CONFIG_ZLLM_SANDBOX
ZTEST(zllm_subsystems, test_tinyc_appfs_agent)
{
	zassert_equal(zllm_os_selftest(NULL), 0, "Tiny-C sandbox / RAM-FS / Agent failed");
}
#endif

#ifdef CONFIG_ZLLM_SPEC_V2
ZTEST(zllm_subsystems, test_spec_mindgit)
{
	zassert_equal(zllm_spec_v2_selftest(), 0, "Unified speculative / Mind-Git failed");
}
#endif
