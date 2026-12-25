cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm LANGUAGES C ASM)

if(CONFIG_BOARD_ATK_DLRK3588 AND NOT CONFIG_LLM_RK3588)
  message(FATAL_ERROR "Use -b atk_dlrk3588/rk3588/smp for zLLM on ATK-DLRK3588")
endif()

if(CONFIG_LLM_RK3588 AND (NOT CONFIG_SMP OR NOT CONFIG_SCHED_CPU_MASK))
  message(FATAL_ERROR "The RK3588 inference engine requires "
                      "CONFIG_SMP=y and CONFIG_SCHED_CPU_MASK=y")
endif()

target_include_directories(app PRIVATE
  src
  src/core
  src/models
  src/arch
  src/arch/arm64
  src/arch/x86_64
  src/socs/rk3588
  src/drivers/npu/rknpu
  src/boards/qemu_cortex_a53
  src/runtime
  src/train
  src/guard
  src/sandbox
  src/shell
)

target_sources(app PRIVATE
  src/core/tp_zephyr.c
  src/core/tokenizer.c
  src/core/transformer.c
  src/core/llm_sessions.c
  src/core/zllm_engine.c
  src/shell/shell_root.c
  src/shell/shell_model.c
  src/shell/shell_chat.c
  src/shell/shell_device.c
  src/shell/shell_bench.c
  src/shell/shell_tools.c
  src/shell/shell_sessions.c
  src/main.c
)
target_sources_ifdef(CONFIG_LLM_RKNPU app PRIVATE src/shell/shell_npu.c)

if(CONFIG_ARM64)
  target_sources(app PRIVATE
    src/arch/arm64/cpu_ops_arm64.c
    src/arch/arm64/kernels_arm64.S
  )
else()
  target_sources(app PRIVATE
    src/arch/x86_64/cpu_ops_x86_64.c
    src/arch/x86_64/kernels_x86_64.c
  )
endif()

target_compile_options(app PRIVATE -O3)

target_sources_ifdef(CONFIG_LLM_SME_PREFILL app PRIVATE src/arch/arm64/sme_arm64.S)
target_sources_ifdef(CONFIG_LLM_RK3588 app PRIVATE src/socs/rk3588/rk3588.c)
target_sources_ifdef(CONFIG_LLM_DECODE_EXPERIMENTS app PRIVATE
  src/arch/arm64/w4.c
  src/core/spec.c
  src/socs/rk3588/rk_perf.c
  src/core/exact_head.c
)
if(CONFIG_LLM_BLOCK_DOT AND CONFIG_LLM_DECODE_EXPERIMENTS AND CONFIG_ARM64)
  target_sources(app PRIVATE src/arch/arm64/verify_arm64.S)
endif()
if(CONFIG_LLM_DECODE_EXPERIMENTS AND CONFIG_ARM64)
  set_source_files_properties(src/arch/arm64/w4.c PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
endif()

target_sources_ifdef(CONFIG_LLM_RKNPU app PRIVATE
  src/drivers/npu/rknpu/rknpu_attn.c
  src/drivers/npu/rknpu/rknpu_dcomp.c
  src/drivers/npu/rknpu/rknpu_device.c
  src/drivers/npu/rknpu/rknpu_dense.c
  src/drivers/npu/rknpu/rknpu_dpu_dequant.c
  src/drivers/npu/rknpu/rknpu_int8.c
  src/drivers/npu/rknpu/rknpu_matmul.c
  src/drivers/npu/rknpu/rknpu_runtime.c
  src/drivers/npu/rknpu/rknpu_trace.c
  src/drivers/npu/rknpu/rknpu_w4a8.c
)
if(CONFIG_LLM_RKNPU)
  set_source_files_properties(
    src/drivers/npu/rknpu/rknpu_attn.c
    src/drivers/npu/rknpu/rknpu_dcomp.c
    src/drivers/npu/rknpu/rknpu_dpu_dequant.c
    src/drivers/npu/rknpu/rknpu_w4a8.c
    src/drivers/npu/rknpu/rknpu_int8.c
    PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod"
  )
endif()

# Multi-model engine: 3-zone arena, 18 quant formats, GGUF/.asmbin v1-v4, CPU/NPU graph
target_sources_ifdef(CONFIG_ZLLM_MULTI_MODEL app PRIVATE
  src/core/zllm_arena.c
  src/core/zllm_quant.c
  src/core/zllm_ops.c
  src/models/zllm_gguf.c
  src/models/zllm_model.c
  src/models/zllm_graph.c
)
if(CONFIG_ZLLM_MULTI_MODEL)
  if(CONFIG_LLM_RKNPU)
    target_sources(app PRIVATE src/drivers/npu/rknpu/rknpu_ops.c)
  else()
    target_sources(app PRIVATE src/drivers/npu/rknpu/rknpu_ops_stub.c)
  endif()
endif()

# Runtime: chat families, effort budget, pretok, model-aware ctxshift, TLG1 telemetry
target_sources_ifdef(CONFIG_ZLLM_RUNTIME app PRIVATE
  src/runtime/zllm_chat.c
  src/runtime/zllm_ctxshift.c
  src/runtime/zllm_tlog.c
)

# Unified speculative decoding (PLD/MTP/Fast-W4/Tree/Mind-Git/Judge/ABBA)
target_sources_ifdef(CONFIG_ZLLM_SPEC_V2 app PRIVATE
  src/runtime/zllm_spec_v2.c
)

# On-device Mini-GPT trainer and 80x24 UTF-8 Braille TUI
target_sources_ifdef(CONFIG_ZLLM_TRAIN app PRIVATE
  src/train/zllm_train.c
  src/train/zllm_train_tui.c
)

# ARM64 / x86-64 Kernel Fault Surgeon
target_sources_ifdef(CONFIG_ZLLM_SURGEON app PRIVATE
  src/guard/zllm_surgeon.c
)

# Zero-float JEV1 INT8 recurrent guard (strictly integer-only ISA)
target_sources_ifdef(CONFIG_ZLLM_JEV app PRIVATE
  src/guard/zllm_jev.c
)
if(CONFIG_ZLLM_JEV AND CONFIG_ARM64)
  set_source_files_properties(src/guard/zllm_jev.c PROPERTIES
    COMPILE_OPTIONS "-mgeneral-regs-only")
elseif(CONFIG_ZLLM_JEV AND CONFIG_X86_64)
  set_source_files_properties(src/guard/zllm_jev.c PROPERTIES
    COMPILE_OPTIONS "-mno-sse;-mno-sse2;-mno-mmx;-mno-avx")
endif()

# Zephyr-hosted Tiny-C sandbox, 16-slot RAM-FS, themes, canvas, agent harness
target_sources_ifdef(CONFIG_ZLLM_SANDBOX app PRIVATE
  src/sandbox/zllm_theme.c
  src/sandbox/zllm_canvas.c
  src/sandbox/zllm_tinyc.c
  src/sandbox/zllm_appfs.c
  src/sandbox/zllm_agent.c
)

if(CONFIG_LLM_HVF AND CONFIG_ARM64)
  # macOS HVF traps writes to CNTFRQ_EL0.
  target_sources(app PRIVATE src/boards/qemu_cortex_a53/hvf_boot.c)
  zephyr_ld_options(-Wl,--wrap=z_arm64_el_highest_init)
endif()

# Zephyr selects its own C standard. Compile the application as ISO C11.
get_target_property(llm_sources app SOURCES)
set_property(SOURCE ${llm_sources} APPEND PROPERTY COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:C>:-std=c11>")
