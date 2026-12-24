cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(llm_on_zephyr LANGUAGES C ASM)

if(CONFIG_BOARD_ATK_DLRK3588 AND NOT CONFIG_LLM_RK3588)
  message(FATAL_ERROR "Use -b atk_dlrk3588/rk3588/smp for llm-on-zephyr on ATK-DLRK3588")
endif()

if(CONFIG_LLM_RK3588 AND (NOT CONFIG_SMP OR NOT CONFIG_SCHED_CPU_MASK))
  message(FATAL_ERROR "The RK3588 inference engine requires "
                      "CONFIG_SMP=y and CONFIG_SCHED_CPU_MASK=y")
endif()

target_sources(app PRIVATE
  src/kernels_arm64.S
  src/tp_zephyr.c
  src/tokenizer.c
  src/transformer.c
  src/llm_sessions.c
  src/main.c
)

target_compile_options(app PRIVATE -O3)

target_sources_ifdef(CONFIG_LLM_SME_PREFILL app PRIVATE src/sme_arm64.S)
target_sources_ifdef(CONFIG_LLM_SELFTEST app PRIVATE src/zllm_selftest.c)
target_sources_ifdef(CONFIG_LLM_RK3588 app PRIVATE src/rk3588.c)
target_sources_ifdef(CONFIG_LLM_DECODE_EXPERIMENTS app PRIVATE
  src/w4.c src/spec.c src/rk_perf.c src/exact_head.c)
if(CONFIG_LLM_BLOCK_DOT AND CONFIG_LLM_DECODE_EXPERIMENTS)
  target_sources(app PRIVATE src/verify_arm64.S)
endif()
set_source_files_properties(src/w4.c PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
target_sources_ifdef(CONFIG_LLM_RKNPU app PRIVATE
  src/rknpu_attn.c
  src/rknpu_dcomp.c
  src/rknpu_device.c
  src/rknpu_dense.c
  src/rknpu_dpu_dequant.c
  src/rknpu_int8.c
  src/rknpu_matmul.c
  src/rknpu_runtime.c
  src/rknpu_trace.c
  src/rknpu_w4a8.c
)
if(CONFIG_LLM_RKNPU)
  set_source_files_properties(src/rknpu_attn.c PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod")
  set_source_files_properties(src/rknpu_dcomp.c PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod")
  set_source_files_properties(src/rknpu_dpu_dequant.c PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod")
  set_source_files_properties(src/rknpu_w4a8.c PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod")
  set_source_files_properties(src/rknpu_int8.c PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod")
endif()

if(CONFIG_LLM_HVF)
  # macOS HVF traps writes to CNTFRQ_EL0.
  target_sources(app PRIVATE src/hvf_boot.c)
  zephyr_ld_options(-Wl,--wrap=z_arm64_el_highest_init)
endif()

# Zephyr selects its own C standard. Compile the application as ISO C11.
get_target_property(llm_sources app SOURCES)
set_property(SOURCE ${llm_sources} APPEND PROPERTY COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:C>:-std=c11>")
