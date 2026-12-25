/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_ON_ZEPHYR_RKNPU_DPU_DEQUANT_H
#define LLM_ON_ZEPHYR_RKNPU_DPU_DEQUANT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rknpu_dcomp.h"
#include "rknpu_device.h"

/* RK3588 DPU hardware limits and 64B cache-line aligned command slot sizing. */
#define RKNPU_DPU_MAX_CHANNELS       8128U
#define RKNPU_DPU_SILU_CHANNELS      512U
#define RKNPU_DPU_GEMM_SLOT_QWORDS   112U  /* 108 body + 4 tail = 896 B */
#define RKNPU_DPU_RDMA_SLOT_QWORDS   80U   /* <= 72 used, padded to 640 B */
#define RKNPU_DPU_LUT_LOAD_QWORDS    1104U /* 1096 body + 4 tail, padded to 8832 B */
#define RKNPU_DPU_SILU_LUT_SCALE     4096.0f
#define RKNPU_DPU_W4_TILE_N_MAX      1024U

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime dispatch policy controlled via `llm npu dpu [auto|on|off]`. */
enum rknpu_dpu_policy {
	RKNPU_DPU_POLICY_OFF  = 0, /* Stage 6 CPU NEON dequantization & SwiGLU */
	RKNPU_DPU_POLICY_AUTO = 1, /* Topology-adaptive optimal dispatch (default) */
	RKNPU_DPU_POLICY_ON   = 2, /* Force DPU hardware dequant + SiLU wherever supported */
};

/* Patch descriptor for updating dynamic per-row activation scales in pre-baked regcmds. */
struct rknpu_dpu_row_patch {
	uint64_t *cmd_slot;      /* Start of DPU_RDMA task slot (64B-aligned) */
	uint32_t  bs_mul_idx;    /* Qword offset of REG_DPU_BS_MUL_CFG (0x4048) */
	uint32_t  bn_cfg_idx;    /* Qword offset of REG_DPU_BN_CFG (0x4060), 0 if SiLU */
	uint32_t  bn_mul_idx;    /* Qword offset of REG_DPU_BN_MUL_CFG (0x4068), 0 if SiLU */
	uint16_t  row;           /* Logical input row index 0..M-1 */
	uint8_t   is_silu;       /* 1 = Gate SiLU task (BS only), 0 = Dequant task (BS*BN) */
	uint8_t   div_lut_scale; /* 1 = divide a_scale by 4096.0 (Up branch paired with SiLU) */
};

/* Runtime policy control and topology-aware dispatch predicates. */
void rknpu_dpu_set_policy(enum rknpu_dpu_policy policy);
enum rknpu_dpu_policy rknpu_dpu_get_policy(void);
const char *rknpu_dpu_policy_name(enum rknpu_dpu_policy policy);
bool rknpu_dpu_is_low_cpu(void);

bool rknpu_dpu_should_use_w8_linear(uint32_t m, uint32_t n);
bool rknpu_dpu_should_use_w8_silu(uint32_t m);
bool rknpu_dpu_should_use_w4_linear(uint32_t m, uint32_t n, uint32_t n_waves);
bool rknpu_dpu_should_use_w4_silu(uint32_t m);

/* IEEE-754 binary16 conversion and smart power-of-two scale normalization helpers. */
uint16_t rknpu_dpu_f32_to_f16_bits(float v);
float    rknpu_dpu_f16_bits_to_f32(uint16_t bits);

int32_t rknpu_dpu_compute_w_shift(const float *w_scales, uint32_t n);

int rknpu_dpu_pack_w_scales_erdma(const float *w_scales, uint32_t n, uint32_t n_padded,
				  int32_t w_shift_exp, uint32_t *coeff_dst);

int rknpu_dpu_pack_w_scales_nrdma(const float *w_scales, uint32_t n, uint32_t n_padded,
				  float mul_factor, uint16_t *coeff_dst);

void rknpu_dpu_split_a_scale(float a_scale, int32_t w_shift_exp,
			     uint16_t *bs_f16_out, uint16_t *bn_f16_out);

/*
 * Patch dynamic per-row activation scales into pre-baked DPU_RDMA regcmd slots
 * and flush only the touched 128B register window per slot.
 */
void rknpu_dpu_patch_rows(const struct rknpu_dpu_row_patch *patches, uint32_t patch_count,
			  const float *a_scales, uint32_t m,
			  int32_t w_shift_exp, int32_t up_w_shift_exp);

/* Low-level PC register command emitters (return total qwords written including 4-qword tail). */
uint32_t rknpu_dpu_emit_w8a8_gemm_dcomp(uint64_t *dst, uint32_t m_cur, uint32_t k,
					uint32_t tile_n, uint32_t feat_phys,
					uint32_t weight_phys, uint32_t out_phys,
					const struct rknpu_dcomp_tile *dcomp,
					bool out_fp32, uint32_t next_addr,
					uint32_t next_qwords);

uint32_t rknpu_dpu_emit_w4a8_gemm(uint64_t *dst, uint32_t m_hw, uint32_t k, uint32_t tile_n,
				  uint32_t feat_phys, uint32_t weight_phys, uint32_t out_phys,
				  uint32_t dpu_data_format, uint32_t next_addr,
				  uint32_t next_qwords);

uint32_t rknpu_dpu_emit_w4a8_reduce_conv(uint64_t *dst, uint32_t rows, uint32_t waves,
					 uint32_t storage_rows, uint32_t a_phys,
					 uint32_t wt_phys, uint32_t c_phys, bool out_fp32,
					 uint32_t next_addr, uint32_t next_qwords);

uint32_t rknpu_dpu_emit_dequant_task(uint64_t *dst, uint32_t src_rows, uint32_t channels,
				     uint32_t input_phys, uint32_t coeff_phys,
				     uint32_t output_phys, uint16_t bs_f16, uint16_t bn_f16,
				     uint32_t next_addr, uint32_t next_qwords,
				     uint32_t *bs_idx_out, uint32_t *bn_cfg_idx_out,
				     uint32_t *bn_mul_idx_out);

uint32_t rknpu_dpu_emit_ew_add_task(uint64_t *dst, uint32_t src_a_rows, uint32_t src_b_rows,
				    uint32_t w_pix, uint32_t n_elems, uint32_t in_a_phys,
				    uint32_t in_b_phys, uint32_t out_phys, uint16_t bs_f16,
				    uint32_t next_addr, uint32_t next_qwords);

uint32_t rknpu_dpu_emit_silu_task(uint64_t *dst, uint32_t src_rows, uint32_t channels,
				  uint32_t input_phys, uint32_t nrdma_coeff_phys,
				  uint32_t output_phys, uint16_t bs_f16,
				  uint32_t next_addr, uint32_t next_qwords,
				  uint32_t *bs_idx_out);

uint32_t rknpu_dpu_emit_silu_lut_load(uint64_t *dst, uint32_t dummy_in_phys,
				      uint32_t dummy_out_phys);

/* Ensure the [-8, 8] 4096x-carrier SiLU LUT is loaded on all cores in core_mask. */
int rknpu_dpu_ensure_silu_lut(uint32_t core_mask, uint32_t submit_flags);
void rknpu_dpu_invalidate_silu_lut(void);
void rknpu_dpu_invalidate_silu_lut_core(uint32_t core);

/* Return cached physical address of shared W4A8 Conv-Reduce identity weights for n_waves. */
int rknpu_dpu_get_w4_conv_wt_phys(uint32_t n_waves, uint32_t *phys_out);

/* Self-test verifying DPU INT8->FP32 dequant, smart 2^s scale, W4 Conv-Reduce, and SiLU LUT. */
int rknpu_dpu_selftest(uint32_t core_mask, uint32_t submit_flags);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ON_ZEPHYR_RKNPU_DPU_DEQUANT_H */
