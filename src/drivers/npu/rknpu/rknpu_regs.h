/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef RKNPU_REGS_H
#define RKNPU_REGS_H

#include <stdint.h>

/* PC command encoding: target [63:48], value [47:16], register offset [15:0]. */
#define RKNPU_CMD(target, reg, val) \
	((((uint64_t)(target)) << 48) | (((uint64_t)(uint32_t)(val)) << 16) | \
	 ((uint64_t)((reg) & 0xffffU)))

/* Hardware block target selectors in the PC register stream. */
#define TGT_NOP     0x0001U
#define TGT_VERSION 0x0041U
#define TGT_PC_OP   0x0081U
#define TGT_PC_REG  0x0101U
#define TGT_CNA     0x0201U
#define TGT_CORE    0x0801U
#define TGT_DPU     0x1001U
#define TGT_RDMA    0x2001U

/* PC registers. */
#define REG_PC_OP_EN              0x0008U
#define REG_PC_BASE_ADDRESS       0x0010U
#define REG_PC_REGISTER_AMOUNTS   0x0014U
#define PC_OP_ENABLE_CNA_CORE_DPU 0x000dU
#define PC_OP_ENABLE_DPU_RDMA     0x0018U
#define PC_OP_ENABLE_ALL_RDMA     0x001dU

/* CNA registers (0x100c..0x1184). */
#define REG_CNA_CONV_CON1         0x100cU
#define REG_CNA_CONV_CON2         0x1010U
#define REG_CNA_CONV_CON3         0x1014U
#define REG_CNA_DATA_SIZE0        0x1020U
#define REG_CNA_DATA_SIZE1        0x1024U
#define REG_CNA_DATA_SIZE2        0x1028U
#define REG_CNA_DATA_SIZE3        0x102cU
#define REG_CNA_WEIGHT_SIZE0      0x1030U
#define REG_CNA_WEIGHT_SIZE1      0x1034U
#define REG_CNA_WEIGHT_SIZE2      0x1038U
#define REG_CNA_CBUF_CON0         0x1040U
#define REG_CNA_CBUF_CON1         0x1044U
#define REG_CNA_CVT_CON0          0x104cU
#define REG_CNA_CVT_CON1          0x1050U
#define REG_CNA_CVT_CON2          0x1054U
#define REG_CNA_CVT_CON3          0x1058U
#define REG_CNA_CVT_CON4          0x105cU
#define REG_CNA_FC_CON0           0x1060U
#define REG_CNA_FC_CON1           0x1064U
#define REG_CNA_PAD_CON0          0x1068U
#define REG_CNA_FEATURE_DATA_ADDR 0x1070U
#define REG_CNA_FC_CON2           0x1074U
#define REG_CNA_DMA_CON0          0x1078U
#define REG_CNA_DMA_CON1          0x107cU
#define REG_CNA_DMA_CON2          0x1080U
#define REG_CNA_FC_DATA_SIZE0     0x1084U
#define REG_CNA_FC_DATA_SIZE1     0x1088U
#define REG_CNA_DCOMP_CTRL        0x1100U
#define REG_CNA_DCOMP_REGNUM      0x1104U
#define REG_CNA_DCOMP_ADDR0       0x1110U
#define REG_CNA_DCOMP_AMOUNT_BASE 0x1140U
#define CNA_DCOMP_AMOUNT_REGS     16U
#define REG_CNA_CVT_CON5          0x1180U
#define REG_CNA_PAD_CON1          0x1184U

/* CORE registers (0x3010..0x3030). */
#define REG_CORE_MISC_CFG        0x3010U
#define REG_CORE_DATAOUT_SIZE_0  0x3014U
#define REG_CORE_DATAOUT_SIZE_1  0x3018U
#define REG_CORE_CLIP_TRUNCATE   0x301cU
#define REG_CORE_ZERO_CTL        0x3030U

/* DPU registers (0x4004..0x412c). */
#define REG_DPU_S_POINTER        0x4004U
#define REG_DPU_FEATURE_MODE_CFG 0x400cU
#define REG_DPU_DATA_FORMAT      0x4010U
#define REG_DPU_OFFSET_PEND      0x4014U
#define REG_DPU_DST_BASE_ADDR    0x4020U
#define REG_DPU_DST_SURF_STRIDE  0x4024U
#define REG_DPU_DATA_CUBE_WIDTH  0x4030U
#define REG_DPU_DATA_CUBE_HEIGHT 0x4034U
#define REG_DPU_DATA_CUBE_NOTCH  0x4038U
#define REG_DPU_DATA_CUBE_CH     0x403cU
#define REG_DPU_BS_CFG           0x4040U
#define REG_DPU_BS_ALU_CFG       0x4044U
#define REG_DPU_BS_MUL_CFG       0x4048U
#define REG_DPU_BS_RELUX_CMP     0x404cU
#define REG_DPU_BS_OW_CFG        0x4050U
#define REG_DPU_BS_OW_OP         0x4054U
#define REG_DPU_WDMA_SIZE_0      0x4058U
#define REG_DPU_WDMA_SIZE_1      0x405cU
#define REG_DPU_BN_CFG           0x4060U
#define REG_DPU_BN_ALU_CFG       0x4064U
#define REG_DPU_BN_MUL_CFG       0x4068U
#define REG_DPU_BN_RELUX_CMP     0x406cU
#define REG_DPU_EW_CFG           0x4070U
#define REG_DPU_EW_CVT_OFFSET    0x4074U
#define REG_DPU_EW_CVT_SCALE     0x4078U
#define REG_DPU_EW_RELUX_CMP     0x407cU
#define REG_DPU_OUT_CVT_OFFSET   0x4080U
#define REG_DPU_OUT_CVT_SCALE    0x4084U
#define REG_DPU_OUT_CVT_SHIFT    0x4088U
#define REG_DPU_EW_OP_VALUE_BASE 0x4090U
#define DPU_EW_OP_VALUE_REGS     8U
#define REG_DPU_SURFACE_ADD      0x40c0U
#define REG_DPU_SDP_RSVD_40C4    0x40c4U
#define REG_DPU_LUT_BASE         0x4100U
#define DPU_LUT_REGS             12U

/* DPU_RDMA registers (0x5000..0x506c). */
#define REG_RDMA_S_STATUS         0x5000U
#define REG_RDMA_S_POINTER        0x5004U
#define REG_RDMA_DATA_CUBE_WIDTH  0x500cU
#define REG_RDMA_DATA_CUBE_HEIGHT 0x5010U
#define REG_RDMA_DATA_CUBE_CH     0x5014U
#define REG_RDMA_SRC_BASE_ADDR    0x5018U
#define REG_RDMA_BRDMA_CFG        0x501cU
#define REG_RDMA_BS_BASE_ADDR     0x5020U
#define REG_RDMA_NRDMA_CFG        0x5028U
#define REG_RDMA_BN_BASE_ADDR     0x502cU
#define REG_RDMA_ERDMA_CFG        0x5034U
#define REG_RDMA_ERDMA_BASE_ADDR  0x5038U
#define REG_RDMA_EW_SURF_STRIDE   0x5040U
#define REG_RDMA_FEATURE_MODE_CFG 0x5044U
#define REG_RDMA_SRC_DMA_CFG      0x5048U
#define REG_RDMA_SURF_NOTCH       0x504cU
#define REG_RDMA_PAD_CFG          0x5064U
#define REG_RDMA_WEIGHT           0x5068U
#define REG_RDMA_EW_SURF_NOTCH    0x506cU

/*
 * Write the 4-qword PC chain tail for a task.
 * When next_addr != 0 and next_total_qwords >= 4, links to the next task in the
 * hardware PC chain; otherwise emits the end-of-chain terminator.
 */
static inline void rknpu_write_pc_tail(uint64_t *tail, uint32_t next_addr,
				       uint32_t next_total_qwords, uint32_t op_enable)
{
	if (next_addr != 0U && next_total_qwords >= 4U) {
		uint32_t amount = ((next_total_qwords + 1U) / 2U) - 1U;

		tail[0] = RKNPU_CMD(TGT_PC_REG, REG_PC_BASE_ADDRESS, next_addr & 0xfffffff0U);
		tail[1] = RKNPU_CMD(TGT_PC_REG, REG_PC_REGISTER_AMOUNTS, amount);
	} else {
		tail[0] = RKNPU_CMD(TGT_NOP, 0U, 0U);
		tail[1] = RKNPU_CMD(TGT_PC_REG, REG_PC_REGISTER_AMOUNTS, 0U);
	}
	tail[2] = RKNPU_CMD(TGT_VERSION, 0U, 0U);
	tail[3] = RKNPU_CMD(TGT_PC_OP, REG_PC_OP_EN, op_enable);
}

#endif
