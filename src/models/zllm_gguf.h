/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_GGUF_H
#define ZLLM_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZLLM_GGUF_MAGIC             0x46554747U
#define ZLLM_GGUF_DEFAULT_ALIGNMENT 32U
#define ZLLM_GGUF_MAX_NEST_DEPTH    64U

enum zllm_gguf_val_type {
	ZLLM_GGUF_TYPE_UINT8   = 0,
	ZLLM_GGUF_TYPE_INT8    = 1,
	ZLLM_GGUF_TYPE_UINT16  = 2,
	ZLLM_GGUF_TYPE_INT16   = 3,
	ZLLM_GGUF_TYPE_UINT32  = 4,
	ZLLM_GGUF_TYPE_INT32   = 5,
	ZLLM_GGUF_TYPE_FLOAT32 = 6,
	ZLLM_GGUF_TYPE_BOOL    = 7,
	ZLLM_GGUF_TYPE_STRING  = 8,
	ZLLM_GGUF_TYPE_ARRAY   = 9,
	ZLLM_GGUF_TYPE_UINT64  = 10,
	ZLLM_GGUF_TYPE_INT64   = 11,
	ZLLM_GGUF_TYPE_FLOAT64 = 12,
};

struct zllm_gguf_str {
	const char *ptr;
	uint64_t    len;
};

struct zllm_gguf_kv {
	struct zllm_gguf_str    key;
	enum zllm_gguf_val_type type;
	union {
		uint8_t              u8;
		int8_t               i8;
		uint16_t             u16;
		int16_t              i16;
		uint32_t             u32;
		int32_t              i32;
		uint64_t             u64;
		int64_t              i64;
		float                f32;
		double               f64;
		bool                 b;
		struct zllm_gguf_str str;
		struct {
			enum zllm_gguf_val_type elem_type;
			uint64_t                count;
			const uint8_t          *data;
			size_t                  byte_len;
		} arr;
	} val;
};

struct zllm_gguf_tensor {
	struct zllm_gguf_str name;
	uint32_t             ndims;
	uint64_t             dims[4];
	uint32_t             ggml_type;
	uint64_t             offset;
	const void          *data;
	uint64_t             byte_size;
};

struct zllm_gguf_tokenizer {
	char                       model[32];
	const struct zllm_gguf_kv *tokens_kv;
	const struct zllm_gguf_kv *merges_kv;
	const float               *scores;
	const int32_t             *token_types;
	uint32_t                   vocab_size;
	uint32_t                   merges_count;
	uint32_t                   bos_id;
	uint32_t                   eos_id;
	uint32_t                   pad_id;
	uint32_t                   unk_id;
	bool                       has_bos;
	bool                       has_eos;
	bool                       has_pad;
	bool                       add_bos;
};

struct zllm_gguf {
	const uint8_t            *base;
	size_t                    total_bytes;
	uint32_t                  version;
	uint32_t                  alignment;
	uint64_t                  n_tensors;
	uint64_t                  n_kv;
	const uint8_t            *data_base;
	size_t                    data_bytes;
	struct zllm_gguf_kv      *kvs;
	struct zllm_gguf_tensor  *tensors;
	struct zllm_gguf_tokenizer tok;
};

int zllm_gguf_open_mem(const void *base, size_t max_bytes, struct zllm_gguf *out);
const struct zllm_gguf_kv *zllm_gguf_find_kv(const struct zllm_gguf *g, const char *key);
uint32_t zllm_gguf_get_u32(const struct zllm_gguf *g, const char *key, uint32_t def_val);
int32_t  zllm_gguf_get_i32(const struct zllm_gguf *g, const char *key, int32_t def_val);
uint64_t zllm_gguf_get_u64(const struct zllm_gguf *g, const char *key, uint64_t def_val);
float    zllm_gguf_get_f32(const struct zllm_gguf *g, const char *key, float def_val);
bool     zllm_gguf_get_bool(const struct zllm_gguf *g, const char *key, bool def_val);
bool     zllm_gguf_get_str(const struct zllm_gguf *g, const char *key,
			   char *dst, size_t dst_cap);
uint32_t zllm_gguf_get_u32_array(const struct zllm_gguf *g, const char *key,
				 uint32_t *dst, uint32_t max_elems);
uint32_t zllm_gguf_get_u64_array(const struct zllm_gguf *g, const char *key,
				 uint64_t *dst, uint32_t max_elems);
int zllm_gguf_get_array_str(const struct zllm_gguf_kv *kv, uint64_t index,
			    const char **str_out, uint64_t *len_out);
const struct zllm_gguf_tensor *zllm_gguf_find_tensor(const struct zllm_gguf *g,
						     const char *name);

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_GGUF_H */
