/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_gguf.h"

#include <errno.h>
#include <string.h>

#include "zllm_arena.h"
#include "zllm_quant.h"

struct gguf_cursor {
	const uint8_t *base;
	size_t         len;
	size_t         pos;
};

static bool cur_has(const struct gguf_cursor *c, size_t need)
{
	return need <= (c->len - c->pos);
}

static int cur_read_u8(struct gguf_cursor *c, uint8_t *out)
{
	if (!cur_has(c, 1U)) {
		return -EINVAL;
	}
	*out = c->base[c->pos++];
	return 0;
}

static int cur_read_u16(struct gguf_cursor *c, uint16_t *out)
{
	if (!cur_has(c, 2U)) {
		return -EINVAL;
	}
	const uint8_t *p = c->base + c->pos;

	*out = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
	c->pos += 2U;
	return 0;
}

static int cur_read_u32(struct gguf_cursor *c, uint32_t *out)
{
	if (!cur_has(c, 4U)) {
		return -EINVAL;
	}
	const uint8_t *p = c->base + c->pos;

	*out = (uint32_t)p[0] |
	       ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
	c->pos += 4U;
	return 0;
}

static int cur_read_u64(struct gguf_cursor *c, uint64_t *out)
{
	if (!cur_has(c, 8U)) {
		return -EINVAL;
	}
	const uint8_t *p = c->base + c->pos;
	uint64_t lo = (uint64_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
				 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
	uint64_t hi = (uint64_t)((uint32_t)p[4] | ((uint32_t)p[5] << 8) |
				 ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24));

	*out = lo | (hi << 32);
	c->pos += 8U;
	return 0;
}

static int cur_read_str(struct gguf_cursor *c, struct zllm_gguf_str *out)
{
	uint64_t slen = 0U;

	if (cur_read_u64(c, &slen) != 0) {
		return -EINVAL;
	}
	if (slen > (uint64_t)(c->len - c->pos)) {
		return -EINVAL;
	}
	out->ptr = (const char *)(c->base + c->pos);
	out->len = slen;
	c->pos += (size_t)slen;
	return 0;
}

static size_t gguf_scalar_size(enum zllm_gguf_val_type t)
{
	switch (t) {
	case ZLLM_GGUF_TYPE_UINT8:
	case ZLLM_GGUF_TYPE_INT8:
	case ZLLM_GGUF_TYPE_BOOL:
		return 1U;
	case ZLLM_GGUF_TYPE_UINT16:
	case ZLLM_GGUF_TYPE_INT16:
		return 2U;
	case ZLLM_GGUF_TYPE_UINT32:
	case ZLLM_GGUF_TYPE_INT32:
	case ZLLM_GGUF_TYPE_FLOAT32:
		return 4U;
	case ZLLM_GGUF_TYPE_UINT64:
	case ZLLM_GGUF_TYPE_INT64:
	case ZLLM_GGUF_TYPE_FLOAT64:
		return 8U;
	default:
		return 0U;
	}
}

static int cur_skip_value(struct gguf_cursor *c, enum zllm_gguf_val_type t, uint32_t depth)
{
	if (depth > ZLLM_GGUF_MAX_NEST_DEPTH) {
		return -EINVAL;
	}
	size_t ssz = gguf_scalar_size(t);

	if (ssz > 0U) {
		if (!cur_has(c, ssz)) {
			return -EINVAL;
		}
		c->pos += ssz;
		return 0;
	}
	if (t == ZLLM_GGUF_TYPE_STRING) {
		struct zllm_gguf_str tmp;

		return cur_read_str(c, &tmp);
	}
	if (t == ZLLM_GGUF_TYPE_ARRAY) {
		uint32_t et = 0U;
		uint64_t cnt = 0U;

		if (cur_read_u32(c, &et) != 0 || cur_read_u64(c, &cnt) != 0) {
			return -EINVAL;
		}
		size_t esz = gguf_scalar_size((enum zllm_gguf_val_type)et);

		if (esz > 0U) {
			if (cnt > ((uint64_t)(c->len - c->pos) / esz)) {
				return -EINVAL;
			}
			c->pos += (size_t)(cnt * esz);
			return 0;
		}
		for (uint64_t i = 0U; i < cnt; ++i) {
			int rc = cur_skip_value(c, (enum zllm_gguf_val_type)et, depth + 1U);

			if (rc != 0) {
				return rc;
			}
		}
		return 0;
	}
	return -EINVAL;
}

static int cur_read_kv(struct gguf_cursor *c, struct zllm_gguf_kv *kv)
{
	memset(kv, 0, sizeof(*kv));
	if (cur_read_str(c, &kv->key) != 0) {
		return -EINVAL;
	}
	uint32_t raw_type = 0U;

	if (cur_read_u32(c, &raw_type) != 0) {
		return -EINVAL;
	}
	kv->type = (enum zllm_gguf_val_type)raw_type;

	switch (kv->type) {
	case ZLLM_GGUF_TYPE_UINT8:
		return cur_read_u8(c, &kv->val.u8);
	case ZLLM_GGUF_TYPE_INT8: {
		uint8_t v = 0U;
		int rc = cur_read_u8(c, &v);

		kv->val.i8 = (int8_t)v;
		return rc;
	}
	case ZLLM_GGUF_TYPE_BOOL: {
		uint8_t v = 0U;
		int rc = cur_read_u8(c, &v);

		kv->val.b = (v != 0U);
		return rc;
	}
	case ZLLM_GGUF_TYPE_UINT16:
		return cur_read_u16(c, &kv->val.u16);
	case ZLLM_GGUF_TYPE_INT16: {
		uint16_t v = 0U;
		int rc = cur_read_u16(c, &v);

		kv->val.i16 = (int16_t)v;
		return rc;
	}
	case ZLLM_GGUF_TYPE_UINT32:
		return cur_read_u32(c, &kv->val.u32);
	case ZLLM_GGUF_TYPE_INT32: {
		uint32_t v = 0U;
		int rc = cur_read_u32(c, &v);

		kv->val.i32 = (int32_t)v;
		return rc;
	}
	case ZLLM_GGUF_TYPE_FLOAT32: {
		uint32_t v = 0U;
		int rc = cur_read_u32(c, &v);

		memcpy(&kv->val.f32, &v, sizeof(kv->val.f32));
		return rc;
	}
	case ZLLM_GGUF_TYPE_UINT64:
		return cur_read_u64(c, &kv->val.u64);
	case ZLLM_GGUF_TYPE_INT64: {
		uint64_t v = 0U;
		int rc = cur_read_u64(c, &v);

		kv->val.i64 = (int64_t)v;
		return rc;
	}
	case ZLLM_GGUF_TYPE_FLOAT64: {
		uint64_t v = 0U;
		int rc = cur_read_u64(c, &v);

		memcpy(&kv->val.f64, &v, sizeof(kv->val.f64));
		return rc;
	}
	case ZLLM_GGUF_TYPE_STRING:
		return cur_read_str(c, &kv->val.str);
	case ZLLM_GGUF_TYPE_ARRAY: {
		uint32_t et = 0U;
		uint64_t cnt = 0U;

		if (cur_read_u32(c, &et) != 0 || cur_read_u64(c, &cnt) != 0) {
			return -EINVAL;
		}
		kv->val.arr.elem_type = (enum zllm_gguf_val_type)et;
		kv->val.arr.count = cnt;
		size_t start_pos = c->pos;

		kv->val.arr.data = c->base + start_pos;
		size_t esz = gguf_scalar_size(kv->val.arr.elem_type);

		if (esz > 0U) {
			if (cnt > ((uint64_t)(c->len - c->pos) / esz)) {
				return -EINVAL;
			}
			c->pos += (size_t)(cnt * esz);
		} else {
			for (uint64_t i = 0U; i < cnt; ++i) {
				int rc = cur_skip_value(c, kv->val.arr.elem_type, 1U);

				if (rc != 0) {
					return rc;
				}
			}
		}
		kv->val.arr.byte_len = c->pos - start_pos;
		return 0;
	}
	default:
		return -EINVAL;
	}
}

static uint64_t ggml_tensor_bytes(uint32_t ggml_type, const uint64_t dims[4], uint32_t ndims)
{
	if (ndims == 0U || ndims > 4U) {
		return 0U;
	}
	uint64_t k = dims[0];
	uint64_t rows = 1U;

	for (uint32_t d = 1U; d < ndims; ++d) {
		if (dims[d] == 0U || rows > (UINT64_MAX / dims[d])) {
			return 0U;
		}
		rows *= dims[d];
	}

	enum zllm_wtype wt;

	if (!zllm_wtype_from_ggml(ggml_type, true, &wt)) {
		return 0U;
	}
	if (k > UINT32_MAX) {
		return 0U;
	}
	size_t rbytes = zllm_wtype_row_bytes(wt, (uint32_t)k);

	if (rbytes == 0U || rows > (UINT64_MAX / (uint64_t)rbytes)) {
		return 0U;
	}
	return rows * (uint64_t)rbytes;
}

static bool gguf_str_eq(struct zllm_gguf_str s, const char *lit)
{
	size_t llen = strlen(lit);

	return (s.len == (uint64_t)llen) && (memcmp(s.ptr, lit, llen) == 0);
}

int zllm_gguf_open_mem(const void *base, size_t max_bytes, struct zllm_gguf *out)
{
	if (!base || !out || max_bytes < 24U) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));

	struct gguf_cursor cur = {
		.base = (const uint8_t *)base,
		.len = max_bytes,
		.pos = 0U,
	};

	uint32_t magic = 0U;
	uint32_t version = 0U;
	uint64_t n_tensors = 0U;
	uint64_t n_kv = 0U;

	if (cur_read_u32(&cur, &magic) != 0 ||
	    cur_read_u32(&cur, &version) != 0 ||
	    cur_read_u64(&cur, &n_tensors) != 0 ||
	    cur_read_u64(&cur, &n_kv) != 0) {
		return -EINVAL;
	}
	if (magic != ZLLM_GGUF_MAGIC || (version != 2U && version != 3U)) {
		return -EINVAL;
	}
	if (n_kv > 65536U || n_tensors > 65536U) {
		return -EINVAL;
	}

	out->base = cur.base;
	out->total_bytes = max_bytes;
	out->version = version;
	out->alignment = ZLLM_GGUF_DEFAULT_ALIGNMENT;
	out->n_tensors = n_tensors;
	out->n_kv = n_kv;

	if (n_kv > 0U) {
		out->kvs = (struct zllm_gguf_kv *)zllm_arena_zalloc(
			ZLLM_ARENA_MODEL, (size_t)n_kv * sizeof(*out->kvs), 64U);
		if (!out->kvs) {
			return -ENOMEM;
		}
		for (uint64_t i = 0U; i < n_kv; ++i) {
			int rc = cur_read_kv(&cur, &out->kvs[i]);

			if (rc != 0) {
				return rc;
			}
		}
	}

	uint32_t custom_align = zllm_gguf_get_u32(out, "general.alignment",
						  ZLLM_GGUF_DEFAULT_ALIGNMENT);
	if (custom_align == 0U || (custom_align & (custom_align - 1U)) != 0U) {
		return -EINVAL;
	}
	out->alignment = custom_align;

	if (n_tensors > 0U) {
		out->tensors = (struct zllm_gguf_tensor *)zllm_arena_zalloc(
			ZLLM_ARENA_MODEL, (size_t)n_tensors * sizeof(*out->tensors), 64U);
		if (!out->tensors) {
			return -ENOMEM;
		}
		for (uint64_t i = 0U; i < n_tensors; ++i) {
			struct zllm_gguf_tensor *t = &out->tensors[i];

			if (cur_read_str(&cur, &t->name) != 0 ||
			    cur_read_u32(&cur, &t->ndims) != 0 ||
			    t->ndims == 0U || t->ndims > 4U) {
				return -EINVAL;
			}
			for (uint32_t d = 0U; d < t->ndims; ++d) {
				if (cur_read_u64(&cur, &t->dims[d]) != 0) {
					return -EINVAL;
				}
			}
			for (uint32_t d = t->ndims; d < 4U; ++d) {
				t->dims[d] = 1U;
			}
			if (cur_read_u32(&cur, &t->ggml_type) != 0 ||
			    cur_read_u64(&cur, &t->offset) != 0) {
				return -EINVAL;
			}
			t->byte_size = ggml_tensor_bytes(t->ggml_type, t->dims, t->ndims);
		}
	}

	size_t align_mask = (size_t)(out->alignment - 1U);
	size_t data_off = (cur.pos + align_mask) & ~align_mask;

	if (data_off > max_bytes) {
		return -EINVAL;
	}
	out->data_base = cur.base + data_off;
	out->data_bytes = max_bytes - data_off;

	for (uint64_t i = 0U; i < n_tensors; ++i) {
		struct zllm_gguf_tensor *t = &out->tensors[i];

		if (t->offset > (uint64_t)out->data_bytes ||
		    t->byte_size > ((uint64_t)out->data_bytes - t->offset)) {
			return -EINVAL;
		}
		t->data = out->data_base + t->offset;
	}

	/* Populate zero-copy tokenizer metadata view. */
	(void)zllm_gguf_get_str(out, "tokenizer.ggml.model",
				out->tok.model, sizeof(out->tok.model));
	const struct zllm_gguf_kv *kv_toks = zllm_gguf_find_kv(out, "tokenizer.ggml.tokens");

	if (kv_toks && kv_toks->type == ZLLM_GGUF_TYPE_ARRAY &&
	    kv_toks->val.arr.elem_type == ZLLM_GGUF_TYPE_STRING) {
		out->tok.tokens_kv = kv_toks;
		out->tok.vocab_size = (uint32_t)kv_toks->val.arr.count;
	}
	const struct zllm_gguf_kv *kv_merges = zllm_gguf_find_kv(out, "tokenizer.ggml.merges");

	if (kv_merges && kv_merges->type == ZLLM_GGUF_TYPE_ARRAY &&
	    kv_merges->val.arr.elem_type == ZLLM_GGUF_TYPE_STRING) {
		out->tok.merges_kv = kv_merges;
		out->tok.merges_count = (uint32_t)kv_merges->val.arr.count;
	}
	const struct zllm_gguf_kv *kv_scores = zllm_gguf_find_kv(out, "tokenizer.ggml.scores");

	if (kv_scores && kv_scores->type == ZLLM_GGUF_TYPE_ARRAY &&
	    kv_scores->val.arr.elem_type == ZLLM_GGUF_TYPE_FLOAT32) {
		out->tok.scores = (const float *)kv_scores->val.arr.data;
	}
	const struct zllm_gguf_kv *kv_ttypes = zllm_gguf_find_kv(out, "tokenizer.ggml.token_type");

	if (kv_ttypes && kv_ttypes->type == ZLLM_GGUF_TYPE_ARRAY &&
	    kv_ttypes->val.arr.elem_type == ZLLM_GGUF_TYPE_INT32) {
		out->tok.token_types = (const int32_t *)kv_ttypes->val.arr.data;
	}

	const struct zllm_gguf_kv *kv_bos = zllm_gguf_find_kv(out, "tokenizer.ggml.bos_token_id");
	const struct zllm_gguf_kv *kv_eos = zllm_gguf_find_kv(out, "tokenizer.ggml.eos_token_id");
	const struct zllm_gguf_kv *kv_pad = zllm_gguf_find_kv(out, "tokenizer.ggml.padding_token_id");

	if (kv_bos) {
		out->tok.has_bos = true;
		out->tok.bos_id = zllm_gguf_get_u32(out, "tokenizer.ggml.bos_token_id", 1U);
	}
	if (kv_eos) {
		out->tok.has_eos = true;
		out->tok.eos_id = zllm_gguf_get_u32(out, "tokenizer.ggml.eos_token_id", 2U);
	}
	if (kv_pad) {
		out->tok.has_pad = true;
		out->tok.pad_id = zllm_gguf_get_u32(out, "tokenizer.ggml.padding_token_id", 0U);
	}
	out->tok.unk_id = zllm_gguf_get_u32(out, "tokenizer.ggml.unknown_token_id", 0U);
	out->tok.add_bos = zllm_gguf_get_bool(out, "tokenizer.ggml.add_bos_token", false);

	return 0;
}

const struct zllm_gguf_kv *zllm_gguf_find_kv(const struct zllm_gguf *g, const char *key)
{
	if (!g || !key || !g->kvs) {
		return NULL;
	}
	for (uint64_t i = 0U; i < g->n_kv; ++i) {
		if (gguf_str_eq(g->kvs[i].key, key)) {
			return &g->kvs[i];
		}
	}
	return NULL;
}

uint32_t zllm_gguf_get_u32(const struct zllm_gguf *g, const char *key, uint32_t def_val)
{
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv) {
		return def_val;
	}
	switch (kv->type) {
	case ZLLM_GGUF_TYPE_UINT8:  return kv->val.u8;
	case ZLLM_GGUF_TYPE_INT8:   return (uint32_t)kv->val.i8;
	case ZLLM_GGUF_TYPE_UINT16: return kv->val.u16;
	case ZLLM_GGUF_TYPE_INT16:  return (uint32_t)kv->val.i16;
	case ZLLM_GGUF_TYPE_UINT32: return kv->val.u32;
	case ZLLM_GGUF_TYPE_INT32:  return (uint32_t)kv->val.i32;
	case ZLLM_GGUF_TYPE_UINT64: return (uint32_t)kv->val.u64;
	case ZLLM_GGUF_TYPE_INT64:  return (uint32_t)kv->val.i64;
	default:                    return def_val;
	}
}

int32_t zllm_gguf_get_i32(const struct zllm_gguf *g, const char *key, int32_t def_val)
{
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv) {
		return def_val;
	}
	switch (kv->type) {
	case ZLLM_GGUF_TYPE_INT8:   return kv->val.i8;
	case ZLLM_GGUF_TYPE_UINT8:  return (int32_t)kv->val.u8;
	case ZLLM_GGUF_TYPE_INT16:  return kv->val.i16;
	case ZLLM_GGUF_TYPE_UINT16: return (int32_t)kv->val.u16;
	case ZLLM_GGUF_TYPE_INT32:  return kv->val.i32;
	case ZLLM_GGUF_TYPE_UINT32: return (int32_t)kv->val.u32;
	case ZLLM_GGUF_TYPE_INT64:  return (int32_t)kv->val.i64;
	case ZLLM_GGUF_TYPE_UINT64: return (int32_t)kv->val.u64;
	default:                    return def_val;
	}
}

uint64_t zllm_gguf_get_u64(const struct zllm_gguf *g, const char *key, uint64_t def_val)
{
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv) {
		return def_val;
	}
	switch (kv->type) {
	case ZLLM_GGUF_TYPE_UINT8:  return kv->val.u8;
	case ZLLM_GGUF_TYPE_UINT16: return kv->val.u16;
	case ZLLM_GGUF_TYPE_UINT32: return kv->val.u32;
	case ZLLM_GGUF_TYPE_INT32:  return (uint64_t)kv->val.i32;
	case ZLLM_GGUF_TYPE_UINT64: return kv->val.u64;
	case ZLLM_GGUF_TYPE_INT64:  return (uint64_t)kv->val.i64;
	default:                    return def_val;
	}
}

float zllm_gguf_get_f32(const struct zllm_gguf *g, const char *key, float def_val)
{
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv) {
		return def_val;
	}
	switch (kv->type) {
	case ZLLM_GGUF_TYPE_FLOAT32: return kv->val.f32;
	case ZLLM_GGUF_TYPE_FLOAT64: return (float)kv->val.f64;
	case ZLLM_GGUF_TYPE_UINT32:  return (float)kv->val.u32;
	case ZLLM_GGUF_TYPE_INT32:   return (float)kv->val.i32;
	default:                     return def_val;
	}
}

bool zllm_gguf_get_bool(const struct zllm_gguf *g, const char *key, bool def_val)
{
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv) {
		return def_val;
	}
	if (kv->type == ZLLM_GGUF_TYPE_BOOL) {
		return kv->val.b;
	}
	if (kv->type == ZLLM_GGUF_TYPE_UINT32) {
		return kv->val.u32 != 0U;
	}
	return def_val;
}

bool zllm_gguf_get_str(const struct zllm_gguf *g, const char *key, char *dst, size_t dst_cap)
{
	if (!dst || dst_cap == 0U) {
		return false;
	}
	dst[0] = '\0';
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv || kv->type != ZLLM_GGUF_TYPE_STRING) {
		return false;
	}
	size_t n = (kv->val.str.len < (uint64_t)(dst_cap - 1U))
		   ? (size_t)kv->val.str.len : (dst_cap - 1U);

	if (n > 0U) {
		memcpy(dst, kv->val.str.ptr, n);
	}
	dst[n] = '\0';
	return true;
}

uint32_t zllm_gguf_get_u32_array(const struct zllm_gguf *g, const char *key,
				 uint32_t *dst, uint32_t max_elems)
{
	if (!dst || max_elems == 0U) {
		return 0U;
	}
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv || kv->type != ZLLM_GGUF_TYPE_ARRAY) {
		return 0U;
	}
	uint32_t n = (kv->val.arr.count < (uint64_t)max_elems)
		     ? (uint32_t)kv->val.arr.count : max_elems;
	const uint8_t *p = kv->val.arr.data;

	if (kv->val.arr.elem_type == ZLLM_GGUF_TYPE_UINT32 ||
	    kv->val.arr.elem_type == ZLLM_GGUF_TYPE_INT32) {
		for (uint32_t i = 0U; i < n; ++i) {
			const uint8_t *q = p + (size_t)i * 4U;

			dst[i] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) |
				 ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
		}
		return n;
	}
	if (kv->val.arr.elem_type == ZLLM_GGUF_TYPE_UINT64 ||
	    kv->val.arr.elem_type == ZLLM_GGUF_TYPE_INT64) {
		for (uint32_t i = 0U; i < n; ++i) {
			const uint8_t *q = p + (size_t)i * 8U;

			dst[i] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) |
				 ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
		}
		return n;
	}
	if (kv->val.arr.elem_type == ZLLM_GGUF_TYPE_BOOL ||
	    kv->val.arr.elem_type == ZLLM_GGUF_TYPE_UINT8) {
		for (uint32_t i = 0U; i < n; ++i) {
			dst[i] = p[i];
		}
		return n;
	}
	return 0U;
}

uint32_t zllm_gguf_get_u64_array(const struct zllm_gguf *g, const char *key,
				 uint64_t *dst, uint32_t max_elems)
{
	if (!dst || max_elems == 0U) {
		return 0U;
	}
	const struct zllm_gguf_kv *kv = zllm_gguf_find_kv(g, key);

	if (!kv || kv->type != ZLLM_GGUF_TYPE_ARRAY) {
		return 0U;
	}
	uint32_t n = (kv->val.arr.count < (uint64_t)max_elems)
		     ? (uint32_t)kv->val.arr.count : max_elems;
	const uint8_t *p = kv->val.arr.data;

	if (kv->val.arr.elem_type == ZLLM_GGUF_TYPE_UINT64 ||
	    kv->val.arr.elem_type == ZLLM_GGUF_TYPE_INT64) {
		for (uint32_t i = 0U; i < n; ++i) {
			const uint8_t *q = p + (size_t)i * 8U;
			uint64_t lo = (uint64_t)((uint32_t)q[0] | ((uint32_t)q[1] << 8) |
						 ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24));
			uint64_t hi = (uint64_t)((uint32_t)q[4] | ((uint32_t)q[5] << 8) |
						 ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24));

			dst[i] = lo | (hi << 32);
		}
		return n;
	}
	if (kv->val.arr.elem_type == ZLLM_GGUF_TYPE_UINT32 ||
	    kv->val.arr.elem_type == ZLLM_GGUF_TYPE_INT32) {
		for (uint32_t i = 0U; i < n; ++i) {
			const uint8_t *q = p + (size_t)i * 4U;

			dst[i] = (uint64_t)((uint32_t)q[0] | ((uint32_t)q[1] << 8) |
					    ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24));
		}
		return n;
	}
	return 0U;
}

int zllm_gguf_get_array_str(const struct zllm_gguf_kv *kv, uint64_t index,
			    const char **str_out, uint64_t *len_out)
{
	if (!kv || kv->type != ZLLM_GGUF_TYPE_ARRAY ||
	    kv->val.arr.elem_type != ZLLM_GGUF_TYPE_STRING ||
	    index >= kv->val.arr.count || !str_out || !len_out) {
		return -EINVAL;
	}

	struct gguf_cursor cur = {
		.base = kv->val.arr.data,
		.len = kv->val.arr.byte_len,
		.pos = 0U,
	};

	for (uint64_t i = 0U; i <= index; ++i) {
		struct zllm_gguf_str s;

		if (cur_read_str(&cur, &s) != 0) {
			return -EINVAL;
		}
		if (i == index) {
			*str_out = s.ptr;
			*len_out = s.len;
			return 0;
		}
	}
	return -EINVAL;
}

const struct zllm_gguf_tensor *zllm_gguf_find_tensor(const struct zllm_gguf *g, const char *name)
{
	if (!g || !name || !g->tensors) {
		return NULL;
	}
	for (uint64_t i = 0U; i < g->n_tensors; ++i) {
		if (gguf_str_eq(g->tensors[i].name, name)) {
			return &g->tensors[i];
		}
	}
	return NULL;
}
