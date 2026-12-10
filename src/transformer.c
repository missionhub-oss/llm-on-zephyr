#include <arm_neon.h>
#include <math.h>
#include <string.h>
#include <zephyr/kernel.h>
#include "llm_engine.h"

llm_ctx_t g_llm;
llm_prof_t g_prof;
llm_prefill_prof_t g_pprof;

static inline uint64_t pf_now(void)
{
	return g_pprof.enabled ? k_cycle_get_64() : 0;
}

/* Charge the time since t0 to a stage, excluding batched quantization done meanwhile */
static inline void pf_charge(enum pf_stage stage, uint64_t t0, uint64_t quant0)
{
	if (g_pprof.enabled) {
		g_pprof.cyc[stage] += k_cycle_get_64() - t0 - (g_pprof.cyc[PF_QUANT] - quant0);
	}
}

static inline uint64_t align64(uint64_t v)
{
	return (v + 63ULL) & ~63ULL;
}

static inline uint64_t align128(uint64_t v)
{
	return (v + 127ULL) & ~127ULL;
}

static void init_rope_freqs(double *inv_freq, uint32_t head_dim, float rope_theta)
{
	uint32_t half = head_dim / 2U;
	double log_theta = log((double)rope_theta);

	for (uint32_t i = 0; i < half; i++) {
		double exponent = -2.0 * (double)i / (double)head_dim;
		inv_freq[i] = exp(exponent * log_theta);
	}
}

static void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
			    uint32_t half_dim, uint32_t pos)
{
	double p = (double)pos;

	for (uint32_t i = 0; i < half_dim; i++) {
		double angle = p * inv_freq[i];
		cos_out[i] = (float)cos(angle);
		sin_out[i] = (float)sin(angle);
	}
}

static void rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
		       uint32_t n_heads, uint32_t head_dim)
{
	uint32_t half = head_dim / 2U;

	for (uint32_t h = 0; h < n_heads; h++) {
		float *v0 = vecs + (size_t)h * head_dim;
		float *v1 = v0 + half;
		uint32_t i = 0;
		for (; i + 4U <= half; i += 4U) {
			float32x4_t x0 = vld1q_f32(v0 + i);
			float32x4_t x1 = vld1q_f32(v1 + i);
			float32x4_t c = vld1q_f32(cos_tab + i);
			float32x4_t s = vld1q_f32(sin_tab + i);
			float32x4_t y0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
			float32x4_t y1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);
			vst1q_f32(v0 + i, y0);
			vst1q_f32(v1 + i, y1);
		}
		for (; i < half; i++) {
			float x0 = v0[i];
			float x1 = v1[i];
			float c = cos_tab[i];
			float s = sin_tab[i];
			v0[i] = x0 * c - x1 * s;
			v1[i] = x1 * c + x0 * s;
		}
	}
}

/* Fast NEON 4-wide expf(x) accurate to < 2e-7 relative error */
static inline float32x4_t fast_expf_neon(float32x4_t x)
{
	const float32x4_t v_min = vdupq_n_f32(-88.0f);
	const float32x4_t v_max = vdupq_n_f32(88.0f);
	const float32x4_t v_inv_ln2 = vdupq_n_f32(1.4426950408889634f);
	const float32x4_t v_ln2_hi = vdupq_n_f32(0.693359375f);
	const float32x4_t v_ln2_lo = vdupq_n_f32(-2.12194440e-4f);
	const float32x4_t c1 = vdupq_n_f32(1.0f);
	const float32x4_t c2 = vdupq_n_f32(0.5f);
	const float32x4_t c3 = vdupq_n_f32(0.1666666716f);
	const float32x4_t c4 = vdupq_n_f32(0.0416666679f);
	const float32x4_t c5 = vdupq_n_f32(0.00833333377f);
	const float32x4_t c6 = vdupq_n_f32(0.00138888892f);

	x = vminq_f32(vmaxq_f32(x, v_min), v_max);
	float32x4_t z = vrndnq_f32(vmulq_f32(x, v_inv_ln2));
	float32x4_t r = vfmsq_f32(vfmsq_f32(x, z, v_ln2_hi), z, v_ln2_lo);

	float32x4_t p = vfmaq_f32(c5, r, c6);
	p = vfmaq_f32(c4, r, p);
	p = vfmaq_f32(c3, r, p);
	p = vfmaq_f32(c2, r, p);
	p = vfmaq_f32(c1, r, p);
	p = vfmaq_f32(c1, r, p);

	int32x4_t ki = vaddq_s32(vcvtq_s32_f32(z), vdupq_n_s32(127));
	float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
	return vmulq_f32(p, scale);
}

static void softmax_inplace(float *x, uint32_t n)
{
	float maxv = x[0];
	for (uint32_t i = 1; i < n; i++) {
		if (x[i] > maxv) {
			maxv = x[i];
		}
	}

	float32x4_t vmax = vdupq_n_f32(maxv);
	float32x4_t vsum = vdupq_n_f32(0.0f);
	uint32_t i = 0;
	for (; i + 4U <= n; i += 4U) {
		float32x4_t e = fast_expf_neon(vsubq_f32(vld1q_f32(x + i), vmax));
		vst1q_f32(x + i, e);
		vsum = vaddq_f32(vsum, e);
	}
	float sum = vaddvq_f32(vsum);
	for (; i < n; i++) {
		float e = expf(x[i] - maxv);
		x[i] = e;
		sum += e;
	}

	float inv_sum = 1.0f / sum;
	float32x4_t vinv = vdupq_n_f32(inv_sum);
	i = 0;
	for (; i + 4U <= n; i += 4U) {
		vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
	}
	for (; i < n; i++) {
		x[i] *= inv_sum;
	}
}

static void silu_mul(float *gate, const float *up, uint32_t n)
{
	const float32x4_t v_one = vdupq_n_f32(1.0f);
	uint32_t i = 0;
	for (; i + 4U <= n; i += 4U) {
		float32x4_t g = vld1q_f32(gate + i);
		float32x4_t u = vld1q_f32(up + i);
		float32x4_t e = fast_expf_neon(vnegq_f32(g));
		float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, e));
		vst1q_f32(gate + i, vmulq_f32(vmulq_f32(g, sig), u));
	}
	for (; i < n; i++) {
		float g = gate[i];
		float sig = 1.0f / (1.0f + expf(-g));
		gate[i] = (g * sig) * up[i];
	}
}

int llm_model_init(const void *model_base, uint64_t model_max_size,
		   void *arena_base, uint64_t arena_max_size, uint32_t max_seq_override)
{
	memset(&g_llm, 0, sizeof(g_llm));

	if (model_max_size < sizeof(asmbin_header_t)) {
		return -1;
	}

	const asmbin_header_t *hdr = (const asmbin_header_t *)model_base;
	if (hdr->magic != ASMBIN_MAGIC) {
		return -1;
	}
	if (hdr->version != ASMBIN_VERSION_V1 && hdr->version != ASMBIN_VERSION_V2) {
		return -2;
	}
	if (hdr->file_size < sizeof(asmbin_header_t) || hdr->file_size > model_max_size) {
		return -3;
	}
	if ((hdr->flags & (HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM)) !=
	    (HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM)) {
		return -5;
	}
	if (hdr->dim < 128U || (hdr->dim % 128U) != 0U ||
	    hdr->hidden_dim < 128U || (hdr->hidden_dim % 128U) != 0U ||
	    hdr->head_dim < 16U || (hdr->head_dim % 16U) != 0U ||
	    hdr->n_kv_heads == 0U || (hdr->n_heads % hdr->n_kv_heads) != 0U ||
	    hdr->n_layers == 0U || hdr->vocab_size == 0U) {
		return -6;
	}
	uint64_t q_dim_chk = (uint64_t)hdr->n_heads * hdr->head_dim;
	if (q_dim_chk < 128ULL || (q_dim_chk % 128ULL) != 0ULL) {
		return -6;
	}
	if (hdr->off_tokenizer >= hdr->file_size ||
	    hdr->off_embed >= hdr->file_size ||
	    hdr->off_layers >= hdr->file_size ||
	    hdr->off_final_norm + (uint64_t)hdr->dim * sizeof(float) > hdr->file_size ||
	    hdr->off_layers + (uint64_t)hdr->n_layers * hdr->layer_stride > hdr->file_size) {
		return -7;
	}

	g_llm.model_base = (const uint8_t *)model_base;
	g_llm.model_size = hdr->file_size;
	g_llm.fp16_scales = (hdr->version >= ASMBIN_VERSION_V2 ||
			     (hdr->flags & HDR_FLAG_FP16_SCALES)) ? 1U : 0U;
	g_llm.scale_shift = g_llm.fp16_scales ? 4U : 3U;

	g_llm.dim = hdr->dim;
	g_llm.hidden_dim = hdr->hidden_dim;
	g_llm.n_layers = hdr->n_layers;
	g_llm.n_heads = hdr->n_heads;
	g_llm.n_kv_heads = hdr->n_kv_heads;
	g_llm.head_dim = hdr->head_dim;
	g_llm.q_dim = g_llm.n_heads * g_llm.head_dim;
	g_llm.kv_dim = g_llm.n_kv_heads * g_llm.head_dim;
	g_llm.vocab_size = hdr->vocab_size;
	g_llm.max_seq = (max_seq_override > 0 && max_seq_override <= hdr->max_seq_len)
			? max_seq_override : hdr->max_seq_len;
	g_llm.layer_stride = hdr->layer_stride;
	g_llm.ht_mask = hdr->ht_mask;
	g_llm.eos_1 = hdr->eos_1;
	g_llm.eos_2 = hdr->eos_2;
	g_llm.rms_eps = hdr->rms_eps;
	g_llm.rope_theta = hdr->rope_theta;

	const uint8_t *tok_base = g_llm.model_base + hdr->off_tokenizer;
	const tok_header_t *tokh = (const tok_header_t *)tok_base;
	g_llm.b2t = (const uint32_t *)(tok_base + tokh->off_b2t);
	g_llm.tok_offs = (const uint32_t *)(tok_base + tokh->off_offsets);
	g_llm.tok_bytes = tok_base + tokh->off_bytes;
	g_llm.ht = (const merge_entry_t *)(tok_base + tokh->off_ht);

	g_llm.emb_ptr = g_llm.model_base + hdr->off_embed;
	g_llm.layers_ptr = g_llm.model_base + hdr->off_layers;
	g_llm.final_norm_ptr = (const float *)(g_llm.model_base + hdr->off_final_norm);

	uint64_t off = 0;
	uint8_t *ab = (uint8_t *)arena_base;

#define CARVE128(field, type, bytes) do { \
		off = align128(off); \
		g_llm.field = (type *)(ab + off); \
		off += (uint64_t)(bytes); \
	} while (0)

#define CARVE_CONTIG(field, type, bytes) do { \
		g_llm.field = (type *)(ab + off); \
		off += (uint64_t)(bytes); \
	} while (0)

	CARVE128(buf_x, float, (uint64_t)g_llm.dim * sizeof(float));
	CARVE128(buf_xb, float, (uint64_t)g_llm.dim * sizeof(float));

	/* Contiguous Q, K, V starting on 128B Apple Silicon cache-line boundary */
	CARVE128(buf_q, float, (uint64_t)g_llm.q_dim * sizeof(float));
	CARVE_CONTIG(buf_k, float, (uint64_t)g_llm.kv_dim * sizeof(float));
	CARVE_CONTIG(buf_v, float, (uint64_t)g_llm.kv_dim * sizeof(float));

	CARVE128(buf_att_out, float, (uint64_t)g_llm.q_dim * sizeof(float));
	CARVE128(buf_att_scr, float, (uint64_t)g_llm.n_heads * g_llm.max_seq * sizeof(float));

	/* Contiguous gate, up starting on 128B boundary */
	CARVE128(buf_gate, float, (uint64_t)g_llm.hidden_dim * sizeof(float));
	CARVE_CONTIG(buf_up, float, (uint64_t)g_llm.hidden_dim * sizeof(float));

	CARVE128(buf_logits, float, (uint64_t)g_llm.vocab_size * sizeof(float));
	CARVE128(buf_probs, float, (uint64_t)g_llm.vocab_size * sizeof(float));

	uint64_t max_k = g_llm.hidden_dim > g_llm.q_dim ? g_llm.hidden_dim : g_llm.q_dim;
	CARVE128(buf_xq, int8_t, max_k);
	CARVE128(buf_xs, float, (max_k / 32ULL) * sizeof(float));
	CARVE128(buf_hq, int8_t, g_llm.hidden_dim);
	CARVE128(buf_hs, float, (g_llm.hidden_dim / 32ULL) * sizeof(float));

	CARVE128(buf_inv_freq, double, (uint64_t)(g_llm.head_dim / 2U) * sizeof(double));
	CARVE128(buf_cos, float, (uint64_t)(g_llm.head_dim / 2U) * sizeof(float));
	CARVE128(buf_sin, float, (uint64_t)(g_llm.head_dim / 2U) * sizeof(float));

	CARVE128(buf_prompt, uint32_t, (uint64_t)MAX_PROMPT_TOKENS * sizeof(uint32_t));
	CARVE128(buf_gen, uint32_t, (uint64_t)MAX_GEN_TOKENS * sizeof(uint32_t));

	uint64_t kv_bytes = (uint64_t)g_llm.n_layers * g_llm.max_seq * g_llm.kv_dim * sizeof(float);
	CARVE128(buf_k_cache, float, kv_bytes);
	CARVE128(buf_v_cache, float, kv_bytes);

	uint64_t att_dim = MAX(g_llm.q_dim, g_llm.dim);
	uint64_t qkv_dim = (uint64_t)g_llm.q_dim + 2ULL * g_llm.kv_dim;
	uint64_t pf_floats = PREFILL_BATCH * ((uint64_t)g_llm.dim * 2ULL + att_dim + qkv_dim +
					      2ULL * g_llm.hidden_dim + g_llm.head_dim +
					      2ULL * (max_k / 32ULL)) +
			     (uint64_t)LLM_MAX_THREADS * g_llm.max_seq;
	uint64_t prefill_bytes = pf_floats * sizeof(float) + PREFILL_BATCH * max_k + 9ULL * 128ULL;
	if (align128(off) <= arena_max_size && prefill_bytes <= arena_max_size - align128(off)) {
		CARVE128(prefill_x, float, PREFILL_BATCH * (uint64_t)g_llm.dim * sizeof(float));
		CARVE128(prefill_xb, float, PREFILL_BATCH * att_dim * sizeof(float));
		CARVE128(prefill_qkv, float, PREFILL_BATCH * qkv_dim * sizeof(float));
		CARVE128(prefill_tmp, float, PREFILL_BATCH * (uint64_t)g_llm.dim * sizeof(float));
		CARVE128(prefill_gate, float,
			 PREFILL_BATCH * 2ULL * g_llm.hidden_dim * sizeof(float));
		CARVE128(prefill_rope, float, PREFILL_BATCH * (uint64_t)g_llm.head_dim * sizeof(float));
		CARVE128(prefill_scr, float,
			 (uint64_t)LLM_MAX_THREADS * g_llm.max_seq * sizeof(float));
		CARVE128(prefill_xq, int8_t, PREFILL_BATCH * max_k);
		/* Grouped [group][block][4] scales followed by per-token scales */
		CARVE128(prefill_xs, float, 2ULL * PREFILL_BATCH * (max_k / 32ULL) * sizeof(float));
	}

#undef CARVE128
#undef CARVE_CONTIG

	off = align128(off);
	if (off > arena_max_size) {
		return -4;
	}

	g_llm.arena_base = ab;
	g_llm.arena_size = off;

	init_rope_freqs(g_llm.buf_inv_freq, g_llm.head_dim, g_llm.rope_theta);
	g_llm.kv_pos = 0;
	g_llm.ready = true;
	return 0;
}

void llm_reset_kv(void)
{
	g_llm.kv_pos = 0;
}

struct layer_weights {
	const float *in_norm;
	const float *q_norm;
	const float *k_norm;
	const float *post_norm;
	const uint8_t *qkv;
	const uint8_t *o;
	const uint8_t *gate_up;
	const uint8_t *down;
};

static struct layer_weights get_layer_weights(uint32_t layer)
{
	const uint8_t *base = g_llm.model_base;
	uint64_t dim_stride = (uint64_t)g_llm.dim + (g_llm.dim >> g_llm.scale_shift);
	uint64_t qdim_stride = (uint64_t)g_llm.q_dim + (g_llm.q_dim >> g_llm.scale_shift);
	const float *norms = (const float *)(g_llm.layers_ptr + layer * g_llm.layer_stride);
	struct layer_weights w;

	w.in_norm = norms;
	w.q_norm = w.in_norm + g_llm.dim;
	w.k_norm = w.q_norm + g_llm.head_dim;
	w.post_norm = w.k_norm + g_llm.head_dim;
	uint64_t off = align64((const uint8_t *)(w.post_norm + g_llm.dim) - base);
	w.qkv = base + off;
	off = align64(off + (uint64_t)g_llm.q_dim * dim_stride);
	off = align64(off + (uint64_t)g_llm.kv_dim * dim_stride);
	off = align64(off + (uint64_t)g_llm.kv_dim * dim_stride);
	w.o = base + off;
	off = align64(off + (uint64_t)g_llm.dim * qdim_stride);
	w.gate_up = base + off;
	off = align64(off + (uint64_t)g_llm.hidden_dim * dim_stride);
	off = align64(off + (uint64_t)g_llm.hidden_dim * dim_stride);
	w.down = base + off;
	return w;
}

static uint8_t *g_pack_scratch;
static uint64_t g_pack_scratch_stride;

/* Repack 4 rows x k columns in-place. Reads the entire tile into a scratch
 * buffer first, then writes all interleaved quads back to the same location.
 * This avoids the overlap problem where writing quad N's output would corrupt
 * quad N+1's input data. */
static void pack_matrix_into(uint8_t *dst, const uint8_t *src, uint64_t m, uint64_t k,
			     uint32_t tid, uint32_t nt)
{
	const uint64_t stride = k + k / 16;
	const uint64_t tiles = m / 4;
	const uint64_t start = tiles * tid / nt;
	const uint64_t end = tiles * (tid + 1) / nt;
	const uint64_t quads = k / 128;
	uint8_t *base = dst + start * 4 * stride;
	src += start * 4 * stride;

	uint8_t *tmp_buf = g_pack_scratch + tid * g_pack_scratch_stride;

	for (uint64_t tile = 0; tile < end - start;
	     tile++, base += 4 * stride, src += 4 * stride) {
		uint8_t *tmp = tmp_buf;

		/* Phase 1: copy the entire 4-row tile into scratch */
		for (uint64_t row = 0; row < 4; row++) {
			memcpy(tmp + row * stride, src + row * stride, stride);
		}

		/* Phase 2: repack from scratch and write back to base */
		for (uint64_t quad = 0; quad < quads; quad++) {
			uint8_t *dst = base + quad * 544;

			for (uint64_t block = 0; block < 4; block++) {
				uint64_t col = block * 32;
				for (uint64_t half = 0; half < 2; half++, col += 16) {
					int32x4_t a = vreinterpretq_s32_u8(vld1q_u8(tmp + 0 * stride + quad * 128 + col));
					int32x4_t b = vreinterpretq_s32_u8(vld1q_u8(tmp + 1 * stride + quad * 128 + col));
					int32x4_t c = vreinterpretq_s32_u8(vld1q_u8(tmp + 2 * stride + quad * 128 + col));
					int32x4_t d = vreinterpretq_s32_u8(vld1q_u8(tmp + 3 * stride + quad * 128 + col));
					int64x2_t ab0 = vreinterpretq_s64_s32(vzip1q_s32(a, b));
					int64x2_t cd0 = vreinterpretq_s64_s32(vzip1q_s32(c, d));
					int64x2_t ab1 = vreinterpretq_s64_s32(vzip2q_s32(a, b));
					int64x2_t cd1 = vreinterpretq_s64_s32(vzip2q_s32(c, d));
					uint8_t *out = dst + block * 128 + half * 64;

					vst1q_u8(out, vreinterpretq_u8_s64(vzip1q_s64(ab0, cd0)));
					vst1q_u8(out + 16, vreinterpretq_u8_s64(vzip2q_s64(ab0, cd0)));
					vst1q_u8(out + 32, vreinterpretq_u8_s64(vzip1q_s64(ab1, cd1)));
					vst1q_u8(out + 48, vreinterpretq_u8_s64(vzip2q_s64(ab1, cd1)));
				}
			}
			for (uint64_t block = 0; block < 4; block++) {
				for (uint64_t row = 0; row < 4; row++) {
					memcpy(dst + 512 + block * 8 + row * 2,
					       tmp + row * stride + k + quad * 8 + block * 2, 2);
				}
			}
		}
	}
}

static void pack_weights_inplace(void *arg, uint32_t tid, uint32_t nt)
{
	ARG_UNUSED(arg);
	uint64_t dim = g_llm.dim;
	uint64_t hidden = g_llm.hidden_dim;
	uint64_t q_dim = g_llm.q_dim;

	for (uint32_t layer = 0; layer < g_llm.n_layers; layer++) {
		struct layer_weights w = get_layer_weights(layer);
		pack_matrix_into((uint8_t *)w.qkv, w.qkv, q_dim + 2 * g_llm.kv_dim,
				 dim, tid, nt);
		pack_matrix_into((uint8_t *)w.o, w.o, dim, q_dim, tid, nt);
		pack_matrix_into((uint8_t *)w.gate_up, w.gate_up, 2 * hidden,
				 dim, tid, nt);
		pack_matrix_into((uint8_t *)w.down, w.down, dim, hidden, tid, nt);
	}
	pack_matrix_into(g_llm.packed_emb, g_llm.emb_ptr, g_llm.vocab_size, dim,
			 tid, nt);
}

static void enable_sme_worker(void *arg, uint32_t tid, uint32_t nt)
{
	ARG_UNUSED(nt);
	bool *supported = arg;
	supported[tid] = sme_enable_arm64();
}

void llm_prepare_weights(uint64_t arena_max_size)
{
	if (!g_llm.fp16_scales) {
		return;
	}

	uint64_t max_k = MAX(g_llm.hidden_dim, MAX(g_llm.q_dim, g_llm.dim));
	uint64_t tile_bytes = align128(4ULL * (max_k + max_k / 16ULL));
	uint64_t scratch_bytes = (uint64_t)tp_get_threads() * tile_bytes;
	uint64_t off = align128(g_llm.arena_size);
	uint64_t emb_bytes = (uint64_t)g_llm.vocab_size *
			     (g_llm.dim + g_llm.dim / 16ULL);
	uint64_t emb_off = align128(off + scratch_bytes);

	if (off > arena_max_size || scratch_bytes > arena_max_size - off ||
	    emb_off > arena_max_size || emb_bytes > arena_max_size - emb_off) {
		return;
	}

	g_pack_scratch = g_llm.arena_base + off;
	g_pack_scratch_stride = tile_bytes;
	g_llm.packed_emb = g_llm.arena_base + emb_off;
	g_llm.arena_size = emb_off + emb_bytes;
	tp_run_parallel(pack_weights_inplace, NULL);
	g_llm.packed_weights = g_llm.model_base;

	if (IS_ENABLED(CONFIG_LLM_SME_PREFILL) && g_llm.prefill_x) {
		uint64_t max_k = MAX(g_llm.hidden_dim, MAX(g_llm.q_dim, g_llm.dim));
		uint64_t off = align128(g_llm.arena_size);
		uint64_t size = (max_k / 32) * sizeof(struct sme_input_block);
		if (off > arena_max_size || size > arena_max_size - off) {
			return;
		}
		bool supported[LLM_MAX_THREADS];
		tp_run_parallel(enable_sme_worker, supported);
		for (uint32_t cpu = 0; cpu < tp_get_threads(); cpu++) {
			if (!supported[cpu]) {
				return;
			}
		}
		g_llm.prefill_sme = (struct sme_input_block *)(g_llm.arena_base + off);
		g_llm.arena_size = off + size;
	}
}

static void attention_values(float *out, const float *values, const float *scores, uint32_t hd,
			     uint64_t count)
{
	if (hd == 128) {
		attention_values_128_arm64(out, values, scores, count);
		return;
	}

	memset(out, 0, (size_t)hd * sizeof(float));
	for (uint64_t t = 0; t < count; t++) {
		saxpy_f32_arm64(out, values + t * hd, hd, scores[t]);
	}
}

/* Causal attention of one query head over cached positions 0..pos */
static void attn_head(const float *q_head, uint64_t kv_off, uint64_t pos, float att_scale,
		      float *scr, float *att_head)
{
	uint32_t hd = g_llm.head_dim;
	const float *k_ptr = g_llm.buf_k_cache + kv_off;

	for (uint64_t t = 0; t <= pos; t++) {
		scr[t] = dot_f32_arm64(q_head, k_ptr, hd) * att_scale;
		k_ptr += hd;
	}
	softmax_inplace(scr, (uint32_t)(pos + 1ULL));
	attention_values(att_head, g_llm.buf_v_cache + kv_off, scr, hd, pos + 1);
}

/*
 * QK-norm, RoPE, and KV-cache store for KV heads [g0, g1) of one token and their
 * query heads; q, k, v of the token are contiguous starting at q_vec.
 */
static void prepare_qkv_groups(const struct layer_weights *w, uint64_t layer_kv_elems,
			       uint32_t pos, const float *cosines, const float *sines,
			       float *q_vec, uint32_t g0, uint32_t g1)
{
	uint32_t hd = g_llm.head_dim;
	uint32_t ratio = g_llm.n_heads / g_llm.n_kv_heads;
	float *k_vec = q_vec + g_llm.q_dim;
	float *v_vec = k_vec + g_llm.kv_dim;

	for (uint32_t h = g0 * ratio; h < g1 * ratio; h++) {
		float *q = q_vec + (size_t)h * hd;
		rmsnorm_arm64(q, q, w->q_norm, hd, g_llm.rms_eps);
	}
	for (uint32_t h = g0; h < g1; h++) {
		float *k = k_vec + (size_t)h * hd;
		rmsnorm_arm64(k, k, w->k_norm, hd, g_llm.rms_eps);
	}

	rope_apply(q_vec + (size_t)g0 * ratio * hd, cosines, sines, (g1 - g0) * ratio, hd);
	rope_apply(k_vec + (size_t)g0 * hd, cosines, sines, g1 - g0, hd);

	uint64_t stride = (uint64_t)g_llm.max_seq * hd;
	for (uint32_t h = g0; h < g1; h++) {
		uint64_t off = layer_kv_elems + h * stride + (uint64_t)pos * hd;
		memcpy(g_llm.buf_k_cache + off, k_vec + (size_t)h * hd, hd * sizeof(float));
		memcpy(g_llm.buf_v_cache + off, v_vec + (size_t)h * hd, hd * sizeof(float));
	}
}

static void prepare_qkv(const struct layer_weights *w, uint64_t layer_kv_elems,
			uint32_t pos, const float *cosines, const float *sines, float *q_vec)
{
	prepare_qkv_groups(w, layer_kv_elems, pos, cosines, sines, q_vec, 0, g_llm.n_kv_heads);
}

/* Decode state for the fused qkv and gate_up epilogues */
struct decode_layer {
	const struct layer_weights *w;
	uint64_t layer_kv_elems;
	uint32_t pos;
	float    att_scale;
};

/* After the q, k, v rows of KV groups [u0, u1) are done: norm, RoPE, cache, attention */
static void qkv_attn_epilogue(void *arg, uint64_t u0, uint64_t u1, uint32_t tid)
{
	ARG_UNUSED(tid);
	const struct decode_layer *dl = arg;
	uint32_t hd = g_llm.head_dim;
	uint32_t ratio = g_llm.n_heads / g_llm.n_kv_heads;
	uint64_t kv_head_stride = (uint64_t)g_llm.max_seq * hd;

	prepare_qkv_groups(dl->w, dl->layer_kv_elems, dl->pos, g_llm.buf_cos, g_llm.buf_sin,
			   g_llm.buf_q, (uint32_t)u0, (uint32_t)u1);
	for (uint32_t h = (uint32_t)u0 * ratio; h < (uint32_t)u1 * ratio; h++) {
		uint64_t kv_off = dl->layer_kv_elems + (uint64_t)(h / ratio) * kv_head_stride;
		attn_head(g_llm.buf_q + (size_t)h * hd, kv_off, dl->pos, dl->att_scale,
			  g_llm.buf_att_scr + (size_t)h * g_llm.max_seq,
			  g_llm.buf_att_out + (size_t)h * hd);
	}
}

/* After gate and up rows of 32-wide hidden blocks [u0, u1) are done: SiLU and quantize */
static void silu_quant_epilogue(void *arg, uint64_t u0, uint64_t u1, uint32_t tid)
{
	ARG_UNUSED(arg);
	ARG_UNUSED(tid);
	uint64_t i0 = u0 * 32ULL, n = (u1 - u0) * 32ULL;

	silu_mul(g_llm.buf_gate + i0, g_llm.buf_up + i0, (uint32_t)n);
	quantize_x_q8_0_arm64(g_llm.buf_gate + i0, g_llm.buf_hq + i0, g_llm.buf_hs + u0, n);
}

static inline void embed_token(uint32_t token, float *out)
{
	uint64_t dim = g_llm.dim;
	uint64_t stride = dim + (dim >> g_llm.scale_shift);
	dequant_row_q8_0_arm64(g_llm.emb_ptr + token * stride, out, dim, g_llm.fp16_scales);
}

#define DECODE_BLOCK_ROWS 32U

struct __aligned(128) logit_candidate {
	uint32_t index;
};

static struct logit_candidate lm_candidates[LLM_MAX_THREADS];

static inline bool better_logit(float value, uint32_t index, float best, uint32_t best_index)
{
	return value > best || (value == best && index < best_index);
}

static uint32_t max_logit_range(const float *logits, uint32_t first, uint32_t end, uint32_t best)
{
	float value = best == UINT32_MAX ? -INFINITY : logits[best];
	uint32_t i = first;
	for (; end - i >= 16U; i += 16U) {
		float32x4_t a = vld1q_f32(logits + i);
		float32x4_t b = vld1q_f32(logits + i + 4);
		float32x4_t c = vld1q_f32(logits + i + 8);
		float32x4_t d = vld1q_f32(logits + i + 12);
		float32x4_t maxima = vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d));
		if (better_logit(vmaxvq_f32(maxima), i, value, best)) {
			for (uint32_t j = i; j < i + 16U; j++) {
				if (better_logit(logits[j], j, value, best)) {
					best = j;
					value = logits[j];
				}
			}
		}
	}
	for (; i < end; i++) {
		if (better_logit(logits[i], i, value, best)) {
			best = i;
			value = logits[i];
		}
	}
	return best;
}

static void lm_head_epilogue(void *arg, uint64_t u0, uint64_t u1, uint32_t tid)
{
	const float *logits = arg;
	struct logit_candidate *slot = &lm_candidates[tid];
	slot->index = max_logit_range(logits, u0 * DECODE_BLOCK_ROWS, u1 * DECODE_BLOCK_ROWS,
				      slot->index);
}

static void residual_epilogue(void *arg, uint64_t u0, uint64_t u1, uint32_t tid)
{
	ARG_UNUSED(arg);
	ARG_UNUSED(tid);
	uint64_t r0 = DECODE_BLOCK_ROWS * u0;
	vec_add_arm64(g_llm.buf_x + r0, g_llm.buf_xb + r0, DECODE_BLOCK_ROWS * (u1 - u0));
}

static struct tp_matmul_desc residual_projection(const uint8_t *W, uint64_t K)
{
	return (struct tp_matmul_desc) {
		.W = W, .out = g_llm.buf_xb, .K = K, .units = g_llm.dim / DECODE_BLOCK_ROWS,
		.n_pieces = 1, .piece_rows = {DECODE_BLOCK_ROWS}, .epilogue = residual_epilogue,
	};
}

static inline void compute_output_logits(float *x, const float *residual, bool prof)
{
	uint32_t dim = g_llm.dim;
	uint64_t start = prof ? k_cycle_get_64() : 0;
	if (residual) {
		rmsnorm_add_arm64(x, x, g_llm.final_norm_ptr, dim, residual, g_llm.rms_eps);
	} else {
		rmsnorm_arm64(x, x, g_llm.final_norm_ptr, dim, g_llm.rms_eps);
	}
	uint64_t norm_done = prof ? k_cycle_get_64() : 0;
	float *logits = g_llm.buf_logits;
	uint32_t nt = tp_get_threads();
	uint32_t best = 0;
	uint64_t selection_start;
	if (nt > 1 && g_llm.vocab_size % DECODE_BLOCK_ROWS == 0) {
		for (uint32_t t = 0; t < nt; t++) {
			lm_candidates[t].index = UINT32_MAX;
		}
		const struct tp_matmul_desc head = {
			.W = g_llm.packed_emb, .out = logits, .K = dim,
			.units = g_llm.vocab_size / DECODE_BLOCK_ROWS, .n_pieces = 1,
			.piece_rows = {DECODE_BLOCK_ROWS},
			.epilogue = lm_head_epilogue, .epilogue_arg = logits,
		};
		tp_matmul_q8_0_fused(&head, x);
		selection_start = prof ? k_cycle_get_64() : 0;
		for (uint32_t t = 0; t < nt; t++) {
			uint32_t candidate = lm_candidates[t].index;
			if (candidate != UINT32_MAX &&
			    better_logit(logits[candidate], candidate, logits[best], best)) {
				best = candidate;
			}
		}
	} else {
		tp_matmul_q8_0(g_llm.packed_emb, x, logits, g_llm.vocab_size, dim);
		selection_start = prof ? k_cycle_get_64() : 0;
		best = llm_sample_greedy(logits, g_llm.vocab_size);
	}
	g_llm.greedy_token = best;
	if (prof) {
		g_prof.cyc_rmsnorm += norm_done - start;
		g_prof.cyc_mm_lmhead += selection_start - norm_done;
		g_prof.cyc_argmax += k_cycle_get_64() - selection_start;
		g_prof.steps++;
	}
}

static void forward_step(uint32_t token_id, uint32_t pos, bool compute_logits)
{
	const uint32_t dim = g_llm.dim;
	const uint32_t hdim = g_llm.hidden_dim;
	const uint32_t q_dim = g_llm.q_dim;
	const uint32_t kv_dim = g_llm.kv_dim;
	const uint32_t hd = g_llm.head_dim;
	const uint32_t n_heads = g_llm.n_heads;
	const uint32_t n_kv = g_llm.n_kv_heads;
	const uint32_t gqa_ratio = n_heads / n_kv;
	const float att_scale = 1.0f / sqrtf((float)hd);

	const bool prof = g_prof.enabled;
	uint64_t t0 = prof ? k_cycle_get_64() : 0;

	embed_token(token_id, g_llm.buf_x);

	compute_rope_cs(g_llm.buf_cos, g_llm.buf_sin, g_llm.buf_inv_freq, hd / 2U, pos);
	if (prof) {
		g_prof.cyc_emb_rope += (k_cycle_get_64() - t0);
	}

	for (uint32_t l = 0; l < g_llm.n_layers; l++) {
		struct layer_weights w = get_layer_weights(l);

		uint64_t ta = prof ? k_cycle_get_64() : 0;
		rmsnorm_arm64(g_llm.buf_xb, g_llm.buf_x, w.in_norm, dim, g_llm.rms_eps);
		uint64_t tb = prof ? k_cycle_get_64() : 0;

		/* Each dispatch names the following matrix so idle threads can prefetch it */
		struct decode_layer dl = {
			.w = &w,
			.layer_kv_elems = (uint64_t)l * g_llm.max_seq * kv_dim,
			.pos = pos,
			.att_scale = att_scale,
		};
		struct tp_matmul_desc qkv = {
			.W = w.qkv, .out = g_llm.buf_q, .K = dim, .units = n_kv, .n_pieces = 3,
			.piece_off = { 0, q_dim, (uint64_t)q_dim + kv_dim },
			.piece_rows = { (uint64_t)gqa_ratio * hd, hd, hd },
			.epilogue = qkv_attn_epilogue, .epilogue_arg = &dl,
		};
		tp_set_next(w.o, dim, q_dim);
		tp_matmul_q8_0_fused(&qkv, g_llm.buf_xb);
		uint64_t tc = prof ? k_cycle_get_64() : 0;

		tp_set_next(w.gate_up, hdim, dim);
		struct tp_matmul_desc o = residual_projection(w.o, q_dim);
		tp_matmul_q8_0_fused(&o, g_llm.buf_att_out);
		uint64_t tf = prof ? k_cycle_get_64() : 0;
		rmsnorm_arm64(g_llm.buf_xb, g_llm.buf_x, w.post_norm, dim, g_llm.rms_eps);
		uint64_t th = prof ? k_cycle_get_64() : 0;
		struct tp_matmul_desc gate_up = {
			.W = w.gate_up, .out = g_llm.buf_gate, .K = dim, .units = hdim / 32U,
			.n_pieces = 2, .piece_off = { 0, hdim }, .piece_rows = { 32, 32 },
			.epilogue = silu_quant_epilogue,
		};
		tp_set_next(w.down, dim, hdim);
		tp_matmul_q8_0_fused(&gate_up, g_llm.buf_xb);
		uint64_t tj = prof ? k_cycle_get_64() : 0;
		if (l + 1U < g_llm.n_layers) {
			/* The fused qkv job slices KV groups, which matches a slice of the q rows */
			tp_set_next(get_layer_weights(l + 1U).qkv, q_dim, dim);
		} else if (compute_logits) {
			tp_set_next(g_llm.packed_emb, g_llm.vocab_size, dim);
		} else {
			tp_set_next(NULL, 0, 0);
		}
		struct tp_matmul_desc down = residual_projection(w.down, hdim);
		tp_matmul_q8_0_quantized(&down, g_llm.buf_hq, g_llm.buf_hs);
		uint64_t tk = prof ? k_cycle_get_64() : 0;
		if (prof) {
			g_prof.cyc_rmsnorm += (tb - ta) + (th - tf);
			g_prof.cyc_mm_qkv += (tc - tb);
			g_prof.cyc_mm_oproj += (tf - tc);
			g_prof.cyc_mm_gate_up += (tj - th);
			g_prof.cyc_mm_down += (tk - tj);
		}
	}

	if (compute_logits) {
		tp_set_next(get_layer_weights(0).qkv, q_dim, dim);
		compute_output_logits(g_llm.buf_x, NULL, prof);
	}
	tp_set_next(NULL, 0, 0);
}

/*
 * One decode step runs with IRQs masked on CPU 0; pending interrupts (shell UART poll
 * timer, IPIs) are serviced between tokens, so a step is never split by guest work.
 */
void llm_forward(uint32_t token_id, uint32_t pos, bool compute_logits)
{
	unsigned int key = arch_irq_lock();
	forward_step(token_id, pos, compute_logits);
	arch_irq_unlock(key);
}

/* Per-layer state shared by the parallel stages of one prefill batch */
struct prefill_stage {
	const struct layer_weights *w;
	uint64_t layer_kv_elems;
	uint32_t pos;
	uint32_t count;
	uint32_t first;
	float    att_scale;
};

struct prefill_norm {
	const float *weights;
	uint32_t count;
	uint32_t first;
	bool residual;
};

static void prefill_norm_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_norm *norm = arg;
	uint32_t dim = g_llm.dim;
	uint64_t att_dim = MAX(g_llm.q_dim, dim);

	for (uint32_t t = norm->first + tid; t < norm->first + norm->count; t += nt) {
		float *x = g_llm.prefill_x + (size_t)t * dim;
		float *xb = g_llm.prefill_xb + t * att_dim;
		if (norm->residual) {
			const float *delta = g_llm.prefill_tmp + (size_t)t * dim;
			rmsnorm_add_arm64(xb, x, norm->weights, dim, delta, g_llm.rms_eps);
		} else {
			rmsnorm_arm64(xb, x, norm->weights, dim, g_llm.rms_eps);
		}
	}
}

static void prefill_qkv_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_stage *st = arg;
	uint32_t hd = g_llm.head_dim;
	uint64_t qkv_dim = (uint64_t)g_llm.q_dim + 2ULL * g_llm.kv_dim;

	for (uint32_t t = tid; t < st->count; t += nt) {
		const float *cs = g_llm.prefill_rope + (size_t)t * hd;
		prepare_qkv(st->w, st->layer_kv_elems, st->pos + t, cs, cs + hd / 2U,
			    g_llm.prefill_qkv + t * qkv_dim);
	}
}

/* Causal attention for all (token, head) pairs; KV of the whole batch is already cached */
static void prefill_attn_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_stage *st = arg;
	uint32_t hd = g_llm.head_dim;
	uint32_t n_heads = g_llm.n_heads;
	uint32_t gqa_ratio = n_heads / g_llm.n_kv_heads;
	uint64_t qkv_dim = (uint64_t)g_llm.q_dim + 2ULL * g_llm.kv_dim;
	uint64_t att_dim = MAX(g_llm.q_dim, g_llm.dim);
	uint64_t kv_head_stride = (uint64_t)g_llm.max_seq * hd;
	uint32_t items = st->count * n_heads;
	float *scr = g_llm.prefill_scr + (size_t)tid * g_llm.max_seq;

	for (uint32_t i = items * tid / nt; i < items * (tid + 1U) / nt; i++) {
		uint32_t t = st->first + i / n_heads;
		uint32_t h = i % n_heads;
		uint64_t kv_off = st->layer_kv_elems + (uint64_t)(h / gqa_ratio) * kv_head_stride;
		attn_head(g_llm.prefill_qkv + t * qkv_dim + (size_t)h * hd, kv_off, st->pos + t,
			  st->att_scale, scr, g_llm.prefill_xb + t * att_dim + (size_t)h * hd);
	}
}

static void prefill_silu_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_stage *st = arg;
	uint64_t hidden = g_llm.hidden_dim;

	for (uint32_t t = st->first + tid; t < st->first + st->count; t += nt) {
		float *g = g_llm.prefill_gate + t * 2ULL * hidden;
		silu_mul(g, g + hidden, (uint32_t)hidden);
	}
}

static void prefill_batch(const uint32_t *tokens, uint32_t count, uint32_t pos, bool last)
{
	uint32_t dim = g_llm.dim;
	uint64_t hidden = g_llm.hidden_dim;
	uint32_t q_dim = g_llm.q_dim;
	uint32_t hd = g_llm.head_dim;
	uint64_t qkv_dim = (uint64_t)q_dim + 2ULL * g_llm.kv_dim;
	uint64_t att_dim = MAX(q_dim, dim);
	float *xs = g_llm.prefill_x;
	float *xb = g_llm.prefill_xb;
	float *tmp = g_llm.prefill_tmp;

	uint64_t t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
	for (uint32_t t = 0; t < count; t++) {
		float *cosines = g_llm.prefill_rope + (size_t)t * hd;
		embed_token(tokens[t], xs + (size_t)t * dim);
		compute_rope_cs(cosines, cosines + hd / 2, g_llm.buf_inv_freq, hd / 2, pos + t);
	}
	pf_charge(PF_EMBED, t0, q0);

	/* Every projection streams its weights once and applies them to the whole batch */
	for (uint32_t l = 0; l < g_llm.n_layers; l++) {
		struct layer_weights w = get_layer_weights(l);
		struct prefill_stage st = {
			.w = &w,
			.layer_kv_elems = (uint64_t)l * g_llm.max_seq * g_llm.kv_dim,
			.pos = pos,
			.count = count,
			.att_scale = 1.0f / sqrtf((float)hd),
		};

		struct prefill_norm norm = {.weights = w.in_norm, .count = count, .residual = l != 0};
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_run_parallel(prefill_norm_work, &norm);
		pf_charge(PF_NORM, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_matmul_q8_0_batch(w.qkv, xb, att_dim, g_llm.prefill_qkv, qkv_dim, qkv_dim, dim,
				     count);
		pf_charge(PF_MM_QKV, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_run_parallel(prefill_qkv_work, &st);
		pf_charge(PF_QKV_PREP, t0, q0);
		if (l + 1U == g_llm.n_layers) {
			/* Later batches only need these tokens' cached keys and values. */
			if (!last) {
				return;
			}
			st.first = count - 1;
			st.count = 1;
		}
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_run_parallel(prefill_attn_work, &st);
		pf_charge(PF_ATTN, t0, q0);

		float *att = xb + st.first * att_dim;
		float *delta = tmp + (size_t)st.first * dim;
		float *gate = g_llm.prefill_gate + st.first * 2ULL * hidden;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_matmul_q8_0_batch(w.o, att, att_dim, delta, dim, dim, q_dim, st.count);
		pf_charge(PF_MM_O, t0, q0);
		norm.weights = w.post_norm;
		norm.residual = true;
		norm.first = st.first;
		norm.count = st.count;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_run_parallel(prefill_norm_work, &norm);
		pf_charge(PF_NORM, t0, q0);

		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_matmul_q8_0_batch(w.gate_up, att, att_dim, gate, 2ULL * hidden,
				     2ULL * hidden, dim, st.count);
		pf_charge(PF_MM_GATE_UP, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_run_parallel(prefill_silu_work, &st);
		pf_charge(PF_SILU, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_matmul_q8_0_batch(w.down, gate, 2ULL * hidden, delta, dim, dim, hidden, st.count);
		pf_charge(PF_MM_DOWN, t0, q0);
	}

	if (last) {
		size_t last_row = (size_t)(count - 1) * dim;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		compute_output_logits(xs + last_row, tmp + last_row, false);
		pf_charge(PF_LOGITS, t0, q0);
	}
}

void llm_prefill(const uint32_t *tokens, uint32_t count)
{
	uint32_t n_batches = g_llm.prefill_x ? DIV_ROUND_UP(count, PREFILL_BATCH) : count;

	while (count > 0) {
		uint32_t batch = g_llm.prefill_sme ? MIN(count, PREFILL_BATCH) :
				 DIV_ROUND_UP(count, n_batches);
		bool last = batch == count;
		if (batch == 1) {
			llm_forward(*tokens, g_llm.kv_pos, last);
		} else {
			/* Same IRQ shielding as a decode step, released between batches */
			unsigned int key = arch_irq_lock();
			prefill_batch(tokens, batch, g_llm.kv_pos, last);
			arch_irq_unlock(key);
		}
		g_llm.kv_pos += batch;
		tokens += batch;
		count -= batch;
		n_batches--;
	}
}

uint32_t llm_sample_greedy(const float *logits, uint32_t vocab_size)
{
	return max_logit_range(logits, 0, vocab_size, 0);
}

static uint64_t xorshift64(uint64_t *s)
{
	uint64_t x = *s;
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	*s = x;
	return x * 2685821657736338717ULL;
}

uint32_t llm_sample_topp(float *logits, float *probs, uint32_t vocab_size,
			 float temp, float topp, uint64_t *rng_state)
{
	if (temp <= 1e-6f) {
		return llm_sample_greedy(logits, vocab_size);
	}

	float inv_t = 1.0f / temp;
	float maxv = logits[0];
	for (uint32_t i = 1; i < vocab_size; i++) {
		if (logits[i] > maxv) {
			maxv = logits[i];
		}
	}

	float sum = 0.0f;
	for (uint32_t i = 0; i < vocab_size; i++) {
		float p = expf((logits[i] - maxv) * inv_t);
		probs[i] = p;
		sum += p;
	}

	float inv_sum = 1.0f / sum;
	float max_p = 0.0f;
	for (uint32_t i = 0; i < vocab_size; i++) {
		probs[i] *= inv_sum;
		if (probs[i] > max_p) {
			max_p = probs[i];
		}
	}

	/* Filter tail probabilities to honor top-p nucleus threshold */
	float cutoff = (topp > 0.0f && topp < 1.0f) ? (max_p * (1.0f - topp) * 0.5f) : 0.0f;
	float kept_sum = 0.0f;
	for (uint32_t i = 0; i < vocab_size; i++) {
		if (probs[i] >= cutoff) {
			kept_sum += probs[i];
		} else {
			probs[i] = 0.0f;
		}
	}

	float u = (float)((xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * kept_sum;
	float cdf = 0.0f;
	for (uint32_t i = 0; i < vocab_size; i++) {
		cdf += probs[i];
		if (u <= cdf && probs[i] > 0.0f) {
			return i;
		}
	}
	return llm_sample_greedy(logits, vocab_size);
}
