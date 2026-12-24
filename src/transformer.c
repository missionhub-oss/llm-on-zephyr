#include <arm_neon.h>
#include <math.h>
#include <string.h>
#include <zephyr/kernel.h>
#include "llm_engine.h"
#include "rknpu_runtime.h"
#include "rknpu_trace.h"
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
#include "w4.h"
#include "spec.h"
#include "exact_head.h"
#endif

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

static void silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	const float32x4_t v_one = vdupq_n_f32(1.0f);
	uint32_t i = 0;

	for (; i + 4U <= n; i += 4U) {
		float32x4_t g = vld1q_f32(gate + i);
		float32x4_t u = vld1q_f32(up + i);
		float32x4_t e = fast_expf_neon(vnegq_f32(g));
		float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, e));

		vst1q_f32(dst + i, vmulq_f32(vmulq_f32(g, sig), u));
	}
	for (; i < n; i++) {
		float g = gate[i];
		float sig = 1.0f / (1.0f + expf(-g));

		dst[i] = (g * sig) * up[i];
	}
}

static void silu_mul(float *gate, const float *up, uint32_t n)
{
	silu_mul_to(gate, gate, up, n);
}

int llm_model_init(const void *model_base, uint64_t model_max_size,
		   void *arena_base, uint64_t arena_max_size, uint32_t max_seq_override)
{
	memset(&g_llm, 0, sizeof(g_llm));
	rknpu_runtime_detach();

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

	uint64_t qkv_dim = (uint64_t)g_llm.q_dim + 2ULL * g_llm.kv_dim;
	uint64_t pf_floats = PREFILL_BATCH * ((uint64_t)g_llm.dim * 3ULL + (uint64_t)g_llm.q_dim +
					      qkv_dim + 3ULL * g_llm.hidden_dim + g_llm.head_dim +
					      2ULL * (max_k / 32ULL)) +
			     (uint64_t)LLM_MAX_THREADS * g_llm.max_seq;
	uint64_t prefill_bytes = pf_floats * sizeof(float) + PREFILL_BATCH * max_k + 11ULL * 128ULL;
	if (align128(off) <= arena_max_size && prefill_bytes <= arena_max_size - align128(off)) {
		CARVE128(prefill_x, float, PREFILL_BATCH * (uint64_t)g_llm.dim * sizeof(float));
		CARVE128(prefill_norm_buf, float,
			 PREFILL_BATCH * (uint64_t)g_llm.dim * sizeof(float));
		CARVE128(prefill_att_buf, float,
			 PREFILL_BATCH * (uint64_t)g_llm.q_dim * sizeof(float));
		CARVE128(prefill_qkv, float, PREFILL_BATCH * qkv_dim * sizeof(float));
		CARVE128(prefill_tmp, float, PREFILL_BATCH * (uint64_t)g_llm.dim * sizeof(float));
		CARVE128(prefill_gate, float,
			 PREFILL_BATCH * 2ULL * g_llm.hidden_dim * sizeof(float));
		CARVE128(prefill_silu_buf, float,
			 PREFILL_BATCH * (uint64_t)g_llm.hidden_dim * sizeof(float));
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
	g_llm.kv_base = 0;
	g_llm.kv_cap = g_llm.max_seq;
	g_llm.kv_pos = 0;
	g_llm.ready = true;
	return 0;
}

void llm_reset_kv(void)
{
	g_llm.kv_pos = 0;
#ifdef CONFIG_LLM_RKNPU
	if (g_llm.kv_base == 0U) {
		rknpu_runtime_attn_reset();
	}
#endif
}

void llm_set_kv_window(uint32_t kv_base, uint32_t kv_cap, uint32_t kv_pos)
{
	g_llm.kv_base = kv_base;
	g_llm.kv_cap = kv_cap;
	g_llm.kv_pos = kv_pos;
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

static void pack_matrix(uint8_t *packed, const uint8_t *src, uint64_t m, uint64_t k,
			uint32_t tid, uint32_t nt)
{
	const uint64_t stride = k + k / 16;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (packed == g_llm.low_weights) {
		w4_pack(packed + w4_offset(src - g_llm.model_base), src, m, k, tid, nt);
		return;
	}
#endif
	const uint64_t tiles = m / 4;
	const uint64_t start = tiles * tid / nt;
	const uint64_t end = tiles * (tid + 1) / nt;
	uint8_t *dst = packed + (src - g_llm.model_base) + start * 4 * stride;
	src += start * 4 * stride;

	for (uint64_t tile = start; tile < end; tile++, src += 4 * stride) {
		const uint8_t *rows[] = {src, src + stride, src + 2 * stride, src + 3 * stride};
		for (uint64_t quad = 0; quad < k / 128; quad++) {
			/* Eight four-row SDOT operands per block, followed by four scale vectors. */
			for (uint64_t block = 0; block < 4; block++) {
				uint64_t off = quad * 128 + block * 32;
				for (uint64_t half = 0; half < 2; half++, off += 16) {
					int32x4_t a = vreinterpretq_s32_u8(vld1q_u8(rows[0] + off));
					int32x4_t b = vreinterpretq_s32_u8(vld1q_u8(rows[1] + off));
					int32x4_t c = vreinterpretq_s32_u8(vld1q_u8(rows[2] + off));
					int32x4_t d = vreinterpretq_s32_u8(vld1q_u8(rows[3] + off));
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
				uint64_t off = k + quad * 8 + block * 2;
				for (uint64_t row = 0; row < 4; row++) {
					memcpy(dst + 512 + block * 8 + row * 2, rows[row] + off, 2);
				}
			}
			dst += 544;
		}
	}
}

static void pack_weights(void *arg, uint32_t tid, uint32_t nt)
{
	uint8_t *packed = arg;
	uint64_t dim = g_llm.dim;
	uint64_t hidden = g_llm.hidden_dim;
	uint64_t q_dim = g_llm.q_dim;

	for (uint32_t layer = 0; layer < g_llm.n_layers; layer++) {
		struct layer_weights w = get_layer_weights(layer);
		pack_matrix(packed, w.qkv, q_dim + 2 * g_llm.kv_dim, dim, tid, nt);
		pack_matrix(packed, w.o, dim, q_dim, tid, nt);
		pack_matrix(packed, w.gate_up, 2 * hidden, dim, tid, nt);
		pack_matrix(packed, w.down, dim, hidden, tid, nt);
	}
	pack_matrix(packed, g_llm.emb_ptr, g_llm.vocab_size, dim, tid, nt);
}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
void llm_pack_w4(void)
{
	if (!g_llm.w4_ready) {
#ifdef CONFIG_LLM_RKNPU
		rknpu_dense_invalidate();
#endif
		tp_run_parallel(pack_weights, g_llm.low_weights);
		g_llm.w4_ready = true;
	}
}
#endif

#ifdef CONFIG_LLM_SME_PREFILL
static void enable_sme_worker(void *arg, uint32_t tid, uint32_t nt)
{
	ARG_UNUSED(nt);
	bool *supported = arg;
	supported[tid] = sme_enable_arm64();
}
#endif

static void prepare_cpu_weights(uint64_t arena_max_size)
{
	if (!g_llm.fp16_scales || g_llm.model_size > arena_max_size - g_llm.arena_size) {
		return;
	}

	uint8_t *packed = g_llm.arena_base + g_llm.arena_size;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	uint64_t start = align128(g_llm.arena_size + g_llm.model_size);
	/* Reserve one additional row for the bounds used by the exact head. */
	uint64_t logits = align128((PREFILL_BATCH + 1ULL) * g_llm.vocab_size * sizeof(float));
	uint64_t weights = align128(g_llm.model_size / 34 * 18 + 18);

	if (start + logits <= arena_max_size && g_llm.prefill_x) {
		g_llm.verify_logits = (float *)(g_llm.arena_base + start);
		if (!IS_ENABLED(CONFIG_LLM_RKNPU) && start + logits + weights <= arena_max_size) {
			g_llm.low_weights = g_llm.arena_base + start + logits;
		}
	}
#endif
	tp_run_parallel(pack_weights, packed);
	g_llm.packed_weights = packed;
	g_llm.arena_size += g_llm.model_size;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (g_llm.verify_logits) {
		g_llm.arena_size = start + logits + (g_llm.low_weights ? weights : 0);
	}
#endif

#ifdef CONFIG_LLM_SME_PREFILL
	if (g_llm.prefill_x) {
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
#endif
}

/*
 * Reserve the NPU scratch behind the CPU weight copies. It holds the cached layer-0 Q weights
 * and, when the arena allows, the 16 MiB streaming layout of the all-layer QKV mode.
 */
static void attach_npu_scratch(uint64_t arena_max_size)
{
	if (!IS_ENABLED(CONFIG_LLM_RKNPU) || !g_llm.prefill_x) {
		return;
	}

	uint64_t q_bytes = rknpu_runtime_scratch_bytes(PREFILL_BATCH, g_llm.dim, g_llm.q_dim);
	uint64_t bytes = MAX(q_bytes, RKNPU_STREAM_SCRATCH_BYTES);
	uint64_t off = align128(g_llm.arena_size);

	if (off <= arena_max_size && bytes > arena_max_size - off) {
		bytes = q_bytes;
	}
	if (off > arena_max_size || bytes > arena_max_size - off ||
	    rknpu_runtime_attach(g_llm.arena_base + off, bytes, PREFILL_BATCH, g_llm.dim,
				 g_llm.q_dim, RKNPU_OFFLOAD_LAYER) != 0) {
		printk("[rknpu] scratch for layer %u Q projection does not fit in the arena\n",
		       RKNPU_OFFLOAD_LAYER);
		return;
	}
	g_llm.arena_size = off + bytes;

	uint32_t qkv_dim = g_llm.q_dim + 2U * g_llm.kv_dim;
	int rc = rknpu_runtime_attach_qkv(qkv_dim, g_llm.n_layers);

	if (rc != 0) {
		printk("[rknpu] no streaming scratch for all-layer QKV (%d, %llu KiB reserved), "
		       "only layer %u Q can use the NPU\n", rc, (unsigned long long)(bytes >> 10),
		       RKNPU_OFFLOAD_LAYER);
	} else {
		uint64_t start = align128(g_llm.arena_size);
		if (start <= arena_max_size) {
			uint64_t avail = arena_max_size - start;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
			uint64_t weights = align128(g_llm.model_size / 34 * 18 + 18);
			if (!g_llm.low_weights && weights <= avail) {
				g_llm.low_weights = g_llm.arena_base + start;
			}
#endif
			g_llm.arena_size = start + rknpu_runtime_cache_weights(
				g_llm.arena_base + start, avail);
		}
	}
}

void llm_prepare_weights(uint64_t arena_max_size)
{
	prepare_cpu_weights(arena_max_size);
	attach_npu_scratch(arena_max_size);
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
 * QK-norm, RoPE, and optional FP32 KV-cache store for KV heads [g0, g1) of one
 * token and their query heads; q, k, v of the token are contiguous starting at q_vec.
 */
static void prepare_qkv_groups_ex(const struct layer_weights *w, uint64_t layer_kv_elems,
				  uint32_t pos, const float *cosines, const float *sines,
				  float *q_vec, uint32_t g0, uint32_t g1, bool write_fp32_kv)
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

	if (write_fp32_kv) {
		uint64_t stride = (uint64_t)g_llm.max_seq * hd;

		for (uint32_t h = g0; h < g1; h++) {
			uint64_t off = layer_kv_elems + h * stride + (uint64_t)pos * hd;
			memcpy(g_llm.buf_k_cache + off, k_vec + (size_t)h * hd, hd * sizeof(float));
			memcpy(g_llm.buf_v_cache + off, v_vec + (size_t)h * hd, hd * sizeof(float));
		}
	}
}

static void prepare_qkv_groups(const struct layer_weights *w, uint64_t layer_kv_elems,
			       uint32_t pos, const float *cosines, const float *sines,
			       float *q_vec, uint32_t g0, uint32_t g1)
{
	prepare_qkv_groups_ex(w, layer_kv_elems, pos, cosines, sines, q_vec, g0, g1, true);
}

static void prepare_qkv(const struct layer_weights *w, uint64_t layer_kv_elems,
			uint32_t pos, const float *cosines, const float *sines, float *q_vec,
			bool write_fp32_kv)
{
	prepare_qkv_groups_ex(w, layer_kv_elems, pos, cosines, sines, q_vec, 0, g_llm.n_kv_heads,
			      write_fp32_kv);
}

/* Decode state for the fused qkv and gate_up epilogues */
struct decode_layer {
	const struct layer_weights *w;
	uint64_t layer_kv_elems;
	uint32_t kv_base;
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

	uint64_t start = rknpu_trace_start();
	prepare_qkv_groups(dl->w, dl->layer_kv_elems, dl->kv_base + dl->pos,
			   g_llm.buf_cos, g_llm.buf_sin,
			   g_llm.buf_q, (uint32_t)u0, (uint32_t)u1);
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_QKV_PREP, tid);
	start = rknpu_trace_start();
	for (uint32_t h = (uint32_t)u0 * ratio; h < (uint32_t)u1 * ratio; h++) {
		uint64_t kv_off = dl->layer_kv_elems +
				  (uint64_t)(h / ratio) * kv_head_stride +
				  (uint64_t)dl->kv_base * hd;
		attn_head(g_llm.buf_q + (size_t)h * hd, kv_off, dl->pos, dl->att_scale,
			  g_llm.buf_att_scr + (size_t)h * g_llm.max_seq,
			  g_llm.buf_att_out + (size_t)h * hd);
	}
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CPU_ATTN, tid);
}

/* After gate and up rows of 32-wide hidden blocks [u0, u1) are done: SiLU and quantize */
static void silu_quant_epilogue(void *arg, uint64_t u0, uint64_t u1, uint32_t tid)
{
	ARG_UNUSED(arg);
	ARG_UNUSED(tid);
	uint64_t i0 = u0 * 32ULL, n = (u1 - u0) * 32ULL;

	RKNPU_TRACE_CPU(OP_SWIGLU, tid,
			silu_mul(g_llm.buf_gate + i0, g_llm.buf_up + i0, (uint32_t)n));
	RKNPU_TRACE_CPU(OP_QUANT, tid,
			quantize_x_q8_0_arm64(g_llm.buf_gate + i0, g_llm.buf_hq + i0,
					       g_llm.buf_hs + u0, n));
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
	uint64_t start = rknpu_trace_start();
	slot->index = max_logit_range(logits, u0 * DECODE_BLOCK_ROWS, u1 * DECODE_BLOCK_ROWS,
				      slot->index);
	rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, tid);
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
#ifdef CONFIG_LLM_RKNPU
	if (!residual && !g_llm.need_logits && rknpu_runtime_has_lmhead_argmax()) {
		uint32_t best_tok = 0U;
		int rc = rknpu_runtime_rmsnorm_lmhead_argmax(x, g_llm.final_norm_ptr,
							     g_llm.rms_eps, &best_tok);

		if (rc == 0) {
			g_llm.greedy_token = best_tok;
			if (prof) {
				g_prof.cyc_mm_lmhead += k_cycle_get_64() - start;
				g_prof.steps++;
			}
			return;
		}
		if (rknpu_runtime_dense_error() != 0) {
			return;
		}
	}
#endif
	uint64_t trace = rknpu_trace_start();
	if (residual) {
		rmsnorm_add_arm64(x, x, g_llm.final_norm_ptr, dim, residual, g_llm.rms_eps);
	} else {
		rmsnorm_arm64(x, x, g_llm.final_norm_ptr, dim, g_llm.rms_eps);
	}
	rknpu_trace_end(trace, RKNPU_TRK_CPU, OP_RMSNORM, 1);
	uint64_t norm_done = prof ? k_cycle_get_64() : 0;
#ifdef CONFIG_LLM_RKNPU
	if (!g_llm.need_logits && rknpu_runtime_has_lmhead_argmax()) {
		uint32_t best_tok = 0U;
		int rc = rknpu_runtime_lmhead_argmax(x, 1U, dim, &best_tok);

		if (rc == 0) {
			g_llm.greedy_token = best_tok;
			if (prof) {
				g_prof.cyc_rmsnorm += norm_done - start;
				g_prof.cyc_mm_lmhead += k_cycle_get_64() - norm_done;
				g_prof.steps++;
			}
			return;
		}
		if (rknpu_runtime_dense_error() != 0) {
			return;
		}
	}
#endif
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (!rknpu_runtime_dense() && g_llm.exact_enabled && exact_head_run(x)) {
		if (prof) {
			g_prof.cyc_rmsnorm += norm_done - start;
			g_prof.cyc_mm_lmhead += k_cycle_get_64() - norm_done;
			g_prof.steps++;
		}
		return;
	}
#endif
	float *logits = g_llm.buf_logits;
	uint32_t nt = tp_get_threads();
	uint32_t best = 0;
	uint64_t selection_start;
	if (nt > 1 && g_llm.vocab_size % DECODE_BLOCK_ROWS == 0) {
		for (uint32_t t = 0; t < nt; t++) {
			lm_candidates[t].index = UINT32_MAX;
		}
		const struct tp_matmul_desc head = {
			.W = g_llm.emb_ptr, .out = logits, .K = dim,
			.units = g_llm.vocab_size / DECODE_BLOCK_ROWS, .n_pieces = 1,
			.piece_rows = {DECODE_BLOCK_ROWS},
			.epilogue = lm_head_epilogue, .epilogue_arg = logits,
		};
		tp_matmul_q8_0_fused(&head, x);
		selection_start = prof ? k_cycle_get_64() : 0;
		trace = rknpu_trace_start();
		for (uint32_t t = 0; t < nt; t++) {
			uint32_t candidate = lm_candidates[t].index;
			if (candidate != UINT32_MAX &&
			    better_logit(logits[candidate], candidate, logits[best], best)) {
				best = candidate;
			}
		}
	} else {
		tp_matmul_q8_0(g_llm.emb_ptr, x, logits, g_llm.vocab_size, dim);
		selection_start = prof ? k_cycle_get_64() : 0;
		trace = rknpu_trace_start();
		best = llm_sample_greedy(logits, g_llm.vocab_size);
	}
	rknpu_trace_end(trace, RKNPU_TRK_CPU, OP_ARGMAX, 1);
#ifdef CONFIG_LLM_RKNPU
	if (g_llm.need_logits && rknpu_runtime_dense() &&
	    (rknpu_runtime_dense_mode() == RKNPU_DENSE_W4A8_CERT ||
	     rknpu_runtime_dense_mode() == RKNPU_DENSE_W4A8_HQ) &&
	    rknpu_runtime_dense_error() == 0) {
		uint32_t cert_tok = best;

		if (rknpu_runtime_lmhead_argmax(x, 1U, dim, &cert_tok) == 0) {
			best = cert_tok;
		}
	}
#endif
	g_llm.greedy_token = best;
	if (prof) {
		g_prof.cyc_rmsnorm += norm_done - start;
		g_prof.cyc_mm_lmhead += selection_start - norm_done;
		g_prof.cyc_argmax += k_cycle_get_64() - selection_start;
		g_prof.steps++;
	}
}

#ifdef CONFIG_LLM_RKNPU
struct dense_fp16_decode_ctx {
	const struct decode_layer *dl;
	uint32_t layer;
	int err;
};

static void dense_qkv_attn_fp16_work(void *arg, uint32_t tid, uint32_t nt)
{
	struct dense_fp16_decode_ctx *ctx = arg;
	const struct decode_layer *dl = ctx->dl;
	uint32_t n_kv = g_llm.n_kv_heads;
	uint32_t g0 = (uint32_t)((uint64_t)n_kv * tid / nt);
	uint32_t g1 = (uint32_t)((uint64_t)n_kv * (tid + 1U) / nt);

	if (g0 < g1) {
		uint64_t start = rknpu_trace_start();

		prepare_qkv_groups_ex(dl->w, dl->layer_kv_elems, dl->kv_base + dl->pos,
				      g_llm.buf_cos, g_llm.buf_sin,
				      g_llm.buf_q, g0, g1, false);
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_QKV_PREP, tid);
		start = rknpu_trace_start();
		int rc = rknpu_runtime_attn_kv_append_decode_heads_range(
			ctx->layer, dl->kv_base, dl->pos, g0, g1,
			g_llm.buf_q, g_llm.buf_k, g_llm.buf_v, g_llm.buf_att_out);
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_CPU_ATTN, tid);
		if (rc != 0) {
			ctx->err = rc;
		}
	}
}

static void dense_qkv_attn_fp32_work(void *arg, uint32_t tid, uint32_t nt)
{
	struct decode_layer *dl = arg;
	uint32_t n_kv = g_llm.n_kv_heads;
	uint32_t g0 = (uint32_t)((uint64_t)n_kv * tid / nt);
	uint32_t g1 = (uint32_t)((uint64_t)n_kv * (tid + 1U) / nt);

	if (g0 < g1) {
		qkv_attn_epilogue(dl, g0, g1, tid);
	}
}

static void dense_silu_only_work(void *arg, uint32_t tid, uint32_t nt)
{
	ARG_UNUSED(arg);
	uint32_t blocks = g_llm.hidden_dim / 32U;
	uint32_t b0 = (uint32_t)((uint64_t)blocks * tid / nt);
	uint32_t b1 = (uint32_t)((uint64_t)blocks * (tid + 1U) / nt);

	if (b0 < b1) {
		uint64_t i0 = (uint64_t)b0 * 32ULL;
		uint32_t n = (b1 - b0) * 32U;

		RKNPU_TRACE_CPU(OP_SWIGLU, tid,
				silu_mul(g_llm.buf_gate + i0, g_llm.buf_up + i0, n));
	}
}
#endif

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
		rknpu_trace_layer(l);
#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_wants_f32()) {
			struct decode_layer dl = {
				.w = &w,
				.layer_kv_elems = (uint64_t)l * g_llm.max_seq * kv_dim,
				.kv_base = g_llm.kv_base,
				.pos = pos,
				.att_scale = att_scale,
			};
			uint32_t qkv_dim = q_dim + 2U * kv_dim;

			/* Fused RMSNorm + QKV projection directly from buf_x (zero buf_xb). */
			rknpu_runtime_rmsnorm_linear_f32(w.qkv, g_llm.buf_x, w.in_norm,
							 g_llm.rms_eps, g_llm.buf_q,
							 dim, qkv_dim, qkv_dim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return;
			}
			if (rknpu_runtime_attn_enabled()) {
				struct dense_fp16_decode_ctx fctx = {
					.dl = &dl,
					.layer = l,
					.err = 0,
				};

				tp_run_parallel(dense_qkv_attn_fp16_work, &fctx);
				if (fctx.err == 0) {
					rknpu_runtime_attn_kv_commit(l, dl.kv_base + pos,
								     dl.kv_base + pos + 1U);
				}
			} else {
				tp_run_parallel(dense_qkv_attn_fp32_work, &dl);
			}
			if (rknpu_runtime_dense_error() != 0) {
				return;
			}
			uint64_t tc = prof ? k_cycle_get_64() : 0;

			rknpu_runtime_linear_f32(w.o, g_llm.buf_att_out, q_dim, g_llm.buf_x,
						 1U, q_dim, dim, dim, true);
			if (rknpu_runtime_dense_error() != 0) {
				return;
			}
			uint64_t tf = prof ? k_cycle_get_64() : 0;

			if (rknpu_runtime_dense_has_ffn_layer(l)) {
				rknpu_runtime_rmsnorm_ffn(w.gate_up, w.down, g_llm.buf_x,
							  w.post_norm, g_llm.rms_eps,
							  g_llm.buf_x, dim, dim, hdim, true);
				if (rknpu_runtime_dense_error() != 0) {
					return;
				}
				uint64_t tk = prof ? k_cycle_get_64() : 0;

				if (prof) {
					g_prof.cyc_mm_qkv += (tc - ta);
					g_prof.cyc_mm_oproj += (tf - tc);
					g_prof.cyc_mm_gate_up += (tk - tf);
				}
			} else {
				rknpu_runtime_rmsnorm_linear_f32(w.gate_up, g_llm.buf_x,
								 w.post_norm, g_llm.rms_eps,
								 g_llm.buf_gate, dim, 2U * hdim,
								 2U * hdim, false);
				if (rknpu_runtime_dense_error() != 0) {
					return;
				}
				tp_run_parallel(dense_silu_only_work, NULL);
				uint64_t tj = prof ? k_cycle_get_64() : 0;

				rknpu_runtime_linear_f32(w.down, g_llm.buf_gate, hdim, g_llm.buf_x,
							 1U, hdim, dim, dim, true);
				if (rknpu_runtime_dense_error() != 0) {
					return;
				}
				uint64_t tk = prof ? k_cycle_get_64() : 0;

				if (prof) {
					g_prof.cyc_mm_qkv += (tc - ta);
					g_prof.cyc_mm_oproj += (tf - tc);
					g_prof.cyc_mm_gate_up += (tj - tf);
					g_prof.cyc_mm_down += (tk - tj);
				}
			}
			continue;
		}
#endif
		RKNPU_TRACE_CPU(OP_RMSNORM, 1,
				rmsnorm_arm64(g_llm.buf_xb, g_llm.buf_x, w.in_norm, dim, g_llm.rms_eps));
		uint64_t tb = prof ? k_cycle_get_64() : 0;

		/* Each dispatch names the following matrix so idle threads can prefetch it */
		struct decode_layer dl = {
			.w = &w,
			.layer_kv_elems = (uint64_t)l * g_llm.max_seq * kv_dim,
			.kv_base = g_llm.kv_base,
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
#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_wants_f32()) {
			rknpu_runtime_linear_f32(w.o, g_llm.buf_att_out, q_dim, g_llm.buf_x,
						 1U, q_dim, dim, dim, true);
		} else
#endif
		{
			struct tp_matmul_desc o = residual_projection(w.o, q_dim);
			tp_matmul_q8_0_fused(&o, g_llm.buf_att_out);
		}
		uint64_t tf = prof ? k_cycle_get_64() : 0;
		RKNPU_TRACE_CPU(OP_RMSNORM, 1,
				rmsnorm_arm64(g_llm.buf_xb, g_llm.buf_x, w.post_norm, dim, g_llm.rms_eps));
		uint64_t th = prof ? k_cycle_get_64() : 0;
#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_has_ffn_layer(l)) {
			rknpu_runtime_ffn(w.gate_up, w.down, g_llm.buf_xb, dim, g_llm.buf_x, dim,
					  1U, dim, hdim, true);
			uint64_t tk = prof ? k_cycle_get_64() : 0;
			if (prof) {
				g_prof.cyc_rmsnorm += (tb - ta) + (th - tf);
				g_prof.cyc_mm_qkv += (tc - tb);
				g_prof.cyc_mm_oproj += (tf - tc);
				g_prof.cyc_mm_gate_up += (tk - th);
			}
			continue;
		}
#endif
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
			tp_set_next(g_llm.emb_ptr, g_llm.vocab_size, dim);
		} else {
			tp_set_next(NULL, 0, 0);
		}
#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_wants_f32()) {
			rknpu_runtime_linear_f32(w.down, g_llm.buf_gate, hdim, g_llm.buf_x,
						 1U, hdim, dim, dim, true);
		} else
#endif
		{
			struct tp_matmul_desc down = residual_projection(w.down, hdim);
			tp_matmul_q8_0_quantized(&down, g_llm.buf_hq, g_llm.buf_hs);
		}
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
		rknpu_trace_layer(g_llm.n_layers);
		tp_set_next(get_layer_weights(0).qkv, q_dim, dim);
		compute_output_logits(g_llm.buf_x, NULL, prof);
	}
	tp_set_next(NULL, 0, 0);
}

/*
 * On HVF, keep guest timer and IPI work between decode steps.
 */
void llm_forward(uint32_t token_id, uint32_t pos, bool compute_logits)
{
	unsigned int key = IS_ENABLED(CONFIG_LLM_HVF) ? arch_irq_lock() : 0;
	rknpu_trace_step(OP_STEP_BEGIN, pos);
	forward_step(token_id, pos, compute_logits);
	rknpu_trace_step(OP_STEP_END, pos);
	if (IS_ENABLED(CONFIG_LLM_HVF)) {
		arch_irq_unlock(key);
	}
}

/* Per-layer state shared by the parallel stages of one prefill batch */
struct prefill_stage {
	const struct layer_weights *w;
	uint64_t layer_kv_elems;
	uint32_t kv_base;
	uint32_t pos;
	uint32_t count;
	uint32_t first;
	float    att_scale;
	bool     skip_fp32_kv;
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

	for (uint32_t t = norm->first + tid; t < norm->first + norm->count; t += nt) {
		float *x = g_llm.prefill_x + (size_t)t * dim;
		float *nb = g_llm.prefill_norm_buf + (size_t)t * dim;
		if (norm->residual) {
			const float *delta = g_llm.prefill_tmp + (size_t)t * dim;
			rmsnorm_add_arm64(nb, x, norm->weights, dim, delta, g_llm.rms_eps);
		} else {
			rmsnorm_arm64(nb, x, norm->weights, dim, g_llm.rms_eps);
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
		prepare_qkv(st->w, st->layer_kv_elems, st->kv_base + st->pos + t, cs, cs + hd / 2U,
			    g_llm.prefill_qkv + t * qkv_dim, !st->skip_fp32_kv);
	}
}

/* Causal attention for all (token, head) pairs; KV of the whole batch is already cached */
static void prefill_attn_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_stage *st = arg;
	uint32_t hd = g_llm.head_dim;
	uint32_t n_heads = g_llm.n_heads;
	uint32_t q_dim = g_llm.q_dim;
	uint32_t gqa_ratio = n_heads / g_llm.n_kv_heads;
	uint64_t qkv_dim = (uint64_t)q_dim + 2ULL * g_llm.kv_dim;
	uint64_t kv_head_stride = (uint64_t)g_llm.max_seq * hd;
	uint32_t items = st->count * n_heads;
	float *scr = g_llm.prefill_scr + (size_t)tid * g_llm.max_seq;

	for (uint32_t i = items * tid / nt; i < items * (tid + 1U) / nt; i++) {
		uint32_t t = st->first + i / n_heads;
		uint32_t h = i % n_heads;
		uint64_t kv_off = st->layer_kv_elems +
				  (uint64_t)(h / gqa_ratio) * kv_head_stride +
				  (uint64_t)st->kv_base * hd;
		attn_head(g_llm.prefill_qkv + t * qkv_dim + (size_t)h * hd, kv_off, st->pos + t,
			  st->att_scale, scr, g_llm.prefill_att_buf + (size_t)t * q_dim + (size_t)h * hd);
	}
}

static void prefill_silu_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct prefill_stage *st = arg;
	uint64_t hidden = g_llm.hidden_dim;

	for (uint32_t t = st->first + tid; t < st->first + st->count; t += nt) {
		const float *g = g_llm.prefill_gate + t * 2ULL * hidden;
		float *dst = g_llm.prefill_silu_buf + (size_t)t * hidden;

		silu_mul_to(dst, g, g + hidden, (uint32_t)hidden);
	}
}

/*
 * Batched QKV projection. The NPU may cover the leading weight rows: the Q rows of layer 0, or
 * all QKV rows of every layer in the all-layer mode. Uncovered rows, rejected NPU results and
 * validation references use the CPU Q8_0 kernels, which quantize norm_buf on each call.
 */
static void prefill_qkv_projection(uint32_t layer, const struct layer_weights *w,
				   const float *norm_buf, uint32_t count)
{
	uint32_t dim = g_llm.dim;
	uint32_t q_dim = g_llm.q_dim;
	uint64_t qkv_dim = (uint64_t)q_dim + 2ULL * g_llm.kv_dim;
	uint64_t dim_stride = (uint64_t)dim + (dim >> g_llm.scale_shift);
	float *out = g_llm.prefill_qkv;

	bool npu = rknpu_runtime_run(layer, w->qkv, g_llm.fp16_scales != 0U, norm_buf, dim, count);
	bool validate = npu && rknpu_runtime_validating();
	uint64_t npu_rows = npu ? MIN((uint64_t)rknpu_runtime_pending_cols(), qkv_dim) : 0U;

	if (!npu || validate) {
		tp_matmul_q8_0_batch(w->qkv, norm_buf, dim, out, qkv_dim, qkv_dim, dim, count);
	} else if (npu_rows < qkv_dim) {
		/* The Q, K and V rows are contiguous in the weight matrix */
		tp_matmul_q8_0_batch(w->qkv + npu_rows * dim_stride, norm_buf, dim, out + npu_rows,
				     qkv_dim, qkv_dim - npu_rows, dim, count);
	}

	if (npu && !rknpu_runtime_commit(out, qkv_dim, validate ? out : NULL, qkv_dim) &&
	    !validate) {
		tp_matmul_q8_0_batch(w->qkv, norm_buf, dim, out, qkv_dim, npu_rows, dim, count);
	}
}

static void prefill_batch_body(const uint32_t *tokens, uint32_t count, uint32_t pos, bool last,
			  uint32_t *predictions)
{
	uint32_t dim = g_llm.dim;
	uint64_t hidden = g_llm.hidden_dim;
	uint32_t q_dim = g_llm.q_dim;
	uint32_t hd = g_llm.head_dim;
	float *xs = g_llm.prefill_x;
	float *norm_buf = g_llm.prefill_norm_buf;
	float *att_buf = g_llm.prefill_att_buf;
	float *tmp = g_llm.prefill_tmp;

	uint64_t t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
	for (uint32_t t = 0; t < count; t++) {
		float *cosines = g_llm.prefill_rope + (size_t)t * hd;
		embed_token(tokens[t], xs + (size_t)t * dim);
		compute_rope_cs(cosines, cosines + hd / 2, g_llm.buf_inv_freq, hd / 2, pos + t);
	}
	pf_charge(PF_EMBED, t0, q0);

	/* Every projection streams its weights once and applies them to the whole batch */
#ifdef CONFIG_LLM_RKNPU
	bool use_npu_attn = rknpu_runtime_attn_enabled();
	uint64_t qkv_dim_full = (uint64_t)q_dim + 2ULL * g_llm.kv_dim;
#else
	bool use_npu_attn = false;
#endif
	for (uint32_t l = 0; l < g_llm.n_layers; l++) {
		struct layer_weights w = get_layer_weights(l);
		struct prefill_stage st = {
			.w = &w,
			.layer_kv_elems = (uint64_t)l * g_llm.max_seq * g_llm.kv_dim,
			.kv_base = g_llm.kv_base,
			.pos = pos,
			.count = count,
			.att_scale = 1.0f / sqrtf((float)hd),
			.skip_fp32_kv = use_npu_attn,
		};

		struct prefill_norm norm = {.weights = w.in_norm, .count = count, .residual = l != 0};
		rknpu_trace_layer(l);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		RKNPU_TRACE_CPU(OP_RMSNORM, count, tp_run_parallel(prefill_norm_work, &norm));
		pf_charge(PF_NORM, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		prefill_qkv_projection(l, &w, norm_buf, count);
		pf_charge(PF_MM_QKV, t0, q0);
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		{
			uint64_t qtr = rknpu_trace_start();

			tp_run_parallel(prefill_qkv_work, &st);
#ifdef CONFIG_LLM_RKNPU
			if (use_npu_attn) {
				rknpu_runtime_attn_kv_append(
					l, g_llm.kv_base + pos, count,
					g_llm.prefill_qkv + g_llm.q_dim, (uint32_t)qkv_dim_full,
					g_llm.prefill_qkv + g_llm.q_dim + g_llm.kv_dim,
					(uint32_t)qkv_dim_full);
			}
#endif
			rknpu_trace_end(qtr, RKNPU_TRK_CPU, OP_QKV_PREP, count);
		}
		pf_charge(PF_QKV_PREP, t0, q0);
		if (!predictions && l + 1U == g_llm.n_layers) {
			/* Later batches only need these tokens' cached keys and values. */
			if (!last) {
				return;
			}
			st.first = count - 1;
			st.count = 1;
		}
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
#ifdef CONFIG_LLM_RKNPU
		if (use_npu_attn) {
			uint32_t q_pos = pos + st.first;
			uint32_t q_m = st.count;
			const float *q_ptr = g_llm.prefill_qkv + (size_t)st.first * qkv_dim_full;
			float *o_ptr = att_buf + (size_t)st.first * q_dim;

			if ((uint64_t)q_m * (uint64_t)(q_pos + q_m) >= 2048ULL) {
				rknpu_runtime_attn_prefill_range(l, g_llm.kv_base, q_pos, q_m,
								 q_ptr, (uint32_t)qkv_dim_full,
								 o_ptr, q_dim);
			} else {
				RKNPU_TRACE_CPU(OP_CPU_ATTN, q_m,
						rknpu_runtime_attn_decode_batch_range(
							l, g_llm.kv_base, q_pos, q_m,
							q_ptr, (uint32_t)qkv_dim_full,
							o_ptr, q_dim));
			}
		} else
#endif
		{
			rknpu_trace_npu(OP_NPU_ATTN);
			RKNPU_TRACE_CPU(OP_CPU_ATTN, st.count, tp_run_parallel(prefill_attn_work, &st));
		}
		pf_charge(PF_ATTN, t0, q0);

		float *att = att_buf + (size_t)st.first * q_dim;
		float *norm_slice = norm_buf + (size_t)st.first * dim;
		float *delta = tmp + (size_t)st.first * dim;
		float *gate = g_llm.prefill_gate + st.first * 2ULL * hidden;
		float *silu = g_llm.prefill_silu_buf + (size_t)st.first * hidden;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		tp_matmul_q8_0_batch(w.o, att, q_dim, delta, dim, dim, q_dim, st.count);
		pf_charge(PF_MM_O, t0, q0);
		norm.weights = w.post_norm;
		norm.residual = true;
		norm.first = st.first;
		norm.count = st.count;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		RKNPU_TRACE_CPU(OP_RMSNORM, st.count, tp_run_parallel(prefill_norm_work, &norm));
		pf_charge(PF_NORM, t0, q0);

#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_has_ffn_layer_m(l, st.count)) {
			t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
			rknpu_runtime_ffn(w.gate_up, w.down, norm_slice, dim, delta, dim,
					  st.count, dim, (uint32_t)hidden, false);
			pf_charge(PF_MM_GATE_UP, t0, q0);
		} else
#endif
		{
			t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
			tp_matmul_q8_0_batch(w.gate_up, norm_slice, dim, gate, 2ULL * hidden,
					     2ULL * hidden, dim, st.count);
			pf_charge(PF_MM_GATE_UP, t0, q0);
			t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
			RKNPU_TRACE_CPU(OP_SWIGLU, st.count, tp_run_parallel(prefill_silu_work, &st));
			pf_charge(PF_SILU, t0, q0);
			t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
			tp_matmul_q8_0_batch(w.down, silu, hidden, delta, dim, dim, hidden,
					     st.count);
			pf_charge(PF_MM_DOWN, t0, q0);
		}
	}

	rknpu_trace_layer(g_llm.n_layers);
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (predictions) {
		uint32_t vocab = g_llm.vocab_size;
		uint64_t start = rknpu_trace_start();

		for (uint32_t i = 0; i < count; i++) {
			float *row = xs + (size_t)i * dim;
			rmsnorm_add_arm64(row, row, g_llm.final_norm_ptr, dim,
					  tmp + (size_t)i * dim, g_llm.rms_eps);
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_RMSNORM, count);
#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_has_lmhead_argmax()) {
			uint32_t seeds[PREFILL_BATCH];

			for (uint32_t i = 0; i + 1U < count; ++i) {
				seeds[i] = tokens[i + 1U];
			}
			seeds[count - 1U] = UINT32_MAX;
			(void)rknpu_runtime_lmhead_argmax_seeded(xs, count, dim, seeds,
								 predictions);
			return;
		}
#endif
		float *out = g_llm.verify_logits;
		tp_matmul_q8_0_batch(g_llm.emb_ptr, xs, dim, out, vocab, vocab, dim, count);
		start = rknpu_trace_start();
		for (uint32_t i = 0; i < count; i++) {
			predictions[i] = max_logit_range(out + (size_t)i * vocab, 0, vocab, UINT32_MAX);
		}
		rknpu_trace_end(start, RKNPU_TRK_CPU, OP_ARGMAX, count);
		return;
	}
#endif
	if (last) {
		size_t last_row = (size_t)(count - 1) * dim;
		t0 = pf_now(), q0 = g_pprof.cyc[PF_QUANT];
		compute_output_logits(xs + last_row, tmp + last_row, false);
		pf_charge(PF_LOGITS, t0, q0);
	}
}

static void prefill_batch(const uint32_t *tokens, uint32_t count, uint32_t pos, bool last,
			  uint32_t *predictions)
{
	rknpu_trace_step(OP_STEP_BEGIN, pos);
	prefill_batch_body(tokens, count, pos, last, predictions);
	rknpu_trace_step(OP_STEP_END, pos);
}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
bool llm_verify_batch(const uint32_t *tokens, uint32_t count, uint32_t *predictions)
{
	if ((!g_llm.verify_logits && !rknpu_runtime_has_lmhead_argmax()) ||
	    g_llm.w4_enabled || !tokens || !predictions ||
	    count < 2 || count > PREFILL_BATCH || count > g_llm.max_seq - g_llm.kv_pos) {
		return false;
	}
	prefill_batch(tokens, count, g_llm.kv_pos, true, predictions);
	if (rknpu_runtime_dense_error() != 0) {
		return false;
	}
	return true;
}
#endif

struct batch_slots_attn_ctx {
	const struct layer_weights *w;
	uint32_t layer;
	uint32_t n_slots;
	const uint32_t *kv_bases;
	const uint32_t *rel_pos;
	uint64_t layer_kv_elems;
	float att_scale;
	bool use_fp16_kv;
	int err;
};

static void batch_slots_qkv_attn_work(void *arg, uint32_t tid, uint32_t nt)
{
	struct batch_slots_attn_ctx *ctx = arg;
	uint32_t n_kv = g_llm.n_kv_heads;
	uint32_t g0 = (uint32_t)((uint64_t)n_kv * tid / nt);
	uint32_t g1 = (uint32_t)((uint64_t)n_kv * (tid + 1U) / nt);

	if (g0 >= g1) {
		return;
	}

	uint32_t hd = g_llm.head_dim;
	uint32_t q_dim = g_llm.q_dim;
	uint32_t kv_dim = g_llm.kv_dim;
	uint32_t qkv_dim = q_dim + 2U * kv_dim;
	uint32_t ratio = g_llm.n_heads / n_kv;
	uint64_t kv_head_stride = (uint64_t)g_llm.max_seq * hd;

	for (uint32_t b = 0U; b < ctx->n_slots; ++b) {
		const float *cs = g_llm.prefill_rope + (size_t)b * hd;
		float *q_vec = g_llm.prefill_qkv + (size_t)b * qkv_dim;
		float *o_vec = g_llm.prefill_att_buf + (size_t)b * q_dim;

		prepare_qkv_groups_ex(ctx->w, ctx->layer_kv_elems,
				      ctx->kv_bases[b] + ctx->rel_pos[b],
				      cs, cs + hd / 2U, q_vec, g0, g1, !ctx->use_fp16_kv);
#ifdef CONFIG_LLM_RKNPU
		if (ctx->use_fp16_kv) {
			int rc = rknpu_runtime_attn_kv_append_decode_heads_range(
				ctx->layer, ctx->kv_bases[b], ctx->rel_pos[b],
				g0, g1, q_vec, q_vec + q_dim, q_vec + q_dim + kv_dim, o_vec);
			if (rc != 0) {
				ctx->err = rc;
			}
			continue;
		}
#endif
		for (uint32_t h = g0 * ratio; h < g1 * ratio; ++h) {
			uint64_t kv_off = ctx->layer_kv_elems +
					  (uint64_t)(h / ratio) * kv_head_stride +
					  (uint64_t)ctx->kv_bases[b] * hd;
			attn_head(q_vec + (size_t)h * hd, kv_off, ctx->rel_pos[b],
				  ctx->att_scale,
				  g_llm.buf_att_scr + (size_t)h * g_llm.max_seq,
				  o_vec + (size_t)h * hd);
		}
	}
}

int llm_forward_batch_slots(const uint32_t *tokens, const uint32_t *kv_bases,
			    const uint32_t *rel_pos, uint32_t n_slots,
			    uint32_t *next_tokens_out)
{
	if (!g_llm.ready || !g_llm.prefill_x || !tokens || !kv_bases || !rel_pos ||
	    !next_tokens_out || n_slots == 0U || n_slots > PREFILL_BATCH) {
		return -EINVAL;
	}
	for (uint32_t b = 0U; b < n_slots; ++b) {
		if (kv_bases[b] >= g_llm.max_seq || rel_pos[b] >= g_llm.max_seq - kv_bases[b]) {
			return -EINVAL;
		}
	}

	uint32_t dim = g_llm.dim;
	uint32_t hdim = g_llm.hidden_dim;
	uint32_t q_dim = g_llm.q_dim;
	uint32_t kv_dim = g_llm.kv_dim;
	uint32_t qkv_dim = q_dim + 2U * kv_dim;
	uint32_t hd = g_llm.head_dim;
	float *xs = g_llm.prefill_x;
	float *norm_buf = g_llm.prefill_norm_buf;
	float *att_buf = g_llm.prefill_att_buf;
	float *tmp = g_llm.prefill_tmp;
	float att_scale = 1.0f / sqrtf((float)hd);
#ifdef CONFIG_LLM_RKNPU
	bool use_fp16_kv = rknpu_runtime_attn_enabled();
	bool dense_f32 = rknpu_runtime_dense_wants_f32();
#else
	bool use_fp16_kv = false;
	bool dense_f32 = false;
#endif

	for (uint32_t b = 0U; b < n_slots; ++b) {
		float *cs = g_llm.prefill_rope + (size_t)b * hd;
		embed_token(tokens[b], xs + (size_t)b * dim);
		compute_rope_cs(cs, cs + hd / 2U, g_llm.buf_inv_freq, hd / 2U, rel_pos[b]);
	}

	for (uint32_t l = 0U; l < g_llm.n_layers; ++l) {
		struct layer_weights w = get_layer_weights(l);
		struct prefill_norm norm = {
			.weights = w.in_norm,
			.count = n_slots,
			.first = 0U,
			.residual = (l != 0U),
		};

		rknpu_trace_layer(l);
		tp_run_parallel(prefill_norm_work, &norm);

#ifdef CONFIG_LLM_RKNPU
		if (dense_f32) {
			rknpu_runtime_linear_f32(w.qkv, norm_buf, dim, g_llm.prefill_qkv,
						 n_slots, dim, qkv_dim, qkv_dim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return rknpu_runtime_dense_error();
			}
		} else
#endif
		{
			tp_matmul_q8_0_batch(w.qkv, norm_buf, dim, g_llm.prefill_qkv,
					     qkv_dim, qkv_dim, dim, n_slots);
		}

		struct batch_slots_attn_ctx bctx = {
			.w = &w,
			.layer = l,
			.n_slots = n_slots,
			.kv_bases = kv_bases,
			.rel_pos = rel_pos,
			.layer_kv_elems = (uint64_t)l * g_llm.max_seq * kv_dim,
			.att_scale = att_scale,
			.use_fp16_kv = use_fp16_kv,
			.err = 0,
		};

		tp_run_parallel(batch_slots_qkv_attn_work, &bctx);
		if (bctx.err != 0) {
			return bctx.err;
		}
#ifdef CONFIG_LLM_RKNPU
		if (use_fp16_kv) {
			for (uint32_t b = 0U; b < n_slots; ++b) {
				rknpu_runtime_attn_kv_commit(l, kv_bases[b] + rel_pos[b],
							     kv_bases[b] + rel_pos[b] + 1U);
			}
		}
		if (dense_f32) {
			rknpu_runtime_linear_f32(w.o, att_buf, q_dim, tmp,
						 n_slots, q_dim, dim, dim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return rknpu_runtime_dense_error();
			}
		} else
#endif
		{
			tp_matmul_q8_0_batch(w.o, att_buf, q_dim, tmp, dim, dim, q_dim, n_slots);
		}

		norm.weights = w.post_norm;
		norm.residual = true;
		tp_run_parallel(prefill_norm_work, &norm);

#ifdef CONFIG_LLM_RKNPU
		if (rknpu_runtime_dense_has_ffn_layer_m(l, n_slots)) {
			rknpu_runtime_ffn(w.gate_up, w.down, norm_buf, dim, tmp, dim,
					  n_slots, dim, hdim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return rknpu_runtime_dense_error();
			}
		} else if (dense_f32) {
			struct prefill_stage st = { .first = 0U, .count = n_slots };

			rknpu_runtime_linear_f32(w.gate_up, norm_buf, dim, g_llm.prefill_gate,
						 n_slots, dim, 2U * hdim, 2U * hdim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return rknpu_runtime_dense_error();
			}
			tp_run_parallel(prefill_silu_work, &st);
			rknpu_runtime_linear_f32(w.down, g_llm.prefill_silu_buf, hdim, tmp,
						 n_slots, hdim, dim, dim, false);
			if (rknpu_runtime_dense_error() != 0) {
				return rknpu_runtime_dense_error();
			}
		} else
#endif
		{
			struct prefill_stage st = { .first = 0U, .count = n_slots };

			tp_matmul_q8_0_batch(w.gate_up, norm_buf, dim, g_llm.prefill_gate,
					     2ULL * hdim, 2ULL * hdim, dim, n_slots);
			tp_run_parallel(prefill_silu_work, &st);
			tp_matmul_q8_0_batch(w.down, g_llm.prefill_silu_buf, hdim, tmp,
					     dim, dim, hdim, n_slots);
		}
	}

	rknpu_trace_layer(g_llm.n_layers);
	for (uint32_t b = 0U; b < n_slots; ++b) {
		float *row = xs + (size_t)b * dim;
		rmsnorm_add_arm64(row, row, g_llm.final_norm_ptr, dim,
				  tmp + (size_t)b * dim, g_llm.rms_eps);
	}

#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_has_lmhead_argmax()) {
		int rc = rknpu_runtime_lmhead_argmax(xs, n_slots, dim, next_tokens_out);

		if (rc != 0) {
			return rc;
		}
		return 0;
	}
#endif
	for (uint32_t b = 0U; b < n_slots; ++b) {
		tp_matmul_q8_0(g_llm.emb_ptr, xs + (size_t)b * dim, g_llm.buf_logits,
			       g_llm.vocab_size, dim);
		next_tokens_out[b] = llm_sample_greedy(g_llm.buf_logits, g_llm.vocab_size);
	}
	return 0;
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
			unsigned int key = IS_ENABLED(CONFIG_LLM_HVF) ? arch_irq_lock() : 0;
			prefill_batch(tokens, batch, g_llm.kv_pos, last, NULL);
			if (IS_ENABLED(CONFIG_LLM_HVF)) {
				arch_irq_unlock(key);
			}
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
