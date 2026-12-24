#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/poweroff.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_engine.h"
#include "llm_sessions.h"
#ifdef CONFIG_LLM_SELFTEST
#include "zllm_selftest.h"
#endif
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
#include "spec.h"
#include "exact_head.h"
#endif
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_attn.h"
#include "rknpu_dense.h"
#include "rknpu_device.h"
#include "rknpu_dpu_dequant.h"
#include "rknpu_int8.h"
#include "rknpu_trace.h"
#include "rknpu_matmul.h"
#include "rknpu_runtime.h"
#include "rknpu_w4a8.h"
#endif
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif

static bool g_think_mode = false;
static uint32_t g_max_gen = 0; /* 0 = unlimited until natural EOS, clamped to remaining KV */
static float g_temp = 0.0f;
static uint64_t g_rng = 42ULL;

static char g_b64_scratch[4096];
static char g_prompt_buf[8192];
static size_t g_prompt_buf_len;

static int b64_val(unsigned char c)
{
	if (c >= 'A' && c <= 'Z') {
		return (int)(c - 'A');
	}
	if (c >= 'a' && c <= 'z') {
		return (int)(c - 'a') + 26;
	}
	if (c >= '0' && c <= '9') {
		return (int)(c - '0') + 52;
	}
	if (c == '+' || c == '-') {
		return 62;
	}
	if (c == '/' || c == '_') {
		return 63;
	}
	return -1;
}

static int base64_decode(const char *in, size_t in_len, char *out, size_t out_cap,
			 size_t *out_len)
{
	if (!in || !out || out_cap == 0U || !out_len) {
		return -EINVAL;
	}
	uint32_t acc = 0U;
	uint32_t bits = 0U;
	size_t w = 0U;
	bool saw_pad = false;

	for (size_t i = 0U; i < in_len; ++i) {
		unsigned char c = (unsigned char)in[i];

		if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
			continue;
		}
		if (c == '=') {
			saw_pad = true;
			continue;
		}
		if (saw_pad) {
			return -EINVAL;
		}
		int v = b64_val(c);

		if (v < 0) {
			return -EINVAL;
		}
		acc = (acc << 6) | (uint32_t)v;
		bits += 6U;
		if (bits >= 8U) {
			bits -= 8U;
			if (w + 1U >= out_cap) {
				return -ENOSPC;
			}
			out[w++] = (char)((acc >> bits) & 0xffU);
		}
	}
	out[w] = '\0';
	*out_len = w;
	return 0;
}

static inline double cycles_to_ms(uint64_t cyc)
{
	uint64_t freq = sys_clock_hw_cycles_per_sec();
	return (double)cyc * 1000.0 / (double)freq;
}

static void print_token(uint32_t tok, bool flush)
{
	uint32_t len = 0;
	const uint8_t *bytes = tok_get_bytes(tok, &len);
	for (uint32_t i = 0; i < len; i++) {
		putchar((int)bytes[i]);
	}
	if (flush) {
		fflush(stdout);
	}
}

static inline int dense_error(void)
{
#ifdef CONFIG_LLM_RKNPU
	return rknpu_runtime_dense_error();
#else
	return 0;
#endif
}

static int abort_inference(int err)
{
	g_prof.enabled = false;
	g_pprof.enabled = false;
	g_llm.need_logits = false;
	tp_leave_active();
	llm_sessions_leave_full_ctx();
	printf("[rknpu] dense inference failed (%d), discarded output and cleared KV\n", err);
	return err;
}

static int run_generation_ex(const char *prompt, uint32_t max_tokens, bool raw_mode,
			     bool think_mode, bool reset_kv, bool print_tokens,
			     bool stream_output, bool stream_markers, bool full_ctx)
{
	if (!g_llm.ready) {
		printf("[llm] model not initialized\n");
		return -ENODEV;
	}
	if (full_ctx) {
		llm_sessions_enter_full_ctx();
	}
	uint32_t kv_cap = full_ctx ? g_llm.max_seq
				   : (g_llm.kv_cap ? g_llm.kv_cap : g_llm.max_seq);

	uint32_t n_prompt = tok_build_chat_prompt(prompt, g_llm.buf_prompt,
						  MAX_PROMPT_TOKENS, raw_mode, think_mode);

	if (!n_prompt || n_prompt + 2U >= kv_cap) {
		printf("[llm] prompt (%u tok) does not fit in context (%u)\n", n_prompt, kv_cap);
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return -EINVAL;
	}
	if (reset_kv && !full_ctx) {
		llm_sessions_reset_active();
	}
	if (g_llm.kv_pos > 0U && g_llm.kv_pos + n_prompt + 16U > kv_cap) {
		printf("[llm] context full (%u/%u), resetting active slot KV-cache\n",
		       g_llm.kv_pos, kv_cap);
		llm_sessions_reset_active();
	}

	uint32_t avail = (kv_cap > g_llm.kv_pos + n_prompt + 1U)
			 ? (kv_cap - g_llm.kv_pos - n_prompt - 1U) : 0U;
	if (avail == 0U) {
		printf("[llm] no KV space left for generation (%u/%u)\n",
		       g_llm.kv_pos + n_prompt, kv_cap);
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return -EINVAL;
	}

	uint32_t eff_max = (max_tokens == 0U || max_tokens > avail) ? avail : max_tokens;

	if (eff_max > MAX_GEN_TOKENS) {
		eff_max = MAX_GEN_TOKENS;
	}

	if (print_tokens) {
		printf("PROMPT_TOKENS:");
		for (uint32_t i = 0; i < n_prompt; i++) {
			printf(" %u", g_llm.buf_prompt[i]);
		}
		printf("\n");
	}

	tp_enter_active();
	g_llm.need_logits = (g_temp > 1e-6f);

	uint64_t t_pre0 = k_cycle_get_64();
	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();
	int err = dense_error();
	if (err) {
		if (full_ctx) {
			llm_sessions_leave_full_ctx();
		}
		return abort_inference(err);
	}

	if (stream_markers) {
		printf("[STREAM_START]\n");
		fflush(stdout);
	}

	uint32_t n_gen = 0;
	uint32_t dec_steps = 0;
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	struct spec_stats stats = {0};
	bool verify = g_llm.spec_enabled && g_temp <= 1e-6f && full_ctx;
#endif
	bool last_unfed = false;
	const char *stop_reason = "max_tokens";
	uint32_t next_tok = (g_temp <= 1e-6f)
			    ? g_llm.greedy_token
			    : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
					      g_llm.vocab_size, g_temp, 0.95f, &g_rng);

	uint64_t t_dec0 = k_cycle_get_64();
	while (n_gen < eff_max && g_llm.kv_pos < kv_cap - 1U) {
		if (next_tok == g_llm.eos_1 || next_tok == g_llm.eos_2) {
			stop_reason = "eos";
			break;
		}
		g_llm.buf_gen[n_gen++] = next_tok;
		if (stream_output) {
			print_token(next_tok, true);
		}

		if (n_gen >= eff_max) {
			last_unfed = true;
			stop_reason = (max_tokens == 0U) ? "kv_limit" : "max_tokens";
			break;
		}
		if (g_llm.kv_pos >= kv_cap - 1U) {
			stop_reason = "kv_limit";
			break;
		}
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
		if (verify) {
			uint32_t steps = spec_step(n_prompt, n_gen, eff_max, &stats);
			err = dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return abort_inference(err);
			}
			if (stream_output) {
				for (uint32_t i = 0; i + 1 < steps; i++) {
					print_token(g_llm.buf_gen[n_gen + i], true);
				}
			}
			n_gen += steps - 1;
			dec_steps += steps;
			next_tok = g_llm.greedy_token;
			continue;
		}
#endif
		llm_forward(next_tok, g_llm.kv_pos, true);
		err = dense_error();
		if (err) {
			if (full_ctx) {
				llm_sessions_leave_full_ctx();
			}
			return abort_inference(err);
		}
		g_llm.kv_pos++;
		dec_steps++;
		next_tok = (g_temp <= 1e-6f)
			   ? g_llm.greedy_token
			   : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
					     g_llm.vocab_size, g_temp, 0.95f, &g_rng);
	}
	uint64_t t_dec1 = k_cycle_get_64();

	/* Close assistant turn in KV-cache matching upstream 01-qwen3-inference/main.asm */
	if (!raw_mode) {
		if (last_unfed && g_llm.kv_pos < kv_cap) {
			llm_forward(next_tok, g_llm.kv_pos, false);
			err = dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return abort_inference(err);
			}
			g_llm.kv_pos++;
		}
		if (g_llm.kv_pos + 2U < kv_cap) {
			llm_forward(TOK_IM_END, g_llm.kv_pos, false);
			err = dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return abort_inference(err);
			}
			g_llm.kv_pos++;
			llm_forward(TOK_NL, g_llm.kv_pos, false);
			err = dense_error();
			if (err) {
				if (full_ctx) {
					llm_sessions_leave_full_ctx();
				}
				return abort_inference(err);
			}
			g_llm.kv_pos++;
		}
	}

	g_llm.need_logits = false;
	tp_leave_active();

	if (!stream_output) {
		for (uint32_t i = 0; i < n_gen; i++) {
			print_token(g_llm.buf_gen[i], false);
		}
	}
	if (stream_markers) {
		printf("\n[STREAM_END]\n");
		fflush(stdout);
	} else {
		printf("\n");
	}

	uint32_t kv_used = g_llm.kv_pos;

	if (full_ctx) {
		llm_sessions_leave_full_ctx();
	} else {
		llm_sessions_note_turn(n_gen);
	}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (verify) {
		spec_print(&stats);
	}
	if (g_llm.exact_enabled) {
		exact_head_stats();
	}
#endif
	if (print_tokens) {
		printf("GEN_TOKENS:");
		for (uint32_t i = 0; i < n_gen; i++) {
			printf(" %u", g_llm.buf_gen[i]);
		}
		printf("\n");
	}

	double pre_ms = cycles_to_ms(t_pre1 - t_pre0);
	double dec_ms = cycles_to_ms(t_dec1 - t_dec0);
	double pre_tps = pre_ms > 0.0 ? ((double)n_prompt * 1000.0 / pre_ms) : 0.0;
	double dec_tps = (dec_ms > 0.0 && dec_steps > 0)
			 ? ((double)dec_steps * 1000.0 / dec_ms) : 0.0;

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH) || print_tokens || stream_markers) {
		printf("[stats] threads=%u prompt=%u tok (%.2f ms, %.2f tok/s) | "
		       "decode=%u tok (%u steps, %.2f ms, %.2f tok/s) | kv=%u/%u | stop=%s\n",
		       tp_get_threads(), n_prompt, pre_ms, pre_tps,
		       n_gen, dec_steps, dec_ms, dec_tps, kv_used, kv_cap, stop_reason);
	} else {
		printf("\n[ Prompt: %.1f t/s | Generation: %.1f t/s | %u tok, stop=%s ]\n",
		       pre_tps, dec_tps, n_gen, stop_reason);
	}
	return 0;
}

static int run_generation(const char *prompt, uint32_t max_tokens, bool raw_mode,
			  bool think_mode, bool reset_kv, bool print_tokens,
			  bool stream_output)
{
	return run_generation_ex(prompt, max_tokens, raw_mode, think_mode, reset_kv,
				 print_tokens, stream_output, false, print_tokens);
}

static void print_profile(void)
{
	if (g_prof.steps == 0) {
		return;
	}
	double n = (double)g_prof.steps;
	double ms_emb  = cycles_to_ms(g_prof.cyc_emb_rope) / n;
	double ms_rms  = cycles_to_ms(g_prof.cyc_rmsnorm) / n;
	double ms_qkv  = cycles_to_ms(g_prof.cyc_mm_qkv) / n;
	double ms_op   = cycles_to_ms(g_prof.cyc_mm_oproj) / n;
	double ms_gu   = cycles_to_ms(g_prof.cyc_mm_gate_up) / n;
	double ms_sa   = cycles_to_ms(g_prof.cyc_silu_add) / n;
	double ms_dn   = cycles_to_ms(g_prof.cyc_mm_down) / n;
	double ms_lm   = cycles_to_ms(g_prof.cyc_mm_lmhead) / n;
	double ms_arg  = cycles_to_ms(g_prof.cyc_argmax) / n;
	double tot = ms_emb + ms_rms + ms_qkv + ms_op + ms_gu + ms_sa + ms_dn + ms_lm + ms_arg;

	double ms_q   = cycles_to_ms(g_prof.cyc_tp_quant) / n;
	double ms_sev = cycles_to_ms(g_prof.cyc_tp_sev) / n;
	double ms_c0  = cycles_to_ms(g_prof.cyc_tp_cpu0) / n;
	double ms_wt  = cycles_to_ms(g_prof.cyc_tp_wait) / n;

	printf("\n--- PER-TOKEN DECODE PROFILE (avg over %llu steps, total=%.3f ms = %.1f tok/s) ---\n",
	       (unsigned long long)g_prof.steps, tot, tot > 0.0 ? 1000.0 / tot : 0.0);
	/* qkv carries QK-norm, RoPE, KV store and attention; gate_up carries SiLU + quantize */
	printf("  mm_qkv+attn : %6.3f ms (%5.1f%%)\n", ms_qkv,  100.0 * ms_qkv / tot);
	printf("  mm_oproj    : %6.3f ms (%5.1f%%)\n", ms_op,   100.0 * ms_op / tot);
	printf("  mm_gate_up+silu: %6.3f ms (%5.1f%%)\n", ms_gu, 100.0 * ms_gu / tot);
	printf("  mm_down     : %6.3f ms (%5.1f%%)\n", ms_dn,   100.0 * ms_dn / tot);
	printf("  mm_lmhead   : %6.3f ms (%5.1f%%)\n", ms_lm,   100.0 * ms_lm / tot);
	printf("  rmsnorm     : %6.3f ms (%5.1f%%)\n", ms_rms,  100.0 * ms_rms / tot);
	printf("  residual add: %6.3f ms (%5.1f%%)\n", ms_sa,   100.0 * ms_sa / tot);
	printf("  argmax      : %6.3f ms (%5.1f%%)\n", ms_arg,  100.0 * ms_arg / tot);
	printf("  emb+rope_cs : %6.3f ms (%5.1f%%)\n", ms_emb,  100.0 * ms_emb / tot);
	printf("  [tp breakdown] quant=%.3f ms | sev=%.3f ms | cpu0=%.3f ms | wait=%.3f ms (calls/tok=%.0f)\n",
	       ms_q, ms_sev, ms_c0, ms_wt, (double)g_prof.tp_calls / n);
}

static void print_prefill_profile(double total_ms)
{
	static const char *const names[PF_STAGES] = {
		"pf.embed", "pf.rmsnorm", "pf.quant", "pf.mm_qkv", "pf.qkv_prep", "pf.attention",
		"pf.mm_oproj", "pf.mm_gate_up", "pf.silu", "pf.mm_down", "pf.logits",
	};
	double sum = 0.0;

	printf("\n--- PREFILL PROFILE (%.3f ms, %llu dispatches) ---\n", total_ms,
	       (unsigned long long)g_pprof.dispatches);
	for (uint32_t s = 0; s < PF_STAGES; s++) {
		double ms = cycles_to_ms(g_pprof.cyc[s]);
		sum += ms;
		printf("  %-14s: %7.3f ms (%5.1f%%)\n", names[s], ms, 100.0 * ms / total_ms);
	}
	printf("  pf.other      : %7.3f ms\n", total_ms - sum);
	printf("  pf.matmul busy per thread:");
	for (uint32_t t = 0; t < tp_get_threads(); t++) {
		printf(" t%u=%.3f", t, cycles_to_ms(g_pprof.mm_busy[t]));
	}
	printf(" ms\n");
}

/* Pure throughput benchmark matching llama-bench -p N -n M (supports M=0 for prefill-only). */
static int run_pp34_tg64_bench(uint32_t n_prompt, uint32_t n_gen_steps, bool do_profile)
{
	if (!g_llm.ready || n_prompt == 0U || n_prompt > MAX_PROMPT_TOKENS ||
	    g_llm.max_seq < n_prompt + n_gen_steps) {
		printf("[llm] benchmark requires a loaded model and %u context tokens\n",
		       n_prompt + n_gen_steps);
		return -EINVAL;
	}
	llm_sessions_enter_full_ctx();
	for (uint32_t i = 0; i < n_prompt; i++) {
		g_llm.buf_prompt[i] = 1000U + i;
	}

	tp_enter_active();
	g_llm.need_logits = false;

	g_prof.enabled = false;
	if (do_profile) {
		memset(&g_pprof, 0, sizeof(g_pprof));
		g_pprof.enabled = true;
	}
	uint64_t t_pre0 = k_cycle_get_64();
	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();
	g_pprof.enabled = false;
	int err = dense_error();
	if (err) {
		return abort_inference(err);
	}

	uint32_t tok = g_llm.greedy_token;
	uint64_t t_dec0 = t_pre1;
	uint64_t t_dec1 = t_pre1;

	if (n_gen_steps > 0U) {
		if (do_profile) {
			memset(&g_prof, 0, sizeof(g_prof));
			g_prof.enabled = true;
		}
		t_dec0 = k_cycle_get_64();
		for (uint32_t i = 0; i < n_gen_steps; i++) {
			llm_forward(tok, g_llm.kv_pos, true);
			err = dense_error();
			if (err) {
				return abort_inference(err);
			}
			g_llm.kv_pos++;
			tok = g_llm.greedy_token;
		}
		t_dec1 = k_cycle_get_64();
		g_prof.enabled = false;
	}

	tp_leave_active();
	llm_sessions_leave_full_ctx();

	double pre_ms = cycles_to_ms(t_pre1 - t_pre0);

	if (n_gen_steps == 0U) {
		printf("[bench pp%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | first_token=%u\n",
		       n_prompt, tp_get_threads(),
		       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms, tok);
		if (do_profile) {
			print_prefill_profile(pre_ms);
		}
		return 0;
	}

	double dec_ms = cycles_to_ms(t_dec1 - t_dec0);
	printf("[bench pp%u/tg%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | "
	       "tg%u: %7.2f tok/s (%.2f ms)\n",
	       n_prompt, n_gen_steps, tp_get_threads(),
	       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms,
	       n_gen_steps, (double)n_gen_steps * 1000.0 / dec_ms, dec_ms);
	if (do_profile) {
		printf("[profile] prefill+decode=%.2f ms, final token=%u\n",
		       cycles_to_ms(t_dec1 - t_pre0), tok);
		print_prefill_profile(pre_ms);
		print_profile();
	}
	return 0;
}

static bool g_tp_started = false;

static int llm_start_engine(const char *loaded_size)
{
	const void *model_ptr = (const void *)(uintptr_t)CONFIG_LLM_MODEL_PHYS_ADDR;
	void *arena_ptr = (void *)(uintptr_t)CONFIG_LLM_ARENA_PHYS_ADDR;

	uint64_t t0 = k_cycle_get_64();

	if (IS_ENABLED(CONFIG_LLM_RK3588)) {
		const asmbin_header_t *hdr = model_ptr;
		int err = 0;
		uint64_t bytes = hdr->file_size;

		if (loaded_size) {
			bytes = shell_strtoull(loaded_size, 0, &err);
		}

		if (err || hdr->magic != ASMBIN_MAGIC || hdr->version != ASMBIN_VERSION_V2 ||
		    bytes != hdr->file_size || bytes < sizeof(*hdr) ||
		    bytes > CONFIG_LLM_MODEL_MAX_SIZE) {
			printf("[err] invalid .asmbin v2 header or loaded length\n");
			return -EINVAL;
		}
		printf("[model] address=%p format=v%u length=%llu bytes\n", model_ptr,
		       hdr->version, (unsigned long long)bytes);
	}

	int rc = llm_model_init(model_ptr, CONFIG_LLM_MODEL_MAX_SIZE,
				arena_ptr, CONFIG_LLM_ARENA_MAX_SIZE,
				CONFIG_LLM_DEFAULT_CTX);
	if (rc != 0) {
		printf("[err] llm_model_init failed: rc=%d (model_ptr=%p)\n", rc, model_ptr);
		return rc;
	}
	llm_sessions_init();

	if (!g_tp_started) {
		rc = tp_init(arch_num_cpus());
		if (rc) {
			g_llm.ready = false;
			printf("[err] worker setup failed: %d\n", rc);
			return rc;
		}
		g_tp_started = true;
	}

	uint32_t saved_threads = tp_get_threads();
	tp_set_threads(arch_num_cpus());
	llm_prepare_weights(CONFIG_LLM_ARENA_MAX_SIZE);
	tp_set_threads(saved_threads);

	if (IS_ENABLED(CONFIG_LLM_HVF) && !g_llm.packed_weights) {
		/* Warm host stage-2 mappings before the first inference. */
		const volatile uint8_t *mp = g_llm.model_base;
		for (uint64_t off = 0; off < g_llm.model_size; off += 4096ULL) {
			(void)mp[off];
		}
	}
	uint64_t t1 = k_cycle_get_64();

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		printf("[model] Qwen3-0.6B v%u loaded in %.2f ms | "
		       "weights=%.2f MiB | arena=%.2f MiB (ctx=%u) | threads=%u\n",
		       g_llm.fp16_scales ? 2U : 1U,
		       cycles_to_ms(t1 - t0),
		       (double)g_llm.model_size / (1024.0 * 1024.0),
		       (double)g_llm.arena_size / (1024.0 * 1024.0),
		       g_llm.max_seq,
		       tp_get_threads());
	} else {
		printf("model   : Qwen3-0.6B-Q8_0 (%.1f ms, packing=%s)\n",
		       cycles_to_ms(t1 - t0), g_llm.packed_weights ? "on" : "off");
	}
	return 0;
}

static uint32_t parse_threads(const char *arg)
{
	int err = 0;
	unsigned long n = shell_strtoul(arg, 10, &err);

	if (err || n == 0 || n > arch_num_cpus()) {
		printf("[llm] invalid thread count: %s\n", arg);
		return 0;
	}
	return n;
}

static int cmd_start(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	uint32_t req_threads = argc >= 2 ? parse_threads(argv[1]) : arch_num_cpus();

	if (!req_threads) {
		return -EINVAL;
	}
	int rc = llm_start_engine(argc >= 3 ? argv[2] : NULL);

	if (rc == 0) {
		tp_set_threads(req_threads);
		printf("ready   : %u cores (%s)\n", tp_get_threads(),
		       g_llm.prefill_sme ? "NEON SDOT + SME2" : "NEON SDOT");
	}
	return rc;
}

static int cmd_info(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	uint64_t isar0 = 0;
	__asm__ volatile("mrs %0, id_aa64isar0_el1" : "=r"(isar0));
	uint32_t dp = (uint32_t)((isar0 >> 44) & 0xFU);

	if (!g_llm.ready) {
		printf("Zephyr ARM64 LLM Engine (model not loaded)\n");
		return 0;
	}
	printf("Zephyr ARM64 LLM Engine (Qwen3-0.6B .asmbin v%u)\n",
	       g_llm.fp16_scales ? 2U : 1U);
	printf("  CPUs configured : %u (active threads=%u), timer=%u Hz, DotProd=%u\n",
	       arch_num_cpus(), tp_get_threads(),
	       sys_clock_hw_cycles_per_sec(), dp);
#ifdef CONFIG_LLM_RK3588
	if (llm_rk3588_get_vm2_sim()) {
		printf("  Active CPUs     : %d(A55, vm2_sim, curr_cpu=%d)\n",
		       llm_rk3588_cpu(LLM_RK3588_VM2_A55_SLOT), arch_curr_cpu()->id);
	} else {
		printf("  Active CPUs     :");
		for (uint32_t slot = 0; slot < tp_get_threads(); ++slot) {
			printf(" %d(%s)", llm_rk3588_cpu(slot),
			       slot < LLM_RK3588_A76_COUNT ? "A76" : "A55");
		}
		printf(" (curr_cpu=%d)\n", arch_curr_cpu()->id);
	}
#endif
	printf("  Model           : %p (%.2f MiB), dim=%u, hidden=%u, layers=%u, heads=%u/%u\n",
	       (const void *)g_llm.model_base,
	       (double)g_llm.model_size / (1024.0 * 1024.0),
	       g_llm.dim, g_llm.hidden_dim, g_llm.n_layers,
	       g_llm.n_heads, g_llm.n_kv_heads);
	printf("  Arena           : %p (%.2f MiB), kv=%u/%u, think=%d\n",
	       (void *)g_llm.arena_base,
	       (double)g_llm.arena_size / (1024.0 * 1024.0),
	       g_llm.kv_pos, g_llm.max_seq, g_think_mode ? 1 : 0);
	return 0;
}

static int cmd_threads(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc >= 2) {
		if (!g_llm.ready) {
			printf("[llm] model not initialized\n");
			return -ENODEV;
		}
		uint32_t n = parse_threads(argv[1]);

		if (!n) {
			return -EINVAL;
		}
		tp_set_threads(n);
	}
	printf("Active inference threads: %u / %u\n", tp_get_threads(), arch_num_cpus());
	return 0;
}

static int cmd_clear(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	llm_sessions_reset_active();
	printf("KV-cache cleared (slot %u).\n", llm_sessions_active());
	return 0;
}

static int cmd_maxgen(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v > MAX_GEN_TOKENS) {
			printf("[llm] invalid maxgen (expected 0 or 1..%u)\n", MAX_GEN_TOKENS);
			return -EINVAL;
		}
		g_max_gen = (uint32_t)v;
	}
	printf("[llm] maxgen=%u (%s)\n", g_max_gen,
	       g_max_gen == 0U ? "unlimited until EOS, auto-clamped to KV" : "fixed limit");
	return 0;
}

static int cmd_chat_b64(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || !argv[1][0]) {
		printf("Usage: zllm chat_b64 <base64_utf8>\n");
		return -EINVAL;
	}
	size_t dec_len = 0U;
	int rc = base64_decode(argv[1], strlen(argv[1]), g_b64_scratch,
			       sizeof(g_b64_scratch), &dec_len);

	if (rc != 0 || dec_len == 0U) {
		printf("[llm] invalid base64 payload (%d)\n", rc);
		return rc ? rc : -EINVAL;
	}
	return run_generation_ex(g_b64_scratch, g_max_gen, false, g_think_mode,
				 false, false, true, true, false);
}

static int cmd_bench_b64(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 3 || !argv[2][0]) {
		printf("Usage: zllm bench_b64 <max_tok> <base64_utf8>\n");
		return -EINVAL;
	}
	int err = 0;
	unsigned long max_tok = shell_strtoul(argv[1], 10, &err);

	if (err || max_tok > MAX_GEN_TOKENS) {
		printf("[llm] invalid generation length\n");
		return -EINVAL;
	}
	size_t dec_len = 0U;
	int rc = base64_decode(argv[2], strlen(argv[2]), g_b64_scratch,
			       sizeof(g_b64_scratch), &dec_len);

	if (rc != 0 || dec_len == 0U) {
		printf("[llm] invalid base64 payload (%d)\n", rc);
		return rc ? rc : -EINVAL;
	}
	return run_generation_ex(g_b64_scratch, (uint32_t)max_tok, false, false,
				 true, false, true, true, true);
}

static int cmd_buf(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2) {
		printf("Usage: zllm buf clear | append <b64> | chat | bench <max_tok>\n");
		return -EINVAL;
	}
	if (!strcmp(argv[1], "clear")) {
		g_prompt_buf_len = 0U;
		g_prompt_buf[0] = '\0';
		printf("[llm] prompt buffer cleared\n");
		return 0;
	}
	if (!strcmp(argv[1], "append")) {
		if (argc < 3 || !argv[2][0]) {
			printf("Usage: zllm buf append <base64_chunk>\n");
			return -EINVAL;
		}
		size_t dec_len = 0U;
		int rc = base64_decode(argv[2], strlen(argv[2]),
				       g_prompt_buf + g_prompt_buf_len,
				       sizeof(g_prompt_buf) - g_prompt_buf_len, &dec_len);
		if (rc != 0) {
			printf("[llm] buf append failed (%d)\n", rc);
			return rc;
		}
		g_prompt_buf_len += dec_len;
		printf("[llm] buf_len=%zu\n", g_prompt_buf_len);
		return 0;
	}
	if (!strcmp(argv[1], "chat")) {
		if (g_prompt_buf_len == 0U) {
			printf("[llm] prompt buffer is empty\n");
			return -EINVAL;
		}
		return run_generation_ex(g_prompt_buf, g_max_gen, false, g_think_mode,
					 false, false, true, true, false);
	}
	if (!strcmp(argv[1], "bench")) {
		if (g_prompt_buf_len == 0U) {
			printf("[llm] prompt buffer is empty\n");
			return -EINVAL;
		}
		uint32_t max_tok = CONFIG_LLM_BENCH_TOKENS;

		if (argc >= 3) {
			int err = 0;
			unsigned long v = shell_strtoul(argv[2], 10, &err);

			if (err || v > MAX_GEN_TOKENS) {
				printf("[llm] invalid generation length\n");
				return -EINVAL;
			}
			max_tok = (uint32_t)v;
		}
		return run_generation_ex(g_prompt_buf, max_tok, false, false,
					 true, false, true, true, true);
	}
	printf("Usage: zllm buf clear | append <b64> | chat | bench <max_tok>\n");
	return -EINVAL;
}

static int cmd_session(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || !strcmp(argv[1], "list")) {
		llm_sessions_list();
		return 0;
	}
	if (!strcmp(argv[1], "detach")) {
		llm_sessions_detach();
		return 0;
	}
	if (!strcmp(argv[1], "attach")) {
		if (argc < 3) {
			printf("Usage: zllm session attach <0|1|2>\n");
			return -EINVAL;
		}
		int err = 0;
		unsigned long slot = shell_strtoul(argv[2], 10, &err);

		if (err || slot >= LLM_NUM_SESSIONS) {
			printf("[session] invalid slot (expected 0..%u)\n", LLM_NUM_SESSIONS - 1U);
			return -EINVAL;
		}
		return llm_sessions_attach((uint32_t)slot);
	}
	printf("Usage: zllm session list | attach <0|1|2> | detach\n");
	return -EINVAL;
}

static int cmd_mailbox(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || !strcmp(argv[1], "read")) {
		llm_mailbox_read();
		return 0;
	}
	printf("Usage: zllm mailbox read\n");
	return -EINVAL;
}

static int cmd_vm(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || !strcmp(argv[1], "status")) {
		llm_vm_print_status();
		return 0;
	}
	if (!strcmp(argv[1], "action")) {
		if (argc < 4) {
			printf("Usage: zllm vm action <linux|zephyr> "
			       "<restart|pause|resume|throttle|reset_dev|format_disk>\n");
			return -EINVAL;
		}
		return llm_vm_action(argv[2], argv[3]);
	}
	printf("Usage: zllm vm status | action <linux|zephyr> <action>\n");
	return -EINVAL;
}

static int cmd_fault(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc >= 4 && !strcmp(argv[1], "inject")) {
		return llm_fault_inject(argv[2], argv[3]);
	}
	printf("Usage: zllm fault inject <linux|zephyr> <oom|lockup|pcie|irq_storm|deadlock|clear>\n");
	return -EINVAL;
}

static int cmd_coord(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc >= 2 && !strcmp(argv[1], "bench")) {
		uint32_t steps = 64U;

		if (argc >= 3) {
			int err = 0;
			unsigned long v = shell_strtoul(argv[2], 10, &err);

			if (err || v == 0UL || v > 256UL) {
				printf("Usage: zllm coord bench [1..256]\n");
				return -EINVAL;
			}
			steps = (uint32_t)v;
		}
		return llm_coord_bench(steps);
	}
	printf("Usage: zllm coord bench [steps]\n");
	return -EINVAL;
}

static int cmd_think(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc >= 2) {
		g_think_mode = (atoi(argv[1]) != 0);
	} else {
		g_think_mode = !g_think_mode;
	}
	printf("Think mode: %s\n", g_think_mode ? "ON" : "OFF");
	return 0;
}

static const char *extract_prompt_arg(char *arg)
{
	while (*arg == ' ' || *arg == '\t') {
		arg++;
	}
	size_t len = strlen(arg);
	while (len > 0 && (arg[len - 1] == ' ' || arg[len - 1] == '\t')) {
		arg[--len] = '\0';
	}
	if (len >= 2 && ((arg[0] == '"' && arg[len - 1] == '"') ||
			 (arg[0] == '\'' && arg[len - 1] == '\''))) {
		arg[len - 1] = '\0';
		arg++;
	}
	return arg;
}

static int cmd_prompt(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || argv[1][0] == '\0') {
		printf("Usage: zllm prompt \"<text>\"\n");
		return -EINVAL;
	}
	const char *text = extract_prompt_arg(argv[1]);
	if (text[0] == '\0') {
		printf("Usage: zllm prompt \"<text>\"\n");
		return -EINVAL;
	}
	return run_generation(text, g_max_gen, false, g_think_mode, true, false, true);
}

static int cmd_chat(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || argv[1][0] == '\0') {
		printf("Usage: zllm chat \"<text>\"\n");
		return -EINVAL;
	}
	const char *text = extract_prompt_arg(argv[1]);
	if (text[0] == '\0') {
		printf("Usage: zllm chat \"<text>\"\n");
		return -EINVAL;
	}
	return run_generation(text, g_max_gen, false, g_think_mode, false, false, true);
}

static int cmd_bench(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	uint32_t max_tok = CONFIG_LLM_BENCH_TOKENS;
	if (argc >= 2) {
		int err = 0;
		unsigned long n = shell_strtoul(argv[1], 10, &err);

		if (err || !n || n > MAX_GEN_TOKENS) {
			printf("[llm] invalid generation length\n");
			return -EINVAL;
		}
		max_tok = n;
	}
	const char *bench_prompt = argc == 3 ? extract_prompt_arg(argv[2]) :
		"Explain how a CPU cache works in 3 concise sentences.";
	if (!*bench_prompt) {
		return -EINVAL;
	}
	printf("Running benchmark (threads=%u, gen=%u, greedy)...\n",
	       tp_get_threads(), max_tok);
	return run_generation(bench_prompt, max_tok, false, false, true, true, false);
}

static int cmd_sweep(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	static const uint32_t sweep[] = { 1, 2, 4, 6, 8, 12, 16 };
	uint32_t max_cpus = arch_num_cpus();
	uint32_t saved = tp_get_threads();

	for (size_t s = 0; s < ARRAY_SIZE(sweep); s++) {
		if (sweep[s] > max_cpus) {
			break;
		}
		tp_set_threads(sweep[s]);
		int err = run_pp34_tg64_bench(34, 64, sweep[s] == max_cpus);
		if (err) {
			tp_set_threads(saved);
			return err;
		}
	}
	tp_set_threads(saved);
	return 0;
}

static int cmd_profile(const struct shell *sh, size_t argc, char **argv)
{
	int err = 0;
	unsigned long runs = argc == 2 ? shell_strtoul(argv[1], 10, &err) : 3;

	if (err || runs < 1 || runs > 20) {
		shell_error(sh, "Usage: zllm profile [1..20]");
		return -EINVAL;
	}
	const char *decode = "CPU Q8";
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	decode = g_llm.w4_enabled ? "CPU W4" : g_llm.exact_enabled ? "CPU Q8 refined" : "CPU Q8";
#endif
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		decode = "NPU dense";
	}
#endif
	printf("[profile] serial decode=%s, no speculative drafts, KV reset per run\n",
	       decode);
	for (unsigned long run = 1; run <= runs; run++) {
		printf("[profile] round=%lu/%lu\n", run, runs);
#ifdef CONFIG_LLM_RKNPU
		rknpu_runtime_reset_stats();
#endif
		err = run_pp34_tg64_bench(34, 64, true);
#ifdef CONFIG_LLM_RKNPU
		rknpu_runtime_stats();
#else
		printf("[profile] CPU-only build, no NPU submissions\n");
#endif
		if (err) {
			return err;
		}
	}
	return 0;
}

#ifdef CONFIG_LLM_SELFTEST
static int cmd_test(const struct shell *sh, size_t argc, char **argv)
{
	enum zllm_selftest_scope scope = ZLLM_SELFTEST_ALL;

	if (argc >= 2) {
		if (!strcmp(argv[1], "cpu")) {
			scope = ZLLM_SELFTEST_CPU;
		} else if (!strcmp(argv[1], "npu")) {
			scope = ZLLM_SELFTEST_NPU;
		} else if (!strcmp(argv[1], "all")) {
			scope = ZLLM_SELFTEST_ALL;
		} else {
			shell_error(sh, "Usage: zllm test [all|cpu|npu]");
			return -EINVAL;
		}
	}
	return zllm_selftest_run(scope, NULL);
}
#endif

static int cmd_pp512(const struct shell *sh, size_t argc, char **argv)
{
	uint32_t n_prompt = 512U;

	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v == 0UL || v > MAX_PROMPT_TOKENS) {
			shell_error(sh, "Usage: zllm pp512 [1..%u]", MAX_PROMPT_TOKENS);
			return -EINVAL;
		}
		n_prompt = (uint32_t)v;
	}
	return run_pp34_tg64_bench(n_prompt, 0U, false);
}

#ifdef CONFIG_LLM_RK3588
#ifdef CONFIG_LLM_RKNPU
static int disable_offload(void)
{
	rknpu_runtime_enable(false);
	if (rknpu_runtime_dense() || dense_error()) {
		llm_reset_kv();
		return rknpu_runtime_dense_enable(false);
	}
	return 0;
}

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
			shell_error(sh, "Usage: zllm npu clock [mhz|scmi <mhz>]");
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

	/* Run quick 3-core self-test sanity check; auto-revert on hardware failure. */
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
			shell_error(sh, "Usage: zllm npu cores [1|2|3|0x1|0x2|0x4|0x3|0x7]");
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
		shell_error(sh, "Usage: zllm npu poll [0|1]");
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
		shell_error(sh, "Usage: zllm npu attn [0|1]");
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
		shell_error(sh, "Usage: zllm npu vm2_sim [0|1]");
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
			shell_error(sh, "Usage: zllm npu dpu [auto|on|off]");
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
		shell_error(sh, "Enable dense NPU mode first (e.g. zllm npu dense w4a8-mix)");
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

	/* 1. Run CPU Q8 reference while keeping resident packed NPU weights intact. */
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

	/* 2. Run active dense NPU mode on identical prompt and compare logits + tokens. */
	rknpu_runtime_dense_suspend(false);
	rknpu_runtime_reset_stats();
	llm_reset_kv();
	tp_enter_active();
	g_llm.need_logits = true;
	llm_prefill(g_llm.buf_prompt, n_prompt);
	int err = dense_error();

	if (err != 0) {
		return abort_inference(err);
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

	/* Preserve 3-core prefill logits in buf_probs before decode steps if testing 1c vs 3c. */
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
			err = dense_error();
			if (err != 0) {
				return abort_inference(err);
			}
			g_llm.kv_pos++;
			tok = g_llm.greedy_token;
		}
	}
	tp_leave_active();

	/* 3. Verify 1-core vs 3-core bit-identity when running with core_mask=0x7. */
	if (check_1v3 && rknpu_runtime_set_core_mask(RKNPU_CORE_MASK_0) == 0) {
		uint32_t npu1_gen[VERIFY_GEN];

		llm_reset_kv();
		tp_enter_active();
		g_llm.need_logits = true;
		llm_prefill(g_llm.buf_prompt, n_prompt);
		err = dense_error();
		if (err != 0) {
			(void)rknpu_runtime_set_core_mask(orig_mask);
			return abort_inference(err);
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
				err = dense_error();
				if (err != 0) {
					(void)rknpu_runtime_set_core_mask(orig_mask);
					return abort_inference(err);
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

static int cmd_npu(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2 && !strcmp(argv[1], "trace")) {
		return rknpu_trace_cmd(sh, argc - 2, argv + 2);
	}
	if (argc == 1 || !strcmp(argv[1], "stats")) {
		rknpu_runtime_stats();
		return 0;
	}
	if (!strcmp(argv[1], "off")) {
		return disable_offload();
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
			shell_error(sh, "Usage: zllm npu spec [0|1]");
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
		shell_error(sh, "Usage: zllm npu [dense [w4a8-mix|w4a8|w4a8-cert|w4a8-hq|w8a8|q8]"
			    "|dpu [auto|on|off]|attn [0|1]|vm2_sim [0|1]|trace|clock|cores|poll|test|verify|spec|on|all|q8|off|stats|reset]");
		return -EINVAL;
	}
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (enable && (g_llm.w4_enabled || g_llm.exact_enabled)) {
		shell_error(sh, "Select zllm decode q8 first");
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
		int rc = disable_offload();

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

	int rc = disable_offload();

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
#endif

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
static int cmd_decode(const struct shell *sh, size_t argc, char **argv)
{
	bool w4 = !strcmp(argv[1], "w4");
	bool spec = !strcmp(argv[1], "spec");
	bool exact = spec || !strcmp(argv[1], "exact");

	if (!g_llm.ready || ((w4 || exact) && !g_llm.low_weights) ||
	    (exact && !g_llm.verify_logits)) {
		shell_error(sh, "Load the model with sufficient arena space");
		return -ENOMEM;
	}
	if (!w4 && !exact && strcmp(argv[1], "q8")) {
		return -EINVAL;
	}
#ifdef CONFIG_LLM_RKNPU
	int rc = disable_offload();
	if (rc) {
		return rc;
	}
#endif
	llm_reset_kv();
	if (w4 || exact) {
		llm_pack_w4();
	}
	g_llm.w4_enabled = w4;
	g_llm.spec_enabled = false;
	g_llm.exact_enabled = false;
	if (exact) {
		if (g_temp > 1e-6f || !exact_head_prepare()) {
			shell_error(sh, "Output refinement unavailable, using Q8");
			return -ENOTSUP;
		}
		g_llm.exact_enabled = true;
		g_llm.spec_enabled = spec;
	}
	shell_print(sh, "decode=%s, context cleared", argv[1]);
	return 0;
}
#endif

static int cmd_measure(const struct shell *sh, size_t argc, char **argv)
{
	uint32_t pp = 34U;
	uint32_t tg = 64U;

	if (argc >= 2) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[1], 10, &err);

		if (err || v == 0UL || v > MAX_PROMPT_TOKENS) {
			shell_error(sh, "Usage: zllm measure [pp 1..%u] [tg 0..%u]",
				    MAX_PROMPT_TOKENS, MAX_GEN_TOKENS);
			return -EINVAL;
		}
		pp = (uint32_t)v;
		tg = 0U;
	}
	if (argc >= 3) {
		int err = 0;
		unsigned long v = shell_strtoul(argv[2], 10, &err);

		if (err || v > MAX_GEN_TOKENS) {
			shell_error(sh, "Usage: zllm measure [pp 1..%u] [tg 0..%u]",
				    MAX_PROMPT_TOKENS, MAX_GEN_TOKENS);
			return -EINVAL;
		}
		tg = (uint32_t)v;
	}
	return run_pp34_tg64_bench(pp, tg, false);
}

#define LLM_SHELL_WRAPPER(name)                                                     \
	static int llm_shell_##name(const struct shell *sh, size_t argc, char **argv) \
	{                                                                          \
		return llm_rk3588_run(cmd_##name, sh, argc, argv);                     \
	}
FOR_EACH(LLM_SHELL_WRAPPER, (), start, info, threads, clear, think, maxgen,
	 prompt, chat, chat_b64, bench, bench_b64, buf,
	 session, mailbox, vm, fault, coord,
	 sweep, measure, pp512, profile)
#define HANDLER(name) llm_shell_##name
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
LLM_SHELL_WRAPPER(decode)
#endif
#ifdef CONFIG_LLM_RKNPU
LLM_SHELL_WRAPPER(npu)
#endif
#ifdef CONFIG_LLM_SELFTEST
LLM_SHELL_WRAPPER(test)
#endif
#define START_HELP "Load model [threads] [loaded bytes]"
#define START_OPT_ARGS 2
#else
#define HANDLER(name) cmd_##name
#define START_HELP "Load model [threads]"
#define START_OPT_ARGS 1
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(sub_llm,
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	SHELL_CMD_ARG(decode, NULL, "Select q8, w4, exact or spec and clear context",
		      HANDLER(decode), 2, 0),
#endif
#ifdef CONFIG_LLM_RKNPU
	SHELL_CMD_ARG(npu, NULL,
		      "RKNPU: dense [mode], attn [0|1], vm2_sim [0|1], trace on|off|summary|dump [max_events], clock, cores, poll, test, verify, on, all, q8, off, stats, reset",
		      HANDLER(npu), 1, 3),
#endif
#ifdef CONFIG_LLM_SELFTEST
	SHELL_CMD_ARG(test, NULL, "Run operator self-tests [all|cpu|npu]", HANDLER(test), 1, 1),
#endif
	SHELL_CMD_ARG(start, NULL, START_HELP, HANDLER(start), 1, START_OPT_ARGS),
	SHELL_CMD(info, NULL, "Show model and CPU status", HANDLER(info)),
	SHELL_CMD_ARG(threads, NULL, "Set/show active thread count", HANDLER(threads), 1, 1),
	SHELL_CMD(clear, NULL, "Reset active slot KV-cache", HANDLER(clear)),
	SHELL_CMD(think, NULL, "Toggle Qwen3 <think> mode", HANDLER(think)),
	SHELL_CMD_ARG(maxgen, NULL, "Set/show max generation tokens (0=unlimited until EOS)",
		      HANDLER(maxgen), 1, 1),
	SHELL_CMD_ARG(prompt, NULL, "Single-shot generation", HANDLER(prompt),
		      1, SHELL_OPT_ARG_RAW),
	SHELL_CMD_ARG(chat, NULL, "Multi-turn generation keeping KV-cache", HANDLER(chat), 1,
		      SHELL_OPT_ARG_RAW),
	SHELL_CMD_ARG(chat_b64, NULL, "Streaming UTF-8 chat from Base64 prompt",
		      HANDLER(chat_b64), 2, 0),
	SHELL_CMD_ARG(bench, NULL, "Run greedy benchmark [tokens] [quoted prompt]", HANDLER(bench),
		      1, 2),
	SHELL_CMD_ARG(bench_b64, NULL, "Fixed-length UTF-8 benchmark <max_tok> <base64>",
		      HANDLER(bench_b64), 3, 0),
	SHELL_CMD_ARG(buf, NULL, "Long prompt buffer: clear | append <b64> | chat | bench <n>",
		      HANDLER(buf), 2, 2),
	SHELL_CMD_ARG(session, NULL, "Multi-session KV slots: list | attach <0|1|2> | detach",
		      HANDLER(session), 1, 2),
	SHELL_CMD_ARG(mailbox, NULL, "Inter-session mailbox: read",
		      HANDLER(mailbox), 1, 1),
	SHELL_CMD_ARG(vm, NULL, "VM control & L0-L3 policy: status | action <linux|zephyr> <act>",
		      HANDLER(vm), 1, 3),
	SHELL_CMD_ARG(fault, NULL, "Fault injection: inject <linux|zephyr> <oom|lockup|pcie|irq_storm|deadlock|clear>",
		      HANDLER(fault), 2, 2),
	SHELL_CMD_ARG(coord, NULL, "M=3 batched NPU coordinator: bench [steps]",
		      HANDLER(coord), 2, 1),
	SHELL_CMD_ARG(sweep, NULL, "Run pp34/tg64 thread scaling sweep", HANDLER(sweep), 1, 0),
	SHELL_CMD_ARG(pp512, NULL, "Measure prefill throughput [tokens, default 512]",
		      HANDLER(pp512), 1, 1),
	SHELL_CMD_ARG(profile, NULL, "Profile pp34/tg64 [rounds 1..20, default 3]",
		      HANDLER(profile), 1, 1),
#ifdef CONFIG_LLM_RK3588
	SHELL_CMD_ARG(measure, NULL, "Run pp/tg bench [pp, default 34] [tg, default 64]",
		      HANDLER(measure), 1, 2),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_CMD_REGISTER(zllm, &sub_llm, "Qwen3-0.6B ARM64 inference commands", NULL);

static void print_zephyr_logo(void)
{
	printf("\n");
	printf("                  ▄▄                 ▄▄ ▄▄\n");
	printf("                  ██                 ██ ██\n");
	printf("█████ ▄███▄ ████▄ ████▄ ██ ██ ██▄█   ██ ██ ███▄███▄\n");
	printf(" ▄█▀  ██▀▀█ ██ ██ ██ ██ ██ ██ ██▀    ██ ██ ██ ██ ██\n");
	printf("█████ ▀████ ████▀ ██ ██ ▀████ ██  ██ ██ ██ ██ ██ ██\n");
	printf("            ██             ██\n");
	printf("            ▀▀          ▀▀██▀\n");
	printf("\n");
}

static int run_app(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);

	uint64_t t_boot = k_cycle_get_64();

	if (!IS_ENABLED(CONFIG_LLM_HVF)) {
		printf("os      : Zephyr RTOS %s (%u CPUs, timer=%u Hz)\n",
		       CONFIG_BOARD, arch_num_cpus(), sys_clock_hw_cycles_per_sec());
	} else if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		printf("\n============================================================\n");
		printf(" llm.asm -> Zephyr ARM64 HVF (NEON SDOT + SME2)\n");
		printf("============================================================\n");
		printf("[boot] ready in %.2f ms | cpus=%u | cntfrq=%u Hz\n",
		       cycles_to_ms(t_boot), arch_num_cpus(), sys_clock_hw_cycles_per_sec());
	} else {
		print_zephyr_logo();
		printf("os      : Zephyr RTOS ARM64 HVF (%u vCPU, %.2f ms boot)\n",
		       arch_num_cpus(), cycles_to_ms(t_boot));
	}

	if (IS_ENABLED(CONFIG_LLM_AUTO_SELFTEST)) {
#ifdef CONFIG_LLM_SELFTEST
		int rc = zllm_selftest_run(ZLLM_SELFTEST_ALL, NULL);

		k_msleep(50);
		sys_poweroff();
		return rc;
#endif
	}

	if (IS_ENABLED(CONFIG_LLM_AUTO_LOAD) || IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		int rc = llm_start_engine(NULL);
		if (rc != 0) {
			return rc;
		}
	}

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH)) {
		const char *bench_prompt = "Explain how a CPU cache works in 3 concise sentences.";
		uint32_t max_cpus = arch_num_cpus();

		/* 1. Warmup + full parity verification at max_cpus */
		printf("\n--- PARITY CHECK (threads=%u) ---\n", max_cpus);
		tp_set_threads(max_cpus);
		run_generation(bench_prompt, CONFIG_LLM_BENCH_TOKENS,
			       false, false, true, true, false);

		/* 2. Clean pp34/tg64 sweep matching llama-bench -p 34 -n 64 (warm) */
		printf("\n--- PP34 / TG64 SWEEP (warm) ---\n");
		static const uint32_t sweep[] = { 1, 2, 4, 6, 8, 12, 16 };
		for (size_t s = 0; s < ARRAY_SIZE(sweep); s++) {
			if (sweep[s] > max_cpus) {
				break;
			}
			tp_set_threads(sweep[s]);
			run_pp34_tg64_bench(34, 64, false);
		}
		printf("\n--- %u-CORE PROFILE RUN (pp34/tg64) ---\n", max_cpus);
		tp_set_threads(max_cpus);
		run_pp34_tg64_bench(34, 64, true);

		/* 3. Multi-turn KV-cache + Chinese UTF-8 sanity check */
		printf("\n--- MULTI-TURN & CHINESE UTF-8 CHECK ---\n");
		tp_set_threads(max_cpus);
		run_generation("My favorite number is 42. Reply with OK.", 16,
			       false, false, true, false, false);
		run_generation("What is my favorite number?", 24,
			       false, false, false, false, false);
		run_generation("用两句话解释什么是实时操作系统RTOS。", 64,
			       false, false, true, false, false);

		printf("\n--- AUTO BENCH COMPLETE ---\n");
		k_msleep(50);
		sys_poweroff();
	}

	printf("commands: zllm start | zllm chat \"<text>\" | zllm clear\n\n");
	return 0;
}

int main(void)
{
#ifdef CONFIG_LLM_RK3588
	int rc = llm_rk3588_init();

	if (rc) {
		printf("[err] RK3588 CPU setup failed: %d\n", rc);
		return rc;
	}
	printf("[cpu] verified %u cores, inference entry on CPU %d (A76)\n",
	       arch_num_cpus(), llm_rk3588_cpu(0));
	return llm_rk3588_run(run_app, NULL, 0, NULL);
#else
	return run_app(NULL, 0, NULL);
#endif
}
