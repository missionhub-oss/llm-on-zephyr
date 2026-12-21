#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/poweroff.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_engine.h"
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif

static bool g_think_mode = false;
static uint32_t g_max_gen = 128;
static float g_temp = 0.0f;
static uint64_t g_rng = 42ULL;

static inline double cycles_to_ms(uint64_t cyc)
{
	uint64_t freq = sys_clock_hw_cycles_per_sec();
	return (double)cyc * 1000.0 / (double)freq;
}

static void print_token(uint32_t tok)
{
	uint32_t len = 0;
	const uint8_t *bytes = tok_get_bytes(tok, &len);
	for (uint32_t i = 0; i < len; i++) {
		putchar((int)bytes[i]);
	}
}

static void run_generation(const char *prompt, uint32_t max_tokens, bool raw_mode,
			   bool think_mode, bool reset_kv, bool print_tokens,
			   bool stream_output)
{
	if (!g_llm.ready) {
		printf("[llm] model not initialized\n");
		return;
	}
	uint32_t n_prompt = tok_build_chat_prompt(prompt, g_llm.buf_prompt,
						  MAX_PROMPT_TOKENS, raw_mode, think_mode);

	if (!n_prompt || !max_tokens || max_tokens > MAX_GEN_TOKENS ||
	    n_prompt + max_tokens > g_llm.max_seq) {
		printf("[llm] invalid prompt or generation length for context\n");
		return;
	}
	if (reset_kv) {
		llm_reset_kv();
	}
	if (g_llm.kv_pos + n_prompt + max_tokens > g_llm.max_seq) {
		printf("[llm] context full (%u/%u), resetting KV-cache\n",
		       g_llm.kv_pos, g_llm.max_seq);
		llm_reset_kv();
	}

	if (print_tokens) {
		printf("PROMPT_TOKENS:");
		for (uint32_t i = 0; i < n_prompt; i++) {
			printf(" %u", g_llm.buf_prompt[i]);
		}
		printf("\n");
	}

	tp_enter_active();

	uint64_t t_pre0 = k_cycle_get_64();
	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();

	uint32_t n_gen = 0;
	uint32_t dec_steps = 0;
	bool last_unfed = false;
	uint32_t next_tok = (g_temp <= 1e-6f)
			    ? g_llm.greedy_token
			    : llm_sample_topp(g_llm.buf_logits, g_llm.buf_probs,
					      g_llm.vocab_size, g_temp, 0.95f, &g_rng);

	uint64_t t_dec0 = k_cycle_get_64();
	while (n_gen < max_tokens && g_llm.kv_pos < g_llm.max_seq) {
		if (next_tok == g_llm.eos_1 || next_tok == g_llm.eos_2) {
			break;
		}
		g_llm.buf_gen[n_gen++] = next_tok;
		if (stream_output) {
			print_token(next_tok);
		}

		if (n_gen >= max_tokens) {
			last_unfed = true;
			break;
		}
		if (g_llm.kv_pos >= g_llm.max_seq) {
			break;
		}
		llm_forward(next_tok, g_llm.kv_pos, true);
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
		if (last_unfed && g_llm.kv_pos < g_llm.max_seq) {
			llm_forward(next_tok, g_llm.kv_pos, false);
			g_llm.kv_pos++;
		}
		if (g_llm.kv_pos + 2U < g_llm.max_seq) {
			llm_forward(TOK_IM_END, g_llm.kv_pos, false);
			g_llm.kv_pos++;
			llm_forward(TOK_NL, g_llm.kv_pos, false);
			g_llm.kv_pos++;
		}
	}

	tp_leave_active();

	if (!stream_output) {
		for (uint32_t i = 0; i < n_gen; i++) {
			print_token(g_llm.buf_gen[i]);
		}
	}
	printf("\n");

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

	if (IS_ENABLED(CONFIG_LLM_AUTO_BENCH) || print_tokens) {
		printf("[stats] threads=%u prompt=%u tok (%.2f ms, %.2f tok/s) | "
		       "decode=%u tok (%u steps, %.2f ms, %.2f tok/s) | kv=%u/%u\n",
		       tp_get_threads(), n_prompt, pre_ms, pre_tps,
		       n_gen, dec_steps, dec_ms, dec_tps, g_llm.kv_pos, g_llm.max_seq);
	} else {
		printf("\n[ Prompt: %.1f t/s | Generation: %.1f t/s ]\n",
		       pre_tps, dec_tps);
	}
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
	printf("  mm_qkv+attn : %6.3f ms (%5.1f%%)  [124.8 MB]\n", ms_qkv,  100.0 * ms_qkv / tot);
	printf("  mm_oproj    : %6.3f ms (%5.1f%%)  [ 62.4 MB]\n", ms_op,   100.0 * ms_op / tot);
	printf("  mm_gate_up+silu: %6.3f ms (%5.1f%%)  [187.2 MB]\n", ms_gu, 100.0 * ms_gu / tot);
	printf("  mm_down     : %6.3f ms (%5.1f%%)  [ 93.6 MB]\n", ms_dn,   100.0 * ms_dn / tot);
	printf("  mm_lmhead   : %6.3f ms (%5.1f%%)  [165.3 MB]\n", ms_lm,   100.0 * ms_lm / tot);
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

/* Pure throughput benchmark matching llama-bench -p 34 -n 64 (exact 34 prefill + 64 decode steps) */
static void run_pp34_tg64_bench(uint32_t n_prompt, uint32_t n_gen_steps, bool do_profile)
{
	if (!g_llm.ready || g_llm.max_seq < n_prompt + n_gen_steps) {
		printf("[llm] benchmark requires a loaded model and %u context tokens\n",
		       n_prompt + n_gen_steps);
		return;
	}
	llm_reset_kv();
	for (uint32_t i = 0; i < n_prompt; i++) {
		g_llm.buf_prompt[i] = 1000U + i;
	}

	tp_enter_active();

	g_prof.enabled = false;
	if (do_profile) {
		memset(&g_pprof, 0, sizeof(g_pprof));
		g_pprof.enabled = true;
	}
	uint64_t t_pre0 = k_cycle_get_64();
	llm_prefill(g_llm.buf_prompt, n_prompt);
	uint64_t t_pre1 = k_cycle_get_64();
	g_pprof.enabled = false;

	uint32_t tok = g_llm.greedy_token;
	if (do_profile) {
		memset(&g_prof, 0, sizeof(g_prof));
		g_prof.enabled = true;
	}
	uint64_t t_dec0 = k_cycle_get_64();
	for (uint32_t i = 0; i < n_gen_steps; i++) {
		llm_forward(tok, g_llm.kv_pos, true);
		g_llm.kv_pos++;
		tok = g_llm.greedy_token;
	}
	uint64_t t_dec1 = k_cycle_get_64();
	g_prof.enabled = false;

	tp_leave_active();
	llm_reset_kv();

	double pre_ms = cycles_to_ms(t_pre1 - t_pre0);
	double dec_ms = cycles_to_ms(t_dec1 - t_dec0);
	printf("[bench pp%u/tg%u] threads=%2u | pp%u: %7.2f tok/s (%.2f ms) | "
	       "tg%u: %7.2f tok/s (%.2f ms)\n",
	       n_prompt, n_gen_steps, tp_get_threads(),
	       n_prompt, (double)n_prompt * 1000.0 / pre_ms, pre_ms,
	       n_gen_steps, (double)n_gen_steps * 1000.0 / dec_ms, dec_ms);
	if (do_profile) {
		print_prefill_profile(pre_ms);
		print_profile();
	}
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
	printf("  Active CPUs     :");
	for (uint32_t slot = 0; slot < tp_get_threads(); ++slot) {
		printf(" %d(%s)", llm_rk3588_cpu(slot),
		       slot < LLM_RK3588_A76_COUNT ? "A76" : "A55");
	}
	printf("\n");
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
	llm_reset_kv();
	printf("KV-cache cleared.\n");
	return 0;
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
		printf("Usage: llm prompt \"<text>\"\n");
		return -EINVAL;
	}
	const char *text = extract_prompt_arg(argv[1]);
	if (text[0] == '\0') {
		printf("Usage: llm prompt \"<text>\"\n");
		return -EINVAL;
	}
	run_generation(text, g_max_gen, false, g_think_mode, true, false, true);
	return 0;
}

static int cmd_chat(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	if (argc < 2 || argv[1][0] == '\0') {
		printf("Usage: llm chat \"<text>\"\n");
		return -EINVAL;
	}
	const char *text = extract_prompt_arg(argv[1]);
	if (text[0] == '\0') {
		printf("Usage: llm chat \"<text>\"\n");
		return -EINVAL;
	}
	run_generation(text, g_max_gen, false, g_think_mode, false, false, true);
	return 0;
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
	const char *bench_prompt = "Explain how a CPU cache works in 3 concise sentences.";
	printf("Running benchmark (threads=%u, gen=%u, greedy)...\n",
	       tp_get_threads(), max_tok);
	run_generation(bench_prompt, max_tok, false, false, true, true, false);
	return 0;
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
		run_pp34_tg64_bench(34, 64, sweep[s] == max_cpus);
	}
	tp_set_threads(saved);
	return 0;
}

#ifdef CONFIG_LLM_RK3588
static int cmd_measure(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(sh);
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	run_pp34_tg64_bench(34, 64, false);
	return 0;
}

#define LLM_SHELL_WRAPPER(name)                                                     \
	static int llm_shell_##name(const struct shell *sh, size_t argc, char **argv) \
	{                                                                          \
		return llm_rk3588_run(cmd_##name, sh, argc, argv);                     \
	}
FOR_EACH(LLM_SHELL_WRAPPER, (), start, info, threads, clear, think, prompt, chat, bench,
	 sweep, measure)
#define HANDLER(name) llm_shell_##name
#define START_HELP "Load model [threads] [loaded bytes]"
#define START_OPT_ARGS 2
#else
#define HANDLER(name) cmd_##name
#define START_HELP "Load model [threads]"
#define START_OPT_ARGS 1
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(sub_llm,
	SHELL_CMD_ARG(start, NULL, START_HELP, HANDLER(start), 1, START_OPT_ARGS),
	SHELL_CMD(info, NULL, "Show model and CPU status", HANDLER(info)),
	SHELL_CMD_ARG(threads, NULL, "Set/show active thread count", HANDLER(threads), 1, 1),
	SHELL_CMD(clear, NULL, "Reset conversation KV-cache", HANDLER(clear)),
	SHELL_CMD(think, NULL, "Toggle Qwen3 <think> mode", HANDLER(think)),
	SHELL_CMD_ARG(prompt, NULL, "Single-shot generation", HANDLER(prompt),
		      1, SHELL_OPT_ARG_RAW),
	SHELL_CMD_ARG(chat, NULL, "Multi-turn generation keeping KV-cache", HANDLER(chat), 1,
		      SHELL_OPT_ARG_RAW),
	SHELL_CMD_ARG(bench, NULL, "Run Qwen3-0.6B parity benchmark [tokens]", HANDLER(bench),
		      1, 1),
	SHELL_CMD_ARG(sweep, NULL, "Run pp34/tg64 thread scaling sweep", HANDLER(sweep), 1, 0),
#ifdef CONFIG_LLM_RK3588
	SHELL_CMD_ARG(measure, NULL, "Run pp34/tg64 at the current thread count", HANDLER(measure),
		      1, 0),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_CMD_REGISTER(llm, &sub_llm, "Qwen3-0.6B ARM64 inference commands", NULL);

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

	printf("commands: llm start | llm chat \"<text>\" | llm clear\n\n");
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
