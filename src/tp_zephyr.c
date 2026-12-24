#include <arm_neon.h>
#include <zephyr/kernel.h>
#include <stdatomic.h>
#include <string.h>
#include "llm_engine.h"
#include "rknpu_runtime.h"
#include "rknpu_trace.h"
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
#include "w4.h"
#endif
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif

#define TP_WORKER_STACK_SIZE 8192
#define TP_CACHE_LINE        128
#define TP_SPIN_LIMIT        16384U
#define TP_ROW_ALIGN         32ULL
#define TP_STEAL_PARTS       8ULL
#define TP_PREFETCH_BYTES    (1024ULL * 1024ULL)
#define TP_PREFETCH_LINES    32U
#define SME_MAX_ROWS         32U

_Static_assert(sizeof(struct sme_input_block) == 576, "SME input block ABI");

enum tp_job_type {
	TP_JOB_NONE = 0,
	TP_JOB_MATMUL = 1,
	TP_JOB_SLEEP = 3,
	TP_JOB_WAKE = 4,
	TP_JOB_PARALLEL = 5,
};

struct __aligned(TP_CACHE_LINE) tp_job_desc {
	atomic_uint_fast64_t gen;
	uint32_t             type;
	uint32_t             n_threads;

	/* Matmul params: unit u covers rows off[i] + u * rows[i] of every piece i */
	const uint8_t       *W;
	float               *out;
	uint64_t             K;
	uint64_t             units;
	uint32_t             n_pieces;
	uint64_t             piece_off[TP_MAX_PIECES];
	uint64_t             piece_rows[TP_MAX_PIECES];
	tp_epilogue_fn       epilogue;
	void                *epilogue_arg;
	const int8_t        *xq;
	const float         *xs;
	uint32_t             batch;   /* 0: single token, else multiple of PREFILL_GROUP */
	uint32_t             tokens;
	uint32_t             sme_workers;
	uint64_t             ldo;

	void                (*parallel_work)(void *, uint32_t, uint32_t);
	void                 *parallel_arg;

	/* Matrix that follows this job; idle threads prefetch its head into L2 */
	const uint8_t       *pf_W;
	uint64_t             pf_M;
	uint64_t             pf_K;
};

/* Per-thread row range: owner walks it front to back, finished threads steal chunks */
struct __aligned(TP_CACHE_LINE) tp_range {
	uint64_t next;
	uint64_t end;
	uint64_t chunk;
};

struct __aligned(TP_CACHE_LINE) tp_done_slot {
	atomic_uint_fast64_t gen;
};

static struct tp_job_desc   g_job;
static struct tp_range      g_rng[LLM_MAX_THREADS];
static struct tp_done_slot  g_done[LLM_MAX_THREADS];

static uint32_t g_max_threads = 1;
static uint32_t g_cur_threads = 1;
static bool     g_is_active = false;
static atomic_bool g_tp_in_dispatch;
static atomic_bool g_par_for_busy;

static const uint8_t *g_next_W;
static uint64_t g_next_M;
static uint64_t g_next_K;

static struct k_thread g_worker_threads[LLM_MAX_THREADS];
static struct k_sem    g_worker_sems[LLM_MAX_THREADS];
K_THREAD_STACK_ARRAY_DEFINE(g_worker_stacks, LLM_MAX_THREADS, TP_WORKER_STACK_SIZE);

static inline uint64_t lse_fetch_add_u64(uint64_t *ptr, uint64_t val)
{
	uint64_t prev;
	__asm__ volatile(
		".arch_extension lse\n"
		"ldadd %[val], %[prev], [%[ptr]]\n"
		: [prev] "=&r"(prev), "+m"(*ptr)
		: [val] "r"(val), [ptr] "r"(ptr)
		: "memory");
	return prev;
}

static inline void tp_signal_if_sleeping(void)
{
	__asm__ volatile("dsb ishst\nsev\n" ::: "memory");
}

static inline void tp_wait_backoff(uint32_t *spins)
{
	if (++(*spins) > TP_SPIN_LIMIT) {
		__asm__ volatile("wfe" ::: "memory");
	} else {
		__asm__ volatile("" ::: "memory");
	}
}

static inline void wait_until_done(uint32_t tid, uint64_t gen)
{
	uint32_t spins = 0;
	while (atomic_load_explicit(&g_done[tid].gen, memory_order_acquire) != gen) {
		tp_wait_backoff(&spins);
	}
}

static inline void compute_static_slice(uint64_t total, uint32_t tid, uint32_t nt,
					uint64_t align_rows, uint64_t *r0, uint64_t *r1)
{
	if (align_rows > 1 && total >= nt * align_rows) {
		uint64_t units = total / align_rows;
		uint64_t base = units / nt;
		uint64_t rem = units % nt;
		uint64_t u0 = tid * base + (tid < rem ? tid : rem);
		uint64_t u1 = u0 + base + (tid < rem ? 1 : 0);
		*r0 = u0 * align_rows;
		*r1 = (tid + 1U == nt) ? total : (u1 * align_rows);
	} else {
		uint64_t base = total / nt;
		uint64_t rem = total % nt;
		*r0 = tid * base + (tid < rem ? tid : rem);
		*r1 = *r0 + base + (tid < rem ? 1 : 0);
	}
}

#ifdef CONFIG_LLM_SME_PREFILL
static void sme_matmul_range(const uint8_t *packed, uint64_t r0, uint64_t r1)
{
	_Alignas(64) float pairs[SME_MAX_ROWS / 4][LLM_SME_TOKENS][4];
	const uint64_t K = g_job.K;
	const uint64_t stride = K + K / 16;
	const uint32_t count = g_job.tokens;
	const uint64_t ldo = g_job.ldo;

	for (; r0 < r1; r0 += SME_MAX_ROWS) {
		uint64_t chunk = MIN(SME_MAX_ROWS, r1 - r0);
		matmul_q8_0_sme_arm64(packed + r0 * stride, g_llm.prefill_sme, &pairs[0][0][0],
				      K, chunk);
		/* Merge the two row pairs from each adjacent four-row SDOT tile. */
		for (uint64_t r = 0; r < chunk; r += 8) {
			float *out = g_job.out + r0 + r;
			for (uint32_t t = 0; t < count; t++, out += ldo) {
				float32x4_t even = vld1q_f32(pairs[r / 4][t]);
				float32x4_t odd = vld1q_f32(pairs[r / 4 + 1][t]);
				vst1q_f32(out, vcombine_f32(vget_low_f32(even), vget_low_f32(odd)));
				vst1q_f32(out + 4,
					  vcombine_f32(vget_high_f32(even), vget_high_f32(odd)));
			}
		}
	}
}
#endif

static void matmul_range(uint64_t r0, uint64_t r1, uint32_t tid)
{
	const uint8_t *W = g_job.W;
	const uint64_t K = g_job.K;
	const uint32_t batch = g_job.batch;
	const uint32_t tokens = g_job.tokens;
	const uint64_t nb = K / 32ULL;
	float *out = g_job.out;

	bool use_sme = IS_ENABLED(CONFIG_LLM_SME_PREFILL) && tid < g_job.sme_workers;
	uint64_t row_mask = use_sme ? 7U : 3U;
	if (g_llm.packed_weights && (r0 & row_mask) == 0) {
		uint64_t end = r1 & ~row_mask;
		if (r0 < end) {
			const uint8_t *packed = g_llm.packed_weights + (W - g_llm.model_base);
			if (use_sme) {
#ifdef CONFIG_LLM_SME_PREFILL
				sme_matmul_range(packed, r0, end);
#endif
			} else if (batch) {
				/* xs holds [group][block][4] scales for the grouped kernel */
				for (uint32_t g = 0; g < batch / PREFILL_GROUP; g++) {
					uint64_t t0 = (uint64_t)g * PREFILL_GROUP;
#if defined(CONFIG_LLM_BLOCK_DOT) && defined(CONFIG_LLM_DECODE_EXPERIMENTS)
					verification_b4_arm64(packed, g_job.xq + t0 * K,
#else
					matmul_q8_0_packed_b4_arm64(packed, g_job.xq + t0 * K,
#endif
								    g_job.xs + (uint64_t)g * 4U * nb,
								    out + t0 * g_job.ldo, K, r0, end,
								    g_job.ldo);
				}
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
			} else if (g_llm.w4_enabled) {
				const uint8_t *w4 = g_llm.low_weights + w4_offset(W - g_llm.model_base);

				w4_matmul(w4, g_job.xq, g_job.xs, out, K, r0, end);
#endif
			} else {
				matmul_q8_0_v2_packed_arm64(packed, g_job.xq, g_job.xs, out, K, r0, end);
			}
			r0 = end;
		}
	}
	if (r0 >= r1) {
		return;
	}
	for (uint32_t t = 0; t < tokens; t++) {
		/* Row-major fallback reads per-token scales stored after the grouped copy */
		const int8_t *xq = g_job.xq + (uint64_t)t * K;
		const float *xs = g_job.xs + (batch + t) * nb;
		float *o = out + (uint64_t)t * g_job.ldo;
		if (g_llm.fp16_scales) {
			matmul_q8_0_v2_range_arm64(W, xq, xs, o, K, r0, r1);
		} else {
			matmul_q8_0_v1_range_arm64(W, xq, xs, o, K, r0, r1);
		}
	}
}

/* Issue one batch of L2 prefetches for the head of this thread's slice of the next matrix */
static bool prefetch_step(const uint8_t *W, uint64_t M, uint64_t K, uint32_t tid,
			  uint32_t nt, uint64_t *off)
{
	uint64_t r0, r1;
	compute_static_slice(M, tid, nt, TP_ROW_ALIGN, &r0, &r1);
	uint64_t stride = K + (K >> g_llm.scale_shift);
	uint64_t len = MIN((r1 - r0) * stride, TP_PREFETCH_BYTES);
	if (*off >= len) {
		return false;
	}
	const uint8_t *p = g_llm.packed_weights + (W - g_llm.model_base) + r0 * stride + *off;
	for (uint32_t i = 0; i < TP_PREFETCH_LINES; i++) {
		__asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p + i * 128U));
	}
	*off += TP_PREFETCH_LINES * 128U;
	return true;
}

static void run_work(uint32_t tid)
{
	const uint32_t nt = g_job.n_threads;
	if (tid >= nt) {
		return;
	}

	if (g_job.type == TP_JOB_PARALLEL) {
		g_job.parallel_work(g_job.parallel_arg, tid, nt);
	} else if (g_job.type == TP_JOB_MATMUL) {
		uint64_t busy0 = g_pprof.enabled ? k_cycle_get_64() : 0;
		/* Own contiguous units first, then steal the remaining chunks of other threads */
		for (uint32_t i = 0; i < nt; i++) {
			struct tp_range *rg = &g_rng[(tid + i) % nt];
			const uint64_t end = rg->end;
			const uint64_t ch = rg->chunk;
			for (;;) {
				uint64_t u0 = lse_fetch_add_u64(&rg->next, ch);
				if (u0 >= end) {
					break;
				}
				uint64_t u1 = MIN(u0 + ch, end);
				for (uint32_t p = 0; p < g_job.n_pieces; p++) {
					uint64_t off = g_job.piece_off[p], rows = g_job.piece_rows[p];
					matmul_range(off + u0 * rows, off + u1 * rows, tid);
				}
				if (g_job.epilogue) {
					g_job.epilogue(g_job.epilogue_arg, u0, u1, tid);
				}
			}
		}
		if (g_pprof.enabled) {
			g_pprof.mm_busy[tid] += k_cycle_get_64() - busy0;
		}
	}
}

static void tp_worker_entry(void *p1, void *p2, void *p3)
{
	ARG_UNUSED(p2);
	ARG_UNUSED(p3);
	uint32_t tid = (uint32_t)(uintptr_t)p1;
	uint64_t my_gen = 0;

	for (;;) {
		k_sem_take(&g_worker_sems[tid], K_FOREVER);
		/*
		 * On HVF, keep guest timer and IPI work outside the active worker session.
		 */
		unsigned int irq_key = IS_ENABLED(CONFIG_LLM_HVF) ? arch_irq_lock() : 0;

		for (;;) {
			uint64_t cur_gen;
			uint32_t spins = 0;
			while ((cur_gen = atomic_load_explicit(&g_job.gen, memory_order_acquire)) ==
			       my_gen) {
				tp_wait_backoff(&spins);
			}
			my_gen = cur_gen;

			uint32_t jtype = g_job.type;
			if (jtype == TP_JOB_SLEEP) {
				atomic_store_explicit(&g_done[tid].gen, my_gen, memory_order_release);
				tp_signal_if_sleeping();
				break;
			}
			if (jtype == TP_JOB_WAKE) {
				atomic_store_explicit(&g_done[tid].gen, my_gen, memory_order_release);
				tp_signal_if_sleeping();
				continue;
			}

			const uint8_t *pf_W = g_job.pf_W;
			const uint64_t pf_M = g_job.pf_M;
			const uint64_t pf_K = g_job.pf_K;
			const uint32_t nt = g_job.n_threads;

			run_work(tid);
			atomic_store_explicit(&g_done[tid].gen, my_gen, memory_order_release);
			tp_signal_if_sleeping();

			/* Use idle time until the next job to pull the next weights into L2 */
			if (pf_W && tid < nt) {
				uint64_t off = 0;
				while (atomic_load_explicit(&g_job.gen, memory_order_relaxed) == my_gen &&
				       prefetch_step(pf_W, pf_M, pf_K, tid, nt, &off)) {
				}
			}
		}
		if (IS_ENABLED(CONFIG_LLM_HVF)) {
			arch_irq_unlock(irq_key);
		}
	}
}

int tp_init(uint32_t max_threads)
{
	uint32_t cpus = arch_num_cpus();

	if (max_threads == 0 || max_threads > cpus) {
		max_threads = cpus;
	}
	if (max_threads > LLM_MAX_THREADS) {
		max_threads = LLM_MAX_THREADS;
	}

	g_max_threads = max_threads;
	g_cur_threads = max_threads;
	g_is_active = false;
	atomic_store(&g_job.gen, 0);

	for (uint32_t i = 1; i < g_max_threads; i++) {
		atomic_store(&g_done[i].gen, 0);
		k_sem_init(&g_worker_sems[i], 0, 1);

		k_tid_t tid = k_thread_create(&g_worker_threads[i],
					      g_worker_stacks[i],
					      TP_WORKER_STACK_SIZE,
					      tp_worker_entry,
					      (void *)(uintptr_t)i, NULL, NULL,
					      K_PRIO_COOP(2), 0, K_FOREVER);
#ifdef CONFIG_SCHED_CPU_MASK
#ifdef CONFIG_LLM_RK3588
		int cpu = llm_rk3588_cpu(i);
#else
		int cpu = (int)i;
#endif
		int err = k_thread_cpu_pin(tid, cpu);

		if (err) {
			for (uint32_t j = 1; j <= i; ++j) {
				k_thread_abort(&g_worker_threads[j]);
			}
			g_max_threads = 1;
			g_cur_threads = 1;
			return err;
		}
#endif
		k_thread_start(tid);
	}
	return 0;
}

void tp_set_threads(uint32_t n_threads)
{
	if (n_threads < 1) {
		n_threads = 1;
	}
	if (n_threads > g_max_threads) {
		n_threads = g_max_threads;
	}
	g_cur_threads = n_threads;
}

uint32_t tp_get_threads(void)
{
	return g_cur_threads;
}

void tp_set_next(const void *W, uint64_t M, uint64_t K)
{
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		g_next_W = NULL;
		return;
	}
#endif
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	if (g_llm.w4_enabled) {
		g_next_W = NULL;
		return;
	}
#endif
	g_next_W = g_llm.packed_weights ? (const uint8_t *)W : NULL;
	g_next_M = M;
	g_next_K = K;
}

void tp_enter_active(void)
{
	if (g_cur_threads <= 1 || g_is_active) {
		return;
	}
	uint64_t wake_gen = atomic_load_explicit(&g_job.gen, memory_order_relaxed) + 1;
	g_job.type = TP_JOB_WAKE;
	g_job.n_threads = g_cur_threads;
	atomic_store_explicit(&g_job.gen, wake_gen, memory_order_release);
	tp_signal_if_sleeping();

	for (uint32_t i = 1; i < g_cur_threads; i++) {
		k_sem_give(&g_worker_sems[i]);
	}
	for (uint32_t i = 1; i < g_cur_threads; i++) {
		wait_until_done(i, wake_gen);
	}
	g_is_active = true;
}

void tp_leave_active(void)
{
	if (!g_is_active) {
		return;
	}
	uint64_t sleep_gen = atomic_load_explicit(&g_job.gen, memory_order_relaxed) + 1;
	g_job.type = TP_JOB_SLEEP;
	g_job.n_threads = g_cur_threads;
	atomic_store_explicit(&g_job.gen, sleep_gen, memory_order_release);
	tp_signal_if_sleeping();

	for (uint32_t i = 1; i < g_cur_threads; i++) {
		wait_until_done(i, sleep_gen);
	}
	g_is_active = false;
}

static void dispatch_and_wait(void)
{
	uint32_t nt = g_cur_threads;
	uint64_t next_gen = atomic_load_explicit(&g_job.gen, memory_order_relaxed) + 1;

	g_job.n_threads = nt;
	g_job.pf_W = g_next_W;
	g_job.pf_M = g_next_M;
	g_job.pf_K = g_next_K;
	if (g_job.type == TP_JOB_MATMUL) {
		for (uint32_t i = 0; i < nt; i++) {
			uint64_t u0, u1;
			compute_static_slice(g_job.units, i, nt, 1ULL, &u0, &u1);
			g_rng[i].next = u0;
			g_rng[i].end = u1;
			g_rng[i].chunk = IS_ENABLED(CONFIG_LLM_BLOCK_DOT) && g_job.batch
				? 1 : MAX(1ULL, (u1 - u0) / TP_STEAL_PARTS);
		}
	}
	atomic_store_explicit(&g_tp_in_dispatch, true, memory_order_release);
	atomic_store_explicit(&g_job.gen, next_gen, memory_order_release);
	if (g_pprof.enabled) {
		g_pprof.dispatches++;
	}

	uint64_t ts0 = g_prof.enabled ? k_cycle_get_64() : 0;
	tp_signal_if_sleeping();
	uint64_t ts1 = g_prof.enabled ? k_cycle_get_64() : 0;

	run_work(0);

	uint64_t tw0 = g_prof.enabled ? k_cycle_get_64() : 0;
	if (g_job.pf_W) {
		/* Prefetch cpu0's next slice in small batches while workers finish */
		uint64_t off = 0;
		for (uint32_t i = 1; i < nt; i++) {
			while (atomic_load_explicit(&g_done[i].gen, memory_order_acquire) != next_gen &&
			       prefetch_step(g_job.pf_W, g_job.pf_M, g_job.pf_K, 0, nt, &off)) {
			}
		}
	}
	for (uint32_t i = 1; i < nt; i++) {
		wait_until_done(i, next_gen);
	}
	atomic_store_explicit(&g_tp_in_dispatch, false, memory_order_release);
	if (g_prof.enabled) {
		uint64_t tw1 = k_cycle_get_64();
		g_prof.cyc_tp_sev += (ts1 - ts0);
		g_prof.cyc_tp_cpu0 += (tw0 - ts1);
		g_prof.cyc_tp_wait += (tw1 - tw0);
		g_prof.tp_calls++;
	}
}

void tp_run_parallel(void (*work)(void *, uint32_t, uint32_t), void *arg)
{
	if (g_cur_threads == 1) {
		work(arg, 0, 1);
		return;
	}

	bool was_active = g_is_active;
	tp_enter_active();
	g_job.type = TP_JOB_PARALLEL;
	g_job.parallel_work = work;
	g_job.parallel_arg = arg;
	dispatch_and_wait();
	if (!was_active) {
		tp_leave_active();
	}
}

static bool is_worker_thread(void)
{
	k_tid_t cur = k_current_get();

	for (uint32_t i = 1; i < g_max_threads; i++) {
		if (cur == &g_worker_threads[i]) {
			return true;
		}
	}
	return false;
}

struct par_for_ctx {
	void (*fn)(void *arg, uint32_t start, uint32_t end);
	void *arg;
	uint32_t count;
	uint32_t active_nt;
};

static void par_for_work(void *v, uint32_t tid, uint32_t nt)
{
	const struct par_for_ctx *ctx = v;
	uint32_t use_nt = MIN(nt, ctx->active_nt);

	if (tid >= use_nt) {
		return;
	}
	uint32_t start = (uint32_t)((uint64_t)ctx->count * tid / use_nt);
	uint32_t end = (uint32_t)((uint64_t)ctx->count * (tid + 1U) / use_nt);

	if (start < end) {
		ctx->fn(ctx->arg, start, end);
	}
}

void llm_parallel_for(uint32_t count, uint32_t max_threads,
		      void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
{
	if (!fn || count == 0U) {
		return;
	}
	if (count <= 1U || max_threads <= 1U || g_cur_threads <= 1U || is_worker_thread() ||
	    atomic_load_explicit(&g_tp_in_dispatch, memory_order_acquire) ||
	    atomic_exchange_explicit(&g_par_for_busy, true, memory_order_acquire)) {
		fn(arg, 0U, count);
		return;
	}

	uint32_t nt = MIN(g_cur_threads, MIN(max_threads, count));

	if (nt <= 1U) {
		atomic_store_explicit(&g_par_for_busy, false, memory_order_release);
		fn(arg, 0U, count);
		return;
	}

	struct par_for_ctx ctx = {
		.fn = fn,
		.arg = arg,
		.count = count,
		.active_nt = nt,
	};

	tp_run_parallel(par_for_work, &ctx);
	atomic_store_explicit(&g_par_for_busy, false, memory_order_release);
}

#ifdef CONFIG_LLM_RKNPU
struct dense_epilogue_ctx {
	tp_epilogue_fn fn;
	void *arg;
	uint64_t units;
};

static void dense_epilogue_work(void *v, uint32_t tid, uint32_t nt)
{
	const struct dense_epilogue_ctx *ctx = v;
	uint64_t u0, u1;

	compute_static_slice(ctx->units, tid, nt, 1ULL, &u0, &u1);
	if (u0 < u1) {
		ctx->fn(ctx->arg, u0, u1, tid);
	}
}

static void run_dense_epilogue(const struct tp_matmul_desc *d)
{
	if (rknpu_runtime_dense_error() || !d->epilogue) {
		return;
	}
	if (d->n_pieces == 3U) {
		rknpu_trace_npu(OP_NPU_ATTN);
	}
	if (g_cur_threads > 1U && d->units >= 2ULL) {
		struct dense_epilogue_ctx ctx = {
			.fn = d->epilogue,
			.arg = d->epilogue_arg,
			.units = d->units,
		};
		tp_run_parallel(dense_epilogue_work, &ctx);
	} else {
		d->epilogue(d->epilogue_arg, 0, d->units, 0);
	}
}
#endif

static void run_matmul(const struct tp_matmul_desc *d, const int8_t *xq, const float *xs,
		       uint32_t batch, uint64_t ldo, uint32_t tokens, uint32_t sme_workers)
{
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense()) {
		if (!rknpu_runtime_dense_wants_f32()) {
			/* Legacy Q8_0 single-core mode does not use workers during DMA. */
			tp_leave_active();
		}
		uint32_t rows = 0;
		for (uint32_t p = 0; p < d->n_pieces; ++p) {
			rows += d->piece_rows[p] * d->units;
		}
		rknpu_runtime_linear(d->W, xq, xs + batch * (d->K / 32), d->out, tokens,
				     d->K, rows, batch ? ldo : rows);
		run_dense_epilogue(d);
		return;
	}
#endif
	g_job.type = TP_JOB_MATMUL;
	g_job.W = d->W;
	g_job.out = d->out;
	g_job.K = d->K;
	g_job.units = d->units;
	/* Reuse each packed tile across token groups while it fits in L1. */
	bool tile = IS_ENABLED(CONFIG_LLM_BLOCK_DOT) && batch && d->n_pieces == 1 &&
		    d->piece_rows[0] == TP_ROW_ALIGN && !d->epilogue;
	uint64_t tile_rows = d->K > 1024 ? 8U : 16U;
	if (tile) {
		g_job.units *= TP_ROW_ALIGN / tile_rows;
	}
	g_job.n_pieces = d->n_pieces;
	for (uint32_t p = 0; p < d->n_pieces; p++) {
		g_job.piece_off[p] = d->piece_off[p];
		g_job.piece_rows[p] = tile ? tile_rows : d->piece_rows[p];
	}
	g_job.epilogue = d->epilogue;
	g_job.epilogue_arg = d->epilogue_arg;
	g_job.batch = batch;
	g_job.tokens = tokens;
	g_job.sme_workers = sme_workers;
	g_job.ldo = ldo;
	g_job.xq = xq;
	g_job.xs = xs;

	if (g_cur_threads <= 1) {
		g_job.n_threads = 1;
		g_rng[0].next = 0;
		g_rng[0].end = g_job.units;
		g_rng[0].chunk = g_job.units;
		run_work(0);
		return;
	}
	dispatch_and_wait();
}

static inline struct tp_matmul_desc plain_desc(const void *W, float *out, uint64_t M, uint64_t K)
{
	struct tp_matmul_desc d = {
		.W = W, .out = out, .K = K, .units = M / TP_ROW_ALIGN, .n_pieces = 1,
		.piece_off = { 0 }, .piece_rows = { TP_ROW_ALIGN },
	};
	return d;
}

void tp_matmul_q8_0_fused(const struct tp_matmul_desc *d, const float *x)
{
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense() && rknpu_runtime_dense_wants_f32()) {
		uint32_t rows = 0;

		for (uint32_t p = 0; p < d->n_pieces; ++p) {
			rows += d->piece_rows[p] * d->units;
		}
		rknpu_runtime_linear_f32(d->W, x, d->K, d->out, 1U, d->K, rows, rows, false);
		run_dense_epilogue(d);
		return;
	}
#endif
	uint64_t tq0 = g_prof.enabled ? k_cycle_get_64() : 0;
	RKNPU_TRACE_CPU(OP_QUANT, 1U,
			quantize_x_q8_0_arm64(x, g_llm.buf_xq, g_llm.buf_xs, d->K));
	if (g_prof.enabled) {
		g_prof.cyc_tp_quant += (k_cycle_get_64() - tq0);
	}
	run_matmul(d, g_llm.buf_xq, g_llm.buf_xs, 0, 0, 1, 0);
}

void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64_t M, uint64_t K)
{
	struct tp_matmul_desc d = plain_desc(W, out, M, K);
	tp_matmul_q8_0_fused(&d, x);
}

void tp_matmul_q8_0_quantized(const struct tp_matmul_desc *d, const int8_t *xq, const float *xs)
{
	run_matmul(d, xq, xs, 0, 0, 1, 0);
}

struct quant_batch {
	const float *x;
	uint64_t     ldx;
	uint64_t     K;
	uint32_t     count;
	uint32_t     batch;
	bool         mix_sme;
};

/* Quantize whole token groups and build the [group][block][4] scale layout */
static void quant_batch_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct quant_batch *qb = arg;
	const uint64_t K = qb->K;
	const uint64_t nb = K / 32ULL;
	float *xs4 = g_llm.prefill_xs;
	float *xs1 = xs4 + qb->batch * nb;
	uint64_t g0, g1;

	compute_static_slice(qb->batch / PREFILL_GROUP, tid, nt, 1ULL, &g0, &g1);
	for (uint64_t g = g0; g < g1; g++) {
		uint32_t tg = (uint32_t)g * PREFILL_GROUP;
		for (uint32_t t = tg; t < tg + PREFILL_GROUP; t++) {
			int8_t *xq = g_llm.prefill_xq + (uint64_t)t * K;
			float *xs = xs1 + (uint64_t)t * nb;
			if (t < qb->count) {
				quantize_x_q8_0_arm64(qb->x + (uint64_t)t * qb->ldx, xq, xs, K);
			} else {
				/* Pad tokens are zero and produce ignored output rows */
				memset(xq, 0, K);
				memset(xs, 0, nb * sizeof(float));
			}
		}
		float *dst = xs4 + g * 4U * nb;
		const float *src = xs1 + (uint64_t)tg * nb;
		for (uint64_t b = 0; b < nb; b++) {
			for (uint32_t t = 0; t < PREFILL_GROUP; t++) {
				dst[b * 4U + t] = src[t * nb + b];
			}
		}
	}
}

#ifdef CONFIG_LLM_SME_PREFILL
static void quant_sme_work(void *arg, uint32_t tid, uint32_t nt)
{
	const struct quant_batch *qb = arg;
	const uint64_t K = qb->K;
	const uint64_t blocks = K / 32;
	float *grouped = g_llm.prefill_xs;
	float *scales = grouped + qb->batch * blocks;
	uint64_t b0 = blocks * tid / nt;
	uint64_t b1 = blocks * (tid + 1) / nt;
	if (b0 == b1) {
		return;
	}
	uint32_t limit = qb->mix_sme ? qb->batch : qb->count;
	for (uint32_t t = 0; t < limit; t++) {
		int8_t *xq = g_llm.prefill_xq + t * K + b0 * 32;
		float *xs = scales + t * blocks + b0;
		if (t < qb->count) {
			quantize_x_q8_0_arm64(qb->x + t * qb->ldx + b0 * 32, xq, xs, (b1 - b0) * 32);
		} else {
			memset(xq, 0, (b1 - b0) * 32);
			memset(xs, 0, (b1 - b0) * sizeof(float));
		}
	}
	for (uint64_t b = b0; b < b1; b++) {
		struct sme_input_block *dst = g_llm.prefill_sme + b;
		for (uint32_t t = 0; t < qb->count; t++) {
			const int8_t *src = g_llm.prefill_xq + t * K + b * 32;
			for (uint32_t p = 0; p < 8; p++) {
				memcpy(&dst->operands[p][t], src + p * 4, 4);
			}
			dst->scales[t] = scales[t * blocks + b];
		}
		for (uint32_t p = 0; p < 8; p++) {
			memset(dst->operands[p] + qb->count, 0,
			       (LLM_SME_TOKENS - qb->count) * sizeof(dst->operands[p][0]));
		}
		memset(dst->scales + qb->count, 0, (LLM_SME_TOKENS - qb->count) * sizeof(float));
		if (qb->mix_sme) {
			for (uint32_t g = 0; g < qb->batch / PREFILL_GROUP; g++) {
				float *group = grouped + (g * blocks + b) * 4;
				for (uint32_t t = 0; t < PREFILL_GROUP; t++) {
					group[t] = scales[(g * PREFILL_GROUP + t) * blocks + b];
				}
			}
		}
	}
}
#endif

void tp_matmul_q8_0_batch(const void *W, const float *x, uint64_t ldx, float *out, uint64_t ldo,
			  uint64_t M, uint64_t K, uint32_t count)
{
	if (count == 1) {
		tp_matmul_q8_0(W, x, out, M, K);
		return;
	}
#ifdef CONFIG_LLM_RKNPU
	if (rknpu_runtime_dense() && rknpu_runtime_dense_wants_f32()) {
		rknpu_runtime_linear_f32(W, x, ldx, out, count, (uint32_t)K, (uint32_t)M,
					 (uint32_t)ldo, false);
		return;
	}
#endif

	struct quant_batch qb = {
		.x = x, .ldx = ldx, .K = K, .count = count,
		.batch = (count + PREFILL_GROUP - 1U) / PREFILL_GROUP * PREFILL_GROUP,
	};

	struct tp_matmul_desc d = plain_desc(W, out, M, K);

	uint32_t sme_workers = 0;
	void (*quantize)(void *, uint32_t, uint32_t) = quant_batch_work;
#ifdef CONFIG_LLM_SME_PREFILL
	bool use_sme = g_llm.prefill_sme && count >= 6 && count <= LLM_SME_TOKENS && K <= 4096;
	/* Keep two workers on NEON at 4T to limit contention for the matrix unit. */
	sme_workers = use_sme ? MIN(g_cur_threads, 2U) : 0;
	qb.mix_sme = sme_workers > 0 && sme_workers < g_cur_threads;
	if (use_sme) {
		quantize = quant_sme_work;
	}
#endif
	uint64_t tq0 = g_pprof.enabled ? k_cycle_get_64() : 0;

	RKNPU_TRACE_CPU(OP_QUANT, count, tp_run_parallel(quantize, &qb));
	if (g_pprof.enabled) {
		g_pprof.cyc[PF_QUANT] += k_cycle_get_64() - tq0;
	}
	run_matmul(&d, g_llm.prefill_xq, g_llm.prefill_xs, qb.batch, ldo, count, sme_workers);
}
