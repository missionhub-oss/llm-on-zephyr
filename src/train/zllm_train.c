/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_train.h"
#include "zllm_train_tui.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "cpu_ops.h"

#ifdef __ZEPHYR__
#include <zephyr/kernel.h>
#ifdef CONFIG_SHELL
#include <zephyr/shell/shell.h>
#endif
#include "llm_engine.h"
#ifdef CONFIG_LLM_RKNPU
#include "rknpu_device.h"
#include "rknpu_matmul.h"
#endif
#else
#include <time.h>
#endif

#define TRN_ALIGN64(x) (((size_t)(x) + 63U) & ~(size_t)63U)
#define TRN_PI         3.14159265358979323846
#define TRN_TWO_PI     6.28318530717958647692
#define TRN_INV_2P53   1.1102230246251565e-16

/* ~8 KiB public-domain TinyShakespeare excerpt for zero-dependency on-device training. */
static const char k_embedded_shakespeare[] =
	"First Citizen:\n"
	"Before we proceed any further, hear me speak.\n"
	"\n"
	"All:\n"
	"Speak, speak.\n"
	"\n"
	"First Citizen:\n"
	"You are all resolved rather to die than to famish?\n"
	"\n"
	"All:\n"
	"Resolved. resolved.\n"
	"\n"
	"First Citizen:\n"
	"First, you know Caius Marcius is chief enemy to the people.\n"
	"\n"
	"All:\n"
	"We know't, we know't.\n"
	"\n"
	"First Citizen:\n"
	"Let us kill him, and we'll have corn at our own price.\n"
	"Is't a verdict?\n"
	"\n"
	"All:\n"
	"No more talking on't; let it be done: away, away!\n"
	"\n"
	"Second Citizen:\n"
	"One word, good citizens.\n"
	"\n"
	"First Citizen:\n"
	"We are accounted poor citizens, the patricians good.\n"
	"What authority surfeits on would relieve us: if they\n"
	"would yield us but the superfluity, while it were\n"
	"wholesome, we might guess they relieved us humanely;\n"
	"but they think we are too dear: the leanness that\n"
	"afflicts us, the object of our misery, is as an\n"
	"inventory to particularise their abundance; our\n"
	"sufferance is a gain to them. Let us revenge this with\n"
	"our pikes, ere we become rakes: for the gods know I\n"
	"speak this in hunger for bread, not in thirst for revenge.\n"
	"\n"
	"ROMEO:\n"
	"He jests at scars that never felt a wound.\n"
	"But, soft! what light through yonder window breaks?\n"
	"It is the east, and Juliet is the sun.\n"
	"Arise, fair sun, and kill the envious moon,\n"
	"Who is already sick and pale with grief,\n"
	"That thou her maid art far more fair than she:\n"
	"Be not her maid, since she is envious;\n"
	"Her vestal livery is but sick and green\n"
	"And none but fools do wear it; cast it off.\n"
	"It is my lady, O, it is my love!\n"
	"O, that she knew she were!\n"
	"She speaks yet she says nothing: what of that?\n"
	"Her eye discourses; I will answer it.\n"
	"I am too bold, 'tis not to me she speaks:\n"
	"Two of the fairest stars in all the heaven,\n"
	"Having some business, do entreat her eyes\n"
	"To twinkle in their spheres till they return.\n"
	"\n"
	"JULIET:\n"
	"O Romeo, Romeo! wherefore art thou Romeo?\n"
	"Deny thy father and refuse thy name;\n"
	"Or, if thou wilt not, be but sworn my love,\n"
	"And I'll no longer be a Capulet.\n"
	"\n"
	"ROMEO:\n"
	"Shall I hear more, or shall I speak at this?\n"
	"\n"
	"JULIET:\n"
	"'Tis but thy name that is my enemy;\n"
	"Thou art thyself, though not a Montague.\n"
	"What's Montague? it is nor hand, nor foot,\n"
	"Nor arm, nor face, nor any other part\n"
	"Belonging to a man. O, be some other name!\n"
	"What's in a name? that which we call a rose\n"
	"By any other name would smell as sweet;\n"
	"So Romeo would, were he not Romeo call'd,\n"
	"Retain that dear perfection which he owes\n"
	"Without that title. Romeo, doff thy name,\n"
	"And for that name which is no part of thee\n"
	"Take all myself.\n"
	"\n"
	"ROMEO:\n"
	"I take thee at thy word:\n"
	"Call me but love, and I'll be new baptized;\n"
	"Henceforth I never will be Romeo.\n"
	"\n"
	"JULIET:\n"
	"What man art thou that thus bescreen'd in night\n"
	"So stumblest on my counsel?\n"
	"\n"
	"ROMEO:\n"
	"By a name I know not how to tell thee who I am:\n"
	"My name, dear saint, is hateful to myself,\n"
	"Because it is an enemy to thee;\n"
	"Had I it written, I would tear the word.\n"
	"\n"
	"JULIET:\n"
	"My ears have not yet drunk a hundred words\n"
	"Of that tongue's utterance, yet I know the sound:\n"
	"Art thou not Romeo and a Montague?\n"
	"\n"
	"ROMEO:\n"
	"Neither, fair saint, if either thee dislike.\n"
	"\n"
	"KING RICHARD:\n"
	"Now is the winter of our discontent\n"
	"Made glorious summer by this sun of York;\n"
	"And all the clouds that lour'd upon our house\n"
	"In the deep bosom of the ocean buried.\n"
	"Now are our brows bound with victorious wreaths;\n"
	"Our bruised arms hung up for monuments;\n"
	"Our stern alarums changed to merry meetings,\n"
	"Our dreadful marches to delightful measures.\n"
	"Grim-visaged war hath smooth'd his wrinkled front;\n"
	"And now, instead of mounting barbed steeds\n"
	"To fright the souls of fearful adversaries,\n"
	"He capers nimbly in a lady's chamber\n"
	"To the lascivious pleasing of a lute.\n"
	"\n"
	"CLARENCE:\n"
	"Good day, my lord; what means this armed guard\n"
	"That waits upon your grace?\n"
	"\n"
	"KING RICHARD:\n"
	"His majesty, tendering my person's safety,\n"
	"Hath appointed this conduct to convey me to the Tower.\n"
	"\n"
	"CLARENCE:\n"
	"Upon what cause?\n"
	"\n"
	"KING RICHARD:\n"
	"Because my name is George. Alack, my lord,\n"
	"That fault is none of yours; he should, for that,\n"
	"Commit your godfathers: O, belike his majesty\n"
	"Hath some intent that you shall be new-christen'd\n"
	"In the Tower. But what's the matter, Clarence?\n"
	"May I know?\n"
	"\n"
	"MENENIUS:\n"
	"Either you must confess yourselves wondrous malicious,\n"
	"Or be accused of folly. I shall tell you a pretty tale:\n"
	"it may be you have heard it; but, since it serves my\n"
	"purpose, I will venture to stale 't a little more.\n"
	"\n"
	"First Citizen:\n"
	"Well, I'll hear it, sir: yet you must not think to\n"
	"fob off our disgrace with a tale: but, an 't please\n"
	"you, deliver.\n"
	"\n"
	"MENENIUS:\n"
	"There was a time when all the body's members\n"
	"Rebell'd against the belly, thus accused it:\n"
	"That only like a gulf it did remain\n"
	"I' the midst o' the body, idle and unactive,\n"
	"Still cupboarding the viand, never bearing\n"
	"Like labour with the rest, where the other instruments\n"
	"Did see and hear, devise, instruct, walk, feel,\n"
	"And, mutually participate, did minister\n"
	"Unto the appetite and affection common\n"
	"Of the whole body. The belly answer'd--\n"
	"\n"
	"First Citizen:\n"
	"Well, sir, what answer made the belly?\n"
	"\n"
	"MENENIUS:\n"
	"Sir, I shall tell you. With a kind of smile,\n"
	"Which ne'er came from the lungs, but even thus--\n"
	"For, look you, I may make the belly smile\n"
	"As well as speak--it tauntingly replied\n"
	"To the discontented members, the mutinous parts\n"
	"That envied his receipt; even so most fitly\n"
	"As you malign our senators for that\n"
	"They are not such as you.\n"
	"\n"
	"BENVOLIO:\n"
	"I pray thee, good Mercutio, let's retire:\n"
	"The day is hot, the Capulets abroad,\n"
	"And, if we meet, we shall not scape a brawl;\n"
	"For now, these hot days, is the mad blood stirring.\n"
	"\n"
	"MERCUTIO:\n"
	"Thou art like one of those fellows that when he\n"
	"enters the confines of a tavern claps me his sword\n"
	"upon the table and says 'God send me no need of thee!'\n"
	"and by the operation of the second cup draws it on\n"
	"the drawer, when indeed there is no need.\n"
	"\n"
	"BENVOLIO:\n"
	"Am I like such a fellow?\n"
	"\n"
	"MERCUTIO:\n"
	"Come, come, thou art as hot a Jack in thy mood as\n"
	"any in Italy, and as soon moved to be moody, and as\n"
	"soon moody to be moved.\n"
	"\n"
	"BENVOLIO:\n"
	"And what to?\n"
	"\n"
	"MERCUTIO:\n"
	"Nay, an there were two such, we should have none\n"
	"shortly, for one would kill the other. Thou! why,\n"
	"thou wilt quarrel with a man that hath a hair more,\n"
	"or a hair less, in his beard, than thou hast: thou\n"
	"wilt quarrel with a man for cracking nuts, having no\n"
	"other reason but because thou hast hazel eyes.\n"
	"\n"
	"DUKE VINCENTIO:\n"
	"Of government the properties to unfold,\n"
	"Would seem in me to affect speech and discourse;\n"
	"Since I am put to know that your own science\n"
	"Exceeds, in that, the lists of all advice\n"
	"My strength can give you: then no more remains,\n"
	"But that to your sufficiency as your worth is able,\n"
	"And let them work. The nature of our people,\n"
	"Our city's institutions, and the terms\n"
	"For common justice, you're as pregnant in\n"
	"As art and practice hath enriched any\n"
	"That we remember. There is our commission,\n"
	"From which we would not have you warp. Call hither,\n"
	"I say, bid come before us Angelo.\n"
	"What figure of us think you he will bear?\n"
	"For you must know, we have with special soul\n"
	"Elected him our absence to supply,\n"
	"Lent him our terror, dress'd him with our love,\n"
	"And given his deputation all the organs\n"
	"Of our own power: what think you of it?\n"
	"\n"
	"ESCALUS:\n"
	"If any in Vienna be of worth\n"
	"To undergo such ample grace and honour,\n"
	"It is Lord Angelo.\n"
	"\n"
	"PRINCE:\n"
	"Rebellious subjects, enemies to peace,\n"
	"Profaners of this neighbour-stained steel,--\n"
	"Will they not hear? What, ho! you men, you beasts,\n"
	"That quench the fire of your pernicious rage\n"
	"With purple fountains issuing from your veins,\n"
	"On pain of torture, from those bloody hands\n"
	"Throw your mistemper'd weapons to the ground,\n"
	"And hear the sentence of your moved prince.\n"
	"Three civil brawls, bred of an airy word,\n"
	"By thee, old Capulet, and Montague,\n"
	"Have thrice disturb'd the quiet of our streets,\n"
	"And made Verona's ancient citizens\n"
	"Cast by their grave beseeming ornaments,\n"
	"To wield old partisans, in hands as old,\n"
	"Canker'd with peace, to part your canker'd hate:\n"
	"If ever you disturb our streets again,\n"
	"Your lives shall pay the forfeit of the peace.\n";

static uint8_t g_custom_corpus[ZLLM_TRAIN_CORPUS_CAP];
static size_t  g_custom_corpus_len;

/* Compact static buffer used only when zllm_train_selftest() is called without external ws. */
static uint8_t g_train_selftest_ws[960U * 1024U] __attribute__((aligned(64)));

static uint64_t trn_now_ns(void)
{
#ifdef __ZEPHYR__
	return k_cyc_to_ns_floor64(k_cycle_get_64());
#else
	struct timespec ts;

	(void)clock_gettime(CLOCK_MONOTONIC, &ts);
	return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
#endif
}

static void trn_log(const struct shell *sh, const char *fmt, ...)
{
	char line[256];
	va_list ap;

	va_start(ap, fmt);
	int n = vsnprintf(line, sizeof(line), fmt, ap);

	va_end(ap);
	if (n <= 0) {
		return;
	}
#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	(void)printf("%s\n", line);
}

static uint64_t trn_rng_next(uint64_t *state)
{
	uint64_t x = *state;

	if (x == 0ULL) {
		x = 0x9E3779B97F4A7C15ULL;
	}
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	*state = x;
	return x * 0x2545F4914F6CDD1DULL;
}

static uint64_t trn_fnv1a_64(const uint8_t *data, size_t len)
{
	uint64_t h = 14695981039346656037ULL;

	for (size_t i = 0U; i < len; i++) {
		h ^= (uint64_t)data[i];
		h *= 1099511628211ULL;
	}
	return h;
}

static void trn_init_normal(float *dst, uint64_t n, float std, uint64_t *rng)
{
	double dstd = (double)std;
	uint64_t i = 0ULL;

	while (i < n) {
		double u1 = (double)((trn_rng_next(rng) >> 11) + 1ULL) * TRN_INV_2P53;
		double u2 = (double)(trn_rng_next(rng) >> 11) * TRN_INV_2P53;
		double r = sqrt(-2.0 * log(u1)) * dstd;
		double ang = TRN_TWO_PI * u2;

		dst[i++] = (float)(r * cos(ang));
		if (i < n) {
			dst[i++] = (float)(r * sin(ang));
		}
	}
}

void zllm_train_cfg_default_tiny(struct zllm_train_cfg *cfg)
{
	if (!cfg) {
		return;
	}
	memset(cfg, 0, sizeof(*cfg));
	cfg->n_layer = 2U;
	cfg->d_model = 64U;
	cfg->n_head = 4U;
	cfg->d_ff = 192U;
	cfg->vocab_size = 0U; /* Auto-discover (~65 chars for TinyShakespeare). */
	cfg->seq_len = 64U;
	cfg->batch_size = 4U;
	cfg->steps = 200U;
	cfg->stop_after = 0U;
	cfg->warmup_steps = UINT32_MAX;
	cfg->eval_every = 20U;
	cfg->eval_batches = 4U;
	cfg->sample_every = 50U;
	cfg->sample_tokens = 120U;
	cfg->lr_max = 2.0e-3f;
	cfg->weight_decay = 0.1f;
	cfg->grad_clip = 1.0f;
	cfg->rms_eps = 1.0e-5f;
	cfg->rope_theta = 10000.0f;
	cfg->sample_temp = 0.8f;
	cfg->sample_topp = 0.95f;
	cfg->seed = 42ULL;
	cfg->use_tui = true;
	cfg->use_npu = false;
	cfg->save_state = true;
	cfg->prompt = "ROMEO:\n";
}

void zllm_train_cfg_default_rk3588(struct zllm_train_cfg *cfg)
{
	zllm_train_cfg_default_tiny(cfg);
	if (!cfg) {
		return;
	}
	cfg->n_layer = 6U;
	cfg->d_model = 192U;
	cfg->n_head = 6U;
	cfg->d_ff = 512U;
	cfg->seq_len = 128U;
	cfg->batch_size = 16U;
	cfg->steps = 400U;
	cfg->eval_every = 40U;
	cfg->eval_batches = 10U;
	cfg->sample_every = 100U;
	cfg->sample_tokens = 160U;
	cfg->weight_decay = 0.15f;
}

void zllm_train_corpus_reset(void)
{
	g_custom_corpus_len = 0U;
}

int zllm_train_corpus_set(const uint8_t *bytes, size_t len)
{
	if (!bytes || len == 0U) {
		return -EINVAL;
	}
	if (len > ZLLM_TRAIN_CORPUS_CAP) {
		return -ENOSPC;
	}
	memcpy(g_custom_corpus, bytes, len);
	g_custom_corpus_len = len;
	return 0;
}

int zllm_train_corpus_append(const uint8_t *bytes, size_t len)
{
	if (!bytes || len == 0U) {
		return -EINVAL;
	}
	if (g_custom_corpus_len + len > ZLLM_TRAIN_CORPUS_CAP) {
		return -ENOSPC;
	}
	memcpy(g_custom_corpus + g_custom_corpus_len, bytes, len);
	g_custom_corpus_len += len;
	return 0;
}

const uint8_t *zllm_train_corpus_get(size_t *len_out, bool *is_custom_out)
{
	if (g_custom_corpus_len > 0U) {
		if (len_out != NULL) {
			*len_out = g_custom_corpus_len;
		}
		if (is_custom_out != NULL) {
			*is_custom_out = true;
		}
		return g_custom_corpus;
	}
	if (len_out != NULL) {
		*len_out = sizeof(k_embedded_shakespeare) - 1U;
	}
	if (is_custom_out != NULL) {
		*is_custom_out = false;
	}
	return (const uint8_t *)k_embedded_shakespeare;
}

/* --------------------------------------------------------------------------
 * Deterministic Tiled ARM64 NEON + C11 SGEMM with Optional RKNPU2 Hook
 * -------------------------------------------------------------------------- */

struct sgemm_job {
	const float *A;
	const float *B;
	float       *C;
	uint32_t     M;
	uint32_t     N;
	uint32_t     K;
	uint32_t     flags;
};

static void sgemm_rows_nn(const float *A, const float *B, float *C,
			  uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			  bool beta_one)
{
	zllm_cpu_sgemm_rows_nn(A, B, C, m0, m1, N, K, beta_one);
}

static void sgemm_rows_nt(const float *A, const float *B, float *C,
			  uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			  bool beta_one)
{
	zllm_cpu_sgemm_rows_nt(A, B, C, m0, m1, N, K, beta_one);
}

static void sgemm_rows_tn(const float *A, const float *B, float *C,
			  uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			  bool beta_one)
{
	zllm_cpu_sgemm_rows_tn(A, B, C, m0, m1, M, N, K, beta_one);
}

static void sgemm_worker(void *arg, uint32_t m0, uint32_t m1)
{
	const struct sgemm_job *job = (const struct sgemm_job *)arg;
	bool beta_one = (job->flags & ZLLM_SGEMM_BETA_ONE) != 0U;
	bool trans_a = (job->flags & ZLLM_SGEMM_TRANS_A) != 0U;
	bool trans_b = (job->flags & ZLLM_SGEMM_TRANS_B) != 0U;

	if (trans_a) {
		sgemm_rows_tn(job->A, job->B, job->C, m0, m1, job->M, job->N, job->K, beta_one);
	} else if (trans_b) {
		sgemm_rows_nt(job->A, job->B, job->C, m0, m1, job->N, job->K, beta_one);
	} else {
		sgemm_rows_nn(job->A, job->B, job->C, m0, m1, job->N, job->K, beta_one);
	}
}

void zllm_sgemm(const float *A, const float *B, float *C,
		uint32_t M, uint32_t N, uint32_t K,
		uint32_t flags, bool use_npu)
{
	if (!A || !B || !C || M == 0U || N == 0U || K == 0U) {
		return;
	}

#if defined(__ZEPHYR__) && defined(CONFIG_LLM_RKNPU)
	/* Offload eligible C = A @ B^T projections to RK3588 RKNPU2 FP16->FP32 matmul. */
	if (use_npu &&
	    ((flags & ZLLM_SGEMM_TRANS_B) != 0U) &&
	    ((flags & ZLLM_SGEMM_TRANS_A) == 0U) &&
	    ((flags & ZLLM_SGEMM_BETA_ONE) == 0U) &&
	    M >= 16U && K >= 32U && N >= 32U &&
	    rknpu_active_core_mask() != 0U) {
		if (rknpu_matmul(A, B, C, (int)M, (int)K, (int)N) == 0) {
			return;
		}
	}
#else
	(void)use_npu;
#endif

	struct sgemm_job job = {
		.A = A,
		.B = B,
		.C = C,
		.M = M,
		.N = N,
		.K = K,
		.flags = flags,
	};

#ifdef __ZEPHYR__
	uint32_t nt = tp_get_threads();

	if (nt > 1U && M >= 16U && (uint64_t)M * N * K >= 16384ULL) {
		llm_parallel_for(M, nt, sgemm_worker, &job);
		return;
	}
#endif
	sgemm_worker(&job, 0U, M);
}

/* --------------------------------------------------------------------------
 * Layout, Workspace Planning, and Initialization
 * -------------------------------------------------------------------------- */

uint64_t zllm_train_param_count(uint32_t n_layer, uint32_t d_model,
				uint32_t d_ff, uint32_t vocab_size)
{
	uint64_t d = (uint64_t)d_model;
	uint64_t ff = (uint64_t)d_ff;
	uint64_t v = (uint64_t)vocab_size;
	uint64_t layer_params = 2ULL * d + 4ULL * d * d + 3ULL * d * ff;

	return v * d + (uint64_t)n_layer * layer_params + d + v * d;
}

static size_t trn_lact_stride_bytes(const struct zllm_train_cfg *cfg)
{
	size_t bt = (size_t)cfg->batch_size * (size_t)cfg->seq_len;
	size_t btd = bt * (size_t)cfg->d_model * sizeof(float);
	size_t btff = bt * (size_t)cfg->d_ff * sizeof(float);
	size_t btf = bt * sizeof(float);
	size_t probs = (size_t)cfg->batch_size * (size_t)cfg->n_head *
		       (size_t)cfg->seq_len * (size_t)cfg->seq_len * sizeof(float);

	size_t off = 0U;

	off = TRN_ALIGN64(off) + btd;   /* ln1_out */
	off = TRN_ALIGN64(off) + btf;   /* ln1_inv */
	off = TRN_ALIGN64(off) + btd;   /* q */
	off = TRN_ALIGN64(off) + btd;   /* k */
	off = TRN_ALIGN64(off) + btd;   /* v */
	off = TRN_ALIGN64(off) + probs; /* probs */
	off = TRN_ALIGN64(off) + btd;   /* att_out */
	off = TRN_ALIGN64(off) + btd;   /* x_mid */
	off = TRN_ALIGN64(off) + btd;   /* ln2_out */
	off = TRN_ALIGN64(off) + btf;   /* ln2_inv */
	off = TRN_ALIGN64(off) + btff;  /* gate */
	off = TRN_ALIGN64(off) + btff;  /* up */
	off = TRN_ALIGN64(off) + btff;  /* act */
	return TRN_ALIGN64(off);
}

size_t zllm_train_workspace_bytes(const struct zllm_train_cfg *cfg,
				  uint32_t vocab_size, size_t corpus_len,
				  bool sample_only)
{
	if (!cfg || cfg->n_layer == 0U || cfg->d_model == 0U ||
	    cfg->n_head == 0U || cfg->d_ff == 0U || cfg->seq_len == 0U ||
	    cfg->batch_size == 0U || vocab_size == 0U) {
		return 0U;
	}
	uint64_t n_params = zllm_train_param_count(cfg->n_layer, cfg->d_model,
						   cfg->d_ff, vocab_size);
	size_t param_blk = TRN_ALIGN64((size_t)n_params * sizeof(float));
	size_t total = sample_only ? param_blk : (4U * param_blk);

	size_t bt = (size_t)cfg->batch_size * (size_t)cfg->seq_len;
	size_t btd = bt * (size_t)cfg->d_model * sizeof(float);
	size_t btff = bt * (size_t)cfg->d_ff * sizeof(float);
	size_t btf = bt * sizeof(float);
	size_t hd = (size_t)(cfg->d_model / cfg->n_head);

	total += TRN_ALIGN64((size_t)(cfg->n_layer + 1U) * btd);
	total += TRN_ALIGN64((size_t)cfg->n_layer * trn_lact_stride_bytes(cfg));
	total += TRN_ALIGN64(btd);                                   /* final_out */
	total += TRN_ALIGN64(btf);                                   /* final_inv */
	total += TRN_ALIGN64(bt * (size_t)vocab_size * sizeof(float)); /* logits */
	total += TRN_ALIGN64(btf);                                   /* losses */

	if (!sample_only) {
		total += 5U * TRN_ALIGN64(btd);  /* dx, dtmp, dq, dk, dv */
		total += 3U * TRN_ALIGN64(btff); /* dgate, dup, dact */
	} else {
		total += TRN_ALIGN64(btd);       /* dtmp used in forward */
	}

	size_t rope_sz = (size_t)cfg->seq_len * (hd / 2U) * sizeof(float);

	total += 2U * TRN_ALIGN64(rope_sz);
	total += 2U * TRN_ALIGN64(bt * sizeof(uint32_t));
	total += TRN_ALIGN64((size_t)vocab_size * sizeof(float));
	if (corpus_len > 0U) {
		total += TRN_ALIGN64(corpus_len);
	}
	return TRN_ALIGN64(total + 64U);
}

size_t zllm_train_ckpt_bytes(uint64_t n_params, bool with_state)
{
	size_t base = ZLLM_CKPT_HDR_SIZE + ZLLM_CKPT_VOCAB_BYTES +
		      (size_t)n_params * sizeof(float);

	if (with_state) {
		base += ZLLM_CKST_HDR_SIZE + 2U * (size_t)n_params * sizeof(float);
	}
	return base;
}

static void *ws_carve(uint8_t *base, size_t cap, size_t *cursor, size_t bytes)
{
	size_t aligned = TRN_ALIGN64(*cursor);

	if (aligned + bytes > cap) {
		return NULL;
	}
	*cursor = aligned + bytes;
	return base + aligned;
}

static uint32_t trn_discover_vocab(const uint8_t *corpus, size_t len,
				   uint8_t id_to_byte[256], uint8_t byte_to_id[256])
{
	uint8_t present[256];

	memset(present, 0, sizeof(present));
	memset(id_to_byte, 0, 256U);
	memset(byte_to_id, 0xFF, 256U);

	for (size_t i = 0U; i < len; i++) {
		present[corpus[i]] = 1U;
	}
	uint32_t v = 0U;

	for (uint32_t b = 0U; b < 256U; b++) {
		if (present[b] != 0U) {
			id_to_byte[v] = (uint8_t)b;
			byte_to_id[b] = (uint8_t)v;
			v++;
		}
	}
	return v;
}

static void trn_precompute_rope(struct zllm_train_ctx *ctx)
{
	uint32_t half = ctx->head_dim / 2U;
	double theta = (double)ctx->cfg.rope_theta;

	for (uint32_t t = 0U; t < ctx->cfg.seq_len; t++) {
		float *c_row = ctx->rope_cos + (size_t)t * half;
		float *s_row = ctx->rope_sin + (size_t)t * half;

		for (uint32_t i = 0U; i < half; i++) {
			double inv_freq = pow(theta, -2.0 * (double)i / (double)ctx->head_dim);
			double ang = (double)t * inv_freq;

			c_row[i] = (float)cos(ang);
			s_row[i] = (float)sin(ang);
		}
	}
}

static void trn_init_weights(struct zllm_train_ctx *ctx)
{
	uint32_t D = ctx->cfg.d_model;
	uint32_t FF = ctx->cfg.d_ff;
	uint32_t L = ctx->cfg.n_layer;
	uint32_t V = ctx->vocab;
	float std_base = 0.02f;
	float std_res = std_base / sqrtf((float)(2U * L));

	trn_init_normal(ctx->params, (uint64_t)V * D, std_base, &ctx->rng);

	for (uint32_t l = 0U; l < L; l++) {
		float *lw = ctx->params + ctx->poff_layers + (uint64_t)l * ctx->layer_params;

		for (uint32_t d = 0U; d < D; d++) {
			lw[ctx->loff_ln1 + d] = 1.0f;
			lw[ctx->loff_ln2 + d] = 1.0f;
		}
		trn_init_normal(lw + ctx->loff_wq, (uint64_t)D * D, std_base, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wk, (uint64_t)D * D, std_base, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wv, (uint64_t)D * D, std_base, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wo, (uint64_t)D * D, std_res, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wgate, (uint64_t)FF * D, std_base, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wup, (uint64_t)FF * D, std_base, &ctx->rng);
		trn_init_normal(lw + ctx->loff_wdown, (uint64_t)D * FF, std_res, &ctx->rng);
	}

	float *fln = ctx->params + ctx->poff_final_ln;

	for (uint32_t d = 0U; d < D; d++) {
		fln[d] = 1.0f;
	}
	trn_init_normal(ctx->params + ctx->poff_lm_head, (uint64_t)V * D, std_base, &ctx->rng);
}

int zllm_train_init(struct zllm_train_ctx *ctx, const struct zllm_train_cfg *cfg,
		    void *workspace, size_t workspace_bytes, bool sample_only)
{
	if (!ctx || !cfg || !workspace || workspace_bytes == 0U) {
		return -EINVAL;
	}
	if (cfg->n_layer == 0U || cfg->n_layer > ZLLM_TRAIN_MAX_LAYERS ||
	    cfg->d_model == 0U || cfg->n_head == 0U ||
	    (cfg->d_model % cfg->n_head) != 0U ||
	    ((cfg->d_model / cfg->n_head) & 1U) != 0U ||
	    cfg->d_ff == 0U || cfg->seq_len == 0U || cfg->batch_size == 0U) {
		return -EINVAL;
	}

	memset(ctx, 0, sizeof(*ctx));
	ctx->cfg = *cfg;
	if (ctx->cfg.rms_eps <= 0.0f) {
		ctx->cfg.rms_eps = 1.0e-5f;
	}
	if (ctx->cfg.rope_theta <= 0.0f) {
		ctx->cfg.rope_theta = 10000.0f;
	}
	if (ctx->cfg.warmup_steps == UINT32_MAX) {
		uint32_t auto_w = ctx->cfg.steps / 10U;

		ctx->cfg.warmup_steps = (auto_w > 100U) ? 100U : auto_w;
	}
	ctx->sample_only = sample_only;
	ctx->head_dim = cfg->d_model / cfg->n_head;
	ctx->bt = cfg->batch_size * cfg->seq_len;
	ctx->att_scale = 1.0f / sqrtf((float)ctx->head_dim);
	ctx->b1_pow = 1.0;
	ctx->b2_pow = 1.0;
	ctx->rng = (cfg->seed != 0ULL) ? cfg->seed : 42ULL;
#ifdef __ZEPHYR__
	ctx->threads = tp_get_threads();
	if (ctx->threads == 0U) {
		ctx->threads = 1U;
	}
#else
	ctx->threads = 1U;
#endif

	const uint8_t *corpus = cfg->corpus_data;
	size_t corpus_len = cfg->corpus_len;

	if (!corpus || corpus_len == 0U) {
		corpus = zllm_train_corpus_get(&corpus_len, NULL);
	}
	if (!sample_only && corpus_len < (size_t)cfg->seq_len + 2U) {
		return -EINVAL;
	}

	if (cfg->vocab_size > 0U && cfg->vocab_size <= ZLLM_TRAIN_MAX_VOCAB) {
		ctx->vocab = cfg->vocab_size;
		for (uint32_t i = 0U; i < ZLLM_TRAIN_MAX_VOCAB; i++) {
			ctx->id_to_byte[i] = (uint8_t)i;
			ctx->byte_to_id[i] = (i < ctx->vocab) ? (uint8_t)i : 0xFFU;
		}
	} else {
		ctx->vocab = trn_discover_vocab(corpus, corpus_len,
						ctx->id_to_byte, ctx->byte_to_id);
		if (ctx->vocab < 2U) {
			return -EINVAL;
		}
	}

	uint64_t D = (uint64_t)cfg->d_model;
	uint64_t FF = (uint64_t)cfg->d_ff;
	uint64_t DD = D * D;
	uint64_t DFF = D * FF;

	ctx->loff_ln1 = 0ULL;
	ctx->loff_wq = D;
	ctx->loff_wk = D + DD;
	ctx->loff_wv = D + 2ULL * DD;
	ctx->loff_wo = D + 3ULL * DD;
	ctx->loff_ln2 = D + 4ULL * DD;
	ctx->loff_wgate = 2ULL * D + 4ULL * DD;
	ctx->loff_wup = 2ULL * D + 4ULL * DD + DFF;
	ctx->loff_wdown = 2ULL * D + 4ULL * DD + 2ULL * DFF;
	ctx->layer_params = 2ULL * D + 4ULL * DD + 3ULL * DFF;

	uint64_t VD = (uint64_t)ctx->vocab * D;

	ctx->poff_layers = VD;
	ctx->poff_final_ln = VD + (uint64_t)cfg->n_layer * ctx->layer_params;
	ctx->poff_lm_head = ctx->poff_final_ln + D;
	ctx->n_params = ctx->poff_lm_head + VD;

	/* Carve all buffers deterministically from the caller-supplied workspace. */
	uintptr_t raw_addr = (uintptr_t)workspace;
	uintptr_t aligned_addr = (raw_addr + 63U) & ~(uintptr_t)63U;
	size_t lead_pad = (size_t)(aligned_addr - raw_addr);

	if (lead_pad >= workspace_bytes) {
		return -ENOSPC;
	}
	uint8_t *base = (uint8_t *)aligned_addr;
	size_t cap = workspace_bytes - lead_pad;
	size_t cur = 0U;

	ctx->ws_base = workspace;
	ctx->ws_size = workspace_bytes;

	size_t pbytes = (size_t)ctx->n_params * sizeof(float);

	ctx->params = (float *)ws_carve(base, cap, &cur, pbytes);
	if (!ctx->params) {
		return -ENOSPC;
	}
	if (!sample_only) {
		ctx->grads = (float *)ws_carve(base, cap, &cur, pbytes);
		ctx->opt_m = (float *)ws_carve(base, cap, &cur, pbytes);
		ctx->opt_v = (float *)ws_carve(base, cap, &cur, pbytes);
		if (!ctx->grads || !ctx->opt_m || !ctx->opt_v) {
			return -ENOSPC;
		}
		memset(ctx->grads, 0, pbytes);
		memset(ctx->opt_m, 0, pbytes);
		memset(ctx->opt_v, 0, pbytes);
	}

	size_t btd = (size_t)ctx->bt * (size_t)cfg->d_model * sizeof(float);
	size_t btff = (size_t)ctx->bt * (size_t)cfg->d_ff * sizeof(float);
	size_t btf = (size_t)ctx->bt * sizeof(float);
	size_t probs_sz = (size_t)cfg->batch_size * (size_t)cfg->n_head *
			  (size_t)cfg->seq_len * (size_t)cfg->seq_len * sizeof(float);

	/* Compute per-layer activation sub-offsets inside lact. */
	size_t loff = 0U;

	ctx->off_ln1_out = TRN_ALIGN64(loff);
	loff = ctx->off_ln1_out + btd;
	ctx->off_ln1_inv = TRN_ALIGN64(loff);
	loff = ctx->off_ln1_inv + btf;
	ctx->off_q = TRN_ALIGN64(loff);
	loff = ctx->off_q + btd;
	ctx->off_k = TRN_ALIGN64(loff);
	loff = ctx->off_k + btd;
	ctx->off_v = TRN_ALIGN64(loff);
	loff = ctx->off_v + btd;
	ctx->off_probs = TRN_ALIGN64(loff);
	loff = ctx->off_probs + probs_sz;
	ctx->off_att_out = TRN_ALIGN64(loff);
	loff = ctx->off_att_out + btd;
	ctx->off_x_mid = TRN_ALIGN64(loff);
	loff = ctx->off_x_mid + btd;
	ctx->off_ln2_out = TRN_ALIGN64(loff);
	loff = ctx->off_ln2_out + btd;
	ctx->off_ln2_inv = TRN_ALIGN64(loff);
	loff = ctx->off_ln2_inv + btf;
	ctx->off_gate = TRN_ALIGN64(loff);
	loff = ctx->off_gate + btff;
	ctx->off_up = TRN_ALIGN64(loff);
	loff = ctx->off_up + btff;
	ctx->off_act = TRN_ALIGN64(loff);
	loff = ctx->off_act + btff;
	ctx->lact_stride = TRN_ALIGN64(loff);

	ctx->layer_x = (float *)ws_carve(base, cap, &cur, (size_t)(cfg->n_layer + 1U) * btd);
	ctx->lact = (uint8_t *)ws_carve(base, cap, &cur,
					(size_t)cfg->n_layer * ctx->lact_stride);
	ctx->final_out = (float *)ws_carve(base, cap, &cur, btd);
	ctx->final_inv = (float *)ws_carve(base, cap, &cur, btf);
	ctx->logits = (float *)ws_carve(base, cap, &cur,
					(size_t)ctx->bt * (size_t)ctx->vocab * sizeof(float));
	ctx->losses = (float *)ws_carve(base, cap, &cur, btf);
	ctx->dtmp = (float *)ws_carve(base, cap, &cur, btd);

	if (!sample_only) {
		ctx->dx = (float *)ws_carve(base, cap, &cur, btd);
		ctx->dq = (float *)ws_carve(base, cap, &cur, btd);
		ctx->dk = (float *)ws_carve(base, cap, &cur, btd);
		ctx->dv = (float *)ws_carve(base, cap, &cur, btd);
		ctx->dgate = (float *)ws_carve(base, cap, &cur, btff);
		ctx->dup = (float *)ws_carve(base, cap, &cur, btff);
		ctx->dact = (float *)ws_carve(base, cap, &cur, btff);
		if (!ctx->dx || !ctx->dq || !ctx->dk || !ctx->dv ||
		    !ctx->dgate || !ctx->dup || !ctx->dact) {
			return -ENOSPC;
		}
	}

	size_t rope_sz = (size_t)cfg->seq_len * (size_t)(ctx->head_dim / 2U) * sizeof(float);

	ctx->rope_cos = (float *)ws_carve(base, cap, &cur, rope_sz);
	ctx->rope_sin = (float *)ws_carve(base, cap, &cur, rope_sz);
	ctx->batch_x = (uint32_t *)ws_carve(base, cap, &cur, (size_t)ctx->bt * sizeof(uint32_t));
	ctx->batch_y = (uint32_t *)ws_carve(base, cap, &cur, (size_t)ctx->bt * sizeof(uint32_t));
	ctx->sample_probs = (float *)ws_carve(base, cap, &cur,
					      (size_t)ctx->vocab * sizeof(float));

	if (!ctx->layer_x || !ctx->lact || !ctx->final_out || !ctx->final_inv ||
	    !ctx->logits || !ctx->losses || !ctx->dtmp || !ctx->rope_cos ||
	    !ctx->rope_sin || !ctx->batch_x || !ctx->batch_y || !ctx->sample_probs) {
		return -ENOSPC;
	}

	if (!sample_only && corpus != NULL && corpus_len > 0U) {
		ctx->tok_ids = (uint8_t *)ws_carve(base, cap, &cur, corpus_len);
		if (!ctx->tok_ids) {
			return -ENOSPC;
		}
		for (size_t i = 0U; i < corpus_len; i++) {
			uint8_t id = ctx->byte_to_id[corpus[i]];

			ctx->tok_ids[i] = (id < ctx->vocab) ? id : 0U;
		}
		ctx->data_size = (uint64_t)corpus_len;
		ctx->data_hash = trn_fnv1a_64(corpus, corpus_len);
		ctx->train_len = (corpus_len * 9U) / 10U;
		ctx->val_len = corpus_len - ctx->train_len;
		if (ctx->train_len <= (size_t)cfg->seq_len) {
			ctx->train_len = corpus_len;
			ctx->val_len = 0U;
		}
	}

	ctx->ws_used = lead_pad + cur;
	trn_precompute_rope(ctx);
	trn_init_weights(ctx);
	ctx->initialized = true;
	return 0;
}

/* --------------------------------------------------------------------------
 * Neural Network Forward & Exact Analytical Backward Primitives
 * -------------------------------------------------------------------------- */

static void trn_rmsnorm_fwd(float *out, float *inv_rms, const float *x,
			    const float *w, uint32_t N, uint32_t D, float eps)
{
	float inv_d = 1.0f / (float)D;

	for (uint32_t n = 0U; n < N; n++) {
		const float *xr = x + (size_t)n * D;
		float *orow = out + (size_t)n * D;
		float ss = 0.0f;

		for (uint32_t d = 0U; d < D; d++) {
			ss += xr[d] * xr[d];
		}
		float ir = 1.0f / sqrtf(ss * inv_d + eps);

		inv_rms[n] = ir;
		for (uint32_t d = 0U; d < D; d++) {
			orow[d] = xr[d] * ir * w[d];
		}
	}
}

static void trn_rmsnorm_bwd(float *dx, float *dw, const float *dy,
			    const float *x, const float *inv_rms,
			    const float *w, uint32_t N, uint32_t D)
{
	float inv_d = 1.0f / (float)D;

	for (uint32_t n = 0U; n < N; n++) {
		const float *xr = x + (size_t)n * D;
		const float *dyr = dy + (size_t)n * D;
		float *dxr = dx + (size_t)n * D;
		float ir = inv_rms[n];
		float dot = 0.0f;

		for (uint32_t d = 0U; d < D; d++) {
			dot += dyr[d] * w[d] * xr[d];
		}
		float coeff = dot * ir * ir * ir * inv_d;

		for (uint32_t d = 0U; d < D; d++) {
			dxr[d] = dyr[d] * w[d] * ir - xr[d] * coeff;
			dw[d] += dyr[d] * xr[d] * ir;
		}
	}
}

static void trn_rope_batch(float *buf, const float *cos_tab, const float *sin_tab,
			   uint32_t B, uint32_t T, uint32_t H, uint32_t hd, bool is_bwd)
{
	uint32_t half = hd / 2U;
	uint32_t D = H * hd;

	for (uint32_t b = 0U; b < B; b++) {
		for (uint32_t t = 0U; t < T; t++) {
			const float *c = cos_tab + (size_t)t * half;
			const float *s = sin_tab + (size_t)t * half;
			float *tok = buf + ((size_t)b * T + t) * D;

			for (uint32_t h = 0U; h < H; h++) {
				float *vh = tok + (size_t)h * hd;

				if (!is_bwd) {
					for (uint32_t i = 0U; i < half; i++) {
						float x0 = vh[i];
						float x1 = vh[i + half];

						vh[i] = x0 * c[i] - x1 * s[i];
						vh[i + half] = x0 * s[i] + x1 * c[i];
					}
				} else {
					for (uint32_t i = 0U; i < half; i++) {
						float g0 = vh[i];
						float g1 = vh[i + half];

						vh[i] = g0 * c[i] + g1 * s[i];
						vh[i + half] = -g0 * s[i] + g1 * c[i];
					}
				}
			}
		}
	}
}

static void trn_mha_fwd(const float *Q, const float *K, const float *V,
			float *probs, float *att_out,
			uint32_t B, uint32_t T, uint32_t H, uint32_t hd, float scale)
{
	uint32_t D = H * hd;

	for (uint32_t b = 0U; b < B; b++) {
		for (uint32_t h = 0U; h < H; h++) {
			float *p_bh = probs + (((size_t)b * H + h) * T) * T;

			for (uint32_t i = 0U; i < T; i++) {
				const float *qi = Q + ((size_t)b * T + i) * D + (size_t)h * hd;
				float *prow = p_bh + (size_t)i * T;
				float max_s = -1.0e30f;

				for (uint32_t j = 0U; j <= i; j++) {
					const float *kj = K + ((size_t)b * T + j) * D +
							  (size_t)h * hd;
					float dot = 0.0f;

					for (uint32_t d = 0U; d < hd; d++) {
						dot += qi[d] * kj[d];
					}
					float s = dot * scale;

					prow[j] = s;
					if (s > max_s) {
						max_s = s;
					}
				}
				float sum_e = 0.0f;

				for (uint32_t j = 0U; j <= i; j++) {
					float e = expf(prow[j] - max_s);

					prow[j] = e;
					sum_e += e;
				}
				float inv_sum = 1.0f / sum_e;

				for (uint32_t j = 0U; j <= i; j++) {
					prow[j] *= inv_sum;
				}
				for (uint32_t j = i + 1U; j < T; j++) {
					prow[j] = 0.0f;
				}

				float *oi = att_out + ((size_t)b * T + i) * D + (size_t)h * hd;

				for (uint32_t d = 0U; d < hd; d++) {
					oi[d] = 0.0f;
				}
				for (uint32_t j = 0U; j <= i; j++) {
					float pij = prow[j];
					const float *vj = V + ((size_t)b * T + j) * D +
							  (size_t)h * hd;

					for (uint32_t d = 0U; d < hd; d++) {
						oi[d] += pij * vj[d];
					}
				}
			}
		}
	}
}

static void trn_mha_bwd(const float *d_out, const float *Q, const float *K,
			const float *V, const float *probs,
			float *dQ, float *dK, float *dV,
			uint32_t B, uint32_t T, uint32_t H, uint32_t hd, float scale)
{
	uint32_t D = H * hd;
	size_t btd_bytes = (size_t)B * T * D * sizeof(float);

	memset(dQ, 0, btd_bytes);
	memset(dK, 0, btd_bytes);
	memset(dV, 0, btd_bytes);

	for (uint32_t b = 0U; b < B; b++) {
		for (uint32_t h = 0U; h < H; h++) {
			const float *p_bh = probs + (((size_t)b * H + h) * T) * T;

			for (uint32_t i = 0U; i < T; i++) {
				const float *qi = Q + ((size_t)b * T + i) * D + (size_t)h * hd;
				const float *doi = d_out + ((size_t)b * T + i) * D + (size_t)h * hd;
				float *dqi = dQ + ((size_t)b * T + i) * D + (size_t)h * hd;
				const float *prow = p_bh + (size_t)i * T;

				/* Pass 1: accumulate dV and compute dot_dp = sum_j P[i,j] * dP[j]. */
				float dot_dp = 0.0f;

				for (uint32_t j = 0U; j <= i; j++) {
					const float *vj = V + ((size_t)b * T + j) * D +
							  (size_t)h * hd;
					float *dvj = dV + ((size_t)b * T + j) * D + (size_t)h * hd;
					float pij = prow[j];
					float dp_j = 0.0f;

					for (uint32_t d = 0U; d < hd; d++) {
						dp_j += doi[d] * vj[d];
						dvj[d] += pij * doi[d];
					}
					dot_dp += pij * dp_j;
				}

				/* Pass 2: compute dS and accumulate dQ[i], dK[j]. */
				for (uint32_t j = 0U; j <= i; j++) {
					const float *vj = V + ((size_t)b * T + j) * D +
							  (size_t)h * hd;
					const float *kj = K + ((size_t)b * T + j) * D +
							  (size_t)h * hd;
					float *dkj = dK + ((size_t)b * T + j) * D + (size_t)h * hd;
					float dp_j = 0.0f;

					for (uint32_t d = 0U; d < hd; d++) {
						dp_j += doi[d] * vj[d];
					}
					float ds = prow[j] * (dp_j - dot_dp) * scale;

					for (uint32_t d = 0U; d < hd; d++) {
						dqi[d] += ds * kj[d];
						dkj[d] += ds * qi[d];
					}
				}
			}
		}
	}
}

static void trn_swiglu_fwd(float *act, const float *gate, const float *up, size_t n)
{
	for (size_t i = 0U; i < n; i++) {
		float g = gate[i];
		float e = expf(-fabsf(g));
		float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));

		act[i] = (g * sig) * up[i];
	}
}

static void trn_swiglu_bwd(float *d_gate, float *d_up, const float *d_act,
			   const float *gate, const float *up, size_t n)
{
	for (size_t i = 0U; i < n; i++) {
		float g = gate[i];
		float u = up[i];
		float da = d_act[i];
		float e = expf(-fabsf(g));
		float inv = 1.0f / (1.0f + e);
		float sig = (g >= 0.0f) ? inv : (e * inv);
		float oms = (g >= 0.0f) ? (e * inv) : inv;

		d_up[i] = da * (g * sig);
		d_gate[i] = da * u * sig * (1.0f + g * oms);
	}
}

static double trn_cross_entropy_fwd_bwd_f64(float *logits, float *losses,
					    const uint32_t *targets, uint32_t N,
					    uint32_t V, bool write_dlogits)
{
	float inv_n = 1.0f / (float)N;
	double total_loss = 0.0;

	for (uint32_t n = 0U; n < N; n++) {
		float *row = logits + (size_t)n * V;
		uint32_t tgt = targets[n];
		float tgt_logit = row[tgt];
		float max_v = row[0];

		for (uint32_t v = 1U; v < V; v++) {
			if (row[v] > max_v) {
				max_v = row[v];
			}
		}
		double sum_exp = 0.0;

		for (uint32_t v = 0U; v < V; v++) {
			float ev = expf(row[v] - max_v);

			row[v] = ev;
			sum_exp += (double)ev;
		}
		double loss_n = log(sum_exp) + ((double)max_v - (double)tgt_logit);

		losses[n] = (float)loss_n;
		total_loss += loss_n;

		if (write_dlogits) {
			float scale = inv_n / (float)sum_exp;

			for (uint32_t v = 0U; v < V; v++) {
				row[v] *= scale;
			}
			row[tgt] -= inv_n;
		}
	}
	return total_loss / (double)N;
}

/* --------------------------------------------------------------------------
 * Full Model Forward, Backward, LR Schedule, and AdamW Optimizer
 * -------------------------------------------------------------------------- */

static double trn_forward_f64(struct zllm_train_ctx *ctx, const uint32_t *x_toks,
			      const uint32_t *y_toks, uint32_t cur_b, uint32_t cur_t,
			      bool compute_loss, bool write_dlogits)
{
	uint32_t D = ctx->cfg.d_model;
	uint32_t FF = ctx->cfg.d_ff;
	uint32_t L = ctx->cfg.n_layer;
	uint32_t V = ctx->vocab;
	uint32_t cur_bt = cur_b * cur_t;
	size_t lx_elems = (size_t)cur_bt * D;
	bool use_npu = ctx->cfg.use_npu;

	/* 1. Token embedding lookup into layer_x[0]. */
	for (uint32_t n = 0U; n < cur_bt; n++) {
		uint32_t tid = x_toks[n];

		if (tid >= V) {
			tid = 0U;
		}
		memcpy(ctx->layer_x + (size_t)n * D,
		       ctx->params + (size_t)tid * D,
		       (size_t)D * sizeof(float));
	}

	/* 2. L Pre-Norm Transformer blocks. */
	for (uint32_t l = 0U; l < L; l++) {
		const float *lw = ctx->params + ctx->poff_layers + (uint64_t)l * ctx->layer_params;
		uint8_t *la = ctx->lact + (size_t)l * ctx->lact_stride;
		const float *x_in = ctx->layer_x + (size_t)l * lx_elems;
		float *x_out = ctx->layer_x + (size_t)(l + 1U) * lx_elems;

		float *ln1_out = (float *)(la + ctx->off_ln1_out);
		float *ln1_inv = (float *)(la + ctx->off_ln1_inv);
		float *q = (float *)(la + ctx->off_q);
		float *k = (float *)(la + ctx->off_k);
		float *v = (float *)(la + ctx->off_v);
		float *probs = (float *)(la + ctx->off_probs);
		float *att_out = (float *)(la + ctx->off_att_out);
		float *x_mid = (float *)(la + ctx->off_x_mid);
		float *ln2_out = (float *)(la + ctx->off_ln2_out);
		float *ln2_inv = (float *)(la + ctx->off_ln2_inv);
		float *gate = (float *)(la + ctx->off_gate);
		float *up = (float *)(la + ctx->off_up);
		float *act = (float *)(la + ctx->off_act);

		trn_rmsnorm_fwd(ln1_out, ln1_inv, x_in, lw + ctx->loff_ln1,
				cur_bt, D, ctx->cfg.rms_eps);

		zllm_sgemm(ln1_out, lw + ctx->loff_wq, q, cur_bt, D, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);
		zllm_sgemm(ln1_out, lw + ctx->loff_wk, k, cur_bt, D, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);
		zllm_sgemm(ln1_out, lw + ctx->loff_wv, v, cur_bt, D, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);

		trn_rope_batch(q, ctx->rope_cos, ctx->rope_sin,
			       cur_b, cur_t, ctx->cfg.n_head, ctx->head_dim, false);
		trn_rope_batch(k, ctx->rope_cos, ctx->rope_sin,
			       cur_b, cur_t, ctx->cfg.n_head, ctx->head_dim, false);

		trn_mha_fwd(q, k, v, probs, att_out,
			    cur_b, cur_t, ctx->cfg.n_head, ctx->head_dim, ctx->att_scale);

		zllm_sgemm(att_out, lw + ctx->loff_wo, ctx->dtmp, cur_bt, D, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);
		for (size_t i = 0U; i < lx_elems; i++) {
			x_mid[i] = x_in[i] + ctx->dtmp[i];
		}

		trn_rmsnorm_fwd(ln2_out, ln2_inv, x_mid, lw + ctx->loff_ln2,
				cur_bt, D, ctx->cfg.rms_eps);

		zllm_sgemm(ln2_out, lw + ctx->loff_wgate, gate, cur_bt, FF, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);
		zllm_sgemm(ln2_out, lw + ctx->loff_wup, up, cur_bt, FF, D,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);

		trn_swiglu_fwd(act, gate, up, (size_t)cur_bt * FF);

		zllm_sgemm(act, lw + ctx->loff_wdown, ctx->dtmp, cur_bt, D, FF,
			   ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);
		for (size_t i = 0U; i < lx_elems; i++) {
			x_out[i] = x_mid[i] + ctx->dtmp[i];
		}
	}

	/* 3. Final RMSNorm and untied LM head. */
	const float *x_final = ctx->layer_x + (size_t)L * lx_elems;

	trn_rmsnorm_fwd(ctx->final_out, ctx->final_inv, x_final,
			ctx->params + ctx->poff_final_ln,
			cur_bt, D, ctx->cfg.rms_eps);
	zllm_sgemm(ctx->final_out, ctx->params + ctx->poff_lm_head, ctx->logits,
		   cur_bt, V, D, ZLLM_SGEMM_TRANS_B | ZLLM_SGEMM_BETA_ZERO, use_npu);

	if (!compute_loss || !y_toks) {
		return 0.0;
	}
	return trn_cross_entropy_fwd_bwd_f64(ctx->logits, ctx->losses, y_toks,
					     cur_bt, V, write_dlogits);
}

float zllm_train_forward(struct zllm_train_ctx *ctx, const uint32_t *x_toks,
			 const uint32_t *y_toks, uint32_t cur_b, uint32_t cur_t,
			 bool compute_loss, bool write_dlogits)
{
	return (float)trn_forward_f64(ctx, x_toks, y_toks, cur_b, cur_t,
				      compute_loss, write_dlogits);
}

void zllm_train_backward(struct zllm_train_ctx *ctx, const uint32_t *x_toks)
{
	uint32_t D = ctx->cfg.d_model;
	uint32_t FF = ctx->cfg.d_ff;
	uint32_t L = ctx->cfg.n_layer;
	uint32_t V = ctx->vocab;
	uint32_t BT = ctx->bt;
	size_t lx_elems = (size_t)BT * D;
	bool use_npu = ctx->cfg.use_npu;

	/* 0. Zero all parameter gradients. */
	memset(ctx->grads, 0, (size_t)ctx->n_params * sizeof(float));

	/* 1. LM head backward: dW_lm_head += d_logits^T @ final_out, dtmp = d_logits @ W_lm_head. */
	zllm_sgemm(ctx->logits, ctx->final_out, ctx->grads + ctx->poff_lm_head,
		   V, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
	zllm_sgemm(ctx->logits, ctx->params + ctx->poff_lm_head, ctx->dtmp,
		   BT, D, V, ZLLM_SGEMM_BETA_ZERO, use_npu);

	/* 2. Final RMSNorm backward -> dx, dW_final_ln. */
	trn_rmsnorm_bwd(ctx->dx, ctx->grads + ctx->poff_final_ln, ctx->dtmp,
			ctx->layer_x + (size_t)L * lx_elems, ctx->final_inv,
			ctx->params + ctx->poff_final_ln, BT, D);

	/* 3. Reverse layer loop: l = L - 1 down to 0. */
	for (int32_t l = (int32_t)L - 1; l >= 0; l--) {
		const float *lw = ctx->params + ctx->poff_layers + (uint64_t)l * ctx->layer_params;
		float *ldw = ctx->grads + ctx->poff_layers + (uint64_t)l * ctx->layer_params;
		uint8_t *la = ctx->lact + (size_t)l * ctx->lact_stride;
		const float *x_in = ctx->layer_x + (size_t)l * lx_elems;

		const float *ln1_out = (const float *)(la + ctx->off_ln1_out);
		const float *ln1_inv = (const float *)(la + ctx->off_ln1_inv);
		const float *q = (const float *)(la + ctx->off_q);
		const float *k = (const float *)(la + ctx->off_k);
		const float *v = (const float *)(la + ctx->off_v);
		const float *probs = (const float *)(la + ctx->off_probs);
		const float *att_out = (const float *)(la + ctx->off_att_out);
		const float *x_mid = (const float *)(la + ctx->off_x_mid);
		const float *ln2_out = (const float *)(la + ctx->off_ln2_out);
		const float *ln2_inv = (const float *)(la + ctx->off_ln2_inv);
		const float *gate = (const float *)(la + ctx->off_gate);
		const float *up = (const float *)(la + ctx->off_up);
		const float *act = (const float *)(la + ctx->off_act);

		/* 3a. SwiGLU MLP backward. */
		zllm_sgemm(ctx->dx, act, ldw + ctx->loff_wdown,
			   D, FF, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dx, lw + ctx->loff_wdown, ctx->dact,
			   BT, FF, D, ZLLM_SGEMM_BETA_ZERO, use_npu);

		trn_swiglu_bwd(ctx->dgate, ctx->dup, ctx->dact, gate, up, (size_t)BT * FF);

		zllm_sgemm(ctx->dgate, ln2_out, ldw + ctx->loff_wgate,
			   FF, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dup, ln2_out, ldw + ctx->loff_wup,
			   FF, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);

		zllm_sgemm(ctx->dgate, lw + ctx->loff_wgate, ctx->dtmp,
			   BT, D, FF, ZLLM_SGEMM_BETA_ZERO, use_npu);
		zllm_sgemm(ctx->dup, lw + ctx->loff_wup, ctx->dtmp,
			   BT, D, FF, ZLLM_SGEMM_BETA_ONE, use_npu);

		trn_rmsnorm_bwd(ctx->dq, ldw + ctx->loff_ln2, ctx->dtmp,
				x_mid, ln2_inv, lw + ctx->loff_ln2, BT, D);
		for (size_t i = 0U; i < lx_elems; i++) {
			ctx->dx[i] += ctx->dq[i];
		}

		/* 3b. Attention backward. */
		zllm_sgemm(ctx->dx, att_out, ldw + ctx->loff_wo,
			   D, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dx, lw + ctx->loff_wo, ctx->dtmp,
			   BT, D, D, ZLLM_SGEMM_BETA_ZERO, use_npu);

		trn_mha_bwd(ctx->dtmp, q, k, v, probs, ctx->dq, ctx->dk, ctx->dv,
			    ctx->cfg.batch_size, ctx->cfg.seq_len,
			    ctx->cfg.n_head, ctx->head_dim, ctx->att_scale);

		trn_rope_batch(ctx->dq, ctx->rope_cos, ctx->rope_sin,
			       ctx->cfg.batch_size, ctx->cfg.seq_len,
			       ctx->cfg.n_head, ctx->head_dim, true);
		trn_rope_batch(ctx->dk, ctx->rope_cos, ctx->rope_sin,
			       ctx->cfg.batch_size, ctx->cfg.seq_len,
			       ctx->cfg.n_head, ctx->head_dim, true);

		zllm_sgemm(ctx->dq, ln1_out, ldw + ctx->loff_wq,
			   D, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dk, ln1_out, ldw + ctx->loff_wk,
			   D, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dv, ln1_out, ldw + ctx->loff_wv,
			   D, D, BT, ZLLM_SGEMM_TRANS_A | ZLLM_SGEMM_BETA_ONE, use_npu);

		zllm_sgemm(ctx->dq, lw + ctx->loff_wq, ctx->dtmp,
			   BT, D, D, ZLLM_SGEMM_BETA_ZERO, use_npu);
		zllm_sgemm(ctx->dk, lw + ctx->loff_wk, ctx->dtmp,
			   BT, D, D, ZLLM_SGEMM_BETA_ONE, use_npu);
		zllm_sgemm(ctx->dv, lw + ctx->loff_wv, ctx->dtmp,
			   BT, D, D, ZLLM_SGEMM_BETA_ONE, use_npu);

		trn_rmsnorm_bwd(ctx->dq, ldw + ctx->loff_ln1, ctx->dtmp,
				x_in, ln1_inv, lw + ctx->loff_ln1, BT, D);
		for (size_t i = 0U; i < lx_elems; i++) {
			ctx->dx[i] += ctx->dq[i];
		}
	}

	/* 4. Deterministic sequential scatter-add into tok_emb gradients. */
	for (uint32_t n = 0U; n < BT; n++) {
		uint32_t tid = x_toks[n];

		if (tid >= V) {
			tid = 0U;
		}
		float *dst = ctx->grads + (size_t)tid * D;
		const float *src = ctx->dx + (size_t)n * D;

		for (uint32_t d = 0U; d < D; d++) {
			dst[d] += src[d];
		}
	}
}

float zllm_train_compute_lr(uint32_t step, uint32_t total_steps,
			    uint32_t warmup_steps, float lr_max)
{
	double dmax = (double)lr_max;

	if (warmup_steps > 0U && step < warmup_steps) {
		return (float)(dmax * (double)(step + 1U) / (double)warmup_steps);
	}
	if (total_steps <= warmup_steps || total_steps <= 1U) {
		return lr_max;
	}
	double progress = (double)(step - warmup_steps) / (double)(total_steps - warmup_steps);

	if (progress > 1.0) {
		progress = 1.0;
	}
	double coeff = 0.5 * (1.0 + cos(TRN_PI * progress));

	return (float)(dmax * (0.1 + 0.9 * coeff));
}

static void trn_adamw_span(float *p, const float *g, float *m, float *v,
			   uint64_t n, float lr, float wd, float inv_bc1, float inv_bc2)
{
	const float beta1 = 0.9f;
	const float omb1 = 0.1f;
	const float beta2 = 0.999f;
	const float omb2 = 0.001f;
	const float eps = 1.0e-8f;
	float decay_mult = 1.0f - lr * wd;
	float step_size = lr * inv_bc1;

	for (uint64_t i = 0ULL; i < n; i++) {
		float gi = g[i];
		float mi = beta1 * m[i] + omb1 * gi;
		float vi = beta2 * v[i] + omb2 * gi * gi;

		m[i] = mi;
		v[i] = vi;
		float denom = sqrtf(vi * inv_bc2) + eps;

		p[i] = p[i] * decay_mult - step_size * (mi / denom);
	}
}

void zllm_train_adamw_step(struct zllm_train_ctx *ctx, float lr)
{
	ctx->last_lr = lr;

	/* 1. Global L2 norm in FP64 and PyTorch-compatible clipping. */
	double sq_sum = 0.0;

	for (uint64_t i = 0ULL; i < ctx->n_params; i++) {
		double g = (double)ctx->grads[i];

		sq_sum += g * g;
	}
	float gnorm = (float)sqrt(sq_sum);

	ctx->last_gnorm = gnorm;
	if (ctx->cfg.grad_clip > 0.0f) {
		float clip_coef = ctx->cfg.grad_clip / (gnorm + 1.0e-6f);

		if (clip_coef < 1.0f) {
			for (uint64_t i = 0ULL; i < ctx->n_params; i++) {
				ctx->grads[i] *= clip_coef;
			}
		}
	}

	/* 2. Advance FP64 bias-correction powers. */
	ctx->b1_pow *= 0.9;
	ctx->b2_pow *= 0.999;
	float inv_bc1 = (float)(1.0 / (1.0 - ctx->b1_pow));
	float inv_bc2 = (float)(1.0 / (1.0 - ctx->b2_pow));

	/* 3. Selective decoupled weight decay: 2D matrices decayed, 1D norms wd = 0. */
	uint64_t D = (uint64_t)ctx->cfg.d_model;
	uint64_t FF = (uint64_t)ctx->cfg.d_ff;
	uint64_t VD = (uint64_t)ctx->vocab * D;
	uint64_t attn_4dd = 4ULL * D * D;
	uint64_t mlp_3dff = 3ULL * D * FF;
	float wd = ctx->cfg.weight_decay;
	uint64_t off = 0ULL;

	trn_adamw_span(ctx->params + off, ctx->grads + off,
		       ctx->opt_m + off, ctx->opt_v + off,
		       VD, lr, wd, inv_bc1, inv_bc2);
	off += VD;

	for (uint32_t l = 0U; l < ctx->cfg.n_layer; l++) {
		trn_adamw_span(ctx->params + off, ctx->grads + off,
			       ctx->opt_m + off, ctx->opt_v + off,
			       D, lr, 0.0f, inv_bc1, inv_bc2);
		off += D;
		trn_adamw_span(ctx->params + off, ctx->grads + off,
			       ctx->opt_m + off, ctx->opt_v + off,
			       attn_4dd, lr, wd, inv_bc1, inv_bc2);
		off += attn_4dd;
		trn_adamw_span(ctx->params + off, ctx->grads + off,
			       ctx->opt_m + off, ctx->opt_v + off,
			       D, lr, 0.0f, inv_bc1, inv_bc2);
		off += D;
		trn_adamw_span(ctx->params + off, ctx->grads + off,
			       ctx->opt_m + off, ctx->opt_v + off,
			       mlp_3dff, lr, wd, inv_bc1, inv_bc2);
		off += mlp_3dff;
	}

	trn_adamw_span(ctx->params + off, ctx->grads + off,
		       ctx->opt_m + off, ctx->opt_v + off,
		       D, lr, 0.0f, inv_bc1, inv_bc2);
	off += D;
	trn_adamw_span(ctx->params + off, ctx->grads + off,
		       ctx->opt_m + off, ctx->opt_v + off,
		       VD, lr, wd, inv_bc1, inv_bc2);
	ctx->cur_step++;
}

static void trn_sample_batch(const uint8_t *tok_ids, size_t split_off, size_t split_len,
			     uint32_t B, uint32_t T, uint64_t *rng,
			     uint32_t *x_out, uint32_t *y_out)
{
	size_t max_start = (split_len > (size_t)T + 1U) ? (split_len - (size_t)T - 1U) : 1U;

	for (uint32_t b = 0U; b < B; b++) {
		size_t pos = split_off + (size_t)(trn_rng_next(rng) % (uint64_t)max_start);

		for (uint32_t t = 0U; t < T; t++) {
			size_t idx = (size_t)b * T + t;

			x_out[idx] = tok_ids[pos + t];
			y_out[idx] = tok_ids[pos + t + 1U];
		}
	}
}

float zllm_train_eval_val(struct zllm_train_ctx *ctx, uint32_t n_batches)
{
	if (!ctx || !ctx->tok_ids || n_batches == 0U) {
		return 0.0f;
	}
	size_t off = ctx->train_len;
	size_t len = ctx->val_len;

	if (len <= (size_t)ctx->cfg.seq_len + 1U) {
		off = 0U;
		len = ctx->train_len;
	}
	uint64_t val_rng = 0xCAFEBABE12345678ULL;
	double sum = 0.0;

	for (uint32_t i = 0U; i < n_batches; i++) {
		trn_sample_batch(ctx->tok_ids, off, len,
				 ctx->cfg.batch_size, ctx->cfg.seq_len,
				 &val_rng, ctx->batch_x, ctx->batch_y);
		sum += (double)zllm_train_forward(ctx, ctx->batch_x, ctx->batch_y,
						  ctx->cfg.batch_size, ctx->cfg.seq_len,
						  true, false);
	}
	return (float)(sum / (double)n_batches);
}

/* --------------------------------------------------------------------------
 * Deterministic Autoregressive Text Generation (Greedy & Top-P Nucleus)
 * -------------------------------------------------------------------------- */

static uint32_t trn_sample_next_token(const float *logits, float *probs, uint32_t V,
				      float temp, float topp, uint64_t *rng)
{
	if (temp <= 0.0f) {
		uint32_t best = 0U;
		float best_v = logits[0];

		for (uint32_t i = 1U; i < V; i++) {
			if (logits[i] > best_v) {
				best_v = logits[i];
				best = i;
			}
		}
		return best;
	}

	float inv_t = 1.0f / temp;
	float max_v = logits[0] * inv_t;

	for (uint32_t i = 1U; i < V; i++) {
		float v = logits[i] * inv_t;

		if (v > max_v) {
			max_v = v;
		}
	}
	float sum = 0.0f;

	for (uint32_t i = 0U; i < V; i++) {
		float p = expf(logits[i] * inv_t - max_v);

		probs[i] = p;
		sum += p;
	}
	float inv_sum = 1.0f / sum;

	for (uint32_t i = 0U; i < V; i++) {
		probs[i] *= inv_sum;
	}

	/* Sort indices descending by probability (V <= 256, insertion sort is O(V) near-peaked). */
	uint16_t order[ZLLM_TRAIN_MAX_VOCAB];

	for (uint32_t i = 0U; i < V; i++) {
		order[i] = (uint16_t)i;
	}
	for (uint32_t i = 1U; i < V; i++) {
		uint16_t key = order[i];
		float kp = probs[key];
		uint32_t j = i;

		while (j > 0U && probs[order[j - 1U]] < kp) {
			order[j] = order[j - 1U];
			j--;
		}
		order[j] = key;
	}

	uint32_t cutoff = V;

	if (topp > 0.0f && topp < 1.0f) {
		float cum = 0.0f;

		for (uint32_t i = 0U; i < V; i++) {
			cum += probs[order[i]];
			if (cum >= topp) {
				cutoff = i + 1U;
				break;
			}
		}
	}

	float mass = 0.0f;

	for (uint32_t i = 0U; i < cutoff; i++) {
		mass += probs[order[i]];
	}
	float r = (float)((double)(trn_rng_next(rng) >> 11) * TRN_INV_2P53) * mass;
	float acc = 0.0f;

	for (uint32_t i = 0U; i < cutoff; i++) {
		acc += probs[order[i]];
		if (r <= acc) {
			return order[i];
		}
	}
	return order[cutoff - 1U];
}

int zllm_train_generate(struct zllm_train_ctx *ctx, const char *prompt,
			uint32_t n_tokens, float temp, float topp,
			uint64_t *rng_state, char *out_buf, size_t out_cap,
			size_t *out_len)
{
	if (!ctx || !ctx->initialized || !out_buf || out_cap == 0U) {
		return -EINVAL;
	}
	uint64_t local_rng = (rng_state != NULL && *rng_state != 0ULL) ? *rng_state : 1337ULL;
	uint32_t T = ctx->cfg.seq_len;
	uint32_t *seq = ctx->batch_x;
	uint32_t seq_n = 0U;
	size_t wpos = 0U;

	if (prompt != NULL) {
		for (size_t i = 0U; prompt[i] != '\0'; i++) {
			unsigned char ch = (unsigned char)prompt[i];

			if (ch == '\\' && prompt[i + 1U] == 'n') {
				ch = '\n';
				i++;
			}
			if (wpos + 1U < out_cap) {
				out_buf[wpos++] = (char)ch;
			}
			uint8_t tid = ctx->byte_to_id[ch];
			uint32_t tok = (tid < ctx->vocab) ? (uint32_t)tid : 0U;

			if (seq_n < T) {
				seq[seq_n++] = tok;
			} else {
				memmove(seq, seq + 1, (size_t)(T - 1U) * sizeof(uint32_t));
				seq[T - 1U] = tok;
			}
		}
	}
	if (seq_n == 0U) {
		seq[0] = 0U;
		seq_n = 1U;
	}

	for (uint32_t g = 0U; g < n_tokens; g++) {
		(void)zllm_train_forward(ctx, seq, NULL, 1U, seq_n, false, false);
		const float *last_logits = ctx->logits + (size_t)(seq_n - 1U) * ctx->vocab;
		uint32_t next_tok = trn_sample_next_token(last_logits, ctx->sample_probs,
							  ctx->vocab, temp, topp, &local_rng);

		if (seq_n < T) {
			seq[seq_n++] = next_tok;
		} else {
			memmove(seq, seq + 1, (size_t)(T - 1U) * sizeof(uint32_t));
			seq[T - 1U] = next_tok;
		}
		if (wpos + 1U < out_cap) {
			out_buf[wpos++] = (char)ctx->id_to_byte[next_tok];
		}
	}
	out_buf[wpos] = '\0';
	if (rng_state != NULL) {
		*rng_state = local_rng;
	}
	if (out_len != NULL) {
		*out_len = wpos;
	}
	return 0;
}

/* --------------------------------------------------------------------------
 * .gptckpt (AGPT v1 + TRNS v2) Buffer Serialization & Deserialization
 * -------------------------------------------------------------------------- */

int zllm_train_ckpt_save(const struct zllm_train_ctx *ctx, bool save_state,
			 void *out_buf, size_t out_cap, size_t *bytes_written)
{
	if (!ctx || !ctx->initialized || !out_buf) {
		return -EINVAL;
	}
	if (save_state && (!ctx->opt_m || !ctx->opt_v)) {
		return -EINVAL;
	}
	size_t needed = zllm_train_ckpt_bytes(ctx->n_params, save_state);

	if (out_cap < needed) {
		return -ENOSPC;
	}

	uint8_t *dst = (uint8_t *)out_buf;
	struct zllm_gptckpt_hdr hdr;

	memset(&hdr, 0, sizeof(hdr));
	hdr.magic = ZLLM_CKPT_MAGIC;
	hdr.version = ZLLM_CKPT_VERSION;
	hdr.vocab = ctx->vocab;
	hdr.dim = ctx->cfg.d_model;
	hdr.layers = ctx->cfg.n_layer;
	hdr.heads = ctx->cfg.n_head;
	hdr.hidden = ctx->cfg.d_ff;
	hdr.seq = ctx->cfg.seq_len;
	hdr.step = (uint64_t)ctx->cur_step;
	hdr.n_params = ctx->n_params;
	hdr.rms_eps = ctx->cfg.rms_eps;
	hdr.rope_theta = ctx->cfg.rope_theta;

	size_t off = 0U;

	memcpy(dst + off, &hdr, sizeof(hdr));
	off += sizeof(hdr);
	memcpy(dst + off, ctx->id_to_byte, 256U);
	off += 256U;
	memcpy(dst + off, ctx->byte_to_id, 256U);
	off += 256U;

	size_t wbytes = (size_t)ctx->n_params * sizeof(float);

	memcpy(dst + off, ctx->params, wbytes);
	off += wbytes;

	if (save_state) {
		struct zllm_gptckpt_state_hdr shdr;

		memset(&shdr, 0, sizeof(shdr));
		shdr.magic = ZLLM_CKST_MAGIC;
		shdr.version = ZLLM_CKST_VERSION;
		shdr.data_size = ctx->data_size;
		shdr.data_hash = ctx->data_hash;
		shdr.rng = ctx->rng;
		shdr.b1_pow = ctx->b1_pow;
		shdr.b2_pow = ctx->b2_pow;
		shdr.steps = (uint64_t)ctx->cfg.steps;
		shdr.warmup = (uint64_t)ctx->cfg.warmup_steps;
		shdr.batch = (uint64_t)ctx->cfg.batch_size;
		shdr.threads = ctx->threads;
		shdr.grad_clip = ctx->cfg.grad_clip;
		shdr.lr_max = ctx->cfg.lr_max;
		shdr.wd = ctx->cfg.weight_decay;
		shdr.completed = (uint64_t)ctx->cur_step;

		memcpy(dst + off, &shdr, sizeof(shdr));
		off += sizeof(shdr);
		memcpy(dst + off, ctx->opt_m, wbytes);
		off += wbytes;
		memcpy(dst + off, ctx->opt_v, wbytes);
		off += wbytes;
	}

	if (bytes_written != NULL) {
		*bytes_written = off;
	}
	return 0;
}

int zllm_train_ckpt_load(struct zllm_train_ctx *ctx, const void *ckpt_buf,
			 size_t ckpt_len, bool resume_state)
{
	if (!ctx || !ctx->initialized || !ckpt_buf ||
	    ckpt_len < ZLLM_CKPT_HDR_SIZE + ZLLM_CKPT_VOCAB_BYTES) {
		return -EINVAL;
	}

	const uint8_t *src = (const uint8_t *)ckpt_buf;
	struct zllm_gptckpt_hdr hdr;

	memcpy(&hdr, src, sizeof(hdr));
	if (hdr.magic != ZLLM_CKPT_MAGIC || hdr.version != ZLLM_CKPT_VERSION) {
		return -EINVAL;
	}
	if (hdr.vocab != ctx->vocab || hdr.dim != ctx->cfg.d_model ||
	    hdr.layers != ctx->cfg.n_layer || hdr.heads != ctx->cfg.n_head ||
	    hdr.hidden != ctx->cfg.d_ff || hdr.seq != ctx->cfg.seq_len ||
	    hdr.n_params != ctx->n_params) {
		return -EINVAL;
	}

	size_t expected_v1 = zllm_train_ckpt_bytes(ctx->n_params, false);
	size_t expected_v2 = zllm_train_ckpt_bytes(ctx->n_params, true);

	if (resume_state) {
		if (ckpt_len != expected_v2 || !ctx->opt_m || !ctx->opt_v) {
			return -EINVAL;
		}
	} else {
		if (ckpt_len != expected_v1 && ckpt_len != expected_v2) {
			return -EINVAL;
		}
	}

	size_t off = ZLLM_CKPT_HDR_SIZE;

	memcpy(ctx->id_to_byte, src + off, 256U);
	off += 256U;
	memcpy(ctx->byte_to_id, src + off, 256U);
	off += 256U;

	size_t wbytes = (size_t)ctx->n_params * sizeof(float);

	memcpy(ctx->params, src + off, wbytes);
	off += wbytes;

	ctx->cfg.rms_eps = hdr.rms_eps;
	ctx->cfg.rope_theta = hdr.rope_theta;
	trn_precompute_rope(ctx);

	if (resume_state) {
		struct zllm_gptckpt_state_hdr shdr;

		memcpy(&shdr, src + off, sizeof(shdr));
		off += sizeof(shdr);
		if (shdr.magic != ZLLM_CKST_MAGIC ||
		    shdr.version != ZLLM_CKST_VERSION ||
		    shdr.completed != hdr.step) {
			return -EINVAL;
		}
		if (ctx->data_size != 0ULL &&
		    (shdr.data_size != ctx->data_size || shdr.data_hash != ctx->data_hash)) {
			return -EINVAL;
		}
		if (shdr.steps == 0ULL || shdr.warmup > shdr.steps) {
			return -EINVAL;
		}
		memcpy(ctx->opt_m, src + off, wbytes);
		off += wbytes;
		memcpy(ctx->opt_v, src + off, wbytes);

		ctx->rng = shdr.rng;
		ctx->b1_pow = shdr.b1_pow;
		ctx->b2_pow = shdr.b2_pow;
		ctx->cfg.steps = (uint32_t)shdr.steps;
		ctx->cfg.warmup_steps = (uint32_t)shdr.warmup;
		ctx->cfg.batch_size = (uint32_t)shdr.batch;
		ctx->cfg.grad_clip = shdr.grad_clip;
		ctx->cfg.lr_max = shdr.lr_max;
		ctx->cfg.weight_decay = shdr.wd;
		ctx->cur_step = (uint32_t)shdr.completed;
	} else {
		ctx->cur_step = 0U;
	}
	return 0;
}

/* --------------------------------------------------------------------------
 * Full Training Loop with Live 80x24 Braille TUI / Compact CI Mode
 * -------------------------------------------------------------------------- */

int zllm_train_run(void *workspace, size_t workspace_bytes,
		   const struct zllm_train_cfg *cfg,
		   void *ckpt_buf, size_t ckpt_cap, size_t *ckpt_len_out,
		   const void *resume_ckpt, size_t resume_len,
		   const struct shell *sh, struct zllm_train_metrics *final_out)
{
	if (!workspace || !cfg) {
		return -EINVAL;
	}
	static struct zllm_train_ctx ctx;
	static struct zllm_train_tui tui;

	int rc = zllm_train_init(&ctx, cfg, workspace, workspace_bytes, false);

	if (rc != 0) {
		return rc;
	}
	if (resume_ckpt != NULL && resume_len > 0U) {
		rc = zllm_train_ckpt_load(&ctx, resume_ckpt, resume_len, true);
		if (rc != 0) {
			return rc;
		}
	}

	uint32_t target_step = ctx.cfg.steps;

	if (cfg->stop_after > 0U && cfg->stop_after < target_step) {
		target_step = cfg->stop_after;
	}

	const char *backend_name = zllm_cpu_backend_name();
#if defined(__ZEPHYR__) && defined(CONFIG_LLM_RKNPU)
	if (ctx.cfg.use_npu && rknpu_active_core_mask() != 0U) {
		backend_name = "RKNPU2";
	}
#endif

	struct zllm_train_tui_info tinfo = {
		.n_layer = ctx.cfg.n_layer,
		.d_model = ctx.cfg.d_model,
		.n_head = ctx.cfg.n_head,
		.d_ff = ctx.cfg.d_ff,
		.vocab_size = ctx.vocab,
		.batch_size = ctx.cfg.batch_size,
		.seq_len = ctx.cfg.seq_len,
		.start_step = ctx.cur_step,
		.total_steps = ctx.cfg.steps,
		.threads = ctx.threads,
		.n_params = ctx.n_params,
		.backend_name = backend_name,
	};

	zllm_train_tui_init(&tui, &tinfo, sh, ctx.cfg.use_tui);

	uint64_t t_run_start = trn_now_ns();
	float best_val = 999.0f;
	float last_val = 0.0f;

	if (ctx.cfg.eval_every > 0U && ctx.cfg.eval_batches > 0U) {
		last_val = zllm_train_eval_val(&ctx, ctx.cfg.eval_batches);
		best_val = last_val;
		zllm_train_tui_record_val(&tui, ctx.cur_step, last_val);
	}

	while (ctx.cur_step < target_step) {
		uint64_t t_step0 = trn_now_ns();
		uint32_t step_idx = ctx.cur_step;
		float lr = zllm_train_compute_lr(step_idx, ctx.cfg.steps,
						 ctx.cfg.warmup_steps, ctx.cfg.lr_max);

		trn_sample_batch(ctx.tok_ids, 0U, ctx.train_len,
				 ctx.cfg.batch_size, ctx.cfg.seq_len,
				 &ctx.rng, ctx.batch_x, ctx.batch_y);

		float loss = zllm_train_forward(&ctx, ctx.batch_x, ctx.batch_y,
						ctx.cfg.batch_size, ctx.cfg.seq_len,
						true, true);

		zllm_train_backward(&ctx, ctx.batch_x);
		zllm_train_adamw_step(&ctx, lr);
		ctx.last_loss = loss;

		uint64_t t_now = trn_now_ns();
		uint64_t step_ns = t_now - t_step0;
		uint64_t elapsed_ns = t_now - t_run_start;

		zllm_train_tui_record_train(&tui, ctx.cur_step, loss,
					    ctx.last_gnorm, lr, step_ns, elapsed_ns);

		if (ctx.cfg.eval_every > 0U && ctx.cfg.eval_batches > 0U &&
		    (ctx.cur_step % ctx.cfg.eval_every) == 0U) {
			last_val = zllm_train_eval_val(&ctx, ctx.cfg.eval_batches);
			if (last_val < best_val) {
				best_val = last_val;
			}
			zllm_train_tui_record_val(&tui, ctx.cur_step, last_val);
		}

		if (ctx.cfg.sample_every > 0U && ctx.cfg.sample_tokens > 0U &&
		    (ctx.cur_step % ctx.cfg.sample_every) == 0U) {
			char sbuf[ZLLM_TUI_SAMPLE_CAP];
			size_t slen = 0U;
			uint64_t srng = 0x5A170000ULL ^ (uint64_t)ctx.cur_step;

			if (zllm_train_generate(&ctx,
						ctx.cfg.prompt ? ctx.cfg.prompt : "ROMEO:\n",
						ctx.cfg.sample_tokens,
						ctx.cfg.sample_temp, ctx.cfg.sample_topp,
						&srng, sbuf, sizeof(sbuf), &slen) == 0) {
				zllm_train_tui_set_sample(&tui, ctx.cur_step, sbuf, slen);
			}
		}

		if (ctx.cfg.use_tui || (ctx.cur_step == 1U) ||
		    (ctx.cur_step == target_step) ||
		    (ctx.cfg.eval_every > 0U && (ctx.cur_step % ctx.cfg.eval_every) == 0U)) {
			zllm_train_tui_render(&tui, sh);
		}
	}

	zllm_train_tui_finish(&tui, sh);

	if (ckpt_buf != NULL && ckpt_cap > 0U) {
		rc = zllm_train_ckpt_save(&ctx, ctx.cfg.save_state,
					  ckpt_buf, ckpt_cap, ckpt_len_out);
		if (rc != 0) {
			return rc;
		}
	}

	if (final_out != NULL) {
		final_out->step = ctx.cur_step;
		final_out->train_loss = ctx.last_loss;
		final_out->val_loss = last_val;
		final_out->best_val_loss = (best_val < 999.0f) ? best_val : last_val;
		final_out->grad_norm = ctx.last_gnorm;
		final_out->lr = ctx.last_lr;
		final_out->n_params = ctx.n_params;
		final_out->tok_per_sec = (tui.step_ns > 0ULL) ?
			(float)(((double)ctx.bt * 1.0e9) / (double)tui.step_ns) : 0.0f;
	}
	return 0;
}

/* --------------------------------------------------------------------------
 * Built-In Self-Test (Gradient Check, 20-Step Convergence, Ckpt Resume, Gen)
 * -------------------------------------------------------------------------- */

/* Directional central finite-difference gradient check across every element in [offset, offset+count). */
static double trn_fd_check_span(struct zllm_train_ctx *ctx, const uint32_t *x_toks,
				const uint32_t *y_toks, uint64_t offset, uint64_t count,
				uint32_t n_dirs, uint64_t *rng)
{
	const float eps = 1.0e-3f;
	double dot = 0.0;
	double norm_a = 0.0;
	double norm_n = 0.0;

	/* Reuse opt_m as temporary backup of the original tensor slice (zero extra RAM). */
	float *orig = ctx->opt_m;

	memcpy(orig, ctx->params + offset, (size_t)count * sizeof(float));

	for (uint32_t d = 0U; d < n_dirs; d++) {
		uint64_t dir_seed = trn_rng_next(rng);
		uint64_t s1 = dir_seed;
		double ga_dir = 0.0;

		for (uint64_t i = 0ULL; i < count; i++) {
			float sign = ((trn_rng_next(&s1) & 1ULL) != 0ULL) ? 1.0f : -1.0f;

			ctx->params[offset + i] = orig[i] + eps * sign;
			ga_dir += (double)ctx->grads[offset + i] * (double)sign;
		}
		double lp = trn_forward_f64(ctx, x_toks, y_toks,
					    ctx->cfg.batch_size, ctx->cfg.seq_len,
					    true, false);

		s1 = dir_seed;
		for (uint64_t i = 0ULL; i < count; i++) {
			float sign = ((trn_rng_next(&s1) & 1ULL) != 0ULL) ? 1.0f : -1.0f;

			ctx->params[offset + i] = orig[i] - eps * sign;
		}
		double lm = trn_forward_f64(ctx, x_toks, y_toks,
					    ctx->cfg.batch_size, ctx->cfg.seq_len,
					    true, false);

		double gn_dir = (lp - lm) / (2.0 * (double)eps);

		dot += ga_dir * gn_dir;
		norm_a += ga_dir * ga_dir;
		norm_n += gn_dir * gn_dir;
	}

	memcpy(ctx->params + offset, orig, (size_t)count * sizeof(float));
	memset(orig, 0, (size_t)count * sizeof(float));

	if (norm_a < 1.0e-20 && norm_n < 1.0e-20) {
		return 1.0;
	}
	if (norm_a < 1.0e-20 || norm_n < 1.0e-20) {
		return 0.0;
	}
	return dot / (sqrt(norm_a) * sqrt(norm_n));
}

int zllm_train_selftest_with_ws(const struct shell *sh, void *ws, size_t ws_bytes)
{
	if (!ws || ws_bytes < 512U * 1024U) {
		trn_log(sh, "[zllm-train] FAIL selftest requires >= 512 KiB workspace");
		return -ENOSPC;
	}

	/* Partition caller workspace into trainer region (65%) and ckpt region (35%). */
	size_t trn_ws_sz = TRN_ALIGN64((ws_bytes * 65U) / 100U);
	size_t ckpt_cap = ws_bytes - trn_ws_sz;
	uint8_t *trn_ws = (uint8_t *)ws;
	uint8_t *ckpt_buf = trn_ws + trn_ws_sz;

	static struct zllm_train_ctx ctx;
	struct zllm_train_cfg cfg;

	zllm_train_cfg_default_tiny(&cfg);
	cfg.n_layer = 2U;
	cfg.d_model = 32U;
	cfg.n_head = 4U;
	cfg.d_ff = 64U;
	cfg.batch_size = 2U;
	cfg.seq_len = 16U;
	cfg.steps = 20U;
	cfg.warmup_steps = 4U;
	cfg.lr_max = 1.0e-2f;
	cfg.weight_decay = 0.01f;
	cfg.grad_clip = 1.0f;
	cfg.seed = 42ULL;
	cfg.use_tui = false;
	cfg.use_npu = false;

	int rc = zllm_train_init(&ctx, &cfg, trn_ws, trn_ws_sz, false);

	if (rc != 0) {
		trn_log(sh, "[zllm-train] FAIL init rc=%d", rc);
		return rc;
	}

	/* (a) Directional finite-difference gradient check across all 9*L + 3 tensors.
	 * Scale initial 2D weights by 8x for the check so attention Q*K and SwiGLU terms
	 * operate at O(1) curvature well above FP32 ULP noise. */
	for (uint64_t i = 0ULL; i < ctx.n_params; i++) {
		if (fabsf(ctx.params[i] - 1.0f) > 1.0e-6f) {
			ctx.params[i] *= 8.0f;
		}
	}

	uint32_t fixed_x[32];
	uint32_t fixed_y[32];
	uint64_t batch_rng = 0x1122334455667788ULL;

	trn_sample_batch(ctx.tok_ids, 0U, ctx.train_len,
			 cfg.batch_size, cfg.seq_len, &batch_rng, fixed_x, fixed_y);
	(void)zllm_train_forward(&ctx, fixed_x, fixed_y,
				 cfg.batch_size, cfg.seq_len, true, true);
	zllm_train_backward(&ctx, fixed_x);

	uint64_t D = (uint64_t)cfg.d_model;
	uint64_t FF = (uint64_t)cfg.d_ff;
	uint64_t probe_rng = 0xA5A55A5A12345678ULL;
	double min_cos = 1.0;

	/* Check tok_emb, all 9 tensors per layer, final_ln, and lm_head (9*L + 3 = 21 tensors). */
	{
		double c_emb = trn_fd_check_span(&ctx, fixed_x, fixed_y,
						 0ULL, (uint64_t)ctx.vocab * D, 6U, &probe_rng);

		if (c_emb < min_cos) {
			min_cos = c_emb;
		}
	}
	for (uint32_t l = 0U; l < cfg.n_layer; l++) {
		uint64_t base_l = ctx.poff_layers + (uint64_t)l * ctx.layer_params;
		const uint64_t offs[9] = {
			base_l + ctx.loff_ln1,   base_l + ctx.loff_wq,
			base_l + ctx.loff_wk,    base_l + ctx.loff_wv,
			base_l + ctx.loff_wo,    base_l + ctx.loff_ln2,
			base_l + ctx.loff_wgate, base_l + ctx.loff_wup,
			base_l + ctx.loff_wdown,
		};
		const uint64_t cnts[9] = {
			D, D * D, D * D, D * D, D * D, D, FF * D, FF * D, D * FF
		};

		for (uint32_t t = 0U; t < 9U; t++) {
			double cs = trn_fd_check_span(&ctx, fixed_x, fixed_y,
						      offs[t], cnts[t], 6U, &probe_rng);

			if (cs < min_cos) {
				min_cos = cs;
			}
		}
	}
	{
		double c_fln = trn_fd_check_span(&ctx, fixed_x, fixed_y,
						 ctx.poff_final_ln, D, 6U, &probe_rng);
		double c_lmh = trn_fd_check_span(&ctx, fixed_x, fixed_y,
						 ctx.poff_lm_head, (uint64_t)ctx.vocab * D,
						 6U, &probe_rng);

		if (c_fln < min_cos) {
			min_cos = c_fln;
		}
		if (c_lmh < min_cos) {
			min_cos = c_lmh;
		}
	}

	if (min_cos <= 0.999) {
		trn_log(sh, "[zllm-train] FAIL grad check min_cosine=%.6f <= 0.999", min_cos);
		return -EIO;
	}

	/* (b) Training loss decreases over 20 steps + (c) .gptckpt round-trip bit-exact resume. */
	rc = zllm_train_init(&ctx, &cfg, trn_ws, trn_ws_sz, false);
	if (rc != 0) {
		return rc;
	}
	float loss_step0 = 0.0f;
	float loss_step19 = 0.0f;
	size_t ckpt_len = 0U;
	uint64_t cont_hash_params = 0ULL;
	uint64_t cont_hash_m = 0ULL;
	uint64_t cont_hash_v = 0ULL;
	float cont_loss_end = 0.0f;

	for (uint32_t s = 0U; s < 20U; s++) {
		float lr = zllm_train_compute_lr(s, cfg.steps, cfg.warmup_steps, cfg.lr_max);
		float loss = zllm_train_forward(&ctx, fixed_x, fixed_y,
						cfg.batch_size, cfg.seq_len, true, true);

		if (s == 0U) {
			loss_step0 = loss;
		}
		zllm_train_backward(&ctx, fixed_x);
		zllm_train_adamw_step(&ctx, lr);
		loss_step19 = loss;

		if (ctx.cur_step == 10U) {
			rc = zllm_train_ckpt_save(&ctx, true, ckpt_buf, ckpt_cap, &ckpt_len);
			if (rc != 0) {
				trn_log(sh, "[zllm-train] FAIL ckpt save rc=%d", rc);
				return rc;
			}
		}
	}
	if (!(loss_step19 < loss_step0 * 0.75f)) {
		trn_log(sh, "[zllm-train] FAIL loss did not decrease: %.4f -> %.4f",
			(double)loss_step0, (double)loss_step19);
		return -EIO;
	}

	size_t pbytes = (size_t)ctx.n_params * sizeof(float);

	cont_hash_params = trn_fnv1a_64((const uint8_t *)ctx.params, pbytes);
	cont_hash_m = trn_fnv1a_64((const uint8_t *)ctx.opt_m, pbytes);
	cont_hash_v = trn_fnv1a_64((const uint8_t *)ctx.opt_v, pbytes);
	cont_loss_end = loss_step19;

	/* Re-initialize fresh context, load step-10 .gptckpt v2, run steps 10..19, verify bit-exact! */
	rc = zllm_train_init(&ctx, &cfg, trn_ws, trn_ws_sz, false);
	if (rc != 0) {
		return rc;
	}
	rc = zllm_train_ckpt_load(&ctx, ckpt_buf, ckpt_len, true);
	if (rc != 0 || ctx.cur_step != 10U) {
		trn_log(sh, "[zllm-train] FAIL ckpt resume rc=%d step=%u", rc, ctx.cur_step);
		return -EIO;
	}
	float res_loss_end = 0.0f;

	for (uint32_t s = 10U; s < 20U; s++) {
		float lr = zllm_train_compute_lr(s, cfg.steps, cfg.warmup_steps, cfg.lr_max);

		res_loss_end = zllm_train_forward(&ctx, fixed_x, fixed_y,
						  cfg.batch_size, cfg.seq_len, true, true);
		zllm_train_backward(&ctx, fixed_x);
		zllm_train_adamw_step(&ctx, lr);
	}

	uint64_t res_hash_params = trn_fnv1a_64((const uint8_t *)ctx.params, pbytes);
	uint64_t res_hash_m = trn_fnv1a_64((const uint8_t *)ctx.opt_m, pbytes);
	uint64_t res_hash_v = trn_fnv1a_64((const uint8_t *)ctx.opt_v, pbytes);

	if (res_hash_params != cont_hash_params ||
	    res_hash_m != cont_hash_m ||
	    res_hash_v != cont_hash_v ||
	    memcmp(&res_loss_end, &cont_loss_end, sizeof(float)) != 0) {
		trn_log(sh, "[zllm-train] FAIL ckpt resume mismatch");
		return -EIO;
	}

	/* (d) Deterministic text sampling + Braille TUI frame sanity check. */
	char sample1[96];
	char sample2[96];
	size_t slen1 = 0U;
	size_t slen2 = 0U;
	uint64_t srng1 = 777ULL;
	uint64_t srng2 = 777ULL;

	rc = zllm_train_generate(&ctx, "ROMEO:\n", 32U, 0.8f, 0.95f,
				 &srng1, sample1, sizeof(sample1), &slen1);
	if (rc != 0 || slen1 == 0U) {
		trn_log(sh, "[zllm-train] FAIL generate 1 rc=%d", rc);
		return -EIO;
	}
	rc = zllm_train_generate(&ctx, "ROMEO:\n", 32U, 0.8f, 0.95f,
				 &srng2, sample2, sizeof(sample2), &slen2);
	if (rc != 0 || slen1 != slen2 || memcmp(sample1, sample2, slen1) != 0) {
		trn_log(sh, "[zllm-train] FAIL generate determinism mismatch");
		return -EIO;
	}

	/* Verify 80x24 UTF-8 Braille TUI formatter produces valid Braille glyphs. */
	static struct zllm_train_tui tui_test;
	struct zllm_train_tui_info tinfo = {
		.n_layer = cfg.n_layer,
		.d_model = cfg.d_model,
		.n_head = cfg.n_head,
		.d_ff = cfg.d_ff,
		.vocab_size = ctx.vocab,
		.batch_size = cfg.batch_size,
		.seq_len = cfg.seq_len,
		.start_step = 0U,
		.total_steps = 20U,
		.threads = ctx.threads,
		.n_params = ctx.n_params,
		.backend_name = "NEON",
	};

	zllm_train_tui_init(&tui_test, &tinfo, NULL, false);
	zllm_train_tui_record_train(&tui_test, 1U, loss_step0, 1.0f, cfg.lr_max, 1000000ULL, 1000000ULL);
	zllm_train_tui_record_train(&tui_test, 20U, loss_step19, 0.4f, cfg.lr_max * 0.1f, 1000000ULL, 20000000ULL);
	zllm_train_tui_record_val(&tui_test, 20U, loss_step19);
	zllm_train_tui_set_sample(&tui_test, 20U, sample1, slen1);

	size_t frame_len = zllm_train_tui_format_frame(&tui_test, (char *)ckpt_buf, ckpt_cap);
	bool found_braille = false;

	for (size_t i = 0U; i + 2U < frame_len; i++) {
		if ((uint8_t)ckpt_buf[i] == 0xE2U &&
		    ((uint8_t)ckpt_buf[i + 1U] & 0xFCU) == 0xA0U) {
			found_braille = true;
			break;
		}
	}
	if (frame_len == 0U || !found_braille) {
		trn_log(sh, "[zllm-train] FAIL Braille TUI frame verification");
		return -EIO;
	}

	trn_log(sh, "[zllm-train] PASS grad_min_cos=%.6f loss=%.4f->%.4f "
		"ckpt=%zuB(bit-exact) sample=%zuB tui=%zuB",
		min_cos, (double)loss_step0, (double)loss_step19,
		ckpt_len, slen1, frame_len);
	return 0;
}

int zllm_train_selftest(const struct shell *sh)
{
	return zllm_train_selftest_with_ws(sh, g_train_selftest_ws, sizeof(g_train_selftest_ws));
}
