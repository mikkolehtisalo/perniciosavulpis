/*
 * mock_model.c - deterministic mock language model for Meteor testing.
 *
 * Distribution derivation for a given (seed, context):
 *   1. Hash the context token sequence with FNV-1a (64-bit variant).
 *      FNV-1a chosen for simplicity and good avalanche on short integer
 *      sequences; no cryptographic strength required.
 *   2. Mix the FNV hash with the model seed using murmur-style finalizer.
 *   3. Initialize xoshiro256** with the mixed seed via splitmix64 expansion.
 *   4. Generate `vocab_size` raw 31-bit weights (xoshiro output >> 33).
 *      Using 31-bit values ensures budget * weight fits in uint64_t for
 *      n <= 256, avoiding __int128 (which is a GCC extension, not ISO C17).
 *   5. Quantize: assign each token a minimum frequency of 1, distribute the
 *      remaining 2^26 - n budget proportionally, award remainders round-robin.
 *
 * pv_mock_model_new_v2 uses the same PRNG derivation but applies a rank-based
 * tail-decay factor before normalizing, producing a heavy-tailed raw
 * probability distribution for use with pv_distribution_truncate_and_quantize.
 *
 * xoshiro256** reference: Blackman & Vigna, "Scrambled Linear Pseudorandom
 * Number Generators", ACM Trans. Math. Softw. 47(4), 2021.
 */

#include "perniciosavulpis/mock_model.h"
#include "perniciosavulpis/distribution.h"
#include "perniciosavulpis/arithmetic_coder.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* splitmix64: expand a 64-bit seed into xoshiro256** state. */
static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* xoshiro256** state. */
typedef struct { uint64_t s[4]; } xs256;

static void xs256_init(xs256 *x, uint64_t seed)
{
    x->s[0] = splitmix64(&seed);
    x->s[1] = splitmix64(&seed);
    x->s[2] = splitmix64(&seed);
    x->s[3] = splitmix64(&seed);
}

static inline uint64_t rotl64(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

static uint64_t xs256_next(xs256 *x)
{
    uint64_t result = rotl64(x->s[1] * 5, 7) * 9;
    uint64_t t      = x->s[1] << 17;
    x->s[2] ^= x->s[0];
    x->s[3] ^= x->s[1];
    x->s[1] ^= x->s[2];
    x->s[0] ^= x->s[3];
    x->s[2] ^= t;
    x->s[3]  = rotl64(x->s[3], 45);
    return result;
}

/*
 * Context lookback window for the mock model.
 * Only the last PV_MOCK_CTX_WINDOW tokens are hashed per call, bounding
 * per-call cost to O(PV_MOCK_CTX_WINDOW) regardless of sequence length.
 * A real LLM has a bounded attention window for the same reason.
 */
#define PV_MOCK_CTX_WINDOW 64u

/* FNV-1a (64-bit) hash of a token sequence. */
#define FNV1A_OFFSET 0xcbf29ce484222325ull
#define FNV1A_PRIME  0x00000100000001b3ull

static uint64_t fnv1a_tokens(const pv_token_id *tokens, size_t n)
{
    /* Cap to the last PV_MOCK_CTX_WINDOW tokens. */
    if (n > PV_MOCK_CTX_WINDOW) {
        tokens += n - PV_MOCK_CTX_WINDOW;
        n       = PV_MOCK_CTX_WINDOW;
    }
    uint64_t h = FNV1A_OFFSET;
    for (size_t i = 0; i < n; i++) {
        uint32_t t = tokens[i];
        h ^= (t >>  0) & 0xffu; h *= FNV1A_PRIME;
        h ^= (t >>  8) & 0xffu; h *= FNV1A_PRIME;
        h ^= (t >> 16) & 0xffu; h *= FNV1A_PRIME;
        h ^= (t >> 24) & 0xffu; h *= FNV1A_PRIME;
    }
    return h;
}

/*
 * Derive the per-call PRNG seed from (model seed, context).
 * Same derivation used by both v1 and v2 mock models.
 */
static uint64_t derive_call_seed(uint64_t model_seed,
                                 const pv_token_id *context, size_t context_len)
{
    uint64_t ctx_hash  = fnv1a_tokens(context, context_len);
    uint64_t call_seed = model_seed ^ ctx_hash;
    /* Murmur3-style finalizer for better mixing */
    call_seed ^= call_seed >> 33;
    call_seed *= 0xff51afd7ed558ccdull;
    call_seed ^= call_seed >> 33;
    call_seed *= 0xc4ceb9fe1a85ec53ull;
    call_seed ^= call_seed >> 33;
    return call_seed;
}

/*
 * quantize_freqs: map n raw 31-bit weights to 32-bit cumulative frequencies
 * summing to PV_AC_FREQ_TOTAL = 2^26 (from arithmetic_coder.h).
 *
 * Overflow analysis (n <= 65536, weight < 2^31):
 *   total <= 65536 * 2^31 = 2^47  -- fits in uint64_t
 *   budget * weight <= 2^26 * 2^31 = 2^57 -- fits in uint64_t (unsigned)
 * No __int128 needed.
 */
static void quantize_freqs(const uint64_t *weights, size_t n, uint32_t *cumfreq)
{
    if (n == 0) return;

    uint64_t total = 0;
    for (size_t i = 0; i < n; i++) total += weights[i];
    if (total == 0) total = 1;

    /* budget = PV_AC_FREQ_TOTAL - n (leaving one slot per token for minimum of 1) */
    uint64_t budget = (uint64_t)PV_AC_FREQ_TOTAL - (uint64_t)n;

    /* Temporary frequency storage in the tail of cumfreq (cumfreq+1..n) */
    uint32_t *freq = cumfreq + 1;

    uint64_t assigned = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t f = (budget * weights[i]) / total;
        freq[i]    = (uint32_t)(f + 1); /* +1 for minimum frequency */
        assigned  += f + 1;
    }

    /* Award any remainder slots round-robin */
    uint64_t remainder = (uint64_t)PV_AC_FREQ_TOTAL - assigned;
    for (uint64_t r = 0; r < remainder; r++) {
        freq[r % n]++;
    }

    cumfreq[0] = 0;
    for (size_t i = 0; i < n; i++) {
        cumfreq[i + 1] = cumfreq[i] + freq[i];
    }
    /* cumfreq[n] now equals PV_AC_FREQ_TOTAL exactly */
}

/* =========================================================================
 * v1 mock model — uses next_dist (quantized distribution directly)
 * ========================================================================= */

typedef struct {
    uint64_t seed;
    size_t   vocab_size;
} mock_impl;

static int mock_next_dist(pv_model *m,
                          const pv_token_id *context, size_t context_len,
                          pv_distribution   *out_dist)
{
    mock_impl *impl = (mock_impl *)m->impl;
    size_t     n    = impl->vocab_size;

    if (out_dist->capacity < n + 1) return -1;

    uint64_t call_seed = derive_call_seed(impl->seed, context, context_len);

    xs256 rng;
    xs256_init(&rng, call_seed);

    uint64_t *weights = malloc(n * sizeof(*weights));
    if (!weights) return -1;

    for (size_t i = 0; i < n; i++) {
        /* Use top 31 bits (>> 33) to keep weights in [1, 2^31).
         * Ensures budget * weight fits in uint64_t for n <= 256. */
        weights[i] = (xs256_next(&rng) >> 33) + 1;
    }

    quantize_freqs(weights, n, out_dist->cumfreq);
    free(weights);

    /* Token ids are their rank indices */
    for (size_t i = 0; i < n; i++) {
        out_dist->tokens[i] = (pv_token_id)i;
    }
    out_dist->n_symbols = n;
    return 0;
}

pv_model *pv_mock_model_new(uint64_t seed, size_t vocab_size)
{
    pv_model  *m    = malloc(sizeof(*m));
    mock_impl *impl = malloc(sizeof(*impl));
    if (!m || !impl) { free(m); free(impl); return NULL; }
    impl->seed        = seed;
    impl->vocab_size  = vocab_size;
    m->next_dist      = mock_next_dist;
    m->next_dist_raw  = NULL;
    m->impl           = impl;
    return m;
}

/* =========================================================================
 * v2 mock model — uses next_dist_raw (raw probability distribution)
 * ========================================================================= */

typedef struct {
    uint64_t seed;
    size_t   vocab_size;
    double   tail_decay;
} mock_impl_v2;

/* Scratch pair for sorting weights by value. */
typedef struct {
    uint64_t    weight;
    pv_token_id token;
} weight_pair;

static int cmp_weight_desc(const void *a, const void *b)
{
    const weight_pair *wa = (const weight_pair *)a;
    const weight_pair *wb = (const weight_pair *)b;
    if (wa->weight > wb->weight) return -1;
    if (wa->weight < wb->weight) return  1;
    /* tie: lower token_id first (deterministic) */
    if (wa->token < wb->token) return -1;
    if (wa->token > wb->token) return  1;
    return 0;
}

static int mock_raw_next_dist(pv_model            *m,
                              const pv_token_id   *context, size_t context_len,
                              pv_raw_distribution *out_dist)
{
    mock_impl_v2 *impl = (mock_impl_v2 *)m->impl;
    size_t        n    = impl->vocab_size;

    if (out_dist->capacity < n) return -1;

    uint64_t call_seed = derive_call_seed(impl->seed, context, context_len);

    xs256 rng;
    xs256_init(&rng, call_seed);

    /* Step 1: Generate raw weights. */
    weight_pair *pairs = malloc(n * sizeof(*pairs));
    if (!pairs) return -1;

    for (size_t i = 0; i < n; i++) {
        pairs[i].weight = (xs256_next(&rng) >> 33) + 1;
        pairs[i].token  = (pv_token_id)i;
    }

    /* Step 2: Sort descending by weight to assign ranks. */
    qsort(pairs, n, sizeof(*pairs), cmp_weight_desc);

    /* Step 3: Apply tail decay: weight[rank] *= tail_decay^rank. */
    double decay_pow = 1.0; /* tail_decay^rank, starting at rank 0 */
    for (size_t rank = 0; rank < n; rank++) {
        double w = (double)pairs[rank].weight * decay_pow;
        /* Store back as floating-point probability (will be normalized below) */
        /* Reuse the weight field temporarily: we need a double, but weight
         * is uint64_t.  Use out_dist->probabilities[] directly instead. */
        out_dist->probabilities[rank] = w;
        out_dist->tokens[rank]        = pairs[rank].token;
        decay_pow *= impl->tail_decay;
    }
    free(pairs);

    /* Step 4: Normalize to a probability distribution. */
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += out_dist->probabilities[i];
    if (sum <= 0.0) return -1;
    for (size_t i = 0; i < n; i++) out_dist->probabilities[i] /= sum;

    out_dist->n = n;
    return 0;
}

pv_model *pv_mock_model_new_v2(uint64_t seed, size_t vocab_size,
                                double tail_decay)
{
    pv_model     *m    = malloc(sizeof(*m));
    mock_impl_v2 *impl = malloc(sizeof(*impl));
    if (!m || !impl) { free(m); free(impl); return NULL; }
    impl->seed        = seed;
    impl->vocab_size  = vocab_size;
    impl->tail_decay  = tail_decay;
    m->next_dist      = NULL;
    m->next_dist_raw  = mock_raw_next_dist;
    m->impl           = impl;
    return m;
}

/* =========================================================================
 * Common free
 * ========================================================================= */

void pv_mock_model_free(pv_model *m)
{
    if (!m) return;
    free(m->impl);
    free(m);
}
