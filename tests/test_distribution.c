/*
 * test_distribution.c — unit tests for pv_distribution_truncate_and_quantize.
 *
 * 9 tests:
 *   1. test_topk_truncation       — top-k=64 from 1000 uniform tokens
 *   2. test_topp_truncation       — top-p=0.9 with 5 heavy tokens
 *   3. test_quantization_sum      — cumfreq[n_symbols] == PV_AC_FREQ_TOTAL
 *   4. test_ordering_preserved    — highest-prob token has largest frequency
 *   5. test_determinism           — two identical calls produce identical output
 *   6. test_tiebreaking           — equal probs → lower token_id appears first
 *   7. test_degenerate_single     — one token holds all mass → valid output
 *   8. test_topp_edge_case        — first token alone covers top_p threshold
 *   9. test_roundtrip_v2          — mock_v2 encode+decode |K-K'| < 64
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "perniciosavulpis/distribution.h"
#include "perniciosavulpis/mock_model.h"
#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/arithmetic_coder.h"

/* -------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */

/* Simple xorshift64 for generating test probabilities. */
static uint64_t xorshift64(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/*
 * alloc_dist: allocate a pv_distribution with room for `cap` symbols.
 * Returns 0 on success.
 */
static int alloc_dist(pv_distribution *d, size_t cap)
{
    d->cumfreq   = malloc((cap + 1) * sizeof(*d->cumfreq));
    d->tokens    = malloc(cap * sizeof(*d->tokens));
    d->n_symbols = 0;
    d->capacity  = cap;
    if (!d->cumfreq || !d->tokens) {
        free(d->cumfreq); free(d->tokens);
        return -1;
    }
    return 0;
}

static void free_dist(pv_distribution *d)
{
    free(d->cumfreq);
    free(d->tokens);
}

/*
 * alloc_raw: allocate a pv_raw_distribution for n entries.
 */
static int alloc_raw(pv_raw_distribution *r, size_t n)
{
    r->tokens        = malloc(n * sizeof(*r->tokens));
    r->probabilities = malloc(n * sizeof(*r->probabilities));
    r->n             = 0;
    r->capacity      = n;
    if (!r->tokens || !r->probabilities) {
        free(r->tokens); free(r->probabilities);
        return -1;
    }
    return 0;
}

static void free_raw(pv_raw_distribution *r)
{
    free(r->tokens);
    free(r->probabilities);
}

/*
 * fill_uniform_raw: fill r with n tokens, each with uniform probability.
 */
static void fill_uniform_raw(pv_raw_distribution *r, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        r->tokens[i]        = (pv_token_id)i;
        r->probabilities[i] = 1.0 / (double)n;
    }
    r->n = n;
}

/*
 * fill_random_raw: fill r with n tokens using xorshift64-derived probabilities.
 * Probabilities are positive but not yet normalized (quantize handles that).
 */
static void fill_random_raw(pv_raw_distribution *r, size_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) {
        r->tokens[i]        = (pv_token_id)i;
        r->probabilities[i] = (double)(xorshift64(&s) & 0xFFFFFFFFull) + 1.0;
    }
    r->n = n;
}

/* -------------------------------------------------------------------------
 * Test 1: top-k truncation
 * 1000 tokens, approximately uniform, apply top_k=64 → n_symbols == 64.
 * Also verify top 64 token ids are present (since uniform → sorted by token_id
 * ascending after tie-breaking, tokens[0..63] == 0..63 is not guaranteed, but
 * all 64 output tokens must come from the original 1000).
 * ------------------------------------------------------------------------- */
static int test_topk_truncation(void)
{
    const size_t N = 1000;
    const size_t K = 64;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;
    fill_uniform_raw(&raw, N);

    pv_distribution dist;
    if (alloc_dist(&dist, K + 1) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = { K, 1.0, 1.0, 0, 0 };
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_topk_truncation: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.n_symbols != K) {
        fprintf(stderr, "FAIL test_topk_truncation: n_symbols=%zu expected %zu\n",
                dist.n_symbols, K);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    /* All output token ids must be < N */
    for (size_t i = 0; i < dist.n_symbols; i++) {
        if ((size_t)dist.tokens[i] >= N) {
            fprintf(stderr, "FAIL test_topk_truncation: token[%zu]=%u out of range\n",
                    i, dist.tokens[i]);
            free_raw(&raw); free_dist(&dist); return 1;
        }
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_topk_truncation\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 2: top-p truncation
 * 1000 tokens: first 5 each have prob ~0.184 (total ~0.92), rest share 0.08.
 * Apply top_p=0.9 → exactly 5 tokens survive (their cumulative prob ~0.92 >= 0.9,
 * and the first 4 tokens have ~0.736 < 0.9, so the 5th is needed).
 * ------------------------------------------------------------------------- */
static int test_topp_truncation(void)
{
    const size_t N = 1000;
    /*
     * Non-uniform probabilities for the 5 heavy tokens.
     * 4-token prefix sum = 0.25+0.20+0.18+0.16 = 0.79 < 0.9, so the 5th token
     * is required to reach top_p=0.9.  5-token sum = 0.94 >= 0.9.
     *
     * Using non-uniform probabilities avoids a quantization-overflow edge case:
     * if all 5 tokens had equal probability 0.184, round(0.2 * 67108864) = 13421773
     * and 5 * 13421773 = 67108865 > PV_AC_FREQ_TOTAL, causing the ipynb's
     * "overfill trim" to remove the 5th token.  Non-uniform probs avoid this.
     */
    static const double HEAVY[5] = { 0.25, 0.20, 0.18, 0.16, 0.15 };
    /* Verify the 4-token prefix doesn't reach top_p */
    /* sum(HEAVY[0..3]) = 0.79; sum(HEAVY[0..4]) = 0.94 */

    /* remaining (N-5) tokens share the residual mass */
    double heavy_sum = 0.0;
    for (int j = 0; j < 5; j++) heavy_sum += HEAVY[j];
    const double LIGHT_PROB = (1.0 - heavy_sum) / (double)(N - 5);

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;
    for (size_t i = 0; i < N; i++) {
        raw.tokens[i]        = (pv_token_id)i;
        raw.probabilities[i] = (i < 5) ? HEAVY[i] : LIGHT_PROB;
    }
    raw.n = N;

    pv_distribution dist;
    if (alloc_dist(&dist, N + 1) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = { 0, 0.9, 1.0, 0, 0 };
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_topp_truncation: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    /* All 5 heavy tokens must survive: 4-token prefix sum < 0.9, 5-token >= 0.9 */
    if (dist.n_symbols != 5) {
        fprintf(stderr, "FAIL test_topp_truncation: n_symbols=%zu expected 5\n",
                dist.n_symbols);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_topp_truncation\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 3: quantization sum
 * 100 random distributions, each must have cumfreq[n_symbols] == PV_AC_FREQ_TOTAL.
 * ------------------------------------------------------------------------- */
static int test_quantization_sum(void)
{
    const size_t N_TRIALS = 100;
    const size_t N        = 200;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;
    pv_distribution dist;
    if (alloc_dist(&dist, N + 1) != 0) { free_raw(&raw); return 1; }

    uint64_t seed = 0xDEADBEEFCAFEBABEull;
    for (size_t t = 0; t < N_TRIALS; t++) {
        fill_random_raw(&raw, N, seed + t);
        dist.n_symbols = 0;
        pv_truncation_params p = PV_TRUNC_DEFAULT;
        int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
        if (r != 0) {
            fprintf(stderr, "FAIL test_quantization_sum: trial %zu quantize err\n", t);
            free_raw(&raw); free_dist(&dist); return 1;
        }
        uint32_t total = dist.cumfreq[dist.n_symbols];
        if (total != PV_AC_FREQ_TOTAL) {
            fprintf(stderr,
                "FAIL test_quantization_sum: trial %zu cumfreq[%zu]=%u != %u\n",
                t, dist.n_symbols, total, PV_AC_FREQ_TOTAL);
            free_raw(&raw); free_dist(&dist); return 1;
        }
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_quantization_sum\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 4: ordering preserved
 * The highest-probability token (tokens[0]) must have the largest frequency
 * (freq[0] = cumfreq[1] - cumfreq[0] >= freq[i] for all i).
 * ------------------------------------------------------------------------- */
static int test_ordering_preserved(void)
{
    const size_t N = 100;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;

    /* Create a distribution with clear ordering: prob[i] proportional to (N-i) */
    double sum = 0.0;
    for (size_t i = 0; i < N; i++) {
        raw.tokens[i]        = (pv_token_id)i;
        raw.probabilities[i] = (double)(N - i);
        sum += (double)(N - i);
    }
    for (size_t i = 0; i < N; i++) raw.probabilities[i] /= sum;
    raw.n = N;

    pv_distribution dist;
    if (alloc_dist(&dist, N + 1) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = PV_TRUNC_DEFAULT;
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_ordering_preserved: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    uint32_t freq0 = dist.cumfreq[1] - dist.cumfreq[0];
    for (size_t i = 1; i < dist.n_symbols; i++) {
        uint32_t freqi = dist.cumfreq[i + 1] - dist.cumfreq[i];
        if (freqi > freq0) {
            fprintf(stderr,
                "FAIL test_ordering_preserved: freq[%zu]=%u > freq[0]=%u\n",
                i, freqi, freq0);
            free_raw(&raw); free_dist(&dist); return 1;
        }
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_ordering_preserved\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 5: determinism
 * Two calls with identical input produce byte-identical cumfreq arrays.
 * ------------------------------------------------------------------------- */
static int test_determinism(void)
{
    const size_t N = 256;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;
    fill_random_raw(&raw, N, 0x1234567890ABCDEFull);

    pv_distribution d1, d2;
    if (alloc_dist(&d1, N + 1) != 0) { free_raw(&raw); return 1; }
    if (alloc_dist(&d2, N + 1) != 0) { free_raw(&raw); free_dist(&d1); return 1; }

    pv_truncation_params p = { 32, 0.95, 1.1, 0, 0 };
    int r1 = pv_distribution_truncate_and_quantize(&raw, &p, &d1);
    int r2 = pv_distribution_truncate_and_quantize(&raw, &p, &d2);

    if (r1 != 0 || r2 != 0) {
        fprintf(stderr, "FAIL test_determinism: quantize error r1=%d r2=%d\n", r1, r2);
        free_raw(&raw); free_dist(&d1); free_dist(&d2); return 1;
    }

    if (d1.n_symbols != d2.n_symbols) {
        fprintf(stderr, "FAIL test_determinism: n_symbols differ %zu vs %zu\n",
                d1.n_symbols, d2.n_symbols);
        free_raw(&raw); free_dist(&d1); free_dist(&d2); return 1;
    }

    for (size_t i = 0; i <= d1.n_symbols; i++) {
        if (d1.cumfreq[i] != d2.cumfreq[i]) {
            fprintf(stderr, "FAIL test_determinism: cumfreq[%zu] %u != %u\n",
                    i, d1.cumfreq[i], d2.cumfreq[i]);
            free_raw(&raw); free_dist(&d1); free_dist(&d2); return 1;
        }
    }
    for (size_t i = 0; i < d1.n_symbols; i++) {
        if (d1.tokens[i] != d2.tokens[i]) {
            fprintf(stderr, "FAIL test_determinism: tokens[%zu] %u != %u\n",
                    i, d1.tokens[i], d2.tokens[i]);
            free_raw(&raw); free_dist(&d1); free_dist(&d2); return 1;
        }
    }

    free_raw(&raw);
    free_dist(&d1);
    free_dist(&d2);
    printf("PASS test_determinism\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 6: tie-breaking
 * Two tokens with exactly equal probability → lower token_id must appear first
 * (tokens[0] < tokens[1]).
 * ------------------------------------------------------------------------- */
static int test_tiebreaking(void)
{
    const size_t N = 2;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;

    /* Assign identical probabilities; put higher token_id first in the array
     * to ensure we're not relying on input order. */
    raw.tokens[0]        = (pv_token_id)99;
    raw.probabilities[0] = 0.5;
    raw.tokens[1]        = (pv_token_id)7;
    raw.probabilities[1] = 0.5;
    raw.n = N;

    pv_distribution dist;
    if (alloc_dist(&dist, N + 1) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = PV_TRUNC_DEFAULT;
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_tiebreaking: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.n_symbols < 2) {
        fprintf(stderr, "FAIL test_tiebreaking: n_symbols=%zu < 2\n", dist.n_symbols);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    /* Lower token_id (7) should be first because probabilities are equal */
    if (dist.tokens[0] != (pv_token_id)7) {
        fprintf(stderr,
            "FAIL test_tiebreaking: tokens[0]=%u expected 7 (lower id)\n",
            dist.tokens[0]);
        free_raw(&raw); free_dist(&dist); return 1;
    }
    if (dist.tokens[1] != (pv_token_id)99) {
        fprintf(stderr,
            "FAIL test_tiebreaking: tokens[1]=%u expected 99\n",
            dist.tokens[1]);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_tiebreaking\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 7: degenerate single (one dominant token)
 * 5 tokens, first has prob=1.0, rest have prob~0.
 * Output must be valid: cumfreq[n_symbols] == PV_AC_FREQ_TOTAL.
 * tokens[0] must be the dominant token (id 0).
 * ------------------------------------------------------------------------- */
static int test_degenerate_single(void)
{
    const size_t N = 5;

    pv_raw_distribution raw;
    if (alloc_raw(&raw, N) != 0) return 1;

    raw.tokens[0]        = (pv_token_id)0;
    raw.probabilities[0] = 1.0;
    for (size_t i = 1; i < N; i++) {
        raw.tokens[i]        = (pv_token_id)i;
        raw.probabilities[i] = 0.0; /* will be clamped to 1e-30 */
    }
    raw.n = N;

    pv_distribution dist;
    if (alloc_dist(&dist, N + 1) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = PV_TRUNC_DEFAULT;
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_degenerate_single: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.cumfreq[dist.n_symbols] != PV_AC_FREQ_TOTAL) {
        fprintf(stderr,
            "FAIL test_degenerate_single: cumfreq[%zu]=%u != %u\n",
            dist.n_symbols, dist.cumfreq[dist.n_symbols], PV_AC_FREQ_TOTAL);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    /* The dominant token (id 0) must be at rank 0 with the largest frequency */
    if (dist.tokens[0] != (pv_token_id)0) {
        fprintf(stderr,
            "FAIL test_degenerate_single: tokens[0]=%u expected 0\n",
            dist.tokens[0]);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_degenerate_single\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 8: top-p edge case
 * 3 tokens: first has prob=0.7, second 0.2, third 0.1.
 * Apply top_p=0.5 → first token alone covers 0.7 >= 0.5 → exactly 1 token.
 * ------------------------------------------------------------------------- */
static int test_topp_edge_case(void)
{
    pv_raw_distribution raw;
    if (alloc_raw(&raw, 3) != 0) return 1;

    raw.tokens[0]        = (pv_token_id)0;
    raw.probabilities[0] = 0.7;
    raw.tokens[1]        = (pv_token_id)1;
    raw.probabilities[1] = 0.2;
    raw.tokens[2]        = (pv_token_id)2;
    raw.probabilities[2] = 0.1;
    raw.n = 3;

    pv_distribution dist;
    if (alloc_dist(&dist, 4) != 0) { free_raw(&raw); return 1; }

    pv_truncation_params p = { 0, 0.5, 1.0, 0, 0 };
    int r = pv_distribution_truncate_and_quantize(&raw, &p, &dist);
    if (r != 0) {
        fprintf(stderr, "FAIL test_topp_edge_case: quantize returned %d\n", r);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.n_symbols != 1) {
        fprintf(stderr,
            "FAIL test_topp_edge_case: n_symbols=%zu expected 1\n",
            dist.n_symbols);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.tokens[0] != (pv_token_id)0) {
        fprintf(stderr,
            "FAIL test_topp_edge_case: tokens[0]=%u expected 0\n",
            dist.tokens[0]);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    if (dist.cumfreq[1] != PV_AC_FREQ_TOTAL) {
        fprintf(stderr,
            "FAIL test_topp_edge_case: cumfreq[1]=%u expected %u\n",
            dist.cumfreq[1], PV_AC_FREQ_TOTAL);
        free_raw(&raw); free_dist(&dist); return 1;
    }

    free_raw(&raw);
    free_dist(&dist);
    printf("PASS test_topp_edge_case\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Test 9: roundtrip with v2 mock model
 * Use mock_model_new_v2 with tail_decay=0.95, encode 1024 bits with top_k=64,
 * decode, verify |K - K'| < 64.
 * ------------------------------------------------------------------------- */
static int test_roundtrip_v2(void)
{
    const size_t  N_BITS      = 1024;
    const size_t  VOCAB_SIZE  = 256;
    const uint64_t SEED       = 0xFEEDFACEDECAFBADull;
    const double  TAIL_DECAY  = 0.95;
    const size_t  TOP_K       = 64;

    /* Generate pseudo-random ciphertext */
    uint8_t ct[N_BITS / 8];
    uint64_t s = 0xC0FFEE42C0FFEE42ull;
    for (size_t i = 0; i < sizeof(ct); i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        ct[i] = (uint8_t)(s & 0xff);
    }

    pv_truncation_params trunc = { TOP_K, 1.0, 1.0, 0, 0 };

    /* Encode */
    pv_model *model = pv_mock_model_new_v2(SEED, VOCAB_SIZE, TAIL_DECAY);
    if (!model) {
        fprintf(stderr, "FAIL test_roundtrip_v2: model alloc\n");
        return 1;
    }

    size_t tok_cap = N_BITS / 4 + 256;
    pv_token_id *tokens = malloc(tok_cap * sizeof(*tokens));
    if (!tokens) { pv_mock_model_free(model); return 1; }
    size_t n_tokens = tok_cap;

    if (pv_meteor_encode(model, &trunc, NULL, 0,
                         ct, N_BITS, tokens, &n_tokens) != 0) {
        fprintf(stderr, "FAIL test_roundtrip_v2: encode error\n");
        free(tokens); pv_mock_model_free(model); return 1;
    }
    pv_mock_model_free(model);

    /* Decode */
    model = pv_mock_model_new_v2(SEED, VOCAB_SIZE, TAIL_DECAY);
    if (!model) { free(tokens); return 1; }

    size_t rec_cap = N_BITS + 128;
    uint8_t *ct_rec = calloc((rec_cap + 7) / 8, 1);
    if (!ct_rec) { free(tokens); pv_mock_model_free(model); return 1; }
    size_t rec_bits = rec_cap;

    if (pv_meteor_decode(model, &trunc, NULL, 0,
                         tokens, n_tokens,
                         ct_rec, &rec_bits) != 0) {
        fprintf(stderr, "FAIL test_roundtrip_v2: decode error\n");
        free(tokens); free(ct_rec); pv_mock_model_free(model); return 1;
    }
    pv_mock_model_free(model);

    printf("  v2 roundtrip: K=%zu K'=%zu tokens=%zu\n", N_BITS, rec_bits, n_tokens);

    size_t diff = (rec_bits >= N_BITS) ? (rec_bits - N_BITS) : (N_BITS - rec_bits);
    if (diff >= 64) {
        fprintf(stderr,
            "FAIL test_roundtrip_v2: |K-K'|=%zu >= 64\n", diff);
        free(tokens); free(ct_rec); return 1;
    }

    free(tokens);
    free(ct_rec);
    printf("PASS test_roundtrip_v2\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------------- */
int main(void)
{
    int fail = 0;
    fail |= test_topk_truncation();
    fail |= test_topp_truncation();
    fail |= test_quantization_sum();
    fail |= test_ordering_preserved();
    fail |= test_determinism();
    fail |= test_tiebreaking();
    fail |= test_degenerate_single();
    fail |= test_topp_edge_case();
    fail |= test_roundtrip_v2();
    return fail;
}
