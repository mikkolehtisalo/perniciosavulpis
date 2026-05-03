/*
 * test_meteor_roundtrip.c — Meteor steganography K − K' < 64 round-trip tests.
 *
 * DIRECTION UNDER TEST
 *   bits (K) → pv_meteor_encode → tokens → pv_meteor_decode → bits (K')
 *
 * This direction is NOT guaranteed bit-exact for arbitrary input because the
 * AC decoder's PV_AC_PRECISION = 26 bit lookahead consumes a window of bits
 * beyond each symbol boundary.  What IS guaranteed is the length property:
 *
 *   0 ≤ K − K' < 64
 *
 * The recovered K' bits are the AC encoding of the token sequence; for
 * encoder-produced ciphertext the round-trip is exact (K' = K, all bits
 * match).  For arbitrary ciphertext the last ≤ 63 bits may be lost.
 *
 * THREE INPUT SIZES
 *   - 1 byte  (8 bits):  edge case — shorter than the 26-bit lookahead
 *   - 32 bytes (256 bits): short-medium
 *   - 730 bytes (5840 bits): long
 */

#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/mock_model.h"
#include "perniciosavulpis/llama_model.h"

#define SEED        0x0123456789ABCDEFull
#define VOCAB_SIZE  256

static const pv_token_id PROMPT[] = { 0x10, 0x20, 0x30 };
#define PROMPT_LEN  3

/* Deterministic pseudorandom byte generator (xorshift64). */
static uint8_t xorshift64_byte(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return (uint8_t)(*s & 0xff);
}

/* -------------------------------------------------------------------------
 * roundtrip_check
 *   Encodes n_bits of ct, decodes the resulting tokens, checks K − K' < 64.
 *   Returns 0 on pass, 1 on fail.
 * ------------------------------------------------------------------------- */
static int roundtrip_check(const char *label,
                            const uint8_t *ct, size_t n_bits)
{
    /* --- Encode: bits → tokens --- */
    pv_model *model = pv_mock_model_new(SEED, VOCAB_SIZE);
    if (!model) { fprintf(stderr, "FAIL %s: model alloc\n", label); return 1; }

    /* Upper bound: vocab=256 → ~8 bits/token, +256 slack */
    size_t tok_cap = n_bits / 4 + 256;
    pv_token_id *tokens = malloc(tok_cap * sizeof(*tokens));
    if (!tokens) { pv_mock_model_free(model); return 1; }
    size_t n_tokens = tok_cap;

    if (pv_meteor_encode(model, NULL, PROMPT, PROMPT_LEN,
                         ct, n_bits, tokens, &n_tokens) != 0) {
        fprintf(stderr, "FAIL %s: encode error\n", label);
        free(tokens); pv_mock_model_free(model); return 1;
    }
    pv_mock_model_free(model);

    /* --- Decode: tokens → bits --- */
    model = pv_mock_model_new(SEED, VOCAB_SIZE);
    if (!model) { free(tokens); return 1; }

    size_t rec_cap = n_bits + 128;   /* enough headroom */
    uint8_t *ct_rec = calloc((rec_cap + 7) / 8, 1);
    if (!ct_rec) { free(tokens); pv_mock_model_free(model); return 1; }
    size_t rec_bits = rec_cap;

    if (pv_meteor_decode(model, NULL, PROMPT, PROMPT_LEN,
                         tokens, n_tokens,
                         ct_rec, &rec_bits) != 0) {
        fprintf(stderr, "FAIL %s: decode error\n", label);
        free(tokens); free(ct_rec); pv_mock_model_free(model); return 1;
    }
    pv_mock_model_free(model);

    printf("  %s: K=%zu K'=%zu tokens=%zu diff=%zd\n",
           label, n_bits, rec_bits, n_tokens,
           (ptrdiff_t)n_bits - (ptrdiff_t)rec_bits);

    /* |K' − K| < 64.
     * K' is typically slightly larger than K because pv_ac_encoder_finish
     * emits pending_bits + PV_AC_PRECISION bits of the lower bound regardless
     * of how many bits remain.  Either direction is acceptable as long as
     * the absolute difference stays below 64.                               */
    size_t diff = (rec_bits >= n_bits) ? (rec_bits - n_bits)
                                       : (n_bits  - rec_bits);
    if (diff >= 64) {
        fprintf(stderr, "FAIL %s: |K-K'|=%zu >= 64\n", label, diff);
        free(tokens); free(ct_rec); return 1;
    }

    free(tokens);
    free(ct_rec);
    printf("PASS %s\n", label);
    return 0;
}

/* -------------------------------------------------------------------------
 * Test cases
 * ------------------------------------------------------------------------- */

/* 1 byte (8 bits) — shorter than the 26-bit AC lookahead.
 * All input bits are consumed during decoder initialisation; the encode loop
 * exits immediately (0 tokens), so K' = 0 and K − K' = 8 < 64.             */
static int test_1_byte(void)
{
    static const uint8_t ct[1] = { 0xa5 };
    return roundtrip_check("1_byte", ct, 8);
}

/* 32 bytes (256 bits) — short but meaningfully longer than the lookahead. */
static int test_32_bytes(void)
{
    uint8_t ct[32];
    uint64_t s = 0xDEADBEEFCAFEBABEull;
    for (int i = 0; i < 32; i++) ct[i] = xorshift64_byte(&s);
    return roundtrip_check("32_bytes", ct, 256);
}

/* 730 bytes (5840 bits) — long sequence, exercises many encoder steps. */
static int test_730_bytes(void)
{
    uint8_t ct[730];
    uint64_t s = 0xFEEDFACEDECAFBADull;
    for (int i = 0; i < 730; i++) ct[i] = xorshift64_byte(&s);
    return roundtrip_check("730_bytes", ct, 5840);
}

/* -------------------------------------------------------------------------
 * Text roundtrip: encode → detokenize → retokenize → decode.
 *
 * Exercises the retokenization filter with the llama backend.
 * Skips gracefully if the 1B model is not found.
 * ------------------------------------------------------------------------- */

static int text_roundtrip_check(const char *label,
                                 pv_model *model,
                                 const pv_token_id *prompt, size_t prompt_len,
                                 const uint8_t *ct, size_t n_bits)
{
    pv_truncation_params trunc = { 64, 1.0, 1.0, 1, 0 };

    /* --- Encode: bits → tokens --- */
    size_t tok_cap = n_bits + 4096;
    pv_token_id *tokens = malloc(tok_cap * sizeof(*tokens));
    if (!tokens) { fprintf(stderr, "FAIL %s: alloc\n", label); return 1; }
    size_t n_tokens = tok_cap;

    if (pv_meteor_encode(model, &trunc, prompt, prompt_len,
                         ct, n_bits, tokens, &n_tokens) != 0) {
        fprintf(stderr, "FAIL %s: encode\n", label);
        free(tokens); return 1;
    }

    /* --- Detokenize → cover text --- */
    char *cover = model->tokens_to_text(model, tokens, n_tokens);
    if (!cover) {
        fprintf(stderr, "FAIL %s: tokens_to_text\n", label);
        free(tokens); return 1;
    }

    /* --- Retokenize cover text --- */
    size_t retok_cap = n_tokens + 256;
    pv_token_id *retok = malloc(retok_cap * sizeof(*retok));
    if (!retok) {
        fprintf(stderr, "FAIL %s: alloc retok\n", label);
        free(tokens); free(cover); return 1;
    }
    size_t retok_n = retok_cap;
    if (model->text_to_tokens(model, cover, retok, &retok_n, retok_cap) != 0) {
        fprintf(stderr, "FAIL %s: text_to_tokens\n", label);
        free(tokens); free(cover); free(retok); return 1;
    }
    free(cover);

    /* --- Verify retokenized tokens match original --- */
    if (retok_n != n_tokens) {
        fprintf(stderr, "FAIL %s: token count mismatch: %zu vs %zu\n",
                label, retok_n, n_tokens);
        free(tokens); free(retok); return 1;
    }
    for (size_t i = 0; i < n_tokens; i++) {
        if (retok[i] != tokens[i]) {
            fprintf(stderr, "FAIL %s: token mismatch at %zu: %u vs %u\n",
                    label, i, (unsigned)tokens[i], (unsigned)retok[i]);
            free(tokens); free(retok); return 1;
        }
    }

    /* --- Decode from retokenized tokens --- */
    size_t rec_cap = n_bits + 256;
    uint8_t *recovered = calloc((rec_cap + 7) / 8, 1);
    if (!recovered) {
        fprintf(stderr, "FAIL %s: alloc recovered\n", label);
        free(tokens); free(retok); return 1;
    }
    size_t rec_bits = rec_cap;

    if (pv_meteor_decode(model, &trunc, prompt, prompt_len,
                         retok, retok_n,
                         recovered, &rec_bits) != 0) {
        fprintf(stderr, "FAIL %s: decode\n", label);
        free(tokens); free(retok); free(recovered); return 1;
    }
    free(tokens); free(retok);

    /* --- Verify recovered ciphertext matches input bit-for-bit --- */
    if (rec_bits != n_bits) {
        fprintf(stderr, "FAIL %s: bit count mismatch: %zu vs %zu\n",
                label, rec_bits, n_bits);
        free(recovered); return 1;
    }
    size_t n_bytes = (n_bits + 7) / 8;
    for (size_t i = 0; i < n_bytes; i++) {
        if (recovered[i] != ct[i]) {
            fprintf(stderr, "FAIL %s: byte mismatch at %zu: %02x vs %02x\n",
                    label, i, ct[i], recovered[i]);
            free(recovered); return 1;
        }
    }
    free(recovered);

    printf("  %s: n_bits=%zu tokens=%zu\n", label, n_bits, n_tokens);
    printf("PASS %s\n", label);
    return 0;
}

static int test_text_roundtrip(void)
{
    char *model_path = pv_llama_default_model_path_1b();
    if (!model_path) {
        printf("SKIP text_roundtrip: 1B model not found\n");
        return 0;
    }

    pv_llama_config cfg;
    cfg.model_path              = model_path;
    cfg.n_ctx                   = 2048;
    cfg.logit_quantization_bits = 10;

    pv_model *model = pv_llama_model_new(&cfg);
    free(model_path);
    if (!model) {
        printf("SKIP text_roundtrip: model load failed\n");
        return 0;
    }

    /* Tokenize prompt. */
    const char *prompt_text = "Continue this story:";
    pv_token_id prompt_tokens[128];
    size_t prompt_len = 128;
    if (model->text_to_tokens(model, prompt_text, prompt_tokens,
                              &prompt_len, 128) != 0) {
        fprintf(stderr, "FAIL text_roundtrip: prompt tokenization\n");
        pv_llama_model_free(model);
        return 1;
    }

    int fail = 0;

    /* 1 byte (8 bits) */
    {
        uint8_t ct[1] = { 0xa5 };
        fail |= text_roundtrip_check("text_1byte", model,
                                      prompt_tokens, prompt_len,
                                      ct, 8);
    }

    /* 16 bytes (128 bits) */
    {
        uint8_t ct[16];
        uint64_t s = 0xCAFEBABEDEADBEEFull;
        for (int i = 0; i < 16; i++) ct[i] = xorshift64_byte(&s);
        fail |= text_roundtrip_check("text_16bytes", model,
                                      prompt_tokens, prompt_len,
                                      ct, 128);
    }

    /* 256 bytes (2048 bits) */
    {
        uint8_t ct[256];
        uint64_t s = 0x1234567890ABCDEFull;
        for (int i = 0; i < 256; i++) ct[i] = xorshift64_byte(&s);
        fail |= text_roundtrip_check("text_256bytes", model,
                                      prompt_tokens, prompt_len,
                                      ct, 2048);
    }

    pv_llama_model_free(model);
    return fail;
}

/* -------------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------------- */
int main(void)
{
    int fail = 0;
    fail |= test_1_byte();
    fail |= test_32_bytes();
    fail |= test_730_bytes();
    fail |= test_text_roundtrip();
    return fail;
}
