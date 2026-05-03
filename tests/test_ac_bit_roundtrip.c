/*
 * test_ac_bit_roundtrip.c — verify AC round-trip with and without padding.
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "perniciosavulpis/arithmetic_coder.h"
#include "perniciosavulpis/mock_model.h"

#define SEED        0x0123456789ABCDEFull
#define VOCAB_SIZE  256
#define PV_AC_PREC  26u

static const pv_token_id PROMPT[] = { 0x10, 0x20, 0x30 };
#define PROMPT_LEN  3

typedef struct {
    const uint8_t *data;
    size_t         n_bits;
    size_t         pos;
} bit_reader;

static int bit_reader_read(void *ctx)
{
    bit_reader *r = (bit_reader *)ctx;
    if (r->pos >= r->n_bits) return -1;
    int bit = (r->data[r->pos / 8] >> (7u - (r->pos % 8))) & 1;
    r->pos++;
    return bit;
}

typedef struct {
    uint8_t *data;
    size_t   capacity_bits;
    size_t   pos;
} bit_writer;

static int bit_writer_write(void *ctx, int bit)
{
    bit_writer *w = (bit_writer *)ctx;
    if (w->pos >= w->capacity_bits) return -1;
    if (bit) w->data[w->pos / 8] |= (uint8_t)(0x80u >> (w->pos % 8));
    w->pos++;
    return 0;
}

static void fill_random(uint8_t *buf, size_t len, uint64_t seed)
{
    uint64_t s = seed ? seed : 1u;
    for (size_t i = 0; i < len; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        buf[i] = (uint8_t)(s & 0xFFu);
    }
}

/*
 * Test the bits→symbols→bits round-trip.
 * n_content_bits: the "meaningful" bits we want to recover.
 * n_total_bits:   the total bits fed to the AC decoder (content + padding).
 *                 Padding is zero-filled.
 * Returns 0 on pass, 1 on fail.
 */
static int test_roundtrip(size_t n_content_bits, size_t n_total_bits)
{
    const size_t dist_cap = 65536;
    size_t n_content_bytes = (n_content_bits + 7) / 8;
    size_t n_total_bytes   = (n_total_bits + 7) / 8;

    uint8_t *input = calloc(n_total_bytes, 1);
    fill_random(input, n_content_bytes, n_content_bits);
    /* Mask trailing bits of content */
    if (n_content_bits % 8 != 0)
        input[n_content_bytes - 1] &= (uint8_t)(0xFF << (8 - (n_content_bits % 8)));
    /* Rest is zero padding from calloc */

    /* Phase 1: AC decode bits → symbols */
    pv_model *model = pv_mock_model_new(SEED, VOCAB_SIZE);
    assert(model);

    uint32_t    *cumfreq = malloc((dist_cap + 1) * sizeof(*cumfreq));
    pv_token_id *tok_buf = malloc(dist_cap * sizeof(*tok_buf));
    pv_token_id *ctx     = malloc(4096 * sizeof(*ctx));
    assert(cumfreq && tok_buf && ctx);

    memcpy(ctx, PROMPT, PROMPT_LEN * sizeof(*PROMPT));
    size_t ctx_len = PROMPT_LEN;

    bit_reader reader = { input, n_total_bits, 0 };
    pv_ac_decoder *dec = pv_ac_decoder_new(bit_reader_read, &reader);
    assert(dec);

    pv_distribution dist = { cumfreq, tok_buf, 0, dist_cap };
    pv_token_id *symbols = malloc(4096 * sizeof(*symbols));
    size_t n_sym = 0;

    while (reader.pos < n_total_bits) {
        dist.n_symbols = 0;
        assert(model->next_dist(model, ctx, ctx_len, &dist) == 0);
        size_t sym_idx;
        assert(pv_ac_decoder_decode(dec, cumfreq, dist.n_symbols, &sym_idx) == 0);
        pv_token_id tok = dist.tokens[sym_idx];
        symbols[n_sym++] = tok;
        ctx[ctx_len++] = tok;
    }
    pv_ac_decoder_free(dec);
    pv_mock_model_free(model);
    free(ctx);

    /* Phase 2: AC encode symbols → bits */
    model = pv_mock_model_new(SEED, VOCAB_SIZE);
    assert(model);
    ctx = malloc(4096 * sizeof(*ctx));
    memcpy(ctx, PROMPT, PROMPT_LEN * sizeof(*PROMPT));
    ctx_len = PROMPT_LEN;

    size_t out_cap = n_total_bits * 2 + 256;
    uint8_t *output = calloc((out_cap + 7) / 8, 1);
    bit_writer writer = { output, out_cap, 0 };
    pv_ac_encoder *enc = pv_ac_encoder_new(bit_writer_write, &writer);
    assert(enc);

    for (size_t t = 0; t < n_sym; t++) {
        dist.n_symbols = 0;
        assert(model->next_dist(model, ctx, ctx_len, &dist) == 0);
        size_t rank = dist.n_symbols;
        for (size_t i = 0; i < dist.n_symbols; i++) {
            if (dist.tokens[i] == symbols[t]) { rank = i; break; }
        }
        assert(rank < dist.n_symbols);
        assert(pv_ac_encoder_encode(enc, cumfreq, dist.n_symbols, rank) == 0);
        ctx[ctx_len++] = symbols[t];
    }
    assert(pv_ac_encoder_finish(enc) == 0);
    size_t K_prime = writer.pos;
    pv_ac_encoder_free(enc);
    pv_mock_model_free(model);
    free(ctx);

    /* Phase 3: compare first n_content_bits */
    int match = 1;
    for (size_t p = 0; p < n_content_bits; p++) {
        int bi = (input[p/8] >> (7 - (p%8))) & 1;
        int bo = (output[p/8] >> (7 - (p%8))) & 1;
        if (bi != bo) {
            fprintf(stderr, "  FAIL content=%zu total=%zu: "
                    "bit %zu differs (expected %d got %d, byte %zu)\n",
                    n_content_bits, n_total_bits, p, bi, bo, p/8);
            match = 0;
            break;
        }
    }

    if (match) {
        printf("  PASS content=%zu total=%zu: symbols=%zu K'=%zu\n",
               n_content_bits, n_total_bits, n_sym, K_prime);
    }

    free(input); free(output); free(symbols); free(cumfreq); free(tok_buf);
    return match ? 0 : 1;
}

int main(void)
{
    int failures = 0;

    printf("=== No padding (total = content) ===\n");
    size_t sizes[] = { 56, 64, 128, 256, 512 };
    for (size_t i = 0; i < 5; i++)
        failures += test_roundtrip(sizes[i], sizes[i]);

    printf("\n=== With padding: content + 3*PV_AC_PRECISION ===\n");
    for (size_t i = 0; i < 5; i++)
        failures += test_roundtrip(sizes[i], sizes[i] + 3 * PV_AC_PREC);

    printf("\n=== With padding: content + 4*PV_AC_PRECISION ===\n");
    for (size_t i = 0; i < 5; i++)
        failures += test_roundtrip(sizes[i], sizes[i] + 4 * PV_AC_PREC);

    printf("\n=== With large padding: content + 256 ===\n");
    for (size_t i = 0; i < 5; i++)
        failures += test_roundtrip(sizes[i], sizes[i] + 256);

    printf("\n");
    if (failures == 0)
        printf("All tests passed.\n");
    else
        fprintf(stderr, "%d test(s) FAILED.\n", failures);

    return failures ? 1 : 0;
}
