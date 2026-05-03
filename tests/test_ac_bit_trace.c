/*
 * test_ac_bit_trace.c — detailed bit-level trace of the AC round-trip.
 *
 * For a small input (56 bits), trace exactly which bits the decoder reads
 * from the input, and which bits the encoder produces as output.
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

/* Tracing bit reader */
typedef struct {
    const uint8_t *data;
    size_t         n_bits;
    size_t         pos;
} bit_reader;

static int bit_reader_read(void *ctx)
{
    bit_reader *r = (bit_reader *)ctx;
    if (r->pos >= r->n_bits) {
        printf("    read bit[%zu] = -1 (EOF, padded to 0)\n", r->pos);
        r->pos++;
        return -1;
    }
    int bit = (r->data[r->pos / 8] >> (7u - (r->pos % 8))) & 1;
    printf("    read bit[%zu] = %d\n", r->pos, bit);
    r->pos++;
    return bit;
}

/* Tracing bit writer */
typedef struct {
    uint8_t *data;
    size_t   capacity_bits;
    size_t   pos;
} bit_writer;

static int bit_writer_write(void *ctx, int bit)
{
    bit_writer *w = (bit_writer *)ctx;
    if (w->pos >= w->capacity_bits) return -1;
    printf("    write bit[%zu] = %d\n", w->pos, bit);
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

int main(void)
{
    const size_t N_BITS = 56;
    const size_t N_BYTES = 7;
    const size_t dist_cap = 65536;

    uint8_t input[7];
    fill_random(input, N_BYTES, N_BITS);

    printf("Input bytes:");
    for (size_t i = 0; i < N_BYTES; i++) printf(" %02x", input[i]);
    printf("\n");

    printf("Input bits: ");
    for (size_t i = 0; i < N_BITS; i++) {
        printf("%d", (input[i/8] >> (7 - (i%8))) & 1);
        if (i % 8 == 7) printf(" ");
    }
    printf("\n\n");

    /* ---- Phase 1: AC decode (bits → symbols) ---- */
    printf("=== Phase 1: AC decode (bits → symbols) ===\n");

    pv_model *model = pv_mock_model_new(SEED, VOCAB_SIZE);
    assert(model);

    uint32_t    *cumfreq = malloc((dist_cap + 1) * sizeof(*cumfreq));
    pv_token_id *tok_buf = malloc(dist_cap * sizeof(*tok_buf));
    pv_token_id *ctx     = malloc(1024 * sizeof(*ctx));
    assert(cumfreq && tok_buf && ctx);

    memcpy(ctx, PROMPT, PROMPT_LEN * sizeof(*PROMPT));
    size_t ctx_len = PROMPT_LEN;

    bit_reader reader = { input, N_BITS, 0 };
    printf("--- Decoder init (reading %u bits) ---\n", PV_AC_PREC);
    pv_ac_decoder *dec = pv_ac_decoder_new(bit_reader_read, &reader);
    assert(dec);
    printf("--- After init: reader.pos = %zu ---\n\n", reader.pos);

    pv_distribution dist = { cumfreq, tok_buf, 0, dist_cap };
    pv_token_id symbols[256];
    size_t n_sym = 0;

    while (reader.pos < N_BITS) {
        printf("--- Decode symbol %zu (reader.pos=%zu, remaining=%zu) ---\n",
               n_sym, reader.pos, N_BITS - reader.pos);

        dist.n_symbols = 0;
        assert(model->next_dist(model, ctx, ctx_len, &dist) == 0);

        size_t sym_idx;
        assert(pv_ac_decoder_decode(dec, cumfreq, dist.n_symbols, &sym_idx) == 0);

        pv_token_id tok = dist.tokens[sym_idx];
        symbols[n_sym++] = tok;
        ctx[ctx_len++] = tok;

        printf("  → symbol %zu = token %u (sym_idx=%zu, reader.pos=%zu)\n\n",
               n_sym - 1, tok, sym_idx, reader.pos);
    }

    printf("Total: %zu symbols, reader.pos=%zu (input was %zu bits)\n\n",
           n_sym, reader.pos, N_BITS);

    pv_ac_decoder_free(dec);
    pv_mock_model_free(model);
    free(ctx);

    /* ---- Phase 2: AC encode (symbols → bits) ---- */
    printf("=== Phase 2: AC encode (symbols → bits) ===\n");

    model = pv_mock_model_new(SEED, VOCAB_SIZE);
    assert(model);

    ctx = malloc(1024 * sizeof(*ctx));
    memcpy(ctx, PROMPT, PROMPT_LEN * sizeof(*PROMPT));
    ctx_len = PROMPT_LEN;

    uint8_t output[64] = {0};
    bit_writer writer = { output, 512, 0 };
    pv_ac_encoder *enc = pv_ac_encoder_new(bit_writer_write, &writer);
    assert(enc);

    for (size_t t = 0; t < n_sym; t++) {
        printf("--- Encode symbol %zu (token %u) ---\n", t, symbols[t]);

        dist.n_symbols = 0;
        assert(model->next_dist(model, ctx, ctx_len, &dist) == 0);

        size_t rank = dist.n_symbols;
        for (size_t i = 0; i < dist.n_symbols; i++) {
            if (dist.tokens[i] == symbols[t]) { rank = i; break; }
        }
        assert(rank < dist.n_symbols);

        assert(pv_ac_encoder_encode(enc, cumfreq, dist.n_symbols, rank) == 0);
        ctx[ctx_len++] = symbols[t];

        printf("  → writer.pos=%zu after encode\n\n", writer.pos);
    }

    printf("--- Encoder finish ---\n");
    assert(pv_ac_encoder_finish(enc) == 0);
    printf("  → writer.pos=%zu after finish\n\n", writer.pos);

    pv_ac_encoder_free(enc);
    pv_mock_model_free(model);
    free(ctx);

    /* ---- Phase 3: compare ---- */
    printf("=== Comparison (first %zu bits) ===\n", N_BITS);
    printf("Input : ");
    for (size_t i = 0; i < N_BITS; i++) {
        printf("%d", (input[i/8] >> (7 - (i%8))) & 1);
        if (i % 8 == 7) printf(" ");
    }
    printf("\n");
    printf("Output: ");
    for (size_t i = 0; i < N_BITS; i++) {
        printf("%d", (output[i/8] >> (7 - (i%8))) & 1);
        if (i % 8 == 7) printf(" ");
    }
    printf("\n");
    printf("Match : ");
    int first_diff = -1;
    for (size_t i = 0; i < N_BITS; i++) {
        int bi = (input[i/8] >> (7 - (i%8))) & 1;
        int bo = (output[i/8] >> (7 - (i%8))) & 1;
        if (bi == bo) {
            printf(".");
        } else {
            printf("X");
            if (first_diff < 0) first_diff = (int)i;
        }
        if (i % 8 == 7) printf(" ");
    }
    printf("\n");

    if (first_diff >= 0)
        printf("\nFirst diff at bit %d\n", first_diff);
    else
        printf("\nAll bits match!\n");

    free(cumfreq);
    free(tok_buf);
    return first_diff >= 0 ? 1 : 0;
}
