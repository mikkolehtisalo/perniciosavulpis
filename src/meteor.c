/*
 * meteor.c - Meteor steganography encode/decode.
 *
 * BIT-ORDERING CONVENTION
 *
 *   Within every byte of a bit buffer, bit 0 is the most significant bit
 *   (MSB).  Concretely, bit position P maps to:
 *     byte index  = P / 8
 *     bit  index  = 7 - (P % 8)   (0 = MSB, 7 = LSB within the byte)
 *   So bit 0 of the buffer is the MSB of byte 0, bit 7 is the LSB of
 *   byte 0, bit 8 is the MSB of byte 1, and so on.  This convention is
 *   used consistently throughout both the framing and the AC bit I/O.
 *
 * 48-BIT FRAME FORMAT
 *
 *   pv_meteor_encode wraps the caller's ciphertext in a 48-bit header
 *   before passing it to the arithmetic coder:
 *
 *     bits  0-15  : magic  = 0xFEED  (MSB first)
 *     bits 16-47  : K_c    = ciphertext_bits, 32-bit big-endian (MSB first)
 *     bits 48+    : ciphertext payload (K_c bits)
 *
 *   pv_meteor_decode strips and validates this header from the bit stream
 *   recovered by the arithmetic coder, then returns only the payload.
 *
 * SEMANTIC MAPPING
 *
 *   pv_meteor_encode (ciphertext bits -> tokens):
 *     Runs the AC decoder: treats the framed ciphertext as an arithmetic-
 *     coded bit stream and decodes it into token ranks according to the LM
 *     distribution.  Each token selection consumes some bits.
 *
 *   pv_meteor_decode (tokens -> ciphertext bits):
 *     Runs the AC encoder: compresses the token ranks back to a bit stream,
 *     then strips the 48-bit header to recover the original ciphertext.
 *
 * ROUND-TRIP GUARANTEE
 *
 *   AC_decode(AC_encode(bits)) recovers the original bits as a prefix of
 *   the output.  For an N-bit framed stream the first N bits of the
 *   recovered bit stream equal the input frame exactly.  The framing header
 *   carries the payload length K_c so decode knows where the payload ends.
 *
 * STOPPING CONDITION
 *
 *   The encode loop stops when reader.pos >= frame_bits (checked BEFORE
 *   each AC-decoder step).  This means all framed bits have been read by
 *   the source callback.  The AC decoder's 32-bit look-ahead is filled by
 *   whatever bits remained in the stream plus 0-padding from the EOF
 *   handler; for valid AC-encoded ciphertext this terminates cleanly at
 *   exactly the right symbol boundary.
 *
 * DISTRIBUTION DISPATCH
 *
 *   If model->next_dist_raw is non-NULL, it is called to obtain a raw
 *   floating-point distribution, which is then quantized via
 *   pv_distribution_truncate_and_quantize (distribution.h).  Otherwise,
 *   model->next_dist is called directly (backward-compatible path).
 */

#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/arithmetic_coder.h"
#include "perniciosavulpis/distribution.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

int pv_meteor_version(void) { return 1; }

/* -------------------------------------------------------------------------
 * Bit I/O helpers.
 * bit_reader_read returns -1 on EOF; the AC decoder treats -1 as 0 (padding).
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *data;
    size_t         n_bits;
    size_t         pos;
} bit_reader;

static int bit_reader_read(void *ctx)
{
    bit_reader *r = (bit_reader *)ctx;
    if (r->pos >= r->n_bits) return -1; /* EOF -> AC decoder pads with 0 */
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

/* -------------------------------------------------------------------------
 * Internal: fill a pv_distribution from the model for the given context,
 * using next_dist_raw + quantize if available, else next_dist directly.
 *
 * raw_dist, raw_tokens, raw_probs are scratch buffers for the raw path;
 * they must be pre-allocated to raw_cap entries each.
 * ------------------------------------------------------------------------- */
/* -------------------------------------------------------------------------
 * Retokenization filter.
 *
 * For each of the top-k candidates in raw_dist, verify that appending the
 * candidate token to the context produces text that retokenizes to the same
 * token sequence.  Tokens that fail are set to probability 0.
 *
 * This is the standard Meteor retokenization safety check: BPE tokenization
 * is not bijective, so some tokens detokenize to text that retokenizes
 * differently.  Filtering these out ensures the receiver can recover the
 * exact token sequence from the cover text alone.
 * ------------------------------------------------------------------------- */
static int retokenization_filter(pv_model            *model,
                                 const pv_token_id   *ctx,
                                 size_t               ctx_len,
                                 pv_raw_distribution *raw_dist,
                                 size_t               filter_k)
{
    if (raw_dist->n == 0) return 0;

    /* Partial selection sort: move top filter_k entries to front by
     * probability descending, token_id ascending for ties. */
    size_t limit = (raw_dist->n > filter_k) ? filter_k : raw_dist->n;
    for (size_t i = 0; i < limit; i++) {
        size_t best = i;
        for (size_t j = i + 1; j < raw_dist->n; j++) {
            if (raw_dist->probabilities[j] > raw_dist->probabilities[best] ||
                (raw_dist->probabilities[j] == raw_dist->probabilities[best] &&
                 raw_dist->tokens[j] < raw_dist->tokens[best])) {
                best = j;
            }
        }
        if (best != i) {
            double tmp_p = raw_dist->probabilities[i];
            raw_dist->probabilities[i] = raw_dist->probabilities[best];
            raw_dist->probabilities[best] = tmp_p;
            pv_token_id tmp_t = raw_dist->tokens[i];
            raw_dist->tokens[i] = raw_dist->tokens[best];
            raw_dist->tokens[best] = tmp_t;
        }
    }
    /* Discard everything beyond the top-k: only these candidates can
     * survive truncation, so only they need the roundtrip check. */
    raw_dist->n = limit;

    /* Build candidate context buffer: [ctx..., <candidate>] */
    pv_token_id *cand_ctx = malloc((ctx_len + 1) * sizeof(*cand_ctx));
    if (!cand_ctx) return -1;
    if (ctx_len > 0) memcpy(cand_ctx, ctx, ctx_len * sizeof(*ctx));

    size_t retok_cap = ctx_len + 256;
    pv_token_id *retok_buf = malloc(retok_cap * sizeof(*retok_buf));
    if (!retok_buf) { free(cand_ctx); return -1; }

    size_t safe_count = 0;

    for (size_t i = 0; i < limit; i++) {
        cand_ctx[ctx_len] = raw_dist->tokens[i];

        /* Detokenize full candidate sequence */
        char *text = model->tokens_to_text(model, cand_ctx, ctx_len + 1);
        if (!text) { raw_dist->probabilities[i] = 0.0; continue; }

        /* Retokenize */
        size_t retok_n = retok_cap;
        int rc = model->text_to_tokens(model, text, retok_buf, &retok_n, retok_cap);
        free(text);
        if (rc != 0) { raw_dist->probabilities[i] = 0.0; continue; }

        /* Check: retokenized prefix matches original ctx + candidate */
        int safe = (retok_n >= ctx_len + 1);
        if (safe) {
            for (size_t j = 0; j < ctx_len + 1; j++) {
                if (retok_buf[j] != cand_ctx[j]) { safe = 0; break; }
            }
        }

        if (!safe)
            raw_dist->probabilities[i] = 0.0;
        else
            safe_count++;
    }

    free(cand_ctx);
    free(retok_buf);

    if (safe_count == 0) return -1;  /* all tokens filtered — should not happen */
    return 0;
}

static int get_dist(pv_model                   *model,
                    const pv_truncation_params *trunc,
                    const pv_token_id          *ctx,
                    size_t                      ctx_len,
                    pv_distribution            *dist,
                    pv_raw_distribution        *raw_dist)
{
    if (model->next_dist_raw) {
        raw_dist->n = 0;
        if (model->next_dist_raw(model, ctx, ctx_len, raw_dist) != 0) return -1;
        if (raw_dist->n == 0) return -1;

        /* Apply retokenization filter before truncation/quantization. */
        if (trunc && trunc->retokenization_filter &&
            model->tokens_to_text && model->text_to_tokens) {
            size_t filter_k = (trunc->top_k > 0) ? trunc->top_k : 64;
            if (retokenization_filter(model, ctx, ctx_len,
                                      raw_dist, filter_k) != 0)
                return -1;
        }

        dist->n_symbols = 0;
        return pv_distribution_truncate_and_quantize(raw_dist, trunc, dist);
    } else {
        dist->n_symbols = 0;
        return model->next_dist(model, ctx, ctx_len, dist);
    }
}

/* -------------------------------------------------------------------------
 * Shadow bit-sink: counts emitted bits without storing them.
 * Used by the shadow encoder to track how many renorm-determined bits
 * have been produced.
 * ------------------------------------------------------------------------- */
static int shadow_sink(void *ctx, int bit)
{
    (void)bit;
    size_t *count = (size_t *)ctx;
    (*count)++;
    return 0;
}

/* -------------------------------------------------------------------------
 * pv_meteor_encode
 *
 * Builds a 48-bit framed buffer B:
 *   [0xFEED (16 bits)] [ciphertext_bits as uint32 big-endian (32 bits)] [ciphertext]
 * then feeds B to the AC decoder to produce the token sequence.
 *
 * A shadow AC encoder runs in lock-step with the decoder.  Each decoded
 * symbol is immediately re-encoded by the shadow encoder, whose renorm
 * output tracks how many bits of B are "determined" (will be reproduced
 * exactly by the decode-side encoder).  The loop continues until the
 * shadow encoder's output covers all frame_bits, guaranteeing a bit-exact
 * round-trip.
 *
 * After the frame content is exhausted, the AC decoder receives zero-
 * padded bits (standard EOF handling), producing additional symbols whose
 * sole purpose is to drive the shadow encoder's renorm past frame_bits.
 * ------------------------------------------------------------------------- */
int pv_meteor_encode(pv_model                   *model,
                     const pv_truncation_params *trunc,
                     const pv_token_id          *prompt,     size_t prompt_len,
                     const uint8_t              *ciphertext, size_t ciphertext_bits,
                     pv_token_id                *out_tokens,  size_t *out_n_tokens)
{
    /* Validate: ciphertext_bits must fit in 32 bits and be <= 2^30. */
    if (ciphertext_bits > (size_t)(1u << 30)) return PV_METEOR_ERR_BAD_LENGTH;

    /* Build framed buffer B = [magic(16) | K_c(32) | ciphertext(K_c)]. */
    size_t frame_bits  = 48u + ciphertext_bits;
    size_t frame_bytes = (frame_bits + 7u) / 8u;
    uint8_t *frame_buf = calloc(frame_bytes, 1);
    if (!frame_buf) return -1;

    /* Bits 0-15: magic 0xFEED, MSB first. */
    frame_buf[0] = 0xFEu;
    frame_buf[1] = 0xEDu;

    /* Bits 16-47: ciphertext_bits as 32-bit big-endian (MSB at bit 16). */
    uint32_t kc = (uint32_t)ciphertext_bits;
    frame_buf[2] = (uint8_t)(kc >> 24);
    frame_buf[3] = (uint8_t)(kc >> 16);
    frame_buf[4] = (uint8_t)(kc >>  8);
    frame_buf[5] = (uint8_t)(kc      );

    /* Bits 48+: ciphertext payload.  Bit 48 = byte 6, so copy directly. */
    if (ciphertext_bits > 0u) {
        size_t ct_bytes = (ciphertext_bits + 7u) / 8u;
        memcpy(frame_buf + 6, ciphertext, ct_bytes);
        /* Mask trailing bits in the last byte if ciphertext_bits % 8 != 0. */
        if (ciphertext_bits % 8u != 0u) {
            frame_buf[6u + ciphertext_bits / 8u] &=
                (uint8_t)(0xFFu << (8u - (ciphertext_bits % 8u)));
        }
    }

    /* ---- AC decode loop (bits -> tokens) with shadow encoder ---- */
    size_t token_cap = *out_n_tokens;
    *out_n_tokens = 0;

    const size_t dist_cap = 131072; /* large enough for Llama 3.2 (128256 tokens) */
    uint32_t    *cumfreq  = malloc((dist_cap + 1) * sizeof(*cumfreq));
    pv_token_id *tok_buf  = malloc(dist_cap * sizeof(*tok_buf));
    if (!cumfreq || !tok_buf) {
        free(cumfreq); free(tok_buf); free(frame_buf); return -1;
    }

    pv_token_id *raw_tokens = malloc(dist_cap * sizeof(*raw_tokens));
    double      *raw_probs  = malloc(dist_cap * sizeof(*raw_probs));
    if (!raw_tokens || !raw_probs) {
        free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(frame_buf); return -1;
    }

    size_t ctx_cap = prompt_len + 1024;
    pv_token_id *ctx = malloc(ctx_cap * sizeof(*ctx));
    if (!ctx) {
        free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(frame_buf); return -1;
    }
    memcpy(ctx, prompt, prompt_len * sizeof(*prompt));
    size_t ctx_len = prompt_len;

    /* Feed the framed buffer to the AC decoder.  After the frame content
     * is exhausted the reader returns -1 (EOF) and the decoder pads with 0. */
    bit_reader reader = { frame_buf, frame_bits, 0 };
    pv_ac_decoder *acd = pv_ac_decoder_new(bit_reader_read, &reader);
    if (!acd) {
        free(ctx); free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(frame_buf); return -1;
    }

    /* Shadow encoder: tracks renorm-determined bits without storing them. */
    size_t shadow_bits = 0;
    pv_ac_encoder *shadow_enc = pv_ac_encoder_new(shadow_sink, &shadow_bits);
    if (!shadow_enc) {
        pv_ac_decoder_free(acd);
        free(ctx); free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(frame_buf); return -1;
    }

    pv_distribution dist = { cumfreq, tok_buf, 0, dist_cap };
    pv_raw_distribution raw_dist = { raw_tokens, raw_probs, 0, dist_cap };
    int err = 0;

#ifdef PV_METEOR_DEBUG
    fprintf(stderr, "[DIAG] ENCODE prompt_tokens(%zu):", prompt_len);
    for (size_t i = 0; i < prompt_len; i++) fprintf(stderr, " %u", (unsigned)prompt[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "[DIAG] ENCODE frame_first16: %02x%02x\n", frame_buf[0], frame_buf[1]);
#endif

    int diag_first_dist_done = 0;
    (void)diag_first_dist_done;

    for (;;) {
        /* Stop when the shadow encoder's renorm output covers all frame bits.
         * At this point the decode-side encoder is guaranteed to reproduce
         * the first frame_bits bits of the frame exactly. */
        if (shadow_bits >= frame_bits) break;

        if (*out_n_tokens >= token_cap) { err = -1; break; }

        if (get_dist(model, trunc, ctx, ctx_len, &dist, &raw_dist) != 0) {
            err = -1; break;
        }
        if (dist.n_symbols == 0) { err = -1; break; }

#ifdef PV_METEOR_DEBUG
        if (!diag_first_dist_done) {
            diag_first_dist_done = 1;
            fprintf(stderr, "[DIAG] ENCODE first_dist top5:");
            size_t top = raw_dist.n < 5 ? raw_dist.n : 5;
            for (size_t d = 0; d < top; d++)
                fprintf(stderr, " %u=%.6f", (unsigned)raw_dist.tokens[d], raw_dist.probabilities[d]);
            fprintf(stderr, "\n");
        }
#endif

        size_t sym_idx;
        if (pv_ac_decoder_decode(acd, cumfreq, dist.n_symbols, &sym_idx) != 0) {
            err = -1; break;
        }

        /* Feed the same symbol to the shadow encoder. */
        if (pv_ac_encoder_encode(shadow_enc, cumfreq, dist.n_symbols,
                                 sym_idx) != 0) {
            err = -1; break;
        }

        pv_token_id tok = dist.tokens[sym_idx];
        out_tokens[(*out_n_tokens)++] = tok;

        if (ctx_len >= ctx_cap) {
            size_t new_cap = ctx_cap * 2;
            pv_token_id *new_ctx = realloc(ctx, new_cap * sizeof(*ctx));
            if (!new_ctx) { err = -1; break; }
            ctx     = new_ctx;
            ctx_cap = new_cap;
        }
        ctx[ctx_len++] = tok;
    }

    pv_ac_decoder_free(acd);
    pv_ac_encoder_free(shadow_enc);
    free(frame_buf);

    /* ---- Sentence completion: greedy generation until sentence boundary ---- */
    if (!err && trunc && trunc->sentence_completion &&
        model->tokens_to_text && model->next_dist_raw) {
        /* Generate tokens greedily (argmax) until one contains sentence-ending
         * punctuation.  These tokens carry no data — the decoder ignores them
         * because the frame header is self-delimiting.  Cap at 128 extra tokens
         * to prevent runaway generation. */
        static const size_t MAX_COMPLETION_TOKENS = 128;
        size_t completion_count = 0;

        while (completion_count < MAX_COMPLETION_TOKENS &&
               *out_n_tokens < token_cap) {
            if (get_dist(model, trunc, ctx, ctx_len, &dist, &raw_dist) != 0)
                break;
            if (raw_dist.n == 0) break;

            /* Find argmax token in the raw distribution. */
            size_t best = 0;
            for (size_t i = 1; i < raw_dist.n; i++) {
                if (raw_dist.probabilities[i] > raw_dist.probabilities[best])
                    best = i;
            }
            pv_token_id tok = raw_dist.tokens[best];
            out_tokens[(*out_n_tokens)++] = tok;

            if (ctx_len >= ctx_cap) {
                size_t new_cap = ctx_cap * 2;
                pv_token_id *new_ctx = realloc(ctx, new_cap * sizeof(*ctx));
                if (!new_ctx) break;
                ctx     = new_ctx;
                ctx_cap = new_cap;
            }
            ctx[ctx_len++] = tok;
            completion_count++;

            /* Check if this token's text contains sentence-ending punctuation. */
            pv_token_id single = tok;
            char *text = model->tokens_to_text(model, &single, 1);
            if (text) {
                int is_end = 0;
                for (const char *p = text; *p; p++) {
                    if (*p == '.' || *p == '?' || *p == '!' || *p == '\n') {
                        is_end = 1;
                        break;
                    }
                }
                free(text);
                if (is_end) break;
            }
        }
    }

    free(ctx);
    free(cumfreq);
    free(tok_buf);
    free(raw_tokens);
    free(raw_probs);
    return err ? err : PV_METEOR_OK;
}

/* -------------------------------------------------------------------------
 * pv_meteor_decode
 *
 * Runs the AC encoder (token ranks -> bits) into an internal buffer B',
 * validates the 48-bit frame header, then copies the payload to the
 * caller's output buffer.
 * ------------------------------------------------------------------------- */
int pv_meteor_decode(pv_model                   *model,
                     const pv_truncation_params *trunc,
                     const pv_token_id          *prompt, size_t prompt_len,
                     const pv_token_id          *tokens, size_t n_tokens,
                     uint8_t                    *out_ciphertext, size_t *out_n_bits)
{
    /* Allocate internal buffer B' large enough to hold the decoded bits.
     * Upper bound: PV_AC_PRECISION bits per symbol + 128 bits of finish slack.
     * The +64 specified by the algorithm is covered by this margin.           */
    size_t b_prime_bits  = n_tokens * (size_t)(PV_AC_PRECISION + 8u) + 256u;
    /* Minimum room for the 48-bit header even for n_tokens == 0. */
    if (b_prime_bits < 256u) b_prime_bits = 256u;
    size_t b_prime_bytes = (b_prime_bits + 7u) / 8u;

    uint8_t *b_prime = calloc(b_prime_bytes, 1);
    if (!b_prime) return -1;

    /* ---- AC encode loop (tokens -> bits) into b_prime ---- */
    const size_t dist_cap = 131072; /* large enough for Llama 3.2 (128256 tokens) */
    uint32_t    *cumfreq  = malloc((dist_cap + 1) * sizeof(*cumfreq));
    pv_token_id *tok_buf  = malloc(dist_cap * sizeof(*tok_buf));
    if (!cumfreq || !tok_buf) {
        free(cumfreq); free(tok_buf); free(b_prime); return -1;
    }

    pv_token_id *raw_tokens = malloc(dist_cap * sizeof(*raw_tokens));
    double      *raw_probs  = malloc(dist_cap * sizeof(*raw_probs));
    if (!raw_tokens || !raw_probs) {
        free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(b_prime); return -1;
    }

    size_t ctx_cap = prompt_len + n_tokens + 1;
    pv_token_id *ctx = malloc(ctx_cap * sizeof(*ctx));
    if (!ctx) {
        free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(b_prime); return -1;
    }
    memcpy(ctx, prompt, prompt_len * sizeof(*prompt));
    size_t ctx_len = prompt_len;

    bit_writer writer = { b_prime, b_prime_bits, 0 };
    pv_ac_encoder *ace = pv_ac_encoder_new(bit_writer_write, &writer);
    if (!ace) {
        free(ctx); free(cumfreq); free(tok_buf); free(raw_tokens); free(raw_probs);
        free(b_prime); return -1;
    }

    pv_distribution dist = { cumfreq, tok_buf, 0, dist_cap };
    pv_raw_distribution raw_dist = { raw_tokens, raw_probs, 0, dist_cap };
    int err = 0;

#ifdef PV_METEOR_DEBUG
    fprintf(stderr, "[DIAG] DECODE prompt_tokens(%zu):", prompt_len);
    for (size_t i = 0; i < prompt_len; i++) fprintf(stderr, " %u", (unsigned)prompt[i]);
    fprintf(stderr, "\n");
#endif

    int diag_first_dist_done_dec = 0;
    (void)diag_first_dist_done_dec;

    for (size_t t = 0; t < n_tokens; t++) {
        if (get_dist(model, trunc, ctx, ctx_len, &dist, &raw_dist) != 0) {
            err = -1; break;
        }
        if (dist.n_symbols == 0) { err = -1; break; }

#ifdef PV_METEOR_DEBUG
        if (!diag_first_dist_done_dec) {
            diag_first_dist_done_dec = 1;
            fprintf(stderr, "[DIAG] DECODE first_dist top5:");
            size_t top = raw_dist.n < 5 ? raw_dist.n : 5;
            for (size_t d = 0; d < top; d++)
                fprintf(stderr, " %u=%.6f", (unsigned)raw_dist.tokens[d], raw_dist.probabilities[d]);
            fprintf(stderr, "\n");
        }
#endif

        /* Find rank of tokens[t] in this distribution. */
        size_t rank = dist.n_symbols;
        for (size_t i = 0; i < dist.n_symbols; i++) {
            if (dist.tokens[i] == tokens[t]) { rank = i; break; }
        }
        if (rank == dist.n_symbols) { err = -1; break; }

        if (pv_ac_encoder_encode(ace, cumfreq, dist.n_symbols, rank) != 0) {
            err = -1; break;
        }

        ctx[ctx_len++] = tokens[t];
    }

    /* Do NOT call pv_ac_encoder_finish.  The renorm bits emitted during
     * encode are an exact reproduction of the original frame bits (this
     * is the fundamental E1/E2/E3 symmetry property).  The finish call
     * would append PV_AC_PRECISION + pending bits representing the
     * encoder's lower bound, which differs from the original input.
     *
     * The encode side (pv_meteor_encode) uses a shadow encoder to
     * guarantee that the renorm output covers at least frame_bits,
     * so the header and payload are fully present without finish.     */
    pv_ac_encoder_free(ace);

    free(ctx);
    free(cumfreq);
    free(tok_buf);
    free(raw_tokens);
    free(raw_probs);

    if (err) { free(b_prime); return err; }

#ifdef PV_METEOR_DEBUG
    fprintf(stderr, "[DIAG] DECODE recovered_first16: %02x%02x\n", b_prime[0], b_prime[1]);
#endif

    /* ---- Validate 48-bit frame header ---- */
    size_t K_b_prime = writer.pos;   /* total bits written into B' */

    #ifdef PV_METEOR_DEBUG
    {
        fprintf(stderr, "DECODE: K_b_prime=%zu n_tokens=%zu\n", K_b_prime, n_tokens);
        fprintf(stderr, "  b_prime[0..7]:");
        for (size_t i = 0; i < 8 && i < (K_b_prime+7)/8; i++)
            fprintf(stderr, " %02x", b_prime[i]);
        fprintf(stderr, "\n");
    }
    #endif

    int rc = PV_METEOR_OK;

    if (K_b_prime < 48u) {
        rc = PV_METEOR_ERR_BAD_LENGTH;
        goto done;
    }

    {
        /* Bits 0-15: magic word (big-endian, MSB-first). */
        uint16_t magic = (uint16_t)(((uint16_t)b_prime[0] << 8) | b_prime[1]);
        if (magic != 0xFEEDu) {
            rc = PV_METEOR_ERR_BAD_MAGIC;
            goto done;
        }

        /* Bits 16-47: payload length K_c as 32-bit big-endian. */
        uint32_t K_c = ((uint32_t)b_prime[2] << 24)
                     | ((uint32_t)b_prime[3] << 16)
                     | ((uint32_t)b_prime[4] <<  8)
                     |  (uint32_t)b_prime[5];

        if (K_c > (1u << 30)) {
            rc = PV_METEOR_ERR_BAD_LENGTH;
            goto done;
        }
        if ((uint64_t)K_c + 48u > (uint64_t)K_b_prime) {
            rc = PV_METEOR_ERR_BAD_LENGTH;
            goto done;
        }

        /* Validate caller's output buffer is large enough. */
        if (K_c > *out_n_bits) {
            rc = PV_METEOR_ERR_BAD_LENGTH;
            goto done;
        }

        /* Copy payload bits from B'[48..48+K_c) to out_ciphertext[0..K_c).
         * Bit 48 of B' = byte 6 of B', so we can memcpy directly.          */
        memset(out_ciphertext, 0, (*out_n_bits + 7u) / 8u);
        if (K_c > 0u) {
            size_t payload_bytes = (K_c + 7u) / 8u;
            memcpy(out_ciphertext, b_prime + 6, payload_bytes);
            /* Clear trailing bits in last byte if K_c is not byte-aligned. */
            if (K_c % 8u != 0u) {
                out_ciphertext[K_c / 8u] &=
                    (uint8_t)(0xFFu << (8u - (K_c % 8u)));
            }
        }
        *out_n_bits = K_c;
    }

done:
    free(b_prime);
    return rc;
}
