/*
 * arithmetic_coder.c — integer arithmetic coder for Meteor steganography.
 *
 * REFERENCE
 *   Tushar Jois gist (ec8603b711ff61e09167d8fef37c9b86) and meteor.ipynb.
 *   The Python reference uses a fixed-precision integer interval [low, high)
 *   where high is exclusive and the total frequency space is 2^precision.
 *   This C port uses inclusive [low, high] so that both endpoints fit in
 *   uint32_t when precision <= 32.
 *
 * PRECISION
 *   PV_AC_PRECISION = 26 bits, matching the gist.
 *   PV_AC_TOTAL = 2^26 = the total frequency space (exclusive upper bound of
 *   the initial interval).  cumfreq arrays passed in must satisfy
 *   cumfreq[0]==0, cumfreq[n_symbols]==PV_AC_TOTAL.
 *
 * RANGE NARROWING
 *   Python (exclusive high):
 *     new_int_bottom = low + (range * cumfreq[i])     / PV_AC_TOTAL
 *     new_int_top    = low + (range * cumfreq[i+1])   / PV_AC_TOTAL
 *   C translation (inclusive high = exclusive high - 1):
 *     new_low  = low + (range * cumfreq[i])     / PV_AC_TOTAL
 *     new_high = low + (range * cumfreq[i+1])   / PV_AC_TOTAL - 1
 *   Both computed in uint64_t to avoid overflow (range <= 2^26,
 *   cumfreq[i] <= 2^26, product <= 2^52).
 *
 *   When the range is very small (e.g. 2), the product may round to zero
 *   for rare symbols, giving new_high < new_low.  In that case the range
 *   is clamped to 1 (degenerate interval).  E1/E2 normalization quickly
 *   expands a degenerate interval back to full width.
 *
 * RENORMALIZATION — E1/E2 only (no E3)
 *   The Python reference counts matching leading bits with num_same_from_beg
 *   and shifts the interval left, filling low with 0s and high with 1s.
 *   This C port replicates that one bit at a time:
 *
 *   E1 (both top bits 0): emit/consume 0, shift left.
 *   E2 (both top bits 1): emit/consume 1, shift left.
 *
 *   No E3 (underflow) scaling is used.  The Python reference does not use
 *   E3; it handles narrow intervals by continuing with the reduced range.
 *   This avoids the "pending bits" mechanism entirely, which is critical
 *   for Meteor: the encode(decode(bits)) round-trip requires that EVERY
 *   renorm-emitted bit corresponds to an original input bit, with zero
 *   deferred/pending bits.  Without E3, the undetermined region at finish
 *   time is always exactly PV_AC_PRECISION bits.
 *
 * TERMINATION
 *   The encoder finish emits PV_AC_PRECISION bits of e->low (MSB first).
 *   With no E3/pending, this is the complete lower bound.
 */

#include "perniciosavulpis/arithmetic_coder.h"
#include "arithmetic_coder_internal.h"

#include <stdlib.h>

/* -------------------------------------------------------------------------
 * Internal precision aliases (PV_AC_PRECISION and PV_AC_FREQ_TOTAL come
 * from the public header; the rest are private to this translation unit).
 * ------------------------------------------------------------------------- */
#define PV_AC_TOTAL       ((uint64_t)PV_AC_FREQ_TOTAL)        /* 64-bit for maths */
#define PV_AC_TOP_MASK    (1U  << (PV_AC_PRECISION - 1))      /* bit 25    */
#define PV_AC_MASK        ((uint32_t)(PV_AC_FREQ_TOTAL - 1))  /* 0x3FFFFFF */

/* -------------------------------------------------------------------------
 * Encoder struct
 * ------------------------------------------------------------------------- */
struct pv_ac_encoder {
    pv_bit_sink_fn  sink;
    void           *sink_ctx;
    uint32_t        low;
    uint32_t        high;
    uint64_t        pending_bits; /* always 0 — kept for debug_state compat */
    int             error;
};

pv_ac_encoder *pv_ac_encoder_new(pv_bit_sink_fn sink, void *sink_ctx)
{
    pv_ac_encoder *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->sink         = sink;
    e->sink_ctx     = sink_ctx;
    e->low          = 0;
    e->high         = (uint32_t)(PV_AC_TOTAL - 1);
    e->pending_bits = 0;
    e->error        = 0;
    return e;
}

/* -------------------------------------------------------------------------
 * Bit emission helper (defined after struct so the fields are visible)
 * ------------------------------------------------------------------------- */
static void emit_bit(pv_ac_encoder *e, int bit)
{
    if (e->error) return;
    e->error = e->sink(e->sink_ctx, bit);
}

int pv_ac_encoder_encode(pv_ac_encoder *e,
                         const uint32_t *cumfreq, size_t n_symbols,
                         size_t symbol_index)
{
    if (e->error) return e->error;
    (void)n_symbols; /* used implicitly: cumfreq[n_symbols] == PV_AC_TOTAL */

    uint64_t range    = (uint64_t)e->high - (uint64_t)e->low + 1;

    uint64_t bot_prod = (range * (uint64_t)cumfreq[symbol_index])     / PV_AC_TOTAL;
    uint64_t top_prod = (range * (uint64_t)cumfreq[symbol_index + 1]) / PV_AC_TOTAL;
    /* Clamp: ensure at least range 1 after narrowing. */
    if (top_prod <= bot_prod) top_prod = bot_prod + 1;

    e->low  = (uint32_t)((uint64_t)e->low + bot_prod);
    e->high = (uint32_t)((uint64_t)e->low - bot_prod + top_prod - 1);
    /* Note: e->low already updated, so e->high = old_low + top_prod - 1. */

    /*
     * Renormalisation loop: E1 and E2 only.
     *
     * E1 (both top bits 0) or E2 (both top bits 1):
     *   The MSB is determined.  Emit it and shift the interval left,
     *   filling high with 1.
     *
     * No E3 (underflow/midpoint straddling).  The Python reference
     * (encode_arithmetic / decode_arithmetic) does not use E3; it
     * handles narrow intervals naturally.  This eliminates the pending
     * bits mechanism and guarantees that the undetermined region at
     * finish time is always exactly PV_AC_PRECISION bits.
     */
    for (;;) {
        if (e->error) break;

        uint32_t low_top  = e->low  & PV_AC_TOP_MASK;
        uint32_t high_top = e->high & PV_AC_TOP_MASK;

        if (low_top == high_top) {
            /* E1 or E2 */
            int b = low_top ? 1 : 0;
            emit_bit(e, b);
            e->low  = (e->low  << 1)        & PV_AC_MASK;
            e->high = ((e->high << 1) | 1u) & PV_AC_MASK;
        } else {
            break;
        }
    }

    return e->error;
}

int pv_ac_encoder_finish(pv_ac_encoder *e)
{
    if (e->error) return e->error;

    /*
     * Emit PV_AC_PRECISION bits of e->low, MSB first.
     * With no E3/pending, this is the complete lower bound and defines
     * a point inside [low, high] that the decoder can use to identify
     * the final symbol.
     */
    for (int i = (int)PV_AC_PRECISION - 1; i >= 0 && !e->error; i--) {
        emit_bit(e, (int)((e->low >> (unsigned)i) & 1u));
    }

    return e->error;
}

void pv_ac_encoder_free(pv_ac_encoder *e)
{
    free(e);
}

void pv_ac_encoder_debug_state(const pv_ac_encoder *e,
                               uint32_t *out_low,
                               uint32_t *out_high,
                               uint64_t *out_pending)
{
    if (out_low)     *out_low     = e->low;
    if (out_high)    *out_high    = e->high;
    if (out_pending) *out_pending = e->pending_bits;
}

/* -------------------------------------------------------------------------
 * Decoder
 * ------------------------------------------------------------------------- */
struct pv_ac_decoder {
    pv_bit_source_fn  source;
    void             *source_ctx;
    uint32_t          low;
    uint32_t          high;
    uint32_t          value;   /* PV_AC_PRECISION-bit lookahead register */
    int               error;
};

/* Read one bit from the source.  On EOF the source returns -1; we pad with 0
 * (standard arithmetic-coder convention) and do NOT set an error — the
 * finish bits from the encoder guarantee we never truly run short.          */
static int read_bit_d(pv_ac_decoder *d)
{
    if (d->error) return 0;
    int r = d->source(d->source_ctx);
    if (r < 0) return 0;   /* EOF: pad */
    return r;
}

pv_ac_decoder *pv_ac_decoder_new(pv_bit_source_fn source, void *source_ctx)
{
    pv_ac_decoder *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->source     = source;
    d->source_ctx = source_ctx;
    d->low        = 0;
    d->high       = (uint32_t)(PV_AC_TOTAL - 1);
    d->value      = 0;
    /* Prime the lookahead register with the first PV_AC_PRECISION bits. */
    for (unsigned i = 0; i < PV_AC_PRECISION; i++)
        d->value = (d->value << 1) | (uint32_t)read_bit_d(d);
    return d;
}

int pv_ac_decoder_decode(pv_ac_decoder *d,
                         const uint32_t *cumfreq, size_t n_symbols,
                         size_t *out_symbol_index)
{
    if (d->error) return d->error;

    /*
     * WNC (Witten-Neal-Cleary) scaled-value formula:
     *   scaled = ((value - low + 1) * PV_AC_TOTAL - 1) / range
     * Find symbol s such that cumfreq[s] <= scaled < cumfreq[s+1].
     */
    uint64_t range  = (uint64_t)d->high - (uint64_t)d->low + 1;
    uint64_t scaled = ((uint64_t)(d->value - d->low + 1) * PV_AC_TOTAL - 1)
                      / range;

    /* Binary search for the symbol. */
    size_t lo = 0, hi = n_symbols - 1;
    while (lo < hi) {
        size_t mid = lo + (hi - lo + 1) / 2;
        if ((uint64_t)cumfreq[mid] <= scaled)
            lo = mid;
        else
            hi = mid - 1;
    }
    size_t s = lo;
    *out_symbol_index = s;

    /* Interval narrowing — identical math to the encoder, with clamping. */
    uint64_t bot_prod = (range * (uint64_t)cumfreq[s])     / PV_AC_TOTAL;
    uint64_t top_prod = (range * (uint64_t)cumfreq[s + 1]) / PV_AC_TOTAL;
    if (top_prod <= bot_prod) top_prod = bot_prod + 1;

    d->low  = (uint32_t)((uint64_t)d->low + bot_prod);
    d->high = (uint32_t)((uint64_t)d->low - bot_prod + top_prod - 1);

    /*
     * Renormalisation loop — mirrors the encoder exactly, but instead of
     * emitting bits we shift them into d->value from the source.
     *
     * E1/E2 only: top bits agree — shift interval and read one bit.
     * No E3 (underflow) scaling.
     */
    for (;;) {
        if (d->error) break;

        uint32_t low_top  = d->low  & PV_AC_TOP_MASK;
        uint32_t high_top = d->high & PV_AC_TOP_MASK;

        if (low_top == high_top) {
            /* E1 or E2 */
            d->low   = (d->low  << 1)        & PV_AC_MASK;
            d->high  = ((d->high << 1) | 1u) & PV_AC_MASK;
            d->value = ((d->value << 1) | (uint32_t)read_bit_d(d)) & PV_AC_MASK;
        } else {
            break;
        }
    }

    return d->error;
}

void pv_ac_decoder_free(pv_ac_decoder *d)
{
    free(d);
}

void pv_ac_decoder_debug_state(const pv_ac_decoder *d,
                               uint32_t *out_low,
                               uint32_t *out_high,
                               uint32_t *out_value)
{
    if (out_low)   *out_low   = d->low;
    if (out_high)  *out_high  = d->high;
    if (out_value) *out_value = d->value;
}
