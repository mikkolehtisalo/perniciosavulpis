/*
 * test_arithmetic_coder_roundtrip.c
 *
 * Tests for range narrowing and E1/E2 scaling (no E3).
 *
 * PV_AC_PRECISION = 26, PV_AC_TOTAL = 2^26 = 67108864.
 *
 * ----------------------------------------------------------------------------
 * E1/E2 expected behaviour (4-symbol uniform):
 *   Symbol 0 -> interval [0, T/4-1]:          two E1s, emit 0 0
 *   Symbol 3 -> interval [3T/4, T-1]:         two E2s, emit 1 1
 *
 * ----------------------------------------------------------------------------
 * Midspan distribution ("midspan3"): 3 symbols
 *   cumfreq = { 0, T/4, 3T/4, T }
 *   Symbol 1: [T/4, 3T/4)  - middle half, no E1/E2 from initial state
 *   Bits are deferred until the next symbol resolves the interval.
 *
 * Narrow distribution ("narrow3"): 3 symbols
 *   cumfreq = { 0, 3T/8, 5T/8, T }
 *   Symbol 1: [3T/8, 5T/8) — deeply straddling, no E1/E2 from initial state
 *
 * Note: without E3, symbols that straddle the midpoint produce no bits
 * during their encode step; the bits emerge during subsequent encode calls
 * when E1/E2 eventually resolves the interval. The final bit sequences
 * are identical to what an E3 implementation would produce.
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "../src/arithmetic_coder_internal.h"

#define T  67108864UL   /* PV_AC_TOTAL = 2^26 */

/* -------------------------------------------------------------------------
 * Bit sink that records emitted bits.
 * ------------------------------------------------------------------------- */
#define BIT_BUF_CAP 256

typedef struct {
    int    bits[BIT_BUF_CAP];
    size_t count;
} bit_buf;

static int record_sink(void *ctx, int bit)
{
    bit_buf *b = (bit_buf *)ctx;
    if (b->count >= BIT_BUF_CAP) return -1;
    b->bits[b->count++] = bit;
    return 0;
}

/* -------------------------------------------------------------------------
 * Distributions
 * ------------------------------------------------------------------------- */

/* 4-symbol uniform: each symbol = T/4 */
static const uint32_t uniform4[5] = { 0, T/4, T/2, 3*(T/4), T };

/* 3-symbol midspan: sym 1 occupies the middle half [T/4, 3T/4) */
static const uint32_t midspan3[4] = { 0, T/4, 3*(T/4), T };

/* 3-symbol narrow: sym 1 occupies [3T/8, 5T/8) — double-E3 per encode */
static const uint32_t narrow3[4]  = { 0, 3*(T/8), 5*(T/8), T };

/* -------------------------------------------------------------------------
 * Helper: encode a sequence and compare emitted bits to expected.
 * Returns 0 on pass, 1 on fail.
 * ------------------------------------------------------------------------- */
static int check_sequence(const char *label,
                           const uint32_t *dist, size_t n_syms,
                           const size_t *syms, size_t n,
                           const int *expected_bits, size_t expected_count)
{
    bit_buf buf = { .count = 0 };
    pv_ac_encoder *e = pv_ac_encoder_new(record_sink, &buf);
    if (!e) { fprintf(stderr, "FAIL %s: alloc\n", label); return 1; }

    for (size_t i = 0; i < n; i++) {
        if (pv_ac_encoder_encode(e, dist, n_syms, syms[i]) != 0) {
            fprintf(stderr, "FAIL %s: encode[%zu] error\n", label, i);
            pv_ac_encoder_free(e); return 1;
        }
    }

    uint32_t low, high; uint64_t pending;
    pv_ac_encoder_debug_state(e, &low, &high, &pending);
    pv_ac_encoder_free(e);

    /* Print state */
    printf("  %s: [", label);
    for (size_t i = 0; i < buf.count; i++) printf("%d", buf.bits[i]);
    printf("] (%zu bits)  low=%u high=%u pending=%llu\n",
           buf.count, low, high, (unsigned long long)pending);

    if (buf.count != expected_count) {
        fprintf(stderr, "FAIL %s: expected %zu bits got %zu\n",
                label, expected_count, buf.count);
        return 1;
    }
    for (size_t i = 0; i < expected_count; i++) {
        if (buf.bits[i] != expected_bits[i]) {
            fprintf(stderr, "FAIL %s: bit[%zu] expected %d got %d\n",
                    label, i, expected_bits[i], buf.bits[i]);
            return 1;
        }
    }
    printf("PASS %s\n", label);
    return 0;
}

/* -------------------------------------------------------------------------
 * E1/E2 tests (carry over from previous step, now also verify with E3 loop)
 * ------------------------------------------------------------------------- */
static int test_e1_three_zeros(void)
{
    static const size_t syms[3]  = { 0, 0, 0 };
    static const int    exp[6]   = { 0,0, 0,0, 0,0 };
    return check_sequence("e1_three_zeros", uniform4, 4, syms, 3, exp, 6);
}

static int test_e2_three_threes(void)
{
    static const size_t syms[3]  = { 3, 3, 3 };
    static const int    exp[6]   = { 1,1, 1,1, 1,1 };
    return check_sequence("e2_three_threes", uniform4, 4, syms, 3, exp, 6);
}

static int test_e1e2_alternating(void)
{
    static const size_t syms[4]  = { 0, 3, 0, 3 };
    static const int    exp[8]   = { 0,0, 1,1, 0,0, 1,1 };
    return check_sequence("e1e2_alternating", uniform4, 4, syms, 4, exp, 8);
}

/* -------------------------------------------------------------------------
 * Midpoint-straddling tests (would be E3 territory with E3 enabled).
 * Without E3, the same bit sequences are produced — just deferred until
 * the next symbol resolves the interval via E1/E2.
 * ------------------------------------------------------------------------- */

/* Straddle resolved by E1: [1, 0] -> 0 1 0 */
static int test_e3_resolved_by_e1(void)
{
    static const size_t syms[2] = { 1, 0 };
    static const int    exp[3]  = { 0, 1, 0 };
    return check_sequence("e3_resolved_by_e1", midspan3, 3, syms, 2, exp, 3);
}

/* Straddle resolved by E2: [1, 2] -> 1 0 1 */
static int test_e3_resolved_by_e2(void)
{
    static const size_t syms[2] = { 1, 2 };
    static const int    exp[3]  = { 1, 0, 1 };
    return check_sequence("e3_resolved_by_e2", midspan3, 3, syms, 2, exp, 3);
}

/* Three straddles, resolved by E1: [1,1,1,0] -> 0 1 1 1 0 */
static int test_e3_accumulated(void)
{
    static const size_t syms[4] = { 1, 1, 1, 0 };
    static const int    exp[5]  = { 0, 1, 1, 1, 0 };
    return check_sequence("e3_accumulated", midspan3, 3, syms, 4, exp, 5);
}

/* Deep straddle (narrow3 sym 1), resolved by next symbol: [1, 0] -> 0 1 1 */
static int test_e3_double_per_encode(void)
{
    static const size_t syms[2] = { 1, 0 };
    static const int    exp[3]  = { 0, 1, 1 };
    return check_sequence("e3_double_per_encode", narrow3, 3, syms, 2, exp, 3);
}

/* -------------------------------------------------------------------------
 * Finish tests
 *
 * pv_ac_encoder_finish emits PV_AC_PRECISION bits of e->low (MSB first).
 * With no E3/pending, this is always exactly PV_AC_PRECISION bits.
 *
 * ------------------------------------------------------------------------- */

/*
 * Finish test 1: encode [2] from narrow3, then finish.
 *
 * narrow3 = { 0, 3T/8, 5T/8, T }  (symbol 2: [5T/8, T))
 *
 * encode(2):
 *   new_low = 5T/8 = 41943040, new_high = T-1 = 67108863
 *   E2 (bit25 both 1): emit 1, shift -> low = 16777216, high = 67108863
 *   bit25 of low = 0, bit25 of high = 1 -> no E2; bit24 of high = 1 -> no E3
 *   Encode emits: [1].  State: low = 16777216 = 2^24, pending = 0.
 *
 * finish (low = 16777216 = 0b 00 1000...0  in 26 bits):
 *   b = bit25 of 16777216 = 0  -> emit 0
 *   0 pending bits
 *   bits 24..0 of 16777216: bit24=1, bits23..0=0  -> emit 1, 0, 0, ..., 0
 *   Finish emits: [0, 1, 0, 0, ..., 0]  (26 bits)
 *
 * Full stream (27 bits): [1, 0, 1, 0, 0, ..., 0]
 *   position  0 = 1  (from E2 in encode)
 *   position  1 = 0  (finish: top bit of low)
 *   position  2 = 1  (finish: bit24 of 16777216)
 *   positions 3..26 = 0
 */
static int test_finish_no_pending(void)
{
    static const uint32_t dist[4] = { 0, 3*(T/8), 5*(T/8), T };

    /* Build expected: 27 bits, 1s at positions 0 and 2 only */
    int expected[27];
    for (int i = 0; i < 27; i++) expected[i] = 0;
    expected[0] = 1;  /* E2 bit from encode(2)        */
    expected[2] = 1;  /* bit24 of low=16777216 in finish */

    bit_buf buf = { .count = 0 };
    pv_ac_encoder *e = pv_ac_encoder_new(record_sink, &buf);
    if (!e) { fprintf(stderr, "FAIL test_finish_no_pending: alloc\n"); return 1; }

    size_t sym = 2;
    if (pv_ac_encoder_encode(e, dist, 3, sym) != 0) {
        fprintf(stderr, "FAIL test_finish_no_pending: encode error\n");
        pv_ac_encoder_free(e); return 1;
    }
    if (pv_ac_encoder_finish(e) != 0) {
        fprintf(stderr, "FAIL test_finish_no_pending: finish error\n");
        pv_ac_encoder_free(e); return 1;
    }

    uint32_t low, high; uint64_t pending;
    pv_ac_encoder_debug_state(e, &low, &high, &pending);
    pv_ac_encoder_free(e);

    printf("  test_finish_no_pending: [");
    for (size_t i = 0; i < buf.count; i++) printf("%d", buf.bits[i]);
    printf("] (%zu bits)\n", buf.count);

    if (buf.count != 27) {
        fprintf(stderr, "FAIL test_finish_no_pending: expected 27 bits got %zu\n", buf.count);
        return 1;
    }
    for (int i = 0; i < 27; i++) {
        if (buf.bits[i] != expected[i]) {
            fprintf(stderr, "FAIL test_finish_no_pending: bit[%d] expected %d got %d\n",
                    i, expected[i], buf.bits[i]);
            return 1;
        }
    }
    printf("PASS test_finish_no_pending\n");
    return 0;
}

/*
 * Finish test 2: encode [1] from midspan3, then finish.
 * Without E3, encode(1) narrows to [T/4, 3T/4-1] with no E1/E2 bits
 * emitted (MSBs disagree). No pending bits.
 *
 * finish (low = T/4 = 16777216):
 *   Emits PV_AC_PRECISION = 26 bits of low MSB first.
 *   16777216 = 0b 01 0000 0000 0000 0000 0000 0000  (26 bits)
 *   -> [0, 1, 0, 0, ..., 0]  (26 bits)
 */
static int test_finish_after_narrow(void)
{
    /* Build expected: 26 bits, 1 only at position 1 */
    int expected[26];
    for (int i = 0; i < 26; i++) expected[i] = 0;
    expected[1] = 1;  /* bit24 of low = T/4 */

    bit_buf buf = { .count = 0 };
    pv_ac_encoder *e = pv_ac_encoder_new(record_sink, &buf);
    if (!e) { fprintf(stderr, "FAIL test_finish_after_narrow: alloc\n"); return 1; }

    size_t sym = 1;
    if (pv_ac_encoder_encode(e, midspan3, 3, sym) != 0) {
        fprintf(stderr, "FAIL test_finish_after_narrow: encode error\n");
        pv_ac_encoder_free(e); return 1;
    }
    if (pv_ac_encoder_finish(e) != 0) {
        fprintf(stderr, "FAIL test_finish_after_narrow: finish error\n");
        pv_ac_encoder_free(e); return 1;
    }

    pv_ac_encoder_free(e);

    printf("  test_finish_after_narrow: [");
    for (size_t i = 0; i < buf.count; i++) printf("%d", buf.bits[i]);
    printf("] (%zu bits)\n", buf.count);

    if (buf.count != 26) {
        fprintf(stderr, "FAIL test_finish_after_narrow: expected 26 bits got %zu\n", buf.count);
        return 1;
    }
    for (int i = 0; i < 26; i++) {
        if (buf.bits[i] != expected[i]) {
            fprintf(stderr, "FAIL test_finish_after_narrow: bit[%d] expected %d got %d\n",
                    i, expected[i], buf.bits[i]);
            return 1;
        }
    }
    printf("PASS test_finish_after_narrow\n");
    return 0;
}

/* -------------------------------------------------------------------------
 * Decoder round-trip infrastructure
 *
 * replay_source: serves bits from a bit_buf in order; pads with 0 on EOF.
 * check_roundtrip: encode syms with finish, decode them back, verify match.
 * ------------------------------------------------------------------------- */
typedef struct {
    const int *bits;
    size_t     count;
    size_t     pos;
} replay_buf;

static int replay_source(void *ctx)
{
    replay_buf *rb = (replay_buf *)ctx;
    if (rb->pos >= rb->count) return 0;   /* EOF pad */
    return rb->bits[rb->pos++];
}

static int check_roundtrip(const char *label,
                            const uint32_t *dist, size_t n_syms,
                            const size_t *syms, size_t n)
{
    /* --- Encode --- */
    bit_buf buf = { .count = 0 };
    pv_ac_encoder *e = pv_ac_encoder_new(record_sink, &buf);
    if (!e) { fprintf(stderr, "FAIL %s: alloc encoder\n", label); return 1; }

    for (size_t i = 0; i < n; i++) {
        if (pv_ac_encoder_encode(e, dist, n_syms, syms[i]) != 0) {
            fprintf(stderr, "FAIL %s: encode[%zu]\n", label, i);
            pv_ac_encoder_free(e); return 1;
        }
    }
    if (pv_ac_encoder_finish(e) != 0) {
        fprintf(stderr, "FAIL %s: finish\n", label);
        pv_ac_encoder_free(e); return 1;
    }
    pv_ac_encoder_free(e);

    printf("  %s: encoded %zu bits for %zu symbols\n", label, buf.count, n);

    /* --- Decode --- */
    replay_buf rb = { .bits = buf.bits, .count = buf.count, .pos = 0 };
    pv_ac_decoder *d = pv_ac_decoder_new(replay_source, &rb);
    if (!d) { fprintf(stderr, "FAIL %s: alloc decoder\n", label); return 1; }

    for (size_t i = 0; i < n; i++) {
        size_t got;
        if (pv_ac_decoder_decode(d, dist, n_syms, &got) != 0) {
            fprintf(stderr, "FAIL %s: decode[%zu] error\n", label, i);
            pv_ac_decoder_free(d); return 1;
        }
        if (got != syms[i]) {
            fprintf(stderr, "FAIL %s: sym[%zu] expected %zu got %zu\n",
                    label, i, syms[i], got);
            pv_ac_decoder_free(d); return 1;
        }
    }
    pv_ac_decoder_free(d);
    printf("PASS %s\n", label);
    return 0;
}

/* -------------------------------------------------------------------------
 * Round-trip tests
 * ------------------------------------------------------------------------- */

/* E1/E2 path: all extreme symbols in uniform4 */
static int test_roundtrip_e1e2(void)
{
    static const size_t syms[] = { 0, 3, 0, 3, 0 };
    return check_roundtrip("roundtrip_e1e2", uniform4, 4, syms, 5);
}

/* E3 path: symbols that trigger E3 accumulation */
static int test_roundtrip_e3(void)
{
    static const size_t syms[] = { 1, 0, 1, 2, 0 };
    return check_roundtrip("roundtrip_e3", midspan3, 3, syms, 5);
}

/* Mixed: all symbols present, longer sequence */
static int test_roundtrip_mixed(void)
{
    static const size_t syms[] = { 0, 1, 2, 3, 1, 0, 2, 3, 1, 2 };
    return check_roundtrip("roundtrip_mixed", uniform4, 4, syms, 10);
}

/* Double-E3 per encode (narrow3) */
static int test_roundtrip_double_e3(void)
{
    static const size_t syms[] = { 1, 0, 1, 1, 2 };
    return check_roundtrip("roundtrip_double_e3", narrow3, 3, syms, 5);
}

/* -------------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------------- */
int main(void)
{
    int fail = 0;
    fail |= test_e1_three_zeros();
    fail |= test_e2_three_threes();
    fail |= test_e1e2_alternating();
    fail |= test_e3_resolved_by_e1();
    fail |= test_e3_resolved_by_e2();
    fail |= test_e3_accumulated();
    fail |= test_e3_double_per_encode();
    fail |= test_finish_no_pending();
    fail |= test_finish_after_narrow();
    fail |= test_roundtrip_e1e2();
    fail |= test_roundtrip_e3();
    fail |= test_roundtrip_mixed();
    fail |= test_roundtrip_double_e3();
    return fail;
}
