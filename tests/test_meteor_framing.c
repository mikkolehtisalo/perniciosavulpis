/*
 * test_meteor_framing.c — bit-exact round-trip tests for the 48-bit framing.
 *
 * DIRECTION UNDER TEST
 *   bytes -> pv_meteor_encode (adds 48-bit header) -> tokens
 *         -> pv_meteor_decode (strips 48-bit header) -> bytes
 *
 * With the 48-bit framing the encode/decode round-trip is bit-exact for
 * arbitrary input: the length field in the header tells decode exactly
 * how many bits to extract, so the last-symbol boundary ambiguity of raw
 * arithmetic coding is resolved.
 *
 * COVERAGE
 *   - 1 to 64 bytes in 1-byte increments (byte-aligned payloads)
 *   - deterministic pseudorandom fill keyed on payload size
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/mock_model.h"

#define SEED        0x0123456789ABCDEFull
#define VOCAB_SIZE  256

static const pv_token_id PROMPT[] = { 0x10, 0x20, 0x30 };
#define PROMPT_LEN  3

/* Deterministic pseudorandom fill using xorshift64 seeded by `seed`. */
static void fill_with_deterministic_random_bytes(uint8_t *buf, size_t len,
                                                 uint64_t seed)
{
    uint64_t s = seed ? seed : 1u;   /* xorshift64 requires nonzero state */
    for (size_t i = 0; i < len; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        buf[i] = (uint8_t)(s & 0xFFu);
    }
}

int main(void)
{
    int failures = 0;

    for (size_t bytes = 1; bytes <= 64; bytes++) {
        uint8_t input[64];
        memset(input, 0, sizeof(input));
        fill_with_deterministic_random_bytes(input, bytes, /*seed=*/bytes);

        /* --- Encode: bytes -> framed tokens --- */
        pv_model *model = pv_mock_model_new(SEED, VOCAB_SIZE);
        assert(model);

        /* Token buffer: framed payload is 48 + bytes*8 bits; with 256-vocab
         * (8 bits/token) that is at most (48 + 64*8)/8 + 16 = 86 tokens.
         * 1024 gives ample headroom.                                        */
        pv_token_id tokens[1024];
        size_t n_tokens = 1024;

        int rc = pv_meteor_encode(model, NULL, PROMPT, PROMPT_LEN,
                                  input, bytes * 8,
                                  tokens, &n_tokens);
        pv_mock_model_free(model);

        if (rc != PV_METEOR_OK) {
            fprintf(stderr, "FAIL bytes=%zu: encode returned %d\n", bytes, rc);
            failures++;
            continue;
        }

        /* --- Decode: framed tokens -> bytes --- */
        model = pv_mock_model_new(SEED, VOCAB_SIZE);
        assert(model);

        uint8_t output[64];
        memset(output, 0, sizeof(output));
        size_t output_bits = 64u * 8u;   /* capacity */

        rc = pv_meteor_decode(model, NULL, PROMPT, PROMPT_LEN,
                              tokens, n_tokens,
                              output, &output_bits);
        pv_mock_model_free(model);

        if (rc != PV_METEOR_OK) {
            fprintf(stderr, "FAIL bytes=%zu: decode returned %d\n", bytes, rc);
            failures++;
            continue;
        }
        if (output_bits != bytes * 8u) {
            fprintf(stderr, "FAIL bytes=%zu: output_bits=%zu expected=%zu\n",
                    bytes, output_bits, bytes * 8u);
            failures++;
            continue;
        }
        if (memcmp(input, output, bytes) != 0) {
            fprintf(stderr, "FAIL bytes=%zu: payload mismatch\n", bytes);
            for (size_t i = 0; i < bytes; i++) {
                if (input[i] != output[i]) {
                    fprintf(stderr,
                            "  first diff at byte %zu: input=0x%02x output=0x%02x\n",
                            i, input[i], output[i]);
                    break;
                }
            }
            failures++;
            continue;
        }

        printf("PASS bytes=%zu tokens=%zu\n", bytes, n_tokens);
    }

    if (failures == 0)
        printf("All framing round-trip tests passed.\n");
    else
        fprintf(stderr, "%d test(s) FAILED.\n", failures);

    return failures ? 1 : 0;
}
