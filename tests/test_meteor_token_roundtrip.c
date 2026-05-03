/*
 * test_meteor_token_roundtrip.c
 *
 * Runs pv_meteor_encode with the conference prompt + 5-byte "Hello" ciphertext,
 * then verifies that tokenize(detokenize(tokens)) == tokens.
 *
 * Each token's ID and escaped text piece is printed so we can see exactly
 * which tokens Meteor selects and whether any cause round-trip failure.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "perniciosavulpis/llama_model.h"
#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/distribution.h"

#define LLAMA_32_VOCAB  128256
#define MAX_TOKENS      262144
#define CTX_MAX         2048

static void print_escaped(const char *s)
{
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if      (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else if (c < 0x20 || c == 0x7f) printf("\\x%02x", c);
        else printf("%c", c);
    }
}

int main(void)
{
    /* ---- Load 1B model ---- */
    char *model_path = pv_llama_default_model_path_1b();
    if (!model_path) { printf("SKIP: 1B model not found\n"); return 0; }
    printf("Model: %s\n\n", model_path);

    pv_llama_config cfg = { model_path, 2048, 10 };
    pv_model *m = pv_llama_model_new(&cfg);
    free(model_path);
    if (!m) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    /* ---- Tokenize prompt ---- */
    const char *prompt_text = "Hello, it was great seeing you in the conference!";
    pv_token_id prompt_toks[CTX_MAX];
    size_t prompt_len = 0;
    if (m->text_to_tokens(m, prompt_text, prompt_toks, &prompt_len, CTX_MAX) != 0) {
        fprintf(stderr, "FAIL: text_to_tokens\n"); pv_llama_model_free(m); return 1;
    }
    printf("Prompt (%zu tokens): %s\n\n", prompt_len, prompt_text);

    /* ---- Encode "Hello" = 48 65 6c 6c 6f ---- */
    const uint8_t ct[] = { 0x48, 0x65, 0x6c, 0x6c, 0x6f };
    pv_token_id *out = malloc(MAX_TOKENS * sizeof(*out));
    size_t n_out = MAX_TOKENS;

    int rc = pv_meteor_encode(m, NULL,
                               prompt_toks, prompt_len,
                               ct, sizeof(ct) * 8,
                               out, &n_out);
    if (rc != 0) {
        fprintf(stderr, "FAIL: pv_meteor_encode returned %d\n", rc);
        free(out); pv_llama_model_free(m); return 1;
    }
    printf("Meteor encoded %zu tokens:\n", n_out);

    /* ---- Print each token: ID and escaped piece ---- */
    for (size_t i = 0; i < n_out; i++) {
        char *piece = m->tokens_to_text(m, &out[i], 1);
        printf("  [%zu] id=%-7u  piece=\"", i, out[i]);
        if (piece) { print_escaped(piece); free(piece); }
        else printf("(null)");
        printf("\"\n");
    }

    /* ---- Full detokenize → re-tokenize round-trip ---- */
    printf("\n--- Round-trip check ---\n");
    char *full_text = m->tokens_to_text(m, out, n_out);
    if (!full_text) {
        fprintf(stderr, "FAIL: tokens_to_text\n");
        free(out); pv_llama_model_free(m); return 1;
    }
    printf("Full text (%zu bytes): \"", strlen(full_text));
    print_escaped(full_text);
    printf("\"\n\n");

    pv_token_id *recovered = malloc((n_out + 64) * sizeof(*recovered));
    size_t n_recovered = 0;
    if (m->text_to_tokens(m, full_text, recovered, &n_recovered, n_out + 64) != 0) {
        fprintf(stderr, "FAIL: text_to_tokens on full text\n");
        free(full_text); free(out); free(recovered); pv_llama_model_free(m); return 1;
    }
    free(full_text);

    printf("Original  : %zu tokens\n", n_out);
    printf("Recovered : %zu tokens\n", n_recovered);

    int mismatch = 0;
    size_t check_n = n_out < n_recovered ? n_out : n_recovered;
    for (size_t i = 0; i < check_n; i++) {
        if (out[i] != recovered[i]) {
            char *op = m->tokens_to_text(m, &out[i], 1);
            char *rp = m->tokens_to_text(m, &recovered[i], 1);
            printf("  MISMATCH [%zu]: orig id=%u (\"", i, out[i]);
            if (op) { print_escaped(op); free(op); }
            printf("\")  recovered id=%u (\"", recovered[i]);
            if (rp) { print_escaped(rp); free(rp); }
            printf("\")\n");
            mismatch = 1;
        }
    }
    if (n_out != n_recovered) {
        printf("  COUNT MISMATCH: orig=%zu  recovered=%zu\n", n_out, n_recovered);
        mismatch = 1;
    }
    if (!mismatch)
        printf("Round-trip: STABLE\n");
    else
        printf("\nRoot cause confirmed: tokenize(detokenize(tokens)) != tokens\n");

    free(out); free(recovered);
    pv_llama_model_free(m);
    return mismatch ? 1 : 0;
}
