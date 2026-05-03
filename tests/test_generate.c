/*
 * test_generate.c — honest-sampling sanity check for the 1B model.
 *
 * Loads the 1B model, tokenizes a fixed prompt, then generates N_GEN tokens
 * by argmax from next_dist_raw.  This exercises the model directly, with no
 * Meteor arithmetic coding involved, so any repetition loops here are purely
 * a model-quality issue.
 *
 * Usage: test_generate [prompt]
 *   If no argument is given, a hard-coded conference prompt is used.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "perniciosavulpis/llama_model.h"
#include "perniciosavulpis/distribution.h"

#define LLAMA_32_VOCAB  128256
#define N_GEN           50
#define CTX_MAX         2048

int main(int argc, char **argv)
{
    const char *prompt_text = (argc > 1)
        ? argv[1]
        : "Hello, it was great seeing you in the conference!";

    /* ---- Load 1B model ---- */
    char *model_path = pv_llama_default_model_path_1b();
    if (!model_path) {
        printf("SKIP: 1B model not found\n");
        return 0;
    }
    printf("Model: %s\n", model_path);

    pv_llama_config cfg = { model_path, 2048, 10 };
    pv_model *m = pv_llama_model_new(&cfg);
    free(model_path);
    if (!m) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    /* ---- Tokenize prompt ---- */
    pv_token_id ctx[CTX_MAX];
    size_t ctx_len = 0;

    if (m->text_to_tokens(m, prompt_text, ctx, &ctx_len, CTX_MAX) != 0) {
        fprintf(stderr, "FAIL: text_to_tokens\n");
        pv_llama_model_free(m); return 1;
    }
    printf("Prompt (%zu tokens): %s\n", ctx_len, prompt_text);
    printf("Generated text:\n");

    /* ---- Allocate raw distribution scratch ---- */
    pv_raw_distribution raw;
    raw.tokens        = malloc(LLAMA_32_VOCAB * sizeof(*raw.tokens));
    raw.probabilities = malloc(LLAMA_32_VOCAB * sizeof(*raw.probabilities));
    raw.n             = 0;
    raw.capacity      = LLAMA_32_VOCAB;
    if (!raw.tokens || !raw.probabilities) {
        fprintf(stderr, "FAIL: alloc\n");
        free(raw.tokens); free(raw.probabilities);
        pv_llama_model_free(m); return 1;
    }

    /* ---- Argmax generation loop ---- */
    pv_token_id generated[N_GEN];
    size_t n_gen = 0;

    for (int step = 0; step < N_GEN; step++) {
        raw.n = 0;
        if (m->next_dist_raw(m, ctx, ctx_len, &raw) != 0) {
            fprintf(stderr, "FAIL: next_dist_raw at step %d\n", step);
            break;
        }

        /* Argmax over probabilities. */
        size_t best = 0;
        for (size_t i = 1; i < raw.n; i++) {
            if (raw.probabilities[i] > raw.probabilities[best])
                best = i;
        }
        pv_token_id tok = raw.tokens[best];
        generated[n_gen++] = tok;

        /* Decode and print this single token. */
        char *piece = m->tokens_to_text(m, &tok, 1);
        if (piece) { printf("%s", piece); fflush(stdout); free(piece); }

        /* Append to context (stop if full). */
        if (ctx_len < CTX_MAX)
            ctx[ctx_len++] = tok;
    }
    printf("\n");

    printf("\nToken IDs:");
    for (size_t i = 0; i < n_gen; i++) printf(" %u", generated[i]);
    printf("\n");

    /* ---- Round-trip check: detokenize → re-tokenize, compare IDs ---- */
    printf("\n--- tokenize(detokenize(tokens)) round-trip check ---\n");
    char *full_text = m->tokens_to_text(m, generated, n_gen);
    if (!full_text) {
        fprintf(stderr, "FAIL: tokens_to_text\n");
        free(raw.tokens); free(raw.probabilities); pv_llama_model_free(m); return 1;
    }
    /* Print as escaped bytes so hidden characters are visible. */
    printf("Detokenized (%zu bytes): ", strlen(full_text));
    for (const char *p = full_text; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else if (c < 0x20 || c == 0x7f) printf("\\x%02x", c);
        else printf("%c", c);
    }
    printf("\n");

    pv_token_id recovered[N_GEN + 8];
    size_t n_recovered = 0;
    if (m->text_to_tokens(m, full_text, recovered, &n_recovered, N_GEN + 8) != 0) {
        fprintf(stderr, "FAIL: text_to_tokens\n");
        free(full_text); free(raw.tokens); free(raw.probabilities); pv_llama_model_free(m); return 1;
    }
    free(full_text);

    printf("Original  : %zu tokens\n", n_gen);
    printf("Recovered : %zu tokens\n", n_recovered);

    int mismatch = 0;
    size_t check_n = n_gen < n_recovered ? n_gen : n_recovered;
    for (size_t i = 0; i < check_n; i++) {
        if (generated[i] != recovered[i]) {
            printf("  MISMATCH at [%zu]: orig=%u  recovered=%u\n", i, generated[i], recovered[i]);
            mismatch = 1;
        }
    }
    if (n_gen != n_recovered) {
        printf("  COUNT MISMATCH: orig=%zu  recovered=%zu\n", n_gen, n_recovered);
        mismatch = 1;
    }
    if (!mismatch) printf("Round-trip: STABLE (all %zu token IDs match)\n", n_gen);

    free(raw.tokens);
    free(raw.probabilities);
    pv_llama_model_free(m);
    return 0;
}
