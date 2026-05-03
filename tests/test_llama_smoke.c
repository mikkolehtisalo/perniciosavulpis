/*
 * test_llama_smoke.c — smoke test for the llama.cpp backend.
 *
 * By default uses the 1B model for fast iteration.  Build with
 * -DPV_SMOKE_USE_3B=1 (via CMake option -DPV_TEST_MODEL_SIZE=3B) to test
 * against the full 3B model instead.
 *
 * Test sequence:
 *  1. Locate the bundled model.  Skip (exit 0) if not found.
 *  2. Load the model with n_ctx=2048, logit_quantization_bits=10.
 *  3. Call next_dist_raw with a small fixed context.  Verify:
 *       - vocab size == LLAMA_32_VOCAB (~128k tokens)
 *       - probabilities sum to 1.0 within 1e-5
 *  4. Report inference time and throughput.
 *  5. Call again with the same context.  Verify byte-identical output
 *     (in-process determinism).
 *  6. Free and reload the model.  Call again.  Verify byte-identical output
 *     (across-load determinism).
 *  7. Reference comparison against tests/reference/<REF_FILENAME>:
 *       - If the file exists: compare byte-for-byte.
 *       - If not: write it as the new reference.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <errno.h>
#ifdef __linux__
#  include <unistd.h>
#endif

#include "perniciosavulpis/llama_model.h"
#include "perniciosavulpis/distribution.h"

/* Llama 3.2 vocabulary size (same for 1B and 3B). */
#define LLAMA_32_VOCAB 128256

/* Select model at compile time. */
#ifdef PV_SMOKE_USE_3B
#  define SMOKE_MODEL_LABEL  "3B"
#  define REF_FILENAME       "llama_smoke_dist.bin"
static char *get_model_path(void) { return pv_llama_default_model_path_3b(); }
#else
#  define SMOKE_MODEL_LABEL  "1B"
#  define REF_FILENAME       "llama_smoke_1b_dist.bin"
static char *get_model_path(void) { return pv_llama_default_model_path_1b(); }
#endif

/* Fixed context: BOS (128000), "Hello" tokens in Llama 3.2 BPE.
 * Any three valid token IDs work; the specific values just ensure the
 * distribution is conditioned on non-trivial content. */
static const pv_token_id g_context[] = { 128000, 9906, 15498 };
#define CONTEXT_LEN (sizeof(g_context) / sizeof(g_context[0]))

/* -------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */

static double wall_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static pv_raw_distribution *alloc_raw_dist(void)
{
    pv_raw_distribution *d = malloc(sizeof(*d));
    if (!d) return NULL;
    d->tokens        = malloc(LLAMA_32_VOCAB * sizeof(*d->tokens));
    d->probabilities = malloc(LLAMA_32_VOCAB * sizeof(*d->probabilities));
    d->n             = 0;
    d->capacity      = LLAMA_32_VOCAB;
    if (!d->tokens || !d->probabilities) {
        free(d->tokens); free(d->probabilities); free(d);
        return NULL;
    }
    return d;
}

static void free_raw_dist(pv_raw_distribution *d)
{
    if (!d) return;
    free(d->tokens);
    free(d->probabilities);
    free(d);
}

/* Returns malloc'd string: directory of the running test binary. */
static char *get_exe_dir(void)
{
#ifdef __linux__
    char buf[4096];
    memset(buf, 0, sizeof(buf));
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n < 0) return NULL;
    buf[n] = '\0';
    char *sep = strrchr(buf, '/');
    if (sep) *sep = '\0';
    return strdup(buf);
#else
    return NULL;
#endif
}

static pv_model *load_model(const char *path)
{
    pv_llama_config cfg;
    cfg.model_path              = path;
    cfg.n_ctx                   = 2048;
    cfg.logit_quantization_bits = 10;
    return pv_llama_model_new(&cfg);
}

static int call_next_dist(pv_model *m, pv_raw_distribution *d)
{
    d->n = 0;
    return m->next_dist_raw(m, g_context, CONTEXT_LEN, d);
}

/* Ensure a directory exists (creates it if absent). Returns 0 on success. */
static int ensure_dir(const char *path)
{
    struct stat st;
    if (stat(path, &st) == 0) return S_ISDIR(st.st_mode) ? 0 : -1;
    if (mkdir(path, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

/* -------------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------------- */
int main(void)
{
    printf("Smoke test model: %s\n", SMOKE_MODEL_LABEL);

    /* ---- Step 1: Locate bundled model ---- */
    char *model_path = get_model_path();
    if (!model_path) {
        printf("SKIP: bundled %s model not found.\n"
               "      Run: git submodule update --init --recursive\n"
               "      and ensure the model file exists in third_party/models/.\n",
               SMOKE_MODEL_LABEL);
        return 0;
    }
    printf("Model: %s\n", model_path);

    /* ---- Step 2: Load model ---- */
    pv_model *m = load_model(model_path);
    if (!m) {
        fprintf(stderr, "FAIL: pv_llama_model_new returned NULL\n");
        free(model_path); return 1;
    }
    printf("Loaded OK.\n");

    /* ---- Step 3: First inference + timing ---- */
    pv_raw_distribution *dist1 = alloc_raw_dist();
    if (!dist1) { fprintf(stderr, "FAIL: alloc\n"); pv_llama_model_free(m); free(model_path); return 1; }

    double t0 = wall_seconds();
    if (call_next_dist(m, dist1) != 0) {
        fprintf(stderr, "FAIL: next_dist_raw (1)\n");
        free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
    }
    double t1 = wall_seconds();
    double elapsed = t1 - t0;
    /* Throughput: tokens processed (context_len) per second. */
    printf("Inference time: %.2f s  |  context: %zu tokens  |  %.2f tok/s\n",
           elapsed, (size_t)CONTEXT_LEN, (double)CONTEXT_LEN / elapsed);

    if ((int)dist1->n != LLAMA_32_VOCAB) {
        fprintf(stderr, "FAIL: vocab size %zu, expected %d\n", dist1->n, LLAMA_32_VOCAB);
        free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
    }
    printf("Vocab size: %zu  OK\n", dist1->n);

    double sum = 0.0;
    for (size_t i = 0; i < dist1->n; i++) sum += dist1->probabilities[i];
    if (fabs(sum - 1.0) > 1e-5) {
        fprintf(stderr, "FAIL: prob sum = %.10f (|delta| = %.2e > 1e-5)\n",
                sum, fabs(sum - 1.0));
        free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
    }
    printf("Prob sum: %.10f  OK\n", sum);

    /* ---- Step 3b: Tokenize/detokenize roundtrip ---- */
    {
        const char *test_text = "Hello, world.";
        pv_token_id toks[128];
        size_t n_toks = 128;
        if (m->text_to_tokens(m, test_text, toks, &n_toks, 128) != 0) {
            fprintf(stderr, "FAIL: text_to_tokens('%s')\n", test_text);
            free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        char *recovered_text = m->tokens_to_text(m, toks, n_toks);
        if (!recovered_text) {
            fprintf(stderr, "FAIL: tokens_to_text returned NULL\n");
            free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        if (strcmp(recovered_text, test_text) != 0) {
            fprintf(stderr, "FAIL: tokenize/detokenize roundtrip:\n"
                            "  input:     '%s'\n"
                            "  recovered: '%s'\n", test_text, recovered_text);
            free(recovered_text);
            free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        free(recovered_text);
        printf("Tokenize/detokenize roundtrip: OK  (%zu tokens)\n", n_toks);
    }

    /* ---- Step 4: In-process determinism ---- */
    pv_raw_distribution *dist2 = alloc_raw_dist();
    if (!dist2) { fprintf(stderr, "FAIL: alloc\n"); free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1; }

    if (call_next_dist(m, dist2) != 0) {
        fprintf(stderr, "FAIL: next_dist_raw (2)\n");
        free_raw_dist(dist1); free_raw_dist(dist2); pv_llama_model_free(m); free(model_path); return 1;
    }

    if (dist1->n != dist2->n ||
        memcmp(dist1->probabilities, dist2->probabilities,
               dist1->n * sizeof(*dist1->probabilities)) != 0) {
        fprintf(stderr, "FAIL: in-process determinism\n");
        free_raw_dist(dist1); free_raw_dist(dist2); pv_llama_model_free(m); free(model_path); return 1;
    }
    printf("In-process determinism: OK\n");
    free_raw_dist(dist2);

    /* ---- Step 5: Across-load determinism ---- */
    pv_llama_model_free(m);
    m = load_model(model_path);
    if (!m) {
        fprintf(stderr, "FAIL: reload failed\n");
        free_raw_dist(dist1); free(model_path); return 1;
    }

    pv_raw_distribution *dist3 = alloc_raw_dist();
    if (!dist3) { fprintf(stderr, "FAIL: alloc\n"); free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1; }

    if (call_next_dist(m, dist3) != 0) {
        fprintf(stderr, "FAIL: next_dist_raw (after reload)\n");
        free_raw_dist(dist1); free_raw_dist(dist3); pv_llama_model_free(m); free(model_path); return 1;
    }

    if (dist1->n != dist3->n ||
        memcmp(dist1->probabilities, dist3->probabilities,
               dist1->n * sizeof(*dist1->probabilities)) != 0) {
        fprintf(stderr, "FAIL: across-load determinism\n");
        free_raw_dist(dist1); free_raw_dist(dist3); pv_llama_model_free(m); free(model_path); return 1;
    }
    printf("Across-load determinism: OK\n");
    free_raw_dist(dist3);

    /* ---- Step 6: Reference file ---- */
    char *edir = get_exe_dir();
    char ref_path[4096] = {0};
    if (edir) {
        snprintf(ref_path, sizeof(ref_path), "%s/reference/%s", edir, REF_FILENAME);
        free(edir);
    }

    size_t nbytes = dist1->n * sizeof(*dist1->probabilities);

    FILE *rf = ref_path[0] ? fopen(ref_path, "rb") : NULL;
    if (rf) {
        double *ref_data = malloc(nbytes);
        if (!ref_data) {
            fclose(rf);
            fprintf(stderr, "FAIL: malloc ref_data\n");
            free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        size_t nr = fread(ref_data, 1, nbytes, rf);
        fclose(rf);

        if (nr != nbytes) {
            fprintf(stderr, "FAIL: reference size %zu, expected %zu\n", nr, nbytes);
            free(ref_data); free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        if (memcmp(dist1->probabilities, ref_data, nbytes) != 0) {
            fprintf(stderr,
                    "FAIL: distribution differs from reference %s\n"
                    "      This indicates a determinism or compatibility regression.\n",
                    ref_path);
            free(ref_data); free_raw_dist(dist1); pv_llama_model_free(m); free(model_path); return 1;
        }
        free(ref_data);
        printf("Reference: MATCH  %s\n", ref_path);
    } else {
        /* Create reference directory if needed, then write. */
        int wrote = 0;
        if (ref_path[0]) {
            char dir_buf[4096];
            strncpy(dir_buf, ref_path, sizeof(dir_buf) - 1);
            dir_buf[sizeof(dir_buf) - 1] = '\0';
            char *sl = strrchr(dir_buf, '/');
            if (sl) { *sl = '\0'; ensure_dir(dir_buf); }

            FILE *wf = fopen(ref_path, "wb");
            if (wf) {
                fwrite(dist1->probabilities, 1, nbytes, wf);
                fclose(wf);
                printf("Reference: WRITTEN  %s  (%.1f KB)\n",
                       ref_path, (double)nbytes / 1024.0);
                wrote = 1;
            } else {
                fprintf(stderr, "WARN: cannot write reference %s: %s\n",
                        ref_path, strerror(errno));
            }
        }
        if (!wrote)
            printf("Reference: not written (path unavailable)\n");
    }

    /* ---- Cleanup ---- */
    free_raw_dist(dist1);
    pv_llama_model_free(m);
    free(model_path);

    printf("ALL LLAMA SMOKE TESTS PASSED (%s model)\n", SMOKE_MODEL_LABEL);
    return 0;
}
