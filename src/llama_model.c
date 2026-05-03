/*
 * llama_model.c — pv_model implementation backed by llama.cpp.
 *
 * This is the ONLY file in perniciosavulpis that includes <llama.h>.
 *
 * Design notes
 * ------------
 * - Single-threaded: n_threads = n_threads_batch = 1.
 * - Deterministic: each call to next_dist_raw clears the KV cache and
 *   re-runs inference from position 0 over the full context, so the result
 *   depends only on (model, context) and is identical across loads.
 * - Logit quantization absorbs sub-quantum floating-point variations:
 *   before softmax, logits are rounded to a 1/(2^bits) grid.
 * - The context window is capped at impl->n_ctx tokens; if the caller
 *   provides a longer context, the last n_ctx tokens are used.
 */

#include "perniciosavulpis/llama_model.h"
#include "perniciosavulpis/distribution.h"

#include <llama.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Platform includes for executable path discovery. */
#ifdef __linux__
#  include <unistd.h>
#  include <limits.h>
#endif
#ifdef __APPLE__
#  include <mach-o/dyld.h>
#  include <limits.h>
#endif
#ifdef _WIN32
#  include <windows.h>
#endif

#include <sys/stat.h>

#define PV_LLAMA_MODEL_FILENAME_3B "llama-3.2-3b-instruct-q5_k_m.gguf"
#define PV_LLAMA_MODEL_FILENAME_1B "Llama-3.2-1B-Instruct-Q5_K_M.gguf"

/* -------------------------------------------------------------------------
 * Log callback — forward only ERROR-level messages to stderr.
 * Passing NULL to llama_log_set restores the default noisy logger; we need
 * an explicit no-op for everything below ERROR.
 * ------------------------------------------------------------------------- */
static void pv_llama_log_cb(enum ggml_log_level level,
                             const char *text,
                             void       *user_data)
{
    (void)user_data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

/* -------------------------------------------------------------------------
 * Internal state
 * ------------------------------------------------------------------------- */
typedef struct {
    struct llama_model   *model;
    struct llama_context *ctx;
    int32_t               vocab_size;
    int32_t               bos_token;  /* BOS token id, or -1 if not defined */
    uint32_t              n_ctx;
    uint32_t              logit_quantization_bits;

    /* Scratch buffer: double-precision logits after quantization/softmax. */
    double               *scratch;   /* vocab_size doubles */
} llama_impl;

/* -------------------------------------------------------------------------
 * Executable-path helpers
 * ------------------------------------------------------------------------- */

/* Returns the directory containing the running executable, as a malloc'd
 * string (no trailing slash).  Returns NULL on failure. */
static char *exe_dir(void)
{
    char path[4096];
    memset(path, 0, sizeof(path));

#if defined(__linux__)
    ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (len < 0) return NULL;
    path[len] = '\0';
#elif defined(__APPLE__)
    uint32_t sz = (uint32_t)sizeof(path);
    if (_NSGetExecutablePath(path, &sz) != 0) return NULL;
#elif defined(_WIN32)
    DWORD len = GetModuleFileNameA(NULL, path, (DWORD)sizeof(path) - 1);
    if (len == 0) return NULL;
    path[len] = '\0';
#else
    return NULL;
#endif

    /* Trim to directory: find last separator. */
    char *sep = strrchr(path, '/');
#ifdef _WIN32
    char *sep2 = strrchr(path, '\\');
    if (!sep || (sep2 && sep2 > sep)) sep = sep2;
#endif
    if (!sep) return NULL;
    *sep = '\0';
    return strdup(path);
}

/* Returns 1 if the file at path exists and is a regular file. */
static int file_exists(const char *path)
{
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

/* Join dir and filename into a new malloc'd string "dir/filename". */
static char *path_join(const char *dir, const char *filename)
{
    size_t dlen = strlen(dir);
    size_t flen = strlen(filename);
    char  *out  = malloc(dlen + 1 + flen + 1);
    if (!out) return NULL;
    memcpy(out, dir, dlen);
    out[dlen] = '/';
    memcpy(out + dlen + 1, filename, flen + 1);
    return out;
}

/* Search for a model file by name using the standard three-location lookup.
 * Returns a malloc'd path string, or NULL if not found. */
static char *find_model_path(const char *filename)
{
    char *dir = exe_dir();
    if (!dir) return NULL;

    /* 1. Binary-adjacent: <exe_dir>/filename */
    {
        char *p = path_join(dir, filename);
        if (p && file_exists(p)) { free(dir); return p; }
        free(p);
    }

    /* 2. Standard install layout: <exe_dir>/../share/perniciosavulpis/filename */
    {
        size_t dlen  = strlen(dir);
        const char *prefix = "/../share/perniciosavulpis/";
        size_t plen  = strlen(prefix);
        size_t flen  = strlen(filename);
        char *p = malloc(dlen + plen + flen + 1);
        if (p) {
            memcpy(p, dir, dlen);
            memcpy(p + dlen, prefix, plen);
            memcpy(p + dlen + plen, filename, flen + 1);
            if (file_exists(p)) { free(dir); return p; }
            free(p);
        }
    }

    /* 3. Development layout: <exe_dir>/../../third_party/models/filename
     *    Matches build/cli/ or build/tests/ inside the repo tree. */
    {
        size_t dlen  = strlen(dir);
        const char *prefix = "/../../third_party/models/";
        size_t plen  = strlen(prefix);
        size_t flen  = strlen(filename);
        char *p = malloc(dlen + plen + flen + 1);
        if (p) {
            memcpy(p, dir, dlen);
            memcpy(p + dlen, prefix, plen);
            memcpy(p + dlen + plen, filename, flen + 1);
            if (file_exists(p)) { free(dir); return p; }
            free(p);
        }
    }

    free(dir);
    return NULL;
}

char *pv_llama_default_model_path_3b(void)
{
    return find_model_path(PV_LLAMA_MODEL_FILENAME_3B);
}

char *pv_llama_default_model_path_1b(void)
{
    return find_model_path(PV_LLAMA_MODEL_FILENAME_1B);
}

/* Default model — returns the 1B model path. */
char *pv_llama_default_model_path(void)
{
    return pv_llama_default_model_path_1b();
}

/* -------------------------------------------------------------------------
 * next_dist_raw implementation
 * ------------------------------------------------------------------------- */
static int llama_next_dist_raw(pv_model            *m,
                               const pv_token_id   *context,
                               size_t               context_len,
                               pv_raw_distribution *out_dist)
{
    llama_impl *impl = (llama_impl *)m->impl;

    /* Cap context to n_ctx tokens; use the tail if longer. */
    size_t use_len = context_len;
    if (use_len > (size_t)impl->n_ctx) {
        context  += use_len - (size_t)impl->n_ctx;
        use_len   = (size_t)impl->n_ctx;
    }
    /* If context is empty, fall back to a single BOS token.  This is the
     * natural starting point for Llama models and keeps encode/decode
     * symmetric when no --prompt is supplied. */
    pv_token_id bos_ctx[1];
    if (use_len == 0) {
        if (impl->bos_token < 0) {
            fprintf(stderr, "pv_llama: empty context and no BOS token defined\n");
            return -1;
        }
        bos_ctx[0] = (pv_token_id)impl->bos_token;
        context    = bos_ctx;
        use_len    = 1;
    }

    /* Clear the KV cache so we always re-run from position 0.
     * This is the primary determinism guarantee: results depend only on
     * (model, context), not on any accumulated internal state. */
    llama_memory_t mem = llama_get_memory(impl->ctx);
    if (mem) {
        llama_memory_clear(mem, /*data=*/false);
    }

    /* Build a batch with explicit positions; request logits only for the
     * last token (position use_len-1). */
    llama_batch batch = llama_batch_init((int32_t)use_len, 0, 1);
    if (!batch.token) return -1;

    for (int32_t i = 0; i < (int32_t)use_len; i++) {
        batch.token[i]     = (llama_token)context[(size_t)i];
        batch.pos[i]       = (llama_pos)i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == (int32_t)use_len - 1) ? 1 : 0;
    }
    batch.n_tokens = (int32_t)use_len;

    int rc = llama_decode(impl->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        fprintf(stderr, "pv_llama: llama_decode returned %d\n", rc);
        return -1;
    }

    /* Retrieve logits for the last token.
     * We set batch.logits only for the last position, so -1 (last output row)
     * is the only valid index here. */
    float *logits_f = llama_get_logits_ith(impl->ctx, -1);
    if (!logits_f) {
        fprintf(stderr, "pv_llama: llama_get_logits_ith returned NULL\n");
        return -1;
    }

    int32_t vsz = impl->vocab_size;
    if (vsz <= 0) return -1;
    double *scratch = impl->scratch;

    /* --- Logit quantization (before softmax) ---
     * Round each logit to a 1/(2^bits) grid to absorb sub-quantum FP noise.
     * Both sender and receiver must use identical logit_quantization_bits. */
    if (impl->logit_quantization_bits > 0) {
        double scale = (double)(1u << impl->logit_quantization_bits);
        for (int32_t i = 0; i < vsz; i++) {
            scratch[i] = round((double)logits_f[i] * scale) / scale;
        }
    } else {
        for (int32_t i = 0; i < vsz; i++) {
            scratch[i] = (double)logits_f[i];
        }
    }

    /* --- Softmax ---
     * Subtract max for numerical stability; exp; normalize. */
    double max_val = scratch[0];
    for (int32_t i = 1; i < vsz; i++) {
        if (scratch[i] > max_val) max_val = scratch[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < vsz; i++) {
        scratch[i] = exp(scratch[i] - max_val);
        sum += scratch[i];
    }
    for (int32_t i = 0; i < vsz; i++) {
        scratch[i] /= sum;
    }

    /* --- Fill out_dist ---
     * If the output buffer is large enough for the full vocabulary, fill in
     * token-ID order (no sort needed).  Otherwise sort by probability
     * descending and return only the top capacity tokens. */
    size_t fill = ((size_t)vsz <= out_dist->capacity) ? (size_t)vsz : out_dist->capacity;

    if (fill == (size_t)vsz) {
        /* Fast path: fill in order. */
        for (int32_t i = 0; i < vsz; i++) {
            out_dist->tokens[i]        = (pv_token_id)i;
            out_dist->probabilities[i] = scratch[i];
        }
    } else {
        /* Slow path: partial sort.
         * We need the top `fill` entries by probability.
         * Build an index array, partition/sort. */
        size_t *idx = malloc((size_t)vsz * sizeof(*idx));
        if (!idx) return -1;
        for (int32_t i = 0; i < vsz; i++) idx[(size_t)i] = (size_t)i;

        /* Simple selection: for each position, find the maximum remaining. */
        for (size_t k = 0; k < fill; k++) {
            size_t best = k;
            for (size_t j = k + 1; j < (size_t)vsz; j++) {
                if (scratch[idx[j]] > scratch[idx[best]]) best = j;
            }
            if (best != k) {
                size_t tmp = idx[k]; idx[k] = idx[best]; idx[best] = tmp;
            }
            out_dist->tokens[k]        = (pv_token_id)idx[k];
            out_dist->probabilities[k] = scratch[idx[k]];
        }
        free(idx);
    }
    out_dist->n = fill;
    return 0;
}

/* -------------------------------------------------------------------------
 * tokens_to_text / text_to_tokens
 *
 * Use the model's own vocabulary (llama_detokenize / llama_tokenize).
 * These are set as the tokens_to_text / text_to_tokens function pointers in
 * the pv_model shell so the CLI can serialise/deserialise without knowing
 * about the wordlist.
 * ------------------------------------------------------------------------- */
static char *llama_tokens_to_text_impl(pv_model          *m,
                                        const pv_token_id *tokens,
                                        size_t             n_tokens)
{
    if (n_tokens == 0) {
        char *empty = malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }

    llama_impl *impl = (llama_impl *)m->impl;
    const struct llama_vocab *vocab = llama_model_get_vocab(impl->model);

    /* Convert pv_token_id (uint32_t) → llama_token (int32_t). */
    llama_token *tmp = malloc(n_tokens * sizeof(*tmp));
    if (!tmp) return NULL;
    for (size_t i = 0; i < n_tokens; i++)
        tmp[i] = (llama_token)tokens[i];

    /* Grow-loop: llama_detokenize returns the number of bytes needed when the
     * buffer is too small (positive, > text_len_max). */
    int32_t buf_size = (int32_t)(n_tokens * 8 + 64);
    char   *buf      = malloc((size_t)buf_size + 1);
    if (!buf) { free(tmp); return NULL; }

    for (;;) {
        int32_t needed = llama_detokenize(vocab, tmp, (int32_t)n_tokens,
                                          buf, buf_size,
                                          /*remove_special=*/false,
                                          /*unparse_special=*/true);
        if (needed <= buf_size) {
            buf[needed] = '\0';
            free(tmp);
            return buf;
        }
        char *nb = realloc(buf, (size_t)needed + 1);
        if (!nb) { free(buf); free(tmp); return NULL; }
        buf      = nb;
        buf_size = needed;
    }
}

static int llama_text_to_tokens_impl(pv_model    *m,
                                      const char  *text,
                                      pv_token_id *out_tokens,
                                      size_t      *out_n,
                                      size_t       max_tokens)
{
    llama_impl *impl = (llama_impl *)m->impl;
    const struct llama_vocab *vocab = llama_model_get_vocab(impl->model);

    llama_token *tmp = malloc(max_tokens * sizeof(*tmp));
    if (!tmp) return -1;

    int32_t n = llama_tokenize(vocab,
                                text, (int32_t)strlen(text),
                                tmp,  (int32_t)max_tokens,
                                /*add_special=*/false,
                                /*parse_special=*/true);
    if (n < 0) { free(tmp); return -1; }

    for (int32_t i = 0; i < n; i++)
        out_tokens[i] = (pv_token_id)tmp[i];
    *out_n = (size_t)n;
    free(tmp);
    return 0;
}

/* -------------------------------------------------------------------------
 * pv_llama_model_new / pv_llama_model_free
 * ------------------------------------------------------------------------- */

pv_model *pv_llama_model_new(const pv_llama_config *config)
{
    /* Apply defaults. */
    const char *model_path    = config ? config->model_path            : NULL;
    uint32_t    n_ctx         = config ? config->n_ctx                 : 0u;
    uint32_t    quant_bits    = config ? config->logit_quantization_bits : 10u;
    if (n_ctx == 0u) n_ctx = 2048u;

    /* Resolve model path. */
    char *path_buf = NULL;
    if (!model_path) {
        path_buf   = pv_llama_default_model_path();
        model_path = path_buf;
    }
    if (!model_path) {
        fprintf(stderr, "pv_llama: no model path (default not found)\n");
        return NULL;
    }

    /* Silence llama.cpp: forward only ERROR-level messages to stderr. */
    llama_log_set(pv_llama_log_cb, NULL);

    /* Initialise the GGML backend (CPU only — CUDA/Metal disabled at CMake). */
    llama_backend_init();

    /* Load model. */
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;   /* CPU-only */

    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "pv_llama: failed to load model from %s\n", model_path);
        free(path_buf);
        return NULL;
    }
    free(path_buf);

    /* Get vocabulary size and BOS token. */
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int32_t vsz = llama_vocab_n_tokens(vocab);
    if (vsz <= 0) {
        fprintf(stderr, "pv_llama: invalid vocab size %d\n", vsz);
        llama_model_free(model);
        return NULL;
    }
    int32_t bos = (int32_t)llama_vocab_bos(vocab);

    /* Create inference context: single-threaded, n_ctx tokens. */
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx            = n_ctx;
    cparams.n_batch          = n_ctx;       /* accept full context in one shot */
    cparams.n_threads        = 1;
    cparams.n_threads_batch  = 1;
    cparams.no_perf          = true;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "pv_llama: failed to create context\n");
        llama_model_free(model);
        return NULL;
    }

    /* Allocate implementation struct. */
    llama_impl *impl = calloc(1, sizeof(*impl));
    double     *scratch = malloc((size_t)vsz * sizeof(*scratch));
    if (!impl || !scratch) {
        free(impl); free(scratch);
        llama_free(ctx); llama_model_free(model);
        return NULL;
    }
    impl->model                    = model;
    impl->ctx                      = ctx;
    impl->vocab_size               = vsz;
    impl->bos_token                = bos;
    impl->n_ctx                    = n_ctx;
    impl->logit_quantization_bits  = quant_bits;
    impl->scratch                  = scratch;

    /* Allocate the pv_model shell. */
    pv_model *m = calloc(1, sizeof(*m));
    if (!m) {
        free(impl); free(scratch);
        llama_free(ctx); llama_model_free(model);
        return NULL;
    }
    m->next_dist      = NULL;
    m->next_dist_raw  = llama_next_dist_raw;
    m->tokens_to_text = llama_tokens_to_text_impl;
    m->text_to_tokens = llama_text_to_tokens_impl;
    m->impl           = impl;

    return m;
}

void pv_llama_model_free(pv_model *m)
{
    if (!m) return;
    llama_impl *impl = (llama_impl *)m->impl;
    if (impl) {
        llama_free(impl->ctx);
        llama_model_free(impl->model);
        free(impl->scratch);
        free(impl);
    }
    free(m);
}
