#ifndef PERNICIOSAVULPIS_MODEL_H
#define PERNICIOSAVULPIS_MODEL_H

#include <stddef.h>
#include <stdint.h>

typedef uint32_t pv_token_id;

/*
 * pv_distribution — integer-quantized probability distribution for the
 * arithmetic coder.
 *
 * The caller owns all arrays.  Before calling next_dist, the caller must
 * ensure cumfreq and tokens point to buffers of at least `capacity` entries
 * each.  The model fills cumfreq[0..n_symbols] and tokens[0..n_symbols-1].
 *
 * Layout:
 *   cumfreq[0]         == 0
 *   cumfreq[n_symbols] == PV_AC_FREQ_TOTAL  (= 2^PV_AC_PRECISION = 67108864)
 *   tokens[i]          == token id for rank i in this distribution
 *
 * Symbol i spans [cumfreq[i], cumfreq[i+1]) within [0, PV_AC_FREQ_TOTAL).
 * See arithmetic_coder.h for PV_AC_FREQ_TOTAL and PV_AC_PRECISION.
 */
typedef struct {
    uint32_t    *cumfreq;
    pv_token_id *tokens;
    size_t       n_symbols;
    size_t       capacity;
} pv_distribution;

typedef struct pv_model pv_model;

/*
 * Forward declaration of pv_raw_distribution.
 * Full definition is in distribution.h.  Callers that need to access the
 * fields of pv_raw_distribution must #include "perniciosavulpis/distribution.h".
 */
typedef struct pv_raw_distribution pv_raw_distribution;

/*
 * next_dist — produce the next-token distribution given a context.
 *
 * context is the sequence of token ids emitted so far (including the prompt).
 * context_len is the number of tokens in context.
 * out_dist->cumfreq and out_dist->tokens must be pre-allocated to out_dist->capacity.
 *
 * Returns 0 on success, non-zero on error.
 */
typedef int (*pv_model_next_dist_fn)(pv_model *m,
                                     const pv_token_id *context,
                                     size_t             context_len,
                                     pv_distribution   *out_dist);

/*
 * next_dist_raw — return the raw softmax probability distribution before any
 * truncation or integer quantization.  The Meteor wrapper applies
 * pv_distribution_truncate_and_quantize (see distribution.h) to the result.
 *
 * Preferred over next_dist when non-NULL.
 * Callers must #include "perniciosavulpis/distribution.h" for the full type.
 * out_dist->tokens and out_dist->probabilities must be pre-allocated by the
 * caller to at least out_dist->capacity entries each.
 *
 * Returns 0 on success, non-zero on error.
 */
typedef int (*pv_model_next_dist_raw_fn)(pv_model            *m,
                                         const pv_token_id   *context,
                                         size_t               context_len,
                                         pv_raw_distribution *out_dist);

struct pv_model {
    pv_model_next_dist_fn     next_dist;      /* backward-compat; NULL if next_dist_raw set */
    pv_model_next_dist_raw_fn next_dist_raw;  /* preferred; NULL if not implemented */

    /* Optional text serialization.  NULL for backends that use a wordlist.
     *
     * tokens_to_text: convert a token array to a malloc'd null-terminated
     *   string using the model's own vocabulary.  Caller must free.
     *   Returns NULL on failure.
     *
     * text_to_tokens: tokenize `text` into out_tokens[0..*out_n-1].
     *   Sets *out_n to the number of tokens written.
     *   Returns 0 on success, -1 on error (including buffer too small).
     */
    char *(*tokens_to_text)(struct pv_model *m,
                             const pv_token_id *tokens, size_t n_tokens);
    int   (*text_to_tokens)(struct pv_model *m, const char *text,
                             pv_token_id *out_tokens, size_t *out_n,
                             size_t max_tokens);

    void *impl;
};

#endif /* PERNICIOSAVULPIS_MODEL_H */
