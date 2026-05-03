#ifndef PERNICIOSAVULPIS_DISTRIBUTION_H
#define PERNICIOSAVULPIS_DISTRIBUTION_H

#include <stddef.h>
#include <stdint.h>
#include "perniciosavulpis/model.h"          /* pv_token_id, pv_distribution, pv_raw_distribution (forward) */
#include "perniciosavulpis/arithmetic_coder.h" /* PV_AC_FREQ_TOTAL */

/*
 * pv_raw_distribution — raw probability distribution from a language model,
 * before truncation or integer quantization.
 *
 * Parallel arrays: tokens[i] is the token ID, probabilities[i] is its
 * probability.  Entries may be in any order.  The caller owns all arrays.
 *
 * This is the full definition of the struct whose tag is forward-declared in
 * model.h as `struct pv_raw_distribution`.
 */
struct pv_raw_distribution {
    pv_token_id *tokens;
    double      *probabilities;
    size_t       n;
    size_t       capacity;
};

/*
 * pv_truncation_params — controls the distribution reduction applied before
 * integer quantization.
 *
 *   top_k       — truncate to the top-k highest-probability tokens.
 *                 0 = no top-k limit (only the automatic threshold cutoff applies).
 *   top_p       — nucleus sampling threshold: accumulate tokens in probability
 *                 order until the cumulative mass reaches top_p, then stop.
 *                 1.0 = no top-p limit.
 *   temperature — applied as prob_i' = prob_i^(1/T) before sorting.
 *                 1.0 = identity (no temperature change).
 *                 > 1.0 = softer (more uniform).
 *                 0 < T < 1.0 = sharper (more peaked).
 */
typedef struct {
    size_t top_k;
    double top_p;
    double temperature;
    int    retokenization_filter;   /* 0 = disabled (default), 1 = enabled.
                                     * When enabled, tokens that do not survive a
                                     * tokenize→detokenize→retokenize roundtrip are
                                     * zeroed before quantization.  Requires the model
                                     * to provide tokens_to_text / text_to_tokens.   */
    int    sentence_completion;    /* 0 = disabled (default), 1 = enabled.
                                     * When enabled, pv_meteor_encode continues
                                     * generating tokens greedily (argmax) after all
                                     * ciphertext bits are encoded, until a sentence-
                                     * ending token is emitted (one containing '.', '?',
                                     * '!', or '\n').  The extra tokens carry no data;
                                     * the decoder ignores them via the frame header.  */
} pv_truncation_params;

/* Default truncation parameters: no truncation, no temperature change. */
extern const pv_truncation_params PV_TRUNC_DEFAULT;

/*
 * pv_distribution_truncate_and_quantize
 *
 * Converts a raw probability distribution to a pv_distribution (integer
 * cumulative frequency table) suitable for the arithmetic coder.
 *
 * ALGORITHM (mirrors meteor.ipynb encode_arithmetic exactly):
 *   1. Clamp probs to [1e-30, ∞).  Renormalize to sum 1.0.
 *   2. If temperature != 1.0: prob_i' = exp(log(prob_i)/T), renormalize.
 *   3. Sort by probability descending; ties broken by token_id ascending
 *      (strict total order so qsort determinism is guaranteed).
 *   4. Automatic threshold cutoff: drop tokens with prob < 1/PV_AC_FREQ_TOTAL.
 *      Keep at least min(2, n) tokens.
 *   5. Top-k cutoff (if params->top_k > 0).
 *   6. Top-p nucleus cutoff (if params->top_p < 1.0); keep >= 1 token.
 *   7. Renormalize surviving probabilities.
 *   8. Scale by PV_AC_FREQ_TOTAL and round to nearest integer.
 *   9. Build cumulative sum; trim tokens from the tail that push the sum
 *      above PV_AC_FREQ_TOTAL (ipynb "overfill" trim).
 *  10. Add the remaining deficit to the FIRST cumulative entry, adding mass
 *      to the highest-probability token (ipynb "add remainder" step).
 *  11. Fill out->tokens and out->cumfreq[0..n_out].
 *
 * DETERMINISM: double-precision arithmetic; accumulation order is fixed and
 * sequential (left-to-right loops).  The sort comparator imposes a strict
 * total order, making the result independent of qsort's internal strategy.
 *
 * out->capacity must be >= effective_k + 1 (for n_out symbols and n_out+1
 * cumfreq entries).  Returns 0 on success, -1 on error (out->capacity too
 * small, in->n == 0, or allocation failure).
 */
int pv_distribution_truncate_and_quantize(const pv_raw_distribution *in,
                                          const pv_truncation_params *params,
                                          pv_distribution            *out);

#endif /* PERNICIOSAVULPIS_DISTRIBUTION_H */
