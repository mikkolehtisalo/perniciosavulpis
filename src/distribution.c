/*
 * distribution.c — truncation and integer quantization of LLM probability
 * distributions for the Meteor arithmetic coder.
 *
 * DETERMINISM GUARANTEE
 *   All floating-point reductions are single-threaded, left-to-right loops
 *   using IEEE 754 double precision.  The sort comparator imposes a strict
 *   total order (probability descending, token_id ascending), making the
 *   output independent of qsort's internal pivot strategy.  Identical inputs
 *   always produce byte-identical outputs.
 *
 * ALGORITHM (mirrors meteor.ipynb encode_arithmetic)
 *   See pv_distribution_truncate_and_quantize in distribution.h for the
 *   step-by-step description.
 */

#include "perniciosavulpis/distribution.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

const pv_truncation_params PV_TRUNC_DEFAULT = { 0, 1.0, 1.0, 0, 0 };

/* Internal sort entry: (probability, token_id) */
typedef struct {
    double      prob;
    pv_token_id token;
} sort_entry;

/*
 * Comparator: probability descending, token_id ascending for ties.
 * Implements a strict total order so qsort produces deterministic results
 * regardless of input ordering.
 */
static int cmp_entry(const void *a, const void *b)
{
    const sort_entry *ea = (const sort_entry *)a;
    const sort_entry *eb = (const sort_entry *)b;
    if (ea->prob > eb->prob) return -1;
    if (ea->prob < eb->prob) return  1;
    /* tie-break: lower token_id sorts first (ascending) */
    if (ea->token < eb->token) return -1;
    if (ea->token > eb->token) return  1;
    return 0;
}

int pv_distribution_truncate_and_quantize(const pv_raw_distribution *in,
                                          const pv_truncation_params *params,
                                          pv_distribution            *out)
{
    if (!in || in->n == 0 || !out) return -1;

    /* Resolve parameters — NULL means use defaults */
    size_t top_k = params ? params->top_k       : 0u;
    double top_p = params ? params->top_p       : 1.0;
    double temp  = params ? params->temperature : 1.0;
    size_t n     = in->n;

    /* Allocate temporary sort buffer */
    sort_entry *work = (sort_entry *)malloc(n * sizeof(*work));
    if (!work) return -1;

    /* -----------------------------------------------------------------------
     * Step 1: Copy probabilities, clamp to [1e-30, ∞), renormalize to sum 1.
     * ----------------------------------------------------------------------- */
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double p = in->probabilities[i];
        if (p < 1e-30) p = 1e-30;
        work[i].prob  = p;
        work[i].token = in->tokens[i];
        sum += p;
    }
    if (sum <= 0.0) { free(work); return -1; }
    for (size_t i = 0; i < n; i++) work[i].prob /= sum;

    /* -----------------------------------------------------------------------
     * Step 2: Apply temperature scaling (skip if T == 1.0).
     *   prob_i' = exp(log(prob_i) / T)
     * Renormalize after scaling.
     * ----------------------------------------------------------------------- */
    if (temp != 1.0) {
        double tsum = 0.0;
        for (size_t i = 0; i < n; i++) {
            double p = work[i].prob;
            if (p < 1e-30) p = 1e-30;
            work[i].prob = exp(log(p) / temp);
            tsum += work[i].prob;
        }
        if (tsum <= 0.0) { free(work); return -1; }
        for (size_t i = 0; i < n; i++) work[i].prob /= tsum;
    }

    /* -----------------------------------------------------------------------
     * Step 3: Sort by probability descending, token_id ascending for ties.
     * ----------------------------------------------------------------------- */
    qsort(work, n, sizeof(*work), cmp_entry);

    /* -----------------------------------------------------------------------
     * Step 4: Automatic threshold cutoff.
     * Drop tokens with prob < 1/PV_AC_FREQ_TOTAL (they round to frequency 0).
     * Keep at least min(2, n) tokens.
     * ----------------------------------------------------------------------- */
    double threshold = 1.0 / (double)PV_AC_FREQ_TOTAL;
    size_t k = n;
    for (size_t i = 0; i < n; i++) {
        if (work[i].prob < threshold) {
            k = i;
            break;
        }
    }
    {
        size_t min_k = (n < 2u) ? n : 2u;
        if (k < min_k) k = min_k;
    }

    /* -----------------------------------------------------------------------
     * Step 5: Top-k cutoff (if top_k > 0).
     * ----------------------------------------------------------------------- */
    if (top_k > 0u && k > top_k) k = top_k;

    /* -----------------------------------------------------------------------
     * Step 6: Top-p nucleus cutoff (if top_p < 1.0).
     * Accumulate sorted probabilities until cumulative mass >= top_p.
     * Keep at least 1 token.
     * NOTE: probabilities in work[] are normalized over ALL n tokens.  The
     * cumulative sum therefore represents the fraction of the full distribution
     * covered by the first i+1 tokens — the standard nucleus sampling definition.
     * ----------------------------------------------------------------------- */
    if (top_p < 1.0 && k > 0u) {
        double cum = 0.0;
        size_t new_k = k; /* default: keep all surviving */
        for (size_t i = 0; i < k; i++) {
            cum += work[i].prob;
            if (cum >= top_p) {
                new_k = i + 1;
                break;
            }
        }
        if (new_k == 0u) new_k = 1u;
        k = new_k;
    }
    if (k == 0u) k = 1u; /* safety guard */

    /* Check output capacity: need k symbols + k+1 cumfreq entries */
    if (out->capacity < k + 1u) { free(work); return -1; }

    /* -----------------------------------------------------------------------
     * Step 7: Renormalize surviving k probabilities to sum 1.0.
     * ----------------------------------------------------------------------- */
    double ksum = 0.0;
    for (size_t i = 0; i < k; i++) ksum += work[i].prob;
    if (ksum <= 0.0) { free(work); return -1; }
    for (size_t i = 0; i < k; i++) work[i].prob /= ksum;

    /* -----------------------------------------------------------------------
     * Step 8: Scale by PV_AC_FREQ_TOTAL, round to nearest integer.
     * Minimum frequency of 1 is enforced (threshold cutoff already guarantees
     * this for tokens that survived step 4, but guard against floating-point
     * edge cases).
     * ----------------------------------------------------------------------- */
    uint32_t *freq = (uint32_t *)malloc(k * sizeof(*freq));
    if (!freq) { free(work); return -1; }

    for (size_t i = 0; i < k; i++) {
        double f  = work[i].prob * (double)PV_AC_FREQ_TOTAL;
        uint32_t fi = (uint32_t)(f + 0.5); /* round-half-up */
        if (fi == 0u) fi = 1u;             /* enforce minimum */
        freq[i] = fi;
    }

    /* -----------------------------------------------------------------------
     * Step 9: Build cumulative sum; trim tail tokens that cause overflow
     * above PV_AC_FREQ_TOTAL (the "overfill" trim from the ipynb).
     * ----------------------------------------------------------------------- */
    size_t k_out = k;
    {
        uint64_t cum = 0u;
        for (size_t i = 0; i < k; i++) {
            cum += (uint64_t)freq[i];
            if (cum > (uint64_t)PV_AC_FREQ_TOTAL) {
                /* This token pushed us over; trim from here onward */
                k_out = i;
                break;
            }
        }
    }
    if (k_out == 0u) k_out = 1u; /* always keep at least one token */

    /* Recompute actual sum of the trimmed set */
    uint64_t actual_sum = 0u;
    for (size_t i = 0; i < k_out; i++) actual_sum += (uint64_t)freq[i];

    /* -----------------------------------------------------------------------
     * Step 10: Add remainder (PV_AC_FREQ_TOTAL - actual_sum) to freq[0].
     *
     * This mirrors the ipynb step:
     *   cum_probs += cur_int_range - cum_probs[-1]
     * which adds the delta to EVERY cumulative entry, equivalent to adding it
     * only to the first frequency (the highest-probability token), minimising
     * relative distortion.
     *
     * actual_sum <= PV_AC_FREQ_TOTAL after the trim, so remainder >= 0.
     * ----------------------------------------------------------------------- */
    uint64_t remainder = (uint64_t)PV_AC_FREQ_TOTAL - actual_sum;
    freq[0] += (uint32_t)remainder;

    /* -----------------------------------------------------------------------
     * Step 11: Fill output pv_distribution.
     * cumfreq[0] = 0, cumfreq[i+1] = cumfreq[i] + freq[i].
     * tokens[i] is the token ID at rank i (sorted by prob descending).
     * ----------------------------------------------------------------------- */
    out->cumfreq[0] = 0u;
    for (size_t i = 0; i < k_out; i++) {
        out->tokens[i]      = work[i].token;
        out->cumfreq[i + 1] = out->cumfreq[i] + freq[i];
    }
    out->n_symbols = k_out;

    free(freq);
    free(work);
    return 0;
}
