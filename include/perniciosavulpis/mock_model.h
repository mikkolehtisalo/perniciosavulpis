#ifndef PERNICIOSAVULPIS_MOCK_MODEL_H
#define PERNICIOSAVULPIS_MOCK_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "perniciosavulpis/model.h"

/*
 * pv_mock_model_new — create a deterministic mock language model.
 *
 * For each call to next_dist, the mock derives a distribution from:
 *   (seed, FNV-1a hash of the context token sequence)
 * This hash is mixed with the seed, then used to initialize a xoshiro256**
 * PRNG that generates raw 64-bit weights for `vocab_size` tokens.  The
 * weights are quantized to 32-bit cumulative frequencies summing to
 * PV_AC_FREQ_TOTAL = 2^26.
 *
 * The resulting distribution is fully deterministic: identical (seed,
 * context) pairs always produce identical distributions, which is the
 * critical invariant required by the Meteor round-trip guarantee.
 *
 * Parameters:
 *   seed       — 64-bit seed (controls distribution shape)
 *   vocab_size — vocabulary size (number of tokens in each distribution)
 *
 * Returns NULL on allocation failure.
 *
 * Sets next_dist; next_dist_raw is NULL.
 */
pv_model *pv_mock_model_new(uint64_t seed, size_t vocab_size);

/*
 * pv_mock_model_new_v2 — create a mock model that produces raw probability
 * distributions (via next_dist_raw) with a realistic heavy-tailed shape.
 *
 * tail_decay controls how fast probabilities fall off after sorting by rank.
 * Pass 0.95 for a heavy-tailed distribution (top-k truncation matters),
 * 0.5 for a sharply peaked distribution (most mass on a few tokens).
 *
 * The internal procedure:
 *   1. Generate vocab_size raw weights using xoshiro256** seeded from
 *      (model_seed, FNV-1a of context), same derivation as pv_mock_model_new.
 *   2. Sort weights descending to assign ranks.
 *   3. Multiply weight[rank] *= tail_decay^rank.
 *   4. Normalize to a probability distribution.
 *
 * Implements next_dist_raw; next_dist is NULL (use with pv_meteor_encode
 * passing a pv_truncation_params).
 *
 * Returns NULL on allocation failure.
 */
pv_model *pv_mock_model_new_v2(uint64_t seed, size_t vocab_size,
                                double tail_decay);

void pv_mock_model_free(pv_model *m);

#endif /* PERNICIOSAVULPIS_MOCK_MODEL_H */
