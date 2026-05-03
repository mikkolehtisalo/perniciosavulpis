#ifndef PERNICIOSAVULPIS_METEOR_H
#define PERNICIOSAVULPIS_METEOR_H

#include <stddef.h>
#include <stdint.h>
#include "perniciosavulpis/model.h"
#include "perniciosavulpis/distribution.h"   /* pv_truncation_params */

/* Return codes for pv_meteor_encode / pv_meteor_decode. */
#define PV_METEOR_OK             0   /* success */
#define PV_METEOR_ERR_BAD_MAGIC  1   /* decoded frame has wrong 0xFEED magic */
#define PV_METEOR_ERR_BAD_LENGTH 2   /* length field is out of range */

/*
 * pv_meteor_version — library version sentinel.
 */
int pv_meteor_version(void);

/*
 * pv_meteor_encode — encode ciphertext bits into a token sequence.
 *
 * Starting from `prompt` as initial context, repeatedly queries the model for
 * a next-token distribution and uses the arithmetic decoder (bits→symbol
 * direction) to select a token driven by the ciphertext bits.  Each selected
 * token is appended to out_tokens and to the rolling context passed to
 * subsequent model queries.
 *
 * If model->next_dist_raw is non-NULL it is preferred over model->next_dist;
 * the raw distribution is passed through pv_distribution_truncate_and_quantize
 * with the supplied `trunc` parameters before being handed to the AC coder.
 * If model->next_dist_raw is NULL, model->next_dist is called directly and
 * `trunc` is ignored.
 *
 * Parameters:
 *   model           — language model (must be deterministic for round-trip)
 *   trunc           — truncation/temperature parameters; NULL → use defaults
 *                     { top_k=0, top_p=1.0, temperature=1.0 }.
 *                     Ignored when model->next_dist_raw is NULL.
 *   prompt / prompt_len — initial context tokens (not written to out_tokens)
 *   ciphertext      — raw ciphertext bytes
 *   ciphertext_bits — number of bits to encode (must be ≤ 8 * sizeof bytes)
 *   out_tokens      — caller-allocated output buffer
 *   out_n_tokens    — in: capacity of out_tokens; out: number of tokens written
 *
 * Returns 0 on success, non-zero on error.
 */
int pv_meteor_encode(pv_model                   *model,
                     const pv_truncation_params *trunc,
                     const pv_token_id          *prompt,      size_t prompt_len,
                     const uint8_t              *ciphertext,  size_t ciphertext_bits,
                     pv_token_id                *out_tokens,  size_t *out_n_tokens);

/*
 * pv_meteor_decode — recover ciphertext bits from a token sequence.
 *
 * Mirrors encode exactly: queries the same model with the same context, finds
 * each token's rank in the distribution, and feeds that rank into the
 * arithmetic encoder (symbol→bits direction) to reconstruct the ciphertext.
 *
 * If model->next_dist_raw is non-NULL it is preferred over model->next_dist;
 * the same `trunc` parameters as used during encode must be supplied.
 *
 * Parameters:
 *   model             — same model and state as used during encode
 *   trunc             — same truncation parameters as used during encode;
 *                       NULL → use defaults.  Ignored when next_dist_raw is NULL.
 *   prompt / prompt_len — same initial context as during encode
 *   tokens / n_tokens — token sequence produced by encode
 *   out_ciphertext    — caller-allocated output buffer
 *   out_n_bits        — in: capacity in bits; out: number of bits written
 *
 * Returns 0 on success, non-zero on error.
 */
int pv_meteor_decode(pv_model                   *model,
                     const pv_truncation_params *trunc,
                     const pv_token_id          *prompt,      size_t prompt_len,
                     const pv_token_id          *tokens,      size_t n_tokens,
                     uint8_t                    *out_ciphertext, size_t *out_n_bits);

#endif /* PERNICIOSAVULPIS_METEOR_H */
