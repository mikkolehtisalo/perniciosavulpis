#ifndef PERNICIOSAVULPIS_ARITHMETIC_CODER_INTERNAL_H
#define PERNICIOSAVULPIS_ARITHMETIC_CODER_INTERNAL_H

#include "perniciosavulpis/arithmetic_coder.h"

/*
 * Debug accessors — expose internal interval state for unit tests.
 * Not part of the public API; include this header only from test files.
 */
void pv_ac_encoder_debug_state(const pv_ac_encoder *e,
                               uint32_t *out_low,
                               uint32_t *out_high,
                               uint64_t *out_pending);

void pv_ac_decoder_debug_state(const pv_ac_decoder *d,
                               uint32_t *out_low,
                               uint32_t *out_high,
                               uint32_t *out_value);

#endif /* PERNICIOSAVULPIS_ARITHMETIC_CODER_INTERNAL_H */
