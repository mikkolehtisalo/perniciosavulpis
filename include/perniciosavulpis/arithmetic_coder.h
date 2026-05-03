#ifndef PERNICIOSAVULPIS_ARITHMETIC_CODER_H
#define PERNICIOSAVULPIS_ARITHMETIC_CODER_H

#include <stddef.h>
#include <stdint.h>

/*
 * Arithmetic coder for the Meteor steganography scheme.
 *
 * Symbols are described by a cumulative frequency table over N symbols.
 * cumfreq[0] == 0, cumfreq[N] == 0 (representing 2^32), and
 * cumfreq[i] < cumfreq[i+1] for all i (with the wrap-around for i==N-1
 * handled via 64-bit arithmetic internally).  The total frequency is 2^32.
 *
 * NOTE ON METEOR SEMANTICS
 * In Meteor, the encoder reads ciphertext bits and emits symbols drawn from
 * a language-model distribution.  The decoder reads those symbols and
 * recovers the original bits.  This is the reverse of classical arithmetic
 * coding: pv_ac_encoder is the "symbol producer" (reads bits → emits
 * symbols) and pv_ac_decoder is the "bit producer" (reads symbols → emits
 * bits).  Both are implemented as standard integer arithmetic coders; only
 * the roles of bit-stream and symbol-stream are swapped relative to
 * text-book compression.
 *
 * FREQUENCY SPACE
 * - The coder works in a fixed-precision frequency space of PV_AC_FREQ_TOTAL
 *   = 2^PV_AC_PRECISION discrete units.  All cumfreq arrays passed to the
 *   encoder and decoder must satisfy cumfreq[0]==0 and
 *   cumfreq[n_symbols]==PV_AC_FREQ_TOTAL.  Model implementations must
 *   quantize their probabilities to sum to exactly PV_AC_FREQ_TOTAL.
 *
 * IMPLEMENTATION NOTES
 * - Pure integer arithmetic; no floating point anywhere.
 * - E1/E2/E3 (underflow) scaling with a pending-bit counter.
 * - Internally 64-bit accumulators are used when computing range * freq to
 *   avoid overflow; the register state (low, high, value) stays 32-bit.
 */

/* Frequency-space precision exported for use by model implementations. */
#define PV_AC_PRECISION   26u
#define PV_AC_FREQ_TOTAL  ((uint32_t)(1u << PV_AC_PRECISION))  /* 67108864 */

typedef struct pv_ac_encoder pv_ac_encoder;
typedef struct pv_ac_decoder pv_ac_decoder;

/* Bit I/O callbacks -------------------------------------------------------- */

/* write_bit: called with bit == 0 or 1.  Returns 0 on success, non-zero on error. */
typedef int (*pv_bit_sink_fn)(void *ctx, int bit);

/* read_bit: returns 0 or 1 on success, -1 on EOF/error. */
typedef int (*pv_bit_source_fn)(void *ctx);

/* Encoder ------------------------------------------------------------------ */

pv_ac_encoder *pv_ac_encoder_new(pv_bit_sink_fn sink, void *sink_ctx);

/*
 * Encode one symbol.
 * cumfreq must have n_symbols+1 entries; cumfreq[0]==0, cumfreq[n_symbols]==0
 * (representing 2^32).  symbol_index must be in [0, n_symbols).
 * Returns 0 on success, non-zero on I/O error.
 */
int pv_ac_encoder_encode(pv_ac_encoder *e,
                         const uint32_t *cumfreq, size_t n_symbols,
                         size_t symbol_index);

/* Flush remaining bits.  Must be called once after all symbols are encoded. */
int pv_ac_encoder_finish(pv_ac_encoder *e);

void pv_ac_encoder_free(pv_ac_encoder *e);

/* Decoder ------------------------------------------------------------------ */

pv_ac_decoder *pv_ac_decoder_new(pv_bit_source_fn source, void *source_ctx);

/*
 * Decode one symbol.
 * cumfreq layout is the same as for the encoder.
 * *out_symbol_index receives the decoded symbol index.
 * Returns 0 on success, non-zero on I/O error.
 */
int pv_ac_decoder_decode(pv_ac_decoder *d,
                         const uint32_t *cumfreq, size_t n_symbols,
                         size_t *out_symbol_index);

void pv_ac_decoder_free(pv_ac_decoder *d);

#endif /* PERNICIOSAVULPIS_ARITHMETIC_CODER_H */
