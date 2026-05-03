/*
 * llama_model.h — pv_model implementation backed by llama.cpp.
 *
 * This is the only public header for the llama backend.  The implementation
 * file (src/llama_model.c) is the only translation unit that includes llama.h.
 */

#ifndef PERNICIOSAVULPIS_LLAMA_MODEL_H
#define PERNICIOSAVULPIS_LLAMA_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "perniciosavulpis/model.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Configuration for pv_llama_model_new.
 *
 * model_path            – Path to the .gguf file, or NULL to use the default
 *                         bundled model path (from pv_llama_default_model_path).
 * n_ctx                 – Context window in tokens.  Default: 2048.
 * logit_quantization_bits – Before softmax, quantize logits to a grid of
 *                         1/(2^bits) resolution.  Default: 10 (1/1024 grid).
 *                         Set to 0 to disable.  Must match between sender
 *                         and receiver.
 */
typedef struct {
    const char *model_path;
    uint32_t    n_ctx;
    uint32_t    logit_quantization_bits;
} pv_llama_config;

/*
 * Create a pv_model backed by llama.cpp.
 *
 * The returned model implements next_dist_raw.  It should be freed with
 * pv_llama_model_free.  Returns NULL on failure.
 */
pv_model *pv_llama_model_new(const pv_llama_config *config);

/*
 * Free a model created by pv_llama_model_new.
 */
void pv_llama_model_free(pv_model *m);

/*
 * Return the default model path for the bundled 3B model.
 * Alias: pv_llama_default_model_path() is kept for backward compatibility.
 *
 * Search order (first existing file wins):
 *   1. <exe_dir>/<model_file>               (binary-adjacent)
 *   2. <exe_dir>/../share/perniciosavulpis/<model_file>
 *   3. <exe_dir>/../../third_party/models/<model_file>
 *      (development layout: binary at build/cli/ or build/tests/)
 *
 * Returns a malloc'd string that the caller must free.
 * Returns NULL if none of the paths exist.
 */
char *pv_llama_default_model_path_3b(void);
char *pv_llama_default_model_path_1b(void);

/* Default model path — returns the 1B model. */
char *pv_llama_default_model_path(void);

#ifdef __cplusplus
}
#endif

#endif /* PERNICIOSAVULPIS_LLAMA_MODEL_H */
