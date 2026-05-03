/*
 * perniciosavulpis-cli — command-line interface for Meteor steganography.
 *
 * Subcommands:
 *   encode    --wordlist W --seed S --input HEX [--prompt WORDS]
 *   decode    --wordlist W --seed S --words WORDS [--prompt WORDS]
 *   roundtrip --seed S --bits N
 *
 * Global flags:
 *   --backend mock|llama    Select language model backend (default: mock)
 *   --model <path>          Path to the llama model file (llama backend only;
 *                           default: bundled model via pv_llama_default_model_path)
 *   --logit-bits <n>        Logit quantization bits for llama backend (default: 10)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>

#include "perniciosavulpis/meteor.h"
#include "perniciosavulpis/mock_model.h"
#include "perniciosavulpis/llama_model.h"
#include "perniciosavulpis/arithmetic_coder.h"
#include "perniciosavulpis/distribution.h"

#define VOCAB_SIZE  256
#define MAX_TOKENS  262144
#define MAX_WORDS   4096

/* -------------------------------------------------------------------------
 * Wordlist: one word per line, index = token_id.
 * ------------------------------------------------------------------------- */
static char  *wordlist_buf   = NULL;   /* raw file content, owned */
static char **wordlist_words = NULL;   /* array of pointers into buf */
static size_t wordlist_count = 0;

static int load_wordlist(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open wordlist: %s\n", path); return -1; }

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return -1; }

    wordlist_buf = malloc((size_t)sz + 1);
    if (!wordlist_buf) { fclose(f); return -1; }
    if (fread(wordlist_buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(wordlist_buf); wordlist_buf = NULL; return -1;
    }
    fclose(f);
    wordlist_buf[sz] = '\0';

    /* Count lines. */
    size_t n = 0;
    for (long i = 0; i < sz; i++)
        if (wordlist_buf[i] == '\n') n++;
    if (sz > 0 && wordlist_buf[sz - 1] != '\n') n++;

    wordlist_words = malloc(n * sizeof(*wordlist_words));
    if (!wordlist_words) return -1;

    wordlist_count = 0;
    char *p = wordlist_buf;
    while (*p) {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        /* Trim trailing \r */
        size_t len = strlen(p);
        if (len > 0 && p[len - 1] == '\r') p[len - 1] = '\0';
        len = strlen(p);
        if (len > 0) {
            wordlist_words[wordlist_count++] = p;
        }
        if (nl) p = nl + 1; else break;
    }
    return 0;
}

static const char *token_to_word(pv_token_id tid)
{
    if (tid < wordlist_count) return wordlist_words[tid];
    return "???";
}

static int word_to_token(const char *word, pv_token_id *out)
{
    for (size_t i = 0; i < wordlist_count; i++) {
        if (strcmp(wordlist_words[i], word) == 0) {
            *out = (pv_token_id)i;
            return 0;
        }
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * Hex parsing helper.
 * ------------------------------------------------------------------------- */
static int parse_hex(const char *hex, uint8_t **out, size_t *out_len)
{
    size_t slen = strlen(hex);
    if (slen % 2 != 0) { fprintf(stderr, "hex string has odd length\n"); return -1; }
    size_t n = slen / 2;
    *out = malloc(n);
    if (!*out) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned val;
        if (sscanf(hex + 2 * i, "%2x", &val) != 1) {
            free(*out); *out = NULL; return -1;
        }
        (*out)[i] = (uint8_t)val;
    }
    *out_len = n;
    return 0;
}

static uint64_t parse_seed(const char *s)
{
    return strtoull(s, NULL, 16);
}

/* -------------------------------------------------------------------------
 * Parse space-separated words into a token array.
 * Returns number of tokens parsed, or -1 on error.
 * ------------------------------------------------------------------------- */
static int parse_words(const char *words_str, pv_token_id *tokens, size_t cap)
{
    /* Make a mutable copy. */
    size_t len = strlen(words_str);
    char *buf = malloc(len + 1);
    if (!buf) return -1;
    memcpy(buf, words_str, len + 1);

    size_t count = 0;
    char *tok = strtok(buf, " \t\n");
    while (tok) {
        if (count >= cap) { free(buf); return -1; }
        pv_token_id tid;
        if (word_to_token(tok, &tid) != 0) {
            fprintf(stderr, "unknown word: %s\n", tok);
            free(buf); return -1;
        }
        tokens[count++] = tid;
        tok = strtok(NULL, " \t\n");
    }
    free(buf);
    return (int)count;
}

/* -------------------------------------------------------------------------
 * find_arg: find --flag value in argv.
 * has_flag: check if --flag is present anywhere in argv.
 * ------------------------------------------------------------------------- */
static const char *find_arg(int argc, char **argv, const char *flag)
{
    for (int i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    return NULL;
}

static int has_flag(int argc, char **argv, const char *flag)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], flag) == 0) return 1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * File I/O helpers.
 * ------------------------------------------------------------------------- */

/* Read entire binary file.  Returns malloc'd buffer, sets *out_len.
 * Returns NULL on failure (caller should try alternative parsing). */
static uint8_t *try_read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(buf); return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

/* Read entire text file into a malloc'd NUL-terminated string.
 * Returns NULL on failure. */
static char *read_text_file(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = '\0';
    /* Trim trailing whitespace. */
    while (nr > 0 && (buf[nr-1] == '\n' || buf[nr-1] == '\r'))
        buf[--nr] = '\0';
    return buf;
}

/* -------------------------------------------------------------------------
 * Backend selection: create a pv_model from --backend / --model / --seed /
 * --logit-bits flags.  Caller must free with the appropriate free function.
 *
 * Returns NULL on error.  Sets *is_llama to 1 if the llama backend was used
 * (caller must use pv_llama_model_free), 0 if mock (use pv_mock_model_free).
 * ------------------------------------------------------------------------- */
static pv_model *make_model(int argc, char **argv,
                            uint64_t mock_seed, size_t mock_vocab,
                            int *is_llama)
{
    const char *backend_str  = find_arg(argc, argv, "--backend");
    const char *model_path   = find_arg(argc, argv, "--model");
    const char *logbits_str  = find_arg(argc, argv, "--logit-bits");

    int use_llama = (backend_str && strcmp(backend_str, "llama") == 0);
    *is_llama = use_llama;

    if (!use_llama) {
        return pv_mock_model_new(mock_seed, mock_vocab);
    }

    pv_llama_config cfg;
    cfg.model_path             = model_path;   /* NULL = auto-detect */
    cfg.n_ctx                  = 2048;
    cfg.logit_quantization_bits = logbits_str ? (uint32_t)atoi(logbits_str) : 10u;

    return pv_llama_model_new(&cfg);
}

static void free_model(pv_model *m, int is_llama)
{
    if (!m) return;
    if (is_llama) pv_llama_model_free(m);
    else          pv_mock_model_free(m);
}

/* -------------------------------------------------------------------------
 * Subcommand: encode
 * ------------------------------------------------------------------------- */
static int cmd_encode(int argc, char **argv)
{
    const char *wl_path    = find_arg(argc, argv, "--wordlist");
    const char *seed_str   = find_arg(argc, argv, "--seed");
    const char *input_arg  = find_arg(argc, argv, "--input");
    const char *output_arg = find_arg(argc, argv, "--output");
    const char *prompt     = find_arg(argc, argv, "--prompt");

    if (!input_arg) {
        fprintf(stderr, "usage: encode --input FILE_OR_HEX [--seed HEX]"
                        " [--wordlist PATH] [--prompt TEXT] [--output FILE]\n"
                        "  --seed and --wordlist are required for the mock backend.\n");
        return 1;
    }

    int is_llama = 0;
    /* Peek at backend to validate required flags. */
    const char *backend_str = find_arg(argc, argv, "--backend");
    int use_llama = (backend_str && strcmp(backend_str, "llama") == 0);

    if (!use_llama && !seed_str) {
        fprintf(stderr, "encode: --seed is required for the mock backend\n");
        return 1;
    }

    uint64_t seed = seed_str ? parse_seed(seed_str) : 0;

    /* Read input: try as file path first, fall back to hex string. */
    uint8_t *ct = NULL; size_t ct_len = 0;
    ct = try_read_file(input_arg, &ct_len);
    if (!ct) {
        if (parse_hex(input_arg, &ct, &ct_len) != 0) return 1;
    }

    pv_model *model = make_model(argc, argv, seed, VOCAB_SIZE, &is_llama);
    if (!model) { fprintf(stderr, "model alloc failed\n"); free(ct); return 1; }

    /* For backends without a built-in tokenizer, load the wordlist. */
    if (!model->tokens_to_text) {
        if (!wl_path) {
            fprintf(stderr, "encode: --wordlist is required for the mock backend\n");
            free_model(model, is_llama); free(ct); return 1;
        }
        if (load_wordlist(wl_path) != 0) {
            free_model(model, is_llama); free(ct); return 1;
        }
    }

    pv_token_id prompt_tok[MAX_WORDS];
    size_t prompt_len = 0;
    if (prompt) {
        if (model->text_to_tokens) {
            size_t n = MAX_WORDS;
            if (model->text_to_tokens(model, prompt, prompt_tok, &n, MAX_WORDS) != 0) {
                fprintf(stderr, "encode: failed to tokenize prompt\n");
                free_model(model, is_llama); free(ct); return 1;
            }
            prompt_len = n;
        } else {
            int n = parse_words(prompt, prompt_tok, MAX_WORDS);
            if (n < 0) { free_model(model, is_llama); free(ct); return 1; }
            prompt_len = (size_t)n;
        }
    }

    /* Truncation params: top_k=64 + retokenization filter + sentence
     * completion for llama. */
    pv_truncation_params trunc = { 64, 1.0, 1.0, 1, 1 };
    pv_truncation_params *trunc_ptr = is_llama ? &trunc : NULL;

    pv_token_id *out = malloc(MAX_TOKENS * sizeof(*out));
    size_t n_out = MAX_TOKENS;

    int rc = pv_meteor_encode(model, trunc_ptr,
                              prompt_tok, prompt_len,
                              ct, ct_len * 8,
                              out, &n_out);
    if (rc != 0) {
        fprintf(stderr, "encode failed: %d\n", rc);
        free_model(model, is_llama); free(ct); free(out);
        return 1;
    }

    /* Output token sequence to stderr for debugging (opt-in via env). */
    if (getenv("PV_DEBUG")) {
        fprintf(stderr, "[DIAG] ENCODE output_tokens(%zu):", n_out);
        for (size_t i = 0; i < n_out && i < 20; i++)
            fprintf(stderr, " %u", (unsigned)out[i]);
        if (n_out > 20) fprintf(stderr, " ...");
        fprintf(stderr, "\n");
    }

    if (model->tokens_to_text) {
        char *text = model->tokens_to_text(model, out, n_out);
        if (!text) {
            fprintf(stderr, "encode: tokens_to_text failed\n");
            free_model(model, is_llama); free(ct); free(out); return 1;
        }
        if (output_arg) {
            FILE *f = fopen(output_arg, "w");
            if (!f) {
                fprintf(stderr, "encode: cannot open %s for writing\n", output_arg);
                free(text); free_model(model, is_llama); free(ct); free(out); return 1;
            }
            fprintf(f, "%s", text);
            fclose(f);
        } else {
            printf("%s\n", text);
        }
        free(text);
    } else {
        for (size_t i = 0; i < n_out; i++) {
            if (i > 0) printf(" ");
            printf("%s", token_to_word(out[i]));
        }
        printf("\n");
    }

    free_model(model, is_llama);
    free(ct); free(out);
    return 0;
}

/* -------------------------------------------------------------------------
 * Subcommand: decode
 * ------------------------------------------------------------------------- */
static int cmd_decode(int argc, char **argv)
{
    const char *wl_path    = find_arg(argc, argv, "--wordlist");
    const char *seed_str   = find_arg(argc, argv, "--seed");
    const char *prompt     = find_arg(argc, argv, "--prompt");
    const char *input_arg  = find_arg(argc, argv, "--input");
    const char *output_arg = find_arg(argc, argv, "--output");

    /* --words can be either:
     *   --words "inline text"        (backward compat: value is the text)
     *   --words --input FILE         (flag mode: text read from file)    */
    int words_mode = has_flag(argc, argv, "--words");
    const char *words_val  = find_arg(argc, argv, "--words");
    char *words_text       = NULL;   /* the cover text to tokenize */
    int   words_text_owned = 0;      /* 1 = must free words_text */

    if (words_mode) {
        if (words_val && words_val[0] != '-') {
            /* Inline: --words "the cover text" */
            words_text = (char *)words_val;
        } else {
            /* Flag mode: read cover text from --input file */
            if (!input_arg) {
                fprintf(stderr, "decode: --words requires inline text or --input FILE\n");
                return 1;
            }
            words_text = read_text_file(input_arg);
            if (!words_text) {
                fprintf(stderr, "decode: cannot read %s\n", input_arg);
                return 1;
            }
            words_text_owned = 1;
        }
    }

    if (!words_text) {
        fprintf(stderr, "usage: decode --words TEXT [--seed HEX] [--prompt TEXT] [--output FILE]\n"
                        "       decode --words --input FILE [--seed HEX] [--prompt TEXT] [--output FILE]\n"
                        "  --seed and --wordlist are required for the mock backend.\n");
        return 1;
    }

    /* Peek at backend. */
    const char *backend_str = find_arg(argc, argv, "--backend");
    int use_llama = (backend_str && strcmp(backend_str, "llama") == 0);

    if (!use_llama && !seed_str) {
        fprintf(stderr, "decode: --seed is required for the mock backend\n");
        if (words_text_owned) free(words_text);
        return 1;
    }

    uint64_t seed = seed_str ? parse_seed(seed_str) : 0;

    /* Create model. */
    int is_llama = 0;
    pv_model *model = make_model(argc, argv, seed, VOCAB_SIZE, &is_llama);
    if (!model) {
        fprintf(stderr, "model alloc failed\n");
        if (words_text_owned) free(words_text);
        return 1;
    }

    if (!model->text_to_tokens) {
        if (!wl_path) {
            fprintf(stderr, "decode: --wordlist is required for the mock backend\n");
            free_model(model, is_llama);
            if (words_text_owned) free(words_text);
            return 1;
        }
        if (load_wordlist(wl_path) != 0) {
            free_model(model, is_llama);
            if (words_text_owned) free(words_text);
            return 1;
        }
    }

    pv_token_id prompt_tok[MAX_WORDS];
    size_t prompt_len = 0;
    if (prompt) {
        if (model->text_to_tokens) {
            size_t n = MAX_WORDS;
            if (model->text_to_tokens(model, prompt, prompt_tok, &n, MAX_WORDS) != 0) {
                fprintf(stderr, "decode: failed to tokenize prompt\n");
                free_model(model, is_llama);
                if (words_text_owned) free(words_text);
                return 1;
            }
            prompt_len = n;
        } else {
            int n = parse_words(prompt, prompt_tok, MAX_WORDS);
            if (n < 0) {
                free_model(model, is_llama);
                if (words_text_owned) free(words_text);
                return 1;
            }
            prompt_len = (size_t)n;
        }
    }

    pv_token_id *tokens = malloc(MAX_TOKENS * sizeof(*tokens));
    if (!tokens) {
        free_model(model, is_llama);
        if (words_text_owned) free(words_text);
        return 1;
    }
    size_t n_tok = 0;

    if (model->text_to_tokens) {
        if (model->text_to_tokens(model, words_text, tokens, &n_tok, MAX_TOKENS) != 0) {
            fprintf(stderr, "decode: failed to tokenize input\n");
            free_model(model, is_llama); free(tokens);
            if (words_text_owned) free(words_text);
            return 1;
        }
    } else {
        int n = parse_words(words_text, tokens, MAX_TOKENS);
        if (n < 0) {
            free_model(model, is_llama); free(tokens);
            if (words_text_owned) free(words_text);
            return 1;
        }
        n_tok = (size_t)n;
    }
    if (words_text_owned) free(words_text);

    /* Truncation params: must match what encode used (except
     * sentence_completion which is encode-only). */
    pv_truncation_params trunc = { 64, 1.0, 1.0, 1, 0 };
    pv_truncation_params *trunc_ptr = is_llama ? &trunc : NULL;

    size_t out_bits  = n_tok * 32 + 256;
    size_t out_bytes = (out_bits + 7) / 8;
    uint8_t *out = calloc(out_bytes, 1);
    if (!out) { free_model(model, is_llama); free(tokens); return 1; }

    int rc = pv_meteor_decode(model, trunc_ptr,
                              prompt_tok, prompt_len,
                              tokens, n_tok,
                              out, &out_bits);
    if (rc != 0) {
        fprintf(stderr, "decode failed: %d\n", rc);
        free_model(model, is_llama); free(tokens); free(out);
        return 1;
    }

    size_t payload_bytes = (out_bits + 7) / 8;

    if (output_arg) {
        /* Write raw binary to file. */
        FILE *f = fopen(output_arg, "wb");
        if (!f) {
            fprintf(stderr, "decode: cannot open %s for writing\n", output_arg);
            free_model(model, is_llama); free(tokens); free(out); return 1;
        }
        fwrite(out, 1, payload_bytes, f);
        fclose(f);
    } else {
        /* Output recovered ciphertext as hex. */
        for (size_t i = 0; i < payload_bytes; i++)
            printf("%02x", out[i]);
        printf("\n");
    }

    free_model(model, is_llama);
    free(tokens); free(out);
    return 0;
}

/* -------------------------------------------------------------------------
 * Subcommand: roundtrip
 *
 * Generates deterministic ciphertext from a fixed seed, encodes it,
 * decodes it, and reports K, K', |K-K'|, tokens, bits/token.
 * Exit code 0 = bit-exact match, 1 = failure.
 * ------------------------------------------------------------------------- */
static void fill_deterministic(uint8_t *buf, size_t len, uint64_t seed)
{
    uint64_t s = seed ? seed : 1;
    for (size_t i = 0; i < len; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        buf[i] = (uint8_t)(s & 0xFF);
    }
}

static int cmd_roundtrip(int argc, char **argv)
{
    const char *seed_str = find_arg(argc, argv, "--seed");
    const char *bits_str = find_arg(argc, argv, "--bits");
    const char *prompt   = find_arg(argc, argv, "--prompt");

    if (!seed_str || !bits_str) {
        fprintf(stderr, "usage: roundtrip --seed HEX --bits N [--prompt TEXT]\n");
        return 1;
    }

    uint64_t model_seed = parse_seed(seed_str);
    size_t n_bits = (size_t)atol(bits_str);
    size_t n_bytes = (n_bits + 7) / 8;

    /* Generate deterministic ciphertext. */
    uint8_t *ct = calloc(n_bytes, 1);
    if (!ct) return 1;
    fill_deterministic(ct, n_bytes, 0x5EED5EED5EED5EEDULL);
    /* Mask trailing bits. */
    if (n_bits % 8 != 0)
        ct[n_bytes - 1] &= (uint8_t)(0xFF << (8 - (n_bits % 8)));

    /* Encode. */
    int is_llama = 0;
    pv_model *model = make_model(argc, argv, model_seed, VOCAB_SIZE, &is_llama);
    if (!model) { free(ct); return 1; }

    /* Tokenize prompt if provided. */
    pv_token_id prompt_tok[MAX_WORDS];
    size_t prompt_len = 0;
    if (prompt) {
        if (model->text_to_tokens) {
            size_t n = MAX_WORDS;
            if (model->text_to_tokens(model, prompt, prompt_tok, &n, MAX_WORDS) != 0) {
                fprintf(stderr, "roundtrip: failed to tokenize prompt\n");
                free_model(model, is_llama); free(ct); return 1;
            }
            prompt_len = n;
        }
    }

    /* Truncation params: top_k=64 + retokenization filter + sentence
     * completion for llama. */
    pv_truncation_params trunc = { 64, 1.0, 1.0, 1, 1 };
    pv_truncation_params *trunc_ptr = is_llama ? &trunc : NULL;

    pv_token_id *tokens = malloc(MAX_TOKENS * sizeof(*tokens));
    size_t n_tokens = MAX_TOKENS;

    int rc = pv_meteor_encode(model, trunc_ptr,
                              prompt_len ? prompt_tok : NULL, prompt_len,
                              ct, n_bits, tokens, &n_tokens);
    free_model(model, is_llama);
    if (rc != 0) {
        fprintf(stderr, "encode failed: %d\n", rc);
        free(ct); free(tokens); return 1;
    }

    /* Decode. */
    model = make_model(argc, argv, model_seed, VOCAB_SIZE, &is_llama);
    if (!model) { free(ct); free(tokens); return 1; }

    /* Re-tokenize prompt for decode (must match encode). */
    pv_token_id prompt_tok2[MAX_WORDS];
    size_t prompt_len2 = 0;
    if (prompt) {
        if (model->text_to_tokens) {
            size_t n = MAX_WORDS;
            if (model->text_to_tokens(model, prompt, prompt_tok2, &n, MAX_WORDS) != 0) {
                fprintf(stderr, "roundtrip: failed to tokenize prompt (decode)\n");
                free_model(model, is_llama); free(ct); free(tokens); return 1;
            }
            prompt_len2 = n;
        }
    }

    size_t out_bits = n_bits + 256;
    size_t out_bytes = (out_bits + 7) / 8;
    uint8_t *recovered = calloc(out_bytes, 1);
    if (!recovered) { free_model(model, is_llama); free(ct); free(tokens); return 1; }

    rc = pv_meteor_decode(model, trunc_ptr,
                          prompt_len2 ? prompt_tok2 : NULL, prompt_len2,
                          tokens, n_tokens,
                          recovered, &out_bits);
    free_model(model, is_llama);
    free(tokens);

    if (rc != 0) {
        fprintf(stderr, "decode failed: %d\n", rc);
        free(ct); free(recovered); return 1;
    }

    /* Compare. */
    int match = 1;
    if (out_bits != n_bits) {
        match = 0;
    } else {
        for (size_t i = 0; i < n_bytes; i++) {
            if (ct[i] != recovered[i]) { match = 0; break; }
        }
    }

    double bpt = n_tokens > 0 ? (double)n_bits / (double)n_tokens : 0.0;

    printf("bits in: %zu\n", n_bits);
    printf("bits out: %zu\n", out_bits);
    printf("tokens: %zu\n", n_tokens);
    printf("bits/token: %.3f\n", bpt);
    printf("|K-K'|: %zu\n",
           n_bits > out_bits ? n_bits - out_bits : out_bits - n_bits);

    free(ct); free(recovered);
    return match ? 0 : 1;
}

/* -------------------------------------------------------------------------
 * Bit reader for stat-encode (no framing, raw AC decode).
 * ------------------------------------------------------------------------- */
typedef struct { const uint8_t *data; size_t n_bits; size_t pos; } stat_reader;

static int stat_read(void *ctx)
{
    stat_reader *r = (stat_reader *)ctx;
    if (r->pos >= r->n_bits) return -1;
    int bit = (r->data[r->pos / 8] >> (7u - (r->pos % 8))) & 1;
    r->pos++;
    return bit;
}

/* -------------------------------------------------------------------------
 * Read all of stdin into a dynamically allocated buffer.
 * ------------------------------------------------------------------------- */
static char *read_stdin_all(size_t *out_len)
{
    size_t cap = 1 << 20;  /* 1 MiB initial */
    size_t len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;

    for (;;) {
        size_t n = fread(buf + len, 1, cap - len - 1, stdin);
        len += n;
        if (n == 0 || feof(stdin)) break;
        if (len + 1 >= cap) {
            cap *= 2;
            char *tmp = realloc(buf, cap);
            if (!tmp) { free(buf); return NULL; }
            buf = tmp;
        }
    }
    buf[len] = '\0';
    /* Trim trailing whitespace. */
    while (len > 0 && (buf[len-1] == '\n' || buf[len-1] == '\r' || buf[len-1] == ' '))
        buf[--len] = '\0';
    *out_len = len;
    return buf;
}

/* -------------------------------------------------------------------------
 * Subcommand: stat-encode
 *
 * Test hook for statistical tests. Two modes:
 *
 *   --distribution "cumfreq..."    Pre-quantized cumulative frequencies.
 *   --probabilities "p0 p1 ..."    Raw probabilities; quantized via
 *                                  pv_distribution_truncate_and_quantize.
 *                                  Optional: --top-k K  --top-p P  --temperature T
 *
 * Both modes read hex ciphertext from stdin and output one symbol index
 * per line.
 * ------------------------------------------------------------------------- */
static int cmd_stat_encode(int argc, char **argv)
{
    const char *dist_str  = find_arg(argc, argv, "--distribution");
    const char *prob_str  = find_arg(argc, argv, "--probabilities");
    const char *max_str   = find_arg(argc, argv, "--max-symbols");
    const char *topk_str  = find_arg(argc, argv, "--top-k");
    const char *topp_str  = find_arg(argc, argv, "--top-p");
    const char *temp_str  = find_arg(argc, argv, "--temperature");

    if (!dist_str && !prob_str) {
        fprintf(stderr, "usage: stat-encode --distribution 'cumfreq...' [--max-symbols N]\n"
                        "       stat-encode --probabilities 'p0 p1 ...' "
                        "[--top-k K] [--top-p P] [--temperature T] [--max-symbols N]\n");
        return 1;
    }

    size_t max_symbols = 0;  /* 0 = no limit */
    if (max_str) max_symbols = (size_t)atol(max_str);

    /* --- Build the cumfreq table --- */
    uint32_t *cumfreq = NULL;
    size_t n_symbols = 0;

    if (dist_str) {
        /* --distribution mode: parse pre-built cumfreq. */
        cumfreq = malloc(65537 * sizeof(*cumfreq));
        if (!cumfreq) return 1;
        size_t n_cumfreq = 0;
        {
            size_t len = strlen(dist_str);
            char *buf = malloc(len + 1);
            memcpy(buf, dist_str, len + 1);
            char *tok = strtok(buf, " \t");
            while (tok && n_cumfreq < 65537) {
                cumfreq[n_cumfreq++] = (uint32_t)strtoul(tok, NULL, 10);
                tok = strtok(NULL, " \t");
            }
            free(buf);
        }
        if (n_cumfreq < 2) {
            fprintf(stderr, "need at least 2 cumfreq values\n");
            free(cumfreq); return 1;
        }
        n_symbols = n_cumfreq - 1;
    } else {
        /* --probabilities mode: parse raw doubles, quantize. */
        size_t prob_cap = 65536;
        double      *probs  = malloc(prob_cap * sizeof(*probs));
        pv_token_id *tokens = malloc(prob_cap * sizeof(*tokens));
        if (!probs || !tokens) { free(probs); free(tokens); return 1; }

        size_t n_probs = 0;
        {
            size_t len = strlen(prob_str);
            char *buf = malloc(len + 1);
            memcpy(buf, prob_str, len + 1);
            char *tok = strtok(buf, " \t");
            while (tok && n_probs < prob_cap) {
                probs[n_probs] = strtod(tok, NULL);
                tokens[n_probs] = (pv_token_id)n_probs;
                n_probs++;
                tok = strtok(NULL, " \t");
            }
            free(buf);
        }
        if (n_probs < 1) {
            fprintf(stderr, "need at least 1 probability\n");
            free(probs); free(tokens); return 1;
        }

        pv_truncation_params trunc = { 0, 1.0, 1.0, 0, 0 };
        if (topk_str) trunc.top_k = (size_t)atol(topk_str);
        if (topp_str) trunc.top_p = strtod(topp_str, NULL);
        if (temp_str) trunc.temperature = strtod(temp_str, NULL);

        pv_raw_distribution raw = { tokens, probs, n_probs, prob_cap };

        size_t out_cap = n_probs + 1;
        cumfreq = malloc((out_cap + 1) * sizeof(*cumfreq));
        pv_token_id *out_tokens = malloc(out_cap * sizeof(*out_tokens));
        if (!cumfreq || !out_tokens) {
            free(probs); free(tokens); free(cumfreq); free(out_tokens);
            return 1;
        }

        pv_distribution dist = { cumfreq, out_tokens, 0, out_cap };
        int rc = pv_distribution_truncate_and_quantize(&raw, &trunc, &dist);
        if (rc != 0) {
            fprintf(stderr, "truncate_and_quantize failed: %d\n", rc);
            free(probs); free(tokens); free(cumfreq); free(out_tokens);
            return 1;
        }
        n_symbols = dist.n_symbols;

        free(probs);
        free(tokens);
        free(out_tokens);  /* cumfreq is kept for AC decode below */
    }

    /* --- Read hex ciphertext from stdin --- */
    size_t hex_len = 0;
    char *hex_buf = read_stdin_all(&hex_len);
    if (!hex_buf || hex_len == 0) {
        fprintf(stderr, "no input on stdin\n");
        free(cumfreq); free(hex_buf);
        return 1;
    }

    uint8_t *ct = NULL; size_t ct_len = 0;
    if (parse_hex(hex_buf, &ct, &ct_len) != 0) {
        free(cumfreq); free(hex_buf);
        return 1;
    }
    free(hex_buf);
    size_t ct_bits = ct_len * 8;

    /* --- AC decode --- */
    stat_reader reader = { ct, ct_bits, 0 };
    pv_ac_decoder *dec = pv_ac_decoder_new(stat_read, &reader);
    if (!dec) { free(ct); free(cumfreq); return 1; }

    size_t limit = max_symbols > 0 ? max_symbols : (size_t)-1;
    for (size_t i = 0; i < limit && reader.pos < ct_bits; i++) {
        size_t sym_idx;
        if (pv_ac_decoder_decode(dec, cumfreq, n_symbols, &sym_idx) != 0) break;
        printf("%zu\n", sym_idx);
    }

    pv_ac_decoder_free(dec);
    free(ct);
    free(cumfreq);
    return 0;
}

/* -------------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------------- */
static void usage(void)
{
    fprintf(stderr,
        "perniciosavulpis-cli v%d\n"
        "\n"
        "Global flags:\n"
        "  --backend mock|llama   Language model backend (default: mock)\n"
        "  --model PATH           Path to llama .gguf file (llama backend; default: bundled)\n"
        "  --logit-bits N         Logit quantization bits for llama backend (default: 10)\n"
        "\n"
        "Usage:\n"
        "  perniciosavulpis-cli encode    --input FILE_OR_HEX [--seed S] [--prompt TEXT]\n"
        "                                 [--output FILE] [--wordlist W]\n"
        "  perniciosavulpis-cli decode    --words TEXT [--seed S] [--prompt TEXT]\n"
        "                                 [--output FILE] [--wordlist W]\n"
        "  perniciosavulpis-cli decode    --words --input FILE [--seed S] [--prompt TEXT]\n"
        "                                 [--output FILE]\n"
        "  perniciosavulpis-cli roundtrip --seed S --bits N\n"
        "  perniciosavulpis-cli stat-encode --distribution 'cumfreq...' [--max-symbols N]\n"
        "\n"
        "  --input can be a file path (binary) or hex string (auto-detected).\n"
        "  --output writes raw binary (decode) or cover text (encode) to a file.\n"
        "  --seed and --wordlist are required for the mock backend only.\n"
        "  The llama backend uses top_k=64 and retokenization filtering.\n",
        pv_meteor_version());
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(); return 1; }

    const char *cmd = argv[1];

    if (strcmp(cmd, "encode") == 0)       return cmd_encode(argc, argv);
    if (strcmp(cmd, "decode") == 0)       return cmd_decode(argc, argv);
    if (strcmp(cmd, "roundtrip") == 0)    return cmd_roundtrip(argc, argv);
    if (strcmp(cmd, "stat-encode") == 0)  return cmd_stat_encode(argc, argv);

    fprintf(stderr, "unknown subcommand: %s\n", cmd);
    usage();
    return 1;
}
