#ifndef LUONNOTAR_H
#define LUONNOTAR_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(LNR_BUILD_DLL)
#    define LNR_API __declspec(dllexport)
#  else
#    define LNR_API __declspec(dllimport)
#  endif
#else
#  define LNR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LNR_OK = 0,
    LNR_ERR_INVALID_ARGUMENT = 1,
    LNR_ERR_IO = 2,
    LNR_ERR_FORMAT = 3,
    LNR_ERR_UNSUPPORTED = 4,
    LNR_ERR_OUT_OF_MEMORY = 5,
    LNR_ERR_CONTEXT_FULL = 6,
    LNR_ERR_INTERNAL = 7
};

/* Returns the static Luonnotar core version string. */
LNR_API const char* lnr_version(void);

/* Convert a GGUF file into the lossless Luonnotar LNF1 cache.
 * cache_dir is created if needed; weights.lnf and a tiny metadata sidecar are written there.
 * Returns LNR_OK on success. On failure, err (if non-null) receives a UTF-8 message. */
LNR_API int lnr_prepare(const char* gguf_path, const char* cache_dir,
                        char* err, size_t err_cap);

/* Load an LNF1 engine. threads=0 selects the machine's default worker count. */
LNR_API int lnr_engine_create(const char* lnf_path, uint32_t threads,
                              void** engine_out, char* err, size_t err_cap);
LNR_API void lnr_engine_destroy(void* engine);
LNR_API int lnr_engine_info(void* engine, char* buf, size_t cap);
LNR_API int lnr_engine_embedding_row(void* engine, uint32_t token, float* out,
                                     char* err, size_t err_cap);

LNR_API int lnr_session_create(void* engine, uint32_t ctx_size,
                               void** session_out, char* err, size_t err_cap);
LNR_API void lnr_session_destroy(void* session);
LNR_API int lnr_session_reset(void* session);
LNR_API uint32_t lnr_session_n_past(void* session);
LNR_API int lnr_session_tokens(void* session, uint32_t* out, uint32_t cap,
                               uint32_t* count_out);
LNR_API int lnr_session_rewind(void* session, uint32_t keep);

/* Evaluate tokens in order, updating KV cache and token history.
 * Logits for the final token in the call are retained for last_logits. */
LNR_API int lnr_session_eval(void* session, const uint32_t* tokens, uint32_t count,
                             char* err, size_t err_cap);
/* Evaluate a token sequence where use_embedding[i] != 0 replaces the token
 * embedding at position i with embeddings[i * n_embd ...] (vision injection).
 * All positions still get the initial weightless RMSNorm and all layers. */
LNR_API int lnr_session_eval_mixed(void* session, const uint32_t* tokens, uint32_t count,
                                   const float* embeddings, const uint8_t* use_embedding,
                                   char* err, size_t err_cap);
LNR_API int lnr_session_last_logits(void* session, float* out, uint32_t cap,
                                    uint32_t* count_out);
LNR_API int lnr_session_stats(void* session, char* buf, size_t cap);
LNR_API int lnr_session_lm_head_hidden(void* session, const float* hidden, float* logits,
                                       char* err, size_t err_cap);
/* CPU W4A8 batch linear on an arbitrary tensor: x [T][cols] -> y [T][rows]. */
LNR_API int lnr_session_linear_batch(void* session, const char* tensor_name,
                                     const float* x, uint32_t T, float* y,
                                     char* err, size_t err_cap);

/* DFlash support: evaluate tokens and return five residual features per token.
 * features has count * 5 * n_embd floats. Only the last token's logits are
 * retained by last_logits. */
LNR_API int lnr_session_eval_capture(void* session, const uint32_t* tokens, uint32_t count,
                                     float* features, char* err, size_t err_cap);
/* Same as lnr_session_eval_capture but only returns the last tail_count token
 * features (saves memory for long prompt warming; 0 means all tokens). */
LNR_API int lnr_session_eval_capture_tail(void* session, const uint32_t* tokens, uint32_t count,
                                          uint32_t tail_count, float* features,
                                          char* err, size_t err_cap);
/* Optional retrieval-aware global-layer KV sparsity. Positions before
 * tail_start are restricted to the sorted selected positions; positions at or
 * after tail_start remain dense. Intended for long-context incremental
 * decoding; callers remain responsible for evaluating approximation error. */
LNR_API int lnr_session_set_sparse_global(void* session, const uint32_t* positions,
                                          uint32_t count, uint32_t tail_start,
                                          char* err, size_t err_cap);
LNR_API int lnr_session_clear_sparse_global(void* session);
/* Evaluate a verification block, returning logits for every input token
 * ([count][n_vocab]) and optionally features ([count][5][n_embd]). All tokens
 * are committed; callers may rewind to retain only an accepted prefix. */
LNR_API int lnr_session_eval_all(void* session, const uint32_t* tokens, uint32_t count,
                                 float* logits, float* features, char* err, size_t err_cap);

/* Compact session snapshot: token history + the active KV cache state. The
 * snapshot is tied to the session's context size and architecture. */
LNR_API int lnr_session_save(void* session, const char* path, char* err, size_t err_cap);
LNR_API int lnr_session_load(void* session, const char* path, char* err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* LUONNOTAR_H */
