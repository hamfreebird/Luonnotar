#include "luonnotar.h"

#include "common.hpp"
#include "engine.hpp"

#include <algorithm>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

template <typename T>
T* as_ptr(void* p) { return reinterpret_cast<T*>(p); }

}  // namespace

extern "C" LNR_API const char* lnr_version(void) {
    return "0.1.0-s1";
}

extern "C" LNR_API int lnr_engine_create(const char* lnf_path, uint32_t threads,
                                         void** engine_out, char* err, size_t err_cap) {
    if (!lnf_path || !engine_out) {
        lnr::store_error(err, err_cap, "lnf_path and engine_out are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    *engine_out = nullptr;
    try {
        auto* e = new lnr::Engine();
        std::string message;
        if (!e->load(lnr::path_from_utf8(lnf_path), threads, message)) {
            delete e;
            lnr::store_error(err, err_cap, message);
            return LNR_ERR_IO;
        }
        *engine_out = e;
        return LNR_OK;
    } catch (const std::bad_alloc&) {
        lnr::store_error(err, err_cap, "out of memory creating engine");
        return LNR_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API void lnr_engine_destroy(void* engine) {
    delete as_ptr<lnr::Engine>(engine);
}

extern "C" LNR_API int lnr_engine_info(void* engine, char* buf, size_t cap) {
    if (!engine) return LNR_ERR_INVALID_ARGUMENT;
    try {
        return lnr::store_text(buf, cap, as_ptr<lnr::Engine>(engine)->info_json());
    } catch (...) {
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_create(void* engine, uint32_t ctx_size,
                                          void** session_out, char* err, size_t err_cap) {
    if (!engine || !session_out) {
        lnr::store_error(err, err_cap, "engine and session_out are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    *session_out = nullptr;
    try {
        auto* s = new lnr::Session();
        std::string message;
        if (!s->init(as_ptr<lnr::Engine>(engine), ctx_size, message)) {
            delete s;
            lnr::store_error(err, err_cap, message);
            return LNR_ERR_OUT_OF_MEMORY;
        }
        *session_out = s;
        return LNR_OK;
    } catch (const std::bad_alloc&) {
        lnr::store_error(err, err_cap, "out of memory creating session");
        return LNR_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API void lnr_session_destroy(void* session) {
    delete as_ptr<lnr::Session>(session);
}

extern "C" LNR_API int lnr_session_reset(void* session) {
    if (!session) return LNR_ERR_INVALID_ARGUMENT;
    as_ptr<lnr::Session>(session)->reset();
    return LNR_OK;
}

extern "C" LNR_API uint32_t lnr_session_n_past(void* session) {
    if (!session) return 0;
    return as_ptr<lnr::Session>(session)->n_past;
}

extern "C" LNR_API int lnr_session_tokens(void* session, uint32_t* out, uint32_t cap,
                                          uint32_t* count_out) {
    if (!session || !count_out) return LNR_ERR_INVALID_ARGUMENT;
    auto* s = as_ptr<lnr::Session>(session);
    *count_out = (uint32_t)s->tokens.size();
    if (out) {
        const uint32_t n = std::min<uint32_t>(cap, (uint32_t)s->tokens.size());
        for (uint32_t i = 0; i < n; ++i) out[i] = s->tokens[i];
    }
    return LNR_OK;
}

extern "C" LNR_API int lnr_session_rewind(void* session, uint32_t keep) {
    if (!session) return LNR_ERR_INVALID_ARGUMENT;
    return as_ptr<lnr::Session>(session)->rewind(keep) ? LNR_OK : LNR_ERR_INVALID_ARGUMENT;
}

extern "C" LNR_API int lnr_session_eval(void* session, const uint32_t* tokens, uint32_t count,
                                        char* err, size_t err_cap) {
    if (!session || (!tokens && count) || count == 0) {
        lnr::store_error(err, err_cap, "session and non-empty tokens are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        std::vector<uint32_t> input(tokens, tokens + count);
        std::string message;
        if (!as_ptr<lnr::Session>(session)->eval(input, message)) {
            lnr::store_error(err, err_cap, message);
            return message.rfind("context is full", 0) == 0 ? LNR_ERR_CONTEXT_FULL : LNR_ERR_INTERNAL;
        }
        return LNR_OK;
    } catch (const std::bad_alloc&) {
        lnr::store_error(err, err_cap, "out of memory in eval");
        return LNR_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_last_logits(void* session, float* out, uint32_t cap,
                                               uint32_t* count_out) {
    if (!session || !count_out) return LNR_ERR_INVALID_ARGUMENT;
    auto* s = as_ptr<lnr::Session>(session);
    *count_out = (uint32_t)s->last_logits_count;
    if (!out) return LNR_OK;
    if (cap < s->last_logits_count) return LNR_ERR_INVALID_ARGUMENT;
    for (uint64_t i = 0; i < s->last_logits_count; ++i) out[i] = s->logits[(size_t)i];
    return LNR_OK;
}

extern "C" LNR_API int lnr_session_stats(void* session, char* buf, size_t cap) {
    if (!session) return LNR_ERR_INVALID_ARGUMENT;
    return lnr::store_text(buf, cap, as_ptr<lnr::Session>(session)->stats_json());
}
