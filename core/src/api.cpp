#include "luonnotar.h"

#include "common.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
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

extern "C" LNR_API int lnr_engine_embedding_row(void* engine, uint32_t token, float* out,
                                               char* err, size_t err_cap) {
    if (!engine || !out) {
        lnr::store_error(err, err_cap, "engine and out are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* e = as_ptr<lnr::Engine>(engine);
        std::vector<float> row;
        std::string msg;
        if (!e->embedding_row(token, row, msg)) {
            lnr::store_error(err, err_cap, msg);
            return LNR_ERR_INVALID_ARGUMENT;
        }
        std::memcpy(out, row.data(), row.size() * sizeof(float));
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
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

extern "C" LNR_API int lnr_session_eval_mixed(void* session, const uint32_t* tokens, uint32_t count,
                                             const float* embeddings, const uint8_t* use_embedding,
                                             char* err, size_t err_cap) {
    if (!session || !tokens || !count || !embeddings) {
        lnr::store_error(err, err_cap, "session, tokens, count and embeddings are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        std::string e;
        if (!s->eval_mixed(std::vector<uint32_t>(tokens, tokens + count), embeddings, use_embedding, e)) {
            lnr::store_error(err, err_cap, e);
            return e.find("context is full") != std::string::npos ? LNR_ERR_CONTEXT_FULL : LNR_ERR_INTERNAL;
        }
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_eval_capture(void* session, const uint32_t* tokens,
                                                uint32_t count, float* features,
                                                char* err, size_t err_cap) {
    if (!session || !tokens || !count || !features) {
        lnr::store_error(err, err_cap, "session, tokens, count and features are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        std::vector<float> feats;
        std::string e;
        if (!s->eval_capture(std::vector<uint32_t>(tokens, tokens + count), false, feats, nullptr, e)) {
            lnr::store_error(err, err_cap, e);
            return e.find("context is full") != std::string::npos ? LNR_ERR_CONTEXT_FULL : LNR_ERR_INTERNAL;
        }
        std::memcpy(features, feats.data(), feats.size() * sizeof(float));
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_eval_capture_tail(void* session, const uint32_t* tokens,
                                                     uint32_t count, uint32_t tail_count,
                                                     float* features, char* err, size_t err_cap) {
    if (!session || !tokens || !count || !features) {
        lnr::store_error(err, err_cap, "session, tokens, count and features are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        std::vector<float> feats;
        std::string e;
        if (!s->eval_capture(std::vector<uint32_t>(tokens, tokens + count), false, feats, nullptr, e,
                             tail_count)) {
            lnr::store_error(err, err_cap, e);
            return e.find("context is full") != std::string::npos ? LNR_ERR_CONTEXT_FULL : LNR_ERR_INTERNAL;
        }
        std::memcpy(features, feats.data(), feats.size() * sizeof(float));
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_set_sparse_global(void* session, const uint32_t* positions,
                                                     uint32_t count, uint32_t tail_start,
                                                     char* err, size_t err_cap) {
    if (!session) {
        lnr::store_error(err, err_cap, "session is required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        if (count > 0 && !positions) {
            lnr::store_error(err, err_cap, "positions are required when count>0");
            return LNR_ERR_INVALID_ARGUMENT;
        }
        s->sparse_global_positions.assign(positions, positions + count);
        std::sort(s->sparse_global_positions.begin(), s->sparse_global_positions.end());
        s->sparse_global_positions.erase(
            std::unique(s->sparse_global_positions.begin(), s->sparse_global_positions.end()),
            s->sparse_global_positions.end());
        s->sparse_global_tail_start = tail_start;
        s->sparse_global_active = count > 0 && tail_start > 0;
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_clear_sparse_global(void* session) {
    if (!session) return LNR_ERR_INVALID_ARGUMENT;
    auto* s = as_ptr<lnr::Session>(session);
    s->sparse_global_positions.clear();
    s->sparse_global_tail_start = 0;
    s->sparse_global_active = false;
    return LNR_OK;
}

extern "C" LNR_API int lnr_session_eval_all(void* session, const uint32_t* tokens,
                                           uint32_t count, float* logits, float* features,
                                           char* err, size_t err_cap) {
    if (!session || !tokens || !count || !logits) {
        lnr::store_error(err, err_cap, "session, tokens, count and logits are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        std::vector<float> feats;
        std::vector<float> lgs;
        std::string e;
        if (!s->eval_capture(std::vector<uint32_t>(tokens, tokens + count), true, feats, &lgs, e)) {
            lnr::store_error(err, err_cap, e);
            return LNR_ERR_INTERNAL;
        }
        std::memcpy(logits, lgs.data(), lgs.size() * sizeof(float));
        if (features) std::memcpy(features, feats.data(), feats.size() * sizeof(float));
        return LNR_OK;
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

extern "C" LNR_API int lnr_session_lm_head_hidden(void* session, const float* hidden,
                                                 float* logits, char* err, size_t err_cap) {
    if (!session || !hidden || !logits) {
        lnr::store_error(err, err_cap, "session, hidden and logits are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        const auto& h = s->engine->header;
        std::vector<float> in(hidden, hidden + h.n_embd);
        std::vector<float> out;
        std::string msg;
        if (!s->lm_head_hidden(in, out, msg)) {
            lnr::store_error(err, err_cap, msg);
            return LNR_ERR_INTERNAL;
        }
        std::memcpy(logits, out.data(), out.size() * sizeof(float));
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_linear_batch(void* session, const char* tensor_name,
                                               const float* x, uint32_t T, float* y,
                                               char* err, size_t err_cap) {
    if (!session || !tensor_name || !x || !T || !y) {
        lnr::store_error(err, err_cap, "session, tensor_name, x, T and y are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        const lnr::QuantTensor w = s->engine->get_quant(tensor_name);
        s->linear_w4a8_batch_fast(w, x, T, y);
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, ex.what());
        return LNR_ERR_INTERNAL;
    }
}

extern "C" LNR_API int lnr_session_stats(void* session, char* buf, size_t cap) {
    if (!session) return LNR_ERR_INVALID_ARGUMENT;
    return lnr::store_text(buf, cap, as_ptr<lnr::Session>(session)->stats_json());
}

namespace {

#pragma pack(push, 1)
struct SnapshotHeader {
    char magic[8];
    uint32_t version;
    uint32_t ctx;
    uint32_t n_past;
    uint32_t n_tokens;
    uint32_t used_slots;
    uint32_t reserved;
    uint64_t local_bytes;
    uint64_t global_bytes;
};
#pragma pack(pop)
constexpr char kSnapshotMagic[8] = {'L', 'N', 'R', 'S', 'N', 'A', 'P', '1'};
constexpr uint32_t kSnapshotVersion = 1;

std::string snapshot_sizes(const lnr::Session* s, uint32_t n_past, uint32_t used_slots,
                           uint64_t& local_bytes, uint64_t& global_bytes) {
    const auto& h = s->engine->header;
    if (used_slots > s->ring || n_past > s->ctx) return "invalid snapshot state";
    const uint64_t local_per_head = (uint64_t)used_slots * h.head_dim * 2ull;
    const uint64_t local_total = local_per_head * h.n_layer * 2ull * h.n_head_kv;
    const uint64_t global_per_head = (uint64_t)n_past * 80ull;
    const uint64_t global_total = global_per_head * s->n_global_layers * 2ull * h.n_head_kv;
    local_bytes = local_total;
    global_bytes = global_total;
    return {};
}

}  // namespace

extern "C" LNR_API int lnr_session_save(void* session, const char* path, char* err, size_t err_cap) {
    if (!session || !path) {
        lnr::store_error(err, err_cap, "session and path are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        const auto& h = s->engine->header;
        if (s->tokens.size() != s->n_past) {
            lnr::store_error(err, err_cap, "session token history is inconsistent");
            return LNR_ERR_INTERNAL;
        }
        const uint32_t used_slots = std::min<uint32_t>(s->n_past, s->ring);
        uint64_t local_bytes = 0, global_bytes = 0;
        std::string size_err = snapshot_sizes(s, s->n_past, used_slots, local_bytes, global_bytes);
        if (!size_err.empty()) { lnr::store_error(err, err_cap, size_err); return LNR_ERR_INVALID_ARGUMENT; }
        SnapshotHeader sh{};
        std::memcpy(sh.magic, kSnapshotMagic, 8);
        sh.version = kSnapshotVersion;
        sh.ctx = s->ctx;
        sh.n_past = s->n_past;
        sh.n_tokens = (uint32_t)s->tokens.size();
        sh.used_slots = used_slots;
        sh.local_bytes = local_bytes;
        sh.global_bytes = global_bytes;
        const std::filesystem::path p = lnr::path_from_utf8(path);
        std::error_code ec;
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        if (!out) { lnr::store_error(err, err_cap, "cannot create session snapshot file"); return LNR_ERR_IO; }
        out.write(reinterpret_cast<const char*>(&sh), sizeof(sh));
        if (!s->tokens.empty()) out.write(reinterpret_cast<const char*>(s->tokens.data()),
                                          (std::streamsize)(s->tokens.size() * sizeof(uint32_t)));
        const size_t head_elems_full = (size_t)s->ring * h.head_dim;
        const size_t used_elems = (size_t)used_slots * h.head_dim;
        for (uint32_t il = 0; il < h.n_layer; ++il) {
            for (uint32_t isv = 0; isv < 2; ++isv) {
                for (uint32_t kvh = 0; kvh < h.n_head_kv; ++kvh) {
                    const size_t base = (((size_t)il * 2 + isv) * h.n_head_kv + kvh) * head_elems_full;
                    out.write(reinterpret_cast<const char*>(s->local_kv.data() + base),
                              (std::streamsize)(used_elems * sizeof(uint16_t)));
                }
            }
        }
        const size_t global_head_full = (size_t)s->ctx * 80;
        for (uint32_t gi = 0; gi < s->n_global_layers; ++gi) {
            for (uint32_t isv = 0; isv < 2; ++isv) {
                for (uint32_t kvh = 0; kvh < h.n_head_kv; ++kvh) {
                    const size_t base = (((size_t)gi * 2 + isv) * h.n_head_kv + kvh) * global_head_full;
                    out.write(reinterpret_cast<const char*>(s->global_kv.data() + base),
                              (std::streamsize)((size_t)s->n_past * 80));
                }
            }
        }
        out.flush();
        if (!out) { lnr::store_error(err, err_cap, "failed writing session snapshot"); return LNR_ERR_IO; }
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, std::string("snapshot save failed: ") + ex.what());
        return LNR_ERR_IO;
    }
}

extern "C" LNR_API int lnr_session_load(void* session, const char* path, char* err, size_t err_cap) {
    if (!session || !path) {
        lnr::store_error(err, err_cap, "session and path are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        auto* s = as_ptr<lnr::Session>(session);
        const auto& h = s->engine->header;
        std::ifstream in(lnr::path_from_utf8(path), std::ios::binary | std::ios::ate);
        if (!in) { lnr::store_error(err, err_cap, "cannot open session snapshot file"); return LNR_ERR_IO; }
        const uint64_t file_size = (uint64_t)in.tellg();
        in.seekg(0, std::ios::beg);
        SnapshotHeader sh{};
        if (file_size < sizeof(sh) || !in.read(reinterpret_cast<char*>(&sh), sizeof(sh)) ||
            std::memcmp(sh.magic, kSnapshotMagic, 8) != 0 || sh.version != kSnapshotVersion) {
            lnr::store_error(err, err_cap, "invalid session snapshot header"); return LNR_ERR_FORMAT;
        }
        // Snapshots with the same physical KV layout can be loaded into a
        // larger context (e.g. a 64K warm state extended to 128K). The local
        // ring capacity must be unchanged; sh.ctx >= s->ring ensures the old
        // ring was not clipped by its context size.
        if (sh.ctx > s->ctx || sh.ctx < s->ring || sh.n_past > s->ctx ||
            sh.n_tokens != sh.n_past ||
            sh.used_slots != std::min<uint32_t>(sh.n_past, s->ring)) {
            lnr::store_error(err, err_cap, "session snapshot is incompatible with this context size");
            return LNR_ERR_FORMAT;
        }
        uint64_t want_local = 0, want_global = 0;
        std::string size_err = snapshot_sizes(s, sh.n_past, sh.used_slots, want_local, want_global);
        if (!size_err.empty() || sh.local_bytes != want_local || sh.global_bytes != want_global) {
            lnr::store_error(err, err_cap, "session snapshot KV sizes do not match this model");
            return LNR_ERR_FORMAT;
        }
        const uint64_t expected_size = sizeof(sh) + (uint64_t)sh.n_tokens * 4ull + sh.local_bytes + sh.global_bytes;
        if (file_size != expected_size) {
            lnr::store_error(err, err_cap, "session snapshot file size mismatch"); return LNR_ERR_FORMAT;
        }
        std::vector<uint32_t> new_tokens(sh.n_tokens);
        if (sh.n_tokens && !in.read(reinterpret_cast<char*>(new_tokens.data()),
                                    (std::streamsize)(sh.n_tokens * sizeof(uint32_t)))) {
            lnr::store_error(err, err_cap, "truncated session token history"); return LNR_ERR_IO;
        }
        // Validate the rest is readable before mutating the live cache.
        const uint64_t remaining = file_size - (uint64_t)in.tellg();
        if (remaining != sh.local_bytes + sh.global_bytes) {
            lnr::store_error(err, err_cap, "session snapshot is truncated"); return LNR_ERR_IO;
        }
        const size_t head_elems_full = (size_t)s->ring * h.head_dim;
        const size_t used_elems = (size_t)sh.used_slots * h.head_dim;
        for (uint32_t il = 0; il < h.n_layer; ++il) {
            for (uint32_t isv = 0; isv < 2; ++isv) {
                for (uint32_t kvh = 0; kvh < h.n_head_kv; ++kvh) {
                    const size_t base = (((size_t)il * 2 + isv) * h.n_head_kv + kvh) * head_elems_full;
                    if (!in.read(reinterpret_cast<char*>(s->local_kv.data() + base),
                                 (std::streamsize)(used_elems * sizeof(uint16_t)))) {
                        lnr::store_error(err, err_cap, "truncated session local KV"); return LNR_ERR_IO;
                    }
                }
            }
        }
        const size_t global_head_full = (size_t)s->ctx * 80;
        for (uint32_t gi = 0; gi < s->n_global_layers; ++gi) {
            for (uint32_t isv = 0; isv < 2; ++isv) {
                for (uint32_t kvh = 0; kvh < h.n_head_kv; ++kvh) {
                    const size_t base = (((size_t)gi * 2 + isv) * h.n_head_kv + kvh) * global_head_full;
                    if (!in.read(reinterpret_cast<char*>(s->global_kv.data() + base),
                                 (std::streamsize)((size_t)sh.n_past * 80))) {
                        lnr::store_error(err, err_cap, "truncated session global KV"); return LNR_ERR_IO;
                    }
                }
            }
        }
        s->tokens = std::move(new_tokens);
        s->n_past = sh.n_past;
        s->last_logits_count = 0;
        return LNR_OK;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, std::string("snapshot load failed: ") + ex.what());
        return LNR_ERR_IO;
    }
}
