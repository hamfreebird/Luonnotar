#include "engine.hpp"

#include "common.hpp"
#include "gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#endif

#if defined(__F16C__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lnr {
namespace {

std::string layer_tensor(const char* suffix, uint32_t layer, const char* tail = ".weight") {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%u.%s%s", layer, suffix, tail);
    return std::string(buf);
}

inline bool is_local_layer(uint32_t i) {
    // Muse Glimmer 1.5: [local, local, local, global] repeated, global layers are NoPE.
    return (i % 4u) != 3u;
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float half_round(float x) {
#if defined(__F16C__) || defined(_M_AVX2)
    return _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    // Minimal IEEE binary16 round-to-nearest-even fallback.
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if ((bits & 0x7fffffffu) == 0) return std::copysign(0.0f, x);
    if (exp >= 31) {
        uint16_t h = (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
        float out; uint32_t o = (uint32_t)h << 13; std::memcpy(&out, &o, 4); return out;
    }
    uint32_t round = 0xfffu + ((bits >> 13) & 1u);
    if (exp <= 0) {
        if (exp < -10) return std::copysign(0.0f, x);
        mant |= 0x800000u;
        mant = (mant + round) >> (1 - exp + 13);
        float out; uint32_t o = (sign << 16) | mant; std::memcpy(&out, &o, 4); return out;
    }
    mant += round;
    if (mant & 0x800000u) { mant = 0; ++exp; }
    if (exp >= 31) {
        uint16_t h = (uint16_t)(sign | 0x7c00u);
        float out; uint32_t o = (uint32_t)h << 13; std::memcpy(&out, &o, 4); return out;
    }
    // Construct a float value from the rounded half bits for bit-exact consistency.
    uint16_t h = (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
    uint32_t o = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    if (e == 0) { if (m == 0) o = (uint32_t)(h & 0x8000u) << 16; else { int ee=-14; while(!(m&0x400u)){m<<=1;--ee;} m&=0x3ffu; o |= (uint32_t)(ee+127)<<23 | m<<13; } }
    else o |= (e + 112u) << 23 | m << 13;
    float out; std::memcpy(&out, &o, 4); return out;
#endif
}

inline uint16_t float_to_half_bits(float x) {
#if defined(__F16C__) || defined(_M_AVX2)
    return (uint16_t)_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if ((bits & 0x7fffffffu) == 0) return sign;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x800000u) >> (1 - exp + 13);
        return (uint16_t)(sign | mant);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    mant += 0xfffu + ((mant >> 13) & 1u);
    if (mant & 0x800000u) { mant = 0; ++exp; }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
#endif
}

inline float half_bits_to_float(uint16_t h) {
#if defined(__F16C__) || defined(_M_AVX2)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

// Quantize one 128-dim (general: head_dim % 32 == 0) K or V vector to the
// official asymmetric INT4 group-size-32 format used for Muse Glimmer global
// KV layers. Entry layout: codes[head_dim/2], then one fp16 (scale, offset)
// pair per 32-dim group; total 80 bytes for head_dim=128.
inline void quantize_kv_int4(const float* src, uint8_t* entry, uint32_t head_dim) {
    const uint32_t groups = head_dim / 32;
    for (uint32_t g = 0; g < groups; ++g) {
        const float* s = src + g * 32;
        float lo = s[0], hi = s[0];
        for (uint32_t i = 1; i < 32; ++i) { lo = std::min(lo, s[i]); hi = std::max(hi, s[i]); }
        const float span = (hi - lo > 0.0f) ? (hi - lo) : std::fabs(hi);
        const float scale = half_bits_to_float(float_to_half_bits(std::max(span / 15.0f, 5.960464477539063e-8f)));
        const float offset = half_bits_to_float(float_to_half_bits(lo / scale));
        uint16_t sc_bits = float_to_half_bits(scale);
        uint16_t of_bits = float_to_half_bits(offset);
        std::memcpy(entry + head_dim / 2 + g * 4, &sc_bits, 2);
        std::memcpy(entry + head_dim / 2 + g * 4 + 2, &of_bits, 2);
        for (uint32_t i = 0; i < 16; ++i) {
            float q0 = std::nearbyintf(s[2 * i] / scale - offset);
            float q1 = std::nearbyintf(s[2 * i + 1] / scale - offset);
            q0 = std::max(0.0f, std::min(15.0f, q0));
            q1 = std::max(0.0f, std::min(15.0f, q1));
            entry[g * 16 + i] = (uint8_t)((int)q0 | ((int)q1 << 4));
        }
    }
}

inline void dequantize_kv_int4(const uint8_t* entry, float* dst, uint32_t head_dim) {
    const uint32_t groups = head_dim / 32;
    for (uint32_t g = 0; g < groups; ++g) {
        uint16_t sc_bits, of_bits;
        std::memcpy(&sc_bits, entry + head_dim / 2 + g * 4, 2);
        std::memcpy(&of_bits, entry + head_dim / 2 + g * 4 + 2, 2);
        const float scale = half_bits_to_float(sc_bits);
        const float offset = half_bits_to_float(of_bits);
        for (uint32_t i = 0; i < 16; ++i) {
            const uint8_t b = entry[g * 16 + i];
            dst[g * 32 + 2 * i] = ((float)(b & 0x0f) + offset) * scale;
            dst[g * 32 + 2 * i + 1] = ((float)(b >> 4) + offset) * scale;
        }
    }
}

}  // namespace

Engine::~Engine() {
    gpu_destroy(gpu);
    gpu = nullptr;
#ifdef _WIN32
    if (view_base) {
        UnmapViewOfFile(view_base);
        view_base = nullptr;
    }
    if (map_handle) {
        CloseHandle(map_handle);
        map_handle = nullptr;
    }
    if (file_handle) {
        CloseHandle(file_handle);
        file_handle = nullptr;
    }
    data = nullptr;
#else
    if (data) {
        std::free(data);
        data = nullptr;
    }
#endif
}

bool Engine::load(const std::filesystem::path& path, uint32_t threads_in, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { err = "cannot open LNF1 file: " + path.string(); return false; }
    const uint64_t file_size = (uint64_t)in.tellg();
    in.seekg(0, std::ios::beg);
    if (file_size < sizeof(LNFHeader)) { err = "LNF1 file too small"; return false; }
    if (!in.read(reinterpret_cast<char*>(&header), sizeof(header))) { err = "cannot read LNF1 header"; return false; }
    if (header.magic != LNF_MAGIC || header.version != LNF_VERSION) { err = "invalid LNF1 magic/version"; return false; }
    if (header.tensor_count == 0 || header.tensor_count > 100000) { err = "invalid LNF1 tensor count"; return false; }
    const uint64_t want_header = sizeof(LNFHeader) + (uint64_t)header.tensor_count * sizeof(LNFTensorEntry);
    if (header.header_bytes != want_header || header.data_offset < header.header_bytes || header.data_offset > file_size) {
        err = "invalid LNF1 header layout"; return false;
    }
    entries.resize(header.tensor_count);
    if (!in.read(reinterpret_cast<char*>(entries.data()), (std::streamsize)(entries.size() * sizeof(LNFTensorEntry)))) {
        err = "cannot read LNF1 tensor directory"; return false;
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (e.name[LNF_NAME_BYTES - 1] != '\0') { err = "unterminated LNF1 tensor name"; return false; }
        if (e.offset < header.data_offset || e.data_bytes > file_size - e.offset) {
            err = std::string("LNF1 tensor out of file bounds: ") + e.name; return false;
        }
        if (!index.emplace(e.name, i).second) { err = "duplicate LNF1 tensor name"; return false; }
        if (e.storage_type == LNF_TENSOR_Q4_GROUP256) {
            if (e.group_size != LNF_Q4_GROUP || e.cols % LNF_Q4_GROUP != 0 || e.rows == 0) {
                err = std::string("invalid Q4 tensor metadata: ") + e.name; return false;
            }
            const uint64_t groups = e.rows * (e.cols / LNF_Q4_GROUP);
            if (e.codes_bytes != groups * 128 || e.scales_bytes != groups * 4 || e.biases_bytes != groups * 4 ||
                e.data_bytes != e.codes_bytes + e.scales_bytes + e.biases_bytes) {
                err = std::string("invalid Q4 tensor bounds: ") + e.name; return false;
            }
        } else if (e.storage_type == LNF_TENSOR_F32) {
            if (e.data_bytes != e.rows * 4) { err = std::string("invalid F32 tensor bounds: ") + e.name; return false; }
        } else if (e.storage_type == LNF_TENSOR_BF16) {
            if (e.data_bytes != e.rows * 2) { err = std::string("invalid BF16 tensor bounds: ") + e.name; return false; }
        } else {
            err = std::string("unknown LNF1 tensor storage type for ") + e.name; return false;
        }
    }
#ifdef _WIN32
    in.close();
    HANDLE h_file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_file == INVALID_HANDLE_VALUE) { err = "CreateFileW failed for LNF1 weights"; return false; }
    HANDLE h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!h_map) { CloseHandle(h_file); err = "CreateFileMappingW failed for LNF1 weights"; return false; }
    void* base = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(h_map); CloseHandle(h_file);
        err = "MapViewOfFile failed for LNF1 weights"; return false;
    }
    file_handle = h_file;
    map_handle = h_map;
    view_base = base;
    data = reinterpret_cast<uint8_t*>(base) + header.data_offset;
    data_size = (size_t)(file_size - header.data_offset);
#else
    data_size = (size_t)(file_size - header.data_offset);
    data = reinterpret_cast<uint8_t*>(std::malloc(data_size));
    if (!data) { err = "malloc failed for weights"; return false; }
    in.seekg((std::streamoff)header.data_offset, std::ios::beg);
    if (!in) { err = "cannot seek to LNF1 data"; return false; }
    constexpr size_t kChunk = 64u << 20;
    size_t done = 0;
    while (done < data_size) {
        size_t chunk = std::min(kChunk, data_size - done);
        in.read(reinterpret_cast<char*>(data + done), (std::streamsize)chunk);
        if (in.gcount() != (std::streamsize)chunk) { err = "short read loading LNF1 weights"; return false; }
        done += chunk;
    }
#endif
    if (const char* gpu_env = std::getenv("LUONNOTAR_GPU"); !gpu_env || std::atoi(gpu_env) != 0) {
        std::string gpu_err;
        gpu = gpu_create(this, gpu_err);
        if (!gpu) {
            err = gpu_err.empty() ? "GPU backend initialization failed" : gpu_err;
            return false;
        }
    }
    // This 6C/12T Alder Lake host is fastest with 8 workers for the AVX-VNNI
    // memory-bound GEMV (measured 2.89 vs 2.71 tok/s at 12 threads CPU-only).
    threads = threads_in ? threads_in : std::min<uint32_t>(std::thread::hardware_concurrency(), 8u);
    if (threads == 0) threads = 1;
    if (const char* v = std::getenv("LNR_DEBUG_ROPE")) debug_rope = (uint32_t)std::atoi(v);
    if (const char* v = std::getenv("LNR_DEBUG_GATE")) debug_gate = (uint32_t)std::atoi(v);
    if (const char* v = std::getenv("LNR_DEBUG_FFN")) debug_ffn = (uint32_t)std::atoi(v);
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads((int)threads);
#endif
    return true;
}

QuantTensor Engine::get_quant(const std::string& name) const {
    auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("missing tensor: " + name);
    const auto& e = entries[it->second];
    if (e.storage_type != LNF_TENSOR_Q4_GROUP256) throw std::runtime_error("tensor is not Q4: " + name);
    const uint8_t* base = data + (e.offset - header.data_offset);
    QuantTensor t;
    t.codes = base;
    t.scales = reinterpret_cast<const float*>(base + e.codes_bytes);
    t.biases = reinterpret_cast<const float*>(base + e.codes_bytes + e.scales_bytes);
    t.rows = e.rows;
    t.cols = (uint32_t)e.cols;
    t.groups = (uint32_t)(e.cols / LNF_Q4_GROUP);
    t.index = (uint32_t)it->second;
    return t;
}

const float* Engine::get_f32(const std::string& name, uint64_t* count_out) const {
    auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("missing tensor: " + name);
    const auto& e = entries[it->second];
    if (e.storage_type != LNF_TENSOR_F32) throw std::runtime_error("tensor is not F32: " + name);
    if (count_out) *count_out = e.rows;
    return reinterpret_cast<const float*>(data + (e.offset - header.data_offset));
}

bool Engine::embedding_row(uint32_t token, std::vector<float>& out, std::string& err) const {
    try {
        const QuantTensor emb = get_quant("token_embd.weight");
        if (token >= emb.rows || emb.cols != header.n_embd) {
            err = "embedding token or shape mismatch";
            return false;
        }
        const uint32_t n_embd = header.n_embd;
        out.resize(n_embd);
        const uint8_t* ec = emb.codes + (uint64_t)token * (n_embd / 2);
        const float* es = emb.scales + (uint64_t)token * emb.groups;
        const float* eb = emb.biases + (uint64_t)token * emb.groups;
        for (uint32_t g = 0; g < emb.groups; ++g) {
            const uint8_t* gc = ec + (uint64_t)g * 128;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint8_t* pc = gc + c * 32;
                for (uint32_t l = 0; l < 32; ++l) {
                    out[g * 256 + c * 64 + l] = es[g] * (float)(pc[l] & 0x0fu) + eb[g];
                    out[g * 256 + c * 64 + 32 + l] = es[g] * (float)(pc[l] >> 4) + eb[g];
                }
            }
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

std::string Engine::info_json() const {
    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "{\"version\":\"%s\",\"n_layer\":%u,\"n_embd\":%u,\"n_ffn\":%u,\"n_head\":%u,"
        "\"n_head_kv\":%u,\"head_dim\":%u,\"n_vocab\":%u,\"n_swa\":%u,\"ctx_train\":%u,"
        "\"threads\":%u,\"weights_bytes\":%llu,\"tensors\":%u,\"gpu\":\"%s\"}",
        "0.1.0-s1", header.n_layer, header.n_embd, header.n_ffn, header.n_head, header.n_head_kv,
        header.head_dim, header.n_vocab, header.n_swa, header.n_ctx_train, threads,
        (unsigned long long)data_size, header.tensor_count, gpu_desc.c_str());
    return std::string(buf);
}

bool Session::init(Engine* e, uint32_t ctx_size, std::string& err) {
    engine = e;
    ctx = ctx_size;
    const auto& h = e->header;
    if (ctx < 2) { err = "context size must be at least 2"; return false; }
    if (h.head_dim % 32 != 0 || h.head_dim > 256) {
        err = "hybrid KV requires head_dim divisible by 32 and <= 256";
        return false;
    }
    // The logical sliding window remains n_swa. Keep an extra prefill chunk
    // worth of slots so a batched chunk can store all its K/V before the
    // GPU attention launch without overwriting a key still visible to an
    // earlier query in the same chunk.
    ring = std::min<uint32_t>(ctx, h.n_swa + 256u);
    if (ring == 0) { err = "sliding window size must be non-zero"; return false; }
    n_global_layers = 0;
    for (uint32_t il = 0; il < h.n_layer; ++il) if ((il % 4u) == 3u) ++n_global_layers;
    const uint64_t local_elems = (uint64_t)h.n_layer * 2ull * h.n_head_kv * ring * h.head_dim;
    const uint64_t global_bytes = (uint64_t)n_global_layers * 2ull * h.n_head_kv * ctx * 80ull;
    if (local_elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t) ||
        global_bytes > std::numeric_limits<size_t>::max()) {
        err = "context size is too large for hybrid KV allocation";
        return false;
    }
    const uint32_t pair_count = h.head_dim / 2;
    try {
        local_kv.resize((size_t)local_elems);
        global_kv.resize((size_t)global_bytes);
        hidden.resize(h.n_embd); residual.resize(h.n_embd); norm.resize(h.n_embd); tmp.resize(h.n_embd);
        q.resize(h.n_head * h.head_dim); k.resize(h.n_head_kv * h.head_dim);
        v.resize(h.n_head_kv * h.head_dim); gate.resize(h.n_head * h.head_dim);
        attn.resize(h.n_head * h.head_dim);
        ffn_gate.resize(h.n_ffn); ffn_up.resize(h.n_ffn); ffn_act.resize(h.n_ffn); ffn_down.resize(h.n_ffn);
        logits.resize(h.n_vocab);
        cos_tab.resize(pair_count); sin_tab.resize(pair_count); inv_freq.resize(pair_count);
        head_tmp.resize(std::max(h.head_dim, h.n_embd));
        qx.resize(std::max(h.n_embd, h.n_ffn));
        xsum.resize(std::max(h.n_embd, h.n_ffn) / 256 + 1);
    } catch (const std::bad_alloc&) {
        err = "out of memory allocating session buffers/KV";
        return false;
    }
    for (uint32_t i = 0; i < pair_count; ++i) {
        const float exponent = -2.0f * (float)i / (float)h.head_dim;
        inv_freq[i] = std::pow(h.rope_theta, exponent);
    }
    tokens.clear();
    n_past = 0;
    last_logits_count = 0;
    total_prompt_tokens = total_decode_tokens = 0;
    total_prompt_seconds = total_decode_seconds = last_eval_seconds = 0.0;
    return true;
}

void Session::reset() {
    n_past = 0;
    tokens.clear();
    last_logits_count = 0;
}

bool Session::rewind(uint32_t keep) {
    if (keep > n_past) return false;
    n_past = keep;
    tokens.resize(keep);
    return true;
}

void Session::rmsnorm(const float* x, const float* weight, uint32_t n, float eps, float* y) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += (double)x[i] * (double)x[i];
    const float inv = 1.0f / std::sqrt((float)(sum / (double)n) + eps);
    if (weight) {
        for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * weight[i];
    } else {
        for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

void Session::quantize_input(const float* x, uint32_t n) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    float scale = half_round(std::max(amax / 127.0f, 1.0f / 16777216.0f));
    if (!(scale > 0.0f)) scale = 1.0f / 16777216.0f;
    act_scale = scale;
    const uint32_t groups = n / 256;
    for (uint32_t g = 0; g < groups; ++g) {
        int32_t sum = 0;
        const uint32_t base = g * 256;
        for (uint32_t i = 0; i < 256; ++i) {
            float v = std::nearbyintf(x[base + i] / scale);
            v = std::max(-127.0f, std::min(127.0f, v));
            int8_t q = (int8_t)(int)v;
            qx[base + i] = q;
            sum += q;
        }
        xsum[g] = sum;
    }
}

void Session::linear_w4a8(const QuantTensor& w, const float* x, float* y) {
    if (w.cols != (uint32_t)(w.groups * 256)) throw std::runtime_error("bad linear tensor groups");
    quantize_input(x, w.cols);
    const float scale_x = act_scale;
    const uint64_t rows = w.rows;
    const uint32_t cols = w.cols;
    const uint32_t groups = w.groups;
    const int nthreads = (int)engine->threads;
    const uint8_t* codes = w.codes;
    const float* scales = w.scales;
    const float* biases = w.biases;
    const int8_t* qxv = qx.data();
    const int32_t* xsumv = xsum.data();
    const uint64_t row_code_bytes = cols / 2;
    uint8_t weight_mask = 0xFF;
    if (const char* mv = std::getenv("LUONNOTAR_WEIGHT_MASK")) {
        long m = std::atol(mv);
        if (m > 0 && m <= 255) weight_mask = (uint8_t)m;
    }
    uint8_t weight_or = 0;
    if (const char* ov = std::getenv("LUONNOTAR_WEIGHT_OR")) {
        long m = std::atol(ov);
        if (m > 0 && m <= 255) weight_or = (uint8_t)m;
    }
    if (std::getenv("LUONNOTAR_MASK_FFN_ONLY")) {
        const bool is_ffn = w.index < engine->entries.size() &&
            std::strstr(engine->entries[w.index].name, ".ffn_") != nullptr;
        if (!is_ffn) {
            weight_mask = 0xFF;
            weight_or = 0;
        }
    }
    if (const char* ml = std::getenv("LUONNOTAR_WEIGHT_MASK_LAYERS")) {
        bool in_list = false;
        unsigned int layer = 0;
        if (w.index < engine->entries.size() &&
            std::sscanf(engine->entries[w.index].name, "blk.%u.", &layer) == 1) {
            const char* p = ml;
            while (*p) {
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
                if (!*p) break;
                char* end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) break;
                if (v >= 0 && (unsigned long)v == layer) in_list = true;
                p = end;
            }
        }
        if (!in_list) {
            weight_mask = 0xFF;
            weight_or = 0;
        }
    }
    auto cpu_row = [&](uint64_t r) -> float {
        const uint8_t* row_codes = codes + r * row_code_bytes;
        const float* row_scales = scales + r * groups;
        const float* row_biases = biases + r * groups;
        float acc = 0.0f;
#if defined(__AVXVNNI__) && (defined(__x86_64__) || defined(_M_X64))
        const __m256i mask0f = _mm256_set1_epi8(0x0f);
        for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t* gc = row_codes + (uint64_t)g * 128;
            const int8_t* gx = qxv + (uint64_t)g * 256;
            __m256i prod = _mm256_setzero_si256();
            for (uint32_t c = 0; c < 4; ++c) {
                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gc + c * 32));
                if (weight_mask != 0xFF)
                    packed = _mm256_and_si256(packed, _mm256_set1_epi8((char)weight_mask));
                if (weight_or)
                    packed = _mm256_or_si256(packed, _mm256_set1_epi8((char)weight_or));
                const __m256i lo = _mm256_and_si256(packed, mask0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64));
                const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64 + 32));
                prod = _mm256_dpbusd_epi32(prod, lo, xlo);
                prod = _mm256_dpbusd_epi32(prod, hi, xhi);
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            const int32_t dot = _mm_cvtsi128_si32(s);
            acc += row_scales[g] * (float)dot + row_biases[g] * (float)xsumv[g];
        }
#else
        for (uint32_t g = 0; g < groups; ++g) {
            int32_t dot = 0;
            const uint8_t* gc = row_codes + (uint64_t)g * 128;
            const int8_t* gx = qxv + (uint64_t)g * 256;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint8_t* pc = gc + c * 32;
                const int8_t* px = gx + c * 64;
                for (uint32_t l = 0; l < 32; ++l) {
                    dot += (int32_t)(pc[l] & 0x0fu) * (int32_t)px[l];
                    dot += (int32_t)(pc[l] >> 4) * (int32_t)px[l + 32];
                }
            }
            acc += row_scales[g] * (float)dot + row_biases[g] * (float)xsumv[g];
        }
#endif
        return scale_x * acc;
    };
    uint32_t gpu_rows = 0;
    static int gpu_debug_calls = 0;
    int debug_call = -1;
    float debug_ref[4] = {0, 0, 0, 0};
    if (engine->gpu && std::getenv("LNR_GPU_DEBUG")) {
        debug_call = gpu_debug_calls++;
        if (debug_call < 6) {
            const uint32_t nref = (uint32_t)std::min<uint64_t>(4, rows);
            for (uint32_t r = 0; r < nref; ++r) debug_ref[r] = cpu_row(r);
        }
    }
    if (engine->gpu) {
        gpu_rows = gpu_linear_begin(engine->gpu, w, qxv, xsumv, scale_x, y);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int64_t r = (int64_t)gpu_rows; r < (int64_t)rows; ++r) {
        y[r] = cpu_row((uint64_t)r);
    }
    if (engine->gpu && gpu_rows) {
        gpu_linear_end(engine->gpu, gpu_rows, y);
        if (debug_call >= 0 && debug_call < 6) {
            const uint32_t nref = (uint32_t)std::min<uint64_t>(4, rows);
            std::fprintf(stderr, "[gpu-debug] call=%d tensor=%u rows=%llu gpu_rows=%u scale_x=%g xsum0=%d ref0=%g out0=%g out1=%g ref1=%g\n",
                         debug_call, w.index, (unsigned long long)rows, gpu_rows, (double)scale_x,
                         xsumv[0], (double)debug_ref[0], (double)y[0], (double)y[1], (double)debug_ref[1]);
        }
    }
}

void Session::linear_w4a8_groups(const QuantTensor& w, const float* x,
                                 const uint32_t* gids, uint32_t ngid, float* y) {
    if (w.cols != w.groups * 256 || !gids || !ngid) {
        throw std::runtime_error("bad sparse-group linear arguments");
    }
    quantize_input(x, w.cols);
    const float scale_x = act_scale;
    const uint64_t rows = w.rows;
    const uint32_t cols = w.cols;
    const uint32_t groups = w.groups;
    const int nthreads = (int)engine->threads;
    const uint8_t* codes = w.codes;
    const float* scales = w.scales;
    const float* biases = w.biases;
    const int8_t* qxv = qx.data();
    const int32_t* xsumv = xsum.data();
    const uint64_t row_code_bytes = cols / 2;
    auto cpu_row = [&](uint64_t r) -> float {
        const uint8_t* row_codes = codes + r * row_code_bytes;
        const float* row_scales = scales + r * groups;
        const float* row_biases = biases + r * groups;
        float acc = 0.0f;
#if defined(__AVXVNNI__) && (defined(__x86_64__) || defined(_M_X64))
        const __m256i mask0f = _mm256_set1_epi8(0x0f);
        for (uint32_t j = 0; j < ngid; ++j) {
            const uint32_t g = gids[j];
            const uint8_t* gc = row_codes + (uint64_t)g * 128;
            const int8_t* gx = qxv + (uint64_t)g * 256;
            __m256i prod = _mm256_setzero_si256();
            for (uint32_t c = 0; c < 4; ++c) {
                const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gc + c * 32));
                const __m256i lo = _mm256_and_si256(packed, mask0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64));
                const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64 + 32));
                prod = _mm256_dpbusd_epi32(prod, lo, xlo);
                prod = _mm256_dpbusd_epi32(prod, hi, xhi);
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            const int32_t dot = _mm_cvtsi128_si32(s);
            acc += row_scales[g] * (float)dot + row_biases[g] * (float)xsumv[g];
        }
#else
        for (uint32_t j = 0; j < ngid; ++j) {
            const uint32_t g = gids[j];
            int32_t dot = 0;
            const uint8_t* gc = row_codes + (uint64_t)g * 128;
            const int8_t* gx = qxv + (uint64_t)g * 256;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint8_t* pc = gc + c * 32;
                const int8_t* px = gx + c * 64;
                for (uint32_t l = 0; l < 32; ++l) {
                    dot += (int32_t)(pc[l] & 0x0fu) * (int32_t)px[l];
                    dot += (int32_t)(pc[l] >> 4) * (int32_t)px[l + 32];
                }
            }
            acc += row_scales[g] * (float)dot + row_biases[g] * (float)xsumv[g];
        }
#endif
        return scale_x * acc;
    };
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int64_t r = 0; r < (int64_t)rows; ++r) y[r] = cpu_row((uint64_t)r);
}

void Session::linear_w4a8_batch(const QuantTensor& w, const float* x, uint32_t T, float* y) {
    if (w.cols != w.groups * 256) throw std::runtime_error("bad batch linear tensor groups");
    if (T == 0) return;
    const uint32_t cols = w.cols;
    const uint32_t rows = (uint32_t)w.rows;
    const uint32_t groups = w.groups;
    const uint32_t TP = (T + 3u) & ~3u;
    // Reuse the activation scratch per calling thread. This function is
    // invoked hundreds of times per verified block; avoiding a heap
    // allocation on every small linear call matters for short-chat latency.
    static thread_local std::vector<int8_t> bqx;
    static thread_local std::vector<int32_t> bxsum;
    static thread_local std::vector<float> bscale;
    bqx.resize((size_t)TP * cols);
    bxsum.resize((size_t)TP * groups);
    bscale.resize(TP);
    for (uint32_t t = 0; t < TP; ++t) {
        if (t >= T) {
            std::memset(bqx.data() + (size_t)t * cols, 0, cols);
            std::memset(bxsum.data() + (size_t)t * groups, 0, (size_t)groups * 4);
            bscale[t] = 0.0f;
            continue;
        }
        const float* row = x + (size_t)t * cols;
        float amax = 0.0f;
        for (uint32_t i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(row[i]));
        float scale = half_round(std::max(amax / 127.0f, 1.0f / 16777216.0f));
        if (!(scale > 0.0f)) scale = 1.0f / 16777216.0f;
        bscale[t] = scale;
        for (uint32_t g = 0; g < groups; ++g) {
            int32_t sum = 0;
            const uint32_t base = g * 256;
            for (uint32_t i = 0; i < 256; ++i) {
                float v = std::nearbyintf(row[base + i] / scale);
                v = std::max(-127.0f, std::min(127.0f, v));
                const int8_t q = (int8_t)(int)v;
                bqx[(size_t)t * cols + base + i] = q;
                sum += q;
            }
            bxsum[(size_t)t * groups + g] = sum;
        }
    }
    const uint8_t* codes = w.codes;
    const float* scales = w.scales;
    const float* biases = w.biases;
    const uint32_t row_code_bytes = cols / 2;
    int nthreads = (int)std::min<uint32_t>(std::max<uint32_t>(1, std::thread::hardware_concurrency()), 8);
    if (const char* bt = std::getenv("LUONNOTAR_BATCH_THREADS")) {
        nthreads = std::max(1, std::min(64, std::atoi(bt)));
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int64_t rr = 0; rr < (int64_t)rows; ++rr) {
        const uint64_t r = (uint64_t)rr;
        const uint8_t* rc = codes + r * row_code_bytes;
        const float* rs = scales + r * groups;
        const float* rb = biases + r * groups;
        for (uint32_t t0 = 0; t0 < T; t0 += 16) {
            const uint32_t tb = std::min<uint32_t>(16, T - t0);
            float acc[16] = {0};
#if defined(__AVXVNNI__) && (defined(__x86_64__) || defined(_M_X64))
            const __m256i mask0f = _mm256_set1_epi8(0x0f);
            for (uint32_t g = 0; g < groups; ++g) {
                const uint8_t* gc = rc + (uint64_t)g * 128;
                __m256i lo[4], hi[4];
                for (uint32_t c = 0; c < 4; ++c) {
                    const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gc + c * 32));
                    lo[c] = _mm256_and_si256(packed, mask0f);
                    hi[c] = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                }
                const float sc = rs[g];
                const float bi = rb[g];
                for (uint32_t tt = 0; tt < tb; ++tt) {
                    const int8_t* gx = bqx.data() + (size_t)(t0 + tt) * cols + (size_t)g * 256;
                    __m256i prod = _mm256_setzero_si256();
                    for (uint32_t c = 0; c < 4; ++c) {
                        const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64));
                        const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64 + 32));
                        prod = _mm256_dpbusd_epi32(prod, lo[c], xlo);
                        prod = _mm256_dpbusd_epi32(prod, hi[c], xhi);
                    }
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
                    s = _mm_hadd_epi32(s, s);
                    s = _mm_hadd_epi32(s, s);
                    const int32_t dot = _mm_cvtsi128_si32(s);
                    acc[tt] += sc * (float)dot + bi * (float)bxsum[(size_t)(t0 + tt) * groups + g];
                }
            }
#else
            for (uint32_t g = 0; g < groups; ++g) {
                const uint8_t* gc = rc + (uint64_t)g * 128;
                const float sc = rs[g];
                const float bi = rb[g];
                for (uint32_t tt = 0; tt < tb; ++tt) {
                    const int8_t* gx = bqx.data() + (size_t)(t0 + tt) * cols + (size_t)g * 256;
                    int32_t dot = 0;
                    for (uint32_t c = 0; c < 4; ++c) {
                        for (uint32_t l = 0; l < 32; ++l) {
                            dot += (int32_t)(gc[c * 32 + l] & 0x0fu) * (int32_t)gx[c * 64 + l];
                            dot += (int32_t)(gc[c * 32 + l] >> 4) * (int32_t)gx[c * 64 + 32 + l];
                        }
                    }
                    acc[tt] += sc * (float)dot + bi * (float)bxsum[(size_t)(t0 + tt) * groups + g];
                }
            }
#endif
            for (uint32_t tt = 0; tt < tb; ++tt)
                y[(size_t)(t0 + tt) * rows + r] = bscale[t0 + tt] * acc[tt];
        }
    }
}

void Session::linear_w4a8_batch_fast(const QuantTensor& w, const float* x, uint32_t T, float* y) {
#if !defined(__AVXVNNI__) || (!defined(__x86_64__) && !defined(_M_X64))
    linear_w4a8_batch(w, x, T, y);
    return;
#else
    if (w.cols != w.groups * 256) throw std::runtime_error("bad batch linear tensor groups");
    if (T == 0) return;
    const uint32_t cols = w.cols, rows = (uint32_t)w.rows, groups = w.groups;
    if ((rows & 1u) != 0) { linear_w4a8_batch(w, x, T, y); return; }
    const uint32_t TP = (T + 3u) & ~3u;
    std::vector<int8_t> bqx((size_t)TP * cols);
    std::vector<int32_t> bxsum((size_t)TP * groups);
    std::vector<float> bscale(TP, 0.0f);
    for (uint32_t t = 0; t < TP; ++t) {
        if (t >= T) {
            std::memset(bqx.data() + (size_t)t * cols, 0, cols);
            std::memset(bxsum.data() + (size_t)t * groups, 0, (size_t)groups * 4);
            continue;
        }
        const float* row = x + (size_t)t * cols;
        float amax = 0.0f;
        for (uint32_t i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(row[i]));
        float scale = half_round(std::max(amax / 127.0f, 1.0f / 16777216.0f));
        if (!(scale > 0.0f)) scale = 1.0f / 16777216.0f;
        bscale[t] = scale;
        for (uint32_t g = 0; g < groups; ++g) {
            int32_t sum = 0;
            for (uint32_t i = 0; i < 256; ++i) {
                float v = std::nearbyintf(row[g * 256 + i] / scale);
                v = std::max(-127.0f, std::min(127.0f, v));
                const int8_t q = (int8_t)(int)v;
                bqx[(size_t)t * cols + g * 256 + i] = q;
                sum += q;
            }
            bxsum[(size_t)t * groups + g] = sum;
        }
    }
    const uint8_t* codes = w.codes;
    const float* scales = w.scales;
    const float* biases = w.biases;
    const uint32_t row_code_bytes = cols / 2;
    int nthreads = (int)std::min<uint32_t>(std::max<uint32_t>(1, std::thread::hardware_concurrency()), 10);
    if (const char* bt = std::getenv("LUONNOTAR_BATCH_THREADS")) {
        nthreads = std::max(1, std::min(64, std::atoi(bt)));
    }
    constexpr int kTB = 4;
    auto hsum_f = [](__m256 v) -> float {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
    for (int64_t r0 = 0; r0 < (int64_t)rows; r0 += 2) {
        const uint64_t rr0 = (uint64_t)r0, rr1 = (uint64_t)r0 + 1;
        const uint8_t* rc0 = codes + rr0 * row_code_bytes;
        const uint8_t* rc1 = codes + rr1 * row_code_bytes;
        const float* rs0 = scales + rr0 * groups;
        const float* rs1 = scales + rr1 * groups;
        const float* rb0 = biases + rr0 * groups;
        const float* rb1 = biases + rr1 * groups;
        for (uint32_t t0 = 0; t0 < T; t0 += kTB) {
            const uint32_t tb = std::min<uint32_t>(kTB, T - t0);
            __m256 vacc0[kTB], vacc1[kTB];
            float bias0[kTB] = {0}, bias1[kTB] = {0};
#pragma unroll
            for (int tt = 0; tt < kTB; ++tt) {
                vacc0[tt] = _mm256_setzero_ps();
                vacc1[tt] = _mm256_setzero_ps();
            }
            const __m256i mask0f = _mm256_set1_epi8(0x0f);
            for (uint32_t g = 0; g < groups; ++g) {
                __m256i p0[kTB], p1[kTB];
#pragma unroll
                for (int tt = 0; tt < kTB; ++tt) { p0[tt] = _mm256_setzero_si256(); p1[tt] = _mm256_setzero_si256(); }
                for (uint32_t c = 0; c < 4; ++c) {
                    const __m256i pk0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rc0 + (size_t)g * 128 + c * 32));
                    const __m256i pk1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rc1 + (size_t)g * 128 + c * 32));
                    if (g + 1 < groups) {
                        _mm_prefetch(reinterpret_cast<const char*>(rc0 + (size_t)(g + 1) * 128 + c * 32), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rc1 + (size_t)(g + 1) * 128 + c * 32), _MM_HINT_T0);
                    }
                    const __m256i lo0 = _mm256_and_si256(pk0, mask0f), lo1 = _mm256_and_si256(pk1, mask0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0f);
                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0f);
#pragma unroll
                    for (int tt = 0; tt < kTB; ++tt) {
                        const int8_t* gx = bqx.data() + (size_t)(t0 + tt) * cols + (size_t)g * 256;
                        const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64));
                        const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gx + c * 64 + 32));
                        p0[tt] = _mm256_dpbusd_epi32(p0[tt], lo0, xlo);
                        p0[tt] = _mm256_dpbusd_epi32(p0[tt], hi0, xhi);
                        p1[tt] = _mm256_dpbusd_epi32(p1[tt], lo1, xlo);
                        p1[tt] = _mm256_dpbusd_epi32(p1[tt], hi1, xhi);
                    }
                }
#pragma unroll
                for (int tt = 0; tt < kTB; ++tt) {
                    const float xs = (float)bxsum[(size_t)(t0 + tt) * groups + g];
                    vacc0[tt] = _mm256_fmadd_ps(_mm256_set1_ps(rs0[g]), _mm256_cvtepi32_ps(p0[tt]), vacc0[tt]);
                    vacc1[tt] = _mm256_fmadd_ps(_mm256_set1_ps(rs1[g]), _mm256_cvtepi32_ps(p1[tt]), vacc1[tt]);
                    bias0[tt] += rb0[g] * xs;
                    bias1[tt] += rb1[g] * xs;
                }
            }
            for (uint32_t tt = 0; tt < tb; ++tt) {
                const float sc = bscale[t0 + tt];
                y[(size_t)(t0 + tt) * rows + rr0] = sc * (hsum_f(vacc0[tt]) + bias0[tt]);
                y[(size_t)(t0 + tt) * rows + rr1] = sc * (hsum_f(vacc1[tt]) + bias1[tt]);
            }
        }
    }
#endif
}

void Session::apply_qknorm(float* x, uint32_t n_heads, const float* weight, uint32_t head_dim) {
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* xh = x + (uint64_t)h * head_dim;
        rmsnorm(xh, weight, head_dim, engine->header.rms_eps, tmp.data());
        std::memcpy(xh, tmp.data(), (size_t)head_dim * sizeof(float));
    }
}

void Session::apply_rope(float* x, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t half = head_dim / 2;
    if (engine->debug_rope == 2) return;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* xh = x + (uint64_t)h * head_dim;
        if (engine->debug_rope == 1) {
            for (uint32_t i = 0; i < half; ++i) {
                const float a = xh[2 * i];
                const float b = xh[2 * i + 1];
                const float c = cos_tab[i];
                const float s = sin_tab[i];
                xh[2 * i] = a * c - b * s;
                xh[2 * i + 1] = b * c + a * s;
            }
        } else {
            for (uint32_t i = 0; i < half; ++i) {
                const float a = xh[i];
                const float b = xh[i + half];
                const float c = cos_tab[i];
                const float s = sin_tab[i];
                xh[i] = a * c - b * s;
                xh[i + half] = b * c + a * s;
            }
        }
    }
}

bool Session::eval_one(uint32_t token, bool compute_logits, std::string& err,
                       std::vector<float>* capture, const float* embed_override) {
    Engine& e = *engine;
    const auto& h = e.header;
    if (token >= h.n_vocab) { err = "token id out of vocabulary"; return false; }
    const uint32_t pos = n_past;
    const uint32_t n_embd = h.n_embd;
    const uint32_t n_ffn = h.n_ffn;
    const uint32_t n_head = h.n_head;
    const uint32_t n_kv = h.n_head_kv;
    const uint32_t head_dim = h.head_dim;
    const uint32_t nd = n_head * head_dim;
    const uint32_t kv_dim = n_kv * head_dim;
    const uint32_t gqa = n_head / n_kv;

    try {
        if (embed_override) {
            std::memcpy(hidden.data(), embed_override, (size_t)n_embd * sizeof(float));
        } else {
            const QuantTensor emb = e.get_quant("token_embd.weight");
            if (emb.rows <= token || emb.cols != n_embd) { err = "embedding shape mismatch"; return false; }
            const uint8_t* emb_codes = emb.codes + (uint64_t)token * (n_embd / 2);
            const float* emb_scales = emb.scales + (uint64_t)token * emb.groups;
            const float* emb_biases = emb.biases + (uint64_t)token * emb.groups;
            for (uint32_t g = 0; g < emb.groups; ++g) {
                const uint8_t* gc = emb_codes + (uint64_t)g * 128;
                const uint32_t base = g * 256;
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint8_t* pc = gc + c * 32;
                    for (uint32_t l = 0; l < 32; ++l) {
                        hidden[base + c * 64 + l] = emb_scales[g] * (float)(pc[l] & 0x0fu) + emb_biases[g];
                        hidden[base + c * 64 + 32 + l] = emb_scales[g] * (float)(pc[l] >> 4) + emb_biases[g];
                    }
                }
            }
        }
        // One weightless RMSNorm directly after token embeddings.
        rmsnorm(hidden.data(), nullptr, n_embd, h.rms_eps, norm.data());
        std::memcpy(hidden.data(), norm.data(), (size_t)n_embd * sizeof(float));

        for (uint32_t i = 0; i < head_dim / 2; ++i) {
            const float angle = (float)pos * inv_freq[i];
            cos_tab[i] = std::cos(angle);
            sin_tab[i] = std::sin(angle);
        }

        const uint32_t window_start = (pos + 1 > h.n_swa) ? (pos + 1 - h.n_swa) : 0u;
        const float attn_scale = 1.0f / std::sqrt((float)head_dim);
        uint32_t layer_limit = h.n_layer;
        if (const char* lv = std::getenv("LUONNOTAR_LAYER_LIMIT")) {
            long n = std::atol(lv);
            if (n > 0 && n < (long)layer_limit) layer_limit = (uint32_t)n;
        }
        uint32_t ffn_keep_rows = n_ffn;
        if (const char* fv = std::getenv("LUONNOTAR_FFN_KEEP_ROWS")) {
            long n = std::atol(fv);
            if (n > 0) ffn_keep_rows = (uint32_t)std::min<long>((long)n_ffn, n);
            ffn_keep_rows = ffn_keep_rows / 256u * 256u;
            if (ffn_keep_rows < 256u) ffn_keep_rows = 256u;
        }
        float ffn_output_scale = 1.0f;
        if (const char* fs = std::getenv("LUONNOTAR_FFN_OUTPUT_SCALE")) {
            float v = std::strtof(fs, nullptr);
            if (v > 0.0f) ffn_output_scale = v;
        }
        uint32_t dynamic_ffn_groups = 0;
        if (const char* dg = std::getenv("LUONNOTAR_FFN_DYNAMIC_GROUPS")) {
            long n = std::atol(dg);
            if (n > 0) dynamic_ffn_groups = (uint32_t)n;
        }
        for (uint32_t il = 0; il < layer_limit; ++il) {
            if (approx_layer_skipped(il)) continue;
            const bool is_local = is_local_layer(il);
            const std::string attn_norm_name = layer_tensor("attn_norm", il);
            const std::string attn_q_name = layer_tensor("attn_q", il);
            const std::string attn_k_name = layer_tensor("attn_k", il);
            const std::string attn_v_name = layer_tensor("attn_v", il);
            const std::string attn_gate_name = layer_tensor("attn_gate", il);
            const std::string attn_qn_name = layer_tensor("attn_q_norm", il);
            const std::string attn_kn_name = layer_tensor("attn_k_norm", il);
            const std::string attn_o_name = layer_tensor("attn_output", il);
            const std::string post_attn_name = layer_tensor("post_attention_norm", il);
            const std::string ffn_norm_name = layer_tensor("ffn_norm", il);
            const std::string ffn_gate_name = layer_tensor("ffn_gate", il);
            const std::string ffn_up_name = layer_tensor("ffn_up", il);
            const std::string ffn_down_name = layer_tensor("ffn_down", il);
            const std::string post_ffw_name = layer_tensor("post_ffw_norm", il);

            const float* attn_norm_w = e.get_f32(attn_norm_name);
            const float* q_norm_w = e.get_f32(attn_qn_name);
            const float* k_norm_w = e.get_f32(attn_kn_name);
            const float* post_attn_w = e.get_f32(post_attn_name);
            const float* ffn_norm_w = e.get_f32(ffn_norm_name);
            const float* post_ffw_w = e.get_f32(post_ffw_name);
            const QuantTensor wq = e.get_quant(attn_q_name);
            const QuantTensor wk = e.get_quant(attn_k_name);
            const QuantTensor wv = e.get_quant(attn_v_name);
            const QuantTensor wg = e.get_quant(attn_gate_name);
            const QuantTensor wo = e.get_quant(attn_o_name);
            const QuantTensor wfg = e.get_quant(ffn_gate_name);
            const QuantTensor wfu = e.get_quant(ffn_up_name);
            const QuantTensor wfd = e.get_quant(ffn_down_name);
            if (wq.rows != nd || wk.rows != kv_dim || wv.rows != kv_dim || wg.rows != nd ||
                wo.rows != n_embd || wfg.rows != n_ffn || wfu.rows != n_ffn || wfd.rows != n_embd) {
                err = "layer tensor shape mismatch at layer " + std::to_string(il);
                return false;
            }
            std::memcpy(residual.data(), hidden.data(), (size_t)n_embd * sizeof(float));
            rmsnorm(hidden.data(), attn_norm_w, n_embd, h.rms_eps, norm.data());
            linear_w4a8(wq, norm.data(), q.data());
            linear_w4a8(wk, norm.data(), k.data());
            linear_w4a8(wv, norm.data(), v.data());
            linear_w4a8(wg, e.debug_gate ? residual.data() : norm.data(), gate.data());
            apply_qknorm(q.data(), n_head, q_norm_w, head_dim);
            apply_qknorm(k.data(), n_kv, k_norm_w, head_dim);
            if (is_local) {
                apply_rope(q.data(), n_head, head_dim);
                apply_rope(k.data(), n_kv, head_dim);
            }

            if (is_local) {
                const uint32_t slot = pos % ring;
                for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                    uint16_t* kp = local_kv.data() +
                        ((((size_t)il * 2 + 0) * n_kv + kvh) * ring + slot) * head_dim;
                    uint16_t* vp = local_kv.data() +
                        ((((size_t)il * 2 + 1) * n_kv + kvh) * ring + slot) * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        kp[d] = float_to_half_bits(k[kvh * head_dim + d]);
                        vp[d] = float_to_half_bits(v[kvh * head_dim + d]);
                    }
                }
            } else {
                const uint32_t gidx = il / 4;
                for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                    uint8_t* ke = global_kv.data() +
                        ((((size_t)gidx * 2 + 0) * n_kv + kvh) * ctx + pos) * 80;
                    uint8_t* ve = global_kv.data() +
                        ((((size_t)gidx * 2 + 1) * n_kv + kvh) * ctx + pos) * 80;
                    quantize_kv_int4(k.data() + kvh * head_dim, ke, head_dim);
                    quantize_kv_int4(v.data() + kvh * head_dim, ve, head_dim);
                }
            }

            bool gpu_attn_ok = false;
            const char* gpu_attn_env = std::getenv("LUONNOTAR_GPU_ATTENTION");
            if ((!gpu_attn_env || std::atoi(gpu_attn_env) != 0) && e.gpu &&
                gpu_attention_available(e.gpu) && head_dim == 128) {
                if (is_local) {
                    const uint16_t* layer_local = local_kv.data() +
                        (size_t)il * 2 * n_kv * ring * head_dim;
                    gpu_attn_ok = gpu_attention(e.gpu, true, 1, pos, n_head, n_kv, gqa,
                                                ring, h.n_swa, ctx, q.data(), layer_local,
                                                nullptr, attn.data());
                } else {
                    const uint8_t* layer_global = global_kv.data() +
                        (size_t)(il / 4) * 2 * n_kv * ctx * 80;
                    gpu_attn_ok = gpu_attention(e.gpu, false, 1, pos, n_head, n_kv, gqa,
                                                ring, h.n_swa, ctx, q.data(), nullptr,
                                                layer_global, attn.data(),
                                                sparse_global_active ? sparse_global_positions.data() : nullptr,
                                                sparse_global_active ? (uint32_t)sparse_global_positions.size() : 0u,
                                                sparse_global_active ? sparse_global_tail_start : 0u);
                }
            }
            if (!gpu_attn_ok) {
            const uint32_t start = is_local ? window_start : 0u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads((int)e.threads)
#endif
            for (int64_t qh_i = 0; qh_i < (int64_t)n_head; ++qh_i) {
                const uint32_t qh = (uint32_t)qh_i;
                const float* qrow = q.data() + (uint64_t)qh * head_dim;
                const uint32_t kvh = qh / gqa;
                float m = -std::numeric_limits<float>::infinity();
                float l = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) attn[qh * head_dim + d] = 0.0f;
                float* arow = attn.data() + (uint64_t)qh * head_dim;
                float kbuf[256], vbuf[256];
                if (is_local) {
                    for (uint32_t j = start; j <= pos; ++j) {
                        const uint32_t slot = j % ring;
                        const uint16_t* kp = local_kv.data() +
                            ((((size_t)il * 2 + 0) * n_kv + kvh) * ring + slot) * head_dim;
                        const uint16_t* vp = local_kv.data() +
                            ((((size_t)il * 2 + 1) * n_kv + kvh) * ring + slot) * head_dim;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < head_dim; ++d) {
                            kbuf[d] = half_bits_to_float(kp[d]);
                            vbuf[d] = half_bits_to_float(vp[d]);
                            dot += qrow[d] * kbuf[d];
                        }
                        const float score = dot * attn_scale;
                        if (score > m) {
                            const float alpha = std::exp(m - score);
                            l = l * alpha + 1.0f;
                            for (uint32_t d = 0; d < head_dim; ++d) arow[d] = arow[d] * alpha + vbuf[d];
                            m = score;
                        } else {
                            const float p = std::exp(score - m);
                            l += p;
                            for (uint32_t d = 0; d < head_dim; ++d) arow[d] += p * vbuf[d];
                        }
                    }
                } else {
                    const uint32_t gidx = il / 4;
                    for (uint32_t j = start; j <= pos; ++j) {
                        const uint8_t* ke = global_kv.data() +
                            ((((size_t)gidx * 2 + 0) * n_kv + kvh) * ctx + j) * 80;
                        const uint8_t* ve = global_kv.data() +
                            ((((size_t)gidx * 2 + 1) * n_kv + kvh) * ctx + j) * 80;
                        dequantize_kv_int4(ke, kbuf, head_dim);
                        dequantize_kv_int4(ve, vbuf, head_dim);
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < head_dim; ++d) dot += qrow[d] * kbuf[d];
                        const float score = dot * attn_scale;
                        if (score > m) {
                            const float alpha = std::exp(m - score);
                            l = l * alpha + 1.0f;
                            for (uint32_t d = 0; d < head_dim; ++d) arow[d] = arow[d] * alpha + vbuf[d];
                            m = score;
                        } else {
                            const float p = std::exp(score - m);
                            l += p;
                            for (uint32_t d = 0; d < head_dim; ++d) arow[d] += p * vbuf[d];
                        }
                    }
                }
                const float inv_l = 1.0f / l;
                for (uint32_t d = 0; d < head_dim; ++d) arow[d] *= inv_l;
            }
            }
            for (uint32_t i = 0; i < nd; ++i) attn[i] *= sigmoid(gate[i]);
            linear_w4a8(wo, attn.data(), tmp.data());
            rmsnorm(tmp.data(), nullptr, n_embd, h.post_eps, norm.data());
            for (uint32_t i = 0; i < n_embd; ++i) hidden[i] = residual[i] + norm[i] * post_attn_w[i];

            if (!approx_ffn_skipped(il)) {
                rmsnorm(hidden.data(), ffn_norm_w, n_embd, h.rms_eps, norm.data());
                if (dynamic_ffn_groups > 0) {
                    // Lossy per-token dynamic FFN: gate is evaluated at full
                    // width; only the top groups by |gate| get an up projection
                    // and contribute through a sparse-group down projection.
                    const uint32_t ng = n_ffn / 256;
                    const uint32_t G = std::min(dynamic_ffn_groups, ng);
                    linear_w4a8(wfg, norm.data(), ffn_gate.data());
                    std::vector<std::pair<float, uint32_t>> scores(ng);
                    for (uint32_t g = 0; g < ng; ++g) {
                        float s = 0.0f;
                        // Gate is a SiLU pre-activation: large negative values
                        // contribute almost nothing after SiLU. Score by the
                        // positive gate mass rather than absolute magnitude.
                        for (uint32_t i = 0; i < 256; ++i)
                            s += silu(ffn_gate[g * 256 + i]);
                        scores[g] = {s, g};
                    }
                    std::partial_sort(scores.begin(), scores.begin() + G, scores.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    std::vector<uint32_t> gids;
                    gids.reserve(G);
                    for (uint32_t j = 0; j < G; ++j) gids.push_back(scores[j].second);
                    std::sort(gids.begin(), gids.end());
                    std::fill(ffn_act.begin(), ffn_act.end(), 0.0f);
                    const uint64_t up_row_code_bytes = wfu.cols / 2;
                    for (uint32_t gid : gids) {
                        QuantTensor part = wfu;
                        part.rows = 256;
                        part.codes = wfu.codes + (size_t)gid * 256 * up_row_code_bytes;
                        part.scales = wfu.scales + (size_t)gid * 256 * wfu.groups;
                        part.biases = wfu.biases + (size_t)gid * 256 * wfu.groups;
                        part.index = (uint32_t)-1;
                        linear_w4a8(part, norm.data(), ffn_up.data() + (size_t)gid * 256);
                        for (uint32_t i = 0; i < 256; ++i) {
                            const uint32_t idx = gid * 256 + i;
                            ffn_act[idx] = silu(ffn_gate[idx]) * ffn_up[idx];
                        }
                    }
                    linear_w4a8_groups(wfd, ffn_act.data(), gids.data(), G, ffn_down.data());
                } else {
                    QuantTensor wfgp = wfg, wfup = wfu;
                    if (ffn_keep_rows < n_ffn) {
                        // Lossy FFN neuron-width pruning: keep a contiguous prefix
                        // of FFN rows in gate/up; skipped activations contribute 0
                        // to the (still full-width) down projection. Force CPU for
                        // these partial tensors because GPU slices are full-row.
                        wfgp.rows = wfup.rows = ffn_keep_rows;
                        wfgp.index = wfup.index = (uint32_t)-1;
                    }
                    linear_w4a8(wfgp, norm.data(), ffn_gate.data());
                    linear_w4a8(wfup, norm.data(), ffn_up.data());
                    if (e.debug_ffn) {
                        for (uint32_t i = 0; i < n_ffn; ++i)
                            ffn_act[i] = i < ffn_keep_rows ? silu(ffn_up[i]) * ffn_gate[i] : 0.0f;
                    } else {
                        for (uint32_t i = 0; i < n_ffn; ++i)
                            ffn_act[i] = i < ffn_keep_rows ? silu(ffn_gate[i]) * ffn_up[i] : 0.0f;
                    }
                    linear_w4a8(wfd, ffn_act.data(), ffn_down.data());
                }
                rmsnorm(ffn_down.data(), nullptr, n_embd, h.post_eps, norm.data());
                for (uint32_t i = 0; i < n_embd; ++i)
                    hidden[i] = hidden[i] + ffn_output_scale * norm[i] * post_ffw_w[i];
            }
            if (capture) {
                for (uint32_t c = 0; c < kCaptureLayerCount; ++c) {
                    if (il == kCaptureLayers[c]) {
                        std::memcpy(capture->data() + (size_t)c * n_embd, hidden.data(),
                                    (size_t)n_embd * sizeof(float));
                    }
                }
            }
        }

        if (compute_logits) {
            const float* out_norm_w = e.get_f32("output_norm.weight");
            rmsnorm(hidden.data(), out_norm_w, n_embd, h.rms_eps, norm.data());
            const QuantTensor wout = e.get_quant("output.weight");
            if (wout.rows != h.n_vocab || wout.cols != n_embd) { err = "lm_head shape mismatch"; return false; }
            linear_w4a8(wout, norm.data(), logits.data());
            const float softcap = h.logit_softcap;
            const float mul = h.output_multiplier;
            if (softcap > 0.0f) {
                const float inv = 1.0f / softcap;
                for (uint32_t i = 0; i < h.n_vocab; ++i) {
                    const float v = logits[i] * mul;
                    logits[i] = softcap * std::tanh(v * inv);
                }
            } else {
                for (uint32_t i = 0; i < h.n_vocab; ++i) logits[i] *= mul;
            }
            last_logits_count = h.n_vocab;
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    ++n_past;
    tokens.push_back(token);
    return true;
}

bool Session::eval(const std::vector<uint32_t>& input, std::string& err) {
    if (!engine) { err = "session has no engine"; return false; }
    if (input.empty()) { err = "eval called with zero tokens"; return false; }
    if ((uint64_t)n_past + input.size() > ctx) {
        err = "context is full (n_past=" + std::to_string(n_past) + ", add=" + std::to_string(input.size()) +
              ", ctx=" + std::to_string(ctx) + ")";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool used_xmx = false;
    if (input.size() > 1 && engine->gpu && gpu_xmx_available(engine->gpu)) {
        const char* env_xmx = std::getenv("LUONNOTAR_XMX_PREFILL");
        const bool xmx_enabled = !env_xmx || std::atoi(env_xmx) != 0;
        if (xmx_enabled) {
            const uint32_t old_n = n_past;
            const size_t old_tokens = tokens.size();
            const uint64_t old_logits = last_logits_count;
            std::string xerr;
            bool ok = false;
            std::string exmsg;
            try {
                ok = eval_prefill_xmx(input, xerr);
            } catch (const std::exception& ex) {
                exmsg = ex.what();
            }
            if (ok) {
                used_xmx = true;
            } else {
                if (std::getenv("LUONNOTAR_DEBUG")) {
                    std::fprintf(stderr, "[xmx] prefill failed (%s); falling back to sequential path\n",
                                 (!xerr.empty() ? xerr : exmsg).c_str());
                }
                // Restore the logical state. KV slots from the failed attempt are
                // stale but will be overwritten by the sequential pass from old_n.
                n_past = old_n;
                tokens.resize(old_tokens);
                last_logits_count = old_logits;
            }
        }
    }
    if (!used_xmx) {
        for (size_t i = 0; i < input.size(); ++i) {
            const bool last = (i + 1 == input.size());
            if (!eval_one(input[i], last, err)) return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    last_eval_seconds = secs;
    if (input.size() == 1) {
        ++total_decode_tokens;
        total_decode_seconds += secs;
    } else {
        total_prompt_tokens += input.size();
        total_prompt_seconds += secs;
    }
    return true;
}

bool Session::eval_mixed(const std::vector<uint32_t>& input, const float* embeddings,
                         const uint8_t* use_embedding, std::string& err) {
    if (!engine) { err = "session has no engine"; return false; }
    if (input.empty() || !embeddings) { err = "eval_mixed requires tokens and embeddings"; return false; }
    if ((uint64_t)n_past + input.size() > ctx) {
        err = "context is full (n_past=" + std::to_string(n_past) + ", add=" + std::to_string(input.size()) +
              ", ctx=" + std::to_string(ctx) + ")";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool used_xmx = false;
    if (input.size() > 1 && engine->gpu && gpu_xmx_available(engine->gpu)) {
        const char* env_xmx = std::getenv("LUONNOTAR_XMX_PREFILL");
        const bool xmx_enabled = !env_xmx || std::atoi(env_xmx) != 0;
        if (xmx_enabled) {
            const uint32_t old_n = n_past;
            const size_t old_tokens = tokens.size();
            const uint64_t old_logits = last_logits_count;
            std::string xerr;
            bool ok = false;
            try {
                ok = eval_prefill_xmx(input, xerr, nullptr, false, nullptr, embeddings, use_embedding);
            } catch (const std::exception& ex) {
                xerr = ex.what();
            }
            if (ok) used_xmx = true;
            else {
                n_past = old_n;
                tokens.resize(old_tokens);
                last_logits_count = old_logits;
            }
        }
    }
    if (!used_xmx) {
        const uint32_t n_embd = engine->header.n_embd;
        for (size_t i = 0; i < input.size(); ++i) {
            const bool last = (i + 1 == input.size());
            const float* ov = (!use_embedding || use_embedding[i]) ? embeddings + i * n_embd : nullptr;
            if (!eval_one(input[i], last, err, nullptr, ov)) return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    last_eval_seconds = secs;
    if (input.size() == 1) { ++total_decode_tokens; total_decode_seconds += secs; }
    else { total_prompt_tokens += input.size(); total_prompt_seconds += secs; }
    return true;
}

bool Session::eval_capture(const std::vector<uint32_t>& input, bool all_logits,
                           std::vector<float>& features, std::vector<float>* logits_all,
                           std::string& err, uint32_t feature_tail_count) {
    if (!engine) { err = "session has no engine"; return false; }
    if (input.empty()) { err = "eval called with zero tokens"; return false; }
    if (all_logits && !logits_all) { err = "logits_all buffer is required"; return false; }
    const auto& h = engine->header;
    if ((uint64_t)n_past + input.size() > ctx) {
        err = "context is full (n_past=" + std::to_string(n_past) + ", add=" + std::to_string(input.size()) +
              ", ctx=" + std::to_string(ctx) + ")";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t feature_count = feature_tail_count == 0
        ? (uint32_t)input.size() : std::min<uint32_t>(feature_tail_count, (uint32_t)input.size());
    const uint32_t feature_skip = (uint32_t)input.size() - feature_count;
    features.assign((size_t)feature_count * kCaptureLayerCount * h.n_embd, 0.0f);
    if (all_logits) logits_all->assign((size_t)input.size() * h.n_vocab, 0.0f);
    bool used_xmx = false;
    if (input.size() > 1 && engine->gpu && gpu_xmx_available(engine->gpu)) {
        const char* env_xmx = std::getenv("LUONNOTAR_XMX_PREFILL");
        const bool xmx_enabled = !env_xmx || std::atoi(env_xmx) != 0;
        if (xmx_enabled) {
            const uint32_t old_n = n_past;
            const size_t old_tokens = tokens.size();
            const uint64_t old_logits = last_logits_count;
            std::string xerr;
            bool ok = false;
            std::string exmsg;
            try {
                ok = eval_prefill_xmx(input, xerr, &features, all_logits,
                                      all_logits ? logits_all : nullptr, nullptr, nullptr,
                                      feature_count);
            } catch (const std::exception& ex) {
                exmsg = ex.what();
            }
            if (ok) {
                used_xmx = true;
            } else {
                if (std::getenv("LUONNOTAR_DEBUG")) {
                    std::fprintf(stderr, "[xmx] captured prefill failed (%s); falling back to sequential path\n",
                                 (!xerr.empty() ? xerr : exmsg).c_str());
                }
                n_past = old_n;
                tokens.resize(old_tokens);
                last_logits_count = old_logits;
            }
        }
    }
    if (!used_xmx) {
        std::vector<float> cap((size_t)kCaptureLayerCount * h.n_embd);
        for (size_t i = 0; i < input.size(); ++i) {
            const bool last = (i + 1 == input.size());
            if (!eval_one(input[i], all_logits || last, err, &cap)) return false;
            if (i >= feature_skip) {
                std::memcpy(features.data() + (i - feature_skip) * kCaptureLayerCount * h.n_embd, cap.data(),
                            (size_t)kCaptureLayerCount * h.n_embd * sizeof(float));
            }
            if (all_logits) {
                std::memcpy(logits_all->data() + i * h.n_vocab, logits.data(),
                            (size_t)h.n_vocab * sizeof(float));
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    last_eval_seconds = secs;
    if (input.size() == 1) {
        ++total_decode_tokens;
        total_decode_seconds += secs;
    } else {
        total_prompt_tokens += input.size();
        total_prompt_seconds += secs;
    }
    return true;
}

bool Session::lm_head_hidden(const std::vector<float>& hidden, std::vector<float>& out, std::string& err) {
    const auto& h = engine->header;
    if (hidden.size() != h.n_embd) { err = "lm_head_hidden: bad hidden size"; return false; }
    try {
        const QuantTensor wout = engine->get_quant("output.weight");
        if (wout.rows != h.n_vocab || wout.cols != h.n_embd) { err = "lm_head shape mismatch"; return false; }
        std::vector<float> tmp((size_t)h.n_vocab);
        linear_w4a8(wout, hidden.data(), tmp.data());
        const float softcap = h.logit_softcap;
        const float mul = h.output_multiplier;
        if (softcap > 0.0f) {
            for (uint32_t i = 0; i < h.n_vocab; ++i) tmp[i] = softcap * std::tanh(tmp[i] * mul / softcap);
        } else {
            for (uint32_t i = 0; i < h.n_vocab; ++i) tmp[i] *= mul;
        }
        out = std::move(tmp);
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

std::string Session::stats_json() const {
    char buf[1024];
    const double ptps = total_prompt_seconds > 0 ? (double)total_prompt_tokens / total_prompt_seconds : 0.0;
    const double dtps = total_decode_seconds > 0 ? (double)total_decode_tokens / total_decode_seconds : 0.0;
    std::snprintf(
        buf, sizeof(buf),
        "{\"n_past\":%u,\"ctx\":%u,\"kv_bytes\":%llu,\"prompt_tokens\":%llu,\"decode_tokens\":%llu,"
        "\"prompt_seconds\":%.6f,\"decode_seconds\":%.6f,\"prompt_tok_s\":%.4f,"
        "\"decode_tok_s\":%.4f,\"last_eval_seconds\":%.6f}",
        n_past, ctx, (unsigned long long)(local_kv.size() * sizeof(uint16_t) + global_kv.size()),
        (unsigned long long)total_prompt_tokens, (unsigned long long)total_decode_tokens,
        total_prompt_seconds, total_decode_seconds, ptps, dtps, last_eval_seconds);
    return std::string(buf);
}

}  // namespace lnr
