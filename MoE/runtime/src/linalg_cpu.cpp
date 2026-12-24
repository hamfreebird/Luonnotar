#include "luonnotar/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace luonnotar::linalg {

#ifdef __AVX2__
namespace {

struct Q8Block { float d = 0.0f; int8_t q[32] = {}; };

float e8m0_scale(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline __m256i madd_epi8(const __m256i a, const __m256i b) {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i sy = _mm256_sign_epi8(b, a);
    return _mm256_maddubs_epi16(ax, sy);
}

void quantize_q8(const float* x, int cols, std::vector<Q8Block>& out) {
    const int nblocks = cols / 32;
    out.resize(static_cast<size_t>(nblocks));
    for (int b = 0; b < nblocks; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        Q8Block& q = out[static_cast<size_t>(b)];
        q.d = d;
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrintf(x[b * 32 + j] * inv));
            v = std::max(-127, std::min(127, v));
            q.q[j] = static_cast<int8_t>(v);
        }
    }
}

float dot_mxfp4_q8_row(const uint8_t* row, int cols, const std::vector<Q8Block>& q8) {
    const __m128i table = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    const int nblocks = cols / 32;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 17;
        const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
        const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(qb, mask));
        const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qb, 4), mask));
        const __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        const Q8Block& q = q8[static_cast<size_t>(b)];
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.q));
        const __m256i p16 = madd_epi8(wv, xv);
        const __m256i p32 = _mm256_madd_epi16(p16, ones16);
        const __m256 s = _mm256_set1_ps(e8m0_scale(w[0]) * q.d);
        acc = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(p32), acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = 0.0f;
    for (float v : tmp) sum += v;
    return sum;
}

} // namespace

bool mxfp4_gemv_avx2(const uint8_t* src, int64_t rows, int64_t cols,
                     const float* x, float* y) {
    if (!src || !x || !y || rows <= 0 || cols <= 0 || cols % 32 != 0) return false;
    std::vector<Q8Block> q8;
    quantize_q8(x, static_cast<int>(cols), q8);
    const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
#ifdef _OPENMP
    if (omp_get_max_threads() > 1 && rows >= 2048) {
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            y[r] = dot_mxfp4_q8_row(src + static_cast<size_t>(r) * row_bytes, static_cast<int>(cols), q8);
        }
        return true;
    }
#endif
    for (int64_t r = 0; r < rows; ++r) {
        y[r] = dot_mxfp4_q8_row(src + static_cast<size_t>(r) * row_bytes, static_cast<int>(cols), q8);
    }
    return true;
}
#else
bool mxfp4_gemv_avx2(const uint8_t*, int64_t, int64_t, const float*, float*) { return false; }
#endif

bool type_from_gguf(uint32_t type_id, quant::Type& out) {
    switch (type_id) {
        case 0: out = quant::Type::F32; return true;
        case 1: out = quant::Type::F16; return true;
        case 6: out = quant::Type::Q5_0; return true;
        case 12: out = quant::Type::Q4_K; return true;
        case 14: out = quant::Type::Q6_K; return true;
        case 30: out = quant::Type::BF16; return true;
        case 39: out = quant::Type::MXFP4; return true;
    }
    return false;
}

bool linear_raw_f32(quant::Type type, const uint8_t* src, int64_t rows, int64_t cols,
                    const float* x, float* y, int64_t n_tokens, std::string& err) {
    if (!src || !x || !y || rows <= 0 || cols <= 0 || n_tokens <= 0) {
        err = "linear_raw_f32: invalid arguments"; return false;
    }
#if defined(__AVX2__) && !defined(LUONNOTAR_USE_SYCL)
    if (n_tokens == 1 && type == quant::Type::MXFP4) {
        if (mxfp4_gemv_avx2(src, rows, cols, x, y)) return true;
    }
#endif
#ifdef LUONNOTAR_USE_SYCL
    if (n_tokens >= 1) {
        uint32_t ggml_type = 0xffffffffu;
        switch (type) {
            case quant::Type::F32: ggml_type = 0; break;
            case quant::Type::F16: ggml_type = 1; break;
            case quant::Type::Q4_K: ggml_type = 12; break;
            case quant::Type::Q6_K: ggml_type = 14; break;
            case quant::Type::MXFP4: ggml_type = 39; break;
            default: break;
        }
        if (ggml_type != 0xffffffffu) {
            std::string sycl_err;
            // Tiled GEMM remains experimental/opt-in: random-token N256 showed
            // worse speed and top10 divergence vs the original GEMM.
            if (n_tokens >= 32 && std::getenv("LUONNOTAR_NO_TILED_GEMM") == nullptr &&
                std::getenv("LUONNOTAR_TILED_GEMM")) {
                if (sycl_backend::gemm_tiled(ggml_type, src, rows, cols, x, y, n_tokens, sycl_err)) return true;
                if (!sycl_err.empty()) { err = sycl_err; return false; }
                sycl_err.clear();
            }
            // Default token-tiled GEMM. Runtime TN keeps the compiler from
            // reassociating the per-token strided reduction: results are
            // bit-identical to gemm_raw (verified with max_abs=0 on all five
            // quant types and on the full N256/N1024 random-token logits).
            // Only weight decoding is shared across tokens.
            if (n_tokens > 1 && std::getenv("LUONNOTAR_NO_EXACT_GEMM_TILE") == nullptr) {
                if (sycl_backend::gemm_raw_token_tiled(ggml_type, src, rows, cols, x, y, n_tokens, sycl_err)) return true;
                if (!sycl_err.empty()) { err = sycl_err; return false; }
                sycl_err.clear();
            }
            if (n_tokens == 1) {
                if (sycl_backend::gemv_raw(ggml_type, src, rows, cols, x, y, sycl_err)) return true;
            } else {
                if (sycl_backend::gemm_raw(ggml_type, src, rows, cols, x, y, n_tokens, sycl_err)) return true;
            }
            if (!sycl_err.empty()) { err = sycl_err; return false; }
        }
    }
#endif
    const size_t row_bytes = quant::row_bytes(type, cols);
    if (row_bytes == 0) { err = "linear_raw_f32: unsupported row geometry"; return false; }
    std::vector<float> row(static_cast<size_t>(cols));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* xt = x + t * cols;
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* wr = src + static_cast<size_t>(r) * row_bytes;
            if (!quant::dequantize_row(type, wr, row.data(), cols)) {
                err = "linear_raw_f32: dequantization failed"; return false;
            }
            double acc = 0.0;
            for (int64_t k = 0; k < cols; ++k) acc += static_cast<double>(row[static_cast<size_t>(k)]) * xt[k];
            y[t * rows + r] = static_cast<float>(acc);
        }
    }
    return true;
}

bool linear_f32(const gguf::Reader& reader, const gguf::TensorInfo& w,
                const float* x, float* y, int64_t n_tokens, std::string& err,
                int64_t rows_limit) {
    quant::Type type;
    if (!type_from_gguf(w.type_id, type)) {
        err = "linear_f32: unsupported GGML type " + std::to_string(w.type_id); return false;
    }
    if (w.dims.size() < 2) { err = "linear_f32: expected matrix"; return false; }
    int64_t cols = static_cast<int64_t>(w.dims[0]);
    int64_t rows = 1;
    for (size_t i = 1; i < w.dims.size(); ++i) rows *= static_cast<int64_t>(w.dims[i]);
    if (rows_limit >= 0) rows = std::min(rows, rows_limit);
    const size_t row_bytes = quant::row_bytes(type, cols);
    if (row_bytes == 0) { err = "linear_f32: bad row geometry"; return false; }
    const size_t total = static_cast<size_t>(rows) * row_bytes;
    if (total > w.n_bytes) { err = "linear_f32: tensor byte count mismatch"; return false; }
    std::vector<uint8_t> raw(total);
    if (!reader.read_tensor(w, 0, raw.data(), total, err)) return false;
    return linear_raw_f32(type, raw.data(), rows, cols, x, y, n_tokens, err);
}

bool linear_slice_f32(const gguf::Reader& reader, const gguf::TensorInfo& w,
                      uint64_t byte_offset, int64_t rows, int64_t cols,
                      const float* x, float* y, int64_t n_tokens, std::string& err) {
    quant::Type type;
    if (!type_from_gguf(w.type_id, type)) {
        err = "linear_slice_f32: unsupported GGML type " + std::to_string(w.type_id); return false;
    }
    const size_t row_bytes = quant::row_bytes(type, cols);
    if (row_bytes == 0 || rows <= 0 || byte_offset > w.n_bytes ||
        static_cast<uint64_t>(rows) * row_bytes > w.n_bytes - byte_offset) {
        err = "linear_slice_f32: invalid slice geometry"; return false;
    }
    const size_t total = static_cast<size_t>(rows) * row_bytes;
    std::vector<uint8_t> raw(total);
    if (!reader.read_tensor(w, byte_offset, raw.data(), total, err)) return false;
    return linear_raw_f32(type, raw.data(), rows, cols, x, y, n_tokens, err);
}

void rmsnorm_f32(const float* x, const float* w, int64_t n, float eps, float* y) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

void silu_f32(const float* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}

void relu_square_clamped_f32(const float* x, float* y, int64_t n, float clamp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= 65536)
#endif
    for (int64_t i = 0; i < n; ++i) {
        // NemoChonk "clamp" is the reference ggml tanh soft clamp:
        // limit * tanh(x / limit), then ReLU, then square.
        float v = clamp * std::tanh(x[i] / clamp);
        if (v < 0.0f) v = 0.0f;
        y[i] = v * v;
    }
}

} // namespace luonnotar::linalg
