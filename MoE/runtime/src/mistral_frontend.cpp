#include "luonnotar/mistral_frontend.hpp"

#include "luonnotar/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace luonnotar::mistral {
namespace {

// Match the reference Vulkan matmul precision for the tiny F16/F32 wide
// residual weights: operands are rounded to IEEE binary16 and the F16-weight
// product result is rounded back to binary16.
uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t abs = x & 0x7fffffffu;
    if (abs >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u | (abs > 0x7f800000u ? 0x200u : 0u));
    if (abs >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    const uint32_t exp = abs >> 23;
    const uint32_t mant = abs & 0x7fffffu;
    if (exp < 113u) {
        if (exp < 103u) return sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 126 - static_cast<int>(exp);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half_exp = exp - 112u;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x400u) { half_mant = 0; ++half_exp; }
    }
    if (half_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (half_exp << 10) | half_mant);
}

float f16_round(float f) {
#if defined(__F16C__)
    return _cvtsh_ss(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    const uint16_t h = f32_to_f16_bits(f);
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    float out = 0.0f;
    if (exp == 0) {
        if (mant != 0) out = std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        out = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        out = std::ldexp(static_cast<float>(0x400u | mant), static_cast<int>(exp) - 25);
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &out, sizeof(bits));
    bits |= sign;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

void f16_round_array(const float* in, float* out, size_t n) {
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_ps(out + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) out[i] = f16_round(in[i]);
}

} // namespace

bool vector_f32(const Model& m, const gguf::TensorInfo& t, float* out, int64_t n, std::string& err) {
    if (n < 0 || static_cast<uint64_t>(n) > t.n_elements) { err = "vector_f32: bad length"; return false; }
    quant::Type type;
    if (!linalg::type_from_gguf(t.type_id, type)) { err = "vector_f32: unsupported type"; return false; }
    const uint8_t* ptr = m.ptr(t);
    if (!ptr) { err = "vector_f32: unmapped tensor"; return false; }
    const size_t bytes = quant::row_bytes(type, n);
    if (bytes == 0 || bytes > t.n_bytes) { err = "vector_f32: bad vector geometry"; return false; }
    if (type == quant::Type::F32 && n == static_cast<int64_t>(t.n_elements)) {
        const float* src = reinterpret_cast<const float*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[i] = src[i];
        return true;
    }
    return quant::dequantize_row(type, ptr, out, n);
}

bool embedding_row(const Model& m, int token, float* out, std::string& err) {
    if (token < 0 || token >= m.hp.n_vocab) { err = "embedding token out of range"; return false; }
    quant::Type type;
    if (!linalg::type_from_gguf(m.tok_embd->type_id, type)) { err = "unsupported embedding type"; return false; }
    const int64_t cols = static_cast<int64_t>(m.tok_embd->dims[0]);
    const size_t row_bytes = quant::row_bytes(type, cols);
    const uint8_t* ptr = m.ptr(*m.tok_embd);
    if (!ptr || !row_bytes || static_cast<uint64_t>(token) * row_bytes + row_bytes > m.tok_embd->n_bytes) {
        err = "embedding row out of mapped range"; return false;
    }
    return quant::dequantize_row(type, ptr + static_cast<size_t>(token) * row_bytes, out, cols);
}

bool linear_mapped(const Model& m, const gguf::TensorInfo& w, const float* x,
                   float* y, int64_t n_tokens, std::string& err, int64_t rows_limit) {
    quant::Type type;
    if (!linalg::type_from_gguf(w.type_id, type)) { err = "linear_mapped: unsupported type"; return false; }
    if (w.dims.size() < 2) { err = "linear_mapped: not a matrix"; return false; }
    const int64_t cols = static_cast<int64_t>(w.dims[0]);
    int64_t rows = 1;
    for (size_t i = 1; i < w.dims.size(); ++i) rows *= static_cast<int64_t>(w.dims[i]);
    if (rows_limit >= 0) rows = std::min(rows, rows_limit);
    const uint8_t* ptr = m.ptr(w);
    if (!ptr) { err = "linear_mapped: tensor not mapped"; return false; }
    return linalg::linear_raw_f32(type, ptr, rows, cols, x, y, n_tokens, err);
}

bool stream_read(const Model& m, const gguf::TensorInfo& read_w, const gguf::TensorInfo& norm_w,
                 const float* streams, float* out, std::string& err) {
    const int n = m.hp.n_embd, ns = m.hp.n_stream;
    std::vector<float> weight(static_cast<size_t>(ns));
    if (!vector_f32(m, read_w, weight.data(), ns, err)) return false;
    std::vector<float> norm(static_cast<size_t>(n));
    if (!vector_f32(m, norm_w, norm.data(), n, err)) return false;
    std::vector<float> sum(static_cast<size_t>(n), 0.0f);
    for (int s = 0; s < ns; ++s) {
        const float w = weight[static_cast<size_t>(s)];
        for (int i = 0; i < n; ++i) sum[static_cast<size_t>(i)] += w * streams[static_cast<size_t>(i * ns + s)];
    }
    linalg::rmsnorm_f32(sum.data(), norm.data(), n, m.hp.f_norm_rms_eps, out);
    return true;
}

bool stream_write(const Model& m, const gguf::TensorInfo& mix_w, const gguf::TensorInfo& write_w,
                  const float* streams, const float* update, float* out, std::string& err) {
    const int n = m.hp.n_embd, ns = m.hp.n_stream;
    std::vector<float> mix(static_cast<size_t>(ns * ns));
    if (!vector_f32(m, mix_w, mix.data(), ns * ns, err)) return false;
    std::vector<float> write(static_cast<size_t>(ns));
    if (!vector_f32(m, write_w, write.data(), ns, err)) return false;
    for (float& z : write) z = f16_round(z);
    for (float& z : mix) z = f16_round(z);
    // The reference Vulkan path rounds stream/update operands to F16 before
    // the 3x3 stream mix. Pre-round each operand once instead of recomputing
    // it for every output stream (9x less bit-fiddling per element).
    thread_local std::vector<float> stream_r, update_r, mix_v;
    stream_r.resize(static_cast<size_t>(n) * ns);
    update_r.resize(static_cast<size_t>(n));
    f16_round_array(streams, stream_r.data(), static_cast<size_t>(n) * ns);
    f16_round_array(update, update_r.data(), static_cast<size_t>(n));
    mix_v.resize(static_cast<size_t>(n) * ns);
    for (int o = 0; o < ns; ++o) {
        for (int i = 0; i < n; ++i) {
            float v = 0.0f;
            for (int in = 0; in < ns; ++in) {
                v += mix[static_cast<size_t>(o * ns + in)] * stream_r[static_cast<size_t>(i * ns + in)];
            }
            mix_v[static_cast<size_t>(i * ns + o)] = v;
        }
    }
    f16_round_array(mix_v.data(), mix_v.data(), static_cast<size_t>(n) * ns);
    for (int o = 0; o < ns; ++o) {
        for (int i = 0; i < n; ++i) {
            const float wt = write[static_cast<size_t>(o)] * update_r[static_cast<size_t>(i)];
            out[static_cast<size_t>(i * ns + o)] = mix_v[static_cast<size_t>(i * ns + o)] + wt;
        }
    }
    return true;
}

} // namespace luonnotar::mistral
