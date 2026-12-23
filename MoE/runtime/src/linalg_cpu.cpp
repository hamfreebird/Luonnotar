#include "luonnotar/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif

namespace luonnotar::linalg {

bool type_from_gguf(uint32_t type_id, quant::Type& out) {
    switch (type_id) {
        case 0: out = quant::Type::F32; return true;
        case 1: out = quant::Type::F16; return true;
        case 6: out = quant::Type::Q5_0; return true;
        case 12: out = quant::Type::Q4_K; return true;
        case 14: out = quant::Type::Q6_K; return true;
        case 39: out = quant::Type::MXFP4; return true;
    }
    return false;
}

bool linear_raw_f32(quant::Type type, const uint8_t* src, int64_t rows, int64_t cols,
                    const float* x, float* y, int64_t n_tokens, std::string& err) {
    if (!src || !x || !y || rows <= 0 || cols <= 0 || n_tokens <= 0) {
        err = "linear_raw_f32: invalid arguments"; return false;
    }
#ifdef LUONNOTAR_USE_SYCL
    if (n_tokens == 1) {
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
            if (sycl_backend::gemv_raw(ggml_type, src, rows, cols, x, y, sycl_err)) return true;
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
    for (int64_t i = 0; i < n; ++i) {
        // NemoChonk "clamp" is the reference ggml tanh soft clamp:
        // limit * tanh(x / limit), then ReLU, then square.
        float v = clamp * std::tanh(x[i] / clamp);
        if (v < 0.0f) v = 0.0f;
        y[i] = v * v;
    }
}

} // namespace luonnotar::linalg
