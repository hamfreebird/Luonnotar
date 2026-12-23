#pragma once

#include <cstdint>
#include <string>

namespace luonnotar::sycl_backend {

// A first exact self-written SYCL GEMV dispatcher used by the
// LUONNOTAR_USE_SYCL build. Type ids are the GGML numeric ids actually used by
// Mistral: 0=F32, 1=F16, 12=Q4_K, 14=Q6_K, 39=MXFP4.
// It uses no ggml/oneMKL/oneDNN code.
bool gemv_raw(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
              const float* x, float* y, std::string& err);

// Batched quantized GEMM for prefill: x is [tokens][cols], y is
// [tokens][rows]. Weights are decoded once per tile of 8 tokens.
bool gemm_raw(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
              const float* x, float* y, int64_t n_tokens, std::string& err);

// Batched independent slices sharing the same input x. Each slice has
// rows_each output rows; result layout is [slice][rows_each].
bool gemv_multi(uint32_t type_id, int count, const uint8_t* const* weights,
                int64_t rows_each, int64_t cols, const float* x, float* y,
                std::string& err, bool per_slice_x = false);

struct SliceDesc {
    uint32_t type_id;
    const uint8_t* w;
    int64_t rows;
    int64_t cols;
    const float* x;
};

// Fuse several independent projections into one device launch. Output is
// concatenated in descriptor order. Rows, cols, types and input pointers may
// differ between slices.
bool gemv_slices(const SliceDesc* slices, int count, float* y, std::string& err);

} // namespace luonnotar::sycl_backend
