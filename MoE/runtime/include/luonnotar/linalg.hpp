#pragma once

#include "luonnotar/gguf.hpp"
#include "luonnotar/quant.hpp"

#include <cstdint>

namespace luonnotar::linalg {

bool type_from_gguf(uint32_t type_id, quant::Type& out);

// Naive but independent CPU reference: y[t][r] = dot(W[r][:], x[t][:]).
// W is a quantized row-major matrix with cols = dims[0], rows = product(dims[1:])
// (when no multi-expert view is requested). No ggml code is called.
bool linear_f32(const gguf::Reader& reader, const gguf::TensorInfo& w,
                const float* x, float* y, int64_t n_tokens, std::string& err,
                int64_t rows_limit = -1);

// Same operation using an explicit raw weight slice (used by expert kernels).
// src has `rows` contiguous quantized rows of `cols` elements.
bool linear_raw_f32(quant::Type type, const uint8_t* src, int64_t rows, int64_t cols,
                    const float* x, float* y, int64_t n_tokens, std::string& err);

// Slice a contiguous block (for example one routed expert) out of a larger
// quantized tensor. The reader and file stay unchanged.
bool linear_slice_f32(const gguf::Reader& reader, const gguf::TensorInfo& w,
                      uint64_t byte_offset, int64_t rows, int64_t cols,
                      const float* x, float* y, int64_t n_tokens, std::string& err);

void rmsnorm_f32(const float* x, const float* w, int64_t n, float eps, float* y);
void silu_f32(const float* x, float* y, int64_t n);
void relu_square_clamped_f32(const float* x, float* y, int64_t n, float clamp);

// AVX2/FMA W4A8 MXFP4 GEMV for the CPU hot path (activation quantized to
// Q8_0-like groups of 32; weights stay exact MXFP4 and are decoded on the fly).
bool mxfp4_gemv_avx2(const uint8_t* src, int64_t rows, int64_t cols,
                     const float* x, float* y);

} // namespace luonnotar::linalg
