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

// Exact-order token-tiled quantized GEMM: a WG128 still computes one output
// row with the same per-thread strided K order and group reduction as
// gemm_raw, but decodes each weight element once for TN=16 tokens. This keeps
// the per-token accumulation order unchanged while removing repeated weight
// decoding.
bool gemm_raw_token_tiled(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
                          const float* x, float* y, int64_t n_tokens, std::string& err);

// Tiled quantized GEMM (16 output rows x 16 tokens per WG256). Weights are
// decoded once per K=32 tile into local memory and shared by 16 tokens;
// activations are shared by 16 rows. For prefill-sized token batches.
bool gemm_tiled(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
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

// Queue and device-resident helpers used by the Qwen4 token graph.  The
// caller keeps x/y in device memory and only synchronises once around a group
// of operations.  gemv_qk_device currently covers Q4_K (12) and Q6_K (14).
void* queue_ptr(std::string& err);
bool gemv_qk_device(uint32_t type_id, const uint8_t* weight, int64_t rows, int64_t cols,
                    const float* x_device, float* y_device, std::string& err);
bool gemv_qk_grouped_device(uint32_t type_id, const uint8_t* const* weights, int count,
                            int64_t rows_each, int64_t cols, const float* x_device,
                            float* y_device, std::string& err);

// Expert-bucket prefill GEMM (MXFP4 type 39): each bucket owns one expert
// weight matrix and count_c consecutive activation rows in x/y. One workgroup
// per (bucket, row) loads the quantized weight row once into local memory and
// reuses it for all rows (tokens) of that bucket. starts/counts are indexed by
// bucket, weights[b] points to the expert matrix.
bool gemm_expert_buckets(const uint8_t* const* weights, const int* starts,
                         const int* counts, int n_buckets, int64_t rows,
                         int64_t cols, const float* x, float* y, std::string& err,
                         const uint8_t* tensor_base = nullptr, int n_experts = 0);

// Tiled variant: 16 rows x 16 tokens per WG256 per expert bucket (K tile 32),
// sharing decoded weights across 16 tokens and activations across 16 rows.
bool gemm_expert_buckets_tiled(const uint8_t* const* weights, const int* starts,
                               const int* counts, int n_buckets, int64_t rows,
                               int64_t cols, const float* x, float* y, std::string& err);

// MXFP4 weights + per-32-block int8 quantized activations, SPIR-V DP4a dot.
bool gemm_expert_buckets_w4a8(const uint8_t* const* weights, const int* starts,
                              const int* counts, int n_buckets, int64_t rows,
                              int64_t cols, const float* x, float* y, std::string& err);

// MXFP4 weights decoded in-tile to FP16, A750 joint_matrix FP16 8x8x16, FP32 accum.
bool gemm_expert_buckets_xmx(const uint8_t* const* weights, const int* starts,
                             const int* counts, int n_buckets, int64_t rows,
                             int64_t cols, const float* x, float* y, std::string& err);

// Same FP16 XMX expert kernel, but each decoded 32-row weight tile is reused
// for TN=16 tokens (two 8x8x16 B tiles) instead of 8.
bool gemm_expert_buckets_xmx16(const uint8_t* const* weights, const int* starts,
                               const int* counts, int n_buckets, int64_t rows,
                               int64_t cols, const float* x, float* y, std::string& err);

// Batched GDP Householder delta-net state update on the device.
// state: [heads][d][d] in/out; qn: [tokens][heads*d];
// kn: [tokens][r*heads*d] (substep-major); mixed: [tokens][channels];
// beta: [tokens][r*heads] (substep-major); g: [tokens][heads];
// gdn_out: [tokens][heads*v]. heads=24,d=128,v=64,r=3.
bool gdp_state_batch(const float* state_in, float* state_out, int heads, int d,
                     int v, int r, const float* qn, const float* kn,
                     const float* mixed, const float* beta, const float* g,
                     int n_tokens, float* gdn_out, std::string& err);

} // namespace luonnotar::sycl_backend
