#pragma once

#include <cstdint>
#include <string>

namespace lnr {

struct Engine;
struct QuantTensor;
struct GpuBackend;

// Returns nullptr (and an empty error) when the GPU is explicitly disabled.
// On an error an explanation is placed in err.
GpuBackend* gpu_create(Engine* engine, std::string& err);
void gpu_destroy(GpuBackend* gpu);

// Enqueues the GPU-owned row slice of a W4A8 matvec. Returns the number of rows
// owned by the GPU (a prefix [0, gpu_rows)). CPU computes rows [gpu_rows, w.rows).
// The caller must invoke gpu_linear_end before reusing its qx/xsum/y buffers.
uint32_t gpu_linear_begin(GpuBackend* gpu, const QuantTensor& w,
                          const int8_t* qx, const int32_t* xsum, float act_scale, float* y);
void gpu_linear_end(GpuBackend* gpu, uint32_t gpu_rows, float* y);

// XMX (int8 8x8x32) batched W4A8 GEMM used by the prompt-prefill path.
// The uploaded quantized activation batch is reused across as many GEMMs as
// needed (for example q/k/v/gate share one upload). Output is row-major
// [treal][w.rows] FP32 copied to host memory.
bool gpu_xmx_available(const GpuBackend* gpu);
uint32_t gpu_xmx_max_tokens(const GpuBackend* gpu);
void gpu_xmx_upload(GpuBackend* gpu, const int8_t* qx, const int32_t* xsum,
                    const float* xscale, uint32_t tpad, uint32_t treal, uint32_t cols);
void gpu_xmx_gemm(GpuBackend* gpu, const QuantTensor& w, uint32_t tpad, uint32_t treal,
                  float* y_host);
// FP16 XMX W4A16 GEMM for small verification blocks (T <= 16): dequantizes the
// group-256 int4 weight matrix on the GPU into BF16/FP16 scratch and accumulates
// in FP32. Input is host row-major [treal][w.cols] FP32; output [treal][w.rows].
void gpu_xmx_fp16_gemm(GpuBackend* gpu, const QuantTensor& w, const float* x_host,
                       uint32_t treal, float* y_host);

// Long-context attention on the GPU. Supports the model's head_dim=128,
// GQA and both KV formats. T queries start at absolute positions base_pos+t.
// local_layer points at this layer's local FP16 ring (K all kv heads, then V);
// global_layer points at this global group's INT4(g32) KV slab (K then V,
// per-head stride ctx*80). The result is [T][n_head][128] FP32.
bool gpu_attention_available(const GpuBackend* gpu);
bool gpu_attention(GpuBackend* gpu, bool is_local, uint32_t Treal, uint32_t base_pos,
                   uint32_t n_head, uint32_t n_kv, uint32_t gqa, uint32_t ring,
                   uint32_t n_swa, uint32_t ctx,
                   const float* q_host, const uint16_t* local_layer,
                   const uint8_t* global_layer, float* attn_host,
                   const uint32_t* sparse_positions = nullptr,
                   uint32_t sparse_count = 0, uint32_t sparse_tail_start = 0);

}  // namespace lnr
