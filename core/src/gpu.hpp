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

}  // namespace lnr
