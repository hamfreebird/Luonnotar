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

}  // namespace lnr
