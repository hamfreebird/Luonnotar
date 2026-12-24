// SPDX-FileCopyrightText: 2026 Luonnotar contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Minimal host-side shims needed by the reused XeStrata native MMVQ
// kernels (third_party/XeStrata-xe0.2.23-4, MIT/LGPL).  Luonnotar only
// uses the Q4_K/Q6_K decode bodies and supplies its own SYCL queue as the
// explicit stream.  The other IQ entry points are never called; their
// symbols exist only to satisfy the reused translation unit's dispatch.

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "kernels/xe/iq_gemv.hpp"

namespace strata::core {

Runtime& Runtime::get() {
    alignas(Runtime) static unsigned char storage[sizeof(Runtime)]{};
    return *reinterpret_cast<Runtime*>(storage);
}

sycl::queue& Runtime::stream(void* stream) {
    if (!stream) throw std::invalid_argument("Luonnotar MMVQ: null stream");
    return *static_cast<sycl::queue*>(stream);
}

}  // namespace strata::core

namespace strata::gpu {

bool is_capturing(void*) { return false; }

bool memset_async(void* dst, int value, size_t bytes, void* stream) {
    if (!dst || !stream) return false;
    try {
        static_cast<sycl::queue*>(stream)->memset(dst, value, bytes);
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace strata::gpu

namespace strata::kernels {

uint64_t iq_row_bytes(int /*type*/, int64_t /*n_in*/) { return 0; }

void gdn_set_silu_gate(bool) {}
bool gdn_silu_gate() { return false; }
void gdn_set_grouped_heads(bool) {}
bool gdn_grouped_heads() { return false; }

template <int TY>
void iq_gemv(const void*, const void*, float*, int, int, int, void*) {
    throw std::runtime_error("Luonnotar MMVQ: IQ kernels are not linked");
}

template void iq_gemv<7>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<16>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<17>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<18>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<19>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<21>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<22>(const void*, const void*, float*, int, int, int, void*);
template void iq_gemv<29>(const void*, const void*, float*, int, int, int, void*);

}  // namespace strata::kernels
