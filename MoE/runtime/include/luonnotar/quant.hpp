#pragma once

#include <cstddef>
#include <cstdint>

namespace luonnotar::quant {

enum class Type : uint32_t {
    F32 = 0,
    F16 = 1,
    Q5_0 = 6,
    Q4_K = 12,
    Q6_K = 14,
    BF16 = 30,
    MXFP4 = 39,
};

constexpr int QK_K = 256;
constexpr int QK_MXFP4 = 32;

#pragma pack(push, 1)
struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ5_0) == 22);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ6_K) == 210);
static_assert(sizeof(BlockMXFP4) == 17);

const char* type_name(Type type);
size_t block_elements(Type type);
size_t block_bytes(Type type);
size_t row_bytes(Type type, int64_t n_elements);
bool is_supported(Type type);

// Portable scalar dequantization. These functions are the correctness
// references for the fused/AVX2/SYCL kernels and are intentionally not used
// on the hot path once an optimized kernel exists.
bool dequantize_row(Type type, const uint8_t* src, float* dst, int64_t n_elements);

} // namespace luonnotar::quant
