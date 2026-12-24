#include "luonnotar/quant.hpp"

#include <cstring>

namespace luonnotar::quant {
namespace {

float fp16_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            // Normalize a half subnormal.
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400) == 0) { m <<= 1; --e; }
            m &= 0x3ff;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float e8m0_to_float_half(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

} // namespace

const char* type_name(Type type) {
    switch (type) {
        case Type::F32: return "F32";
        case Type::F16: return "F16";
        case Type::Q5_0: return "Q5_0";
        case Type::Q4_K: return "Q4_K";
        case Type::Q6_K: return "Q6_K";
        case Type::BF16: return "BF16";
        case Type::MXFP4: return "MXFP4";
    }
    return "unknown";
}

size_t block_elements(Type type) {
    switch (type) {
        case Type::F32: case Type::F16: case Type::BF16: return 1;
        case Type::Q5_0: return 32;
        case Type::Q4_K: case Type::Q6_K: return QK_K;
        case Type::MXFP4: return 32;
    }
    return 0;
}

size_t block_bytes(Type type) {
    switch (type) {
        case Type::F32: return 4;
        case Type::F16: return 2;
        case Type::Q5_0: return sizeof(BlockQ5_0);
        case Type::Q4_K: return sizeof(BlockQ4_K);
        case Type::Q6_K: return sizeof(BlockQ6_K);
        case Type::BF16: return 2;
        case Type::MXFP4: return sizeof(BlockMXFP4);
    }
    return 0;
}

size_t row_bytes(Type type, int64_t n_elements) {
    if (n_elements < 0) return 0;
    const size_t be = block_elements(type);
    if (be == 0 || (size_t)n_elements % be != 0) return 0;
    return (size_t)n_elements / be * block_bytes(type);
}

bool is_supported(Type type) {
    switch (type) {
        case Type::F32: case Type::F16: case Type::BF16: case Type::Q5_0:
        case Type::Q4_K: case Type::Q6_K: case Type::MXFP4:
            return true;
    }
    return false;
}

bool dequantize_row(Type type, const uint8_t* src, float* dst, int64_t n_elements) {
    if (!src || !dst || n_elements < 0) return false;
    const size_t be = block_elements(type);
    if (be == 0 || (size_t)n_elements % be != 0) return false;
    const int64_t nb = n_elements / (int64_t)be;

    switch (type) {
        case Type::F32:
            std::memcpy(dst, src, (size_t)n_elements * sizeof(float));
            return true;
        case Type::F16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_elements; ++i) dst[i] = fp16_to_float(h[i]);
            return true;
        }
        case Type::BF16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_elements; ++i) {
                const uint32_t bits = static_cast<uint32_t>(h[i]) << 16;
                std::memcpy(&dst[i], &bits, sizeof(bits));
            }
            return true;
        }
        case Type::Q5_0: {
            const auto* b = reinterpret_cast<const BlockQ5_0*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_float(b[i].d);
                uint32_t qh;
                std::memcpy(&qh, b[i].qh, sizeof(qh));
                float* y = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t h0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
                    const uint8_t h1 = (uint8_t)(((qh >> (j + 12))) & 0x10);
                    const int32_t x0 = ((b[i].qs[j] & 0x0f) | h0) - 16;
                    const int32_t x1 = ((b[i].qs[j] >> 4) | h1) - 16;
                    y[j] = x0 * d;
                    y[j + 16] = x1 * d;
                }
            }
            return true;
        }
        case Type::Q4_K: {
            const auto* b = reinterpret_cast<const BlockQ4_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fp16_to_float(b[i].d);
                const float mn = fp16_to_float(b[i].dmin);
                const uint8_t* q = b[i].qs;
                float* y = dst + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, b[i].scales, sc, m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, b[i].scales, sc, m);
                    const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0x0f) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }
        case Type::Q6_K: {
            const auto* b = reinterpret_cast<const BlockQ6_K*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                float* y = dst + i * 256;
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t* sc = b[i].scales;
                const float d = fp16_to_float(b[i].d);
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t)((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0]  = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        case Type::MXFP4: {
            static constexpr int8_t kvalues[16] = {
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
            };
            const auto* b = reinterpret_cast<const BlockMXFP4*>(src);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = e8m0_to_float_half(b[i].e);
                float* y = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    y[j] = kvalues[b[i].qs[j] & 0x0f] * d;
                    y[j + 16] = kvalues[b[i].qs[j] >> 4] * d;
                }
            }
            return true;
        }
    }
    return false;
}

} // namespace luonnotar::quant
