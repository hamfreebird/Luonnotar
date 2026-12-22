#include "engine.hpp"

#include "gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lnr {
namespace {

inline float p_silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float p_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float p_half_bits_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t p_float_to_half_bits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if ((bits & 0x7fffffffu) == 0) return sign;
    if (exp <= 0) { if (exp < -10) return sign; return (uint16_t)(sign | ((mant | 0x800000u) >> (1 - exp + 13))); }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    mant += 0xfffu + ((mant >> 13) & 1u);
    if (mant & 0x800000u) { mant = 0; ++exp; }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

inline void p_quantize_kv_int4(const float* src, uint8_t* entry, uint32_t head_dim) {
    const uint32_t groups = head_dim / 32;
    for (uint32_t g = 0; g < groups; ++g) {
        const float* s = src + g * 32;
        float lo = s[0], hi = s[0];
        for (uint32_t i = 1; i < 32; ++i) { lo = std::min(lo, s[i]); hi = std::max(hi, s[i]); }
        const float span = (hi - lo > 0.0f) ? (hi - lo) : std::fabs(hi);
        const uint16_t sc_bits = p_float_to_half_bits(std::max(span / 15.0f, 5.960464477539063e-8f));
        const float scale = p_half_bits_to_float(sc_bits);
        const uint16_t of_bits = p_float_to_half_bits(lo / scale);
        const float offset = p_half_bits_to_float(of_bits);
        std::memcpy(entry + head_dim / 2 + g * 4, &sc_bits, 2);
        std::memcpy(entry + head_dim / 2 + g * 4 + 2, &of_bits, 2);
        for (uint32_t i = 0; i < 16; ++i) {
            float q0 = std::nearbyintf(s[2 * i] / scale - offset);
            float q1 = std::nearbyintf(s[2 * i + 1] / scale - offset);
            q0 = std::max(0.0f, std::min(15.0f, q0));
            q1 = std::max(0.0f, std::min(15.0f, q1));
            entry[g * 16 + i] = (uint8_t)((int)q0 | ((int)q1 << 4));
        }
    }
}

inline void p_dequantize_kv_int4(const uint8_t* entry, float* dst, uint32_t head_dim) {
    const uint32_t groups = head_dim / 32;
    for (uint32_t g = 0; g < groups; ++g) {
        uint16_t sc_bits, of_bits;
        std::memcpy(&sc_bits, entry + head_dim / 2 + g * 4, 2);
        std::memcpy(&of_bits, entry + head_dim / 2 + g * 4 + 2, 2);
        const float scale = p_half_bits_to_float(sc_bits);
        const float offset = p_half_bits_to_float(of_bits);
        for (uint32_t i = 0; i < 16; ++i) {
            const uint8_t b = entry[g * 16 + i];
            dst[g * 32 + 2 * i] = ((float)(b & 0x0f) + offset) * scale;
            dst[g * 32 + 2 * i + 1] = ((float)(b >> 4) + offset) * scale;
        }
    }
}

}  // namespace

bool Session::eval_prefill_xmx(const std::vector<uint32_t>& input, std::string& err,
                               std::vector<float>* features, bool want_all_logits,
                               std::vector<float>* all_logits,
                               const float* mixed_embeddings, const uint8_t* mixed_mask,
                               uint32_t feature_tail_count) {
    const bool prof = std::getenv("LUONNOTAR_PROFILE") != nullptr;
    const auto prof_start = std::chrono::steady_clock::now();
    double prof_qu = 0.0, prof_gemm = 0.0, prof_attn = 0.0;
    auto secs_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    Engine& e = *engine;
    const auto& h = e.header;
    if (!e.gpu || !gpu_xmx_available(e.gpu)) { err = "XMX prefill backend unavailable"; return false; }
    if (want_all_logits && !all_logits) { err = "all_logits output buffer is missing"; return false; }
    const uint32_t Tmax = gpu_xmx_max_tokens(e.gpu);
    const uint32_t feature_count = feature_tail_count == 0
        ? (uint32_t)input.size() : std::min<uint32_t>(feature_tail_count, (uint32_t)input.size());
    const uint32_t feature_skip = (uint32_t)input.size() - feature_count;
    if (Tmax < 8) { err = "invalid XMX prefill batch capacity"; return false; }
    if ((uint64_t)n_past + input.size() > ctx) { err = "context is full"; return false; }
    for (uint32_t tok : input) if (tok >= h.n_vocab) { err = "token id out of vocabulary"; return false; }

    const uint32_t n_embd = h.n_embd, n_ffn = h.n_ffn, n_head = h.n_head, n_kv = h.n_head_kv;
    const uint32_t head_dim = h.head_dim, nd = n_head * head_dim, kv_dim = n_kv * head_dim;
    const uint32_t gqa = n_head / n_kv;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim);
    const uint32_t kmax = std::max(n_embd, n_ffn);
    const uint32_t groups_max = kmax / 256;
    float ffn_output_scale = 1.0f;
    if (const char* fs = std::getenv("LUONNOTAR_FFN_OUTPUT_SCALE")) {
        float v = std::strtof(fs, nullptr);
        if (v > 0.0f) ffn_output_scale = v;
    }

    std::vector<float> hid, hnorm, hq, hk, hv, hgate, hattn, htmp;
    std::vector<float> hfg, hfu, hfa;
    // Allocated lazily: small verification blocks use the CPU batch kernel and
    // never need this multi-megabyte XMX activation staging buffer. Avoiding
    // its zero-initialization/allocation on every DFlash round is measurable
    // in short-chat latency.
    std::vector<int8_t> bqx;
    std::vector<int32_t> bxsum;
    std::vector<float> bxscale;
    try {
        hid.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_embd);
        hnorm.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_embd);
        hq.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * nd);
        hk.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * kv_dim);
        hv.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * kv_dim);
        hgate.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * nd);
        hattn.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * nd);
        htmp.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_embd);
        hfg.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_ffn);
        hfu.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_ffn);
        hfa.resize((size_t)std::min(Tmax, (uint32_t)input.size()) * n_ffn);
    } catch (const std::bad_alloc&) {
        err = "out of memory allocating XMX prefill buffers"; return false;
    }

    auto quantize_upload = [&](const std::vector<float>& src, uint32_t Treal, uint32_t Tpad, uint32_t cols) {
        const auto qstart = std::chrono::steady_clock::now();
        const uint32_t groups = cols / 256;
        if (bqx.size() < (size_t)Tpad * cols) bqx.resize((size_t)Tpad * cols);
        if (bxsum.size() < (size_t)Tpad * groups) bxsum.resize((size_t)Tpad * groups);
        if (bxscale.size() < Tpad) bxscale.resize(Tpad);
        for (uint32_t t = 0; t < Treal; ++t) {
            quantize_input(src.data() + (size_t)t * cols, cols);
            std::memcpy(bqx.data() + (size_t)t * cols, qx.data(), cols);
            std::memcpy(bxsum.data() + (size_t)t * groups, xsum.data(), (size_t)groups * 4);
            bxscale[t] = act_scale;
        }
        for (uint32_t t = Treal; t < Tpad; ++t) {
            std::memset(bqx.data() + (size_t)t * cols, 0, cols);
            std::memset(bxsum.data() + (size_t)t * groups, 0, (size_t)groups * 4);
            bxscale[t] = 0.0f;
        }
        gpu_xmx_upload(e.gpu, bqx.data(), bxsum.data(), bxscale.data(), Tpad, Treal, cols);
        if (prof) prof_qu += secs_since(qstart);
    };
    auto getq = [&](const char* suffix, uint32_t il) -> QuantTensor {
        char name[96];
        std::snprintf(name, sizeof(name), "blk.%u.%s.weight", il, suffix);
        return e.get_quant(name);
    };

    uint32_t offset = 0;
    while (offset < input.size()) {
        const uint32_t Treal = std::min<uint32_t>(Tmax, (uint32_t)input.size() - offset);
        const uint32_t Tpad = (Treal + 31) / 32 * 32;
        const uint32_t base = n_past;
        const char* fp16_env = std::getenv("LUONNOTAR_XMX_FP16");
        const bool use_fp16_xmx = (Treal <= 16) && fp16_env && std::strcmp(fp16_env, "0") != 0;
        const bool use_cpu_batch = (Treal <= 16) && !use_fp16_xmx && !std::getenv("LUONNOTAR_NO_CPU_BATCH");
        auto gemm_prof = [&](const QuantTensor& w, const float* xin, float* y) {
            const auto gstart = std::chrono::steady_clock::now();
            if (use_fp16_xmx) gpu_xmx_fp16_gemm(e.gpu, w, xin, Treal, y);
            else if (use_cpu_batch) linear_w4a8_batch_fast(w, xin, Treal, y);
            else gpu_xmx_gemm(e.gpu, w, Tpad, Treal, y);
            if (prof) prof_gemm += secs_since(gstart);
        };

        // Embedding lookup for the chunk + the initial weightless RMSNorm.
        try {
            for (uint32_t t = 0; t < Treal; ++t) {
                float* dst = hid.data() + (size_t)t * n_embd;
                if (mixed_embeddings && (!mixed_mask || mixed_mask[offset + t])) {
                    std::memcpy(dst, mixed_embeddings + (size_t)(offset + t) * n_embd,
                                (size_t)n_embd * sizeof(float));
                } else {
                    const QuantTensor emb = e.get_quant("token_embd.weight");
                    if (emb.cols != n_embd || input[offset + t] >= emb.rows) {
                        err = "embedding shape mismatch"; return false;
                    }
                    const uint32_t tok = input[offset + t];
                    const uint8_t* ec = emb.codes + (uint64_t)tok * (n_embd / 2);
                    const float* es = emb.scales + (uint64_t)tok * emb.groups;
                    const float* eb = emb.biases + (uint64_t)tok * emb.groups;
                    for (uint32_t g = 0; g < emb.groups; ++g) {
                        const uint8_t* gc = ec + (uint64_t)g * 128;
                        for (uint32_t c = 0; c < 4; ++c) {
                            const uint8_t* pc = gc + c * 32;
                            for (uint32_t l = 0; l < 32; ++l) {
                                dst[g * 256 + c * 64 + l] = es[g] * (float)(pc[l] & 0x0fu) + eb[g];
                                dst[g * 256 + c * 64 + 32 + l] = es[g] * (float)(pc[l] >> 4) + eb[g];
                            }
                        }
                    }
                }
                rmsnorm(dst, nullptr, n_embd, h.rms_eps, hnorm.data());
                std::memcpy(dst, hnorm.data(), (size_t)n_embd * sizeof(float));
            }
        } catch (const std::exception& ex) { err = ex.what(); return false; }

        uint32_t layer_limit = h.n_layer;
        if (const char* lv = std::getenv("LUONNOTAR_LAYER_LIMIT")) {
            long n = std::atol(lv);
            if (n > 0 && n < (long)layer_limit) layer_limit = (uint32_t)n;
        }
        for (uint32_t il = 0; il < layer_limit; ++il) {
            if (approx_layer_skipped(il)) continue;
            const bool is_local = (il % 4u) != 3u;
            try {
                const float* attn_norm_w = e.get_f32("blk." + std::to_string(il) + ".attn_norm.weight");
                const float* q_norm_w = e.get_f32("blk." + std::to_string(il) + ".attn_q_norm.weight");
                const float* k_norm_w = e.get_f32("blk." + std::to_string(il) + ".attn_k_norm.weight");
                const float* post_attn_w = e.get_f32("blk." + std::to_string(il) + ".post_attention_norm.weight");
                const float* ffn_norm_w = e.get_f32("blk." + std::to_string(il) + ".ffn_norm.weight");
                const float* post_ffw_w = e.get_f32("blk." + std::to_string(il) + ".post_ffw_norm.weight");
                const QuantTensor wq = getq("attn_q", il), wk = getq("attn_k", il), wv = getq("attn_v", il);
                const QuantTensor wg = getq("attn_gate", il), wo = getq("attn_output", il);
                const QuantTensor wfg = getq("ffn_gate", il), wfu = getq("ffn_up", il), wfd = getq("ffn_down", il);

                // Pre-attention RMSNorm over the chunk, then one shared W4A8 activation quantization.
                for (uint32_t t = 0; t < Treal; ++t)
                    rmsnorm(hid.data() + (size_t)t * n_embd, attn_norm_w, n_embd, h.rms_eps, hnorm.data() + (size_t)t * n_embd);
                if (!use_cpu_batch && !use_fp16_xmx) quantize_upload(hnorm, Treal, Tpad, n_embd);
                gemm_prof(wq, hnorm.data(), hq.data());
                gemm_prof(wk, hnorm.data(), hk.data());
                gemm_prof(wv, hnorm.data(), hv.data());
                gemm_prof(wg, hnorm.data(), hgate.data());

                const auto attn_start = std::chrono::steady_clock::now();
                // First apply Q/K norm, RoPE and append every token's KV for
                // the chunk. ring has n_swa+256 slots, so this batched write
                // cannot evict a key still visible to an earlier query in the
                // same chunk.
                for (uint32_t t = 0; t < Treal; ++t) {
                    const uint32_t pos = base + t;
                    for (uint32_t i = 0; i < head_dim / 2; ++i) {
                        const float angle = (float)pos * inv_freq[i];
                        cos_tab[i] = std::cos(angle); sin_tab[i] = std::sin(angle);
                    }
                    float* qrow_t = hq.data() + (size_t)t * nd;
                    float* krow_t = hk.data() + (size_t)t * kv_dim;
                    apply_qknorm(qrow_t, n_head, q_norm_w, head_dim);
                    apply_qknorm(krow_t, n_kv, k_norm_w, head_dim);
                    if (is_local) {
                        apply_rope(qrow_t, n_head, head_dim);
                        apply_rope(krow_t, n_kv, head_dim);
                    }
                    if (is_local) {
                        const uint32_t slot = pos % ring;
                        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                            uint16_t* kp = local_kv.data() + ((((size_t)il * 2 + 0) * n_kv + kvh) * ring + slot) * head_dim;
                            uint16_t* vp = local_kv.data() + ((((size_t)il * 2 + 1) * n_kv + kvh) * ring + slot) * head_dim;
                            for (uint32_t d = 0; d < head_dim; ++d) {
                                kp[d] = p_float_to_half_bits(krow_t[kvh * head_dim + d]);
                                vp[d] = p_float_to_half_bits(hv[(size_t)t * kv_dim + kvh * head_dim + d]);
                            }
                        }
                    } else {
                        const uint32_t gidx = il / 4;
                        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                            uint8_t* ke = global_kv.data() + ((((size_t)gidx * 2 + 0) * n_kv + kvh) * ctx + pos) * 80;
                            uint8_t* ve = global_kv.data() + ((((size_t)gidx * 2 + 1) * n_kv + kvh) * ctx + pos) * 80;
                            p_quantize_kv_int4(krow_t + kvh * head_dim, ke, head_dim);
                            p_quantize_kv_int4(hv.data() + (size_t)t * kv_dim + kvh * head_dim, ve, head_dim);
                        }
                    }
                }
                bool gpu_attn_ok = false;
                const char* gpu_attn_env = std::getenv("LUONNOTAR_GPU_ATTENTION");
                if ((!gpu_attn_env || std::atoi(gpu_attn_env) != 0) && head_dim == 128 &&
                    e.gpu && gpu_attention_available(e.gpu)) {
                    if (is_local) {
                        const uint16_t* layer_local = local_kv.data() +
                            (size_t)il * 2 * n_kv * ring * head_dim;
                        gpu_attn_ok = gpu_attention(e.gpu, true, Treal, base, n_head, n_kv, gqa,
                                                    ring, h.n_swa, ctx, hq.data(), layer_local,
                                                    nullptr, hattn.data());
                    } else {
                        const uint8_t* layer_global = global_kv.data() +
                            (size_t)(il / 4) * 2 * n_kv * ctx * 80;
                        gpu_attn_ok = gpu_attention(e.gpu, false, Treal, base, n_head, n_kv, gqa,
                                                    ring, h.n_swa, ctx, hq.data(), nullptr,
                                                    layer_global, hattn.data(),
                                                    sparse_global_active ? sparse_global_positions.data() : nullptr,
                                                    sparse_global_active ? (uint32_t)sparse_global_positions.size() : 0u,
                                                    sparse_global_active ? sparse_global_tail_start : 0u);
                    }
                }
                if (!gpu_attn_ok) {
                for (uint32_t t = 0; t < Treal; ++t) {
                    const uint32_t pos = base + t;
                    const uint32_t start = is_local
                        ? ((pos + 1 > h.n_swa) ? pos + 1 - h.n_swa : 0u) : 0u;
                    const float* qrow_t = hq.data() + (size_t)t * nd;
                    float* attn_t = hattn.data() + (size_t)t * nd;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads((int)e.threads)
#endif
                    for (int64_t qh_i = 0; qh_i < (int64_t)n_head; ++qh_i) {
                        const uint32_t qh = (uint32_t)qh_i;
                        const float* qrow = qrow_t + (uint64_t)qh * head_dim;
                        const uint32_t kvh = qh / gqa;
                        float m = -std::numeric_limits<float>::infinity(), l = 0.0f;
                        float* arow = attn_t + (uint64_t)qh * head_dim;
                        for (uint32_t d = 0; d < head_dim; ++d) arow[d] = 0.0f;
                        float kbuf[256], vbuf[256];
                        if (is_local) {
                            for (uint32_t j = start; j <= pos; ++j) {
                                const uint32_t slot = j % ring;
                                const uint16_t* kp = local_kv.data() + ((((size_t)il * 2 + 0) * n_kv + kvh) * ring + slot) * head_dim;
                                const uint16_t* vp = local_kv.data() + ((((size_t)il * 2 + 1) * n_kv + kvh) * ring + slot) * head_dim;
                                float dot = 0.0f;
                                for (uint32_t d = 0; d < head_dim; ++d) {
                                    kbuf[d] = p_half_bits_to_float(kp[d]);
                                    vbuf[d] = p_half_bits_to_float(vp[d]);
                                    dot += qrow[d] * kbuf[d];
                                }
                                const float score = dot * attn_scale;
                                if (score > m) {
                                    const float alpha = std::exp(m - score);
                                    l = l * alpha + 1.0f;
                                    for (uint32_t d = 0; d < head_dim; ++d) arow[d] = arow[d] * alpha + vbuf[d];
                                    m = score;
                                } else {
                                    const float p = std::exp(score - m);
                                    l += p;
                                    for (uint32_t d = 0; d < head_dim; ++d) arow[d] += p * vbuf[d];
                                }
                            }
                        } else {
                            const uint32_t gidx = il / 4;
                            for (uint32_t j = start; j <= pos; ++j) {
                                const uint8_t* ke = global_kv.data() + ((((size_t)gidx * 2 + 0) * n_kv + kvh) * ctx + j) * 80;
                                const uint8_t* ve = global_kv.data() + ((((size_t)gidx * 2 + 1) * n_kv + kvh) * ctx + j) * 80;
                                p_dequantize_kv_int4(ke, kbuf, head_dim);
                                p_dequantize_kv_int4(ve, vbuf, head_dim);
                                float dot = 0.0f;
                                for (uint32_t d = 0; d < head_dim; ++d) dot += qrow[d] * kbuf[d];
                                const float score = dot * attn_scale;
                                if (score > m) {
                                    const float alpha = std::exp(m - score);
                                    l = l * alpha + 1.0f;
                                    for (uint32_t d = 0; d < head_dim; ++d) arow[d] = arow[d] * alpha + vbuf[d];
                                    m = score;
                                } else {
                                    const float p = std::exp(score - m);
                                    l += p;
                                    for (uint32_t d = 0; d < head_dim; ++d) arow[d] += p * vbuf[d];
                                }
                            }
                        }
                        const float inv_l = 1.0f / l;
                        for (uint32_t d = 0; d < head_dim; ++d) arow[d] *= inv_l;
                    }
                }
                }
                if (prof) prof_attn += secs_since(attn_start);
                for (size_t i = 0; i < (size_t)Treal * nd; ++i) hattn[i] *= p_sigmoid(hgate[i]);
                if (!use_cpu_batch && !use_fp16_xmx) quantize_upload(hattn, Treal, Tpad, nd);
                gemm_prof(wo, hattn.data(), htmp.data());
                for (uint32_t t = 0; t < Treal; ++t) {
                    rmsnorm(htmp.data() + (size_t)t * n_embd, nullptr, n_embd, h.post_eps, hnorm.data());
                    for (uint32_t i = 0; i < n_embd; ++i) hid[(size_t)t * n_embd + i] += hnorm[i] * post_attn_w[i];
                }
                if (!approx_ffn_skipped(il)) {
                    for (uint32_t t = 0; t < Treal; ++t)
                        rmsnorm(hid.data() + (size_t)t * n_embd, ffn_norm_w, n_embd, h.rms_eps, hnorm.data() + (size_t)t * n_embd);
                    if (!use_cpu_batch && !use_fp16_xmx) quantize_upload(hnorm, Treal, Tpad, n_embd);
                    gemm_prof(wfg, hnorm.data(), hfg.data());
                    gemm_prof(wfu, hnorm.data(), hfu.data());
                    for (size_t i = 0; i < (size_t)Treal * n_ffn; ++i) hfa[i] = p_silu(hfg[i]) * hfu[i];
                    if (!use_cpu_batch && !use_fp16_xmx) quantize_upload(hfa, Treal, Tpad, n_ffn);
                    gemm_prof(wfd, hfa.data(), htmp.data());
                for (uint32_t t = 0; t < Treal; ++t) {
                    rmsnorm(htmp.data() + (size_t)t * n_embd, nullptr, n_embd, h.post_eps, hnorm.data());
                    for (uint32_t i = 0; i < n_embd; ++i)
                        hid[(size_t)t * n_embd + i] += ffn_output_scale * hnorm[i] * post_ffw_w[i];
                }
                }
                if (features) {
                    for (uint32_t c = 0; c < kCaptureLayerCount; ++c) {
                        if (il != kCaptureLayers[c]) continue;
                        for (uint32_t t = 0; t < Treal; ++t) {
                            const uint32_t feature_pos = offset + t;
                            if (feature_pos < feature_skip) continue;
                            std::memcpy(features->data() + ((size_t)(feature_pos - feature_skip) * kCaptureLayerCount + c) * n_embd,
                                        hid.data() + (size_t)t * n_embd, (size_t)n_embd * sizeof(float));
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("XMX prefill layer ") + std::to_string(il) + ": " + ex.what();
                return false;
            }
        }

        // Commit the chunk's token history only after all layers succeeded.
        n_past += Treal;
        tokens.insert(tokens.end(), input.begin() + offset, input.begin() + offset + Treal);

        // Final norm + lm_head: last token by default, or every token for verification.
        if (want_all_logits || offset + Treal == input.size()) {
            try {
                const float* out_norm_w = e.get_f32("output_norm.weight");
                const QuantTensor wout = e.get_quant("output.weight");
                const float softcap = h.logit_softcap;
                const float mul = h.output_multiplier;
                if (want_all_logits && (use_cpu_batch || use_fp16_xmx)) {
                    std::vector<float> norm_all((size_t)Treal * n_embd);
                    for (uint32_t t = 0; t < Treal; ++t)
                        rmsnorm(hid.data() + (size_t)t * n_embd, out_norm_w, n_embd, h.rms_eps,
                                norm_all.data() + (size_t)t * n_embd);
                    std::vector<float> lg_all((size_t)Treal * h.n_vocab);
                    linear_w4a8_batch_fast(wout, norm_all.data(), Treal, lg_all.data());
                    for (uint32_t t = 0; t < Treal; ++t) {
                        float* row = lg_all.data() + (size_t)t * h.n_vocab;
                        if (softcap > 0.0f) {
                            for (uint32_t i = 0; i < h.n_vocab; ++i)
                                row[i] = softcap * std::tanh(row[i] * mul / softcap);
                        } else {
                            for (uint32_t i = 0; i < h.n_vocab; ++i) row[i] *= mul;
                        }
                        std::memcpy(all_logits->data() + (size_t)(offset + t) * h.n_vocab, row,
                                    (size_t)h.n_vocab * sizeof(float));
                        if (t + 1 == Treal) std::memcpy(logits.data(), row, (size_t)h.n_vocab * sizeof(float));
                    }
                    last_logits_count = h.n_vocab;
                    offset += Treal;
                    continue;
                }
                const uint32_t first_t = want_all_logits ? 0u : Treal - 1;
                for (uint32_t t = first_t; t < Treal; ++t) {
                    rmsnorm(hid.data() + (size_t)t * n_embd, out_norm_w, n_embd, h.rms_eps, hnorm.data());
                    linear_w4a8(wout, hnorm.data(), logits.data());
                    if (softcap > 0.0f) {
                        for (uint32_t i = 0; i < h.n_vocab; ++i) logits[i] = softcap * std::tanh(logits[i] * mul / softcap);
                    } else {
                        for (uint32_t i = 0; i < h.n_vocab; ++i) logits[i] *= mul;
                    }
                    if (want_all_logits) {
                        std::memcpy(all_logits->data() + (size_t)(offset + t) * h.n_vocab, logits.data(),
                                    (size_t)h.n_vocab * sizeof(float));
                    }
                }
                last_logits_count = h.n_vocab;
            } catch (const std::exception& ex) {
                err = std::string("XMX prefill final logits: ") + ex.what();
                return false;
            }
        }
        offset += Treal;
    }
    if (prof) {
        std::fprintf(stderr, "[xmx-profile] tokens=%zu total=%.3fs gemm=%.3fs quant+upload=%.3fs attn=%.3fs other=%.3fs\n",
                     input.size(), secs_since(prof_start), prof_gemm, prof_qu, prof_attn,
                     secs_since(prof_start) - prof_gemm - prof_qu - prof_attn);
    }
    return true;
}

}  // namespace lnr
