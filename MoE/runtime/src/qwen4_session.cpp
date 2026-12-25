#include "luonnotar/qwen4_session.hpp"

#include "luonnotar/linalg.hpp"
#include "luonnotar/quant.hpp"

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif

#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
#include <sycl/sycl.hpp>
#include "strata/kernels/native_gdn.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace luonnotar::qwen4 {
namespace {

constexpr int kE = 2048;
constexpr int kHC = 4;
constexpr int kHCD = kHC * kE;
constexpr int kHCLR = 256;
constexpr int kFF = 512;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kHeads = 16;
constexpr int kKV = 2;
constexpr int kHeadDim = 256;
constexpr int kRopeDim = 64;
constexpr int kGDNKHeads = 16;
constexpr int kGDNVHeads = 32;
constexpr int kGDNState = 128;
constexpr int kGDNConv = 4;
constexpr int kGDNConvDim = 8192;
constexpr int kPleHeads = 16;
constexpr int kPleDim = 128;
constexpr int kPleEmbDim = kPleHeads * kPleDim;
constexpr int kPleConvKernel = 4;
constexpr int kPleHistoryRows = 9;

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu_f(float x) { return x * sigmoid_f(x); }
float softplus_f(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void rms_norm(const float* x, const float* w, int64_t n, float eps, float* y) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

void group_rms_norm(const float* x, const float* w, int n_embd, int n_stream, float eps, float* y) {
    for (int s = 0; s < n_stream; ++s) {
        rms_norm(x + s * n_embd, w + s * n_embd, n_embd, eps, y + s * n_embd);
    }
}

void l2_norm_eps(const float* x, int64_t n, float eps, float* y) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale;
}

bool linear_full(const Model& m, const gguf::TensorInfo* w, const float* x, float* y, std::string& err) {
    quant::Type type;
    if (!w || !linalg::type_from_gguf(w->type_id, type)) {
        err = "qwen4 linear: unsupported or missing tensor";
        return false;
    }
    if (w->dims.size() < 2) {
        if (w->dims.size() == 1) {
            // 1D tensors are used as row vectors by the caller (e.g. shared gate).
        } else {
            err = "qwen4 linear: tensor has no columns";
            return false;
        }
    }
    const int64_t cols = static_cast<int64_t>(w->dims[0]);
    uint64_t rows = 1;
    for (size_t i = 1; i < w->dims.size(); ++i) rows *= w->dims[i];
    const uint8_t* src = m.ptr(*w);
    if (!src) {
        err = "qwen4 linear: tensor is outside the mapped file";
        return false;
    }
    return linalg::linear_raw_f32(type, src, static_cast<int64_t>(rows), cols, x, y, 1, err);
}

bool linear_rows(const Model& m, const gguf::TensorInfo* w, uint64_t row0, int64_t rows,
                 const float* x, float* y, std::string& err) {
    quant::Type type;
    if (!w || !linalg::type_from_gguf(w->type_id, type)) {
        err = "qwen4 linear_rows: unsupported or missing tensor";
        return false;
    }
    const int64_t cols = static_cast<int64_t>(w->dims[0]);
    uint64_t total_rows = 1;
    for (size_t i = 1; i < w->dims.size(); ++i) total_rows *= w->dims[i];
    if (row0 > total_rows || static_cast<uint64_t>(rows) > total_rows - row0) {
        err = "qwen4 linear_rows: row range outside tensor";
        return false;
    }
    const size_t rb = quant::row_bytes(type, cols);
    if (rb == 0) {
        err = "qwen4 linear_rows: unsupported row geometry";
        return false;
    }
    const uint8_t* base = m.ptr(*w);
    if (!base) {
        err = "qwen4 linear_rows: tensor is outside the mapped file";
        return false;
    }
    return linalg::linear_raw_f32(type, base + static_cast<size_t>(row0) * rb, rows, cols, x, y, 1, err);
}

void apply_imrope(float* x, int n_heads, int head_dim, int n_rot, int pos, float freq_base) {
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    for (int h = 0; h < n_heads; ++h) {
        float* v = x + h * head_dim;
        float theta = static_cast<float>(pos);
        for (int i = 0; i < n_rot / 2; ++i) {
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            const float a = v[i];
            const float b = v[i + n_rot / 2];
            v[i] = a * c - b * s;
            v[i + n_rot / 2] = a * s + b * c;
            theta *= theta_scale;
        }
    }
}

#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
struct HcDeviceScratch {
    sycl::queue* q = nullptr;
    float* dx = nullptr;
    float* dgamma = nullptr;
    float* dxn = nullptr;
    float* dlo_raw = nullptr;
    float* dlo = nullptr;
    float* dgate = nullptr;
    float* dmixed = nullptr;
    float* dinject = nullptr;
    bool ready = false;

    bool init(std::string& err) {
        if (ready) return true;
        std::string e;
        void* p = sycl_backend::queue_ptr(e);
        if (!p) { err = e; return false; }
        q = static_cast<sycl::queue*>(p);
        dx = sycl::malloc_device<float>(static_cast<size_t>(kHCD), *q);
        dgamma = sycl::malloc_device<float>(static_cast<size_t>(kHCD), *q);
        dxn = sycl::malloc_device<float>(static_cast<size_t>(kHCD), *q);
        dlo_raw = sycl::malloc_device<float>(static_cast<size_t>(kHCLR + kHC), *q);
        dlo = sycl::malloc_device<float>(static_cast<size_t>(kHCLR), *q);
        dgate = sycl::malloc_device<float>(static_cast<size_t>(kHCD), *q);
        dmixed = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        dinject = sycl::malloc_device<float>(static_cast<size_t>(kHC), *q);
        if (!dx || !dgamma || !dxn || !dlo_raw || !dlo || !dgate || !dmixed || !dinject) {
            err = "qwen4 hc device: scratch allocation failed";
            return false;
        }
        ready = true;
        return true;
    }
};

HcDeviceScratch& hc_scratch(std::string& err) {
    static HcDeviceScratch s;
    s.init(err);
    return s;
}

bool hc_mix_device(const Model& m, const float* x, const gguf::TensorInfo* w_norm,
                   const gguf::TensorInfo* w_up, const gguf::TensorInfo* w_down_inject,
                   std::vector<float>& mixed, std::array<float, kHC>& inject,
                   std::string& err) {
    const float* gamma = reinterpret_cast<const float*>(m.ptr(*w_norm));
    if (!gamma) {
        err = "qwen4 hc device: norm tensor outside mapping";
        return false;
    }
    HcDeviceScratch& s = hc_scratch(err);
    if (!s.ready) return false;
    uint64_t down_rows = 1;
    for (size_t i = 1; i < w_down_inject->dims.size(); ++i)
        down_rows *= w_down_inject->dims[i];
    if (down_rows != kHCLR && down_rows != kHCLR + kHC) {
        err = "qwen4 hc device: unexpected down projection row count";
        return false;
    }
    sycl::queue& q = *s.q;
    q.memcpy(s.dx, x, static_cast<size_t>(kHCD) * sizeof(float));
    q.memcpy(s.dgamma, gamma, static_cast<size_t>(kHCD) * sizeof(float));
    const float eps = m.hp.f_norm_rms_eps;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kHC) * 256, 256),
                   [=](sycl::nd_item<1> it) {
        const int stream = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const float* src = s.dx + stream * kE;
        float ss = 0.0f;
        for (int c = tid; c < kE; c += 256) ss += src[c] * src[c];
        const float total = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(total / static_cast<float>(kE) + eps);
        float* dst = s.dxn + stream * kE;
        const float* g = s.dgamma + stream * kE;
        for (int c = tid; c < kE; c += 256) dst[c] = src[c] * inv * g[c];
    });
    if (!sycl_backend::gemv_qk_device(w_down_inject->type_id, m.ptr(*w_down_inject),
                                      static_cast<int64_t>(down_rows), kHCD,
                                      s.dxn, s.dlo_raw, err)) return false;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kHCLR)), [=](sycl::id<1> i) {
        const float v = s.dlo_raw[i[0]] * (1.0f / static_cast<float>(kHC));
        s.dlo[i[0]] = v / (1.0f + sycl::exp(-v));
    });
    if (down_rows == kHCLR + kHC) {
        q.parallel_for(sycl::range<1>(static_cast<size_t>(kHC)), [=](sycl::id<1> i) {
            s.dinject[i[0]] = s.dlo_raw[kHCLR + i[0]] * (1.0f / static_cast<float>(kHC));
        });
    }
    if (!sycl_backend::gemv_qk_device(w_up->type_id, m.ptr(*w_up),
                                      kHCD, kHCLR, s.dlo, s.dgate, err)) return false;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kE)), [=](sycl::id<1> i) {
        const int c = static_cast<int>(i[0]);
        float sum = 0.0f;
        for (int stream = 0; stream < kHC; ++stream) {
            const float v = s.dgate[stream * kE + c];
            sum += s.dxn[stream * kE + c] / (1.0f + sycl::exp(-v));
        }
        s.dmixed[c] = sum * (1.0f / static_cast<float>(kHC));
    });
    mixed.resize(kE);
    q.memcpy(mixed.data(), s.dmixed, static_cast<size_t>(kE) * sizeof(float));
    if (down_rows == kHCLR + kHC)
        q.memcpy(inject.data(), s.dinject, static_cast<size_t>(kHC) * sizeof(float));
    q.wait();
    if (down_rows == kHCLR) inject.fill(0.0f);
    return true;
}
#endif

bool hc_mix(const Model& m, const float* x, const gguf::TensorInfo* w_norm,
            const gguf::TensorInfo* w_up, const gguf::TensorInfo* w_down_inject,
            std::vector<float>& mixed, std::array<float, kHC>& inject, std::string& err) {
#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
    static const bool hc_device = [] {
        const char* s = std::getenv("LUONNOTAR_HC_DEVICE");
        return s && std::atoi(s) != 0;
    }();
    if (hc_device && (w_down_inject->type_id == 12 || w_down_inject->type_id == 14) &&
        (w_up->type_id == 12 || w_up->type_id == 14)) {
        return hc_mix_device(m, x, w_norm, w_up, w_down_inject, mixed, inject, err);
    }
#endif
    const float* gamma = reinterpret_cast<const float*>(m.ptr(*w_norm));
    if (!gamma) {
        err = "qwen4 hc_mix: norm tensor outside mapping";
        return false;
    }
    std::vector<float> xn(kHCD);
    group_rms_norm(x, gamma, kE, kHC, m.hp.f_norm_rms_eps, xn.data());

    std::vector<float> lo_inject(kHCD == 0 ? 0 : (256 + kHC));
    if (!linear_full(m, w_down_inject, xn.data(), lo_inject.data(), err)) return false;
    for (float& v : lo_inject) v *= 1.0f / static_cast<float>(kHC);

    std::vector<float> lo(256);
    for (int i = 0; i < 256; ++i) lo[i] = silu_f(lo_inject[i]);
    std::vector<float> gate(kHCD);
    if (!linear_full(m, w_up, lo.data(), gate.data(), err)) return false;

    mixed.assign(kE, 0.0f);
    for (int s = 0; s < kHC; ++s) {
        for (int c = 0; c < kE; ++c) {
            mixed[c] += xn[s * kE + c] * sigmoid_f(gate[s * kE + c]);
        }
    }
    for (float& v : mixed) v *= 1.0f / static_cast<float>(kHC);
    for (int s = 0; s < kHC; ++s) inject[s] = lo_inject[256 + s];
    return true;
}

void hc_combine(float* residual, const float* block_out, const std::array<float, kHC>& inject) {
    for (int s = 0; s < kHC; ++s) {
        const float w = 2.0f * sigmoid_f(inject[s]);
        float* r = residual + s * kE;
        for (int c = 0; c < kE; ++c) r[c] += w * block_out[c];
    }
}

#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
struct GdnDeviceScratch {
    sycl::queue* q = nullptr;
    float* dx = nullptr;
    float* dqkvz = nullptr;
    float* dba = nullptr;
    float* dconv = nullptr;
    float* dqn = nullptr;
    float* dkn = nullptr;
    float* ddecay = nullptr;
    float* dbeta = nullptr;
    float* dhead = nullptr;
    float* dout = nullptr;
    float* dconvw = nullptr;
    float* ddt = nullptr;
    float* da = nullptr;
    float* dnorm = nullptr;
    bool ready = false;

    bool init(std::string& err) {
        if (ready) return true;
        std::string e;
        void* p = sycl_backend::queue_ptr(e);
        if (!p) { err = e; return false; }
        q = static_cast<sycl::queue*>(p);
        dx = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        dqkvz = sycl::malloc_device<float>(static_cast<size_t>(kGDNConvDim + kGDNVHeads * kGDNState), *q);
        dba = sycl::malloc_device<float>(static_cast<size_t>(2 * kGDNVHeads), *q);
        dconv = sycl::malloc_device<float>(static_cast<size_t>(kGDNConvDim), *q);
        dqn = sycl::malloc_device<float>(static_cast<size_t>(kGDNKHeads * kGDNState), *q);
        dkn = sycl::malloc_device<float>(static_cast<size_t>(kGDNKHeads * kGDNState), *q);
        ddecay = sycl::malloc_device<float>(static_cast<size_t>(kGDNVHeads), *q);
        dbeta = sycl::malloc_device<float>(static_cast<size_t>(kGDNVHeads), *q);
        dhead = sycl::malloc_device<float>(static_cast<size_t>(kGDNVHeads * kGDNState), *q);
        dout = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        dconvw = sycl::malloc_device<float>(static_cast<size_t>(kGDNConvDim) * kGDNConv, *q);
        ddt = sycl::malloc_device<float>(static_cast<size_t>(kGDNVHeads), *q);
        da = sycl::malloc_device<float>(static_cast<size_t>(kGDNVHeads), *q);
        dnorm = sycl::malloc_device<float>(static_cast<size_t>(kGDNState), *q);
        if (!dx || !dqkvz || !dba || !dconv || !dqn || !dkn || !ddecay || !dbeta ||
            !dhead || !dout || !dconvw || !ddt || !da || !dnorm) {
            err = "qwen4 gdn device: scratch allocation failed";
            return false;
        }
        ready = true;
        return true;
    }
};

GdnDeviceScratch& gdn_scratch(std::string& err) {
    static GdnDeviceScratch s;
    s.init(err);
    return s;
}

bool gdn_forward_device(const Model& m, const LayerTensors& l, const float* x,
                        std::vector<float>& conv_state, std::vector<float>& ssm_state,
                        void*& dev_conv_state, void*& dev_ssm_state,
                        float* out, std::string& err) {
    GdnDeviceScratch& s = gdn_scratch(err);
    if (!s.ready) return false;
    sycl::queue& q = *s.q;
    if (!dev_conv_state || !dev_ssm_state) {
        for (float v : ssm_state) {
            if (v != 0.0f) {
                err = "qwen4 gdn device: device path expects zero-initialised state";
                return false;
            }
        }
        dev_conv_state = sycl::malloc_device<float>(static_cast<size_t>(kGDNConv - 1) * kGDNConvDim, q);
        dev_ssm_state = sycl::malloc_device<float>(
            static_cast<size_t>(kGDNVHeads) * kGDNState * kGDNState, q);
        if (!dev_conv_state || !dev_ssm_state) {
            err = "qwen4 gdn device: state allocation failed";
            return false;
        }
        q.memcpy(dev_conv_state, conv_state.data(),
                 static_cast<size_t>(kGDNConv - 1) * kGDNConvDim * sizeof(float));
        q.memset(dev_ssm_state, 0,
                 static_cast<size_t>(kGDNVHeads) * kGDNState * kGDNState * sizeof(float));
    }
    const float* conv_w = reinterpret_cast<const float*>(m.ptr(*l.ssm_conv1d));
    const float* ssm_dt = reinterpret_cast<const float*>(m.ptr(*l.ssm_dt));
    const float* ssm_a = reinterpret_cast<const float*>(m.ptr(*l.ssm_a));
    const float* ssm_norm = reinterpret_cast<const float*>(m.ptr(*l.ssm_norm));
    if (!conv_w || !ssm_dt || !ssm_a || !ssm_norm) {
        err = "qwen4 gdn device: scalar/norm/conv tensor outside mapping";
        return false;
    }
    q.memcpy(s.dx, x, static_cast<size_t>(kE) * sizeof(float));
    q.memcpy(s.dconvw, conv_w,
             static_cast<size_t>(kGDNConvDim) * kGDNConv * sizeof(float));
    q.memcpy(s.ddt, ssm_dt, static_cast<size_t>(kGDNVHeads) * sizeof(float));
    q.memcpy(s.da, ssm_a, static_cast<size_t>(kGDNVHeads) * sizeof(float));
    q.memcpy(s.dnorm, ssm_norm, static_cast<size_t>(kGDNState) * sizeof(float));
    const int qkvz_rows = kGDNConvDim + kGDNVHeads * kGDNState;
    if (!sycl_backend::gemv_qk_device(l.wqkv_z->type_id, m.ptr(*l.wqkv_z),
                                      qkvz_rows, kE, s.dx, s.dqkvz, err)) return false;
    if (!sycl_backend::gemv_qk_device(l.ssm_beta_alpha->type_id, m.ptr(*l.ssm_beta_alpha),
                                      2 * kGDNVHeads, kE, s.dx, s.dba, err)) return false;
    float* dcs = static_cast<float*>(dev_conv_state);
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kGDNConvDim)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float acc = s.dconvw[static_cast<size_t>(c) * kGDNConv + 0] * dcs[c];
        acc += s.dconvw[static_cast<size_t>(c) * kGDNConv + 1] * dcs[kGDNConvDim + c];
        acc += s.dconvw[static_cast<size_t>(c) * kGDNConv + 2] * dcs[2 * kGDNConvDim + c];
        acc += s.dconvw[static_cast<size_t>(c) * kGDNConv + 3] * s.dqkvz[c];
        s.dconv[c] = acc / (1.0f + sycl::exp(-acc));
        dcs[c] = dcs[kGDNConvDim + c];
        dcs[kGDNConvDim + c] = dcs[2 * kGDNConvDim + c];
        dcs[2 * kGDNConvDim + c] = s.dqkvz[c];
    });
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2 * kGDNKHeads) * kGDNState, kGDNState),
                   [=](sycl::nd_item<1> it) {
        const int h = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_local_linear_id());
        const int src_h = h < kGDNKHeads ? h : (h - kGDNKHeads);
        const int src_off = (h < kGDNKHeads ? 0 : kGDNKHeads * kGDNState) + src_h * kGDNState;
        const float v = s.dconv[src_off + j];
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        const float normed = v / sycl::sqrt(ss + 1e-6f);
        if (h < kGDNKHeads) s.dqn[h * kGDNState + j] = normed;
        else s.dkn[(h - kGDNKHeads) * kGDNState + j] = normed;
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kGDNVHeads)), [=](sycl::id<1> id) {
        const int h = static_cast<int>(id[0]);
        const float a = s.dba[kGDNVHeads + h] + s.ddt[h];
        const float soft = a > 20.0f ? a : sycl::log(1.0f + sycl::exp(a));
        // native_gdn_step applies exp() to this log-discount itself.
        s.ddecay[h] = soft * s.da[h];
        s.dbeta[h] = 1.0f / (1.0f + sycl::exp(-s.dba[h]));
    });
    strata::kernels::GdnShapes shape{};
    shape.S = kGDNState;
    shape.h_k = kGDNKHeads;
    shape.h_v = kGDNVHeads;
    strata::kernels::native_gdn_step(
        static_cast<float*>(dev_ssm_state), s.dqn, s.dkn,
        s.dconv + static_cast<size_t>(2 * kGDNKHeads) * kGDNState,
        s.ddecay, s.dbeta, s.dhead, shape, static_cast<void*>(&q));
    const float rms_eps = m.hp.f_norm_rms_eps;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kGDNVHeads) * kGDNState, kGDNState),
                   [=](sycl::nd_item<1> it) {
        const int h = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_local_linear_id());
        float* oh = s.dhead + h * kGDNState;
        const float v = oh[j];
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        const float normed = v / sycl::sqrt(ss / static_cast<float>(kGDNState) +
                                            rms_eps);
        const float z = s.dqkvz[kGDNConvDim + h * kGDNState + j];
        oh[j] = normed * s.dnorm[j] / (1.0f + sycl::exp(-z));
    });
    if (!sycl_backend::gemv_qk_device(l.ssm_out->type_id, m.ptr(*l.ssm_out),
                                      kE, kGDNVHeads * kGDNState, s.dhead, s.dout, err))
        return false;
    q.memcpy(out, s.dout, static_cast<size_t>(kE) * sizeof(float));
    q.wait();
    return true;
}
#endif

bool gdn_forward(const Model& m, const LayerTensors& l, const float* x,
                 std::vector<float>& conv_state, std::vector<float>& ssm_state,
                 void*& dev_conv_state, void*& dev_ssm_state,
                 float* out, std::string& err) {
#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
    static const bool gdn_device = [] {
        const char* s = std::getenv("LUONNOTAR_GDN_DEVICE");
        return s && std::atoi(s) != 0;
    }();
    auto qk = [](uint32_t t) { return t == 12 || t == 14; };
    if (gdn_device && qk(l.wqkv_z->type_id) && qk(l.ssm_beta_alpha->type_id) &&
        qk(l.ssm_out->type_id)) {
        return gdn_forward_device(m, l, x, conv_state, ssm_state,
                                  dev_conv_state, dev_ssm_state, out, err);
    }
#endif
    constexpr int kQkvZRows = kGDNConvDim + kGDNVHeads * kGDNState;
    std::vector<float> qkvz(kQkvZRows);
    std::vector<float> ba(2 * kGDNVHeads);
#ifdef LUONNOTAR_USE_SYCL
    {
        std::array<sycl_backend::SliceDesc, 2> slices{{
            {l.wqkv_z->type_id, m.ptr(*l.wqkv_z), kQkvZRows, kE, x},
            {l.ssm_beta_alpha->type_id, m.ptr(*l.ssm_beta_alpha), 2 * kGDNVHeads, kE, x},
        }};
        std::vector<float> both(kQkvZRows + 2 * kGDNVHeads);
        if (!sycl_backend::gemv_slices(slices.data(), 2, both.data(), err)) return false;
        std::memcpy(qkvz.data(), both.data(), qkvz.size() * sizeof(float));
        std::memcpy(ba.data(), both.data() + kQkvZRows, ba.size() * sizeof(float));
    }
#else
    if (!linear_full(m, l.wqkv_z, x, qkvz.data(), err)) return false;
    if (!linear_full(m, l.ssm_beta_alpha, x, ba.data(), err)) return false;
#endif

    const float* conv_w = reinterpret_cast<const float*>(m.ptr(*l.ssm_conv1d));
    if (!conv_w) {
        err = "qwen4 gdn: conv tensor outside mapping";
        return false;
    }
    std::vector<float> conv_out(kGDNConvDim);
    for (int c = 0; c < kGDNConvDim; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < kGDNConv; ++k) {
            const float xv = (k < kGDNConv - 1) ? conv_state[k * kGDNConvDim + c] : qkvz[c];
            acc += conv_w[c * kGDNConv + k] * xv;
        }
        conv_out[c] = silu_f(acc);
    }
    // Recurrent conv state stores the newest K-1 raw qkv/channel rows.
    std::memmove(conv_state.data(), conv_state.data() + kGDNConvDim,
                 static_cast<size_t>(kGDNConv - 2) * kGDNConvDim * sizeof(float));
    std::memcpy(conv_state.data() + static_cast<size_t>(kGDNConv - 2) * kGDNConvDim,
                qkvz.data(), static_cast<size_t>(kGDNConvDim) * sizeof(float));

    std::vector<float> qn(kGDNKHeads * kGDNState);
    std::vector<float> kn(kGDNKHeads * kGDNState);
    for (int h = 0; h < kGDNKHeads; ++h) {
        l2_norm_eps(conv_out.data() + h * kGDNState, kGDNState, 1e-6f, qn.data() + h * kGDNState);
        l2_norm_eps(conv_out.data() + kGDNKHeads * kGDNState + h * kGDNState,
                    kGDNState, 1e-6f, kn.data() + h * kGDNState);
    }

    const float* ssm_dt = reinterpret_cast<const float*>(m.ptr(*l.ssm_dt));
    const float* ssm_a = reinterpret_cast<const float*>(m.ptr(*l.ssm_a));
    const float* ssm_norm = reinterpret_cast<const float*>(m.ptr(*l.ssm_norm));
    if (!ssm_dt || !ssm_a || !ssm_norm) {
        err = "qwen4 gdn: SSM scalar/norm tensor outside mapping";
        return false;
    }
    std::array<float, kGDNVHeads> decay{};
    std::array<float, kGDNVHeads> beta{};
    for (int h = 0; h < kGDNVHeads; ++h) {
        decay[h] = std::exp(softplus_f(ba[kGDNVHeads + h] + ssm_dt[h]) * ssm_a[h]);
        beta[h] = sigmoid_f(ba[h]);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(kGDNState));
    std::vector<float> head_out(static_cast<size_t>(kGDNVHeads) * kGDNState);
    for (int h = 0; h < kGDNVHeads; ++h) {
        const int kh = h % kGDNKHeads;
        const float* qh = qn.data() + kh * kGDNState;
        const float* k_h = kn.data() + kh * kGDNState;
        const float* vh = conv_out.data() + 2 * kGDNKHeads * kGDNState + h * kGDNState;
        float* M = ssm_state.data() + static_cast<size_t>(h) * kGDNState * kGDNState;
        for (int j = 0; j < kGDNState; ++j) {
            float* row = M + j * kGDNState;
            for (int i = 0; i < kGDNState; ++i) row[i] *= decay[h];
            double dot = 0.0;
            for (int i = 0; i < kGDNState; ++i) dot += static_cast<double>(row[i]) * k_h[i];
            float delta = (vh[j] - static_cast<float>(dot)) * beta[h];
            for (int i = 0; i < kGDNState; ++i) row[i] += k_h[i] * delta;
        }
        float* oh = head_out.data() + h * kGDNState;
        for (int j = 0; j < kGDNState; ++j) {
            const float* row = M + j * kGDNState;
            double dot = 0.0;
            for (int i = 0; i < kGDNState; ++i) dot += static_cast<double>(row[i]) * qh[i];
            oh[j] = static_cast<float>(dot) * scale;
        }
        std::vector<float> normed(kGDNState);
        rms_norm(oh, ssm_norm, kGDNState, m.hp.f_norm_rms_eps, normed.data());
        const float* z = qkvz.data() + kGDNConvDim + h * kGDNState;
        for (int j = 0; j < kGDNState; ++j) {
            oh[j] = normed[j] * sigmoid_f(z[j]);
        }
    }
    return linear_full(m, l.ssm_out, head_out.data(), out, err);
}

#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
struct QsaDeviceScratch {
    sycl::queue* q = nullptr;
    float* dx = nullptr;
    float* dqfull = nullptr;
    float* dq = nullptr;
    float* dgate = nullptr;
    float* dattn = nullptr;
    float* dout = nullptr;
    float* dqw = nullptr;
    float* dkw = nullptr;
    bool ready = false;

    bool init(std::string& err) {
        if (ready) return true;
        std::string e;
        void* p = sycl_backend::queue_ptr(e);
        if (!p) { err = e; return false; }
        q = static_cast<sycl::queue*>(p);
        dx = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        dqfull = sycl::malloc_device<float>(static_cast<size_t>(kHeads * kHeadDim * 2), *q);
        dq = sycl::malloc_device<float>(static_cast<size_t>(kHeads * kHeadDim), *q);
        dgate = sycl::malloc_device<float>(static_cast<size_t>(kHeads * kHeadDim), *q);
        dattn = sycl::malloc_device<float>(static_cast<size_t>(kHeads * kHeadDim), *q);
        dout = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        dqw = sycl::malloc_device<float>(static_cast<size_t>(kHeadDim), *q);
        dkw = sycl::malloc_device<float>(static_cast<size_t>(kHeadDim), *q);
        if (!dx || !dqfull || !dq || !dgate || !dattn || !dout || !dqw || !dkw) {
            err = "qwen4 qsa device: scratch allocation failed";
            return false;
        }
        ready = true;
        return true;
    }
};

QsaDeviceScratch& qsa_scratch(std::string& err) {
    static QsaDeviceScratch s;
    s.init(err);
    return s;
}

bool qsa_forward_device(const Model& m, const LayerTensors& l, const float* x, int pos,
                        std::vector<float>& k_cache, std::vector<float>& v_cache,
                        void*& dev_k_cache, void*& dev_v_cache, float* out,
                        std::string& err) {
    QsaDeviceScratch& s = qsa_scratch(err);
    if (!s.ready) return false;
    sycl::queue& q = *s.q;
    if (!dev_k_cache || !dev_v_cache) {
        dev_k_cache = sycl::malloc_device<float>(k_cache.size(), q);
        dev_v_cache = sycl::malloc_device<float>(v_cache.size(), q);
        if (!dev_k_cache || !dev_v_cache) {
            err = "qwen4 qsa device: kv cache allocation failed";
            return false;
        }
        q.memset(dev_k_cache, 0, k_cache.size() * sizeof(float));
        q.memset(dev_v_cache, 0, v_cache.size() * sizeof(float));
    }
    float* dkc = static_cast<float*>(dev_k_cache);
    float* dvc = static_cast<float*>(dev_v_cache);
    const float* qn_w = reinterpret_cast<const float*>(m.ptr(*l.attn_q_norm));
    const float* kn_w = reinterpret_cast<const float*>(m.ptr(*l.attn_k_norm));
    if (!qn_w || !kn_w) {
        err = "qwen4 qsa device: norm weights outside mapping";
        return false;
    }
    q.memcpy(s.dx, x, static_cast<size_t>(kE) * sizeof(float));
    q.memcpy(s.dqw, qn_w, static_cast<size_t>(kHeadDim) * sizeof(float));
    q.memcpy(s.dkw, kn_w, static_cast<size_t>(kHeadDim) * sizeof(float));
    if (!sycl_backend::gemv_qk_device(l.wq->type_id, m.ptr(*l.wq),
                                      kHeads * kHeadDim * 2, kE, s.dx, s.dqfull, err))
        return false;
    if (!sycl_backend::gemv_qk_device(l.wk->type_id, m.ptr(*l.wk),
                                      kKV * kHeadDim, kE, s.dx, dkc + pos * kKV * kHeadDim, err))
        return false;
    if (!sycl_backend::gemv_qk_device(l.wv->type_id, m.ptr(*l.wv),
                                      kKV * kHeadDim, kE, s.dx, dvc + pos * kKV * kHeadDim, err))
        return false;
    const float eps = m.hp.f_norm_rms_eps;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kHeads) * kHeadDim, kHeadDim),
                   [=](sycl::nd_item<1> it) {
        const int h = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_local_linear_id());
        const float v = s.dqfull[h * (2 * kHeadDim) + j];
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        s.dq[h * kHeadDim + j] = v / sycl::sqrt(ss / static_cast<float>(kHeadDim) + eps) * s.dqw[j];
        s.dgate[h * kHeadDim + j] = s.dqfull[h * (2 * kHeadDim) + kHeadDim + j];
    });
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kKV) * kHeadDim, kHeadDim),
                   [=](sycl::nd_item<1> it) {
        const int h = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_local_linear_id());
        float* slot = dkc + (static_cast<size_t>(pos) * kKV + h) * kHeadDim;
        const float v = slot[j];
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        slot[j] = v / sycl::sqrt(ss / static_cast<float>(kHeadDim) + eps) * s.dkw[j];
    });
    const float rope_base = m.hp.rope_freq_base;
    q.parallel_for(sycl::range<1>(static_cast<size_t>((kHeads + kKV) * 32)), [=](sycl::id<1> id) {
        const int which = static_cast<int>(id[0]) / 32;
        const int i = static_cast<int>(id[0]) % 32;
        float* v = which < kHeads
                       ? s.dq + which * kHeadDim
                       : dkc + (static_cast<size_t>(pos) * kKV + (which - kHeads)) * kHeadDim;
        const float theta_scale = sycl::pow(rope_base, -2.0f / static_cast<float>(kRopeDim));
        float theta = static_cast<float>(pos);
        for (int k = 0; k < i; ++k) theta *= theta_scale;
        const float c = sycl::cos(theta);
        const float sn = sycl::sin(theta);
        const float a = v[i], b = v[i + 32];
        v[i] = a * c - b * sn;
        v[i + 32] = a * sn + b * c;
    });
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(kHeadDim));
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kHeads) * kHeadDim, kHeadDim),
                   [=](sycl::nd_item<1> it) {
        const int h = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_local_linear_id());
        const int kvh = h / (kHeads / kKV);
        const float qv = s.dq[h * kHeadDim + j];
        float m = -INFINITY;
        float l = 0.0f;
        float o = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            const size_t off = (static_cast<size_t>(t) * kKV + kvh) * kHeadDim + j;
            const float kv = dkc[off];
            const float dot = sycl::reduce_over_group(it.get_group(), qv * kv, sycl::plus<float>());
            const float score = dot * kq_scale;
            const float vv = dvc[off];
            if (score > m) {
                const float corr = sycl::exp(m - score);
                l = l * corr + 1.0f;
                o = o * corr + vv;
                m = score;
            } else {
                const float p = sycl::exp(score - m);
                l += p;
                o += p * vv;
            }
        }
        const float gate = s.dgate[h * kHeadDim + j];
        s.dattn[h * kHeadDim + j] = (o / l) / (1.0f + sycl::exp(-gate));
    });
    if (!sycl_backend::gemv_qk_device(l.wo->type_id, m.ptr(*l.wo),
                                      kE, kHeads * kHeadDim, s.dattn, s.dout, err))
        return false;
    q.memcpy(out, s.dout, static_cast<size_t>(kE) * sizeof(float));
    q.wait();
    return true;
}
#endif

bool qsa_forward(const Model& m, const LayerTensors& l, const float* x, int pos,
                 std::vector<float>& k_cache, std::vector<float>& v_cache,
                 void*& dev_k_cache, void*& dev_v_cache,
                 std::vector<float>& idx_raw_cache, std::vector<float>& idx_pool_cache,
                 float* out, std::string& err) {
#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
    static const bool qsa_device = [] {
        const char* s = std::getenv("LUONNOTAR_QSA_DEVICE");
        return s && std::atoi(s) != 0;
    }();
    auto qk = [](uint32_t t) { return t == 12 || t == 14; };
    const size_t ctx = k_cache.size() / (static_cast<size_t>(kKV) * kHeadDim);
    if (qsa_device && ctx <= 2051 && qk(l.wq->type_id) && qk(l.wk->type_id) &&
        qk(l.wv->type_id) && qk(l.wo->type_id)) {
        return qsa_forward_device(m, l, x, pos, k_cache, v_cache,
                                  dev_k_cache, dev_v_cache, out, err);
    }
#endif
    std::vector<float> qfull(kHeads * kHeadDim * 2);
    std::vector<float> kraw(kKV * kHeadDim);
    std::vector<float> vraw(kKV * kHeadDim);
#ifdef LUONNOTAR_USE_SYCL
    {
        constexpr int kQRows = kHeads * kHeadDim * 2;
        constexpr int kKRows = kKV * kHeadDim;
        std::array<sycl_backend::SliceDesc, 3> slices{{
            {l.wq->type_id, m.ptr(*l.wq), kQRows, kE, x},
            {l.wk->type_id, m.ptr(*l.wk), kKRows, kE, x},
            {l.wv->type_id, m.ptr(*l.wv), kKRows, kE, x},
        }};
        std::vector<float> both(kQRows + 2 * kKRows);
        if (!sycl_backend::gemv_slices(slices.data(), 3, both.data(), err)) return false;
        std::memcpy(qfull.data(), both.data(), qfull.size() * sizeof(float));
        std::memcpy(kraw.data(), both.data() + kQRows, kraw.size() * sizeof(float));
        std::memcpy(vraw.data(), both.data() + kQRows + kKRows, vraw.size() * sizeof(float));
    }
#else
    if (!linear_full(m, l.wq, x, qfull.data(), err) ||
        !linear_full(m, l.wk, x, kraw.data(), err) ||
        !linear_full(m, l.wv, x, vraw.data(), err)) return false;
#endif

    std::vector<float> q(kHeads * kHeadDim);
    std::vector<float> gate(kHeads * kHeadDim);
    for (int h = 0; h < kHeads; ++h) {
        for (int j = 0; j < kHeadDim; ++j) {
            q[h * kHeadDim + j] = qfull[h * (2 * kHeadDim) + j];
            gate[h * kHeadDim + j] = qfull[h * (2 * kHeadDim) + kHeadDim + j];
        }
    }
    const float* qn_w = reinterpret_cast<const float*>(m.ptr(*l.attn_q_norm));
    const float* kn_w = reinterpret_cast<const float*>(m.ptr(*l.attn_k_norm));
    if (!qn_w || !kn_w) {
        err = "qwen4 qsa: norm tensor outside mapping";
        return false;
    }
    for (int h = 0; h < kHeads; ++h) {
        rms_norm(q.data() + h * kHeadDim, qn_w, kHeadDim, m.hp.f_norm_rms_eps,
                 q.data() + h * kHeadDim);
    }
    for (int h = 0; h < kKV; ++h) {
        rms_norm(kraw.data() + h * kHeadDim, kn_w, kHeadDim, m.hp.f_norm_rms_eps,
                 kraw.data() + h * kHeadDim);
    }
    apply_imrope(q.data(), kHeads, kHeadDim, kRopeDim, pos, m.hp.rope_freq_base);
    apply_imrope(kraw.data(), kKV, kHeadDim, kRopeDim, pos, m.hp.rope_freq_base);

    std::memcpy(k_cache.data() + static_cast<size_t>(pos) * kKV * kHeadDim, kraw.data(),
                kraw.size() * sizeof(float));
    std::memcpy(v_cache.data() + static_cast<size_t>(pos) * kKV * kHeadDim, vraw.data(),
                vraw.size() * sizeof(float));

    // QSA indexer. Raw keys are unnormalized/unrotated and stored for every
    // token; a complete 4-token block gets its mean, RMSNorm and RoPE at the
    // first member's position. Once more than 512 complete blocks exist, the
    // top 512 blocks by the lightning-indexer score are kept for attention.
    constexpr int kIdxDim = 128;
    constexpr int kIdxHeads = 4;
    constexpr int kPool = 4;
    constexpr int kTopPool = 512;
    const int n_kv = pos + 1;
    std::vector<float> idx_k(kIdxDim);
    if (!linear_full(m, l.indexer_k_proj, x, idx_k.data(), err)) return false;
    std::memcpy(idx_raw_cache.data() + static_cast<size_t>(pos) * kIdxDim, idx_k.data(),
                static_cast<size_t>(kIdxDim) * sizeof(float));
    if (pos % kPool == kPool - 1) {
        const int block = pos / kPool;
        std::vector<float> pooled(kIdxDim, 0.0f);
        for (int j = 0; j < kPool; ++j) {
            const float* raw = idx_raw_cache.data() +
                               static_cast<size_t>(block * kPool + j) * kIdxDim;
            for (int d = 0; d < kIdxDim; ++d) pooled[d] += raw[d];
        }
        for (float& v : pooled) v *= 1.0f / static_cast<float>(kPool);
        const float* knorm_w = reinterpret_cast<const float*>(m.ptr(*l.indexer_k_norm));
        if (!knorm_w) {
            err = "qwen4 QSA indexer: k norm outside mapping";
            return false;
        }
        rms_norm(pooled.data(), knorm_w, kIdxDim, m.hp.f_norm_rms_eps, pooled.data());
        apply_imrope(pooled.data(), 1, kIdxDim, kRopeDim, block * kPool,
                     m.hp.rope_freq_base);
        std::memcpy(idx_pool_cache.data() + static_cast<size_t>(block) * kIdxDim,
                    pooled.data(), static_cast<size_t>(kIdxDim) * sizeof(float));
    }
    const int n_pool = n_kv / kPool;
    std::vector<unsigned char> keep(static_cast<size_t>(n_kv), 1);
    if (n_pool > kTopPool) {
        std::vector<float> iq(static_cast<size_t>(kIdxHeads) * kIdxDim);
        if (!linear_full(m, l.indexer_q_proj, x, iq.data(), err)) return false;
        const float* qnorm_w = reinterpret_cast<const float*>(m.ptr(*l.indexer_q_norm));
        if (!qnorm_w) {
            err = "qwen4 QSA indexer: q norm outside mapping";
            return false;
        }
        for (int h = 0; h < kIdxHeads; ++h) {
            rms_norm(iq.data() + h * kIdxDim, qnorm_w, kIdxDim, m.hp.f_norm_rms_eps,
                     iq.data() + h * kIdxDim);
        }
        apply_imrope(iq.data(), kIdxHeads, kIdxDim, kRopeDim, pos, m.hp.rope_freq_base);
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(kIdxDim));
        std::vector<float> score(static_cast<size_t>(n_pool), 0.0f);
        for (int b = 0; b < n_pool; ++b) {
            const float* pk = idx_pool_cache.data() + static_cast<size_t>(b) * kIdxDim;
            float s = 0.0f;
            for (int h = 0; h < kIdxHeads; ++h) {
                const float* qh = iq.data() + h * kIdxDim;
                double dot = 0.0;
                for (int d = 0; d < kIdxDim; ++d) dot += static_cast<double>(qh[d]) * pk[d];
                const float v = static_cast<float>(dot);
                s += std::max(v, 0.0f) * idx_scale;
            }
            score[static_cast<size_t>(b)] = s;
        }
        std::vector<int> order(static_cast<size_t>(n_pool));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTopPool, order.end(),
                          [&](int a, int b) {
                              if (score[a] != score[b]) return score[a] > score[b];
                              return a < b;
                          });
        std::fill(keep.begin(), keep.end(), 0);
        for (int i = 0; i < kTopPool; ++i) {
            const int b = order[static_cast<size_t>(i)];
            for (int j = 0; j < kPool; ++j) keep[static_cast<size_t>(b * kPool + j)] = 1;
        }
        for (int t = n_pool * kPool; t < n_kv; ++t) keep[static_cast<size_t>(t)] = 1;
    }

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> attn(kHeads * kHeadDim);
    std::vector<float> scores(static_cast<size_t>(pos + 1));
    for (int h = 0; h < kHeads; ++h) {
        const int kvh = h / (kHeads / kKV);
        const float* qh = q.data() + h * kHeadDim;
        float max_score = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            if (!keep[static_cast<size_t>(t)]) continue;
            const float* kh = k_cache.data() +
                              (static_cast<size_t>(t) * kKV + kvh) * kHeadDim;
            double dot = 0.0;
            for (int j = 0; j < kHeadDim; ++j) dot += static_cast<double>(qh[j]) * kh[j];
            const float score = static_cast<float>(dot) * kq_scale;
            scores[static_cast<size_t>(t)] = score;
            if (score > max_score) max_score = score;
        }
        double sum = 0.0;
        for (int t = 0; t <= pos; ++t) {
            if (!keep[static_cast<size_t>(t)]) continue;
            const float e = std::exp(scores[static_cast<size_t>(t)] - max_score);
            scores[static_cast<size_t>(t)] = e;
            sum += e;
        }
        for (int t = 0; t <= pos; ++t) scores[static_cast<size_t>(t)] /= static_cast<float>(sum);
        float* oh = attn.data() + h * kHeadDim;
        std::fill(oh, oh + kHeadDim, 0.0f);
        for (int t = 0; t <= pos; ++t) {
            if (!keep[static_cast<size_t>(t)]) continue;
            const float p = scores[static_cast<size_t>(t)];
            const float* vh = v_cache.data() +
                              (static_cast<size_t>(t) * kKV + kvh) * kHeadDim;
            for (int j = 0; j < kHeadDim; ++j) oh[j] += p * vh[j];
        }
        for (int j = 0; j < kHeadDim; ++j) {
            oh[j] *= sigmoid_f(gate[h * kHeadDim + j]);
        }
    }
    return linear_full(m, l.wo, attn.data(), out, err);
}

#ifdef LUONNOTAR_USE_SYCL
const uint8_t* expert_slice_ptr(const Model& m, const gguf::TensorInfo* w,
                                uint64_t expert, int64_t rows_per_expert) {
    quant::Type type;
    if (!w || !linalg::type_from_gguf(w->type_id, type)) return nullptr;
    const size_t rb = quant::row_bytes(type, static_cast<int64_t>(w->dims[0]));
    const uint8_t* base = m.ptr(*w);
    if (!base || rb == 0) return nullptr;
    uint64_t total_rows = 1;
    for (size_t i = 1; i < w->dims.size(); ++i) total_rows *= w->dims[i];
    if ((expert + 1) * static_cast<uint64_t>(rows_per_expert) > total_rows) return nullptr;
    return base + static_cast<size_t>(expert * static_cast<uint64_t>(rows_per_expert)) * rb;
}

bool moe_forward_sycl(const Model& m, const LayerTensors& l, const float* x,
                      float* out, std::string& err) {
    // One fused launch for router logits + shared-expert gate/up + shared gate.
    std::vector<float> part0(kExperts + 1 + kFF + kFF);
    std::vector<sycl_backend::SliceDesc> s0(4);
    s0[0] = {l.ffn_gate_inp->type_id, m.ptr(*l.ffn_gate_inp), 256, kE, x};
    s0[1] = {l.ffn_gate_inp_shexp->type_id, m.ptr(*l.ffn_gate_inp_shexp), 1, kE, x};
    s0[2] = {l.ffn_gate_shexp->type_id, m.ptr(*l.ffn_gate_shexp), kFF, kE, x};
    s0[3] = {l.ffn_up_shexp->type_id, m.ptr(*l.ffn_up_shexp), kFF, kE, x};
    if (!sycl_backend::gemv_slices(s0.data(), static_cast<int>(s0.size()), part0.data(), err))
        return false;
    const float* logits = part0.data();
    const float shared_logit = part0[kExperts];
    const float* shared_gate = part0.data() + kExperts + 1;
    const float* shared_up = shared_gate + kFF;

    float max_logit = *std::max_element(logits, logits + kExperts);
    std::array<float, kExperts> probs{};
    double psum = 0.0;
    for (int e = 0; e < kExperts; ++e) {
        probs[e] = std::exp(logits[e] - max_logit);
        psum += probs[e];
    }
    for (float& p : probs) p /= static_cast<float>(psum);
    std::array<int, kExperts> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(),
                      [&](int a, int b) {
                          if (probs[a] != probs[b]) return probs[a] > probs[b];
                          return a < b;
                      });
    std::array<int, kTopK> top{};
    std::array<float, kTopK> weight{};
    float wsum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        top[k] = ids[k];
        weight[k] = probs[top[k]];
        wsum += weight[k];
    }
    wsum = std::max(wsum, 6.103515625e-5f);
    for (float& w : weight) w /= wsum;

    // Expert gate+up projections share x, so fuse all 16 slices.
    std::vector<sycl_backend::SliceDesc> s1(kTopK * 2);
    std::vector<float> part1(static_cast<size_t>(kTopK) * 2 * kFF);
    for (int k = 0; k < kTopK; ++k) {
        const uint64_t e = static_cast<uint64_t>(top[k]);
        const uint8_t* gw = expert_slice_ptr(m, l.ffn_gate_exps, e, kFF);
        const uint8_t* uw = expert_slice_ptr(m, l.ffn_up_exps, e, kFF);
        if (!gw || !uw) {
            err = "qwen4 sycl MoE: expert slice outside mapping";
            return false;
        }
        s1[static_cast<size_t>(k) * 2] = {l.ffn_gate_exps->type_id, gw, kFF, kE, x};
        s1[static_cast<size_t>(k) * 2 + 1] = {l.ffn_up_exps->type_id, uw, kFF, kE, x};
    }
    if (!sycl_backend::gemv_slices(s1.data(), static_cast<int>(s1.size()), part1.data(), err))
        return false;
    std::vector<float> acts(static_cast<size_t>(kTopK) * kFF);
    for (int k = 0; k < kTopK; ++k) {
        const float* g = part1.data() + static_cast<size_t>(k) * 2 * kFF;
        const float* u = g + kFF;
        float* a = acts.data() + static_cast<size_t>(k) * kFF;
        for (int i = 0; i < kFF; ++i) a[i] = silu_f(g[i]) * u[i];
    }

    // Down projections use different per-expert activations; gemv_slices
    // accepts a separate x pointer for each slice.
    std::vector<float> shared_act(kFF);
    for (int i = 0; i < kFF; ++i) shared_act[i] = silu_f(shared_gate[i]) * shared_up[i];
    std::vector<sycl_backend::SliceDesc> s2(kTopK + 1);
    for (int k = 0; k < kTopK; ++k) {
        const uint8_t* dw = expert_slice_ptr(m, l.ffn_down_exps, static_cast<uint64_t>(top[k]), kE);
        if (!dw) {
            err = "qwen4 sycl MoE: down expert slice outside mapping";
            return false;
        }
        s2[k] = {l.ffn_down_exps->type_id, dw, kE, kFF,
                 acts.data() + static_cast<size_t>(k) * kFF};
    }
    s2[kTopK] = {l.ffn_down_shexp->type_id, m.ptr(*l.ffn_down_shexp), kE, kFF,
                 shared_act.data()};
    std::vector<float> part2(static_cast<size_t>(kTopK + 1) * kE);
    if (!sycl_backend::gemv_slices(s2.data(), static_cast<int>(s2.size()), part2.data(), err))
        return false;

    std::fill(out, out + kE, 0.0f);
    for (int k = 0; k < kTopK; ++k) {
        const float* d = part2.data() + static_cast<size_t>(k) * kE;
        for (int c = 0; c < kE; ++c) out[c] += weight[k] * d[c];
    }
    const float shared_scale = sigmoid_f(shared_logit);
    const float* sd = part2.data() + static_cast<size_t>(kTopK) * kE;
    for (int c = 0; c < kE; ++c) out[c] += shared_scale * sd[c];
    return true;
}

#if defined(LUONNOTAR_USE_SYCL) && defined(LUONNOTAR_USE_XESTRATA_MMVQ)
struct MoeDeviceScratch {
    sycl::queue* q = nullptr;
    float* dx = nullptr;
    float* exps = nullptr;
    float* shared = nullptr;
    float* acts = nullptr;
    float* downs = nullptr;
    float* out = nullptr;
    bool ready = false;

    bool init(std::string& err) {
        if (ready) return true;
        std::string e;
        void* p = sycl_backend::queue_ptr(e);
        if (!p) { err = e; return false; }
        q = static_cast<sycl::queue*>(p);
        dx = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        exps = sycl::malloc_device<float>(static_cast<size_t>(kTopK) * 2 * kFF, *q);
        shared = sycl::malloc_device<float>(static_cast<size_t>(2 * kFF), *q);
        acts = sycl::malloc_device<float>(static_cast<size_t>(kTopK + 1) * kFF, *q);
        downs = sycl::malloc_device<float>(static_cast<size_t>(kTopK + 1) * kE, *q);
        out = sycl::malloc_device<float>(static_cast<size_t>(kE), *q);
        if (!dx || !exps || !shared || !acts || !downs || !out) {
            err = "qwen4 moe device: scratch allocation failed";
            return false;
        }
        ready = true;
        return true;
    }
};

MoeDeviceScratch& moe_device_scratch(std::string& err) {
    static MoeDeviceScratch s;
    s.init(err);
    return s;
}

bool moe_forward_device(const Model& m, const LayerTensors& l, const float* x,
                        float* out, std::string& err) {
    if (l.ffn_gate_inp->type_id != 0 || l.ffn_gate_inp_shexp->type_id != 0) {
        err = "qwen4 moe device: router weights must be F32";
        return false;
    }
    const float* rw = reinterpret_cast<const float*>(m.ptr(*l.ffn_gate_inp));
    const float* sw = reinterpret_cast<const float*>(m.ptr(*l.ffn_gate_inp_shexp));
    if (!rw || !sw) {
        err = "qwen4 moe device: router tensor outside mapping";
        return false;
    }
    std::array<float, kExperts> logits{};
    for (int e = 0; e < kExperts; ++e) {
        const float* row = rw + static_cast<size_t>(e) * kE;
        double acc = 0.0;
        for (int i = 0; i < kE; ++i) acc += static_cast<double>(row[i]) * x[i];
        logits[static_cast<size_t>(e)] = static_cast<float>(acc);
    }
    double shared_acc = 0.0;
    for (int i = 0; i < kE; ++i) shared_acc += static_cast<double>(sw[i]) * x[i];
    const float shared_logit = static_cast<float>(shared_acc);

    const float max_logit = *std::max_element(logits.begin(), logits.end());
    std::array<float, kExperts> probs{};
    double psum = 0.0;
    for (int e = 0; e < kExperts; ++e) {
        probs[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - max_logit);
        psum += probs[static_cast<size_t>(e)];
    }
    for (float& p : probs) p /= static_cast<float>(psum);
    std::array<int, kExperts> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(),
                      [&](int a, int b) {
                          if (probs[static_cast<size_t>(a)] != probs[static_cast<size_t>(b)])
                              return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
                          return a < b;
                      });
    std::array<int, kTopK> top{};
    std::array<float, kTopK> weight{};
    float wsum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        top[static_cast<size_t>(k)] = ids[static_cast<size_t>(k)];
        weight[static_cast<size_t>(k)] = probs[static_cast<size_t>(top[static_cast<size_t>(k)])];
        wsum += weight[static_cast<size_t>(k)];
    }
    wsum = std::max(wsum, 6.103515625e-5f);
    for (float& w : weight) w /= wsum;

    MoeDeviceScratch& s = moe_device_scratch(err);
    if (!s.ready) return false;
    sycl::queue& q = *s.q;
    q.memcpy(s.dx, x, static_cast<size_t>(kE) * sizeof(float));
    if (l.ffn_gate_exps->type_id == l.ffn_up_exps->type_id) {
        std::array<const uint8_t*, kTopK * 2> wp{};
        for (int k = 0; k < kTopK; ++k) {
            wp[static_cast<size_t>(2 * k)] = expert_slice_ptr(
                m, l.ffn_gate_exps, static_cast<uint64_t>(top[static_cast<size_t>(k)]), kFF);
            wp[static_cast<size_t>(2 * k + 1)] = expert_slice_ptr(
                m, l.ffn_up_exps, static_cast<uint64_t>(top[static_cast<size_t>(k)]), kFF);
            if (!wp[static_cast<size_t>(2 * k)] || !wp[static_cast<size_t>(2 * k + 1)]) {
                err = "qwen4 moe device: gate/up expert slice outside mapping";
                return false;
            }
        }
        if (!sycl_backend::gemv_qk_grouped_device(
                l.ffn_gate_exps->type_id, wp.data(), kTopK * 2, kFF, kE,
                s.dx, s.exps, err)) return false;
    } else {
        for (int k = 0; k < kTopK; ++k) {
            const uint8_t* gw = expert_slice_ptr(m, l.ffn_gate_exps,
                                                 static_cast<uint64_t>(top[static_cast<size_t>(k)]), kFF);
            const uint8_t* uw = expert_slice_ptr(m, l.ffn_up_exps,
                                                 static_cast<uint64_t>(top[static_cast<size_t>(k)]), kFF);
            if (!gw || !uw) {
                err = "qwen4 moe device: gate/up expert slice outside mapping";
                return false;
            }
            if (!sycl_backend::gemv_qk_device(l.ffn_gate_exps->type_id, gw, kFF, kE,
                                              s.dx, s.exps + static_cast<size_t>(2 * k) * kFF, err))
                return false;
            if (!sycl_backend::gemv_qk_device(l.ffn_up_exps->type_id, uw, kFF, kE,
                                              s.dx, s.exps + static_cast<size_t>(2 * k + 1) * kFF, err))
                return false;
        }
    }
    if (!sycl_backend::gemv_qk_device(l.ffn_gate_shexp->type_id, m.ptr(*l.ffn_gate_shexp),
                                      kFF, kE, s.dx, s.shared, err)) return false;
    if (!sycl_backend::gemv_qk_device(l.ffn_up_shexp->type_id, m.ptr(*l.ffn_up_shexp),
                                      kFF, kE, s.dx, s.shared + kFF, err)) return false;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kTopK + 1) * kFF), [=](sycl::id<1> id) {
        const int p = static_cast<int>(id[0]);
        const int k = p / kFF;
        const int i = p % kFF;
        float g = 0.0f, u = 0.0f;
        if (k < kTopK) {
            g = s.exps[static_cast<size_t>(2 * k) * kFF + i];
            u = s.exps[static_cast<size_t>(2 * k + 1) * kFF + i];
        } else {
            g = s.shared[i];
            u = s.shared[kFF + i];
        }
        s.acts[static_cast<size_t>(p)] = (g / (1.0f + sycl::exp(-g))) * u;
    });
    for (int k = 0; k < kTopK; ++k) {
        const uint8_t* dw = expert_slice_ptr(m, l.ffn_down_exps,
                                             static_cast<uint64_t>(top[static_cast<size_t>(k)]), kE);
        if (!dw) {
            err = "qwen4 moe device: down expert slice outside mapping";
            return false;
        }
        if (!sycl_backend::gemv_qk_device(l.ffn_down_exps->type_id, dw, kE, kFF,
                                          s.acts + static_cast<size_t>(k) * kFF,
                                          s.downs + static_cast<size_t>(k) * kE, err))
            return false;
    }
    if (!sycl_backend::gemv_qk_device(l.ffn_down_shexp->type_id, m.ptr(*l.ffn_down_shexp),
                                      kE, kFF, s.acts + static_cast<size_t>(kTopK) * kFF,
                                      s.downs + static_cast<size_t>(kTopK) * kE, err))
        return false;
    const float shared_scale = 1.0f / (1.0f + sycl::exp(-shared_logit));
    q.parallel_for(sycl::range<1>(static_cast<size_t>(kE)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float sum = 0.0f;
        for (int k = 0; k < kTopK; ++k)
            sum += weight[static_cast<size_t>(k)] *
                   s.downs[static_cast<size_t>(k) * kE + c];
        s.out[c] = sum + shared_scale * s.downs[static_cast<size_t>(kTopK) * kE + c];
    });
    q.memcpy(out, s.out, static_cast<size_t>(kE) * sizeof(float));
    q.wait();
    return true;
}
#endif
#endif

bool moe_forward(const Model& m, const LayerTensors& l, const float* x, float* out,
                 std::string& err) {
#ifdef LUONNOTAR_USE_SYCL
#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
    static const bool moe_device = [] {
        const char* s = std::getenv("LUONNOTAR_MOE_DEVICE");
        return s && std::atoi(s) != 0;
    }();
    auto qk = [](uint32_t t) { return t == 12 || t == 14; };
    if (moe_device && l.ffn_gate_inp->type_id == 0 && l.ffn_gate_inp_shexp->type_id == 0 &&
        qk(l.ffn_gate_exps->type_id) && qk(l.ffn_up_exps->type_id) &&
        qk(l.ffn_down_exps->type_id) && qk(l.ffn_gate_shexp->type_id) &&
        qk(l.ffn_up_shexp->type_id) && qk(l.ffn_down_shexp->type_id)) {
        return moe_forward_device(m, l, x, out, err);
    }
#endif
    return moe_forward_sycl(m, l, x, out, err);
#else
    std::vector<float> logits(kExperts);
    if (!linear_full(m, l.ffn_gate_inp, x, logits.data(), err)) return false;
    float max_logit = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (float& v : logits) {
        v = std::exp(v - max_logit);
        sum += v;
    }
    for (float& v : logits) v /= static_cast<float>(sum);

    std::vector<int> ids(kExperts);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(),
                      [&](int a, int b) {
                          if (logits[a] != logits[b]) return logits[a] > logits[b];
                          return a < b;
                      });
    std::array<int, kTopK> top{};
    std::array<float, kTopK> weight{};
    float wsum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        top[k] = ids[k];
        weight[k] = logits[ids[k]];
        wsum += weight[k];
    }
    wsum = std::max(wsum, 6.103515625e-5f);
    for (float& w : weight) w /= wsum;

    std::fill(out, out + kE, 0.0f);
    std::vector<float> gate(kFF), up(kFF), act(kFF), down(kE);
    for (int k = 0; k < kTopK; ++k) {
        const uint64_t e = static_cast<uint64_t>(top[k]);
        if (!linear_rows(m, l.ffn_gate_exps, e * kFF, kFF, x, gate.data(), err) ||
            !linear_rows(m, l.ffn_up_exps, e * kFF, kFF, x, up.data(), err)) return false;
        for (int i = 0; i < kFF; ++i) act[i] = silu_f(gate[i]) * up[i];
        if (!linear_rows(m, l.ffn_down_exps, e * kE, kE, act.data(), down.data(), err)) return false;
        for (int c = 0; c < kE; ++c) out[c] += weight[k] * down[c];
    }

    if (!linear_full(m, l.ffn_gate_shexp, x, gate.data(), err) ||
        !linear_full(m, l.ffn_up_shexp, x, up.data(), err)) return false;
    for (int i = 0; i < kFF; ++i) act[i] = silu_f(gate[i]) * up[i];
    if (!linear_full(m, l.ffn_down_shexp, act.data(), down.data(), err)) return false;
    float shared_logit = 0.0f;
    if (!linear_full(m, l.ffn_gate_inp_shexp, x, &shared_logit, err)) return false;
    const float shared_scale = sigmoid_f(shared_logit);
    for (int c = 0; c < kE; ++c) out[c] += shared_scale * down[c];
    return true;
#endif
}

void compute_ple_rows(const Model& m, const std::vector<int>& tokens, size_t pos,
                      int32_t rows[kPleHeads]) {
    const auto& hp = m.hp;
    const int64_t eos = hp.ple_eos_token_id;
    std::array<int64_t, 3> ctx{};
    ctx[0] = tokens[pos];
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int64_t t = pos >= static_cast<size_t>(s) ? tokens[pos - s] : -1;
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) *
                         static_cast<uint64_t>(hp.ple_layer_multipliers[0]);
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) *
                     static_cast<uint64_t>(hp.ple_layer_multipliers[j]);
        }
        const int base = (n - 2) * hp.ple_heads_per_ngram;
        for (int g = 0; g < hp.ple_heads_per_ngram; ++g) {
            const int h = base + g;
            rows[h] = static_cast<int32_t>(
                mixed % static_cast<uint64_t>(hp.ple_head_vocab_sizes[h]) +
                static_cast<uint64_t>(hp.ple_head_offsets[h]));
        }
    }
}

bool apply_ple(const Model& m, const LayerTensors& l, const float* hidden,
               const int32_t rows[kPleHeads], std::vector<float>& conv_state,
               const std::vector<float>& conv_weight, float* new_hidden, std::string& err) {
    const gguf::TensorInfo* tbl = m.per_layer_token_embd;
    quant::Type tbl_type;
    if (!linalg::type_from_gguf(tbl->type_id, tbl_type)) {
        err = "qwen4 PLE: unsupported table type";
        return false;
    }
    const size_t rb = quant::row_bytes(tbl_type, kPleDim);
    const uint8_t* base = m.ptr(*tbl);
    if (!base) {
        err = "qwen4 PLE: table outside mapping";
        return false;
    }
    std::vector<float> emb(kPleEmbDim);
    for (int h = 0; h < kPleHeads; ++h) {
        const uint64_t r = static_cast<uint64_t>(rows[h]);
        if (r >= tbl->dims[1]) {
            err = "qwen4 PLE: row index out of range";
            return false;
        }
        if (!quant::dequantize_row(tbl_type, base + static_cast<size_t>(r) * rb,
                                   emb.data() + h * kPleDim, kPleDim)) {
            err = "qwen4 PLE: table dequantization failed";
            return false;
        }
    }
    std::vector<float> key(kHCD), value(kE);
    if (!linear_full(m, l.ple_key, emb.data(), key.data(), err) ||
        !linear_full(m, l.ple_value, emb.data(), value.data(), err)) return false;
    const float* nk = reinterpret_cast<const float*>(m.ptr(*l.ple_norm_key));
    const float* nq = reinterpret_cast<const float*>(m.ptr(*l.ple_norm_query));
    const float* nc = reinterpret_cast<const float*>(m.ptr(*l.ple_norm_conv));
    if (!nk || !nq || !nc) {
        err = "qwen4 PLE: norm tensor outside mapping";
        return false;
    }
    std::vector<float> qnorm(kHCD);
    group_rms_norm(key.data(), nk, kE, kHC, m.hp.f_norm_rms_eps, key.data());
    group_rms_norm(hidden, nq, kE, kHC, m.hp.f_norm_rms_eps, qnorm.data());
    std::array<float, kHC> gate{};
    for (int s = 0; s < kHC; ++s) {
        double dot = 0.0;
        for (int c = 0; c < kE; ++c) {
            dot += static_cast<double>(key[s * kE + c]) * qnorm[s * kE + c];
        }
        const float v = static_cast<float>(dot) / std::sqrt(static_cast<float>(kE));
        const float sign = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        const float mag = std::sqrt(std::max(std::abs(v), 1e-6f));
        gate[s] = sigmoid_f(sign * mag);
    }
    std::vector<float> gated(kHCD), normalized(kHCD), conv_out(kHCD);
    for (int s = 0; s < kHC; ++s) {
        for (int c = 0; c < kE; ++c) {
            gated[s * kE + c] = value[c] * gate[s];
        }
    }
    group_rms_norm(gated.data(), nc, kE, kHC, m.hp.f_norm_rms_eps, normalized.data());
    for (int c = 0; c < kHCD; ++c) {
        const float y = conv_weight[c * kPleConvKernel + 0] * conv_state[0 * kHCD + c] +
                        conv_weight[c * kPleConvKernel + 1] * conv_state[3 * kHCD + c] +
                        conv_weight[c * kPleConvKernel + 2] * conv_state[6 * kHCD + c] +
                        conv_weight[c * kPleConvKernel + 3] * normalized[c];
        conv_out[c] = silu_f(y);
    }
    for (int c = 0; c < kHCD; ++c) {
        new_hidden[c] = hidden[c] + gated[c] + conv_out[c];
    }
    std::memmove(conv_state.data(), conv_state.data() + kHCD,
                 static_cast<size_t>(kPleHistoryRows - 1) * kHCD * sizeof(float));
    std::memcpy(conv_state.data() + static_cast<size_t>(kPleHistoryRows - 1) * kHCD,
                normalized.data(), static_cast<size_t>(kHCD) * sizeof(float));
    return true;
}

}  // namespace

bool Session::init(const Model& model, int n_ctx, std::string& err) {
    if (n_ctx <= 0) {
        err = "qwen4 session: n_ctx must be positive";
        return false;
    }
    model_ = &model;
    n_ctx_ = n_ctx;
    n_past_ = 0;
    tokens_.clear();
    state_.assign(static_cast<size_t>(model.hp.n_layer_trunk), {});
    for (int il = 0; il < model.hp.n_layer_trunk; ++il) {
        const auto& l = model.layers[il];
        auto& s = state_[il];
        if (l.is_recurrent) {
            s.conv_state.assign(static_cast<size_t>(kGDNConv - 1) * kGDNConvDim, 0.0f);
            s.ssm_state.assign(static_cast<size_t>(kGDNVHeads) * kGDNState * kGDNState, 0.0f);
        } else {
            s.k_cache.assign(static_cast<size_t>(n_ctx) * kKV * kHeadDim, 0.0f);
            s.v_cache.assign(static_cast<size_t>(n_ctx) * kKV * kHeadDim, 0.0f);
            s.idx_raw_cache.assign(static_cast<size_t>(n_ctx) * 128, 0.0f);
            s.idx_pool_cache.assign(static_cast<size_t>((n_ctx + 3) / 4) * 128, 0.0f);
        }
    }
    ple_conv_state_.assign(static_cast<size_t>(kPleHistoryRows) * kHCD, 0.0f);
    ple_conv_weight_.assign(static_cast<size_t>(kPleConvKernel) * kHCD, 0.0f);
    const auto& pl = model.layers[1].ple_conv1d;
    quant::Type ptype;
    if (!pl || !linalg::type_from_gguf(pl->type_id, ptype) ||
        !quant::dequantize_row(ptype, model.ptr(*pl), ple_conv_weight_.data(),
                               static_cast<int64_t>(ple_conv_weight_.size()))) {
        err = "qwen4 session: failed to decode PLE conv weight";
        return false;
    }
    return true;
}

bool Session::forward(int token, float* logits, std::string& err) {
    if (!model_) {
        err = "qwen4 session: not initialized";
        return false;
    }
    if (token < 0 || token >= model_->hp.n_vocab) {
        err = "qwen4 session: token id out of range";
        return false;
    }
    if (n_past_ >= n_ctx_) {
        err = "qwen4 session: context full";
        return false;
    }
    const Model& m = *model_;
    tokens_.push_back(token);
    const int pos = n_past_;

    quant::Type emb_type;
    const auto* emb_t = m.tok_embd;
    if (!linalg::type_from_gguf(emb_t->type_id, emb_type)) {
        err = "qwen4 session: unsupported token embedding type";
        tokens_.pop_back();
        return false;
    }
    const size_t emb_rb = quant::row_bytes(emb_type, kE);
    std::vector<float> embed(kE);
    if (!quant::dequantize_row(emb_type, m.ptr(*emb_t) + static_cast<size_t>(token) * emb_rb,
                               embed.data(), kE)) {
        err = "qwen4 session: token embedding dequantization failed";
        tokens_.pop_back();
        return false;
    }
    std::vector<float> residual(kHCD);
    for (int s = 0; s < kHC; ++s) std::memcpy(residual.data() + s * kE, embed.data(), kE * sizeof(float));
    std::vector<float> mixed(kE), block_out(kE), ffn_out(kE);
    std::array<float, kHC> inject{};
    int32_t ple_rows[kPleHeads]{};
    compute_ple_rows(m, tokens_, static_cast<size_t>(pos), ple_rows);

    for (int il = 0; il < m.hp.n_layer_trunk; ++il) {
        const auto& l = m.layers[il];
        if (il == 1) {
            std::vector<float> new_res(kHCD);
            if (!apply_ple(m, l, residual.data(), ple_rows, ple_conv_state_, ple_conv_weight_,
                           new_res.data(), err)) {
                tokens_.pop_back();
                return false;
            }
            residual.swap(new_res);
        }
        if (!hc_mix(m, residual.data(), l.hc_attn_norm, l.hc_attn_up, l.hc_attn_down_inject,
                    mixed, inject, err)) {
            tokens_.pop_back();
            return false;
        }
        if (l.is_recurrent) {
            if (!gdn_forward(m, l, mixed.data(), state_[il].conv_state, state_[il].ssm_state,
                             state_[il].dev_conv_state, state_[il].dev_ssm_state,
                             block_out.data(), err)) {
                tokens_.pop_back();
                return false;
            }
        } else {
            if (!qsa_forward(m, l, mixed.data(), pos, state_[il].k_cache, state_[il].v_cache,
                             state_[il].dev_k_cache, state_[il].dev_v_cache,
                             state_[il].idx_raw_cache, state_[il].idx_pool_cache,
                             block_out.data(), err)) {
                tokens_.pop_back();
                return false;
            }
        }
        hc_combine(residual.data(), block_out.data(), inject);
        if (!hc_mix(m, residual.data(), l.hc_ffn_norm, l.hc_ffn_up, l.hc_ffn_down_inject,
                    mixed, inject, err)) {
            tokens_.pop_back();
            return false;
        }
        if (!moe_forward(m, l, mixed.data(), ffn_out.data(), err)) {
            tokens_.pop_back();
            return false;
        }
        hc_combine(residual.data(), ffn_out.data(), inject);
    }
    if (!hc_mix(m, residual.data(), m.output_hc_norm, m.output_hc_up, m.output_hc_down,
                mixed, inject, err)) {
        tokens_.pop_back();
        return false;
    }
    if (!linear_full(m, m.output, mixed.data(), logits, err)) {
        tokens_.pop_back();
        return false;
    }
    ++n_past_;
    return true;
}

}  // namespace luonnotar::qwen4
