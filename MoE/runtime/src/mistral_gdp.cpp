#include "luonnotar/mistral_gdp.hpp"

#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_frontend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif

namespace luonnotar::mistral {

void GdpState::reset(int channels, int h, int d) {
    conv_state.assign(static_cast<size_t>(3 * channels), 0.0f);
    state.assign(static_cast<size_t>(h * d * d), 0.0f);
}

bool gdp_forward(const Model& m, int il, const float* x, GdpState& state,
                 float* out, std::string& err, GdpTrace* trace) {
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || !m.hp.is_recurrent[il]) {
        err = "gdp_forward: layer is not GDP"; return false;
    }
    const LayerTensors& l = m.layers[il];
    const int h = m.hp.ssm_n_group;
    const int d = m.hp.ssm_d_state;
    const int v = m.hp.ssm_d_inner / h;
    const int r = m.hp.ssm_householder;
    const int channels = h * (d + r * (d + v));
    if (h != 24 || d != 128 || v != 64 || r != 3 || channels != 16896) {
        err = "gdp_forward: unexpected NemoChonk GDP geometry"; return false;
    }
    if (state.conv_state.size() != static_cast<size_t>(3 * channels) ||
        state.state.size() != static_cast<size_t>(h * d * d)) {
        err = "gdp_forward: wrong state size"; return false;
    }
    std::vector<float> qpart(static_cast<size_t>(h * d));
    std::vector<float> kpart(static_cast<size_t>(h * r * d));
    std::vector<float> vpart(static_cast<size_t>(h * r * v));
    std::vector<float> alpha(static_cast<size_t>(h));
    std::vector<float> beta(static_cast<size_t>(h * r));
    std::vector<float> gate(static_cast<size_t>(h * v));
#ifdef LUONNOTAR_USE_SYCL
    {
        const sycl_backend::SliceDesc slices[] = {
            {l.wq->type_id, m.ptr(*l.wq), h * d, m.hp.n_embd, x},
            {l.wk->type_id, m.ptr(*l.wk), h * r * d, m.hp.n_embd, x},
            {l.wv->type_id, m.ptr(*l.wv), h * r * v, m.hp.n_embd, x},
            {l.ssm_alpha->type_id, m.ptr(*l.ssm_alpha), h, m.hp.n_embd, x},
            {l.ssm_beta->type_id, m.ptr(*l.ssm_beta), h * r, m.hp.n_embd, x},
            {l.wgate->type_id, m.ptr(*l.wgate), h * v, m.hp.n_embd, x},
        };
        const size_t total = static_cast<size_t>(h * d + h * r * d + h * r * v + h + h * r + h * v);
        std::vector<float> proj(total);
        if (!sycl_backend::gemv_slices(slices, 6, proj.data(), err)) return false;
        size_t off = 0;
        auto take = [&](std::vector<float>& dst) { std::copy(proj.begin() + off, proj.begin() + off + dst.size(), dst.begin()); off += dst.size(); };
        take(qpart); take(kpart); take(vpart); take(alpha); take(beta); take(gate);
    }
#else
    if (!linear_mapped(m, *l.wq, x, qpart.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.wk, x, kpart.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.wv, x, vpart.data(), 1, err)) return false;
#endif
    std::vector<float> qkv(static_cast<size_t>(channels));
    std::copy(qpart.begin(), qpart.end(), qkv.begin());
    std::copy(kpart.begin(), kpart.end(), qkv.begin() + h * d);
    std::copy(vpart.begin(), vpart.end(), qkv.begin() + h * d + h * r * d);

    std::vector<float> conv_w(static_cast<size_t>(4 * channels));
    if (!vector_f32(m, *l.ssm_conv1d, conv_w.data(), 4 * channels, err)) return false;
    std::vector<float> mixed(static_cast<size_t>(channels));
    std::vector<float> next_conv(static_cast<size_t>(3 * channels));
    for (int c = 0; c < channels; ++c) {
        const size_t sc = static_cast<size_t>(c);
        const float v0 = state.conv_state[sc];
        const float v1 = state.conv_state[static_cast<size_t>(channels) + sc];
        const float v2 = state.conv_state[static_cast<size_t>(2 * channels) + sc];
        const float v3 = qkv[sc];
        next_conv[sc] = v1;
        next_conv[static_cast<size_t>(channels) + sc] = v2;
        next_conv[static_cast<size_t>(2 * channels) + sc] = v3;
        const size_t wc = static_cast<size_t>(c * 4);
        const float z = v0 * conv_w[wc] + v1 * conv_w[wc + 1] + v2 * conv_w[wc + 2] + v3 * conv_w[wc + 3];
        mixed[sc] = z / (1.0f + std::exp(-z));
    }
    state.conv_state.swap(next_conv);

    auto l2norm = [&](const float* src, float* dst, int n) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * src[i];
        const float inv = 1.0f / static_cast<float>(std::sqrt(ss + 1e-6));
        for (int i = 0; i < n; ++i) dst[i] = src[i] * inv;
    };
    std::vector<float> qn(static_cast<size_t>(h * d));
    std::vector<float> kn(static_cast<size_t>(h * r * d));
    for (int hd = 0; hd < h; ++hd) {
        l2norm(mixed.data() + hd * d, qn.data() + hd * d, d);
        for (int st = 0; st < r; ++st) {
            const int src_off = h * d + st * h * d + hd * d;
            const int dst_off = st * h * d + hd * d;
            l2norm(mixed.data() + src_off, kn.data() + dst_off, d);
        }
    }
    std::vector<float> dtb(static_cast<size_t>(h));
    std::vector<float> sa(static_cast<size_t>(h));
#ifndef LUONNOTAR_USE_SYCL
    if (!linear_mapped(m, *l.ssm_alpha, x, alpha.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.ssm_beta, x, beta.data(), 1, err)) return false;
#endif
    if (!vector_f32(m, *l.ssm_dt_b, dtb.data(), h, err)) return false;
    if (!vector_f32(m, *l.ssm_a, sa.data(), h, err)) return false;
    std::vector<float> g(static_cast<size_t>(h));
    for (int hd = 0; hd < h; ++hd) {
        g[static_cast<size_t>(hd)] = std::log1p(std::exp(alpha[static_cast<size_t>(hd)] + dtb[static_cast<size_t>(hd)])) * sa[static_cast<size_t>(hd)];
        for (int st = 0; st < r; ++st) {
            beta[static_cast<size_t>(st * h + hd)] = 1.0f / (1.0f + std::exp(-beta[static_cast<size_t>(st * h + hd)]));
        }
    }
    if (trace) {
        trace->qpart = qpart; trace->kpart = kpart; trace->vpart = vpart;
        trace->mixed = mixed; trace->qn = qn; trace->kn = kn;
        trace->beta = beta; trace->g = g;
    }
    std::vector<float> gdn_out(static_cast<size_t>(h * v), 0.0f);
    std::vector<float> kcur(static_cast<size_t>(d));
    std::vector<float> vcur(static_cast<size_t>(d));
    std::vector<float> delta(static_cast<size_t>(d));
    for (int hd = 0; hd < h; ++hd) {
        float* S = state.state.data() + static_cast<size_t>(hd) * d * d;
        for (int st = 0; st < r; ++st) {
            const float decay = std::exp(st == 0 ? g[static_cast<size_t>(hd)] : 0.0f);
            for (int j = 0; j < d; ++j) {
                float* row = S + static_cast<size_t>(j) * d;
                for (int i = 0; i < d; ++i) row[i] *= decay;
            }
            for (int i = 0; i < d; ++i) kcur[static_cast<size_t>(i)] = kn[static_cast<size_t>(st * h * d + hd * d + i)];
            for (int j = 0; j < d; ++j) {
                if (j < v) vcur[static_cast<size_t>(j)] =
                    mixed[static_cast<size_t>(h * d * (1 + r) + st * h * v + hd * v + j)];
                else vcur[static_cast<size_t>(j)] = 0.0f;
            }
            const float b = beta[static_cast<size_t>(st * h + hd)];
            for (int j = 0; j < d; ++j) {
                const float* row = S + static_cast<size_t>(j) * d;
                double dot = 0.0;
                for (int i = 0; i < d; ++i) dot += static_cast<double>(row[i]) * kcur[static_cast<size_t>(i)];
                delta[static_cast<size_t>(j)] = (vcur[static_cast<size_t>(j)] - static_cast<float>(dot)) * b;
            }
            for (int j = 0; j < d; ++j) {
                float* row = S + static_cast<size_t>(j) * d;
                const float dv = delta[static_cast<size_t>(j)];
                for (int i = 0; i < d; ++i) row[i] += dv * kcur[static_cast<size_t>(i)];
            }
            if (st == r - 1) {
                for (int j = 0; j < v; ++j) {
                    const float* row = S + static_cast<size_t>(j) * d;
                    double dot = 0.0;
                    for (int i = 0; i < d; ++i) dot += static_cast<double>(row[i]) * qn[static_cast<size_t>(hd * d + i)];
                    gdn_out[static_cast<size_t>(hd * v + j)] = static_cast<float>(dot) * (1.0f / std::sqrt(static_cast<float>(d)));
                }
            }
        }
    }
#ifndef LUONNOTAR_USE_SYCL
    if (!linear_mapped(m, *l.wgate, x, gate.data(), 1, err)) return false;
#endif
    std::vector<float> normw(static_cast<size_t>(h * v));
    if (!vector_f32(m, *l.ssm_norm, normw.data(), h * v, err)) return false;
    std::vector<float> gated(static_cast<size_t>(h * v));
    for (size_t i = 0; i < gated.size(); ++i) {
        const float sg = gate[i] / (1.0f + std::exp(-gate[i]));
        gated[i] = gdn_out[i] * sg;
    }
    if (trace) trace->gdn_out = gdn_out;
    std::vector<float> normed(static_cast<size_t>(h * v));
    // ggml_rms_norm operates on ne0, so after reshape [v, h, tokens] it
    // normalizes each of the h groups over v=64 elements independently.
    for (int hd = 0; hd < h; ++hd) {
        linalg::rmsnorm_f32(gated.data() + static_cast<size_t>(hd * v),
                            normw.data() + static_cast<size_t>(hd * v), v,
                            m.hp.f_norm_rms_eps, normed.data() + static_cast<size_t>(hd * v));
    }
    if (!linear_mapped(m, *l.wo, normed.data(), out, 1, err)) return false;
    return true;
}

bool gdp_forward_batch(const Model& m, int il, const float* x, int n_tokens,
                       GdpState& state, float* out, std::string& err) {
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || !m.hp.is_recurrent[il] || n_tokens <= 0) {
        err = "gdp_forward_batch: bad arguments"; return false;
    }
    const LayerTensors& l = m.layers[il];
    const int h = m.hp.ssm_n_group, d = m.hp.ssm_d_state;
    const int v = m.hp.ssm_d_inner / h, r = m.hp.ssm_householder;
    const int channels = h * (d + r * (d + v));
    if (h != 24 || d != 128 || v != 64 || r != 3 || channels != 16896) {
        err = "gdp_forward_batch: unexpected GDP geometry"; return false;
    }
    if (state.conv_state.size() != static_cast<size_t>(3 * channels) ||
        state.state.size() != static_cast<size_t>(h * d * d)) {
        err = "gdp_forward_batch: wrong state size"; return false;
    }
    const size_t nt = static_cast<size_t>(n_tokens);
    auto gt0 = std::chrono::steady_clock::now();
    auto gmsec = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::vector<float> qpart(nt * static_cast<size_t>(h * d));
    std::vector<float> kpart(nt * static_cast<size_t>(h * r * d));
    std::vector<float> vpart(nt * static_cast<size_t>(h * r * v));
    std::vector<float> alpha(nt * static_cast<size_t>(h));
    std::vector<float> beta(nt * static_cast<size_t>(h * r));
    std::vector<float> gate(nt * static_cast<size_t>(h * v));
    if (!linear_mapped(m, *l.wq, x, qpart.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.wk, x, kpart.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.wv, x, vpart.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.ssm_alpha, x, alpha.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.ssm_beta, x, beta.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.wgate, x, gate.data(), n_tokens, err)) return false;

    std::vector<float> conv_w(static_cast<size_t>(4 * channels));
    if (!vector_f32(m, *l.ssm_conv1d, conv_w.data(), 4 * channels, err)) return false;
    std::vector<float> dtb(static_cast<size_t>(h));
    std::vector<float> sa(static_cast<size_t>(h));
    if (!vector_f32(m, *l.ssm_dt_b, dtb.data(), h, err)) return false;
    if (!vector_f32(m, *l.ssm_a, sa.data(), h, err)) return false;
    std::vector<float> normw(static_cast<size_t>(h * v));
    if (!vector_f32(m, *l.ssm_norm, normw.data(), h * v, err)) return false;
    const double t_proj = gmsec(gt0, std::chrono::steady_clock::now());
    auto gt1 = std::chrono::steady_clock::now();
    std::vector<float> normed_all(nt * static_cast<size_t>(h * v));
    auto l2norm = [&](const float* src, float* dst, int n) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * src[i];
        const float inv = 1.0f / static_cast<float>(std::sqrt(ss + 1e-6));
        for (int i = 0; i < n; ++i) dst[i] = src[i] * inv;
    };
    std::vector<float> qkv(static_cast<size_t>(channels));
    std::vector<float> mixed(static_cast<size_t>(channels));
    std::vector<float> qn(static_cast<size_t>(h * d));
    std::vector<float> kn(static_cast<size_t>(h * r * d));
    std::vector<float> g(static_cast<size_t>(h));
    std::vector<float> gdn_out(static_cast<size_t>(h * v));
    std::vector<float> gated(static_cast<size_t>(h * v));
    std::vector<float> normed(static_cast<size_t>(h * v));
    std::vector<float> kcur(static_cast<size_t>(d));
    std::vector<float> vcur(static_cast<size_t>(d));
    std::vector<float> delta(static_cast<size_t>(d));
    for (size_t t = 0; t < nt; ++t) {
        float* qpt = qpart.data() + t * static_cast<size_t>(h * d);
        float* kpt = kpart.data() + t * static_cast<size_t>(h * r * d);
        float* vpt = vpart.data() + t * static_cast<size_t>(h * r * v);
        float* apt = alpha.data() + t * static_cast<size_t>(h);
        float* bpt = beta.data() + t * static_cast<size_t>(h * r);
        std::copy(qpt, qpt + h * d, qkv.begin());
        std::copy(kpt, kpt + h * r * d, qkv.begin() + h * d);
        std::copy(vpt, vpt + h * r * v, qkv.begin() + h * d + h * r * d);
        std::vector<float> next_conv(static_cast<size_t>(3 * channels));
        for (int c = 0; c < channels; ++c) {
            const size_t sc = static_cast<size_t>(c);
            const float v0 = state.conv_state[sc];
            const float v1 = state.conv_state[static_cast<size_t>(channels) + sc];
            const float v2 = state.conv_state[static_cast<size_t>(2 * channels) + sc];
            const float v3 = qkv[sc];
            next_conv[sc] = v1;
            next_conv[static_cast<size_t>(channels) + sc] = v2;
            next_conv[static_cast<size_t>(2 * channels) + sc] = v3;
            const size_t wc = static_cast<size_t>(c * 4);
            const float z = v0 * conv_w[wc] + v1 * conv_w[wc + 1] + v2 * conv_w[wc + 2] + v3 * conv_w[wc + 3];
            mixed[sc] = z / (1.0f + std::exp(-z));
        }
        state.conv_state.swap(next_conv);
        for (int hd = 0; hd < h; ++hd) {
            l2norm(mixed.data() + hd * d, qn.data() + hd * d, d);
            for (int st = 0; st < r; ++st) {
                const int src_off = h * d + st * h * d + hd * d;
                l2norm(mixed.data() + src_off, kn.data() + st * h * d + hd * d, d);
            }
        }
        for (int hd = 0; hd < h; ++hd) {
            g[static_cast<size_t>(hd)] = std::log1p(std::exp(apt[hd] + dtb[static_cast<size_t>(hd)])) * sa[static_cast<size_t>(hd)];
            for (int st = 0; st < r; ++st) bpt[st * h + hd] = 1.0f / (1.0f + std::exp(-bpt[st * h + hd]));
        }
        std::fill(gdn_out.begin(), gdn_out.end(), 0.0f);
        for (int hd = 0; hd < h; ++hd) {
            float* S = state.state.data() + static_cast<size_t>(hd) * d * d;
            for (int st = 0; st < r; ++st) {
                const float decay = std::exp(st == 0 ? g[static_cast<size_t>(hd)] : 0.0f);
                for (int j = 0; j < d; ++j) {
                    float* row = S + static_cast<size_t>(j) * d;
                    for (int i = 0; i < d; ++i) row[i] *= decay;
                }
                for (int i = 0; i < d; ++i) kcur[static_cast<size_t>(i)] = kn[static_cast<size_t>(st * h * d + hd * d + i)];
                for (int j = 0; j < d; ++j) {
                    if (j < v) vcur[static_cast<size_t>(j)] = mixed[static_cast<size_t>(h * d * (1 + r) + st * h * v + hd * v + j)];
                    else vcur[static_cast<size_t>(j)] = 0.0f;
                }
                const float b = bpt[st * h + hd];
                for (int j = 0; j < d; ++j) {
                    const float* row = S + static_cast<size_t>(j) * d;
                    double dot = 0.0;
                    for (int i = 0; i < d; ++i) dot += static_cast<double>(row[i]) * kcur[static_cast<size_t>(i)];
                    delta[static_cast<size_t>(j)] = (vcur[static_cast<size_t>(j)] - static_cast<float>(dot)) * b;
                }
                for (int j = 0; j < d; ++j) {
                    float* row = S + static_cast<size_t>(j) * d;
                    const float dv = delta[static_cast<size_t>(j)];
                    for (int i = 0; i < d; ++i) row[i] += dv * kcur[static_cast<size_t>(i)];
                }
                if (st == r - 1) {
                    for (int j = 0; j < v; ++j) {
                        const float* row = S + static_cast<size_t>(j) * d;
                        double dot = 0.0;
                        for (int i = 0; i < d; ++i) dot += static_cast<double>(row[i]) * qn[static_cast<size_t>(hd * d + i)];
                        gdn_out[static_cast<size_t>(hd * v + j)] = static_cast<float>(dot) * (1.0f / std::sqrt(static_cast<float>(d)));
                    }
                }
            }
        }
        const float* gt = gate.data() + t * static_cast<size_t>(h * v);
        for (size_t i = 0; i < gated.size(); ++i) {
            const float sg = gt[i] / (1.0f + std::exp(-gt[i]));
            gated[i] = gdn_out[i] * sg;
        }
        for (int hd = 0; hd < h; ++hd) {
            linalg::rmsnorm_f32(gated.data() + static_cast<size_t>(hd * v),
                                normw.data() + static_cast<size_t>(hd * v), v,
                                m.hp.f_norm_rms_eps, normed.data() + static_cast<size_t>(hd * v));
        }
        std::copy(normed.begin(), normed.end(), normed_all.begin() + t * static_cast<size_t>(h * v));
    }
    const double t_conv = gmsec(gt1, std::chrono::steady_clock::now());
    auto gt2 = std::chrono::steady_clock::now();
    if (!linear_mapped(m, *l.wo, normed_all.data(), out, n_tokens, err)) return false;
    if (std::getenv("LUONNOTAR_GDP_TRACE")) {
        std::fprintf(stderr, "gdp_batch layer=%d N=%d proj=%.2f conv=%.2f wo=%.2f ms\n",
                     il, n_tokens, t_proj, t_conv, gmsec(gt2, std::chrono::steady_clock::now()));
    }
    return true;
}

} // namespace luonnotar::mistral
