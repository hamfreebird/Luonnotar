#include "luonnotar/sycl_gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const int nt = argc > 1 ? std::stoi(argv[1]) : 8;
    const int heads = 24, d = 128, v = 64, r = 3;
    const int channels = heads * (d + r * (d + v));
    const size_t n_state = static_cast<size_t>(heads) * d * d;
    std::vector<float> state0(n_state), qn(static_cast<size_t>(nt) * heads * d),
        kn(static_cast<size_t>(nt) * r * heads * d), mixed(static_cast<size_t>(nt) * channels),
        beta(static_cast<size_t>(nt) * r * heads), g(static_cast<size_t>(nt) * heads),
        outgpu(static_cast<size_t>(nt) * heads * v), outcpu(outgpu.size()), stategpu(n_state);
    for (size_t i = 0; i < n_state; ++i) state0[i] = std::sin(static_cast<float>(i) * 0.001f) * 0.05f;
    for (size_t i = 0; i < qn.size(); ++i) qn[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.3f;
    for (size_t i = 0; i < kn.size(); ++i) kn[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.3f;
    for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = std::sin(static_cast<float>(i) * 0.007f) * 0.2f;
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.1f;
    for (size_t i = 0; i < g.size(); ++i) g[i] = -0.05f;
    std::string err;
    if (!luonnotar::sycl_backend::gdp_state_batch(state0.data(), stategpu.data(), heads, d, v, r,
                                                   qn.data(), kn.data(), mixed.data(), beta.data(), g.data(), nt, outgpu.data(), err)) {
        std::fprintf(stderr, "gpu warmup: %s\n", err.c_str()); return 1;
    }
    // CPU reference mirroring the sequential single-token recurrence.
    std::vector<float> sc = state0;
    for (int t = 0; t < nt; ++t) {
        for (int hd = 0; hd < heads; ++hd) {
            float* S = sc.data() + static_cast<size_t>(hd) * d * d;
            for (int st = 0; st < r; ++st) {
                const float decay = st == 0 ? std::exp(g[static_cast<size_t>(t) * heads + hd]) : 1.0f;
                for (int j = 0; j < d; ++j) for (int i = 0; i < d; ++i) S[j * d + i] *= decay;
                std::vector<float> kv(d), row(d);
                for (int i = 0; i < d; ++i) kv[i] = kn[static_cast<size_t>(t) * r * heads * d + static_cast<size_t>(st) * heads * d + hd * d + i];
                for (int j = 0; j < d; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < d; ++i) dot += static_cast<double>(S[j * d + i]) * kv[i];
                    const float vv = j < v ? mixed[static_cast<size_t>(t) * channels + static_cast<size_t>(heads) * d * (1 + r) + static_cast<size_t>(st) * heads * v + hd * v + j] : 0.0f;
                    const float b = beta[static_cast<size_t>(t) * r * heads + static_cast<size_t>(st) * heads + hd];
                    const float delta = (vv - static_cast<float>(dot)) * b;
                    for (int i = 0; i < d; ++i) S[j * d + i] += delta * kv[i];
                }
                if (st == r - 1) {
                    for (int j = 0; j < v; ++j) {
                        double dq = 0.0;
                        for (int i = 0; i < d; ++i) dq += static_cast<double>(S[j * d + i]) * qn[static_cast<size_t>(t) * heads * d + hd * d + i];
                        outcpu[static_cast<size_t>(t) * heads * v + hd * v + j] = static_cast<float>(dq) * (1.0f / std::sqrt(static_cast<float>(d)));
                    }
                }
            }
        }
    }
    auto md = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i])); return m;
    };
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) {
        if (!luonnotar::sycl_backend::gdp_state_batch(state0.data(), stategpu.data(), heads, d, v, r,
                                                       qn.data(), kn.data(), mixed.data(), beta.data(), g.data(), nt, outgpu.data(), err)) return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("nt=%d gdn_maxdiff=%.9g state_maxdiff=%.9g avg_ms=%.3f\n", nt,
                md(outcpu, outgpu), md(sc, stategpu),
                std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0);
    return 0;
}
