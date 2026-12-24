#include "luonnotar/mistral_gdp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    const int il = argc >= 3 ? std::stoi(argv[2]) : 0;
    const int ntok = argc >= 4 ? std::stoi(argv[3]) : 8;
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || !m.hp.is_recurrent[il]) return 2;
    const int n = m.hp.n_embd;
    std::vector<float> x(static_cast<size_t>(ntok) * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.25f;
    mistral::GdpState a, b;
    a.reset(16896, 24, 128); b.reset(16896, 24, 128);
    std::vector<float> ref(static_cast<size_t>(ntok) * n), bat(static_cast<size_t>(ntok) * n);
    for (int t = 0; t < ntok; ++t) {
        if (!mistral::gdp_forward(m, il, x.data() + static_cast<size_t>(t) * n, a,
                                  ref.data() + static_cast<size_t>(t) * n, err)) {
            std::fprintf(stderr, "seq: %s\n", err.c_str()); return 1;
        }
    }
    if (!mistral::gdp_forward_batch(m, il, x.data(), ntok, b, bat.data(), err)) {
        std::fprintf(stderr, "batch: %s\n", err.c_str()); return 1;
    }
    auto maxdiff = [](const std::vector<float>& p, const std::vector<float>& q) {
        float md = 0.0f; for (size_t i = 0; i < p.size(); ++i) md = std::max(md, std::fabs(p[i] - q[i])); return md;
    };
    std::printf("layer=%d ntok=%d out_maxdiff=%.9g conv_maxdiff=%.9g state_maxdiff=%.9g\n",
                il, ntok, maxdiff(ref, bat), maxdiff(a.conv_state, b.conv_state), maxdiff(a.state, b.state));
    return 0;
}
