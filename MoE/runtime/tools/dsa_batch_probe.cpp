#include "luonnotar/mistral_dsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    const int il = argc >= 3 ? std::stoi(argv[2]) : 3;
    const int ntok = argc >= 4 ? std::stoi(argv[3]) : 2;
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || m.hp.is_recurrent[il]) return 2;
    const int n = m.hp.n_embd;
    std::vector<float> x(static_cast<size_t>(ntok) * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.2f;
    mistral::DsaState a, b; a.reset(); b.reset();
    std::vector<float> ref(static_cast<size_t>(ntok) * n), bat(static_cast<size_t>(ntok) * n);
    for (int t = 0; t < ntok; ++t) {
        if (!mistral::dsa_forward(m, il, x.data() + static_cast<size_t>(t) * n, a,
                                  ref.data() + static_cast<size_t>(t) * n, err, nullptr, 4)) {
            std::fprintf(stderr, "seq: %s\n", err.c_str()); return 1;
        }
    }
    if (!mistral::dsa_forward_batch(m, il, x.data(), ntok, b, bat.data(), err, 4)) {
        std::fprintf(stderr, "batch: %s\n", err.c_str()); return 1;
    }
    auto maxdiff = [](const std::vector<float>& p, const std::vector<float>& q) {
        float md = 0.0f; for (size_t i = 0; i < p.size(); ++i) md = std::max(md, std::fabs(p[i] - q[i])); return md;
    };
    std::printf("layer=%d ntok=%d out_maxdiff=%.9g k_maxdiff=%.9g v_maxdiff=%.9g idx_maxdiff=%.9g nkv=%d\n",
                il, ntok, maxdiff(ref, bat), maxdiff(a.k_cache, b.k_cache),
                maxdiff(a.v_cache, b.v_cache), maxdiff(a.indexer_keys, b.indexer_keys), b.n_kv);
    return 0;
}
