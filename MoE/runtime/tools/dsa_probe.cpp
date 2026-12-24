#include "luonnotar/mistral_dsa.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: %s MODEL LAYER X0_F32 X1_F32 OUT0_F32 OUT1_F32 [TOPK_OVERRIDE]\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    const int il = std::stoi(argv[2]);
    const int n = m.hp.n_embd;
    std::vector<float> x0(static_cast<size_t>(n)), x1(static_cast<size_t>(n));
    auto load = [&](const char* path, std::vector<float>& v) -> bool {
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        return static_cast<size_t>(f.gcount()) == v.size() * sizeof(float);
    };
    if (!load(argv[3], x0) || !load(argv[4], x1)) { std::fprintf(stderr, "short input\n"); return 1; }
    mistral::DsaState st;
    st.reset();
    const int topk = argc == 8 ? std::stoi(argv[7]) : 0;
    std::vector<float> y0(static_cast<size_t>(n)), y1(static_cast<size_t>(n));
    if (!mistral::dsa_forward(m, il, x0.data(), st, y0.data(), err, nullptr, topk)) { std::fprintf(stderr, "dsa0 failed: %s\n", err.c_str()); return 1; }
    if (!mistral::dsa_forward(m, il, x1.data(), st, y1.data(), err, nullptr, topk)) { std::fprintf(stderr, "dsa1 failed: %s\n", err.c_str()); return 1; }
    for (int i = 0; i < 2; ++i) {
        std::ofstream out(argv[5 + i], std::ios::binary);
        const auto& y = i == 0 ? y0 : y1;
        out.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
        if (!out) return 1;
    }
    return 0;
}
