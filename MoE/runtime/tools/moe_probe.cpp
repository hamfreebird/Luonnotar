#include "luonnotar/mistral_moe.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s MODEL LAYER X_F32 ROUTED_F32 OUT_F32 TRACE_JSON\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    const int il = std::stoi(argv[2]);
    const int n = m.hp.n_embd;
    std::vector<float> x(static_cast<size_t>(n)), routed(static_cast<size_t>(n)), y(static_cast<size_t>(n));
    auto load = [&](const char* path, std::vector<float>& v) -> bool {
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        return static_cast<size_t>(f.gcount()) == v.size() * sizeof(float);
    };
    if (!load(argv[3], x) || !load(argv[4], routed)) { std::fprintf(stderr, "short input\n"); return 1; }
    mistral::MoeTrace trace;
    if (!mistral::moe_forward(m, il, x.data(), routed.data(), y.data(), err, &trace)) {
        std::fprintf(stderr, "moe failed: %s\n", err.c_str()); return 1;
    }
    std::ofstream out(argv[5], std::ios::binary);
    out.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
    std::ofstream tr(argv[6]);
    tr << "{\"selected\": [";
    for (int j = 0; j < 10; ++j) tr << (j ? ", " : "") << trace.selected[j];
    tr << "], \"weights\": [";
    for (int j = 0; j < 10; ++j) tr << (j ? ", " : "") << trace.weights[j];
    tr << "]}";
    return out && tr ? 0 : 1;
}
