#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_model.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s MODEL LAYER EXPERT INPUT_F32 OUTPUT_F32\n", argv[0]);
        return 2;
    }
    mistral::Model model;
    std::string err;
    if (!model.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int il = std::stoi(argv[2]);
    const int expert = std::stoi(argv[3]);
    if (il < 0 || il >= model.hp.n_layer_all || !model.layers[il].is_moe ||
        expert < 0 || expert >= model.hp.n_expert) {
        std::fprintf(stderr, "invalid layer/expert\n"); return 1;
    }
    const auto& ex = model.experts[il];
    const int64_t cols = static_cast<int64_t>(ex.up->dims[0]);
    const int64_t f = static_cast<int64_t>(ex.up->dims[1]);
    const size_t xcount = static_cast<size_t>(cols);
    std::vector<float> x(xcount), h(static_cast<size_t>(f)), y(static_cast<size_t>(cols));
    {
        std::ifstream in(argv[4], std::ios::binary);
        in.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        if ((size_t)in.gcount() != x.size() * sizeof(float)) { std::fprintf(stderr, "short input\n"); return 1; }
    }
    if (!linalg::linear_slice_f32(model.reader, *ex.up,
                                 static_cast<uint64_t>(expert) * ex.up_bytes_per_expert,
                                 f, cols, x.data(), h.data(), 1, err)) {
        std::fprintf(stderr, "up failed: %s\n", err.c_str()); return 1;
    }
    for (float& v : h) { if (v < 0.0f) v = 0.0f; if (v > 16.0f) v = 16.0f; v *= v; }
    if (!linalg::linear_slice_f32(model.reader, *ex.down,
                                 static_cast<uint64_t>(expert) * ex.down_bytes_per_expert,
                                 cols, f, h.data(), y.data(), 1, err)) {
        std::fprintf(stderr, "down failed: %s\n", err.c_str()); return 1;
    }
    std::ofstream out(argv[5], std::ios::binary);
    out.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
    return out ? 0 : 1;
}
