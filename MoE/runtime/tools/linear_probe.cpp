#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_model.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s MODEL TENSOR INPUT_F32 OUTPUT_F32 ROWS_LIMIT\n", argv[0]);
        return 2;
    }
    mistral::Model model;
    std::string err;
    if (!model.open(argv[1], err)) {
        std::fprintf(stderr, "model open failed: %s\n", err.c_str());
        return 1;
    }
    const gguf::TensorInfo* w = model.tensor(argv[2]);
    if (!w) {
        std::fprintf(stderr, "missing tensor: %s\n", argv[2]);
        return 1;
    }
    const int64_t cols = static_cast<int64_t>(w->dims[0]);
    std::vector<float> x(static_cast<size_t>(cols));
    {
        std::ifstream in(argv[3], std::ios::binary);
        in.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        if ((size_t)in.gcount() != x.size() * sizeof(float)) {
            std::fprintf(stderr, "short input\n");
            return 1;
        }
    }
    const int64_t rows_limit = std::stoll(argv[5]);
    const int64_t rows = std::min<int64_t>(rows_limit, static_cast<int64_t>(w->dims[1]));
    std::vector<float> y(static_cast<size_t>(rows));
    if (!linalg::linear_f32(model.reader, *w, x.data(), y.data(), 1, err, rows_limit)) {
        std::fprintf(stderr, "linear failed: %s\n", err.c_str());
        return 1;
    }
    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
    if (!out) { std::fprintf(stderr, "write failed\n"); return 1; }
    return 0;
}
