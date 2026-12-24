#include "luonnotar/linalg.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s W.bin ROWS COLS X.f32 Y.f32 ITERS\n", argv[0]);
        return 2;
    }
    const int rows = std::stoi(argv[2]), cols = std::stoi(argv[3]), iters = std::stoi(argv[6]);
    const size_t wb = static_cast<size_t>(rows) * cols / 32 * 17;
    std::vector<uint8_t> w(wb);
    {
        std::ifstream f(argv[1], std::ios::binary);
        f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(wb));
        if (static_cast<size_t>(f.gcount()) != wb) return 1;
    }
    std::vector<float> x(static_cast<size_t>(cols)), y(static_cast<size_t>(rows));
    {
        std::ifstream f(argv[4], std::ios::binary);
        f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        if (static_cast<size_t>(f.gcount()) != x.size() * sizeof(float)) return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!luonnotar::linalg::mxfp4_gemv_avx2(w.data(), rows, cols, x.data(), y.data())) return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::ofstream o(argv[5], std::ios::binary);
    o.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
    std::printf("rows=%d cols=%d avg_ms=%.4f GBs_effective=%.2f\n", rows, cols, ms,
                (wb + x.size() * 4 + y.size() * 4) / 1e9 / (ms / 1000.0));
    return 0;
}
