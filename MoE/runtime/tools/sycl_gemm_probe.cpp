#include "luonnotar/sycl_gemv.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: %s TYPE_ID W.bin ROWS COLS X.bin NTOK Y.bin ITERS\n", argv[0]);
        return 2;
    }
    const uint32_t type = static_cast<uint32_t>(std::stoul(argv[1]));
    const int rows = std::stoi(argv[3]), cols = std::stoi(argv[4]), ntok = std::stoi(argv[6]), iters = std::stoi(argv[8]);
    size_t block_elems = 1, block_bytes = 4;
    switch (type) { case 0: block_elems=1; block_bytes=4; break; case 1: block_elems=1; block_bytes=2; break;
        case 12: block_elems=256; block_bytes=144; break; case 14: block_elems=256; block_bytes=210; break;
        case 39: block_elems=32; block_bytes=17; break; default: return 2; }
    const size_t wb = static_cast<size_t>(rows) * cols / block_elems * block_bytes;
    std::vector<uint8_t> w(wb);
    { std::ifstream f(argv[2], std::ios::binary); f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(wb));
      if (static_cast<size_t>(f.gcount()) != wb) return 1; }
    std::vector<float> x(static_cast<size_t>(ntok) * cols), y(static_cast<size_t>(ntok) * rows);
    { std::ifstream f(argv[5], std::ios::binary); f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size()*4));
      if (static_cast<size_t>(f.gcount()) != x.size()*4) return 1; }
    std::string err;
    // First call performs SYCL JIT/device initialization; exclude it from the
    // steady-state timing just like the linear-probe warmup.
    if (!luonnotar::sycl_backend::gemm_raw(type, w.data(), rows, cols, x.data(), y.data(), ntok, err)) {
        std::fprintf(stderr, "gemm warmup failed: %s\n", err.c_str()); return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!luonnotar::sycl_backend::gemm_raw(type, w.data(), rows, cols, x.data(), y.data(), ntok, err)) {
            std::fprintf(stderr, "gemm failed: %s\n", err.c_str()); return 1;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::ofstream o(argv[7], std::ios::binary); o.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size()*4));
    std::printf("type=%u rows=%d cols=%d ntok=%d avg_ms=%.4f\n", type, rows, cols, ntok, ms);
    if (std::getenv("LUONNOTAR_COMPARE_EXACT")) {
        std::vector<float> y2(y.size());
        if (!luonnotar::sycl_backend::gemm_raw_token_tiled(type, w.data(), rows, cols, x.data(), y2.data(), ntok, err)) {
            std::fprintf(stderr, "exact-tile warmup failed: %s\n", err.c_str()); return 1;
        }
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (!luonnotar::sycl_backend::gemm_raw_token_tiled(type, w.data(), rows, cols, x.data(), y2.data(), ntok, err)) {
                std::fprintf(stderr, "exact-tile failed: %s\n", err.c_str()); return 1;
            }
        }
        auto t3 = std::chrono::steady_clock::now();
        const double ms2 = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
        float maxd = 0.0f;
        size_t ndiff = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const float d = std::fabs(y[i] - y2[i]);
            if (d > maxd) maxd = d;
            if (y[i] != y2[i]) ++ndiff;
        }
        std::printf("exact_tile avg_ms=%.4f max_abs=%.9g ndiff=%zu/%zu\n", ms2, maxd, ndiff, y.size());
    }
    return 0;
}
