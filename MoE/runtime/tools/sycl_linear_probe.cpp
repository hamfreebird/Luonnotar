#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

inline float f16(const uint8_t* p) {
    return static_cast<float>(*reinterpret_cast<const sycl::half*>(p));
}

inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline float q4k_elem(const uint8_t* b, int idx) {
    const float d = f16(b);
    const float mn = f16(b + 2);
    const int seg = idx / 64;
    const int sub = (idx % 64) / 32;
    const int l = idx % 32;
    uint8_t sc, m;
    scale_min_k4(seg * 2 + sub, b + 4, sc, m);
    const uint8_t byte = b[16 + seg * 32 + l];
    const int q = sub == 0 ? (byte & 0x0f) : (byte >> 4);
    return d * sc * q - mn * m;
}

inline float q6k_elem(const uint8_t* b, int idx) {
    const float d = f16(b + 208);
    const int half = idx / 128;
    const int w = idx % 128;
    const int group = w / 32;
    const int l = w % 32;
    const uint8_t* ql = b + half * 64;
    const uint8_t* qh = b + 128 + half * 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half * 8;
    const int is = l / 16;
    int q = 0, si = 0;
    if (group == 0) {
        q = (ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4);
        si = is + 0;
    } else if (group == 1) {
        q = (ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4);
        si = is + 2;
    } else if (group == 2) {
        q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        si = is + 4;
    } else {
        q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        si = is + 6;
    }
    return d * sc[si] * (q - 32);
}

inline float mxfp4_elem(const uint8_t* b, int idx) {
    constexpr int8_t kv[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    const uint8_t e = b[0];
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float d = 0.0f;
    std::memcpy(&d, &bits, 4);
    const uint8_t byte = b[1 + (idx & 15)];
    const int q = idx < 16 ? (byte & 0x0f) : (byte >> 4);
    return kv[q] * d;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8 && argc != 9) {
        std::fprintf(stderr, "usage: %s q4k|q6k|mxfp4 W.bin ROWS COLS X.f32 Y.f32 [iters]\n", argv[0]);
        return 2;
    }
    const std::string type = argv[1];
    const int type_id = type == "q4k" ? 0 : type == "q6k" ? 1 : 2;
    const int rows = std::stoi(argv[3]);
    const int cols = std::stoi(argv[4]);
    const int iters = argc == 9 ? std::stoi(argv[8]) : 10;
    const int be = type == "q4k" ? 256 : type == "q6k" ? 256 : 32;
    const int bb = type == "q4k" ? 144 : type == "q6k" ? 210 : 17;
    if (cols % be != 0) { std::fprintf(stderr, "cols not block aligned\n"); return 2; }
    if (rows <= 0 || cols <= 0 || iters <= 0) return 2;
    const size_t wbytes = static_cast<size_t>(rows) * cols / be * bb;
    std::vector<uint8_t> w(wbytes);
    {
        std::ifstream f(argv[2], std::ios::binary);
        f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size()));
        if (static_cast<size_t>(f.gcount()) != w.size()) { std::fprintf(stderr, "short weight\n"); return 1; }
    }
    std::vector<float> x(static_cast<size_t>(cols));
    {
        std::ifstream f(argv[5], std::ios::binary);
        f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        if (static_cast<size_t>(f.gcount()) != x.size() * sizeof(float)) { std::fprintf(stderr, "short x\n"); return 1; }
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
        std::printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        uint8_t* dw = sycl::malloc_device<uint8_t>(w.size(), q);
        float* dx = sycl::malloc_device<float>(x.size(), q);
        float* dy = sycl::malloc_device<float>(static_cast<size_t>(rows), q);
        q.memcpy(dw, w.data(), w.size()).wait();
        q.memcpy(dx, x.data(), x.size() * sizeof(float)).wait();
        const size_t row_bytes = static_cast<size_t>(cols) / be * bb;
        int WG = type == "mxfp4" ? 128 : 128;
        if (const char* env = std::getenv("SYCL_WG")) {
            const int v = std::atoi(env);
            if (v == 32 || v == 64 || v == 128 || v == 256 || v == 512) WG = v;
        }
        auto launch = [&]() {
            q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int row = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_linear_id());
                const uint8_t* wr = dw + static_cast<size_t>(row) * row_bytes;
                float acc = 0.0f;
                const int nblocks = cols / be;
                if (type_id == 2) {
                    // MXFP4 blocks are only 32 wide: flatten columns so every
                    // thread in the workgroup participates across blocks.
                    for (int col = tid; col < cols; col += WG) {
                        const int blk = col / 32;
                        const int elem = col & 31;
                        acc += mxfp4_elem(wr + static_cast<size_t>(blk) * bb, elem) * dx[col];
                    }
                } else {
                    for (int blk = 0; blk < nblocks; ++blk) {
                        const uint8_t* b = wr + static_cast<size_t>(blk) * bb;
                        for (int j = tid; j < be; j += WG) {
                            float we = type_id == 0 ? q4k_elem(b, j) : q6k_elem(b, j);
                            acc += we * dx[blk * be + j];
                        }
                    }
                }
                const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                if (tid == 0) dy[row] = total;
            });
        };
        launch(); q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) launch();
        q.wait();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::vector<float> y(static_cast<size_t>(rows));
        q.memcpy(y.data(), dy, y.size() * sizeof(float)).wait();
        {
            std::ofstream f(argv[6], std::ios::binary);
            f.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
        }
        const double gb = static_cast<double>(w.size() + x.size() * sizeof(float) + y.size() * sizeof(float)) / 1e9;
        std::printf("rows=%d cols=%d type=%s avg_ms=%.4f effective_GBs=%.2f\n", rows, cols, type.c_str(), ms, gb / (ms / 1000.0));
        sycl::free(dw, q); sycl::free(dx, q); sycl::free(dy, q);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SYCL error: %s\n", e.what());
        return 1;
    }
}
