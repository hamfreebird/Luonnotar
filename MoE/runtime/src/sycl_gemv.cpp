#include "luonnotar/sycl_gemv.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace luonnotar::sycl_backend {
namespace {

inline float f16val(const uint8_t* p) {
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
    const float d = f16val(b);
    const float mn = f16val(b + 2);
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
    const float d = f16val(b + 208);
    const int half = idx / 128;
    const int w = idx % 128;
    const int group = w / 32;
    const int l = w % 32;
    const uint8_t* ql = b + half * 64;
    const uint8_t* qh = b + 128 + half * 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half * 8;
    const int is = l / 16;
    int q = 0, si = 0;
    if (group == 0) { q = (ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4); si = is + 0; }
    else if (group == 1) { q = (ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4); si = is + 2; }
    else if (group == 2) { q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4); si = is + 4; }
    else { q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4); si = is + 6; }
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

struct Runtime {
    std::unique_ptr<sycl::queue> q;
    std::string error;
    bool ready = false;
};

struct CacheEntry {
    size_t bytes = 0;
    uint8_t* ptr = nullptr;
    uint64_t last_use = 0;
};

Runtime& runtime(std::string& err) {
    static Runtime r;
    if (!r.ready) {
        try {
            r.q = std::make_unique<sycl::queue>(sycl::gpu_selector_v,
                sycl::property_list{sycl::property::queue::in_order()});
            r.ready = true;
        } catch (const std::exception& e) {
            r.error = e.what();
        }
    }
    if (!r.ready) err = "SYCL device init failed: " + r.error;
    return r;
}

struct WeightCache {
    std::unordered_map<uint64_t, CacheEntry> entries;
    size_t used_bytes = 0;
    size_t capacity_bytes = 5000ull * 1024ull * 1024ull;
    uint64_t clock = 0;
    bool initialized = false;
};

struct Stats {
    uint64_t calls = 0, hits = 0, misses = 0, upload_bytes = 0;
    double total_ms = 0.0;
    ~Stats() {
        if (std::getenv("LUONNOTAR_SYCL_STATS")) {
            std::fprintf(stderr, "sycl_stats calls=%llu hits=%llu misses=%llu upload_mb=%.1f gemv_ms=%.1f\n",
                         static_cast<unsigned long long>(calls), static_cast<unsigned long long>(hits),
                         static_cast<unsigned long long>(misses), upload_bytes / 1048576.0, total_ms);
        }
    }
};

Stats& stats() { static Stats s; return s; }

uint64_t key_for(const uint8_t* w, size_t bytes) {
    // The pointer+length pair identifies an immutable weight slice.
    return (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w)) >> 4) ^
           (static_cast<uint64_t>(bytes) * 0x9e3779b97f4a7c15ull);
}

WeightCache& weight_cache() {
    static WeightCache c;
    if (!c.initialized) {
        c.initialized = true;
        if (const char* s = std::getenv("LUONNOTAR_SYCL_CACHE_MB")) {
            const long mb = std::atol(s);
            c.capacity_bytes = mb > 0 ? static_cast<size_t>(mb) * 1024ull * 1024ull : 0;
        }
    }
    return c;
}

void evict_to_fit(sycl::queue& q, WeightCache& c, size_t need) {
    while (c.used_bytes + need > c.capacity_bytes && !c.entries.empty()) {
        auto victim = c.entries.begin();
        for (auto it = c.entries.begin(); it != c.entries.end(); ++it) {
            if (it->second.last_use < victim->second.last_use) victim = it;
        }
        sycl::free(victim->second.ptr, q);
        c.used_bytes -= victim->second.bytes;
        c.entries.erase(victim);
    }
}

} // namespace

bool gemv_raw(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
              const float* x, float* y, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    Stats& st = stats();
    ++st.calls;
    int be = 0, bb = 0;
    switch (type_id) {
        case 0: be = 1; bb = 4; break;
        case 1: be = 1; bb = 2; break;
        case 12: be = 256; bb = 144; break;
        case 14: be = 256; bb = 210; break;
        case 39: be = 32; bb = 17; break;
        default: return false;
    }
    if (!w || rows <= 0 || cols <= 0 || !x || !y || cols % be != 0) return false;
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        const size_t row_bytes = static_cast<size_t>(cols) / be * bb;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        uint8_t* dw = nullptr;
        const bool may_cache = cache.capacity_bytes > 0 && wbytes <= cache.capacity_bytes;
        const uint64_t key = key_for(w, wbytes);
        bool cached_hit = false;
        if (may_cache) {
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw = it->second.ptr;
                it->second.last_use = ++cache.clock;
                cached_hit = true;
            }
        }
        if (cached_hit) ++st.hits; else ++st.misses;
        if (!dw) {
            if (may_cache) {
                evict_to_fit(q, cache, wbytes);
                dw = sycl::malloc_device<uint8_t>(wbytes, q);
            } else {
                dw = sycl::malloc_device<uint8_t>(wbytes, q);
            }
        }
        float* dx = sycl::malloc_device<float>(static_cast<size_t>(cols), q);
        float* dy = sycl::malloc_device<float>(static_cast<size_t>(rows), q);
        if (!dw || !dx || !dy) {
            if (dw) sycl::free(dw, q);
            if (dx) sycl::free(dx, q);
            if (dy) sycl::free(dy, q);
            err = "SYCL device allocation failed"; return false;
        }
        if (!cached_hit) q.memcpy(dw, w, wbytes).wait();
        if (!cached_hit) st.upload_bytes += wbytes;
        if (may_cache && !cached_hit) {
            CacheEntry e;
            e.bytes = wbytes; e.ptr = dw; e.last_use = ++cache.clock;
            cache.entries.emplace(key, e);
            cache.used_bytes += wbytes;
        }
        q.memcpy(dx, x, static_cast<size_t>(cols) * sizeof(float)).wait();
        const int WG = 128;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
            const int row = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_linear_id());
            const uint8_t* wr = dw + static_cast<size_t>(row) * row_bytes;
            float acc = 0.0f;
            if (type_id == 39) {
                for (int col = tid; col < cols; col += WG) {
                    acc += mxfp4_elem(wr + static_cast<size_t>(col / 32) * bb, col & 31) * dx[col];
                }
            } else if (type_id == 0) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int col = tid; col < cols; col += WG) acc += wf[col] * dx[col];
            } else if (type_id == 1) {
                for (int col = tid; col < cols; col += WG) acc += f16val(wr + static_cast<size_t>(col) * 2) * dx[col];
            } else {
                const int nblocks = cols / be;
                for (int blk = 0; blk < nblocks; ++blk) {
                    const uint8_t* b = wr + static_cast<size_t>(blk) * bb;
                    for (int j = tid; j < be; j += WG) {
                        const float we = type_id == 12 ? q4k_elem(b, j) : q6k_elem(b, j);
                        acc += we * dx[blk * be + j];
                    }
                }
            }
            const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) dy[row] = total;
        }).wait();
        q.memcpy(y, dy, static_cast<size_t>(rows) * sizeof(float)).wait();
        if (!may_cache) sycl::free(dw, q);
        sycl::free(dx, q); sycl::free(dy, q);
        st.total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL GEMV failed: ") + e.what();
        return false;
    }
}

bool gemv_multi(uint32_t type_id, int count, const uint8_t* const* weights,
                int64_t rows_each, int64_t cols, const float* x, float* y,
                std::string& err, bool per_slice_x) {
    int be = 0, bb = 0;
    switch (type_id) {
        case 0: be = 1; bb = 4; break;
        case 1: be = 1; bb = 2; break;
        case 12: be = 256; bb = 144; break;
        case 14: be = 256; bb = 210; break;
        case 39: be = 32; bb = 17; break;
        default: return false;
    }
    if (!weights || count <= 0 || rows_each <= 0 || cols <= 0 || !x || !y || cols % be != 0) return false;
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        WeightCache& cache = weight_cache();
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / be * bb;
        const size_t wbytes = static_cast<size_t>(rows_each) * row_bytes;
        const bool may_cache = cache.capacity_bytes > 0 && wbytes <= cache.capacity_bytes;
        std::vector<uint8_t*> dw(count, nullptr);
        std::vector<bool> temp(count, false);
        for (int i = 0; i < count; ++i) {
            if (!weights[i]) { err = "gemv_multi: null weight slice"; return false; }
            bool hit = false;
            if (may_cache) {
                const uint64_t key = key_for(weights[i], wbytes);
                auto it = cache.entries.find(key);
                if (it != cache.entries.end() && it->second.bytes == wbytes) {
                    dw[i] = it->second.ptr;
                    it->second.last_use = ++cache.clock;
                    hit = true;
                }
            }
            if (hit) {
                ++st.hits;
            } else {
                ++st.misses;
                if (may_cache) {
                    evict_to_fit(q, cache, wbytes);
                    dw[i] = sycl::malloc_device<uint8_t>(wbytes, q);
                } else {
                    dw[i] = sycl::malloc_device<uint8_t>(wbytes, q);
                    temp[i] = true;
                }
                if (!dw[i]) { err = "gemv_multi: device weight allocation failed"; return false; }
                q.memcpy(dw[i], weights[i], wbytes).wait();
                st.upload_bytes += wbytes;
                if (may_cache) {
                    CacheEntry e; e.bytes = wbytes; e.ptr = dw[i]; e.last_use = ++cache.clock;
                    cache.entries.emplace(key_for(weights[i], wbytes), e);
                    cache.used_bytes += wbytes;
                }
            }
        }
        const size_t total_rows = static_cast<size_t>(count) * static_cast<size_t>(rows_each);
        std::vector<uint64_t> host_ptrs(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) host_ptrs[static_cast<size_t>(i)] = reinterpret_cast<uintptr_t>(dw[i]);
        uint64_t* dptrs = sycl::malloc_device<uint64_t>(static_cast<size_t>(count), q);
        const size_t x_elems = per_slice_x ? static_cast<size_t>(count) * static_cast<size_t>(cols)
                                           : static_cast<size_t>(cols);
        float* dx = sycl::malloc_device<float>(x_elems, q);
        float* dy = sycl::malloc_device<float>(total_rows, q);
        q.memcpy(dptrs, host_ptrs.data(), static_cast<size_t>(count) * sizeof(uint64_t)).wait();
        q.memcpy(dx, x, x_elems * sizeof(float)).wait();
        const int WG = 128;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(total_rows * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
            const int row = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_linear_id());
            const int which = row / static_cast<int>(rows_each);
            const int local_row = row % static_cast<int>(rows_each);
            const uint8_t* wr = reinterpret_cast<const uint8_t*>(dptrs[which]) +
                                static_cast<size_t>(local_row) * row_bytes;
            const float* xv = dx + (per_slice_x ? static_cast<size_t>(which) * static_cast<size_t>(cols) : 0);
            float acc = 0.0f;
            if (type_id == 39) {
                for (int col = tid; col < cols; col += WG) {
                    acc += mxfp4_elem(wr + static_cast<size_t>(col / 32) * bb, col & 31) * xv[col];
                }
            } else if (type_id == 0) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int col = tid; col < cols; col += WG) acc += wf[col] * xv[col];
            } else if (type_id == 1) {
                for (int col = tid; col < cols; col += WG) acc += f16val(wr + static_cast<size_t>(col) * 2) * xv[col];
            } else {
                const int nblocks = cols / be;
                for (int blk = 0; blk < nblocks; ++blk) {
                    const uint8_t* b = wr + static_cast<size_t>(blk) * bb;
                    for (int j = tid; j < be; j += WG) {
                        const float we = type_id == 12 ? q4k_elem(b, j) : q6k_elem(b, j);
                        acc += we * xv[blk * be + j];
                    }
                }
            }
            const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) dy[row] = total;
        }).wait();
        q.memcpy(y, dy, total_rows * sizeof(float)).wait();
        for (int i = 0; i < count; ++i) if (temp[i]) sycl::free(dw[i], q);
        sycl::free(dptrs, q); sycl::free(dx, q); sycl::free(dy, q);
        st.total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL multi GEMV failed: ") + e.what();
        return false;
    }
}

} // namespace luonnotar::sycl_backend
