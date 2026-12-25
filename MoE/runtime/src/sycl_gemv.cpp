#include "luonnotar/sycl_gemv.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
#include "strata/kernels/native_mmvq.hpp"
#endif

#if defined(__SYCL_DEVICE_ONLY__)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int a, int b, int packed_format);
#endif

namespace luonnotar::sycl_backend {
namespace mx = sycl::ext::oneapi::experimental::matrix;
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

// DP4a wrapper adapted from XeStrata src/kernels/xe/cuda_intrinsics.hpp.
// SPDX-FileCopyrightText: 2026 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
inline int dp4a_i8(int a, int b, int c) {
#if defined(__SYCL_DEVICE_ONLY__)
    return c + __spirv_SDotKHR(a, b, 0);
#else
    int r = c;
    for (int k = 0; k < 4; ++k) r += static_cast<int>(static_cast<int8_t>(a >> (8 * k))) *
                                     static_cast<int>(static_cast<int8_t>(b >> (8 * k)));
    return r;
#endif
}

struct Runtime {
    std::unique_ptr<sycl::queue> q;
    std::string error;
    bool ready = false;
    float* scratch_x = nullptr;
    size_t scratch_x_cap = 0;
    float* scratch_y = nullptr;
    size_t scratch_y_cap = 0;
    uint8_t* scratch_q8 = nullptr;
    size_t scratch_q8_cap = 0;
    uint8_t* scratch_gather = nullptr;
    size_t scratch_gather_cap = 0;
    uint64_t* scratch_ptrs = nullptr;
    size_t scratch_ptrs_cap = 0;
    void* scratch_props = nullptr;
    size_t scratch_props_cap = 0;
};

bool ensure_float(sycl::queue& q, float*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) sycl::free(p, q);
    p = sycl::malloc_device<float>(need, q);
    cap = p ? need : 0;
    return p != nullptr;
}

bool ensure_u8(sycl::queue& q, uint8_t*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) sycl::free(p, q);
    p = sycl::malloc_device<uint8_t>(need, q);
    cap = p ? need : 0;
    return p != nullptr;
}

bool ensure_ptrs(sycl::queue& q, uint64_t*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) sycl::free(p, q);
    p = sycl::malloc_device<uint64_t>(need, q);
    cap = p ? need : 0;
    return p != nullptr;
}

bool ensure_props(sycl::queue& q, void*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) sycl::free(p, q);
    p = sycl::malloc_device(need, q);
    cap = p ? need : 0;
    return p != nullptr;
}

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
    size_t capacity_bytes = 6500ull * 1024ull * 1024ull;
    uint64_t clock = 0;
    bool initialized = false;
};

// Expert weights all have the same byte size in this model (1,671,168 bytes
// for both up and down). A slab of fixed-size slots avoids one device
// malloc/free per cache miss; the default path used to do ~15.7k of each per
// N=1024 prefill. The global WeightCache stays for projection/dense weights.
struct ExpertPool {
    sycl::queue* q = nullptr;
    uint8_t* base = nullptr;
    size_t slot_bytes = 0;
    int n_slots = 0;
    bool init_attempted = false;
    bool disabled = false;
    std::unordered_map<uint64_t, CacheEntry> entries;
    std::vector<int> free_slots;
    uint64_t clock = 0;

    void init(sycl::queue& query, size_t wb) {
        if (init_attempted) return;
        init_attempted = true;
        q = &query;
        slot_bytes = wb;
        size_t mb = 4500;
        if (const char* s = std::getenv("LUONNOTAR_EXPERT_POOL_MB")) {
            const long v = std::atol(s);
            if (v > 0) mb = static_cast<size_t>(v);
            else { disabled = true; return; }
        }
        n_slots = static_cast<int>((mb * 1024ull * 1024ull) / slot_bytes);
        if (n_slots <= 0) { disabled = true; return; }
        base = sycl::malloc_device<uint8_t>(static_cast<size_t>(n_slots) * slot_bytes, query);
        if (!base) { disabled = true; n_slots = 0; return; }
        free_slots.reserve(static_cast<size_t>(n_slots));
        for (int i = 0; i < n_slots; ++i) free_slots.push_back(i);
    }
};

struct FullTensorEntry {
    const uint8_t* base = nullptr;
    uint8_t* dev = nullptr;
    size_t bytes = 0;
    uint64_t last_use = 0;
};

struct FullTensorCache {
    std::vector<FullTensorEntry> entries;
    uint64_t clock = 0;
};

FullTensorCache& full_tensor_cache() { static FullTensorCache c; return c; }

// Upload an entire expert tensor (all 512 experts, ~856 MB per up/down
// tensor) in one sequential memcpy instead of scattering many 1.67 MB
// copies. Layer-major prefill calls up/down for each layer in succession;
// two slots are enough to keep the current layer's pair resident.
uint8_t* acquire_full_tensor(sycl::queue& q, const uint8_t* base, size_t bytes,
                             size_t& uploaded, std::string& err) {
    FullTensorCache& c = full_tensor_cache();
    for (auto& e : c.entries) {
        if (e.base == base && e.bytes == bytes) {
            e.last_use = ++c.clock;
            uploaded = 0;
            return e.dev;
        }
    }
    size_t idx = c.entries.size();
    if (c.entries.size() < 2) {
        c.entries.push_back({});
    } else {
        idx = 0;
        for (size_t i = 1; i < c.entries.size(); ++i)
            if (c.entries[i].last_use < c.entries[idx].last_use) idx = i;
        if (c.entries[idx].bytes != bytes) {
            sycl::free(c.entries[idx].dev, q);
            c.entries[idx].dev = nullptr;
        }
    }
    FullTensorEntry& e = c.entries[idx];
    if (!e.dev) {
        e.dev = sycl::malloc_device<uint8_t>(bytes, q);
        if (!e.dev) { err = "full expert tensor allocation failed"; return nullptr; }
    }
    e.base = base;
    e.bytes = bytes;
    e.last_use = ++c.clock;
    q.memcpy(e.dev, base, bytes);
    uploaded = bytes;
    return e.dev;
}

struct Stats {
    uint64_t calls = 0, hits = 0, misses = 0, upload_bytes = 0;
    double total_ms = 0.0;
    struct Rec { double ms; int kind; int rows; int cols; uint64_t seq; };
    std::vector<Rec> recs;
    ~Stats() {
        if (std::getenv("LUONNOTAR_SYCL_STATS")) {
            std::fprintf(stderr, "sycl_stats calls=%llu hits=%llu misses=%llu upload_mb=%.1f gemv_ms=%.1f\n",
                         static_cast<unsigned long long>(calls), static_cast<unsigned long long>(hits),
                         static_cast<unsigned long long>(misses), upload_bytes / 1048576.0, total_ms);
            if (std::getenv("LUONNOTAR_SYCL_TRACE") && !recs.empty()) {
                std::vector<Rec> s = recs;
                std::sort(s.begin(), s.end(), [](const Rec& a, const Rec& b) { return a.ms > b.ms; });
                const bool all = std::string(std::getenv("LUONNOTAR_SYCL_TRACE")) == "all";
                const size_t n = all ? s.size() : std::min<size_t>(s.size(), 24);
                for (size_t i = 0; i < n; ++i) {
                    std::fprintf(stderr, "  slow[%zu] seq=%llu kind=%d rows=%d cols=%d ms=%.2f\n", i,
                                 static_cast<unsigned long long>(s[i].seq), s[i].kind, s[i].rows, s[i].cols, s[i].ms);
                }
            }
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

ExpertPool& expert_pool() {
    static ExpertPool p;
    return p;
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
        const bool scratch_ok = ensure_float(q, r.scratch_x, r.scratch_x_cap, static_cast<size_t>(cols)) &&
                                ensure_float(q, r.scratch_y, r.scratch_y_cap, static_cast<size_t>(rows));
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        if (!dw || !scratch_ok) {
            if (dw) sycl::free(dw, q);
            err = "SYCL device allocation failed"; return false;
        }
        if (!cached_hit) q.memcpy(dw, w, wbytes);
        if (!cached_hit) st.upload_bytes += wbytes;
        if (may_cache && !cached_hit) {
            CacheEntry e;
            e.bytes = wbytes; e.ptr = dw; e.last_use = ++cache.clock;
            cache.entries.emplace(key, e);
            cache.used_bytes += wbytes;
        }
#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
        static const bool native_mmvq_on = [] {
            const char* s = std::getenv("LUONNOTAR_NATIVE_MMVQ");
            return s && std::atoi(s) != 0;
        }();
        if (native_mmvq_on && (type_id == 12 || type_id == 14)) {
            const size_t qbytes = strata::kernels::native_q8_1_bytes(cols, 1);
            if (!ensure_float(q, r.scratch_x, r.scratch_x_cap, static_cast<size_t>(cols)) ||
                !ensure_float(q, r.scratch_y, r.scratch_y_cap, static_cast<size_t>(rows)) ||
                !ensure_u8(q, r.scratch_q8, r.scratch_q8_cap, qbytes)) {
                if (!may_cache) sycl::free(dw, q);
                err = "native mmvq: activation allocation failed";
                return false;
            }
            float* dxn = r.scratch_x;
            void* dqn = r.scratch_q8;
            float* dyn = r.scratch_y;
            void* stream = static_cast<void*>(&q);
            q.memcpy(dxn, x, static_cast<size_t>(cols) * sizeof(float));
            strata::kernels::quantize_q8_1(dxn, dqn, cols, 1,
                                           strata::kernels::Q81Rule::Decode, stream);
            strata::kernels::native_mmvq(type_id, dw, dqn, dyn, cols, rows, 1, stream);
            q.wait();
            q.memcpy(y, dyn, static_cast<size_t>(rows) * sizeof(float)).wait();
            if (!may_cache) sycl::free(dw, q);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            st.total_ms += ms;
            if (std::getenv("LUONNOTAR_SYCL_TRACE"))
                st.recs.push_back({ms, 13, static_cast<int>(rows), static_cast<int>(cols), st.calls});
            return true;
        }
#endif
        q.memcpy(dx, x, static_cast<size_t>(cols) * sizeof(float));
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
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 0, static_cast<int>(rows), static_cast<int>(cols), st.calls});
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
                q.memcpy(dw[i], weights[i], wbytes);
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
        const size_t x_elems = per_slice_x ? static_cast<size_t>(count) * static_cast<size_t>(cols)
                                           : static_cast<size_t>(cols);
        const bool scratch_ok = ensure_ptrs(q, r.scratch_ptrs, r.scratch_ptrs_cap, static_cast<size_t>(count)) &&
                                ensure_float(q, r.scratch_x, r.scratch_x_cap, x_elems) &&
                                ensure_float(q, r.scratch_y, r.scratch_y_cap, total_rows);
        if (!scratch_ok) { err = "SYCL scratch allocation failed"; return false; }
        uint64_t* dptrs = r.scratch_ptrs;
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        q.memcpy(dptrs, host_ptrs.data(), static_cast<size_t>(count) * sizeof(uint64_t));
        q.memcpy(dx, x, x_elems * sizeof(float));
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
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 1, static_cast<int>(total_rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL multi GEMV failed: ") + e.what();
        return false;
    }
}

bool gemm_raw(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
              const float* x, float* y, int64_t n_tokens, std::string& err) {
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
    if (!w || rows <= 0 || cols <= 0 || !x || !y || n_tokens <= 0 || cols % be != 0) return false;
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
                dw = it->second.ptr; it->second.last_use = ++cache.clock; cached_hit = true;
            }
        }
        if (cached_hit) ++st.hits; else ++st.misses;
        if (!dw) {
            if (may_cache) { evict_to_fit(q, cache, wbytes); dw = sycl::malloc_device<uint8_t>(wbytes, q); }
            else dw = sycl::malloc_device<uint8_t>(wbytes, q);
        }
        const size_t nelem_x = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols);
        const size_t nelem_y = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows);
        const bool scratch_ok = ensure_float(q, r.scratch_x, r.scratch_x_cap, nelem_x) &&
                                ensure_float(q, r.scratch_y, r.scratch_y_cap, nelem_y);
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        if (!dw || !scratch_ok) {
            if (dw) sycl::free(dw, q);
            err = "SYCL device allocation failed"; return false;
        }
        if (!cached_hit) q.memcpy(dw, w, wbytes);
        if (!cached_hit) st.upload_bytes += wbytes;
        if (may_cache && !cached_hit) {
            CacheEntry e; e.bytes = wbytes; e.ptr = dw; e.last_use = ++cache.clock;
            cache.entries.emplace(key, e); cache.used_bytes += wbytes;
        }
        q.memcpy(dx, x, nelem_x * sizeof(float));
        const int WG = 128;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows * n_tokens) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
            const int g = static_cast<int>(it.get_group(0));
            const int row = g / static_cast<int>(n_tokens);
            const int tt = g % static_cast<int>(n_tokens);
            const int tid = static_cast<int>(it.get_local_linear_id());
            const uint8_t* wr = dw + static_cast<size_t>(row) * row_bytes;
            const float* xt = dx + static_cast<size_t>(tt) * cols;
            float acc = 0.0f;
            if (type_id == 39) {
                for (int col = tid; col < cols; col += WG) {
                    const float we = mxfp4_elem(wr + static_cast<size_t>(col / 32) * bb, col & 31);
                    acc += we * xt[col];
                }
            } else if (type_id == 0) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int col = tid; col < cols; col += WG) {
                    const float we = wf[col];
                    acc += we * xt[col];
                }
            } else if (type_id == 1) {
                for (int col = tid; col < cols; col += WG) {
                    const float we = f16val(wr + static_cast<size_t>(col) * 2);
                    acc += we * xt[col];
                }
            } else {
                const int nblocks = cols / be;
                for (int blk = 0; blk < nblocks; ++blk) {
                    const uint8_t* b = wr + static_cast<size_t>(blk) * bb;
                    for (int j = tid; j < be; j += WG) {
                        const float we = type_id == 12 ? q4k_elem(b, j) : q6k_elem(b, j);
                        const int col = blk * be + j;
                        acc += we * xt[col];
                    }
                }
            }
            const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) dy[static_cast<size_t>(tt) * rows + row] = total;
        }).wait();
        q.memcpy(y, dy, nelem_y * sizeof(float)).wait();
        if (!may_cache) sycl::free(dw, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 4, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL GEMM failed: ") + e.what();
        return false;
    }
}

bool gemm_raw_token_tiled(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
                          const float* x, float* y, int64_t n_tokens, std::string& err) {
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
    if (!w || rows <= 0 || cols <= 0 || !x || !y || n_tokens <= 0 || cols % be != 0) return false;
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
                dw = it->second.ptr; it->second.last_use = ++cache.clock; cached_hit = true;
            }
        }
        if (cached_hit) ++st.hits; else ++st.misses;
        if (!dw) {
            if (may_cache) { evict_to_fit(q, cache, wbytes); dw = sycl::malloc_device<uint8_t>(wbytes, q); }
            else dw = sycl::malloc_device<uint8_t>(wbytes, q);
        }
        const size_t nelem_x = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols);
        const size_t nelem_y = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows);
        const bool scratch_ok = ensure_float(q, r.scratch_x, r.scratch_x_cap, nelem_x) &&
                                ensure_float(q, r.scratch_y, r.scratch_y_cap, nelem_y);
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        if (!dw || !scratch_ok) {
            if (dw) sycl::free(dw, q);
            err = "SYCL token-tiled GEMM allocation failed"; return false;
        }
        if (!cached_hit) q.memcpy(dw, w, wbytes);
        if (!cached_hit) st.upload_bytes += wbytes;
        if (may_cache && !cached_hit) {
            CacheEntry e; e.bytes = wbytes; e.ptr = dw; e.last_use = ++cache.clock;
            cache.entries.emplace(key, e); cache.used_bytes += wbytes;
        }
        q.memcpy(dx, x, nelem_x * sizeof(float));
        constexpr int WG = 128, MAXTN = 32;
        int tn = 16;
        if (const char* tn_env = std::getenv("LUONNOTAR_EXACT_TILE_TN")) {
            const int v = std::atoi(tn_env);
            if (v >= 1 && v <= MAXTN) tn = v;
        }
        const int64_t tok_tiles = (n_tokens + tn - 1) / tn;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows * tok_tiles) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
            const int64_t g = static_cast<int64_t>(it.get_group(0));
            const int64_t row = g / tok_tiles;
            const int64_t t0 = (g % tok_tiles) * tn;
            const int tid = static_cast<int>(it.get_local_linear_id());
            const uint8_t* wr = dw + static_cast<size_t>(row) * row_bytes;
            float acc[MAXTN] = {};
            if (type_id == 39) {
                for (int64_t col = tid; col < cols; col += WG) {
                    const float we = mxfp4_elem(wr + static_cast<size_t>(col / 32) * bb, static_cast<int>(col & 31));
                    for (int tt = 0; tt < tn; ++tt) {
                        const int64_t tok = t0 + tt;
                        if (tok < n_tokens) acc[tt] += we * dx[static_cast<size_t>(tok) * cols + col];
                    }
                }
            } else if (type_id == 0) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int64_t col = tid; col < cols; col += WG) {
                    const float we = wf[col];
                    for (int tt = 0; tt < tn; ++tt) {
                        const int64_t tok = t0 + tt;
                        if (tok < n_tokens) acc[tt] += we * dx[static_cast<size_t>(tok) * cols + col];
                    }
                }
            } else if (type_id == 1) {
                for (int64_t col = tid; col < cols; col += WG) {
                    const float we = f16val(wr + static_cast<size_t>(col) * 2);
                    for (int tt = 0; tt < tn; ++tt) {
                        const int64_t tok = t0 + tt;
                        if (tok < n_tokens) acc[tt] += we * dx[static_cast<size_t>(tok) * cols + col];
                    }
                }
            } else {
                const int nblocks = static_cast<int>(cols / be);
                for (int blk = 0; blk < nblocks; ++blk) {
                    const uint8_t* b = wr + static_cast<size_t>(blk) * bb;
                    for (int j = tid; j < be; j += WG) {
                        const float we = type_id == 12 ? q4k_elem(b, j) : q6k_elem(b, j);
                        const int64_t col = static_cast<int64_t>(blk) * be + j;
                        for (int tt = 0; tt < tn; ++tt) {
                            const int64_t tok = t0 + tt;
                            if (tok < n_tokens) acc[tt] += we * dx[static_cast<size_t>(tok) * cols + col];
                        }
                    }
                }
            }
            for (int tt = 0; tt < tn; ++tt) {
                if (t0 + tt < n_tokens) {
                    const float total = sycl::reduce_over_group(it.get_group(), acc[tt], sycl::plus<float>());
                    if (tid == 0) dy[static_cast<size_t>(t0 + tt) * rows + row] = total;
                }
            }
        }).wait();
        q.memcpy(y, dy, nelem_y * sizeof(float)).wait();
        if (!may_cache) sycl::free(dw, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 10, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL token-tiled GEMM failed: ") + e.what();
        return false;
    }
}

bool gemm_expert_buckets(const uint8_t* const* weights, const int* starts,
                         const int* counts, int n_buckets, int64_t rows,
                         int64_t cols, const float* x, float* y, std::string& err,
                         const uint8_t* tensor_base, int n_experts) {
    if (!weights || !starts || !counts || n_buckets <= 0 || rows <= 0 || cols <= 0 || !x || !y || cols % 32 != 0) return false;
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        std::vector<uint8_t*> dw(static_cast<size_t>(n_buckets), nullptr);
        if (tensor_base && n_experts > 0) {
            const size_t tensor_bytes = static_cast<size_t>(n_experts) * wbytes;
            size_t uploaded = 0;
            uint8_t* dev_base = acquire_full_tensor(q, tensor_base, tensor_bytes, uploaded, err);
            if (!dev_base) return false;
            if (uploaded) st.upload_bytes += uploaded;
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(tensor_base);
            for (int b = 0; b < n_buckets; ++b) {
                const uint8_t* w = weights[b];
                if (!w) { err = "gemm_expert_buckets: null weight"; return false; }
                const uintptr_t bw = reinterpret_cast<uintptr_t>(w);
                if (bw < b0 || bw - b0 > tensor_bytes - wbytes) {
                    err = "gemm_expert_buckets: expert slice outside tensor"; return false;
                }
                dw[static_cast<size_t>(b)] = dev_base + (bw - b0);
            }
        } else {
            ExpertPool& ep = expert_pool();
            if (!ep.init_attempted) ep.init(q, wbytes);
            const bool use_pool = !ep.disabled && ep.base != nullptr && ep.slot_bytes == wbytes;
            for (int b = 0; b < n_buckets; ++b) {
                const uint8_t* w = weights[b];
                if (!w) { err = "gemm_expert_buckets: null weight"; return false; }
                const uint64_t key = key_for(w, wbytes);
                if (use_pool) {
                    auto it = ep.entries.find(key);
                    if (it != ep.entries.end() && it->second.bytes == wbytes) {
                        dw[static_cast<size_t>(b)] = it->second.ptr;
                        it->second.last_use = ++ep.clock;
                        ++st.hits;
                    } else {
                        ++st.misses;
                        if (ep.free_slots.empty()) {
                            auto victim = ep.entries.begin();
                            for (auto i = ep.entries.begin(); i != ep.entries.end(); ++i) {
                                if (i->second.last_use < victim->second.last_use) victim = i;
                            }
                            const int slot = static_cast<int>((victim->second.ptr - ep.base) / static_cast<ptrdiff_t>(ep.slot_bytes));
                            ep.entries.erase(victim);
                            ep.free_slots.push_back(slot);
                        }
                        const int slot = ep.free_slots.back();
                        ep.free_slots.pop_back();
                        uint8_t* d = ep.base + static_cast<size_t>(slot) * ep.slot_bytes;
                        q.memcpy(d, w, wbytes);
                        CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++ep.clock;
                        ep.entries.emplace(key, e);
                        st.upload_bytes += wbytes;
                        dw[static_cast<size_t>(b)] = d;
                    }
                    continue;
                }
                auto it = cache.entries.find(key);
                if (it != cache.entries.end() && it->second.bytes == wbytes) {
                    dw[static_cast<size_t>(b)] = it->second.ptr;
                    it->second.last_use = ++cache.clock;
                    ++st.hits;
                } else {
                    ++st.misses;
                    evict_to_fit(q, cache, wbytes);
                    uint8_t* d = sycl::malloc_device<uint8_t>(wbytes, q);
                    if (!d) { err = "gemm_expert_buckets: device allocation failed"; return false; }
                    q.memcpy(d, w, wbytes);
                    CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++cache.clock;
                    cache.entries.emplace(key, e); cache.used_bytes += wbytes;
                    st.upload_bytes += wbytes;
                    dw[static_cast<size_t>(b)] = d;
                }
            }
        }
        int total_rows = 0;
        for (int b = 0; b < n_buckets; ++b) total_rows += counts[b];
        if (total_rows <= 0) return true;
        const size_t nx = static_cast<size_t>(total_rows) * static_cast<size_t>(cols);
        const size_t ny = static_cast<size_t>(total_rows) * static_cast<size_t>(rows);
        if (!ensure_float(q, r.scratch_x, r.scratch_x_cap, nx) ||
            !ensure_float(q, r.scratch_y, r.scratch_y_cap, ny)) {
            err = "gemm_expert_buckets: scratch allocation failed"; return false;
        }
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        q.memcpy(dx, x, nx * sizeof(float));
        int* dst_starts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* dst_counts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        if (!dst_starts || !dst_counts) { err = "gemm_expert_buckets: meta allocation failed"; return false; }
        q.memcpy(dst_starts, starts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dst_counts, counts, static_cast<size_t>(n_buckets) * sizeof(int));
        uint8_t** dst_weights = static_cast<uint8_t**>(sycl::malloc_device(static_cast<size_t>(n_buckets) * sizeof(uint8_t*), q));
        if (!dst_weights) { err = "gemm_expert_buckets: weight table allocation failed"; return false; }
        q.memcpy(dst_weights, dw.data(), static_cast<size_t>(n_buckets) * sizeof(uint8_t*));
        const bool phase_trace = std::getenv("LUONNOTAR_EXPERT_PHASE_TRACE") != nullptr;
        double upload_ms = 0.0;
        double host_ms = 0.0;
        if (phase_trace) {
            host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            q.wait();
            upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        const int WG = 128;
        const bool warp_sub = std::getenv("LUONNOTAR_EXPERT_WARP") != nullptr;
        const bool row_decode = std::getenv("LUONNOTAR_EXPERT_ROWDECODE") != nullptr;
        if (warp_sub) {
            // Four 32-lane subgroups work on four tokens of the same
            // (bucket,row) in parallel. The weight row is still loaded into
            // local memory once, but the per-token reduction is only within
            // a 32-lane subgroup instead of the full 128-thread workgroup.
            // This changes the summation tree, so it is opt-in until the
            // quality comparison is recorded.
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint8_t, 1> lw(sycl::range<1>(row_bytes), h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_buckets) * static_cast<size_t>(rows) * WG), sycl::range<1>(WG)),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(32)]] {
                    const int g = static_cast<int>(it.get_group(0));
                    const int b = g / static_cast<int>(rows);
                    const int row = g % static_cast<int>(rows);
                    const int tid = static_cast<int>(it.get_local_linear_id());
                    const int start = dst_starts[b];
                    const int cnt = dst_counts[b];
                    const uint8_t* wr = dst_weights[b] + static_cast<size_t>(row) * row_bytes;
                    for (size_t k = static_cast<size_t>(tid); k < row_bytes; k += WG) lw[k] = wr[k];
                    it.barrier(sycl::access::fence_space::local_space);
                    const int sub = tid / 32;
                    const int lane = tid & 31;
                    auto sg = it.get_sub_group();
                    for (int z = sub; z < cnt; z += 4) {
                        const float* xt = dx + static_cast<size_t>(start + z) * cols;
                        float acc = 0.0f;
                        for (int col = lane; col < cols; col += 32) {
                            const uint8_t* wb = &lw[static_cast<size_t>(col / 32) * 17];
                            acc += mxfp4_elem(wb, col & 31) * xt[col];
                        }
                        const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) dy[static_cast<size_t>(start + z) * rows + row] = total;
                    }
                });
            }).wait();
        } else if (row_decode) {
            // Decode each weight row once into a local FP32 tile and reuse it
            // for every token in the bucket. The original kernel decoded the
            // same row again for every token (cnt times). Accumulation order
            // per token remains the same strided WG-128 reduction.
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> lwf(static_cast<size_t>(cols), h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_buckets) * static_cast<size_t>(rows) * WG), sycl::range<1>(WG)),
                               [=](sycl::nd_item<1> it) {
                    const int g = static_cast<int>(it.get_group(0));
                    const int b = g / static_cast<int>(rows);
                    const int row = g % static_cast<int>(rows);
                    const int tid = static_cast<int>(it.get_local_linear_id());
                    const int start = dst_starts[b];
                    const int cnt = dst_counts[b];
                    const uint8_t* wr = dst_weights[b] + static_cast<size_t>(row) * row_bytes;
                    for (int col = tid; col < cols; col += WG)
                        lwf[col] = mxfp4_elem(wr + static_cast<size_t>(col / 32) * 17, col & 31);
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int z = 0; z < cnt; ++z) {
                        const float* xt = dx + static_cast<size_t>(start + z) * cols;
                        float acc = 0.0f;
                        for (int col = tid; col < cols; col += WG) acc += lwf[col] * xt[col];
                        const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                        if (tid == 0) dy[static_cast<size_t>(start + z) * rows + row] = total;
                    }
                });
            }).wait();
        } else {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lw(sycl::range<1>(row_bytes), h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_buckets) * static_cast<size_t>(rows) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int g = static_cast<int>(it.get_group(0));
                const int b = g / static_cast<int>(rows);
                const int row = g % static_cast<int>(rows);
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int start = dst_starts[b];
                const int cnt = dst_counts[b];
                const uint8_t* wr = dst_weights[b] + static_cast<size_t>(row) * row_bytes;
                for (size_t k = static_cast<size_t>(tid); k < row_bytes; k += WG) lw[k] = wr[k];
                it.barrier(sycl::access::fence_space::local_space);
                for (int z = 0; z < cnt; ++z) {
                    const float* xt = dx + static_cast<size_t>(start + z) * cols;
                    float acc = 0.0f;
                    for (int col = tid; col < cols; col += WG) {
                        const uint8_t* wb = &lw[static_cast<size_t>(col / 32) * 17];
                        acc += mxfp4_elem(wb, col & 31) * xt[col];
                    }
                    const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                    if (tid == 0) dy[static_cast<size_t>(start + z) * rows + row] = total;
                }
            });
        }).wait();
        }
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        if (phase_trace) {
            const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "expert_phase rows=%d cols=%d buckets=%d assignments=%d host_ms=%.2f upload_ms=%.2f kernel_ms=%.2f total_ms=%.2f\n",
                         static_cast<int>(rows), static_cast<int>(cols), n_buckets, total_rows,
                         host_ms, upload_ms, total_ms - upload_ms, total_ms);
        }
        sycl::free(dst_starts, q); sycl::free(dst_counts, q); sycl::free(dst_weights, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 5, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL expert bucket GEMM failed: ") + e.what();
        return false;
    }
}

bool gemm_expert_buckets_w4a8(const uint8_t* const* weights, const int* starts,
                              const int* counts, int n_buckets, int64_t rows,
                              int64_t cols, const float* x, float* y, std::string& err) {
    if (!weights || !starts || !counts || n_buckets <= 0 || rows <= 0 || cols <= 0 || cols % 32 || !x || !y) return false;
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        std::vector<uint8_t*> dw(static_cast<size_t>(n_buckets), nullptr);
        for (int b = 0; b < n_buckets; ++b) {
            if (!weights[b]) { err = "gemm_expert_buckets_w4a8: null weight"; return false; }
            const uint64_t key = key_for(weights[b], wbytes);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw[static_cast<size_t>(b)] = it->second.ptr; it->second.last_use = ++cache.clock; ++st.hits;
            } else {
                ++st.misses;
                evict_to_fit(q, cache, wbytes);
                uint8_t* d = sycl::malloc_device<uint8_t>(wbytes, q);
                if (!d) { err = "gemm_expert_buckets_w4a8: alloc failed"; return false; }
                q.memcpy(d, weights[b], wbytes);
                CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++cache.clock;
                cache.entries.emplace(key, e); cache.used_bytes += wbytes;
                st.upload_bytes += wbytes; dw[static_cast<size_t>(b)] = d;
            }
        }
        int total_rows = 0;
        for (int b = 0; b < n_buckets; ++b) total_rows += counts[b];
        if (total_rows <= 0) return true;
        const size_t nx = static_cast<size_t>(total_rows) * cols;
        const size_t ny = static_cast<size_t>(total_rows) * rows;
        if (!ensure_float(q, rt.scratch_x, rt.scratch_x_cap, nx) ||
            !ensure_float(q, rt.scratch_y, rt.scratch_y_cap, ny)) {
            err = "gemm_expert_buckets_w4a8: scratch failed"; return false;
        }
        float* dx = rt.scratch_x; float* dy = rt.scratch_y;
        q.memcpy(dx, x, nx * sizeof(float));
        const int blocks = static_cast<int>(cols / 32);
        int8_t* dq = sycl::malloc_device<int8_t>(nx, q);
        float* das = sycl::malloc_device<float>(static_cast<size_t>(total_rows) * blocks, q);
        int* dst_starts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* dst_counts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        uint8_t** dst_weights = static_cast<uint8_t**>(sycl::malloc_device(static_cast<size_t>(n_buckets) * sizeof(uint8_t*), q));
        if (!dq || !das || !dst_starts || !dst_counts || !dst_weights) { err = "gemm_expert_buckets_w4a8: meta failed"; return false; }
        q.memcpy(dst_starts, starts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dst_counts, counts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dst_weights, dw.data(), static_cast<size_t>(n_buckets) * sizeof(uint8_t*));
        std::vector<int> host_off(static_cast<size_t>(n_buckets) + 1, 0);
        for (int b = 0; b < n_buckets; ++b) {
            const int rowt = static_cast<int>((rows + 15) / 16);
            const int tokt = (counts[b] + 15) / 16;
            host_off[static_cast<size_t>(b) + 1] = host_off[static_cast<size_t>(b)] + rowt * tokt;
        }
        const int total_groups = host_off[static_cast<size_t>(n_buckets)];
        int* doff = sycl::malloc_device<int>(static_cast<size_t>(n_buckets) + 1, q);
        if (!doff) { err = "gemm_expert_buckets_w4a8: group metadata failed"; return false; }
        q.memcpy(doff, host_off.data(), (static_cast<size_t>(n_buckets) + 1) * sizeof(int));
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(static_cast<size_t>(total_rows) * blocks), [=](sycl::id<1> id) {
                const size_t rowb = id[0] / blocks;
                const int bk = static_cast<int>(id[0] % blocks);
                const float* xs = dx + rowb * cols + static_cast<size_t>(bk) * 32;
                float mx = 0.0f;
                for (int i = 0; i < 32; ++i) { float v = xs[i] < 0 ? -xs[i] : xs[i]; if (v > mx) mx = v; }
                const float sc = mx / 127.0f;
                das[rowb * blocks + bk] = sc;
                int8_t* dst = dq + rowb * cols + static_cast<size_t>(bk) * 32;
                if (sc == 0.0f) { for (int i = 0; i < 32; ++i) dst[i] = 0; return; }
                const float inv = 127.0f / mx;
                for (int i = 0; i < 32; ++i) {
                    float v = xs[i] * inv;
                    int iv = static_cast<int>(v >= 0 ? v + 0.5f : v - 0.5f);
                    if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                    dst[i] = static_cast<int8_t>(iv);
                }
            });
        }).wait();
        q.submit([&](sycl::handler& h) {
            constexpr int TM = 16, TN = 16, KS = 256, BKS = KS / 32, WG = 256;
            sycl::local_accessor<int8_t, 1> lw(TM * KS, h);
            sycl::local_accessor<int8_t, 1> lq(TN * KS, h);
            sycl::local_accessor<float, 1> lws(TM * BKS, h);
            sycl::local_accessor<float, 1> las(TN * BKS, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_groups) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int g = static_cast<int>(it.get_group(0));
                int lo = 0, hi = n_buckets;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (doff[mid] <= g) lo = mid; else hi = mid;
                }
                const int b = lo;
                const int local = g - doff[b];
                const int cnt = dst_counts[b];
                const int rowt = static_cast<int>((rows + TM - 1) / TM);
                const int tokt = (cnt + TN - 1) / TN;
                const int rtile = local / tokt;
                const int ttile = local % tokt;
                const int r0 = rtile * TM, t0 = ttile * TN;
                const int base = dst_starts[b];
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int rr = tid / TN, tn = tid % TN;
                const int r = r0 + rr;
                const bool valid = (r < rows && t0 + tn < cnt);
                const uint8_t* wbase = dst_weights[b];
                constexpr int8_t kv[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
                float acc = 0.0f;
                for (int k0 = 0; k0 < cols; k0 += KS) {
                    for (int e = tid; e < TM * KS; e += WG) {
                        const int er = e / KS, ek = e % KS;
                        const int gr = r0 + er, gk = k0 + ek;
                        int8_t code = 0;
                        if (gr < rows) {
                            const uint8_t* wb = wbase + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(gk / 32) * 17;
                            const int pos = gk & 31;
                            const uint8_t byte = wb[1 + (pos & 15)];
                            code = kv[pos < 16 ? (byte & 0x0f) : (byte >> 4)];
                        }
                        lw[e] = code;
                    }
                    for (int e = tid; e < TN * KS; e += WG) {
                        const int et = e / KS, ek = e % KS;
                        const int tok = t0 + et;
                        lq[e] = tok < cnt ? dq[static_cast<size_t>(base + tok) * cols + k0 + ek] : 0;
                    }
                    for (int e = tid; e < TM * BKS; e += WG) {
                        const int er = e / BKS, eb = e % BKS;
                        const int gr = r0 + er;
                        float d = 0.0f;
                        if (gr < rows) {
                            const uint8_t sc = wbase[static_cast<size_t>(gr) * row_bytes + static_cast<size_t>((k0 / 32) + eb) * 17];
                            const uint32_t bits = sc < 2 ? (0x00200000u << sc) : (static_cast<uint32_t>(sc - 1) << 23);
                            std::memcpy(&d, &bits, 4);
                        }
                        lws[e] = d;
                    }
                    for (int e = tid; e < TN * BKS; e += WG) {
                        const int et = e / BKS, eb = e % BKS;
                        const int tok = t0 + et;
                        las[e] = tok < cnt ? das[static_cast<size_t>(base + tok) * blocks + (k0 / 32) + eb] : 0.0f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (valid) {
                        for (int blk = 0; blk < BKS; ++blk) {
                            int sum = 0;
                            for (int g4 = 0; g4 < 8; ++g4) {
                                const int offw = rr * KS + blk * 32 + g4 * 4;
                                const int offq = tn * KS + blk * 32 + g4 * 4;
                                int w4 = 0, q4 = 0;
                                for (int j = 0; j < 4; ++j) {
                                    w4 |= (static_cast<unsigned int>(static_cast<uint8_t>(lw[offw + j])) << (8 * j));
                                    q4 |= (static_cast<unsigned int>(static_cast<uint8_t>(lq[offq + j])) << (8 * j));
                                }
                                sum += dp4a_i8(w4, q4, 0);
                            }
                            acc += static_cast<float>(sum) * lws[rr * BKS + blk] * las[tn * BKS + blk];
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (valid) dy[static_cast<size_t>(base + t0 + tn) * rows + r] = acc;
            });
        }).wait();
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        sycl::free(dq, q); sycl::free(das, q); sycl::free(dst_starts, q); sycl::free(dst_counts, q); sycl::free(dst_weights, q); sycl::free(doff, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 8, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL expert bucket W4A8 failed: ") + e.what();
        return false;
    }
}

bool gemm_expert_buckets_xmx(const uint8_t* const* weights, const int* starts,
                             const int* counts, int n_buckets, int64_t rows,
                             int64_t cols, const float* x, float* y, std::string& err) {
    if (!weights || !starts || !counts || n_buckets <= 0 || rows <= 0 || cols <= 0 || cols % 32 || !x || !y) return false;
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        std::vector<uint8_t*> dw(static_cast<size_t>(n_buckets), nullptr);
        for (int b = 0; b < n_buckets; ++b) {
            if (!weights[b]) { err = "gemm_expert_buckets_xmx: null weight"; return false; }
            const uint64_t key = key_for(weights[b], wbytes);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw[static_cast<size_t>(b)] = it->second.ptr; it->second.last_use = ++cache.clock; ++st.hits;
            } else {
                ++st.misses;
                evict_to_fit(q, cache, wbytes);
                uint8_t* d = sycl::malloc_device<uint8_t>(wbytes, q);
                if (!d) { err = "gemm_expert_buckets_xmx: alloc failed"; return false; }
                q.memcpy(d, weights[b], wbytes);
                CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++cache.clock;
                cache.entries.emplace(key, e); cache.used_bytes += wbytes;
                st.upload_bytes += wbytes; dw[static_cast<size_t>(b)] = d;
            }
        }
        int total_rows = 0;
        for (int b = 0; b < n_buckets; ++b) total_rows += counts[b];
        if (total_rows <= 0) return true;
        const size_t nx = static_cast<size_t>(total_rows) * cols;
        const size_t ny = static_cast<size_t>(total_rows) * rows;
        if (!ensure_float(q, rt.scratch_x, rt.scratch_x_cap, nx) ||
            !ensure_float(q, rt.scratch_y, rt.scratch_y_cap, ny)) { err = "gemm_expert_buckets_xmx: scratch failed"; return false; }
        float* dx = rt.scratch_x; float* dy = rt.scratch_y;
        q.memcpy(dx, x, nx * sizeof(float));
        std::vector<int> host_off(static_cast<size_t>(n_buckets) + 1, 0);
        for (int b = 0; b < n_buckets; ++b) {
            const int rowt = static_cast<int>((rows + 31) / 32);
            const int tokt = (counts[b] + 7) / 8;
            host_off[static_cast<size_t>(b) + 1] = host_off[static_cast<size_t>(b)] + rowt * tokt;
        }
        const int total_groups = host_off[static_cast<size_t>(n_buckets)];
        int* dst_starts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* dst_counts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* doff = sycl::malloc_device<int>(static_cast<size_t>(n_buckets) + 1, q);
        uint8_t** dst_weights = static_cast<uint8_t**>(sycl::malloc_device(static_cast<size_t>(n_buckets) * sizeof(uint8_t*), q));
        if (!dst_starts || !dst_counts || !doff || !dst_weights) { err = "gemm_expert_buckets_xmx: meta failed"; return false; }
        q.memcpy(dst_starts, starts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dst_counts, counts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(doff, host_off.data(), (static_cast<size_t>(n_buckets) + 1) * sizeof(int));
        q.memcpy(dst_weights, dw.data(), static_cast<size_t>(n_buckets) * sizeof(uint8_t*));
        q.submit([&](sycl::handler& h) {
            constexpr int TM = 32, TN = 8, TK = 16, SG = 8, NSUB = 8, WG = SG * NSUB;
            sycl::local_accessor<sycl::half, 1> la(NSUB * TM * TK, h);
            sycl::local_accessor<sycl::half, 1> lb(NSUB * TK * TN, h);
            sycl::local_accessor<float, 1> lc(NSUB * TM * TN, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>((total_groups + NSUB - 1) / NSUB) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(8)]] {
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int sub = tid / SG;
                const int lane = tid % SG;
                const int g = static_cast<int>(it.get_group(0)) * NSUB + sub;
                int b = 0, cnt = 0, r0 = static_cast<int>(rows), t0 = 0, base = 0;
                if (g < total_groups) {
                    int lo = 0, hi = n_buckets;
                    while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (doff[mid] <= g) lo = mid; else hi = mid; }
                    b = lo;
                    const int local = g - doff[b];
                    cnt = dst_counts[b];
                    const int tokt = (cnt + TN - 1) / TN;
                    const int rt = local / tokt, tt = local % tokt;
                    r0 = rt * TM; t0 = tt * TN; base = dst_starts[b];
                }
                const int sbase = sub * TM * TK, bbase = sub * TK * TN, cbase = sub * TM * TN;
                auto sg = it.get_sub_group();
                using B = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::row_major>;
                using C = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, TN>;
                C c[4];
                for (int ar = 0; ar < 4; ++ar) mx::joint_matrix_fill(sg, c[ar], 0.0f);
                for (int k0 = 0; k0 < cols; k0 += TK) {
                    for (int e = lane; e < TM * TK; e += SG) {
                        const int rr = e / TK, kk = e % TK;
                        const int r = r0 + rr, k = k0 + kk;
                        float v = 0.0f;
                        if (r < rows) {
                            const uint8_t* wb = dst_weights[b] + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(k / 32) * 17;
                            v = mxfp4_elem(wb, k & 31);
                        }
                        la[sbase + e] = sycl::half(v);
                    }
                    for (int e = lane; e < TK * TN; e += SG) {
                        const int kk = e / TN, tn = e % TN;
                        const int tok = t0 + tn;
                        lb[bbase + e] = (tok < cnt) ? sycl::half(dx[static_cast<size_t>(base + tok) * cols + k0 + kk]) : sycl::half(0.0f);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    B bm;
                    mx::joint_matrix_load(sg, bm, lb.get_multi_ptr<sycl::access::decorated::no>() + bbase, TN);
                    for (int ar = 0; ar < 4; ++ar) {
                        using A = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, TK, mx::layout::row_major>;
                        A a;
                        mx::joint_matrix_load(sg, a, la.get_multi_ptr<sycl::access::decorated::no>() + sbase + ar * 8 * TK, TK);
                        mx::joint_matrix_mad(sg, c[ar], a, bm, c[ar]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                for (int ar = 0; ar < 4; ++ar)
                    mx::joint_matrix_store(sg, c[ar], lc.get_multi_ptr<sycl::access::decorated::no>() + cbase + ar * 8 * TN, TN, mx::layout::row_major);
                it.barrier(sycl::access::fence_space::local_space);
                for (int e = lane; e < TM * TN; e += SG) {
                    const int rr = e / TN, tn = e % TN;
                    if (r0 + rr < rows && t0 + tn < cnt) dy[static_cast<size_t>(base + t0 + tn) * rows + r0 + rr] = lc[cbase + e];
                }
            });
        }).wait();
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        sycl::free(dst_starts, q); sycl::free(dst_counts, q); sycl::free(doff, q); sycl::free(dst_weights, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 9, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL expert bucket XMX FP16 failed: ") + e.what();
        return false;
    }
}

bool gemm_expert_buckets_xmx16(const uint8_t* const* weights, const int* starts,
                               const int* counts, int n_buckets, int64_t rows,
                               int64_t cols, const float* x, float* y, std::string& err) {
    if (!weights || !starts || !counts || n_buckets <= 0 || rows <= 0 || cols <= 0 || cols % 32 || !x || !y) return false;
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        std::vector<uint8_t*> dw(static_cast<size_t>(n_buckets), nullptr);
        for (int b = 0; b < n_buckets; ++b) {
            if (!weights[b]) { err = "gemm_expert_buckets_xmx16: null weight"; return false; }
            const uint64_t key = key_for(weights[b], wbytes);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw[static_cast<size_t>(b)] = it->second.ptr; it->second.last_use = ++cache.clock; ++st.hits;
            } else {
                ++st.misses;
                evict_to_fit(q, cache, wbytes);
                uint8_t* d = sycl::malloc_device<uint8_t>(wbytes, q);
                if (!d) { err = "gemm_expert_buckets_xmx16: alloc failed"; return false; }
                q.memcpy(d, weights[b], wbytes);
                CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++cache.clock;
                cache.entries.emplace(key, e); cache.used_bytes += wbytes;
                st.upload_bytes += wbytes; dw[static_cast<size_t>(b)] = d;
            }
        }
        int total_rows = 0;
        for (int b = 0; b < n_buckets; ++b) total_rows += counts[b];
        if (total_rows <= 0) return true;
        const size_t nx = static_cast<size_t>(total_rows) * cols;
        const size_t ny = static_cast<size_t>(total_rows) * rows;
        if (!ensure_float(q, rt.scratch_x, rt.scratch_x_cap, nx) ||
            !ensure_float(q, rt.scratch_y, rt.scratch_y_cap, ny)) { err = "gemm_expert_buckets_xmx16: scratch failed"; return false; }
        float* dx = rt.scratch_x; float* dy = rt.scratch_y;
        q.memcpy(dx, x, nx * sizeof(float));
        std::vector<int> host_off(static_cast<size_t>(n_buckets) + 1, 0);
        for (int b = 0; b < n_buckets; ++b) {
            const int rowt = static_cast<int>((rows + 31) / 32);
            const int tokt = (counts[b] + 15) / 16;
            host_off[static_cast<size_t>(b) + 1] = host_off[static_cast<size_t>(b)] + rowt * tokt;
        }
        const int total_groups = host_off[static_cast<size_t>(n_buckets)];
        int* dst_starts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* dst_counts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* doff = sycl::malloc_device<int>(static_cast<size_t>(n_buckets) + 1, q);
        uint8_t** dst_weights = static_cast<uint8_t**>(sycl::malloc_device(static_cast<size_t>(n_buckets) * sizeof(uint8_t*), q));
        if (!dst_starts || !dst_counts || !doff || !dst_weights) { err = "gemm_expert_buckets_xmx16: meta failed"; return false; }
        q.memcpy(dst_starts, starts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dst_counts, counts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(doff, host_off.data(), (static_cast<size_t>(n_buckets) + 1) * sizeof(int));
        q.memcpy(dst_weights, dw.data(), static_cast<size_t>(n_buckets) * sizeof(uint8_t*));
        q.submit([&](sycl::handler& h) {
            constexpr int TM = 32, TN = 16, TK = 16, SG = 8, NSUB = 8, WG = SG * NSUB;
            sycl::local_accessor<sycl::half, 1> la(NSUB * TM * TK, h);
            sycl::local_accessor<sycl::half, 1> lb(NSUB * TN * TK, h);
            sycl::local_accessor<float, 1> lc(NSUB * TM * TN, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>((total_groups + NSUB - 1) / NSUB) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(8)]] {
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int sub = tid / SG;
                const int lane = tid % SG;
                const int g = static_cast<int>(it.get_group(0)) * NSUB + sub;
                int b = 0, cnt = 0, r0 = static_cast<int>(rows), t0 = 0, base = 0;
                if (g < total_groups) {
                    int lo = 0, hi = n_buckets;
                    while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (doff[mid] <= g) lo = mid; else hi = mid; }
                    b = lo;
                    const int local = g - doff[b];
                    cnt = dst_counts[b];
                    const int tokt = (cnt + TN - 1) / TN;
                    const int rt = local / tokt, tt = local % tokt;
                    r0 = rt * TM; t0 = tt * TN; base = dst_starts[b];
                }
                const int sbase = sub * TM * TK, bbase = sub * TN * TK, cbase = sub * TM * TN;
                auto sg = it.get_sub_group();
                using B = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, 8, mx::layout::row_major>;
                using C = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8>;
                C c[4][2];
                for (int ar = 0; ar < 4; ++ar)
                    for (int tb = 0; tb < 2; ++tb) mx::joint_matrix_fill(sg, c[ar][tb], 0.0f);
                for (int k0 = 0; k0 < cols; k0 += TK) {
                    for (int e = lane; e < TM * TK; e += SG) {
                        const int rr = e / TK, kk = e % TK;
                        const int r = r0 + rr;
                        float v = 0.0f;
                        if (r < rows) {
                            const uint8_t* wb = dst_weights[b] + static_cast<size_t>(r) * row_bytes + static_cast<size_t>((k0 + kk) / 32) * 17;
                            v = mxfp4_elem(wb, (k0 + kk) & 31);
                        }
                        la[sbase + e] = sycl::half(v);
                    }
                    for (int e = lane; e < TN * TK; e += SG) {
                        const int kk = e / TN, tn = e % TN;
                        const int tok = t0 + tn;
                        const float v = (tok < cnt) ? dx[static_cast<size_t>(base + tok) * cols + k0 + kk] : 0.0f;
                        lb[bbase + (tn / 8) * TK * 8 + kk * 8 + (tn % 8)] = sycl::half(v);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    B bm[2];
                    for (int tb = 0; tb < 2; ++tb)
                        mx::joint_matrix_load(sg, bm[tb], lb.get_multi_ptr<sycl::access::decorated::no>() + bbase + tb * TK * 8, 8);
                    for (int ar = 0; ar < 4; ++ar) {
                        using A = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, TK, mx::layout::row_major>;
                        A a;
                        mx::joint_matrix_load(sg, a, la.get_multi_ptr<sycl::access::decorated::no>() + sbase + ar * 8 * TK, TK);
                        for (int tb = 0; tb < 2; ++tb)
                            mx::joint_matrix_mad(sg, c[ar][tb], a, bm[tb], c[ar][tb]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                for (int ar = 0; ar < 4; ++ar)
                    for (int tb = 0; tb < 2; ++tb)
                        mx::joint_matrix_store(sg, c[ar][tb], lc.get_multi_ptr<sycl::access::decorated::no>() + cbase + ar * 8 * TN + tb * 8, TN, mx::layout::row_major);
                it.barrier(sycl::access::fence_space::local_space);
                for (int e = lane; e < TM * TN; e += SG) {
                    const int rr = e / TN, tn = e % TN;
                    if (r0 + rr < rows && t0 + tn < cnt) dy[static_cast<size_t>(base + t0 + tn) * rows + r0 + rr] = lc[cbase + e];
                }
            });
        }).wait();
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        sycl::free(dst_starts, q); sycl::free(dst_counts, q); sycl::free(doff, q); sycl::free(dst_weights, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 11, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL expert bucket XMX16 FP16 failed: ") + e.what();
        return false;
    }
}

bool gemm_expert_buckets_tiled(const uint8_t* const* weights, const int* starts,
                               const int* counts, int n_buckets, int64_t rows,
                               int64_t cols, const float* x, float* y, std::string& err) {
    if (!weights || !starts || !counts || n_buckets <= 0 || rows <= 0 || cols <= 0 || !x || !y || cols % 32 != 0) return false;
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / 32 * 17;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        std::vector<uint8_t*> dw(static_cast<size_t>(n_buckets), nullptr);
        for (int b = 0; b < n_buckets; ++b) {
            if (!weights[b]) { err = "gemm_expert_buckets_tiled: null weight"; return false; }
            const uint64_t key = key_for(weights[b], wbytes);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw[static_cast<size_t>(b)] = it->second.ptr; it->second.last_use = ++cache.clock; ++st.hits;
            } else {
                ++st.misses;
                evict_to_fit(q, cache, wbytes);
                uint8_t* d = sycl::malloc_device<uint8_t>(wbytes, q);
                if (!d) { err = "gemm_expert_buckets_tiled: allocation failed"; return false; }
                q.memcpy(d, weights[b], wbytes);
                CacheEntry e; e.bytes = wbytes; e.ptr = d; e.last_use = ++cache.clock;
                cache.entries.emplace(key, e); cache.used_bytes += wbytes;
                st.upload_bytes += wbytes; dw[static_cast<size_t>(b)] = d;
            }
        }
        int total_rows = 0;
        for (int b = 0; b < n_buckets; ++b) total_rows += counts[b];
        if (total_rows <= 0) return true;
        const size_t nx = static_cast<size_t>(total_rows) * static_cast<size_t>(cols);
        const size_t ny = static_cast<size_t>(total_rows) * static_cast<size_t>(rows);
        if (!ensure_float(q, rt.scratch_x, rt.scratch_x_cap, nx) ||
            !ensure_float(q, rt.scratch_y, rt.scratch_y_cap, ny)) {
            err = "gemm_expert_buckets_tiled: scratch failed"; return false;
        }
        float* dx = rt.scratch_x; float* dy = rt.scratch_y;
        q.memcpy(dx, x, nx * sizeof(float));
        std::vector<int> host_off(static_cast<size_t>(n_buckets) + 1, 0);
        for (int b = 0; b < n_buckets; ++b) {
            const int rowt = static_cast<int>((rows + 15) / 16);
            const int tokt = (counts[b] + 15) / 16;
            host_off[static_cast<size_t>(b) + 1] = host_off[static_cast<size_t>(b)] + rowt * tokt;
        }
        const int total_groups = host_off[static_cast<size_t>(n_buckets)];
        int* doff = sycl::malloc_device<int>(static_cast<size_t>(n_buckets) + 1, q);
        int* dstarts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        int* dcounts = sycl::malloc_device<int>(static_cast<size_t>(n_buckets), q);
        uint8_t** dwdev = static_cast<uint8_t**>(sycl::malloc_device(static_cast<size_t>(n_buckets) * sizeof(uint8_t*), q));
        if (!doff || !dstarts || !dcounts || !dwdev) { err = "gemm_expert_buckets_tiled: meta failed"; return false; }
        q.memcpy(doff, host_off.data(), (static_cast<size_t>(n_buckets) + 1) * sizeof(int));
        q.memcpy(dstarts, starts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dcounts, counts, static_cast<size_t>(n_buckets) * sizeof(int));
        q.memcpy(dwdev, dw.data(), static_cast<size_t>(n_buckets) * sizeof(uint8_t*));
        constexpr int TM = 16, TN = 16, KS = 32, WG = 256;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> lw(TM * KS, h);
            sycl::local_accessor<float, 1> lx(TN * KS, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_groups) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int g = static_cast<int>(it.get_group(0));
                int lo = 0, hi = n_buckets;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) / 2;
                    if (doff[mid] <= g) lo = mid; else hi = mid;
                }
                const int b = lo;
                const int local = g - doff[b];
                const int cnt = dcounts[b];
                const int rowt = static_cast<int>((rows + TM - 1) / TM);
                const int tokt = (cnt + TN - 1) / TN;
                const int rtile = local / tokt;
                const int ttile = local % tokt;
                const int r0 = rtile * TM, t0 = ttile * TN;
                const int base = dstarts[b];
                const int tid = static_cast<int>(it.get_local_linear_id());
                float acc = 0.0f;
                for (int k0 = 0; k0 < cols; k0 += KS) {
                    for (int e = tid; e < TM * KS; e += WG) {
                        const int rr = e / KS, kk = e % KS;
                        const int r = r0 + rr, k = k0 + kk;
                        float wv = 0.0f;
                        if (r < rows && k < cols) {
                            const uint8_t* wr = dwdev[b] + static_cast<size_t>(r) * row_bytes;
                            wv = mxfp4_elem(wr + static_cast<size_t>(k / 32) * 17, k & 31);
                        }
                        lw[e] = wv;
                    }
                    for (int e = tid; e < TN * KS; e += WG) {
                        const int tn = e / KS, kk = e % KS;
                        const int tok = t0 + tn, k = k0 + kk;
                        lx[e] = (tok < cnt && k < cols) ? dx[static_cast<size_t>(base + tok) * cols + k] : 0.0f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int tm = tid / TN, tn = tid % TN;
                    for (int kk = 0; kk < KS; ++kk) acc += lw[tm * KS + kk] * lx[tn * KS + kk];
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const int r = r0 + tid / TN, tn = tid % TN;
                if (r < rows && t0 + tn < cnt) dy[static_cast<size_t>(base + t0 + tn) * rows + r] = acc;
            });
        }).wait();
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        sycl::free(doff, q); sycl::free(dstarts, q); sycl::free(dcounts, q); sycl::free(dwdev, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 7, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL expert bucket tiled GEMM failed: ") + e.what();
        return false;
    }
}

bool gemm_tiled(uint32_t type_id, const uint8_t* w, int64_t rows, int64_t cols,
                const float* x, float* y, int64_t n_tokens, std::string& err) {
    int be = 0, bb = 0;
    switch (type_id) {
        case 0: be = 1; bb = 4; break;
        case 1: be = 1; bb = 2; break;
        case 12: be = 256; bb = 144; break;
        case 14: be = 256; bb = 210; break;
        case 39: be = 32; bb = 17; break;
        default: return false;
    }
    if (!w || rows <= 0 || cols <= 0 || !x || !y || n_tokens <= 0 || cols % be != 0) return false;
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / be * bb;
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        WeightCache& cache = weight_cache();
        uint8_t* dw = nullptr;
        const bool may_cache = cache.capacity_bytes > 0 && wbytes <= cache.capacity_bytes;
        const uint64_t key = key_for(w, wbytes);
        bool hit = false;
        if (may_cache) {
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw = it->second.ptr; it->second.last_use = ++cache.clock; hit = true;
            }
        }
        if (hit) ++st.hits; else ++st.misses;
        if (!dw) {
            if (may_cache) { evict_to_fit(q, cache, wbytes); dw = sycl::malloc_device<uint8_t>(wbytes, q); }
            else dw = sycl::malloc_device<uint8_t>(wbytes, q);
        }
        const size_t nx = static_cast<size_t>(n_tokens) * cols;
        const size_t ny = static_cast<size_t>(n_tokens) * rows;
        if (!dw || !ensure_float(q, rt.scratch_x, rt.scratch_x_cap, nx) ||
            !ensure_float(q, rt.scratch_y, rt.scratch_y_cap, ny)) {
            if (dw) sycl::free(dw, q);
            err = "SYCL tiled GEMM allocation failed"; return false;
        }
        float* dx = rt.scratch_x;
        float* dy = rt.scratch_y;
        if (!hit) {
            q.memcpy(dw, w, wbytes);
            st.upload_bytes += wbytes;
            if (may_cache) {
                CacheEntry e; e.bytes = wbytes; e.ptr = dw; e.last_use = ++cache.clock;
                cache.entries.emplace(key, e); cache.used_bytes += wbytes;
            }
        }
        q.memcpy(dx, x, nx * sizeof(float));
        constexpr int TM = 16, TN = 16, KS = 32, WG = TM * TN;
        const int row_tiles = static_cast<int>((rows + TM - 1) / TM);
        const int tok_tiles = static_cast<int>((n_tokens + TN - 1) / TN);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> lw(TM * KS, h);
            sycl::local_accessor<float, 1> lx(TN * KS, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(row_tiles) * tok_tiles * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int g = static_cast<int>(it.get_group(0));
                const int rt = g / tok_tiles;
                const int tt = g % tok_tiles;
                const int r0 = rt * TM, t0 = tt * TN;
                const int tid = static_cast<int>(it.get_local_linear_id());
                float acc = 0.0f;
                for (int k0 = 0; k0 < cols; k0 += KS) {
                    for (int e = tid; e < TM * KS; e += WG) {
                        const int rr = e / KS, kk = e % KS;
                        const int r = r0 + rr, k = k0 + kk;
                        float wv = 0.0f;
                        if (r < rows && k < cols) {
                            const uint8_t* wr = dw + static_cast<size_t>(r) * row_bytes;
                            if (type_id == 39) wv = mxfp4_elem(wr + static_cast<size_t>(k / 32) * bb, k & 31);
                            else if (type_id == 0) wv = reinterpret_cast<const float*>(wr)[k];
                            else if (type_id == 1) wv = f16val(wr + static_cast<size_t>(k) * 2);
                            else {
                                const uint8_t* blk = wr + static_cast<size_t>(k / 256) * bb;
                                wv = type_id == 12 ? q4k_elem(blk, k & 255) : q6k_elem(blk, k & 255);
                            }
                        }
                        lw[e] = wv;
                    }
                    for (int e = tid; e < TN * KS; e += WG) {
                        const int tn = e / KS, kk = e % KS;
                        const int tok = t0 + tn, k = k0 + kk;
                        lx[e] = (tok < n_tokens && k < cols) ? dx[static_cast<size_t>(tok) * cols + k] : 0.0f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int tm = tid / TN, tn = tid % TN;
                    for (int kk = 0; kk < KS; ++kk) acc += lw[tm * KS + kk] * lx[tn * KS + kk];
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const int r = r0 + tid / TN, t = t0 + tid % TN;
                if (r < rows && t < n_tokens) dy[static_cast<size_t>(t) * rows + r] = acc;
            });
        }).wait();
        q.memcpy(y, dy, ny * sizeof(float)).wait();
        if (!may_cache) sycl::free(dw, q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 6, static_cast<int>(rows), static_cast<int>(cols), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL tiled GEMM failed: ") + e.what();
        return false;
    }
}

bool gdp_state_batch(const float* state_in, float* state_out, int heads, int d,
                     int v, int r, const float* qn, const float* kn,
                     const float* mixed, const float* beta, const float* g,
                     int n_tokens, float* gdn_out, std::string& err) {
    if (!state_in || !state_out || !qn || !kn || !mixed || !beta || !g || !gdn_out ||
        heads != 24 || d != 128 || v != 64 || r != 3 || n_tokens <= 0) {
        err = "gdp_state_batch: invalid geometry"; return false;
    }
    Runtime& rt = runtime(err);
    if (!rt.ready) return false;
    try {
        sycl::queue& q = *rt.q;
        const int channels = heads * (d + r * (d + v));
        const size_t n_state = static_cast<size_t>(heads) * d * d;
        const size_t n_qn = static_cast<size_t>(n_tokens) * heads * d;
        const size_t n_kn = static_cast<size_t>(n_tokens) * r * heads * d;
        const size_t n_mix = static_cast<size_t>(n_tokens) * channels;
        const size_t n_beta = static_cast<size_t>(n_tokens) * r * heads;
        const size_t n_g = static_cast<size_t>(n_tokens) * heads;
        const size_t n_out = static_cast<size_t>(n_tokens) * heads * v;
        float* ds = sycl::malloc_device<float>(n_state, q);
        float* dqn = sycl::malloc_device<float>(n_qn, q);
        float* dkn = sycl::malloc_device<float>(n_kn, q);
        float* dmix = sycl::malloc_device<float>(n_mix, q);
        float* dbeta = sycl::malloc_device<float>(n_beta, q);
        float* dg = sycl::malloc_device<float>(n_g, q);
        float* dout = sycl::malloc_device<float>(n_out, q);
        if (!ds || !dqn || !dkn || !dmix || !dbeta || !dg || !dout) {
            err = "gdp_state_batch: device allocation failed"; return false;
        }
        q.memcpy(ds, state_in, n_state * sizeof(float));
        q.memcpy(dqn, qn, n_qn * sizeof(float));
        q.memcpy(dkn, kn, n_kn * sizeof(float));
        q.memcpy(dmix, mixed, n_mix * sizeof(float));
        q.memcpy(dbeta, beta, n_beta * sizeof(float));
        q.memcpy(dg, g, n_g * sizeof(float));
        const int WG = 128;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> kcur(d, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(heads) * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_linear_id());
                float* S = ds + static_cast<size_t>(hd) * d * d;
                for (int t = 0; t < n_tokens; ++t) {
                    for (int st = 0; st < r; ++st) {
                        const float decay = st == 0 ? sycl::exp(dg[static_cast<size_t>(t) * heads + hd]) : 1.0f;
                        float* row = S + static_cast<size_t>(tid) * d;
                        for (int i = 0; i < d; ++i) row[i] *= decay;
                        const float* kt = dkn + static_cast<size_t>(t) * r * heads * d +
                                           static_cast<size_t>(st) * heads * d + static_cast<size_t>(hd) * d;
                        for (int i = tid; i < d; i += WG) kcur[i] = kt[i];
                        it.barrier(sycl::access::fence_space::local_space);
                        float dot = 0.0f;
                        for (int i = 0; i < d; ++i) dot += row[i] * kcur[i];
                        float vv = 0.0f;
                        if (tid < v) {
                            vv = dmix[static_cast<size_t>(t) * channels + static_cast<size_t>(heads) * d * (1 + r) +
                                      static_cast<size_t>(st) * heads * v + static_cast<size_t>(hd) * v + tid];
                        }
                        const float b = dbeta[static_cast<size_t>(t) * r * heads + static_cast<size_t>(st) * heads + hd];
                        const float delta = (vv - dot) * b;
                        for (int i = 0; i < d; ++i) row[i] += delta * kcur[i];
                        if (st == r - 1 && tid < v) {
                            const float* qrow = dqn + static_cast<size_t>(t) * heads * d + static_cast<size_t>(hd) * d;
                            float dq = 0.0f;
                            for (int i = 0; i < d; ++i) dq += row[i] * qrow[i];
                            dout[static_cast<size_t>(t) * heads * v + static_cast<size_t>(hd) * v + tid] = dq * (1.0f / 11.3137085f);
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }
            });
        }).wait();
        q.memcpy(state_out, ds, n_state * sizeof(float));
        q.memcpy(gdn_out, dout, n_out * sizeof(float));
        q.wait();
        sycl::free(ds, q); sycl::free(dqn, q); sycl::free(dkn, q); sycl::free(dmix, q);
        sycl::free(dbeta, q); sycl::free(dg, q); sycl::free(dout, q);
        return true;
    } catch (const std::exception& e) {
        err = std::string("gdp_state_batch failed: ") + e.what();
        return false;
    }
}

struct DeviceSlice {
    const uint8_t* w;
    const float* x;
    int rows;
    int cols;
    int type_id;
    int out_offset;
    int be;
    int bb;
    size_t row_bytes;
};

bool gemv_slices(const SliceDesc* slices, int count, float* y, std::string& err) {
    if (!slices || count <= 0 || !y) return false;
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        WeightCache& cache = weight_cache();
        Stats& st = stats();
        const auto t0 = std::chrono::steady_clock::now();
        ++st.calls;
        int64_t total_rows = 0, total_x = 0;
        std::vector<int> bes(count), bbs(count), types(count), rows(count), cols(count), offs(count);
        std::vector<size_t> rbytes(count), wbytes(count);
        for (int i = 0; i < count; ++i) {
            int be = 0, bb = 0;
            switch (slices[i].type_id) {
                case 0: be = 1; bb = 4; break;
                case 1: be = 1; bb = 2; break;
                case 12: be = 256; bb = 144; break;
                case 14: be = 256; bb = 210; break;
                case 39: be = 32; bb = 17; break;
                default: err = "gemv_slices: unsupported type"; return false;
            }
            if (!slices[i].w || !slices[i].x || slices[i].rows <= 0 || slices[i].cols <= 0 ||
                slices[i].cols % be != 0) { err = "gemv_slices: bad slice"; return false; }
            bes[i] = be; bbs[i] = bb; types[i] = static_cast<int>(slices[i].type_id);
            rows[i] = static_cast<int>(slices[i].rows); cols[i] = static_cast<int>(slices[i].cols);
            offs[i] = static_cast<int>(total_rows);
            rbytes[i] = static_cast<size_t>(cols[i]) / be * bb;
            wbytes[i] = static_cast<size_t>(rows[i]) * rbytes[i];
            total_rows += rows[i]; total_x += cols[i];
        }
        std::vector<uint8_t*> dw(count, nullptr);
        std::vector<bool> temp(count, false);
        for (int i = 0; i < count; ++i) {
            const uint8_t* w = slices[i].w;
            const size_t wb = wbytes[i];
            const bool may_cache = cache.capacity_bytes > 0 && wb <= cache.capacity_bytes;
            bool hit = false;
            if (may_cache) {
                auto it = cache.entries.find(key_for(w, wb));
                if (it != cache.entries.end() && it->second.bytes == wb) {
                    dw[i] = it->second.ptr; it->second.last_use = ++cache.clock; hit = true;
                }
            }
            if (hit) { ++st.hits; continue; }
            ++st.misses;
            if (may_cache) { evict_to_fit(q, cache, wb); dw[i] = sycl::malloc_device<uint8_t>(wb, q); }
            else { dw[i] = sycl::malloc_device<uint8_t>(wb, q); temp[i] = true; }
            if (!dw[i]) { err = "gemv_slices: weight allocation failed"; return false; }
            q.memcpy(dw[i], w, wb);
            st.upload_bytes += wb;
            if (may_cache) {
                CacheEntry e; e.bytes = wb; e.ptr = dw[i]; e.last_use = ++cache.clock;
                cache.entries.emplace(key_for(w, wb), e); cache.used_bytes += wb;
            }
        }
#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
        static const bool native_mmvq_slices = [] {
            const char* s = std::getenv("LUONNOTAR_NATIVE_MMVQ");
            return s && std::atoi(s) != 0;
        }();
        bool all_qk = true;
        for (int t : types) if (t != 12 && t != 14) all_qk = false;
        if (native_mmvq_slices && all_qk) {
            struct XBuf { const float* src; int cols; float* dx; void* dq; int xoff; size_t qoff; };
            std::vector<XBuf> xbufs;
            std::vector<int> xofs(static_cast<size_t>(count), -1);
            int64_t xbuf_total = 0;
            size_t qbuf_total = 0;
            for (int i = 0; i < count; ++i) {
                for (size_t j = 0; j < xbufs.size(); ++j) {
                    if (xbufs[j].src == slices[i].x && xbufs[j].cols == cols[i]) {
                        xofs[static_cast<size_t>(i)] = static_cast<int>(j);
                        break;
                    }
                }
                if (xofs[static_cast<size_t>(i)] >= 0) continue;
                const size_t qbytes = strata::kernels::native_q8_1_bytes(cols[i], 1);
                XBuf b{slices[i].x, cols[i], nullptr, nullptr, static_cast<int>(xbuf_total), qbuf_total};
                xbufs.push_back(b);
                xofs[static_cast<size_t>(i)] = static_cast<int>(xbufs.size() - 1);
                xbuf_total += cols[i];
                qbuf_total += qbytes;
            }
            if (!ensure_float(q, r.scratch_x, r.scratch_x_cap, static_cast<size_t>(xbuf_total)) ||
                !ensure_float(q, r.scratch_y, r.scratch_y_cap, static_cast<size_t>(total_rows)) ||
                !ensure_u8(q, r.scratch_q8, r.scratch_q8_cap, qbuf_total)) {
                err = "native mmvq slices: activation allocation failed";
                return false;
            }
            for (auto& b : xbufs) {
                b.dx = r.scratch_x + b.xoff;
                b.dq = r.scratch_q8 + b.qoff;
                q.memcpy(b.dx, b.src, static_cast<size_t>(b.cols) * sizeof(float));
            }
            float* dyn = r.scratch_y;
            void* stream = static_cast<void*>(&q);
            for (size_t j = 0; j < xbufs.size(); ++j) {
                strata::kernels::quantize_q8_1(xbufs[j].dx, xbufs[j].dq, xbufs[j].cols, 1,
                                               strata::kernels::Q81Rule::Decode, stream);
            }
            for (int i = 0; i < count; ++i) {
                strata::kernels::native_mmvq(types[i], dw[i],
                                             xbufs[static_cast<size_t>(xofs[i])].dq,
                                             dyn + offs[i], cols[i], rows[i], 1, stream);
            }
            q.wait();
            q.memcpy(y, dyn, static_cast<size_t>(total_rows) * sizeof(float)).wait();
            for (int i = 0; i < count; ++i) if (temp[i]) sycl::free(dw[i], q);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            st.total_ms += ms;
            if (std::getenv("LUONNOTAR_SYCL_TRACE"))
                st.recs.push_back({ms, 14, static_cast<int>(total_rows), static_cast<int>(total_x), st.calls});
            return true;
        }
#endif
        std::vector<DeviceSlice> props(count);
        const bool scratch_ok = ensure_float(q, r.scratch_x, r.scratch_x_cap, static_cast<size_t>(total_x)) &&
                                ensure_float(q, r.scratch_y, r.scratch_y_cap, static_cast<size_t>(total_rows)) &&
                                ensure_props(q, r.scratch_props, r.scratch_props_cap,
                                             static_cast<size_t>(count) * sizeof(DeviceSlice));
        if (!scratch_ok) { err = "SYCL scratch allocation failed"; return false; }
        float* dx = r.scratch_x;
        float* dy = r.scratch_y;
        int64_t xoff = 0;
        for (int i = 0; i < count; ++i) {
            q.memcpy(dx + xoff, slices[i].x, static_cast<size_t>(cols[i]) * sizeof(float));
            props[i] = {dw[i], dx + xoff, rows[i], cols[i], types[i], offs[i], bes[i], bbs[i], rbytes[i]};
            xoff += cols[i];
        }
        DeviceSlice* dprops = static_cast<DeviceSlice*>(r.scratch_props);
        q.memcpy(dprops, props.data(), static_cast<size_t>(count) * sizeof(DeviceSlice));
        const int WG = 128;
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
            int row = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_linear_id());
            int which = 0;
            while (which + 1 < count && row >= dprops[which].out_offset + dprops[which].rows) ++which;
            const DeviceSlice& p = dprops[which];
            const int local = row - p.out_offset;
            const uint8_t* wr = p.w + static_cast<size_t>(local) * p.row_bytes;
            float acc = 0.0f;
            if (p.type_id == 39) {
                for (int col = tid; col < p.cols; col += WG) {
                    acc += mxfp4_elem(wr + static_cast<size_t>(col / 32) * p.bb, col & 31) * p.x[col];
                }
            } else if (p.type_id == 0) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int col = tid; col < p.cols; col += WG) acc += wf[col] * p.x[col];
            } else if (p.type_id == 1) {
                for (int col = tid; col < p.cols; col += WG) acc += f16val(wr + static_cast<size_t>(col) * 2) * p.x[col];
            } else {
                const int nblocks = p.cols / p.be;
                for (int blk = 0; blk < nblocks; ++blk) {
                    const uint8_t* b = wr + static_cast<size_t>(blk) * p.bb;
                    for (int j = tid; j < p.be; j += WG) {
                        const float we = p.type_id == 12 ? q4k_elem(b, j) : q6k_elem(b, j);
                        acc += we * p.x[blk * p.be + j];
                    }
                }
            }
            const float total = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) dy[p.out_offset + local] = total;
        }).wait();
        q.memcpy(y, dy, static_cast<size_t>(total_rows) * sizeof(float)).wait();
        for (int i = 0; i < count; ++i) if (temp[i]) sycl::free(dw[i], q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.total_ms += ms;
        if (std::getenv("LUONNOTAR_SYCL_TRACE")) st.recs.push_back({ms, 2, static_cast<int>(total_rows), static_cast<int>(total_x), st.calls});
        return true;
    } catch (const std::exception& e) {
        err = std::string("SYCL gemv_slices failed: ") + e.what();
        return false;
    }
}

void* queue_ptr(std::string& err) {
    Runtime& r = runtime(err);
    if (!r.ready) return nullptr;
    return static_cast<void*>(r.q.get());
}

bool gemv_qk_device(uint32_t type_id, const uint8_t* weight, int64_t rows, int64_t cols,
                    const float* x_device, float* y_device, std::string& err) {
#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
    if (type_id != 12 && type_id != 14) {
        err = "gemv_qk_device: only Q4_K/Q6_K are supported";
        return false;
    }
    if (!weight || rows <= 0 || cols <= 0 || !x_device || !y_device || cols % 256 != 0) {
        err = "gemv_qk_device: bad geometry or pointer";
        return false;
    }
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        WeightCache& cache = weight_cache();
        Stats& st = stats();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / 256 * (type_id == 12 ? 144 : 210);
        const size_t wbytes = static_cast<size_t>(rows) * row_bytes;
        const bool may_cache = cache.capacity_bytes > 0 && wbytes <= cache.capacity_bytes;
        uint8_t* dw = nullptr;
        bool hit = false;
        if (may_cache) {
            const uint64_t key = key_for(weight, wbytes);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end() && it->second.bytes == wbytes) {
                dw = it->second.ptr;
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
                dw = sycl::malloc_device<uint8_t>(wbytes, q);
            } else {
                dw = sycl::malloc_device<uint8_t>(wbytes, q);
            }
            if (!dw) { err = "gemv_qk_device: weight allocation failed"; return false; }
            q.memcpy(dw, weight, wbytes);
            st.upload_bytes += wbytes;
            if (may_cache) {
                CacheEntry e;
                e.bytes = wbytes;
                e.ptr = dw;
                e.last_use = ++cache.clock;
                cache.entries.emplace(key_for(weight, wbytes), e);
                cache.used_bytes += wbytes;
            }
        }
        const size_t qbytes = strata::kernels::native_q8_1_bytes(static_cast<int>(cols), 1);
        if (!ensure_u8(q, r.scratch_q8, r.scratch_q8_cap, qbytes)) {
            err = "gemv_qk_device: activation scratch allocation failed";
            return false;
        }
        void* stream = static_cast<void*>(&q);
        strata::kernels::quantize_q8_1(x_device, r.scratch_q8, static_cast<int>(cols), 1,
                                       strata::kernels::Q81Rule::Decode, stream);
        strata::kernels::native_mmvq(static_cast<int>(type_id), dw, r.scratch_q8, y_device,
                                     static_cast<int>(cols), static_cast<int>(rows), 1, stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("gemv_qk_device failed: ") + e.what();
        return false;
    }
#else
    (void)type_id; (void)weight; (void)rows; (void)cols;
    (void)x_device; (void)y_device;
    err = "gemv_qk_device: LUONNOTAR_USE_XESTRATA_MMVQ is not enabled";
    return false;
#endif
}

bool gemv_qk_grouped_device(uint32_t type_id, const uint8_t* const* weights, int count,
                            int64_t rows_each, int64_t cols, const float* x_device,
                            float* y_device, std::string& err) {
#ifdef LUONNOTAR_USE_XESTRATA_MMVQ
    if (type_id != 12 && type_id != 14) {
        err = "gemv_qk_grouped_device: only Q4_K/Q6_K are supported";
        return false;
    }
    if (!weights || count <= 0 || rows_each <= 0 || cols <= 0 || cols % 256 != 0 ||
        !x_device || !y_device) {
        err = "gemv_qk_grouped_device: bad geometry or pointer";
        return false;
    }
    Runtime& r = runtime(err);
    if (!r.ready) return false;
    try {
        sycl::queue& q = *r.q;
        WeightCache& cache = weight_cache();
        Stats& st = stats();
        ++st.calls;
        const size_t row_bytes = static_cast<size_t>(cols) / 256 * (type_id == 12 ? 144 : 210);
        const size_t wbytes = static_cast<size_t>(rows_each) * row_bytes;
        const size_t total_bytes = static_cast<size_t>(count) * wbytes;
        std::vector<uint8_t*> dw(static_cast<size_t>(count), nullptr);
        for (int i = 0; i < count; ++i) {
            if (!weights[i]) { err = "gemv_qk_grouped_device: null weight slice"; return false; }
            const bool may_cache = cache.capacity_bytes > 0 && wbytes <= cache.capacity_bytes;
            bool hit = false;
            if (may_cache) {
                auto it = cache.entries.find(key_for(weights[i], wbytes));
                if (it != cache.entries.end() && it->second.bytes == wbytes) {
                    dw[static_cast<size_t>(i)] = it->second.ptr;
                    it->second.last_use = ++cache.clock;
                    hit = true;
                }
            }
            if (hit) {
                ++st.hits;
                continue;
            }
            ++st.misses;
            if (!may_cache) {
                err = "gemv_qk_grouped_device: weight slice exceeds cache capacity";
                return false;
            }
            evict_to_fit(q, cache, wbytes);
            dw[static_cast<size_t>(i)] = sycl::malloc_device<uint8_t>(wbytes, q);
            if (!dw[static_cast<size_t>(i)]) {
                err = "gemv_qk_grouped_device: weight allocation failed";
                return false;
            }
            q.memcpy(dw[static_cast<size_t>(i)], weights[i], wbytes);
            st.upload_bytes += wbytes;
            CacheEntry e;
            e.bytes = wbytes;
            e.ptr = dw[static_cast<size_t>(i)];
            e.last_use = ++cache.clock;
            cache.entries.emplace(key_for(weights[i], wbytes), e);
            cache.used_bytes += wbytes;
        }
        if (!ensure_u8(q, r.scratch_gather, r.scratch_gather_cap, total_bytes)) {
            err = "gemv_qk_grouped_device: gather allocation failed";
            return false;
        }
        std::vector<uint64_t> hptrs(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i)
            hptrs[static_cast<size_t>(i)] = reinterpret_cast<uint64_t>(dw[static_cast<size_t>(i)]);
        if (wbytes % 16 != 0 || !ensure_ptrs(q, r.scratch_ptrs, r.scratch_ptrs_cap,
                                             static_cast<size_t>(count))) {
            err = "gemv_qk_grouped_device: gather pointer scratch failed";
            return false;
        }
        q.memcpy(r.scratch_ptrs, hptrs.data(), static_cast<size_t>(count) * sizeof(uint64_t));
        uint64_t* dptrs = r.scratch_ptrs;
        uint8_t* dgather = r.scratch_gather;
        q.parallel_for(sycl::range<2>(static_cast<size_t>(count), wbytes / 16),
                       [=](sycl::id<2> id) {
            const size_t i = id[0];
            const size_t c = id[1];
            const uint64_t* src = reinterpret_cast<const uint64_t*>(dptrs[i]);
            uint64_t* dst = reinterpret_cast<uint64_t*>(dgather + i * wbytes);
            dst[c * 4 + 0] = src[c * 4 + 0];
            dst[c * 4 + 1] = src[c * 4 + 1];
            dst[c * 4 + 2] = src[c * 4 + 2];
            dst[c * 4 + 3] = src[c * 4 + 3];
        });
        const size_t qbytes = strata::kernels::native_q8_1_bytes(static_cast<int>(cols), 1);
        if (!ensure_u8(q, r.scratch_q8, r.scratch_q8_cap, qbytes)) {
            err = "gemv_qk_grouped_device: activation scratch allocation failed";
            return false;
        }
        void* stream = static_cast<void*>(&q);
        strata::kernels::quantize_q8_1(x_device, r.scratch_q8, static_cast<int>(cols), 1,
                                       strata::kernels::Q81Rule::Decode, stream);
        strata::kernels::native_mmvq(static_cast<int>(type_id), r.scratch_gather,
                                     r.scratch_q8, y_device, static_cast<int>(cols),
                                     static_cast<int>(rows_each) * count, 1, stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("gemv_qk_grouped_device failed: ") + e.what();
        return false;
    }
#else
    (void)type_id; (void)weights; (void)count; (void)rows_each; (void)cols;
    (void)x_device; (void)y_device;
    err = "gemv_qk_grouped_device: LUONNOTAR_USE_XESTRATA_MMVQ is not enabled";
    return false;
#endif
}

} // namespace luonnotar::sycl_backend
