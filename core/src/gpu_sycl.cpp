#include "gpu.hpp"

#include "engine.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lnr {
namespace {

struct GpuSlice {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t groups = 0;
    uint8_t* codes = nullptr;
    float* scales = nullptr;
    float* biases = nullptr;
};

struct GemvW4A8Kernel;

}  // namespace

struct GpuBackend {
    Engine* engine = nullptr;
    std::unique_ptr<sycl::queue> queue;
    std::vector<GpuSlice> slices;
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    int8_t* dev_qx = nullptr;
    int32_t* dev_xsum = nullptr;
    float* dev_scale = nullptr;
    float* dev_out = nullptr;
    uint32_t max_n = 0;
    uint32_t max_rows = 0;
    uint64_t resident_bytes = 0;
    float fraction = 0.0f;
    std::string description;
};

namespace {

constexpr uint32_t kWarpsPerGroup = 8;
constexpr uint32_t kSubgroupSize = 32;
constexpr uint32_t kWorkgroupSize = kWarpsPerGroup * kSubgroupSize;

uint32_t env_u32(const char* name, uint32_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    long n = std::atol(v);
    if (n < 0) return def;
    return (uint32_t)n;
}

}  // namespace

GpuBackend* gpu_create(Engine* engine, std::string& err) {
    try {
        auto backend = std::make_unique<GpuBackend>();
        backend->engine = engine;
        const auto& h = engine->header;
        try {
            backend->queue = std::make_unique<sycl::queue>(sycl::gpu_selector_v,
                sycl::property_list{sycl::property::queue::in_order()});
        } catch (const std::exception& ex) {
            err = std::string("no usable SYCL GPU: ") + ex.what();
            return nullptr;
        }
        auto& q = *backend->queue;
        auto dev = q.get_device();
        const std::string dev_name = dev.get_info<sycl::info::device::name>();
        const uint64_t dev_mem = (uint64_t)dev.get_info<sycl::info::device::global_mem_size>();

        // Plan the resident prefix rows of every linear weight matrix.
        std::vector<double> row_bytes(engine->entries.size(), 0.0);
        std::vector<uint32_t> candidate_rows(engine->entries.size(), 0);
        uint32_t max_n = h.n_embd;
        uint32_t max_rows = 1;
        const uint64_t total_row_bytes_all = [&]() {
            uint64_t total = 0;
            for (size_t i = 0; i < engine->entries.size(); ++i) {
                const auto& e = engine->entries[i];
                if (e.storage_type != LNF_TENSOR_Q4_GROUP256) continue;
                if (std::strcmp(e.name, "token_embd.weight") == 0) continue;
                const uint32_t groups = (uint32_t)(e.cols / LNF_Q4_GROUP);
                row_bytes[i] = (double)(e.cols / 2 + (uint64_t)groups * 8);
                candidate_rows[i] = (uint32_t)e.rows;
                total += e.rows * (uint64_t)row_bytes[i];
                max_n = std::max<uint32_t>(max_n, (uint32_t)e.cols);
                max_rows = std::max<uint32_t>(max_rows, (uint32_t)e.rows);
            }
            return total;
        }();

        uint32_t budget_mb = env_u32("LUONNOTAR_GPU_BUDGET_MB", 5600);
        if (budget_mb == 0) budget_mb = 5600;
        uint64_t budget = (uint64_t)budget_mb << 20;
        // Never try to claim more than a safe fraction of the device's physical VRAM.
        const uint64_t device_cap = dev_mem > (1536ull << 20) ? dev_mem - (1024ull << 20) : dev_mem / 2;
        budget = std::min(budget, device_cap);

        backend->slices.resize(engine->entries.size());
        struct CopyOp { void* dst; const void* src; size_t bytes; };
        std::vector<CopyOp> copies;
        uint64_t arena_cursor = 0;
        const char* policy_env = std::getenv("LUONNOTAR_GPU_POLICY");
        const bool use_layers = !policy_env || std::strcmp(policy_env, "rows") != 0;
        struct Selection {
            std::vector<uint32_t> rows;
            uint64_t planned = 0;
            int layers = 0;
            bool output = false;
            float fraction = 0.0f;
        };
        auto build_selection = [&](uint64_t limit) {
            Selection sel;
            sel.rows.assign(engine->entries.size(), 0);
            if (use_layers) {
                auto oi = engine->index.find("output.weight");
                if (oi != engine->index.end() && candidate_rows[oi->second] > 0) {
                    const uint64_t bytes = (uint64_t)candidate_rows[oi->second] * (uint64_t)row_bytes[oi->second];
                    if (bytes <= limit) {
                        sel.rows[oi->second] = candidate_rows[oi->second];
                        sel.planned += bytes;
                        sel.output = true;
                    }
                }
                for (uint32_t l = 0; l < h.n_layer; ++l) {
                    char prefix[32];
                    std::snprintf(prefix, sizeof(prefix), "blk.%u.", l);
                    const size_t prefix_len = std::strlen(prefix);
                    std::vector<size_t> ids;
                    uint64_t layer_bytes = 0;
                    for (size_t i = 0; i < engine->entries.size(); ++i) {
                        if (candidate_rows[i] == 0) continue;
                        if (std::strncmp(engine->entries[i].name, prefix, prefix_len) == 0) {
                            ids.push_back(i);
                            layer_bytes += (uint64_t)candidate_rows[i] * (uint64_t)row_bytes[i];
                        }
                    }
                    if (!ids.empty() && layer_bytes <= limit - sel.planned) {
                        for (size_t i : ids) sel.rows[i] = candidate_rows[i];
                        sel.planned += layer_bytes;
                        ++sel.layers;
                    }
                }
                sel.fraction = total_row_bytes_all ? (float)((double)sel.planned / (double)total_row_bytes_all) : 0.0f;
            } else {
                auto total_for_f = [&](double f) {
                    uint64_t total = 0;
                    for (size_t i = 0; i < engine->entries.size(); ++i) {
                        if (candidate_rows[i] == 0) continue;
                        uint32_t r = (uint32_t)std::floor((double)candidate_rows[i] * f);
                        if (f > 0.0 && r == 0 && candidate_rows[i] >= 8) r = 1;
                        if (r > candidate_rows[i]) r = candidate_rows[i];
                        total += (uint64_t)r * (uint64_t)row_bytes[i];
                    }
                    return total;
                };
                double lo = 0.0, hi = 1.0;
                for (int it = 0; it < 32; ++it) {
                    double mid = (lo + hi) * 0.5;
                    if (total_for_f(mid) <= limit) lo = mid; else hi = mid;
                }
                const double f = lo;
                for (size_t i = 0; i < engine->entries.size(); ++i) {
                    if (candidate_rows[i] == 0) continue;
                    uint32_t r = (uint32_t)std::floor((double)candidate_rows[i] * f);
                    if (f > 0.0 && r == 0 && candidate_rows[i] >= 8) r = 1;
                    if (r > candidate_rows[i]) r = candidate_rows[i];
                    sel.rows[i] = r;
                    sel.planned += (uint64_t)r * (uint64_t)row_bytes[i];
                }
                sel.fraction = (float)f;
            }
            return sel;
        };
        std::vector<uint32_t> gpu_rows;
        uint64_t planned_bytes = 0;
        double fraction = 0.0;
        int selected_layers = 0;
        bool selected_output = false;
        double allocation_factor = 1.0;
        while (true) {
            Selection sel = build_selection((uint64_t)((double)budget * allocation_factor));
            if (sel.planned == 0) {
                backend->description = "SYCL " + dev_name + " (budget too small; resident=0)";
                break;
            }
            uint64_t total = 0;
            for (size_t i = 0; i < engine->entries.size(); ++i) {
                const uint32_t r = sel.rows[i];
                if (!r) continue;
                const auto& e = engine->entries[i];
                const uint32_t groups = (uint32_t)(e.cols / LNF_Q4_GROUP);
                total = (total + 255) / 256 * 256;
                total += (uint64_t)r * (e.cols / 2);
                total = (total + 3) / 4 * 4;
                total += (uint64_t)r * groups * 4;
                total += (uint64_t)r * groups * 4;
            }
            uint8_t* attempted = nullptr;
            try { attempted = sycl::malloc_device<uint8_t>(total, q); } catch (const std::exception&) { attempted = nullptr; }
            if (attempted) {
                backend->arena = attempted;
                backend->arena_bytes = (size_t)total;
                gpu_rows = std::move(sel.rows);
                planned_bytes = sel.planned;
                fraction = sel.fraction;
                selected_layers = sel.layers;
                selected_output = sel.output;
                break;
            }
            allocation_factor *= 0.75;
            if (allocation_factor < 0.03) {
                backend->description = "SYCL " + dev_name + " (allocation failed; resident=0)";
                break;
            }
        }

        if (backend->arena) {
            arena_cursor = 0;
            for (size_t i = 0; i < engine->entries.size(); ++i) {
                if (!gpu_rows[i]) continue;
                const auto& e = engine->entries[i];
                const uint32_t groups = (uint32_t)(e.cols / LNF_Q4_GROUP);
                const QuantTensor w = engine->get_quant(e.name);
                arena_cursor = (arena_cursor + 255) / 256 * 256;
                GpuSlice s;
                s.rows = gpu_rows[i]; s.cols = (uint32_t)e.cols; s.groups = groups;
                s.codes = backend->arena + arena_cursor;
                const size_t codes_b = (size_t)gpu_rows[i] * (e.cols / 2);
                copies.push_back({s.codes, w.codes, codes_b});
                arena_cursor += codes_b;
                arena_cursor = (arena_cursor + 3) / 4 * 4;
                s.scales = reinterpret_cast<float*>(backend->arena + arena_cursor);
                const size_t scales_b = (size_t)gpu_rows[i] * groups * 4;
                copies.push_back({s.scales, w.scales, scales_b});
                arena_cursor += scales_b;
                s.biases = reinterpret_cast<float*>(backend->arena + arena_cursor);
                const size_t biases_b = (size_t)gpu_rows[i] * groups * 4;
                copies.push_back({s.biases, w.biases, biases_b});
                arena_cursor += biases_b;
                backend->slices[i] = s;
            }
            for (const auto& c : copies) q.memcpy(c.dst, c.src, c.bytes);
            q.wait();
            backend->resident_bytes = planned_bytes;
            backend->fraction = (float)fraction;
            char buf[640];
            if (use_layers) {
                std::snprintf(buf, sizeof(buf),
                              "SYCL %s | policy=layers(selected=%d, output=%d) | resident=%.2f GiB (%.1f%% of linear bytes) | budget=%u MiB | arena=%.2f GiB",
                              dev_name.c_str(), selected_layers, selected_output ? 1 : 0,
                              (double)planned_bytes / (1024.0 * 1024.0 * 1024.0), fraction * 100.0,
                              budget_mb, (double)backend->arena_bytes / (1024.0 * 1024.0 * 1024.0));
            } else {
                std::snprintf(buf, sizeof(buf),
                              "SYCL %s | policy=rows | resident=%.2f GiB (%.1f%% rows) | budget=%u MiB | arena=%.2f GiB",
                              dev_name.c_str(), (double)planned_bytes / (1024.0 * 1024.0 * 1024.0),
                              fraction * 100.0, budget_mb, (double)backend->arena_bytes / (1024.0 * 1024.0 * 1024.0));
            }
            backend->description = buf;
        } else if (backend->description.empty()) {
            backend->description = "SYCL " + dev_name + " (device allocation failed; resident=0)";
        }
        backend->max_n = max_n;
        backend->max_rows = max_rows;
        // Device scratch for quantized inputs and GPU row outputs.
        backend->dev_qx = sycl::malloc_device<int8_t>(max_n, q);
        backend->dev_xsum = sycl::malloc_device<int32_t>(max_n / 256 + 2, q);
        backend->dev_scale = sycl::malloc_device<float>(1, q);
        backend->dev_out = sycl::malloc_device<float>(max_rows, q);
        engine->gpu_desc = backend->description;
        return backend.release();
    } catch (const std::exception& ex) {
        err = std::string("GPU backend init failed: ") + ex.what();
        return nullptr;
    }
}

void gpu_destroy(GpuBackend* gpu) {
    if (!gpu) return;
    try {
        auto& q = *gpu->queue;
        if (gpu->dev_out) sycl::free(gpu->dev_out, q);
        if (gpu->dev_scale) sycl::free(gpu->dev_scale, q);
        if (gpu->dev_xsum) sycl::free(gpu->dev_xsum, q);
        if (gpu->dev_qx) sycl::free(gpu->dev_qx, q);
        if (gpu->arena) sycl::free(gpu->arena, q);
    } catch (...) {
    }
    delete gpu;
}

uint32_t gpu_linear_begin(GpuBackend* gpu, const QuantTensor& w,
                          const int8_t* qx, const int32_t* xsum, float act_scale, float* y) {
    if (!gpu || w.index >= gpu->slices.size()) return 0;
    const GpuSlice& s = gpu->slices[w.index];
    if (s.rows == 0) return 0;
    if (s.cols != w.cols || s.groups != w.groups) throw std::runtime_error("GPU slice metadata mismatch");
    auto& q = *gpu->queue;
    q.memcpy(gpu->dev_qx, qx, (size_t)w.cols);
    q.memcpy(gpu->dev_xsum, xsum, (size_t)w.groups * sizeof(int32_t));
    const uint32_t rows = s.rows;
    const uint32_t groups = s.groups;
    const uint32_t cols = s.cols;
    const uint8_t* d_codes = s.codes;
    const float* d_scales = s.scales;
    const float* d_biases = s.biases;
    const int8_t* d_qx = gpu->dev_qx;
    const int32_t* d_xsum = gpu->dev_xsum;
    float* d_out = gpu->dev_out;
    const float act_scale_value = act_scale;
    const uint32_t blocks = (rows + kWarpsPerGroup - 1) / kWarpsPerGroup;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<GemvW4A8Kernel>(
            sycl::nd_range<1>(sycl::range<1>((size_t)blocks * kWorkgroupSize),
                              sycl::range<1>(kWorkgroupSize)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const uint32_t lid = (uint32_t)it.get_local_linear_id();
                const uint32_t lane = lid & 31u;
                const uint32_t warp = lid >> 5;
                const uint32_t row = (uint32_t)it.get_group(0) * kWarpsPerGroup + warp;
                if (row >= rows) return;
                const uint8_t* rc = d_codes + (uint64_t)row * (cols / 2);
                const float* rs = d_scales + (uint64_t)row * groups;
                const float* rb = d_biases + (uint64_t)row * groups;
                float acc = 0.0f;
                for (uint32_t g = 0; g < groups; ++g) {
                    int32_t dot = 0;
                    const uint8_t* gc = rc + (uint64_t)g * 128;
                    const int8_t* gx = d_qx + (uint64_t)g * 256;
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint8_t byte = gc[c * 32 + lane];
                        const int32_t lo = (int32_t)(byte & 0x0fu);
                        const int32_t hi = (int32_t)(byte >> 4);
                        const int8_t* px = gx + c * 64 + lane;
                        dot += lo * (int32_t)px[0] + hi * (int32_t)px[32];
                    }
                    // Reduce across all 32 lanes of the required-size subgroup.
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += sycl::shift_group_left(it.get_sub_group(), dot, off);
                    }
                    if (lane == 0) {
                        acc += rs[g] * (float)dot + rb[g] * (float)d_xsum[g];
                    }
                }
                if (lane == 0) d_out[row] = act_scale_value * acc;
            });
    });
    q.memcpy(y, d_out, (size_t)rows * sizeof(float));
    return rows;
}

void gpu_linear_end(GpuBackend* gpu, uint32_t gpu_rows, float* y) {
    if (!gpu || !gpu_rows) return;
    gpu->queue->wait();
    (void)y;
}

}  // namespace lnr
