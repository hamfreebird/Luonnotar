#include "gpu.hpp"

#include "engine.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <chrono>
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
using namespace sycl::ext::oneapi::experimental::matrix;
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
struct XmxW4A8GemmKernel;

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
    bool xmx_ok = false;
    uint32_t xmx_tmax = 512;
    uint32_t xmx_kmax = 0;
    uint32_t xmx_nmax = 0;
    int8_t* xmx_qx = nullptr;
    int32_t* xmx_xsum = nullptr;
    float* xmx_scale = nullptr;
    float* xmx_y = nullptr;
    uint8_t* xmx_stage = nullptr;
    size_t xmx_stage_bytes = 0;
    size_t xmx_stage_scale_off = 0;
    size_t xmx_stage_bias_off = 0;
    sycl::ext::oneapi::bfloat16* xmx_f16_w = nullptr;
    sycl::ext::oneapi::bfloat16* xmx_f16_x = nullptr;
    size_t xmx_f16_w_elems = 0;
    float* attn_q = nullptr;
    float* attn_out = nullptr;
    float* attn_part = nullptr;
    float* attn_ml = nullptr;
    uint8_t* attn_kv = nullptr;
    sycl::half* attn_kv_f16 = nullptr;
    uint32_t* sparse_dev = nullptr;
    sycl::ext::oneapi::bfloat16* xattn_q = nullptr;
    sycl::ext::oneapi::bfloat16* xattn_kv = nullptr;
    sycl::ext::oneapi::bfloat16* xattn_vt = nullptr;
    float* xattn_scores = nullptr;
    sycl::ext::oneapi::bfloat16* xattn_probs = nullptr;
    float* xattn_o = nullptr;
    size_t attn_q_elems = 0;
    size_t attn_out_elems = 0;
    size_t attn_part_elems = 0;
    size_t attn_ml_elems = 0;
    size_t attn_kv_bytes = 0;
    size_t attn_kv_f16_bytes = 0;
    size_t sparse_cap = 0;
    size_t xattn_q_elems = 0;
    size_t xattn_kv_elems = 0;
    size_t xattn_vt_elems = 0;
    size_t xattn_scores_elems = 0;
    size_t xattn_probs_elems = 0;
    size_t xattn_o_elems = 0;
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
        // Extra device buffers for the XMX W4A8 batched prefill path.
        try {
            if (const char* xt = std::getenv("LUONNOTAR_XMX_TMAX")) {
                int tv = std::atoi(xt);
                if (tv >= 32 && tv <= 4096) {
                    backend->xmx_tmax = (uint32_t)tv / 32u * 32u;
                }
            }
            backend->xmx_kmax = std::max(h.n_embd, h.n_ffn);
            backend->xmx_nmax = std::max({h.n_embd, h.n_ffn, h.n_head * h.head_dim});
            const uint64_t qx_b = (uint64_t)backend->xmx_tmax * backend->xmx_kmax;
            const uint64_t xs_b = (uint64_t)backend->xmx_tmax * (backend->xmx_kmax / 256);
            const uint64_t y_b = (uint64_t)backend->xmx_tmax * backend->xmx_nmax * sizeof(float);
            size_t max_stage = 0;
            size_t max_f16_elems = 0;
            for (size_t i = 0; i < engine->entries.size(); ++i) {
                const auto& e = engine->entries[i];
                if (e.storage_type != LNF_TENSOR_Q4_GROUP256) continue;
                if (std::strncmp(e.name, "blk.", 4) != 0) continue;
                const uint64_t codes_b = e.rows * e.cols / 2;
                const size_t sc_off = (size_t)((codes_b + 255) / 256 * 256);
                const size_t total = sc_off + (size_t)(e.rows * ((e.cols / 256)) * 8);
                max_stage = std::max(max_stage, total);
                max_f16_elems = std::max(max_f16_elems, (size_t)(e.rows * e.cols));
            }
            backend->xmx_qx = sycl::malloc_device<int8_t>((size_t)qx_b, q);
            backend->xmx_xsum = sycl::malloc_device<int32_t>((size_t)xs_b, q);
            backend->xmx_scale = sycl::malloc_device<float>(backend->xmx_tmax, q);
            backend->xmx_y = sycl::malloc_device<float>((size_t)(y_b / 4), q);
            // Reserve 256-byte slack at the start so scale/bias regions align.
            backend->xmx_stage_bytes = max_stage + 512;
            backend->xmx_stage = sycl::malloc_device<uint8_t>(backend->xmx_stage_bytes, q);
            backend->xmx_f16_w = sycl::malloc_device<sycl::ext::oneapi::bfloat16>(max_f16_elems, q);
            backend->xmx_f16_x = sycl::malloc_device<sycl::ext::oneapi::bfloat16>((size_t)16 * backend->xmx_kmax, q);
            backend->xmx_f16_w_elems = max_f16_elems;
            backend->xmx_ok = true;
        } catch (const std::exception&) {
            backend->xmx_ok = false;
        }
        if (backend->xmx_ok) {
            backend->description += " | xmx_prefill=T<=" + std::to_string(backend->xmx_tmax);
        } else {
            backend->description += " | xmx_prefill=off";
        }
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
        if (gpu->attn_q) sycl::free(gpu->attn_q, q);
        if (gpu->attn_out) sycl::free(gpu->attn_out, q);
        if (gpu->attn_part) sycl::free(gpu->attn_part, q);
        if (gpu->attn_ml) sycl::free(gpu->attn_ml, q);
        if (gpu->attn_kv) sycl::free(gpu->attn_kv, q);
        if (gpu->attn_kv_f16) sycl::free(gpu->attn_kv_f16, q);
        if (gpu->sparse_dev) sycl::free(gpu->sparse_dev, q);
        if (gpu->xattn_q) sycl::free(gpu->xattn_q, q);
        if (gpu->xattn_kv) sycl::free(gpu->xattn_kv, q);
        if (gpu->xattn_vt) sycl::free(gpu->xattn_vt, q);
        if (gpu->xattn_scores) sycl::free(gpu->xattn_scores, q);
        if (gpu->xattn_probs) sycl::free(gpu->xattn_probs, q);
        if (gpu->xattn_o) sycl::free(gpu->xattn_o, q);
        if (gpu->xmx_f16_x) sycl::free(gpu->xmx_f16_x, q);
        if (gpu->xmx_f16_w) sycl::free(gpu->xmx_f16_w, q);
        if (gpu->xmx_stage) sycl::free(gpu->xmx_stage, q);
        if (gpu->xmx_y) sycl::free(gpu->xmx_y, q);
        if (gpu->xmx_scale) sycl::free(gpu->xmx_scale, q);
        if (gpu->xmx_xsum) sycl::free(gpu->xmx_xsum, q);
        if (gpu->xmx_qx) sycl::free(gpu->xmx_qx, q);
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
    if (std::getenv("LUONNOTAR_NO_GPU_LINEAR")) return 0;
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
                    // Each lane accumulates its partial dot for this group.
                    // The subgroup-wide reduction is done once after the loop
                    // instead of once per group (groups can be up to 78 for
                    // the FFN down projection). The bias term is a scalar
                    // per group and is added by lane 0 only.
                    acc += rs[g] * (float)dot;
                    if (lane == 0) acc += rb[g] * (float)d_xsum[g];
                }
                // Reduce across all 32 lanes of the required-size subgroup.
                for (int off = 16; off > 0; off >>= 1) {
                    acc += sycl::shift_group_left(it.get_sub_group(), acc, off);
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

bool gpu_xmx_available(const GpuBackend* gpu) {
    return gpu && gpu->xmx_ok;
}

uint32_t gpu_xmx_max_tokens(const GpuBackend* gpu) {
    return gpu ? gpu->xmx_tmax : 0;
}

void gpu_xmx_upload(GpuBackend* gpu, const int8_t* qx, const int32_t* xsum,
                    const float* xscale, uint32_t tpad, uint32_t treal, uint32_t cols) {
    if (!gpu_xmx_available(gpu)) throw std::runtime_error("XMX prefill backend is not available");
    if (tpad > gpu->xmx_tmax || cols > gpu->xmx_kmax) throw std::runtime_error("XMX prefill batch dimensions exceed capacity");
    const uint32_t groups = cols / 256;
    auto& q = *gpu->queue;
    q.memcpy(gpu->xmx_qx, qx, (size_t)tpad * cols * sizeof(int8_t));
    q.memcpy(gpu->xmx_xsum, xsum, (size_t)tpad * groups * sizeof(int32_t));
    q.memcpy(gpu->xmx_scale, xscale, (size_t)tpad * sizeof(float));
    (void)treal;
}

void gpu_xmx_gemm(GpuBackend* gpu, const QuantTensor& w, uint32_t tpad, uint32_t treal, float* y_host) {
    if (!gpu_xmx_available(gpu)) throw std::runtime_error("XMX prefill backend is not available");
    if (tpad > gpu->xmx_tmax || treal > tpad || w.cols > gpu->xmx_kmax || w.rows > gpu->xmx_nmax) {
        throw std::runtime_error("XMX prefill GEMM shape exceeds capacity");
    }
    if ((w.cols % 256) != 0 || (w.rows % 8) != 0 || (w.rows == 0) || (w.cols == 0)) {
        throw std::runtime_error("XMX prefill GEMM requires cols%256==0 and rows%8==0");
    }
    const uint32_t K = w.cols;
    const uint32_t N = (uint32_t)w.rows;
    const uint32_t GROUPS = w.groups;
    const bool gemm_prof = std::getenv("LUONNOTAR_PROFILE_GEMM") != nullptr;
    const auto gemm_start = std::chrono::steady_clock::now();
    auto& q = *gpu->queue;
    const GpuSlice& s = gpu->slices[w.index];
    const uint8_t* d_codes = nullptr;
    const float* d_scales = nullptr;
    const float* d_biases = nullptr;
    if (s.rows == w.rows) {
        d_codes = s.codes;
        d_scales = s.scales;
        d_biases = s.biases;
    } else {
        const uint64_t codes_b = (uint64_t)N * (K / 2);
        const size_t sc_off = (size_t)((codes_b + 255) / 256 * 256);
        const size_t bi_off = sc_off + (size_t)N * GROUPS * 4;
        if (bi_off + (size_t)N * GROUPS * 4 > gpu->xmx_stage_bytes) {
            throw std::runtime_error("XMX staging buffer is too small for a weight matrix");
        }
        uint8_t* stage = gpu->xmx_stage;
        q.memcpy(stage, w.codes, (size_t)codes_b);
        q.memcpy(stage + sc_off, w.scales, (size_t)N * GROUPS * sizeof(float));
        q.memcpy(stage + bi_off, w.biases, (size_t)N * GROUPS * sizeof(float));
        d_codes = stage;
        d_scales = reinterpret_cast<const float*>(stage + sc_off);
        d_biases = reinterpret_cast<const float*>(stage + bi_off);
    }
    constexpr int kMaxSGSlots = 16;  // WG=128, observed joint-matrix sub-group size is 8 on A750
    constexpr int kWorkgroup = 128;
    constexpr int kMSub = 4;        // 4 M-tiles of 8 rows share one unpacked B tile (32 tokens/job)
    const uint32_t jobs_m = (tpad + 31) / 32;
    const uint32_t jobs_n = (N + 7) / 8;
    const uint32_t total_jobs = jobs_m * jobs_n;
    const uint32_t blocks = std::max<uint32_t>(1, (total_jobs + kMaxSGSlots - 1) / kMaxSGSlots);
    const int8_t* d_qx = gpu->xmx_qx;
    const int32_t* d_xsum = gpu->xmx_xsum;
    const float* d_xscale = gpu->xmx_scale;
    float* d_y = gpu->xmx_y;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sbuf(sycl::range<1>(kMaxSGSlots * 512), h);
        sycl::local_accessor<int32_t, 1> cbuf(sycl::range<1>(kMaxSGSlots * 256), h);
        sycl::local_accessor<float, 1> abuf(sycl::range<1>(kMaxSGSlots * 256), h);
        h.parallel_for<XmxW4A8GemmKernel>(
            sycl::nd_range<1>((size_t)blocks * kWorkgroup, kWorkgroup),
            [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                const int sg_size = (int)sg.get_local_range().size();
                const int lane = (int)sg.get_local_linear_id();
                // joint_matrix int8 8x8x32 compiles to an 8-lane sub-group on this Arc target.
                // Work with a compile-time width for the unpacking/index loops.
                if (sg_size != 8) return;
                constexpr int kSg = 8;
                const int groups_per_wg = kWorkgroup / kSg;
                const int sg_in_wg = (int)(it.get_local_linear_id() / kSg);
                if (groups_per_wg > kMaxSGSlots) return;
                const int total_sg = (int)blocks * groups_per_wg;
                const int slot = sg_in_wg;
                auto bptr = sbuf.get_multi_ptr<sycl::access::decorated::no>() + slot * 512;
                auto pC_local = cbuf.get_multi_ptr<sycl::access::decorated::no>() + slot * 256;
                joint_matrix<sycl::sub_group, int8_t, use::a, 8, 32, layout::row_major> sub_a[kMSub];
                joint_matrix<sycl::sub_group, int8_t, use::b, 32, 8, layout::col_major> sub_b;
                joint_matrix<sycl::sub_group, int32_t, use::accumulator, 8, 8> sub_c[kMSub];
                for (int job = (int)it.get_group(0) * groups_per_wg + sg_in_wg; job < (int)total_jobs; job += total_sg) {
                    const int jm = job / (int)jobs_n;
                    const int jn = job % (int)jobs_n;
                    const int m0 = jm * 8 * kMSub;
                    const int n0 = jn * 8;
                    if (m0 >= (int)treal || n0 >= (int)N) continue;
                    for (int idx = lane; idx < 256; idx += kSg) abuf[slot * 256 + idx] = 0.0f;
                    sycl::group_barrier(sg);
                    for (uint32_t g = 0; g < GROUPS; ++g) {
                        for (int s = 0; s < kMSub; ++s) joint_matrix_fill(sg, sub_c[s], 0);
                        for (int kt = 0; kt < 8; ++kt) {
                            {
                                // Lane == output row inside the 8-row B tile: one contiguous
                                // 32-byte code run per lane, unpacked into the local tile.
                                const uint8_t* src = d_codes + (size_t)(n0 + lane) * (K / 2) + (size_t)g * 128 + (kt >> 1) * 32;
                                const int shift = (kt & 1) ? 4 : 0;
                                for (int i = 0; i < 32; ++i)
                                    bptr[(kt & 1) * 256 + lane * 32 + i] = (int8_t)((src[i] >> shift) & 0x0f);
                            }
                            sycl::group_barrier(sg);
                            joint_matrix_load(sg, sub_b, bptr + (kt & 1) * 256, 32);
                            for (int s = 0; s < kMSub; ++s) {
                                auto pA = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                    d_qx + (size_t)(m0 + s * 8) * K + (size_t)g * 256 + kt * 32);
                                joint_matrix_load(sg, sub_a[s], pA, K);
                            }
                            for (int s = 0; s < kMSub; ++s)
                                joint_matrix_mad(sg, sub_c[s], sub_a[s], sub_b, sub_c[s]);
                        }
                        for (int s = 0; s < kMSub; ++s)
                            joint_matrix_store(sg, sub_c[s], pC_local + s * 64, 8, layout::row_major);
                        sycl::group_barrier(sg);
                        for (int idx = lane; idx < 256; idx += kSg) {
                            const int st = idx >> 6;
                            const int rem = idx & 63;
                            const int tl = rem >> 3;
                            const int nl = rem & 7;
                            const int t = m0 + st * 8 + tl;
                            if (t < (int)treal) {
                                const size_t wn = (size_t)(n0 + nl) * GROUPS + g;
                                abuf[slot * 256 + idx] +=
                                    d_scales[wn] * (float)cbuf[slot * 256 + idx] +
                                    d_biases[wn] * (float)d_xsum[(size_t)t * GROUPS + g];
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                    for (int idx = lane; idx < 256; idx += kSg) {
                        const int st = idx >> 6;
                        const int rem = idx & 63;
                        const int tl = rem >> 3;
                        const int nl = rem & 7;
                        const int t = m0 + st * 8 + tl;
                        if (t < (int)treal) d_y[(size_t)t * N + n0 + nl] = d_xscale[t] * abuf[slot * 256 + idx];
                    }
                    sycl::group_barrier(sg);
                }
            });
    });
    q.memcpy(y_host, d_y, (size_t)treal * N * sizeof(float));
    q.wait();
    if (gemm_prof) {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - gemm_start).count();
        std::fprintf(stderr, "[xmx-gemm] T=%u N=%u K=%u resident=%d gemm=%.6fs\n",
                     treal, N, K, (int)(s.rows == w.rows), secs);
    }
}

namespace {

struct XmxF16DequantKernel {
    const uint8_t* codes;
    const float* scales;
    const float* biases;
    sycl::ext::oneapi::bfloat16* out;
    uint32_t K;

    void operator()(sycl::id<2> id) const {
        const uint32_t row = (uint32_t)id[0];
        const uint32_t jj = (uint32_t)id[1];
        const uint8_t b = codes[(size_t)row * (K / 2) + jj];
        const uint32_t g = jj >> 7;
        const uint32_t rem = jj & 127u;
        const uint32_t c = rem >> 5;
        const uint32_t l = rem & 31u;
        const size_t gi = (size_t)row * (K / 256) + g;
        const float sc = scales[gi];
        const float bi = biases[gi];
        const size_t dst = (size_t)row * K + (size_t)g * 256 + (size_t)c * 64 + l;
        out[dst] = sycl::ext::oneapi::bfloat16(sc * (float)(b & 15) + bi);
        out[dst + 32] = sycl::ext::oneapi::bfloat16(sc * (float)(b >> 4) + bi);
    }
};

struct XmxF16GemmKernel {
    const sycl::ext::oneapi::bfloat16* x;
    const sycl::ext::oneapi::bfloat16* w;
    float* y;
    uint32_t N;
    uint32_t K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<8>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgid = (int)(it.get_local_linear_id() / 8);
        const int sgs = (int)(it.get_local_range(0) / 8);
        const int total_sg = (int)(it.get_group_range(0) * sgs);
        const uint32_t jobs = N / 32;
        constexpr int TM = 8, TN = 8, TK = 16, SGM = 2, SGN = 4;
        joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, use::a, TM, TK, layout::row_major> a[SGM];
        joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, use::b, TK, TN, layout::col_major> b[SGN];
        joint_matrix<sycl::sub_group, float, use::accumulator, TM, TN> c[SGM][SGN];
        for (uint32_t job = (uint32_t)(it.get_group(0) * sgs + sgid); job < jobs; job += total_sg) {
            const uint32_t n0 = job * 32;
            for (int s = 0; s < SGM; ++s)
                for (int j = 0; j < SGN; ++j) joint_matrix_fill(sg, c[s][j], 0.0f);
            for (uint32_t k = 0; k < K; k += TK) {
                for (int j = 0; j < SGN; ++j) {
                    auto pB = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        const_cast<sycl::ext::oneapi::bfloat16*>(w) + (size_t)(n0 + j * TN) * K + k);
                    joint_matrix_load(sg, b[j], pB, K);
                }
                for (int s = 0; s < SGM; ++s) {
                    auto pA = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        const_cast<sycl::ext::oneapi::bfloat16*>(x) + (size_t)(s * TM) * K + k);
                    joint_matrix_load(sg, a[s], pA, K);
                }
                for (int j = 0; j < SGN; ++j)
                    for (int s = 0; s < SGM; ++s)
                        joint_matrix_mad(sg, c[s][j], a[s], b[j], c[s][j]);
            }
            for (int s = 0; s < SGM; ++s)
                for (int j = 0; j < SGN; ++j)
                    joint_matrix_store(
                        sg, c[s][j],
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            y + (size_t)(s * TM) * N + n0 + j * TN),
                        N, layout::row_major);
        }
    }
};

using Xbf16 = sycl::ext::oneapi::bfloat16;

// Global-layer KV dequantization for the XMX attention path. K/V are stored
// as BF16 row-major [2, n_kv, seq_pad, 128]; padding rows are zero.
struct XmxKvBf16Kernel {
    const uint8_t* raw;
    Xbf16* out;
    uint32_t n_kv;
    uint32_t ctx;
    uint32_t seq;
    uint32_t seq_pad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t lane = (uint32_t)it.get_local_linear_id() & 31u;
        const uint32_t job = (uint32_t)it.get_group(0);
        const uint32_t side = job / (n_kv * seq_pad);
        const uint32_t rem = job % (n_kv * seq_pad);
        const uint32_t kvh = rem / seq_pad;
        const uint32_t j = rem % seq_pad;
        Xbf16* outp = out + ((size_t)(side * n_kv + kvh) * seq_pad + j) * 128;
        if (j >= seq) {
            for (uint32_t i = 0; i < 4; ++i) outp[lane * 4 + i] = Xbf16(0.0f);
            return;
        }
        const uint8_t* ep = raw + ((size_t)(side * n_kv + kvh) * ctx + j) * 80;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t d = lane * 4 + i;
            const uint32_t g = d >> 5;
            const uint32_t idx = d & 31u;
            const uint8_t b = ep[g * 16 + (idx >> 1)];
            const float qv = (float)((idx & 1u) ? (b >> 4) : (b & 15u));
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(ep + 64 + g * 4);
            outp[d] = Xbf16((qv + (float)sc[1]) * (float)sc[0]);
        }
    }
};

struct XmxKvTransposeKernel {
    const Xbf16* kv;
    Xbf16* vt;
    uint32_t n_kv;
    uint32_t seq_pad;

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = (size_t)it.get_global_linear_id();
        const size_t total = (size_t)n_kv * 128 * seq_pad;
        if (idx >= total) return;
        const uint32_t kvh = (uint32_t)(idx / ((size_t)128 * seq_pad));
        const uint32_t rem = (uint32_t)(idx % ((size_t)128 * seq_pad));
        const uint32_t d = rem / seq_pad;
        const uint32_t j = rem % seq_pad;
        vt[idx] = kv[((size_t)(n_kv + kvh) * seq_pad + j) * 128 + d];
    }
};

struct XmxAttnQGatherKernel {
    const float* q;
    Xbf16* qout;
    uint32_t n_head;
    uint32_t gqa;
    uint32_t tsub;
    uint32_t mpad;
    uint32_t n_kv;
    uint32_t t0;

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = (size_t)it.get_global_linear_id();
        const size_t total = (size_t)n_kv * mpad * 128;
        if (idx >= total) return;
        const uint32_t d = (uint32_t)(idx % 128);
        const uint32_t m = (uint32_t)((idx / 128) % mpad);
        const uint32_t kvh = (uint32_t)(idx / ((size_t)mpad * 128));
        const uint32_t rows = tsub * gqa;
        if (m < rows) {
            const uint32_t t = m / gqa;
            const uint32_t gi = m % gqa;
            const uint32_t h = kvh * gqa + gi;
            qout[idx] = Xbf16(q[((size_t)(t0 + t) * n_head + h) * 128 + d]);
        } else {
            qout[idx] = Xbf16(0.0f);
        }
    }
};

struct XmxAttnScoresKernel {
    const Xbf16* q;
    const Xbf16* k;
    float* scores;
    uint32_t n_kv;
    uint32_t mpad;
    uint32_t seq_pad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<8>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgid = (int)(it.get_local_linear_id() / 8);
        const int sgs = (int)(it.get_local_range(0) / 8);
        const int total_sg = (int)(it.get_group_range(0) * sgs);
        const uint32_t mb = mpad / 8;
        const uint32_t nb = seq_pad / 32;
        const uint32_t jobs = n_kv * mb * nb;
        constexpr int TN = 8, TK = 16, SGN = 4;
        joint_matrix<sycl::sub_group, Xbf16, use::a, 8, TK, layout::row_major> a;
        joint_matrix<sycl::sub_group, Xbf16, use::b, TK, TN, layout::col_major> b[SGN];
        joint_matrix<sycl::sub_group, float, use::accumulator, 8, TN> c[SGN];
        for (uint32_t job = (uint32_t)(it.get_group(0) * sgs + sgid); job < jobs;
             job += (uint32_t)total_sg) {
            const uint32_t nblk = job % nb;
            const uint32_t tmp = job / nb;
            const uint32_t mblk = tmp % mb;
            const uint32_t kvh = tmp / mb;
            const uint32_t m0 = mblk * 8;
            const uint32_t n0 = nblk * 32;
            for (int j = 0; j < SGN; ++j) joint_matrix_fill(sg, c[j], 0.0f);
            for (uint32_t kd = 0; kd < 128; kd += TK) {
                auto pA = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(
                    const_cast<Xbf16*>(q) + ((size_t)(kvh * mpad + m0) * 128 + kd));
                joint_matrix_load(sg, a, pA, 128);
                for (int j = 0; j < SGN; ++j) {
                    auto pB = sycl::address_space_cast<sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(
                        const_cast<Xbf16*>(k) + ((size_t)(kvh * seq_pad + n0 + j * TN) * 128 + kd));
                    joint_matrix_load(sg, b[j], pB, 128);
                }
                for (int j = 0; j < SGN; ++j) joint_matrix_mad(sg, c[j], a, b[j], c[j]);
            }
            for (int j = 0; j < SGN; ++j) {
                auto pC = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(
                    scores + (size_t)(kvh * mpad + m0) * seq_pad + n0 + j * TN);
                joint_matrix_store(sg, c[j], pC, seq_pad, layout::row_major);
            }
        }
    }
};

struct XmxAttnSoftmaxKernel {
    const float* scores;
    Xbf16* probs;
    uint32_t mpad;
    uint32_t seq;
    uint32_t seq_pad;
    uint32_t gqa;
    uint32_t tsub;
    uint32_t pos_base;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const uint32_t lane = (uint32_t)it.get_local_linear_id() & 31u;
        const uint32_t row = (uint32_t)it.get_group(0);
        const uint32_t m = row % mpad;
        const uint32_t rows = tsub * gqa;
        const float* rp = scores + (size_t)row * seq_pad;
        Xbf16* pp = probs + (size_t)row * seq_pad;
        if (m >= rows) {
            for (uint32_t j = lane; j < seq_pad; j += 32) pp[j] = Xbf16(0.0f);
            return;
        }
        const uint32_t t = m / gqa;
        uint32_t limit = pos_base + t + 1;
        if (limit > seq) limit = seq;
        float mx = -1e30f;
        for (uint32_t j = lane; j < limit; j += 32) mx = sycl::max(mx, rp[j]);
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<>());
        float sum = 0.0f;
        for (uint32_t j = lane; j < limit; j += 32) sum += sycl::exp(rp[j] - mx);
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<>());
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (uint32_t j = lane; j < seq_pad; j += 32) {
            pp[j] = j < limit ? Xbf16(sycl::exp(rp[j] - mx) * inv) : Xbf16(0.0f);
        }
    }
};

struct XmxAttnPVKernel {
    const Xbf16* probs;
    const Xbf16* vt;
    float* out;
    uint32_t n_kv;
    uint32_t mpad;
    uint32_t seq_pad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<8>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgid = (int)(it.get_local_linear_id() / 8);
        const int sgs = (int)(it.get_local_range(0) / 8);
        const int total_sg = (int)(it.get_group_range(0) * sgs);
        const uint32_t mb = mpad / 8;
        const uint32_t jobs = n_kv * mb * 4;
        constexpr int TN = 8, TK = 16, SGN = 4;
        joint_matrix<sycl::sub_group, Xbf16, use::a, 8, TK, layout::row_major> a;
        joint_matrix<sycl::sub_group, Xbf16, use::b, TK, TN, layout::col_major> b[SGN];
        joint_matrix<sycl::sub_group, float, use::accumulator, 8, TN> c[SGN];
        for (uint32_t job = (uint32_t)(it.get_group(0) * sgs + sgid); job < jobs;
             job += (uint32_t)total_sg) {
            const uint32_t nblk = job & 3u;
            const uint32_t tmp = job >> 2;
            const uint32_t mblk = tmp % mb;
            const uint32_t kvh = tmp / mb;
            const uint32_t m0 = mblk * 8;
            const uint32_t n0 = nblk * 32;
            for (int j = 0; j < SGN; ++j) joint_matrix_fill(sg, c[j], 0.0f);
            for (uint32_t ks = 0; ks < seq_pad; ks += TK) {
                auto pA = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(
                    const_cast<Xbf16*>(probs) + ((size_t)(kvh * mpad + m0) * seq_pad + ks));
                joint_matrix_load(sg, a, pA, seq_pad);
                for (int j = 0; j < SGN; ++j) {
                    auto pB = sycl::address_space_cast<sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(
                        const_cast<Xbf16*>(vt) + ((size_t)(kvh * 128 + n0 + j * TN) * seq_pad + ks));
                    joint_matrix_load(sg, b[j], pB, seq_pad);
                }
                for (int j = 0; j < SGN; ++j) joint_matrix_mad(sg, c[j], a, b[j], c[j]);
            }
            for (int j = 0; j < SGN; ++j) {
                auto pC = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(
                    out + ((size_t)(kvh * mpad + m0) * 128 + n0 + j * TN));
                joint_matrix_store(sg, c[j], pC, 128, layout::row_major);
            }
        }
    }
};

struct XmxAttnOutKernel {
    const float* out;
    float* attn;
    uint32_t n_kv;
    uint32_t n_head;
    uint32_t gqa;
    uint32_t mpad;
    uint32_t tsub;
    uint32_t t0;

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = (size_t)it.get_global_linear_id();
        const size_t total = (size_t)n_kv * mpad * 128;
        if (idx >= total) return;
        const uint32_t d = (uint32_t)(idx % 128);
        const uint32_t m = (uint32_t)((idx / 128) % mpad);
        const uint32_t kvh = (uint32_t)(idx / ((size_t)mpad * 128));
        if (m >= tsub * gqa) return;
        const uint32_t t = m / gqa;
        const uint32_t h = kvh * gqa + (m % gqa);
        attn[((size_t)(t0 + t) * n_head + h) * 128 + d] = out[idx];
    }
};

}  // namespace

void gpu_xmx_fp16_gemm(GpuBackend* gpu, const QuantTensor& w, const float* x_host,
                       uint32_t treal, float* y_host) {
    if (!gpu_xmx_available(gpu)) throw std::runtime_error("XMX FP16 backend is not available");
    const uint32_t K = w.cols;
    const uint32_t N = (uint32_t)w.rows;
    if ((K % 256) != 0 || (N % 32) != 0 || treal == 0 || treal > 16 || K > gpu->xmx_kmax || N > gpu->xmx_nmax) {
        throw std::runtime_error("XMX FP16 GEMM shape is unsupported");
    }
    if ((size_t)N * K > gpu->xmx_f16_w_elems) throw std::runtime_error("XMX FP16 weight scratch is too small");
    const bool gemm_prof = std::getenv("LUONNOTAR_PROFILE_GEMM") != nullptr;
    const auto gemm_start = std::chrono::steady_clock::now();
    auto& q = *gpu->queue;
    const GpuSlice& s = gpu->slices[w.index];
    const uint8_t* d_codes = nullptr;
    const float* d_scales = nullptr;
    const float* d_biases = nullptr;
    if (s.rows == w.rows) {
        d_codes = s.codes;
        d_scales = s.scales;
        d_biases = s.biases;
    } else {
        const uint64_t codes_b = (uint64_t)N * (K / 2);
        const size_t sc_off = (size_t)((codes_b + 255) / 256 * 256);
        const size_t bi_off = sc_off + (size_t)N * w.groups * 4;
        if (bi_off + (size_t)N * w.groups * 4 > gpu->xmx_stage_bytes)
            throw std::runtime_error("XMX staging buffer is too small for FP16 GEMM");
        uint8_t* stage = gpu->xmx_stage;
        q.memcpy(stage, w.codes, (size_t)codes_b);
        q.memcpy(stage + sc_off, w.scales, (size_t)N * w.groups * sizeof(float));
        q.memcpy(stage + bi_off, w.biases, (size_t)N * w.groups * sizeof(float));
        d_codes = stage;
        d_scales = reinterpret_cast<const float*>(stage + sc_off);
        d_biases = reinterpret_cast<const float*>(stage + bi_off);
    }
    std::vector<sycl::ext::oneapi::bfloat16> hx((size_t)16 * K, sycl::ext::oneapi::bfloat16(0.0f));
    for (uint32_t t = 0; t < treal; ++t)
        for (uint32_t i = 0; i < K; ++i) hx[(size_t)t * K + i] = sycl::ext::oneapi::bfloat16(x_host[(size_t)t * K + i]);
    q.memcpy(gpu->xmx_f16_x, hx.data(), (size_t)16 * K * sizeof(sycl::ext::oneapi::bfloat16));
    q.submit([&](sycl::handler& h) {
        h.parallel_for<XmxF16DequantKernel>(
            sycl::range<2>((size_t)N, (size_t)(K / 2)),
            XmxF16DequantKernel{d_codes, d_scales, d_biases, gpu->xmx_f16_w, K});
    });
    const uint32_t jobs = N / 32;
    constexpr uint32_t kWG = 128;
    const uint32_t blocks = std::max<uint32_t>(1, (jobs + 15) / 16);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<XmxF16GemmKernel>(
            sycl::nd_range<1>((size_t)blocks * kWG, kWG),
            XmxF16GemmKernel{gpu->xmx_f16_x, gpu->xmx_f16_w, gpu->xmx_y, N, K});
    });
    q.memcpy(y_host, gpu->xmx_y, (size_t)treal * N * sizeof(float));
    q.wait();
    if (gemm_prof) {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - gemm_start).count();
        std::fprintf(stderr, "[xmx-f16-gemm] T=%u N=%u K=%u resident=%d total=%.6fs\n",
                     treal, N, K, (int)(s.rows == w.rows), secs);
    }
}

// BF16 XMX global attention: chunked QK^T -> FP32 softmax -> PV.
// Local sliding-window layers stay on the smaller scalar kernel.
bool gpu_attention_xmx(GpuBackend* gpu, uint32_t Treal, uint32_t base_pos,
                       uint32_t n_head, uint32_t n_kv, uint32_t gqa, uint32_t ctx,
                       const float* q_host, const uint8_t* global_layer, float* attn_host) {
    if (!gpu || !gpu->queue || !q_host || !global_layer || !attn_host) return false;
    if (Treal == 0 || gqa > 4 || n_head != n_kv * gqa) return false;
    const char* dis = std::getenv("LUONNOTAR_XMX_ATTENTION");
    if (dis && *dis && dis[0] == '0') return false;
    auto& q = *gpu->queue;
    const uint32_t seq = base_pos + Treal;
    const uint32_t seq_pad = std::max<uint32_t>(32u, (seq + 31u) & ~31u);
    constexpr uint32_t TSUB = 16;
    const uint32_t max_mpad = ((TSUB * gqa + 7u) / 8u) * 8u;
    auto ensure = [&](auto*& ptr, size_t& cap, size_t want, auto tag) {
        if (cap >= want) return;
        if (ptr) sycl::free(ptr, q);
        ptr = sycl::malloc_device<decltype(tag)>(want, q);
        cap = want;
    };
    const size_t q_elems = (size_t)Treal * n_head * 128;
    if (gpu->attn_q_elems < q_elems) {
        if (gpu->attn_q) sycl::free(gpu->attn_q, q);
        gpu->attn_q = sycl::malloc_device<float>(q_elems, q);
        gpu->attn_q_elems = q_elems;
    }
    const size_t raw_bytes = (size_t)2 * n_kv * ctx * 80;
    if (gpu->attn_kv_bytes < raw_bytes) {
        if (gpu->attn_kv) sycl::free(gpu->attn_kv, q);
        gpu->attn_kv = sycl::malloc_device<uint8_t>(raw_bytes, q);
        gpu->attn_kv_bytes = raw_bytes;
    }
    ensure(gpu->xattn_q, gpu->xattn_q_elems, (size_t)n_kv * max_mpad * 128, Xbf16{});
    ensure(gpu->xattn_kv, gpu->xattn_kv_elems, (size_t)2 * n_kv * seq_pad * 128, Xbf16{});
    ensure(gpu->xattn_vt, gpu->xattn_vt_elems, (size_t)n_kv * 128 * seq_pad, Xbf16{});
    ensure(gpu->xattn_scores, gpu->xattn_scores_elems, (size_t)n_kv * max_mpad * seq_pad, 0.0f);
    ensure(gpu->xattn_probs, gpu->xattn_probs_elems, (size_t)n_kv * max_mpad * seq_pad, Xbf16{});
    ensure(gpu->xattn_o, gpu->xattn_o_elems, (size_t)n_kv * max_mpad * 128, 0.0f);
    q.memcpy(gpu->attn_q, q_host, q_elems * sizeof(float));
    q.memcpy(gpu->attn_kv, global_layer, raw_bytes);
    q.submit([&](sycl::handler& h) {
        const size_t jobs = (size_t)2 * n_kv * seq_pad;
        h.parallel_for<XmxKvBf16Kernel>(
            sycl::nd_range<1>(jobs * 32, 32),
            XmxKvBf16Kernel{gpu->attn_kv, gpu->xattn_kv, n_kv, ctx, seq, seq_pad});
    });
    const size_t vt_elems = (size_t)n_kv * 128 * seq_pad;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<XmxKvTransposeKernel>(
            sycl::nd_range<1>(((vt_elems + 255) / 256) * 256, 256),
            XmxKvTransposeKernel{gpu->xattn_kv, gpu->xattn_vt, n_kv, seq_pad});
    });
    for (uint32_t t0 = 0; t0 < Treal; t0 += TSUB) {
        const uint32_t tsub = std::min<uint32_t>(TSUB, Treal - t0);
        const uint32_t mpad = ((tsub * gqa + 7u) / 8u) * 8u;
        const size_t qg_elems = (size_t)n_kv * mpad * 128;
        q.submit([&](sycl::handler& h) {
            h.parallel_for<XmxAttnQGatherKernel>(
                sycl::nd_range<1>(((qg_elems + 255) / 256) * 256, 256),
                XmxAttnQGatherKernel{gpu->attn_q, gpu->xattn_q, n_head, gqa, tsub, mpad, n_kv, t0});
        });
        const uint32_t qk_jobs = n_kv * (mpad / 8) * (seq_pad / 32);
        const uint32_t qk_blocks = std::max<uint32_t>(1, (qk_jobs + 15) / 16);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<XmxAttnScoresKernel>(
                sycl::nd_range<1>((size_t)qk_blocks * 128, 128),
                XmxAttnScoresKernel{gpu->xattn_q, gpu->xattn_kv, gpu->xattn_scores,
                                    n_kv, mpad, seq_pad});
        });
        q.submit([&](sycl::handler& h) {
            h.parallel_for<XmxAttnSoftmaxKernel>(
                sycl::nd_range<1>((size_t)n_kv * mpad * 32, 32),
                XmxAttnSoftmaxKernel{gpu->xattn_scores, gpu->xattn_probs, mpad,
                                     seq, seq_pad, gqa, tsub, base_pos + t0});
        });
        const uint32_t pv_jobs = n_kv * (mpad / 8) * 4;
        const uint32_t pv_blocks = std::max<uint32_t>(1, (pv_jobs + 15) / 16);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<XmxAttnPVKernel>(
                sycl::nd_range<1>((size_t)pv_blocks * 128, 128),
                XmxAttnPVKernel{gpu->xattn_probs, gpu->xattn_vt, gpu->xattn_o,
                                n_kv, mpad, seq_pad});
        });
        const size_t out_elems = (size_t)n_kv * mpad * 128;
        q.submit([&](sycl::handler& h) {
            h.parallel_for<XmxAttnOutKernel>(
                sycl::nd_range<1>(((out_elems + 255) / 256) * 256, 256),
                XmxAttnOutKernel{gpu->xattn_o, attn_host, n_kv, n_head, gqa, mpad, tsub, t0});
        });
    }
    q.wait();
    return true;
}

struct GpuAttentionKernel;
struct GpuAttentionReduceKernel;
struct GpuKvDequantKernel;

bool gpu_attention_available(const GpuBackend* gpu) {
    return gpu != nullptr && gpu->queue != nullptr;
}

bool gpu_attention(GpuBackend* gpu, bool is_local, uint32_t Treal, uint32_t base_pos,
                   uint32_t n_head, uint32_t n_kv, uint32_t gqa, uint32_t ring,
                   uint32_t n_swa, uint32_t ctx, const float* q_host,
                   const uint16_t* local_layer, const uint8_t* global_layer,
                   float* attn_host, const uint32_t* sparse_positions,
                   uint32_t sparse_count, uint32_t sparse_tail_start) {
    if (!gpu_attention_available(gpu) || !q_host || !attn_host || Treal == 0 ||
        n_head == 0 || n_kv == 0 || gqa == 0 || n_head != n_kv * gqa) return false;
    try {
        auto& q = *gpu->queue;
        if (!is_local && global_layer) {
            try {
                if (gpu_attention_xmx(gpu, Treal, base_pos, n_head, n_kv, gqa, ctx,
                                      q_host, global_layer, attn_host)) return true;
            } catch (const std::exception& ex) {
                static bool warned_xattn = false;
                if (!warned_xattn) {
                    warned_xattn = true;
                    std::fprintf(stderr, "[xmx-attn] fallback to scalar: %s\n", ex.what());
                }
            }
        }
        constexpr uint32_t QB = 4;
        const uint32_t qblocks = (Treal + QB - 1u) / QB;
        const uint32_t base_groups = qblocks * n_head;
        const bool use_sparse = !is_local && sparse_positions && sparse_count > 0 &&
            sparse_tail_start > 0 && base_pos >= sparse_tail_start;
        uint32_t splits = 1;
        if (Treal <= 16) {
            const uint32_t span = is_local
                ? std::min<uint32_t>(n_swa, base_pos + Treal)
                : (use_sparse ? (sparse_count + base_pos + Treal - sparse_tail_start)
                              : (base_pos + Treal));
            const uint32_t occupancy_split = (512u + base_groups - 1u) / base_groups;
            const uint32_t length_split = (span + 1023u) / 1024u;
            splits = std::min<uint32_t>(64u, std::max<uint32_t>(1u,
                std::max<uint32_t>(occupancy_split, length_split)));
        }
        const size_t q_elems = (size_t)Treal * n_head * 128;
        const size_t kv_bytes = is_local
            ? (size_t)2 * n_kv * ring * 128 * sizeof(uint16_t)
            : (size_t)2 * n_kv * ctx * 80;
        const uint32_t kv_seq = base_pos + Treal;
        const size_t kv_f16_bytes = is_local
            ? 0u : (size_t)2 * n_kv * kv_seq * 128 * sizeof(sycl::half);
        if (gpu->attn_q_elems < q_elems) {
            if (gpu->attn_q) sycl::free(gpu->attn_q, q);
            if (gpu->attn_out) sycl::free(gpu->attn_out, q);
            gpu->attn_q = sycl::malloc_device<float>(q_elems, q);
            gpu->attn_out = sycl::malloc_device<float>(q_elems, q);
            gpu->attn_q_elems = q_elems;
            gpu->attn_out_elems = q_elems;
        }
        if (gpu->attn_kv_bytes < kv_bytes) {
            if (gpu->attn_kv) sycl::free(gpu->attn_kv, q);
            gpu->attn_kv = sycl::malloc_device<uint8_t>(kv_bytes, q);
            gpu->attn_kv_bytes = kv_bytes;
        }
        if (!is_local && gpu->attn_kv_f16_bytes < kv_f16_bytes) {
            if (gpu->attn_kv_f16) sycl::free(gpu->attn_kv_f16, q);
            gpu->attn_kv_f16 = sycl::malloc_device<sycl::half>(kv_f16_bytes / sizeof(sycl::half), q);
            gpu->attn_kv_f16_bytes = kv_f16_bytes;
        }
        if (splits > 1) {
            const size_t p_elems = (size_t)splits * Treal * n_head * 128;
            const size_t ml_elems = (size_t)splits * Treal * n_head * 2;
            if (gpu->attn_part_elems < p_elems) {
                if (gpu->attn_part) sycl::free(gpu->attn_part, q);
                gpu->attn_part = sycl::malloc_device<float>(p_elems, q);
                gpu->attn_part_elems = p_elems;
            }
            if (gpu->attn_ml_elems < ml_elems) {
                if (gpu->attn_ml) sycl::free(gpu->attn_ml, q);
                gpu->attn_ml = sycl::malloc_device<float>(ml_elems, q);
                gpu->attn_ml_elems = ml_elems;
            }
        }
        if (use_sparse) {
            if (gpu->sparse_cap < sparse_count) {
                if (gpu->sparse_dev) sycl::free(gpu->sparse_dev, q);
                gpu->sparse_dev = sycl::malloc_device<uint32_t>(sparse_count, q);
                gpu->sparse_cap = sparse_count;
            }
        }
        if (!is_local && !global_layer) return false;
        if (is_local && !local_layer) return false;
        q.memcpy(gpu->attn_q, q_host, q_elems * sizeof(float));
        q.memcpy(gpu->attn_kv, is_local ? reinterpret_cast<const void*>(local_layer)
                                       : reinterpret_cast<const void*>(global_layer), kv_bytes);
        if (use_sparse) q.memcpy(gpu->sparse_dev, sparse_positions, (size_t)sparse_count * sizeof(uint32_t));
        const sycl::half* gpu_kv_half = is_local
            ? reinterpret_cast<const sycl::half*>(gpu->attn_kv) : gpu->attn_kv_f16;
        const uint32_t kv_stride = is_local ? ring : kv_seq;
        if (!is_local) {
            const uint8_t* raw_kv = gpu->attn_kv;
            sycl::half* half_kv = gpu->attn_kv_f16;
            q.submit([&](sycl::handler& h) {
                h.parallel_for<GpuKvDequantKernel>(
                    sycl::nd_range<1>((size_t)(2 * n_kv * kv_seq) * 32, 32),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                        const uint32_t lane = (uint32_t)it.get_local_linear_id() & 31u;
                        const uint32_t job = (uint32_t)it.get_group(0);
                        const uint32_t side = job / (n_kv * kv_seq);
                        const uint32_t rem = job % (n_kv * kv_seq);
                        const uint32_t kvh = rem / kv_seq;
                        const uint32_t j = rem % kv_seq;
                        const uint8_t* ep = raw_kv + ((size_t)(side * n_kv + kvh) * ctx + j) * 80;
                        sycl::half* outp = half_kv + ((size_t)side * n_kv * kv_seq
                                                     + (size_t)kvh * kv_seq + j) * 128;
                        for (uint32_t i = 0; i < 4; ++i) {
                            const uint32_t d = lane * 4 + i;
                            const uint32_t g = d >> 5;
                            const uint32_t idx = d & 31u;
                            const uint8_t b = ep[g * 16 + (idx >> 1)];
                            const float qv = (float)((idx & 1u) ? (b >> 4) : (b & 15u));
                            const sycl::half* sc = reinterpret_cast<const sycl::half*>(ep + 64 + g * 4);
                            outp[d] = sycl::half((qv + (float)sc[1]) * (float)sc[0]);
                        }
                    });
            });
        }
        const float* gpu_attn_q = gpu->attn_q;
        float* gpu_attn_out = gpu->attn_out;
        float* gpu_attn_part = gpu->attn_part;
        float* gpu_attn_ml = gpu->attn_ml;
        const uint8_t* kv_dev = gpu->attn_kv;
        const uint32_t* sparse_dev = gpu->sparse_dev;
        q.submit([&](sycl::handler& h) {
            h.parallel_for<GpuAttentionKernel>(
                sycl::nd_range<1>((size_t)qblocks * n_head * splits * 32, 32),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const auto sg = it.get_sub_group();
                    const uint32_t lane = (uint32_t)it.get_local_linear_id() & 31u;
                    const uint32_t job = (uint32_t)it.get_group(0);
                    const uint32_t split = job % splits;
                    const uint32_t basejob = job / splits;
                    const uint32_t qb = basejob / n_head;
                    const uint32_t qh = basejob % n_head;
                    const uint32_t kvh = qh / gqa;
                    const uint32_t t0 = qb * QB;
                    const uint32_t tcnt = sycl::min(QB, Treal - t0);
                    float qv[QB][4];
                    float ov[QB][4];
                    float mv[QB], lv[QB];
#pragma unroll
                    for (uint32_t qi = 0; qi < QB; ++qi) {
                        if (qi < tcnt) {
                            const float* qr = gpu_attn_q + ((size_t)(t0 + qi) * n_head + qh) * 128;
                            qv[qi][0] = qr[lane * 4 + 0];
                            qv[qi][1] = qr[lane * 4 + 1];
                            qv[qi][2] = qr[lane * 4 + 2];
                            qv[qi][3] = qr[lane * 4 + 3];
                        } else {
                            qv[qi][0] = qv[qi][1] = qv[qi][2] = qv[qi][3] = 0.0f;
                        }
                        ov[qi][0] = ov[qi][1] = ov[qi][2] = ov[qi][3] = 0.0f;
                        mv[qi] = -1.0e30f;
                        lv[qi] = 0.0f;
                    }
                    const uint32_t pos_first = base_pos + t0;
                    const uint32_t pos_last = base_pos + t0 + tcnt - 1u;
                    const uint32_t min_start = is_local && (pos_first + 1 > n_swa)
                        ? pos_first + 1 - n_swa : 0u;
                    const uint32_t dense_len = use_sparse && pos_last >= sparse_tail_start
                        ? pos_last - sparse_tail_start + 1u : 0u;
                    const uint32_t nkeys = use_sparse
                        ? sparse_count + dense_len : (pos_last - min_start + 1u);
                    const uint32_t chunk = (nkeys + splits - 1u) / splits;
                    const uint32_t idx_lo = split * chunk;
                    const uint32_t idx_hi = sycl::min(nkeys - 1u, idx_lo + chunk - 1u);
                    const sycl::half* lh = gpu_kv_half;
                    for (uint32_t idx = idx_lo; idx <= idx_hi && idx_lo < nkeys; ++idx) {
                        const uint32_t j = use_sparse
                            ? (idx < sparse_count ? sparse_dev[idx]
                                                  : sparse_tail_start + (idx - sparse_count))
                            : (min_start + idx);
                        const uint32_t slot = is_local ? (j % ring) : j;
                        const sycl::half* kp = lh + ((size_t)kvh * kv_stride + slot) * 128;
                        const sycl::half* vp = lh + ((size_t)n_kv * kv_stride
                            + (size_t)kvh * kv_stride + slot) * 128;
                        const float k0 = (float)kp[lane * 4 + 0];
                        const float k1 = (float)kp[lane * 4 + 1];
                        const float k2 = (float)kp[lane * 4 + 2];
                        const float k3 = (float)kp[lane * 4 + 3];
                        const float v0 = (float)vp[lane * 4 + 0];
                        const float v1 = (float)vp[lane * 4 + 1];
                        const float v2 = (float)vp[lane * 4 + 2];
                        const float v3 = (float)vp[lane * 4 + 3];
                        for (uint32_t qi = 0; qi < tcnt; ++qi) {
                            const uint32_t pos = base_pos + t0 + qi;
                            if (j > pos) continue;
                            if (is_local) {
                                const uint32_t st = (pos + 1 > n_swa) ? pos + 1 - n_swa : 0u;
                                if (j < st) continue;
                            }
                            float dot = qv[qi][0] * k0 + qv[qi][1] * k1
                                      + qv[qi][2] * k2 + qv[qi][3] * k3;
                            for (int off = 16; off > 0; off >>= 1)
                                dot += sycl::shift_group_left(sg, dot, off);
                            dot = sycl::group_broadcast(sg, dot, 0);
                            const float score = dot * 0.08838834764831845f;
                            if (score > mv[qi]) {
                                const float alpha = sycl::exp(mv[qi] - score);
                                lv[qi] = lv[qi] * alpha + 1.0f;
                                ov[qi][0] = ov[qi][0] * alpha + v0;
                                ov[qi][1] = ov[qi][1] * alpha + v1;
                                ov[qi][2] = ov[qi][2] * alpha + v2;
                                ov[qi][3] = ov[qi][3] * alpha + v3;
                                mv[qi] = score;
                            } else {
                                const float p = sycl::exp(score - mv[qi]);
                                lv[qi] += p;
                                ov[qi][0] += p * v0; ov[qi][1] += p * v1;
                                ov[qi][2] += p * v2; ov[qi][3] += p * v3;
                            }
                        }
                    }
                    for (uint32_t qi = 0; qi < tcnt; ++qi) {
                        if (splits == 1) {
                            const float inv = 1.0f / lv[qi];
                            float* yr = gpu_attn_out + ((size_t)(t0 + qi) * n_head + qh) * 128;
                            yr[lane * 4 + 0] = ov[qi][0] * inv;
                            yr[lane * 4 + 1] = ov[qi][1] * inv;
                            yr[lane * 4 + 2] = ov[qi][2] * inv;
                            yr[lane * 4 + 3] = ov[qi][3] * inv;
                        } else {
                            const size_t base = ((size_t)split * Treal + (t0 + qi)) * n_head + qh;
                            float* po = gpu_attn_part + base * 128;
                            po[lane * 4 + 0] = ov[qi][0];
                            po[lane * 4 + 1] = ov[qi][1];
                            po[lane * 4 + 2] = ov[qi][2];
                            po[lane * 4 + 3] = ov[qi][3];
                            gpu_attn_ml[base * 2 + 0] = mv[qi];
                            gpu_attn_ml[base * 2 + 1] = lv[qi];
                        }
                    }
                });
        });
        if (splits > 1) {
            q.submit([&](sycl::handler& h) {
                h.parallel_for<GpuAttentionReduceKernel>(
                    sycl::nd_range<1>((size_t)Treal * n_head * 32, 32),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                        const uint32_t lane = (uint32_t)it.get_local_linear_id() & 31u;
                        const uint32_t t = (uint32_t)it.get_group(0) / n_head;
                        const uint32_t qh = (uint32_t)it.get_group(0) % n_head;
                        float gm = -1.0e30f, gl = 0.0f;
                        float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
                        for (uint32_t s = 0; s < splits; ++s) {
                            const size_t base = ((size_t)s * Treal + t) * n_head + qh;
                            const float ms = gpu_attn_ml[base * 2 + 0];
                            const float ls = gpu_attn_ml[base * 2 + 1];
                            if (ls <= 0.0f) continue;
                            const float* po = gpu_attn_part + base * 128;
                            if (ls > 0.0f) {
                                const float nm = sycl::max(gm, ms);
                                const float a = sycl::exp(gm - nm);
                                const float b = sycl::exp(ms - nm);
                                gl = gl * a + ls * b;
                                go0 = go0 * a + po[lane * 4 + 0] * b;
                                go1 = go1 * a + po[lane * 4 + 1] * b;
                                go2 = go2 * a + po[lane * 4 + 2] * b;
                                go3 = go3 * a + po[lane * 4 + 3] * b;
                                gm = nm;
                            }
                        }
                        const float inv = 1.0f / gl;
                        float* yr = gpu_attn_out + ((size_t)t * n_head + qh) * 128;
                        yr[lane * 4 + 0] = go0 * inv;
                        yr[lane * 4 + 1] = go1 * inv;
                        yr[lane * 4 + 2] = go2 * inv;
                        yr[lane * 4 + 3] = go3 * inv;
                    });
            });
        }
        q.memcpy(attn_host, gpu->attn_out, q_elems * sizeof(float));
        q.wait();
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace lnr
