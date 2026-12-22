#pragma once

#include "lnf.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace lnr {

struct QuantTensor {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* biases = nullptr;
    uint64_t rows = 0;
    uint32_t cols = 0;
    uint32_t groups = 0;
    uint32_t index = 0;  // LNF tensor index (for backend placement)
};

struct GpuBackend;

// DFlash-2 target_layers [2,14,26,38,50] refer to layer inputs by default
// (llama.cpp's target_feature_tap defaults to "layer_input"). A layer's input
// is the residual output of its predecessor, hence these output tap ids.
inline constexpr uint32_t kCaptureLayerCount = 5;
inline constexpr uint32_t kCaptureLayers[kCaptureLayerCount] = {1u, 13u, 25u, 37u, 49u};

// Experimental lossy routing: comma-separated layer indices to skip entirely.
// A skipped transformer block passes its residual stream through unchanged.
inline bool approx_layer_skipped(uint32_t il) {
    const char* spec = std::getenv("LUONNOTAR_SKIP_LAYERS");
    if (!spec || !*spec) return false;
    const char* p = spec;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == ';') ++p;
        if (!*p) break;
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 0 && (uint32_t)v == il) return true;
        p = end;
    }
    return false;
}

inline bool approx_ffn_skipped(uint32_t il) {
    const char* spec = std::getenv("LUONNOTAR_SKIP_FFN_LAYERS");
    if (!spec || !*spec) return false;
    const char* p = spec;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == ';') ++p;
        if (!*p) break;
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 0 && (uint32_t)v == il) return true;
        p = end;
    }
    return false;
}

struct Engine {
    LNFHeader header{};
    std::vector<LNFTensorEntry> entries;
    std::unordered_map<std::string, size_t> index;
    uint8_t* data = nullptr;
    size_t data_size = 0;
    uint32_t threads = 0;
    void* file_handle = nullptr;
    void* map_handle = nullptr;
    void* view_base = nullptr;
    uint32_t debug_rope = 1;   // 0=half-split pairs, 1=interleaved pairs (Muse Glimmer GGUF), 2=none
    uint32_t debug_gate = 0;   // 0=gate from normalized input, 1=from raw residual
    uint32_t debug_ffn = 0;    // 0=normal, 1=swap gate/up branches
    GpuBackend* gpu = nullptr;
    std::string gpu_desc;

    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool load(const std::filesystem::path& path, uint32_t threads_in, std::string& err);
    QuantTensor get_quant(const std::string& name) const;
    const float* get_f32(const std::string& name, uint64_t* count_out = nullptr) const;
    bool embedding_row(uint32_t token, std::vector<float>& out, std::string& err) const;
    std::string info_json() const;
};

struct Session {
    Engine* engine = nullptr;
    uint32_t ctx = 0;
    uint32_t n_past = 0;
    std::vector<uint32_t> tokens;
    // Hybrid KV cache:
    //   local (39 layers):  FP16 ring [layer][2 K/V][n_kv][min(ctx, swa)][head_dim]
    //   global (13 layers): INT4(g32) [global_idx][2 K/V][n_kv][ctx][80 byte entry]
    uint32_t ring = 0;
    uint32_t n_global_layers = 0;
    std::vector<uint16_t> local_kv;
    std::vector<uint8_t> global_kv;

    std::vector<float> hidden, residual, norm, q, k, v, gate, attn, tmp;
    std::vector<float> ffn_gate, ffn_up, ffn_act, ffn_down, logits;
    std::vector<float> cos_tab, sin_tab, inv_freq, head_tmp;
    std::vector<int8_t> qx;
    std::vector<int32_t> xsum;
    float act_scale = 1.0f;
    std::vector<uint32_t> sparse_global_positions;
    uint32_t sparse_global_tail_start = 0;
    bool sparse_global_active = false;

    uint64_t last_logits_count = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_decode_tokens = 0;
    double total_prompt_seconds = 0.0;
    double total_decode_seconds = 0.0;
    double last_eval_seconds = 0.0;

    bool init(Engine* e, uint32_t ctx_size, std::string& err);
    void reset();
    bool rewind(uint32_t keep);
    bool eval(const std::vector<uint32_t>& input, std::string& err);
    // Evaluate a mixed sequence. For positions where use_embedding[i] is
    // non-zero, embeddings[i * n_embd ..] replaces the token embedding lookup;
    // the normal initial weightless RMSNorm and all transformer layers follow.
    bool eval_mixed(const std::vector<uint32_t>& input, const float* embeddings,
                    const uint8_t* use_embedding, std::string& err);
    // Evaluate and also return the five tapped residual features for every token.
    // When all_logits is true, logits_all is filled with [input.size()][n_vocab].
    bool eval_capture(const std::vector<uint32_t>& input, bool all_logits,
                      std::vector<float>& features, std::vector<float>* logits_all,
                      std::string& err, uint32_t feature_tail_count = 0);
    // Apply only the target lm_head (multiplier + softcap included) to an
    // already final-normalized hidden row; does not modify last_logits_count.
    bool lm_head_hidden(const std::vector<float>& hidden, std::vector<float>& out, std::string& err);
    // CPU W4A8 GEMM: x is [T][cols], y is [T][rows]. Weights are read once per
    // 16-token block, which is the fast path for prompt/verification batches.
    void linear_w4a8_batch(const QuantTensor& w, const float* x, uint32_t T, float* y);
    void linear_w4a8_batch_fast(const QuantTensor& w, const float* x, uint32_t T, float* y);
    std::string stats_json() const;

private:
    bool eval_one(uint32_t token, bool compute_logits, std::string& err,
                  std::vector<float>* capture = nullptr,
                  const float* embed_override = nullptr);
    bool eval_prefill_xmx(const std::vector<uint32_t>& input, std::string& err,
                          std::vector<float>* features = nullptr,
                          bool want_all_logits = false,
                          std::vector<float>* all_logits = nullptr,
                          const float* mixed_embeddings = nullptr,
                          const uint8_t* mixed_mask = nullptr,
                          uint32_t feature_tail_count = 0);
    void quantize_input(const float* x, uint32_t n);
    void linear_w4a8(const QuantTensor& w, const float* x, float* y);
    // Experimental sparse FFN down projection: compute only the listed
    // 256-wide input groups. CPU-only, for dynamic neuron-group selection.
    void linear_w4a8_groups(const QuantTensor& w, const float* x,
                            const uint32_t* gids, uint32_t ngid, float* y);
    void rmsnorm(const float* x, const float* weight, uint32_t n, float eps, float* y);
    void apply_rope(float* x, uint32_t n_heads, uint32_t head_dim);
    void apply_qknorm(float* x, uint32_t n_heads, const float* weight, uint32_t head_dim);
};

}  // namespace lnr
