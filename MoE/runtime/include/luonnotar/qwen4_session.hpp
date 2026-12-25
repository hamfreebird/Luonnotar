#pragma once

#include "luonnotar/qwen4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace luonnotar::qwen4 {

// Sequential (one token at a time) CPU reference session. It keeps the GDN
// conv/state, QSA K/V cache and QSA indexer raw/pooled keys for every trunk
// layer. The QSA indexer selects the top 512 pooled 4-token blocks (plus the
// incomplete tail) once the context exceeds 2,051 tokens.
class Session {
public:
    Session() = default;
    bool init(const Model& model, int n_ctx, std::string& err);
    bool forward(int token, float* logits, std::string& err);

    int n_past() const { return n_past_; }
    int n_ctx() const { return n_ctx_; }
    const std::vector<int>& tokens() const { return tokens_; }

private:
    struct LayerState {
        // GDN layers: 3 rows x 8192 conv channels, and 32 heads x 128 x 128.
        std::vector<float> conv_state;
        std::vector<float> ssm_state;
        // Optional device-resident states used by the fused SYCL GDN path.
        void* dev_conv_state = nullptr;
        void* dev_ssm_state = nullptr;
        // QSA layers: [n_ctx][2 kv heads][256] each.
        std::vector<float> k_cache;
        std::vector<float> v_cache;
        // Optional device caches used by the fused short-context QSA path.
        void* dev_k_cache = nullptr;
        void* dev_v_cache = nullptr;
        // QSA indexer: raw k per token [n_ctx][128] and pooled k per
        // complete 4-token block [ceil(n_ctx/4)][128].
        std::vector<float> idx_raw_cache;
        std::vector<float> idx_pool_cache;
    };

    const Model* model_ = nullptr;
    int n_ctx_ = 0;
    int n_past_ = 0;
    std::vector<int> tokens_;
    std::vector<LayerState> state_;
    std::vector<float> ple_conv_state_;  // 9 x 8192, chronological
    std::vector<float> ple_conv_weight_; // 8192 x 4, F16 decoded once
};

}  // namespace luonnotar::qwen4
