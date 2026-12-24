#pragma once

#include "luonnotar/qwen4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace luonnotar::qwen4 {

// Sequential (one token at a time) CPU reference session. It keeps the GDN
// conv/state and QSA K/V cache for every trunk layer. QSA is still dense for
// the first 2,051 tokens; the sparse indexer selection is implemented later.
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
        // QSA layers: [n_ctx][2 kv heads][256] each.
        std::vector<float> k_cache;
        std::vector<float> v_cache;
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
