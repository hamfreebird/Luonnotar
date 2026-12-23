#pragma once

#include "luonnotar/mistral_model.hpp"

#include <string>
#include <vector>

namespace luonnotar::mistral {

// Per-layer recurrent state for the GDP mixer. The layout mirrors the
// semantics used by NemoChonk: conv_state[3][channels] (last 3 pre-conv qkv
// vectors), and state[head][d][d].
struct GdpState {
    std::vector<float> conv_state;
    std::vector<float> state;
    void reset(int channels, int h, int d);
};

struct GdpTrace {
    std::vector<float> qpart;
    std::vector<float> kpart;
    std::vector<float> vpart;
    std::vector<float> mixed;
    std::vector<float> qn;
    std::vector<float> kn;
    std::vector<float> beta;
    std::vector<float> g;
    std::vector<float> gdn_out;
};

// One-token, causal GDP step: q/k/v (and 3 Householder subvectors), causal
// depth-4 convolution with persistent state, L2-normalized q/k, beta decay,
// delta-net state update per head, gated output norm/projection. This is a
// direct self-written mathematical implementation, not a ggml graph call.
bool gdp_forward(const Model& m, int il, const float* x, GdpState& state,
                 float* out, std::string& err, GdpTrace* trace = nullptr);

// Multi-token GDP prefill step. Projections are batched over n_tokens (SYCL
// gemm_raw / CPU linear batch); the causal depth-4 conv and delta-net state
// recurrence are applied token by token in order so semantics are identical.
bool gdp_forward_batch(const Model& m, int il, const float* x, int n_tokens,
                       GdpState& state, float* out, std::string& err);

} // namespace luonnotar::mistral
