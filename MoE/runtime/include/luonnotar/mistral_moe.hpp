#pragma once

#include "luonnotar/mistral_model.hpp"

#include <string>

namespace luonnotar::mistral {

// Self-written NemoChonk latent MoE for one token:
// sigmoid router, score-space bias, top-10 expert selection, normalized and
// scaled routing weights, MXFP4 routed experts (up -> clamp(0,16)^2 -> down),
// routed latent norm + latent_up, plus shared expert and additive combine.
// x is the normal FFN input; routed is the hc_moe_read + pre_exp_norm input.
struct MoeTrace {
    int selected[10] = {};
    float weights[10] = {};
    float shared_scale = 1.0f;
};

bool moe_forward(const Model& m, int il, const float* x, const float* routed,
                 float* out, std::string& err, MoeTrace* trace = nullptr);

// Multi-token MoE prefill entry. x and routed are [n_tokens][n_embd], out is
// [n_tokens][n_embd]. Each token is routed independently; the current
// implementation delegates to moe_forward in token order (exact semantics),
// leaving expert-bucket cross-token batching as the next performance step.
bool moe_forward_batch(const Model& m, int il, const float* x, const float* routed,
                       int n_tokens, float* out, std::string& err);

} // namespace luonnotar::mistral
