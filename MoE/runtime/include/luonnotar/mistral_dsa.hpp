#pragma once

#include "luonnotar/mistral_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace luonnotar::mistral {

// Persistent DSA caches for one layer. Rows are 256 floats for K/V and 128
// floats for the lightning-indexer keys. The current token is appended before
// attention, matching the reference graph.
struct DsaState {
    std::vector<float> k_cache;
    std::vector<float> v_cache;
    std::vector<float> indexer_keys;
    int n_kv = 0;
    void reset() { k_cache.clear(); v_cache.clear(); indexer_keys.clear(); n_kv = 0; }
};

struct DsaTrace {
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> indexer_k;
    std::vector<int> selected;
    std::vector<float> attn_out;
};

// Self-written DSA one-token path: q 4096, shared K/V 256, KV cache append,
// indexer key LayerNorm + 128-d cache, causal/top-2048 mask, 16 heads of
// scaled dot-product attention, then output projection wo.
bool dsa_forward(const Model& m, int il, const float* x, DsaState& state,
                 float* out, std::string& err, DsaTrace* trace = nullptr,
                 int topk_override = 0);

// Multi-token DSA prefill step: q/k/v/indexer_k/wo projections are batched;
// cache append, top-2048 indexer selection and causal attention are applied
// token by token in order so the persistent DSA state semantics are identical.
bool dsa_forward_batch(const Model& m, int il, const float* x, int n_tokens,
                       DsaState& state, float* out, std::string& err, int topk_override = 0);

} // namespace luonnotar::mistral
