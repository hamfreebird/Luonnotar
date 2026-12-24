#include "luonnotar/mistral_moe.hpp"

#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_frontend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif

namespace luonnotar::mistral {

namespace {
// Large scratch arrays are fully written before every read. std::vector
// value-initializes them (zero-fills ~100 MB per chunk); this only allocates.
struct UninitF32 {
    std::unique_ptr<float[]> p;
    explicit UninitF32(size_t n) : p(new float[n]) {}
    float* data() { return p.get(); }
    const float* data() const { return p.get(); }
};
} // namespace

bool moe_forward(const Model& m, int il, const float* x, const float* routed,
                 float* out, std::string& err, MoeTrace* trace) {
    if (il < 0 || il >= static_cast<int>(m.layers.size())) { err = "moe_forward: bad layer"; return false; }
    const LayerTensors& l = m.layers[il];
    if (!l.is_moe) { err = "moe_forward: layer is not MoE"; return false; }
    const int n_embd = m.hp.n_embd;
    const int n_exp = m.hp.n_expert;
    const int k = m.hp.n_expert_used;
    const int latent_dim = m.hp.n_latent;
    const int ff_exp = static_cast<int>(l.ffn_up_exps->dims[1]);
    const int vocab_ff = m.hp.n_ff_exp[il];
    (void)ff_exp; (void)vocab_ff;
    constexpr int TOPK = 10;
    if (k != TOPK) { err = "moe_forward: expected top-10"; return false; }

    std::vector<float> gate_w(static_cast<size_t>(n_embd * n_exp));
    if (!vector_f32(m, *l.ffn_gate_inp, gate_w.data(), n_embd * n_exp, err)) return false;
    std::vector<float> bias(static_cast<size_t>(n_exp));
    if (!vector_f32(m, *l.ffn_exp_probs_b, bias.data(), n_exp, err)) return false;
    std::vector<float> logits(static_cast<size_t>(n_exp));
    for (int e = 0; e < n_exp; ++e) {
        const float* row = gate_w.data() + static_cast<size_t>(e) * n_embd;
        double acc = 0;
        for (int i = 0; i < n_embd; ++i) acc += static_cast<double>(row[i]) * routed[i];
        const float logit = static_cast<float>(acc);
        const float p = 1.0f / (1.0f + std::exp(-logit));
        logits[static_cast<size_t>(e)] = p;
    }
    std::vector<int> ids(static_cast<size_t>(n_exp));
    for (int e = 0; e < n_exp; ++e) ids[static_cast<size_t>(e)] = e;
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        const float sa = logits[static_cast<size_t>(a)] + bias[static_cast<size_t>(a)];
        const float sb = logits[static_cast<size_t>(b)] + bias[static_cast<size_t>(b)];
        return sa > sb;
    });
    std::vector<int> sel(TOPK);
    std::vector<float> weights(TOPK);
    float sum = 0.0f;
    for (int j = 0; j < TOPK; ++j) {
        sel[static_cast<size_t>(j)] = ids[static_cast<size_t>(j)];
        weights[static_cast<size_t>(j)] = logits[static_cast<size_t>(sel[static_cast<size_t>(j)])];
        sum += weights[static_cast<size_t>(j)];
    }
    const float denom = std::max(sum, 6.103515625e-5f);
    for (int j = 0; j < TOPK; ++j) weights[static_cast<size_t>(j)] *= m.hp.expert_weights_scale / denom;
    if (trace) {
        for (int j = 0; j < TOPK; ++j) { trace->selected[j] = sel[static_cast<size_t>(j)]; trace->weights[j] = weights[static_cast<size_t>(j)]; }
    }

    std::vector<float> latent(static_cast<size_t>(latent_dim));
    if (!linear_mapped(m, *l.ffn_latent_down, routed, latent.data(), 1, err)) return false;
    std::vector<float> agg(static_cast<size_t>(latent_dim), 0.0f);
#ifdef LUONNOTAR_USE_SYCL
    {
        const auto& ex = m.experts[static_cast<size_t>(il)];
        std::vector<const uint8_t*> up_ptrs(TOPK), down_ptrs(TOPK);
        const uint8_t* pu = m.ptr(*ex.up);
        const uint8_t* pd = m.ptr(*ex.down);
        if (!pu || !pd) { err = "moe_forward: expert not mapped"; return false; }
        for (int j = 0; j < TOPK; ++j) {
            const size_t e = static_cast<size_t>(sel[static_cast<size_t>(j)]);
            up_ptrs[static_cast<size_t>(j)] = pu + e * ex.up_bytes_per_expert;
            down_ptrs[static_cast<size_t>(j)] = pd + e * ex.down_bytes_per_expert;
        }
        std::vector<float> up_all(static_cast<size_t>(TOPK * ff_exp));
        std::vector<float> act_all(static_cast<size_t>(TOPK * ff_exp));
        std::vector<float> down_all(static_cast<size_t>(TOPK * latent_dim));
        const bool cpu_experts = std::getenv("LUONNOTAR_EXPERT_CPU") != nullptr;
        if (cpu_experts) {
            // Optional CPU AVX2/FMA W4A8 path for cold experts: avoids
            // uploading the changing expert working set over PCIe.
            for (int j = 0; j < TOPK; ++j) {
                if (!linalg::mxfp4_gemv_avx2(up_ptrs[static_cast<size_t>(j)], ff_exp, latent_dim,
                                               latent.data(), up_all.data() + static_cast<size_t>(j * ff_exp))) {
                    err = "moe_forward: CPU MXFP4 up GEMV failed"; return false;
                }
            }
            linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), TOPK * ff_exp, 16.0f);
            for (int j = 0; j < TOPK; ++j) {
                if (!linalg::mxfp4_gemv_avx2(down_ptrs[static_cast<size_t>(j)], latent_dim, ff_exp,
                                               act_all.data() + static_cast<size_t>(j * ff_exp),
                                               down_all.data() + static_cast<size_t>(j * latent_dim))) {
                    err = "moe_forward: CPU MXFP4 down GEMV failed"; return false;
                }
            }
        } else {
            if (!sycl_backend::gemv_multi(39, TOPK, up_ptrs.data(), ff_exp, latent_dim,
                                          latent.data(), up_all.data(), err)) return false;
            linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), TOPK * ff_exp, 16.0f);
            if (!sycl_backend::gemv_multi(39, TOPK, down_ptrs.data(), latent_dim, ff_exp,
                                          act_all.data(), down_all.data(), err, true)) return false;
        }
        for (int j = 0; j < TOPK; ++j) {
            const float w = weights[static_cast<size_t>(j)];
            for (int d = 0; d < latent_dim; ++d) agg[static_cast<size_t>(d)] += w * down_all[static_cast<size_t>(j * latent_dim + d)];
        }
    }
#else
    std::vector<float> up(static_cast<size_t>(ff_exp));
    std::vector<float> act(static_cast<size_t>(ff_exp));
    std::vector<float> down(static_cast<size_t>(latent_dim));
    for (int j = 0; j < TOPK; ++j) {
        const int e = sel[static_cast<size_t>(j)];
        const auto& ex = m.experts[static_cast<size_t>(il)];
        const uint64_t up_off = static_cast<uint64_t>(e) * ex.up_bytes_per_expert;
        const uint64_t dn_off = static_cast<uint64_t>(e) * ex.down_bytes_per_expert;
        quant::Type tu, td;
        if (!linalg::type_from_gguf(ex.up->type_id, tu) || !linalg::type_from_gguf(ex.down->type_id, td)) {
            err = "moe_forward: unsupported expert type"; return false;
        }
        const uint8_t* pu = m.ptr(*ex.up);
        const uint8_t* pd = m.ptr(*ex.down);
        if (!pu || !pd) { err = "moe_forward: expert not mapped"; return false; }
        if (!linalg::linear_raw_f32(tu, pu + up_off, ff_exp, latent_dim, latent.data(), up.data(), 1, err)) return false;
        linalg::relu_square_clamped_f32(up.data(), act.data(), ff_exp, 16.0f);
        if (!linalg::linear_raw_f32(td, pd + dn_off, latent_dim, ff_exp, act.data(), down.data(), 1, err)) return false;
        const float w = weights[static_cast<size_t>(j)];
        for (int d = 0; d < latent_dim; ++d) agg[static_cast<size_t>(d)] += w * down[static_cast<size_t>(d)];
    }
#endif
    std::vector<float> rnorm(static_cast<size_t>(latent_dim));
    if (!vector_f32(m, *l.ffn_routed_norm, rnorm.data(), latent_dim, err)) return false;
    std::vector<float> normalized(static_cast<size_t>(latent_dim));
    linalg::rmsnorm_f32(agg.data(), rnorm.data(), latent_dim, m.hp.f_norm_rms_eps, normalized.data());
    std::vector<float> routed_out(static_cast<size_t>(n_embd));
    if (!linear_mapped(m, *l.ffn_latent_up, normalized.data(), routed_out.data(), 1, err)) return false;
    std::vector<float> sh_up(static_cast<size_t>(ff_exp));
    std::vector<float> sh_act(static_cast<size_t>(ff_exp));
    std::vector<float> shared(static_cast<size_t>(n_embd));
    if (!linear_mapped(m, *l.ffn_up_shexp, x, sh_up.data(), 1, err)) return false;
    linalg::relu_square_clamped_f32(sh_up.data(), sh_act.data(), ff_exp, 16.0f);
    if (!linear_mapped(m, *l.ffn_down_shexp, sh_act.data(), shared.data(), 1, err)) return false;
    for (int i = 0; i < n_embd; ++i) out[i] = shared[static_cast<size_t>(i)] + routed_out[static_cast<size_t>(i)];
    return true;
}

bool moe_forward_batch_legacy(const Model& m, int il, const float* x, const float* routed,
                       int n_tokens, float* out, std::string& err) {
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || n_tokens <= 0) {
        err = "moe_forward_batch: bad arguments"; return false;
    }
    const LayerTensors& l = m.layers[static_cast<size_t>(il)];
    if (!l.is_moe) { err = "moe_forward_batch: layer is not MoE"; return false; }
    const int n_embd = m.hp.n_embd, n_exp = m.hp.n_expert, k = m.hp.n_expert_used;
    const int latent_dim = m.hp.n_latent;
    const int ff_exp = static_cast<int>(l.ffn_up_exps->dims[1]);
    constexpr int TOPK = 10;
    if (k != TOPK) { err = "moe_forward_batch: expected top-10"; return false; }
    const size_t nt = static_cast<size_t>(n_tokens);
    std::vector<float> bias(static_cast<size_t>(n_exp));
    if (!vector_f32(m, *l.ffn_exp_probs_b, bias.data(), n_exp, err)) return false;

    // Batched router logits, routed latent-down and shared expert up/down.
    std::vector<float> gate_w(static_cast<size_t>(n_embd * n_exp));
    if (!vector_f32(m, *l.ffn_gate_inp, gate_w.data(), n_embd * n_exp, err)) return false;
    std::vector<float> logits_all(nt * static_cast<size_t>(n_exp));
    for (size_t t = 0; t < nt; ++t) {
        const float* rt = routed + t * static_cast<size_t>(n_embd);
        float* lt = logits_all.data() + t * static_cast<size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            const float* row = gate_w.data() + static_cast<size_t>(e) * n_embd;
            double acc = 0.0;
            for (int i = 0; i < n_embd; ++i) acc += static_cast<double>(row[i]) * rt[i];
            lt[e] = 1.0f / (1.0f + std::exp(-static_cast<float>(acc)));
        }
    }
    std::vector<float> latent_all(nt * static_cast<size_t>(latent_dim));
    if (!linear_mapped(m, *l.ffn_latent_down, routed, latent_all.data(), n_tokens, err)) return false;
    std::vector<float> sh_up_all(nt * static_cast<size_t>(ff_exp));
    std::vector<float> sh_act_all(nt * static_cast<size_t>(ff_exp));
    if (!linear_mapped(m, *l.ffn_up_shexp, x, sh_up_all.data(), n_tokens, err)) return false;
    linalg::relu_square_clamped_f32(sh_up_all.data(), sh_act_all.data(), nt * static_cast<size_t>(ff_exp), 16.0f);
    if (!linear_mapped(m, *l.ffn_down_shexp, sh_act_all.data(), out, n_tokens, err)) return false;

    std::vector<float> rnorm(static_cast<size_t>(latent_dim));
    if (!vector_f32(m, *l.ffn_routed_norm, rnorm.data(), latent_dim, err)) return false;
    std::vector<float> normalized_all(nt * static_cast<size_t>(latent_dim));
    std::vector<int> ids(static_cast<size_t>(n_exp)), sel(TOPK);
    std::vector<float> weights(TOPK);
    for (size_t t = 0; t < nt; ++t) {
        const float* logits = logits_all.data() + t * static_cast<size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e) ids[static_cast<size_t>(e)] = e;
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            return logits[a] + bias[static_cast<size_t>(a)] > logits[b] + bias[static_cast<size_t>(b)];
        });
        float sum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            sel[static_cast<size_t>(j)] = ids[static_cast<size_t>(j)];
            weights[static_cast<size_t>(j)] = logits[sel[static_cast<size_t>(j)]];
            sum += weights[static_cast<size_t>(j)];
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int j = 0; j < TOPK; ++j) weights[static_cast<size_t>(j)] *= m.hp.expert_weights_scale / denom;
        const float* latent = latent_all.data() + t * static_cast<size_t>(latent_dim);
        std::vector<float> agg(static_cast<size_t>(latent_dim), 0.0f);
#ifdef LUONNOTAR_USE_SYCL
        const auto& ex = m.experts[static_cast<size_t>(il)];
        std::vector<const uint8_t*> up_ptrs(TOPK), down_ptrs(TOPK);
        const uint8_t* pu = m.ptr(*ex.up);
        const uint8_t* pd = m.ptr(*ex.down);
        if (!pu || !pd) { err = "moe_forward_batch: expert not mapped"; return false; }
        for (int j = 0; j < TOPK; ++j) {
            const size_t e = static_cast<size_t>(sel[static_cast<size_t>(j)]);
            up_ptrs[static_cast<size_t>(j)] = pu + e * ex.up_bytes_per_expert;
            down_ptrs[static_cast<size_t>(j)] = pd + e * ex.down_bytes_per_expert;
        }
        std::vector<float> up_all(static_cast<size_t>(TOPK * ff_exp));
        std::vector<float> act_all(static_cast<size_t>(TOPK * ff_exp));
        std::vector<float> down_all(static_cast<size_t>(TOPK * latent_dim));
        const bool cpu_experts = std::getenv("LUONNOTAR_EXPERT_CPU") != nullptr;
        if (cpu_experts) {
            for (int j = 0; j < TOPK; ++j) {
                if (!linalg::mxfp4_gemv_avx2(up_ptrs[static_cast<size_t>(j)], ff_exp, latent_dim,
                                               latent, up_all.data() + static_cast<size_t>(j * ff_exp))) return false;
            }
            linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), TOPK * ff_exp, 16.0f);
            for (int j = 0; j < TOPK; ++j) {
                if (!linalg::mxfp4_gemv_avx2(down_ptrs[static_cast<size_t>(j)], latent_dim, ff_exp,
                                               act_all.data() + static_cast<size_t>(j * ff_exp),
                                               down_all.data() + static_cast<size_t>(j * latent_dim))) return false;
            }
        } else {
            if (!sycl_backend::gemv_multi(39, TOPK, up_ptrs.data(), ff_exp, latent_dim,
                                          latent, up_all.data(), err)) return false;
            linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), TOPK * ff_exp, 16.0f);
            if (!sycl_backend::gemv_multi(39, TOPK, down_ptrs.data(), latent_dim, ff_exp,
                                          act_all.data(), down_all.data(), err, true)) return false;
        }
        for (int j = 0; j < TOPK; ++j) {
            const float w = weights[static_cast<size_t>(j)];
            for (int d = 0; d < latent_dim; ++d) agg[static_cast<size_t>(d)] += w * down_all[static_cast<size_t>(j * latent_dim + d)];
        }
#else
        (void)x;
        std::vector<float> up(static_cast<size_t>(ff_exp));
        std::vector<float> act(static_cast<size_t>(ff_exp));
        std::vector<float> down(static_cast<size_t>(latent_dim));
        for (int j = 0; j < TOPK; ++j) {
            const int e = sel[static_cast<size_t>(j)];
            const auto& ex = m.experts[static_cast<size_t>(il)];
            const uint64_t up_off = static_cast<uint64_t>(e) * ex.up_bytes_per_expert;
            const uint64_t dn_off = static_cast<uint64_t>(e) * ex.down_bytes_per_expert;
            quant::Type tu, td;
            if (!linalg::type_from_gguf(ex.up->type_id, tu) || !linalg::type_from_gguf(ex.down->type_id, td)) {
                err = "moe_forward_batch: unsupported expert type"; return false;
            }
            const uint8_t* pu = m.ptr(*ex.up);
            const uint8_t* pd = m.ptr(*ex.down);
            if (!pu || !pd) { err = "moe_forward_batch: expert not mapped"; return false; }
            if (!linalg::linear_raw_f32(tu, pu + up_off, ff_exp, latent_dim, latent, up.data(), 1, err)) return false;
            linalg::relu_square_clamped_f32(up.data(), act.data(), ff_exp, 16.0f);
            if (!linalg::linear_raw_f32(td, pd + dn_off, latent_dim, ff_exp, act.data(), down.data(), 1, err)) return false;
            const float w = weights[static_cast<size_t>(j)];
            for (int d = 0; d < latent_dim; ++d) agg[static_cast<size_t>(d)] += w * down[static_cast<size_t>(d)];
        }
#endif
        linalg::rmsnorm_f32(agg.data(), rnorm.data(), latent_dim, m.hp.f_norm_rms_eps,
                            normalized_all.data() + t * static_cast<size_t>(latent_dim));
    }
    std::vector<float> routed_out(nt * static_cast<size_t>(n_embd));
    if (!linear_mapped(m, *l.ffn_latent_up, normalized_all.data(), routed_out.data(), n_tokens, err)) return false;
    for (size_t i = 0; i < routed_out.size(); ++i) out[i] += routed_out[i];
    return true;
}

bool moe_forward_batch(const Model& m, int il, const float* x, const float* routed,
                       int n_tokens, float* out, std::string& err) {
#ifndef LUONNOTAR_USE_SYCL
    const int n = m.hp.n_embd;
    for (int t = 0; t < n_tokens; ++t) {
        if (!moe_forward(m, il, x + static_cast<size_t>(t) * n,
                         routed + static_cast<size_t>(t) * n,
                         out + static_cast<size_t>(t) * n, err)) return false;
    }
    return true;
#else
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || n_tokens <= 0) {
        err = "moe_forward_batch: bad arguments"; return false;
    }
    const LayerTensors& l = m.layers[static_cast<size_t>(il)];
    if (!l.is_moe) { err = "moe_forward_batch: layer is not MoE"; return false; }
    const int n_embd = m.hp.n_embd, n_exp = m.hp.n_expert, k = m.hp.n_expert_used;
    const int latent_dim = m.hp.n_latent;
    const int ff_exp = static_cast<int>(l.ffn_up_exps->dims[1]);
    constexpr int TOPK = 10;
    if (k != TOPK) { err = "moe_forward_batch: expected top-10"; return false; }
    const size_t nt = static_cast<size_t>(n_tokens);
    const size_t M = nt * TOPK;
    auto mt0 = std::chrono::steady_clock::now();
    auto msec = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::vector<float> bias(static_cast<size_t>(n_exp));
    if (!vector_f32(m, *l.ffn_exp_probs_b, bias.data(), n_exp, err)) return false;
    std::vector<float> gate_w(static_cast<size_t>(n_embd * n_exp));
    if (!vector_f32(m, *l.ffn_gate_inp, gate_w.data(), n_embd * n_exp, err)) return false;

    std::vector<float> logits_all(nt * static_cast<size_t>(n_exp));
    for (size_t t = 0; t < nt; ++t) {
        const float* rt = routed + t * static_cast<size_t>(n_embd);
        float* lt = logits_all.data() + t * static_cast<size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            const float* row = gate_w.data() + static_cast<size_t>(e) * n_embd;
            double acc = 0.0;
            for (int i = 0; i < n_embd; ++i) acc += static_cast<double>(row[i]) * rt[i];
            lt[e] = 1.0f / (1.0f + std::exp(-static_cast<float>(acc)));
        }
    }
    const double t_gate = msec(mt0, std::chrono::steady_clock::now());
    auto mp1 = std::chrono::steady_clock::now();
    std::vector<float> latent_all(nt * static_cast<size_t>(latent_dim));
    if (!linear_mapped(m, *l.ffn_latent_down, routed, latent_all.data(), n_tokens, err)) return false;
    std::vector<float> sh_up_all(nt * static_cast<size_t>(ff_exp));
    std::vector<float> sh_act_all(nt * static_cast<size_t>(ff_exp));
    if (!linear_mapped(m, *l.ffn_up_shexp, x, sh_up_all.data(), n_tokens, err)) return false;
    linalg::relu_square_clamped_f32(sh_up_all.data(), sh_act_all.data(), nt * static_cast<size_t>(ff_exp), 16.0f);
    if (!linear_mapped(m, *l.ffn_down_shexp, sh_act_all.data(), out, n_tokens, err)) return false;
    std::vector<float> rnorm(static_cast<size_t>(latent_dim));
    if (!vector_f32(m, *l.ffn_routed_norm, rnorm.data(), latent_dim, err)) return false;
    const double t_proj = msec(mp1, std::chrono::steady_clock::now());
    auto mp2 = std::chrono::steady_clock::now();

    std::vector<int> sel_all(M);
    std::vector<float> weights_all(M);
    for (size_t t = 0; t < nt; ++t) {
        const float* logits = logits_all.data() + t * static_cast<size_t>(n_exp);
        // Stable top-10 insertion: descending score, ties by ascending expert
        // id (same ordering as the previous stable_sort of all 512 ids).
        int top_idx[TOPK];
        float top_score[TOPK];
        int used = 0;
        for (int e = 0; e < n_exp; ++e) {
            const float sc = logits[e] + bias[static_cast<size_t>(e)];
            int pos = 0;
            while (pos < used) {
                if (sc > top_score[pos] || (sc == top_score[pos] && e < top_idx[pos])) break;
                ++pos;
            }
            if (pos < TOPK) {
                if (used < TOPK) ++used;
                for (int j = used - 1; j > pos; --j) {
                    top_idx[j] = top_idx[j - 1];
                    top_score[j] = top_score[j - 1];
                }
                top_idx[pos] = e;
                top_score[pos] = sc;
            }
        }
        float sum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            sel_all[t * TOPK + j] = top_idx[j];
            weights_all[t * TOPK + j] = logits[top_idx[j]];
            sum += weights_all[t * TOPK + j];
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int j = 0; j < TOPK; ++j) weights_all[t * TOPK + j] *= m.hp.expert_weights_scale / denom;
    }
    const auto& ex = m.experts[static_cast<size_t>(il)];
    const uint8_t* pu = m.ptr(*ex.up);
    const uint8_t* pd = m.ptr(*ex.down);
    if (!pu || !pd) { err = "moe_forward_batch: expert not mapped"; return false; }
    struct BucketAssign { int token; int expert; float weight; };
    std::vector<BucketAssign> packed(M);
    std::vector<int> exp_counts(static_cast<size_t>(n_exp), 0);
    for (size_t i = 0; i < M; ++i) ++exp_counts[static_cast<size_t>(sel_all[i])];
    std::vector<int> exp_pos(static_cast<size_t>(n_exp) + 1, 0);
    for (int e = 0; e < n_exp; ++e) exp_pos[static_cast<size_t>(e) + 1] = exp_pos[static_cast<size_t>(e)] + exp_counts[static_cast<size_t>(e)];
    {
        std::vector<int> cursor(exp_pos.begin(), exp_pos.end() - 1);
        for (size_t t = 0; t < nt; ++t) {
            for (int j = 0; j < TOPK; ++j) {
                const size_t i = t * TOPK + j;
                const int e = sel_all[i];
                const int at = cursor[static_cast<size_t>(e)]++;
                packed[static_cast<size_t>(at)] = {static_cast<int>(t), e, weights_all[i]};
            }
        }
    }
    std::vector<const uint8_t*> up_buckets, down_buckets;
    std::vector<int> starts, counts;
    for (int e = 0; e < n_exp; ++e) {
        if (exp_counts[static_cast<size_t>(e)] <= 0) continue;
        starts.push_back(exp_pos[static_cast<size_t>(e)]);
        counts.push_back(exp_counts[static_cast<size_t>(e)]);
        up_buckets.push_back(pu + static_cast<size_t>(e) * ex.up_bytes_per_expert);
        down_buckets.push_back(pd + static_cast<size_t>(e) * ex.down_bytes_per_expert);
    }
    UninitF32 x_packed(M * static_cast<size_t>(latent_dim));
    for (size_t i = 0; i < M; ++i) {
        const auto& a = packed[i];
        std::copy(latent_all.begin() + static_cast<size_t>(a.token) * latent_dim,
                  latent_all.begin() + (static_cast<size_t>(a.token) + 1) * latent_dim,
                  x_packed.data() + i * static_cast<size_t>(latent_dim));
    }
    UninitF32 up_all(M * static_cast<size_t>(ff_exp));
    UninitF32 act_all(M * static_cast<size_t>(ff_exp));
    UninitF32 down_all(M * static_cast<size_t>(latent_dim));
    const bool cpu_experts = std::getenv("LUONNOTAR_EXPERT_CPU") != nullptr;
    double t_relu = 0.0;
    double t_setup = 0.0;
    if (cpu_experts) {
        for (size_t b = 0; b < starts.size(); ++b) {
            for (int z = 0; z < counts[b]; ++z) {
                const size_t i = static_cast<size_t>(starts[b] + z);
                if (!linalg::mxfp4_gemv_avx2(up_buckets[b], ff_exp, latent_dim,
                                           x_packed.data() + i * static_cast<size_t>(latent_dim),
                                           up_all.data() + i * static_cast<size_t>(ff_exp))) return false;
            }
        }
        linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), M * static_cast<size_t>(ff_exp), 16.0f);
        for (size_t b = 0; b < starts.size(); ++b) {
            for (int z = 0; z < counts[b]; ++z) {
                const size_t i = static_cast<size_t>(starts[b] + z);
                if (!linalg::mxfp4_gemv_avx2(down_buckets[b], latent_dim, ff_exp,
                                           act_all.data() + i * static_cast<size_t>(ff_exp),
                                           down_all.data() + i * static_cast<size_t>(latent_dim))) return false;
            }
        }
    } else {
        // Launch the longest buckets first. The per-(bucket,row) workgroups
        // all finish independently, so putting the largest counts at the
        // front reduces tail under-utilization without changing any value
        // or accumulation order. x_packed is untouched: starts still point
        // to the same assignment slots.
        if (starts.size() > 1 && std::getenv("LUONNOTAR_NO_BUCKET_SORT") == nullptr) {
            std::vector<int> order(starts.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
            std::vector<int> s2(starts.size()), c2(counts.size());
            std::vector<const uint8_t*> u2(starts.size()), d2(starts.size());
            for (size_t i = 0; i < order.size(); ++i) {
                const size_t j = static_cast<size_t>(order[i]);
                s2[i] = starts[j]; c2[i] = counts[j];
                u2[i] = up_buckets[j]; d2[i] = down_buckets[j];
            }
            starts.swap(s2); counts.swap(c2);
            up_buckets.swap(u2); down_buckets.swap(d2);
        }
        t_setup = msec(mp2, std::chrono::steady_clock::now());
        const bool expert_tiled = std::getenv("LUONNOTAR_EXPERT_TILED") != nullptr;
        const bool expert_w4a8 = std::getenv("LUONNOTAR_EXPERT_W4A8") != nullptr;
        const bool expert_xmx = std::getenv("LUONNOTAR_EXPERT_XMX") != nullptr;
        const bool expert_xmx16 = std::getenv("LUONNOTAR_EXPERT_XMX16") != nullptr;
        const bool expert_full = std::getenv("LUONNOTAR_EXPERT_FULL_LAYER") != nullptr;
        if (expert_xmx16) {
            if (!sycl_backend::gemm_expert_buckets_xmx16(up_buckets.data(), starts.data(), counts.data(),
                                                         static_cast<int>(starts.size()), ff_exp, latent_dim,
                                                         x_packed.data(), up_all.data(), err)) return false;
        } else if (expert_xmx) {
            if (!sycl_backend::gemm_expert_buckets_xmx(up_buckets.data(), starts.data(), counts.data(),
                                                       static_cast<int>(starts.size()), ff_exp, latent_dim,
                                                       x_packed.data(), up_all.data(), err)) return false;
        } else if (expert_w4a8) {
            if (!sycl_backend::gemm_expert_buckets_w4a8(up_buckets.data(), starts.data(), counts.data(),
                                                        static_cast<int>(starts.size()), ff_exp, latent_dim,
                                                        x_packed.data(), up_all.data(), err)) return false;
        } else if (expert_tiled) {
            if (!sycl_backend::gemm_expert_buckets_tiled(up_buckets.data(), starts.data(), counts.data(),
                                                         static_cast<int>(starts.size()), ff_exp, latent_dim,
                                                         x_packed.data(), up_all.data(), err)) return false;
        } else if (!sycl_backend::gemm_expert_buckets(up_buckets.data(), starts.data(), counts.data(),
                                                      static_cast<int>(starts.size()), ff_exp, latent_dim,
                                                      x_packed.data(), up_all.data(), err,
                                                      expert_full ? pu : nullptr,
                                                      expert_full ? n_exp : 0)) return false;
        auto tr0 = std::chrono::steady_clock::now();
        linalg::relu_square_clamped_f32(up_all.data(), act_all.data(), M * static_cast<size_t>(ff_exp), 16.0f);
        t_relu = msec(tr0, std::chrono::steady_clock::now());
        if (expert_xmx16) {
            if (!sycl_backend::gemm_expert_buckets_xmx16(down_buckets.data(), starts.data(), counts.data(),
                                                         static_cast<int>(starts.size()), latent_dim, ff_exp,
                                                         act_all.data(), down_all.data(), err)) return false;
        } else if (expert_xmx) {
            if (!sycl_backend::gemm_expert_buckets_xmx(down_buckets.data(), starts.data(), counts.data(),
                                                       static_cast<int>(starts.size()), latent_dim, ff_exp,
                                                       act_all.data(), down_all.data(), err)) return false;
        } else if (expert_w4a8) {
            if (!sycl_backend::gemm_expert_buckets_w4a8(down_buckets.data(), starts.data(), counts.data(),
                                                        static_cast<int>(starts.size()), latent_dim, ff_exp,
                                                        act_all.data(), down_all.data(), err)) return false;
        } else if (expert_tiled) {
            if (!sycl_backend::gemm_expert_buckets_tiled(down_buckets.data(), starts.data(), counts.data(),
                                                         static_cast<int>(starts.size()), latent_dim, ff_exp,
                                                         act_all.data(), down_all.data(), err)) return false;
        } else if (!sycl_backend::gemm_expert_buckets(down_buckets.data(), starts.data(), counts.data(),
                                                      static_cast<int>(starts.size()), latent_dim, ff_exp,
                                                      act_all.data(), down_all.data(), err,
                                                      expert_full ? pd : nullptr,
                                                      expert_full ? n_exp : 0)) return false;
    }
    auto ta0 = std::chrono::steady_clock::now();
    std::vector<float> normalized_all(nt * static_cast<size_t>(latent_dim));
    std::vector<float> agg_all(nt * static_cast<size_t>(latent_dim), 0.0f);
    for (size_t i = 0; i < M; ++i) {
        const auto& a = packed[i];
        const float w = a.weight;
        const float* dn = down_all.data() + i * static_cast<size_t>(latent_dim);
        float* agg = agg_all.data() + static_cast<size_t>(a.token) * latent_dim;
        for (int d = 0; d < latent_dim; ++d) agg[d] += w * dn[d];
    }
    for (size_t t = 0; t < nt; ++t) {
        float* agg = agg_all.data() + t * static_cast<size_t>(latent_dim);
        linalg::rmsnorm_f32(agg, rnorm.data(), latent_dim, m.hp.f_norm_rms_eps,
                            normalized_all.data() + t * static_cast<size_t>(latent_dim));
    }
    const double t_agg = msec(ta0, std::chrono::steady_clock::now());
    const double t_expert = msec(mp2, std::chrono::steady_clock::now());
    auto mp3 = std::chrono::steady_clock::now();
    std::vector<float> routed_out(nt * static_cast<size_t>(n_embd));
    if (!linear_mapped(m, *l.ffn_latent_up, normalized_all.data(), routed_out.data(), n_tokens, err)) return false;
    for (size_t i = 0; i < routed_out.size(); ++i) out[i] += routed_out[i];
    if (std::getenv("LUONNOTAR_MOE_TRACE")) {
        std::fprintf(stderr, "moe_batch layer=%d N=%d gate=%.2f proj=%.2f expert=%.2f post=%.2f setup=%.2f relu=%.2f agg=%.2f ms\n",
                     il, n_tokens, t_gate, t_proj, t_expert, msec(mp3, std::chrono::steady_clock::now()), t_setup, t_relu, t_agg);
    }
    return true;
#endif
}

} // namespace luonnotar::mistral
