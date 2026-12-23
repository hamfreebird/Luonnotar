#include "luonnotar/mistral_dsa.hpp"

#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdlib>

#ifdef LUONNOTAR_USE_SYCL
#include "luonnotar/sycl_gemv.hpp"
#endif

namespace luonnotar::mistral {
namespace {

void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* y) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) { const double z = x[i] - mean; var += z * z; }
    var /= n;
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int i = 0; i < n; ++i) y[i] = static_cast<float>((x[i] - mean) * inv * w[i] + b[i]);
}

} // namespace

bool dsa_forward(const Model& m, int il, const float* x, DsaState& state,
                 float* out, std::string& err, DsaTrace* trace, int topk_override) {
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || m.hp.is_recurrent[il]) {
        err = "dsa_forward: layer is not DSA"; return false;
    }
    const LayerTensors& l = m.layers[il];
    const int n_embd = m.hp.n_embd;
    const int n_head = m.hp.n_head;
    const int dim = m.hp.n_embd_head;
    const int kv_dim = dim;
    if (n_head != 16 || dim != 256) { err = "dsa_forward: unexpected geometry"; return false; }
    std::vector<float> q(static_cast<size_t>(n_head * dim));
    std::vector<float> k(static_cast<size_t>(kv_dim));
    std::vector<float> v(static_cast<size_t>(kv_dim));
    const int idx_dim = m.hp.indexer_head_size;
    const int idx_heads = m.hp.indexer_n_head;
    std::vector<float> ik(static_cast<size_t>(idx_dim));
#ifdef LUONNOTAR_USE_SYCL
    {
        const sycl_backend::SliceDesc slices[] = {
            {l.wq->type_id, m.ptr(*l.wq), n_head * dim, n_embd, x},
            {l.wk->type_id, m.ptr(*l.wk), kv_dim, n_embd, x},
            {l.wv->type_id, m.ptr(*l.wv), kv_dim, n_embd, x},
            {l.indexer_k_proj->type_id, m.ptr(*l.indexer_k_proj), idx_dim, n_embd, x},
        };
        std::vector<float> proj(static_cast<size_t>(n_head * dim + kv_dim * 2 + idx_dim));
        if (!sycl_backend::gemv_slices(slices, 4, proj.data(), err)) return false;
        size_t off = 0;
        auto take = [&](std::vector<float>& dst) { std::copy(proj.begin() + off, proj.begin() + off + dst.size(), dst.begin()); off += dst.size(); };
        take(q); take(k); take(v); take(ik);
    }
#else
    if (!linear_mapped(m, *l.wq, x, q.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.wk, x, k.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.wv, x, v.data(), 1, err)) return false;
    if (!linear_mapped(m, *l.indexer_k_proj, x, ik.data(), 1, err)) return false;
#endif

    // Indexer key: linear -> standard LayerNorm -> persistent 128-d cache.
    std::vector<float> knw(static_cast<size_t>(idx_dim)), knb(static_cast<size_t>(idx_dim));
    if (!vector_f32(m, *l.indexer_k_norm, knw.data(), idx_dim, err) ||
        !vector_f32(m, *l.indexer_k_norm_b, knb.data(), idx_dim, err)) return false;
    std::vector<float> ikn(static_cast<size_t>(idx_dim));
    layer_norm(ik.data(), knw.data(), knb.data(), idx_dim, m.hp.f_norm_eps, ikn.data());

    state.k_cache.insert(state.k_cache.end(), k.begin(), k.end());
    state.v_cache.insert(state.v_cache.end(), v.begin(), v.end());
    state.indexer_keys.insert(state.indexer_keys.end(), ikn.begin(), ikn.end());
    state.n_kv += 1;
    if (state.n_kv != static_cast<int>(state.k_cache.size() / kv_dim) ||
        static_cast<int>(state.indexer_keys.size() / idx_dim) != state.n_kv) {
        err = "dsa_forward: cache size mismatch"; return false;
    }

    std::vector<int> allowed(static_cast<size_t>(state.n_kv));
    std::iota(allowed.begin(), allowed.end(), 0);
    const int topk = topk_override > 0 ? topk_override : m.hp.indexer_top_k;
    if (state.n_kv > topk) {
        std::vector<float> qn(static_cast<size_t>(n_embd));
        std::vector<float> qnw(static_cast<size_t>(n_embd)), qnb(static_cast<size_t>(n_embd));
        if (!vector_f32(m, *l.indexer_q_norm, qnw.data(), n_embd, err) ||
            !vector_f32(m, *l.indexer_q_norm_b, qnb.data(), n_embd, err)) return false;
        layer_norm(x, qnw.data(), qnb.data(), n_embd, m.hp.f_norm_eps, qn.data());
        std::vector<float> iq(static_cast<size_t>(idx_dim * idx_heads));
        if (!linear_mapped(m, *l.indexer_q_proj, qn.data(), iq.data(), 1, err)) return false;
        std::vector<float> iw(static_cast<size_t>(idx_heads));
        if (!linear_mapped(m, *l.indexer_proj, x, iw.data(), 1, err)) return false;
        const float wscale = 1.0f / std::sqrt(static_cast<float>(idx_dim * idx_heads));
        for (float& z : iw) z *= wscale;
        std::vector<std::pair<float, int>> scores;
        scores.reserve(static_cast<size_t>(state.n_kv));
        const int K = topk;
        for (int j = 0; j < state.n_kv; ++j) {
            const float* kj = state.indexer_keys.data() + static_cast<size_t>(j) * idx_dim;
            double s = 0.0;
            for (int hd = 0; hd < idx_heads; ++hd) {
                double dot = 0.0;
                for (int d = 0; d < idx_dim; ++d) {
                    dot += static_cast<double>(iq[static_cast<size_t>(hd * idx_dim + d)]) * kj[d];
                }
                s += static_cast<double>(std::max(0.0f, static_cast<float>(dot))) * iw[static_cast<size_t>(hd)];
            }
            scores.emplace_back(static_cast<float>(s), j);
        }
        std::partial_sort(scores.begin(), scores.begin() + K, scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        allowed.resize(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j) allowed[static_cast<size_t>(j)] = scores[static_cast<size_t>(j)].second;
        if (trace) {
            trace->selected.resize(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) trace->selected[static_cast<size_t>(j)] = scores[static_cast<size_t>(j)].second;
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    std::vector<float> attn(static_cast<size_t>(n_head * dim));
    std::vector<float> probs(static_cast<size_t>(n_head) * allowed.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(static_cast<int>(allowed.size()) >= 256)
#endif
    for (int hd = 0; hd < n_head; ++hd) {
        float* ph = probs.data() + static_cast<size_t>(hd) * allowed.size();
        const float* qh = q.data() + static_cast<size_t>(hd * dim);
        float maxs = -1e30f;
        for (size_t ai = 0; ai < allowed.size(); ++ai) {
            const int j = allowed[ai];
            const float* kj = state.k_cache.data() + static_cast<size_t>(j) * kv_dim;
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) dot += static_cast<double>(qh[d]) * kj[d];
            const float s = static_cast<float>(dot) * scale;
            ph[ai] = s;
            if (s > maxs) maxs = s;
        }
        double sum = 0.0;
        for (size_t ai = 0; ai < allowed.size(); ++ai) { ph[ai] = std::exp(ph[ai] - maxs); sum += ph[ai]; }
        float* ah = attn.data() + static_cast<size_t>(hd * dim);
        for (size_t ai = 0; ai < allowed.size(); ++ai) {
            const int j = allowed[ai];
            const float w = static_cast<float>(ph[ai] / sum);
            const float* vj = state.v_cache.data() + static_cast<size_t>(j) * kv_dim;
            for (int d = 0; d < dim; ++d) ah[d] += w * vj[d];
        }
    }
    if (!linear_mapped(m, *l.wo, attn.data(), out, 1, err)) return false;
    if (trace) {
        trace->q = q; trace->k = k; trace->v = v; trace->indexer_k = ikn; trace->attn_out = attn;
    }
    return true;
}

bool dsa_forward_batch(const Model& m, int il, const float* x, int n_tokens,
                       DsaState& state, float* out, std::string& err, int topk_override) {
    if (il < 0 || il >= static_cast<int>(m.layers.size()) || m.hp.is_recurrent[il] || n_tokens <= 0) {
        err = "dsa_forward_batch: layer is not DSA"; return false;
    }
    const LayerTensors& l = m.layers[il];
    const int n_embd = m.hp.n_embd, n_head = m.hp.n_head, dim = m.hp.n_embd_head, kv_dim = dim;
    if (n_head != 16 || dim != 256) { err = "dsa_forward_batch: unexpected geometry"; return false; }
    const int idx_dim = m.hp.indexer_head_size, idx_heads = m.hp.indexer_n_head;
    const size_t nt = static_cast<size_t>(n_tokens);
    std::vector<float> qall(nt * static_cast<size_t>(n_head * dim));
    std::vector<float> kall(nt * static_cast<size_t>(kv_dim));
    std::vector<float> vall(nt * static_cast<size_t>(kv_dim));
    std::vector<float> ikall(nt * static_cast<size_t>(idx_dim));
    if (!linear_mapped(m, *l.wq, x, qall.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.wk, x, kall.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.wv, x, vall.data(), n_tokens, err)) return false;
    if (!linear_mapped(m, *l.indexer_k_proj, x, ikall.data(), n_tokens, err)) return false;
    std::vector<float> knw(static_cast<size_t>(idx_dim)), knb(static_cast<size_t>(idx_dim));
    if (!vector_f32(m, *l.indexer_k_norm, knw.data(), idx_dim, err) ||
        !vector_f32(m, *l.indexer_k_norm_b, knb.data(), idx_dim, err)) return false;
    std::vector<float> attn_all(nt * static_cast<size_t>(n_head * dim));
    std::vector<float> ikn(static_cast<size_t>(idx_dim));
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const int topk = topk_override > 0 ? topk_override : m.hp.indexer_top_k;
    std::vector<float> qn_all, iq_all, iw_all;
    const bool need_indexer = state.n_kv + n_tokens > topk;
    if (need_indexer) {
        std::vector<float> qnw(static_cast<size_t>(n_embd)), qnb(static_cast<size_t>(n_embd));
        if (!vector_f32(m, *l.indexer_q_norm, qnw.data(), n_embd, err) ||
            !vector_f32(m, *l.indexer_q_norm_b, qnb.data(), n_embd, err)) return false;
        qn_all.resize(nt * static_cast<size_t>(n_embd));
        for (size_t t = 0; t < nt; ++t) {
            layer_norm(x + t * static_cast<size_t>(n_embd), qnw.data(), qnb.data(), n_embd,
                       m.hp.f_norm_eps, qn_all.data() + t * static_cast<size_t>(n_embd));
        }
        iq_all.resize(nt * static_cast<size_t>(idx_dim * idx_heads));
        if (!linear_mapped(m, *l.indexer_q_proj, qn_all.data(), iq_all.data(), n_tokens, err)) return false;
        iw_all.resize(nt * static_cast<size_t>(idx_heads));
        if (!linear_mapped(m, *l.indexer_proj, x, iw_all.data(), n_tokens, err)) return false;
        const float wscale = 1.0f / std::sqrt(static_cast<float>(idx_dim * idx_heads));
        for (float& z : iw_all) z *= wscale;
    }
    std::vector<int> allowed;
    std::vector<float> probs;
    std::vector<std::pair<float, int>> scores;
    for (size_t t = 0; t < nt; ++t) {
        const float* q = qall.data() + t * static_cast<size_t>(n_head * dim);
        const float* k = kall.data() + t * static_cast<size_t>(kv_dim);
        const float* v = vall.data() + t * static_cast<size_t>(kv_dim);
        const float* xt = x + t * static_cast<size_t>(n_embd);
        layer_norm(ikall.data() + t * static_cast<size_t>(idx_dim), knw.data(), knb.data(), idx_dim, m.hp.f_norm_eps, ikn.data());
        state.k_cache.insert(state.k_cache.end(), k, k + kv_dim);
        state.v_cache.insert(state.v_cache.end(), v, v + kv_dim);
        state.indexer_keys.insert(state.indexer_keys.end(), ikn.begin(), ikn.end());
        state.n_kv += 1;
        if (state.n_kv != static_cast<int>(state.k_cache.size() / kv_dim) ||
            static_cast<int>(state.indexer_keys.size() / idx_dim) != state.n_kv) {
            err = "dsa_forward_batch: cache size mismatch"; return false;
        }
        allowed.resize(static_cast<size_t>(state.n_kv));
        std::iota(allowed.begin(), allowed.end(), 0);
        if (state.n_kv > topk) {
            const float* iqt = iq_all.data() + t * static_cast<size_t>(idx_dim * idx_heads);
            const float* iwt = iw_all.data() + t * static_cast<size_t>(idx_heads);
            scores.resize(static_cast<size_t>(state.n_kv));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(state.n_kv >= 4096)
#endif
            for (int j = 0; j < state.n_kv; ++j) {
                const float* kj = state.indexer_keys.data() + static_cast<size_t>(j) * idx_dim;
                double s = 0.0;
                for (int hd = 0; hd < idx_heads; ++hd) {
                    double dot = 0.0;
                    for (int d = 0; d < idx_dim; ++d) dot += static_cast<double>(iqt[static_cast<size_t>(hd * idx_dim + d)]) * kj[d];
                    s += static_cast<double>(std::max(0.0f, static_cast<float>(dot))) * iwt[static_cast<size_t>(hd)];
                }
                scores[static_cast<size_t>(j)] = {static_cast<float>(s), j};
            }
            const auto score_cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
            int nth_threshold = 4096;
            if (const char* e = std::getenv("LUONNOTAR_DSA_NTH")) {
                const int v = std::atoi(e);
                if (v > 0) nth_threshold = v;
            }
            if (state.n_kv >= nth_threshold) {
                // For very long histories nth_element is O(n) selection instead
                // of partial_sort O(n log k); then sort only the selected K.
                std::nth_element(scores.begin(), scores.begin() + topk, scores.end(), score_cmp);
                std::sort(scores.begin(), scores.begin() + topk, score_cmp);
            } else {
                std::partial_sort(scores.begin(), scores.begin() + topk, scores.end(), score_cmp);
            }
            allowed.resize(static_cast<size_t>(topk));
            for (int j = 0; j < topk; ++j) allowed[static_cast<size_t>(j)] = scores[static_cast<size_t>(j)].second;
        }
        float* ahall = attn_all.data() + t * static_cast<size_t>(n_head * dim);
        probs.resize(static_cast<size_t>(n_head) * allowed.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(static_cast<int>(allowed.size()) >= 256)
#endif
        for (int hd = 0; hd < n_head; ++hd) {
            float* ph = probs.data() + static_cast<size_t>(hd) * allowed.size();
            const float* qh = q + static_cast<size_t>(hd * dim);
            float maxs = -1e30f;
            for (size_t ai = 0; ai < allowed.size(); ++ai) {
                const int j = allowed[ai];
                const float* kj = state.k_cache.data() + static_cast<size_t>(j) * kv_dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += static_cast<double>(qh[d]) * kj[d];
                const float s = static_cast<float>(dot) * scale;
                ph[ai] = s; if (s > maxs) maxs = s;
            }
            double sum = 0.0;
            for (size_t ai = 0; ai < allowed.size(); ++ai) { ph[ai] = std::exp(ph[ai] - maxs); sum += ph[ai]; }
            float* ah = ahall + static_cast<size_t>(hd * dim);
            for (size_t ai = 0; ai < allowed.size(); ++ai) {
                const int j = allowed[ai];
                const float w = static_cast<float>(ph[ai] / sum);
                const float* vj = state.v_cache.data() + static_cast<size_t>(j) * kv_dim;
                for (int d = 0; d < dim; ++d) ah[d] += w * vj[d];
            }
        }
    }
    if (!linear_mapped(m, *l.wo, attn_all.data(), out, n_tokens, err)) return false;
    return true;
}

} // namespace luonnotar::mistral
