#include "luonnotar/mistral_session.hpp"

#include "luonnotar/linalg.hpp"
#include "luonnotar/mistral_frontend.hpp"
#include "luonnotar/mistral_moe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace luonnotar::mistral {

bool dense_ffn_forward(const Model& m, int il, const float* x, float* out, std::string& err) {
    if (il < 0 || il >= static_cast<int>(m.layers.size())) { err = "dense_ffn: bad layer"; return false; }
    const auto& l = m.layers[il];
    if (!l.ffn_up || !l.ffn_down) { err = "dense_ffn: layer is not dense FFN"; return false; }
    const int rows = static_cast<int>(l.ffn_up->dims[1]);
    std::vector<float> up(static_cast<size_t>(rows));
    std::vector<float> act(static_cast<size_t>(rows));
    if (!linear_mapped(m, *l.ffn_up, x, up.data(), 1, err)) return false;
    linalg::relu_square_clamped_f32(up.data(), act.data(), rows, 16.0f);
    if (!linear_mapped(m, *l.ffn_down, act.data(), out, 1, err)) return false;
    return true;
}

bool dense_ffn_forward_batch(const Model& m, int il, const float* x, int n_tokens, float* out, std::string& err) {
    if (il < 0 || il >= static_cast<int>(m.layers.size())) { err = "dense_ffn_batch: bad layer"; return false; }
    const auto& l = m.layers[il];
    if (!l.ffn_up || !l.ffn_down) { err = "dense_ffn_batch: layer is not dense FFN"; return false; }
    const int rows = static_cast<int>(l.ffn_up->dims[1]);
    const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows);
    std::vector<float> up(total), act(total);
    if (!linear_mapped(m, *l.ffn_up, x, up.data(), n_tokens, err)) return false;
    linalg::relu_square_clamped_f32(up.data(), act.data(), total, 16.0f);
    if (!linear_mapped(m, *l.ffn_down, act.data(), out, n_tokens, err)) return false;
    return true;
}

bool Session::init(const Model& model, std::string& err) {
    m_ = &model;
    if (m_->hp.n_layer_trunk != 40) { err = "Session: expected 40 trunk layers"; return false; }
    gdp_.assign(static_cast<size_t>(m_->hp.n_layer_all), {});
    dsa_.assign(static_cast<size_t>(m_->hp.n_layer_all), {});
    for (int il = 0; il < m_->hp.n_layer_all; ++il) {
        if (m_->hp.is_recurrent[il]) gdp_[static_cast<size_t>(il)].reset(16896, 24, 128);
        else dsa_[static_cast<size_t>(il)].reset();
    }
    streams_.assign(static_cast<size_t>(m_->hp.n_stream * m_->hp.n_embd), 0.0f);
    steps_ = 0;
    return true;
}

void Session::reset() {
    if (!m_) return;
    for (int il = 0; il < m_->hp.n_layer_all; ++il) {
        if (m_->hp.is_recurrent[il]) gdp_[static_cast<size_t>(il)].reset(16896, 24, 128);
        else dsa_[static_cast<size_t>(il)].reset();
    }
    std::fill(streams_.begin(), streams_.end(), 0.0f);
    steps_ = 0;
}

bool Session::forward_token(int token, std::string& err) {
    if (!m_) { err = "Session: not initialized"; return false; }
    const int n = m_->hp.n_embd;
    std::vector<float> emb(static_cast<size_t>(n));
    if (!embedding_row(*m_, token, emb.data(), err)) return false;
    for (int s = 0; s < m_->hp.n_stream; ++s) {
        for (int i = 0; i < n; ++i) streams_[static_cast<size_t>(i * m_->hp.n_stream + s)] = emb[static_cast<size_t>(i)];
    }
    std::vector<float> attn_in(static_cast<size_t>(n));
    std::vector<float> shortcut(static_cast<size_t>(n));
    std::vector<float> attn_out(static_cast<size_t>(n));
    std::vector<float> next_streams(static_cast<size_t>(m_->hp.n_stream * n));
    std::vector<float> ffn_in(static_cast<size_t>(n));
    std::vector<float> ffn_out(static_cast<size_t>(n));
    auto dump_vec = [&](const std::string& name, const std::vector<float>& v) {
        if (dump_dir_.empty()) return;
        std::ofstream f(dump_dir_ + "/" + name, std::ios::binary);
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    for (int il = 0; il < m_->hp.n_layer_trunk; ++il) {
        const auto& l = m_->layers[static_cast<size_t>(il)];
        if (!stream_read(*m_, *l.hc_attn_read, *l.attn_norm, streams_.data(), attn_in.data(), err)) return false;
        dump_vec("attn_norm-" + std::to_string(il), attn_in);
        const bool has_shortcut = l.hc_moe_read != nullptr;
        if (has_shortcut) {
            if (!stream_read(*m_, *l.hc_moe_read, *l.ffn_pre_exp_norm, streams_.data(), shortcut.data(), err)) return false;
        }
        if (m_->hp.is_recurrent[il]) {
            if (!gdp_forward(*m_, il, attn_in.data(), gdp_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
        } else {
            if (!dsa_forward(*m_, il, attn_in.data(), dsa_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
        }
        if (!stream_write(*m_, *l.hc_attn_mix, *l.hc_attn_write, streams_.data(), attn_out.data(), next_streams.data(), err)) return false;
        dump_vec("self_attn_vec-" + std::to_string(il), attn_out);
        streams_.swap(next_streams);
        if (!l.has_ffn) {
            if (!dump_dir_.empty()) {
                std::ofstream f(dump_dir_ + "/l_out-" + std::to_string(il), std::ios::binary);
                f.write(reinterpret_cast<const char*>(streams_.data()), static_cast<std::streamsize>(streams_.size() * sizeof(float)));
            }
            continue;
        }
        if (!stream_read(*m_, *l.hc_ffn_read, *l.ffn_norm, streams_.data(), ffn_in.data(), err)) return false;
        dump_vec("ffn_in-" + std::to_string(il), ffn_in);
        if (has_shortcut) {
            if (!moe_forward(*m_, il, ffn_in.data(), shortcut.data(), ffn_out.data(), err)) return false;
        } else {
            if (!dense_ffn_forward(*m_, il, ffn_in.data(), ffn_out.data(), err)) return false;
        }
        if (!stream_write(*m_, *l.hc_ffn_mix, *l.hc_ffn_write, streams_.data(), ffn_out.data(), next_streams.data(), err)) return false;
        dump_vec("self_ffn_vec-" + std::to_string(il), ffn_out);
        streams_.swap(next_streams);
        if (!dump_dir_.empty()) {
            std::ofstream f(dump_dir_ + "/l_out-" + std::to_string(il), std::ios::binary);
            f.write(reinterpret_cast<const char*>(streams_.data()), static_cast<std::streamsize>(streams_.size() * sizeof(float)));
        }
    }
    ++steps_;
    return true;
}

bool Session::forward_tokens(const std::vector<int>& tokens, std::string& err) {
    if (!m_) { err = "Session: not initialized"; return false; }
    if (tokens.empty()) return true;
    const int N = static_cast<int>(tokens.size());
    const int n = m_->hp.n_embd;
    const int ns = m_->hp.n_stream;
    const auto trace_t0 = std::chrono::steady_clock::now();
    double st_embed = 0, st_read = 0, st_attn = 0, st_write = 0, st_ffn = 0, st_moe = 0, st_dense = 0, st_gdp = 0, st_dsa = 0;
    auto tick = []() { return std::chrono::steady_clock::now(); };
    auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const size_t sstride = static_cast<size_t>(ns) * static_cast<size_t>(n);
    std::vector<float> streams_all(static_cast<size_t>(N) * sstride);
    std::vector<float> emb(static_cast<size_t>(n));
    auto ph0 = tick();
    for (int t = 0; t < N; ++t) {
        if (!embedding_row(*m_, tokens[static_cast<size_t>(t)], emb.data(), err)) return false;
        float* dst = streams_all.data() + static_cast<size_t>(t) * sstride;
        for (int s = 0; s < ns; ++s)
            for (int i = 0; i < n; ++i)
                dst[static_cast<size_t>(i * ns + s)] = emb[static_cast<size_t>(i)];
    }
    st_embed += secs(ph0, tick());
    const size_t vn = static_cast<size_t>(N) * n;
    const size_t vs = static_cast<size_t>(N) * sstride;
    std::vector<float> attn_in(vn), shortcut(vn), attn_out(vn), ffn_in(vn), ffn_out(vn), next_streams(vs);
    for (int il = 0; il < m_->hp.n_layer_trunk; ++il) {
        const auto& l = m_->layers[static_cast<size_t>(il)];
        auto p0 = tick();
        for (int t = 0; t < N; ++t) {
            if (!stream_read(*m_, *l.hc_attn_read, *l.attn_norm,
                             streams_all.data() + static_cast<size_t>(t) * sstride,
                             attn_in.data() + static_cast<size_t>(t) * n, err)) return false;
        }
        const bool has_shortcut = l.hc_moe_read != nullptr;
        if (has_shortcut) {
            for (int t = 0; t < N; ++t) {
                if (!stream_read(*m_, *l.hc_moe_read, *l.ffn_pre_exp_norm,
                                 streams_all.data() + static_cast<size_t>(t) * sstride,
                                 shortcut.data() + static_cast<size_t>(t) * n, err)) return false;
            }
        }
        st_read += secs(p0, tick());
        auto p1 = tick();
        if (m_->hp.is_recurrent[il]) {
            auto pg = tick();
            if (!gdp_forward_batch(*m_, il, attn_in.data(), N, gdp_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
            st_gdp += secs(pg, tick());
        } else {
            auto ps = tick();
            if (!dsa_forward_batch(*m_, il, attn_in.data(), N, dsa_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
            st_dsa += secs(ps, tick());
        }
        st_attn += secs(p1, tick());
        auto p2 = tick();
        for (int t = 0; t < N; ++t) {
            if (!stream_write(*m_, *l.hc_attn_mix, *l.hc_attn_write,
                              streams_all.data() + static_cast<size_t>(t) * sstride,
                              attn_out.data() + static_cast<size_t>(t) * n,
                              next_streams.data() + static_cast<size_t>(t) * sstride, err)) return false;
        }
        streams_all.swap(next_streams);
        st_write += secs(p2, tick());
        if (!l.has_ffn) continue;
        auto p3 = tick();
        for (int t = 0; t < N; ++t) {
            if (!stream_read(*m_, *l.hc_ffn_read, *l.ffn_norm,
                             streams_all.data() + static_cast<size_t>(t) * sstride,
                             ffn_in.data() + static_cast<size_t>(t) * n, err)) return false;
        }
        st_read += secs(p3, tick());
        auto p4 = tick();
        if (has_shortcut) {
            auto pm = tick();
            if (!moe_forward_batch(*m_, il, ffn_in.data(), shortcut.data(), N, ffn_out.data(), err)) return false;
            st_moe += secs(pm, tick());
        } else {
            auto pd = tick();
            if (!dense_ffn_forward_batch(*m_, il, ffn_in.data(), N, ffn_out.data(), err)) return false;
            st_dense += secs(pd, tick());
        }
        st_ffn += secs(p4, tick());
        auto p5 = tick();
        for (int t = 0; t < N; ++t) {
            if (!stream_write(*m_, *l.hc_ffn_mix, *l.hc_ffn_write,
                              streams_all.data() + static_cast<size_t>(t) * sstride,
                              ffn_out.data() + static_cast<size_t>(t) * n,
                              next_streams.data() + static_cast<size_t>(t) * sstride, err)) return false;
        }
        streams_all.swap(next_streams);
        st_write += secs(p5, tick());
    }
    std::copy(streams_all.begin() + static_cast<size_t>(N - 1) * sstride,
              streams_all.begin() + static_cast<size_t>(N) * sstride, streams_.begin());
    steps_ += N;
    if (std::getenv("LUONNOTAR_SESSION_TRACE")) {
        std::fprintf(stderr, "session_batch N=%d embed=%.2f read=%.2f attn=%.2f gdp=%.2f dsa=%.2f ffn=%.2f moe=%.2f dense=%.2f write=%.2f total=%.2f ms\n",
                     N, st_embed * 1000.0, st_read * 1000.0, st_attn * 1000.0, st_gdp * 1000.0, st_dsa * 1000.0, st_ffn * 1000.0,
                     st_moe * 1000.0, st_dense * 1000.0, st_write * 1000.0,
                     secs(trace_t0, tick()) * 1000.0);
    }
    return true;
}


bool Session::forward_tokens_layer_major(const std::vector<int>& tokens, int chunk, std::string& err) {
    if (!m_) { err = "Session: not initialized"; return false; }
    if (tokens.empty()) return true;
    if (chunk <= 0) chunk = 256;
    const int total = static_cast<int>(tokens.size());
    const auto lm_t0 = std::chrono::steady_clock::now();
    double lm_embed = 0, lm_read = 0, lm_attn = 0, lm_ffn = 0, lm_write = 0, lm_moe = 0, lm_dense = 0;
    double lm_gdp = 0, lm_dsa = 0;
    auto lm_tick = []() { return std::chrono::steady_clock::now(); };
    auto lm_secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    const int n = m_->hp.n_embd, ns = m_->hp.n_stream;
    const size_t sstride = static_cast<size_t>(ns) * static_cast<size_t>(n);
    std::vector<float> streams_all(static_cast<size_t>(total) * sstride);
    auto lm_e0 = lm_tick();
    std::vector<float> emb(static_cast<size_t>(n));
    for (int t = 0; t < total; ++t) {
        if (!embedding_row(*m_, tokens[static_cast<size_t>(t)], emb.data(), err)) return false;
        float* dst = streams_all.data() + static_cast<size_t>(t) * sstride;
        for (int s = 0; s < ns; ++s)
            for (int i = 0; i < n; ++i)
                dst[static_cast<size_t>(i * ns + s)] = emb[static_cast<size_t>(i)];
    }
    lm_embed += lm_secs(lm_e0, lm_tick());
    const size_t cn = static_cast<size_t>(chunk) * n;
    const size_t cs = static_cast<size_t>(chunk) * sstride;
    std::vector<float> attn_in(cn), shortcut(cn), attn_out(cn), ffn_in(cn), ffn_out(cn), next_streams(cs);

    // Optional decoupling of the FFN token batch from the attention chunk.
    // Attention/recurrent state is still advanced in chunk order, but the FFN
    // side (MoE routing and expert buckets) sees all tokens of a larger group.
    // Larger buckets amortize expert metadata and let token-tiled kernels use
    // more of their lanes. Per-token FFN math and the per-token accumulation
    // order over the 10 experts are unchanged.
    int moe_batch = 0;
    if (const char* mb = std::getenv("LUONNOTAR_MOE_BATCH")) {
        moe_batch = std::atoi(mb);
    }
    if (moe_batch > 0) {
        const size_t tn = static_cast<size_t>(total) * static_cast<size_t>(n);
        std::vector<float> ffn_in_all(tn), ffn_out_all(tn);
        std::vector<float> shortcut_all;
        const bool any_shortcut = m_->hp.n_layer_trunk > 0;
        if (any_shortcut) shortcut_all.resize(tn);
        const size_t gcap = static_cast<size_t>(std::min(moe_batch, total));
        std::vector<float> next_group(gcap * sstride);
        for (int il = 0; il < m_->hp.n_layer_trunk; ++il) {
            const auto& l = m_->layers[static_cast<size_t>(il)];
            const bool has_shortcut = l.hc_moe_read != nullptr;
            // Pass 1: all attention/GDP/DSA chunks in order, then save the
            // per-token FFN inputs and the pre-attention shortcut residual.
            for (int start = 0; start < total; start += chunk) {
                const int N = std::min(chunk, total - start);
                float* chunk_streams = streams_all.data() + static_cast<size_t>(start) * sstride;
                auto lm_p0 = lm_tick();
                for (int t = 0; t < N; ++t) {
                    if (!stream_read(*m_, *l.hc_attn_read, *l.attn_norm,
                                     chunk_streams + static_cast<size_t>(t) * sstride,
                                     attn_in.data() + static_cast<size_t>(t) * n, err)) return false;
                }
                if (has_shortcut) {
                    for (int t = 0; t < N; ++t) {
                        if (!stream_read(*m_, *l.hc_moe_read, *l.ffn_pre_exp_norm,
                                         chunk_streams + static_cast<size_t>(t) * sstride,
                                         shortcut.data() + static_cast<size_t>(t) * n, err)) return false;
                        std::copy(shortcut.begin() + static_cast<size_t>(t) * n,
                                  shortcut.begin() + static_cast<size_t>(t + 1) * n,
                                  shortcut_all.begin() + (static_cast<size_t>(start) + t) * n);
                    }
                }
                lm_read += lm_secs(lm_p0, lm_tick());
                auto lm_p1 = lm_tick();
                if (m_->hp.is_recurrent[il]) {
                    auto lm_g = lm_tick();
                    if (!gdp_forward_batch(*m_, il, attn_in.data(), N, gdp_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
                    lm_gdp += lm_secs(lm_g, lm_tick());
                } else {
                    auto lm_s = lm_tick();
                    if (!dsa_forward_batch(*m_, il, attn_in.data(), N, dsa_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
                    lm_dsa += lm_secs(lm_s, lm_tick());
                }
                lm_attn += lm_secs(lm_p1, lm_tick());
                auto lm_p2 = lm_tick();
                for (int t = 0; t < N; ++t) {
                    if (!stream_write(*m_, *l.hc_attn_mix, *l.hc_attn_write,
                                      chunk_streams + static_cast<size_t>(t) * sstride,
                                      attn_out.data() + static_cast<size_t>(t) * n,
                                      next_streams.data() + static_cast<size_t>(t) * sstride, err)) return false;
                }
                std::copy(next_streams.begin(), next_streams.begin() + static_cast<size_t>(N) * sstride, chunk_streams);
                lm_write += lm_secs(lm_p2, lm_tick());
                if (!l.has_ffn) continue;
                auto lm_p3 = lm_tick();
                for (int t = 0; t < N; ++t) {
                    if (!stream_read(*m_, *l.hc_ffn_read, *l.ffn_norm,
                                     chunk_streams + static_cast<size_t>(t) * sstride,
                                     ffn_in_all.data() + (static_cast<size_t>(start) + t) * n, err)) return false;
                }
                lm_read += lm_secs(lm_p3, lm_tick());
            }
            if (!l.has_ffn) continue;
            // Pass 2: one FFN invocation for a whole token group, so expert
            // buckets contain counts from the complete group.
            for (int start = 0; start < total; start += moe_batch) {
                const int N = std::min(moe_batch, total - start);
                auto lm_p4 = lm_tick();
                if (has_shortcut) {
                    auto lm_m = lm_tick();
                    if (!moe_forward_batch(*m_, il, ffn_in_all.data() + static_cast<size_t>(start) * n,
                                           shortcut_all.data() + static_cast<size_t>(start) * n, N,
                                           ffn_out_all.data() + static_cast<size_t>(start) * n, err)) return false;
                    lm_moe += lm_secs(lm_m, lm_tick());
                } else {
                    auto lm_d = lm_tick();
                    if (!dense_ffn_forward_batch(*m_, il, ffn_in_all.data() + static_cast<size_t>(start) * n, N,
                                                 ffn_out_all.data() + static_cast<size_t>(start) * n, err)) return false;
                    lm_dense += lm_secs(lm_d, lm_tick());
                }
                lm_ffn += lm_secs(lm_p4, lm_tick());
                auto lm_p5 = lm_tick();
                float* group_streams = streams_all.data() + static_cast<size_t>(start) * sstride;
                for (int t = 0; t < N; ++t) {
                    if (!stream_write(*m_, *l.hc_ffn_mix, *l.hc_ffn_write,
                                      group_streams + static_cast<size_t>(t) * sstride,
                                      ffn_out_all.data() + (static_cast<size_t>(start) + t) * n,
                                      next_group.data() + static_cast<size_t>(t) * sstride, err)) return false;
                }
                std::copy(next_group.begin(), next_group.begin() + static_cast<size_t>(N) * sstride, group_streams);
                lm_write += lm_secs(lm_p5, lm_tick());
            }
        }
        std::copy(streams_all.begin() + static_cast<size_t>(total - 1) * sstride,
                  streams_all.begin() + static_cast<size_t>(total) * sstride, streams_.begin());
        steps_ += total;
        if (std::getenv("LUONNOTAR_SESSION_TRACE")) {
            std::fprintf(stderr, "session_layer_major_grouped N=%d chunk=%d moe_batch=%d embed=%.2f read=%.2f attn=%.2f gdp=%.2f dsa=%.2f ffn=%.2f moe=%.2f dense=%.2f write=%.2f total=%.2f ms\n",
                         total, chunk, moe_batch, lm_embed * 1000.0, lm_read * 1000.0, lm_attn * 1000.0, lm_gdp * 1000.0, lm_dsa * 1000.0, lm_ffn * 1000.0,
                         lm_moe * 1000.0, lm_dense * 1000.0, lm_write * 1000.0,
                         lm_secs(lm_t0, lm_tick()) * 1000.0);
        }
        return true;
    }

    for (int il = 0; il < m_->hp.n_layer_trunk; ++il) {
        const auto& l = m_->layers[static_cast<size_t>(il)];
        const bool has_shortcut = l.hc_moe_read != nullptr;
        for (int start = 0; start < total; start += chunk) {
            const int N = std::min(chunk, total - start);
            float* chunk_streams = streams_all.data() + static_cast<size_t>(start) * sstride;
            auto lm_p0 = lm_tick();
            for (int t = 0; t < N; ++t) {
                if (!stream_read(*m_, *l.hc_attn_read, *l.attn_norm,
                                 chunk_streams + static_cast<size_t>(t) * sstride,
                                 attn_in.data() + static_cast<size_t>(t) * n, err)) return false;
            }
            if (has_shortcut) {
                for (int t = 0; t < N; ++t) {
                    if (!stream_read(*m_, *l.hc_moe_read, *l.ffn_pre_exp_norm,
                                     chunk_streams + static_cast<size_t>(t) * sstride,
                                     shortcut.data() + static_cast<size_t>(t) * n, err)) return false;
                }
            }
            lm_read += lm_secs(lm_p0, lm_tick());
            auto lm_p1 = lm_tick();
            if (m_->hp.is_recurrent[il]) {
                auto lm_g = lm_tick();
                if (!gdp_forward_batch(*m_, il, attn_in.data(), N, gdp_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
                lm_gdp += lm_secs(lm_g, lm_tick());
            } else {
                auto lm_s = lm_tick();
                if (!dsa_forward_batch(*m_, il, attn_in.data(), N, dsa_[static_cast<size_t>(il)], attn_out.data(), err)) return false;
                lm_dsa += lm_secs(lm_s, lm_tick());
            }
            lm_attn += lm_secs(lm_p1, lm_tick());
            auto lm_p2 = lm_tick();
            for (int t = 0; t < N; ++t) {
                if (!stream_write(*m_, *l.hc_attn_mix, *l.hc_attn_write,
                                  chunk_streams + static_cast<size_t>(t) * sstride,
                                  attn_out.data() + static_cast<size_t>(t) * n,
                                  next_streams.data() + static_cast<size_t>(t) * sstride, err)) return false;
            }
            std::copy(next_streams.begin(), next_streams.begin() + static_cast<size_t>(N) * sstride, chunk_streams);
            lm_write += lm_secs(lm_p2, lm_tick());
            if (!l.has_ffn) continue;
            auto lm_p3 = lm_tick();
            for (int t = 0; t < N; ++t) {
                if (!stream_read(*m_, *l.hc_ffn_read, *l.ffn_norm,
                                 chunk_streams + static_cast<size_t>(t) * sstride,
                                 ffn_in.data() + static_cast<size_t>(t) * n, err)) return false;
            }
            lm_read += lm_secs(lm_p3, lm_tick());
            auto lm_p4 = lm_tick();
            if (has_shortcut) {
                auto lm_m = lm_tick();
                if (!moe_forward_batch(*m_, il, ffn_in.data(), shortcut.data(), N, ffn_out.data(), err)) return false;
                lm_moe += lm_secs(lm_m, lm_tick());
            } else {
                auto lm_d = lm_tick();
                if (!dense_ffn_forward_batch(*m_, il, ffn_in.data(), N, ffn_out.data(), err)) return false;
                lm_dense += lm_secs(lm_d, lm_tick());
            }
            lm_ffn += lm_secs(lm_p4, lm_tick());
            auto lm_p5 = lm_tick();
            for (int t = 0; t < N; ++t) {
                if (!stream_write(*m_, *l.hc_ffn_mix, *l.hc_ffn_write,
                                  chunk_streams + static_cast<size_t>(t) * sstride,
                                  ffn_out.data() + static_cast<size_t>(t) * n,
                                  next_streams.data() + static_cast<size_t>(t) * sstride, err)) return false;
            }
            std::copy(next_streams.begin(), next_streams.begin() + static_cast<size_t>(N) * sstride, chunk_streams);
            lm_write += lm_secs(lm_p5, lm_tick());
        }
    }
    std::copy(streams_all.begin() + static_cast<size_t>(total - 1) * sstride,
              streams_all.begin() + static_cast<size_t>(total) * sstride, streams_.begin());
    steps_ += total;
    if (std::getenv("LUONNOTAR_SESSION_TRACE")) {
        std::fprintf(stderr, "session_layer_major N=%d chunk=%d embed=%.2f read=%.2f attn=%.2f gdp=%.2f dsa=%.2f ffn=%.2f moe=%.2f dense=%.2f write=%.2f total=%.2f ms\n",
                     total, chunk, lm_embed * 1000.0, lm_read * 1000.0, lm_attn * 1000.0, lm_gdp * 1000.0, lm_dsa * 1000.0, lm_ffn * 1000.0,
                     lm_moe * 1000.0, lm_dense * 1000.0, lm_write * 1000.0,
                     lm_secs(lm_t0, lm_tick()) * 1000.0);
    }
    return true;
}

bool Session::compute_logits(std::vector<float>& logits, std::string& err) {
    if (!m_) { err = "Session: not initialized"; return false; }
    std::vector<float> hidden(static_cast<size_t>(m_->hp.n_embd));
    if (!stream_read(*m_, *m_->hc_head_read, *m_->output_norm, streams_.data(), hidden.data(), err)) return false;
    logits.resize(static_cast<size_t>(m_->hp.n_vocab));
    if (!linear_mapped(*m_, *m_->output, hidden.data(), logits.data(), 1, err)) return false;
    return true;
}

} // namespace luonnotar::mistral
