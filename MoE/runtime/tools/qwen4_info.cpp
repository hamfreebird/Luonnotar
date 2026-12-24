#include "luonnotar/qwen4_model.hpp"

#include <cstdio>
#include <string>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    qwen4::Model m;
    std::string err;
    if (!m.open(argv[1], err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto& h = m.hp;
    std::printf("architecture=qwen4exp blocks=%d trunk=%d nextn=%d\n",
                h.n_layer_all, h.n_layer_trunk, h.n_nextn);
    std::printf("embd=%d vocab=%d heads=%d/%d head_dim=%d/%d\n",
                h.n_embd, h.n_vocab, h.n_head, h.n_head_kv,
                h.n_embd_head_k, h.n_embd_head_v);
    std::printf("experts=%d used=%d ff_exp=%d ff_shared=%d\n",
                h.n_expert, h.n_expert_used, h.n_ff_exp, h.n_ff_shexp);
    std::printf("hc_streams=%d hc_low_rank=%d hc_dim=%d\n",
                h.n_stream, h.hc_low_rank, h.hc_dim);
    std::printf("ssm conv=%d inner=%d state=%d dt_rank=%d groups=%d conv_dim=%d\n",
                h.ssm_d_conv, h.ssm_d_inner, h.ssm_d_state, h.ssm_dt_rank,
                h.ssm_n_group, h.ssm_conv_dim);
    std::printf("indexer heads=%d dim=%d top_k=%d\n",
                h.indexer_n_head, h.indexer_head_size, h.indexer_top_k);
    std::printf("PLE heads=%d ngram=%d per_ngram=%d dim=%d conv=%d table_rows=%llu\n",
                h.ple_n_heads, h.ple_ngram_size, h.ple_heads_per_ngram,
                h.n_embd_per_layer, h.ple_conv_kernel,
                static_cast<unsigned long long>(m.per_layer_token_embd->dims[1]));
    std::printf("rope dim=%d base=%.1f sections=%d,%d,%d,%d\n",
                h.rope_dim, h.rope_freq_base, h.rope_sections[0], h.rope_sections[1],
                h.rope_sections[2], h.rope_sections[3]);
    int recurrent = 0, full = 0, ple = 0;
    for (int il = 0; il < h.n_layer_trunk; ++il) {
        const auto& l = m.layers[il];
        if (l.is_recurrent) ++recurrent;
        else ++full;
        if (l.has_ple) ++ple;
        std::printf("blk.%d %-6s experts_bpe=%llu\n", il, qwen4::layer_kind_name(m, il),
                    static_cast<unsigned long long>(m.expert_bytes_per_expert(il)));
    }
    std::printf("trunk_layers recurrent=%d full_attention=%d ple_layers=%d\n",
                recurrent, full, ple);
    std::printf("tensor_payload_bytes=%llu\n",
                static_cast<unsigned long long>(m.reader.file_info().file_size));
    return 0;
}
