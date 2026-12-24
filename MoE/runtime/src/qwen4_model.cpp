#include "luonnotar/qwen4_model.hpp"

#include <algorithm>
#include <cmath>

namespace luonnotar::qwen4 {
namespace {

bool require_tensor(const gguf::TensorInfo* t, const std::string& name, std::string& err) {
    if (!t) {
        err = "missing tensor: " + name;
        return false;
    }
    return true;
}

bool require_dims2(const gguf::TensorInfo* t, uint64_t d0, uint64_t d1,
                   const std::string& name, std::string& err) {
    if (!require_tensor(t, name, err)) return false;
    if (t->dims.size() != 2 || t->dims[0] != d0 || t->dims[1] != d1) {
        err = "unexpected shape for " + name;
        return false;
    }
    return true;
}

}  // namespace

bool Model::open(const std::string& path, std::string& err) {
    if (!reader.open(path, err)) return false;
    if (reader.get_string("general.architecture") != "qwen4exp") {
        err = "Model::open expects a qwen4exp GGUF";
        return false;
    }
    hp = {};
    hp.n_layer_all = static_cast<int>(reader.get_u64("qwen4exp.block_count"));
    hp.n_nextn = static_cast<int>(reader.get_u64("qwen4exp.nextn_predict_layers", 0));
    hp.n_layer_trunk = hp.n_layer_all - hp.n_nextn;
    hp.n_embd = static_cast<int>(reader.get_u64("qwen4exp.embedding_length"));
    hp.n_head = static_cast<int>(reader.get_u64("qwen4exp.attention.head_count"));
    hp.n_head_kv = static_cast<int>(reader.get_u64("qwen4exp.attention.head_count_kv"));
    hp.n_embd_head_k = static_cast<int>(reader.get_u64("qwen4exp.attention.key_length"));
    hp.n_embd_head_v = static_cast<int>(reader.get_u64("qwen4exp.attention.value_length"));
    hp.n_expert = static_cast<int>(reader.get_u64("qwen4exp.expert_count"));
    hp.n_expert_used = static_cast<int>(reader.get_u64("qwen4exp.expert_used_count"));
    hp.n_ff_exp = static_cast<int>(reader.get_u64("qwen4exp.expert_feed_forward_length"));
    hp.n_ff_shexp = static_cast<int>(reader.get_u64("qwen4exp.expert_shared_feed_forward_length"));
    hp.n_stream = static_cast<int>(reader.get_u64("qwen4exp.hyper_connection.count"));
    hp.hc_low_rank = static_cast<int>(reader.get_u64("qwen4exp.hyper_connection.low_rank"));
    hp.hc_dim = hp.n_stream * hp.n_embd;
    hp.indexer_n_head = static_cast<int>(reader.get_u64("qwen4exp.attention.indexer.head_count"));
    hp.indexer_head_size = static_cast<int>(reader.get_u64("qwen4exp.attention.indexer.key_length"));
    hp.indexer_top_k = static_cast<int>(reader.get_u64("qwen4exp.attention.indexer.top_k"));
    hp.ssm_d_conv = static_cast<int>(reader.get_u64("qwen4exp.ssm.conv_kernel"));
    hp.ssm_d_inner = static_cast<int>(reader.get_u64("qwen4exp.ssm.inner_size"));
    hp.ssm_d_state = static_cast<int>(reader.get_u64("qwen4exp.ssm.state_size"));
    hp.ssm_dt_rank = static_cast<int>(reader.get_u64("qwen4exp.ssm.time_step_rank"));
    hp.ssm_n_group = static_cast<int>(reader.get_u64("qwen4exp.ssm.group_count"));
    hp.ssm_n_value_heads = hp.ssm_dt_rank;
    hp.ssm_key_dim = hp.ssm_d_state * hp.ssm_n_group;
    hp.ssm_value_dim = hp.ssm_d_state * hp.ssm_n_value_heads;
    hp.ssm_conv_dim = 2 * hp.ssm_key_dim + hp.ssm_value_dim;
    hp.f_norm_rms_eps = static_cast<float>(reader.get_f64("qwen4exp.attention.layer_norm_rms_epsilon"));
    hp.f_attention_scale = static_cast<float>(reader.get_f64("qwen4exp.attention.scale", 0.0));
    hp.rope_freq_base = static_cast<float>(reader.get_f64("qwen4exp.rope.freq_base", 10000000.0));
    hp.rope_dim = static_cast<int>(reader.get_u64("qwen4exp.rope.dimension_count"));
    const auto rope_sections = reader.get_u64_array("qwen4exp.rope.dimension_sections");
    if (rope_sections.size() != 4) {
        err = "qwen4exp.rope.dimension_sections must have four entries";
        return false;
    }
    for (size_t i = 0; i < 4; ++i) hp.rope_sections[i] = static_cast<int>(rope_sections[i]);
    hp.n_embd_per_layer = static_cast<int>(reader.get_u64("qwen4exp.embedding_length_per_layer_input"));
    hp.ple_ngram_size = static_cast<int>(reader.get_u64("qwen4exp.ple.ngram_size"));
    hp.ple_heads_per_ngram = static_cast<int>(reader.get_u64("qwen4exp.ple.heads_per_ngram"));
    hp.ple_conv_kernel = static_cast<int>(reader.get_u64("qwen4exp.ple.conv_kernel"));
    hp.ple_eos_token_id = static_cast<int>(reader.get_i64("qwen4exp.ple.eos_token_id", -1));
    hp.ple_image_token_id = static_cast<int>(reader.get_i64("qwen4exp.ple.image_token_id", -1));
    hp.ple_n_heads = (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
    hp.n_bos = static_cast<int>(reader.get_i64("tokenizer.ggml.bos_token_id", -1));
    hp.n_eos = static_cast<int>(reader.get_i64("tokenizer.ggml.eos_token_id", -1));
    hp.n_pad = static_cast<int>(reader.get_i64("tokenizer.ggml.padding_token_id", -1));
    hp.add_bos = reader.get_bool("tokenizer.ggml.add_bos_token", false);
    hp.add_eos = reader.get_bool("tokenizer.ggml.add_eos_token", false);

    if (hp.n_layer_all != 41 || hp.n_nextn != 1 || hp.n_layer_trunk != 40 ||
        hp.n_embd != 2048 || hp.n_head != 16 || hp.n_head_kv != 2 ||
        hp.n_embd_head_k != 256 || hp.n_embd_head_v != 256 ||
        hp.n_expert != 256 || hp.n_expert_used != 8 ||
        hp.n_ff_exp != 512 || hp.n_ff_shexp != 512 ||
        hp.n_stream != 4 || hp.hc_low_rank != 256 ||
        hp.indexer_n_head != 4 || hp.indexer_head_size != 128 || hp.indexer_top_k != 2048 ||
        hp.ssm_d_conv != 4 || hp.ssm_d_inner != 4096 || hp.ssm_d_state != 128 ||
        hp.ssm_dt_rank != 32 || hp.ssm_n_group != 16 ||
        hp.ssm_value_dim != 4096 || hp.ssm_key_dim != 2048 ||
        hp.n_embd_per_layer != 128 || hp.ple_ngram_size != 3 ||
        hp.ple_heads_per_ngram != 8 || hp.ple_n_heads != 16 || hp.ple_conv_kernel != 4 ||
        hp.rope_dim != 64) {
        err = "unsupported Qwen4 35B-A3B hparams";
        return false;
    }
    if (hp.rope_sections != std::array<int, 4>{11, 11, 10, 0}) {
        err = "unsupported Qwen4 rope sections";
        return false;
    }

    const auto recurrent = reader.get_u64_array("qwen4exp.attention.recurrent_layers");
    const auto compress = reader.get_u64_array("qwen4exp.attention.compress_ratios");
    const auto ple_layers = reader.get_u64_array("qwen4exp.ple.layers");
    const auto multipliers = reader.get_u64_array("qwen4exp.ple.layer_multipliers");
    const auto head_offsets = reader.get_u64_array("qwen4exp.ple.head_offsets");
    const auto head_vocab_sizes = reader.get_u64_array("qwen4exp.ple.head_vocab_sizes");
    if (recurrent.size() != static_cast<size_t>(hp.n_layer_all) ||
        compress.size() != static_cast<size_t>(hp.n_layer_all) ||
        ple_layers.size() != 1 || ple_layers[0] != 1 ||
        multipliers.size() != 3 || head_offsets.size() != 16 || head_vocab_sizes.size() != 16) {
        err = "Qwen4 per-layer metadata arrays have unexpected geometry";
        return false;
    }
    hp.is_recurrent.resize(hp.n_layer_all);
    hp.compress_ratios.resize(hp.n_layer_all);
    for (int i = 0; i < hp.n_layer_all; ++i) {
        hp.is_recurrent[i] = recurrent[i] != 0;
        hp.compress_ratios[i] = static_cast<int>(compress[i]);
        if (i < hp.n_layer_trunk) {
            const bool expect_rec = (i + 1) % 4 != 0;
            if (hp.is_recurrent[i] != expect_rec ||
                hp.compress_ratios[i] != (expect_rec ? 0 : 4)) {
                err = "Qwen4 recurrent/compress schedule mismatch at layer " + std::to_string(i);
                return false;
            }
        }
    }
    hp.ple_layers.push_back(1);
    hp.ple_layer_multipliers.assign(multipliers.begin(), multipliers.end());
    hp.ple_head_offsets.assign(head_offsets.begin(), head_offsets.end());
    hp.ple_head_vocab_sizes.assign(head_vocab_sizes.begin(), head_vocab_sizes.end());

    tok_embd = reader.tensor("token_embd.weight");
    output = reader.tensor("output.weight");
    per_layer_token_embd = reader.tensor("per_layer_token_embd.weight");
    output_hc_norm = reader.tensor("output_hc_norm.weight");
    output_hc_up = reader.tensor("output_hc_up.weight");
    output_hc_down = reader.tensor("output_hc_down.weight");
    if (!require_dims2(output, hp.n_embd, 248320, "output.weight", err)) return false;
    hp.n_vocab = 248320;
    if (!require_dims2(tok_embd, hp.n_embd, hp.n_vocab, "token_embd.weight", err)) return false;
    if (!require_dims2(per_layer_token_embd, hp.n_embd_per_layer, 160003584,
                       "per_layer_token_embd.weight", err)) return false;
    if (!require_dims2(output_hc_up, hp.hc_low_rank, hp.hc_dim, "output_hc_up.weight", err) ||
        !require_dims2(output_hc_down, hp.hc_dim, hp.hc_low_rank, "output_hc_down.weight", err) ||
        !require_tensor(output_hc_norm, "output_hc_norm.weight", err) ||
        output_hc_norm->dims.size() != 1 || output_hc_norm->dims[0] != static_cast<uint64_t>(hp.hc_dim)) {
        if (err.empty()) err = "unexpected final hyper-connection head shape";
        return false;
    }

    layers.assign(hp.n_layer_trunk, {});
    for (int il = 0; il < hp.n_layer_trunk; ++il) {
        auto& l = layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        l.is_recurrent = hp.is_recurrent[il];
        l.is_full_attention = !l.is_recurrent;
        l.has_ple = il == 1;

        l.hc_attn_norm = reader.tensor(p + "hc_attn_norm.weight");
        l.hc_attn_up = reader.tensor(p + "hc_attn_up.weight");
        l.hc_attn_down_inject = reader.tensor(p + "hc_attn_down_inject.weight");
        l.hc_ffn_norm = reader.tensor(p + "hc_ffn_norm.weight");
        l.hc_ffn_up = reader.tensor(p + "hc_ffn_up.weight");
        l.hc_ffn_down_inject = reader.tensor(p + "hc_ffn_down_inject.weight");
        if (!l.hc_attn_norm || !l.hc_attn_up || !l.hc_attn_down_inject ||
            !l.hc_ffn_norm || !l.hc_ffn_up || !l.hc_ffn_down_inject) {
            err = "missing hyper-connection tensors in layer " + std::to_string(il);
            return false;
        }
        if (l.is_recurrent) {
            l.wqkv_z = reader.tensor(p + "attn_qkv_gate.weight");
            l.ssm_conv1d = reader.tensor(p + "ssm_conv1d.weight");
            l.ssm_dt = reader.tensor(p + "ssm_dt.bias");
            l.ssm_a = reader.tensor(p + "ssm_a");
            l.ssm_beta_alpha = reader.tensor(p + "ssm_beta_alpha.weight");
            l.ssm_norm = reader.tensor(p + "ssm_norm.weight");
            l.ssm_out = reader.tensor(p + "ssm_out.weight");
            if (!l.wqkv_z || !l.ssm_conv1d || !l.ssm_dt || !l.ssm_a ||
                !l.ssm_beta_alpha || !l.ssm_norm || !l.ssm_out) {
                err = "incomplete recurrent tensors in layer " + std::to_string(il);
                return false;
            }
        } else {
            l.wq = reader.tensor(p + "attn_q.weight");
            l.wk = reader.tensor(p + "attn_k.weight");
            l.wv = reader.tensor(p + "attn_v.weight");
            l.wo = reader.tensor(p + "attn_output.weight");
            l.attn_q_norm = reader.tensor(p + "attn_q_norm.weight");
            l.attn_k_norm = reader.tensor(p + "attn_k_norm.weight");
            l.indexer_q_proj = reader.tensor(p + "indexer.q_proj.weight");
            l.indexer_k_proj = reader.tensor(p + "indexer.k_proj.weight");
            l.indexer_q_norm = reader.tensor(p + "indexer.q_norm.weight");
            l.indexer_k_norm = reader.tensor(p + "indexer.k_norm.weight");
            if (!l.wq || !l.wk || !l.wv || !l.wo || !l.attn_q_norm || !l.attn_k_norm ||
                !l.indexer_q_proj || !l.indexer_k_proj || !l.indexer_q_norm || !l.indexer_k_norm) {
                err = "incomplete full-attention tensors in layer " + std::to_string(il);
                return false;
            }
        }
        if (l.has_ple) {
            l.ple_key = reader.tensor(p + "ple_key.weight");
            l.ple_value = reader.tensor(p + "ple_value.weight");
            l.ple_norm_key = reader.tensor(p + "ple_norm_key.weight");
            l.ple_norm_query = reader.tensor(p + "ple_norm_query.weight");
            l.ple_norm_conv = reader.tensor(p + "ple_norm_conv.weight");
            l.ple_conv1d = reader.tensor(p + "ple_conv1d.weight");
            if (!l.ple_key || !l.ple_value || !l.ple_norm_key || !l.ple_norm_query ||
                !l.ple_norm_conv || !l.ple_conv1d) {
                err = "incomplete PLE tensors in layer " + std::to_string(il);
                return false;
            }
        }
        l.ffn_gate_inp = reader.tensor(p + "ffn_gate_inp.weight");
        l.ffn_gate_exps = reader.tensor(p + "ffn_gate_exps.weight");
        l.ffn_up_exps = reader.tensor(p + "ffn_up_exps.weight");
        l.ffn_down_exps = reader.tensor(p + "ffn_down_exps.weight");
        l.ffn_gate_inp_shexp = reader.tensor(p + "ffn_gate_inp_shexp.weight");
        l.ffn_gate_shexp = reader.tensor(p + "ffn_gate_shexp.weight");
        l.ffn_up_shexp = reader.tensor(p + "ffn_up_shexp.weight");
        l.ffn_down_shexp = reader.tensor(p + "ffn_down_shexp.weight");
        if (!l.ffn_gate_inp || !l.ffn_gate_exps || !l.ffn_up_exps || !l.ffn_down_exps ||
            !l.ffn_gate_inp_shexp || !l.ffn_gate_shexp || !l.ffn_up_shexp || !l.ffn_down_shexp) {
            err = "incomplete MoE tensors in layer " + std::to_string(il);
            return false;
        }
    }
    if (!mapped.open(path, err)) return false;
    if (mapped.size() != reader.file_info().file_size) {
        err = "mapped file size differs from indexed GGUF";
        return false;
    }
    return true;
}

const uint8_t* Model::ptr(const gguf::TensorInfo& t) const {
    if (!mapped.is_open() || t.abs_offset > mapped.size() || t.n_bytes > mapped.size() - t.abs_offset) return nullptr;
    return mapped.data() + t.abs_offset;
}

uint64_t Model::expert_bytes_per_expert(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers.size())) return 0;
    const auto& l = layers[layer];
    return (l.ffn_gate_exps->n_bytes + l.ffn_up_exps->n_bytes + l.ffn_down_exps->n_bytes) /
           static_cast<uint64_t>(hp.n_expert);
}

const char* layer_kind_name(const Model& m, int il) {
    if (il < 0 || il >= static_cast<int>(m.layers.size())) return "invalid";
    return m.layers[il].is_recurrent ? "gdn_moe" : "qsa_moe";
}

}  // namespace luonnotar::qwen4
