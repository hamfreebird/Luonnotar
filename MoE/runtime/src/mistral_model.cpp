#include "luonnotar/mistral_model.hpp"

#include <algorithm>
#include <cmath>

namespace luonnotar::mistral {
namespace {

std::vector<int> to_int_vec(const std::vector<uint64_t>& v) {
    std::vector<int> out;
    out.reserve(v.size());
    for (uint64_t x : v) out.push_back(static_cast<int>(x));
    return out;
}

bool require(const gguf::TensorInfo* t, const char* name, std::string& err) {
    if (!t) { err = std::string("missing tensor: ") + name; return false; }
    return true;
}

} // namespace

bool Model::open(const std::string& path, std::string& err) {
    if (!reader.open(path, err)) return false;
    const auto& meta = reader.metadata();
    (void)meta;
    if (reader.get_string("general.architecture") != "nemochonk") {
        err = "Model::open expects a nemochonk GGUF"; return false;
    }
    hp = {};
    hp.n_layer_all = static_cast<int>(reader.get_u64("nemochonk.block_count"));
    hp.n_nextn = static_cast<int>(reader.get_u64("nemochonk.nextn_predict_layers"));
    hp.n_layer_trunk = hp.n_layer_all - hp.n_nextn;
    hp.n_embd = static_cast<int>(reader.get_u64("nemochonk.embedding_length"));
    hp.n_vocab = static_cast<int>(reader.get_u64("nemochonk.vocab_size"));
    hp.n_head = static_cast<int>(reader.get_u64("nemochonk.attention.head_count"));
    hp.n_embd_head = static_cast<int>(reader.get_u64("nemochonk.attention.key_length"));
    hp.n_expert = static_cast<int>(reader.get_u64("nemochonk.expert_count"));
    hp.n_expert_used = static_cast<int>(reader.get_u64("nemochonk.expert_used_count"));
    hp.n_expert_shared = static_cast<int>(reader.get_u64("nemochonk.expert_shared_count"));
    hp.n_latent = static_cast<int>(reader.get_u64("nemochonk.moe_latent_size"));
    hp.n_stream = static_cast<int>(reader.get_u64("nemochonk.hyper_connection.count"));
    hp.indexer_n_head = static_cast<int>(reader.get_u64("nemochonk.attention.indexer.head_count"));
    hp.indexer_head_size = static_cast<int>(reader.get_u64("nemochonk.attention.indexer.key_length"));
    hp.indexer_top_k = static_cast<int>(reader.get_u64("nemochonk.attention.indexer.top_k"));
    hp.ssm_d_conv = static_cast<int>(reader.get_u64("nemochonk.ssm.conv_kernel"));
    hp.ssm_d_inner = static_cast<int>(reader.get_u64("nemochonk.ssm.inner_size"));
    hp.ssm_d_state = static_cast<int>(reader.get_u64("nemochonk.ssm.state_size"));
    hp.ssm_dt_rank = static_cast<int>(reader.get_u64("nemochonk.ssm.time_step_rank"));
    hp.ssm_n_group = static_cast<int>(reader.get_u64("nemochonk.ssm.group_count"));
    hp.f_norm_rms_eps = static_cast<float>(reader.get_f64("nemochonk.attention.layer_norm_rms_epsilon"));
    hp.f_norm_eps = static_cast<float>(reader.get_f64("nemochonk.attention.layer_norm_epsilon"));
    hp.rope_freq_base = static_cast<float>(reader.get_f64("nemochonk.rope.freq_base", 10000.0));
    hp.expert_weights_scale = static_cast<float>(reader.get_f64("nemochonk.expert_weights_scale"));
    hp.expert_weights_norm = reader.get_bool("nemochonk.expert_weights_norm", false);
    hp.expert_gating_func = static_cast<int>(reader.get_i64("nemochonk.expert_gating_func", -1));
    hp.router_bias_on_logits = reader.get_string("nemochonk.router_bias_space") == "logit";
    hp.n_bos = static_cast<int>(reader.get_i64("tokenizer.ggml.bos_token_id", -1));
    hp.n_eos = static_cast<int>(reader.get_i64("tokenizer.ggml.eos_token_id", -1));
    hp.n_unk = static_cast<int>(reader.get_i64("tokenizer.ggml.unknown_token_id", -1));
    hp.n_pad = static_cast<int>(reader.get_i64("tokenizer.ggml.padding_token_id", -1));
    hp.add_bos = reader.get_bool("tokenizer.ggml.add_bos_token", false);
    hp.n_head_kv = to_int_vec(reader.get_u64_array("nemochonk.attention.head_count_kv"));
    hp.n_ff = to_int_vec(reader.get_u64_array("nemochonk.feed_forward_length"));
    hp.n_ff_exp = to_int_vec(reader.get_u64_array("nemochonk.expert_feed_forward_length"));
    if ((int)hp.n_head_kv.size() != hp.n_layer_all ||
        (int)hp.n_ff.size() != hp.n_layer_all ||
        (int)hp.n_ff_exp.size() != hp.n_layer_all) {
        err = "NemoChonk per-layer metadata arrays have wrong length"; return false;
    }
    if (hp.ssm_householder != 3 || hp.ssm_d_state != 128 ||
        hp.ssm_dt_rank != hp.ssm_n_group || hp.ssm_n_group == 0 ||
        hp.ssm_d_inner != 64 * hp.ssm_n_group || hp.ssm_d_conv != 4 ||
        hp.n_stream != 3 || hp.n_expert_shared != 1 ||
        hp.indexer_top_k == 0 || hp.n_embd_head != 256 ||
        hp.n_head != 16 || hp.n_expert != 512 ||
        hp.n_expert_used != 10 || hp.n_latent != 768 ||
        hp.expert_gating_func != 2) {
        err = "unsupported NemoChonk hparams"; return false;
    }
    hp.is_recurrent.resize(hp.n_layer_all);
    for (int i = 0; i < hp.n_layer_all; ++i) {
        hp.is_recurrent[i] = hp.n_head_kv[i] == 0;
        if (!hp.is_recurrent[i] && hp.n_head_kv[i] != 1) {
            err = "invalid NemoChonk DSA head_count_kv"; return false;
        }
        if (i >= hp.n_layer_trunk && (hp.is_recurrent[i] || hp.n_ff_exp[i] == 0 || hp.n_ff[i] != 0)) {
            err = "expected NextN layer to be DSA + MoE"; return false;
        }
    }
    tok_embd = reader.tensor("token_embd.weight");
    output = reader.tensor("output.weight");
    output_norm = reader.tensor("output_norm.weight");
    hc_head_read = reader.tensor("hc_head_read.weight");
    if (!require(tok_embd, "token_embd.weight", err) ||
        !require(output, "output.weight", err) ||
        !require(output_norm, "output_norm.weight", err) ||
        !require(hc_head_read, "hc_head_read.weight", err)) return false;
    layers.assign(hp.n_layer_all, {});
    experts.assign(hp.n_layer_all, {});
    for (int il = 0; il < hp.n_layer_all; ++il) {
        auto& l = layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        l.is_nextn = il >= hp.n_layer_trunk;
        l.has_attn = true;
        l.attn_norm = reader.tensor(p + "attn_norm.weight");
        if (!require(l.attn_norm, (p + "attn_norm.weight").c_str(), err)) return false;
        if (l.is_nextn) {
            l.nextn_eh_proj = reader.tensor(p + "nextn.eh_proj.weight");
            l.nextn_enorm = reader.tensor(p + "nextn.enorm.weight");
            l.nextn_hnorm = reader.tensor(p + "nextn.hnorm.weight");
            l.nextn_shared_head_norm = reader.tensor(p + "nextn.shared_head_norm.weight");
            if (!l.nextn_eh_proj || !l.nextn_enorm || !l.nextn_hnorm || !l.nextn_shared_head_norm) {
                err = "incomplete NextN tensors"; return false;
            }
        } else {
            l.hc_attn_read = reader.tensor(p + "hc_attn_read.weight");
            l.hc_attn_write = reader.tensor(p + "hc_attn_write.weight");
            l.hc_attn_mix = reader.tensor(p + "hc_attn_mix.weight");
            if (!l.hc_attn_read || !l.hc_attn_write || !l.hc_attn_mix) {
                err = "missing wide-residual attention tensors in layer " + std::to_string(il); return false;
            }
        }
        l.wq = reader.tensor(p + "attn_q.weight");
        l.wk = reader.tensor(p + "attn_k.weight");
        l.wv = reader.tensor(p + "attn_v.weight");
        l.wo = reader.tensor(p + "attn_output.weight");
        if (!l.wq || !l.wk || !l.wv || !l.wo) { err = "missing attention tensors in layer " + std::to_string(il); return false; }
        if (hp.is_recurrent[il]) {
            l.wgate = reader.tensor(p + "attn_gate.weight");
            l.ssm_conv1d = reader.tensor(p + "ssm_conv1d.weight");
            l.ssm_alpha = reader.tensor(p + "ssm_alpha.weight");
            l.ssm_beta = reader.tensor(p + "ssm_beta.weight");
            l.ssm_a = reader.tensor(p + "ssm_a.weight");
            l.ssm_dt_b = reader.tensor(p + "ssm_dt.bias");
            l.ssm_norm = reader.tensor(p + "ssm_norm.weight");
            if (!l.wgate || !l.ssm_conv1d || !l.ssm_alpha || !l.ssm_beta || !l.ssm_a || !l.ssm_dt_b || !l.ssm_norm) {
                err = "incomplete GDP tensors in layer " + std::to_string(il); return false;
            }
        } else {
            l.indexer_q_norm = reader.tensor(p + "indexer.q_norm.weight");
            l.indexer_q_norm_b = reader.tensor(p + "indexer.q_norm.bias");
            l.indexer_k_norm = reader.tensor(p + "indexer.k_norm.weight");
            l.indexer_k_norm_b = reader.tensor(p + "indexer.k_norm.bias");
            l.indexer_q_proj = reader.tensor(p + "indexer.attn_q_b.weight");
            l.indexer_k_proj = reader.tensor(p + "indexer.attn_k.weight");
            l.indexer_proj = reader.tensor(p + "indexer.proj.weight");
            if (!l.indexer_q_norm || !l.indexer_q_norm_b || !l.indexer_k_norm || !l.indexer_k_norm_b ||
                !l.indexer_q_proj || !l.indexer_k_proj || !l.indexer_proj) {
                err = "incomplete DSA indexer tensors in layer " + std::to_string(il); return false;
            }
        }
        l.has_ffn = hp.n_ff[il] != 0 || hp.n_ff_exp[il] != 0;
        if (!l.has_ffn) continue;
        l.ffn_norm = reader.tensor(p + "ffn_norm.weight");
        if (!require(l.ffn_norm, (p + "ffn_norm.weight").c_str(), err)) return false;
        if (!l.is_nextn) {
            l.hc_ffn_read = reader.tensor(p + "hc_ffn_read.weight");
            l.hc_ffn_write = reader.tensor(p + "hc_ffn_write.weight");
            l.hc_ffn_mix = reader.tensor(p + "hc_ffn_mix.weight");
            if (!l.hc_ffn_read || !l.hc_ffn_write || !l.hc_ffn_mix) {
                err = "missing wide-residual FFN tensors in layer " + std::to_string(il); return false;
            }
        }
        if (hp.n_ff_exp[il] == 0) {
            l.ffn_up = reader.tensor(p + "ffn_up.weight");
            l.ffn_down = reader.tensor(p + "ffn_down.weight");
            if (!l.ffn_up || !l.ffn_down) { err = "missing dense FFN tensors"; return false; }
        } else {
            l.is_moe = true;
            l.ffn_pre_exp_norm = reader.tensor(p + "ffn_pre_exp_norm.weight");
            l.ffn_gate_inp = reader.tensor(p + "ffn_gate_inp.weight");
            l.ffn_exp_probs_b = reader.tensor(p + "exp_probs_b.bias");
            l.ffn_latent_down = reader.tensor(p + "ffn_latent_down.weight");
            l.ffn_latent_up = reader.tensor(p + "ffn_latent_up.weight");
            l.ffn_routed_norm = reader.tensor(p + "ffn_routed_norm.weight");
            l.ffn_up_exps = reader.tensor(p + "ffn_up_exps.weight");
            l.ffn_down_exps = reader.tensor(p + "ffn_down_exps.weight");
            l.ffn_up_shexp = reader.tensor(p + "ffn_up_shexp.weight");
            l.ffn_down_shexp = reader.tensor(p + "ffn_down_shexp.weight");
            if (!l.is_nextn) l.hc_moe_read = reader.tensor(p + "hc_moe_read.weight");
            if (!l.ffn_pre_exp_norm || !l.ffn_gate_inp || !l.ffn_exp_probs_b || !l.ffn_latent_down ||
                !l.ffn_latent_up || !l.ffn_routed_norm || !l.ffn_up_exps || !l.ffn_down_exps ||
                !l.ffn_up_shexp || !l.ffn_down_shexp) {
                err = "incomplete latent-MoE tensors in layer " + std::to_string(il); return false;
            }
            experts[il].up = l.ffn_up_exps;
            experts[il].down = l.ffn_down_exps;
            experts[il].up_bytes_per_expert = l.ffn_up_exps->n_bytes / hp.n_expert;
            experts[il].down_bytes_per_expert = l.ffn_down_exps->n_bytes / hp.n_expert;
        }
    }
    if (!mapped.open(path, err)) return false;
    if (mapped.size() != reader.file_info().file_size) {
        err = "mapped file size differs from indexed GGUF"; return false;
    }
    return true;
}

const uint8_t* Model::ptr(const gguf::TensorInfo& t) const {
    if (!mapped.is_open() || t.abs_offset > mapped.size() || t.n_bytes > mapped.size() - t.abs_offset) return nullptr;
    return mapped.data() + t.abs_offset;
}

uint64_t Model::expert_pair_bytes(int il) const {
    if (il < 0 || il >= (int)experts.size()) return 0;
    return experts[il].up_bytes_per_expert + experts[il].down_bytes_per_expert;
}

const char* layer_kind_name(const Model& m, int il) {
    const auto& l = m.layers[il];
    if (l.is_nextn) return "nextn_dsa_moe";
    if (m.hp.is_recurrent[il]) return l.has_ffn ? (l.is_moe ? "gdp_moe" : "gdp_dense") : "gdp_only";
    return l.has_ffn ? (l.is_moe ? "dsa_moe" : "dsa_dense") : "dsa_only";
}

} // namespace luonnotar::mistral
