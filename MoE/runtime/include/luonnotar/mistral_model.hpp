#pragma once

#include "luonnotar/gguf.hpp"
#include "luonnotar/mapped_file.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace luonnotar::mistral {

struct HParams {
    int n_layer_all = 0;
    int n_layer_trunk = 0;
    int n_nextn = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_embd_head = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_expert_shared = 0;
    int n_latent = 0;
    int n_stream = 0;
    int indexer_n_head = 0;
    int indexer_head_size = 0;
    int indexer_top_k = 0;
    int ssm_d_conv = 0;
    int ssm_d_inner = 0;
    int ssm_d_state = 0;
    int ssm_dt_rank = 0;
    int ssm_n_group = 0;
    int ssm_householder = 3;
    float f_norm_rms_eps = 0.0f;
    float f_norm_eps = 0.0f;
    float rope_freq_base = 10000.0f;
    float expert_weights_scale = 0.0f;
    bool expert_weights_norm = false;
    int expert_gating_func = -1;
    bool router_bias_on_logits = false;
    int n_bos = -1, n_eos = -1, n_unk = -1, n_pad = -1;
    bool add_bos = false;
    std::vector<int> n_head_kv;
    std::vector<int> n_ff;
    std::vector<int> n_ff_exp;
    std::vector<bool> is_recurrent;
};

struct LayerTensors {
    bool has_ffn = false;
    bool is_moe = false;
    bool is_nextn = false;
    bool has_attn = false;
    const gguf::TensorInfo* attn_norm = nullptr;
    const gguf::TensorInfo* hc_attn_read = nullptr;
    const gguf::TensorInfo* hc_attn_write = nullptr;
    const gguf::TensorInfo* hc_attn_mix = nullptr;
    const gguf::TensorInfo* hc_ffn_read = nullptr;
    const gguf::TensorInfo* hc_ffn_write = nullptr;
    const gguf::TensorInfo* hc_ffn_mix = nullptr;
    const gguf::TensorInfo* hc_moe_read = nullptr;

    // DSA / full attention.
    const gguf::TensorInfo* wq = nullptr;
    const gguf::TensorInfo* wk = nullptr;
    const gguf::TensorInfo* wv = nullptr;
    const gguf::TensorInfo* wo = nullptr;
    // Neural memory / GDP.
    const gguf::TensorInfo* wgate = nullptr;
    const gguf::TensorInfo* ssm_conv1d = nullptr;
    const gguf::TensorInfo* ssm_alpha = nullptr;
    const gguf::TensorInfo* ssm_beta = nullptr;
    const gguf::TensorInfo* ssm_a = nullptr;
    const gguf::TensorInfo* ssm_dt_b = nullptr;
    const gguf::TensorInfo* ssm_norm = nullptr;
    // DSA indexer.
    const gguf::TensorInfo* indexer_q_norm = nullptr;
    const gguf::TensorInfo* indexer_q_norm_b = nullptr;
    const gguf::TensorInfo* indexer_k_norm = nullptr;
    const gguf::TensorInfo* indexer_k_norm_b = nullptr;
    const gguf::TensorInfo* indexer_q_proj = nullptr;
    const gguf::TensorInfo* indexer_k_proj = nullptr;
    const gguf::TensorInfo* indexer_proj = nullptr;
    // FFN.
    const gguf::TensorInfo* ffn_norm = nullptr;
    const gguf::TensorInfo* ffn_pre_exp_norm = nullptr;
    const gguf::TensorInfo* ffn_up = nullptr;
    const gguf::TensorInfo* ffn_down = nullptr;
    const gguf::TensorInfo* ffn_gate_inp = nullptr;
    const gguf::TensorInfo* ffn_exp_probs_b = nullptr;
    const gguf::TensorInfo* ffn_latent_down = nullptr;
    const gguf::TensorInfo* ffn_latent_up = nullptr;
    const gguf::TensorInfo* ffn_routed_norm = nullptr;
    const gguf::TensorInfo* ffn_up_exps = nullptr;
    const gguf::TensorInfo* ffn_down_exps = nullptr;
    const gguf::TensorInfo* ffn_up_shexp = nullptr;
    const gguf::TensorInfo* ffn_down_shexp = nullptr;
    // NextN-only.
    const gguf::TensorInfo* nextn_eh_proj = nullptr;
    const gguf::TensorInfo* nextn_enorm = nullptr;
    const gguf::TensorInfo* nextn_hnorm = nullptr;
    const gguf::TensorInfo* nextn_shared_head_norm = nullptr;
};

struct ExpertLayout {
    const gguf::TensorInfo* up = nullptr;
    const gguf::TensorInfo* down = nullptr;
    uint64_t up_bytes_per_expert = 0;
    uint64_t down_bytes_per_expert = 0;
};

struct Model {
    gguf::Reader reader;
    MappedFile mapped;
    HParams hp;
    std::vector<LayerTensors> layers;
    std::vector<ExpertLayout> experts;
    const gguf::TensorInfo* tok_embd = nullptr;
    const gguf::TensorInfo* output = nullptr;
    const gguf::TensorInfo* output_norm = nullptr;
    const gguf::TensorInfo* hc_head_read = nullptr;

    bool open(const std::string& path, std::string& err);
    const uint8_t* ptr(const gguf::TensorInfo& t) const;
    const gguf::TensorInfo* tensor(const std::string& name) const { return reader.tensor(name); }
    bool has_tensor(const std::string& name) const { return reader.tensor(name) != nullptr; }
    uint64_t expert_pair_bytes(int layer) const;
};

const char* layer_kind_name(const Model& m, int il);

} // namespace luonnotar::mistral
