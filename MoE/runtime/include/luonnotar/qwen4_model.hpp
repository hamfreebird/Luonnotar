#pragma once

#include "luonnotar/gguf.hpp"
#include "luonnotar/mapped_file.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace luonnotar::qwen4 {

struct HParams {
    int n_layer_all = 0;
    int n_layer_trunk = 0;
    int n_nextn = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int n_embd_head_k = 0;
    int n_embd_head_v = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int n_stream = 0;        // hyper-connection count (4)
    int hc_low_rank = 0;     // 256
    int hc_dim = 0;          // n_stream * n_embd (8192)
    int indexer_n_head = 0;
    int indexer_head_size = 0;
    int indexer_top_k = 0;
    int ssm_d_conv = 0;
    int ssm_d_inner = 0;
    int ssm_d_state = 0;
    int ssm_dt_rank = 0;
    int ssm_n_group = 0;
    int ssm_n_value_heads = 0;
    int ssm_key_dim = 0;
    int ssm_value_dim = 0;
    int ssm_conv_dim = 0;
    int n_embd_per_layer = 0;
    int ple_n_heads = 0;
    int ple_heads_per_ngram = 0;
    int ple_ngram_size = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    int ple_image_token_id = -1;
    int n_bos = -1;
    int n_eos = -1;
    int n_pad = -1;
    bool add_bos = false;
    bool add_eos = false;
    float f_norm_rms_eps = 0.0f;
    float f_attention_scale = 0.0f;
    float rope_freq_base = 0.0f;
    int rope_dim = 0;
    std::array<int, 4> rope_sections{};
    std::vector<bool> is_recurrent;
    std::vector<int> compress_ratios;
    std::vector<int> ple_layers;
    std::vector<int64_t> ple_layer_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;
};

struct LayerTensors {
    bool is_recurrent = false;
    bool is_full_attention = false;
    bool has_ple = false;

    // Hyper-connection mixers (two per layer, before attention/FFN).
    const gguf::TensorInfo* hc_attn_norm = nullptr;
    const gguf::TensorInfo* hc_attn_up = nullptr;
    const gguf::TensorInfo* hc_attn_down_inject = nullptr;
    const gguf::TensorInfo* hc_ffn_norm = nullptr;
    const gguf::TensorInfo* hc_ffn_up = nullptr;
    const gguf::TensorInfo* hc_ffn_down_inject = nullptr;

    // Recurrent/SSM token mixer (qwen4exp 256 sparse attention-like GDN).
    const gguf::TensorInfo* wqkv_z = nullptr;
    const gguf::TensorInfo* ssm_conv1d = nullptr;
    const gguf::TensorInfo* ssm_dt = nullptr;
    const gguf::TensorInfo* ssm_a = nullptr;
    const gguf::TensorInfo* ssm_beta_alpha = nullptr;
    const gguf::TensorInfo* ssm_norm = nullptr;
    const gguf::TensorInfo* ssm_out = nullptr;

    // Full attention (QSA) token mixer.
    const gguf::TensorInfo* wq = nullptr;
    const gguf::TensorInfo* wk = nullptr;
    const gguf::TensorInfo* wv = nullptr;
    const gguf::TensorInfo* wo = nullptr;
    const gguf::TensorInfo* attn_q_norm = nullptr;
    const gguf::TensorInfo* attn_k_norm = nullptr;
    const gguf::TensorInfo* indexer_q_proj = nullptr;
    const gguf::TensorInfo* indexer_k_proj = nullptr;
    const gguf::TensorInfo* indexer_q_norm = nullptr;
    const gguf::TensorInfo* indexer_k_norm = nullptr;

    // Per-layer embedding (PLE) for the configured PLE layer (block 1).
    const gguf::TensorInfo* ple_key = nullptr;
    const gguf::TensorInfo* ple_value = nullptr;
    const gguf::TensorInfo* ple_norm_key = nullptr;
    const gguf::TensorInfo* ple_norm_query = nullptr;
    const gguf::TensorInfo* ple_norm_conv = nullptr;
    const gguf::TensorInfo* ple_conv1d = nullptr;

    // Routed + shared expert FFN (all Qwen4 trunk blocks are MoE).
    const gguf::TensorInfo* ffn_gate_inp = nullptr;
    const gguf::TensorInfo* ffn_gate_exps = nullptr;
    const gguf::TensorInfo* ffn_up_exps = nullptr;
    const gguf::TensorInfo* ffn_down_exps = nullptr;
    const gguf::TensorInfo* ffn_gate_inp_shexp = nullptr;
    const gguf::TensorInfo* ffn_gate_shexp = nullptr;
    const gguf::TensorInfo* ffn_up_shexp = nullptr;
    const gguf::TensorInfo* ffn_down_shexp = nullptr;
};

struct Model {
    gguf::Reader reader;
    MappedFile mapped;
    HParams hp;
    std::vector<LayerTensors> layers;  // trunk only (40 layers; NextN block is not loaded yet)
    const gguf::TensorInfo* tok_embd = nullptr;
    const gguf::TensorInfo* output = nullptr;
    const gguf::TensorInfo* per_layer_token_embd = nullptr;
    const gguf::TensorInfo* output_hc_norm = nullptr;
    const gguf::TensorInfo* output_hc_up = nullptr;
    const gguf::TensorInfo* output_hc_down = nullptr;

    bool open(const std::string& path, std::string& err);
    const uint8_t* ptr(const gguf::TensorInfo& t) const;
    const gguf::TensorInfo* tensor(const std::string& name) const { return reader.tensor(name); }
    bool has_tensor(const std::string& name) const { return reader.tensor(name) != nullptr; }
    uint64_t expert_bytes_per_expert(int layer) const;
};

const char* layer_kind_name(const Model& m, int il);

}  // namespace luonnotar::qwen4
