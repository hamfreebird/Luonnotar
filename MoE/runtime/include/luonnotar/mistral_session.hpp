#pragma once

#include "luonnotar/mistral_dsa.hpp"
#include "luonnotar/mistral_gdp.hpp"
#include "luonnotar/mistral_model.hpp"

#include <string>
#include <vector>

namespace luonnotar::mistral {

// Self-written dense FFN used by trunk layers 0, 1, 38, 39:
// ffn_up (3072->12288) -> clamp(0,16)^2 -> ffn_down (12288->3072).
bool dense_ffn_forward(const Model& m, int il, const float* x, float* out, std::string& err);

// Full text-trunk inference session (40 transformer layers). The NextN block
// is not used by the target forward; it is a separate speculative stage.
class Session {
public:
    bool init(const Model& model, std::string& err);
    void reset();

    // Evaluates one token. The three wide-residual streams start from the
    // embedding of this token; GDP/DSA caches continue across calls.
    bool forward_token(int token, std::string& err);

    // Layer-major multi-token prefill chunk. Residual streams for all tokens
    // advance together; GDP/DSA persistent state is advanced in token order;
    // batch linear projections reuse gemm_raw on SYCL. MoE remains per-token
    // internally for now.
    bool forward_tokens(const std::vector<int>& tokens, std::string& err);

    // Layer-major prefill over the whole token list: all chunks of a layer are
    // processed before moving to the next layer, so each layer's weights stay
    // hot in the VRAM cache across chunks (essential for long prompts).
    bool forward_tokens_layer_major(const std::vector<int>& tokens, int chunk, std::string& err);

    // hc_head_read(streams) -> output_norm RMSNorm -> output.weight linear.
    bool compute_logits(std::vector<float>& logits, std::string& err);

    int position() const { return steps_; }
    int n_vocab() const { return m_->hp.n_vocab; }
    const Model& model() const { return *m_; }
    void set_dump_dir(const std::string& dir) { dump_dir_ = dir; }

private:
    const Model* m_ = nullptr;
    std::vector<GdpState> gdp_;
    std::vector<DsaState> dsa_;
    std::vector<float> streams_;
    int steps_ = 0;
    std::string dump_dir_;
};

} // namespace luonnotar::mistral
