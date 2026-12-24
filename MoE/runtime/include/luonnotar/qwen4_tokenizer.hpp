#pragma once

#include "luonnotar/gguf.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace luonnotar::qwen4 {

// Self-written GPT2 byte-level BPE tokenizer for the Qwen4 GGUF
// (tokenizer.ggml.pre = qwen4, ignore_merges = true). It reads the vocabulary,
// merges and token types directly from the original GGUF.
class Tokenizer {
public:
    bool load(const gguf::Reader& r, std::string& err);
    bool encode(const std::string& text, bool add_bos, std::vector<int>& ids, std::string& err) const;
    std::string decode_token(int id) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_with_special(const std::vector<int>& ids) const;
    int token_count() const { return static_cast<int>(tokens_.size()); }
    std::vector<std::string> split_pieces(const std::string& text) const { return pretokenize(text); }

private:
    struct PairKey {
        std::string a, b;
        bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
    };
    struct PairHash {
        size_t operator()(const PairKey& k) const {
            return std::hash<std::string>()(k.a) ^
                   (std::hash<std::string>()(k.b) * 0x9e3779b97f4a7c15ull +
                    (std::hash<std::string>()(k.a) << 1));
        }
    };
    std::vector<std::string> tokens_;
    std::vector<int64_t> token_types_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> special_to_id_;
    std::vector<std::pair<std::string, int>> specials_by_len_;
    std::unordered_map<PairKey, int, PairHash> ranks_;
    std::array<std::string, 256> byte_to_encoded_;
    std::unordered_map<uint32_t, uint8_t> cpt_to_byte_;

    void bpe_word(const std::string& encoded_word, std::vector<int>& ids, std::string& err) const;
    std::vector<std::string> pretokenize(const std::string& text) const;
};

}  // namespace luonnotar::qwen4
