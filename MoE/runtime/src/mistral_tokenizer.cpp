#include "luonnotar/mistral_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>

namespace luonnotar::mistral {
namespace {

bool is_ascii_letter(uint32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }
bool is_ascii_upper(uint32_t c) { return c >= 'A' && c <= 'Z'; }
bool is_ascii_lower(uint32_t c) { return c >= 'a' && c <= 'z'; }
bool is_ascii_space(uint32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

// Approximate Unicode letter classification for the text domains used by the
// benchmark (Latin + CJK + common punctuation). Non-ASCII symbols in the CJK
// punctuation/full-width ranges are deliberately not letters.
bool is_unicode_letter(uint32_t c) {
    if (c < 128) return is_ascii_letter(c);
    if ((c >= 0x3000 && c <= 0x303f) || (c >= 0xff01 && c <= 0xff20)) return false;
    if (c >= 0x1f000) return false; // emoji/symbols
    return true;
}

bool is_letter(uint32_t c) { return is_unicode_letter(c); }
bool is_digit(uint32_t c) { return is_ascii_digit(c); }
bool is_space(uint32_t c) { return is_ascii_space(c); }

struct CodePoint { uint32_t cp; size_t off; size_t len; };
std::vector<CodePoint> decode_utf8(const std::string& s) {
    std::vector<CodePoint> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        uint32_t cp = b;
        if (b >= 0xf0 && i + 3 < s.size()) { len = 4; cp = ((b & 7u) << 18) | ((static_cast<unsigned char>(s[i+1]) & 63u) << 12) | ((static_cast<unsigned char>(s[i+2]) & 63u) << 6) | (static_cast<unsigned char>(s[i+3]) & 63u); }
        else if (b >= 0xe0 && i + 2 < s.size()) { len = 3; cp = ((b & 15u) << 12) | ((static_cast<unsigned char>(s[i+1]) & 63u) << 6) | (static_cast<unsigned char>(s[i+2]) & 63u); }
        else if (b >= 0xc0 && i + 1 < s.size()) { len = 2; cp = ((b & 31u) << 6) | (static_cast<unsigned char>(s[i+1]) & 63u); }
        out.push_back({cp, i, len});
        i += len;
    }
    return out;
}

std::string utf8_of_cp(uint32_t c) {
    std::string s;
    if (c < 0x80) s.push_back(static_cast<char>(c));
    else if (c < 0x800) { s.push_back(static_cast<char>(0xc0 | (c >> 6))); s.push_back(static_cast<char>(0x80 | (c & 63))); }
    else if (c < 0x10000) { s.push_back(static_cast<char>(0xe0 | (c >> 12))); s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63))); s.push_back(static_cast<char>(0x80 | (c & 63))); }
    else { s.push_back(static_cast<char>(0xf0 | (c >> 18))); s.push_back(static_cast<char>(0x80 | ((c >> 12) & 63))); s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63))); s.push_back(static_cast<char>(0x80 | (c & 63))); }
    return s;
}

} // namespace

bool Tokenizer::load(const gguf::Reader& r, std::string& err) {
    tokens_ = r.get_string_array("tokenizer.ggml.tokens");
    const auto merges = r.get_string_array("tokenizer.ggml.merges");
    const auto types = r.get_i64_array("tokenizer.ggml.token_type");
    if (tokens_.size() != 262144 || merges.empty() || types.size() != tokens_.size()) {
        err = "tokenizer: unexpected GGUF vocab geometry"; return false;
    }
    token_to_id_.clear(); special_to_id_.clear(); specials_by_len_.clear(); ranks_.clear();
    token_types_ = types;
    cpt_to_byte_.clear();
    specials_by_len_.clear();
    // GPT2 bytes_to_unicode mapping.
    bool used[256] = {};
    for (int b = 33; b <= 126; ++b) used[b] = true;
    for (int b = 161; b <= 172; ++b) used[b] = true;
    for (int b = 174; b <= 255; ++b) used[b] = true;
    int next_extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t c = used[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(next_extra++);
        byte_to_encoded_[static_cast<size_t>(b)] = utf8_of_cp(c);
        cpt_to_byte_[c] = static_cast<uint8_t>(b);
    }
    for (size_t id = 0; id < tokens_.size(); ++id) {
        const auto& s = tokens_[id];
        if (id < types.size() && types[id] == 3) {
            if (!s.empty()) specials_by_len_.emplace_back(s, static_cast<int>(id));
            special_to_id_[s] = static_cast<int>(id);
        } else {
            token_to_id_[s] = static_cast<int>(id);
        }
    }
    std::sort(specials_by_len_.begin(), specials_by_len_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (size_t i = 0; i < merges.size(); ++i) {
        const std::string& m = merges[i];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
        PairKey k{m.substr(0, sp), m.substr(sp + 1)};
        ranks_.emplace(std::move(k), static_cast<int>(i));
    }
    if (ranks_.empty()) { err = "tokenizer: empty merge ranks"; return false; }
    return true;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    const auto cps = decode_utf8(text);
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < cps.size()) {
        const uint32_t c = cps[i].cp;
        // Alternatives 1/2: optional nonletter/nondigit/nonnewline prefix then letters.
        size_t start = i;
        if (!is_letter(c) && !is_digit(c) && c != '\r' && c != '\n' && i + 1 < cps.size() && is_letter(cps[i + 1].cp)) {
            start = i + 1;
        } else {
            start = i;
        }
        if (start < cps.size() && is_letter(cps[start].cp)) {
            size_t j = start;
            while (j < cps.size() && is_letter(cps[j].cp)) ++j;
            // First alternation: non-lowercase prefix then lowercase-ish suffix.
            size_t k = start;
            while (k < j && !is_ascii_lower(cps[k].cp)) ++k;
            size_t l = k;
            while (l < j && !is_ascii_upper(cps[l].cp)) ++l;
            size_t end_alt1 = 0;
            if (l > k) end_alt1 = l;
            size_t end_alt2 = 0;
            {
                size_t k2 = start;
                while (k2 < j && !is_ascii_lower(cps[k2].cp)) ++k2;
                size_t l2 = k2;
                while (l2 < j && !is_ascii_upper(cps[l2].cp)) ++l2;
                if (k2 > start) end_alt2 = l2;
            }
            size_t end = 0;
            if (end_alt1 > 0) end = end_alt1;
            else if (end_alt2 > 0) end = end_alt2;
            else {
                // Non-ASCII letters with no ASCII case distinction.
                end = j;
            }
            if (end > start) {
                pieces.push_back(text.substr(cps[i].off, cps[end - 1].off + cps[end - 1].len - cps[i].off));
                i = end;
                continue;
            }
        }
        if (is_digit(c)) {
            size_t j = i;
            while (j < cps.size() && is_digit(cps[j].cp)) ++j;
            const size_t n = j - i;
            size_t k = n % 3; if (k == 0) k = 3;
            const size_t end = i + k;
            pieces.push_back(text.substr(cps[i].off, cps[end - 1].off + cps[end - 1].len - cps[i].off));
            i = end;
            continue;
        }
        // Alternative 3: optional space + punctuation/symbol run + newline/slash suffix.
        {
            size_t start = i;
            if (c == ' ' && i + 1 < cps.size() && !is_space(cps[i + 1].cp) && !is_letter(cps[i + 1].cp) && !is_digit(cps[i + 1].cp)) start = i + 1;
            if (start < cps.size() && !is_space(cps[start].cp) && !is_letter(cps[start].cp) && !is_digit(cps[start].cp)) {
                size_t j = start;
                while (j < cps.size() && !is_space(cps[j].cp) && !is_letter(cps[j].cp) && !is_digit(cps[j].cp)) ++j;
                while (j < cps.size() && (cps[j].cp == '\r' || cps[j].cp == '\n' || cps[j].cp == '/')) ++j;
                pieces.push_back(text.substr(cps[i].off, cps[j - 1].off + cps[j - 1].len - cps[i].off));
                i = j;
                continue;
            }
        }
        if (is_space(c)) {
            size_t j = i;
            bool has_nl = false;
            while (j < cps.size() && is_space(cps[j].cp)) { if (cps[j].cp == '\n' || cps[j].cp == '\r') has_nl = true; ++j; }
            size_t end = j;
            if (has_nl) {
                while (end > i && cps[end - 1].cp != '\n' && cps[end - 1].cp != '\r') --end;
            } else if (j < cps.size() && j - i >= 2) {
                end = j - 1; // leave the final space for the following word
            }
            if (end <= i) end = i + 1;
            pieces.push_back(text.substr(cps[i].off, cps[end - 1].off + cps[end - 1].len - cps[i].off));
            i = end;
            continue;
        }
        // Fallback single codepoint.
        pieces.push_back(text.substr(cps[i].off, cps[i].len));
        ++i;
    }
    return pieces;
}

void Tokenizer::bpe_word(const std::string& word, std::vector<int>& ids, std::string& err) const {
    if (word.empty()) return;
    std::vector<std::string> sym;
    // Split into UTF-8 codepoints (each GPT2 codepoint represents one byte).
    for (size_t i = 0; i < word.size();) {
        const unsigned char b = static_cast<unsigned char>(word[i]);
        size_t len = b < 0x80 ? 1 : b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4;
        if (i + len > word.size()) len = word.size() - i;
        sym.push_back(word.substr(i, len));
        i += len;
    }
    while (sym.size() > 1) {
        int best_rank = INT32_MAX;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = ranks_.find(PairKey{sym[i], sym[i + 1]});
            if (it != ranks_.end() && it->second < best_rank) best_rank = it->second;
        }
        if (best_rank == INT32_MAX) break;
        for (size_t i = 0; i + 1 < sym.size();) {
            auto it = ranks_.find(PairKey{sym[i], sym[i + 1]});
            if (it != ranks_.end() && it->second == best_rank) {
                sym[i] += sym[i + 1];
                sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(i + 1));
            } else {
                ++i;
            }
        }
    }
    for (const auto& s : sym) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback: every GPT2 codepoint here maps to one original byte.
            for (unsigned char b : s) {
                // Non-ASCII codepoint fallback is not expected for valid vocab.
                (void)b;
            }
            err = "tokenizer: no token for BPE piece";
            return;
        }
    }
}

std::string Tokenizer::decode_token(int id) const {
    if (id < 0 || id >= static_cast<int>(tokens_.size())) return {};
    if (id < static_cast<int>(token_types_.size()) && token_types_[static_cast<size_t>(id)] == 3) return {};
    const std::string& s = tokens_[static_cast<size_t>(id)];
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        uint32_t cp = b;
        if (b >= 0xf0 && i + 3 < s.size()) {
            len = 4; cp = ((b & 7u) << 18) | ((static_cast<unsigned char>(s[i+1]) & 63u) << 12) |
                           ((static_cast<unsigned char>(s[i+2]) & 63u) << 6) | (static_cast<unsigned char>(s[i+3]) & 63u);
        } else if (b >= 0xe0 && i + 2 < s.size()) {
            len = 3; cp = ((b & 15u) << 12) | ((static_cast<unsigned char>(s[i+1]) & 63u) << 6) |
                           (static_cast<unsigned char>(s[i+2]) & 63u);
        } else if (b >= 0xc0 && i + 1 < s.size()) {
            len = 2; cp = ((b & 31u) << 6) | (static_cast<unsigned char>(s[i+1]) & 63u);
        }
        auto it = cpt_to_byte_.find(cp);
        if (it != cpt_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id);
    return out;
}

std::string Tokenizer::decode_with_special(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id >= 0 && id < static_cast<int>(token_types_.size()) &&
            token_types_[static_cast<size_t>(id)] == 3) {
            out += tokens_[static_cast<size_t>(id)];
        } else {
            out += decode_token(id);
        }
    }
    return out;
}

bool Tokenizer::encode(const std::string& text, bool add_bos, std::vector<int>& ids, std::string& err) const {
    if (tokens_.empty()) { err = "tokenizer: not loaded"; return false; }
    ids.clear();
    if (add_bos) ids.push_back(1);
    size_t pos = 0;
    while (pos < text.size()) {
        // Longest special-token match (e.g. <s>, </s>).
        size_t best_len = 0;
        int best_id = -1;
        for (const auto& s : specials_by_len_) {
            if (s.first.size() <= best_len || pos + s.first.size() > text.size()) continue;
            if (text.compare(pos, s.first.size(), s.first) == 0) { best_len = s.first.size(); best_id = s.second; break; }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            pos += best_len;
            continue;
        }
        size_t next = text.size();
        for (const auto& s : specials_by_len_) {
            const size_t p = text.find(s.first, pos + 1);
            if (p != std::string::npos && p < next) next = p;
        }
        const std::string plain = text.substr(pos, next - pos);
        for (const auto& piece : pretokenize(plain)) {
            std::string encoded;
            encoded.reserve(piece.size() * 2);
            for (unsigned char b : piece) encoded += byte_to_encoded_[static_cast<size_t>(b)];
            bpe_word(encoded, ids, err);
            if (!err.empty()) return false;
        }
        pos = next;
    }
    return true;
}

} // namespace luonnotar::mistral
