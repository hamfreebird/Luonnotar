#include "luonnotar/qwen4_tokenizer.hpp"

#include <algorithm>
#include <climits>

#include "qwen4_unicode_tables.inc"

namespace luonnotar::qwen4 {
namespace {

bool in_ranges(const qwen4_unicode::Range* ranges, size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (c < ranges[mid].lo) hi = mid;
        else if (c > ranges[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_letter(uint32_t c) {
    return in_ranges(qwen4_unicode::kLetterRanges, qwen4_unicode::kLetterRangesCount, c);
}
bool is_mark(uint32_t c) {
    return in_ranges(qwen4_unicode::kMarkRanges, qwen4_unicode::kMarkRangesCount, c);
}
bool is_number(uint32_t c) {
    return in_ranges(qwen4_unicode::kNumberRanges, qwen4_unicode::kNumberRangesCount, c);
}
bool is_space(uint32_t c) {
    return in_ranges(qwen4_unicode::kSpaceRanges, qwen4_unicode::kSpaceRangesCount, c);
}
bool is_letter_or_mark(uint32_t c) { return is_letter(c) || is_mark(c); }

struct CodePoint { uint32_t cp; size_t off; size_t len; };

std::vector<CodePoint> decode_utf8(const std::string& s) {
    std::vector<CodePoint> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        uint32_t cp = b;
        if (b >= 0xf0 && i + 3 < s.size()) {
            len = 4;
            cp = ((b & 7u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 63u) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 63u) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 63u);
        } else if (b >= 0xe0 && i + 2 < s.size()) {
            len = 3;
            cp = ((b & 15u) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 63u) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 63u);
        } else if (b >= 0xc0 && i + 1 < s.size()) {
            len = 2;
            cp = ((b & 31u) << 6) | (static_cast<unsigned char>(s[i + 1]) & 63u);
        }
        out.push_back({cp, i, len});
        i += len;
    }
    return out;
}

std::string utf8_of_cp(uint32_t c) {
    std::string s;
    if (c < 0x80) s.push_back(static_cast<char>(c));
    else if (c < 0x800) {
        s.push_back(static_cast<char>(0xc0 | (c >> 6)));
        s.push_back(static_cast<char>(0x80 | (c & 63)));
    } else if (c < 0x10000) {
        s.push_back(static_cast<char>(0xe0 | (c >> 12)));
        s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63)));
        s.push_back(static_cast<char>(0x80 | (c & 63)));
    } else {
        s.push_back(static_cast<char>(0xf0 | (c >> 18)));
        s.push_back(static_cast<char>(0x80 | ((c >> 12) & 63)));
        s.push_back(static_cast<char>(0x80 | ((c >> 6) & 63)));
        s.push_back(static_cast<char>(0x80 | (c & 63)));
    }
    return s;
}

size_t contraction_len(const std::vector<CodePoint>& cps, size_t i) {
    if (i >= cps.size() || cps[i].cp != '\'') return 0;
    if (i + 1 >= cps.size()) return 0;
    uint32_t a = cps[i + 1].cp;
    auto lower = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    a = lower(a);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (i + 2 >= cps.size()) return 0;
    const uint32_t b = lower(cps[i + 2].cp);
    if ((a == 'r' || a == 'v') && b == 'e') return 3;
    if (a == 'l' && b == 'l') return 3;
    return 0;
}

}  // namespace

bool Tokenizer::load(const gguf::Reader& r, std::string& err) {
    tokens_ = r.get_string_array("tokenizer.ggml.tokens");
    const auto merges = r.get_string_array("tokenizer.ggml.merges");
    const auto types = r.get_i64_array("tokenizer.ggml.token_type");
    if (tokens_.size() != 248320 || merges.size() != 247587 || types.size() != tokens_.size()) {
        err = "tokenizer: unexpected Qwen4 GGUF vocab geometry";
        return false;
    }
    if (r.get_string("tokenizer.ggml.pre") != "qwen4") {
        err = "tokenizer: tokenizer.ggml.pre is not qwen4";
        return false;
    }
    token_to_id_.clear();
    special_to_id_.clear();
    specials_by_len_.clear();
    ranks_.clear();
    token_types_ = types;
    cpt_to_byte_.clear();
    cpt_to_byte_.reserve(300);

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
    if (ranks_.empty()) {
        err = "tokenizer: empty merge ranks";
        return false;
    }
    return true;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    const auto cps = decode_utf8(text);
    std::vector<std::string> pieces;
    const size_t n = cps.size();
    size_t i = 0;
    auto emit = [&](size_t begin, size_t end) {
        pieces.push_back(text.substr(cps[begin].off,
                                     cps[end - 1].off + cps[end - 1].len - cps[begin].off));
    };
    while (i < n) {
        const uint32_t c = cps[i].cp;

        // Alternative 1: English contraction suffix.
        const size_t clen = contraction_len(cps, i);
        if (clen > 0) {
            emit(i, i + clen);
            i += clen;
            continue;
        }

        // Alternative 2: optional one non-letter/number/newline prefix, then
        // a run of Unicode letters/marks.
        size_t letter_begin = n;
        if (is_letter_or_mark(c)) {
            letter_begin = i;
        } else if (c != '\r' && c != '\n' && !is_letter(c) && !is_number(c) &&
                   i + 1 < n && is_letter_or_mark(cps[i + 1].cp)) {
            letter_begin = i + 1;
        }
        if (letter_begin < n) {
            size_t j = letter_begin;
            while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // Alternative 3: exactly one Unicode number code point.
        if (is_number(c)) {
            emit(i, i + 1);
            ++i;
            continue;
        }

        // Alternative 4: optional ASCII space, a run of punctuation/symbols,
        // then any trailing CR/LF characters.
        {
            size_t s = i;
            if (c == ' ' && i + 1 < n && !is_space(cps[i + 1].cp) &&
                !is_letter_or_mark(cps[i + 1].cp) && !is_number(cps[i + 1].cp)) {
                s = i + 1;
            }
            if (s < n && !is_space(cps[s].cp) && !is_letter_or_mark(cps[s].cp) &&
                !is_number(cps[s].cp)) {
                size_t j = s + 1;
                while (j < n && !is_space(cps[j].cp) && !is_letter_or_mark(cps[j].cp) &&
                       !is_number(cps[j].cp)) {
                    ++j;
                }
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
                emit(i, j);
                i = j;
                continue;
            }
        }

        // Alternative 5: whitespace that contains a newline, ending at the
        // last CR/LF in the run.
        if (is_space(c)) {
            size_t j = i + 1;
            bool has_newline = (c == '\r' || c == '\n');
            while (j < n && is_space(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') has_newline = true;
                ++j;
            }
            if (has_newline) {
                size_t end = j;
                while (end > i && cps[end - 1].cp != '\r' && cps[end - 1].cp != '\n') --end;
                emit(i, end);
                i = end;
                continue;
            }

            // Alternative 6: whitespace not followed by non-whitespace. Since
            // the run has no newline and is maximal, this is the whole run at
            // end of text, or all but the final whitespace otherwise.
            if (j == n) {
                emit(i, j);
                i = j;
                continue;
            }
            if (j - i >= 2) {
                emit(i, j - 1);
                i = j - 1;
                continue;
            }

            // Alternative 7: a single whitespace character before a word.
            emit(i, j);
            i = j;
            continue;
        }

        // Fallback: one code point. The pattern covers every category, but
        // keep a safe progress guarantee for malformed UTF-8.
        emit(i, i + 1);
        ++i;
    }
    return pieces;
}

void Tokenizer::bpe_word(const std::string& word, std::vector<int>& ids, std::string& err) const {
    if (word.empty()) return;
    // qwen4 sets ignore_merges: a pre-token that is already a vocabulary
    // entry is emitted directly without running the BPE merge loop.
    const auto direct = token_to_id_.find(word);
    if (direct != token_to_id_.end()) {
        ids.push_back(direct->second);
        return;
    }
    std::vector<std::string> sym;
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
            err = "tokenizer: no token for Qwen4 BPE piece";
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
            len = 4;
            cp = ((b & 7u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 63u) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 63u) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 63u);
        } else if (b >= 0xe0 && i + 2 < s.size()) {
            len = 3;
            cp = ((b & 15u) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 63u) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 63u);
        } else if (b >= 0xc0 && i + 1 < s.size()) {
            len = 2;
            cp = ((b & 31u) << 6) | (static_cast<unsigned char>(s[i + 1]) & 63u);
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
    if (tokens_.empty()) {
        err = "tokenizer: not loaded";
        return false;
    }
    ids.clear();
    // Qwen4's metadata has add_bos_token=false and no bos_token_id. The chat
    // template starts with <|im_start|>, not a BOS token.
    (void)add_bos;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_len = 0;
        int best_id = -1;
        for (const auto& s : specials_by_len_) {
            if (s.first.size() <= best_len || pos + s.first.size() > text.size()) continue;
            if (text.compare(pos, s.first.size(), s.first) == 0) {
                best_len = s.first.size();
                best_id = s.second;
                break;
            }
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

}  // namespace luonnotar::qwen4
