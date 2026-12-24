#include "luonnotar/mistral_model.hpp"

#include <cstdio>
#include <string>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    gguf::Reader r;
    std::string err;
    if (!r.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    auto tokens = r.get_string_array("tokenizer.ggml.tokens");
    auto merges = r.get_string_array("tokenizer.ggml.merges");
    auto types = r.get_i64_array("tokenizer.ggml.token_type");
    std::printf("tokens=%zu merges=%zu types=%zu\n", tokens.size(), merges.size(), types.size());
    for (int id : {0, 1, 2, 11, 1035, 2599, 9056, 1460, 248046}) {
        if (id >= 0 && id < static_cast<int>(tokens.size())) {
            std::string esc;
            for (unsigned char c : tokens[static_cast<size_t>(id)]) {
                if (c >= 32 && c < 127 && c != '\\') esc.push_back(static_cast<char>(c));
                else { char b[8]; std::snprintf(b, sizeof(b), "\\x%02x", c); esc += b; }
            }
            std::printf("tok[%d] type=%lld len=%zu esc=%s\n", id,
                        id < static_cast<int>(types.size()) ? (long long)types[static_cast<size_t>(id)] : -1LL,
                        tokens[static_cast<size_t>(id)].size(), esc.c_str());
        }
    }
    for (int i = 0; i < 12 && i < static_cast<int>(merges.size()); ++i) {
        std::printf("merge[%d]=%s\n", i, merges[static_cast<size_t>(i)].c_str());
    }
    return 0;
}
