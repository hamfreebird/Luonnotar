#include "luonnotar/qwen4_tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: %s MODEL TEXT_OR_FILE [--count|--pieces]\n", argv[0]);
        return 2;
    }
    gguf::Reader r;
    std::string err;
    if (!r.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    qwen4::Tokenizer tok;
    if (!tok.load(r, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::string input = argv[2];
    std::ifstream file(argv[2], std::ios::binary);
    if (file) {
        std::ostringstream ss;
        ss << file.rdbuf();
        input = ss.str();
    }
    if (argc == 4 && std::string(argv[3]) == "--pieces") {
        for (const auto& p : tok.split_pieces(input)) std::printf("[%s]", p.c_str());
        std::printf("\n");
        return 0;
    }
    std::vector<int> ids;
    if (!tok.encode(input, false, ids, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (argc == 4 && std::string(argv[3]) == "--count") {
        std::printf("%zu\n", ids.size());
        return 0;
    }
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
    std::printf("\n");
    return 0;
}
