#include "luonnotar/quant.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar::quant;

static bool parse_type(const char* s, Type& out) {
    const std::string t = s;
    if (t == "F32") { out = Type::F32; return true; }
    if (t == "F16") { out = Type::F16; return true; }
    if (t == "Q5_0") { out = Type::Q5_0; return true; }
    if (t == "Q4_K") { out = Type::Q4_K; return true; }
    if (t == "Q6_K") { out = Type::Q6_K; return true; }
    if (t == "BF16") { out = Type::BF16; return true; }
    if (t == "MXFP4") { out = Type::MXFP4; return true; }
    return false;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s TYPE INPUT_BLOCKS OUTPUT_F32 ELEMENTS\n", argv[0]);
        return 2;
    }
    Type type;
    if (!parse_type(argv[1], type)) {
        std::fprintf(stderr, "unsupported type: %s\n", argv[1]);
        return 2;
    }
    const long long n = std::atoll(argv[4]);
    if (n < 0 || !is_supported(type)) return 2;
    const size_t in_bytes = row_bytes(type, n);
    if (in_bytes == 0) {
        std::fprintf(stderr, "element count not divisible by block\n");
        return 2;
    }
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<uint8_t> src(in_bytes);
    in.read(reinterpret_cast<char*>(src.data()), (std::streamsize)in_bytes);
    if ((size_t)in.gcount() != in_bytes) {
        std::fprintf(stderr, "short input: got %lld expected %zu\n", (long long)in.gcount(), in_bytes);
        return 3;
    }
    std::vector<float> dst((size_t)n);
    if (!dequantize_row(type, src.data(), dst.data(), n)) {
        std::fprintf(stderr, "dequantize failed\n");
        return 4;
    }
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(dst.data()), (std::streamsize)(dst.size() * sizeof(float)));
    if (!out) return 5;
    return 0;
}
