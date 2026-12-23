#include "luonnotar/mistral_session.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: %s MODEL TOKEN[,TOKEN...] OUT_PREFIX [LOGITS_TAG]\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    mistral::Session s;
    if (!s.init(m, err)) { std::fprintf(stderr, "init failed: %s\n", err.c_str()); return 1; }
    if (const char* dump = std::getenv("LUONNOTAR_DUMP_DIR")) s.set_dump_dir(dump);
    std::string list = argv[2];
    size_t p = 0;
    int idx = 0;
    while (p <= list.size()) {
        const size_t q = list.find(',', p);
        const int tok = std::stoi(list.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (!s.forward_token(tok, err)) { std::fprintf(stderr, "forward token %d failed: %s\n", tok, err.c_str()); return 1; }
        std::fprintf(stderr, "forwarded token %d step %d\n", tok, s.position());
        if (argc == 5) {
            std::vector<float> logits;
            if (!s.compute_logits(logits, err)) { std::fprintf(stderr, "logits failed: %s\n", err.c_str()); return 1; }
            const std::string path = std::string(argv[3]) + std::to_string(idx) + ".bin";
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        ++idx;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return 0;
}
