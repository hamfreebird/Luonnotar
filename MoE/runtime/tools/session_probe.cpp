#include "luonnotar/mistral_session.hpp"

#include <cstdio>
#include <cstdlib>
#include <chrono>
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
    if (std::getenv("LUONNOTAR_FORWARD_BATCH")) {
        std::vector<int> batch_tokens;
        if (!list.empty() && list[0] == '@') {
            std::ifstream tf(list.substr(1), std::ios::binary);
            std::string data((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            int cur = -1;
            for (char ch : data) {
                if (ch >= '0' && ch <= '9') cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
                else if (cur >= 0) { batch_tokens.push_back(cur); cur = -1; }
            }
            if (cur >= 0) batch_tokens.push_back(cur);
        } else {
            size_t q = 0;
            while (q <= list.size()) {
                const size_t c = list.find(',', q);
                batch_tokens.push_back(std::stoi(list.substr(q, c == std::string::npos ? std::string::npos : c - q)));
                if (c == std::string::npos) break;
                q = c + 1;
            }
        }
        if (const char* limit = std::getenv("LUONNOTAR_PREFILL_LIMIT")) {
            const size_t lim = static_cast<size_t>(std::strtoull(limit, nullptr, 10));
            if (lim > 0 && batch_tokens.size() > lim) batch_tokens.resize(lim);
        }
        auto b0 = std::chrono::steady_clock::now();
        const char* lmc = std::getenv("LUONNOTAR_LAYER_MAJOR");
        if (lmc) {
            if (!s.forward_tokens_layer_major(batch_tokens, std::atoi(lmc), err)) {
                std::fprintf(stderr, "layer-major forward failed: %s\n", err.c_str()); return 1;
            }
        } else if (!s.forward_tokens(batch_tokens, err)) {
            std::fprintf(stderr, "batch forward failed: %s\n", err.c_str()); return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count();
        std::fprintf(stderr, "batch_forward tokens=%zu step=%d ms=%.2f\n", batch_tokens.size(), s.position(), ms);
        if (argc == 5) {
            std::vector<float> logits;
            if (!s.compute_logits(logits, err)) { std::fprintf(stderr, "logits failed: %s\n", err.c_str()); return 1; }
            const std::string path = std::string(argv[3]) + "0.bin";
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        return 0;
    }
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
