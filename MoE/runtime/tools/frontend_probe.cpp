#include "luonnotar/mistral_frontend.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s MODEL TOKEN OUTDIR\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    const int token = std::stoi(argv[2]);
    const std::string dir = argv[3];
    std::vector<float> emb(static_cast<size_t>(m.hp.n_embd));
    if (!mistral::embedding_row(m, token, emb.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    {
        std::ofstream f(dir + "/embedding.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(emb.data()), static_cast<std::streamsize>(emb.size() * sizeof(float)));
    }
    std::vector<float> streams(static_cast<size_t>(m.hp.n_stream * m.hp.n_embd));
    for (int s = 0; s < m.hp.n_stream; ++s) {
        std::copy(emb.begin(), emb.end(), streams.begin() + static_cast<size_t>(s * m.hp.n_embd));
    }
    std::vector<float> out(static_cast<size_t>(m.hp.n_embd));
    if (!mistral::stream_read(m, *m.layers[0].hc_attn_read, *m.layers[0].attn_norm,
                              streams.data(), out.data(), err)) {
        std::fprintf(stderr, "stream_read failed: %s\n", err.c_str()); return 1;
    }
    {
        std::ofstream f(dir + "/layer0_attn_input.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    }
    return 0;
}
