#include "luonnotar/mistral_model.hpp"

#include <cstdio>
#include <string>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) {
        std::fprintf(stderr, "mistral model open failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("{\n  \"architecture\": \"nemochonk\",\n");
    std::printf("  \"layers\": [\n");
    for (int il = 0; il < m.hp.n_layer_all; ++il) {
        const auto& l = m.layers[il];
        std::printf("    {\"layer\": %d, \"kind\": \"%s\", \"recurrent\": %s, \"moe\": %s, \"has_ffn\": %s, \"nextn\": %s",
                    il, mistral::layer_kind_name(m, il),
                    m.hp.is_recurrent[il] ? "true" : "false",
                    l.is_moe ? "true" : "false", l.has_ffn ? "true" : "false",
                    l.is_nextn ? "true" : "false");
        if (l.is_moe) {
            std::printf(", \"expert_pair_bytes\": %llu",
                        static_cast<unsigned long long>(m.expert_pair_bytes(il)));
        }
        std::printf("}%s\n", il + 1 == m.hp.n_layer_all ? "" : ",");
    }
    std::printf("  ],\n");
    std::printf("  \"all_required_tensors_present\": true,\n");
    std::printf("  \"open_ok\": true\n}\n");
    return 0;
}
