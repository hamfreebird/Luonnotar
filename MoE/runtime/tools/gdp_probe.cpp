#include "luonnotar/mistral_gdp.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: %s MODEL LAYER X0_F32 X1_F32 OUT0_F32 OUT1_F32 [TRACE_DIR]\n", argv[0]);
        return 2;
    }
    mistral::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    const int il = std::stoi(argv[2]);
    const int n = m.hp.n_embd;
    std::vector<float> x0(static_cast<size_t>(n)), x1(static_cast<size_t>(n));
    auto load = [&](const char* path, std::vector<float>& v) -> bool {
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        return static_cast<size_t>(f.gcount()) == v.size() * sizeof(float);
    };
    if (!load(argv[3], x0) || !load(argv[4], x1)) { std::fprintf(stderr, "short input\n"); return 1; }
    mistral::GdpState st;
    st.reset(16896, 24, 128);
    std::vector<float> y0(static_cast<size_t>(n)), y1(static_cast<size_t>(n));
    auto save_trace = [&](int idx, const mistral::GdpTrace& trace) {
        if (argc != 8) return;
        const std::string d = argv[7];
        const std::string p = "gdp" + std::to_string(idx) + "_";
        auto save = [&](const char* name, const std::vector<float>& v) {
            std::ofstream f(d + "/" + p + name, std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        };
        save("qpart.bin", trace.qpart); save("kpart.bin", trace.kpart);
        save("vpart.bin", trace.vpart); save("mixed.bin", trace.mixed);
        save("qn.bin", trace.qn); save("kn.bin", trace.kn);
        save("beta.bin", trace.beta); save("g.bin", trace.g);
        save("gdn_out.bin", trace.gdn_out);
    };
    mistral::GdpTrace trace;
    if (!mistral::gdp_forward(m, il, x0.data(), st, y0.data(), err, argc == 8 ? &trace : nullptr)) { std::fprintf(stderr, "gdp0 failed: %s\n", err.c_str()); return 1; }
    save_trace(0, trace);
    if (!mistral::gdp_forward(m, il, x1.data(), st, y1.data(), err, argc == 8 ? &trace : nullptr)) { std::fprintf(stderr, "gdp1 failed: %s\n", err.c_str()); return 1; }
    save_trace(1, trace);
    for (int i = 0; i < 2; ++i) {
        std::ofstream out(argv[5 + i], std::ios::binary);
        const auto& y = i == 0 ? y0 : y1;
        out.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
        if (!out) return 1;
    }
    return 0;
}
