#include "luonnotar/qwen4_session.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace luonnotar;

static bool parse_tokens(const std::string& s, std::vector<int>& out) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find(',', p);
        if (e == std::string::npos) e = s.size();
        const std::string part = s.substr(p, e - p);
        if (!part.empty()) out.push_back(static_cast<int>(std::strtol(part.c_str(), nullptr, 10)));
        p = e + 1;
    }
    return !out.empty();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL --tokens ID,ID,... [--logits-out FILE] [--predict N]\n", argv[0]);
        return 2;
    }
    std::string tokens_s;
    std::string logits_out;
    int predict = 0;
    int n_ctx = 4096;
    bool trace_prompt = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--tokens" && i + 1 < argc) tokens_s = argv[++i];
        else if (std::string(argv[i]) == "--logits-out" && i + 1 < argc) logits_out = argv[++i];
        else if (std::string(argv[i]) == "--predict" && i + 1 < argc) predict = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--trace-prompt") trace_prompt = true;
        else if (std::string(argv[i]) == "--n-ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }
    std::vector<int> tokens;
    if (!parse_tokens(tokens_s, tokens)) {
        std::fprintf(stderr, "bad --tokens list\n");
        return 2;
    }
    qwen4::Model m;
    std::string err;
    if (!m.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    qwen4::Session s;
    if (!s.init(m, n_ctx, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<float> logits(static_cast<size_t>(m.hp.n_vocab));
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const int t = tokens[ti];
        if (!s.forward(t, logits.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (trace_prompt) {
            const int argmax = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::printf("trace pos=%zu argmax=%d\n", ti, argmax);
        }
    }
    auto print_top = [&](int pos) {
        std::vector<int> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 8, ids.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        std::printf("pos=%d argmax=%d top=", pos, ids[0]);
        for (int i = 0; i < 8; ++i) {
            std::printf("%s%d(%.4f)", i ? "," : "", ids[i], logits[ids[i]]);
        }
        std::printf("\n");
    };
    print_top(static_cast<int>(tokens.size()) - 1);
    if (!logits_out.empty()) {
        std::ofstream f(logits_out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        if (!f) { std::fprintf(stderr, "failed to write %s\n", logits_out.c_str()); return 1; }
    }
    for (int i = 0; i < predict; ++i) {
        const int next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf("generated %d\n", next);
        if (!s.forward(next, logits.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        print_top(s.n_past() - 1);
    }
    return 0;
}
