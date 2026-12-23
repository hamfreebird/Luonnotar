#include "luonnotar/mistral_chat.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace luonnotar::mistral;

// Tiny line protocol for tests: first line is reasoning_effort, following
// lines alternate role/content until EOF. This is only a debug probe.
int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s MESSAGES_TXT OUT_TXT\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1]);
    std::string effort;
    std::getline(in, effort);
    std::vector<ChatMessage> msgs;
    std::string role, content;
    while (std::getline(in, role) && std::getline(in, content)) {
        if (!content.empty() && content.back() == '\r') content.pop_back();
        msgs.push_back({role, content});
    }
    std::string err;
    const std::string out = render_chat(msgs, effort, err);
    if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::ofstream os(argv[2], std::ios::binary);
    os << out;
    return os ? 0 : 1;
}
