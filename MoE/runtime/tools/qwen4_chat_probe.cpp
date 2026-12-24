#include "luonnotar/qwen4_chat.hpp"
#include "luonnotar/qwen4_tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace luonnotar;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 5) {
        std::fprintf(stderr,
                     "usage: %s MODEL TEXT_OR_FILE [--prompt|--count|--ids]\n"
                     "       %s MODEL RECORDS_FILE --records [--prompt|--count|--ids]\n",
                     argv[0], argv[0]);
        return 2;
    }
    std::string input = argc >= 3 ? argv[2] : "你好，世界";
    std::ifstream file(input, std::ios::binary);
    if (file) {
        std::ostringstream ss;
        ss << file.rdbuf();
        input = ss.str();
    }
    gguf::Reader r;
    std::string err;
    if (!r.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    qwen4::Tokenizer tok;
    if (!tok.load(r, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<qwen4::ChatMessage> messages;
    std::string mode = argc >= 4 ? argv[3] : "--count";
    if (argc >= 4 && mode == "--records") {
        // Records are role \x1e content \x1e role \x1e content ...; this keeps
        // multi-message fixtures with newlines and tabs easy to test.
        std::vector<std::string> fields;
        size_t begin = 0;
        for (;;) {
            const size_t sep = input.find('\x1e', begin);
            if (sep == std::string::npos) {
                fields.push_back(input.substr(begin));
                break;
            }
            fields.push_back(input.substr(begin, sep - begin));
            begin = sep + 1;
        }
        if (fields.size() % 2 != 0) {
            std::fprintf(stderr, "--records needs role/content pairs separated by 0x1e\n");
            return 2;
        }
        for (size_t i = 0; i < fields.size(); i += 2) {
            messages.push_back({fields[i], fields[i + 1]});
        }
        mode = argc >= 5 ? argv[4] : "--count";
    } else {
        messages.push_back({"user", input});
    }
    std::string prompt = qwen4::render_chat(messages, "off", err);
    if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (mode == "--prompt") {
#ifdef _WIN32
        // Keep the rendered prompt's LF byte exact when redirected on Windows.
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        std::fwrite(prompt.data(), 1, prompt.size(), stdout);
        return 0;
    }
    std::vector<int> ids;
    if (!tok.encode(prompt, false, ids, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (mode == "--count") {
        std::printf("%zu\n", ids.size());
    } else if (mode == "--ids") {
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
    } else {
        std::fprintf(stderr, "unknown mode\n");
        return 2;
    }
    return 0;
}
