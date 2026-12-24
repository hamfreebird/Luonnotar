#include "luonnotar/qwen4_chat.hpp"

#include <cctype>

namespace luonnotar::qwen4 {
namespace {

std::string trim_copy(const std::string& s) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    return s.substr(lo, hi - lo);
}

void append_im_start(std::string& out, const std::string& role) {
    out += "<|im_start|>";
    out += role;
    out += "\n";
}

}  // namespace

std::string render_chat(const std::vector<ChatMessage>& messages,
                        const std::string& reasoning_effort, std::string& err) {
    if (reasoning_effort != "off") {
        err = "the strict Qwen4 text renderer supports only reasoning_effort=off";
        return {};
    }
    std::string out;
    out += "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
    for (const auto& m : messages) {
        std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            append_im_start(out, role);
            out += m.content;
            out += "<|im_end|>\n";
        } else if (role == "assistant") {
            append_im_start(out, "assistant");
            // Qwen4 defaults to preserving thinking. In the strict protocol
            // thinking is off, so historical assistant turns take the empty
            // <think></think> block and the trimmed visible content.
            out += "<think></think>";
            out += trim_copy(m.content);
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            err = "tool messages are not supported by the Qwen4 text renderer";
            return {};
        } else {
            err = "unsupported chat role: " + m.role;
            return {};
        }
    }
    out += "<|im_start|>assistant\n<think></think>";
    return out;
}

}  // namespace luonnotar::qwen4
