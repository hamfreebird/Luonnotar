#include "luonnotar/mistral_chat.hpp"

namespace luonnotar::mistral {

std::string render_chat(const std::vector<ChatMessage>& messages,
                        const std::string& reasoning_effort, std::string& err) {
    if (reasoning_effort != "low" && reasoning_effort != "high" && reasoning_effort != "max") {
        err = "reasoning_effort must be low, high or max";
        return {};
    }
    std::string out = "<s>";
    bool first_user = true;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "system") {
            out += "[SYSTEM_PROMPT]";
            out += m.content;
            out += "[/SYSTEM_PROMPT]";
        } else if (m.role == "user") {
            if (first_user) {
                out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"";
                out += reasoning_effort;
                out += "\"}[/MODEL_SETTINGS]";
                first_user = false;
            }
            if (i == 0 || messages[i - 1].role != "user") out += "[INST]";
            out += m.content;
            if (i + 1 == messages.size() || messages[i + 1].role != "user") out += "[/INST]";
        } else if (m.role == "assistant") {
            out += m.content;
            out += "</s>";
        } else if (m.role == "tool") {
            err = "tool messages are not supported by this text-only renderer";
            return {};
        } else {
            err = "unsupported chat role: " + m.role;
            return {};
        }
    }
    return out;
}

} // namespace luonnotar::mistral
