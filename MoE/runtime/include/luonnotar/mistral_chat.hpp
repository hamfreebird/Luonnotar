#pragma once

#include <string>
#include <vector>

namespace luonnotar::mistral {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Text-only template equivalent to the GGUF chat template for normal chat
// messages. Tools/vision are intentionally rejected (out of scope for this
// text benchmark). reasoning_effort is one of low/high/max like the model.
std::string render_chat(const std::vector<ChatMessage>& messages,
                        const std::string& reasoning_effort, std::string& err);

} // namespace luonnotar::mistral
