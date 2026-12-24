#pragma once

#include <string>
#include <vector>

namespace luonnotar::qwen4 {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Text-only equivalent of the GGUF Qwen4 chat template. Tools, vision and
// explicit reasoning content are rejected (not part of the strict text task).
// reasoning_effort must be "off" for the strict benchmark protocol.
std::string render_chat(const std::vector<ChatMessage>& messages,
                        const std::string& reasoning_effort, std::string& err);

}  // namespace luonnotar::qwen4
