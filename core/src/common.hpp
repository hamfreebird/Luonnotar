#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace lnr {

inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) / a * a;
}

inline std::wstring widen_utf8(const std::string& s) {
#ifdef _WIN32
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int)s.size(), w.data(), n);
    return w;
#else
    return std::wstring(s.begin(), s.end());
#endif
}

inline std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(widen_utf8(s));
}

inline void store_error(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = msg.size() < cap - 1 ? msg.size() : cap - 1;
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

inline int store_text(char* buf, size_t cap, const std::string& text) {
    if (!buf || cap == 0) return 1;
    if (text.size() + 1 > cap) return 1;
    std::memcpy(buf, text.data(), text.size());
    buf[text.size()] = '\0';
    return 0;
}

}  // namespace lnr
