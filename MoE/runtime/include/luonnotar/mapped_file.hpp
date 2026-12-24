#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace luonnotar {

// Read-only mapping of the original model file. The file is never modified.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::filesystem::path& path, std::string& err);
    void close();
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
};

} // namespace luonnotar
