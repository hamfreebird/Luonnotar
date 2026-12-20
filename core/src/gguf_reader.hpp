#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace lnr {

struct GGUFValue {
    uint32_t type = 0;
    double num = 0.0;
    std::string str;
    bool is_string = false;
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;      // relative to data_start
    uint64_t abs_offset = 0;  // absolute file offset
    uint64_t n_elements = 0;
    uint64_t byte_size = 0;
};

class GGUFReader {
public:
    bool open(const std::filesystem::path& path, std::string& err);

    uint32_t version() const { return version_; }
    uint64_t tensor_count() const { return tensors_.size(); }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return file_size_; }

    const std::unordered_map<std::string, GGUFValue>& meta() const { return meta_; }
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }

    uint64_t get_u64(const std::string& key, uint64_t def) const;
    int64_t get_i64(const std::string& key, int64_t def) const;
    double get_f64(const std::string& key, double def) const;
    std::string get_string(const std::string& key, const std::string& def) const;
    bool has(const std::string& key) const;

    bool read_at(uint64_t abs_offset, void* dst, size_t n, std::string& err);

private:
    std::ifstream in_;
    std::unordered_map<std::string, GGUFValue> meta_;
    std::vector<GGUFTensorInfo> tensors_;
    uint32_t version_ = 0;
    uint64_t data_start_ = 0;
    uint64_t file_size_ = 0;
};

uint64_t ggml_type_size_bytes(uint32_t type, uint64_t n_elements, bool& ok);

}  // namespace lnr
