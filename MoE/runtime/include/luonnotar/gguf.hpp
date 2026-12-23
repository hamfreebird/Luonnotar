#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace luonnotar::gguf {

enum class Type : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct Value {
    Type type = Type::UINT8;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string str;
    std::vector<Value> arr;

    bool is_number() const;
    uint64_t as_u64(uint64_t def = 0) const;
    int64_t as_i64(int64_t def = 0) const;
    double as_f64(double def = 0.0) const;
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id = 0;
    uint64_t offset = 0;      // relative to data_offset
    uint64_t abs_offset = 0;  // absolute file offset
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;
};

struct FileInfo {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;
    uint64_t metadata_end = 0;
    uint64_t tensor_info_end = 0;
};

class Reader {
public:
    bool open(const std::filesystem::path& path, std::string& err, bool load_arrays = true);

    const FileInfo& file_info() const { return file_; }
    const std::unordered_map<std::string, Value>& metadata() const { return meta_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    const Value* find(const std::string& key) const;
    bool has(const std::string& key) const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    int64_t get_i64(const std::string& key, int64_t def = 0) const;
    double get_f64(const std::string& key, double def = 0.0) const;
    std::string get_string(const std::string& key, const std::string& def = "") const;
    bool get_bool(const std::string& key, bool def = false) const;
    std::vector<uint64_t> get_u64_array(const std::string& key) const;
    std::vector<int64_t> get_i64_array(const std::string& key) const;
    std::vector<std::string> get_string_array(const std::string& key) const;

    const TensorInfo* tensor(const std::string& name) const;
    std::filesystem::path path() const { return path_; }

    // Reads from the already-indexed original file. No ggml runtime is involved.
    bool read_tensor(const TensorInfo& t, uint64_t rel_offset, void* dst, size_t n, std::string& err) const;

private:
    std::filesystem::path path_;
    FileInfo file_;
    std::unordered_map<std::string, Value> meta_;
    std::vector<TensorInfo> tensors_;
    bool load_arrays_ = true;
};

// GGML quantized storage sizes. This is only a format/blob reader; execution
// kernels live in the Luonnotar runtime.
uint64_t type_block_elements(uint32_t type_id);
uint64_t type_block_bytes(uint32_t type_id);
bool type_size_bytes(uint32_t type_id, uint64_t n_elements, uint64_t& out);

} // namespace luonnotar::gguf
