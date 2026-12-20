#include "gguf_reader.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace lnr {
namespace {

constexpr uint32_t GGUF_TYPE_UINT8 = 0;
constexpr uint32_t GGUF_TYPE_INT8 = 1;
constexpr uint32_t GGUF_TYPE_UINT16 = 2;
constexpr uint32_t GGUF_TYPE_INT16 = 3;
constexpr uint32_t GGUF_TYPE_UINT32 = 4;
constexpr uint32_t GGUF_TYPE_INT32 = 5;
constexpr uint32_t GGUF_TYPE_FLOAT32 = 6;
constexpr uint32_t GGUF_TYPE_BOOL = 7;
constexpr uint32_t GGUF_TYPE_STRING = 8;
constexpr uint32_t GGUF_TYPE_ARRAY = 9;
constexpr uint32_t GGUF_TYPE_UINT64 = 10;
constexpr uint32_t GGUF_TYPE_INT64 = 11;
constexpr uint32_t GGUF_TYPE_FLOAT64 = 12;

bool read_exact(std::ifstream& in, void* dst, size_t n) {
    in.read(reinterpret_cast<char*>(dst), (std::streamsize)n);
    return in.gcount() == (std::streamsize)n;
}

bool read_u32(std::ifstream& in, uint32_t& v) {
    return read_exact(in, &v, 4);
}

bool read_u64(std::ifstream& in, uint64_t& v) {
    return read_exact(in, &v, 8);
}

bool read_string(std::ifstream& in, std::string& out) {
    uint64_t n = 0;
    if (!read_u64(in, n)) return false;
    if (n > (1ull << 32)) return false;
    out.resize((size_t)n);
    return n == 0 || read_exact(in, out.data(), (size_t)n);
}

size_t scalar_size(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

bool skip_value(std::ifstream& in, uint32_t type) {
    if (type == GGUF_TYPE_STRING) {
        std::string tmp;
        return read_string(in, tmp);
    }
    if (type == GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t count = 0;
        if (!read_u32(in, et) || !read_u64(in, count)) return false;
        size_t sz = scalar_size(et);
        if (sz != 0) {
            if (count > std::numeric_limits<uint64_t>::max() / sz) return false;
            uint64_t bytes = count * sz;
            if (bytes > (uint64_t)std::numeric_limits<std::streamoff>::max()) return false;
            in.seekg((std::streamoff)bytes, std::ios::cur);
            return (bool)in;
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_value(in, et)) return false;
        }
        return true;
    }
    size_t sz = scalar_size(type);
    if (sz == 0) return false;
    in.seekg((std::streamoff)sz, std::ios::cur);
    return (bool)in;
}

bool read_scalar(std::ifstream& in, uint32_t type, GGUFValue& v) {
    v.type = type;
    v.is_string = false;
    switch (type) {
        case GGUF_TYPE_UINT8: { uint8_t x; if (!read_exact(in,&x,1)) return false; v.num=x; return true; }
        case GGUF_TYPE_INT8: { int8_t x; if (!read_exact(in,&x,1)) return false; v.num=x; return true; }
        case GGUF_TYPE_UINT16: { uint16_t x; if (!read_exact(in,&x,2)) return false; v.num=x; return true; }
        case GGUF_TYPE_INT16: { int16_t x; if (!read_exact(in,&x,2)) return false; v.num=x; return true; }
        case GGUF_TYPE_UINT32: { uint32_t x; if (!read_exact(in,&x,4)) return false; v.num=x; return true; }
        case GGUF_TYPE_INT32: { int32_t x; if (!read_exact(in,&x,4)) return false; v.num=x; return true; }
        case GGUF_TYPE_FLOAT32: { float x; if (!read_exact(in,&x,4)) return false; v.num=x; return true; }
        case GGUF_TYPE_BOOL: { uint8_t x; if (!read_exact(in,&x,1)) return false; v.num=x?1:0; return true; }
        case GGUF_TYPE_UINT64: { uint64_t x; if (!read_exact(in,&x,8)) return false; v.num=(double)x; return true; }
        case GGUF_TYPE_INT64: { int64_t x; if (!read_exact(in,&x,8)) return false; v.num=(double)x; return true; }
        case GGUF_TYPE_FLOAT64: { double x; if (!read_exact(in,&x,8)) return false; v.num=x; return true; }
        default: return false;
    }
}

}  // namespace

uint64_t ggml_type_size_bytes(uint32_t type, uint64_t n_elements, bool& ok) {
    ok = true;
    switch (type) {
        case 0: return n_elements * 4;  // F32
        case 1: return n_elements * 2;  // F16
        case 30: return n_elements * 2; // BF16
        case 12: {                      // Q4_K
            if (n_elements % 256 != 0) { ok = false; return 0; }
            return (n_elements / 256) * 144;
        }
        default:
            ok = false;
            return 0;
    }
}

bool GGUFReader::open(const std::filesystem::path& path, std::string& err) {
    meta_.clear();
    tensors_.clear();
    data_start_ = 0;
    in_.close();
    in_.open(path, std::ios::binary);
    if (!in_) { err = "cannot open GGUF file"; return false; }
    in_.seekg(0, std::ios::end);
    file_size_ = (uint64_t)in_.tellg();
    in_.seekg(0, std::ios::beg);

    char magic[4];
    if (!read_exact(in_, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "not a GGUF file"; return false;
    }
    if (!read_u32(in_, version_)) { err = "truncated GGUF header"; return false; }
    if (version_ != 3u) { err = "only GGUF v3 is supported"; return false; }
    uint64_t tensor_count = 0, kv_count = 0;
    if (!read_u64(in_, tensor_count) || !read_u64(in_, kv_count)) {
        err = "truncated GGUF header"; return false;
    }
    if (tensor_count > 1000000 || kv_count > 1000000) { err = "unreasonable GGUF counts"; return false; }
    meta_.reserve((size_t)kv_count);
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_string(in_, key) || !read_u32(in_, type)) { err = "truncated GGUF metadata"; return false; }
        if (type == GGUF_TYPE_STRING) {
            std::string s;
            if (!read_string(in_, s)) { err = "truncated GGUF string metadata"; return false; }
            GGUFValue v; v.type = type; v.is_string = true; v.str = std::move(s);
            meta_.emplace(std::move(key), std::move(v));
        } else if (type == GGUF_TYPE_ARRAY) {
            if (!skip_value(in_, type)) { err = "truncated GGUF array metadata"; return false; }
        } else {
            GGUFValue v;
            if (!read_scalar(in_, type, v)) { err = "unsupported or truncated GGUF scalar metadata"; return false; }
            meta_.emplace(std::move(key), std::move(v));
        }
    }

    tensors_.reserve((size_t)tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GGUFTensorInfo t;
        uint32_t nd = 0;
        if (!read_string(in_, t.name) || !read_u32(in_, nd) || nd == 0 || nd > 8) {
            err = "truncated or invalid GGUF tensor info"; return false;
        }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) if (!read_u64(in_, t.dims[d])) { err = "truncated tensor dims"; return false; }
        if (!read_u32(in_, t.type) || !read_u64(in_, t.offset)) { err = "truncated tensor info"; return false; }
        uint64_t n = 1;
        for (uint64_t dim : t.dims) {
            if (dim != 0 && n > std::numeric_limits<uint64_t>::max() / dim) { err = "tensor element count overflow"; return false; }
            n *= dim;
        }
        t.n_elements = n;
        bool ok = false;
        t.byte_size = ggml_type_size_bytes(t.type, n, ok);
        if (!ok) { err = "unsupported GGML tensor type or element count for " + t.name; return false; }
        tensors_.push_back(std::move(t));
    }
    uint64_t alignment = 32;
    auto it = meta_.find("general.alignment");
    if (it != meta_.end() && !it->second.is_string && it->second.num > 0) {
        alignment = (uint64_t)it->second.num;
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) alignment = 32;
    uint64_t pos = (uint64_t)in_.tellg();
    data_start_ = (pos + alignment - 1) / alignment * alignment;
    for (auto& t : tensors_) {
        if (t.offset > file_size_ || data_start_ > file_size_ || t.byte_size > file_size_ - data_start_ - t.offset) {
            err = "GGUF tensor data out of file bounds: " + t.name; return false;
        }
        t.abs_offset = data_start_ + t.offset;
    }
    return true;
}

bool GGUFReader::read_at(uint64_t abs_offset, void* dst, size_t n, std::string& err) {
    in_.clear();
    in_.seekg((std::streamoff)abs_offset, std::ios::beg);
    if (!in_ || !read_exact(in_, dst, n)) { err = "failed to read GGUF tensor data"; return false; }
    return true;
}

bool GGUFReader::has(const std::string& key) const { return meta_.find(key) != meta_.end(); }

uint64_t GGUFReader::get_u64(const std::string& key, uint64_t def) const {
    auto it = meta_.find(key);
    if (it == meta_.end() || it->second.is_string) return def;
    return (uint64_t)it->second.num;
}

int64_t GGUFReader::get_i64(const std::string& key, int64_t def) const {
    auto it = meta_.find(key);
    if (it == meta_.end() || it->second.is_string) return def;
    return (int64_t)it->second.num;
}

double GGUFReader::get_f64(const std::string& key, double def) const {
    auto it = meta_.find(key);
    if (it == meta_.end() || it->second.is_string) return def;
    return it->second.num;
}

std::string GGUFReader::get_string(const std::string& key, const std::string& def) const {
    auto it = meta_.find(key);
    if (it == meta_.end() || !it->second.is_string) return def;
    return it->second.str;
}

}  // namespace lnr
