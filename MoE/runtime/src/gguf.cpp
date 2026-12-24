#include "luonnotar/gguf.hpp"

#include <cstring>
#include <fstream>
#include <limits>

namespace luonnotar::gguf {
namespace {

bool read_exact(std::ifstream& in, void* dst, size_t n) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    return in.gcount() == static_cast<std::streamsize>(n);
}

template <typename T>
bool read_num(std::ifstream& in, T& v) {
    return read_exact(in, &v, sizeof(T));
}

bool read_string(std::ifstream& in, std::string& out) {
    uint64_t n = 0;
    if (!read_num(in, n)) return false;
    if (n > (1ull << 34)) return false;
    out.resize(static_cast<size_t>(n));
    return n == 0 || read_exact(in, out.data(), static_cast<size_t>(n));
}

bool read_value(std::ifstream& in, Type type, Value& out, bool load_arrays, int depth) {
    if (depth > 8) return false;
    out.type = type;
    switch (type) {
        case Type::UINT8: { uint8_t v; if (!read_num(in, v)) return false; out.u = v; return true; }
        case Type::INT8: { int8_t v; if (!read_num(in, v)) return false; out.i = v; return true; }
        case Type::UINT16: { uint16_t v; if (!read_num(in, v)) return false; out.u = v; return true; }
        case Type::INT16: { int16_t v; if (!read_num(in, v)) return false; out.i = v; return true; }
        case Type::UINT32: { uint32_t v; if (!read_num(in, v)) return false; out.u = v; return true; }
        case Type::INT32: { int32_t v; if (!read_num(in, v)) return false; out.i = v; return true; }
        case Type::FLOAT32: { float v; if (!read_num(in, v)) return false; out.f = v; return true; }
        case Type::BOOL: { uint8_t v; if (!read_num(in, v)) return false; out.u = v != 0; return true; }
        case Type::STRING: return read_string(in, out.str);
        case Type::UINT64: return read_num(in, out.u);
        case Type::INT64: return read_num(in, out.i);
        case Type::FLOAT64: return read_num(in, out.f);
        case Type::ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_num(in, elem_type) || !read_num(in, count)) return false;
            if (elem_type > 12 || count > (1ull << 30)) return false;
            if (!load_arrays) {
                // The self engine normally needs the full metadata (tokenizer and
                // per-layer arrays), but an info-only pass may skip payloads.
                for (uint64_t i = 0; i < count; ++i) {
                    Value tmp;
                    if (!read_value(in, static_cast<Type>(elem_type), tmp, false, depth + 1)) return false;
                }
                return true;
            }
            out.arr.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                if (!read_value(in, static_cast<Type>(elem_type), out.arr[static_cast<size_t>(i)], true, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

} // namespace

bool Value::is_number() const {
    return type != Type::STRING && type != Type::ARRAY;
}

uint64_t Value::as_u64(uint64_t def) const {
    if (!is_number()) return def;
    switch (type) {
        case Type::INT8: case Type::INT16: case Type::INT32: case Type::INT64:
            return i >= 0 ? static_cast<uint64_t>(i) : def;
        case Type::FLOAT32: case Type::FLOAT64:
            return f >= 0.0 ? static_cast<uint64_t>(f) : def;
        default:
            return u;
    }
}

int64_t Value::as_i64(int64_t def) const {
    if (!is_number()) return def;
    switch (type) {
        case Type::UINT8: case Type::UINT16: case Type::UINT32: case Type::UINT64:
            return static_cast<int64_t>(u);
        case Type::FLOAT32: case Type::FLOAT64:
            return static_cast<int64_t>(f);
        default:
            return i;
    }
}

double Value::as_f64(double def) const {
    if (!is_number()) return def;
    switch (type) {
        case Type::INT8: case Type::INT16: case Type::INT32: case Type::INT64:
            return static_cast<double>(i);
        case Type::FLOAT32: case Type::FLOAT64:
            return f;
        default:
            return static_cast<double>(u);
    }
}

uint64_t type_block_elements(uint32_t type_id) {
    switch (type_id) {
        case 0: case 1: case 24: case 25: case 26: case 27: case 28: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: case 39: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15: return 256;
        default: return 0;
    }
}

uint64_t type_block_bytes(uint32_t type_id) {
    switch (type_id) {
        case 0: return 4;   // F32
        case 1: return 2;   // F16
        case 2: return 18;  // Q4_0
        case 3: return 20;  // Q4_1
        case 6: return 22;  // Q5_0
        case 7: return 24;  // Q5_1
        case 8: return 34;  // Q8_0
        case 9: return 36;  // Q8_1
        case 10: return 84; // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 15: return 292; // Q8_K
        case 20: return 18; // IQ4_NL (format size only)
        case 24: return 1;  // I8
        case 25: return 2;  // I16
        case 26: return 4;  // I32
        case 27: return 8;  // I64
        case 28: return 8;  // F64
        case 30: return 2;  // BF16
        case 39: return 17; // MXFP4
        default: return 0;
    }
}

bool type_size_bytes(uint32_t type_id, uint64_t n_elements, uint64_t& out) {
    const uint64_t be = type_block_elements(type_id);
    const uint64_t bb = type_block_bytes(type_id);
    if (be == 0 || bb == 0 || n_elements % be != 0) return false;
    if (n_elements / be > std::numeric_limits<uint64_t>::max() / bb) return false;
    out = n_elements / be * bb;
    return true;
}

bool Reader::open(const std::filesystem::path& path, std::string& err, bool load_arrays) {
    path_ = path;
    meta_.clear();
    tensors_.clear();
    load_arrays_ = load_arrays;
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open GGUF: " + path.string(); return false; }
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 0) { err = "cannot stat GGUF"; return false; }
    file_ = {};
    file_.file_size = static_cast<uint64_t>(end);
    in.seekg(0, std::ios::beg);
    char magic[4];
    if (!read_exact(in, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "not a GGUF v3 file"; return false;
    }
    if (!read_num(in, file_.version) || file_.version != 3) {
        err = "only GGUF v3 is supported"; return false;
    }
    if (!read_num(in, file_.tensor_count) || !read_num(in, file_.metadata_count)) {
        err = "truncated GGUF header"; return false;
    }
    if (file_.tensor_count > 1000000 || file_.metadata_count > 1000000) {
        err = "unreasonable GGUF counts"; return false;
    }
    meta_.reserve(static_cast<size_t>(file_.metadata_count));
    for (uint64_t i = 0; i < file_.metadata_count; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_string(in, key) || !read_num(in, type) || type > 12) {
            err = "truncated GGUF metadata key/type"; return false;
        }
        Value v;
        if (!read_value(in, static_cast<Type>(type), v, load_arrays, 0)) {
            err = "invalid GGUF metadata value for " + key; return false;
        }
        meta_.emplace(std::move(key), std::move(v));
    }
    file_.metadata_end = static_cast<uint64_t>(in.tellg());
    tensors_.reserve(static_cast<size_t>(file_.tensor_count));
    for (uint64_t i = 0; i < file_.tensor_count; ++i) {
        TensorInfo t;
        uint32_t nd = 0;
        if (!read_string(in, t.name) || !read_num(in, nd) || nd == 0 || nd > 8) {
            err = "invalid GGUF tensor entry"; return false;
        }
        t.dims.resize(nd);
        uint64_t n = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_num(in, t.dims[d])) { err = "truncated tensor dims"; return false; }
            if (t.dims[d] != 0 && n > std::numeric_limits<uint64_t>::max() / t.dims[d]) {
                err = "tensor element count overflow"; return false;
            }
            n *= t.dims[d];
        }
        if (!read_num(in, t.type_id) || !read_num(in, t.offset)) {
            err = "truncated tensor info"; return false;
        }
        t.n_elements = n;
        if (!type_size_bytes(t.type_id, n, t.n_bytes)) {
            err = "unsupported GGML tensor type or size for " + t.name; return false;
        }
        tensors_.push_back(std::move(t));
    }
    file_.tensor_info_end = static_cast<uint64_t>(in.tellg());
    uint64_t alignment = 32;
    const Value* al = find("general.alignment");
    if (al && al->is_number()) alignment = al->as_u64(32);
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) alignment = 32;
    file_.data_offset = align_up(file_.tensor_info_end, alignment);
    if (file_.data_offset > file_.file_size) {
        err = "GGUF data offset exceeds file size"; return false;
    }
    for (auto& t : tensors_) {
        if (t.offset > file_.file_size - file_.data_offset ||
            t.n_bytes > file_.file_size - file_.data_offset - t.offset) {
            err = "GGUF tensor out of file bounds: " + t.name; return false;
        }
        t.abs_offset = file_.data_offset + t.offset;
    }
    return true;
}

const Value* Reader::find(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

bool Reader::has(const std::string& key) const { return meta_.find(key) != meta_.end(); }

uint64_t Reader::get_u64(const std::string& key, uint64_t def) const {
    const Value* v = find(key);
    return v ? v->as_u64(def) : def;
}

int64_t Reader::get_i64(const std::string& key, int64_t def) const {
    const Value* v = find(key);
    return v ? v->as_i64(def) : def;
}

double Reader::get_f64(const std::string& key, double def) const {
    const Value* v = find(key);
    return v ? v->as_f64(def) : def;
}

std::string Reader::get_string(const std::string& key, const std::string& def) const {
    const Value* v = find(key);
    return v && v->type == Type::STRING ? v->str : def;
}

bool Reader::get_bool(const std::string& key, bool def) const {
    const Value* v = find(key);
    return v && v->is_number() ? (v->as_u64() != 0) : def;
}

std::vector<uint64_t> Reader::get_u64_array(const std::string& key) const {
    std::vector<uint64_t> out;
    const Value* v = find(key);
    if (!v || v->type != Type::ARRAY) return out;
    out.reserve(v->arr.size());
    for (const auto& x : v->arr) out.push_back(x.as_u64());
    return out;
}

std::vector<int64_t> Reader::get_i64_array(const std::string& key) const {
    std::vector<int64_t> out;
    const Value* v = find(key);
    if (!v || v->type != Type::ARRAY) return out;
    out.reserve(v->arr.size());
    for (const auto& x : v->arr) out.push_back(x.as_i64());
    return out;
}

std::vector<std::string> Reader::get_string_array(const std::string& key) const {
    std::vector<std::string> out;
    const Value* v = find(key);
    if (!v || v->type != Type::ARRAY) return out;
    out.reserve(v->arr.size());
    for (const auto& x : v->arr) out.push_back(x.type == Type::STRING ? x.str : std::string());
    return out;
}

const TensorInfo* Reader::tensor(const std::string& name) const {
    for (const auto& t : tensors_) if (t.name == name) return &t;
    return nullptr;
}

bool Reader::read_tensor(const TensorInfo& t, uint64_t rel_offset, void* dst, size_t n, std::string& err) const {
    if (rel_offset > t.n_bytes || n > t.n_bytes - rel_offset) {
        err = "tensor read out of range: " + t.name; return false;
    }
    std::ifstream in(path_, std::ios::binary);
    if (!in) { err = "cannot reopen GGUF"; return false; }
    in.seekg(static_cast<std::streamoff>(t.abs_offset + rel_offset));
    if (!read_exact(in, dst, n)) { err = "short tensor read: " + t.name; return false; }
    return true;
}

} // namespace luonnotar::gguf
