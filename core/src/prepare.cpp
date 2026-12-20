#include "luonnotar.h"

#include "common.hpp"
#include "gguf_reader.hpp"
#include "lnf.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace lnr {
namespace {

inline float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Q4_K's 12 packed bytes -> eight 6-bit scales and eight 6-bit mins.
// This is the public ggml Q4_K block layout. Each 256-weight group's eight
// 32-weight sub-blocks are verified to have identical scales/mins below.
inline void decode_q4k_scales(const uint8_t* q, uint8_t* ds, uint8_t* ms) {
    for (int j = 0; j < 4; ++j) {
        ds[j] = q[j] & 0x3fu;
        ms[j] = q[j + 4] & 0x3fu;
    }
    for (int j = 0; j < 4; ++j) {
        ds[j + 4] = (uint8_t)((q[j + 8] & 0x0fu) | ((q[j] >> 2) & 0x30u));
        ms[j + 4] = (uint8_t)((q[j + 8] >> 4) | ((q[j + 4] >> 2) & 0x30u));
    }
}

struct OutTensor {
    LNFTensorEntry e{};
    GGUFTensorInfo src;
};

bool prepare_impl(const std::string& gguf_path, const std::string& cache_dir, std::string& err) {
    const std::filesystem::path in_path = path_from_utf8(gguf_path);
    const std::filesystem::path out_dir = path_from_utf8(cache_dir);

    GGUFReader reader;
    if (!reader.open(in_path, err)) return false;
    const std::string arch = reader.get_string("general.architecture", "");
    const bool is_main = (arch == "muse-glimmer");
    const bool is_dflash = (arch == "dflash");
    if (!is_main && !is_dflash) {
        err = "unsupported GGUF architecture '" + arch + "' (expected muse-glimmer or dflash)";
        return false;
    }
    LNFHeader h{};
    h.magic = LNF_MAGIC;
    h.version = LNF_VERSION;
    if (is_main) {
        h.n_layer = (uint32_t)reader.get_u64("muse-glimmer.block_count", 0);
        h.n_embd = (uint32_t)reader.get_u64("muse-glimmer.embedding_length", 0);
        h.n_ffn = (uint32_t)reader.get_u64("muse-glimmer.feed_forward_length", 0);
        h.n_head = (uint32_t)reader.get_u64("muse-glimmer.attention.head_count", 0);
        h.n_head_kv = (uint32_t)reader.get_u64("muse-glimmer.attention.head_count_kv", 0);
        h.head_dim = (uint32_t)reader.get_u64("muse-glimmer.attention.key_length", 0);
        h.n_vocab = (uint32_t)reader.get_u64("muse-glimmer.vocab_size", 0);
        h.n_ctx_train = (uint32_t)reader.get_u64("muse-glimmer.context_length", 0);
        h.n_swa = (uint32_t)reader.get_u64("muse-glimmer.attention.sliding_window", 2048);
        h.rms_eps = (float)reader.get_f64("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        h.post_eps = 1e-8f;
        h.rope_theta = (float)reader.get_f64("muse-glimmer.rope.freq_base", 500000.0);
        h.qk_scale = 3.87f;
        h.output_multiplier = (float)reader.get_f64("muse-glimmer.logit_scale", 0.19611613513818404);
        h.logit_softcap = (float)reader.get_f64("muse-glimmer.final_logit_softcapping", 20.0);
        h.bos_id = (uint32_t)reader.get_u64("tokenizer.ggml.bos_token_id", 200000);
        h.eos_id = (uint32_t)reader.get_u64("tokenizer.ggml.eos_token_id", 200001);
        h.eom_id = (uint32_t)reader.get_u64("tokenizer.ggml.eom_token_id", 0);
        h.eot_id = (uint32_t)reader.get_u64("tokenizer.ggml.eot_token_id", 0);
        h.pad_id = (uint32_t)reader.get_u64("tokenizer.ggml.padding_token_id", 0);
    } else {
        h.n_layer = (uint32_t)reader.get_u64("dflash.block_count", 0);
        h.n_embd = (uint32_t)reader.get_u64("dflash.embedding_length", 0);
        h.n_ffn = (uint32_t)reader.get_u64("dflash.feed_forward_length", 0);
        h.n_head = (uint32_t)reader.get_u64("dflash.attention.head_count", 0);
        h.n_head_kv = (uint32_t)reader.get_u64("dflash.attention.head_count_kv", 0);
        h.head_dim = (uint32_t)reader.get_u64("dflash.attention.key_length", 0);
        h.n_vocab = 0;  // derived from selector codebook rows by the aux loader
        h.n_ctx_train = (uint32_t)reader.get_u64("dflash.context_length", 0);
        h.n_swa = (uint32_t)reader.get_u64("dflash.attention.sliding_window", 2048);
        h.rms_eps = (float)reader.get_f64("dflash.attention.layer_norm_rms_epsilon", 1e-5);
        h.rope_theta = (float)reader.get_f64("dflash.rope.freq_base", 500000.0);
    }

    if (h.n_layer == 0 || h.n_embd == 0 || h.n_ffn == 0 || h.n_head == 0 ||
        h.n_head_kv == 0 || h.head_dim == 0 || h.n_swa == 0 || (is_main && h.n_vocab == 0)) {
        err = "GGUF is missing required muse-glimmer dimensions";
        return false;
    }
    if (h.n_head % h.n_head_kv != 0 || h.n_embd % 256 != 0 || h.n_ffn % 256 != 0 ||
        h.head_dim % 2 != 0) {
        err = "unsupported muse-glimmer dimensions";
        return false;
    }

    std::vector<OutTensor> outs;
    outs.reserve(reader.tensors().size());
    std::unordered_set<std::string> names;
    for (const auto& t : reader.tensors()) {
        if (t.name.size() >= LNF_NAME_BYTES) {
            err = "tensor name exceeds LNF1 limit: " + t.name;
            return false;
        }
        if (!names.insert(t.name).second) {
            err = "duplicate tensor name: " + t.name;
            return false;
        }
        OutTensor o{};
        o.src = t;
        std::strncpy(o.e.name, t.name.c_str(), LNF_NAME_BYTES - 1);
        o.e.ndim = (uint32_t)t.dims.size();
        if (t.type == 12) {  // Q4_K
            if (t.dims.size() != 2) {
                err = "Q4_K tensor is not 2-D: " + t.name;
                return false;
            }
            const uint64_t cols = t.dims[0];
            const uint64_t rows = t.dims[1];
            if (cols % LNF_Q4_GROUP != 0 || rows == 0) {
                err = "Q4_K tensor columns are not a multiple of 256: " + t.name;
                return false;
            }
            const uint64_t groups_per_row = cols / LNF_Q4_GROUP;
            const uint64_t blocks = rows * groups_per_row;
            o.e.storage_type = LNF_TENSOR_Q4_GROUP256;
            o.e.rows = rows;
            o.e.cols = cols;
            o.e.group_size = LNF_Q4_GROUP;
            o.e.codes_bytes = blocks * 128;
            o.e.scales_bytes = blocks * 4;
            o.e.biases_bytes = blocks * 4;
            o.e.data_bytes = o.e.codes_bytes + o.e.scales_bytes + o.e.biases_bytes;
            if (t.byte_size != blocks * 144 || o.e.codes_bytes != blocks * 128) {
                err = "unexpected Q4_K tensor size for " + t.name;
                return false;
            }
        } else if (t.type == 0) {  // F32
            o.e.storage_type = LNF_TENSOR_F32;
            o.e.rows = t.n_elements;
            o.e.cols = 1;
            o.e.group_size = 0;
            o.e.data_bytes = t.n_elements * 4;
            if (o.e.data_bytes != t.byte_size) {
                err = "unexpected F32 tensor size for " + t.name;
                return false;
            }
        } else if (t.type == 30) {  // BF16 (raw words, used by the dflash drafter)
            o.e.storage_type = LNF_TENSOR_BF16;
            o.e.rows = t.n_elements;
            o.e.cols = 1;
            o.e.group_size = 0;
            o.e.data_bytes = t.n_elements * 2;
            if (o.e.data_bytes != t.byte_size) {
                err = "unexpected BF16 tensor size for " + t.name;
                return false;
            }
        } else {
            err = "unsupported GGML tensor type " + std::to_string(t.type) + " for " + t.name;
            return false;
        }
        outs.push_back(std::move(o));
    }
    h.tensor_count = (uint32_t)outs.size();
    h.header_bytes = (uint32_t)(sizeof(LNFHeader) + outs.size() * sizeof(LNFTensorEntry));
    h.data_offset = align_up(h.header_bytes, 4096);
    uint64_t data_cursor = h.data_offset;
    uint64_t total = h.data_offset;
    for (auto& o : outs) {
        data_cursor = align_up(data_cursor, 256);
        o.e.offset = data_cursor;
        data_cursor += o.e.data_bytes;
        total = data_cursor;
    }
    std::vector<LNFTensorEntry> directory;
    directory.reserve(outs.size());
    for (const auto& o : outs) directory.push_back(o.e);

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) { err = "cannot create cache directory: " + ec.message(); return false; }
    const std::filesystem::path out_path = out_dir / LNF_FILE_NAME;
    const std::wstring out_w = out_path.wstring();
    const std::wstring in_w = in_path.wstring();
    FILE* out = _wfopen(out_w.c_str(), L"wb");
    if (!out) { err = "cannot create weights.lnf: " + std::string(std::strerror(errno)); return false; }
    std::ifstream src(in_path, std::ios::binary);
    if (!src) { fclose(out); err = "cannot open GGUF for tensor reading"; return false; }

    auto fail = [&](const std::string& message) -> bool {
        err = message;
        if (out) fclose(out);
        out = nullptr;
        return false;
    };

    // Placeholder header; filled with final entries after all data is written.
    if (_fseeki64(out, 0, SEEK_SET) != 0 || std::fwrite(&h, sizeof(h), 1, out) != 1 ||
        std::fwrite(directory.data(), sizeof(LNFTensorEntry), directory.size(), out) != directory.size()) {
        return fail("failed writing LNF1 header placeholder");
    }
    std::vector<uint8_t> io_buf(8u << 20);
    for (const auto& o : outs) {
        const auto& t = o.src;
        src.clear();
        src.seekg((std::streamoff)t.abs_offset, std::ios::beg);
        if (!src) return fail("failed seeking GGUF tensor " + t.name);

        if (_fseeki64(out, (__int64)o.e.offset, SEEK_SET) != 0) return fail("failed seeking output for " + t.name);

        if (o.e.storage_type != LNF_TENSOR_Q4_GROUP256) {
            uint64_t remaining = o.e.data_bytes;
            while (remaining > 0) {
                size_t chunk = (size_t)std::min<uint64_t>(remaining, io_buf.size());
                src.read(reinterpret_cast<char*>(io_buf.data()), (std::streamsize)chunk);
                if (src.gcount() != (std::streamsize)chunk) return fail("short read in raw tensor " + t.name);
                if (std::fwrite(io_buf.data(), 1, chunk, out) != chunk) return fail("short write in raw tensor " + t.name);
                remaining -= chunk;
            }
            continue;
        }

        const uint64_t blocks = o.e.codes_bytes / 128;
        std::vector<float> scales((size_t)blocks);
        std::vector<float> biases((size_t)blocks);
        // Read blocks in chunks of e.g. 32768 blocks (4.7 MB); never allocate the whole tensor.
        constexpr uint64_t kBlockChunk = 32768;
        std::vector<uint8_t> raw((size_t)std::min(blocks, kBlockChunk) * 144);
        std::vector<uint8_t> packed((size_t)std::min(blocks, kBlockChunk) * 128);
        uint64_t done = 0;
        while (done < blocks) {
            const uint64_t n = std::min(blocks - done, kBlockChunk);
            src.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)(n * 144));
            if (src.gcount() != (std::streamsize)(n * 144)) return fail("short read in Q4_K tensor " + t.name);
            for (uint64_t b = 0; b < n; ++b) {
                const uint8_t* blk = raw.data() + b * 144;
                uint16_t d_bits = 0, dmin_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                std::memcpy(&dmin_bits, blk + 2, 2);
                const float d = half_to_float(d_bits);
                const float dmin = half_to_float(dmin_bits);
                const uint8_t* sc = blk + 4;
                uint8_t ds[8], ms[8];
                decode_q4k_scales(sc, ds, ms);
                for (int j = 1; j < 8; ++j) {
                    if (ds[j] != ds[0] || ms[j] != ms[0]) {
                        return fail("Q4_K group-256 replication check failed in " + t.name +
                                    " block " + std::to_string(done + b));
                    }
                }
                const float scale = d * (float)ds[0];
                const float bias = -dmin * (float)ms[0];
                scales[(size_t)(done + b)] = scale;
                biases[(size_t)(done + b)] = bias;
                std::memcpy(packed.data() + b * 128, blk + 16, 128);
            }
            if (std::fwrite(packed.data(), 1, (size_t)(n * 128), out) != (size_t)(n * 128)) {
                return fail("short write in Q4_K codes for " + t.name);
            }
            done += n;
        }
        // Codes occupy [offset, offset+codes_bytes); scales and biases follow.
        if (_fseeki64(out, (__int64)(o.e.offset + o.e.codes_bytes), SEEK_SET) != 0 ||
            std::fwrite(scales.data(), sizeof(float), scales.size(), out) != scales.size() ||
            std::fwrite(biases.data(), sizeof(float), biases.size(), out) != biases.size()) {
            return fail("short write in Q4_K params for " + t.name);
        }
    }

    // Final header with tensor directory.
    if (_fseeki64(out, 0, SEEK_SET) != 0 ||
        std::fwrite(&h, sizeof(h), 1, out) != 1 ||
        std::fwrite(directory.data(), sizeof(LNFTensorEntry), directory.size(), out) != directory.size()) {
        return fail("failed writing final LNF1 header");
    }
    if (std::fflush(out) != 0) return fail("failed flushing weights.lnf");
    fclose(out);
    out = nullptr;
    std::error_code fec;
    uint64_t actual = (uint64_t)std::filesystem::file_size(out_path, fec);
    if (fec || actual < total) return fail("weights.lnf is smaller than expected");
    return true;
}

}  // namespace
}  // namespace lnr

extern "C" LNR_API int lnr_prepare(const char* gguf_path, const char* cache_dir,
                                   char* err, size_t err_cap) {
    if (!gguf_path || !cache_dir) {
        lnr::store_error(err, err_cap, "lg_gguf_path and cache_dir are required");
        return LNR_ERR_INVALID_ARGUMENT;
    }
    try {
        std::string message;
        if (lnr::prepare_impl(gguf_path, cache_dir, message)) return LNR_OK;
        lnr::store_error(err, err_cap, message);
        return LNR_ERR_IO;
    } catch (const std::exception& ex) {
        lnr::store_error(err, err_cap, std::string("exception: ") + ex.what());
        return LNR_ERR_INTERNAL;
    } catch (...) {
        lnr::store_error(err, err_cap, "unknown exception in lnr_prepare");
        return LNR_ERR_INTERNAL;
    }
}
