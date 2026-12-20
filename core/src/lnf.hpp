#pragma once

#include <cstdint>

namespace lnr {

constexpr uint32_t LNF_MAGIC = 0x31464E4Cu;  // little-endian bytes "LNF1"
constexpr uint32_t LNF_VERSION = 1;
constexpr uint32_t LNF_TENSOR_Q4_GROUP256 = 1;
constexpr uint32_t LNF_TENSOR_F32 = 2;
constexpr uint32_t LNF_TENSOR_BF16 = 3;  // raw bfloat16 words (used by auxiliary models)
constexpr char LNF_FILE_NAME[] = "weights.lnf";
constexpr uint32_t LNF_NAME_BYTES = 64;
constexpr uint32_t LNF_Q4_GROUP = 256;

#pragma pack(push, 1)
struct LNFHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t tensor_count;
    uint64_t data_offset;

    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ffn;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_vocab;
    uint32_t n_ctx_train;
    uint32_t n_swa;

    float rms_eps;
    float post_eps;
    float rope_theta;
    float qk_scale;
    float output_multiplier;
    float logit_softcap;

    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t eom_id;
    uint32_t eot_id;
    uint32_t pad_id;

    uint64_t reserved[4];
};

struct LNFTensorEntry {
    char name[64];
    uint32_t storage_type;
    uint32_t ndim;
    uint64_t rows;       // 2D: output rows N; 1D: element count
    uint64_t cols;       // 2D: input dimension K; 1D: 1
    uint32_t group_size; // 256 for Q4_GROUP256, 0 for F32
    uint32_t reserved0;
    uint64_t offset;       // absolute file offset of the tensor blob
    uint64_t codes_bytes;  // Q4: rows*groups*128
    uint64_t scales_bytes; // Q4: rows*groups*4
    uint64_t biases_bytes; // Q4: rows*groups*4
    uint64_t data_bytes;   // total bytes of this tensor blob
    uint64_t reserved1[2];
};
#pragma pack(pop)

static_assert(sizeof(LNFHeader) == 136, "LNFHeader layout changed");
static_assert(sizeof(LNFTensorEntry) == 152, "LNFTensorEntry layout changed");

}  // namespace lnr
