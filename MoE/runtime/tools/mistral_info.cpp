#include "luonnotar/gguf.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace luonnotar::gguf;

static void print_array(const Reader& r, const char* key) {
    const auto* v = r.find(key);
    if (!v || v->type != Type::ARRAY) {
        std::printf("  \"%s\": null,\n", key);
        return;
    }
    std::printf("  \"%s\": [", key);
    for (size_t i = 0; i < v->arr.size(); ++i) {
        if (i) std::printf(", ");
        if (v->arr[i].type == Type::STRING) {
            std::printf("\"%s\"", v->arr[i].str.c_str());
        } else {
            std::printf("%lld", static_cast<long long>(v->arr[i].as_i64()));
        }
    }
    std::printf("],\n");
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    Reader r;
    std::string err;
    if (!r.open(argv[1], err)) {
        std::fprintf(stderr, "open failed: %s\n", err.c_str());
        return 1;
    }
    const auto& fi = r.file_info();
    std::printf("{\n");
    std::printf("  \"architecture\": \"%s\",\n", r.get_string("general.architecture").c_str());
    std::printf("  \"version\": %u,\n", fi.version);
    std::printf("  \"tensor_count\": %llu,\n", static_cast<unsigned long long>(fi.tensor_count));
    std::printf("  \"metadata_count\": %llu,\n", static_cast<unsigned long long>(fi.metadata_count));
    std::printf("  \"metadata_end\": %llu,\n", static_cast<unsigned long long>(fi.metadata_end));
    std::printf("  \"tensor_info_end\": %llu,\n", static_cast<unsigned long long>(fi.tensor_info_end));
    std::printf("  \"data_offset\": %llu,\n", static_cast<unsigned long long>(fi.data_offset));
    std::printf("  \"file_size\": %llu,\n", static_cast<unsigned long long>(fi.file_size));
    std::printf("  \"block_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.block_count")));
    std::printf("  \"embedding_length\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.embedding_length")));
    std::printf("  \"context_length\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.context_length")));
    std::printf("  \"head_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.head_count")));
    std::printf("  \"key_length\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.key_length")));
    std::printf("  \"value_length\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.value_length")));
    std::printf("  \"expert_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.expert_count")));
    std::printf("  \"expert_used_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.expert_used_count")));
    std::printf("  \"expert_shared_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.expert_shared_count")));
    std::printf("  \"moe_latent_size\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.moe_latent_size")));
    std::printf("  \"expert_weights_scale\": %.9g,\n", r.get_f64("nemochonk.expert_weights_scale"));
    std::printf("  \"expert_weights_norm\": %s,\n", r.get_bool("nemochonk.expert_weights_norm") ? "true" : "false");
    std::printf("  \"expert_gating_func\": %lld,\n", static_cast<long long>(r.get_i64("nemochonk.expert_gating_func")));
    std::printf("  \"router_bias_space\": \"%s\",\n", r.get_string("nemochonk.router_bias_space").c_str());
    std::printf("  \"hyper_connection_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.hyper_connection.count")));
    std::printf("  \"ssm_group_count\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.ssm.group_count")));
    std::printf("  \"ssm_state_size\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.ssm.state_size")));
    std::printf("  \"ssm_time_step_rank\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.ssm.time_step_rank")));
    std::printf("  \"ssm_inner_size\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.ssm.inner_size")));
    std::printf("  \"ssm_conv_kernel\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.ssm.conv_kernel")));
    std::printf("  \"indexer_heads\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.indexer.head_count")));
    std::printf("  \"indexer_key_length\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.indexer.key_length")));
    std::printf("  \"indexer_top_k\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.attention.indexer.top_k")));
    std::printf("  \"nextn_predict_layers\": %llu,\n", static_cast<unsigned long long>(r.get_u64("nemochonk.nextn_predict_layers")));
    print_array(r, "nemochonk.attention.head_count_kv");
    print_array(r, "nemochonk.feed_forward_length");
    print_array(r, "nemochonk.expert_feed_forward_length");
    std::map<uint32_t, uint64_t> counts;
    std::map<uint32_t, uint64_t> bytes;
    for (const auto& t : r.tensors()) {
        counts[t.type_id]++;
        bytes[t.type_id] += t.n_bytes;
    }
    std::printf("  \"tensor_types\": {");
    bool first = true;
    for (const auto& [type, count] : counts) {
        if (!first) std::printf(", ");
        first = false;
        std::printf("\"%u\": {\"count\": %llu, \"bytes\": %llu}", type,
                    static_cast<unsigned long long>(count), static_cast<unsigned long long>(bytes[type]));
    }
    std::printf("},\n");
    std::printf("  \"token_embd_bytes\": %llu,\n",
                static_cast<unsigned long long>(r.tensor("token_embd.weight") ? r.tensor("token_embd.weight")->n_bytes : 0));
    std::printf("  \"ok\": true\n}\n");
    return 0;
}
