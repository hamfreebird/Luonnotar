#pragma once

#include "luonnotar/mistral_model.hpp"

#include <string>

namespace luonnotar::mistral {

// The first self-written front-end block of NemoChonk: token embedding,
// 3-stream wide residual read/write and RMSNorm. These helpers never call ggml.
bool embedding_row(const Model& m, int token, float* out, std::string& err);
bool linear_mapped(const Model& m, const gguf::TensorInfo& w, const float* x,
                   float* y, int64_t n_tokens, std::string& err, int64_t rows_limit = -1);
bool vector_f32(const Model& m, const gguf::TensorInfo& t, float* out, int64_t n, std::string& err);

// streams layout is ggml-compatible: [n_embd][n_stream] interleaved
// (flat index = embd * n_stream + stream), as produced by ggml_repeat_4d.
bool stream_read(const Model& m, const gguf::TensorInfo& read_w, const gguf::TensorInfo& norm_w,
                 const float* streams, float* out, std::string& err);
bool stream_write(const Model& m, const gguf::TensorInfo& mix_w, const gguf::TensorInfo& write_w,
                  const float* streams, const float* update, float* out, std::string& err);

} // namespace luonnotar::mistral
