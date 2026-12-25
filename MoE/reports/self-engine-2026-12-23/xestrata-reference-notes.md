# XeStrata reference notes (user-provided archive)

> **历史 / 冻结（2026-12-25）：** 旧自研 MoE 阶段已停止；当前路线已改为完整嵌入
> XeStrata engine 作为默认后端。本文只保留历史证据；当前方向见仓库
> `docs/CURRENT_DIRECTION.md`。

Archive: `D:\Dev\Luonnotar\XeStrata-xe0.2.23-4.zip`
Extracted to ignored vendor path:
`MoE/vendor/XeStrata/XeStrata-xe0.2.23-4/`

## Relevant Intel Arc/Xe kernels

- `src/kernels/xe/iq_mmq_kernels.hpp`
  - Intel XMX `joint_matrix` int8 grouped MMQ (SG16 8x16x32 or SG8 8x8x32)
    with DP4a fallback; Q4_K/Q5_K/Q6_K/etc decode in tile, int8 activations,
    int32 accumulator, group scales, fused SwiGLU tail.
  - Explicitly does NOT list MXFP4 among supported ggml weight types.
- `src/prefill/moe_mmq.cpp` and `include/strata/prefill/moe_mmq.hpp`
  - Prompt-path grouped expert products: quantize/scatter activations to int8,
    gather expert rows, XMX/DP4a grouped GEMM, SwiGLU/down quantization tail,
    zero per-layer host sync, compact run maps for large M.
- `src/prefill/gdn_chunk_esimd.hpp` / `gdn_chunk.cpp`
  - XMX FP16 DPAS chunked DeltaNet scan; directly relevant analogue for our
    GDP recurrent layers (chunked matmul recurrence instead of token CPU scan).
- `src/kernels/xe/flash_attn_i4r.hpp`, `qsa_prompt_attn_esimd.hpp`
  - Intel XMX int8/FP16 attention and prompt QSA block scorer/top-k families;
    potential basis for GPU DSA attention/indexer.
- `src/prefill/gemm.cpp`, `gemm_w8a8_llm_parity.cpp`
  - dense LLM prefill W8A8/FP16 GEMM paths.

## Immediate applicability

Our timed expert weights are MXFP4 (type39, 32 values /17 bytes), so XeStrata's
iq_mmq cannot be called directly for them. Its grouped-expert launch/tile/
quantize algorithm is still the clearest reference. Options are to add an
MXFP4-in-tile XMX/DP4a body (weights kept 4-bit) or a W4A8 representation with
exact group scales; no decision/implementation yet.

Our layer mix also has GDP/DSA, not XeStrata's exact Mistral hybrid; kernels
must be adapted to our tensors/semantics and quality checked against our
llama.cpp reference. XeStrata is not used as a runtime dependency.
