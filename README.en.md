# Luonnotar — Mistral 5 Nano (NemoChonk 95B-A7B) MoE research

**Current branch: `moe-mistral5`. Research has pivoted to the new model. The previous Muse Glimmer 1.5 dense runtime and results are frozen in the archive and are no longer being optimized.**

The target is the user-downloaded Ollama model `mistral-5-nano:95b-a7b-q4_K_M` (real
GGUF architecture `nemochonk`, `NemoChonk Nano 95B A7B Preview`) on **Intel Arc
A750 8 GB + i5-12490F + 32 GB RAM + Windows 11**.

> **Status update (2026-12-23):** Both models (`mistral-5-nano:95b-a7b-q4_K_M` and
> `qwen4-35b-a3b` Q4_K_M) are fully downloaded. A locally compiled llama.cpp
> Vulkan baseline (inside this repository, using local toolchains) completed one
> 4096-context request for each model. These are **llama.cpp baseline results,
> not self-written Luonnotar dpc++/oneAPI kernel results**. Full evidence:
> [baseline smoke report](MoE/reports/baseline-smoke-2026-12-23/REPORT.md).

| Model (4096 context, single request) | Generated tokens | Load | Prefill | Decode | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Mistral 5 Nano 95B-A7B Q4_K_M | 41 | 16.24 s | 3.19 tok/s | 3.59 tok/s | exit0, natural EOS, complete Chinese reply |
| Qwen4 35B-A3B Q4_K_M | 57 | 7.20 s | 20.92 tok/s | 4.33 tok/s | exit0, natural EOS; English planning sentence before complete Chinese reply |

Prompts/templates differed and process wall clock included memory sampling, so these
are not a matched model ranking. No optimization was done this round.

## Previous dense stage (stopped)

The former Muse Glimmer 1.5 dense target (5 visible tok/s at strict 16K) was not
reached. The final lossless default measured about **2.25 tok/s** and was
bandwidth-limited. The research was stopped at the user's direction and archived at
`D:\Dev\Muse Glimmer 1.5` (weights, binaries, source, SHA-256 manifest).

- [Closeout report](MoE/reports/2026-12-23-dense-closeout/REPORT.md)
- Old `master` remains `cfc3247`; its dense docs remain under `docs/` as history.

## What the new GGUF actually contains

See the [model audit](MoE/reports/model-audit-2026-12-23.md) and its
[JSON](MoE/reports/model-audit-2026-12-23.json). Values were derived from the real
GGUF index, not guessed from the tag:

- **53,016,190,400 bytes**, GGUF v3, 1075 tensors; indexed layout matches the Ollama manifest exactly.
- 40 trunk blocks: **32 Gated DeltaProduct (GDP) + 8 DeepSeek Sparse Attention (DSA)** blocks; block 40 is a built-in **NextN/MTP** block.
- 8 DSA blocks use MQA 16:1, head_dim 256 and a top-2048 indexer; GDP uses 24 heads, state 128, three Householder steps and conv width 4.
- 3-stream wide residual; 4 dense FFN blocks (0,1,38,39); 8 GDP-only blocks; **28 trunk Latent-MoE blocks plus one MoE block in NextN**.
- **512 routed experts, top-10 + one shared expert** per MoE layer; latent 768, expert FFN 4096; squared-ReLU FFNs; router bias in score space, expert weight scale 3.16, weight norm on.
- Routed experts are **MXFP4 (GGML type 39)**: **49,627,004,928 bytes** in 58 up/down tensors; one up+down expert pair is **3,342,336 bytes**.
- Non-routed weights: about **3.37 GB**; built-in NextN block: about **1.76 GB** (no external drafter needed).

## Capacity reality

The routed experts alone are about 46.22 GiB — larger than 31.82 GiB system RAM
and far larger than 8 GB VRAM. Even with optimistic use of all RAM+VRAM, at least
roughly 9.6 GiB of routed experts must remain on SSD. One ordinary trunk token's
top-10 routed-expert bytes alone are about **0.936 GB** before shared/dense/attention
weights and activations. The design therefore combines four lossless techniques:

1. **Self-speculative decoding** from the built-in NextN/MTP block, with exact
   greedy/speculative-sampling verification, GDP/DSA state rollback and adaptive K.
   Drafts never bypass the full target model.
2. **Fine-grained CPU–GPU heterogeneous cooperation**: resident static weights and
   hot experts on GPU; warm experts computed on CPU; individual GEMMs split by
   output rows using calibrated device/link cost models.
3. **Sparsity-aware expert caching**: GPU hot + RAM warm tiers, LFU-aging, bounded
   promotion/demotion, and router-score lookahead prefetch of nearby candidates
   without changing the true top-10.
4. **Expert streaming from SSD**: exact per-expert up/down byte ranges from NVMe,
   bounded parallel reads, token grouping by expert for prefill, and reuse of hot
   experts across decode steps.

Technical design: [MoE/docs/ARCHITECTURE.md](MoE/docs/ARCHITECTURE.md).

## Runnable preparation code (no weights required)

- `MoE/moe_research/gguf_index.py`: read-only GGUF v3 parser, verified partial-prefix handling, exact quant byte accounting.
- `MoE/moe_research/model_layout.py` + `audit.py`: layer roles, expert ranges/sizes, complete model audit.
- `MoE/moe_research/cache.py`: `SparseAwareExpertCache` and sparse-router prefetch candidate selection.
- `MoE/moe_research/streaming.py`: exact range reader / bounded expert slice streamer.
- `MoE/moe_research/hetero.py`: fine-grained row-split planner for one quantized linear.
- `MoE/moe_research/speculative.py`: exact greedy/sampling verification, adaptive draft budget and cost model.
- `MoE/moe_research/quant_mxfp4.py`: reference MXFP4 decode, checked on a real layer3/expert0 slice from the verified download prefix.
- `MoE/moe_research/quant_k.py`: reference Q4_K/Q6_K decoders, smoke-checked on real leading blocks of `token_embd`/`output`.
- `MoE/moe_research/numerics.py`: float32 reference operators (chunked quantized linear, RMSNorm, SiLU, squared-ReLU, sigmoid, softmax).
- `MoE/moe_research/capacity.py` + `MoE/tools/plan_memory.py`: explicit-budget expert-slot / cold-byte / prefill-union planning; see the [capacity plan](MoE/reports/capacity-plan-2026-12-23.md) (conditional arithmetic, not measured peaks).
- `MoE/moe_research/state_memory.py` + `MoE/tools/estimate_state_memory.py`: shape-derived GDP/conv and DSA KV/indexer state estimate (about 214 MiB at 16K under FP16 KV/FP32 state assumptions; not a measured peak).

```powershell
python -m pytest MoE/tests -q
```

The current 31 tests are correctness/policy tests (real quant slices were also checked via separate tools), not throughput results.
The download is user-controlled and must not be stopped or restarted. After all
chunks arrive, the next steps are full SHA/manifest verification, complete audit,
reference numerics (MXFP4/Q4_K/Q6_K, GDP/DSA, latent MoE, NextN), a correct CPU
baseline, then GPU/SYCL kernels and the service.

## Milestone and scope

First deliverable: text CLI + local OpenAI-compatible streaming service + reproducible
benchmarks at 4K/16K, correctness first with no hard tok/s target yet. Deferred:
tools, vision, external DFlash, other MoE models/platforms. Old dense documentation
under `docs/` is retained as history only.

## License

Luonnotar source and docs: Apache-2.0 (Copyright (c) 2026 hamfreebird). Model weights
and auxiliary files are not distributed here and remain under their publishers' terms;
see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
