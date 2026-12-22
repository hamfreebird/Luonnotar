# Luonnotar

A Windows-native inference runtime specialized for **Muse Glimmer 1.5 30B INT4 (Q4_K)** on **Intel Arc A750 (8 GB)**. The core is written in C++20 with SYCL/Level Zero; the Python front end provides a CLI, chat templates, static-image question answering, and a minimal OpenAI-compatible HTTP server.

> **Hardware scope:** kernels, layouts, and scheduling have only been validated on an Intel Arc A750 8 GB + Core i5-12490F + 32 GB RAM + Windows 11 machine. Other GPUs, CPUs, drivers, and models are not guaranteed to work. See the [limitations](docs/LIMITATIONS.md). This is an early `0.1.0a0` project.

## Highlights

- **Local LLM inference:** CLI commands `doctor`, `prepare`, `tokens`, `run`, `chat`, `bench`, and `serve`; native chat template, streaming, reasoning channel, and basic tool-call formatting.
- **Hybrid CPU/GPU execution:** custom W4A8 AVX-VNNI CPU kernels, SYCL/Level Zero GPU GEMV, XMX int8 batched prefill, memory-budgeted weight residency.
- **DFlash-2 optional speculative decoding:** disabled by default for real-chat latency; enable explicitly with `--dflash` (or non-empty `LUONNOTAR_DFLASH`) when a `dflash-*.gguf` drafter is present; supports optional adaptive draft length, greedy and coupled positive-temperature sampling.
- **Static image QA:** mmproj vision tower, prompt placeholder expansion, and visual embedding injection through CLI `--image` or OpenAI `image_url` data URLs. Video and audio are not supported.
- **State and cache management:** local FP16 SWA ring + global INT4(g32) KV cache, prefix reuse, message and KV snapshots.
- **OpenAI-compatible local API:** `/health`, `/v1/models`, `/v1/chat/completions` (SSE streaming and non-streaming JSON; one request at a time).

## Measured performance

These are measurements on the validated A750 machine, not general guarantees.

| Workload | ctx | Output tokens | Decode | End-to-end |
| --- | ---: | ---: | ---: | ---: |
| Repetitive high-confidence prompt (`ha ha …`, 11 prompt tokens), adaptive DFlash | 512 | 128 | **12.31 tok/s** | **10.61 tok/s** |
| Factual short prompt (`The capital of France is Paris. The capital of Germany is`) | 512 | 48 | about 6.3 tok/s | about 5.8 tok/s |
| Fixed synthetic multi-turn history + numbered list (64K, HTTP/warm-state protocol, approximate sparse global) | 65536 | 128 | about 10.85 tok/s | **10.75 tok/s** |
| Fixed synthetic multi-turn history extended from the 64K fixture (128K, HTTP/warm-state protocol, approximate sparse global) | 131072 | 128 | about 10.48 tok/s | **10.33 tok/s** |

The first row is the short-context release run: wall 12.06 s, prefill 1.64 s, decode 10.40 s. Speculative acceptance is prompt-dependent; general factual prompts are slower. The long-context rows use saved warm states, approximate retrieval-sparse global attention (default dense tail 128, ±4 query-token windows), and prompt-end logits; warmup/state loading is excluded from final-request wall time. **General/32K workloads and lossless arbitrary long-document quality are not claimed.** See [benchmarks (Chinese)](docs/BENCHMARKS.md) for conditions, commands, and numerical checks.

A DFlash smoke test matches ordinary greedy decoding token-for-token over 8 output tokens. Different backends are not bitwise identical; the lossless criterion applies to the same target verification path.

## Requirements

- Windows 11 x64, native (no WSL)
- Intel Arc A750 8 GB; Intel oneAPI 2026.2 (DPC++/SYCL, Level Zero runtime)
- Visual Studio MSVC C++ build tools
- Intel Core i5-12490F or compatible AVX-VNNI x86 CPU (current specialized target)
- Python ≥ 3.10; dependencies are in [pyproject.toml](pyproject.toml)
- Model files are **not included**: main Muse Glimmer 1.5 30B INT4 Q4_K GGUF (after building LNF1 and keeping its `*.gguf.meta.json` sidecar, the 15 GB original main GGUF can be removed), optional vision `mmproj-*.gguf`, optional `dflash-*.gguf`. See [environment](docs/ENVIRONMENT.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Quick start

```powershell
# 1. Build the C++ core (requires MSVC and Intel oneAPI; paths are documented in docs/BUILD.md)
.\scripts\build_core.bat

# 2. Install the Python package (optional vision extra included)
python -m pip install -e ".[dev,vision]"

# 3. Place model files outside the repository, e.g. D:\models\muse-glimmer\
$env:LUONNOTAR_GGUF = "D:\models\muse-glimmer\model-ded20b3bb3e9.gguf"

# 4. Build the lossless LNF1 weight cache (first run; roughly 15 GB)
python -m luonnotar prepare --gguf $env:LUONNOTAR_GGUF

# 5. Raw continuation (no chat template), greedy
python -m luonnotar run --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 32 --temperature 0 --context 512 --gpu-budget-mb 3072

# 6. Chat-template inference
python -m luonnotar run --prompt "Reply with exactly: OK" --reasoning-effort low `
  --max-tokens 40 --temperature 0 --context 512 --gpu-budget-mb 3072

# 7. Static-image QA when mmproj-*.gguf is present
python -m luonnotar run --image .\red.png --prompt "What is the dominant color? Reply briefly." `
  --max-tokens 24 --temperature 0 --context 4096 --image-max-tokens 16 --gpu-budget-mb 3072

# 8. Minimal OpenAI-compatible local server
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 4096 --gpu-budget-mb 3072

# 9. Launchers live in the workspace root (parent of Luonnotar), keeping the repo clean
cd D:\Dev\library-muse-glimmer-1.5-latest
.\start_16k.bat       # default / current 16K target
.\start_8k.bat        # 8K context
.\start_32k.bat       # legacy 32K; 64K/128K shortcuts are also present
```

For full CLI/HTTP details see [usage (Chinese)](docs/USAGE.md). For building and troubleshooting see [build (Chinese)](docs/BUILD.md). The main documentation is in Chinese: [docs/README.md](docs/README.md).

## Scope and non-goals

- Only the Muse Glimmer Q4_K model family and the validated 8 GB A750 environment are targeted.
- Primary Q4_K weights remain numerically unchanged; LNF1 only repacks them losslessly.
- Static images only; no video/audio, training/LoRA, multi-request batching, multi-GPU, CUDA/ROCm, or general portability.
- Long-context attention has a SYCL GPU path with split-K and optional retrieval-aware sparse global attention. Fixed 64K/128K warm-state HTTP targets are measured; arbitrary long-document quality and lossless sparse approximations are not claimed.

## License

Luonnotar source and documentation are licensed under the **Apache License 2.0**; Copyright (c) 2026 hamfreebird. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The Apache-2.0 license does **not** cover model weights or third-party dependencies. Model weights must be obtained separately from their publisher and used under their own licenses and usage policies.
