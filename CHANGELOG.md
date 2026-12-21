# Changelog

All notable changes to Luonnotar are documented here. The project follows a lightweight Keep a Changelog style; versions use the versions in `pyproject.toml`.

## [0.1.0a0] - 2026-12-22

### Added

- C++20 / SYCL runtime core for Muse Glimmer 1.5 30B INT4 (Q4_K) on Windows, with LNF1 lossless weight preparation and mmap loading.
- CPU AVX-VNNI W4A8 GEMV and vector-accumulated batched W4A8 kernels for short verification/prefill blocks.
- SYCL / Level Zero GPU GEMV, budgeted weight residency (`layers` / `rows` policies), and XMX int8 batched prefill with CPU fallback.
- Hybrid KV cache: FP16 ring for local sliding-window layers and INT4(g32) history for global layers, plus session snapshots and prefix reuse.
- Python CLI: `doctor`, `prepare`, `tokens`, `run`, `chat`, `bench`, `serve`.
- Minimal OpenAI-compatible local HTTP server with SSE and non-streaming chat completions, reasoning content, basic tool-call parsing, and timing/usage fields.
- GGUF tokenizer/chat-template integration, streaming parser, sampling parameters, stop strings, and seed control.
- Static-image question answering through the mmproj vision tower: prompt expansion, bilinear position interpolation, spatial shuffle merging, projector, and mixed-embedding injection. CLI `--image` and OpenAI `image_url` data URLs are supported.
- DFlash-2 speculative decoding:
  - reference NumPy implementation and production hybrid drafter (Q4_K matmuls in C++ AVX-VNNI, other operations in NumPy);
  - automatic enable when a compatible `dflash-*.gguf` is found next to the main model; `--no-dflash` opt-out;
  - resident preload of draft auxiliary weights;
  - selector shortlist via `argpartition` with exact tie handling;
  - target features aligned to `dflash.target_layers` layer-input taps (`[2,14,26,38,50]`);
  - greedy and positive-temperature coupled verification;
  - adaptive draft length (K=7 baseline, up to 15 on fully accepted rounds) and K=7 default.
- OpenBLAS thread cap for draft-side small GEMMs to avoid thread oversubscription.
- Apache-2.0 license, NOTICE, third-party notices, Chinese README, English README summary, docs index, build/usage/limitations/requirements/environment/BENCHMARKS/architecture docs, CONTRIBUTING, and this changelog.

### Validation and known scope

- Unit tests: 26 passed, 1 skipped.
- Lossless smoke: DFlash speculative output matched ordinary greedy decoding token-for-token for 8 tokens on the same target verification path.
- Static-image QA smoke: a 56×56 red test image was answered correctly through CLI `--image`.
- Final acceptance measurement (release benchmark scope: ctx=512, high-confidence repetitive prompt, 128 output tokens, default resident DFlash with adaptive K): **decode 12.31 tok/s, end-to-end 10.61 tok/s**.
- General factual prompt at ctx=512, 48 output tokens measured about 6.3 tok/s decode / 5.8 tok/s end-to-end.
- 32K-context throughput and 64K–128K full-prefill performance are not claimed as complete. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
