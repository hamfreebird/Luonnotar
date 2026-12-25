# Changelog

All notable changes to Luonnotar are documented here. The project follows a lightweight Keep a Changelog style; versions use the versions in `pyproject.toml`.

## [Unreleased] - 2026-12-25

### Added

- Inkling-2-mini GGUF download and audit completed (17,627,940,768 bytes,
  SHA-256 `cbdf3fa9…a81af4`, `inkling2_loop`, 128 experts/top-8, native
  1,048,576-token context).
- A real `serve-xestrata` 262,144-token service reached READY on the A750:
  `/health`, `/v1/models`, non-stream/stream chat completions and an
  11,021-token prompt were exercised.  The 256K default configuration keeps
  all 2,256 non-VRAM experts plus the 35-slot prompt lend region in pinned
  host RAM (0.00 GiB read from the model file), and its Elastic KV plan has
  Tier2(NVMe SSD)=0 pages.
- `start-inkling.bat` at the repository root starts the Inkling service and
  writes a timestamped console transcript, a run-context record and copies of
  the wrapper/engine logs under `<state-dir>/logs`.
- Per the user's 2026-12-26 decision, the 262,144-context service is recorded
  as **usable but unverified** for the full-length prompt.  The full 261,021-
  token run was cancelled after reaching 90,624 tokens because of a desktop
  Explorer XAML crash (not reproduced as a GPU/memory event).

### Fixed

- A750/XeStrata xe0.2.23-4 source build with oneAPI 2026.2: accept IntelLLVM,
  restore picojson, avoid FP64 in the kv_i4r lambda, trim QSA shapes, and
  enable IQ4_NL gate/up experts (type 20) for the downloaded GGUF.
- SYCL's default persistent-cache directory was unwritable in the desktop
  sandbox; `OSUtil::makeDir` then spun on `NtCreateFile`.  The bridge now puts
  the SYCL cache under the writable state directory.
- FileExpertSource's pinned, mapped host-USM expert complement now reports
  itself kernel-readable, so `--pcie-frac 1` can use PCIe RAM→VRAM expert
  copies instead of falling back to CPU expert computation.
- Elastic KV Tier1 growth at 10,240 + 65,536 = 75,776 tokens reproducibly
  hit a device-lost boundary; the local `XESTRATA_ELASTIC_KV_PREGROW=1`
  switch allocates the full planned Tier1 on first use, and the 11,021-token
  prompt then exercises the full 262,144-token allocation.
- The timed expert prompt path could choose the int8 (XMX SG8) products for
  small prompts and produce non-finite logits before the first token
  (reproduced at 07:42 with 166/305-token requests). The bridge now defaults
  `XESTRATA_PLAIN_MMQ=0`, forcing the FP16 prompt path; 27/237/381-token
  requests returned `content="OK"` afterwards with no non-finite log lines.

### Changed

- Qwen4 development stopped and the Qwen4 model/Luonnotar snapshot was archived to
  `K:\models\Qwen4 35B-A3B`; the unvalidated paused grouped-expert GEMV experiment
  is preserved on branch `archive/qwen4-2026-12-25` (`684fec2`).
- Active research target pivoted to Inkling-2-mini (currently downloading); the
  inference direction is now an embedded XeStrata xe0.2.23-4 engine as the default
  backend. Previous self-developed backends for Qwen4, Mistral 5 Nano and Muse
  Glimmer 1.5 remain optional (`self`) backends.
- Documentation now states an explicit four-model whitelist only: Qwen4 35B-A3B,
  Mistral 5 Nano 95B-A7B, Muse Glimmer 1.5 30B, Inkling-2-mini. Legacy engine
  docs and research reports carry history/frozen notices.
- Inkling follow-up requirements (2026-12-25): target 256K (262,144) context on
  the fixed A750 8GB + 32GB RAM machine; per-token active parameters in VRAM,
  remaining weights in RAM; KV/state prefers VRAM and may spill to RAM; no SSD
  reads or pagefile during inference; first deliver a usable text-only
  OpenAI-compatible service (models, chat completions stream/non-stream, health)
  with no initial speed gate.

### Added

- `docs/CURRENT_DIRECTION.md`: confirmed post-pivot requirements, backend direction,
  four-model whitelist and archived-state references.

## [0.1.0a0] - 2026-12-22

### Added

- Requirement update (2026-12-22): add 8K/16K contexts/presets/shortcuts (`start_8k.bat`, `start_16k.bat`), keep legacy 32K/64K/128K configs, default `PRESET=16k`, and make **16K visible e2e 5 tok/s** the only hard target (higher welcome; other contexts report-only).
- All `start_*.bat` launchers moved to the workspace root (parent of the Luonnotar repo) to keep the project tree clean; the bat now locates `Luonnotar\scripts\launch_server.py`; docs updated.
- Default server direct-answer channel (raw user recipient; no hidden reasoning tokens) with truthful Muse Glimmer system identity hint; opt out via `LUONNOTAR_NO_DIRECT_CHANNEL=1`. Short “介绍一下你自己” with DFlash off: prompt201, completion/visible≈129, prefill8.42s+decode51.83s≈60.3s → ~2.14 visible tok/s, correct identity/capability list.
- `LUONNOTAR_NO_GPU_LINEAR=1` diagnostic: GPU-resident GEMV layers gave essentially no single-token speed benefit versus all-CPU linear; rows policy and higher budgets were not faster. True CPU–GPU row/tensor overlap remains the focused research direction.
- Strict 16K non-stream real-chat baseline with the new default (DFlash off, direct answer channel, full dense KV, no WARM_STATE): genuine prior turn 515.31s (excluded); Q1/Q2/Q3 walls 72.44/71.65/73.70s, visible tokens 165/162/165, visible e2e 2.278/2.261/2.239 tok/s, mean **2.259 tok/s**, reasoning=0; target 5 requires ~2.21× more speed.
- Strict 16K stream baseline (same default): prior turn 511.81s excluded; Q1/Q2/Q3 walls 71.21/70.53/70.75s, visible165/162/165 tokens, first visible content 4.79/4.24/4.40s, mean visible **2.315 tok/s** (usage2.329), reasoning=0; target 5 still needs ~2.16×. Saved `benchmarks/real_chat/results-16k-stream.json`.
- Added layer-scoped/FFN-only weight-mask diagnostics (`LUONNOTAR_MASK_FFN_ONLY`, `LUONNOTAR_WEIGHT_MASK_LAYERS`). In direct-channel tests even FFN-only Q3/Q2 and only layers0–7 Q3 degraded into repeated `объяс`/brace garbage, confirming simple low-bit rounding is not a viable approximation path.
- 8K strict non-stream report-only baseline (new default): prior turn222.09s excluded; Q1/Q2/Q3 walls69.85/96.04/71.18s, visible170/236/172 tokens, mean visible **2.436 tok/s** (usage2.449), reasoning=0; saved `benchmarks/real_chat/results-8k-nonstream.json`. No 8K stream run.
- GPU GEMV now reduces subgroup partials once after the per-group weight loop rather than once per group (roughly 3–7% single-token direct-path gain). Added derived-LNF FFN group-pruning diagnostics (`scripts/rank_lnf_ffn_groups.py`, `scripts/prune_lnf_ffn.py`, `LUONNOTAR_FFN_OUTPUT_SCALE`): norm-top75% FFN yields a coherent answer at ~0.334 s/token with CPU linear, but norm-top50% and smaller are unusable; still far from 16K 5 tok/s.
- Strict 16K test of the top75 FFN derived cache failed the protocol despite a coherent short probe: Q1 emitted979 tokens in341.86s with finish=length, overflowed the next prompt to16416 tokens >16384, and Q2 returned HTTP400. Recorded in RESEARCH_NOTES/BENCHMARKS; not a usable candidate.
- FFN width threshold probe: top62.5% (49/78 groups) produced repeated `## 欢迎！我是 Muse Glimmer...` headings (finish=length, 120 tokens in40.46s, ~2.97 visible tok/s in capped short probe); unusable. Coherent short-answer threshold lies between62.5% and75%, incompatible with the needed ~2× byte reduction.
- Added gated per-token dynamic FFN group selection (`LUONNOTAR_FFN_DYNAMIC_GROUPS`, CPU sparse-group down kernel). G20/G39 probes produced garbled or repeated text even with SiLU-gate scoring; gate-full cost also limits speed. Research-only, default off.
- Per user decision, all quality-degrading approximation paths were removed from the source tree (layer/FFN skipping, weight-mask/Q3-Q2 experiments, FFN-width pruning/scaling, dynamic group dropping, pruning/ranking scripts). Their negative results remain documented only in RESEARCH_NOTES. The four derived pruning caches and ranking JSON were deleted from the workspace parent; main LNF/DFlash/mmproj/sidecars untouched. Future work is quality-preserving only.
- Quality-preserving single-token CPU W4A8 kernel now prefetches four groups ahead (two cache lines per group): direct-channel short probe at GPU budget6500 decode improved to ~0.331 s/token from ~0.346 (8 groups ahead was slower at ~0.344). Default server.conf GPU_BUDGET_MB raised from3072 to6500 (engine still falls back to what actually fits, 12 resident layers/3.54GiB on this A750).
- Optional self-speculation / approximate research (all **off by default**, env-gated): `LUONNOTAR_LAYER_LIMIT` early-exit at N layers, `LUONNOTAR_SKIP_LAYERS` block skipping, `LUONNOTAR_SKIP_FFN_LAYERS`, `LUONNOTAR_FFN_KEEP_ROWS`, and `LUONNOTAR_WEIGHT_MASK` (Q4 nibble bit-mask). Initial quality probes: skipping 20 middle layers or 20 FFNs produced empty/degenerate replies; 10-layer skipping gave only a short coherent reply; Q3/Q2/Q1 weight masking produced no visible content in the tested paths. These knobs are research diagnostics, not endorsed defaults.
- DFlash is now **disabled by default** per real-chat latency decision; use `--dflash` (or non-empty `LUONNOTAR_DFLASH`) explicitly for the optional external drafter. `server.conf` defaults `DFLASH_ENABLED=0`; existing DFlash weights/code remain available for A/B comparison.
- New-default no-DFlash HTTP check on “介绍一下你自己”: wall 52.8 s, completion 121, visible 53 tokens (1.0 visible tok/s), reasoning 58 tokens; the previous direct-answer+DFlash K3 default was wall 50.1 s / visible 80 tokens (1.6 tok/s). Both still fail the strict 6/5/4.5 targets.
- Real-chat latency work: server defaults changed to `reasoning_effort=low` and `max_tokens=2048` (previous xhigh/512 reproduced a 156 s reply with 512 hidden-reasoning tokens and zero visible content). DFlash defaults to fixed K=3 and 8 CPU batch threads for general chat; benchmark-only retrieval-sparse global attention is now opt-in via `LUONNOTAR_SPARSE_GLOBAL=1` and full dense global KV is the default.
- Strict real-conversation benchmark `scripts/bench_real_chat.py` with deterministic 32K/64K/128K multi-turn histories, a genuine prior generated assistant turn (no WARM_STATE, no max_tokens=0), fixed questions, stream/non-stream runs, visible-token/wall hard metric and usage-token/reasoning diagnostics.
- BF16 XMX attention kernels (`LUONNOTAR_XMX_ATTENTION`, default enabled): chunked QK^T, FP32 softmax and PV for full global KV on GPU; local sliding-window layers retain the scalar GPU path. `LUONNOTAR_XMX_ATTENTION=0` selects the old path.
- GGUF-less main-model warm start: a 10.3 MB `*.gguf.meta.json` metadata sidecar plus the existing LNF1 cache is enough to run text, DFlash and vision; the 15.7 GB original main GGUF can be deleted. DFlash/mmproj original GGUFs remain required.
- `start_32k.bat`, `start_64k.bat`, `start_128k.bat` shortcut entry points and a `32k` preset (32768), in addition to `start_server.bat --preset` and `server.conf`.
- Detailed launcher diagnostics (preset/config, resolved paths and file sizes, GGUF/sidecar/LNF/DFlash/mmproj/warm-state checks, DLL, effective arguments) and per-request HTTP logs (status, prompt/completion/reused tokens, prefill/decode/TTFT, e2e tok/s, finish reason). Prompt/response text is logged only when `LUONNOTAR_LOG_CONTENT=1`.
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
- SYCL GPU attention for local FP16 ring and global INT4 KV (FP16 predecode, query-block K/V sharing, split-K online-softmax reduction); optional CPU fallback via `LUONNOTAR_GPU_ATTENTION=0`.
- DFlash cross-request prefix reuse: target tail-feature capture, sliding-window feature ring, KV/context rewind/rebuild, and synchronized final-anchor KV/features.
- Retrieval-aware approximate sparse global attention for long incremental requests (dense recent tail + rare-query-token windows; `LUONNOTAR_NO_SPARSE_GLOBAL=1` opt-out).
- LNF1 ring capacity reserve (`n_swa+256`) for safe batched chunk writes; default XMX prefill chunk 512 with `LUONNOTAR_XMX_TMAX` override.
- OpenAI service extensions: `logprobs`/`top_logprobs`, `stream_options.include_usage` with timings, `response_format` JSON object/schema validation + corrective retries, explicit rejection for unsupported `tool_choice` values, `continue_final_message` prefix continuation, and `/v1/models/{id}`.
- `start_server.bat` + `server.conf` + `scripts/launch_server.py` with config-file defaults, `--preset 64k|128k`, and command-line override + startup preflight checks.
- Fixed-seed long-context multi-turn fixture/benchmark (`scripts/bench_long_context.py`) with exact token padding, needle retrieval, warmup phases, and final-turn e2e measurement.
- Saved warm-state workflow (`.lnrs` KV snapshot, DFlash feature ring, prompt-end logits, metadata): CLI/server `--warm-state`, launcher `WARM_STATE`, 64K->128K snapshot migration with same ring layout, and prefix-extended 128K fixture/warm tooling.
- Apache-2.0 license, NOTICE, third-party notices, Chinese README, English README summary, docs index, build/usage/limitations/requirements/environment/BENCHMARKS/architecture docs, CONTRIBUTING, and this changelog.

### Validation and known scope

- Unit tests: the earlier model-present suite was 34 passed, 1 skipped; the 5 metadata/sidecar-focused tests pass. After removing the original main GGUF, model-dependent tests skip automatically (non-model suite: 19 passed, 19 skipped).
- Lossless smoke: DFlash speculative output matched ordinary greedy decoding token-for-token for 8 tokens on the same target verification path.
- Static-image QA smoke: a 56×56 red test image was answered correctly through CLI `--image`.
- Final acceptance measurement (release benchmark scope: ctx=512, high-confidence repetitive prompt, 128 output tokens, default resident DFlash with adaptive K): **decode 12.31 tok/s, end-to-end 10.61 tok/s**.
- Long-context warm-state HTTP acceptance (fixed synthetic multi-turn fixture, needle answer correct, no auth, single-request serial server):
  - 64K: prompt65408, 128 outputs, wall **11.911 s**, end-to-end **10.75 tok/s**.
  - 128K: prompt130944 (64K fixture extended before final question), 128 outputs, wall **12.391 s**, end-to-end **10.33 tok/s**.
  - 64K warmup total ~3128 s; 128K warmup total ~8371 s (64K warm + 5243 s prefix-extension prefill). Results use approximate retrieval sparse global attention (default dense tail128/window4) and saved prompt-end logits; see docs/BENCHMARKS.md for protocol/caveats.
- General factual prompt at ctx=512, 48 output tokens measured about 6.3 tok/s decode / 5.8 tok/s end-to-end.
- The fixed 64K/128K warm-state HTTP acceptance targets above are met; general/32K workloads, arbitrary long-document quality and lossless full-context attention are not claimed. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
