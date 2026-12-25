# Real-chat latency research notes (2026-12-22)

> **历史文档（2026-12-25 起冻结）：** 以下研究笔记属于旧自研阶段，不是当前
> Inkling-2-mini + XeStrata 路线。当前方向见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

These notes record the negative/positive probes behind the current strict-target
work. They are not claims of achieved targets. See [BENCHMARKS.md](BENCHMARKS.md)
for the authoritative strict baseline.

## Confirmed user decisions

- Hardware is fixed to the current Arc A750 + i5-12490F + 32GB DDR4 desktop.
  - i5-12490F is Alder Lake: no Intel AMX.
  - No CXL/DIMM-NDP device is available.
  - TwinCore (arXiv:2612.28716) and TriMoE-style CPU/GPU/NDP placement target
    MoE cold experts; Muse Glimmer 30B is dense and has no experts to route.
- OpenVINO: only its graph-fusion/heterogeneous-scheduling ideas may be used;
  no new runtime dependency.
- Kernel rewriting/fusion and approximate math are allowed.
- Approximate final output is allowed (need not be verified by the full target),
  but the same fixed three questions must pass the manual rubric: complete
  Chinese answer, no severe repetition/truncation, about 256–400 characters,
  covering identity/capabilities/limitations.
- DFlash is now opt-in, off by default; its code and weights are retained for A/B.
- Targets remain strict: visible-content tokens / complete wall =
  6/5/4.5 tok/s at 32K/64K/128K, real history, no WARM_STATE, no benchmark-only
  sparse attention, stream and non-stream.

## Measured bottleneck

Short low-effort request profile, T4 target-verification block (~0.50 s):

- CPU W4A8 batch GEMM: ~0.40 s per block
- GPU attention: ~0.05 s per block
- other/quantization: ~0.03–0.05 s

The block reads roughly 15 GB of Q4_K weights on CPU; 15 GB / 0.4 s ≈ 35 GB/s,
close to this dual-channel DDR4 desktop's practical bandwidth. Kernel fusion
alone cannot reduce those weight bytes. GPU budget 3072→5120 selected 9→12
layers but batch verification still executes CPU batch for all layers; an
attempt to force resident layers through XMX GEMM made the same request slower
(36.4 s → 48.8 s), due to per-GEMM synchronization/copy overhead, and was
reverted. KMP_BLOCKTIME=200 made no measurable difference.

## Default/response probes

- Old default xhigh/max512, “介绍一下你自己”: wall 156.2 s, completion 512,
  visible content 0 chars (all hidden reasoning).
- xhigh/max1024 stream: wall 411.2 s, first reasoning 1.28 s, first visible
  content 287.0 s, completion 943, visible 332 Chinese characters.
- New default low + direct-answer system hint + max 2048:
  - with optional DFlash fixed K=3: wall 50.1 s, visible 80 tokens (1.60 tok/s)
  - DFlash disabled (current default): wall 52.8 s, completion 121, visible
    53 tokens (1.0 tok/s), reasoning 58 tokens.
- Strict 32K real multi-turn Q1 before the system hint: wall 196.81 s,
  visible 212 tokens = 1.08 tok/s; target 6 needs ~5.6×.

## Approximate-routing quality probes

All switches are gated by environment variables and off by default.

- Layer limit 39/52 or 49/52 (early exit, dropping the last layers): raw output
  was degenerate/repetitive (“friendly friendly…”, “repeated repeated…”).
- Skip 20 middle transformer blocks: empty/degenerate answer.
- Skip 10 selected middle blocks: a short coherent Chinese reply was produced,
  but it did not meet the complete-answer rubric and the speed gain was modest.
- Skip 20 FFN blocks (any tested set) or first 10 FFN blocks: empty output.
- Keep only 50% of FFN gate/up neuron rows (contiguous prefix): empty output.
- Q4 nibble mask experiments (Q3 0xEE, Q2 0xCC, Q1 0x88) in the CPU path:
  no usable visible content in tested paths. Caveat: mixed GPU-resident layers
  are full-precision, and CPU-only full precision also needed >8 tokens to reach
  visible content; a properly calibrated lower-bit cache/kernel (including GPU)
  is still required before drawing a final quality conclusion.
- A centered odd-level Q3 mask (`(packed & 0xEE) | 0x11`, weights mapped to
  1,3,...,15 to avoid downward bias) was also tested CPU-only with full
  consistent layers: 48 completion tokens produced no visible/reasoning text.
  A valid low-bit route therefore needs calibrated scales / proper Q2_K-style
  quantization and matching CPU+GPU kernels, not bit-masking.
- Direct user-recipient channel (no hidden reasoning) does **not** rescue simple
  low-bit weight masks. With full-Q4 GPU prompt prefill + CPU-decoded masked
  weights (via `LUONNOTAR_NO_GPU_LINEAR=1`), all-layer Q3/Q2 and FFN-only Q3/Q2
  each produced the same degenerate repeated `объяс` text; restricting Q3 to
  only layers 0–7 produced a brace/repetition fragment. The model is extremely
  sensitive to weight rounding; a learned calibration/QAT-style lower-bit model
  would be needed (not a simple nibble mask).
- GPU placement diagnostics on the direct-channel single-token path:
  - `layers` budget3072 vs6500 MiB: visible 2.27 vs 2.36 tok/s;
  - `rows` budget3072 /5600 MiB: 1.89 /1.83 tok/s (worse; small GPU GEMV row
    slices are inefficient);
  - `LUONNOTAR_NO_GPU_LINEAR=1` (CPU linear, GPU attention): 2.02 tok/s and
    ~0.376 s/token, essentially the same per-token time as GPU-resident layers.
    Existing GPU GEMV resident layers give almost no end-to-end benefit;
    CPU weight bandwidth is still the dominant cost.

## Self-speculation probe

Offline prompt/ngram-lookup simulation over the actual no-DFlash 111-token output
(58 reasoning + 53 visible tokens, prompt 177 tokens): 108 target passes for 111
tokens, average 1.03 tokens/pass. Simple prompt/ngram lookup has essentially no
coverage on this natural self-introduction, so it is not a worthwhile default
speculator by itself.

## Next candidates

1. Dense-compatible, calibrated lower-bit derived cache (Q2/Q3) with matching
   CPU and GPU kernels, measured against the fixed manual rubric and target.
2. Early-exit/self-draft proposals verified by the full target, if a useful
   draft accuracy can be found; coarse layer skipping currently fails.
3. Native CPU-GPU scheduling/fusion that reduces synchronization and shares
   quantized activations/layouts; must demonstrate simultaneous CPU/GPU work,
   not sequential XMX calls.
4. More aggressive mathematical approximations only after a quality checkpoint
   is established; the current model is very sensitive to coarse perturbations.

## Round 9 diagnostics: GPU GEMV and structured FFN pruning

- GPU GEMV (single-token direct path) was rewritten to accumulate the per-group
  weighted partial dots in each lane and perform the subgroup reduction once
  after the group loop instead of once per group. Short direct-channel result:
  budget3072 decode ~0.365 s/token (vs ~0.376 before); budget6500 decode
  ~0.346 s/token (vs ~0.373 before), i.e. roughly 3–7% better, still far from 5.
- Added a derived-LNF research path that narrows the FFN hidden dimension by
  selecting 256-neuron groups, with weight-norm importance ranking. Main LNF is
  untouched; derived caches live under the workspace parent.
  - Even 50% groups: output repeats `#` (unusable).
  - Norm-top 50%: English repetition; residual scaling α=√2 or2.0 made it
    token-soup garbage (unusable).
  - Norm-top 75% (58/78 groups): **coherent, correct-identity** Chinese answer
    (Muse Glimmer; not ChatGPT/OpenAI) and a normal list of capabilities.
    With `LUONNOTAR_NO_GPU_LINEAR=1`: wall29.10s, visible66 tokens, decode
    22.36s/67 tokens = 0.334 s/token (about 11% faster decode than original
    full-CPU path); with GPU layers enabled it was slower (~0.382 s/token).
  - This proves structured pruning can preserve this short answer at 75%, but
    the ~0.33 s/token speed is still ~2× too slow for the 16K 5 tok/s target;
    going to 50% without retraining/QAT breaks quality.
- Scripts: `scripts/rank_lnf_ffn_groups.py` and
  `scripts/prune_lnf_ffn.py`; ranking JSON `ffn-group-importance.json` and
  derived caches under `D:\Dev\library-muse-glimmer-1.5-latest\lnf-prune-*`
  are research artifacts outside the repo.
- Strict 16K check of the top75% FFN derived cache (NO_GPU_LINEAR=1, same
  direct-channel default): prior turn437.32s (excluded, 15% faster prefill);
  Q1 took341.86s, emitted979 tokens and hit finish=length (server e2e2.864
  tok/s; no output-length/punctuation quality check passed). Its long reply
  pushed the next prompt to16416 tokens > context16384, so Q2 returned HTTP400.
  The short “介绍一下你自己” probe was coherent, but the fixed ~400-character
  question makes this pruned model ramble/truncate and breaks the strict
  multi-turn protocol. The top75 artifact is therefore **not a usable
  acceptance candidate** despite its short-answer speed.
- Further threshold probe: norm-top62.5% FFN (49/78 groups, 10.71GB file) with
  NO_GPU_LINEAR=1 completed120 tokens in40.46s (decode0.274s/token, visible2.97
  tok/s for that short capped probe), but produced repeated `## 欢迎！我是 Muse
  Glimmer 本地 AI 助手` headings and finish=length. It is unusable quality-wise;
  the coherent short-answer threshold lies between about62.5% and75% FFN width,
  which cannot supply the ~2× weight-byte reduction needed for 5 tok/s.
- Round12 per-token dynamic FFN prototype (`LUONNOTAR_FFN_DYNAMIC_GROUPS`):
  gate is evaluated at full width; only the top-N 256-neuron groups scored by
  gate activations get up projection, and the down projection reads only those
  groups (`linear_w4a8_groups` CPU kernel). With absolute-gate scoring, G=20
  produced garbled numbers/words (120 tokens/49.07s, decode0.304s/token) and
  G=39 produced repeated `我不是 Muse 的本地 AI 助手...` (decode0.365s/token).
  Switching the score to summed SiLU(gate) improved the opening of G=39 into
  correct identity text, but it still devolved into repeated `基于 Muse AI 的 AI
  编程助手...` (120 tokens/53.28s, decode0.375s/token). Dynamic per-token group
  selection is not quality-usable at these ratios and gate-full execution also
  limits the theoretical speedup; no acceptance candidate yet.

## User decision after round 12: no quality-degrading approximations

The user permanently excluded pruning, skipping, lower-than-Q4 weight caches,
dynamic FFN group dropping, early exit, and direct DFlash draft output. Only
quality-preserving optimizations are allowed (floating-point reassociation,
kernel fusion, layout/scheduling, CPU–GPU parallelism, with no intentional
loss of effective precision). Per this decision:

- all four derived pruning LNF caches and `ffn-group-importance.json` were
  deleted from the workspace parent (main LNF/DFlash/mmproj/sidecars untouched);
- the pruning/ranking scripts and the lossy routing/weight-mask/dynamic-FFN C++
  switches were removed from the source tree;
- the negative-result record above is retained only as documentation.

### Quality-preserving GPU GEMV follow-ups (all reverted when slower)

After removing the lossy code, two further GEMV experiments were tried on the
same direct-channel short probe with budget6500:

- merging four code bytes into one 32-bit load per lane and two 32-bit
  activation loads: wall40.28s/completion91, decode31.89s (about0.350 s/token),
  slower than the scalar-load one-reduction version (~38s, decode30.08s);
- assigning two output rows per subgroup to reuse activation loads: wall39.27s,
  completion88, decode31.01s (~0.352 s/token), also slightly slower.

Both were reverted; current best quality-preserving GPU GEMV stays at the
single subgroup reduction after the group loop (about0.346 s/token at budget
6500 before the short probe's output-length variation). No new target progress.

### Quality-preserving CPU prefetch pass (kept)

The single-token `linear_w4a8` got an explicit four-group-ahead prefetch of
both weight cache lines (128 bytes/group). Same direct-channel short probe at
budget6500:

- no CPU prefetch: ~0.346 s/token;
- prefetch two groups ahead: ~0.332 s/token;
- prefetch four groups ahead: ~0.331 s/token (best);
- prefetch eight groups ahead: ~0.344 s/token (reverted).

Four groups ahead is kept; it preserves all weights/math and is a small (~4%)
quality-preserving gain. `server.conf` now defaults GPU_BUDGET_MB=6500; the
engine still allocates only what fits (12 resident layers, 3.54GiB).
