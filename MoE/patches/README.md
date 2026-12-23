# Local llama.cpp baseline patches

These two unmodified upstream patches are kept for provenance. They are applied
to the local llama.cpp source snapshot used only to build the first runnable
baseline inside `MoE/vendor/` (ignored by Git because it is a large third-party
source/build tree).

- `upstream-80ca635e-nemochonk-support.patch`:
  NemoChonk Nano/Flash support, upstream commit
  `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (PR #35028).
- `upstream-3ea58b12-nemochonk-mtp.patch`:
  built-in MTP support, upstream commit
  `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` (PR #35052).
- `upstream-33890-strided-expert-ids.patch`:
  upstream PR #33890, copies strided expert-id rows with 2D async copies instead
  of copying the padding span. Fixes the Mistral/Vulkan `sched_copy_experts`
  assertion (`id >= 0 && id < n_expert`) seen with automatic expert offload and
  with `draft-mtp`.
- `luonnotar-server-end-checkpoint.patch`:
  Luonnotar-authored diagnostic change to `tools/server/server-context.cpp`
  which creates a context checkpoint after a completion finishes. It exercises
  the server's own hybrid/recurrent state path; in the old chat API it did not
  raise the observed cache hit, so it is not claimed as an optimization win.
- `luonnotar-server-hybrid-checkpoints.patch`:
  Combined current vendor diff for Luonnotar's end-of-generation and periodic
  (every 16 generated tokens, only when `n_ctx > checkpoint_min_step`)
  checkpoints. The periodic snapshots let a new request reuse up to the true
  text/token LCP when detokenization/retokenization drifts mid-answer. Verified
  at Qwen4 16K: mean visible end-to-end 16.388 tok/s with chat API.

The local snapshot already contained `src/models/qwen4exp.cpp`. The patches were
applied with `patch --fuzz=3` to the 2026-12-10 snapshot; one conflict in
`src/llama-context.cpp` was merged manually (disabling `auto_fkvr` for
`LLM_ARCH_NEMOCHONK` unless the indexer k-pool requires it). Upstream code is
MIT-licensed; see the vendored `LICENSE` and `NOTICE` for details. These files
are references for the temporary validation baseline, not Luonnotar-owned
inference kernels.
