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

The local snapshot already contained `src/models/qwen4exp.cpp`. The patches were
applied with `patch --fuzz=3` to the 2026-12-10 snapshot; one conflict in
`src/llama-context.cpp` was merged manually (disabling `auto_fkvr` for
`LLM_ARCH_NEMOCHONK` unless the indexer k-pool requires it). Upstream code is
MIT-licensed; see the vendored `LICENSE` and `NOTICE` for details. These files
are references for the temporary validation baseline, not Luonnotar-owned
inference kernels.
