# XMX grouped expert integration notes (rounds 80-84)

> **历史 / 冻结（2026-12-25）：** 旧自研 MoE 阶段已停止；当前路线已改为完整嵌入
> XeStrata engine 作为默认后端。本文只保留历史证据；当前方向见仓库
> `docs/CURRENT_DIRECTION.md`。

Validated on Arc A750 with our own SYCL probes:

- FP16 joint_matrix 8x8x16: maxerr=0.
- INT8 joint_matrix 8x8x32: maxerr=0, row_major B load works, int32 accum works.

The next real kernel must solve per-32-block scaling:

- INT8 XMX accumulates K32 integers. MXFP4 block scale d and activation int8
  block scale vary per K32 block. A raw integer accumulation across blocks is
  wrong. Options:
  1. one K32 mad per block, apply d*activation_scale into an FP32 accumulator
     (joint_matrix_apply/float accumulator), reset int accumulator per block;
  2. FP16 XMX: decode MXFP4 integer code*kv into FP16 per tile, convert
     activations to FP16, accumulate FP32 over all K (no per-block scaling);
     verify FP16 activation quality vs current FP32/INT8 path.

A tile must cover multiple rows and up to 8/16 tokens per subgroup and be
grouped by expert bucket. The first implementation should be a standalone
probe that compares one expert tile against the CPU dot reference, then
replace `gemm_expert_buckets` via an opt-in env.

No XMX forward integration or measured prefill speed gain yet.
Current real-fixture N16384 prefill remains 11.98 tok/s (target >=200).
