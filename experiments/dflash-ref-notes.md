# DFlash-2 NumPy 参考实现说明

`dflash_ref.py` 是 Muse Glimmer 1.5 DFlash-2 drafter 的独立 NumPy 参考实现，用于数值对照、selector 测试和生产 `FastDFlashDraft` 的基类。它直接从 GGUF 读取 Q4_K / BF16 / F32 张量并在 float32 NumPy 中执行 draft 前向；不是高性能生产 sampler。生产路径仍由目标模型验证候选块。

## 模型与输入契约

- drafter 文件不含 token embedding，也不含 target LM head；调用方通过 `embedding_fn`、`lm_head_fn` / `unary_logits_fn` 或直接 embedding/logits 回调提供这些映射。
- 目标特征为 5 个 layer-input 张量的拼接：目标层 `[2,14,26,38,50]`，对应主模型捕获的层输出索引 `{1,13,25,37,49}`（layer-input taps，与 llama.cpp DFlash2 参考一致）。`features_array` 形状为 `[T, 5*H]`，`T` 为本批上下文位置数。
- DFlash-2 层是局部滑动窗口结构；`update_context(features_array, base_pos)` 追加目标特征对应的 draft K/V，只保存窗口内位置。上下文 frontier 必须连续，`reset()` 清空状态。
- `propose(anchor_token_id, K, ...)` 生成 `K` 个 mask token 的候选 hidden/unary 分数，selector 按左到右 greedy 条件路径选择 token；返回 `list[int]` 或 `ProposalResult`（包含 hidden、unary logits、selector 细节）。
- 不修改 drafter/target 权重；参考路径只做反量化和浮点前向，不在磁盘写回任何权重。

## Selector

- selector 先按 unary 分数取每步前 `top_k` 候选，再沿条件边分数选择 greedy 路径；候选并列时按 token id 升序保持确定顺序；
- `argpartition` 仅用于加速候选排序，随后对边界并列做修正；`selector_hidden` 可做 BF16 rounding 后送入 selector 投影；
- 结果保留候选 id、unary 分数、条件边分数、选择索引和前驱 token，可用于条件概率 `q`/测试；
- 参考 selector 与生产 selector 的并列语义一致。

## 主要 API

```python
from experiments.dflash_ref import MuseDFlashDraft

draft = MuseDFlashDraft(
    "dflash-f60ab6dee108.gguf",
    lm_head_fn=target_unary_logits,  # [K,H] -> [K,vocab] float32
    cache_weights=True,
)
draft.reset()
draft.update_context(features)       # [T,33280] float32 target features
tokens = draft.propose(anchor_id, K=7)
```

- `propose` 也接受构造时设置的 `embedding_fn`，或逐次传入 `anchor_embedding` / `mask_embedding`；
- 默认把 `lm_head_fn` 返回值直接作为 unary 分数 `u_i`。若回调返回未缩放的 raw logits，可在构造或调用时传 `unary_scale=0.1961161345243454`、`unary_softcap=20.0`；否则应在回调内先完成与目标一致的处理；
- `return_details=True` 返回完整 `ProposalResult`；`update_context` 的 `base_pos` 必须与 draft frontier 对齐。

## 检查与测试

合成单元测试不依赖模型，真实权重测试为 opt-in：

```powershell
python -m pytest -q experiments/test_dflash_ref.py
$env:DFLASH_REF_GGUF = "D:\models\muse-glimmer\dflash-f60ab6dee108.gguf"
$env:DFLASH_REF_RUN_REAL = "1"
python -m pytest -q experiments/test_dflash_ref.py -k real
```

建议与生产路径的差异只应出现在速度与近似浮点累加顺序，而不是接受规则；对目标无损性仍以目标验证路径结果为准。
