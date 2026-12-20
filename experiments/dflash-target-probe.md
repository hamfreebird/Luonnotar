# DFlash 真实目标验证记录（2026-12-21）

脚本：`experiments/dflash_spec_probe.py`、`experiments/dflash_unary_modes.py`。
目标：本机真实主模型（LNF1 缓存，GPU 预算 3072 MiB，8 线程，XMX 批量 prefill/verify）。
提案器：`experiments/dflash_ref.py`（NumPy 参考实现，非性能路径）。
验证方法：prompt 13 tokens，先 `eval_capture` 取目标 [2,14,26,38,50] 残差特征，
`update_context` 后每轮 `propose -> target.eval_all([anchor]+drafts) -> 贪心接受/回退`。
所有验证 token 都由目标 forward 产生；draft 只提供候选。

## 1. 贪心验证（target 是输出权威）

- K=2、生成 8 个 token：与不使用 draft 的顺序 target 路径 **逐 token 完全一致**，
  `' Berlin. The capital of Italy is Rome'`；三轮接受数 `[1, 2, 1]`。
- K=15、生成 24 个 token（此处用目标最终 logits 作 unary，默认 `final`）：
  前 19 个生成 token 与顺序 target 一致；第 20 个在目标验证 batch 给 `28405`，
  顺序单 token target 给 `290`。按同一历史核对 logits：
  - 顺序路径：`290=16.17`、`28405=15.97`（差 0.20）；
  - XMX batch 验证：`28405=16.417`、`290=16.280`（差 0.14）。
  这是批量 XMX 路径与单 token CPU/GPU GEMV 路径的数值近并列翻转，不是 draft 接受逻辑错误。
  验证函数的每个 committed token 都是同一批量目标 logits 的 argmax。
  **因此“与不使用 draft 的顺序 target 逐 token 完全一致”目前在近并列 argmax 上会有少量翻转；
  验收口径需明确是对同一 target 数学/同一验证路径无损，还是要求与旧顺序路径逐位一致。**

## 2. Unary 约定对接受率的影响（小样本，非官方统计）

K=15，13-token prompt，每种约定跑 4 轮真实目标验证；draft 权重已热缓存：

| unary 约定 | 接受 draft 数 / 提出数 | 每轮平均接受数 |
|---|---:|---:|
| raw（目标 output.weight 结果，未乘 logit_scale、未 softcap） | 17 / 60 | **4.25** |
| scaled（乘 logit_scale） | 15 / 60 | 3.75 |
| final（logit_scale + softcap20） | 8 / 60 | 2.00 |
| softcap only | 1 / 60 | 0.25 |

结论：目前实测 raw 最好，但样本小、只用一个 prompt，不能冒充官方 dtype/训练约定或全量接受率。
后续 C++/GPU 路径应按 raw 开始，同时保留可切换参数。

## 3. 当前速度差距（参考路径）

- 参考 `propose` K=15（权重热缓存）：约 1.2 s/轮；首次冷缓存构建约 17 s。
- 目标 `eval_all` 16-token 验证块：约 3.14–3.59 s/轮；
  细分：`total=3.188s, gemm=2.727s, quant+upload=0.274s, attn=0.047s, other=0.141s`。
- 按 raw 的 4.25 接受/轮，理论每轮约 5.25 个输出 token；当前参考路径有效约
  `5.25/(1.2+3.4+context) ≈ 1.1 tok/s`，远低于 20 tok/s。绝对不能声称已达标。
- 对比：同一优化 XMX 内核的 157-token 聊天 prompt prefill 已从约 55 s 降到约 8.45 s
  （约 18.6 tok/s，单 prompt 实测；仍未稳定超过 20 tok/s）。
- 参考视觉 forward 小图约 7–23 s/图（NumPy 参考），未接入运行时；文本 decode 的 20 tok/s
  目标不以视觉推理速度衡量。

## 4. 下一步（尚未实现）

1. C++/SYCL DFlash 前向（Q4_K 全部已会进 LNF1；BF16 selector/conv 需原生读取或转存）；
2. 目标批量验证的 XMX 权重流水/prefetch、更大有效吞吐，避免每轮 3.4 s 的暂存与同步；
3. 接入 runtime/CLI/HTTP 的投机解码状态机，贪心用 batch target argmax 验证，正温度需用
   coupled/target sampling 的无损验证（`q` 或 greedy-draft coupled verification）；
4. 图像运行时接入：`eval_mixed` 已加并有原子级等价自检；视觉参考已就绪但尚未串联到 CLI/HTTP；
5. 20 tok/s 双口径（decode-only 与端到端）验收前，必须实测而非估算，并公开近并列翻转限制。
