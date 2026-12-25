# Qwen4 自研 CPU 单 token 前向（2026-12-25）

> **已归档 / 冻结（2026-12-25）：** Qwen4 自研模型开发已停止，模型与框架归档到
> `K:\models\Qwen4 35B-A3B`。本报告只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

## 实现范围

新增 `MoE/runtime/include/luonnotar/qwen4_session.hpp` 与
`src/qwen4_session.cpp`，以及 `tools/qwen4_session_probe.cpp`：

- token embedding → 40 个主干块 → 最终 hyper-connection head →
  Q6_K `output.weight` 全词表 logits。
- 每层：超连接 `hc_mix` / `hc_combine`（4-stream、低秩更新、inject gate）。
- 30 个 GDN 层：`attn_qkv_gate` 投影、depthwise causal conv（4 核）、
  Q/K L2 norm、beta/alpha softplus 衰减门、32 个 v-head 的 128×128
  gated-delta state 更新与 `ssm_norm` gate、`ssm_out` 投影。
- 10 个 QSA 层：Q（带输出 gate）/K/V、per-head RMSNorm、IMRoPE
  （文本同轴时退化到前 64 维 split-half）、GQA 16/2 head 因果 attention、
  KV cache。
- 40 层 MoE：256 专家 softmax top-8（重新归一化）+ 共享专家 +
  共享 expert sigmoid gate；按每层实际 Q4_K/Q6_K 权重逐专家取切片。
- block 1 PLE：n-gram hash（3-gram、16 heads）→ Q5_0 表行读取 →
  key/query stream RMSNorm → sqrt 门 → value → 深度可分离因果卷积
  （kernel 4，dilation 3）→ 加到 4-stream 残差；保留 9 行卷积历史。
- 状态以 float32 保存；`Session::init(model, n_ctx)` 为每个 GDN 层分配
  conv/state、为每个 QSA 层分配 K/V cache。

**QSA sparse indexer：** 已在后续修改中加入 raw key 缓存、每 4 token 的
pooled key（mean → RMSNorm → RoPE，位置取 block 首 token）、4-head
indexer q projection/norm/RoPE、`sum_h ReLU(q_h·k_pool)/sqrt(128)` 打分、
top-512 block 选择，以及 block 4 个成员 + 未满 block 尾部的 attention
mask。短上下文（≤2051 tokens）所有完整 block 都会被选中，行为与 dense
完全一致；20-token 级别实测加入 indexer 后旧 logits 文件哈希不变。
**超过 2051 tokens 的选择逻辑尚未实际跑过/对拍**（逐 token CPU 很慢），
所以 16K/128K 仍不具备验收结果。

## 首次 logits 对拍

参考：`MoE/vendor/llama-build-vulkan/bin/llama-debug.exe`，本地 llama.cpp
Vulkan 源码快照的 CPU 后端（`-ngl 0 -t 8 -c 4096 --no-warmup --save-logits`），
输入和自研按实测 token id 一致。自研 probe 保存同样的 f32 logits。

| prompt | 自研 top-1 | llama.cpp top-1 | top-10 集合重合 | top-100 重合 | logits corr | mean abs diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 token `109266`（你好） | 3709 | 3709 | 9/10 | 98/100 | 0.99783 | 0.125 |
| 3 tokens `109266,3709,96748` | 6115 | 6115 | 10/10 | 90/100 | 0.99280 | 0.194 |
| 16-token 中文问题 | 13962 | 13962 | 10/10 | 93/100 | 0.99373 | 0.192 |

16-token 中文问题是“请用中文解释机器学习中的过拟合现象，并给出三个实用的缓解方法。”。
其 16 个 prompt 前缀的逐位置 top-1 对比：**15/16 一致**；唯一不一致在
2-token 前缀（我们 top-1=130621，参考 top-1=98153，参考 top-2=130621），
属于差距很小的候选。**这还不是 ≥99% 的质量门禁证据**，也说明 CPU
参考与 llama.cpp CPU 的数值路径仍有可见差异（prompt eval 的 batch
矩阵乘/激活量化/累加顺序可能与逐 token 不同）。

探针运行时间（本机、无 GPU 内核、逐 token CPU）：单进程首次 5s；
16-token prompt 单次前向总计 26.6s；16 prompt + 8 步贪心生成共 40.2s，
约 1.7s/新 token（含 248,320 词表输出头）。远未达到性能目标。
原始探针输出/参考 logits 暂存 `MoE/vendor`（gitignored）。

## 下一步

1. 验证跨 2051 token 的 QSA indexer 选择（至少对拍 indexer score/top-k 与
   后续 attention 结果），然后再做 16K 实跑。
2. 更细粒度逐层对拍并消除数值差异（先确认参考是否应使用 Vulkan/teacher
   forced；再决定 F32 激活精确路径与 Q8 类参考路径的取舍）。
3. 批量 prefill 与多头/分块 CPU/SYCL 内核；先让 16K 实际可运行，再谈
   20 tok/s。
