# Luonnotar

> **当前状态（2026-12-25）：** 当前工作在 `master` 分支，重新启动 **Qwen4
> 35B-A3B Q4_K_M** 的 Luonnotar 自研 C++20/DPC++ SYCL 引擎开发。
> 目标是 16K 固定三题每题严格端到端 ≥20 tok/s，随后 128K 固定三题每题
> ≥10 tok/s。需求、口径与质量门禁见
> [Qwen4 严格验收协议](MoE/docs/QWEN4_STRICT_PROTOCOL.md)，当前证据见
> [Qwen4 阶段报告](MoE/reports/qwen4-baseline-2026-12-25/REPORT.md)。

## 历史：Mistral 5 Nano 阶段（已完成归档）

2026-12-23 至 2026-12-25 的研究针对 Ollama
`mistral-5-nano:95b-a7b-q4_K_M`（真实 GGUF 架构 `nemochonk`），在
**Intel Arc A750 8 GB + i5-12490F + 32 GB RAM + Windows 11** 上开发了
C++20 + DPC++/oneAPI SYCL 自研原型并完成了大量对拍和分段基准；未达到
16K prefill ≥200 tok/s，随后按用户决定停止并归档到
`K:\models\Mistral 5 nano`（归档文档仍记旧路径 `D:\Dev\Mistral 5 nano`）。
原 `moe-mistral5` 分支已合并到 `master`。以下 Mistral 与 Muse Glimmer 内容
均保留为历史记录。

> **历史状态声明（2026-12-23）：** 两个模型 `mistral-5-nano:95b-a7b-q4_K_M`
> 与 `qwen4-35b-a3b` Q4_K_M 均已下载完整。已在 Luonnotar 内用本机 Visual Studio
> + Vulkan SDK 编译本地 llama.cpp（Vulkan 后端）作为**首个获准的可运行基线**，
> 两者均成功完成一次 4096 上下文中文请求。这些是本地 llama.cpp 基线的
> 结果，**不是 Luonnotar 自研 dpc++/oneAPI 内核结果**。研究原语、模型审计与
> 离线测试仍保留。

## 首次运行基线（2026-12-23）

完整证据与原始日志：[MoE/reports/baseline-smoke-2026-12-23/REPORT.md](MoE/reports/baseline-smoke-2026-12-23/REPORT.md)
（数据：[results-summary.json](MoE/reports/baseline-smoke-2026-12-23/results-summary.json)）。

| 模型（4096 上下文，单次请求） | 生成 token | 加载时间 | Prefill | Decode | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| Mistral 5 Nano 95B-A7B Q4_K_M | 41 | 16.24 s | 3.19 tok/s | 3.59 tok/s | exit0，自然 EOS，中文答复完整 |
| Qwen4 35B-A3B Q4_K_M | 57 | 7.20 s | 20.92 tok/s | 4.33 tok/s | exit0，自然 EOS；含前置英文规划句，中文回复完整 |

两组提示/模板不同，且含外部内存采样开销，**不能当作同条件模型排名**；本轮未做
优化或调参。自研 MoE 内核、真实专家缓存/流式性能与下一阶段优化仍未完成。

## 旧 dense 阶段（已停止）

旧版针对 Muse Glimmer 1.5 30B。原定严格 16K 可见端到端 5 tok/s 未达到，最终
无损默认实测约 **2.25 tok/s**，受 dense 权重带宽上限限制，已按用户决定停止实验并归档。

- 收尾报告：[REPORT.md](MoE/reports/2026-12-23-dense-closeout/REPORT.md) · [HTML](MoE/reports/2026-12-23-dense-closeout/REPORT.html)
- 归档根目录：`D:\Dev\Muse Glimmer 1.5`（含旧 Luonnotar 源码/构建物、主 LNF1/DFlash/mmproj 权重、归档 README 与 SHA-256 清单）
- 旧 `master` 提交保持 `cfc3247`；旧 dense 文档仍在 `docs/`，但不再是本分支研究方向。

## 新模型：已核实的真实结构

详细审计：[model-audit-2026-12-23.md](MoE/reports/model-audit-2026-12-23.md)（数据：
[JSON](MoE/reports/model-audit-2026-12-23.json)）。这些数字直接来自已下载且通过
分块状态验证的 GGUF 前缀，不是根据标签猜测：

- 整包 **53,016,190,400 字节**（索引布局总长与 Ollama manifest 完全一致）；GGUF v3，1075 张量。
- 40 个主干 block：**32 个 Gated DeltaProduct (GDP) 递归层 + 8 个 DeepSeek Sparse Attention (DSA) 层**；另有第40块内置 **NextN/MTP**。
- 8 个 DSA 主层（3,7,12,17,22,27,32,36）使用 MQA 16:1、head_dim 256 和 top-2048 indexer；其余主干层为 GDP（24 heads、state128、3 Householder、conv kernel4）。
- 3-stream wide residual；4 个稠密 FFN 层（0,1,38,39）；8 个仅 GDP 无 FFN 的层；**28 个主干 Latent-MoE 层 + NextN 自带 MoE**。
- 每个 MoE 层：**512 个路由专家、top-10 + 1 个共享专家**；latent 768，expert FFN 4096；路由与稠密 FFN 使用 **squared-ReLU**；router bias 空间 `score`、权重 scale 3.16、weights norm on。
- 路由专家是 **MXFP4（GGML type 39）**：58 个 up/down 张量共 **49,627,004,928 字节**；每个专家 up+down 对 **3,342,336 字节**。
- 非路由权重约 **3.37 GB**；内置 NextN block（DSA + MoE + `nextn.*` 投影）约 **1.76 GB**；无需外部 drafter。

**容量现实：** 路由专家就约 **46.22 GiB**，大于 31.82 GiB RAM，更远超 8 GB 级
VRAM。即使理想地占满 RAM+VRAM，仍有至少约 9.6 GiB 路由专家只能从 SSD 按需
读取；每 token 的 top-10 路由专家未命中流量至少约 **0.936 GB**（28 个主干 MoE
层，仅路由专家）。因此核心是**减少冷专家读取并把读取与计算/投机重叠**，不是
继续优化 dense 思路。

## 研究重点：无损地尽可能高效

用户约束：**保持完整权重与计算语义，不剪枝、不降位、不丢专家**；仍只针对本模型。
当前围绕四项技术准备（详见 [MoE/docs/ARCHITECTURE.md](MoE/docs/ARCHITECTURE.md)）：

1. **自投机解码**：使用模型自带的 NextN/MTP block 生成草稿，由完整 target 精确验证；贪心/标准 speculative sampling 验证、GDP 状态与 DSA KV 回滚、接受率自适应 K。草稿只影响速度，不允许降低目标输出分布。
2. **细粒度 CPU–GPU 异构协同**：静态/dense/共享权重优先驻留 GPU；hot expert 在 GPU，RAM 中的 expert 由 CPU 计算；单个 GEMM 可按输出行切分并行，规划器按实测带宽/延迟/PCIe 成本选择。尚无真实内核，先以设备校准驱动。
3. **稀疏感知专家缓存**：GPU 热层 + RAM 暖层，LFU 老化 + 近因；router 分数用于预取未选中的邻近候选（不改变真实 top-10）；CPU↔GPU 专家提升/降级，有界容量与命中统计。
4. **专家流式加载**：按专家 up/down 精确字节范围（各 1,671,168 字节）从 NVMe 读取，有界并发与预取，避免整层 1.71 GB 盲读；prefill 按专家聚合 token，decode 跨 token 复用热专家。

## 当前可运行的准备代码（无模型权重也可测试）

| 模块 | 作用 |
| --- | --- |
| [moe_research/gguf_index.py](MoE/moe_research/gguf_index.py) | 只读 GGUF v3 元数据/张量索引；下载分块安全前缀；MXFP4/Q4_K/Q6_K 精确字节核算 |
| [moe_research/model_layout.py](MoE/moe_research/model_layout.py) | 逐层 GDP/DSA/MoE/NextN 拓扑、expert 文件范围/槽位大小 |
| [moe_research/audit.py](MoE/moe_research/audit.py) + [tools/audit_model.py](MoE/tools/audit_model.py) | 生成并校验模型审计报告 |
| [moe_research/cache.py](MoE/moe_research/cache.py) | `SparseAwareExpertCache`：分层缓存、LFU-aging、预取/lookahead |
| [moe_research/streaming.py](MoE/moe_research/streaming.py) | `RangeReader`/`ExpertStreamer`：真实文件精确片段并行读取，有界 in-flight |
| [moe_research/hetero.py](MoE/moe_research/hetero.py) | 单 GEMM 可分割行数/设备代价规划 |
| [moe_research/speculative.py](MoE/moe_research/speculative.py) | 贪心/采样精确投机验证、自适应草稿预算、收益成本模型 |
| [moe_research/quant_mxfp4.py](MoE/moe_research/quant_mxfp4.py) | GGML MXFP4 参考解码；已对真实 layer3/expert0 切片做读取/解码 smoke |
| [moe_research/quant_k.py](MoE/moe_research/quant_k.py) | Q4_K/Q6_K 参考解码；已对真实 `token_embd`/`output` 前64块做读取/解码 smoke |
| [moe_research/numerics.py](MoE/moe_research/numerics.py) | float32 参考算子：量化线性（按行分块）、RMSNorm、SiLU、squared-ReLU、sigmoid、softmax |
| [moe_research/capacity.py](MoE/moe_research/capacity.py) + [plan_memory.py](MoE/tools/plan_memory.py) | 按显式VRAM/RAM预算估算GPU/RAM专家槽、SSD冷字节和prefill路由并集；见[条件容量规划](MoE/reports/capacity-plan-2026-12-23.md) |
| [moe_research/state_memory.py](MoE/moe_research/state_memory.py) + [estimate_state_memory.py](MoE/tools/estimate_state_memory.py) | 按真实metadata估算GDP递归/卷积状态与DSA KV/indexer：FP16 KV假设下16K约214 MiB；[估算报告](MoE/reports/state-memory-estimate-2026-12-23.md)（非实测峰值） |

从仓库根目录运行离线测试（不读模型权重、无需 GPU）：

```powershell
python -m pytest MoE/tests -q
```

当前测试覆盖 31 项：GGUF 解析/对齐/分块前缀、逐层角色/专家字节范围、缓存命中/
提升/预取、流式范围读取、MXFP4/Q4_K/Q6_K 解码、参考算子、容量规划、行切分、精确投机验证。**这些不是推理性能结果。**

只读审计正在下载的分块文件（不会修改/停止下载）：

```powershell
python MoE/tools/audit_model.py `
  --gguf "D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf.part" `
  --json-out MoE/reports/model-audit-2026-12-23.json `
  --markdown-out MoE/reports/model-audit-2026-12-23.md
```

## 当前里程碑与暂缓项

- 下一可交付里程碑：文本 CLI + 本机 OpenAI 兼容服务（流式）+ 可复现基准；先 4K/16K；先建立正确、稳定、可测速基线，**本轮不设硬 tok/s**。
- 暂缓：工具调用、视觉、外部 DFlash、其他 MoE 模型、其他 GPU/平台。
- 模型权重下载由用户控制（`D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M`）；**不得终止/重启该下载**。完成后先做完整 SHA/摘要校验、全量 GGUF 审计及数值参考对拍，再把本研究原语接入真实内核。

## 文档

- [MoE 研究目录与需求](MoE/README.md) · [需求](MoE/docs/REQUIREMENTS.md) · [计划](MoE/docs/PLAN.md) · [技术架构](MoE/docs/ARCHITECTURE.md) · [基准协议](MoE/docs/BENCHMARK_PROTOCOL.md)
- [模型只读审计](MoE/reports/model-audit-2026-12-23.md)
- [旧 dense 收尾报告](MoE/reports/2026-12-23-dense-closeout/REPORT.md)（历史，不再作为本分支性能目标）
- 旧 dense 技术文档：`docs/ARCHITECTURE.md`、`docs/BENCHMARKS.md`、`docs/LIMITATIONS.md` 等仍保留为历史资料。

## 许可

Luonnotar 源码与文档采用 Apache License 2.0（Copyright (c) 2026 hamfreebird），
见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。模型权重及辅助文件不随仓库分发，
分别受发布方许可/使用政策约束；[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
列出历史依赖与模型来源，新模型的许可以其发布方为准。
