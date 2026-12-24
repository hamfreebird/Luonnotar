# Luonnotar MoE 研究

> **当前状态（2026-12-25）：** Mistral 阶段已停止并归档（`K:\models\Mistral 5 nano`），
> 原 `moe-mistral5` 已合并到 `master`。当前恢复 **Qwen4 35B-A3B Q4_K_M**
> 自研引擎开发：先 16K 固定三题每题 ≥20 tok/s，再 128K 每题 ≥10 tok/s；
> 详见 [Qwen4 严格协议](docs/QWEN4_STRICT_PROTOCOL.md) 与
> [Qwen4 阶段报告](reports/qwen4-baseline-2026-12-25/REPORT.md)。
> 下面 Mistral 内容保留为历史记录。

本分支已全面转向 `mistral-5-nano:95b-a7b-q4_K_M`（Ollama 标签；真实 GGUF
架构 `nemochonk`）。旧 `master`（`cfc3247`）的 Muse Glimmer 1.5 dense 框架与
成果保持不变并已归档；这里只增加新模型研究内容，模型权重不进入 Git。

## 已验证的模型事实

用户正在下载（**不得终止或重启**）：

- Ollama tag：`mistral-5-nano:95b-a7b-q4_K_M`
- 下载目录：`D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M`
- manifest：`docs/model-manifest.json`；模型层 **53,016,190,400 字节**，
  digest `sha256:958508076de80ddcc73e78727ef4e9673877253e21d34a97520a75a46936d9b8`
- 已只读解析下载前缀并核实完整张量索引，详见
  [reports/model-audit-2026-12-23.md](reports/model-audit-2026-12-23.md)
  与 `JSON` 数据；索引总长与 manifest **逐字节一致**。

- 41 blocks（含第40 NextN）：主干为 **32 GDP + 8 DSA**；3-stream wide residual。
- 4 个稠密 FFN（0,1,38,39）、8 个仅 GDP 无 FFN 层、**28 个主干 Latent-MoE**；
  NextN block 自身也带 DSA+MoE。
- 每 MoE 层 512 个路由专家、top-10 + 1 共享；latent 768、expert FFN 4096、
  squared-ReLU；权重 scale3.16、norm on；router bias 空间 `score`。
- 路由专家是 **MXFP4**：58 个张量共 49,627,004,928 字节；每个 up+down 对
  **3,342,336 字节**。非路由权重约 3.37GB；内置 NextN block约1.76GB。
- 上下文上限 1,048,576；用户首阶段范围 4K/16K。Tokenizer `tekken-num3`,
  vocab262144。

路由专家总量（46.22GiB）超过 31.82GiB RAM + 8GB 级 VRAM 的全部容量；即使按
理想上界也至少约 9.6GiB 路由专家必须留在 SSD。单次普通 token 的 top-10 路由
专家读取量约 0.936GB（不含共享/dense/GDP/DSA/输出）。这就是新架构的核心约束。

## 用户约束（已确认）

1. Windows 原生、文本优先；首个里程碑：文本 CLI + 本机 OpenAI 兼容流式服务 +
   可复现基准；先 4K/16K；工具调用、视觉、外部 DFlash 暂缓。
2. **保持完整权重和计算语义，不剪枝、不降位、不丢专家、不用有损近似。**
   只做无损缓存、预取、融合、调度与并行；自投机草稿必须经完整 target 验证。
3. 只针对本模型，不承诺其他 MoE；本轮先求可运行、可测速基线，不设硬 tok/s。
4. 在当前 `moe-mistral5` 分支持续 commit/push；旧 `master` 不修改。

## 四个研究重点

完整设计、容量推导、正确性风险与优先级：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

1. **自投机解码**：用模型内置 NextN/MTP block 生成草稿，不依赖外部 drafter；
   完整 target 做贪心/标准 speculative sampling 精确验证；GDP 递归状态、DSA
   KV/indexer 必须可回滚；按接受率/草稿成本自适应 K。草稿的正确性不进入输出。
2. **细粒度 CPU–GPU 异构协同**：静态/共享权重优先驻留 GPU；RAM 内热专家由 CPU
   计算，GPU 侧只算驻留/值得搬运的专家；按输出行切分单个 GEMM 并最小化慢侧
   完工时间；按实测带宽/PCIe/启动开销校准（尚无真实硬件校准或速度声明）。
3. **稀疏感知专家缓存**：GPU 热层 + RAM 暖层，有界容量、LFU 老化 + 近因、提升/
   降级；用 router 分数预取邻近候选，但真实 top-10 永不改变；缓存指标包括
   GPU/RAM/SSD 命中、字节/延迟与预取浪费。
4. **专家流式加载**：只读被选专家的 up/down 精确字节范围（各1,671,168 字节），
   有界并发/预取/暂存；prefill 按专家聚合 token 减少重复读取；decode 利用
   跨 token 局部性、热专家驻留与 NextN 草稿路由线索做预取。

## 当前已提交且可测试的准备代码

| 文件 | 状态 |
| --- | --- |
| `moe_research/gguf_index.py` | 只读 GGUF v3 索引、MXFP4/Q4_K/Q6_K 核算、分块可信前缀 |
| `moe_research/model_layout.py` | 逐层角色与专家精确文件范围 |
| `moe_research/audit.py` + `tools/audit_model.py` | 审计报告/JSON 生成、manifest 总长校验 |
| `moe_research/cache.py` | `SparseAwareExpertCache`、LFU-aging、预取/lookahead |
| `moe_research/streaming.py` | `RangeReader` / `ExpertStreamer` 精确范围并行读 |
| `moe_research/hetero.py` | 单 GEMM 行切分/设备代价最小化规划 |
| `moe_research/speculative.py` | 贪心/采样精确验证、自适应预算、成本模型 |
| `moe_research/quant_mxfp4.py` | GGML MXFP4参考解码；`tools/check_expert_slice.py` 已读取并解码真实 layer3/expert0（见 `reports/expert-slice-check-*.json`） |
| `moe_research/quant_k.py` | Q4_K/Q6_K参考解码；`tools/check_static_quants.py` 已烟测真实 `token_embd`/`output` 前64块（`reports/static-quant-smoke-*.json`） |
| `moe_research/numerics.py` | float32参考算子：分块量化线性、RMSNorm、SiLU、squared-ReLU、sigmoid、softmax |
| `moe_research/capacity.py` + `tools/plan_memory.py` | 显式预算下的GPU/RAM专家槽、SSD冷字节、top-10并集估算；[条件容量规划](reports/capacity-plan-2026-12-23.md)（非实测峰值） |
| `moe_research/state_memory.py` + `tools/estimate_state_memory.py` | 形状/公共布局估算GDP状态、DSA KV/indexer；[16K约214MiB的估算报告](reports/state-memory-estimate-2026-12-23.md)（非实测） |

离线测试：在仓库根执行 `python -m pytest MoE/tests -q`（当前31项，无需权重/GPU）。
**这些是策略/正确性原语，不是推理结果；尚未把研究原语接入真实模型内核。**

## 状态与下一步

2026-12-23：两个模型均已下载完整并通过 SHA-256 校验。按用户确认，在
Luonnotar 内用本地已有源码和本机工具链编译了 llama.cpp Vulkan 基线；两个模型
均完成一次 4096 上下文中文请求（Mistral 41 tokens / 3.59 decode tok/s；
Qwen4 57 tokens / 4.33 decode tok/s），exit 0、自然 EOS。完整证据、命令、
原始 stdout/stderr、峰值采样与限制见
[baseline smoke 报告](reports/baseline-smoke-2026-12-23/REPORT.md)及
[汇总 JSON](reports/baseline-smoke-2026-12-23/results-summary.json)。
验证使用的是本地 llama.cpp 基线，不是 Luonnotar 自研内核；本轮未做优化。
完整 SHA/摘要校验已完成；参考数值对拍、自研 CPU/GPU 内核、SSD/RAM/GPU 缓存与
异构调度、NextN 自投机和服务仍待后续。

下一步：按用户后续范围，先用自研 dpc++/oneAPI 内核逐步替换本地 llama.cpp 基线，
再做参考数值对拍、专家缓存/流式与投机解码；公开架构参考连接见架构文档 §7。
