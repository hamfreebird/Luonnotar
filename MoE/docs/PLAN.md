# MoE 研究计划

> **历史文档 / 已冻结（2026-12-25）：** Qwen4 与旧自研 MoE 阶段已停止并归档。
> 当前活跃目标为 Inkling-2-mini，默认路线为嵌入 XeStrata xe0.2.23-4；只支持
> Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 / Inkling-2-mini 四个模型。当前需求见
> 仓库 `docs/CURRENT_DIRECTION.md`。本文只作为历史/可选 self 后端资料保留。

更新：2026-12-23。实际模型审计见
[model-audit-2026-12-23.md](../reports/model-audit-2026-12-23.md)，技术设计见
[ARCHITECTURE.md](ARCHITECTURE.md)。

## 已核实的资源约束

模型层 53,016,190,400 字节（49.36GiB 权重）；真实结构不是 attention-only：
40 个主干 block（32 GDP + 8 DSA）加 1 个内置 NextN/MTP block；28 个主干
Latent-MoE 层，每层512路由专家、top-10+1共享，路由专家为 MXFP4。

- 路由专家 46.219GiB，非路由权重约3.138GiB；每 expert up+down 3,342,336B。
- 31.82GiB 可见 RAM 加 8GB 级 VRAM，即使忽略 OS/KV/激活/缓冲，仍有至少约
  9.6GiB 路由专家无法同时驻留。**全驻留不可行，必须 SSD→RAM→GPU 分层。**
- 普通 trunk token 的 top-10 路由专家至少 935,854,080 字节（不含共享/dense/
  GDP/DSA/output）。若全部 miss，路由专家单独就决定约 0.94GB/token 的 SSD 读；
  1GB/s 下上限约1.07token/s（忽略计算）。缓存命中率是速度的一阶因素。
- 预填充时按 token 批量共享专家权重：均匀路由假设下每层 top-10 并集
  t=16 约139个专家、t=64约367个、t=256约509个；需实测真实路由分布并选 chunk。

## 技术路线

1. **自投机解码**：内置 NextN/MTP 作为草稿；完整 target 验证（贪心：
   接受最长匹配前缀 + 首个不匹配 correction/bonus；采样：min(1,p/q)+残差采样）。
   GDP 递归状态与 conv ring、DSA K/V 与 indexer 必须精确回滚到已接受前缀；
   NextN 自己的 DSA+MoE 流量计入草稿成本；初版保守 K=1，经真实接受率调
   `AdaptiveDraftBudget`，不允许无验证接受。也可加 lookup/n-gram 回退草稿，
   仍走完整 target 验证。
2. **细粒度 CPU–GPU 异构**：静态/共享/dense 权重优先驻留 GPU；VRAM 内热专家
   由 GPU 计算，RAM 中温暖专家直接由 CPU 计算（避免每次 PCIe 拷贝），冷 SSD
   专家异步预取；单个 GEMM 可按任意输出行切分 CPU/GPU 并用
   `hetero.plan_row_split/plan_linear` 最小化两设备完成时间；以实测设备和
   PCIe 带宽/启动开销校准。先做单 token，再评估 prefill 批量 GPU 计算。
3. **稀疏感知专家缓存**：GPU 热层 + RAM 暖层、有界槽数、LFU-aging+近因、
   RAM命中提升 GPU、淘汰降级；router 分数仅用于预取邻近候选，不改变 top-10；
   记录 GPU/RAM/SSD 命中、每 token 字节、预取命中/浪费、提降级次数。以真实
   路由 trace 调容量/老化/准入；目标是在预算内最小化 SSD 读与等待。
4. **专家流式加载**：`ExpertStreamer` 用精确范围读 up/down（各1,671,168B），
   有界并发；生产内核需 Windows overlapped/IOCP、对齐大块、有界 pinned
   staging、双缓冲与预取队列。prefill 按 expert 聚合同层 token 的 union，读
   一次算多行；decode 跨 token 复用热专家，并用当前路由/投机草稿线索预取。
   不用无控随机 mmap 作为默认方案。

## 已完成的准备代码

| 模块 | 功能 | 范围/限制 |
| --- | --- | --- |
| `gguf_index.py` | 只读 GGUF v3、分块可信前缀、量化字节核算 | 不读 payload、不做数值内核 |
| `model_layout.py` | 逐层 GDP/DSA/MoE/NextN 识别、expert切片 | 正确性依赖 header；已用真实索引验证布局总长=manifest |
| `audit.py`/`tools/audit_model.py` | 生成审计 JSON/MD（53,016,190,400 exact） | 目前为下载前缀快照；完成后重跑 |
| `cache.py` | 分层稀疏感知缓存、LFU-aging、lookahead候选 | 不分配真实显存，待真实 trace 标定 |
| `streaming.py` | 真实文件范围并行读、有界 in-flight | 生产 IOCP/直读内核待实现 |
| `hetero.py` | 按行细粒度切分/设备代价最小化 | 假设模型，需本机校准；无 GPU/CPU kernel |
| `speculative.py` | 精确贪婪/采样验证、自适应 K、期望收益 | NextN 图/状态回滚/真实 target 前向待实现 |

离线测试：`python -m pytest MoE/tests -q`（16项，无权重/GPU要求）。

## 实施顺序（权重与前向就绪后）

1. **完整性/数值参考（P0）**：完整文件 SHA-256 与 manifest digest；重跑
   audit（全部张量覆盖）；从真实 GGUF 读取 MXFP4/Q4_K/Q6_K；逐项对拍
   GDP/DSA/宽残差/latent MoE/NextN 参考，先用小 token 输出 logits 验证。
2. **可运行正确性基线（P0）**：Windows 原生最小 CPU 前向、tokenizer、chat
   template；CLI 输出稳定；记录冷/热页缓存、峰值 RAM。没有正确性不调速度。
3. **缓存与 I/O 基线（P1）**：实测 SSD QD1..N 随机/顺序读；采集真实路由 trace；
   调 cache/prefetch；验证实际读取字节=选中专家范围；建立 CPU-only 流式基线。
4. **GPU/异构（P1）**：C++20/SYCL MXFP4/Q4_K/Q6_K 算子；静态权重/状态安置；
   行切分 GEMV/GEMM；GPU/CPU 并发、双缓冲与预取；用校准实测验证 planner。
5. **自投机（P1/P2）**：实现 NextN 图；先贪心精确验证，再采样；状态快照/回滚；
   正确性对拍通过后测接受率、每轮成本与端到端收益；不预设一定能提速。
6. **服务/基准（P1）**：4K/16K 文本 CLI + OpenAI兼容流式服务；严格多轮/冷热
   状态分开报告；与外部框架只能用同口径数据比较。

## 当前状态（2026-12-23）

两个模型已下载完整并通过 SHA-256；本地编译的 llama.cpp **Vulkan 基线**已完成
两模型的 4096 上下文单次正常请求，证据见
[baseline smoke 报告](../reports/baseline-smoke-2026-12-23/REPORT.md)。
该结果属于本地 llama.cpp 验证基线，不是自研 Luonnotar 算子。按本轮用户范围，
**不做优化实验**；后续才进行自研 dpc++/oneAPI 算子、专家缓存/流式、自投机与
真实性能优化。当前没有待解除的下载阻塞。
