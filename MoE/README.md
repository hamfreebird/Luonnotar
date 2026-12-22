# Luonnotar MoE 研究（`moe-mistral5`）

本目录是 Luonnotar 仓库的新研究分支。旧 `master`（`cfc3247`）与
Muse Glimmer 1.5 的 Luonnotar 框架、实验记录和结果保持不动；本分支只增加
MoE 研究内容。模型权重不进入 Git。

## 当前目标模型

用户正在自行下载的下一模型：

- Ollama 标签：`mistral-5-nano:95b-a7b-q4_K_M`
- Ollama registry manifest：`library/mistral-5-nano:95b-a7b-q4_K_M`
- 模型层：`application/vnd.ollama.image.model`
- 摘要：`sha256:958508076de80ddcc73e78727ef4e9673877253e21d34a97520a75a46936d9b8`
- 模型层大小：**53,016,190,400 字节（约 49.38 GiB）**
- 参考文件：`docs/model-manifest.json`

该文件比本机可见内存（31.82 GiB）还大，也不属于 8 GB VRAM 的驻留范围。
完整的 SSD → RAM → GPU 分层与可证明正确的流式调度是第一阶段核心问题。
当前仍在下载；本项目不下载、不重启、不终止该下载。

## 已确认的需求

1. 硬件仍为 Arc A750 8 GB + i5-12490F + 32 GB RAM + Windows 11。
2. 继续采用 Windows 原生实现，提供文本 CLI、本机 OpenAI 兼容服务（含流式）
   和可复现基准；首要上下文为 4K/16K，工具调用、视觉与 DFlash 暂缓。
3. 质量优先：保持完整权重和计算语义，**不剪枝、不降位、不丢专家**。
   只做无损缓存、预取、融合、调度与并行优化。
4. 只验证并优化 `mistral-5-nano:95b-a7b-q4_K_M`；内部保持清晰分层，但
   不承诺支持其他 MoE 模型。
5. 本轮先建立可运行、可测速基线，不设硬 tok/s 门槛。
6. 开发过程持续在本分支提交并推送到 `origin`；旧 `master` 不修改。

## 状态

截至 2026-12-23 本轮归档收尾时，权重仍在用户下载器中；本目录先提交
需求、外部模型清单、资源预算、正确性/测量协议与工作分解。**尚未声称**
任何 MoE 加载、数值正确性或性能结果。

后续实现顺序见 [docs/PLAN.md](docs/PLAN.md)。模型下载完成后先只读检查
GGUF 元数据/张量布局，再确定实际内核与数据布局；不从标签臆测层数、专家数、
激活参数量或量化格式。
