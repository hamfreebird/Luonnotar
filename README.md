# Luonnotar

从零实现的 Windows 原生推理框架，目标是在本机 **Intel Arc A750（8 GB）** 上尽可能高效地推理
**Muse Glimmer 1.5 30B INT4（Q4_K）**。

> **严格本机特化声明**：Luonnotar 的内核、内存布局与调度只针对本机 Arc A750 + i5-12490F + 32 GB RAM
> 设计和验证，**不保证能在其他显卡、其他 CPU、其他内存配置或其他模型上运行**。
> 主要优化目标是单流 decode 速度，并支持 64K–128K 上下文。

## 当前状态

2026-12-21：已完成环境审计与需求确认，架构设计见
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。正在实现：

- C++20 + SYCL/Level Zero 推理核心（W4A8 动态 INT8 激活、AVX-VNNI CPU GEMV、XMX prefill）；
- 无损 Q4_K → LNF1 group-256 预打包缓存；
- Python tokenizer、官方聊天模板、CLI 与最小 OpenAI 兼容 HTTP 服务；
- 混合 KV：局部 SWA-2048 环形 FP16 + 全局 group-32 非对称 INT4，128K 约 0.6 GiB。

目前仓库仍是开发中的脚手架，不能把它当作已经可运行的发布版。

## 文档

- [需求基线](docs/REQUIREMENTS.md)
- [环境审计](docs/ENVIRONMENT.md)
- [架构设计](docs/ARCHITECTURE.md)

## 模型与使用边界

- 用户选择：先只做**纯文本主模型**；不包含 1.66 GB 视觉投影器与 1.88 GB DFlash draft。
- 原始 Q4_K 权重保持数值不变；不重压缩到更低比特。
- 后端完全自研，不链接或拷贝 llama.cpp/ggml、XeStrata、vLLM、Transformers 等推理实现。
- 模型权重、派生缓存、会话快照、编译产物均不进入 Git。

模型主文件是 Muse Glimmer 1.5 30B INT4 (Q4_K)：52 层 dense decoder、hidden 6656、GQA 32/2、head_dim 128、
FFN 19968、`[local, local, local, global]` 注意力、局部窗口 2048、全局 NoPE、官方 QAT INT4w/INT8a 方案。
更详细的数据与数值布局见架构文档。

## 许可

Luonnotar 源码许可待补充。模型权重及其使用受其各自许可证与 Muse Glimmer Usage Policy 约束，
本仓库不附带权重。
