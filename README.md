# Luonnotar

从零实现的 Windows 原生推理框架，目标是在本机 **Intel Arc A750（8 GB）** 上尽可能高效地推理
**Muse Glimmer 1.5 30B INT4（Q4_K）**。

> **严格本机特化声明**：Luonnotar 的内核、内存布局与调度只针对本机 Arc A750 + i5-12490F + 32 GB RAM
> 设计和验证，**不保证能在其他显卡、其他 CPU、其他内存配置或其他模型上运行**。
> 主要优化目标是单流 decode 速度，并支持 64K–128K 上下文。

## 当前状态

2026-12-21：环境审计、需求确认与架构设计已完成（见下方文档）。**CPU 参考路径已打通**：

- 主 GGUF 已下载完成（15,686,273,440 字节，SHA-256 与 Ollama 清单一致）。
- `lnr_prepare` 将 731 个张量（418 个 Q4_K + 313 个 F32）无损预打包为 14,802,845,696 字节的
  LNF1 缓存；对全部 Q4_K block 逐块验证了 group-256 scale/min 一致性，耗时约 19–23 秒。
- Python tokenizer 与官方 tokenizer.json 规则一致；内嵌 GGUF 聊天模板通过 Jinja2 渲染，黄金测试通过。
- C++20 CPU 参考核心（12 线程、W4A8 动态 INT8 激活、mmap 权重）完成真实推理：
  - 157-token 聊天模板 prefill：99.4 秒 → 1.58 tok/s；
  - 后续贪心 decode：约 0.61 秒/token → 1.56 tok/s；
  - 模型按模板正确生成 `to=self` 推理，再在 `to=user` 通道回复 `OK`。

这些只是*未优化 CPU 基线与正确性闭环*。GPU/SYCL 内核、混合 KV（128K）、CLI、OpenAI 兼容服务、
前缀缓存和性能主路线仍在开发中，**当前还不是可发布版本**。

## 文档

- [需求基线](docs/REQUIREMENTS.md)
- [环境审计](docs/ENVIRONMENT.md)
- [架构设计](docs/ARCHITECTURE.md)
- [LNF1 缓存格式](docs/LNF1.md)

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
