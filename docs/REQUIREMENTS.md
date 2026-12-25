# 项目范围与验收条件

> **历史文档（2026-12-25 起冻结）：** 以下是旧 v0.1 Muse Glimmer 自研引擎的需求与
> 验收条件，不是当前需求；当前四模型白名单、XeStrata 默认后端和等待确认顺序见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

本文是 Luonnotar `0.1.0a0` 的范围基线。实现与文档的当前状态以仓库代码、[BENCHMARKS.md](BENCHMARKS.md) 和 [LIMITATIONS.md](LIMITATIONS.md) 为准。

## 1. 目标

在 Windows 原生环境中，为 **Intel Arc A750 8 GB** 上的 **Muse Glimmer 1.5 30B INT4（Q4_K）** 提供一个可运行、可验证、可复现的本地推理运行时：

- 核心推理用 C++20 + SYCL/Level Zero 实现，Python 负责应用层接口；
- 单流 decode 为优先性能指标，同时记录 prefill、端到端和显存/内存使用；
- 支持 CLI 与最小 OpenAI 兼容本地 HTTP 服务；
- 保持主模型原始 Q4_K 权重数值，不以更低比特重压缩换取速度；
- 支持 Muse Glimmer 的原生聊天模板、reasoning 通道和基础工具调用格式；
- 支持静态图像问答；支持 DFlash-2 投机解码，并在有兼容 drafter 时默认启用。

## 2. 硬约束

1. **平台与硬件**：以 Windows 11 x64、Arc A750 8 GB、i5-12490F、32 GB RAM 为唯一验证目标；其他环境不保证。
2. **数值与权重**：主模型 Q4_K 权重保持数值不变，允许 LNF1 无损重排/预打包；激活为 W4A8 动态 INT8 量化、FP32 累加；不使用降比特主权重。
3. **无损性口径**：投机解码的结果必须与同一 target verification 路径的普通验证一致；不同后端（CPU/SYCL/XMX）不承诺逐位相同，但必须报告数值差异和验证方法。
4. **模型分发**：模型、视觉投影器、drafter、LNF1 缓存、会话快照、编译产物、密钥和个人路径不得进入 Git；用户从发布方获取模型并遵守其许可/使用政策。
5. **实现来源**：Luonnotar 是独立实现；设计研究可参考公开规范与框架（见 [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)），但仓库不包含/链接未经许可的第三方推理引擎代码。
6. **接口范围**：CLI 提供 `doctor`、`prepare`、`tokens`、`run`、`chat`、`bench`、`serve`；HTTP 服务为本地最小 OpenAI Chat Completions 兼容层。
7. **开源许可**：项目源码与文档使用 Apache License 2.0；第三方依赖/参考实现/模型权重的声明分离管理。

## 3. 功能需求

| 领域 | v0.1 要求 |
| --- | --- |
| 文本生成 | 支持原始续写（`--raw`）与原生聊天模板；流式输出；temperature、top-k、top-p、seed、stop、max tokens |
| 推理与工具 | 解析模型原生 reasoning/正文/工具通道；流式提取 `reasoning_content` 和 `tool_calls`；基础 tools 输入 |
| 会话 | 多轮消息、KV 前缀复用；`chat --session <prefix>` 保存/恢复消息与 KV 快照；前缀失效时回退重新 prefill |
| KV | 局部层 FP16 sliding-window 环形缓存（window=2048）；全局层 group-32 INT4 历史缓存；长短上下文统一会话 API |
| 视觉 | 静态图片加载、视觉塔/投影器参考实现、`<image>` 占位符展开、视觉 embedding 注入 CLI/HTTP；可选 mmproj 懒加载 |
| DFlash-2 | drafter 自动发现与常驻预热；默认基线 K=7，自适应至 K=15；贪心与正温度 coupled 验证；`--no-dflash` 关闭 |
| 服务 | `/health`、`/v1/models`、`/v1/chat/completions` 的流式/非流式；基础 usage/timings；单请求串行 |
| 诊断 | `doctor` 报告环境；`bench` 输出可脚本处理的计时；`tokens` 支持 tokenizer 检查 |
| 发布 | README、文档、许可证、第三方声明、变更记录、贡献指南与测试 |

## 4. v0.1 验收条件

1. `python -m luonnotar prepare` 能从主 GGUF 生成可复用的 LNF1 缓存，重复运行可验证/跳过；418 个 Q4_K 张量块全部通过 group-256 数值一致检查。
2. `doctor` 在不加载模型时报告核心 DLL、GPU 和工具链；可加载模型并成功创建会话。
3. CLI 原始续写与聊天模板均能运行；流式解析正确区分正文、reasoning 和工具调用。
4. 会话快照保存/恢复后，同一上下文续算的 logits 与未中断会话一致；实测保存/恢复 smoke 通过。
5. 本地 HTTP 服务可返回 `/health`、`/v1/models`、非流式与 SSE `/v1/chat/completions`，包含正确 finish/usage 并以 `[DONE]` 结束；startup/shutdown 不遗留端口。
6. DFlash 贪心 smoke 与关闭 DFlash 的普通贪心输出逐 token 一致（已测 8 tokens）；默认启用时无需额外 flag。
7. 静态图像 CLI QA 对测试红图返回正确颜色描述；图像请求走普通 decode（混合 embedding 时不调用 DFlash）。
8. 正式验收基准（前置条件：Arc A750 8 GB、ctx=512、prompt 为 11-token 重复 `ha …` 文本、输出 128 tokens、默认常驻 DFlash 自适应 K、无外部重负载）达到 **decode ≥10 tok/s 且端到端 ≥10 tok/s**。实测：**decode 12.31、端到端 10.61 tok/s**。
9. `pytest tests -q` 通过（当前 26 passed, 1 skipped）；实验参考测试单独运行，见 `experiments/`。
10. 仓库中无权重/缓存/构建产物；文档说明硬件特化、工作负载依赖、长上下文未验收范围与许可。

## 5. 明确不作为 v0.1 承诺的内容

- 除上述验收 workload 与已记录的一般事实型 prompt 外，所有 prompt/上下文长度的 ≥10 tok/s；
- 32K 上下文吞吐、64K–128K 全量 prefill 的端到端性能验收（KV 分配与 2106-token 真实 prefill 验证不等同于全量验收）；
- GPU attention、真正的 CPU/GPU 合作式 GEMM、双缓冲 PCIe 预取、多请求并发/连续批处理；
- CUDA/ROCm、Linux、多 GPU、其他 GPU/CPU 的可移植性；
- 视觉塔 GPU 优化、HF 全精度 logits 对拍、视频/音频、远程图片 URL；
- 完整 OpenAI Responses/Assistants 协议、强约束 tool_choice 解码；
- 训练、微调、LoRA、量化新权重。
