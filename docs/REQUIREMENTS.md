# Luonnotar 需求基线

确认日期：2026-12-21。来源：首轮环境审计后，用户对 10 项需求问题的选择与文字补充。

## 1. 目标与硬性约束

构建一个从零实现的 Windows 原生推理框架 **Luonnotar**，在本机 Intel Arc A750 上推理
Muse Glimmer 1.5 30B INT4（Ollama 主 GGUF，Q4_K）。唯一优先目标是**尽可能提高单流 decode 速度**，
同时保证 64K–128K 上下文可用、数值质量不因工程实现而明显退化。

实现边界：

- **完全从零**：不链接、不嵌入、不拷贝任何现有推理引擎的源码（llama.cpp/ggml、XeStrata、vLLM、
  Transformers 等）。可使用 Windows SDK、Intel oneAPI DPC++/Level Zero、Vulkan SDK、Python 标准库和
  通用库（如 Jinja2、regex）。实现依据是 GGUF 格式、官方模型卡、官方 INT4 量化规范和公开的数学定义。
- **严格本机特化**：内核、内存布局、分块和调度可以只针对 Arc A750 + i5-12490F + 32 GB RAM。
  README 必须显著注明不保证在其他显卡、其他 CPU 或其他模型上运行。
- **权重质量**：保留原始 Q4_K 权重的数值，不降比特重新量化。允许无损重排/预打包并缓存到磁盘；
  允许 FP16/BF16 激活和按官方方案量化 KV（全局层 INT4，局部层 FP16），但必须验证误差。
- **平台**：Windows 原生优先，不依赖 WSL。交付可直接运行的 CLI 与本地 HTTP 服务。
- **Git**：按里程碑本地提交并 push 到已有 origin（https://github.com/hamfreebird/Luonnotar.git）；
  权重、派生大文件、构建产物、缓存和密钥一律不得入库。

## 2. 已确认的产品范围

| 项目 | 用户选择 | 本项目的落地解释 |
| --- | --- | --- |
| 使用形态 | CLI + OpenAI 兼容 HTTP 服务 | CLI 支持单次/交互推理；HTTP 提供最小可用的 OpenAI Chat Completions 兼容接口。 |
| 功能 | 流式输出与采样控制；GGUF 聊天模板、推理/工具消息；KV 前缀缓存/多轮会话 | 三项均属于首个可用版本。支持 temperature、top-k、top-p、seed、stop 等；套用模型自带模板；支持 reasoning_effort 与基础 tool calling 消息格式；多轮请求复用最长公共 KV 前缀。 |
| OpenAI 协议细节 | 未勾选 | 只承诺基本端点与字段（`/v1/models`、`/v1/chat/completions` 的流式/非流式）；不承诺完整 OpenAI 协议、丰富用量字段或并发服务。 |
| 多请求并发 | 未勾选 | 服务端串行化引擎访问，不实现连续批处理/多 slot 并发。 |
| 性能剖析与基准 | 未勾选 | 不作为独立产品功能宣传，但实现中保留阶段计时、内存统计和可重复 bench 命令用于调优与验收。 |
| 模型范围 | 先纯文本主模型 | 不实现图像/视频（1.66 GB mmproj）与 DFlash 投机解码（1.88 GB draft）；不修改当前下载流程。 |
| 性能优先级 | Decode 单流速度优先 | 首要指标为单流 output tok/s；同时记录 prefill tok/s、TTFT、加载时间与内存/显存占用。 |
| 上下文目标 | 64K–128K | 最大窗口以 131072 tokens 为验收档，支持更低上下文；不承诺 1M。全局层 KV 需要压缩/分层。 |
| 数值边界 | 保持权重与质量 | 权重保留原 Q4_K 值；允许无损预打包、FP16/BF16 激活、官方 INT4w/INT8a 线性层方案；全局 KV INT4(g32)，局部 SWA KV FP16。重压缩或近似注意力不在范围内。 |
| 权重预处理 | 允许并缓存到磁盘 | 首次把 GGUF 转成 Luonnotar 专用无损布局并落盘（可能约 15 GB 级）；之后直接加载缓存。 |
| 运行平台 | Windows 原生优先 | MSVC/oneAPI/Level Zero；不依赖 WSL/Linux。 |
| Git 交付 | 本地提交 + push origin，不入库大文件 | 远程仓库保持纯源码/文档/测试；模型、编译产物和缓存由脚本重新生成。 |

## 3. 待实现的验收条件（草案）

1. `luonnotar prepare` 能从主 GGUF 生成可复用的无损预打包缓存；重复运行可快速验证/跳过。
2. `luonnotar doctor` 能报告本机 GPU、驱动、可用显存和工具链状态。
3. CLI 能通过模型原生聊天模板完成单一 prompt 与多轮对话，流式输出正确解析文本、推理通道与工具调用。
4. OpenAI 兼容服务能返回 `/v1/models` 与 `/v1/chat/completions`（流式 SSE 与非流式 JSON），
   支持用户确认的采样参数和停止条件。
5. 相同会话前缀再次请求时复用 KV 前缀，不发生整段重算；128K 上下文可完成真实 prefill + decode。
6. 在 128K 窗口下 KV 总占用与估算一致（局部层 FP16 SWA 环形缓存 + 全局层 INT4(g32) KV），
   不超出可用显存预算，并保留回退到更小驻留预算的能力。
7. 基准脚本输出 prefill tok/s、decode tok/s（短上下文与长上下文分列）、TTFT、显存/内存占用；
   decode 是首要优化目标。
8. README 明确写出“仅针对本机 Arc A750 特化、不保证其他显卡可运行”，并说明当前实际支持/未支持的功能。
9. `git status` 中无权重/缓存/大文件；提交推送到 origin。

## 4. 明确不做

- 视觉/视频输入、DFlash 投机解码、微调、训练、LoRA。
- 多用户并发、连续批处理、tensor parallel、多 GPU、远程推理。
- CUDA/ROCm、非 Intel 显卡、跨平台抽象、1M 上下文的完整驻留。
- 手机/Web UI、完整 OpenAI Responses/Assistants 协议。
