# 已知限制与性能边界

> **历史文档（2026-12-25 起冻结）：** 以下性能/模型限制属于旧阶段；当前只支持
> Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 / Inkling-2-mini 四个模型，默认路线为
> 嵌入 XeStrata，旧自研后端可选。当前需求见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

本文记录 Luonnotar `0.1.0a0` 的公开限制，避免把已验证的特定场景误当成通用能力。

## 硬件与平台

- 仅在 **Windows 11 x64 + Intel Arc A750 8 GB + Intel Core i5-12490F + 32 GB RAM** 上构建和验证。
- C++ 内核针对本机 CPU 使用 AVX-VNNI/AVX2 与 `-march=alderlake`；无 AVX-VNNI 的 CPU、其他 GPU、其他驱动版本不保证运行或达到相同性能。
- 依赖 Intel oneAPI SYCL/Level Zero 运行时和 MSVC 构建工具；不支持 Linux、WSL 内部构建、CUDA、ROCm 或多 GPU。
- 显存预算默认 5600 MiB，实际驻留层数随桌面占用和预算动态变化；显存不足时回退 CPU，而不是报错退出。回退后的速度会明显下降。
- 微基准与端到端延迟会随驱动、显存占用、CPU 调度、页缓存和外部负载变化。

## 模型与数值

- 旧 v0.1 自研引擎仅支持 Muse Glimmer 1.5 30B INT4（Q4_K）主模型及对应的 mmproj / DFlash drafter；其他模型未在该旧后端验证。当前四模型白名单见 [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。
- 模型权重、视觉投影器和 drafter 不随仓库分发，使用前必须从官方发布方获取并遵守模型许可与 Muse Glimmer Usage Policy。
- 主 Q4_K 权重在 LNF1 预打包中只重排/重存，不改变数值；不会静默降比特重压缩。激活/累加使用 W4A8 动态 INT8 激活与 FP32 累加。
- CPU、SYCL GEMV 与 XMX 的 FP32 累加/FMA 顺序不同，logits 不保证逐位相同；已测样例 top-1 一致，但接近并列的分布/采样可能不同。无损性指同一 target verification 路径上的结果一致，不承诺跨后端逐位一致。
- 视觉参考路径未与 Hugging Face 全精度 logits 做最终对拍。

## 上下文与性能

- 混合 KV（局部 FP16 环 + 全局 INT4 g32）已实现，128K session 初始化成功；DFlash 目标特征尾部捕获与跨请求 KV/上下文前缀复用已实现。**固定 fixture 的 HTTP 验收：64K wall11.911s/e2e10.75 tok/s，128K wall12.391s/e2e10.33 tok/s**；结果依赖“warm_full/64K前缀扩展 + 近似 sparse global + warm state 状态加载”的协议，预热和状态加载不计入最终请求墙钟，不能外推为任意长文本的无损通用质量。
- attention 默认走 SYCL GPU：局部 FP16 ring、全局 INT4 预反量化为 FP16、QB4 共享 K/V 和 split-K 在线合并；`LUONNOTAR_GPU_ATTENTION=0` 可回退 CPU 单 query 扫描。固定验收目标已在上述 warm-state/近似协议下达到，但一般负载的端到端与全量 attention 成本仍有限制。
- 真实对话默认使用**全稠密全局 KV attention**；benchmark 用的近似检索稀疏只在显式设置 `LUONNOTAR_SPARSE_GLOBAL=1` 时启用（默认稠密尾部128、稀有query token窗口±4，可用 `LUONNOTAR_SPARSE_TAIL`/`LUONNOTAR_SPARSE_WINDOW` 调整）。它是近似 attention，只在固定 needle fixture 上验证过检索正确，不适合作为通用对话质量等价物。
- DFlash 加速高度依赖草稿接受率；本版本在 ctx=512、11-token 高确定性重复 prompt、128-token 输出上达到 decode 12.31 / 端到端 10.61 tok/s；一般事实型 48-token prompt 约 decode 6.3 / 端到端 5.8 tok/s。**不保证一般负载达到 10 tok/s。**
- 最大吞吐测试使用 128-token 输出；更短输出会被 prefill 成本摊薄，更长输出会受上下文与缓存状态影响。
- XMX int8 批量 prefill 主要服务大于短批次阈值的 prompt；很短的 prompt 上 XMX 暂存/同步开销可能大于收益，可按环境变量关闭或自动回退。
- 实验性 BF16/FP16 XMX 目标验证路径（`LUONNOTAR_XMX_FP16`）不是默认路径，实测比 CPU 批量慢，仅用于对照/实验。
- 大 chunk XMX prefill、双缓冲 PCIe 预取、层/专家式权重流式复用、进一步 FlashAttention/XMX attention 优化仍在进行；dense 模型无 MoE 专家，不能直接套用 expert routing。

## DFlash 与视觉

- DFlash 仅在找到兼容 drafter 时自动启用；找不到 drafter 会回退普通 decode。`--no-dflash` 可显式关闭。
- 默认基线 K=7；自适应 K 在连续全接受时可升到 15，低接受时回基线。草稿激活精度和 selector 可能影响接受率，但不修改目标模型的验证结果（以同一 target verification 路径为准）。
- 静态视觉塔参考实现为 CPU NumPy，编码耗时约秒级；投影器在首次图像请求时懒加载，图像混合 embedding 请求走普通 decode，不启用 DFlash。
- 仅支持静态图片；不支持视频、音频、远程图像 URL 下载（HTTP 服务仅支持 `image_url` data URL）。

## 服务与协议

- OpenAI 兼容服务只实现本地最小端点（health/models/chat completions）；单请求串行，无连续批处理、多 slot 并发。
- 不实现完整 OpenAI 协议：用量/错误字段最小化，Responses/Assistants 等未实现；`tool_choice` 的 `required`/`any` 无硬约束解码。
- 推理模型（reasoning）与工具调用依赖 Muse Glimmer 原生模板和解析器；复杂模板/工具场景需自行验证。
- 会话/前后缀复用要求相同引擎与兼容上下文；缓存不匹配时回退为重新 prefill。快照与消息文件不进入仓库。

## 工程与项目状态

- 版本为 `0.1.0a0` 早期实现；Windows 路径和 oneAPI 安装位置在构建脚本中有本机默认值，需要按环境修改。
- 测试覆盖单元/接口/数值 smoke；没有持续集成硬件运行器或跨机器性能回归系统。
- 视觉/DFlash 参考测试与实验文件位于 `experiments/`，不等同于生产路径或稳定 API。
- 文档中引用的基准是特定机器和特定 workload 的实测，不是性能保证；复现步骤见 [BENCHMARKS.md](BENCHMARKS.md)。
