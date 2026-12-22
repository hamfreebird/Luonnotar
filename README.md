# Luonnotar

面向 **Intel Arc A750（8 GB）** 的 Windows 原生推理运行时，针对 **Muse Glimmer 1.5 30B INT4（Q4_K）** 设计与验证。核心使用 C++20 + SYCL/Level Zero，上层提供 Python CLI、聊天模板、静态图像问答和最小 OpenAI 兼容 HTTP 服务。

> **硬件特化声明**：当前内核、内存布局和调度只在 **Arc A750 8 GB + Intel Core i5-12490F + 32 GB RAM + Windows 11** 上验证；不保证在其他 GPU、CPU、内存配置、驱动或模型上运行。项目处于 `0.1.0a0` 开发阶段，长上下文性能与可移植性见 [限制文档](docs/LIMITATIONS.md)。

## 主要功能

- **本地文本推理**：`run`、`chat`、`bench`、`serve` 与原生聊天模板、流式输出、reasoning 通道和基础工具调用格式。
- **CPU + GPU 混合执行**：自研 W4A8 AVX-VNNI CPU 内核、SYCL/Level Zero GPU GEMV、XMX int8 批量 prefill、局部 FP16/全局 INT4 的 SYCL GPU attention（split-K），以及按显存预算驻留权重。
- **DFlash-2 可选投机解码与长上下文前缀复用**：真实对话默认关闭外部 drafter；需要对照时显式 `--dflash`（或非空 `LUONNOTAR_DFLASH`）启用；保留目标尾部特征缓存、跨请求 KV/上下文复用与正温度 coupled 采样。
- **长上下文近似检索稀疏（benchmark 可选）**：默认关闭，真实对话使用全稠密全局 KV；只有显式设置 `LUONNOTAR_SPARSE_GLOBAL=1` 才启用最近128-token稠密尾部+最终 query 稀有 token 的±4窗口（质量/限制见文档）。
- **静态图像问答**：读取 mmproj，按视觉 token 展开 prompt 并注入视觉 embedding；支持 CLI `--image` 和 OpenAI `image_url` data URL（仅静态图像，不做视频/音频）。
- **会话与缓存**：局部 FP16 SWA 环 + 全局 INT4(g32) 的混合 KV、KV 前缀复用、消息与 KV 快照持久化。
- **OpenAI 兼容服务**：`/health`、`/v1/models`、`/v1/chat/completions`（SSE 流式与 JSON 非流式，单请求串行）。

## 性能摘要

以下数据来自本机 A750 + `oneAPI 2026.2.1` 的实测；**不是通用性能承诺**。

| Workload | ctx | 输出 tokens | decode | 端到端 |
| --- | ---: | ---: | ---: | ---: |
| 高确定性重复 prompt（`ha ha …`，11 prompt tokens），DFlash 自适应 K | 512 | 128 | **12.31 tok/s** | **10.61 tok/s** |
| 事实型短 prompt（`The capital of France is Paris. The capital of Germany is`） | 512 | 48 | 约 6.3 tok/s | 约 5.8 tok/s |
| 历史基准（不是当前默认/严格验收）：固定合成长历史+编号列表，需 WARM_STATE + SPARSE_GLOBAL=1 | 65536 | 128 | 约10.85 tok/s | 10.75 tok/s |
| 历史基准（不是当前默认/严格验收）：固定合成长历史+编号列表，需 WARM_STATE + SPARSE_GLOBAL=1 | 131072 | 128 | 约10.48 tok/s | 10.33 tok/s |

- 表第一行是公开发布验收运行的实测：wall 12.06 s，prefill 1.64 s，decode 10.40 s，finish=`length`；
- DFlash 的接受长度强烈依赖 prompt；高确定性/重复文本更容易被 drafter 命中，一般事实型文本低于上表最佳值；
- **一般负载与全量上下文质量仍有限制**。64K/128K 结果是“warm_full/前缀扩展 + 稀疏近似 attention + prompt-end logits 状态加载”的特定验收协议结果，详见基准文档；
- 更多条件、复现命令、历史基线与数值校验见 [基准文档](docs/BENCHMARKS.md)。

DFlash 默认配置的无损性 smoke 中，投机输出与关闭 DFlash 的普通贪心 8 tokens 完全一致。数值口径是同一 target 验证路径的 logits 逐位/贪心一致；不同后端（CPU、SYCL GEMV、XMX）之间不承诺逐位相同。

## 环境要求

- Windows 11 x64（Windows 原生，不使用 WSL）
- Intel Arc A750 8 GB；Intel oneAPI 2026.2（DPC++/SYCL、Level Zero 运行时）
- Visual Studio / MSVC C++ 构建工具（用于构建核心）
- Intel Core i5-12490F 或支持 AVX-VNNI 的兼容 x86 CPU（当前严格特化目标）
- Python ≥ 3.10；依赖见 [pyproject.toml](pyproject.toml)
- 模型**不随仓库分发**：主 Muse Glimmer 1.5 30B INT4 Q4_K GGUF（准备好 LNF1 并保留 `*.gguf.meta.json` sidecar 后，可删除15GB原始主GGUF），可选视觉 `mmproj-*.gguf` 和 `dflash-*.gguf`

模型来源、文件校验值与官方链接见 [环境文档](docs/ENVIRONMENT.md) 与 [第三方声明](THIRD_PARTY_NOTICES.md)。

## 快速开始

```powershell
# 1. 构建 C++ 核心（需要已安装 MSVC 与 Intel oneAPI；路径见 docs/BUILD.md）
.\scripts\build_core.bat

# 2. 安装 Python 包（可选安装 vision 依赖）
python -m pip install -e ".[dev,vision]"

# 3. 把模型 GGUF 放到仓库外，例如 D:\models\muse-glimmer\
#    主模型 *.gguf、mmproj-*.gguf、dflash-*.gguf 放在同一目录时可自动发现
$env:LUONNOTAR_GGUF = "D:\models\muse-glimmer\model-ded20b3bb3e9.gguf"

# 4. 生成无损 LNF1 权重缓存（首次较慢，约 15 GB）
python -m luonnotar prepare --gguf $env:LUONNOTAR_GGUF

# 5. 原始续写（跳过聊天模板，贪心）
python -m luonnotar run --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 32 --temperature 0 --context 512 --gpu-budget-mb 3072

# 6. 带原生聊天模板的推理；--show-reasoning 可把思考内容输出到 stderr
python -m luonnotar run --prompt "Reply with exactly: OK" --reasoning-effort low `
  --max-tokens 40 --temperature 0 --context 512 --gpu-budget-mb 3072

# 7. 图像问答（只有提供 mmproj 时才加载视觉塔）
python -m luonnotar run --image .\red.png --prompt "What is the dominant color? Reply briefly." `
  --max-tokens 24 --temperature 0 --context 4096 --image-max-tokens 16 --gpu-budget-mb 3072

# 8. 本地 OpenAI 兼容服务（单请求串行）
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 4096 --gpu-budget-mb 3072

# 9. 或使用仓库外（工作区根目录）的一键启动脚本（server.conf + --preset + 命令行覆盖）
cd D:\Dev\library-muse-glimmer-1.5-latest
.\start_16k.bat       # 默认/当前硬目标16K上下文
.\start_8k.bat        # 8K上下文
.\start_32k.bat       # 遗留32K；64K/128K入口同目录
# 启动器会打印路径/文件大小/配置/加载诊断；逐请求打印 tokens、reused、prefill/decode、TTFT 与 e2e。
# 默认不记录 messages/回复正文；仅在显式设置 $env:LUONNOTAR_LOG_CONTENT="1" 时输出正文。
```

更多 CLI 参数、会话续聊、HTTP 请求格式和环境变量见 [使用文档](docs/USAGE.md)；构建排错见 [构建文档](docs/BUILD.md)。

## 仓库结构

```text
core/             C++20 核心（LNF1 读取、CPU/SYCL 内核、会话、KV 与 prefill）
  include/         C ABI
  src/             engine / gpu_sycl / prefill / prepare / gguf_reader 等
luonnotar/         Python 前端（tokenizer、chat、runtime、server、vision、DFlash）
experiments/       参考实现、验证探针与实验记录（不属于生产路径）
scripts/           构建与冒烟脚本
tests/             pytest 单元/接口测试
docs/              使用、架构、构建、基准、环境与限制文档
```

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/README.md](docs/README.md) | 文档总索引 |
| [docs/BUILD.md](docs/BUILD.md) | 构建、安装、模型放置与首次准备 |
| [docs/USAGE.md](docs/USAGE.md) | CLI、会话、OpenAI 服务、参数与环境变量 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 计算图、内核、KV、DFlash、视觉与运行时架构 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | 平台、基准结果、复现方式与数值校验 |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | 已知限制、性能边界与未完成项 |
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | 功能范围、约束与验收条件 |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | 已验证硬件、软件版本与模型文件 |
| [docs/LNF1.md](docs/LNF1.md) | LNF1 无损预打包格式 |
| [English README](README.en.md) | English overview and quick start |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 依赖、参考实现与模型权重声明 |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更记录 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献与测试约定 |

## 模型与使用边界

- 主模型及视觉/DFlash 辅助权重均**不包含**在本仓库；使用前须遵守对应模型卡、许可证及 Muse Glimmer Usage Policy。
- Q4_K 主权重在预处理中保持数值不变，只做无损预打包（LNF1）；辅助 DFlash 权重同样不修改。
- 支持静态图像问答；视频/音频输入、训练/微调/LoRA、多请求并发、多 GPU、CUDA/ROCm 不在当前范围。
- DFlash 默认关闭；显式 `--dflash` 且存在 drafter GGUF 时才启用，找不到则回退普通 decode。

## 许可

Luonnotar 源码和文档采用 **Apache License 2.0**；Copyright (c) 2026 hamfreebird。

完整条款见 [LICENSE](LICENSE)，版权与第三方声明见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。该许可**不覆盖**模型权重或第三方依赖；模型权重需另行从发布方获取并遵守其许可/使用条款。
