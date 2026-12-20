# Luonnotar

从零实现的 Windows 原生推理框架，目标是在本机 **Intel Arc A750（8 GB）** 上尽可能高效地推理
**Muse Glimmer 1.5 30B INT4（Q4_K）**。

> **严格本机特化声明**：Luonnotar 的内核、内存布局与调度只针对本机 Arc A750 + i5-12490F + 32 GB RAM
> 设计和验证，**不保证能在其他显卡、其他 CPU、其他内存配置或其他模型上运行**。
> 主要优化目标是单流 decode 速度，并支持 64K–128K 上下文。

## 当前状态

2026-12-21：环境审计、需求确认、架构设计、**CPU + SYCL GPU 可运行路径**、**CLI** 和
**OpenAI 兼容本地服务**均已打通。当前仓库是可用但仍在继续优化的开发版，**128K 混合 KV 与
XMX prefill 尚未完成**。

- 主 GGUF 已下载完成（15,686,273,440 字节，SHA-256 与 Ollama 清单一致）。
- `lnr_prepare` 将 731 个张量（418 个 Q4_K + 313 个 F32）无损预打包为 14,802,845,696 字节的
  LNF1 缓存；对全部 Q4_K block 逐块验证了 group-256 scale/min 一致性，耗时约 19–23 秒。
- Python tokenizer 与官方 tokenizer.json 规则一致；内嵌 GGUF 聊天模板通过 Jinja2 渲染，黄金测试通过。
- C++20 推理核心（LNF1 + mmap 权重 + W4A8 动态 INT8 激活）：
  - **AVX-VNNI CPU GEMV**：12 线程贪心 decode 约 0.37 s/token（**2.72 tok/s**），
    raw prefill 约 2.15 tok/s；
  - **SYCL/Level Zero GPU W4A8 GEMV**：把整层权重与 `lm_head` 驻留显存，CPU 与 GPU 各自处理
    所属整矩阵/整层，当前 9 层 + output（2.82 GiB 驻留，3 GiB 预算）约 **2.97 tok/s**（+9%）；
  - 模型按模板正确生成 `to=self` 推理，再在 `to=user` 通道回复 `OK`；157-token 模板 prompt
    的 prefill 约 55 秒，decode 约 2.6–3.0 tok/s（上例的贪心测试同时使用 `lm_head` GPU）。
- 应用层：
  - CLI：`doctor`、`prepare`、`tokens`、`run`、`chat`、`bench`、`serve`；
  - 最小 OpenAI 兼容服务：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`
    （SSE 流式 + 非流式）；**单请求串行**，不实现连续批处理；
  - 流式解析模型原生 `self`/`user`/`commentary`/工具通道，提取 `reasoning_content`、正文与
    `tool_calls`；支持 `tools` 输入与模板要求的工具调用格式；
  - 采样：temperature、top-k、top-p、seed、stop、max_tokens；
  - 多轮 KV 前缀缓存（最长公共前缀复用；实测第二轮 14-token prompt 复用 9 tokens，仅 prefill 5 个新 token）。

### 仍待完成/未支持

- **64K–128K 上下文**：混合 KV 已实现（局部 FP16 环形 + 全局 INT4(g32)，128K 分配 654,311,424 字节），
  `--context` 默认 131072；但 128K 全量 prefill 的 GPU 加速/端到端长上下文验收仍未完成，
  长对话实测会明显慢于短上下文，不要把它当作已完成性能优化的 128K 版本。
- XMX int8 批量 prefill、GPU attention、GPU/PCIe/CPU 真正并发的合作式 GEMV；当前 GPU 策略是
  整层/整矩阵驻留的阶段性版本，收益仍有限。
- 会话 KV 快照保存/恢复；OpenAI 的错误/用量细节只实现了最小集；多请求并发、视觉、DFlash 不做。

## 快速开始（本机）

前置：D: 盘已有主 GGUF；已用 `scripts/build_core.bat` 编译 `core/build/bin/luonnotar_core.dll`
（需要 VS 2026 MSVC + Intel oneAPI 2026.2；脚本会调用 vcvars64/setvars）。

```powershell
# 在 Luonnotar 目录运行（Python 3.12，依赖见 pyproject.toml）
python -m luonnotar doctor --no-load
python -m luonnotar prepare --gguf ..\model-ded20b3bb3e9.gguf

# 单次原始续写（跳过聊天模板，贪心）
python -m luonnotar run --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 8 --temperature 0 --gpu-budget-mb 3072

# 使用原生聊天模板 + 流式输出；--show-reasoning 可把思考通道输出到 stderr
python -m luonnotar run --prompt "Reply with exactly: OK" --reasoning-effort low `
  --max-tokens 40 --temperature 0 --gpu-budget-mb 3072

# 交互式多轮聊天（前缀缓存自动复用）
python -m luonnotar chat --gpu-budget-mb 3072

# 本地 OpenAI 兼容服务（单请求串行）
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 131072 --gpu-budget-mb 3072
```

`--cpu-only` 可禁用 GPU；`--gpu-policy rows` 可切换为按行合作的实验策略（当前较慢）。
VRAM 紧张时程序会自动缩小显存驻留；预算过大或分配失败不会导致错误退出。

Windows 上直接使用 oneAPI SYCL 运行时需要 `C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin`
在 PATH/依赖搜索路径中；`luonnotar/core.py` 会在加载核心 DLL 时自动把它加入 PATH。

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
