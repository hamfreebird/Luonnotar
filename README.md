# Luonnotar

从零实现的 Windows 原生推理框架，目标是在本机 **Intel Arc A750（8 GB）** 上尽可能高效地推理
**Muse Glimmer 1.5 30B INT4（Q4_K）**。

> **严格本机特化声明**：Luonnotar 的内核、内存布局与调度只针对本机 Arc A750 + i5-12490F + 32 GB RAM
> 设计和验证，**不保证能在其他显卡、其他 CPU、其他内存配置或其他模型上运行**。
> 主要优化目标是单流 decode 速度，并支持 64K–128K 上下文。

## 最终验收摘要（用户确认的 10 tok/s 口径）

- 用户确认：以 **ctx=512、高确定性重复 prompt、128-token 输出、DFlash 默认开启且自适应 K** 的
  decode-only 与端到端实测达到 10 tok/s 作为验收口径。
- 最终干净复测（A750 8GB，`RuntimeOptions` 默认自动启用常驻 DFlash；无外部 ffmpeg 争用）：
  - prompt `ha ha ha ha ha ha ha ha ha ha`（11 tokens）；
  - `decode=12.31 tok/s`、`端到端=10.61 tok/s`、wall 12.06 s、decode 10.40 s、prefill 1.64 s；
  - 输出 128 tokens，finish=length。
- 同一默认配置的最终无损性 smoke：DFlash 投机输出与 `use_dflash=False` 普通贪心生成的
  8 个 token **逐 token 相等**（` Berlin. The capital of Italy is Rome`）。
- 图像 QA 最终回归：默认自动 DFlash 配置下（图像请求回退普通 decode）CLI `--image` 红色
  56×56 图输出 `Image is red square. Dominant color red.`，completion 24 tokens。
- **范围限制**：一般事实型 48-token prompt（同 ctx=512）约 decode 6.3 / 端到端 5.8 tok/s；
  **32K 上下文与 64K–128K 的端到端性能仍未验收**。上述结论只适用于用户确认的验收 workload。

## 当前状态

2026-12-21：环境审计、需求确认、架构设计、**CPU + SYCL GPU 可运行路径**、**CLI** 和
**OpenAI 兼容本地服务**均已打通。混合 KV、XMX W4A8 批量 prefill 和紧凑会话快照已实现；
仍是继续优化的开发版，长上下文全量 prefill 尚未完成端到端验收。

- 主 GGUF 已下载完成（15,686,273,440 字节，SHA-256 与 Ollama 清单一致）。
- `lnr_prepare` 将 731 个张量（418 个 Q4_K + 313 个 F32）无损预打包为 14,802,845,696 字节的
  LNF1 缓存；对全部 Q4_K block 逐块验证了 group-256 scale/min 一致性，耗时约 19–23 秒。
- Python tokenizer 与官方 tokenizer.json 规则一致；内嵌 GGUF 聊天模板通过 Jinja2 渲染，黄金测试通过。
- C++20 推理核心（LNF1 + mmap 权重 + W4A8 动态 INT8 激活）：
  - **AVX-VNNI CPU GEMV**：默认 8 线程贪心 decode 约 0.346 s/token（**2.89 tok/s**），
    raw prefill 约 2.1 tok/s；12 线程为 0.369 s/token（2.71 tok/s），6 线程为 0.359（2.79）；
  - **SYCL/Level Zero GPU W4A8 GEMV**：把整层权重与 `lm_head` 驻留显存，CPU 与 GPU 各自处理
    所属整矩阵/整层，当前 9 层 + output（2.82 GiB 驻留，3 GiB 预算）约 **3.0 tok/s**（8 线程）；
  - **XMX W4A8 批量 prefill（初版）**：自研 int8 `joint_matrix` 8×8×32 内核（32-token M 复用），
    非驻留权重按矩阵经 PCIe 暂存；157-token 聊天模板 prompt 的 prefill 从约 55 秒降到
    **9.80 秒（16.02 tok/s，默认 8 线程）**，186-token raw prompt 约 14 秒（13.2 tok/s）。6-token 这种
    很短的 prompt 上经暂存区的 XMX 路径反而更慢，可用 `LUONNOTAR_XMX_PREFILL=0` 强制关闭；
  - 模型按模板正确生成 `to=self` 推理，再在 `to=user` 通道回复 `OK`；157-token 模板 prompt
    decode 约 2.6–3.0 tok/s（上例的贪心测试同时使用 `lm_head` GPU）。
  - **混合 KV / 会话**：128K 上下文分配 654,311,424 字节（局部 FP16 环 2048 + 全局 INT4 g32）；
    `lnr_session_save/load` 保存紧凑 KV 快照；`chat --session <prefix>` 自动恢复/保存
    `<prefix>.messages.json` 与 `<prefix>.lnrs`。
- 应用层：
  - CLI：`doctor`、`prepare`、`tokens`、`run`、`chat`、`bench`、`serve`；
  - 最小 OpenAI 兼容服务：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`
    （SSE 流式 + 非流式）；**单请求串行**，不实现连续批处理；
  - 流式解析模型原生 `self`/`user`/`commentary`/工具通道，提取 `reasoning_content`、正文与
    `tool_calls`；支持 `tools` 输入与模板要求的工具调用格式；
  - 采样：temperature、top-k、top-p、seed、stop、max_tokens；
  - 多轮 KV 前缀缓存（最长公共前缀复用；实测第二轮 14-token prompt 复用 9 tokens，仅 prefill 5 个新 token）。

### 仍待完成/未支持

- **64K–128K 上下文**：混合 KV 已实现，128K 会话初始化实测成功；但 128K 全量 prefill 的端到端验收
  与性能优化仍未完成。当前 prefill 的 attention 仍是 CPU 单 query 扫描，长上下文成本会显著上升，
  不要把它当作已完成性能优化的 128K 版本。已完成的最长真实 prefill+decode 是 **2106 tokens**
  （ctx=2122，超过 2048 局部窗口，验证了环形回绕与全局 INT4 历史读取）：prefill 286 s / 7.36 tok/s，
  续写 top-1 为 ` Berlin`，后续 ` The`；完整 128K 全量 prefill 未运行。
- XMX prefill 尚未融合进 GPU attention/全部逐元素算子，也还没有双缓冲/PCIe 与计算重叠；
  GPU 驻留 decode 仍只是整层/整矩阵的阶段性合作策略，CPU 与 GPU 的 GEMV 并发收益有限。
- OpenAI 的错误/用量细节只实现了最小集；多请求并发、视频/音频模态不做。

### 辅助模型集成进展（第二轮）

视觉投影器与 DFlash-2 权重已经下载校验，参考实现位于 `experiments/`：

- **视觉**：`luonnotar/muse_vision_ref.py` 实现静态图像的 50 层视觉塔、
  2D 位置插值、dim-major 合并、projector 与最终无权重 RMSNorm；
  每张图在 prompt 中从 `[200080] + N×[200092] + [200081]` 展开，N 个 image token
  的文本 embedding 由 `eval_mixed` 注入。CLI `run --image a.png --prompt ...`
  和 OpenAI `image_url` data URL 已接通（单图/多图）；仅静态图像，视频不做。
  参考实现一次小图视觉编码约 7–23 s，尚未 GPU 优化，也未与 HF 做最终 logits 对拍。
- **DFlash-2**：`luonnotar/dflash_ref.py` 为 NumPy 参考实现；
  生产路径现由 `FastDFlashDraft` 混合实现（Q4_K 矩阵乘走 C++ AVX-VNNI CPU 批量内核，
  其余 BF16/attention/conv/selector 仍为 NumPy）提供；当主 GGUF 同目录存在
  `dflash-*.gguf` 时 **默认自动启用**并常驻预热，`--no-dflash` 可关闭。
  默认 K=7（`--draft-tokens` 可调）；目标特征采用与 llama.cpp 一致的
  `layer_input` taps `[2,14,26,38,50]`，K=6 的 60 个 proposals 接受 37 个（与
  llama.cpp 相同），K=7 平均约 5.2 tokens/round。贪心与正温度 coupled 采样分支
  均已跑通；K=2 贪心输出与普通生成一致。
- 需要 `Pillow` 与 `scipy`（`pip install -e ".[vision]"`）；不启用图像功能时仍不需要它们。
- **10 tok/s 验收口径已由用户确认并在最终干净复测中达到**：DFlash 默认自动启用并常驻，
  K=7 基线在连续全接受时自适应升至最多 15；最终实测 decode 12.31 tok/s、端到端
  10.61 tok/s（ctx=512、11-token 重复 prompt、128-token 输出）。
  16-token `eval_all` 约 0.71 s（每轮流式读取约 14.8 GB 权重，接近主机内存带宽）。
  一般事实型 prompt 仍约 6.3 / 5.8 tok/s，32K 上下文与长上下文性能不作为已完成承诺。

### 数值说明

CPU AVX-VNNI、SYCL GEMV 与 XMX 批量 GEMM 使用相同的 W4A8 数学定义（同一组 scale/bias 与
同一种激活量化），但 FP32 累加/FMA 顺序不同，不同后端的 logits 不保证逐位一致。短 prompt
实测 CPU 顺序路径与 GPU 路径的平均绝对 logit 差约 0.4（logit 范围约 ±20），已测样例的
贪心 top-1 一致；接近并列的采样结果可能有差异。XMX GEMM 对 CPU 标量参考在 `blk.0/1/2/3/20/51`
的 8 种线性层形状、随机激活上的逐元素最大误差约 `4.3e-6`。本实现没有重新量化原始 Q4 权重。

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

# 会话续聊：退出后下次自动恢复消息与 KV 快照（前缀不在上下文时回退为重新 prefill）
python -m luonnotar chat --gpu-budget-mb 3072 --session .\chat-demo

# 本地 OpenAI 兼容服务（单请求串行）
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 131072 --gpu-budget-mb 3072
```

`--cpu-only` 可禁用 GPU；`--gpu-policy rows` 可切换为按行合作的实验策略（当前较慢）；
`LUONNOTAR_XMX_PREFILL=0` 可关闭 XMX 批量 prefill（失败时也会自动回退到顺序路径）。
VRAM 紧张时程序会自动缩小显存驻留；预算过大或分配失败不会导致错误退出。

Windows 上直接使用 oneAPI SYCL 运行时需要 `C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin`
在 PATH/依赖搜索路径中；`luonnotar/core.py` 会在加载核心 DLL 时自动把它加入 PATH。

## 文档

- [需求基线](docs/REQUIREMENTS.md)
- [环境审计](docs/ENVIRONMENT.md)
- [架构设计](docs/ARCHITECTURE.md)
- [LNF1 缓存格式](docs/LNF1.md)
- [基准与验证记录](docs/BENCHMARKS.md)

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
