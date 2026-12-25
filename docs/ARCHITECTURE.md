# 架构

> **历史文档（2026-12-25 起冻结）：** 本文描述旧自研 Muse Glimmer 1.5 `0.1.0a0`
> 引擎，不是当前 Inkling-2-mini + XeStrata 默认后端路线。当前四模型白名单与需求见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

本文描述 Luonnotar `0.1.0a0` 的已实现架构。项目是 Windows 原生、硬件特化的 Muse Glimmer 1.5 30B INT4 推理运行时：C++20/SYCL 核心负责模型计算和内存管理，Python 前端负责 tokenizer、聊天模板、采样、流式解析、CLI、HTTP 和辅助模型（DFlash/视觉）编排。

## 1. 分层与代码布局

```text
core/
  include/luonnotar.h        C ABI
  src/gguf_reader.*          GGUF v3 读取与元数据/张量定位
  src/prepare.cpp            GGUF → LNF1 无损预打包
  src/lnf.hpp                LNF1 头、entry 与常量
  src/engine.{hpp,cpp}       Engine/Session、CPU 内核、层前向、KV、会话快照
  src/gpu_sycl.cpp           SYCL/Level Zero 设备、驻留权重、GPU GEMV/XMX
  src/prefill.cpp            批量 prefill / XMX int8 / CPU 短批次选择
  src/api.cpp                C ABI 包装
luonnotar/
  core.py                    DLL 加载与 ctypes 会话绑定
  tokenizer.py gguf_meta.py  GGUF 元数据、字节级 BPE 与聊天模板
  runtime.py                 RuntimeOptions、模型/辅助模型编排、普通与投机生成
  sampling.py generation.py  采样与流式通道/工具调用解析
  dflash_ref.py              纯 NumPy DFlash-2 参考实现
  dflash_runtime.py          生产混合 FastDFlashDraft 与 DFlashService
  muse_vision_ref.py vision.py  视觉塔参考实现与图片 prompt/embedding 集成
  chat.py cli.py server.py   聊天、命令行与本地 OpenAI 兼容服务
scripts/                     构建和会话 smoke 脚本
tests/                       pytest 单元测试
experiments/                 参考探针、对比脚本与实验说明
```

## 2. 模型计算图

### 2.1 超参数

| 字段 | 值 |
| --- | --- |
| 架构 | `muse-glimmer`，dense causal decoder |
| 层数 | 52 |
| hidden | 6656 |
| FFN intermediate | 19968（SwiGLU：`down(silu(gate(x)) * up(x))`） |
| Q / KV head / head_dim | 32 / 2 / 128（GQA 16:1） |
| 层型 | `i % 4 != 3` 为局部 sliding-window（window=2048，RoPE θ=500000）；`i % 4 == 3` 为全局 full attention（NoPE） |
| 全局层索引 | 3, 7, 11, …, 51（13 层）；其余 39 层为局部层 |
| 归一化 | RMSNorm；主 eps=1e-5，post-attention/post-FFN eps=1e-8；Q/K per-head RMSNorm（GGUF 权重已带缩放） |
| QK 缩放 | `1/sqrt(128)`，Q 在 QK-norm 后另乘 `qk_scale_factor=3.87` |
| 注意力门 | `sigmoid(gate(x_normed)) * attn_out` 后进入 `o_proj` |
| 输出 | final RMSNorm → `output.weight` → 乘 output_multiplier=0.19611613513818404 → `20 * tanh(x/20)` |
| 最大训练上下文 | 1,048,576（v0.1 验证档为 128K 分配 / 最长真实 prefill 约2106 tokens） |
| 词表 | 202,048（200000 BPE + 2048 special） |

GGUF 张量命名：`token_embd.weight`、`output.weight`、`output_norm.weight`，每层 `attn_q/k/v/output/gate`、`attn_q_norm/k_norm`、`attn_norm`、`ffn_norm`、`post_attention_norm`、`post_ffw_norm`、`ffn_gate/up/down`。GGUF 中 `attn_norm`/`ffn_norm` 已包含模型定义里的 `weight + 1` 预处理；运行时直接作为 RMSNorm 权重使用。

### 2.2 单层前向

输入 `x`（[hidden] 或 [T, hidden]）：

1. `h = RMSNorm(x; attn_norm, eps=1e-5)`；
2. 计算 `Q/K/V/G` 线性投影和每头 Q/K RMSNorm；
3. 局部层对相邻维成对 `(2i,2i+1)` 应用 RoPE；全局层跳过；
4. 因果注意力：局部层只看位置时至多 window=2048 个 key（含自身），全局层看全部前缀；Q head h 使用 KV head `h/16`；`A = softmax(q·k / sqrt(128)) · v`；
5. `A_gated = A * sigmoid(G)`；`attn_out = Linear(A_gated; attn_output)`；
6. 残差 + 无权重 RMSNorm 的 post-norm：`x = x + post_attention_norm(no_weight_rmsnorm(attn_out, eps=1e-8))`；
7. FFN：`f = RMSNorm(x; ffn_norm)`；`ffn_out = down(silu(gate(f)) * up(f))`；再执行 post-FFN norm 与残差。

初始 token embedding 后有一次无权重 RMSNorm（eps=1e-5）；最终输出使用带 `output_norm` 权重的 RMSNorm（eps=1e-5）。上述归一化/残差顺序、局部/全局层和输出缩放均按 Muse Glimmer 配置/GGUF 元数据实现。

## 3. 权重：Q4_K、LNF1 与 W4A8

### 3.1 LNF1 无损预打包

`prepare.cpp` 将主 GGUF 的 731 个张量转换为约 14.8 GB 的 `weights.lnf`：

- 418 个 Q4_K 权重逐 block 校验并转为 group-256 仿射布局：`w_i = q_i * scale_g + bias_g`，其中 256 权重组共享 scale/bias，codes 与原始 Q4_K 的 nibble codes 完全一致；
- 313 个 F32 张量（norm 权重等）保留原值；
- 另为 DFlash 辅助模型保存原始 BF16 字（不在此阶段重舍入）。

LNF1 文件由 136 字节 `LNFHeader`、152 字节/个 `LNFTensorEntry` 目录和 256 字节对齐的张量数据组成，具体在 [LNF1.md](LNF1.md)。`Engine::load` 用 Windows `CreateFileMappingW(PAGE_READONLY)`/`MapViewOfFile` mmap 整个缓存，不产生私有 15 GB 副本；页缓存按访问换入。

### 3.2 W4A8 数值定义

- 权重：Q4_K 的 4-bit code `q∈[0,15]` 与每 256 组的 FP32 `scale_g`/`bias_g`（未重新量化）。
- 激活：动态每 token 对称 INT8，scale 由该 token 激活向量的 amax 决定，并计算每组 q 和（`xsum`）；单个 token 的 scale 在组间共享，组偏差在 FP32 中补偿。
- 计算：`Σ_g (scale_g * Σ_i q_i x_i + bias_g * Σ_i x_i)`，FP32 累加；CPU 批量内核使用向量累加器跨组累加，最后水平归约。
- Q4_K 权重数值保持不变；W4A8 量化的是运行时激活，不是训练后权重重压缩。

CPU、SYCL GEMV 和 XMX 对上述数学定义采用不同的 FP32 累加/FMA 顺序，因此 logits 不保证逐位相同；详见 [BENCHMARKS.md](BENCHMARKS.md) 的数值校验。

## 4. 执行路径与内核

### 4.1 Engine / Session

- `Engine` 负责 GGUF/LNF 加载、张量索引和 GPU 后端生命周期；
- `Session` 维护上下文长度、混合 KV、层运行缓冲、token 历史、统计量和 `reset/rewind/eval`；
- 模型会话计算入口包括 `eval`、`eval_capture`（目标特征捕获）、`eval_all`（批量 logits 与目标特征验证）、`eval_mixed`（带外部视觉 embedding 的输入）；
- 会话快照通过 `lnr_session_save/load`（C ABI）保存/恢复紧凑 KV；Python 前端在 `--session` 下自动持久化消息和快照。

### 4.2 CPU 单 token 与短批次内核

- **单 token GEMV**：AVX-VNNI W4A8 内核，`_mm256_dpbusd_epi32`（无符号 4-bit code × 有符号 INT8 激活）+ FP32 累加；每层 Q/K/V/gate、FFN gate/up/down 与 lm_head；
- **短批次（T≤16）**：`linear_w4a8_batch_fast`，两输出行共享激活（R2×TB4，4 tokens 一块）、token 块补齐到4倍数、跨组 FP32 `vacc` 累加；默认最多10个 CPU 线程（`LUONNOTAR_BATCH_THREADS` 可覆盖），是 DFlash 目标验证与 drafter Q4_K 矩阵乘的主路径；
- 单 token 与短批次在 Q/K/V/gate、FFN gate/up 等同输入投影间共享上层输入，但不保存跨调用的量化激活；每次矩阵乘的激活量化成本很小，相对于权重带宽可忽略；
- 单 token 普通 decode 可在 CPU 与驻留 GPU 层之间混合执行；DFlash 目标验证（T=K+1≤16）走 CPU 短批次，drafter 的 Q4_K 矩阵也走该内核。

### 4.3 GPU 路径

- **驻留策略**：`gpu_policy=layers` 在显存预算内驻留整层张量/lm_head（默认）；`gpu_policy=rows` 是行拆分策略。预算不足时自动减少驻留，不会因分配失败直接退出；
- **SYCL/Level Zero GEMV**：用于权重驻留或按行分配的普通 decode 线性层；USM/设备缓冲由 `gpu_sycl.cpp` 管理；
- **XMX int8 批量 prefill**：当 T>16 且 XMX 可用时，`prefill.cpp` 使用自研 int8 `joint_matrix` 8×8×32 内核（A750 支持的组合），按 32-token M 子块复用 B tile，默认最大 512-token 块（`LUONNOTAR_XMX_TMAX` 可调 32..4096）；非驻留权重按矩阵暂存后经 PCIe 上传，完成后取回。不能使用时自动回退 CPU 顺序路径；`LUONNOTAR_XMX_PREFILL=0` 可强制关闭；
- **GPU attention**：`gpu_attention()` 支持局部 FP16 ring 和全局 INT4 KV（预反量化为 FP16 后读入）；查询以 4-token 块共享 K/V，解码时按上下文长度用 split-K 多子组并行并经第二内核在线合并 softmax；T>16 的 prefill 使用不拆分路径。head_dim=128 时启用；`LUONNOTAR_GPU_ATTENTION=0` 可回退 CPU attention；
- **长上下文近似稀疏（benchmark 可选，默认关闭）**：只有显式设置 `LUONNOTAR_SPARSE_GLOBAL=1` 时，当长 prompt 命中前缀复用且只需评估小后缀，全局层才保留最近128-token稠密尾部并检索最终 query 中稀有 token 在旧历史的位置窗口（±4）；其余全局 KV 不参与生成阶段 attention。真实对话默认使用全稠密全局 KV。`LUONNOTAR_SPARSE_TAIL`/`LUONNOTAR_SPARSE_WINDOW` 可调；`LUONNOTAR_NO_SPARSE_GLOBAL=1` 强制全稠密。该策略是近似，质量/误差需按 workload 实测。
- **实验性 BF16/FP16 XMX 目标验证**：`LUONNOTAR_XMX_FP16` 启用 int4→BF16 临时转换和目标批量验证路径；不是默认路径，实测慢于 CPU 批量，仅作对照，详见限制文档。

### 4.4 KV cache

- **局部层（39 层）**：逻辑窗口保持 window=2048 的 FP16 K/V；物理 ring 容量为 `min(ctx, n_swa+256)`，额外256槽用于防止一个256-token prefill chunk 提前写入未来 token 时覆盖较早 query 仍需要的 key；
- **全局层（13 层）**：保存全部历史的 group-32 非对称 INT4 K/V；
- KV 字节数随物理 ring 容量增加；128K session 初始化已实测成功，新布局下由 `session.stats()`/C ABI 报告实际 `kv_bytes`。
- attention 默认走 GPU（FP32 累加/在线 softmax）；不能用 GPU 时回退 CPU 逐 query 扫描。长上下文下 attention 代价仍然显著，完整64K/128K 性能目标见 [LIMITATIONS.md](LIMITATIONS.md)。`n_swa=2048` 固定在模型配置中。

## 5. DFlash-2 投机解码

### 5.1 目标特征与验证

- 主模型保留目标隐藏特征捕获接口；层输入 residual 特征 taps 固定为 `[1,13,25,37,49]`，对应模型元数据中 `dflash.target_layers=[2,14,26,38,50]` 的 **layer_input**（与 llama.cpp 参考行为一致）；
- 每个 round 对当前 anchor + K 个 draft token 组成 `T=K+1` 的块，调用 `eval_capture`/`eval_all` 一次完成目标验证与 logits；
- 目标特征支持尾部捕获（`lnr_session_eval_capture_tail`），长 prompt 只保留 DFlash 滑动窗口所需的后缀特征；
- Runtime 维护 DFlash 滑动窗口目标特征 ring（比窗口多保留一行），可在同一引擎内对会话做 KV/上下文 rewind 并重建 drafter context；连续请求的公共前缀复用同一 target KV；
- 验证采用目标模型的原始 logits（W4A8 路径和相同的 target verification 语义），接受长度由贪心/采样验证决定。

### 5.2 Drafter

- DFlash-2 是 5 层 draft 模块（具体结构由 drafter GGUF 决定：Q4_K 矩阵和 BF16/F32 辅助张量）；逐块 proposal 使用 draft context K/V 与当前 anchor/历史；
- `FastDFlashDraft` 是生产 drafter：
  - Q4_K 线性矩阵调用 C++ `linear_batch`（CPU AVX-VNNI 批量 W4A8 内核）；
  - 其余 BF16/attention/conv/selector 在 NumPy 中实现；
  - `preload()` 在服务启动时预热所有非 Q4 权重，避免首次请求冷加载；
  - `threadpoolctl` 将 draft 小矩阵的 OpenBLAS 限制为4线程，避免与 CPU 批量 OpenMP 线程争用；
- `DFlashService` 负责维护 draft context、提取目标特征、生成草稿与构造验证块；`_raw_unary` 直接用目标 `output.weight` 的 CPU 批量线性得到 raw dot logits（不加 scale/softcap，供内部 selector 使用）；
- selector 用 `argpartition` 取 top-k 并做精确边界并列处理（同分时保持 token id 升序），兼顾速度与确定性；
- 默认行为：
  - 真实对话默认关闭外部 DFlash；显式 `--dflash` 或非空 `LUONNOTAR_DFLASH` 时启用并常驻预热；
  - 基线草稿数 `--draft-tokens 3`，默认固定 K=3；
  - `LUONNOTAR_DFLASH_FIXED_K=0` 可启用历史自适应 K（全接受时 K += 4，上限15；接受数低于 K/2 时回落基线）；
  - `--no-dflash` 显式关闭，回退普通 decode。

DFlash 参考实现 `dflash_ref.py` 保留用于数值对照/测试；`dflash_runtime.py` 的生产类继承并覆盖线性层与 preload。K=2 贪心 smoke 与普通生成一致；启用 DFlash 时的 8-token smoke 已逐 token 对齐（见 [BENCHMARKS.md](BENCHMARKS.md)）。

### 5.3 正确性与无损口径

- drafter 仅生成候选；目标模型对候选块做正常验证，因此目标输出由 target 路径决定；
- 无损性以**同一 target 验证路径**为准，跨后端（CPU/SYCL/XMX）不是逐位相同；
- 投机解码的接受率与 prompt 强相关；默认自适应 K 不改变目标数学定义，只改变每轮候选数量。

## 6. 静态视觉

- mmproj 视觉塔参考实现位于 `muse_vision_ref.py`：约50层视觉 transformer、2D 位置插值、dim-major 空间合并、projector 与最终无权重 RMSNorm；
- 图像在 prompt 中展开为 `[200080] + N×[200092] + [200081]`（`N` 由 `--image-max-tokens` 限制，默认4096）；CLI `run --image` 与 OpenAI `image_url` data URL 共用 `runtime.prepare_chat_input`；
- 视觉 embedding 通过 `eval_mixed` 注入到对应 token 位置；其余层/注意力/FFN 为共享主模型路径；
- 视觉投影器首次有图请求时才懒加载；纯文本请求不需要 Pillow/SciPy；视觉参考为 CPU NumPy 路径（非 GPU 优化）；
- 图像混合 embedding 请求**不启用 DFlash**，走普通 decode；这是保证视觉注入语义简单可靠的当前实现限制。

## 7. 前端、服务与接口

- **tokenizer/chat**：自定义 byte-level BPE 与特殊 token，读取 GGUF 内嵌 `tokenizer.chat_template`，用 Jinja2 渲染；解析 reasoning/正文/commentary/工具通道，输出 OpenAI 风格 `reasoning_content`、`tool_calls`；
- **采样**：temperature、top-k、top-p、seed、stop、max_tokens；DFlash 支持贪心与正温度 coupled 验证；
- **CLI**：`doctor`、`prepare`、`tokens`、`run`、`chat`、`bench`、`serve`，详见 [USAGE.md](USAGE.md)；
- **HTTP**：Python `ThreadingHTTPServer` + 进程内锁，单请求串行；实现最小 OpenAI Chat Completions 协议、SSE、usage/timings 和基础错误；不实现并发批处理/完整协议；
- **C ABI**：`core/include/luonnotar.h` 暴露引擎/会话、evaluate、capture/all、mixed embedding、save/load、统计和线性批量接口；Python `core.py` 用 ctypes 加载 DLL 并管理生命周期。

## 8. 数值与测试策略

- Q4_K 预打包逐块验证 418 个主模型张量；与官方 INT4 打包张量第0行 codes 交叉检查；
- W4A8 XMX 对 CPU 参考在多种线性层形状/随机量化激活上的最大绝对误差约 `4.3e-6`（logits 软上限前内部量级）；
- CPU 与 GPU 的最终 logits 平均绝对差约 0.37–0.42（softcap 后范围约 ±20），已测样例 top-1 一致；不声明逐位等价；
- `tests/` 覆盖 tokenizer/chat 模板、采样、生成/流式解析、GGUF 元数据；`experiments/` 有 DFlash/视觉参考与对照测试；
- 运行测试和数值记录见 [BENCHMARKS.md](BENCHMARKS.md)；性能/范围限制见 [LIMITATIONS.md](LIMITATIONS.md)。
