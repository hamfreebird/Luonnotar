# Luonnotar 架构设计（Arc A750 专用）

状态：设计基线，2026-12-21。实现和调优过程中如有偏差，更新本文档而不是隐藏差异。

## 1. 设计摘要

Luonnotar 是一个 Windows 原生的 **C++20 + SYCL/Level Zero 推理核心** 加 **Python 前端**
（CLI、tokenizer/聊天模板、最小 OpenAI 兼容 HTTP 服务）。核心只做模型推理与内存/调度；
前端不参与逐 token 的数值计算。

三道关键约束决定了整体设计：

1. **权重放不进显存**。Q4_K 主模型 14.61 GiB，A750 只有约 8 GB 显存、7.3 GiB 可用预算量级。
   单流 decode 是内存带宽受限问题：每 token 必须读取几乎全部 27.855 B 权重。
2. **不能浪费一台机器里的多条带宽来源**。A750 本地显存、PCIe Gen4 ×16（理论约 31.5 GB/s）、
   CPU 双通道 DDR4 与 AVX-VNNI/AVX2 可以同时工作。只把一部分层放 GPU、其余交给 CPU 的朴素分层，
   会让 CPU 单侧成为瓶颈。本设计以“合作式 GEMV（cooperative GEMV）”为主路线：
   每个大矩阵的行被分给 GPU 显存驻留、GPU 从主机流式读取、CPU 计算三类执行者并发完成。
3. **128K 下 KV 不能全用 FP16**。按官方 QAT 的混合 KV 方案：39 个局部层只保留 2048 窗口的
   FP16 K/V（环形缓存），13 个全局层使用 group-size-32 的非对称 INT4 K/V。
   128K 时 KV 共约 0.6 GiB，可全部驻留显存并支持前缀缓存。

从零实现意味着不依赖 ggml/llama.cpp 的图、内核或数据布局。代码只使用 oneAPI DPC++/Level Zero、
Windows/MSVC 运行库、C++ 标准库和 Python 通用库。

## 2. 模型计算图（官方配置 + GGUF 实测）

### 2.1 超参数

| 字段 | 值 |
| --- | --- |
| 架构 | `muse-glimmer`，dense causal decoder |
| 层数 | 52 |
| hidden | 6656 |
| FFN intermediate | 19968（SwiGLU：`down(silu(gate(x)) * up(x))`） |
| Q heads / KV heads / head_dim | 32 / 2 / 128（GQA 16:1） |
| 层型 | 索引 `i % 4 != 3`：局部 sliding-window，window=2048，RoPE θ=500000；`i % 4 == 3`：全局 full attention，**NoPE** |
| 层索引 | 全局 3,7,11,...,51（13 层）；局部其余 39 层 |
| 归一化 | RMSNorm，主 eps=1e-5；post-attention / post-FFN eps=1e-8；Q/K per-head RMSNorm（无额外尺度权重，仅乘 Q 的 3.87） |
| QK 缩放 | `1/sqrt(128)`，Q 在 QK-norm 后另乘 qk_scale_factor=3.87 |
| 注意力门 | 每个注意力层有 `attn_gate` 投影（输出 32×128=4096），`sigmoid(gate(x_normed)) * attn_out` 后进入 `o_proj` |
| 输出 | final RMSNorm → `lm_head`（不与 embedding 共享）→ 乘 output_multiplier=0.19611613513818404 → `20 * tanh(x/20)` |
| 最大上下文 | 配置标称 1,048,576；Luonnotar v1 验证 131,072 |
| 词表 | 202,048（200000 BPE + 2048 special） |

张量命名（GGUF）：`token_embd.weight`、`output.weight`、`output_norm.weight`、每层
`attn_q/k/v/output/gate`、`attn_q_norm/k_norm`、`attn_norm`、`ffn_norm`、
`post_attention_norm`、`post_ffw_norm`、`ffn_gate/up/down`。
GGUF 中 `attn_norm` 与 `ffn_norm` 已包含模型定义里的 `weight + 1` 预处理；运行时直接作为 RMSNorm
权重使用。`attn_q_norm` 权重的 128 个值均为 3.87，`attn_k_norm` 均为 1.0（首层实测，后续需全量验证）。

### 2.2 单层前向（输入 x，shape [hidden] 或 [T, hidden]）

1. `h = RMSNorm(x; attn_norm, eps=1e-5)`。
2. `Q = Linear(h; attn_q)` → reshape 32 头、每头 128 维；`K = Linear(h; attn_k)` → 2 个 KV 头；
   `V = Linear(h; attn_v)`；`G = Linear(h; attn_gate)`。
3. 对每个 Q 头做 RMSNorm（乘 3.87）；对每个 K 头做 RMSNorm（乘 1.0）。
4. 局部层：Q/K 应用 **相邻维成对（interleaved：`(2i, 2i+1)`）的 RoPE**，theta=500000。全局层：跳过 RoPE。
5. 因果注意力；局部层只允许当前 token 及其之前至多 window 内（2048 个位置，含自身）的 key；
   全局层看全部前缀。GQA：Q 头 h 使用 KV 头 `h / 16`。
   注意力输出 `A = softmax(q·k / sqrt(128)) · v`。
6. `g = sigmoid(G)`，`A_gated = A * g`；`attn_out = Linear(A_gated; attn_output)`。
7. `x = x + post_attention_norm(RMSNorm_no_weight(attn_out; eps=1e-8))`（post-norm 的乘法权重即
   `post_attention_norm`；先无权重 RMSNorm 再乘权重，然后残差相加）。
8. `f = RMSNorm(x; ffn_norm, eps=1e-5)`；`ffn_out = down(silu(gate(f)) * up(f))`。
9. `x = x + post_ffw_norm_with_RMSNorm(ffn_out; eps=1e-8)`。

初始 token embedding 之后有一次性无权重 RMSNorm（eps=1e-5）；最终输出有带 `output_norm` 权重的
RMSNorm（eps=1e-5）。这些“无权重/带权重 + 残差前 post norm”的组合由官方文档与 GGUF 权重统计共同确定；
实现后必须用数值单元测试固定。

RoPE 配对布局说明：GGUF 的 Q/K 行布局保留了官方 INT4 检查点的行顺序（首层 q_proj 第 0 行已逐 code
核对）。以“相邻维成对”方式应用 RoPE 后，模型在 “The capital of France is Paris. The capital of Germany is”
上给出正确的 ` Berlin` 并继续连贯续写；半对半配对则退化为重复 token。因此本实现的 GGUF 路径以实验和
输出质量确认采用相邻维配对。该结论必须由后续 logits 对照/更多端到端样例继续验证。

### 2.3 Q4_K 布局与无损 group-256 重打包（LNF1）

GGUF 中 418 个线性/嵌入矩阵均为 Q4_K。每个 Q4_K block = 256 权重 = 144 字节：
2 个 fp16 超尺度（d, dmin）+ 12 字节 6-bit scales/mins + 128 字节 codes。
每个 64 权重使用 32 字节：低半字节为权重 `[64c .. 64c+31]`，高半字节为 `[64c+32 .. 64c+63]`。
对首层多个 block 实测：8 个子块 scale 相同且 min 相同，即官方 INT4 的 group-size-256 仿射量化：

```
w_i = q_i * scale_g + bias_g       q_i ∈ [0, 15]
scale_g = float(d * ds)           （这些块里 ds=1）
bias_g  = -float(dmin * m)
```

`LNF1` 预打包只改变存储与排布，不改变数值。计划每个矩阵存：

- codes：保持每 32 字节-64 权重的高低半字节布局（利于 AVX2 将低/高半字节直接展开为 32 字节）；
- 每 256 权重的 FP32 `scale_g` 与 `bias_g`；
- 行主序；Q/K 的行序保持官方检查点布局（与 RoPE NEOX 配合），嵌入/输出行维度遵守 GGUF `[K,N]` 约定；
- 每个 blob 的对齐、偏移、dims、类型、量化组大小、校验和与全局 manifest。

预打包器必须对全部 418 个矩阵验证“8 子块尺度/最小值等价”条件；若偶有不相等，保留逐 32 组参数回退，
不得静默重舍入。首层 q_proj 与官方 packed INT4 的第 0 行 codes 逐项一致，已证明可无损转换。

### 2.4 线性层数值方案：W4A8（官方 QAT 对齐）

官方 INT4 模型训练/蒸馏时对线性层使用动态 per-token 对称 INT8 激活：

```
act_scale = fp16(max(max|x| / 127, 2^-24))
qx = clamp(rtne(x / act_scale), -127, 127)
```

权重保留 4-bit code 和 group-256 仿射参数。对一行权重、一个 token 的组：

```
y_partial = Σ_i w_i * x_i
          = Σ_i (scale_g * q_i + bias_g) * (act_scale * qx_i)
          = act_scale * [ scale_g * Σ_i q_i*qx_i + bias_g * Σ_i qx_i ]
```

因此只需求整数点积 `Σ q_i*qx_i` 与 `Σ qx_i`，再用 FP32 乘以每组 scale/bias。`q_i` 在 0..15，
可作为有符号 int8 正数参与 int8×int8 累加，不会溢出（单组 256×15×127=487,680 < 2^31）。
CPU 的 AVX-VNNI `vpdpbusd`（无符号权重字节 × 有符号激活字节）或 AVX2 的 `vpmaddubsw + vpmaddwd`
正好匹配；GPU 的 DP4A/XMX int8 路径也可用。

非线性、RMSNorm、RoPE、softmax 与残差以 FP32 计算（底层数据可用 FP16 存储以减少带宽）。
softmax 与 logit 输出用 FP32。默认数值路径为 W4A8；保留一个逐项/向量化的 W4A16 参考路径供单元测试与
定位差异使用（不用于主性能路径）。

### 2.5 KV 缓存与注意力

**局部层（39 层）**：每层只保存最近 2048 个位置的 K/V，FP16。按位环形索引，写入位置 `pos % 2048`；
实际注意位置范围 `max(0, pos-2047)..pos`（包含当前 token）。每 token 每层 2 (K,V) ×2 KV 头×128 维×2 B
= 1024 B；总 39×2048×1024 B = 81,788,928 B（约 78 MiB）。

**全局层（13 层）**：保存完整上下文，每 token、每个 K/V 头对 128 维按 group=32 做非对称 INT4：

```
span = where(hi > lo, hi - lo, abs(hi))
scale = fp16(max(span / 15, 2^-24))
offset = fp16(lo / scale)
q = rtne(x / scale - offset).clamp(0,15)
dequant = (q + offset) * scale
```

K 在 QK-norm（全局层无 RoPE）之后量化，V 在 v_proj 之后量化。每个 K 或 V 头：64 B codes（128×4bit）
+ 4 组×（2 B scale + 2 B offset）= 80 B；每 token 每层 2(K,V)×2 头×80=320 B；
13×131072×320 B = 545,259,520 B（约 520 MiB）。128K 时 KV 合计约 598 MiB；随上下文线性分配/按需扩展。

实现注记（S2）：`core/src/engine.cpp` 已按此布局落地。局部层 `local_kv` 为 FP16 环形数组
（层×K/V×KV头×ring×head_dim）；全局层 `global_kv` 每个 K/V 头/位置占 80 字节
（128 维：64 字节 codes + 4 组 fp16(scale,offset)）。ctx=131072 时实测 kv_bytes=654,311,424
（109,051,904 局部 + 545,259,520 全局）。注意这里的 80 字节条目把 scale/offset 按组交错，
与早期“先 scales 后 offsets”的草案不同；量化/反量化公式保持一致。

实现注记（S4 初版）：当前 decode 与 XMX prefill 的注意力仍是**单 query 逐个扫描 KV**的 CPU
在线 softmax（未物化分数矩阵）。设计中的“查询块×KV 块”GPU/分块 prefill 注意力尚未实现，
因此长上下文 prefill 的 attention 成本仍然偏高；局部层利用环形窗口，全局层在扫描时对压缩
KV 逐条反量化。

### 2.6 采样、模板与服务

- Python 端：自定义 byte-level BPE tokenizer（使用官方 tokenizer.json 中的正则与合并表；
  词表/合并表从 GGUF 元数据抽取并缓存），严格按官方序列化规则生成消息。
- 聊天模板通过 Jinja2 渲染 GGUF 内嵌模板；`generation` 标签在渲染前剔除，提供
  `raise_exception`、`strftime_now`、BOS 等上下文。请求可传 `tools`、`tool_choice` 基础转换、
  `reasoning_effort`（low/medium/high/xhigh）。生成输出按 `<|start|>assistant to=...<|message|>` 通道
  增量解析：`self` → reasoning_content，`user`/`commentary` → content，函数 recipient → tool_calls，
  `<|eom|>` 表示同一 assistant 回合继续，`<|eot|>`/EOS 结束。
- HTTP：Python `http.server`/`ThreadingHTTPServer` 风格最小服务，单把大锁串行访问推理核心。
  `/v1/models`、`/v1/chat/completions`（SSE 流式与非流式）、`/health`。
- 采样：temperature、top-k、top-p（nucleus）、seed、重复/存在惩罚（若实现）、stop 序列、max_tokens。
  默认参数来自 GGUF：temperature=1.0、top_k=64、top_p=0.95。RNG 用显式、可复现的算法。
- 前缀缓存：核心持有一个 token 历史与 KV；新 prompt 时求最长公共前缀，设置 `n_past` 并只评估新增
  tokens。由于局部层环形缓存和因果掩码，顺序覆写比前缀更长的新 token 不会污染未来位置；全局层
  追加/覆写同样正确。会话保存/恢复保存 token 历史与 KV 快照（大文件，置于 cache 目录，不入库）。
  实现：C ABI `lnr_session_save/load` 写入头、token 列表、局部层已用环槽和每个全局层头的
  `n_past` 前缀（紧凑文件；ctx=131072 且短会话时远小于完整 KV），要求同 ctx/模型；
  CLI `chat --session <prefix>` 自动管理 `<prefix>.messages.json` 与 `<prefix>.lnrs`。

## 3. 显存/内存布局与“合作式 GEMV”

### 3.1 权重放置

主机内存保存完整 LNF1 权重（约 14 GiB）供 CPU 和 PCIe 流式读取。显存中的权重预算由启动时可用显存
动态决定（保留安全余量并允许 `--gpu-budget` 覆盖）。显存优先级：

1. KV 缓存（128K 约 0.6 GiB）；
2. 每 token 必读且带宽占比高的 lm_head（Q4 约 0.66 GiB，202048×6656）；
3. 其余可驻留权重行/块，尽量填满预算（按“每字节收益”均等的原则分配）。

未驻留权重仍保留在主机内存；GPU 可通过 pinned/USM 主机缓冲按 tile 异步搬到小型双缓冲暂存区，
或直接读取主机映射内存（以实测 PCIe 带宽较高者为准）。

### 3.2 Decode（首要优化）

每个 token 顺序经过 52 层，层内依赖使跨 token 流水不可行；但同一层的大 GEMV 行之间互相独立。
“合作式 GEMV”把每个大矩阵的输出行分为三类并并发执行：

- R：GPU 显存驻留行 → 本地显存带宽；
- S：GPU 从主机流式读取的行 → PCIe；
- C：CPU 计算的行 → DDR4 + AVX-VNNI/AVX2。

三类输出写回同一个 FP32 输出缓冲，层内完成一次轻量同步后进入下一算子。CPU 与 GPU 的分配比例由
带宽模型和实测自适应校准；目标是让 GPU 本地显存、PCIe 与 CPU 内存三条通路的时间接近相等。
若显存紧张，S/C 比例增加、R 减少，功能不失效。

注意力（包括 KV 扫描）、Norm、RoPE、门控、SwiGLU 等由 GPU 执行，CPU 只在大矩阵上参与合作；
小向量运算跨 PCIe 同步得不偿失。层间中间激活很小（hidden 6656×4B≈26 KiB；FFN 中间 19968×4B≈78 KiB），
可经 pinned 共享缓冲在 CPU/GPU 间交接。所有 GPU 提交、拷贝和同步用显式事件/屏障控制，禁止轮询睡眠。

预计主导项（仅为预算，不是承诺）：在约 6 GB 驻留权重、PCIe 有效 20–25 GB/s、CPU 有效 25–35 GB/s 时，
合作式 GEMV 的总有效权重带宽可望高于单一通路；最终以实测为准并公开调优数据。

### 3.3 Prefill（次要但必须可用）

对 prefill 批量 token 使用 GPU XMX int8 矩阵乘（W4A8）：

- 主机上的矩阵权重按投影/分块通过 PCIe 搬到可复用显存暂存区（显存驻留部分直接使用）；
  H2D 与当前投影/层的计算双缓冲重叠；
- 查询块（如 256/512 tokens）依次经过嵌入、52 层与最终 Norm/lm_head（只算需要的位置或整块 logits
  视采样需要；预填充阶段只保留最后位置 logits）；
- 分块在线 softmax 注意力；局部层走 2048 窗口，全局层对历史全局 KV 做分块反量化；
- 全局层新 K/V 按 2.5 节写入压缩 KV；局部层写入 FP16 环形缓存。

不要求 prefill 与 decode 共用同一内核：decode 用合作式 GEMV（内存受限，利用多条带宽），
prefill 用 XMX GEMM（算力受限，流式权重复用整个查询块）。可根据 TTFT/吞吐调 chunk 大小。

实现注记（S4 初版，`core/src/prefill.cpp` + `gpu_xmx_gemm`）：

- 输入 token 以 256 为最大块处理；每块经 embedding、52 层、最终 norm 与 `output.weight`
  （只算最后位置 logits）。8 个线性投影使用 int8 XMX `joint_matrix` 8×8×32（A row_major，
  B col_major；每个 job 复用 4 个 M 子块 = 32 tokens 的 B tile），先按 32-token 子块计算
  int32 dot，再逐 group-256 做 scale/bias 累加，最后乘激活 scale。在该 A750/oneAPI 2026.2
  上显式 `reqd_sub_group_size(32)` 会触发 IGC ICE；内核实际观察到 subgroup size=8，工作组
  按运行时 subgroup size 映射 job。B 用 row_major 也会被 Xe-HPG 拒绝。
- 已整层驻留的权重直接用显存副本；其余矩阵用约 70 MiB 显存暂存区经 PCIe 复制（每个矩阵
  GEMM 后同步取回输出）。最大批量默认 256 tokens（`xmx_tmax`），并额外占用约 100 MiB
  显存缓冲；显存不足时 XMX 自动关闭。
- 当前只有线性投影在 GPU XMX；激活量化在 CPU 逐 token 完成并按批上传，QK-norm/RoPE/KV
  写入/attention/门控/SwiGLU 仍在 CPU。GPU 与 host 的同步、双缓冲预取、GPU attention 与
  分块优化仍待完成。
- 若 XMX 路径返回失败，`Session::eval` 会恢复逻辑状态并回退到原有顺序路径；
  `LUONNOTAR_XMX_PREFILL=0` 可显式禁用。实测：157-token 聊天 prompt prefill 约 9.80s
  （16.02 tok/s，8 线程；旧顺序路径约 55s），186-token raw prompt 约 14.1s（13.2 tok/s）；
  6-token 短 prompt 的 XMX 路径反而更慢。

### 3.4 内核工具链路线

首选：oneAPI DPC++ `icpx -fsycl`（Level Zero 后端）+ `sycl::ext::intel`/`ext::oneapi` 矩阵扩展
（XMX DPAS）和子组/ESIMD 风格内核；设备编译缓存持久化以避免每次启动重新 JIT。
需要时可用 `ocloc` 生成离线设备模块验证/替代 JIT。若 Level Zero 直接路径能稳定消除 SYCL 运行时开销，
可把热内核切换到直接 `zeModuleCreate` + `zeCommandListAppendLaunchKernel` 启动；二者共享同一内核源码
数学定义与测试。

不依赖 Vulkan 后端作为主路径（本地 Vulkan 未启用 matrix cores）；Vulkan SDK 仅作对照/调试工具。

## 4. 前端与应用接口

计划命令（实现后以 `luonnotar --help` 为准）：

```
luonnotar doctor
luonnotar prepare --gguf <path> --cache-dir <dir>
luonnotar run --model <gguf-or-cache> --prompt "..."
luonnotar chat --model <...>
luonnotar serve --model <...> --host 127.0.0.1 --port 8080
luonnotar bench --model <...> --context 128 2048 32768 131072
```

核心 C ABI（草案，`include/luonnotar.h`）：

- `lnr_version`, `lnr_error_string`
- `lnr_engine_create(gguf_or_cache, options, &engine, &error)`
- `lnr_engine_destroy`, `lnr_engine_info`
- `lnr_session_create(engine, context_size, &session)`
- `lnr_session_sync_prefix(session, tokens, n_tokens, &reused)`、
  `lnr_session_eval(session, tokens, n_tokens)`、`lnr_session_sample(session, params, &token, logits_opt)`、
  `lnr_session_rewind(session, n_keep)`、`lnr_session_save/load`
- 性能统计 `lnr_session_stats`。

Python 前端用 `ctypes` 加载 `luonnotar_core.dll`；核心不依赖 Python。

## 5. 正确性策略

- **格式**：Q4_K 解码器对照官方 INT4 packed 张量抽查多行（q/k/v/o/ffn/embed/lm_head），验证 codes/scale 一致；
  预打包器全量断言 group-256 等价条件，失败则拒绝或走无损回退布局。
- **算子**：每个内核与自写标量 FP32 参考实现比较，固定随机种子与小尺寸覆盖边界（head 边界、
  局部窗口环形回绕、GQA 头映射、NoPE/RoPE 层、softcap、quant clamp）。
- **分词器**：对照官方 tokenizer.json + Hugging Face `tokenizers` 库的编码/解码结果（仅测试时使用），
  覆盖中英文、代码、emoji、特殊 token、camelCase 与组合字符。
- **模板**：官方模板的文本、工具、reasoning、tool 返回等消息组合快照测试。
- **端到端**：真实 GGUF 加载后输出连贯文本、模板结构正确；多轮复用前缀前后输出一致；
  128K 边界不越界、不崩溃。CPU 参考路径与优化后的 GPU/合作路径在相同 prompt 下贪心结果/概率对比。
- **资源**：校验显存预算、无泄漏；连续生成与多轮请求后进程稳定。

## 6. 分阶段实施

1. **S0 文档/脚手架**：需求、环境、架构、.gitignore、仓库结构。
2. **S1 模型基础**：GGUF 只读解析器、Q4_K→LNF1 无损预打包、Python tokenizer/聊天模板与单元测试、
   CPU 标量/多线程参考前向。
3. **S2 GPU 可用推理**：oneAPI SYCL 内核（W4A8 GEMV/小批量 GEMM、RMSNorm、RoPE、attention、门控/FFN、
   logits 后处理）；混合 KV；最初采用整层 offload 的稳定路径。
4. **S3 产品接口**：CLI、OpenAI 兼容服务、流式输出、采样控制、前缀缓存与会话保存、doctor/bench。
5. **S4 性能主路线**：合作式 GEMV（显存/PCIe/CPU 并发）、XMX prefill、分块 attention、内核融合、
   显存预算自适应与持久化 JIT 缓存；记录每阶段基准。
6. **S5 验证交付**：128K、长时稳定性、结果一致性测试、README/架构/基准报告；清理大文件并提交推送。

## 7. 风险与应对

| 风险 | 应对 |
| --- | --- |
| 8 GB 显存被桌面占用、可用量波动 | 启动时动态预算；`--gpu-budget` 覆盖；权重行可按需从主机流式读；绝不假设 7.3 GiB 恒可用。 |
| 32 GB 内存偏紧（模型 14 GiB + 桌面/工具） | 权重 mmap/LNF1 顺序读、避免多份拷贝；大缓冲复用；分块 attention；可选减少预取池。 |
| PCIe 实际有效带宽低于 25 GB/s | 微基准实测；以双缓冲 DMA 代替零拷贝；动态调整 R/S/C 比例；回退整层 offload。 |
| 动态 INT8 激活造成质量偏差 | 按官方 QAT 方案逐 token 计算 scale（fp16）、FP32 累加、验证困惑度/输出对比；保留 W4A16 参考用于定位。 |
| XMX API/形状在 Arc A750 上受限 | 先用标量/向量/DP4A 路径打通；逐个验证 joint_matrix/ESIMD 形状与吞吐；保持可回退。 |
| 首次内核 JIT 时间长（类似本机此前的 IGC 编译问题） | 减少内核变体与模板膨胀；预热/持久缓存；必要时 `ocloc` 离线产物；记录冷热启动时间。 |
| 128K prefill/attention 过慢 | 查询分块 + 在线 softmax；局部窗口限制；全局 KV 压缩；XMX GEMM；测量后定位。 |
| 聊天/工具输出解析错误 | 基于官方模板的端到端样例、流式状态机单元测试；保留 `--raw` 原始输出便于诊断。 |
| 从零实现周期长 | 每阶段保持可运行回退路径：CPU 参考 → 整层 GPU 混合 → 合作式/XMX 优化；先正确后极限性能。 |

## 8. 不纳入本设计

- 任何现有推理代码的复用（实现层面）；采用他人代码需用户明确修改需求。
- 视觉/DFlash、多请求并发、多 GPU、其他 GPU/平台可移植性。
- 1M 上下文常驻、训练/微调。
