# MoE 严格端到端基线（第 1 阶段）

> **历史 / 冻结（2026-12-25）：** Qwen4 与 Mistral 5 Nano 的旧自研 MoE 阶段已停止并归档；
> 当前活跃目标为 Inkling-2-mini + 嵌入 XeStrata。本文只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

日期：2026-12-23  
状态：**尚未达到目标**。本报告固定严格协议和基线，记录已验证的优化方向与失败尝试；
后续自研内核/调度在此基础上迭代。

## 验收目标（用户 2026-12-23 确认）

| 模型 | 严格端到端可见正文目标 | 上下文 |
| --- | ---: | --- |
| Mistral 5 Nano 95B-A7B Q4_K_M | **15 tok/s** | 4096 与 16384 均必须达到 |
| Qwen4 35B-A3B Q4_K_M | **18 tok/s** | 4096 与 16384 均必须达到 |

- 口径：模型服务已加载后，从客户端发出请求到流式 HTTP SSE 回答结束的墙钟；
  包含 prefill、排队、chat template、网络与流式传输；不含模型加载。硬目标是流式；
  非流式同时报告，不作硬门槛。**不使用 WARM_STATE，不预埋答案或基准专用捷径。**
- 负载：复用旧 dense 研究的固定三题中文真实多轮 fixture 和真实历史。16K fixture
  复制自旧 [benchmarks/real_chat/fixture-16k.json](../../../benchmarks/real_chat/fixture-16k.json)；
  旧仓库没有 4K fixture，因此用同一个旧生成器、同一固定历史库/种子生成
  `MoE/bench/fixtures/fixture-4k.json`（初始 prompt 按旧 tokenizer 计 2990 tokens，
  含 1024 headroom）。基准记录顺序为：生成一个真实 prior assistant turn 并追加，
  再顺序问固定三题，每题用上一题实际生成的 visible content 追加历史；每题输出
  content 再用所服务模型的 `/tokenize` 统计可见 token。
- 质量/数值边界：不剪枝、不降权重位宽、不丢专家；允许 W4A8/INT8 激活、FP16/BF16
  累加等推理数值优化；固定测试需通过人工质量 rubric，且贪心输出相对 Q4_K_M
  参考的 top-1 一致率 ≥99%。
- 硬件：固定 Arc A750 8GB + i5-12490F + 32GB RAM + SSD；可用全部 RAM/VRAM/SSD/
  pagefile，不换硬件、不超频、不用云。

## Qwen4 4K/16K 严格基线

引擎：Luonnotar 仓库内编译的 llama.cpp Vulkan 基线（commit `59de8c8` 时），
`llama-server.exe --parallel 1 --no-webui`，`-t 8`、`-ngl auto`、`--fit on`
（默认），请求 `temperature=0`、`max_tokens=512`、`reasoning_effort=off`；
临时关闭 `thinking` 后模型仍正常输出完整中文正文（服务端 `reasoning_chars=0`）。
原始请求/响应/计时见 `raw/qwen4-4k.json`、`raw/qwen4-16k.json` 及对应
`*.server.stderr.log`。

| 上下文 | 题目 | 输出可见 token | 墙钟 s | 可见 tok/s | prefill 缓存 tokens/新 tokens | decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Q1 | 230 | 44.97 | 5.115 | 2753 / 43 | 5.32 |
| 4K | Q2 | 202 | 38.55 | 5.239 | 3026 / 35 | 5.44 |
| 4K | Q3 | 269 | 52.25 | 5.148 | 3263 / 35 | 5.29 |
| **4K 均值** | | | | **5.168** | | |
| 16K | Q1 | 217 | 42.57 | 5.097 | 14860 / 43 | 5.35 |
| 16K | Q2 | 233 | 44.95 | 5.184 | 15120 / 35 | 5.36 |
| 16K | Q3 | 269 | 49.21 | 5.467 | 15388 / 35 | 5.65 |
| **16K 均值** | | | | **5.249** | | |

两个上下文的 warm 真实 prior turn 分别耗时 35.59 s / 135.52 s（包含 2781 / 14888
prompt tokens 的首轮 prefill；不属于最终三题统计）。与 18 tok/s 目标的差距为
**3.48x / 3.43x**。基线各 Q 的 `finish_reason` 都是 `stop`，未截断；输出中文完整。

### 关键观察

1. 正常 prompt 缓存（非 WARM_STATE）能把 16K 历史的几乎全部前缀复用，最终题
   只 prefill 35–43 tokens；因此当前差距主要是 **decode 约 5.3–5.7 tok/s → 需要
   ~20 tok/s**，不能靠“少 prefill”达标。
2. `-cmoe --moe-cache-mib 3072` 的探索性 Q1（同一 4K fixture，warm+1 题，
   `max_tokens256`）把 decode 提到 8.24 tok/s、可见端到端 7.259 tok/s；
   `--moe-cache-mib 4096` 进一步到 decode 11.18、可见 9.788 tok/s。方向有效，
   但离 18 仍差约 1.8x。
3. 4GB cache 时 8 线程优于 6 线程（11.18 vs 10.73 decode tok/s），也优于
   12 线程的 5GB cache（9.45–9.60）；5GB cache 的进程 Dedicated 显存约从
   3.94 GiB 继续上升并出现速度回退，提示接近显存/共享内存压力区。
4. Qwen4 尝试 `--spec-type draft-mtp`（内置 NextN 自投机）反而降到 decode
   8.95 tok/s（draft_n=285，accepted=77，约 27%），且输出与无投机不同；
   不能作为本阶段默认路径。
5. 尝试 `--load-mode none`（Qwen4，30GB+ CPU 权重直接分配）导致 Windows
   换页抖动：warm 的 2777-token prefill 从约 30 s 恶化到约 219 s，已终止。
   后续继续使用 mmap + 部分专家缓存。

## Mistral 5 Nano 4K 预检与第一条核心修复（仍未完成最终三题基线）

- 自动 `fit` 将部分专家留在 CPU 并将部分专家放 GPU 时，服务在 prompt
  processing 阶段触发 `llama-context.cpp:3237: GGML_ASSERT(id >= 0 && id < n_expert)`
  （`sched_copy_experts` 读取路由 ids）。这是旧本地源码 + NemoChonk 补丁 +
  Vulkan 的阻塞问题，后续需要修复根因，不能把它当作通过。
- **根因已定位并修复**：上游 PR #33890 指出 `sched_copy_experts` 把跨步 ids
  张量的整段 span 直接拷到 host，会读到行间 padding/未初始化值。将
  `upstream-33890-strided-expert-ids.patch` 应用到本地源码并重编译后，
  Mistral 自动专家卸载、以及自动卸载 + `--spec-type draft-mtp` 都越过了旧断言；
  说明非法 id 来自该跨步拷贝 bug，不是 NemoChonk 路由本身。补丁归档在
  `MoE/patches/`。
- 改用 `-cmoe`（所有 MoE 专家留 CPU、非专家按可用显存放 GPU）后服务稳定。
  同一 4K fixture、真实 prior turn 成功生成（366 tokens；`max_tokens512`）；
  Q1/Q2 可运行（decode 9.32 / 10.08 tok/s；但 Q1/Q2 因 `max_tokens512`
  和 4K 上下文满在 Q2 结束为 `finish_reason=length`，Q3 因 4123-token 请求
  超过 4096 返回 HTTP 400）。因此该次只作为**机制预检**，不是有效严格基线。
- 该次 warm+Q1 的 `-cmoe` decode 约 9.3 tok/s；与 15 tok/s 仍有约 1.6x 差距。
  4K 下 Mistral 的 512-token 回答会把后续历史推到 4K 之外；后续必须在严格协议
  中固定输出预算与上下文移位/截断策略（不能更换问题或 WARM_STATE），再重跑。
- `-cmoe --moe-cache-mib 4096` 的 Mistral 4K 预检：Q1 decode 约 4.22 tok/s；
  对 Mistral 没有 Qwen4 那样的收益，暂不采用。

### 修复后的探索结果（不是最终三题基线）

同一 4K fixture、warm + 1 题、`max_tokens=256`；因为 cache/推理路径会改变
贪心输出内容，以下只作机制/速度探索，不可直接横比模型质量。

| 配置 | Q1 可见 tok/s | decode tok/s | prefill 新 tokens / 用时 | 备注 |
| --- | ---: | ---: | ---: | --- |
| `-cmoe`、无 cache、无检查点改动（此前） | 4.446 | 9.32 | 889 / 59.8 s | max_tokens512 时 Q1 |
| `-cmoe --moe-cache-mib4096` | 2.960 | 4.22 | 615 / 25.7 s | Mistral 变慢，弃用 |
| `-cmoe --checkpoint-min-step0` | 3.769 | 11.72 | 889 / 45.8 s | 仍未复用完整 warm |
| 自动 fit + `draft-mtp`（PR33890 后） | 3.196 | 6.73 | 802 / 41.8 s | draft299，接受57；弃用 |
| 自动 fit、无 MTP（PR33890 后） | 5.735 | 10.92 | 645 / 21.0 s | 较稳定，仍差目标 |
| `-cmoe` + 生成后检查点补丁 | 3.148 | 9.97 | 889 / 55.3 s | chat API `cache_n` 仍2430 |

`-cmoe --checkpoint-min-step0` 的 Q1 测得 decode 11.72 tok/s，是 Mistral 目前
较快且稳定的 CPU 专家配置；但 4K chat API 的 cache 重用固定在约 2430 tokens
（最后一个用户消息边界之前），导致 prefill 仍占约 45.8 s，严重拉低可见端到端。

### chat 层前缀缓存问题与 Luonnotar 自研层的机会

用 `-lv 4` trace 发现服务端最后一个 checkpoint 位于 user 消息之前；
`get_reuse` 的阈值把生成后的最终 checkpoint 判为无效。另用短历史 fixture
（固定4K fixture 的最后6轮，仅用于快速诊断，不替代正式 fixture）比较：

- OpenAI `/v1/chat/completions`：warm prompt 340 tokens、生成107 tokens；
  下一题454 tokens，`cache_n=1`，需要重算453 tokens。
- 直接用 `/apply-template` 得到同一模板文本，再走 `/completion`：
  warm prompt 339 tokens；下一题476 tokens **`cache_n=336`**，只需 prefill 140
  tokens；decode 11.08 tok/s，Q1 wall 29.1 s（含 prefill 6.0 s）。
- `/completion` 仍不能复用生成答案（只复用到 warm prompt 的 336/339），因为
  chat 被序列化为文本后重新分词，生成 token 与重分词结果不完全一致。
  Luonnotar 自研会话层应保存**生成的 token id**并按 token 拼接下一轮提示，
  兼顾正常SSE与严格缓存；这比改服务端 checkpoint 更直接。

补丁 `luonnotar-server-end-checkpoint.patch` 实现了“真实轮次生成结束后保存
状态”，但在这条旧 server 的 chat 路径上并未增加可见缓存命中；保留作后续
对照，不把未生效的改动当作达标依据。

## 自研底层算子的第一步（已对拍）

新增 `MoE/runtime/`（C++20）：

- `include/luonnotar/quant.hpp`、`src/quant_cpu.cpp`：独立实现的
  Q5_0 / Q4_K / Q6_K / MXFP4 标量参考反量化（FP16/E8M0 转换、6-bit scale/min
  解码、Q6 的双半块、MXFP4 的 E2M1 查表）。
- `tools/quant_dequant.cpp`：读取真实 GGUF 量化块并输出 float32，供对拍；
- `tests/compare_quant.py`：从实际 Qwen4/Mistral 模型抽取真实块，与 Python
  参考逐值比较。使用本机 `icx`（oneAPI 2026.2.1）+ MSVC ABI + Ninja 编译
  `luonnotar_quant_probe.exe`；四个类型对拍结果均为 `max_abs=0, allclose=True`。

这是自研内核的正确性起点，尚未接入真实模型图；后续在此之上加 AVX2/AVX-VNNI
 和 SYCL/Level Zero W4A8/GEMM 内核，并逐步替换 ggml/llama.cpp 模块。

## 已确认的下一步优先级

1. 解决严格基准口径下的执行契约：4K Mistral 的 `max_tokens`/上下文移位策略，
   并完成 4K/16K 有效基线；保持同一 fixture、不以 WARM_STATE 作弊。
2. 修根因：Mistral 自动专家卸载的 `sched_copy_experts` 非法 expert id；
   以及4K三题在 context 满后的正常服务端行为。
3. 用 CPU/SYCL W4A8、专家缓存/直读调度、MTP精确验证来缩小 Qwen4 3.5x、
   Mistral 1.6x+ 的差距；先复用 ggml 通过性能验证，再逐模块替换。

## 更新：PR #33890 修复后 Qwen4 4K 达到 18 tok/s（2026-12-23 22:17）

补丁 `upstream-33890-strided-expert-ids.patch` 编译进 `llama-server` 后，
Qwen4 4K 的专家缓存路径性能出现质变（之前缓存并未真正高效工作）。固定 4K
fixture、warm 真实 prior turn、三题、`max_tokens=256`、`temperature=0`、
`reasoning_effort=off`，服务：

```
llama-server -m Qwen4 -c 4096 -t 8 --parallel 1 --no-webui \
  -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.95
```

| 题目 | 可见 token | 墙钟 s | 可见 tok/s | prompt_n / cache_n | decode tok/s | finish |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q1 | 234 | 12.708 | 18.414 | 43 / 2753 | 19.95 | stop |
| Q2 | 241 | 12.419 | 19.406 | 35 / 3030 | 20.58 | stop |
| Q3 | 256 | 13.126 | 19.503 | 35 / 3306 | 20.60 | length (max256) |
| **均值** | | | **19.107** | | | |

warm wall 20.514 s，warm 输出4 tokens，三题均无 reasoning 内容泄漏。原始逐题/
SSE 结果：`raw/qwen4-4k-prfix-share95-max256.json`；同配置无 `cpu-share` 的
对照（平均13.87 tok/s）在 `raw/qwen4-4k-prfix-cache4096-max256.json`。

**这是4K单项达标证据，不是全目标完成**：仍需验证16K同配置；质量 rubric 与
top-1≥99%对拍尚待补做；自研内核替换也尚未完成。并且该次结果之后启动16K实验
时系统发生一次内核崩溃/重启，详见
[incident-2026-12-23-2221.md](incident-2026-12-23-2221.md)。之后已加内存安全门
并暂停盲目重启同配置，优先查清稳定性。

## 更新：Qwen4 16K 安全重测（22:29–22:38）

事故后以更低显存缓存（3 GiB，而非事故时的4 GiB）重启并全程监控；启动前空闲
RAM约22 GiB，加载后约19 GiB，运行最低约3.9 GiB，没有再崩溃。原始结果：

| 16K 配置 | 三题可见 token | 平均可见 tok/s | 备注 |
| --- | ---: | ---: | --- |
| `-cmoe --moe-cache-mib3072 --moe-cache-cpu-share0.95`，`max_tokens256` | 257/240/256 | **14.304** | Q1/Q3 达到 cap；Q2/Q3 `prompt_n`296/279 |
| 同配置，`max_tokens512` | 296/260/326 | **15.199** | 三题自然 EOS；Q2 `cache_n=14899`（未复用 Q1 296 个输出） |
| 同配置 + `--ctx-checkpoints 0`，`max_tokens512` | 216/277/306 | 11.332（Q1拖累） | Q1 全量重算14903 tokens；Q2/Q3 恢复 `cache_n=15119/15431`，`prompt_n=35` |

结论：16K 仍未达到18 tok/s。三个缺口清晰：

1. 3 GiB 缓存下16K decode约16.6–17.1 tok/s（4K同配置约20）；
2. 默认上下文检查点使 Q2/Q3 的 `cache_n` 停在约14899，需 prefill约300 tokens
   （3.3–3.6 s）；禁用检查点能让 Q2/Q3 恢复到 `prompt_n=35`，但 Q1 变成全量
   prefill（116 s，直接拖垮均值）；
3. `max_tokens` 对自然 EOS 与下一轮 token 级缓存复用有明显影响。最终协议与
   会话层需固定/处理这个边界，不能把结果截断当作“正常 EOS”。

待验证方向（不加新外部依赖）：给 Qwen4 16K 配置增加缓存到4 GiB（必须在安全门
与监控下重试）；修正/利用 Luonnotar 会话层按 token id 续写，避免重分词导致
16K 下 Q2/Q3 丢失生成 token 的缓存；继续探索关闭默认检查点同时保证 Q1 的
normal prompt cache 可用的服务配置。Mistral 仍需要独立解决15 tok/s和4K/16K
可行单次基线。

## 第一轮持续优化：hybrid 检查点与 token-id 会话（23:00–23:25）

### 服务器侧生成中检查点（Luonnotar补丁）

在 `tools/server/server-context.cpp` 加入每16个生成 token 保存一个上下文
检查点（仅在 `n_ctx > checkpoint_min_step` 时），解决重分词导致前缀 LCP 略短、
却只能回退到最后一个用户边界检查点的问题。补丁归档：
`MoE/patches/luonnotar-server-hybrid-checkpoints.patch`（包含生成结束快照与
生成中周期快照）。

结果（Qwen4 16K，`-cmoe --moe-cache-mib3072 --moe-cache-cpu-share0.95`、
`max_tokens512`、chat API、默认检查点策略）：

- Q1/Q2/Q3 可见 token 296/241/273，decode 18.31/18.83/18.03 tok/s，
  平均可见端到端 **16.388 tok/s**（此前15.199/15.68）。
- Q2 `prompt_n` 仍为252：Q1 生成的文本重分词在约80 token 后分叉，周期检查点
  只能回退到该分叉前的最后一个16-token 快照；Q3 恢复 `prompt_n=35`。

### token-id 级 Luonnotar 会话原型

新增 `MoE/bench/token_session_probe.py`：将模板渲染交给 `/apply-template`，
用 `/tokenize` 得到初始 token 序列；用 `/completion` 的 `tokens` 字段收集每个
生成 token id，并把下一轮构造为 **上一轮精确 token 序列 + 新模板后缀**。
不再把已生成中文重新分词回提示。短历史验证 `prompt_n=35`（仅新后缀），
不再失去上轮输出。

Qwen4 16K 完整三题（3 GiB cache/share0.95，max512）：

| 题目 | 可见 token | 墙钟 s | 可见 tok/s | prompt_n | decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | 275 | 17.075 | 16.105 | 35 | 17.15 |
| Q2 | 293 | 17.743 | 16.513 | 35 | 17.37 |
| Q3 | 302 | 18.213 | 16.582 | 35 | 17.44 |
| **均值** | | | **16.400** | | |

原始结果：`raw/qwen4-16k-prfix-midckpt-cache3072-share95-max512-tokensession.json`。
这证明 token 级会话把16K下每个问题都恢复到最小新后缀（35 tokens），但
`/completion` 路径的 decode 仅17.15–17.44，且预热 token 数更多（Q1 275 vs
chat296），端到端仍只有16.4；离18仍差约10%。4 GiB cache 的 token 会话测试
为14.526（decode 15.4–16.0），当时系统状态更慢；仍需稳定复测或真正内核加速。

### 其他已排除的配置

- Qwen4 16K `-cmoe --moe-cache-mib4096 --moe-cache-cpu-share0.90`：decode
  降至14.46–15.51，可见均值13.76；0.90 比0.95差。
- Qwen4 4K/16K 12线程：4K decode17.41（8线程同配置约19.8–20.0），16K
  decode16.87；8线程仍优。
- Qwen4 4K `--spec-type ngram-mod`：decode18.16、可见16.68，无收益。
- Qwen4 16K `--warm-stream`（真实warm改用SSE）：Q1仍 `cache_n=0`（全量
  prefill113s），不改变检查点行为；均值12.03，弃用。
- Qwen4 4K cache-ram0 对照：Q1 decode18.35，较默认cache-ram有下降，不能把
  cache-ram0 当作无损性能优化；但它可减少内存占用，后续只在稳定性需要时使用。
- Mistral 自动专家卸载 + `--moe-cache-mib4096 --moe-cache-cpu-share0`：warm
  prompt eval 21.67 tok/s、decode仅6.24 tok/s；运行中空闲RAM跌到0.91 GiB，
  已由人工监控立即终止服务并恢复到26 GiB。该配置对Mistral既慢又危险，不再
  重试。
- Mistral `-cmoe` + 4 GiB cache/share0 在启动加载阶段两次触发内存安全门
  （空闲RAM最低0.31/1.22 GiB，安全门终止），确认这类配置对32GB机器缺页压力
  过大，不盲目重试。

当前状态：**Mistral 15 tok/s与Qwen4 16K 18 tok/s尚未达成**；Qwen4 4K 19.107
是唯一单项达标。下一阶段必须获得约10%的稳定Qwen4 16K解码提升，以及Mistral
从11.7到15的约28%提升；优先考虑自研内核/更优内存布局，而不是继续排列组合
有风险的 llama.cpp 启动参数。
