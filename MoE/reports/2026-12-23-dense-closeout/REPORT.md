# Muse Glimmer 1.5 / Luonnotar 研究收尾报告

> **历史 / 冻结（2026-12-25）：** Muse Glimmer 1.5 已归档到
> `K:\models\Muse Glimmer 1.5`，旧自研 dense 阶段停止；当前活跃目标为
> Inkling-2-mini + 嵌入 XeStrata。本文只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

**归档日期：** 2026-12-23（Asia/Shanghai）  
**归档对象：** Intel Arc A750 8 GB 上的 Muse Glimmer 1.5 30B INT4（Q4_K）  
**结论状态：** 已停止 dense 优化实验；原定严格 16K 可见端到端 **5 tok/s 未达到**。本报告同时给出最终实测、失败边界、公开框架资料对比和转向 MoE 的起点。

> 阅读提示：本报告的每个性能数字都带有模型、硬件、上下文和计时口径。**不要将历史 DFlash / warm-state 数字，或其他框架在不同模型、不同显卡上的公开数字，当成同条件排名。**

## 0. 一页结论

1. **当前可交付的无损方案**是 Luonnotar `0.1.0a0`（旧 `master` 提交 `cfc3247`）：Windows 原生 C++/SYCL 核心 + Python 前端，Q4_K 主权重无损预打包为 LNF1；最终默认 `16k` 预设为 GPU 预算 6500 MiB、`layers` 策略、8 CPU 线程、DFlash 关闭、直接正文通道、全稠密 KV、无 `WARM_STATE`。
2. **最终严格 16K 真实多轮实测**：非流式平均 **2.246 tok/s**、流式平均 **2.247 tok/s**（均按可见正文 token / 完整请求墙钟）；usage token 口径分别为 2.262、2.263 tok/s。三题均 `finish=stop`、无隐藏 reasoning。距离 5 tok/s 目标约差 **2.23 倍**。
3. **最优值不等于默认真实吞吐**：DFlash 在 ctx=512 高确定性重复 prompt 上的历史最好值为 decode **12.31**、端到端 **10.61 tok/s**；64K/128K 固定检索验收为 **10.75 / 10.33 tok/s**，但它们依赖 DFlash 接受率或 warm state + 近似稀疏 attention，不能作为当前默认或严格真实对话的性能声明。
4. **瓶颈是 dense 权重带宽**：主 LNF1 为 14,802,845,696 字节（约 14.80 GB / 13.79 GiB），每 token 的完整前向几乎都要扫过这些权重；最终非流式 decode 约 2.438 usage tok/s，等效约 36 GB/s，而历史诊断测得 CPU 权重读取约 35 GB/s。原定 5 tok/s 需要约 74 GB/s，仅靠小内核调整难以补上约 2 倍缺口。
5. **外部框架对比只使用公开资料**。按用户最终要求，本轮未获取 Muse 原始 GGUF、未下载安装 llama.cpp 或 XeStrata、未用它们跑本机数据。公开资料显示：llama.cpp 已支持 Muse Glimmer；XeStrata 面向 MoE 并有 SSD/RAM/GPU 分层能力，但其官方已验证 GPU 与支持模型目录没有 Muse Glimmer 或 `mistral-5-nano`。跨模型/跨显卡的公开 tok/s 只作背景，**不能计算同条件加速比**。
6. **归档已完成**：Muse Glimmer 主模型 LNF1、DFlash、视觉投影器、启动脚本、构建物、Luonnotar 源码与报告均在 `D:\Dev\Muse Glimmer 1.5`。为方便后续操作，Git 工作仓库已克隆到 `D:\Dev\Luonnotar\Luonnotar` 并检出 `moe-mistral5`；归档目录内不再保留 `.git`。
7. **MoE 后续**：已从 `cfc3247` 创建并推送 `moe-mistral5`（首个提交 `2ea6a9b`），只新增 `MoE/` 研究文档，旧 `master` 未改。下一模型 `mistral-5-nano:95b-a7b-q4_K_M` 由用户下载中，模型层 53,016,190,400 字节（约 49.38 GiB），大于 31.82 GiB 可见 RAM + 8 GB 显存，必须采用无损的 SSD→RAM→GPU 分层；本轮尚无 MoE 加载或速度结果。

![图1：最终严格 16K 结果](charts/fig1_final_16k_strict.png)

*图1：最终严格 16K 三题可见端到端吞吐；[SVG](charts/fig1_final_16k_strict.svg)。*

## 1. 范围、用户决策与交付

本轮延续上一会话已确认的需求：

- **停止旧实验**：不再为 Muse Glimmer dense 继续优化或跑长实验；只完成收尾和归档。
- **归档形式**：把原件移动到 `D:\Dev\Muse Glimmer 1.5`，不做压缩包；生成目录 + SHA-256 清单；旧工作区只保留 MoE/download 目录。
- **归档包含**：Luonnotar 源码、构建物、启动脚本、主模型 LNF1、DFlash 权重（GGUF 与 LNF）、mmproj、原始元数据/许可、最终测量结果、报告与图表。
- **不再下载模型权重**：用户撤回了“重下 Muse 原始 GGUF”的许可；随后也明确取消 llama.cpp/XeStrata 的下载与安装，报告只依据公开数据。
- **报告形式**：中文 Markdown + HTML + PNG/SVG 图表，所有图表有数据源和可复现脚本。
- **MoE 新需求**：沿用 Windows 原生、OpenAI 兼容、文本优先；先 4K/16K；工具调用、视觉、DFlash 暂缓；**保持完整权重/计算语义，不剪枝、不降位、不丢专家**；先做可运行可测速基线，不设硬 tok/s。只针对 `mistral-5-nano:95b-a7b-q4_K_M`。
- **代码归属**：旧仓库不改变 master；在原 Luonnotar 历史基础上新建 `moe-mistral5` 分支持续提交并 push；只新增 MoE 研究目录。为方便操作，经用户确认再克隆工作仓库到 `D:\Dev\Luonnotar\Luonnotar`，归档副本保留源码/构建物/权重但去掉 `.git`。

## 2. 最终环境与模型

| 项目 | 归档时状态 |
| --- | --- |
| CPU | Intel Core i5-12490F，6 核 12 线程，Alder Lake；支持 AVX2/AVX-VNNI，无 AMX |
| GPU | Intel Arc A750，8 GB 级显存，448 计算单元；驱动 32.0.101.9175 |
| 内存 | 31.82 GiB 可见物理内存（曾记录 32 GB DDR4） |
| 系统/工具链 | Windows 11 x64；Python 3.12.4；Intel oneAPI 2026.2.1；Level Zero 1.33.1；MSVC 14.52；Vulkan/oneAPI 可用 |
| 主模型 | Muse Glimmer 1.5 30B INT4，官方 Q4_K GGUF 15,686,273,440 字节（SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`） |
| 权重布局 | GGUF v3：731 个张量（418 Q4_K + 313 F32），27,854,794,240 个权重元素；52 层 dense decoder，hidden 6656，FFN 19968，32 Q / 2 KV heads；39 局部滑动窗口层 + 13 全局 full-attention 层 |
| LNF1 主缓存 | `luonnotar-cache/model-ded20b3bb3e9/weights.lnf`，14,802,845,696 字节；与 Q4_K 逐 block 对应，只做无损重排，不重新量化权重 |
| 辅助权重 | DFlash GGUF 1,883,980,192 字节；DFlash LNF1 1,791,046,656 字节；mmproj GGUF 1,664,293,760 字节 |
| 原 GGUF | 主模型原始 GGUF 已不在归档；保留 `model-*.gguf.meta.json` + LNF1，可无原始 GGUF 启动。mmproj/DFlash 的 GGUF 保留 |

模型官方规格与张量核对记录见旧框架文档 [ENVIRONMENT.md](../../../docs/ENVIRONMENT.md)、[ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)、[BENCHMARKS.md](../../../docs/BENCHMARKS.md)。主模型 LNF1 与原始 Q4_K 的等值验证是过去会话的结论：418 个张量逐 block 检查；首层 `q_proj` 的 codes 与官方 INT4 打包张量前 32 个 code 一致。本轮未重新下载/解码原始 GGUF 做全量复核。

## 3. 当前最高效无损方案

“当前最高效方案”在本报告中指 **在用户最终质量约束下保留完整计算语义、已并入最终默认配置并归档的 Luonnotar 实现**，不表示它已达到 5 tok/s，也不声称最新配置必然快于此前的严格基线（见 §4.3）。

### 3.1 架构与执行路径

1. **LNF1 无损预打包 + mmap**：将 Q4_K 的 4-bit code 与 group-256 scale/bias 重排为连续仿射布局，保留全部原始数值；运行时只读映射 14.8 GB 权重，不让 Python/ggml 再持有第二份副本。
2. **CPU 单 token W4A8 主路径**：`_mm256_dpbusd_epi32` 将无符号 4-bit code 与有符号 INT8 动态量化激活相乘，FP32 累加；单 token 线性层对代码组做 **4 组提前预取**（每次两组 cache line）。最终提交 `cfc3247` 保留该优化；预取 2 组/4 组/8 组中 4 组最好（历史短探针约 0.331 s/token）。
3. **GPU 驻留与计算**：`gpu_policy=layers` 在 6500 MiB 预算内实际驻留 **12 层 + 输出头，约 3.54 GiB**；使用 SYCL/Level Zero GEMV。更大的预算/`rows` 行切分没有带来端到端收益（小行片导致 GPU 效率低，`rows` 结果反而更慢）。
4. **批量 prefill**：T>16 的 prompt 走自研 int8 XMX `joint_matrix` 8×8×32 分块，短批次（T≤16）走 CPU AVX-VNNI 批量 W4A8；不使用 GPU 张量核硬做单 token GEMV，避免同步/拷贝开销。
5. **混合 KV 与注意力**：39 个局部层是 FP16 滑动窗口 ring（window 2048，额外 256 槽防 chunk 覆写）；13 个全局层用 group-32 非对称 INT4 历史。默认全稠密全局 attention 走 GPU SYCL（最近 token 在 FP16 ring，INT4 历史预反量化、split-K/在线 softmax）；benchmark 专用近似稀疏仅在显式环境变量下开启，未参与最终验收。
6. **真实对话默认**：`DFLASH_ENABLED=0`，`draft_tokens=3` 但不加载；直接正文通道（不生成隐藏 reasoning，`LUONNOTAR_NO_DIRECT_CHANNEL=1` 可关），默认 system hint 要求以 Muse Glimmer 身份直答，但最终短探针仍出现身份错认（见 §4.4）。
7. **最小 OpenAI 兼容服务**：`/health`、`/v1/models`、`/v1/chat/completions`（SSE 流式/JSON 非流式）；单请求串行；Windows 原生 launcher、预设 `8k/16k/32k/64k/128k` 和逐请求诊断日志。

### 3.2 最终默认参数

| 参数 | 值 |
| --- | --- |
| 预设 / 上下文 | `16k`，16384 tokens |
| 线程 | 8 |
| GPU 预算 / 策略 | 6500 MiB，`layers` |
| 实际 GPU 驻留 | 加载日志：12 层 + 输出头，3.54 GiB（预算的约 27% 线性字节） |
| DFlash | 关闭，不加载外部 drafter |
| 回答通道 | 直接正文通道，默认 reasoning_effort low，max_tokens 2048 |
| 全局 attention | 全稠密，未启用 benchmark 稀疏；未使用 `WARM_STATE` |
| 主权重 | 主 LNF1 + 元数据 sidecar；原始 GGUF 可缺省 |

服务冷加载日志记录为约 **1.52–2.59 s** 内 `loaded`（只说明权重映射/会话初始化完成，不等于预热）；真正首次 15K 历史 prefill 仍要约 500 秒，见下。

## 4. 最终验收与实测

### 4.1 严格 16K 协议

- 固定真实多轮中文历史：16K fixture 初始 15351 tokens / 145 轮；脚本先发送一条正常 prior turn，让模型实际生成并追加助手回复（不保存自定义 warm state），再依次发送三个固定问题；最终题回答后继续把问题和回答加入历史。
- 三题分别自我介绍、举两个具体使用例子、使用注意事项，要求“直接、完整，约400个汉字”。
- 墙上时间从发送新用户问题前到完整正文（流式为 `[DONE]`）结束；**可见正文 token / 墙钟**是硬指标，`usage.completion_tokens / 墙钟`单列。可见 token 数由 Muse 分词器对最终正文编码（不含 BOS）计算。
- 固定温度 0；使用最终服务默认（不传 `reasoning_effort`/`max_tokens`）；DFlash 关；不使用 `WARM_STATE`；不启用稀疏近似。真实 prior turn 的预热时间不计入最终三题，但完整保留在结果 JSON 的 `warm_wall_s` 中。

### 4.2 最终实测结果（`cfc3247` + 6500 预算 + 预取，2026-12-23 01:39–01:52）

**非流式**（真实 prior turn 506.286 s，已排除）：

| 题 | prompt | reused | prefill s | TTFT s | decode s | wall s | 可见 token | usage token | 可见 tok/s | 字数 | finish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q1 自我介绍 | 15404 | 15361 | 4.862 | 4.864 | 48.316 | 53.242 | 119 | 120 | 2.235 | 219 | stop |
| Q2 擅长什么 | 15555 | 15524 | 4.153 | 4.156 | 67.940 | 72.183 | 162 | 163 | 2.244 | 262 | stop |
| Q3 使用注意 | 15750 | 15718 | 4.396 | 4.399 | 60.583 | 65.054 | 147 | 148 | 2.260 | 246 | stop |
| **平均 / 合计** | — | — | — | — | — | **190.478** | **428** | **431** | **2.246355** | — | 3×stop |

**流式**（真实 prior turn 513.977 s，已排除）：

| 题 | prompt | reused | prefill s | 首个正文字符 s | decode s | wall s | 可见 token | usage token | 可见 tok/s | 字数 | finish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q1 自我介绍 | 15404 | 15361 | 4.950 | 4.982 | 47.559 | 52.588 | 119 | 120 | 2.263 | 219 | stop |
| Q2 擅长什么 | 15555 | 15524 | 4.158 | 4.190 | 67.118 | 71.373 | 162 | 163 | 2.270 | 262 | stop |
| Q3 使用注意 | 15750 | 15718 | 4.373 | 4.425 | 62.108 | 66.595 | 147 | 148 | 2.207 | 246 | stop |
| **平均 / 合计** | — | — | — | — | — | **190.555** | **428** | **431** | **2.246677** | — | 3×stop |

- 流式与非流式几乎一致：平均 **2.2467 vs 2.2464**。流式首字节出现在发问后约 **4.19–4.98 s**，差值来自 prefill/同步；之后的 decode 速度约 0.40 s/token。
- usage 口径的平均端到端吞吐为 **2.2624（非流式）/ 2.2627（流式）**；431 usage tokens / 总 decode 176.84 s = **2.438 decode tok/s**（不含 prefill）。可见 token 略少于 usage token（428 vs 431）。
- 三题 reasoning tokens 估计均为 0；无隐藏长思考拖慢正文。三题都自然停止，不是长度截断。
- 原定硬目标 **5.0 tok/s** 未达：约 **5 / 2.246 = 2.23 倍**差距。流式平均略高 0.0003 tok/s，无实际差别。

原始结果：[非流式 JSON](data/final-16k-nonstream.json)、[流式 JSON](data/final-16k-stream.json)。

### 4.3 与此前严格基线比较：不能宣称最终配置更快

| 严格 16K 场景 | 此前基线（3072 预算、优化前） | 最终默认（6500 + CPU 预取4） |
| --- | ---: | ---: |
| 非流式平均可见 tok/s | 2.259 | **2.246** |
| 流式平均可见 tok/s | 2.315 | **2.247** |
| Q1/Q2/Q3 可见 token（非流式） | 165 / 162 / 165 | 119 / 162 / 147 |

- 最终均值比此前严格基线略低（非流式约 −0.6%，流式约 −2.9%）；但两轮生成的可见 token 数和文本不同，不能把差值直接归因于配置。
- 小探针中 CPU 4 组预取曾把单 token 解码从约 0.346 改善到约 0.331 s/token；最终严格测试的 decode 速度约 2.438 usage tok/s（0.410 s/token），由于负载/输出长度/后端路径不同，不能与短探针直接混算。
- 因而更准确的说法是：**最终默认的严格 16K 可见端到端约 2.25 tok/s，与旧基线持平或略低，没有达到 5**。归档它是因为它是最后验证的完整无损配置，不是因为它显著超越旧基线。

### 4.4 质量与结果保存的缺口

- 最终严格三题正文长度为 **219 / 262 / 246 字符**，均短于“约400个汉字”的要求；Q1、Q3 少于此前 rubric 的约 256–400 字符范围。虽然 `finish=stop` 且无重复截断，**不能据此宣称三题都通过人工质量 rubric**；最终运行没有做独立人工评分。
- 最终服务日志关闭了正文记录（`LUONNOTAR_LOG_CONTENT` 未开），结果 JSON 只保留 token/长度/时间摘要，**未保存三题完整正文**；因此无法在归档后重新核验最终三题的事实准确性和身份说法。
- 同一默认配置的最终冷启动短请求“介绍一下你自己”已保存正文。它用 89.16 s 生成 327 个字符 / 206 可见 token（usage 207），速度 **2.311 可见 tok/s / 2.322 usage tok/s**；但正文错误声称“我是 Muse Glimmer，由 **Anthropic** 训练和研发”。这是明确的事实错误，说明 **速度数字不能替代质量验收**。该错误不是上下文长度导致：它来自空历史的最终预设请求。
- 因此本轮最严谨的结论是：**工程上已归档当前最完整的无损运行时与结果；性能目标未达，最终质量也未完全验收通过。**

### 4.5 8K 与短请求（最终默认之外）

| 场景 | 条件 | 结果 | 使用限制 |
| --- | --- | --- | --- |
| 短“介绍一下你自己” | 16K 预设、空历史、冷 prefill、DFlash关/直接正文，最终默认；wall 89.158 s，prefill 8.441 s，decode 80.130 s，TTFT 8.444 s，prompt201，usage207 | 206 可见 token，**2.311 tok/s**；2.322 usage tok/s；327 字符 | 有上述身份错认；短请求不设硬目标；不能代表严格 16K 多轮 |
| 8K 严格非流式 | ctx8192，旧默认（3072 预算、较早 GEMV，无最终 6500/预取），DFlash关/直接/全稠密/无 WARM_STATE；prior 222.093 s 不计 | Q1–Q3 wall 69.85 / 96.04 / 71.18 s，可见 170 / 236 / 172，**平均 2.436 tok/s**；usage 2.449 tok/s；正文 299 / 383 / 288 字符 | 只报告，无硬目标；**8K 流式未跑，最终6500配置未重跑8K**；不能当作最终默认8K数据 |

8K 原始结果：[baseline-8k-nonstream.json](data/baseline-8k-nonstream.json)；短请求原始结果：[final-16k-short.json](data/final-16k-short.json) 与服务日志 [final-16k-short-server.log](data/final-16k-short-server.log)。

### 4.6 历史高性能数字的正确读法

下表是“曾经测得多快”，不是最终默认下一般真实对话的成绩。图2把它们放在同一视觉尺度上，是为了显示**协议差异**，不是为了排名。

| 场景 | 条件 | 结果 | 为什么不能当默认性能 |
| --- | --- | ---: | --- |
| 高确定性重复 prompt（`ha ha…`，11 prompt tokens，128 outputs） | ctx512，DFlash 自适应 K，历史验收 | decode 12.31 / **端到端 10.61 tok/s**（wall12.06 s） | 续写高度重复，草稿接受率接近上限；DFlash 已被用户改为默认关闭 |
| 事实型短 raw 续写（48 outputs） | ctx512，DFlash 自适应，历史 | decode约6.3 / 端到端约5.8 tok/s | 依赖草稿接受率；不是严格多轮/服务默认 |
| 64K 固定检索 | warm_full + 近似稀疏检索 + DFlash K15 + logits 状态 | HTTP wall 11.911 s / **10.75 tok/s**（128 tokens 正确命中） | 预热约 3127.6 s 被排除；近似 sparse 且默认关闭；仅固定 needle 验证，不是通用长文无损 |
| 128K 固定检索 | 64K 前缀扩展 warm state + 相同近似协议 | wall 12.391 s / **10.33 tok/s**（128 tokens 正确命中） | 预热总计约 8370.7 s 被排除；依赖 warm state + 近似稀疏；不等价于严格真实对话 |
| 32K 旧严格多轮 Q1（加入直答提示前） | 真实 prior turn 1076.5 s，DFlash K3/旧默认 | Q1 wall196.81 s，212 可见 token →1.08 tok/s | 早期基线，低且已非最终默认 |

![图2：协议差异与历史数字](charts/fig2_workload_protocol_landscape.png)

*图2：不同测量协议的吞吐差异；[SVG](charts/fig2_workload_protocol_landscape.svg)，数据 [fig2_workloads.csv](data/fig2_workloads.csv)。*

## 5. 为什么 dense 在这里接近上限

### 5.1 定量解释

- Q4_K 主模型全部 418 个量化张量 + F32 参数打包后 **14.803 GB**，而 GPU 实际可用仅约 6.5 GiB 预算，最终只有 3.54 GiB 驻留 VRAM（12/52 层 + 输出头）。其余层每个 token 都从系统 RAM（经 CPU 或 PCIe）读取。
- 最终非流式 431 usage tokens 对应 decode 总时长 176.839 s，即 **2.438 decode tok/s**。按每个 token 扫过一遍主 LNF1 作数量级估算：14.803 GB × 2.438 s⁻¹ ≈ **36.1 GB/s**。
- 历史剖析显示 CPU 批量 W4A8 GEMM 约 0.40 s/块，每块读取约 15 GB 权重，得到约 **35 GB/s**，接近该双通道 DDR4 平台的实际带宽；GPU attention 约 0.05 s/块，其他约 0.03–0.05 s。
- 原定 5 tok/s 需要约 **74 GB/s** 等效主权重带宽；在不改变语义、不缩短权重读取量的前提下，CPU 内存带宽和 8 GB 显存容量共同封住了上限。靠融合/重排能省同步与少量流量，但省不掉每 token 的权重字节。

![图3：dense 权重带宽上限量级](charts/fig3_dense_bandwidth_gap.png)

*图3：由最终结果推导的权重带宽缺口；[SVG](charts/fig3_dense_bandwidth_gap.svg)，数据 [fig3_bandwidth.csv](data/fig3_bandwidth.csv)。此图为量级推导，不是新增实测。*

### 5.2 已试方向与边界（只保留无损手段）

- **GPU 多驻留层**：把预算从 3072 增到 6500 MiB，实际驻留 12 层 + 输出头；单 token 路径主要仍受 CPU 权重带宽限制，真实 16K 严格结果没有显著提高。`rows` 行切分在 1800–6500 MiB 测试中约 0.42–0.45 s/token，慢于 `layers` 约 0.331 s/token。
- **强制 GPU XMX 批量验证**：36.4 s → 48.8 s（更慢），已撤回；BF16/FP16 XMX 验证路径也慢于 CPU 批量，默认关闭。
- **CPU 预取 4 组**：短单 token 探针约 0.346 → 0.331 s/token；8 组更慢（约 0.344），2 组约 0.332；仅此保留，最终严格 16K 均值与旧基线持平。
- **GPU GEMV 归约优化**：每有权重组内累加、组循环后只做一次子组归约，短探针约 3–7%；进一步合并加载（wall 40.28 s）和两行复用（39.27 s）反而略慢，已撤回。
- **DFlash 外部投机**：在高确定性重复文本上接受率很高；在自然长文/真实对话上草稿接受经常 0–2/3，额外 drafter 开销与验证路径没有把严格 e2e 目标拉近，因此默认关闭。保留权重/代码供 A/B。
- **长上下文 warm state + 近似稀疏**：只适用于固定检索 fixture 的特定验收，不能当全稠密通用质量，也不能替换严格 16K 的真实历史测量。
- **降质近似（已禁）**：FFN 宽度75%剪枝虽能短问题连贯，但严格16K第1题979 tokens截断且下一题溢出16416>16384；62.5%阈值出现重复标题；跳层/跳FFN/动态组/低比特位掩码出现乱码或重复。按用户决策，所有质量降级开关、脚本与派生缓存均已从源码删除，主权重/DFlash/mmproj 未动；负结果只留在 [RESEARCH_NOTES.md](../../../docs/RESEARCH_NOTES.md)。

## 6. 与 llama.cpp、XeStrata 的公开资料对比

### 6.1 证据等级与限制

按用户最终决定，本轮**没有下载任何用于对比的模型权重，没有安装或运行 llama.cpp / XeStrata**。这意味着：

- 没有同机、同模型、同量化、同上下文、同提示集的实测；
- 不计算“某框架快几倍/慢几倍”的结论；下面的数值只说明公开声明的存在和量级；
- 公开资料也未必同日期：llama.cpp 使用 2026-12-23 查看的仓库/PR；XeStrata 使用最新发行说明 `xe0.2.23-4`（2026-12-20）；上游 Strata 使用 `v0.2.10`（2026-11-02）。源码页面会在之后变化。

所有引用快照位于 [report/sources](sources/)，来源 URL 与校验见 [sources/SOURCES.md](sources/SOURCES.md)。

### 6.2 功能与定位对比

| 维度 | Luonnotar `0.1.0a0`（本归档） | llama.cpp（公开仓库/文档） | XeStrata `xe0.2.23-4`（公开文档） |
| --- | --- | --- | --- |
| 定位 | 为 A750 + Muse Glimmer 30B dense 特化的 Windows 原生运行时 | 通用 LLM/MLLM C/C++ 推理库与工具集，面向广泛硬件 | 一体化本地 AI 平台，以大型 MoE 的消费级单机运行为核心卖点 |
| 许可 | Apache-2.0（源码；模型权重另受许可约束） | MIT | 主项目 LGPL-3.0-or-later；上游 Strata/ggml 等保留 MIT 等许可 |
| 硬件 | 仅验证 Windows + Arc A750 8GB + i5-12490F；无 CUDA/ROCm/Linux | 多平台；后端含 CPU、Metal、SYCL、CUDA、HIP、Vulkan、OpenCL、OpenVINO 等，可多后端并用 | Intel Arc A/B、AMD RDNA2+、NVIDIA Pascal+；Linux/Windows x64；推荐 12GB+ VRAM（少些也能跑） |
| 模型支持 | 只支持 Muse Glimmer 1.5 + 对应 mmproj/DFlash | 通用多架构；公开 PR #26841 已合并加入 Muse Glimmer 支持（2026-08-10），#35153 又加入其 1.5 视觉/视频转换支持（2026-12-18 合并） | 官方目录以 Qwen3.8-Flash-Next、Qwen3.8-27B、Qwen4-35B-A3B 等为主；允许 `--gguf` 本地模型，但支持目录中**没有 Muse Glimmer 1.5 或 mistral-5-nano**；不保证任意架构 GGUF |
| 权重/内存策略 | 主 LNF1 无损重排 + mmap；GPU 6500 MiB 内整层驻留 12 层 + 输出；CPU AVX-VNNI W4A8；无专家（dense） | GGUF + ggml 量化/反量化；按后端卸载层/张量、FlashAttention、KV cache 量化/多 GPU | 显存放 attention、dense 层与热专家；RAM/CPU 放其余专家；SSD 只读所需 embedding 行；`--mmap-experts`/`--low-ram` 低内存专家流式与预取；自适应专家缓存 |
| 投机/缓存 | DFlash-2 可选（最终默认关闭）；前缀复用/KV 快照；真实默认全稠密 | 投机解码支持（含 draft 模型）；并行解码、连续批处理、前缀等由 server 参数控制 | MTP、DFlash2、DSpark；压缩 KV、前缀/对话缓存、专家缓存；部分低内存路径启用路由尾部跳过等有损策略，**不可直接照搬**（我们禁止丢专家） |
| 服务/API | 最小 OpenAI Chat Completions（流式/非流式）、health/models；**单请求串行** | `llama-server`：OpenAI Chat/Responses/Embeddings、Anthropic Messages、并行多用户、连续批处理、监控、结构化 JSON、工具调用、多模态等 | OpenAI Chat/Responses、Anthropic Messages、v1/models、metrics、工具调用、结构化 JSON、图像/视频/翻译/LoRA 等；web UI/多标签 |
| 对下阶段价值 | 已有 Windows/Intel 内核与层流式经验，但 dense 没有专家路由；MoE 需新增完整的专家调度路径 | 可作为通用引擎参考/潜在对手；其 Windows SYCL 构建与多模型生态成熟；本轮不安装、不实跑 | 专家分层、低 RAM mmap 预取、缓存策略是直接可借鉴的公开设计；许可证 LGPL 与支持模型范围是采用前必须审查的限制 |

### 6.3 公开性能资料（不得作同条件倍数）

| 来源（查看日期） | 框架/版本 | 硬件 | 模型/量化 | 公开协议/口径 | 公开数值 | 主要不可比因素 |
| --- | --- | --- | --- | --- | ---: | --- |
| 本归档实测（2026-12-23） | Luonnotar `cfc3247` | Arc A750 8GB / i5-12490F / 31.82GiB RAM | Muse Glimmer 1.5 30B Q4_K | 严格16K真实多轮，流式/非流式，可见正文 e2e | **2.246 / 2.247 tok/s** | 本行唯一为本机本模型实测；不是外部框架结果 |
| llama.cpp PR #34832（开放，未合并；2026-12-15） | SYCL DPAS decode FA 候选 `base 4530d1c83` → PR | Arc Pro B60 24GB / Ryzen 5 5600 / Ubuntu 26.04 / oneAPI DPC++ 2025.3.3 | 表：Muse-Glimmer 30B Q4_K - Medium 17.86GiB / 27.85B；PR 文字称 MoE，命令又写 UD-Q5_K_M，互相矛盾 | `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 8192 -r 2`，decode tg128 | **20.81 → 21.08 tok/s**（d32768：19.91→20.54） | 非官方发布、未合并；24GB 卡与 A750 不同；decode 基线与 e2e 不同；PR 的模型标签/名称有内在矛盾，不能拿 20.81 当官方 Muse 基准 |
| XeStrata `xe0.2.23-4` 官方发行说明（2026-12-20） | XeStrata `xe0.2.23-4` vs 上游 Strata `v0.2.35`（Linux） | Intel Arc Pro B70 32GB（上游为 SYCL AOT `bmg-g31`；该段未重述 Linux 发行版） | `generate` 表：IQ3_XXS（发行说明该段未重述模型；README 主模型为 Qwen3.8-Flash-Next 125B MoE） | `generate` 1K/4K/32K/262K prompt，写 256 tokens，temperature0；报 prefill/decode | 32K：prefill **3,399**、decode **100.3**；1K decode100.0、4K95.2、262K93.5 | 32GB 卡、125B级 MoE、IQ3_XXS 量化与 8GB A750 的15GB级 dense 完全不同；官方自报 |
| XeStrata `xe0.2.23-4` 官方发行说明 | XeStrata vs upstream v0.2.35 | Arc Pro B70 32GB | IQ3_XXS（同上表） | `serve` 32K 对话，temperature0.7；decode | XeStrata **86.1** vs 上游 **65.9** tok/s（首 prefill 3483 vs 1743） | 同上；且 `serve` 是服务端自报、temp0.7 各写各文本 |
| XeStrata `xe0.2.23-4` 官方发行说明 | XeStrata `xe0.2.23-4`（仅自身） | Arc Pro B70 32GB | **Qwen4-35B-A3B MIX2，mix-m**（表明确写明模型） | 1K/4K/32K/262K prompt，temperature0；decode | 32K decode **145.2**、prefill **8,020**；1K decode154.0/prefill3847 | 不同模型（35B-A3B 小 MoE）、32GB 卡、专有 MIX2 量化；不能外推到 Mistral-5-Nano |
| 上游 Strata `v0.2.10` 官方发行说明（2026-11-02）；**不是 XeStrata** | Niko1221/Strata（XeStrata 的前身/上游；后续被 XeStrata 集成） | 真实 Intel Arc A750 8GB（其余 CPU/RAM 配置在摘录未列） | Qwen3.8 / IQ3_S，128K context，DFlash2 | 4 种 128K 启动组合；生成 tokens/s | **12.7–14.8 tok/s**（DFlash2 解码范围；官方同时称 A750 上 DFlash2 比 MTP 慢2.6%） | 不同项目不是 XeStrata；不同模型（125B MoE/低比特量化和专用 drafter）；其余硬件不明确；不是同条件 |

**如何解释这些数字：**

- 对 **Muse-Glimmer 30B**，公开可找到的 llama.cpp SYCL 高性能数字出现在一个**开放且未合并**、使用 24GB Arc Pro B60 的 PR 中，约 20.8 tok/s decode@8K。它确实说明 llama.cpp 生态在同模型类上有强得多的潜在吞吐量级，但**不能**用它除以 Luonnotar 的 A750 严格 e2e 2.246 得出“快 9 倍”的结论：GPU、显存容量、上下文、输出测量口径、权重标签都不一致。
- 对 **XeStrata**，最直接可用的官方数字来自 32GB Arc Pro B70 上的其他 MoE 模型（主表默认模型 IQ3_XXS，以及明确点名的 Qwen4-35B-A3B），而非 A750、Muse 或 Mistral 5；XeStrata README 也把 B70/A380 等列为已验证 GPU，未列 A750。官方发布说明没有 Muse Glimmer 支持或性能的声明，模型目录也无该模型。
- **上游 Strata v0.2.10 的真实 A750 8GB 结果 12.7–14.8 tok/s** 是更有参考价值的硬件级证据：在 A750 上，换用 MoE 模型、分层专家/系统内存、压缩 KV 和投机解码后，吞吐量可以高于本 dense 方案的 2.25 tok/s。这解释了为什么继续堆 dense 内核不划算，也是转向 MoE 的合理动机；但它不是 XeStrata 的成绩，也不是 `mistral-5-nano` 的成绩。
- 我们在本机没有实测外部框架，也没有为它们下载模型，所以**没有能力对 llama.cpp/XeStrata 在本机 A750+Mistral-5 上的实际性能、正确性或兼容性下结论**。

![图4：公开框架性能点尺度](charts/fig4_public_cross_framework.png)

*图4：公开报告值的尺度对照（对数横轴，刻意不排名）；[SVG](charts/fig4_public_cross_framework.svg)，原始表 [fig4_public_reports.csv](data/fig4_public_reports.csv)。阅读时必须连同模型/显卡/口径标签一起看。*

### 6.4 对 MoE 框架选型的意义

- **能力差距不在 API 数量，而在内存/计算分层的成熟度**：XeStrata 的公开设计（专家缓存、SSD 行读取、低 RAM 预取、压缩 KV、多级调度）正对 95B-A7B Q4_K_M 在 32GB RAM + 8GB VRAM 上不能全驻留的痛点。
- **不能直接借鉴其有损路径**：例如部分低内存模式公开说明会跳过路由尾部专家/改变输出；本阶段用户明确禁止丢专家/剪枝/降位。我们只能采用其无损思想：按需读取、预取、驻留/缓存、合并 I/O、调度与并行。
- **llama.cpp 的 SYCL 优化经验（减少同步/拷贝、DPAS 布局、不同缓存策略）值得参考**，但本机已有 Luonnotar 自己的 Intel SYCL 经验；是否直接采用 llama.cpp 作为 MoE 后端在本轮没有验证且不在本轮授权范围内（也未安装）。
- **XeStrata 的 LGPL-3.0 组合许可**与 llama.cpp 的 MIT 不同；未来若考虑代码级复用，需先做许可证与源码边界评估。本报告只做公开资料比较，未复制其代码。

## 7. 归档内容、仓库与可运行性

归档根目录：`D:\Dev\Muse Glimmer 1.5`

| 路径 | 内容 |
| --- | --- |
| `Luonnotar/` | 最终源码/文档/构建物/测试的归档副本；**已移除 `.git`**；`core/build/bin/luonnotar_core.dll` 等保留 |
| `luonnotar-cache/model-ded20b3bb3e9/weights.lnf` | 主模型 LNF1 权重 14,802,845,696 字节 |
| `luonnotar-cache/dflash-f60ab6dee108/weights.lnf` | DFlash LNF1 权重 1,791,046,656 字节 |
| `dflash-f60ab6dee108.gguf*`、`mmproj-7b7ccaf0d057.gguf*` | DFlash / 视觉投影器及元数据 sidecar |
| `model-ded20b3bb3e9.gguf.meta.json` | 主模型元数据 sidecar（无原始 15.7GB GGUF，可 GGUF-less warm start） |
| `start_*.bat`、`server.conf` | 根目录快捷启动器与最小服务配置（相对路径） |
| `report/` | 本报告 MD/HTML、4 组 PNG+SVG 图表、原始 JSON/CSV、公开资料快照、图表生成脚本 |
| `SHA256SUMS.txt` | 归档关键文件的 SHA-256 校验清单 |
| `README_ARCHIVE.md` | 归档使用说明、路径/验证/限制 |

### 7.1 Git 工作仓库

按用户要求，Git 元数据迁移到：

```text
D:\Dev\Luonnotar\Luonnotar
  branch: moe-mistral5
  HEAD:   2ea6a9bce3fbdec2810a0da74c7212ad256d5a47904e411ddde93c3f64bcd709
  base:   cfc32479ae1afba58e146894b5db00030cf2c5ec761810b62bddc01da0d8695a
  origin: https://github.com/hamfreebird/Luonnotar.git
```

`moe-mistral5` 已推送并在远端存在；`master` 仍为 `cfc3247`，没有新增提交。分支只增加了 `MoE/` 的需求、计划、基准约定与模型清单。旧归档目录中这两个最终结果 JSON 在归档副本里是未跟踪文件（原本即未提交），它们随归档文件保留，不改变 master。

### 7.2 如何启动归档

在归档根目录运行（需要现有 Python 环境及已构建 DLL；当前机器已具备；`start_16k.bat` 会调用根目录 `start_server.bat`，后者进入 `Luonnotar` 并用 Python 运行 `launch_server.py`）：

```powershell
cd /d "D:\Dev\Muse Glimmer 1.5"
.\start_16k.bat
# 默认 http://127.0.0.1:8089/v1；本次最终测试可用 --port 18085 覆盖
```

归档时所有旧 Luonnotar 服务/实验进程均已停止（8089/18085 无监听）。归档中的旧 README 仍指向被移动前的工作区路径（为保持旧仓库内容不变未修改）；以 `README_ARCHIVE.md` 和本报告为准。归档 `.git` 已删除，因此旧仓库历史仅在 `D:\Dev\Luonnotar\Luonnotar\.git` 与远端保留。

## 8. MoE 下一阶段：起点与计划

### 8.1 已确认决策（不再重新设计）

- 模型：`mistral-5-nano:95b-a7b-q4_K_M`；用户下载；不下载其他模型或新模型副本。
- 目标：Windows 原生、文本 CLI + 本机 OpenAI 兼容流式服务、可复现基准；先4K/16K；工具/视觉/DFlash暂缓；先求正确可运行，不设硬 tok/s。
- 质量：完整权重、完整路由与计算语义；禁止剪枝、降位、丢专家；只做无损缓存/预取/融合/调度/并行。
- 代码：原 `master` 不动，`moe-mistral5` 分支持续 commit/push；以 `D:\Dev\Luonnotar\Luonnotar` 为工作仓库。

### 8.2 资源事实与风险

- Ollama registry manifest（公开元数据）显示模型层大小 **53,016,190,400 字节 = 49.38 GiB**，Q4_K_M 为标签描述，95B 总参/7B 激活是标签信息；实际架构参数、层数/专家数/张量类型须下载完成后从 GGUF 头只读解析，不能从标签臆测。
- 本机 31.82 GiB RAM + 8GB VRAM 小于 49.38 GiB 模型层，不含 KV cache/激活/工作缓冲/OS；因此“全部放 RAM 或 VRAM”在物理上不可行。需要从 NVMe 按需读取冷专家/权重，并把 I/O、预取与计算重叠。
- XeStrata 的公开低 RAM 模式证明了 SSD/mmap 专家流式可工作，但它的硬件/模型/LGPL 与有损选项不能直接套用；数值正确性与速度仍需在本机、本模型实测。
- 第一里程碑可先做只读模型审计与单机基线；不要在权重未齐时编造加载结果或性能。

### 8.3 已在分支提交的起点

`MoE/` 目前包含：

- [MoE/README.md](../../README.md)（工作仓库中的 MoE 目录）：模型清单、目标、状态；
- `docs/REQUIREMENTS.md`、`docs/PLAN.md`、`docs/BENCHMARK_PROTOCOL.md`、`docs/model-manifest.json`。

提交：`2ea6a9b docs: start MoE research branch for mistral-5-nano`；已 push 到 `origin/moe-mistral5`。截至报告定稿，**尚无 MoE 实现或速度结果**；模型下载进程保持运行，未触碰。

## 9. 局限、可复现性与证据缺口

1. **测量次数**：最终16K 流式/非流式各一次三题序列，没有多轮重复/置信区间；单次输出长度变化影响均值。结论是“在这台共享桌面上的可用基线”，不是稳定性能保证。
2. **最终正文未保存**：`content logging` 为关，最终三题只有统计；无法复核完整回答质量。短请求保存了正文并出现身份错认，提醒不要忽略质量风险。
3. **8K/短请求不是最终硬验收**：8K 旧默认、无流式、未在6500配置重跑；短请求为冷启动、单次。
4. **历史高值不等价**：DFlash 12.31/10.61 只在重复高确定性 prompt；64K/128K 10.75/10.33 依赖 warm state、近似 sparse、固定 fixture；报告中均明确标注，未作为最终严格成绩。
5. **外部对比非同机**：无模型下载和框架安装；数据来自公开文档/PR，甚至同一个 PR 对模型名称/量化有矛盾。无法给 llama.cpp/XeStrata 的本机可用性、正确性、性能或与 Luonnotar 的加速比背书。
6. **主权重未重新哈希比对官方 GGUF**：本轮只保留已有 LNF1 及其历史验证记录；归档 SHA-256 校验确认归档内文件一致性和传输完整性，不等同于重新证明模型生成质量。
7. **MoE 尚在起点**：下载可能需较长时间；本轮不等待完成、不自行下载。

### 复现图表与数据

归档目录内即可复现（只需 Python + matplotlib + 中文字体；不访问网络/不加载权重）：

```powershell
cd "D:\Dev\Muse Glimmer 1.5\report"
python generate_charts.py
```

输出在 `report/charts/`（4 组 PNG/SVG）与 `report/data/`（CSV + 原始 JSON）。最终 16K 结果来源是归档仓库内的 `results-16k-*-final6500.json`（report/data 已复制快照）；短请求原始结果来自最终验收临时输出并在报告中保留副本。

## 10. 参考来源

**本归档/本机数据**

- [Benchmarks（旧框架文档）](../../../docs/BENCHMARKS.md)、[Architecture](../../../docs/ARCHITECTURE.md)、[Limitations](../../../docs/LIMITATIONS.md)、[Research notes](../../../docs/RESEARCH_NOTES.md)
- 最终结果：[16K 非流式](data/final-16k-nonstream.json)、[16K 流式](data/final-16k-stream.json)、[8K](data/baseline-8k-nonstream.json)、[短请求](data/final-16k-short.json)
- 仓库：[Luonnotar GitHub](https://github.com/hamfreebird/Luonnotar)

**公开框架/模型资料（2026-12-23 查看与存档）**

- [llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md)、[server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)、[build backends](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)、[SYCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [llama.cpp PR #26841: Muse Glimmer Support](https://github.com/ggml-org/llama.cpp/pull/26841)（merged 2026-08-10）；[PR #35153: Muse Glimmer 1.5 vision/video](https://github.com/ggml-org/llama.cpp/pull/35153)（merged 2026-12-18）
- [llama.cpp PR #34832: SYCL DPAS decode FA](https://github.com/ggml-org/llama.cpp/pull/34832)（open，公开 benchmark 表，存在模型标签矛盾）
- [XeStrata README](https://github.com/MistVVK/XeStrata/blob/main/README.md)、[BENCH](https://github.com/MistVVK/XeStrata/blob/main/docs/BENCH.md)、[MODELS](https://github.com/MistVVK/XeStrata/blob/main/docs/MODELS.md)、[DETAILS](https://github.com/MistVVK/XeStrata/blob/main/docs/DETAILS.md)
- [XeStrata release xe0.2.23-4](https://github.com/MistVVK/XeStrata/releases/tag/xe0.2.23-4)（2026-12-20，官方公开性能表）
- [Niko1221/Strata release v0.2.10](https://github.com/Niko1221/Strata/releases/tag/v0.2.10)（2026-11-02，上游项目，真实 Arc A750 8GB 声明；**不是 XeStrata**）
- [Muse Glimmer 1.5 30B INT4 Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)（模型来源与许可；本轮未重下权重）
- Ollama registry 公开 manifest：`https://registry.ollama.ai/v2/library/mistral-5-nano/manifests/95b-a7b-q4_K_M`

报告生成日期：2026-12-23；所有公开说法以随附 `report/sources/` 快照为准。
