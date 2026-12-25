# 基准与数值校验

> **历史文档（2026-12-25 起冻结）：** 以下数字是旧自研 Muse Glimmer/Qwen4 阶段的
> 测量，不是当前四模型或 Inkling-2-mini 的性能结果。当前方向见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

本文记录 Luonnotar `0.1.0a0` 的可复现基准环境、结果和数值验证方法。性能数字是特定机器/workload 的实测，不是通用保证。共享主机上的其他 CPU 负载、显存占用、驱动与预热状态都会改变结果。

## 1. 测试环境

- GPU：Intel Arc A750（8 GB，448 计算单元），驱动/oneAPI 版本见 [ENVIRONMENT.md](ENVIRONMENT.md)；
- CPU：Intel Core i5-12490F（6C12T），AVX-VNNI；RAM 32 GB；Windows 11 x64；
- 模型：Muse Glimmer 1.5 30B INT4（Q4_K）主模型，LNF1 缓存 14,802,845,696 字节；
- 除非另注，均启用 GPU 后端（`gpu_policy=layers`，测试预算 `3072 MiB`，实际驻留层数由预算决定），CPU 线程为 8，`temperature=0`，流式/非流式不影响计时口径；
- DFlash 使用同目录 `dflash-f60ab6dee108.gguf`（`FastDFlashDraft`，默认自动启用并预热）；除另有说明，草稿数基线为7并启用自适应 K。

## 2. 验收基准（当前版本）

Workload：

- prompt：`ha ha ha ha ha ha ha ha ha ha`（11 prompt tokens，BOS 计入）；
- context size：512；
- 输出：128 tokens；
- 默认自动 DFlash，自适应 K（基线7，连续全接受升至15）；
- 计时为预加载完成后的单次 `generate` wall 时间；`decode_seconds` 不含 prefill。

| 运行 | wall | prefill | decode | decode tok/s | 端到端 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 最终验收运行 | 12.06 s | 1.64 s | 10.40 s | **12.31** | **10.61** |
| 之前的自适应运行 | 12.62 s | 1.60 s | 11.00 s | 11.64 | 10.14 |

两次运行均完成 128 tokens，`finish_reason=length`；输出是重复的 `ha` 续写。该重复、高确定性 prompt 的 DFlash 接受率接近上限，**不代表一般文本或长上下文**。

### 固定 K 的参考扫描（同一 workload、禁用自适应的对照构建）

| 配置 | wall | decode | decode tok/s | 端到端 tok/s |
| --- | ---: | ---: | ---: | ---: |
| K=7 | 16.09 s | 14.48 s | 8.84 | 7.95 |
| K=10 | 14.34 s | 12.68 s | 10.09 | 8.93 |
| K=12 | 12.02 s | 10.53 s | 12.16 | 10.65 |
| K=15 | 11.73 s | 9.83 s | 13.02 | 10.91 |

重复文本上更长草稿能提高接受 token 数；自适应 K 在一般文本上会回到较低基线，避免盲目增大草稿。表中固定 K 数据来自对照构建，单独列出用于解释参数选择，不并入当前版本的验收数字。

## 3. 一般文本 prompt（对照）

模型默认配置（DFlash 自适应 K），ctx=512，raw prompt：

`The capital of France is Paris. The capital of Germany is`

| 输出 tokens | decode tok/s | 端到端 tok/s | 备注 |
| ---: | ---: | ---: | --- |
| 48（自适应） | 约 6.3 | 约 5.8 | 最终版本测量，含预填充后的端到端 |
| 48（固定 K=7 早期热态运行） | 约 7.1 | 约 6.4 | 不同主机状态下曾测；反映波动范围 |

DFlash 草稿对该事实型续写的接受长度低于重复 prompt；一般 prompt 的性能与输出内容强相关，不能从高确定性 prompt 的 12.31/10.61 外推。

## 3.1 长上下文固定多轮历史验收（64K 已测）

验收协议：固定种子合成的多轮 user/assistant 历史，最后提问并在末尾预填 assistant 编号列表前缀（`continue_final_message`）；先用 `max_tokens=0` 的多轮增量请求和最后一次完整 prompt 预热，保存 KV、DFlash 目标特征 ring 与 prompt-end logits；最终轮在同一 prompt 上生成128 tokens，计时只含最终请求墙钟，不含预热/状态加载。

- **64K fixture**：prompt 65408 tokens，85轮历史，context65536，输出128，检索编号 `742619`。
- 预热阶段（未计入最终 e2e）：

| 阶段 | messages | wall s | prefill s | reused |
|---|---:|---:|---:|---:|
| warm_partial1 | 44 | 583.73 | 581.45 | 0 |
| warm_partial2 | 86 | 726.45 | 722.29 | 17076 |
| warm_partial3 | 128 | 848.07 | 843.63 | 33376 |
| warm_full | 173 | 969.34 | 964.78 | 49456 |

总预热约3127.6 s；`warm_full` 后 `n_past=65408`。

- **最终轮（从 warm state 恢复，K=15，贪心）**：
  - in-process（sparse tail1024/window32）：completion=128，reused=65408，新增prefill=0，wall=12.415s，decode=10.33、e2e=10.31 tok/s。
  - **实际 `start_server.bat` + HTTP `/v1/chat/completions` 验收**（sparse tail128/window4，非流式）：
    - completion=128，usage/reused_tokens=65408，prefill=0，TTFT约0.011s
    - HTTP客户端墙钟=**11.911s**，timings.decode≈11.800s
    - **端到端=10.75 tok/s（128/11.911）**
    - 答案 `742619`：正确
- 该结果依赖 **retrieval-aware sparse global attention**（benchmark 需显式设置 `LUONNOTAR_SPARSE_GLOBAL=1`；最近128稠密尾部 + 最终 query 稀有 token ±4 历史窗口；`LUONNOTAR_SPARSE_TAIL`/`LUONNOTAR_SPARSE_WINDOW` 可调），是近似 attention；fixture 的 needle 已确认被选中覆盖。真实对话默认使用全稠密全局 KV，不能将本结果当作通用对话质量等价物。
- 最终请求的 `prefill_seconds=0` 来自 warm state 中保存的 prompt-end logits 缓存；state 加载和预热不计入最终 e2e，这是本 workload 的预热/前缀缓存协议。
- 4K 同格式开发基准（K15+sparse）曾测 decode12.43 / e2e10.05；64K 使用更小稠密尾部/窗口与 logits 缓存后达到上表结果。

### 128K 固定多轮历史（前缀扩展预热）

- 128K fixture 由64K fixture 在最终提问前插入额外85轮 user/assistant 对话并和精确 token 填充构成：context131072、prompt130944、170轮、输出128，预期答案仍为 `742619`；与64K prompt 共享65341-token 前缀。
- 通过 `scripts/extend_warm_state.py` 加载64K warm state 后只评估新增后缀：
  - old_n_past=65408，新 prompt=130944
  - reused_tokens=65341，`n_past=130944`
  - 扩展预热 wall=**5243.14s**，prefill=5238.87s
  - 连同64K多轮预热3127.6s，总预热约8370.7s（约2小时19分）
- **实际 `start_server.bat` + HTTP 验收**（128K warm state，K15，sparse tail128/window4，非流式）：
  - HTTP客户端墙钟=**12.391s**，timings.decode≈12.211s，TTFT≈0.024s
  - completion=128，usage/reused_tokens=130944，新增prefill=0
  - **端到端=10.33 tok/s（128/12.391）**
  - 答案 `742619`：正确
- 两个工作负载的 HTTP 验收都通过同一个 `start_server.bat --context ... --warm-state ... --draft-tokens 15` 启动；`server.conf` 也支持 `WARM_STATE`。

### 历史基线（早期版本，仅用于理解加速来源）

| 配置 | 结果 |
| --- | --- |
| CPU-only AVX-VNNI，普通 decode（无 DFlash），ctx=256、8线程 | 中位约 0.346 s/token → 2.89 tok/s（早期版本基线） |
| SYCL 整层驻留 + CPU，无 DFlash，预算 3072 MiB | 中位约 0.334 s/token → 2.99 tok/s（早期版本基线） |
| 16-token `eval_all`（无 DFlash 验证块） | 旧 XMX/CPU 路径约 3.2 s，随后 CPU W4A8 批量 + vecacc 约 0.71 s（16-token，热态） |

这些早期基线说明 DFlash 和批量内核的收益，不是当前版本所有组合的保证。当前版本默认启用 DFlash 时，目标验证块（T≤8）主要使用 CPU AVX-VNNI 批量内核。

## 3.2 严格真实多轮端到端（进行中，当前默认策略）

**2026-12-22 需求更新**：降低范围，新增8K/16K配置；**只有16K的可见端到端5 tok/s是硬指标**（越高越好），8K与其他上下文只报告不作要求。固定3题、约256–400汉字人工rubric、流式+非流式、真实多轮历史、禁止WARM_STATE/ benchmark专用稀疏、主Q4_K权重不变、DFlash默认关闭等严格协议保持不变。默认服务已启用直接正文通道（不生成隐藏reasoning；`LUONNOTAR_NO_DIRECT_CHANNEL=1` 可关）并在无system消息时注入正确的Muse Glimmer身份+直答system提示。16K fixture初始prompt15351（145轮），8K fixture7157（67轮），位于 [benchmarks/real_chat](../benchmarks/real_chat/README.md)。

协议由用户确认：真实多轮历史已到 32K/64K/128K，当前新短问题；禁止 WARM_STATE、禁止 benchmark 专用稀疏 attention 参与验收；历史由正常请求建立（先发送真实 prior turn 并生成可见回复，再依次发送固定问题）；最终请求的墙钟从用户发送问题到完整可见回答结束；**可见正文 tokens / 墙钟**为硬指标，同时报告 usage.completion_tokens（含隐藏 reasoning）/墙钟。默认 `reasoning_effort=low`、默认 `max_tokens=2048`，允许默认注入简短直答 system 提示（显式用户 system/developer 消息优先；`LUONNOTAR_NO_DIRECT_HINT=1` 可关闭）；DFlash 默认固定 K=3；真实对话默认全稠密全局 KV（稀疏 attention 仅在显式 `LUONNOTAR_SPARSE_GLOBAL=1` 时用于 benchmark）。

固定 fixture 位于 [benchmarks/real_chat](../benchmarks/real_chat/README.md)：32K/64K/128K 的初始 prompt（含 Q1）分别为28601/61332/126912 tokens，历史272/585/1210轮。脚本：`scripts/bench_real_chat.py`（`build` 生成 fixture，`run --mode stream|nonstream` 运行）；固定3个问题，每题请求约400个汉字，温度0，不传 reasoning_effort/max_tokens，使用最终服务默认值。

当前已完成的实测（优化中，尚未达标）：

| 场景 | 历史/warm | 最终Q1墙钟 | 可见tokens | reasoning token估计 | usage completion | 可见tok/s | 目标 |
|---|---|---:|---:|---:|---:|---:|---:|
| 旧默认复现：64K、空会话、xhigh/max512 | 无 | 156.2s | 0 | 512（全隐藏） | 512 | 0 | — |
| 新默认短会话“介绍一下你自己” | 空会话 | 50.1s | 80 | 71 | 161 | 1.60 | — |
| 32K真实多轮Q1（在加入直答system提示之前，默认low/max2048/K3/全稠密） | 真实prior turn 1076.5s，prompt28593 | 196.81s | 212 | 317 | 539 | **1.08** | **6** |

- 32K Q1：`prompt_tokens=28610`，`reused_tokens=28569`，prefill5.84s，decode188.96s，finish=stop；说明历史KV复用生效，主要耗时在最终生成。
- 旧默认 xhigh/max1024 流式复现：wall411.2s，首个reasoning1.28s、首可见正文287.0s，completion943，正文332字符。
- 短上下文 profile（新默认）显示每个 T4 验证块约0.5s，其中 CPU W4A8 GEMM约0.4s、attention约0.05s；CPU 每块读取约15GB权重，约35GB/s，接近本机内存带宽。DFlash 对长正文的接受率常为0–2/3，单靠当前 CPU/GPU 与Dense全上下文，严格 6/5/4.5 tok/s 目标差距明显（32K Q1需约5.6×加速）。
- 因此该节记录的是**未达标/持续优化中的严格基线**；旧的 warm-state/稀疏 64K/128K 结果（上节）不适用于本严格协议，不能用于声称严格目标已达成。
- 按用户最新决策（默认关闭外部 DFlash、允许近似但需固定3题人工rubric）：无DFlash新默认的短“介绍一下你自己”HTTP结果 wall52.8s，completion121，可见53 tokens（1.0 tok/s），reasoning58 tokens；启用DFlash K3的旧新默认结果 wall50.1s/可见80（1.6 tok/s）。二者都未达标。
- 直接正文通道+身份/直答system提示（DFlash关闭、无隐藏reasoning）短“介绍一下你自己”HTTP：prompt201，completion129、可见约129 tokens；prefill8.42s+decode51.83s≈60.3s，可见约2.14 tok/s。已实际输出正确身份（Muse Glimmer，非ChatGPT/OpenAI）和完整能力列表；仍未达到16K硬目标5。
- **16K严格真实多轮非流式基线（2026-12-22，当前默认：DFlash关、直接正文通道、无隐藏reasoning、全稠密、无WARM_STATE）**：真实prior turn prompt15388，wall515.31s（prompt prefill513.88s，生成3个可见汉字；不含在最终指标中）。随后3题（固定题目，逐轮追加历史）：

| Q | prompt tokens | reused | prefill s | decode s | wall s | 可见tokens | reasoning tokens | usage completion | 可见tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 自我介绍 | 15404 | 15361 | 4.925 | 67.444 | 72.443 | 165 | 0 | 166 | **2.278** |
| Q2 擅长什么 | 15601 | 15570 | 4.195 | 67.379 | 71.650 | 162 | 0 | 163 | **2.261** |
| Q3 使用注意 | 15796 | 15764 | 4.578 | 69.036 | 73.695 | 165 | 0 | 166 | **2.239** |

平均可见端到端 **2.259 tok/s**（usage含reasoning 2.273）；内容均为完整中文约260–298字符（带直答system提示/直接正文通道，reasoning=0），仍需人工rubric复核。目标5 tok/s，需约 **2.21×** 加速。完整结果文件：`%TEMP%\lnr-real16-nonstream.json`。流式严格验收尚未跑。

注：上面16K流式/非流式基线采集于 `GPU_BUDGET_MB=3072` 与后续GEMV/CPU预取优化前；当前 `server.conf` 默认已调到6500，优化后需要重新跑最终验收，旧数字不能当作当前配置的最终结果。

**16K严格真实多轮流式基线（2026-12-22，相同新默认）**：prior turn等待511.81s（不计）；Q1/Q2/Q3墙钟71.21/70.53/70.75s，可见tokens165/162/165，首个可见正文4.79/4.24/4.40s，可见端到端2.317/2.297/2.332 tok/s，**平均2.315 tok/s**（usage2.329），reasoning=0，finish均stop；平均prompt15404→15601→15796、reused15361/15570/15764。流式与非流式都约2.26–2.32tok/s，目标5仍需约2.16×加速。结果见 `benchmarks/real_chat/results-16k-stream.json`。

**8K严格真实多轮非流式报告（2026-12-22，只报告不设硬目标）**：新默认同上，prior turn222.09s（不计）；Q1/Q2/Q3墙钟69.85/96.04/71.18s，可见tokens170/236/172，可见端到端2.434/2.457/2.416 tok/s，**平均2.436 tok/s**（usage2.449），reasoning=0，finish均stop；正文约299/383/288字符，均在rubric附近。8K流式未跑。结果见 `benchmarks/real_chat/results-8k-nonstream.json`。

**失败候选：top75% FFN派生缓存严格16K（2026-12-22）**：新默认协议不变、`LUONNOTAR_NO_GPU_LINEAR=1`。prior turn437.32s（比原始快约15%，不计）；Q1 wall341.86s、completion979、finish=length（server e2e2.864 tok/s），由于回答过长使下一轮prompt=16416>16384，Q2 HTTP400。短问题可连贯，但固定约400汉字问题下会冗长/截断并破坏多轮上下文，**人工rubric不通过，不是可接受候选**。该派生缓存留在工作区外，不改变默认模型。
- GPU放置实验（与真正并行CPU–GPU分工相关）：rows策略budget3072/5600的短直接请求墙钟73.05s/51.44s，可见1.89/1.83 tok/s，均不优于layers budget3072/6500的约2.27/2.36 tok/s；`LUONNOTAR_NO_GPU_LINEAR=1`（GPU做attention、线性层全CPU）短直接请求43.58s/可见88=2.02 tok/s，与启用GPU resident layers的每token速度接近，说明当前GPU GEMV驻留层对单token路径几乎没有端到端收益，瓶颈仍是CPU读取权重。
- 近似路由质量探针（默认全部关闭，仅研究）：整层限制39/49、跳20中间层、跳20个FFN、FFN宽度50%、CPU一致Q3/Q2/Q1权重掩码等大多产生空/重复输出；跳10个中间层得到短连贯中文但未达完整rubric，速度收益也不足。说明当前模型对这些粗粒度近似非常敏感，不能直接作为默认加速。

## 4. Prefill、XMX 与长上下文

- Prefill 路径按 token 数选择：短块（T≤16）使用 CPU AVX-VNNI W4A8 批量内核；更长 prompt 使用 XMX int8 批量 prefill（不可用时回退顺序路径）；最大块256 tokens。
- XMX 早期实测（旧版本）：157-token 聊天模板 prompt prefill 约 9.80 s（16.02 tok/s）；186-token raw prompt 约 14.07 s（13.22 tok/s）；6-token 短 prompt 上 XMX 暂存/同步开销反而较大。当前版本短 prompt 走 CPU 批量路径，不能直接沿用旧 XMX 短 prompt 数字。
- 128K 上下文 session 可分配：`kv_bytes=654,311,424`（局部 FP16 环 109,051,904 + 全局 INT4 g32 545,259,520），初始化约 0.12 s；这证明分配/布局可工作，不等于 128K 全量 prefill 性能验收。
- 已完成的最长真实 prefill+decode（早期验证）：prompt 2106 tokens、ctx=2122（超过局部窗口 2048 并读取完整全局 INT4 历史）：
  - prefill 286.17 s（7.36 tok/s）；`n_past=2106`，`kv_bytes=117,879,424`；
  - 最后输入的续写 top-1 为 ` Berlin`，随后贪心两步为 `.`、` The`；
  - 长上下文单步 decode 约 0.4 s（约 2.4–2.6 tok/s），慢于短上下文；当前 attention 仍是 CPU 路径。
- **32K 上下文吞吐与 64K–128K 全量 prefill 的端到端性能尚未验收**，不应从上述内存验证推导为性能达标。

## 5. 数值校验

- **Q4_K 预打包**：418 个主模型 Q4_K 张量逐 block 验证 group-256 scale/min 一致；首层 `q_proj` 第 0 行 codes 与官方 INT4 打包张量前 32 个 code 完全一致；GGUF 中 `attn_q_norm` 首层全为3.87、`attn_k_norm` 首层全为1.0。
- **XMX 线性层**：int8 W4A8 XMX 对 CPU 标量参考在层0/1/2/3/20/51的8种线性层形状、随机量化激活上，逐元素最大绝对误差约 `4.3e-6`（`blk.0` 与暂存路径均测）。
- **CPU 与 GPU 最终 logits**：两者不逐位一致；短 prompt 实测平均绝对差约0.37–0.42（softcap 后 logits 范围约 ±20），已测样例贪心 top-1 一致；接近并列的采样结果可能有差异。原因主要是 FP32 累加/FMA 顺序不同，未重新量化权重。
- **DFlash 无损 smoke**：默认自动 DFlash 的贪心输出与 `use_dflash=False` 普通贪心在事实型 prompt 的 8 个输出 token 上完全一致：
  ` Berlin. The capital of Italy is Rome`。更早的 K=2、8-token smoke 也一致。无损性按同一 target verification 路径定义。
- **图像 QA smoke**：CLI `--image` 对 56×56 红色测试图输出 `Image is red square. Dominant color red.`；completion=24，prefill=8.84 s、decode=2.90 tok/s（该图像 prompt 约170 tokens，混合 embedding 请求走普通 decode）。视觉投影器参考编码为 CPU NumPy 路径，约7–23 s/图，未做 GPU 优化或与 HF 全精度 logits 对拍。
- **会话/接口 smoke**：ctx=256、13-token 的紧凑快照约746 KB，载入后 tokens/n_past 一致，恢复后续算 logits 与未中断会话最大差为0；HTTP 的 `/health`、`/v1/models`、非流式与 SSE `/v1/chat/completions` 已跑通；`tests` 当前 **26 passed, 1 skipped**。参考实验测试单独在 `experiments/` 运行。

## 6. 复现

原始续写基准可用 Python Runtime 或 CLI。下面的脚本口径是本文上表的主要来源（预加载完成后开始计时）：

```python
import time
from luonnotar.runtime import LuonnotarRuntime, RuntimeOptions
from luonnotar.sampling import SamplingParams

rt = LuonnotarRuntime(RuntimeOptions(
    gguf_path=r"D:\\models\\muse-glimmer\\model-ded20b3bb3e9.gguf",
    context_size=512,
    threads=8,
    gpu_budget_mb=3072,
    gpu_policy="layers",
    use_dflash=True,       # 默认；有 drafter 时自动启用
    dflash_draft_tokens=7, # 自适应基线
))
try:
    ids = rt.tokenizer.encode("ha ha ha ha ha ha ha ha ha ha", add_bos=True)
    t0 = time.perf_counter()
    r = rt.collect_result(rt.generate(ids, SamplingParams(max_tokens=128, temperature=0), raw=True))
    wall = time.perf_counter() - t0
    print(len(ids), r.completion_tokens, round(wall, 2), round(r.prefill_seconds, 2),
          round(r.decode_seconds, 2), round(r.completion_tokens / r.decode_seconds, 2),
          round(r.completion_tokens / wall, 2))
finally:
    rt.close()
```

命令行近似复现（CLI 会额外包含请求包装/流式输出开销）：

```powershell
python -m luonnotar bench --raw --prompt "ha ha ha ha ha ha ha ha ha ha" `
  --max-tokens 128 --temperature 0 --context 512 --gpu-budget-mb 3072
```

事实型对照把 prompt 换成 `The capital of France is Paris. The capital of Germany is`、`--max-tokens 48`。运行基准前应确认没有其他高 CPU 负载、确认 DFlash 文件可被自动发现；模型准备与环境版本见 [BUILD.md](BUILD.md) 和 [ENVIRONMENT.md](ENVIRONMENT.md)。

> 解释基准时的关键限制：高确定性 prompt 依赖 DFlash 的接受率；32K/长上下文与一般提示词未达到或未验证同样的吞吐。详见 [LIMITATIONS.md](LIMITATIONS.md)。
