# MoE 严格端到端基线（第 1 阶段）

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

## Mistral 5 Nano 4K 预检（未完成最终三题基线）

- 自动 `fit` 将部分专家留在 CPU 并将部分专家放 GPU 时，服务在 prompt
  processing 阶段触发 `llama-context.cpp:3237: GGML_ASSERT(id >= 0 && id < n_expert)`
  （`sched_copy_experts` 读取路由 ids）。这是旧本地源码 + NemoChonk 补丁 +
  Vulkan 的阻塞问题，后续需要修复根因，不能把它当作通过。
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
