# 系统路径 llama.cpp 对照（2026-12-25）

> **历史 / 冻结（2026-12-25）：** Qwen4 与旧自研 MoE 阶段已停止并归档；当前
> 活跃目标为 Inkling-2-mini，默认路线为嵌入 XeStrata。本报告只保留历史证据；
> 当前方向见仓库 `docs/CURRENT_DIRECTION.md`。

## 对象

- `C:\Users\freebird\AppData\Local\Microsoft\WindowsApps\llama.exe`
- `version: 1.2.0-dev (build 13499, commit 79513e8fb)`，Clang 22.1.8 Windows x86_64
- Vulkan device: Intel Arc(TM) A750 Graphics
- 模型：`D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf`
  （53,016,190,400 字节，`mistral-5-nano:95b-a7b-q4_K_M`）
- 系统同时有 32GB RAM、8GB 级 A750；llama 默认 n_threads=6。

## 输入与一个口径注意

用我们自研 tokenizer 把 `fixture-128k-q1-tokens.txt` 的前 16384 / 4096 个
token 解码为原文本（保留特殊 token 的字面串），去掉最前面的 `<s>`，让
llama.cpp 自己加 BOS。

- 我们自己的 tokenizer：4096 前缀 = 4096 token（含 BOS）
- **llama.cpp 对同一 4096 前缀文本只数到 3834 tokens**（prompt eval 行）
- 256 前缀对照也一致：我们 256，llama 232（同文本）
- 所以两边 tokenizer 的计数不同（约 6.4%）；以下同时报墙钟时间与各自
  token 速率，墙钟时间是对同文本的公平比较。这个 tokenizer 差异值得另查。

命令模板（全部 `--perf -no-cnv --simple-io`）：

```
llama.exe completion -m <model> -f <prefix-nobos.txt> -c 4096 -n 128 --perf -no-cnv --simple-io [-cmoe]
```

`-n 0` 不会处理 prompt（只会加载模型）；prefill 必须用 `-n >= 1`。
`-no-cnv` 必须加，否则默认进入对话模式会套模板并等待交互输入。

## 4K 结果（同一份前缀文本，12841 字节）

| 配置 | prompt eval | prefill tok/s (llama 计数) | decode 127 runs | decode tok/s | 总墙钟 |
|---|---:|---:|---:|---:|---:|
| 默认（--fit on, -ngl auto） | 366922.68 ms / 3834 tok | 10.45 | 43671.26 ms | **2.91** | 433.15 s |
| `-cmoe`（全部 MoE 专家留 CPU） | 313942.65 ms / 3834 tok | 12.21 | 16995.89 ms | **7.47** | 341.07 s |

另外两次 `-n 1` 结果：默认 357790.73 ms → 10.72 tok/s；`-cmoe` 310284.95 ms
→ 12.36 tok/s，与上表基本一致（约 2–3% 运行方差）。

**对照 Luonnotar**（此前记录的 4K 基线，快照 `88df5fd`，在后续 setup 优化之前）：

- 我们 4096 tokens 的真实前缀 prefill-only：**318.27 s → 12.87 tok/s**
- 同一份文本：我们 318.27 s vs llama 默认 357.8–366.9 s（我们快 ~11–13%）
- vs llama 最快已测 `-cmoe` 310.3–313.9 s：**相差 1–3%，基本持平**
- 若按各自 token 速率：我们 12.87 vs llama `-cmoe` 12.2–12.4（数字略偏向我们，
  但因 tokenizer 计数不同，不作为主要结论）

## 16K：系统 llama.cpp 无法完成

`-c 16896 -n 128` 的 16K 前缀（llama 自己会数成 ~15k tokens）两次崩溃：

- 默认配置：159.49 s 后 `llamacpp\src\llama-context.cpp:3528:
  GGML_ASSERT(id >= 0 && id < n_expert) failed`，进程退出码 -1073740791
- `-cmoe`：131.62 s 后同一断言
- `-cmoe -ub 128 -b 512` 尝试没有在 5 分钟内崩溃（随后按用户要求停止/只比 4K）

这个断言在 `llama_context::sched_copy_experts`，属于 llama.cpp 的
expert-id 调度代码；看起来与上游 PR #33890（strided expert ids 的复制）
同源，不是我们的引擎问题。16K 速度比较没有结果，按用户指示只用 4K。

## 结论

1. **4K prefill 上 Luonnotar 与最新 llama.cpp 调优配置几乎一样快**
   （同文本耗时 318 s vs 310–314 s；比 llama 默认快约 1 成）。
2. 最新 llama.cpp 在 4K 也只有 10.5–12.4 tok/s prefill：**慢的主因是模型
   和这台机器的组合**（53 GB MoE 权重、8 GB VRAM / 32 GB RAM、权重访存），
   不是“只有我们的算法特别慢”。要达到 200 tok/s 需要结构性改进，不是
   换一个现成更快的 llama.cpp 就行。
3. llama.cpp 的 `-cmoe` 是已测最快配置（prefill 12.36 vs 默认 10.72，
   decode 7.47 vs 默认 2.91）。未穷举其它 cache/线程配置。
4. 4K 的 decode 只有 llama 的数字（7.47 tok/s）；我们自己的 decode 没有在
   这次对照中测量。4K tokenizer 计数不一致（4096 vs 3834）需要单独定位。

原始日志在 `MoE/reports/llama-sys-2026-12-25/raw/`：

- `4k-default-n1.log`, `4k-default-n128.log`
- `4k-cmoe-n1.log`, `4k-cmoe-n128.log`
- `16k-default-crash.log`, `16k-cmoe-crash.log`
- `256-default-tokenizer-check.log`
