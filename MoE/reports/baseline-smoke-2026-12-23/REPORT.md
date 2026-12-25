# MoE 首个可运行基线：两模型运行验证与单次性能报告

> **历史 / 冻结（2026-12-25）：** Qwen4 与 Mistral 5 Nano 的旧自研 MoE 阶段已停止并归档；
> 当前活跃目标为 Inkling-2-mini + 嵌入 XeStrata。本文只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

日期：2026-12-23（Asia/Shanghai）  
范围：只验证两个已下载模型能否在 Luonnotar 的本地构建基线上正常完成一次
中文请求；**不做优化、不调参、不比较模型优劣**。

## 结论

**两个模型均运行成功**：进程退出码均为 `0`，均生成 32–64 个 token 并自然到达
`[end of text]`，输出完整记录在原始日志中。

| 模型 | 文件大小 | SHA-256 | 结果 |
| --- | ---: | --- | --- |
| `mistral-5-nano:95b-a7b-q4_K_M`（`nemochonk`） | 53,016,190,400 字节 | `958508076de80ddcc73e78727ef4e9673877253e21d34a97520a75a46936d9b8` | 41 tokens，exit 0，EOS |
| `qwen4-35b-a3b` Q4_K_M（`qwen4exp`） | 36,078,191,648 字节 | `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5` | 57 tokens，exit 0，EOS |

Mistral 的 SHA-256 与 Ollama manifest 中模型层 digest 一致；Qwen4 的 SHA-256
由本地完整文件计算，并与下载生成的文件名摘要前缀一致。完整哈希记录见
[raw/model-sha256.txt](raw/model-sha256.txt)。

## 运行环境与基线

- 机器：Intel Arc A750（检测为 8098 MiB，空闲 7328 MiB）+ Intel i5-12490F +
  31.82 GiB 可见 RAM + Windows 11。
- 运行器：在 **Luonnotar 仓库内**用本地已有 `llama.cpp` 源码快照（复制自
  `D:\Dev\freebird-qwen-3.5-0.8b\tools\llama.cpp-master`，2026-12-10）编译的
  `llama-completion.exe`，**不是系统安装的另一个引擎，也不是 Luonnotar 自研
  算子**。按用户确认，它是本轮获准的“先编译本地 llama.cpp 作可运行基线”；
  后续再逐步替换为自研 dpc++/oneAPI 内核。
- 源码补丁：本地快照已含 `qwen4exp`；应用了上游 NemoChonk 支持补丁
  `80ca635e13fe` 与内置 MTP 补丁 `3ea58b123c87`（补丁文件归档在
  `MoE/patches/`）。当前构建版本输出：
  `version: 1.1.1-dev (build 1, commit d8b3dd8)`，
  `built with MSVC 19.52.37032.0 for Windows AMD64`。
- 构建：CMake + Ninja + MSVC + **Vulkan SDK 1.4.363.0**（`GGML_VULKAN=ON`），
  二进制位于本地 `MoE/vendor/llama-build-vulkan/bin/`（不入 Git）。CPU 变体也用
  oneAPI `icx` 成功编译；原计划的 SYCL 构建因本机 oneAPI 安装缺少 oneMKL/
  oneDNN 的 CMake 开发包未能配置，因此本轮最终使用 **Vulkan 后端**完成 GPU
  卸载与运行。Vulkan 设备检测输出见 [raw/llama-devices.txt](raw/llama-devices.txt)。
- 运行参数：`-c 4096 -t 8 -n 64 --temp 0 --top-p 1 --seed 1`；`-ngl auto` 与
  `--fit on` 为构建默认，未逐项调优。日志显示引擎自动把部分张量留在 CPU
  （`tensor overrides to CPU are used with mmap enabled`），显存内峰值约
  3.3–3.5 GiB；其余由系统内存/页缓存与按需 mmap 读取承担。Mistral 没有把
  53 GB 权重一次性常驻 RAM（采样进程工作集峰值约 21.2 GiB）。
- 硬件/进程内存为约每 0.5 秒采样一次的峰值，可能低于真正瞬时峰值；显存统计
  来自 Windows GPU Process Memory 计数器（Dedicated 与 Shared 分开）。
  进程墙钟含 PowerShell 采样循环开销；吞吐以引擎内部计时行为准。

## 单次运行结果

### 1. Mistral 5 Nano 95B-A7B Q4_K_M

- 输入：使用模型 GGUF 内嵌 `tokenizer.chat_template`，在 Python/Jinja2 中渲染为
  `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]请用中文写一段约80字的自我介绍，说明你的身份和两项擅长能力。[/INST][THINK][/THINK]`。
  `[THINK][/THINK]` 是为绕过当前 `llama.cpp` 旧 Jinja 渲染路径崩溃（`--jinja`
  时退出码 `0xC0000409`）而使用的空思考前缀，保证模型直接回答；未修改模型
  权重或计算语义。渲染后的原样提示保存在
  [raw/mistral-5-nano-95b-a7b-q4_K_M.rendered-prompt.txt](raw/mistral-5-nano-95b-a7b-q4_K_M.rendered-prompt.txt)。
  运行器使用 `-no-cnv -f <rendered-prompt> --no-display-prompt`。
- 输出：

  > 我是一名 AI 助手，擅长中文写作和编程。我可以帮助你撰写文章、解答问题，也能编写代码、调试程序，让你的工作更高效。 [end of text]

- 结果：exit 0；生成 **41 tokens**（32–64 范围内），自然 EOS；输出完整、中文连贯。
- 性能：加载 **16.23874 s**；prompt eval **12.54806 s / 40 tokens = 3.19 tok/s**；
  decode **11.42341 s / 41 runs = 3.59 tok/s，278.62 ms/token**；
  请求内总时间 **24.00006 s**（不含加载）；含采样器的进程墙钟 **50.900 s**。
- 采样峰值：进程工作集 **21.20 GiB**；GPU Dedicated **3.28 GiB**；GPU Shared
  **3.12 GiB**。

原始输出/错误/计时：[stdout](raw/mistral-5-nano-95b-a7b-q4_K_M.stdout.log)、
[stderr](raw/mistral-5-nano-95b-a7b-q4_K_M.stderr.log)、
[result.json](raw/mistral-5-nano-95b-a7b-q4_K_M.result.json)。

### 2. Qwen4 35B-A3B Q4_K_M

- 输入：模型内嵌 Jinja 模板，`--jinja --single-turn -p "你好"`，并传
  `--reasoning-effort off -rea off`。程序仍输出了模型自行生成的英文规划句，
  但随后完成中文答复并正常 EOS；这是该 preview 模型的输出特性，未做质量调参。
- 输出：

  > The user greeted me in Chinese with "你好" (hello). I should respond warmly in Chinese and offer to help.你好！很高兴见到你 😊
  >
  > 有什么我可以帮你的吗？无论是写作、翻译、编程、学习问题，还是只是想聊聊天，都可以告诉我。 [end of text]

- 结果：exit 0；生成 **57 tokens**（32–64 范围内），自然 EOS；中文回复完整连贯。
  输出前有英文规划句，完整保留，未裁剪或改写。
- 性能：加载 **7.19994 s**；prompt eval **1.09944 s / 23 tokens = 20.92 tok/s**；
  decode **13.14930 s / 57 runs = 4.33 tok/s，230.69 ms/token**；
  请求内总时间 **14.28725 s**（不含加载）；含采样器的进程墙钟 **29.602 s**。
- 采样峰值：进程工作集 **14.12 GiB**；GPU Dedicated **3.51 GiB**；GPU Shared
  **2.79 GiB**。

原始输出/错误/计时：[stdout](raw/qwen4-35b-a3b-q4_K_M.stdout.log)、
[stderr](raw/qwen4-35b-a3b-q4_K_M.stderr.log)、
[result.json](raw/qwen4-35b-a3b-q4_K_M.result.json)。

## 验收对照（按用户确认）

| 验收项 | Mistral 5 Nano | Qwen4 35B-A3B |
| --- | --- | --- |
| 完整加载/推理无崩溃 | 是，exit 0 | 是，exit 0 |
| 4096 上下文 | 是 | 是 |
| 单次冷启动请求，不做重复统计/调参 | 是（最终记录运行） | 是（最终记录运行） |
| 生成 32–64 可见 token | 41 | 57 |
| 输出非空/语义连贯 | 是，完整中文答复 | 是；含前置英文规划，中文答复完整 |
| 正常结束 | `[end of text]` EOS | `[end of text]` EOS |
| 性能与原始日志 | 已记录 | 已记录 |

### 重要口径限制

1. 两个模型的提示内容不同（Mistral 为约80字自我介绍请求；Qwen4 为“你好”），
   模板/前缀路径也不同。因此这两组吞吐只能作为“各自单次可运行证据”，
   **不能当作同提示、同条件的模型排名**。
2. Qwen4 的英文前置规划句是模型输出的一部分；若只看中文可见正文，本轮没有
   做自动 token 分类。不能把 57 tokens 全称为纯中文正文；它是在 `-n 64` 内
   完整结束的生成 token 数。
3. 采样器（每0.5秒查询性能计数器）可能影响进程墙钟；引擎内部 log 的
   load/prompt eval/eval 时间是主要性能口径。未做多轮重复或方差统计。
4. Mistral 旧 llama.cpp 的本机 Jinja 渲染路径会崩溃；本轮通过先在外部按
   **同一 GGUF 模板**渲染并显式传入 `[THINK][/THINK]` 解决。后续自研引擎或
   新版 llama.cpp 应直接支持该模板，无需此绕行。
5. Mistral 日志中 `blk.40.*` 张量被标记为 unused；这是旧源码对内置 NextN/MTP
   头在普通（非投机）路径的忽略，不是加载失败。本轮未启用任何投机解码。
6. 本轮未修改 Luonnotar 自研 `moe_research` 推理路径，也未引入优化。本地
   `llama.cpp` 源码、补丁与编译产物是验证基线，不进入 Git 追踪（`MoE/vendor/`
   已加入忽略）；构建/运行脚本、证据与本报告进入 Git。

## 复现入口

```powershell
# 构建（本地 vendor/llama.cpp + 补丁，需已安装本地工具链）
MoE\scripts\build_llama_vulkan.bat configure
MoE\scripts\build_llama_vulkan.bat

# Qwen4 最终记录方式
MoE\scripts\run_smoke.ps1 -Name "qwen4-35b-a3b-q4_K_M" `
  -Model "D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf" `
  -OutDir "MoE\reports\baseline-smoke-2026-12-23\raw"

# Mistral 最终记录方式（提示文件已归档）
MoE\scripts\run_smoke.ps1 -Name "mistral-5-nano-95b-a7b-q4_K_M" `
  -Model "D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf" `
  -PromptFile "MoE\reports\baseline-smoke-2026-12-23\raw\mistral-5-nano-95b-a7b-q4_K_M.rendered-prompt.txt" `
  -OutDir "MoE\reports\baseline-smoke-2026-12-23\raw"
```

汇总 JSON：[results-summary.json](results-summary.json)。
