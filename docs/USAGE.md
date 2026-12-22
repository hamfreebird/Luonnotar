# 使用指南

本文介绍 Luonnotar 的 CLI、会话、OpenAI 兼容本地服务和常用环境变量。构建与模型准备见 [BUILD.md](BUILD.md)。

## 1. CLI 总览

```powershell
python -m luonnotar --help
```

| 子命令 | 作用 |
| --- | --- |
| `doctor` | 报告核心 DLL、GPU、模型和缓存环境；`--no-load` 不实例化引擎 |
| `prepare` | 从 GGUF 生成无损 LNF1 缓存；`--force` 强制重建 |
| `tokens` | 分词并显示 token id / token 片段 |
| `run` | 单次 prompt 推理，默认流式输出；支持 `--raw`、`--image` |
| `chat` | 交互式多轮聊天，自动复用 KV 前缀；支持 `--session` |
| `bench` | 运行指定 prompt 并以 JSON 输出计时与 usage（适合脚本） |
| `serve` | 启动最小 OpenAI 兼容本地 HTTP 服务 |

`run`、`chat`、`bench`、`serve` 共享模型与 GPU 参数：

- `--gguf <path>`：主 GGUF；缺省时读取 `LUONNOTAR_GGUF` 或在当前/模型目录自动发现；
- `--cache-dir <dir>`：LNF1 缓存目录；默认位于 `<gguf 所在目录>\luonnotar-cache\<gguf stem>`；
- `--context <n>`：上下文 token 数，默认 131072；
- `--threads <n>`：CPU 线程数；0 为自动（本机为 8）；
- `--cpu-only`：禁用 SYCL GPU 后端；
- `--gpu-budget-mb <n>`：GPU 常驻权重预算，默认 5600 MiB；不足时自动回退；
- `--gpu-policy {layers,rows}`：GPU 放置策略，默认 `layers`；
- `--mmproj <path>`、`--image-max-tokens <n>`：视觉投影器与每张图最大合并视觉 token 数（默认 4096）；
- `--dflash` / `--no-dflash`：DFlash 开关；真实对话默认关闭，`--dflash`（或非空 `LUONNOTAR_DFLASH`）显式启用可选外部 drafter；
- `--dflash-path <path>`：显式指定 drafter GGUF；
- `--draft-tokens <n>`：DFlash 基线草稿数，1–15，默认 3（启用 DFlash 时默认固定 K=3；`LUONNOTAR_DFLASH_FIXED_K=0` 可打开历史自适应 K）；
- 采样：`--max-tokens`、`--temperature`、`--top-k`、`--top-p`、`--seed`、`--stop`；
- 聊天模板：`--reasoning-effort {low,medium,high,xhigh}`；`--show-reasoning` 把 reasoning 增量输出到 stderr；`--raw` 跳过聊天模板。

默认 `context=131072` 会按混合 KV 方案分配较长上下文所需内存；只做性能测试或普通短对话时，建议显式设置 `--context 512` 或 `--context 4096`。

## 2. 单次生成：`run`

原始续写（不套聊天模板）：

```powershell
python -m luonnotar run --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 48 --temperature 0 --context 512 --gpu-budget-mb 3072
```

使用模型自带聊天模板：

```powershell
python -m luonnotar run --prompt "Reply with exactly: OK" --reasoning-effort low `
  --max-tokens 40 --temperature 0 --context 512 --gpu-budget-mb 3072
```

- 不传 `--prompt` 时从 stdin 读取；
- 默认流式输出正文；`--show-reasoning` 在 stderr 显示思考通道增量；
- `--stop` 可重复给出；
- stdout 内容为正文（正文/工具通道解析来自模型模板）；原始模式则不经过模板。

## 3. 静态图像问答

```powershell
python -m luonnotar run --image .\red.png --prompt "What is the dominant color? Reply briefly." `
  --max-tokens 24 --temperature 0 --context 4096 --image-max-tokens 16 --gpu-budget-mb 3072
```

- `--image` 可重复；仅静态图片（Pillow 支持的类型），视频/音频不支持；
- 视觉投影器在首次需要图片时按需加载；可用 `--mmproj` 或 `LUONNOTAR_MMPROJ` 指定；
- 图片请求通过展开 `<image>` 占位符并注入视觉 embedding；这类混合 embedding 请求**走普通 decode，跳过 DFlash**；
- 视觉参考编码是 CPU NumPy 路径，耗时明显高于文本 prefill；详见 [BENCHMARKS.md](BENCHMARKS.md) 和 [LIMITATIONS.md](LIMITATIONS.md)。

## 4. 交互聊天与会话

```powershell
python -m luonnotar chat --context 4096 --gpu-budget-mb 3072
python -m luonnotar chat --context 4096 --gpu-budget-mb 3072 --session .\sessions\demo
```

- `chat` 维护消息历史与 KV 前缀；连续请求会复用最长公共前缀；
- `--session <prefix>` 在退出后保存 `<prefix>.messages.json` 与 `<prefix>.lnrs` KV 快照，下次自动恢复；
- 如果恢复的消息前缀超出当前上下文或缓存失效，会回退为重新 prefill；
- 会话快照与消息文件不进入 Git。

## 5. 基准与词表

`bench` 与 `run` 使用同一套推理路径，但以 JSON 输出结果和计时，便于脚本比较：

```powershell
python -m luonnotar bench --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 48 --temperature 0 --context 512 --gpu-budget-mb 3072
```

输出包含 prompt/completion token 数、prefill/decode 时间、reuse 信息和采样结果（以实际命令输出为准）。固定基准条件与结果见 [BENCHMARKS.md](BENCHMARKS.md)。

`tokens` 用于检查分词与特殊 token：

```powershell
python -m luonnotar tokens --gguf D:\models\muse-glimmer\model-ded20b3bb3e9.gguf --text "Hello" --tokens
python -m luonnotar tokens --gguf D:\models\muse-glimmer\model-ded20b3bb3e9.gguf --text "Hello" --no-bos --tokens
```

## 6. OpenAI 兼容本地服务

启动：

```powershell
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 4096 --gpu-budget-mb 3072
```

端点：

- `GET /health`（或 `/v1/health`）
- `GET /v1/models`
- `POST /v1/chat/completions`（或 `/chat/completions`）
- `OPTIONS` 返回 CORS 预检头

请求示例（非流式）：

```powershell
$body = @{
  model = "muse-glimmer-1.5:latest"
  messages = @(@{ role = "user"; content = "Reply with exactly: OK" })
  reasoning_effort = "low"
  max_tokens = 40
  temperature = 0
} | ConvertTo-Json -Depth 8

Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
```

流式请求设置 `"stream": true`；SSE 以 `data: {...}` 事件返回，并以 `[DONE]` 结束。`"stream_options": {"include_usage": true}` 可在流式末尾包含 usage；finish chunk 与 usage chunk 同时带 `timings`。

支持的请求字段：

- `messages`（必需，非空数组）：`system`、`developer`、`user`、`assistant`、`tool` 角色；`content` 可为字符串或内容分段数组（`text`、`input_text`、`output_text`、`image`、`input_image`、`image_url`）；
- `tools`、`tool_choice`：`auto`（默认）与 `none` 可用；`none` 不传工具。`required` / `any` / named function **当前明确返回 400**（无硬约束工具解码开关，不假装支持）；
- `reasoning_effort`：`low`、`medium`、`high`、`xhigh`（默认 `low`；可用请求字段显式覆盖）；
- `max_completion_tokens` 优先于 `max_tokens`，默认 2048；
- `temperature`（默认 1.0）、`top_p`（默认 0.95）、`top_k`（默认 64）、`seed`（默认 0）；
- `stop`：字符串或字符串数组；
- `stream`、`stream_options.include_usage`；
- `logprobs`、`top_logprobs`（0–20）：非流式与流式 delta 均带 token 级 logprob/top candidates；响应与请求都会使用；
- `response_format`：`text`（默认）、`json_object`、`json_schema`；后两者会解析并验证输出，无效时带纠正反馈最多重试两次，仍无效返回 400；成功时正文为规范化 JSON；
- `continue_final_message`（扩展）：最后一条消息必须是 `assistant` 且 `content` 为字符串；会预填该 assistant 的正文前缀并直接续写，跳过 reasoning 通道（不可与图片消息/`response_format` 重试混用）；
- `n`：当前仅支持 1；其他值返回 400。

响应包含 `id`、`object`、`created`、`model`、`choices`、`usage`，以及 `timings`（prefill/decode 秒数、TTFT、reused tokens）。流式正文在 `choices[0].delta`；思考内容在 `reasoning_content`；工具调用在 `tool_calls`；结束原因在 `finish_reason`；`logprobs` 在 choice/logprobs.content；`GET /v1/models/{id}` 也支持查询当前模型。

**限制**：服务对引擎访问加锁，单请求串行，不实现并发调度/连续批处理；不实现完整 OpenAI Responses/Assistants 协议；仅支持有限错误字段；图像只支持 data URL（不支持远程 URL 下载）；不支持 video/audio 输入。详见 [LIMITATIONS.md](LIMITATIONS.md)。

## 7. 环境变量

| 变量 | 作用 |
| --- | --- |
| `LUONNOTAR_GGUF` | 默认主 GGUF 路径 |
| `LUONNOTAR_MMPROJ` | 默认视觉投影器 GGUF |
| `LUONNOTAR_DFLASH` | 可选 DFlash drafter GGUF 路径，或非空值（如 `1`）显式启用默认 drafter；默认为空/关闭 |
| `LUONNOTAR_CORE_DLL` | 覆盖 `luonnotar_core.dll` 路径 |
| `LUONNOTAR_GPU` | `0`/`1` 控制是否启用 GPU 后端 |
| `LUONNOTAR_GPU_BUDGET_MB` | 默认 GPU 驻留预算（MiB） |
| `LUONNOTAR_GPU_POLICY` | `layers` 或 `rows` |
| `LUONNOTAR_XMX_PREFILL` | `0` 可关闭 XMX 批量 prefill（失败时自动回退） |
| `LUONNOTAR_XMX_TMAX` | XMX prefill chunk 上限（32..4096，默认512；越大暂存越少但需更多VRAM） |
| `LUONNOTAR_GPU_ATTENTION` | `0` 关闭 GPU attention，回退 CPU 单 query attention |
| `LUONNOTAR_SPARSE_GLOBAL` | `1` 启用 benchmark 用的检索稀疏全局 attention；真实对话默认关闭（使用全稠密全局 KV） |
| `LUONNOTAR_NO_SPARSE_GLOBAL` | `1` 强制关闭检索稀疏（即使同时设置 SPARSE_GLOBAL） |
| `LUONNOTAR_SPARSE_TAIL` / `LUONNOTAR_SPARSE_WINDOW` | 稀疏全局 attention 的稠密尾部长度（默认128）/稀有query token历史窗口半径（默认4） |
| `LUONNOTAR_LOG_CONTENT` | `1` 时才在服务 stderr 记录完整请求 JSON 和回复正文；默认只记配置/路径/计时/token 等元数据，不记录正文 |
| `LUONNOTAR_NO_DIRECT_HINT` | `1` 禁用服务在无 system/developer 消息时默认注入的“请直接回答，不要冗长内部推理”提示 |
| `LUONNOTAR_DFLASH_FIXED_K` | 默认 `1`（固定基线K）；设为 `0` 可启用DFlash历史自适应K。仅显式启用DFlash时相关 |
| `LUONNOTAR_LAYER_LIMIT`, `LUONNOTAR_SKIP_LAYERS`, `LUONNOTAR_SKIP_FFN_LAYERS`, `LUONNOTAR_FFN_KEEP_ROWS`, `LUONNOTAR_WEIGHT_MASK`, `LUONNOTAR_WEIGHT_OR`, `LUONNOTAR_MASK_FFN_ONLY`, `LUONNOTAR_WEIGHT_MASK_LAYERS`, `LUONNOTAR_NO_GPU_LINEAR`, `LUONNOTAR_FFN_OUTPUT_SCALE` | **研究用近似/GPU诊断开关，默认全部关闭**；粗粒度跳层/跳FFN/低位权重掩码均严重退化，不能用于正式服务。`MASK_FFN_ONLY`仅对FFN权重应用掩码，`WEIGHT_MASK_LAYERS`为逗号分隔的层索引白名单；`NO_GPU_LINEAR=1`让线性层走CPU而attention继续用GPU；`FFN_OUTPUT_SCALE`用于测试FFN剪枝后的残差缩放补偿（默认1.0） |
| `LUONNOTAR_FFN_DYNAMIC_GROUPS` | 研究用逐token动态FFN：门控全宽，只对按SiLU门控评分选出的前N个256神经元组计算up/down。默认0/关闭；当前短“介绍”探针在G39/G20均出现重复/乱码，不可用于正式服务 |
| `LUONNOTAR_NO_CPU_BATCH` | `1` 禁用短批次 CPU AVX-VNNI 批量路径，用于对照 |
| `LUONNOTAR_BATCH_THREADS` | 覆盖 CPU 批量内核线程数（默认自动，最多 10） |
| `LUONNOTAR_XMX_FP16` | 实验性 BF16 XMX 验证路径；比默认 CPU 批量慢，不建议日常使用 |
| `LUONNOTAR_PROFILE` / `LUONNOTAR_PROFILE_GEMM` | 输出阶段/GEMM 计时（调试） |
| `LUONNOTAR_DFLASH_NUMPY` / `LUONNOTAR_DFLASH_NUMPY_CACHE` | 使用纯 NumPy W4A16 参考 drafter/缓存（对照/调试，较慢） |
| `LUONNOTAR_DSPEC_DEBUG` | 每轮打印 DFlash 草稿/验证时间与接受数（调试） |

一般情况下只需模型相关变量或 CLI 参数；性能/调试变量不建议在正常部署中设置。

## 8. 推荐起点

- 先 `doctor --no-load`，再 `doctor` 和 `prepare`；
- 文本聊天使用 `--context 4096` 起步，确认模型/模板正常后再增大；
- 性能测试需明确记录 context、prompt/output token 数、线程数、GPU 预算与是否启用 DFlash；同一 workload 下比较；
- 如需复现正式验收数据，参数与结果见 [BENCHMARKS.md](BENCHMARKS.md)。
