# MoE 严格端到端验收协议

> **历史文档 / 已冻结（2026-12-25）：** Qwen4 与旧自研 MoE 阶段已停止并归档。
> 当前活跃目标为 Inkling-2-mini，默认路线为嵌入 XeStrata xe0.2.23-4；只支持
> Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 / Inkling-2-mini 四个模型。当前需求见
> 仓库 `docs/CURRENT_DIRECTION.md`。本文只作为历史/可选 self 后端资料保留。

本文件固定 2026-12-23 用户确认的目标和口径，后续不得用更容易的指标替代。

- 两模型：Mistral 5 Nano 95B-A7B Q4_K_M、Qwen4 35B-A3B Q4_K_M。
- 目标：Mistral **15 tok/s**，Qwen4 **18 tok/s**，在 **4096 与 16384**
  两种上下文下都必须达到。
- 指标：可见正文 token / 墙钟。墙钟从发出流式 HTTP SSE 请求开始到收到完整
  assistant content 与 finish 结束；包含 prefill、排队、chat template、传输；
  不含模型加载。非流式只报告，不作硬门槛。
- 不能使用 WARM_STATE、预埋答案、压缩提示或基准专用捷径。允许正常服务端
  prompt 缓存，但必须先由一个**真实生成的 prior assistant turn**建立；不使用
  `max_tokens=0` 伪造预热。
- fixture：旧研究固定三题中文真实多轮历史和问题。16K 文件与旧研究一致
  （`MoE/bench/fixtures/fixture-16k.json` 是
  `benchmarks/real_chat/fixture-16k.json` 的逐字节副本）。4K 用旧生成器
  （`scripts/bench_real_chat.py build`）与同一固定历史库/种子生成；不手写针对
  答案的内容。初始历史必须真实进入模型上下文，不跳过，不完全丢弃历史而不报告。
- 质量：不剪枝、不降权重位宽、不丢专家。允许 W4A8/INT8 激活与 FP16/BF16
  累加等数值优化；固定测试集需人工 rubric 通过，且贪心相对同模型 Q4_K_M
  参考的 top-1 一致率 ≥99%。任何会改变 greedy 输出的 CPU/GPU 路径都必须
  记录并重新做对拍。
- 硬件固定：Arc A750 8GB、i5-12490F、31.82GiB RAM、SSD/pagefile；
  不换硬件、不超频、不用云。
- 最终验收脚本/入口：`MoE/bench/strict_real_chat.py`（持续扩展）；
  输出必须保留原始逐题 JSON、SSE/服务 stderr、命令与模型哈希。

## 当前未决的实现问题

4K fixture 初始 prompt 约 2990 旧 tokenizer tokens；真实回答会把后续历史推到
4096 边界之外。必须在**不更换固定三题**的前提下，选定一个真实服务策略：
固定每题输出预算，或启用正常上下文滑动窗口；并显式记录哪种策略用于严格验收。
不能用更短/更容易的问题替代。

## 2026-12-23 晚更新（用户最新确认）

- Qwen4 全部冻结：4K已达19.107 tok/s只保留记录，Mistral达标后再恢复；最终
  目标仍保留两模型。
- 当前唯一硬目标：**Mistral 5 Nano 95B-A7B Q4_K_M**，4K与16K都必须严格
  端到端达到15 tok/s。
- 两上下文统一 **每题 max_tokens=256**；沿用旧固定三题、真实多轮历史、
  SSE可见正文/墙钟；**不使用 context shift**。
- 目标引擎必须全部自研（C++20 + DPC++/oneAPI SYCL + Level Zero；CPU可
  AVX2/FMA/F16C/AVX-VNNI），包括GGUF读取、tokenizer与HTTP服务；ggml/llama.cpp
  只允许离线参考。原GGUF只读，可生成无损sidecar重排。
- 质量参考=当前本地llama.cpp Vulkan同GGUF/前向语义；测试集=旧三题4K/16K+
  预先固定短中文prompt；逐位置top-1≥99%且人工rubric。

## 2026-12-24 更新（用户最新确认，128K目标）

- 用 **Mistral 128K上下文下15 tok/s** 替代原4K/16K验收；原4K/16K结果只保留为
  历史记录；Qwen4继续冻结，以后恢复时也按128K上下文目标18 tok/s。
- 128K指总上下文窗口 **131072 tokens**。固定负载保留旧固定三题/真实多轮历史，
  并在历史前附加一份由仓库已有中文文档/报告汇编成的固定中文长文档；文档长度
  按剩余预算确定，使文档+旧历史+问题+max_tokens256不超过131072。
- 其他口径不变：严格SSE、旧三题、每题max_tokens=256、不用context shift、
  可见正文/墙钟；人工rubric与top1参考不变。
- **只有Q1冷启动**：Q1从冷状态开始，必须完整prefill该128K上下文再生成；
  15 tok/s口径为 `(prefill tokens + 生成 tokens) / 总墙钟 ≥ 15`，并同时报告
  可见生成tok/s。Q2/Q3正常prompt caching，从各自请求到SSE结束，按相同口径
  报告总tokens/墙钟与可见tok/s。
- 128K固定fixture已冻结：`MoE/bench/fixtures/fixture-128k.json`，构造脚本
  `MoE/bench/build_fixture_128k.py`；总窗口131072，Q1 prompt=130048 tokens，
  预留headroom1024（覆盖三题各256输出与Q2/Q3问题）；文档250215字符，
  sha256 `a9ca5b6ff434a26b0e36483d25f7100c8309ea24c7441f52d6c4362c74b3db37`。
  旧16K fixture的290条历史与三道问题原样保留；128K长文档以user消息前附，
  不设warm轮；Q1为冷请求，Q2/Q3追加真实生成答案后正常缓存。

## 2026-12-24 最新更新（用户确认，Prefill/Decode 独立门槛）

- 用两个独立门槛替代旧综合 `(prefill+生成 tokens)/总墙钟 >=15 tok/s`：
  **128K MISTRAL PREFILL >= 221.1 tok/s 且 DECODE >= 15.4 tok/s**。
- 固定负载/SSE/质量口径全部不变：fixture-128k（131072窗口，Q1 prompt
  130048），Q1冷、Q2/Q3正常prompt caching、每题max_tokens=256、不用context
  shift、严格SSE/可见正文+墙钟、逐位置top1>=99%+人工rubric。
- 新门槛**只硬性验收Q1冷请求**。Q2/Q3继续报告缓存命中、增量prefill、
  decode与完整SSE墙钟，不作为新P/D硬门禁。
- Prefill计时：严格HTTP冷Q1，从服务器收到请求开始（含模板/tokenizer/传输
  开销）到prompt前向完成且**首个可见token就绪**；`Prefill=prompt_tokens/该
  prefill阶段时间 >=221.1`。Q1 prompt_tokens=130048。
- Decode计时：同一请求首token就绪之后到最终可见token完成/SSE结束的间隔；
  `Decode=(completion_tokens-1)/该间隔 >=15.4`。max_tokens256时分子为255。
- 当前用户要求：先做递增前缀长度分段基线，再跑完整128K严格Q1基线，之后再
  优化；不得先把目标标complete。
- Qwen4继续冻结；以后恢复也采用新Prefill/Decode形式门槛，具体数值待用户
  另行定义。

## 2026-12-25 更新：Qwen4 恢复

- Qwen4 恢复开发，工作分支改为 `master`。用户确认的新目标是
  **16K 固定三题每题 ≥20 tok/s，随后 128K 固定三题每题 ≥10 tok/s**，
  取代本文件中的 Qwen4 旧目标；4K 仅作诊断。
- 统一口径为“可见正文 token / 总墙钟”；16K 沿用真实 prior-turn 建立正常
  缓存后的三题，128K 的 Q1 必须冷启动完整 prefill+生成。固定
  `max_tokens=512`、`reasoning_effort=off`、greedy；每题单独达标。
- 完整规定见 [QWEN4_STRICT_PROTOCOL.md](QWEN4_STRICT_PROTOCOL.md)。
- Mistral 阶段已停止并归档，本文件其余 Mistral 记录为历史。
