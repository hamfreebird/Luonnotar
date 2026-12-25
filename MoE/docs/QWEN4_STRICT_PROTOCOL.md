# Qwen4 严格端到端验收协议（2026-12-25 确认）

> **归档 / 冻结（2026-12-25）：** Qwen4 自研模型开发已停止并归档到
> `K:\models\Qwen4 35B-A3B`；本协议只作为历史验收口径保留，不再驱动活跃开发。
> 当前四模型白名单与 XeStrata 默认后端方向见仓库 `docs/CURRENT_DIRECTION.md`。

本协议适用于 Qwen4 35B-A3B Q4_K_M 自研引擎开发。它取代此前 Qwen4 的
4K/16K ≥18 tok/s 目标；Mistral 阶段已归档，不再作为活动目标。

## 模型与硬件（固定）

- 模型：`D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf`
- 大小：36,078,191,648 字节；Q4_K_M；GGUF 架构 `qwen4exp`。
- 完整 SHA-256：`daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5`。
- 硬件：Intel Arc A750（8 GB 级显存）+ i5-12490F + 32 GB RAM + 本地
  SSD/pagefile。不换硬件、不超频、不用云。
- 模型权重只读；不得为提速修改、重打包原 GGUF。可使用独立、无损 sidecar，
  但必须能由原权重和公开/仓库内生成步骤复现。

## 实现边界

- 最终验收必须由 Luonnotar 自研 C++20 + DPC++/oneAPI SYCL 引擎完成；
  `MoE/runtime`、tokenizer、chat 模板、HTTP SSE 服务均属于此框架。
- 允许继续复用仓库内已授权的 `MoE/third_party/XeStrata-xe0.2.23-4` 源码/
  算法并保留 LGPL/MIT 声明及来源说明。复用代码仍须接入 Luonnotar 自己的
  可复现构建和验收入口。
- llama.cpp 只允许作离线基线、质量/数值参考与 fixture 制作辅助，不得作为
  Qwen4 最终验收执行路径。
- 操作在 `master` 分支持续提交并推送；归档冻结目录不改。

## 目标

1. **16K 上下文：固定三题每题 ≥ 20 tok/s**（先达成）。
2. **128K 上下文：固定三题每题 ≥ 10 tok/s**（16K 达标后继续）。

4K 不作为验收门槛，只作诊断/冒烟。

### 速度口径（严格端到端）

- 分子：服务端用自身 tokenizer 对 assistant `content` 统计的**可见正文
  token 数**；不把 reasoning token 计入分子。usage 仅并列报告。
- 分母：从客户端发出流式 HTTP 请求前到收到该题 `finish_reason`/SSE 结束的
  完整墙钟；包含聊天模板、tokenizer、排队、prefill、decode、网络/SSE 传输。
- 不包含模型加载。硬目标是流式 SSE。
- 每题单独达到门槛；三题全部达到才算该上下文达标，同时报告均值、每题
  首可见 token 时间、prefill/decode 分项与 finish_reason。
- 固定 `temperature=0`（贪心）、关闭 thinking（`reasoning_effort=off`）、
  `max_tokens=512`。回答应自然 EOS；任何 `finish_reason=length` 必须单列
  并视为截断，不能冒充自然完成。

## 固定负载与缓存规则

### 16K

- 使用现有 `MoE/bench/fixtures/fixture-16k.json`，不改文本、历史和三题。
- 先发 `warm_prompt`，由模型**真实生成** assistant 回答并追加到会话；再由
  同一会话顺序提出固定三题，每题把上一题真实生成的可见正文追加为历史。
- 允许正常服务端 prompt cache（包括按真实 token id 续写的会话缓存）；
  必须由真实生成轮次建立。禁止 WARM_STATE、`max_tokens=0` 伪造预热、
  预埋答案、压缩提示或改题。

### 128K

- 固定长文档来自仓库既有中文文档/报告；保留旧 16K fixture 的真实历史与
  旧三题。按 Qwen4 tokenizer 重新裁切，使总窗口为 **131072 tokens**；冻结
  文本、构造脚本、token 计数与 SHA-256。
- Q1 必须是新服务/空缓存上的冷请求：完整 128K prompt prefill + 生成都要
  计入严格端到端墙钟。
- Q2/Q3 追加真实生成的 Q1/Q2 回答，使用正常 prompt cache；禁止
  context shift、WARM_STATE 或伪造预热。
- 裁切时为三题各 512 输出和后续问题保留足够空间，确保三题都无需
  context shift 即可完成；最终 headroom 与逐题实测 token 数写入 fixture。

## 质量约束

- 保留完整 Q4_K_M 权重和原计算语义：不剪枝、不降权重位宽、不丢专家。
- 允许 W4A8/INT8 激活、FP16/BF16 累加、融合、缓存/预取/调度等数值可验证
  的优化；任何改变贪心轨迹的路径必须重新对拍并记录。
- 质量参考：同模型、同 Q4_K_M 权重的本地 llama.cpp 前向/贪心输出。
  固定测试集要求逐位置 top-1 一致率 ≥99%，并通过固定测试集人工 rubric。
- 禁止用有损近似注意力（如丢弃真实历史 token）或降低输出跨度；允许在
  质量门禁证明等价/达标范围内的数值优化。

## 当前阶段顺序

1. 冻结 Qwen4 128K fixture 与严格 harness。
2. 完成 Qwen4 `qwen4exp` 自研路径：模型加载、tokenizer/模板、完整前向
   与参考对拍。
3. 做 SYCL 内核/分层内存/缓存优化，先达到 16K 每题 ≥20 tok/s。
4. 扩展并达到 128K 每题 ≥10 tok/s。
5. 完成全量质量门禁、原始 SSE 证据和复现文档。
