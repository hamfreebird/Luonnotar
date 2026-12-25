# 当前方向（2026-12-25 起）

本文件是 Luonnotar 在 2026-12-25 方向调整后的需求基线。它覆盖旧 README、旧自研引擎
架构文档中与当前研究方向冲突的描述；历史报告仍保留在仓库中，但已冻结。

## 1. 一句话状态

- **Qwen4 开发已停止并归档。**
- **活跃研究目标是 `inkling-2-mini:26b-a5b`（下载完成并审计）。**
- **推理路径转向复用 XeStrata 推理引擎；不再为 Inkling 新写自研底层内核。**
- **XeStrata 以本地固定源码 `xe0.2.23-4` 完整嵌入 Luonnotar 工程，作为默认后端。**
- **旧自研底层引擎保留为可选后端，供此前模型和归档复现使用。**

## 2. 支持模型白名单（仅四个）

Luonnotar 只登记/支持下面四个模型；其他模型不在本项目的支持范围内。

| 模型 | 当前状态 | 默认/可用推理路径 | 说明 |
| --- | --- | --- | --- |
| **Inkling-2-mini**（`inkling-2-mini:26b-a5b`） | 活跃研究目标 | XeStrata（唯一路线） | 下载完成并审计；A750 自编 xe0.2.23-4 的 262,144 上下文服务**可用（但未验证）**；完整 262K prompt 按用户决定取消验证，见 docs/XESTRATA.md |
| **Qwen4 35B-A3B**（Q4_K_M） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 不再开发 Qwen4；归档在 `K:\models\Qwen4 35B-A3B` |
| **Mistral 5 Nano 95B-A7B**（Q4_K_M） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 归档在 `K:\models\Mistral 5 nano` |
| **Muse Glimmer 1.5 30B**（Q4_K / INT4） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 归档在 `K:\models\Muse Glimmer 1.5` |

XeStrata 已嵌入 Luonnotar，262,144 上下文配置**可用（但未验证）**：基本服务、
11,021-token prompt 与启动/内存计划已实测；按用户 2026-12-26 的决定，完整 262K
prompt 取消验证。详见 [XESTRATA.md](XESTRATA.md)。旧自研引擎只对上述旧三个模型有
历史实现，且 Qwen4 自研实现随 Qwen4 一起冻结，不再主动修复或优化。Inkling 不新增
自研底层引擎。

## 3. 已确认的决定

1. **Qwen4 与 Luonnotar 框架归档**
   - 采用既有 Mistral/Muse 归档结构：`K:\models\Qwen4 35B-A3B\` 下设
     `README_ARCHIVE.md`、`SHA256SUMS.txt`、`report/`、`Luonnotar/`、模型原始文件；
     源码快照为 `git archive`（无 `.git`），只补入自研构建快照，不复制大体积第三方源码。
   - 归档是**复制**，D: 原权重与原始工作区保留。
   - 当前未提交的 Qwen4 分组专家 GEMV/gather 实验保存到独立归档分支
     `archive/qwen4-2026-12-25`（提交 `684fec2`），其父提交为
     `b1c3929`；master 继续用于新方向。该 WIP 未验证，不代表成果。
2. **新方向与后端**
   - XeStrata 版本固定为仓库内完整源码 `third_party/XeStrata-xe0.2.23-4`
     （`xe0.2.23-4`）。
   - 接入方式为**完整嵌入 Luonnotar 工程**，默认后端由 XeStrata 提供；Luonnotar 保留
     模型清单、前端、测试、基准和文档职责。
   - 旧自研后端保留，作为显式可选后端（目标为默认 XeStrata，使用显式开关切回
     self；具体 CLI/配置字段在嵌入实现时落地）。
3. **Inkling**
   - 下载目录：`D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b`；下载已完成
     （17,627,940,768 字节，SHA-256 cbdf3fa9…a81af4），原文件保持不动。
   - 归档与文档改造已完成并上报；用户进一步明确：**Inkling 下载完成后直接推进
     256K 目标与 XeStrata 嵌入，无需再次询问确认**；下载完成前不触碰下载进程/文件，
     可先做 XeStrata 源码嵌入准备。
4. **文档**
   - 主文档更新为新方向并明确四模型白名单；历史报告保留原文，增加归档/冻结提示。
   - 旧 Muse Glimmer 的 `0.1.0a0` 自研引擎文档仍可作为历史/self 后端资料阅读，但
     不再是当前架构目标。

## 3.1 Inkling 下载完成后的新增明确要求（2026-12-25 再次确认）

- **上下文**：直接冲击 **256K = 262,144 tokens**；硬件仍固定 A750 8GB VRAM +
  i5-12490F + 32GB RAM（Windows 11）。
- **参数驻留**：按 token 路由的 MoE 激活布局——本轮 top-k 激活专家和
  dense/shared/attention 等激活参数全部在 VRAM；未被选中的专家常驻 RAM，
  需要时在 RAM → VRAM 间搬运当前激活专家。**不得从 SSD 读取模型权重。**
- **KV/状态**：256K 的 KV/state 优先 VRAM，允许溢出到 RAM，但绝不落 SSD/pagefile。
- **无 SSD 溢出**：模型加载后所有权重都在 VRAM+RAM；从发起请求到完成的推理过程
  中不读 GGUF/模型文件、不使用 pagefile/swap，临时缓冲也在 VRAM/RAM。
- **首个交付**：完整可用的 OpenAI 兼容文本服务——`/v1/models`、
  `/v1/chat/completions`（stream=true/false，SSE）、`/health`；支持
  system/user/assistant messages、`max_tokens`、`temperature`、`top_p`、`stop`。
  **首个版本不含 tools/function calling、vision、embeddings。**
- **速度**：初步开发不设速度门槛，先保证正确、完整、服务可用和上述内存约束；
  下载完成后直接开始，不再等待额外的“继续”确认。

## 4. 当前实现事实（避免把方向写成已完成）

- 归档前的 Qwen4 自研研究没有达到严格 16K/128K 速度目标、QSA sparse 设备路径或
  top-1≥99% 门禁；详见归档报告和 `MoE/reports`。
- XeStrata xe0.2.23-4 完整源码已纳入 `third_party/XeStrata-xe0.2.23-4`；
  自编 A750 引擎（含 IQ4_NL gate/up 补丁、FileExpertSource 可读补丁）已以 262,144
  上下文 READY。`/health`、`/v1/models`、非流式/流式短生成、11,021-token 长 prompt
  已通过；Elastic KV 在实测中只启用 VRAM+RAM 层。**完整 262K prompt 未验证**：
  首轮在 75,776 tokens 遇到 device-lost；预分配后已跑过 76,288、到 90,624 tokens
  后按用户要求停止。项目将该服务标记为“可用（但未验证）”，详见
  [XESTRATA.md](XESTRATA.md)。
- Inkling GGUF 已审计：inkling2_loop、24 层、128 experts/top-8、原生上下文
  1,048,576；专家为 IQ4_NL，主体为 Q8_0。
- 旧自研后端（Qwen4 CPU/SYCL 参考、Mistral 5 nano、Muse Glimmer 1.5）不构成
  Inkling 的自研引擎承诺。

## 5. 目录与归档入口

- [顶层 README](../README.md) / [English README](../README.en.md)
- Qwen4 归档：`K:\models\Qwen4 35B-A3B\README_ARCHIVE.md`
- Mistral 5 Nano 归档：`K:\models\Mistral 5 nano\README_ARCHIVE.md`
- Muse Glimmer 1.5 归档：`K:\models\Muse Glimmer 1.5\README_ARCHIVE.md`
- [文档索引](README.md)
