# Luonnotar

> **当前状态（2026-12-26）：** Qwen4 模型开发已停止并归档；Luonnotar 的活跃研究目标转向
> **Inkling-2-mini（`inkling-2-mini:26b-a5b`，下载完成，已审计）**。推理路径转向**完整嵌入
> XeStrata xe0.2.23-4 引擎**，作为默认后端；不再为 Inkling 新写自研底层内核。
> Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 的旧自研底层引擎保留为**可选后端**。
> 完整需求基线见 [docs/CURRENT_DIRECTION.md](docs/CURRENT_DIRECTION.md)。

## 支持模型白名单（仅四个）

| 模型 | 状态 | 默认/可用推理路径 | 说明 |
| --- | --- | --- | --- |
| **Inkling-2-mini**（`inkling-2-mini:26b-a5b`） | **活跃研究目标** | XeStrata（唯一路线） | 下载完成并审计；自编 xe0.2.23-4 的 262,144 上下文服务在 A750 上**可用（但未验证）**；基本 OpenAI 文本接口与 11,021-token prompt 已实测，完整 262K prompt 未验证；详见 [docs/XESTRATA.md](docs/XESTRATA.md) |
| **Qwen4 35B-A3B**（Q4_K_M） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 归档：`K:\models\Qwen4 35B-A3B` |
| **Mistral 5 Nano 95B-A7B**（Q4_K_M） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 归档：`K:\models\Mistral 5 nano` |
| **Muse Glimmer 1.5 30B**（Q4_K / INT4） | 已归档、冻结 | XeStrata 默认；旧自研后端可选（冻结） | 归档：`K:\models\Muse Glimmer 1.5` |

**Luonnotar 只登记/支持以上四个模型。** Inkling-2-mini 的 XeStrata 嵌入已经能以
262,144 上下文配置启动并生成文本；按用户 2026-12-26 的决定，**完整 262K prompt
取消验证**，服务标注为**“可用（但未验证）”**。已验证范围见
[docs/XESTRATA.md](docs/XESTRATA.md)。不要把旧的 Qwen4/Mistral/Muse 数字当成四模型
当前性能。

## 当前方向

- **XeStrata 默认后端**：固定本地源码 `third_party/XeStrata-xe0.2.23-4`
  （`xe0.2.23-4`，来源见 `LUONNOTAR_VENDOR.md`）；Luonnotar 负责模型
  清单、前端接口、测试、基准与文档。
- **自研后端可选**：旧 Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 的自研实现保留为
  显式可选后端（目标行为是默认 XeStrata，显式开关切回 `self`）；具体 CLI/配置字段
  在嵌入实现时落地。
- **归档文件**：
  - [Qwen4 归档说明](<K:/models/Qwen4 35B-A3B/README_ARCHIVE.md>)
  - [Mistral 5 Nano 归档说明](<K:/models/Mistral 5 nano/README_ARCHIVE.md>)
  - [Muse Glimmer 1.5 归档说明](<K:/models/Muse Glimmer 1.5/README_ARCHIVE.md>)
- **当前执行顺序**：归档、文档改造、Inkling 下载/审计、A750 自编引擎与 256K
  READY 服务已完成；262,144 上下文**可用（但未验证）**，完整 262K prompt 按用户
  决定取消验证；项目根目录的 `start-inkling.bat` 提供启动入口。
  内存口径：激活参数全在 VRAM，其余参数在 RAM；KV/state 优先 VRAM、可溢到 RAM；
  全程不读 SSD/模型文件、不用 pagefile；初步不设速度门槛。

## 仓库和旧文档怎么读

Luonnotar 继续作为模型管理、前端、测试、基准和文档工程存在。仓库内的旧
`MoE/runtime` 自研 C++20/DPC++ 实现、`docs/` 中 Muse Glimmer 时代的引擎文档，
以及 `MoE/reports/` 下的研究记录都保留为历史/可选后端资料；它们**不是** Inkling 的
自研引擎承诺。Qwen4 最末状态见
[Qwen4 归档报告](<K:/models/Qwen4 35B-A3B/report/REPORT.md>)，其暂停时的未验证 WIP
保存在归档分支 `archive/qwen4-2026-12-25`（提交 `684fec2`），父提交为 `b1c3929`。

## 文档入口

- [当前方向与确认后的需求](docs/CURRENT_DIRECTION.md)
- [XeStrata 后端与 `serve-xestrata` 入口](docs/XESTRATA.md)
- [文档索引](docs/README.md)
- [Qwen4 自研阶段证据（历史）](MoE/reports/qwen4-sycl-2026-12-25.md)
- [Mistral/MoE 研究目录（历史）](MoE/README.md)

## 许可

Luonnotar 源码与文档采用 Apache License 2.0（Copyright (c) 2026 hamfreebird），
见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。模型权重及辅助文件不随仓库分发；XeStrata
及旧版第三方依赖的声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
