# Luonnotar 文档

项目主页见 [../README.md](../README.md)，英文简介见 [../README.en.md](../README.en.md)。

> **2026-12-25 起：** Qwen4 开发已停止并归档；活跃目标是 Inkling-2-mini，默认推理
> 方向转向完整嵌入 XeStrata xe0.2.23-4；旧自研后端仅作为 Qwen4 / Mistral 5 Nano /
> Muse Glimmer 1.5 的可选历史后端。只支持这四个模型。当前需求基线见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

## 当前方向

| 文档 | 内容 |
| --- | --- |
| [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md) | 2026-12-25 后确认的四模型白名单、XeStrata 默认后端、归档与等待确认的执行顺序 |
| [XESTRATA.md](XESTRATA.md) | 已嵌入的 XeStrata xe0.2.23-4 源码、`serve-xestrata` 桥接、OpenAI 文本服务与内存约束配置（真实模型验证待完成） |

## 旧自研引擎文档（历史 / self 后端资料）

以下文档描述 2026-12-25 之前的自研引擎方向（主要是 Muse Glimmer 1.5 `0.1.0a0`），
**不再是当前活跃架构或 Inkling 的路线**；保留用于理解可选 self 后端与历史结果。

| 文档 | 内容 |
| --- | --- |
| [BUILD.md](BUILD.md) | 旧自研引擎的构建、准备模型与安装步骤 |
| [USAGE.md](USAGE.md) | 旧 CLI、会话、OpenAI 服务和参数 |
| [REQUIREMENTS.md](REQUIREMENTS.md) | 旧 v0.1 自研引擎功能范围与验收条件 |
| [ENVIRONMENT.md](ENVIRONMENT.md) | 旧阶段硬件、驱动、工具链与模型记录 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 旧 Muse Glimmer 自研引擎、LNF1、内核、KV、DFlash、视觉架构 |
| [LNF1.md](LNF1.md) | LNF1 权重缓存格式与 Q4_K group-256 重打包定义 |
| [BENCHMARKS.md](BENCHMARKS.md) | 旧自研引擎基准环境、结果、复现与数值校验 |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | 旧研究记录与后续方向 |

Qwen4 专项证据保存在 [../MoE/reports](../MoE/reports)，并已随模型归档到
`K:\models\Qwen4 35B-A3B\report\`（含 `REPORT.md` 与 `evidence/`）。

## 项目治理

| 文档 | 内容 |
| --- | --- |
| [LIMITATIONS.md](LIMITATIONS.md) | 已知限制、未验收范围与性能边界 |
| [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | 依赖、参考实现、模型权重声明 |
| [../CHANGELOG.md](../CHANGELOG.md) | 版本变更 |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | 贡献指南 |
| [../LICENSE](../LICENSE) | Apache License 2.0 全文 |
| [../NOTICE](../NOTICE) | 版权与许可提示 |

历史吞吐数据只适用于当时实测的硬件/workload，不能作为当前四模型或 Inkling 的性能承诺。
