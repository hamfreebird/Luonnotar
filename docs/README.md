# Luonnotar 文档

本目录是 Luonnotar 的正式技术文档。项目主页见 [../README.md](../README.md)，英文简介见 [../README.en.md](../README.en.md)。

## 入门

| 文档 | 内容 |
| --- | --- |
| [BUILD.md](BUILD.md) | 前置工具、构建核心、安装 Python 包、放置和准备模型 |
| [USAGE.md](USAGE.md) | CLI 子命令、会话、OpenAI 服务、参数与环境变量 |
| [REQUIREMENTS.md](REQUIREMENTS.md) | 功能范围、硬约束和 v0.1 验收条件 |
| [ENVIRONMENT.md](ENVIRONMENT.md) | 已验证的硬件、驱动、工具链和模型文件 |

## 技术细节

| 文档 | 内容 |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 模型图、LNF1、CPU/GPU 内核、KV、DFlash、视觉与前端架构 |
| [LNF1.md](LNF1.md) | 权重缓存格式与 Q4_K group-256 无损重打包定义 |
| [BENCHMARKS.md](BENCHMARKS.md) | 基准环境、结果、复现方式、数值校验 |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | 严格真实对话目标的瓶颈、近似路由/自投机实验记录与后续方向 |

## 项目治理

| 文档 | 内容 |
| --- | --- |
| [LIMITATIONS.md](LIMITATIONS.md) | 已知限制、未验收范围与性能边界 |
| [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | 依赖、参考实现、模型权重声明 |
| [../CHANGELOG.md](../CHANGELOG.md) | 版本变更 |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | 贡献指南 |
| [../LICENSE](../LICENSE) | Apache License 2.0 全文 |
| [../NOTICE](../NOTICE) | 版权与许可提示 |

> 文档中的吞吐数据只适用于实测的 Arc A750 8 GB 机器和所述 workload；通用负载与 32K/长上下文的性能边界见 [LIMITATIONS.md](LIMITATIONS.md)。
