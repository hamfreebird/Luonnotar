# Luonnotar MoE 研究（历史与归档）

> **2026-12-25 方向变更：** Qwen4 自研模型开发已停止并归档到
> `K:\models\Qwen4 35B-A3B`；Mistral 5 Nano 已归档到 `K:\models\Mistral 5 nano`。
> 活跃研究目标转为 **Inkling-2-mini**，推理路线转为完整嵌入
> XeStrata xe0.2.23-4。当前四模型白名单与确认后的需求见
> [../docs/CURRENT_DIRECTION.md](../docs/CURRENT_DIRECTION.md)。

## 当前状态

- **支持白名单（仅四个）**：Qwen4 35B-A3B、Mistral 5 Nano 95B-A7B、
  Muse Glimmer 1.5 30B、Inkling-2-mini。
- **Qwen4**：已归档、冻结；不再开发。归档包含模型、源码快照、report 和
  SHA256 清单；最后状态见
  `K:\models\Qwen4 35B-A3B\report\REPORT.md`。
- **Mistral 5 Nano / Muse Glimmer 1.5**：各自已归档于 `K:\models` 下同名目录。
- **Inkling-2-mini**：正在用户控制下下载，目录为
  `D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b`；不终止/重启/修改下载。
  在归档与文档改造完成后需等用户明确确认，才继续 Inkling/XeStrata 验证。
- **后端**：XeStrata（本地源码 `xe0.2.23-4`）作为默认后端完整嵌入 Luonnotar；
  Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 的旧自研实现保留为可选 `self` 后端。
  XeStrata 嵌入尚未实现；不要把方向当成已验证结果。

## 这里保留的历史资料

本目录下的 `runtime/`、`third_party/`、`docs/`、`reports/`、`scripts/`、`tests/`
是 Qwen4/Mistral 阶段的自研研究与证据，保留用于归档复现和可选 self 后端：

- [Qwen4 严格协议（历史）](docs/QWEN4_STRICT_PROTOCOL.md)
- [Mistral 阶段协议（历史）](docs/STRICT_PROTOCOL.md)
- [Qwen4 SYCL 阶段证据](reports/qwen4-sycl-2026-12-25.md)
- [Qwen4 基线报告](reports/qwen4-baseline-2026-12-25/REPORT.md)
- [旧 MoE 架构](docs/ARCHITECTURE.md)

Qwen4 的最终归档报告在
`K:\models\Qwen4 35B-A3B\report\REPORT.md`；归档源码快照在
`K:\models\Qwen4 35B-A3B\Luonnotar\`。归档分支为
`archive/qwen4-2026-12-25`，其中包含暂停时未验证的 grouped-expert GEMV/gather
实验 WIP；该 WIP 不代表截止已验证的成果。

## 不要误解

- 上方链接的协议和数字属于历史，不是当前四模型或 Inkling 的性能承诺。
- `MoE/runtime` 自研底层引擎是旧模型的可选后端，不是 Inkling 的自研路线。
- 本目录不证明 XeStrata 嵌入已完成，也不证明 Inkling 已下载或已验证。
