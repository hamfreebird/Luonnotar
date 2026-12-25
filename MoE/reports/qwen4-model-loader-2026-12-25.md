# Qwen4 自研模型加载与张量布局（2026-12-25）

> **已归档 / 冻结（2026-12-25）：** Qwen4 自研模型开发已停止，模型与框架归档到
> `K:\models\Qwen4 35B-A3B`。本报告只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

## 已完成

- `MoE/runtime/include/luonnotar/qwen4_model.hpp` +
  `src/qwen4_model.cpp`：从原 GGUF 读取并校验 `qwen4exp` 的 hparams；
  40 个主干 block（前 40 个）逐层绑定注意力/GDN、hyper-connection、MoE、
PLE 张量；NextN block 40 暂不作为主前向的一部分加载。
- `MoE/runtime/tools/qwen4_info.cpp`（`luonnotar_qwen4_info.exe`）：
  运行后验证：
  - 主干预计算 30 个 GDN/SSM 层 + 10 个 full-attention/QSA 层；
  - PLE 只在 block 1；PLE 表 160,003,584 行 × 128 维 Q5_0；
  - 每层 256 个路由专家 top-8 + 共享专家；
  - Q1 所需的 ssm `conv_dim=8192`、`key_dim=2048`、`value_dim=4096`；
  - 文件 mmap 总长等于 36,078,191,648 字节。
- 自研量化枚举补充 **BF16**（GGML type 30）；`quant_cpu` 实现位转换反量化，
  `linalg::type_from_gguf` 支持。Qwen4 的 22 个 BF16 张量（主要 indexer q/k
  projection，共 28.8MB）现在可由自研算子路径读取；SYCL 尚未加速 BF16，
  初期自动走 CPU 回退。
- 全量 CPU runtime 目标增量重建成功（`build_exit=0`），现有 31 项离线
  pytest 通过；Qwen4 tokenizer 20 样例 + 16K/128K 完整 prompt 对拍精确一致。

## 下一步

按 llama.cpp `src/models/qwen4exp.cpp` 与 `delta-net-base.cpp` 的数学语义，
实现 `qwen4_session` 的单 token CPU 参考前向：embedding → 40 层
HC/GDN/QSA/共享+路由 MoE → 最终 HC head → output head；先做短 prompt
logits/top-1 对拍，再扩展到 GDN 状态、V cache、QSA indexer、PLE n-gram
状态与批量 prefill，最后迁移 SYCL 达标。

本次只验证加载/布局，不声称模型前向已可运行或质量已通过。
