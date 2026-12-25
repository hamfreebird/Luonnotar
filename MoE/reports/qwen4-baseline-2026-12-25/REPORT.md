# Qwen4 阶段重启与基线（2026-12-25）

> **已归档 / 冻结（2026-12-25）：** Qwen4 自研模型开发已停止，模型与框架归档到
> `K:\models\Qwen4 35B-A3B`。本报告只保留历史证据；当前方向见
> 仓库 `docs/CURRENT_DIRECTION.md`。

## 已确认的目标与口径

2026-12-25 用户确认：Qwen4 35B-A3B Q4_K_M 恢复开发，并取代此前的 4K/16K
≥18 tok/s 目标。完整需求见
[QWEN4_STRICT_PROTOCOL.md](../../docs/QWEN4_STRICT_PROTOCOL.md)。要点：

- **最终引擎必须是 Luonnotar 自研 C++20 + DPC++/oneAPI SYCL 路径**；允许复用
  已授权的 XeStrata 源码/算法。llama.cpp 只作基线、参考和质量对照。
- **16K 先达成：固定三题每题可见正文 token / 总墙钟 ≥ 20 tok/s**。
- **128K 后达成：固定三题每题 ≥ 10 tok/s**；Q1 冷启动（完整 128K prefill
  也计入墙钟），Q2/Q3 正常缓存。
- 固定 `temperature=0`、thinking off、`max_tokens=512`；回答应自然 EOS，
  `finish_reason=length` 单列为截断。每题单独达标，三题全部达标才算通过。
- 完整权重、不剪枝、不降位、不丢专家；相对同 Q4_K_M llama.cpp 参考逐位置
  top-1 ≥99% 并通过人工 rubric。

## Qwen4 架构审计（只读）

[Qwen4 审计报告](../qwen4-audit-2026-12-25.md) 和
[JSON](../qwen4-audit-2026-12-25.json) 已冻结：

- `qwen4exp`，36,078,191,648 字节，912 张张量，41 blocks（40 主干 + 1 NextN）。
- 主干 **30 个 recurrent/SSM 层 + 10 个 full-attention 层**（3,7,...,39）；
  NextN 位于 block 40。
- 所有 41 blocks 都带 256 个路由专家、top-8 + 共享专家；hidden 2048，
  expert FFN 512；另有 4-stream hyper-connection 与 PLE/ngram 表。
- 路由专家载荷 **20,025,704,448 字节**；PLE 相关张量 **14,092,275,712 字节**
  （Q5_0 行表，必须稀疏读取）；张量总长与文件大小逐字节对齐。
- 现有 `MoE/runtime` 是 Mistral `nemochonk` 专用实现，Qwen4 需要新增完整
  `qwen4exp` 图、tokenizer/模板、SSM/QSA/PLE/超连接与 SYCL 内存/内核路径。

## 冻结的 Qwen4 128K fixture

[build_qwen4_fixture_128k.py](../../bench/build_qwen4_fixture_128k.py) 生成并
冻结了 [fixture-128k-qwen4.json](../../bench/fixtures/fixture-128k-qwen4.json)：

- 使用旧 `fixture-128k.json` 的同一份长文档、290 条真实历史与旧三题；
  不新增/替换问题。
- 用 Qwen4 的 tokenizer 和 chat template（`reasoning_effort=off`）重新裁切
  文档，只取能放入 `131072 - 2048` 的最长字符前缀。
- 结果：文档 246,722 字符，sha256
  `6f1ad98d8c27abe959b7351c8445daf0680676e77a3c3f32154db3855d373a86`；
  Q1 prompt **129,024 tokens**，headroom **2,048 tokens**。
- 3×512 输出 + Q2/Q3 问题及模板的最坏情况估计 130,638 tokens，仍在 131,072
  内。16K 仍使用原 `fixture-16k.json`。
- 构造仅用 llama.cpp 的离线 `llama-tokenize` 做计数；自研引擎将有自己的
  Qwen4 tokenizer。构造脚本用旧 16K 已知 Q4 记录 `prompt_tokens=14903`
  做了模板/分词器回归检查。

## 当前 llama.cpp 基线（仅参考，不是自研结果）

### 历史最佳记录

- 4K：19.107 tok/s（旧 `max_tokens=256`，仅保留为诊断）。
- 16K：**16.400 tok/s** 三题均值（token-id 会话 `/completion`，
  `-cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.95`，max_tokens512；
  旧 `strict-baseline` 报告）。
- 128K：从未实际跑过。

### 本次 fresh 16K chat 路径对照

2026-12-25 用本地 `MoE/vendor/llama-build-vulkan/bin/llama-server.exe`
（1.1.1-dev, d8b3dd8）按新口径跑：

```
llama-server -m Qwen4 -c 16384 -t 8 --parallel 1 --no-webui \
  -cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.95

python MoE/bench/strict_real_chat.py --fixture MoE/bench/fixtures/fixture-16k.json \
  --port 18085 --reasoning-effort off --max-tokens 512 --warm-max-tokens 512 \
  --target-tok-s 20 --out .../raw/qwen4-16k-strict-max512.json
```

| 题 | 可见 token | 墙钟 s | 可见 tok/s | prompt_n | cache_n | decode tok/s | finish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q1 | 296 | 31.105 | 9.516 | 43 | 14860 | 10.16 | stop |
| Q2 | 241 | 27.692 | 8.703 | 252 | 14982 | 10.26 | stop |
| Q3 | 273 | 26.944 | 10.132 | 35 | 15475 | 10.72 | stop |
| 均值 | | | **9.450** | | | | |

三题均未达到 20 tok/s；全部 `stop`、无 reasoning 内容。原始 JSON：
[qwen4-16k-strict-max512.json](raw/qwen4-16k-strict-max512.json)；
服务日志：[server-qwen4-35b-a3b-16384.err.log](raw/server-qwen4-35b-a3b-16384.err.log)；
原始 stdout：[server-qwen4-35b-a3b-16384.out.log](raw/server-qwen4-35b-a3b-16384.out.log)。

**说明：** 这次 fresh 运行显著慢于历史 16.400 tok/s（历史 chat+hybrid
checkpoint 为 16.388；本次 decode 约 10 tok/s 对历史约 17–18 tok/s）。
命令/权重/口径相同点是 `-cmoe`、3GiB cache、share0.95、8 threads；
未复现历史数字，怀疑当前机器状态或二进制/构建差异，尚无定论。该数字只
作为本次运行的观测，不能替代历史最佳参考，也不是自研引擎成绩。

## 下一步

1. 在 `MoE/runtime` 新增 Qwen4 `qwen4exp` 模型/张量加载与 tokenizer/模板。
2. 按 llama.cpp `qwen4exp` 与仓库内 XeStrata 参考实现 CPU 完整前向，先做
   top-1/logits 对拍。
3. 将热点迁移到 SYCL/A750，复用已有量化 GEMM/MoE 基础与 XeStrata 算法；
   重点解决 20GB 路由专家、14GB PLE 行表、128K QSA/KV 的内存与带宽约束。
4. 16K 每题 ≥20 tok/s 后再执行 128K 冷 Q1 和三题全量严格验收；补全质量
   门禁。
