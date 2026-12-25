# mistral-5-nano:95b-a7b-q4_K_M 只读模型审计

> **历史 / 冻结（2026-12-25）：** Mistral 5 Nano 旧自研研究已停止并归档到
> `K:\models\Mistral 5 nano`；当前活跃目标为 Inkling-2-mini + 嵌入 XeStrata。
> 本文只保留历史证据；当前方向见仓库 `docs/CURRENT_DIRECTION.md`。

本文件由 `MoE/tools/audit_model.py` 从下载中的 `.gguf.part` 只读解析生成。只可信已完成连续分块覆盖的前缀；不读取/修改权重 payload，不停止下载。

## 1. 快照与头部

- GGUF v3，1075 个张量；metadata 结束于字节 19,182,566，tensor info 结束于 19,268,626，data_offset=19,268,640。
- 索引推得完整布局总长 **53,016,190,400 字节**；Ollama manifest 大小 **53,016,190,400 字节**；匹配：**True**。
- 仅索引的权重 payload 共 52,996,917,292 字节；张量偏移对齐缝隙合计 4,468 字节，末尾逻辑地址 53,016,190,400。
- 张量参数元素总数 **98,492,739,727**（包含 embedding/输出/NextN 等）。

## 2. 真实架构（来自 GGUF metadata 与张量表，不来自模型名）

- 架构：`nemochonk`，名称 `NemoChonk Nano 95B A7B Preview`，大小标签 `95B-A7B`。
- 41 个 block（含 1 个 NextN/MTP block），embedding 3072，vocab 262144，context_length 1048576。
- 混合序列模型：32 个 GDP 层（`ssm_a` + `ssm_conv1d` + `ssm_alpha/beta`）、8 个 DSA 稀疏注意力层（`indexer.*`；MQA KV heads=1，16 Q heads，head_dim=256；top_k=2048），另有 1 个 NextN block（第40块）自身带 DSA + MoE。
- 宽残差：`hyper_connection.count=3`；router bias 空间 `score`，gating_func=2，expert_weights_scale=3.1600000858306885，expert_weights_norm=True。
- 稠密 FFN 位于 layers [0, 1, 38, 39]（宽 [(0, 12288), (1, 12288), (38, 12288), (39, 12288)]）；只有 GDP 无 FFN 的层：[2, 6, 11, 16, 21, 26, 31, 35]。
- MoE：512 路由专家，top-10 + 1 共享专家；latent 维度 768，路由专家 FFN 宽 [4096]。
- 路由 MoE 层：28 个 trunk 层 + NextN layer(s) [40]。

## 3. 张量类型与体积

| 类型 | 张量数 | 元素数 | 索引字节 |
| --- | ---: | ---: | ---: |
| MXFP4 | 58 | 93,415,538,688 | 49,627,004,928 |
| Q4_K | 375 | 3,678,646,272 | 2,069,238,528 |
| Q6_K | 39 | 1,350,303,744 | 1,107,671,040 |
| F32 | 531 | 48,250,375 | 193,001,500 |
| F16 | 72 | 648 | 1,296 |

- **MXFP4（type id 39）路由专家占 49,627,004,928 字节**，是模型体积的绝对主体；每 expert 的 up+down 对 = **3,342,336 字节**（up 1,671,168 + down 1,671,168）。
- 单次普通 trunk token 的 top-10 路由专家至少需读取约 **935,854,080 字节**（假设每层选中的专家不重复；不含共享专家、latent/dense 矩阵、输出头、GDP/DSA 参数和激活）。
- 非路由权重约 3,369,912,364 字节；NextN block 全量 1,764,698,880 字节。
- `type id 39` 经公开 GGML 类型定义与 17 字节/32 元素的张量偏移双重核对为 MXFP4；Q4_K=144B/256、Q6_K=210B/256。

## 4. 对推理系统设计的直接含义

- **不是普通 attention-only dense/MoE**：32 层 GDP 需要循环状态/卷积状态，8 层 DSA 需要索引器与稀疏 KV；不能把旧 Muse 的 KV 结构或 dense 内核直接套用。
- **专家流式是最主要体积矛盾**：完整路由专家存储占绝大多数，而每 token 只需 top-10+shared；应只读取被路由的专家对，并跨 token 复用热专家，避免整层预取全部 512 专家。
- **共享专家/注意力/dense/GDP 每次都要用**，应优先驻留 GPU/RAM；路由专家按热度和预测预取分层。
- **内置 NextN 是自投机入口**：checkpoint 自带 1 个 NextN block（DSA+MoE+nextn projection），无需外部 drafter；但必须实现其精确验证与 GDP 状态回滚。NextN 自身也带 512 个 MXFP4 专家，其每次草稿的专家流量/缓存也要计入速度收益。
- **DSA 稀疏性**：indexer top_k=2048；长上下文下的稀疏 KV/索引器内存与选中模式是 attention 重点；短 4K/16K 需要先验证索引器正确路径，再谈稀疏收益。

## 5. 待权重完整后验证

- 校验完整文件 SHA-256 与 manifest digest；重跑本审计，`all_tensors_covered_by_verified_prefix` 应为 true。
- 用真实张量反量化/参考前向核对 GDP、DSA、latent MoE、NextN 的数学和数值。
- 采集真实路由 trace，替换离线缓存仿真中的合成访问分布后再调容量/替换策略。
