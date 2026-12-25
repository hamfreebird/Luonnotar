# NemoChonk 95B-A7B / Luonnotar MoE 架构准备

> **历史文档 / 已冻结（2026-12-25）：** Qwen4 与旧自研 MoE 阶段已停止并归档。
> 当前活跃目标为 Inkling-2-mini，默认路线为嵌入 XeStrata xe0.2.23-4；只支持
> Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 / Inkling-2-mini 四个模型。当前需求见
> 仓库 `docs/CURRENT_DIRECTION.md`。本文只作为历史/可选 self 后端资料保留。

**状态（2026-12-23 更新）：** 两模型已完整下载并通过 SHA-256。首个可运行结果
来自在 Luonnotar 内编译的本地 llama.cpp Vulkan 基线（Mistral 与 Qwen4 各完成
一次 4096 上下文请求，见
[baseline smoke 报告](../reports/baseline-smoke-2026-12-23/REPORT.md)）；它是
外部底层引擎基线，**不是**本文件设计的自研 dpc++/oneAPI 算子。设计原语仍为
无权重/参考级实现，后续逐步替换；本轮不做优化。模型结构来自真实 GGUF 审计
（[model-audit-2026-12-23.md](../reports/model-audit-2026-12-23.md)）及公开实现。

## 1. 目标与非目标

- 目标硬件：Windows 11 x64、Arc A750 8 GB、i5-12490F（6C12T，无 AMX）、32 GB RAM。
- 目标模型：`mistral-5-nano:95b-a7b-q4_K_M`（Ollama 标签；真实架构 `nemochonk`）。
- 首版范围：Windows 原生文本推理、CLI、本机 OpenAI 兼容流式服务、4K/16K 基准。
- 质量边界：完整权重与完整计算语义；不剪枝、不降位、不丢专家、不使用有损稀疏
  attention。候选 draft 只允许生成候选，最终输出由完整 target 验证。
- 非目标：其他 MoE 的通用承诺、视觉、工具调用、DFlash、跨平台兼容。
- 旧 dense Luonnotar 的 `master` 代码/结果保持不变；新研究在本 `moe-mistral5`
  分支的 `MoE/` 子树。高性能引擎目标语言仍是 C++20 + Windows/Intel 工具链；
  当前 Python 代码是格式/调度/验证原语，不是最终性能内核。

## 2. 已核实模型结构

完整审计数据见 [JSON](../reports/model-audit-2026-12-23.json)。关键事实：

| 项目 | 实测/索引结果 |
| --- | --- |
| GGUF | v3，1075 张量，57 metadata KV；metadata 结束 19,182,566，tensor info 结束 19,268,626，data_offset=19,268,640 |
| 大小 | 索引推得完整布局 **53,016,190,400 字节**，与 Ollama manifest 完全一致 |
| 元素总量 | 98,492,739,727（含 embedding/output/NextN；不是“激活参数量”） |
| 主干拓扑 | 40 个主 block（32 GDP + 8 DSA）；另 1 个 NextN/MTP block（第40块） |
| 混合 FFN | 4 个稠密 FFN（0,1,38,39）；28 个 trunk Latent-MoE；8 个仅 GDP 无 FFN（2,6,11,16,21,26,31,35）；NextN 自身也带 MoE |
| 主模型维度 | hidden 3072；32 GDP 层有 24 heads × state128，q/k/v 等见张量；8 DSA 层为 16 Q heads / 1 KV head、head_dim 256；`indexer.top_k=2048` |
| 宽残差 | `hyper_connection.count=3`；每层有 hc read/write/mix 张量（NextN 单独结构） |
| 路由 | 512 个 routed experts，top-10；1 个 shared expert；`moe_latent_size=768`，expert FFN width=4096；`router_bias_space=score`，gating func=2，weights scale=3.16，weights norm=true |
| 路由专家量化 | **MXFP4 (GGML type 39)**，58 个张量（29 层 × up/down），32 元素/17 字节；共 **49,627,004,928 字节** |
| 其他量化 | Q4_K 375 张量 / 2,069,238,528 字节；Q6_K 39 张量 / 1,107,671,040 字节；F32 531 / 193,001,500；F16 72 / 1,296 |
| 每专家体积 | up `[768,4096]` MXFP4 = 1,671,168 字节；down `[4096,768]` MXFP4 = 1,671,168；一对 = **3,342,336 字节** |
| 非路由权重 | **3,369,912,364 字节**（embedding/输出头/共享专家/GDP/DSA/NextN 小张量；不是每 token 全部读取） |
| 内置 NextN | `nextn_predict_layers=1`；`blk.40` 含 DSA + MoE + `nextn.eh_proj/enorm/hnorm/shared_head_norm`；整块 1,764,698,880 字节 |
| Tokenizer | gpt2 风格、`tekken-num3` 预处理，词表 262,144，BOS 1/EOS 2/PAD 11，chat template 内嵌；模板内容未在审计 JSON 中复制 |

**拓扑校验（来自张量名）：**

- DSA 层：3,7,12,17,22,27,32,36（8 个主层）+ 第40 NextN 的 indexer；DSA 层都有 MoE。
- GDP+MoE 层：28 个 trunk 层中除 DSA 外的其余 20 个，例如 4,5,8,9,10,13,…37。
- 稠密 FFN 层：0,1,38,39；8 个仅 GDP 无 FFN 的层：2,6,11,16,21,26,31,35。
- 总计 trunk MoE = 28，NextN MoE = 1；不能把标签“95B/7B”或公开二手描述当成
  精确逐层结构，系统实现以 GGUF 索引/真实 metadata 为准。

注意：`nemochonk` 不是 Muse 那种 attention-only 图。路由专家在 768 维 latent 中
计算（`ffn_latent_down`/`ffn_routed_norm`/`ffn_latent_up`），并另有常驻共享专家；
GDP 还有递归状态与卷积状态，DSA 只有 8 个主层使用稀疏 KV（indexer top-2048）。
公开 llama.cpp 实现还显示：GDP 使用 3 个 Householder 步、q/k/v 独立短卷积（k=4）、
softplus 衰减和门控；MoE 路由使用 sigmoid top-10、权重归一化和 3.16 缩放；激活函数
是 squared-ReLU。**这些具体公式需在实现内核前逐项对照公开代码/参考权重验证。**

## 3. 容量约束：为什么专家流式是核心

以本机参数做上界估算（仅用于设计，不是实测）：

- 仅路由专家（MXFP4）就有 **46.219 GiB**；整个模型权重约 **49.357 GiB**。
- 本机可见 RAM 31.82 GiB 加 GPU 名义容量约 7.9 GiB（8 GB 级）总计约 39.73 GiB；
  扣掉非路由约 3.138 GiB 后只剩约 36.6 GiB，**理论上至少约 9.6 GiB 的路由专家
  放不进 RAM+VRAM**；实际还要扣除 OS、KV/索引器/递归状态、激活、缓冲与桌面，
  冷专家比例会更高。**完整模型全驻留不可能。**
- 每 token 的 trunk 路由专家 top-10 读取量（若每层各自选 10 个不同专家）：
  28 层 × 10 × 3,342,336 = **935,854,080 字节**，已经约等于 0.94 GB；这还
  不含 shared expert、latent/Q4/Q6、输出头、GDP/DSA、KV。若全未命中且只能从
  SSD 读，1 GB/s 读取仅路由专家就限制到约 1.07 token/s，3 GB/s 约 3.2 token/s
  （且这仍是忽略计算/延迟的理论上限）。因此**减少每次解码的 SSD 读量必须靠热
  专家缓存/预测，而不是全层盲目读取**。
- 稀疏性：均匀路由假设下，t 个 token 的 per-layer top-10 并集期望为
  `512*(1-(1-10/512)^t)`：t=1→10，t=16→约139，t=64→约367，t=256→约509。
  实际路由可能偏斜；这解释了为什么 prefill 应按专家分组、只读 union，而 decode
  要跨 token 复用热门专家，不能“每 token 单独读全层”。

## 4. 四个核心技术的实现路线

### 4.1 自投机解码（内置 NextN/MTP，自草稿 + 完整目标精确验证）

1. **草稿来源**：直接使用 GGUF 自带的 NextN block（`blk.40`），不需要外部 drafter。
   公开 llama.cpp 已支持把 MTP 张量合并保存在主 GGUF（PR #35052），参考调用为
   `--spec-type draft-mtp`，并报告 MTP 开/关的16个贪心 token 一致。该 block 自身
   仍是 DSA+MoE，执行它要读其共享/路由专家；其成本必须计入是否值得投机。
2. **验证语义**：
   - 贪心：逐位置比较 draft 与 target argmax；接受最长匹配前缀，在首个不匹配处输出
     target token 并丢弃其后草稿；全部接受则从 target 的 bonus 位置再取一个 token。
     `moe_research.speculative.verify_greedy` 已实现并有单元测试；输出与标准贪心
     target 解码相同的 token 序列。
   - 采样：温度>0 时使用标准 speculative sampling：以 `min(1,p/q)` 接受，拒绝时从
     `norm(max(0,p-q))` 采样；`verify_speculative_sampling` 已实现。目标分布不变
     是必须满足的正确性条件，不允许无验证接受 draft。
3. **状态回滚**：草稿位置可能被拒绝；GDP 递归状态（32 层）、DSA 的 K/V 与 indexer
   缓存、KV 长度/位置索引必须精确回滚到已接受前缀。方案：
   - 每层 GDP 状态/conv ring 做接收窗口的 checkpoint，或只保存被草稿写入的 K/V
     槽位与状态增量；拒绝时原地恢复，不重做已接受前缀。
   - 草稿长度上限 `K` 与回滚槽数绑定；一个 MTP 层可一次预测 1 token，若需 K>1
     需验证 NextN 递归/链式草稿的准确方式后再启用，**不假设单层 MTP 天然能并行 K 个**。
   - 对 DSA 稀疏 KV，回滚同样必须覆盖 indexer 选中的 top-k 视图与 index 状态；
     这条是旧 dense 研究没有的高风险正确性点。
4. **控制策略**：`AdaptiveDraftBudget` 按可见接受率/成本调整 K；`best_constant_draft_len`
   用期望 token/成本先验估算。初版为安全起见默认关闭/仅研究，验收通过后再评估。
   输出质量的唯一合法保证来自 target 验证，而非草稿准确率。
5. **额外草稿候选**：可实现无模型成本的 prompt n-gram/lookup drafter，用于重复格式/
  代码/单字续写；所有候选仍走上述 target 验证。它优先作为低风险回退，不能替代
  对内置 NextN 的利用。

当前代码：`moe_research/speculative.py`；下一步是把 NextN 图、GDP 状态快照/恢复与
目标验证结算接到真实权重/内核。

### 4.2 细粒度 CPU–GPU 异构协同

1. **驻留层（静态）**：非路由权重约3.37 GB（Q4_K/Q6_K/F32）放 VRAM；但要把
   输出头、8 个 DSA + 32 个 GDP 的计算路径、KV/递归状态与共享专家分别设 VRAM
   预算/binding。若预算不够，按 tensor/行而不是整层降级。
2. **按行切分单 GEMM**：GPU 拥有部分输出行（weights resident 或从 pinned staging
   H2D）与 CPU 同时算剩余行，最后合并 partial sums。`moe_research.hetero.plan_row_split`
   在整数行上最小化 `max(t_gpu, t_cpu)`，可设置 `max_gpu_rows`；`plan_linear`
   对“GPU权重常驻”和“必须经 PCIe 上传”分别使用设备内存带宽/链路带宽作为成本。
   这比“整层 GPU 或整层 CPU”粒度更细；但真实选值必须用本机 microbench 校准。
3. **路由专家路径选择**：
   - 已驻留 VRAM 的热专家：GPU 计算；
   - 在 RAM（页锁定/普通）的温暖专家：CPU AVX2/AVX-512 计算，避免为每个冷门
     专家都做 PCIe 拷贝；
   - SSD 冷专家：由异步 I/O 预取到 host buffer，若进入热集可提升到 VRAM；否则
     CPU 直接计算。对 prefill 大 batch（每专家多行），GPU 计算/带宽更合算，
     可在读入后 H2D 批量算。
4. **流水线重叠**：layer L 在 GPU 算 attention/GDP 或共享专家时，CPU 线程做
   layer L 的 router/latent 小矩阵或从 RAM 计算已选专家，同时 I/O 队列预取后续
   可用信息。router 后立即知道本层 top-10；跨层未来路由未知时只用历史热度/
   lookahead 候选（不改变当前 token 的专家选择）。
5. **微基准校准参数**：CPU/GPU 每行时间、launch 固定开销、VRAM 可用预算、
   pinned RAM、PCIe 实测带宽、NVMe 随机/顺序读 QD1..N 延迟。没有这些实测前，
   调度器输出是假设条件下的规划，不当作速度预测。

当前代码：`moe_research/hetero.py` + 测试。下一步是 C++/SYCL 行切分 GEMM 与
行分块 partial reduction；对 MXFP4/Q4_K 的 CPU 内核先建立正确性。

### 4.3 稀疏感知专家缓存

`SparseAwareExpertCache`（`moe_research/cache.py`）以“一个专家 up+down 对”为槽：

- **GPU 热层 + RAM 暖层**：GPU 命中零搬运；RAM 命中提升到 GPU，并把 GPU 中价值
  最低者降级到 RAM（有界、绝不超预算）；冷未命中入 RAM/有空位 GPU，并计 SSD miss。
- **LFU-Aging + 近因**：按访问频率淘汰，周期性减半老化，防止早期热点永久占位；
  同频时淘汰最久未用。可用真实路由 trace 调 aging interval。
- **路由感知的预取**：router 得到分数后，真实 top-10 不变；`select_lookahead_experts`
  选出未入 top-k 但分数至少为最小命中分数×`min_ratio` 的少量候选，交给异步
  I/O 预取到 RAM。它只减少未来可能 miss 的等待，不改变输出分布。
- **每层独立/共享预算**：`ExpertKey=(layer,expert)`，512 专家×29 层中哪些最热由
  路由 trace 决定；可把层内 shared expert、固定 dense 权重移出本缓存（始终驻留）。
- **需实测的指标**：分层命中率(GPU/RAM/SSD)、每 token 实际字节、未命中延迟、
  预取命中/浪费、GPU 提降级次数、VRAM 使用峰值与系统内存压力。

当前代码仅模拟/策略（不分配真实 GPU 内存）。要在接入真实权重后以 trace 驱动
调容量；任何缓存策略都不能跳过被路由的专家或截断 top-10。

### 4.4 专家流式加载（SSD→RAM→GPU）

1. **按精确字节范围读取**：`NemoChonkLayout.expert_range(layer, expert)` 返回
   up/down 的绝对文件偏移/长度（每块1,671,168字节），不读整层1.71GB。
   `RangeReader`/`ExpertStreamer` 已实现有界 worker 池、并发提交和关闭；在无
   `os.pread` 的 Windows 上每任务独立句柄，避免共享 seek 竞争。
2. **生产内核要求**：Windows overlapped I/O（`ReadFile` + IOCP）或高队列深度
   异步读；NVMe 大块对齐；有界 in-flight 数和 pinned staging 池，避免把全部
   内存分配给队列。不要用普通 `mmap` 随机缺页作为默认方案（缺页不可控、读放大、
   难以做确定性超额）。可选仅对只读静态权重用映射。
3. **专家分组 prefill**：对一层的 token 批量，先算路由得到每 token top-10，再按
   expert 聚合 token 行，读 union 的专家一次完成所有 token 的 FFN；`t=16` 均匀
   假设约139个专家、`t=64`约367个，读量被多 token 摊薄。chunk 大小需在 GPU
   batch 效率、union 膨胀、RAM/VRAM 占用之间标定。
4. **decode 的局部性**：跨 token 保留热门专家；路由预测只能预取，不能代替精确
   top-10；NextN 草稿 token 会暴露额外观测路由，可用于提前预取（但草稿可能错，
   预取错了只浪费带宽，不回退质量）。热专家放 GPU/CPU 计算，SSD 只服务冷专家。
5. **先测存储**：真实顺序/随机读带宽、QD1/4/8/16 延迟、4KiB 对齐、NTFS 压缩/
   杀软影响；用本机文件读同步/并发基准测出后再决定 chunk、预取深度和优先级。

当前代码已能对真实文件做这些精确片段的并行读取，并以合成文件测试边界/错误。
尚未将读出的 MXFP4 解码或接入前向。

## 5. 端到端执行顺序（达到可运行基线后的目标）

1. 读 metadata/tokenizer/chat template → 加载静态权重（先 mmap/CPU 路径）。
2. 参考 CPU 前向：embedding → 3-stream hyperconnection → 40 blocks (GDP/DSA +
   dense/latent MoE) → final norm/output；NextN 独立 draft 路径。先验证小片段
   logits 与公开实现一致，再谈性能。
3. 启用专家 cache/streaming 与分块 prefill，建立冷/热基线。
4. 将高频静态张量/状态搬 GPU、加入行切分/流水线、逐步引入自投机验证。
5. 接入 CLI 与 OpenAI API（流式），做 4K/16K 固定多轮与内存/IO 指标；与其他框架
   的比较只能用同为公开/自报且口径一致的数据。

## 6. 当前已提交的研究原语

| 模块 | 能做什么 | 当前不做/待做 |
| --- | --- | --- |
| `gguf_index.py` | 只读 GGUF v3 元数据/1075 张量索引；按 8 MiB 分块状态限定可信前缀；量化字节数/偏移校验 | 不读取 payload/不验证完整下载 SHA；最终模型完成后需复核 |
| `model_layout.py` | 从张量推导层角色、专家字节范围、活跃流量、NextN/MoE 层 | 不含 GDP/DSA 数值内核或反量化 |
| `audit.py` + `tools/audit_model.py` | 生成可复现审计 JSON/Markdown（已经锚定 manifest 53,016,190,400） | 当前仅基于已下载可信前缀；完整文件就绪后重跑 |
| `cache.py` | GPU/RAM 两层专家缓存、LFU-aging、提升/降级、预取统计、router lookahead 候选 | 未分配实际 VRAM；未接真实 route trace |
| `streaming.py` | 精确 expert 片段并行读取（真实文件单元测试） | Windows IOCP/对齐直读生产内核未实现 |
| `hetero.py` | 单 GEMM 任意行切分/代价最小化规划（常驻/PCIe流式两模式） | 无真实 SYCL/AVX 行切分内核，无硬件校准输入 |
| `speculative.py` | 贪心/标准采样精确验证、自适应K、期望 token 规划 | NextN 图、GDP/DSA 状态回滚、真实采样器未接 |
| `quant_mxfp4.py` + `tools/check_expert_slice.py` | 参考 MXFP4 解码；真实 layer3/expert0 up/down 读取/解码报告 `reports/expert-slice-check-layer3-expert0-2026-12-23.json` | Q4_K/Q6_K 内核、前向数值对拍未做 |
| `quant_k.py` + `tools/check_static_quants.py` | Q4_K/Q6_K 参考解码；真实 `token_embd`/`output` 张量前64块读取/解码烟测报告 `reports/static-quant-smoke-2026-12-23.json` | 运算内核/前向数值对拍仍待做 |
| `numerics.py` | float32参考：按行分块的量化线性（与反量化矩阵乘对拍）、RMSNorm/SiLU/squared-ReLU/sigmoid/softmax | 尚未串联成 GDP/DSA/MoE/NextN 前向图；无 GPU 内核 |
| `capacity.py` + `tools/plan_memory.py` | 输入显式预算计算GPU/RAM专家槽、SSD冷字节、prefill路由并集；[条件容量规划](../reports/capacity-plan-2026-12-23.md) | 预留/实际峰值未测；仅条件算术，不是性能测量 |
| `state_memory.py` + `tools/estimate_state_memory.py` | 从metadata估算GDP recurrent(50.3MB)+conv(6.5MB)与DSA KV/indexer(FP16假设10KB/token)；16K总状态约214MiB（非实测） | KV精度/运行时暂存/NextN状态需实测 |

测试：`pytest MoE/tests -q`（当前31项，见提交记录）。除量化参考解码外全部为
无权重单元测试；真实切片检查是存储/权重解码 smoke，**不是模型推理或数值前向验证**。

## 7. 公开参考（仅阅读，不下载/安装框架）

- [llama.cpp `src/models/nemochonk.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/nemochonk.cpp)：NemoChonk 图、GDP、DSA indexer、latent MoE、MTP 组合的公开实现。
- [llama.cpp PR #35052](https://github.com/ggml-org/llama.cpp/pull/35052)：内置 MTP 张量进主 GGUF（2026-12-18 merged）；`--spec-type draft-mtp`。
- [llama.cpp issue #35027](https://github.com/ggml-org/llama.cpp/issues/35027)：架构/逐层布局（72 子层）、公开背景。
- [Strata v0.2.35 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.35)：NemoChonk 运行、DMTP-5、小显卡专家驻留/RAM/SSD 策略的公开说明；其 Intel Arc B70 结果不是 A750 结果，且 Intel 版当时无 drafting。
- 公开 llm-memory/issue 描述（如 colibri #3465、MLX 社区仓库）仅作为线索；最终实现以真实 GGUF 索引和数值对拍为准。

## 8. 下一阶段优先顺序与风险

1. **最终权重完整性与数值参考**（最高）：完整 SHA/digest、GGUF 全量范围校验；
   对照公开实现验证 MXFP4/Q4_K/Q6_K 解码、GDP/ DSA/ latent MoE/NextN 参考值。
2. **可运行正确性**：不带量化捷径的 CPU 最小推理与 chat template；无此不优化。
3. **存储/缓存基线**：实测 SSD QD/带宽、路由 trace；校准 `SparseAwareExpertCache`。
4. **Win32 C++20/SYCL 内核**：MXFP4/ Q4_K/ Q6_K 解码，GDP/DSA，GPU attention/linear；
   fine-grained row split 与异步 I/O；再做 NextN 自投机。
5. **服务/基准**：4K/16K OpenAI兼容流式；报告冷/热、命中率、IO/VRAM、质量。

主要风险：GDP/DSA/NextN 数学和状态回滚极复杂；MXFP4 解码/算子在 Arc SYCL 的
支持与吞吐未知；32GB RAM+8GB VRAM 下冷专家 I/O 可能主导；在验证正确性前绝不
宣称速度收益或使用近似输出代替完整 target。
