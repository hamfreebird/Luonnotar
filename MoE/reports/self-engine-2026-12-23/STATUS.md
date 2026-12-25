# Mistral 128K 自研引擎状态（2026-12-24，第61轮交接）

> **历史 / 冻结（2026-12-25）：** Mistral 5 Nano 已归档到 `K:\models\Mistral 5 nano`，
> 旧自研 MoE 阶段停止；当前活跃目标为 Inkling-2-mini + 嵌入 XeStrata。本文只保留
> 历史证据；当前方向见仓库 `docs/CURRENT_DIRECTION.md`。

## 目标状态

- 目标仍为 active，未完成，不得标记 complete。
- **最新目标已更新（2026-12-24）**：Mistral 128K下 Prefill>=221.1 tok/s、
  Decode>=15.4 tok/s 两个独立门槛替代旧综合15tok/s；只硬性验收Q1冷请求。
  预填/解码计时定义见 STRICT_PROTOCOL.md。Q2/Q3仅报告缓存/完整SSE。
  Qwen4继续冻结，以后新形式门槛具体数值待定。
- 最新代码提交以 git log 为准（本文件写入时为 `f9bfe31`）。
- Qwen4 按要求冻结。

## 验收目标（用户确认）

- Mistral 5 Nano 95B-A7B Q4_K_M
- 总上下文窗口 131072 tokens
- 固定负载：[fixture-128k.json](../../bench/fixtures/fixture-128k.json)
  - Q1完整prompt 130048 tokens；headroom 1024；长文档250215字符
  - 旧290条真实历史+旧三题；文档由仓库既有中文报告汇编
- 只有Q1冷启动：`(prefill+生成 tokens)/总墙钟 >= 15`
- Q2/Q3正常prompt caching；每题max_tokens=256；不用context shift；严格SSE
- 质量：相对本地llama.cpp Vulkan，逐位置top1>=99% + 人工rubric

## 已交付组件

- 自研GGUF v3解析、53GB只读mmap、Mistral模型/层张量校验
- 自研Q4_K/Q6_K/Q5_0/MXFP4反量化、自研线性/RMSNorm/激活
- 自研Mistral GPT2 byte-level BPE（262144 tokens、532391 merges，
  tekken-num3预分词）；8个测试串与llama.cpp /tokenize逐ID一致
- 自研chat模板
- 自研完整Session：三流残差、GDP/DSA/MoE/dense/output head
- 自研SYCL GEMV/GEMM、权重LRU缓存、多token批量状态更新
- 自研HTTP SSE服务器（/health /v1/models /tokenize /v1/chat/completions，
  SSE content/usage/finish/[DONE]，greedy，token级prompt cache）
- 128K固定fixture + 构建脚本 + 严格SSE harness
- layer-major长上下文prefill（同层跨chunk复用VRAM专家权重）
- F16C/AVX2 stream_write舍入向量化、OpenMP长上下文DSA head并行、
  长历史indexer缓冲/投影批量与nth_element top-K

## 当前实测性能（必须区分合成与真实输入）

- 2026-12-24 新门槛下的真实fixture前缀冷prefill分段（session probe
  prefill-only，非严格HTTP Q1）：N2048 209953.68ms→9.75tok/s；
  N2304 242230.64ms→9.51tok/s；N4096 391039.56ms→10.47tok/s；
  N8192 705514.75ms→11.61tok/s；N16384 1367535.38ms→11.98tok/s；
  N32768已按用户新指示停止。用户当前优先：先使16K prefill>=200tok/s，
  之后才继续完整128K目标。最终目标Prefill>=221.1、Decode>=15.4
  （严格HTTP Q1）；
  当前离目标仍一个数量级以上，且没有完整128K/Decode基线。
- 重复token pattern的N256 tiled数字(17-19tok/s)是**合成**：只选中少量专家，
  不能代表真实输入。
- 随机token（seed20261224）原GEMM：
  - N256：29.37s → 8.72 tok/s prefill-only
  - N1024 layer-major chunk256、OMP6：100.96s → 10.14 tok/s prefill-only
    （阶段：attn 40.1s、MoE 58.9s、dense 4.1s、write 1.9s）
- N1024 chunk512 116.32s（更慢）；暂保持chunk256。
- 小fixture HTTP SSE冒烟：Q1 prompt150 cached0 prefill29.264s；
  Q2 prompt161 cached154 prefill2.104s（验证SSE缓存/layer-major）。
- N2304重复token层主序可越过top2048并运行，但CPU attention/indexer已主导；
  128K从未实际运行。

## 未完成/阻塞

- 128K冷prefill从未跑通；15 tok/s总口径未达到
- 逐位置top1>=99%未验证；早期固定6位置曾仅5/6
- 无GPU DSA attention/indexer；CPU indexer为O(N²)
- 无GPU MoE专家GEMM；MoE真实随机输入约59s/N1024
- GDP conv/state仍在CPU；sigmoid必须保持libm逐位一致（近似会经递推放大）
- tiled GEMM默认关闭：随机N256 top10失配且更慢
- 没有严格128K验收结果、人工rubric

## 最近关键证据

- [REPORT.md](REPORT.md)（按轮记录）
- [random-token-n256-reality-check.txt](random-token-n256-reality-check.txt)
- [random-1024-layer-major.txt](random-1024-layer-major.txt)
- [random-1024-phase-trace.txt](random-1024-phase-trace.txt)
- [harness-smoke.txt](harness-smoke.txt)
- [sigmoid-approximation与tiled精度负结果记录](sigmoid-approx-sensitivity.txt)

## 下一步优先级

1. GPU DSA indexer/key score/top-K/attention（128K必需品）
2. GPU MoE专家GEMM与调度（真实随机N1024的~56%时间）
3. GPU GDP conv/state（保持与std::exp数值一致）
4. 128K真实内存/时间验证与严格harness执行
5. 质量逐位置top1验证与人工rubric

## 2026-12-24 最新交接（第93轮）

- 当前中间目标改为先达 **16K prefill>=200tok/s**；真实fixture N16384
  引擎prefill-only基线 **11.98tok/s**（1367.535s），约需16.7×提升。
  未达；完整128K严格Q1与Decode门禁暂停。
- 用户已授权：可直接复制/修改XeStrata源码（保留LGPL/MIT声明）；可生成
  无损/数值等价sidecar；原GGUF只读、全部专家保留。XeStrata源码子集
  （530文件）已纳入`MoE/third_party/XeStrata-xe0.2.23-4`。
- 已验证A750 XMX：INT8 8x8x32（row_major B、int32累加）、FP16 8x8x16、
  FP16 K=768循环累加探针全部实际maxerr=0；FP16/INT8 joint_matrix可用。
- 已实现首次opt-in XMX FP16专家桶内核`gemm_expert_buckets_xmx`
  （LUONNOTAR_EXPERT_XMX=1）：MXFP4 tile内解FP16→XMX→FP32累加。
  N8 top1/top10同、max_abs0.0064；但随机N1024仅约1%提升（WG64 100.04s vs
  原FP32 100.96s），TM32四累加器更慢。WG8/NSUB8多种tile均未产生数量级
  加速，默认仍原FP32。
- 其他失败：W4A8 DP4a仅随机N1024约2.8%提升且logits偏差大；W4A8
  thread-output tile更慢/top10失配；WG32/OMP12/chunk1024均回退；tiled
  GEMM随机N256 top10失配并已撤销自动启用。
- 下一步仍需真正XeStrata式多subgroup XMX矩阵GEMM（当前WG64/8subgroup
  仍非高效tile），GPU DSA attention/indexer与GPU GDP/GDN；仅XMX探针
  不足。

## 2026-12-24 第94轮交接

- **新默认**：`linear_raw_f32` 在 `n_tokens>1` 时走 `gemm_raw_token_tiled`
  （TN 运行时，默认16）。WG128 仍负责一个输出行、保持原 `gemm_raw` 的
  strided K 顺序和 reduce，只把权重解码跨 token tile 复用。
  与旧 `gemm_raw` 逐位一致：五种类型的 GEMM probe `max_abs=0`；随机
  N=256/N=1024 全模型 logits `max_abs=0`、top1/top10 一致。
  `LUONNOTAR_NO_EXACT_GEMM_TILE` 回退旧路径；`LUONNOTAR_EXACT_TILE_TN`
  可调 1..32（默认16）。
- 实测（随机 N=1024，layer-major chunk256，OMP6，单次；本机负载波动大）：
  旧路径本轮 119.46s → 新默认 69.38s（另一次复测 80.20s），约 1.49–1.72×；
  N=256 从 36.16–40.55s → 19.33–38.31s（中位约 24.4s）。
  N=1024 的 MoE 子阶段：proj 13.15→4.63s（2.84×）；expert 仍约 41s，
  是下一热点。
- opt-in 负结果：`LUONNOTAR_MOE_BATCH=1024` 的 grouped FFN 单独无收益；
  `LUONNOTAR_EXPERT_ROWDECODE=1` 无收益（仍逐位一致）；
  `LUONNOTAR_EXPERT_XMX16=1` 在 grouped+exact-tile 下 84.8s，
  不如 XMX8 的 68.8s（运行方差大，未定论）。默认路径均未启用。
  `build_sycl_server.bat` / `build_sycl_session.bat` / `build_runtime.bat`
  均编译通过。
- 真实 fixture 前缀 N=4096 用新默认重测：batch 318.28s（prefill-only
  12.87 tok/s），旧记录 391.04s（10.47 tok/s），约 1.23×；最终 logits 与
  `fixture128k-prefix4096-0.bin` 逐位一致（max_abs=0）。长上下文里 CPU
  attention/indexer 占比更高，因此增益小于随机 N=1024。N=16384 未重跑，
  16K prefill 仍以旧的 11.98 tok/s 基线为准。
- 尚未完成：真实 N=16384 fixture 未重跑（已记录的 16K prefill 仍是
  11.98 tok/s 基线）；top1≥99% 与人工 rubric 未验证。下一步先在安静
  条件下复测 exact-tile+grouped+XMX，再攻 expert bucket（约 41s/80s）
  与 GDP conv/state。

## 2026-12-24 第95轮（用户要求暂停，等待明确说继续）

- 已改并构建：`gemm_raw_token_tiled` 的 token 内层循环改用 `tlim`，完整
  tile 去掉逐元素的 token 边界分支。五种类型 GEMM probe 仍 `max_abs=0`；
  整模型计时/数值复测在运行中被用户暂停打断，**尚无新性能数字**。
- 新 opt-in `LUONNOTAR_EXPERT_WARP=1`：把 WG128 分成 4 个 32-lane sub-group，
  并行处理同一 (bucket,row) 的 4 个 token；权重行仍只装入 local 一次，
  但归约树改为 sub-group 内。N=1024 random、grouped1024 + exact-tile：
  总 95.93s、expert 44.78s，未优于既有 exact-tile 运行（69.38/80.20s，
  expert 约 41s）；logits `max_abs=0.0721`、top1/top10 同。默认未启用。
- 已停止被中断后残留的 benchmark 进程；下一步（需用户说继续后）：
  完成 tlim 整模型计时与 bit-exact 复检、复测 grouped/XMX 的稳定收益、
  继续降低 expert（约 41s）和 GDP conv/state（约 10s）耗时。

**第96轮更正：`tlim` 实际是严重回退，已在第96轮回退（见下）。**

## 2026-12-24 第96轮（继续后）

- **回退 tlim**：N=1024 默认路径从 75.7s 变为 268.996s（约 3.5× 回退），
  数值仍逐位一致；去掉 token 边界分支破坏了编译器对运行时 TN 循环的
  unroll/predicate 优化。回退后 N=1024 恢复 75.7s，logits `max_abs=0`。
- 安静机复测（CPU load 2%）：默认 exact-tile N=1024 75.71s；
  `MOE_BATCH=1024 + EXPERT_XMX=1` 82.52s、expert 38.27s，与默认
  expert 38.17s 基本相同 → **XMX8 无稳定收益**；此前 68.8s 是噪声。
- 新增 `LUONNOTAR_EXPERT_PHASE_TRACE`：expert 阶段（N=1024）
  host≈15s、q.wait 上传≈7~8s、kernel≈14s → **上传/读取占总时间约 60%**。
  4.5GB 固定槽 `ExpertPool` 不减少 host 时间（14.7s vs 15.5s），无收益。
  `LUONNOTAR_EXPERT_FULL_LAYER=1` 整层顺序上传（48GB）在 N=1024 为
  87.1s vs 78.8s，仍不敌按需读取（27GB）；保留 opt-in、未默认。
- 新 `LUONNOTAR_SESSION_TRACE` 已在 layer-major 输出 `gdp=` 与 `dsa=`：
  N=1024 一次运行 attn 24.47s = GDP 22.13s + DSA 2.34s。
  GDP trace：proj 13.14s、conv/state 10.33s、wo 1.12s。
- 构建通过，工作区已提交。下一步：用新计时跑真实 N=16384 更新 16K 基线，
  再决定 expert I/O 预取重叠 / GPU DSA attention-indexer / GDP 优化。
  证据：[expert-upload-phase-2026-12-24.txt](expert-upload-phase-2026-12-24.txt)。

## 2026-12-24 第97轮：真实 N=16384 新默认基线

- 用当前默认（exact-tile + ExpertPool 4.5GB 槽，full-layer 关闭）跑完真实
  fixture N=16384：**1184.36s → 13.83 tok/s prefill-only**（旧基线
  1367.54s / 11.98，1.155×）；exit 0，logits 对旧 16K logits **max_abs=0**。
- 阶段拆分（含计时开销）：embed 0.33、read 8.86、attn 483.28
  （GDP 350.94 + DSA 132.34）、ffn 661.63（MoE 635.93 + dense 25.70）、
  write 30.04s。GDP：proj 172.55、conv/state 156.74、wo 19.49s。
- expert bucket（3584 次调用）：host 31.38 + 上传等待 27.14 + kernel
  340.32 = 398.85s。注意：16K 下 expert 已变成 **kernel 主导**（85%）。
  其中 down 投影（rows=768）kernel 211.41s，是 up（rows=4096）128.91s 的
  1.64×；N=1024 时两者几乎相等（约 7s）。原因待查（负载不均/eviction/
  时钟）。每 chunk 平均 279.9 个 distinct buckets（N=1024 random 为 210.9）。
- 当前 13.83 tok/s 距 16K≥200 tok/s 约 14.5×；未做 decode/strict HTTP Q1。
  下一步：16K 下拆分 MoE 其余 ~237s、调查 down 投影变慢、继续 GDP conv /
  DSA / 投影优化。证据：
  [fixture-16384-exacttile-2026-12-24.txt](fixture-16384-exacttile-2026-12-24.txt)。

## 2026-12-24 第98轮：expert bucket 按 token 数降序调度

- 新默认：`moe_forward_batch` 在 expert 调度前按 `counts` 降序（稳定）重排
  bucket 元数据，让最长 token 循环的 workgroup 先启动，减少尾部不均；
  `x_packed`/starts 不重排，数值不变。`LUONNOTAR_NO_BUCKET_SORT=1` 回退。
- 逐位一致：N=1024 random 与 N=4096 real fixture 的最终 logits 对旧基线
  `max_abs=0`（hash/字节相同）。
- 同机对照（load 波动）：N=1024 sort 84.00s / expert 42.94s，vs no-sort
  87.78s / expert 45.47s（约 4–6% 快；no-sort 时 CPU load 37%，非完全控制）。
  N=4096 sort 300.09s（旧无 sort 318.27s，约 1.06×）；expert 拆分：
  up kernel 30.39s、down kernel 34.09s（1.12×，远小于 16K 未排序的 1.64×）。
- **注意**：第97轮 16K 1184.36s 基线是在本排序改动之前测的；16K 按排序后
  尚未重跑。下一步优先重跑 N=16384（可加 no-sort 对照）确认尾部问题。
  证据：[bucket-sort-2026-12-24.txt](bucket-sort-2026-12-24.txt)。

## 2026-12-25 凌晨 第99轮：排序后 16K 重跑 + OpenMP 激活

- 排序后 N=16384：batch 1188.57s（13.78 tok/s），总时间与排序前 1184.36s
  基本持平（噪声）；logits 仍逐位一致 `max_abs=0`。MoE 619.58s
  （排序前 635.93s），expert_phase 373.54s（排序前 398.85s）；**down kernel
  186.90s（排序前 211.41s，-11.6%），up 128.40s**——排序确实缓解了
  down 投影尾部慢，但该次运行 attn/dense/write 偏慢抵消总收益。
- 新 16K MoE 拆分：gate 79.55、proj 78.48、expert-timer 437.57、post 11.31s；
  expert-timer 与 expert_phase 相差 **64.03s** 的非 GEMM 开销（routed 激活/
  聚合/rmsnorm 等）→ 新优化目标。
- `relu_square_clamped_f32` 加 `#pragma omp parallel for schedule(static)
  if(n>=65536)`（同一 std::tanh 逐元素语义，数值不变）。N=1024 加计时后：
  relu 112 次合计 0.554s、agg/rmsnorm 0.124s；logits 逐位一致。本次 N=1024
  总时间 95.57s（机器负载更高，不可与安静时 75.7s 直接对比）。
- 已提交待下一轮在 16K 验证 OpenMP 激活的实际总收益。证据：
  [round99-16k-sort-omp.txt](round99-16k-sort-omp.txt)。

## 2026-12-25 第100轮：OpenMP relu 后 16K 复跑

- 同环境 N=16384：batch 1265.52s（12.95 tok/s），exit 0，logits 仍逐位一致
  `max_abs=0`。本次**所有阶段**都比上一跑慢（attn 520.7 vs 497.4、moe 672.1
  vs 619.6、gdp 375.5 vs 360.5），属于机器状态更慢的窗口，无法据此判断
  OpenMP 的总收益。
- 16K MoE trace：gate 79.62、proj 83.83、expert-timer 479.06、post 12.89s；
  **relu 7.34s、agg/rmsnorm 1.67s**（已很小）。expert_phase 合计 415.32s
  （up 166.73/down 248.59；kernel 137.52/209.23）。
- 关键发现：expert-timer − expert_phase − relu − agg ≈ **54.7s** 花在
  up GEMM 之前的 CPU 路由/bucket 准备上：每 token 对 512 ids 的 stable_sort、
  2560 条 packed 排序、x_packed 拷贝，以及三个大向量按零初始化
  （up_all/act_all 各 10.5M 个 float、down_all 1.97M）。
  → 这是下一项明确优化目标（不是 relu）。
- 证据：[round100-16k-omprelu.txt](round100-16k-omprelu.txt)。

## 2026-12-25 第101轮：削减 up GEMM 前的 ~55s CPU setup

- `moe_forward_batch`（SYCL）：
  - 每 token top-10 由 512 id 的 `stable_sort` 改为 10 项稳定插入选择
    （分数降序，平分按专家 id 升序），路由顺序不变；
  - 2560 条 assignment 的 `stable_sort` 改为按专家的计数排序（计数→前缀→
    按 token/j 原顺序稳定放置），packed 顺序与旧结果相同；bucket 元数据
    直接由计数/前缀构造；
  - `x_packed`、`up_all`、`act_all`、`down_all` 改用未初始化的 `UninitF32`
    （每 chunk 省掉约 100MB 的零初始化；所有元素读前必写）；
  - `LUONNOTAR_MOE_TRACE` 新增 `setup=`，覆盖路由/打包/copy/分配。
- 正确性：N=1024 random logits 对旧基线**逐位一致 max_abs=0**。
- N=1024 新测量（负载偏高的窗口）：总 90.96s、expert-timer 44.26s；
  **setup 合计 0.386s**、relu 0.870s、agg 0.126s。之前 16K 推算 setup ~54.7s
  （N1024 线性约3.4s），现在 N1024 setup 仅 0.386s，方向明确；上一轮同期
  N=1024 总 95.57s / expert 47.89s → 本轮 90.96 / 44.26s（非严格同窗口）。
- 待下一轮 N=16384 验证端到端收益（预期 setup 省数十秒）。证据：
  [fastsetup-routing-2026-12-25.txt](fastsetup-routing-2026-12-25.txt)。

## 2026-12-25：对照系统路径 llama.cpp（用户要求）

- 系统 `C:\Users\freebird\AppData\Local\Microsoft\WindowsApps\llama.exe`
  = `1.2.0-dev build 13499 commit 79513e8fb`（最新版），Vulkan A750。
- 同一份 4K 前缀文本（我们 tokenizer 4096 tokens；llama 对同文本数成 3834）：
  默认配置 prefill 10.45–10.72 tok/s、decode 2.91 tok/s；
  `-cmoe` prefill 12.21–12.36 tok/s、decode 7.47 tok/s。
- 我们的 4K 基线 318.27s /12.87 tok/s（快照 88df5fd，早于后续 setup 优化）；
  与 llama 最快已测 `-cmoe`（310.3–313.9s）相差约 1–3%，比默认快约 11–13%。
  结论：4K prefill 两边同量级，慢主要是模型/硬件，并非我们算法独有。
- 16K 系统 llama.cpp（默认和 -cmoe）都在
  `llama-context.cpp:3528 GGML_ASSERT(id >= 0 && id < n_expert)` 崩溃；
  按用户指示只做 4K 对比，16K 无 llama 速度数据。
- 注意 tokenizer 计数不一致（4096 vs3834）尚未定位。
  完整报告：[llama-sys-comparison-2026-12-25.md](../llama-sys-comparison-2026-12-25.md)。
