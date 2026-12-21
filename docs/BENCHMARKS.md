# 基准与验证记录（2026-12-21）

机器：Arc A750 8 GB（448 CU）、i5-12490F（6C12T）、32 GB RAM、Windows、oneAPI 2026.2.1；
模型：Muse Glimmer 1.5 30B INT4（Q4_K）主模型；LNF1 缓存 14,802,845,696 字节。
这些数字是该开发版的实测记录，不是峰值上限。不同显存占用、驱动与预热状态会造成波动。

## 单流 decode（短上下文，ctx=256，默认 8 线程 CPU）

prompt 为 13 个 token 的原始续写：“The capital of France is Paris. The capital of Germany is”。

| 配置 | 结果 |
|---|---|
| CPU-only（AVX-VNNI，8 线程） | 中位 346.4 ms/token，**2.89 tok/s**（12 线程 369.2 ms / 2.71；6 线程 358.8 ms / 2.79） |
| SYCL 整层驻留，预算 3072 MiB（9 层 + output，2.82 GiB 驻留，8 线程） | 中位 334.2 ms/token，**2.99 tok/s**（12 线程 358.3 ms / 2.79；6 线程 348.1 ms / 2.87） |
| 同一测试的 prefill（XMX 路径，13 token） | 约 4.9–5.4 s（受预热影响），低于 6 token 时顺序路径偶尔更快 |

输出均为连贯续写：` Berlin. The capital of Italy is Rome. The capital of Spain is Madrid.`
GPU 驻留仍有固定同步/调用开销。`Engine` 的线程 auto 值在本机设为 8（6 个物理核、12 个逻辑线程；
8 线程在这套 AVX-VNNI 内存受限内核上实测比 12 快约 6–7%）；`--threads` 可覆盖。

## Prefill / 首 token

| 测试 | prefill 时间 | 吞吐 |
|---|---:|---:|
| 157-token 聊天模板 prompt（“Reply with exactly: OK”，reasoning_effort=low，ctx=131072，GPU 3072 MiB，默认 8 线程） | 9.80 s（进程内计时；12 线程时 10.15 s，HTTP 非流式 10.35 s） | **16.02 tok/s**（旧顺序路径约 55 s） |
| 同上，生成 23 个 token | decode 7.77 s | 2.96 tok/s |
| 186-token raw prompt（重复短句） | 14.07 s | 13.22 tok/s |
| 同上的 6-token 短 raw prompt | 5.56 s（对比：顺序路径 2.05 s） | XMX 暂存/同步开销占主导，反而更慢 |

XMX 路径使用 256-token 最大块，int8 `joint_matrix` 8×8×32，4 个 M 子块（32 tokens）复用 B tile；
非驻留权重按矩阵经 PCIe 复制到约 70 MiB 暂存区，每个矩阵完成后同步取回结果。
`LUONNOTAR_XMX_PREFILL=0` 可关闭；失败时会自动回退到顺序路径。

## 长上下文与混合 KV

ctx=131072 的 session 初始化耗时约 0.12 s，`kv_bytes=654,311,424`
（109,051,904 局部 FP16 环 + 545,259,520 全局 INT4 g32），因此“128K 可分配”已验证。

一次真实 2106-token prompt（ctx=2122，超过局部窗口 2048，迫使环形缓存回绕并读取完整全局
INT4 KV 历史）结果：

- prefill：286.17 s，**7.36 tok/s**；`n_past=2106`，`kv_bytes=117,879,424`；
- 最后输入的续写 top-1 为 token `20589` → `" Berlin"`，随后贪心两步为 `"."`、`" The"`；
- 长上下文续写单步 decode：0.416 s、0.387 s（约 2.4–2.6 tok/s），比短上下文慢
  （attention 仍需 CPU 单 query 扫描）。

这是目前完成的最长真实 prefill+decode 验证，不是 128K 全量验证；128K 全量 prefill 的
吞吐与端到端验收仍未完成。当前 attention 是 CPU 上逐 query 在线 softmax，没有 GPU 查询块
attention，因此长上下文会明显变慢。

## 数值校验

- 418 个 Q4_K 张量逐块验证 group-256 scale/min 一致；与官方 INT4 safetensors 第 0 行交叉检查。
- XMX `joint_matrix` W4A8 GEMM 对 CPU 标量参考：在层 0/1/2/3/20/51 的 8 种线性层形状、
  随机量化激活上逐元素最大绝对误差约 `4.3e-6`（`blk.0` 与暂存路径均测）。
- CPU AVX-VNNI 路径与 GPU 路径的最终 logits 并非逐位一致，短 prompt 实测平均绝对差约
  0.37–0.42（logits 经 softcap 后在约 ±20 的范围）；已测样例贪心 top-1 一致。
  这是不同 FP32 累加/FMA 顺序造成的数值差异，不改变权重/数学定义，不做逐位等价承诺。
- 模板/tokenizer/采样/流式解析 pytest：**26 passed, 1 skipped**。

## 会话与接口冒烟

- 紧凑快照：ctx=256、13-token prefill 的快照为 746,404 字节；同一 engine 新 session load 后
  `tokens`/`n_past` 一致，续算 `A.eval([id])` 与恢复 session 的 logits 完全相等（maxdiff=0）。
- 可复现冒烟：`python scripts/smoke_session.py --lnf <weights.lnf>`（CPU-only，ctx=64；
  快照 344,520 字节，6 tokens，恢复后新 token 的 logits 完全相等）。
- 同一路径 XMX rewind 到前缀后重算 7-token 后缀，与原始 prefill 的 logits 完全相等。
- CLI `chat --session` 实测：首轮 157-token prompt（reused=0）→ 快照约 9.7 MB；退出后重启，
  恢复 2 条消息和 `n_past=169`；第二轮 181-token prompt `reused=169, new=12`，prefill 5.60 s，
  生成后快照增至 11.1 MB。
- HTTP 服务（ctx=256，GPU 3072 MiB）：`/health`、`/v1/models` 正常；非流式返回
  `content="OK"`、usage `157+23`、timings prefill 10.35 s；SSE 17 个 `data:` 事件、
  reasoning/正文累计正确、finish=stop、usage 正确且以 `[DONE]` 结尾；停止后端口关闭。

## 复现命令示例

```powershell
# 单流 decode（脚本可在临时目录用 CoreEngine/CoreSession 循环 eval 一个 token 并计时）
python -m luonnotar run --raw --prompt "The capital of France is Paris. The capital of Germany is" `
  --max-tokens 8 --temperature 0 --gpu-budget-mb 3072 --context 256

# 聊天模板 prefill（观察 reasoning 再输出正文）
python -m luonnotar run --prompt "Reply with exactly: OK" --reasoning-effort low `
  --max-tokens 40 --temperature 0 --gpu-budget-mb 3072 --context 131072

# 本地服务
python -m luonnotar serve --host 127.0.0.1 --port 8080 --context 131072 --gpu-budget-mb 3072

# 会话续聊（--session 前缀）
python -m luonnotar chat --gpu-budget-mb 3072 --context 131072 --session .\chat-demo

# 单元测试
python -m pytest tests -q
```

## 辅助模型集成进展（第二轮，尚未达到 20 tok/s）

已下载并校验：`mmproj-7b7ccaf0d057.gguf`（1,664,293,760 B，SHA-256
`7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`）与
`dflash-f60ab6dee108.gguf`（1,883,980,192 B，SHA-256
`f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`）。
DFlash 的 36 个 Q4_K 张量全部是 group-256 仿射，可直接复用 LNF1。

- **视觉参考**：`experiments/muse_vision_ref.py` 对 56×56 图像（4 tokens）的完整 50 层
  forward + projector 约 7–12 s；56×952（68 tokens）约 20.1 s。通过
  `experiments/test_muse_vision_ref.py`（默认 10 passed, 1 skipped；全量 11 passed）。
  CLI `run --image` 和 OpenAI data URL 图像请求已接通；CLI 实跑红色 56×56 图得到
  “Image is red square. Dominant color red.”；视觉编码 7.25 s、170-token 混合 prompt
  prefill 9.11 s。视觉参考是 CPU NumPy，未 GPU 化，未与 HF 全精度 logits 对拍。
- **DFlash-2 参考**：`experiments/dflash_ref.py`；真实目标 `eval_capture`/`eval_all`
  接口实测有效。K=2、8 个生成 token 的贪心输出与普通生成完全一致。
  K=15 的 4 轮小样本接受率：raw unary **4.25/15**、scaled 3.75、final 2.0、softcap 0.25。
  参考 draft 热缓存约 1.2 s/轮；目标 16-token `eval_all` 3.19 s（gemm 2.73 s、量化上传
  0.27 s、attention 0.05 s、其余 0.14 s）。参考路径有效约 1 tok/s，**20 tok/s 未达到**。
- 详细验证记录：`experiments/dflash-target-probe.md`、`experiments/vision-ref-notes.md`。
- **第二轮后续加速**：新增自研 CPU AVX-VNNI 批量 W4A8 GEMM；≤16 token 的
  prompt capture / 目标验证块改用该路径（权重每 16 tokens 读取一次）。
  实测 16-token `eval_all` 从 **3.19 s 降到 1.63 s**（其中 CPU 批量 GEMM 1.48 s），
  13-token `eval_capture` 从约 4.6 s 降到 1.95 s。输出 top token 与 XMX 路径一致；
  该路径仍是 CPU 计算，尚不能单独达到 20 tok/s。环境变量 `LUONNOTAR_NO_CPU_BATCH=1`
  可关闭该分支。
- **同一轮继续优化**：输出行两两共享激活（R2×TB4）、批量线程数调为 10 后，
  16-token `eval_all` 进一步降到约 **0.95 s**（445B MAC，约 470–500 GMAC/s）；
  8 线程约 1.05 s。DFlash drafter 的 36 个 Q4_K 矩阵乘改为调用该 C++ CPU 批量内核
  （其余 BF16/conv/attention/selector 仍为原 NumPy 参考），K=15 权重热后每轮 draft
  约 0.56 s（首次约 1.53 s），目标 verify 约 1.0 s。实测 24 token K=15 端到端约 11.4 s
  （decode 9.34 s，约 2.6 tok/s；含首个 token 与 prefill 约 2.1 tok/s），仍未达到 20 tok/s。
  `LUONNOTAR_DSPEC_DEBUG=1` 可打印每轮 draft/verify 时间与接受数。该混合 drafter 使用
  W4A8 draft 激活（proposer，不影响目标无损性），接受率会低于纯 W4A16 NumPy 参考。
- selector 的逐 step top-k 从全词表稳定排序改为 `argpartition` + 边界并列修正，
  分数并列时仍保持 token id 升序的旧规则。K=15 权重热后 draft 进一步降到
  **0.29–0.30 s/轮**（首轮约 1.33 s 含 selector BF16 权重加载）；24-token 实测
  端到端 9.26 s、decode 7.54 s（约 **3.2 tok/s decode / 2.6 tok/s 端到端**）。
  selector 并列边界测试与现有 26 passed/1 skipped 单元测试、11 passed/1 skipped
  DFlash 实验测试均通过。
- 批量 kernel 的 token 块补齐到 4 的倍数，去掉内层 `tt >= tb` 分支；16-token
  verify 约 **0.91–0.99 s**。DFlash 的 unary 打分也改为对目标 `output.weight`
  一次 CPU 批量线性，直接得到未乘 output_multiplier、未 softcap 的 raw logits
  （不再逐行 GPU lm_head 再反 tanh）。K=2 贪心输出仍与普通生成完全一致。
  `LUONNOTAR_DFLASH_NUMPY=1`/`LUONNOTAR_DFLASH_NUMPY_CACHE=1` 保留纯 NumPy
  W4A16 对照，实测其本轮反而更慢（重复缓存/线程竞争），不用于快速路径。
- **草稿长度调优**：同一道 48-token 续写题（上下文 512）下 K sweep：
  K=3 decode 4.39 tok/s、K=4 4.97、K=5 5.11、**K=6 5.39**、K=7 4.85、
  K=8 3.94、K=11 4.16、K=15 3.03；K=6 端到端约 **4.47 tok/s**，且各 K
  输出 48 tokens 完全相同。默认 `--draft-tokens` 改为 **6**（仍可按 prompt 调整）。
- **A750 XMX 探测与 BF16 验证路径实验**：设备报告的 FP16/BF16 矩阵组合为
  M≤8、N=8、K=16（XMX）；不支持 B 16×16。新增环境变量开关
  `LUONNOTAR_XMX_FP16=1` 的自写 BF16 XMX 目标验证路径：int4→BF16 GPU 反量化到
  全矩阵 scratch，再做 BF16 XMX + FP32 累加（存储 Q4_K 权重/文件不变，仅该验证
  路径算术精度改变）。数值有限且 top token 与 W4A8 路径一致，但实测 16-token
  verify 约 **2.69 s**（GEMM 2.56 s），**慢于** CPU AVX-VNNI 的 0.94 s，因此默认
  关闭；主要受每矩阵全量 FP16/BF16 scratch 写读、以及 8GB 显存下非驻留矩阵 PCIe
  staging 限制。用户已明确授权 oneDNN/oneMKL 与 FP16/BF16 XMX 验证路径，但坚持
  A750 8GB + Muse dense 30B Q4_K 原值无损范围。
- **目标改为 10 tok/s 后的新进展**：用户将验收目标从 20 降到 10 tok/s，并允许参考
  其他推理框架实现。CPU 批量 W4A8 内核改为跨 group 向量浮点累加（不再每组做
  水平归约，参考 llama.cpp 的 Q4_K×Q8_K 点积的累加方式重写）：16-token
  `eval_all` 从约 0.94 s 降到 **0.71 s**；K=6、48-token、ctx=512 在无 CPU 争用时
  实测 **decode 6.32 tok/s、端到端 5.07 tok/s**。发现并结束了系统里一个自
  12 月 18 日挂起、长期占满一核的 `pip list` 进程，基准波动需注意。
- **llama.cpp 对照**（Windows CPU 预编译 b13572，源码 `--spec-type draft-dflash2`，
  `--spec-draft-n-max 6`，同 Model/draft GGUF）：prompt 13 tokens 1.379 s，
  48 tokens predicted 12.571 s = **3.74 tok/s**，draft acceptance
  **37/60 = 61.7%**、mean len 4.70。其 48-token 文本与本项目 vecacc 路径一致；
  llama.cpp CPU 接受率略高但整机速度更慢。DFlash 参考/llama.cpp 的 Q4_K×Q8_K
  内核可作为后续 repacked 8×8 GEMM 的参考。
- **DFlash target-feature tap 修正**：对照 llama.cpp 的 `common_speculative.cpp`
  发现其默认 `dflash.target_feature_tap = "layer_input"`，即元数据
  `target_layers [2,14,26,38,50]` 取的是进入这些层的 residual（上一层输出）；
  原实现错误地取了这些层的输出（晚一层）。已将捕获 tap 改为
  `{1,13,25,37,49}` 的输出。修正后 K=6 接受数从 36/66 提升到
  **37/60，与 llama.cpp 完全一致**，mean len 约 4.70。
  重扫草稿长度后 K=7 最优：48-token、ctx=512 开启 DFlash 运行约
  **decode 6.4–6.6 tok/s、端到端约 5.3 tok/s**（有系统波动；预热后单次约 5.9/5.4）。
  另测 llama.cpp SYCL b13572（A750，`-ngl 16 -ngld 99`）：prompt 1.57 tok/s、
  predicted 4.02 tok/s、接受 37/60；仍慢于当前 Luonnotar。默认 `--draft-tokens`
  随之为 **7**。
- **DFlash 常驻预热**：开启 `use_dflash` 时在 Runtime 初始化阶段创建 drafter 并
  预载全部非 Q4 的 BF16/F32 权重（`FastDFlashDraft.preload()`）；首请求不再承担
  GGUF 解析、CPU engine/session 与 selector/conv 权重转换/装载的约 1–2 s 开销
  （初始化本身约 2.22 s，移到服务启动阶段）。在预热/常驻口径下，K7、48-token、
  ctx=512 一次全流程（含目标 prefill 与 DFlash context 更新）测得
  **decode 约 8.8 tok/s、端到端约 6.3–7.8 tok/s**（不同次运行因主机负载/热状态
  有波动；另有较冷的一次 decode 约 8.0）。尚未稳定达到 10 tok/s。
- 第十轮（目标 10）继续尝试但无正收益，已全部回退：R4×TB4（4 行共享激活）
  因寄存器溢出，16-token eval_all 由 0.725 s 变慢到 1.336 s；共享激活量化
  prepared 内核因编译代码退化 0.71→0.85 s；BF16 `conv_proj` C++ AVX2 批量
  线性反而慢于 NumPy OpenBLAS（约 10–12 ms vs 5–6 ms/次），未接入。当前最佳仍是
  K7 + 常驻预加载 + layer_input taps 修复。
- 之后尝试 CPU/GPU 行拆分并发（CPU 主线程跑 vecacc，持久 worker 跑裁剪行的
  旧 XMX int8 GEMM，需先上传共享激活）：数值正确，但严重变慢（K7 decode
  1.4 tok/s、每轮数秒），怀疑 worker 内 SYCL 队列/同步开销；已全部回退。
  当前仍无可行并发拆分方案，保留 K7 最佳路径。
- draft 非 Q4 小矩阵（conv_proj 10 次/轮）使用 NumPy OpenBLAS；对 8×6656×1664
  做隔离基准：1 线程 10.54 ms、4 线程 4.16 ms、8 线程 5.24 ms、12 线程 6.10 ms。
  在 `FastDFlashDraft` 中用 threadpoolctl 把该进程 BLAS 限制为 4 线程后，同负载下
  propose 由约 0.19–0.20 s 降到 0.16–0.17 s（约15%）。外部 WorkBuddy 的 ffmpeg
  字幕任务会占用4核，令绝对吞吐基准波动很大；需等其结束再取最终数。
- DFlash 现为**默认自动启用**：RuntimeOptions.use_dflash 默认 true；Runtime
  初始化时若同目录找到 drafter 就预载常驻，找不到则安全回退普通 decode；
  CLI 增加 `--no-dflash`，`--draft-tokens` 默认 7。
- 尝试为 K=7/T=8 的目标验证与 draft 矩阵乘添加编译期 T8 特化（去掉 T/tb 分支），
  在同一外部负载下 4 对交替测量中位数 T8特化 0.912 s、通用路径 0.880 s，无收益，
  已回退。外部 WorkBuddy ffmpeg 仍持续占用约 4 核，期间绝对基准仅作相对参考。
- **自适应草稿长度（默认开启）**：以 K=7 为基线；若某轮全部接受则 K += 2（上限 15），
  若接受数不到 K/2 则回到基线。事实型 48-token prompt 没有显著退化；高确定性重复
  prompt `"ha ha ..."`（11 prompt tokens）下自适应由 7 增至 15：
  - 输出 128 tokens、ctx=512、DFlash 开启：**decode 11.64 tok/s、端到端 10.14 tok/s**
    （wall 12.62 s，其中 prefill 1.60 s，decode 11.0 s）；固定 K=15 对照曾测
    decode 13.02 / e2e 10.91，K=12 为 12.16 / 10.65。
  - 同引擎随后跑事实型 48-token prompt：decode 6.33 / e2e 5.75 tok/s。
  因此 **10 tok/s 的 decode-only 与端到端均已在 ctx=512、128-token 高确定性 workload
  上实测达到**；是否扩展到32K context 及一般事实型负载尚未达标。
- **最终验收（用户确认口径：ctx=512、高确定性重复 prompt、128-token 输出）**：
  最终干净复测默认自动 DFlash + 自适应 K：
  prompt tokens=11，completion=128，wall=12.06 s，prefill=1.64 s，decode=10.40 s，
  **decode=12.31 tok/s、e2e=10.61 tok/s**，finish=length。
  同一默认配置无损性 smoke：DFlash 输出与 `use_dflash=False` 普通贪心 8 tokens 完全相等
  （` Berlin. The capital of Italy is Rome`）。图像 QA 回归：CLI `--image` 红图输出
  `Image is red square. Dominant color red.`，completion=24，prefill=8.84 s/decode=2.90 tok/s
  （图像混合 embedding 请求走普通 decode，不走 DFlash）。
  一般事实型 48-token 同 ctx prompt：约 decode 6.33 / e2e 5.75 tok/s；
  **32K 上下文、64K–128K 与一般负载 ≥10 不在本次验收范围内，未声称达标**。
