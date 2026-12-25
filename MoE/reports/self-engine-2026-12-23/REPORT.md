# Mistral全面自研执行引擎：阶段0基础与内核对拍

> **历史 / 冻结（2026-12-25）：** Mistral 5 Nano 已归档到 `K:\models\Mistral 5 nano`，
> 旧自研 MoE 阶段停止；当前活跃目标为 Inkling-2-mini + 嵌入 XeStrata。本文只保留
> 历史证据；当前方向见仓库 `docs/CURRENT_DIRECTION.md`。

日期：2026-12-23 晚  
依据用户最新确认：**Qwen4全部冻结**（4K已达19.107 tok/s仅保留记录，Mistral
达标后再恢复）；当前唯一硬目标是 **Mistral 5 Nano 95B-A7B Q4_K_M**，在
4K与16K两种上下文下严格流式端到端达到 **15 tok/s**。

## 用户确认的新边界

- 目标/计时路径中所有模型前向计算（嵌入、norm、GDP/DSA、路由、MoE、
  输出头、KV/递推状态）必须由 **Luonnotar自研 C++20 + DPC++/oneAPI SYCL +
  Level Zero** 实现；CPU热路径可用自研AVX2/FMA/F16C/AVX-VNNI。
- **ggml/llama.cpp 仅离线作为参考/对照，不参与目标运行**；目标引擎的
  GGUF读取、tokenizer、HTTP SSE服务也自研；不依赖oneMKL/oneDNN/ggml运行时。
- 原GGUF只读；允许离线生成无损sidecar重排/索引，保留相同权重值、位宽与
  全部专家，不重新量化到更低精度。
- 质量：固定测试集=旧三题4K/16K + 预先固定短中文prompt；逐位置相对于当前
  本地llama.cpp Vulkan同GGUF/前向语义的logits top-1≥99%，另过人工rubric。
- 目标协议：Mistral的4K与16K都达到15 tok/s，沿用旧固定三题/真实多轮历史/
  流式SSE可见正文和墙钟；**统一每题max_tokens=256，不用context shift**。
- 固定硬件：Arc A750 8GB + i5-12490F + 31.82GiB RAM + SSD，不换硬件/超频/云。

## 已完成的C++20自研基础

目录：`MoE/runtime/`（独立于ggml，使用icx C++20 + Ninja构建）。

### 1. 自研GGUF v3只读解析器

- `include/luonnotar/gguf.hpp`、`src/gguf.cpp`：自研头部/KV/数组/张量表解析；
  支持标量、字符串、嵌套数组；记录metadata_end、tensor_info_end、对齐后的
  data_offset、每个张量的绝对文件偏移与字节数；带边界与溢出检查。
- 支持Mistral实际用到的GGML类型 0(F32)、1(F16)、12(Q4_K)、14(Q6_K)、
  39(MXFP4)，并为后续SSM/量化格式保留常见类型尺寸。
- `tools/mistral_info.cpp`、`tools/mistral_layout.cpp` 是独立验证工具，不链接
  任何ggml/llama库。

对真实Mistral GGUF的输出（[mistral-gguf-info.json](mistral-gguf-info.json)）
与Python审计完全一致：1075张量、57 metadata、data_offset=19,268,640、
文件53,016,190,400字节，类型计数531/72/375/39/58（F32/F16/Q4K/Q6K/MXFP4），
hparams（3072 hidden、41 blocks、512 experts、top10、latent768、3 streams、
indexer top2048 等）一致。

### 2. 自研模型张量映射与hparams校验

- `include/luonnotar/mistral_model.hpp`、`src/mistral_model.cpp`：
  自研解析NemoChonk hparams并建立逐层张量清单；校验全部必需张量存在、
  hidden/专家/GDP参数符合当前架构；区分 `gdp_dense` / `gdp_only` / `gdp_moe`
  / `dsa_moe` / `nextn_dsa_moe`。
- 输出见 [mistral-layout.json](mistral-layout.json)：层0/1 GDP+dense、层2/6/11/
  16/21/26/31/35 GDP-only、层3/7/12/17/22/27/32/36 DSA+MoE、其余GDP+MoE、
  层40 NextN；全部MoE层每专家up+down=3,342,336字节。

### 3. 自研CPU参考线性与专家FFN

- `include/luonnotar/linalg.hpp`、`src/linalg_cpu.cpp`：自研矩阵-向量乘，
  按权重行调用自研反量化并对FP32点积；支持指定tensor前若干行，以及按
  字节切片读取一个专家的up/down权重。
- `tools/linear_probe.cpp`、`tools/expert_probe.cpp` 为对拍工具。
- 已用真实Mistral权重块对拍：
  - Q4_K `blk.0.attn_q.weight` 前8行 × 随机FP32 x：max_abs=1.15e-6，allclose；
  - Q6_K `blk.0.attn_v.weight` 前8行：max_abs=8.34e-7，allclose；
  - MXFP4 `blk.3` expert 0：up→clamp(0,16)²→down：max_abs=1.07e-6，allclose；
  - 之前已提交的标量反量化4类真实块对拍均为 max_abs=0。

这些是正确性参考路径，性能远未达到目标；尚未接入全模型前向或SYCL。

### 4. 自研Mistral文本聊天模板渲染

- `include/luonnotar/mistral_chat.hpp`、`src/mistral_chat.cpp`：
  自研实现GGUF模板对普通文本对话的等价语义：`<s>`、system
  `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`、user `[MODEL_SETTINGS]{"reasoning_effort":
  "low"}[/MODEL_SETTINGS][INST]...[/INST]`、assistant `content</s>`，拒绝tool/vision
  等非文本路径；不使用llama.cpp的Jinja或tokenizer代码。
- `tools/chat_probe.cpp` 对固定4K fixture前6轮历史+warm prompt做对拍：
  C++输出612字节，Python Jinja对同一简化模板输出612字节，
  **exact_byte_equal=true**（[mistral-template-parity.txt](mistral-template-parity.txt)）。
- 注意：tokenizer本身尚未实现；模板输出与tokenization是分开的后续模块。

### 5. 只读权重内存映射与前端算子（第4轮）

- `include/luonnotar/mapped_file.hpp`、`src/mapped_file.cpp`：Windows只读
  `CreateFileW/CreateFileMappingW/MapViewOfFile`的53GB GGUF映射（非Windows
  有mmap回退）；不拷贝、不改写原权重。`Model::ptr`带文件边界校验。
- `include/luonnotar/mistral_frontend.hpp`、`src/mistral_frontend.cpp`：
  自研 embedding查表、线性层（直接读取映射权重并解量化）、小向量读取、
  3-stream宽残差read（按read weights加权求和+RMSNorm）和write
  （streams' = mix*streams + write*update）算子，完全不调用ggml。
- `tools/frontend_probe.cpp` 在真实Mistral上验证（token=12345）：
  - embedding 3072维与Python Q4_K参考 `max_abs=0.0`；
  - 层0 `hc_attn_read`（3条相同stream）+ `attn_norm` RMSNorm：
    `max_abs=2.38e-7`，allclose；
  - 全过程使用真实53,016,190,400字节GGUF的只读mmap。
  证据：[mistral-frontend-parity.txt](mistral-frontend-parity.txt)。
- 这是自研模型图的第一步；尚未实现GDP/DSA/MoE层，不能产出完整logits。

### 6. 自研 latent-MoE 整层算子（第5轮）

- `include/luonnotar/mistral_moe.hpp`、`src/mistral_moe.cpp`：
  自研实现NemoChonk一个token的完整MoE：
  - gate_inp线性（3072→512）、sigmoid概率；
  - `router_bias_space=score`：probs+exp_probs_b做选择，top-10；
  - 选中概率归一（sum下限6.103515625e-5）并乘expert_weights_scale=3.16；
  - ffn_latent_down（Q4_K，3072→768）；
  - 对每个选中专家：MXFP4 up（768→4096）→ clamp(0,16) 平方 → MXFP4
    down（4096→768）→按路由权重累加；
  - ffn_routed_norm（768维RMSNorm）→ ffn_latent_up（Q4_K，768→3072）；
  - shared expert：Q4_K up（3072→4096）→clamp(0,16)²→Q6_K down
    （4096→3072）；最后与routed相加。
- `tools/moe_probe.cpp` 用真实层3权重对拍（确定性随机x/routed）：
  - 选中专家完全一致：`[121,510,294,203,183,45,89,444,462,345]`；
  - 路由权重 max_abs=4.52e-7；
  - 输出3072维 max_abs=4.05e-6，allclose=True。
  证据：[mistral-moe-parity.txt](mistral-moe-parity.txt)。
- 更正（第9轮）：NemoChonk的“clamp”是ggml的tanh软clamp
  `limit*tanh(x/limit)`再ReLU²，不是硬clip(0,16)。旧MoE单层对拍脚本用的是
  硬clip，其allclose结论已过时；当前代码已改为tanh软clamp，完整Session与
  llama.cpp Vulkan的logits对拍见第9节。
- 参考对照目前是独立Python公式；后续还需与llama.cpp离线中间张量/logits做最终
  top1核验。至此自研已覆盖embedding/宽残差/MoE，但GDP和DSA尚未实现。

### 7. 自研GDP单token递推（第6轮）

- `include/luonnotar/mistral_gdp.hpp`、`src/mistral_gdp.cpp`、`tools/gdp_probe.cpp`：
  自研NemoChonk GDP一个token的数学路径（保留跨token的conv与delta-net状态）：
  - wq/wk/wv投影（3072→3072/9216/4608；Q4_K/Q6_K）；
  - qkv前向深度4因果卷积（`ssm_conv1d`，保留最近3个原始qkv状态）；
  - SiLU后切分q(d128)、k(r3×d128)、v(r3×v64)；
  - q/k逐head L2归一（eps=1e-6；等价于RMSNorm(eps/d)*1/sqrt(d)）；
  - ssm_alpha→softplus→乘ssm_a得到衰减g，ssm_beta→sigmoid得到beta；
  - 每token 3个Householder子步：q仅在最后一步，g仅第一步衰减，v右补零到
    128；state[head][128][128]按M=exp(g)M、delta=(v−M k)·beta、M+=delta kᵀ
    更新；最后输出 qᵀM取前64维再乘1/sqrt(128)；
  - 乘SiLU(wg x)，对reshape后的[v=64,h=24]张量**逐head做64维RMSNorm**，
    再乘ssm_norm并由wo投影回3072。
- 调试中依次修正了三个必须点：
  1. v必须取**卷积后mixed**而非原始线性输出；
  2. gdn输出必须先乘1/sqrt(d)再进入门控/RMSNorm（eps使缩放不能精确抵消）；
  3. RMSNorm是逐head 64维（ggml对ne0归一），不是整段1536维全局RMSNorm。
- 修正后，以llama.cpp Vulkan真实参考层0中间张量为准：
  - 自研gdn_out与参考`attn_output-0 (view) (cont)` max_abs=3.73e-9；
  - 自研GDP最终3072维输出与原图`node_86` max_abs=1.43e-6；
  - 证据：[mistral-gdp-parity.txt](mistral-gdp-parity.txt)。
- 此前随机输入对拍脚本使用过错误的全局RMSNorm，其旧数值已由本节结果作废，
  不能再引用；当前判定以修正后的代码与真实参考为准。

### 8. 自研DSA attention与indexer（第7轮）

- `include/luonnotar/mistral_dsa.hpp`、`src/mistral_dsa.cpp`、`tools/dsa_probe.cpp`：
  自研DSA单token路径（真实层3权重）：
  - q=wq x（3072→4096，16 heads×256），k/v=wk/wv x（3072→256，共享1个KV head）；
  - 将当前k/v追加到按层持久化KV cache；
  - indexer key=`attn_k`线性（3072→128）→标准LayerNorm(k_norm weight/bias,
    eps=attention.layer_norm_epsilon)→追加128维indexer key cache；
  - n_kv≤top_k(2048)时不启用稀疏mask，因果范围=所有已有key；
  - n_kv>top_k时：对x做标准LayerNorm(q_norm weight/bias)，q把
    indexer attn_q_b投影到4×128，weights把indexer.proj投影到4并乘
    1/sqrt(128×4)；score_j=Σ_h ReLU(dot(q_h,k_j))*weight_h；选top_k并仅让
    这些key进入attention；
  - 16个query heads分别做 q·k/sqrt(256) 的softmax加权v，拼回4096；
  - wo投影回3072；未引入RoPE（参考NemoChonk图也没有对DSA q/k调用RoPE）。
- 真实层3、两个连续随机输入、空cache起步的对拍：
  - 短上下文（n_kv=1、2）两输出 max_abs=2.94e-6 / 3.10e-6，allclose；
  - 为在本轮验证indexer路径，临时把top_k覆盖为1，使第二个token的n_kv=2>
    top_k；Python选择key [1]，输出 max_abs=2.41e-6，allclose。
  证据：[mistral-dsa-parity.txt](mistral-dsa-parity.txt)。
- 这是本轮新增的自研覆盖；尚未在实际长上下文2048阈值以上测试，也尚未与
  llama.cpp的真实logits对拍。

### 9. 完整40层自研Session与真实参考logits首次对拍（第8轮）

- `include/luonnotar/mistral_session.hpp`、`src/mistral_session.cpp`、
  `tools/session_probe.cpp`：
  - 自研实现剩余dense FFN：ffn_up（3072→12288）→clamp(0,16)²→ffn_down
    （12288→3072）；
  - 实现40个trunk层的完整循环：每层3-stream read→GDP或DSA→wide-residual
    write→dense/shared+routed MoE→FFN wide-residual write；无FFN的GDP-only
    层只做attention write；所有GDP层的conv/delta状态和DSA层KV/indexer缓存
    独立持久化；
  - 支持NextN之外的完整文本主干，最后head read→output_norm→262144维输出头；
  - 实测一次完整40层前向约8.3s（纯naive CPU参考内核，不是目标性能）。
- 用`llama-debug`（只离线，Vulkan，-cmoe）导出同一token的中间张量与最终logits
  对拍。修正了3-stream在ggml中实际为[embd][n_stream]交错布局（读/写逻辑保持
  一致，二进制对比必须用该布局）、GDP逐head RMSNorm等细节。
- 第9轮修正激活（tanh软clamp）、F16宽残差mix精度后，当前结果：
  - 层0 attn_norm max_abs=2.38e-7；GDP gdn内部 max_abs=3.73e-9；GDP最终
    输出`node_86` max_abs=1.43e-6；
  - 层0 l_out max_abs=0.00108、mean_abs=1.32e-7，allclose(1e-3)；
  - token1（BOS）最终logits max_abs=0.00620、mean_abs=0.000893、相关
    0.99999963；top10与参考完全相同（1035,1468,1377,8058,1832,15647,1091,
    1045,68287,78332）；
  - 两token [1,1035] 后logits max_abs=0.0785、mean_abs=0.0109、相关
    0.9999413；top5与参考完全相同（1032,1388,1666,1511,1390）；
    仅检查了2个位置，**不能**声称99%通过。
  记录：[mistral-full-session-first-run.txt](mistral-full-session-first-run.txt)。
- 两个关键修正：
  1. `build_relu_clamp`实际为 `relu(limit*tanh(x/limit))`，dense/shared/routed
     所有RELU_SQR路径都需使用tanh软clamp，不能硬clip；修后层0误差从1.4级降到
     1e-3级、logits从6.3降到0.006。
  2. 参考Vulkan对F16/F32微小宽残差矩阵乘使用F16输入/输出舍入；自研在
     stream_write中对mix权重/stream输入/输出和write权重的输入做binary16舍入，
     使宽残差write与参考node_89对齐到舍入级别。
- 结论：自研执行路径已从“单层算子”走到“能独立输出完整vocab logits”的第一版；
  主要剩余正确性是减小/解释参考Vulkan F16与自研F32的数值偏差并扩大top1测试，
  然后做tokenizer、HTTP、SYCL和性能优化。

### 10. 第一个固定6-token top-1测试（第10轮）

- 用llama.cpp Vulkan `/completion` 取得固定英文prompt
  `The capital of France is`（token `[1,2599,9056,1398,10188,1460]`）每个前缀
  的参考top-k，再用自研Session逐token运行并取每个位置的全vocab logits top-1。
- 结果：
  - **top-1 5/6（83.3%）**，未达到99%；
  - top-5集合30/30重合；
  - 唯一不匹配在位置5：自研选1460，参考选1044；参考两者logprob差仅0.031
    （-0.899 vs -0.930），是接近平局的位置；
  - 最后位置完整logits max_abs=0.2256、mean_abs=0.0317、corr=0.9998115，
    top1一致。
- 证据：[mistral-prompt1-top1.txt](mistral-prompt1-top1.txt) 与
  [reference-prompt1-prefixes.json](reference-prompt1-prefixes.json)。
- 结论：当前数值已接近参考，但固定集top1≥99%尚未达标。下一阶段需继续减小
  深层压缩误差、扩大固定集统计，同时开始SYCL/CPU加速和自研tokenizer。

### 11. 第一批自研DPC++/SYCL量化GEMV内核（第11轮）

- 相关文件：`runtime/tools/sycl_info.cpp`、
  `runtime/tools/sycl_linear_probe.cpp`、`scripts/build_sycl_probe.bat`。
- 使用独立 `icpx -fsycl -O3` 编译，不链接ggml/oneMKL/oneDNN；`sycl_info`在
  `Intel(R) Arc(TM) A750 Graphics` 上执行vector add成功，device global_mem≈
  8,321,540,096字节。
- 实现并数值对拍三个设备内核（每输出行一个workgroup，WG=128或MXFP4=64，
  在设备上按GGUF block逐元素解码并与F32激活乘加）：
  - Q4_K 3072×3072：max_abs=2.15e-6，allclose；测速0.2122 ms/GEMV，
    effective 25.13 GB/s；
  - Q6_K 4608×3072：max_abs=1.91e-6，allclose；0.2145 ms，54.28 GB/s；
  - MXFP4 4096×768：max_abs=7.15e-7，allclose；0.0931 ms，18.16 GB/s。
  证据：[sycl-gemv-first.txt](sycl-gemv-first.txt)。
- 说明：这只是单GEMV内核基准，测试时权重常驻VRAM、不含上传、调度、专家缓存、
  shared/gate/latent/dense算子，也不是端到端15 tok/s证据。当前完整自研Session
  仍走CPU naive参考内核（约8.3s/token）；目标性能优化刚开始。

### 12. SYCL批量10专家MXFP4 GEMV（第12轮）

- 将真实Mistral层3 MoE选中的10个专家
  `[121,510,294,203,183,45,89,444,462,345]` 的up/down切片分别连续拼接，
  用一次SYCL内核调用计算10个专家的投影（而不是逐专家10次kernel）：
  - up：40960×768，16,711,680字节，WG=128，0.3280 ms → effective 51.46 GB/s；
  - down：7680×4096，16,711,680字节，WG=128，0.3152 ms → effective 53.16 GB/s；
  - WG=256/512更慢（up 40.79/29.89GB/s，down 48.26/42.91GB/s）。
- MXFP4改为按列扁平映射（32元素block，WG128），单专家数值对拍
  max_abs=7.15e-7，allclose=True。
- 注意：仍是**VRAM常驻权重**、不含路由/激活/累加/shared/dense/上传/状态
  的纯kernel吞吐；全部routed专家49.6GB不可能放进8GB显存，必须实现GPU/RAM/SSD
  缓存调度。这不是端到端15 tok/s证据。
- 证据：[sycl-expert-batch-first.txt](sycl-expert-batch-first.txt)。

### 13. SYCL完整Mistral Session首次跑通（第13轮）

- `runtime/include/luonnotar/sycl_gemv.hpp`、`src/sycl_gemv.cpp`：
  实现F32/F16/Q4_K/Q6_K/MXFP4通用SYCL GEMV，并在`LUONNOTAR_USE_SYCL`构建里
  把`linear_raw_f32`的全部单token矩阵乘接到GPU；CPU-only工具仍可用普通构建。
- `scripts/build_sycl_session.bat`用`icpx -fsycl -O3 -DLUONNOTAR_USE_SYCL`编译
  全部自研源码（GGUF/模型/GDP/DSA/MoE/Session）成一个独立可执行文件。
- 新增简单的LRU设备权重缓存（默认5000MB，可由`LUONNOTAR_SYCL_CACHE_MB`调整），
  并在MoE中把10个选中专家的up/down分别用`gemv_multi`一次内核调用完成：
  每token SYCL GEMV调用数从945降到441；三个token的统计为
  calls=1323 hits=1136 misses=1699 upload_mb=4640.3 gemv_ms=2908.9。
- 实测：
  - token1 logits与llama.cpp Vulkan top10完全相同，max_abs=0.00599694，
    corr=0.99999964；
  - 首token首次运行约2.96–3.06s（含初始化/JIT/上传）；
  - 三token总耗时4.73s（上一版无批量缓存为5.85s），token2+3的GEMV约
    590 ms/token，端到端约0.89s/token；
  - CPU参考仍约8.3s/token。当前仍离0.0667s/token（15 tok/s）约13倍。
- 期间修复了`gemv_multi` down投影的错误：不同专家的down输入激活不同，
  已加per-slice-x支持；修复后token1 top10恢复与参考一致。
- 证据：[sycl-session-first.txt](sycl-session-first.txt)。
- 另：固定6-token prompt的top1仍为5/6（上一轮结果）；性能优化未改变正确性结论。

### 14. 按层多投影融合与异步H2D拷贝（第14轮）

- `gemv_slices`：一个设备启动中处理多个不同类型/行数/列数/输入指针的投影，
  输出按切片顺序拼接；GDP的6个共享输入投影（wq/wk/wv/alpha/beta/wgate）
  合并为一次kernel，DSA的4个共享输入投影（wq/wk/wv/indexer_k）合并为一次。
  SYCL GEMV调用数从441/token降到**257/token**；token1 top10仍与参考相同，
  max_abs=0.00965、corr=0.99999930。
- 去掉每个切片`q.memcpy(...).wait()`的串行同步，依赖in-order队列在一次kernel
  前统一等待；三token总耗时从4.73s降到**4.13s**，seq第3步logits与此前
  bit-exact。
- 统计：3 tokens calls=771、hits=1138、misses=1697、upload=4637.1MB、
  gemv_ms=2195.1；首token3.24s（含初始化/JIT）且gemv=1467.7ms；
  稳态token2+3约 **363ms GEMV/token**、总耗时约**445ms/token**。
- 目前仍距66.7ms/token（15 tok/s）约6.7倍。逐调用trace显示：稳态主要成本
  仍是MoE每层两次批量专家投影的缓存未命中（从原格式mmap上传），而不是
  kernel计算。5GB LRU缓存/VRAAM与RAM/SSD分层调度仍是下一关键。
- 证据：[sycl-fusion-async.txt](sycl-fusion-async.txt)。

### 15. 稳态热点定位与缓存容量测试（第15轮）

- 增加`LUONNOTAR_SYCL_TRACE=all`逐调用计时（seq/kind/rows/cols/ms）和统计；
  两token trace显示稳态最大耗时是每层MoE的两次10专家批量投影：
  up合计202.6ms/28层（avg7.24ms），down合计197.8ms/28层（avg7.06ms）。
  同一个专家批量kernel在VRAM常驻时单独只有0.33/0.32ms；会话内慢20多倍，
  根因是大量专家切片缓存未命中，上传(H2D)主导，而不是kernel计算。
  GDP的6投影融合batch在稳态平均约2.01ms/层（32次合计64.3ms）。
- 8个重复token测试缓存5000→6500MB：
  - 5000MB：6.66s，gemv4094.4ms，hits5093，misses2467，upload5864.3MB；
  - 6500MB：6.30s，gemv3610.5ms，hits5113，misses2447，upload5832.4MB。
  只有小幅改善；默认缓存已调整为6500MB。
- 尝试并回退两种`sycl::malloc_host` staging拷贝：单切片和每批打包均比直接
  `q.memcpy(mmap)`慢（3token gemv 3751/3271ms vs 2195ms）。在当前系统上
  该pinned staging路径不可用。
- 结论：下一级优化必须做 **CPU AVX-VNNI冷专家计算回退**（避免PCIe上传），
  或真正的GPU/RAM/SSD专家缓存/预取；同时需优化静态投影内核。
- 证据：[sycl-cache-trace.txt](sycl-cache-trace.txt)。

### 16. 自研CPU AVX2/FMA W4A8 MXFP4 GEMV与可选冷专家回退（第16轮）

- `linalg_cpu.cpp`、`linalg.hpp`新增`mxfp4_gemv_avx2`：权重保持原始MXFP4、
  PSHUFB/int8 madd在线解码，激活按32元素块量化成Q8-style d/int8；使用
  AVX2/FMA；`build_runtime.bat`和`build_sycl_session.bat`加入
  `-mavx2 -mfma -mf16c -mavxvnni`，并加入`mxfp4_cpu_probe`与OpenMP实验。
- 真实层3权重单线程测试：
  - 单专家4096×768：0.1368ms，12.36GB/s effective；
  - 10专家up 40960×768：1.4728ms，11.46GB/s；
  - 10专家down 7680×4096：1.2404ms，13.51GB/s。
  （这些是重复热缓冲测试；完整会话里冷数据流仍受内存/页缓存限制）
- SYCL构建加入按行的OpenMP实验，线程1/4/6/8的会话总耗时约
  4.33/4.39/4.62/4.17s，无明显扩展，因此默认仍选择GPU批量专家路径；
  可通过`LUONNOTAR_EXPERT_CPU=1`选择CPU W4A8专家路径。
- CPU专家模式的token1 top10仍与llama.cpp参考完全相同，
  max_abs=0.0052487、corr=0.999999814，比GPU F32专家(max_abs=0.0059969)
  略接近参考（参考也用INT8激活）；但三token耗时约4.3s，默认GPU path约
  3.9–4.13s。故CPU AVX2目前是可选数值/混合路径，尚未带来端到端加速。
- 证据：[cpu-avx2-mxfp4.txt](cpu-avx2-mxfp4.txt)。

### 17. SYCL RAM缓存/H2D/micro-fusion负实验（第17轮）

- 尝试8GB显式主机RAM专家缓存（GPU miss时先memcpy到malloc缓存再H2D）：
  8token总耗时8.70s、gemv5910.4ms，明显慢于无额外host cache的6.30s/3610.5ms。
  多余的memcpy成本高于收益；已回退。
- 微基准`sycl_h2d_probe`（常驻源20次）：
  - 16MB正常malloc→GPU：1.9808ms /8.47GB/s；host USM pinned：0.8082ms/20.76GB/s；
  - 64MB：8.3533ms/8.03GB/s vs 3.3637ms/19.95GB/s。
  Pinned源带宽约2.5×，但需源本身已pin住；此前每调用malloc_host staging太慢。
- 尝试MoE pre/post投影micro-fusion（gate+latent+shared_up、latent_up+shared_down）：
  每token calls从257降到201，但3token总耗时4.25s vs 默认3.89–4.13s，
  gemv2478.4ms vs 2191.3ms；通用gemv_slices的per-thread描述符开销更大，
  已回退到较快的默认路径。
- 结论：默认仍为ff0497f；当前不是简单调用次数或RAM拷贝问题，下一步需更快
  的通用SYCL kernel（减少per-thread描述符间接访问）、非对称专家缓存准入/
  预取及设备端融合以消除host同步点。距目标仍约6倍。
- 证据：[sycl-ram-staging-negative.txt](sycl-ram-staging-negative.txt)。

### 18. 持久设备scratch缓冲复用（第18轮）

- `sycl_gemv.cpp`的Runtime新增可扩容的持久设备缓冲：`dx`、`dy`、`dptrs`、
  `dprops`，三个GEMV入口都改为复用，不再每次`sycl::malloc_device/free`。
- 三token [1,1035,1032] 测试：总4.06s，gemv2246.5ms，calls=771、
  hits1136、misses1699、upload4640.3MB；seq第3步logits与此前默认bit-exact
  (max_abs=0.0)。此前默认范围3.89–4.13s、gemv2191.3ms，说明malloc/free不是
  主要瓶颈，差异属于运行噪声；保留该低风险清理。
- 结论未变：仍约0.44s/token，距15 tok/s的66.7ms/token约6×。主要优化空间在
  descriptor-heavy kernels、每调用同步等待、H2D，以及设备端融合。
- 证据：[sycl-scratch-reuse.txt](sycl-scratch-reuse.txt)。

### 19. Tokenizer元数据探查与CPU并行负实验（第19轮）

- 新增`runtime/tools/tokenizer_probe.cpp`，由自研GGUF Reader直接读出：
  262144 tokens、532391 merges、262144 token types；`<unk>/<s></s>/<pad>`
  为类型3特殊token，普通文本为GPT2 byte-encoded串（如" capital"为
  `U+0120`+"capital"，" is"为`U+0120`+"is"），merges同样是byte-encoded串
  （首条`Ġ Ġ`）。这确定了自研tokenizer的byte_encode + merges + tekken-num3
  regex路径。证据：[tokenizer-foundation.txt](tokenizer-foundation.txt)。
- 尝试对GDP的24 heads和DSA的16 heads加OpenMP并行（6线程）：三token总耗时
  5.12s（默认4.06s）、gemv从2246.5ms涨到2862.5ms，线程竞争劣化。
  已回退，默认保持不变。
- 下一步应完成自研tokenizer的BPE/预分词并接HTTP SSE；性能上必须做设备端
  融合/更高效通用kernel，不再做零散线程并行。

### 20. 自研tokenizer对拍通过；128K新目标确认（第20轮）

- 用户把Mistral严格验收上下文改为 **128K**（总窗口131072 tokens），替代原
  4K/16K；长文档由仓库现有中文文档/报告汇编、旧真实历史与旧三题仍保留；
  仅Q1冷启动，Q1 15 tok/s口径为 `(prefill+生成 tokens)/总墙钟≥15`；Q2/Q3
  正常prompt caching；Qwen4继续冻结，以后也按128K目标18 tok/s。
- `include/luonnotar/mistral_tokenizer.hpp`、`src/mistral_tokenizer.cpp`、
  `tools/tokenizer_encode.cpp`：自研GPT2 byte-level BPE，读取GGUF
  262144 tokens/532391 merges，GPT2 bytes_to_unicode、merges rank、
  tekken-num3兼容预分词（英文/中文/数字/标点/空白/换行）、特殊token切分。
- 与llama.cpp Vulkan `/tokenize`逐ID比较，8个测试串全部完全一致，包括：
  - `"The capital of France is"` → `[2599,9056,1398,10188,1460]`
  - `"你好，世界！"` → `[93159,1756,41869,2223]`
  - 含中文、数字、标点、多空格/换行和多轮问题的4个中文字符串。
  证据：[tokenizer-parity.txt](tokenizer-parity.txt)。
- 尚未验证整个旧fixture/128K长文档的tokenization，也未完成HTTP SSE；
  新128K目标下的fixture与批量prefill引擎尚未实现。

### 21. 冻结128K固定fixture（第21轮）

- 新增`MoE/bench/build_fixture_128k.py`并生成
  `MoE/bench/fixtures/fixture-128k.json`（约445KB）：
  - 总上下文窗口=131072 tokens；Q1完整prompt（长文档+旧290条真实历史+
    三道旧题中的Q1）=**130048 tokens**；预留headroom=1024 tokens；
    长文档250215字符，sha256
    `a9ca5b6ff434a26b0e36483d25f7100c8309ea24c7441f52d6c4362c74b3db37`。
  - 长文档按确定顺序汇编自仓库36个已存在md/txt文件（27个中文文档/报告
    全部纳入，再补英文技术附录直到预算），无人工重复填充；记录每个来源
    path/sha256/纳入字符数。
  - 旧fixture的290条历史与三道问题原样保留；长文档作为user消息前附，
    后接固定assistant确认；不设warm轮。Q1为冷请求，Q2/Q3追加真实生成
    答案后正常prompt caching。headroom1024覆盖三题各256输出及两个后续
    问题token，不使用context shift。
- 这是新128K目标的固定负载；下一步需把旧严格harness泛化到无warm轮、
  自适应Q1/Q2/Q3追加，并验证完整prompt/模板与参考tokenizer/模板一致。
- 证据：[fixture-128k.txt](fixture-128k.txt)。

### 22. 自研HTTP SSE服务器与tokenizer解码闭环（第22轮）

- 新增`runtime/tools/http_server.cpp`与`scripts/build_sycl_server.bat`：
  Winsock2 + 自研最小JSON解析 + 自研chat模板/tokenizer + 自研SYCL Session，
  不链接llama.cpp/ggml；支持`/health`、`/v1/models`、`/tokenize`、
  `/v1/chat/completions`的非流式JSON与流式SSE（delta.content、
  finish_reason、usage、[DONE]），greedy生成；UTF-8安全地按完整codepoint
  切分SSE delta。
- Tokenizer新增`decode_token/decode`（GPT2 byte decode、特殊token跳过）。
- 自研SSE冒烟：
  - 冷请求 non-stream：prompt20/completion4，内容"I need to"，prefill9.47s、
    decode2.239s（首次含冷JIT）。
  - 把该生成答案追加后发第二题stream：prompt30、cached_tokens24、
    completion4、wall约4.91s，SSE解析content/usage/finish/[DONE]均通过。
  - 生成答案后的增量缓存直接追加已生成token ID，避免重新tokenize漂移；
    独立请求安全reset。
- 当前限制：单线程accept、无TLS、仅greedy；没有batch prefill内核，
  128K fixture尚未实际运行；当前逐token预填约15小时，仍与128K冷启动
  15 tok/s目标相差数量级。下一步必须实现批量prefill与128K状态。
- 证据：[self-http-sse-smoke.txt](self-http-sse-smoke.txt)。

### 23. 首批多token SYCL GEMM入口（第23轮）

- 新增`sycl_backend::gemm_raw(type,w,rows,cols,x,y,n_tokens)`：x按
  `[tokens][cols]`、y按`[tokens][rows]`；WG128每(token,row)一个工作组；
  支持F32/F16/Q4_K/Q6_K/MXFP4；`linear_raw_f32`在SYCL下对`n_tokens>1`
  自动分派到gemm_raw（n_tokens=1保持原gemv_raw）。完整SYCL Session仍可编译。
- 剔除首次JIT、VRAM缓存命中、20次稳态：
  - MXFP4 up10 40960×768：N=1 0.900ms、2 1.490ms、4 2.648ms、8 4.028ms、
    16 7.745ms → 每token从0.900降至0.484ms（约1.86×）。
  - Q4_K 3072×3072：N=1 0.596ms、4 0.948ms、8 1.999ms →
    每token约2.4×提速。
- 数值：8 token重复输入下token0与单token基准max_abs 2.7e-7~9.5e-7，
  8个重复token输出完全相同。
- 局限：仍是GEMV形内核按token展开，无XMX矩阵块权重复用；GDP/DSA/MoE
  的批量递推/attention还完全未实现，128K prefill远未可跑。下一步必须实现
  真正的tile级权重复用和高层prefill批量状态。
- 证据：[sycl-gemm-batch.txt](sycl-gemm-batch.txt)。

### 24. 批量GDP前向步骤（第24轮）

- 新增`gdp_forward_batch(model,il,x,n_tokens,GdpState&,out,err)`：
  q/k/v/alpha/beta/gate/wo投影通过`linear_mapped(n_tokens)`批量（SYCL下走
  gemm_raw，CPU为批量线性）；深度4因果卷积与Householder delta-net状态递推
  仍按token顺序作用在同一持久GdpState上，保持原语义。
- `gdp_batch_probe`验证层0、ntok=2、确定sin输入：与两次顺序gdp_forward对拍
  `out_maxdiff=0、conv_state_maxdiff=0、state_maxdiff=0`（CPU build位级一致）。
  SYCL Session完整构建也通过。
- 尚未接入Session（目前没有forward_tokens）；递推本身仍在CPU逐token完成，
  128K冷prefill远不可行。下一步：实现批量DSA前向/批量MoE并接入层主序批量
  Session，再把GDP/DSA状态递推与attention迁到GPU kernel。
- 证据：[gdp-batch-first.txt](gdp-batch-first.txt)。

### 25. 批量DSA前向步骤（第25轮）

- 新增`dsa_forward_batch(model,il,x,n_tokens,DsaState&,out,err,topk_override)`：
  q/k/v/indexer_k/wo投影批量（SYCL n_tokens>1走gemm_raw）；indexer key
  LayerNorm、持久K/V/indexer缓存追加、因果/top-k选择和16-head attention
  按token顺序作用在同一DsaState，保持顺序语义。
- `dsa_batch_probe`对拍层3：
  - ntok=2全key注意力：out/k/v/indexer maxdiff均=0，n_kv=2；
  - ntok=6+topk_override=4（n_kv>4触发indexer top-k）：out/k/v/indexer
    maxdiff均=0，n_kv=6。
  CPU构建位级一致，完整SYCL Session构建也通过。
- 局限：尚未接入层主序批量Session；top-k/attention仍是CPU逐token标量循环
  （128K下按上下文长度平方增长），indexer q/proj仍未批量；128K prefill不可跑。
  下一步需实现批量MoE并接入forward_tokens，再把DSA attention/indexer与
  GDP递推移到GPU kernel。
- 证据：[dsa-batch-first.txt](dsa-batch-first.txt)。

### 26. 层主序批量Session与首批小批量端到端预填充（第26轮）

- 新增`Session::forward_tokens(vector<int>, err)`：N个token的残差流按层主序
  推进；stream_read/write逐token（小CPU操作）；GDP调gdp_forward_batch、
  DSA调dsa_forward_batch；dense FFN用批量linear；MoE暂逐token调用moe_forward。
- CPU对拍tokens [1,1035]：与逐token forward_token最终logits完全一致
  (`max_abs=0`, allclose, top10 equal)；2 token batch 3676.7ms。
- SYCL对拍/计时（默认GPU专家路径）：
  - [1,1035]：batch_forward 2037.1ms；整进程wall seq2.85s / batch3.00s
    （含初始化冷缓存）；最终logits max_abs0.004856、corr0.99999978、
    top10完全一致。
  - 8 tokens：[1,1035,1032,1035,1032,1035,1032,1035] batch_forward4471.7ms；
    整进程wall seq6.24s / batch5.93s；max_abs0.006501、corr0.99999972、
    top10完全一致。
- 局限：批量MoE尚未实现且仍是主导；GDP/DSA状态/attention/indexer仍是CPU
  逐token；小批量总体收益仅约5%；128K prefill仍不可运行。
- 证据：[session-batch-first.txt](session-batch-first.txt)。

### 27. 批量MoE预填充入口（第27轮）

- 新增`moe_forward_batch(model,il,x,routed,n_tokens,out,err)`；当前逐token
  委托给已验证的`moe_forward`，语义完全一致；`Session::forward_tokens`
  改为调用该入口，CPU与完整SYCL Session构建均通过。
- 这一步仅为接口/层主序接线，尚无跨token专家bucket调度或批量专家kernel，
  不声称性能收益。MoE仍主导128K prefill；下一步必须批量gate/latent/shared
  投影，并按(layer,expert)把多token路由合并到GPU批量专家计算。
- 证据：[moe-batch-first.txt](moe-batch-first.txt)。

### 28. MoE批量投影与专家路径验证（第28轮）

- `moe_forward_batch`改为真正批量投影：ffn_latent_down、shared_up→activation→
  shared_down、ffn_latent_up都通过linear_mapped(n_tokens)（SYCL下gemm_raw）；
  路由gate仍在CPU双精度点积路径。
- 首次尝试把gate也走GPU F32 GEMM：8token SYCL批量结果max_abs0.1622、
  corr0.9998229、top10不一致，质量不可接受，已回退CPU gate以保持路由。
- 最终对拍：
  - CPU [1,1035] vs 顺序：max_abs0.005663，top10一致；
  - SYCL 8token vs 顺序：max_abs0.014381、corr0.99999904、top10一致；
  - SYCL 8token batch_forward **3055.78ms**（接线版4471.7ms，约1.46×）；
    整进程wall 4.30s（顺序6.24s，接线版5.93s）。
- 局限：routed experts仍逐token gemv_multi，是主要耗时；无跨token expert桶
  批量、无GPU gate/top-k；GDP/DSA状态/attention仍在CPU；128K prefill不可跑。
- 证据：[moe-batch-projected.txt](moe-batch-projected.txt)。

### 29. 跨token MoE专家assignment批量（第29轮）

- SYCL批量MoE保留CPU gate路由；把M=n_tokens×10个(token,expert)分配聚合成
  一个批量：每个assignment一行up输入(latent)，一次`gemv_multi(39,M,...,
  per_slice_x=true)`做全部expert up，CPU激活后一次`gemv_multi`做全部down；
  替代原先每token两次launch，显存权重仍由缓存管理。
- 8token SYCL batch相对顺序：max_abs=0.014381、corr=0.99999904、
  top10一致；batch_forward **2761.83ms**（上一轮3055.78ms，约1.11×），
  整进程wall3.98s（上一轮4.30s，顺序6.24s）。
- 32token重复模式批量5.78s/32=0.181s/token，相对8token的0.345s/token
  约1.9× per-token改善（仅批量扩展，无顺序参考）。
- 注意：尚未做专家桶矩阵块复用（同一专家被多token选中仍各算各的GEMV），
  只是launch/assignment批量；距离128K仍远，下一步需真正按expert分桶的
  M×K×N GEMM及GPU DSA/GDP状态内核。
- 证据：[moe-batch-experts.txt](moe-batch-experts.txt)。

### 30. 真正expert桶GEMM与local权重行复用（第30轮）

- 新增`sycl_backend::gemm_expert_buckets`：host把M=N×10个(token,expert)
  assignment按expert桶排序；每(bucket,row)一个WG128，把整行MXFP4权重
  (up408B、down2176B)一次装入SYCL local memory，再对桶内count个token复用；
  up/down均走bucket GEMM，之后按稳定packed assignment映射加权归并回token。
- 8token对拍：max_abs=0.005845、corr=0.99999972、top10一致（比assignment
  版0.014381更准）。但N=8平均桶长仅0.16，batch_forward3084.42ms，比上一轮
  assignment版2761.83ms慢约12%。
- 64token重复模式：9938.16ms vs上一轮10609.42ms，约6.3%提速
  (0.155s/token vs0.166s)；平均每expert约1.25次选择，桶复用收益有限。
- 结论：桶GEMM实现正确且对较大batch有小幅收益，但CPU GDP/DSA状态/attention
  主导其余时间；128K必须配合大token chunk+GPU状态内核，同时显著增大平均桶长。
- 证据：[moe-expert-buckets.txt](moe-expert-buckets.txt)。

### 31. GPU GDP状态递推内核及其集成评估（第31轮）

- 新增`sycl_backend::gdp_state_batch`：24 heads各一个WG128；每个WG按token
  顺序在设备上循环全部n_tokens；各线程负责状态行，local memory缓存k/q向量，
  完成decay、dot、rank-1更新和gdn输出。
- 独立探针对拍CPU双精度参考：nt=8 gdn_maxdiff3.54e-8、state_maxdiff1.30e-8，
  5.379ms/层；nt=64 gdn_maxdiff3.54e-8、state_maxdiff6.98e-9，25.159ms/层。
- 曾接入gdp_forward_batch：N8 batch 3463.46ms（原3084.42ms）、N64
  10675.26ms（原9938.16ms），且N8 max_abs0.01608，变慢且精度略差，已回退。
  原因包括每层状态/输入拷贝、临时分配、host前后处理开销；当前批量规模下
  CPU状态递推不是预想的主导瓶颈。
- 内核保留为已验证构建块；下一步需持久设备状态/减少拷贝，同时攻DSA
  attention/indexer和MoE计算；128K仍不可运行。
- 证据：[gdp-state-gpu-kernel.txt](gdp-state-gpu-kernel.txt)。

### 32. CPU DSA attention的AVX2负实验（第32轮）

- float AVX2点积+float FMA加权：8token batch max_abs0.16257、
  corr0.9998255、**top10不一致**，质量不可接受；N8 3337.92ms/N64 10175.13ms，
  也不比基线快。已拒绝。
- 保留双精度语义的AVX2 double点积（float→double转换+__m256d FMA），加权
  仍用原float路径：N8 max_abs0.00584507、top10一致；但N8 3188.22ms
  (基线3084.42ms)、N64 10069.91ms(基线9938.16ms)，慢3–4%。
  说明icpx对原双精度循环已优化得较好，转换开销反而吃亏；已回退。
- 证据：[dsa-attn-avx2-negative.txt](dsa-attn-avx2-negative.txt)。

### 33. HTTP冷prefill接入批量chunk路径（第33轮）

- `http_server.cpp`的`run_completion`不再逐token forward_token：新增
  `LUONNOTAR_PREFILL_CHUNK`（默认32），把prompt新后缀按chunk走
  `Session::forward_tokens`（批量线性、批量GDP/DSA投影、expert桶MoE）；
  生成答案追加的前缀缓存逻辑保持不变。
- 冒烟（冷进程，非流式，max_tokens=4，prompt20 tokens）：
  content仍为"I need to"、usage一致；prefill_s=7.437、decode_s=2.612、
  wall=10.10s。此前逐token prefill冒烟prefill_s=9.47、wall=11.75s；
  该微小prompt上prefill约1.27×更快（含chunk32/JIT冷缓存）。
- 仍远不能支持128K冷prefill；需要真正的GPU attention/状态内核和更大的
  批量预填，当前batch N64仍约10s/64tokens。
- 证据：[http-batch-prefill.txt](http-batch-prefill.txt)。

### 34. Session阶段计时与stream_write去重舍入（第34轮）

- `Session::forward_tokens`加入`LUONNOTAR_SESSION_TRACE`分阶段计时（embed/
  read/attn/ffn/write/total）。N=64初始拆分：
  embed0.23/read33.24/attn3136.59/ffn4062.48/write1893.35ms，total9127.31ms。
  发现stream_write仅CPU3×3流混合却占1.89s。
- 优化`stream_write`：按参考语义对stream/update做F16舍入，但每个元素只做一次
  （原在3个输出循环内重复舍入，stream 3×、update 3×），放入临时数组后复用。
  数值完全不变：N8最终logits与前版 max_abs=0.0（bit exact），top10一致。
- 优化后N64：embed0.23/read33.20/attn3276.17/ffn4050.87/write1015.97ms，
  total**8377.89ms**（8.8%提速）；stream_write1893→1016ms。
  新占比：ffn48%、attn39%、write12%；N8 total2795.36ms（之前约3084ms）。
- 下一步优先攻FFN/MoE和attention内核；128K仍不可运行。
- 证据：[session-timing-streamwrite.txt](session-timing-streamwrite.txt)。

### 35. MoE子阶段拆分与N128大chunk扩展（第35轮）

- 加入`LUONNOTAR_MOE_TRACE`：N64每MoE层平均gate12.8ms、
  proj(latent/shared)31.3ms、expert-bucket85ms、post3.6ms，合计MoE~3.76s/
  8.39s。expert桶主要受每层活跃专家H2D上传限制：约350个唯一专家×3.34MB
  ≈1.17GB/层；6.5GB VRAM放不下28层集合。proj仍是逐token读权重无tile复用。
- N128重复token batch：embed0.56/read66.41/attn5259.45/ffn6191.52
  (moe5694.78,dense496.74)/write2017.21ms，total13538.83ms；
  128/13.54s≈**9.45 tok/s** prefill吞吐，单token0.1058s vs N64的0.1313s
  （约1.24×）。大chunk能摊销专家上传。
- 仍主要受attn5.26s与专家上传限制；N<2048未走indexer top-2048；128K时
  CPU DSA attention的O(N²)和indexer将成灾难。128K仍不可运行，15 tok/s未达。
- 证据：[prefill-large-batch.txt](prefill-large-batch.txt)。

### 36. F16C/AVX2向量化stream_write舍入（第36轮）

- `mistral_frontend.cpp`的`f16_round`在`__F16C__`下改用
  `_cvtss_sh/_cvtsh_ss`（与手写位算法同为IEEE RN-even）；新增
  `f16_round_array`用`_mm256_cvtps_ph/cvtph_ps`一次转换8个float；stream_write
  对stream/update/3流mix值做连续数组向量舍入，替代逐元素std::ldexp。
- 数值：N8最终logits与旧版 max_abs=0.0（bit exact），top10一致。
- 时间：
  - N8 write127.57→14.72ms，total2795.36→2712.60ms；
  - N128 write2017.21→**214.32ms**（9.4×），total13538.83→**11948.13ms**；
    prefill吞吐128/11.948=**10.71 tok/s**（原9.45），总时间约1.133×改善。
  - 优化后N128拆分：attn5346.65、ffn6323.85(moe5821.76,dense502.09)、
    write214.32、read60.00、embed0.45ms。
- 剩余主导为attn5.35s与MoE5.82s；128K仍不可运行。
- 证据：[streamwrite-f16c.txt](streamwrite-f16c.txt)。

### 37. GDP sigmoid的AVX2近似负实验；N256正确基线（第37轮）

- 尝试用多项式exp2/位指数近似替换GDP卷积每token 16896个std::exp sigmoid。
  速度变快（N128 total~11948→11067ms），但N8最终logits相对原基线
  max_abs=13.04、corr=0.0056、top10不一致，质量灾难；已立即回退，不复用。
  （问题在实验辅助函数；不能由此推断所有AVX2 sigmoid近似都不可用。）
- 回退后正确基线（F16C stream_write已生效）N256重复token batch：
  embed1.28/read129.53/attn9866.10/ffn10730.07(moe9793.01,dense937.05)/
  write428.73/total**21163.25ms** → 256/21.16s=**12.10 tok/s** prefill-only；
  per-token0.08267s vs N128 0.09335s（1.13×）。仍未达15，且未含Q1 decode。
- 需要正确的快速sigmoid/GPU conv、GPU DSA attention/indexer、专家上传削减；
  128K仍不可运行。
- 证据：[sigmoid-exp-approx-negative.txt](sigmoid-exp-approx-negative.txt)。

### 38. 快速sigmoid失败原因：GDP对1e-7扰动的放大（第38轮）

- 仅把近似限制在`gdp_forward_batch`并加逐通道调试：全部16896通道的
  AVX2 sigmoid与标量std::exp sigmoid最大绝对误差只有约8.94e-8~1.19e-7
  （约1 ulp），逐值基本一致。
- 即便如此，N8最终logits仍max_abs=13.042、corr0.0056、top10不一致，
  平均logit0.003 vs基线-2.54。GDP Householder delta-net递推对扰动极端敏感：
  conv sigmoid的1e-7误差经27层状态更新与后续路由放大为完全不同logits。
- 结论：近似sigmoid不能用；需要bit-exact IEEE exp/正确性保持方案。此前
  任何float近似即使短序列偶然top10一致也不可接受。已再次回退，默认保留
  标量std::exp（F16C stream_write优化不变）。
- 证据：[sigmoid-approx-sensitivity.txt](sigmoid-approx-sensitivity.txt)。

### 39. GDP/DSA拆分与16×16 tiled GEMM（第39轮）

- N256正确基线：attn9884.75=GDP9010.00+DSA874.74；GDP每层proj~183ms、
  conv/state/post~74ms、wo~17ms，proj占大头（逐token重读权重）。
- 新增`sycl_backend::gemm_tiled`：WG256=16 rows×16 tokens，K tile=32；
  权重tile解码一次到local memory供16 token复用，激活tile供16 rows复用；
  支持5种类型。当前仅`LUONNOTAR_TILED_GEMM=1`启用。
- N128 tiled：total11948→8683.95ms（prefill10.71→14.74tok/s），
  GDP5346→3132ms、dense502→199ms；但最终logits top1相同(1032)、
  top10不一致，max_abs0.17294、corr0.99979。与sigmoid扰动类似：GDP对
  projection求和顺序变化极敏感，27层放大。故默认关闭，保留实验。
- 需要配对更接近参考的累加/归约顺序或降低扰动，同时继续GPU attention与
  expert优化；128K仍不可运行。
- 证据：[sycl-tiled-gemm.txt](sycl-tiled-gemm.txt)。

### 40. tiled GEMM精度恢复尝试：Kahan与fp64均失败（第40轮）

- 在16×16 tiled GEMM内改用Kahan补偿float求和：N128 total8297.50ms，
  但与普通tiled输出完全相同（max_abs=0.0），相对基线仍max_abs0.17294、
  corr0.9997905、top1同/top10不同。Kahan没有改变结果/被折叠，未修复偏差。
- 尝试double累加：SYCL运行时报
  `Required aspect fp64 is not supported on the device`（Arc A750无fp64）；
  不可用。
- 结论：tiled GEMM保留实验状态，默认关闭（仅LUONNOTAR_TILED_GEMM=1）。
  约1.37×速度提升真实，但GDP投影舍入改变导致偏差；需参考匹配的归约顺序
  或其它保持精度的计算路径。128K仍不可运行。
- 证据：[tiled-kahan-fp64-negative.txt](tiled-kahan-fp64-negative.txt)。

### 41. 选择性tiled GEMM仍破坏长轨迹top10（第41轮）

- 尝试只在非GDP路径开tiled（DSA/dense/MoE）：N128 total10248ms，但
  max_abs0.34941、corr0.99942、top1同、top10不同。
- 再把DSA/MoE也强制回原GEMM，只保留dense FFN tiled：
  N128 total11411.63ms、dense197.42ms（基线502.09ms）；
  仍max_abs0.18152、corr0.999799、top1同、top10不同。
- 结论：即仅4个dense FFN层改变投影归约顺序，也会经后续GDP输入影响长轨迹
  质量。当前质量门禁下tiled GEMM不能启用；已回退选择性guard，tiled保持
  默认关闭实验状态。需要参考匹配的累加顺序或更高精度方案。
- 证据：[tiled-selective-negative.txt](tiled-selective-negative.txt)。

### 42. N256默认启用tiled与HTTP chunk256（第42轮）

- 正确基线N512重复模式：total45365.78ms→prefill-only11.29tok/s
  （per-token0.0886s，差于N256的0.0827s）。attn21216(gdp19049,dsa2167)、
  ffn22879(moe20290,dense2589)、write966；DSA从N256到N512涨2.5×，GDP2.1×，
  O(N²) attention使更大chunk不再免费；N256仍最佳。
- tiled GEMM在N256与基线最终logits对拍：top1一致(1032)、**top10一致**、
  max_abs0.07161、corr0.9999566；batch_forward14185.13ms→18.05tok/s
  prefill-only。
- 因此分派规则改为n_tokens>=256自动用tiled（N32-255仍需
  LUONNOTAR_TILED_GEMM=1）；HTTP默认prefill chunk 32→256使长prompt真正受益。
  默认无env N256复测14313.96ms→17.88tok/s，top1/top10均与基线一致。
- 注意：这只是N256最终位置对拍，并非完整固定128K top1≥99%验证；N128 tiled
  曾top10失配（默认仍关闭）。128K indexer/attention、decode仍远未解决。
- 证据：[tiled-n256-default.txt](tiled-n256-default.txt)。

### 43. 128K严格SSE验收harness（第43轮）

- 新增`MoE/bench/strict_real_chat_128k.py`：
  - 读fixture-128k.json；transcript=固定长文档user消息+固定assistant确认+
    旧290条真实history；不设warm轮；
  - Q1为冷请求；Q2/Q3追加真实SSE生成答案并走正常prompt缓存；不发context
    shift请求，不做隐藏prefill；
  - 每题reasoning_effort=low、temperature=0、stream=true、
    include_usage=true、max_tokens=256；
  - 记录wall_s/first_content_s/usage prompt/completion/finish/timings/
    visible_tokens（/tokenize）以及
    total_tok_s=(prompt+completion)/wall、visible_tok_s、生成正文；
  - 汇总q1_total_tok_s/q1_visible_tok_s。
- 仅通过py_compile语法检查；由于当前引擎尚不能在实用时间内处理128K上下文，
  还未对128K fixture实际执行。
- 证据：[strict-128k-harness.txt](strict-128k-harness.txt)。

### 44. stream_write线程局部缓冲复用（第44轮）

- F16C优化后stream_write仍每调用分配stream_r/update_r/mix_v；改为resize复用
  的thread_local向量，无算术变化。
- N256默认auto-tiled：embed0.86/read121.36/attn5463.34(gdp5015.64,dsa447.69)/
  ffn8279.96(moe7938.50,dense341.46)/write411.68/total14282.17ms。
  write423.32→411.68ms（约2.7%），total约14.313→14.282s；
  最终logits与前版max_abs=0.0（bit exact）、top10一致。
- 仍由GDP约5.0s、MoE约7.9s主导，128K不可跑。
- 证据：[streamwrite-threadlocal.txt](streamwrite-threadlocal.txt)。

### 45. double精度AVX2 exp多项式仍不能替代std::exp（第45轮）

- 尝试用AVX2 double计算exp（degree-13 Taylor，r在[-ln2/2,ln2/2]，2^n位构造）
  再转float sigmoid，希望bit-for-bit匹配标量std::exp(float)。
- N8 batch_forward2148.52ms，但最终logits相对基线max_abs**12.6518**、
  corr**-0.00767**、top10不一致。
- 说明即使double精度exp转换到float，也不能在全部16896通道上与libm的
  std::exp(float)逐位一致；极少数1ulp差异仍被GDP递推放大成完全发散。
- 结论：除非能在整个输入范围内证明与std::exp(float) bit-exact，否则任何
  exp近似/替代都不可用；保留标量std::exp。已回退，默认不变。
- 证据：[sigmoid-double-exp-negative.txt](sigmoid-double-exp-negative.txt)。

### 46. 层主序长上下文prefill与自动选择（第46轮）

- 新增`Session::forward_tokens_layer_major(tokens, chunk, err)`：保存整段
  token的残差流（128K约4.8GB主机内存）；外层layer、内层token chunks；同一层
  全部chunk处理完才进入下一层，使该层活跃专家权重跨chunk保持VRAM缓存，
  避免长prompt每chunk重传整层专家。各chunk仍按token顺序推进GDP/DSA状态。
  复用批量linear/GDP/DSA/dense/MoE与逐token stream读写。
- `http_server.cpp`：新prompt后缀长度>chunk时自动走layer-major；短后缀仍
  普通chunked路径。默认chunk256。
- N512 chunk256对拍：layer-major26918.18ms→19.02tok/s；普通N512 tiled
  单chunk26076.14ms→19.63tok/s；最终logits layer-major vs普通 max_abs=0.0
  （bit exact）、top10一致。仅2个chunk时layer-major约慢3%（小桶开销），
  但128K多chunk场景是避免逐chunk重传专家所必需。尚未运行128K。
- 证据：[layer-major-prefill.txt](layer-major-prefill.txt)。

### 47. 首次越过DSA top-2048边界的长上下文测试（第47轮）

- 层主序chunk256自动tiled，重复token模式：
  - N2048：batch_forward109358.43ms→prefill-only18.73 tok/s；n_kv正好2048，
    尚未进indexer，全key attention；
  - N2304：batch_forward125639.95ms→18.34 tok/s；最后chunk越过n_kv>2048，
    实际执行DSA indexer/top-2048选择路径，无崩溃、缓存一致。
  - 2048→2304仅多256token却增加约16.3s（远非线性），CPU indexer/top-k在
    2304上下文已明显成为瓶颈；128K下将完全不可行，必须GPU化indexer/top-k
    attention。
- 层主序N2304残差流约86MB；状态仍正常。128K未测试；15 tok/s总口径未达。
- 证据：[long-context-2304.txt](long-context-2304.txt)。

### 48. 批量DSA索引器缓冲/权重加载复用（第48轮）

- `dsa_forward_batch`把每个token在n_kv>topk时重复加载的q_norm权重提前到
  每批量一次；qn/iq/iw/allowed/probs/scores复用；scores容量按几何增长而
  非每token精确reserve。
- CPU对拍layer3 ntok6 topk4：out/k/v/indexer maxdiff均=0（bit exact）。
- N2304层主序chunk256：129345.33ms（改前125639.95ms，本次慢约3%，可能噪声
  或提前加载开销）；不声称提速，保留用于128K避免每token大数组堆分配。
- CPU attention/indexer仍是>2048主要瓶颈；128K未跑。
- 证据：[dsa-indexer-buffer-reuse.txt](dsa-indexer-buffer-reuse.txt)。

### 49. DSA attention按head OpenMP并行（第49轮）

- probs改为n_head×allowed连续分片，各head写自己切片；增加
  `#pragma omp parallel for schedule(static) if(allowed.size()>=256)`，
  同时用于单token与批量DSA attention；小上下文仍串行。
- CPU dsa_batch_probe layer3 ntok6 topk4：out/k/v/indexer maxdiff=0（位级一致）。
- N2304层主序chunk256、OMP_NUM_THREADS=6：batch_forward118065.68ms→
  prefill-only19.51tok/s；串行N2304 125639.95ms/18.34tok/s，约1.064×
  （相对第48轮129.3s约8.7%）。仅在allowed>=256有效。
- CPU indexer打分仍是串行O(N²)，128K仍需GPU indexer/attention。
- 证据：[dsa-head-openmp.txt](dsa-head-openmp.txt)。

### 50. DSA indexer打分OpenMP并行及阈值调整（第50轮）

- indexer scores改为按j独立填充并加OpenMP并行。
- 先试阈值n_kv>=512：CPU dsa_batch_probe N6 topk4对拍仍位级一致；
  N2304层主序chunk256 OMP6耗时122150.40ms，比上轮串行indexer的
  118065.68ms慢约3.5%——~2K keys时每token并行区域开销大于收益。
- 将阈值提高到**4096**，N2304保持串行较快路径；128K级keys时应为更合适，
  但本轮未做N>4096实测，不声称已验证提速。CPU indexer仍为O(N²)，不能单独
  解决128K。
- 证据：[dsa-indexer-openmp.txt](dsa-indexer-openmp.txt)。

### 51. 128K严格harness小fixture端到端冒烟与问题历史修复（第51轮）

- 用自研HTTP SSE服务+强制chunk4触发layer-major，跑临时小fixture
  （短文档+2条历史+2题+max_tokens4；不是128K目标）。
- 发现旧helper只追加assistant回答、不追加上一题user；导致Q2 prompt不是
  上一请求的延续（服务端cached=0）。新128K harness改为追加真实user问题
  +assistant回答，使Q2/Q3是真正多轮延续并启用正常prompt caching。
- 服务端日志：
  Q1冷：prompt150、cached0、prefill29.264s、decode2.743s、wall32.01s；
  Q2：prompt161、**cached154**、prefill2.104s、decode2.349s、wall4.454s。
  → Q2完整复用Q1 prompt+回答token前缀；layer-major、SSE usage与/tokenize
  闭环通过。
- 128K fixture仍未实际运行；15tok/s总口径仍远未达到。
- 证据：[harness-smoke.txt](harness-smoke.txt)。

### 52. 批量预计算DSA indexer q/proj（第52轮）

- 当`state.n_kv+n_tokens>topk`时，对整个token chunk一次算qn_all LayerNorm、
  indexer_q_proj、indexer_proj与iw缩放（linear_mapped n_tokens）；
  替代状态循环里每token两次单token GEMV；不需要indexer的chunk整体跳过。
- CPU dsa_batch_probe层3 n6 topk4仍bit-exact（out/k/v/indexer maxdiff0）。
- N2304层主序chunk256 OMP6：117686.92ms vs上一轮118065.68ms（约0.3%），
  收益小因为attention/key-score仍主导；但消除了每token索引器投影调用开销，
  有利于更长上下文。CPU indexer key打分仍O(N²)；128K仍不可行。
- 证据：[dsa-indexer-batched-projections.txt](dsa-indexer-batched-projections.txt)。

### 53. 长历史DSA top-K选择改用nth_element（第53轮）

- `state.n_kv>=4096`时，top-2048选择从partial_sort(O(n log K))改为
  nth_element(O(n)期望)+仅排序选出的K；n_kv<4096保持原partial_sort
  （所有已测N<=2304运行路径不变）。
- CPU dsa_batch_probe N6 topk4仍bit-exact；>=4096分支本轮未实际跑，不声称
  已测提速。128K下可显著减少选择比较量，但key score仍O(N²) CPU主导。
- 证据：[dsa-topk-nth-element.txt](dsa-topk-nth-element.txt)。

### 55. 随机token基准真实性检查：撤销N>=256自动tiled（第55轮）

- 用seed20261224的伪随机256-token序列（非重复pattern）测试：
  - N256自动tiled：batch34767.68ms→7.36tok/s prefill-only；
    最终logits相对非tiled max_abs0.29516、corr0.999834、top1同/top10不同；
  - N256强制非tiled（原GEMM）：batch29367.58ms→8.72tok/s prefill-only。
- 重复token只选择少量专家，掩盖了大量expert H2D；随机token分散到约全部
  512专家，每层几乎全部专家都要上传，因此此前21.16s/12.10tok/s的N256结果
  严重偏乐观，真实随机输入基线约8.7tok/s。
- 因随机输入下tiled既更慢又top10失配，撤销N>=256自动tiled；tiled重新
  严格opt-in（LUONNOTAR_TILED_GEMM=1；LUONNOTAR_NO_TILED_GEMM可强制关闭）。
- 结论：此前所有重复pattern速度必须标为合成；当前真实随机prefill基线约
  8.7tok/s，离15tok/s总口径更远。128K未跑。
- 证据：[random-token-n256-reality-check.txt](random-token-n256-reality-check.txt)。

### 56. 随机token N1024层主序实测（第56轮）

- 随机序列seed20261224（[1]+1023个id1000..99999），FORWARD_BATCH+
  LAYER_MAJOR=256、OMP_NUM_THREADS=6、默认原GEMM（无tiled env）：
  N1024 layer-major chunk256 =100961.55ms → prefill-only **10.14tok/s**，
  整进程wall105s。
- 对比随机N256原基线8.72tok/s：per-token从0.1147s降到0.0986s（约1.16×）。
  原因：layer-major让一层约512个活跃专家在4个chunk间留在VRAM，避免每chunk
  重传。仍远低15tok/s；粗估一次49GB上传(~5-6s)之外仍有约93ms/token的
  计算/attention/indexer开销。
- 本轮无代码改动，是随机输入真实扩展测量；128K未跑。
- 证据：[random-1024-layer-major.txt](random-1024-layer-major.txt)。

### 57. 随机N1024层主序chunk调参（第57轮）

- 同seed20261224随机N1024、OMP6、默认原GEMM，无tiled env：
  - chunk256：100961.55ms→10.14tok/s prefill-only；
  - chunk512：116318.73ms→8.80tok/s，慢约15%。
- 更大chunk带来的临时MoE scratch/大batch attention开销超过减少chunk切换
  的收益；layer-major专家权重在两种chunk下都能驻留VRAM。暂保持默认
  chunk256；chunk1024未测。真实随机prefill最佳实测仍约10tok/s；128K未跑。
- 证据：[random-1024-chunk512.txt](random-1024-chunk512.txt)。

### 58. 随机N1024层主序阶段计时（第58轮）

- layer-major加入`LUONNOTAR_SESSION_TRACE`阶段计时（embed/read/attn/ffn/
  moe/dense/write/total）。随机N1024 chunk256 OMP6、默认原GEMM：
  embed5.97/read580.87/attn40110.83/ffn62923.02(moe58863.04,dense4059.97)/
  write1882.60/total105522.83ms（带trace；无trace前测100961.55ms）。
- 真实瓶颈：MoE约55.8%、attention/GDP+DSA约38.0%；读写embed仅2.4%。
  N1024尚未到top2048，但全key attention已40s；>2048 topK/indexer更灾难。
  MoE全512专家×10assignment/token约59s。128K需GPU MoE/attention/indexer，
  不是继续小修CPU。
- 证据：[random-1024-phase-trace.txt](random-1024-phase-trace.txt)。

### 59. 专家桶16×16 tiled GEMM实验（第59轮）

- 新增`gemm_expert_buckets_tiled`（WG256=16rows×16tokens，Ktile32），
  需`LUONNOTAR_EXPERT_TILED=1`启用；默认仍是原`gemm_expert_buckets`。
- N8重复pattern：4196.94ms vs基线2795.36ms（桶多为count1，严重变慢）；
  logits top1/top10同，max_abs0.00552。
- 随机N1024 layer-major chunk256 OMP6、EXPERT_TILED=1：
  104790.82ms vs基线100961.55ms（约3.8%慢）；top1/top10相同，
  max_abs0.07376、corr0.9999758。
- 原因：avg~20token桶上token tile导致权重tile被加载2次（ceil(count/16)=2），
  原桶内核每行权重只加载一次给全部count token；额外tile/barrier开销大于
  激活行复用收益。保留为opt-in实验，不声称提速；128K仍不可跑。
- 证据：[expert-bucket-tiled-negative.txt](expert-bucket-tiled-negative.txt)。

### 60. MoE gate按token OpenMP负实验（第60轮）

- 尝试对MoE CPU gate logits循环按token加OpenMP（nt>=64，6线程；各token写
  独立输出，数值不变）。
- 随机N1024 layer-major chunk256 OMP6：带gate并行110827.54ms vs基线
  100961.55ms（约9.8%慢）。推测6线程并发读6MB gate_w造成cache/内存争用，
  外加每次并行区域开销；无质量改变。已回退，默认恢复串行gate。
- 无提速声称；MoE计算/上传与CPU attention仍是128K阻碍。
- 证据：[moe-gate-openmp-negative.txt](moe-gate-openmp-negative.txt)。

### 63. 用户要求先跑通128K基线：固定fixture分段开始（第63轮）

- 用户确认：最终基线范围=完整严格Q1（130048冷prefill+256 greedy生成，
  HTTP SSE）；推进方式=先跑递增前缀长度分段基线，再跑完整128K。
- 从fixture-128k生成真实Q1渲染prompt，自研tokenizer得到130048 IDs
  （与builder一致）：vendor/fixture-128k-q1-tokens.txt。
- 分段设置：layer-major chunk256、OMP_NUM_THREADS=6、默认原GEMM（无tiled/
  expert-tiled env）。每段重置模型/状态。
- 第一个真实fixture前缀段 N=2048：batch_forward**209953.68ms** →
  prefill-only **9.75tok/s**，final logits保存
  vendor/fixture128k-prefix2048-0.bin。
- 已后台启动N=4096段（越过top2048，CPU indexer/attention预计使耗时大幅增加）；
  尚无完整128K结果。基线先记录，之后再做优化。
- 证据：[fixture-128k-prefix-baseline.txt](fixture-128k-prefix-baseline.txt)。

### 70. 用户新优先：16K prefill>=200tok/s；停止N32768基线（第70轮）

- 用户最新指令：先暂停完整128K/长分段基线，先在16K上下文prefill提速到
  至少200tok/s，再继续128K目标。已停止N32768后台运行并释放内存；Goal已
  更新（revision12）记录中间门槛。
- 当前真实fixture前缀N16384引擎prefill-only实测11.98tok/s（1367.535s），
  到200tok/s需约16.7×提升；完整128K/Decode暂缓。
- 首个实验：专家桶GEMM WG128→WG32。N8重复pattern batch2795.36→5253.25ms
  （约1.88×更慢）；logits top1/top10一致，max_abs0.00533。已恢复WG128。
- 结论：仅靠WG大小调参远不足以16K 200tok/s；下一步需重构GPU MoE/attention
  或找到数量级优化。
- 证据：[wg32-expert-bucket-negative.txt](wg32-expert-bucket-negative.txt)。

### 71. 用户提供XeStrata参考；评估可复用Intel XMX/DP4a算法（第71轮）

- 用户提示已放置`XeStrata-xe0.2.23-4.zip`；已解压到ignored vendor路径并
  检查Intel Xe相关源码：`iq_mmq_kernels.hpp`（XMX/DP4a int8 grouped MoE）、
  `prefill/moe_mmq.cpp`（激活int8量化、专家run-map、grouped GEMM、SwiGLU
  tail）、`gdn_chunk_esimd`（XMX FP16 chunked DeltaNet，GDP类似）、
  `flash_attn_i4r`/`qsa_prompt_attn_esimd`（GPU attention/QSA top-k）。
- 关键限制：XeStrata iq_mmq不支持MXFP4（type39）；我们的专家权重是MXFP4，
  不能直接调用。可借鉴其grouped专家调度/tile/量化算法，但需自研MXFP4的
  XMX/DP4a tile或精确W4A8路径，并在本模型质量门禁对拍。XeStrata不作为
  运行时依赖。
- 另测随机N1024单chunk（不layer-major）：103418.72ms，较layer-major chunk
  256的100961.55ms略慢；增大单chunk无收益，未改默认。
- 证据：[xestrata-reference-notes.md](xestrata-reference-notes.md)；
  [random-token-n256-reality-check.txt](random-token-n256-reality-check.txt)。

### 72. 受XeStrata启发的MXFP4 W4A8 DP4a专家内核（第72轮）

- 新实现`gemm_expert_buckets_w4a8`（仅`LUONNOTAR_EXPERT_W4A8=1`启用）：
  MXFP4权重精确解码成int码{0,±1,2,3,4,6,8,12}×d，激活每32值块量化为
  int8+float块scale，使用XeStrata同款`__spirv_SDotKHR`做4×int8点积。
  设备编译加`-Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product`。
- N8重复pattern：W4A8 4211.82ms vs基线2795.36ms（慢约1.5×，量化/meta开销
  主导小桶）；top1/top10同，max_abs0.21508/corr0.999626（int8激活量化带来
  更大数值偏差）。
- 随机N1024 layer-major chunk256 OMP6：W4A8 98112.80ms vs基线100961.55ms
  （仅约2.8%快，N1024未复验质量）。远不足以16K>=200tok/s；默认未启用。
- 下一步必须采用XeStrata的XMX joint_matrix grouped tile/Flash attention/
  分块GDN算法，不能停留在DP4a GEMV。
- 证据：[xestrata-inspired-w4a8-expert.txt](xestrata-inspired-w4a8-expert.txt)。

### 73. layer-major chunk1024负实验（第73轮）

- 在真实fixture N4096段尝试chunk256→1024，希望摊薄MoE专家桶开销。
  基线chunk256 391039.56ms/10.47tok/s prefill-only；chunk1024运行超过基线
  时长（>391s，超过7min仍未结束，已终止），无收益；默认保持chunk256。
- 再次说明16K>=200tok/s需XeStrata式XMX矩阵tile/GPU attention，不是CPU
  chunk调参。
- 证据：[layer-major-chunk1024-negative.txt](layer-major-chunk1024-negative.txt)。

### 75. OMP12线程负实验（第75轮）

- 随机N1024 layer-major chunk256、默认原GEMM：OMP_NUM_THREADS=12耗时
  113780.76ms，比OMP6基线100961.55ms慢约12.7%（cache/内存争用与并行开销）；
  保持OMP6最佳实测。CPU线程数调参无法弥补16K 200tok/s差距。
- 证据：[omp12-negative.txt](omp12-negative.txt)。

### 76. W4A8 thread-per-output 16×16 tile负实验（第76轮）

- 尝试把W4A8 DP4a专家内核改成TM16×TN16、WG256、KS256、local int8权重/
  激活tile、每线程负责一个输出、每32块scale相乘（类似XeStrata grouped tile
  的简化版）。
- N8重复pattern：4641.70ms（比旧W4A8 4211.82ms、原FP32基线2795.36ms更慢）；
  top1同但top10不同，max_abs0.56084、corr0.997577，数值更差。小桶下多数
  token lane空闲、累加顺序改变；不可接受。默认仍原FP32专家桶；W4A8仍仅env
  opt-in。未达到16K目标。
- 证据：[w4a8-thread-output-tile-negative.txt](w4a8-thread-output-tile-negative.txt)。

### 77. 用户授权复用XeStrata源码与无损sidecar（第77轮）

- 用户确认：允许直接复制/修改XeStrata源码并保留版权/许可证声明；允许对
  只读原GGUF的MXFP4专家生成无损/数值等价sidecar用于快速内核（如FP16/
  W4A8预解码），不丢专家/不剪枝。已写入xestrata-port-plan.md。
- 这解锁了直接移植Intel XMX joint_matrix grouped MoE / XMX attention /
  chunked GDN的实现路线；仍需适配Mistral5实际层与质量对拍，不能直接用
  XeStrata运行时（其无Mistral5支持）。
- 当前16K prefill基线仍11.98tok/s，中间目标>=200未达；128K完整验收暂停。
- 证据：[xestrata-port-plan.md](xestrata-port-plan.md)。

### 80. A750 XMX matrix_combinations实际探针（第80轮）

- 新增自研最小SYCL探针`MoE/runtime/tools/xmx_probe.cpp`，实际查询A750：
  Intel Arc A750确认支持int8 **8x8x32** 四种组合（atype/btype sint8/uint8，
  ctype7=int32）、FP16 **8x8x16**、BF16 **8x8x16**与BF16 **32x32x16**。
- 对应XeStrata SG8 Intel XMX路径；证明下一步可直接用joint_matrix int8
  8x8x32+int32 accumulator实现grouped专家tile，并有FP16/BF16 DPAS可用。
- 尚未实现tile内核；16K prefill基线仍11.98tok/s、>=200未达。
- 证据：[xmx-combinations-a750.txt](xmx-combinations-a750.txt)。

### 81. 首个可运行Intel XMX joint_matrix探针（第81轮）

- 新增`xmx_fp16_probe.cpp`：A=FP16 8x16 row_major，B=FP16 16x8
  row_major，C=FP32 8x8，nd_range(8,8)+reqd_sub_group_size(8)。
- 在Arc A750实际编译运行成功：相对CPU float点积参考 **maxerr=0，c0=-1**。
  证明我们自己的编译链可运行joint_matrix FP32累加XMX内核并结果正确。
- 下一步：按XeStrata实现int8 8x8x32（B用ext_intel_packed）与grouped专家
  tile；目前仍只是探针，不能提升完整前向；16K prefill基线仍11.98tok/s。
- 证据：[xmx-fp16-probe.txt](xmx-fp16-probe.txt)。

### 82. 首个可运行Intel XMX INT8 8×8×32探针（第82轮）

- 新增`xmx_int8_probe.cpp`：A=int8 8×32 row_major、B=int8 32×8 row_major、
  C=int32 8×8，nd_range(8,8)+subgroup8。
- A750实际编译运行：相对CPU int32点积参考 **maxerr=0，c0=-3**。
  说明普通row_major B即可跑通int8 8x8x32（本探针不需ext_intel_packed），
  为MXFP4整数码W4A8 grouped专家tile提供可用算术基础。
- 尚未集成到MoE/attention；16K prefill仍11.98tok/s、>=200未达。
- 证据：[xmx-int8-probe.txt](xmx-int8-probe.txt)。

### 85. FP16 XMX跨K=768循环累加探针（第85轮）

- A[8,768] FP16 row_major、B[768,8] FP16 row_major、C[8,8] FP32；subgroup8
  循环K每次16，joint_matrix_load+mad累加同一C，末尾store。
- A750实际运行：`xmx_fp16_kloop_8x8x768 maxerr=0 c0=-8`。
  证明长K循环的FP16 XMX tile累计正确，可作为MXFP4→FP16解码专家tile
  （K=768 up、4096 down）的算术基础，无需每32块复位累加器。
- 尚未实现MXFP4→FP16 tile或接入MoE；16K prefill基线仍11.98tok/s。
- 证据：[xmx-fp16-kloop-probe.txt](xmx-fp16-kloop-probe.txt)。

### 86-88. 首个XMX FP16专家桶集成与实测（第86-88轮）

- 新增`gemm_expert_buckets_xmx`（仅`LUONNOTAR_EXPERT_XMX=1`）：每桶TM8行×
  TN8token、WG8/subgroup8；MXFP4权重tile内解码FP16，激活F32→FP16；
  joint_matrix FP16 8x8x16、FP32累加、K循环、结果scatter。
- N8重复pattern：5201.42ms（原FP32基线2795.36ms，小桶更慢）；top1/top10
  一致，max_abs0.006402/corr0.999999686（FP16激活误差很小）。
- 随机N1024 layer-major chunk256 OMP6：98997.86ms vs基线100961.55ms，
  仅约1.9%快（N1024质量未复验）。WG8低占用/每K块barrier很可能是瓶颈；
  需要多subgroup工作组tile与更少barrier。
- 默认仍原FP32专家桶，XMX仅opt-in；16K200tok/s仍远未达到。这是首次把
  XMX真正接入前向路径（虽无数量级收益）。
- 证据：[xmx-expert-tile-first.txt](xmx-expert-tile-first.txt)。

### 91. XMX专家tile TM32×4累加器实验（第91轮）

- 将XMX FP16专家tile从每subgroup 8行×8token一个accumulator改为32行×8token、
  4个8x8 accumulator共享B激活tile（WG64=8 subgroup）。目标是4×减少
  XMX任务数并复用激活加载。
- N8重复pattern：3835.82ms，较TM8 WG64的3759.95ms略慢；仍远慢于原FP32
  2795.36ms。N8单桶只有1 token，token lane大面积空闲、4个accumulator的
  A权重解码/加载无法被充分利用；未跑随机N1024（N8已无收益）。
- 该TM32版本保持env opt-in LUONNOTAR_EXPERT_XMX=1实验，默认原FP32不变；
  16K200tok/s未达。

### 90. XMX/W4A8改动后的默认构建回归（第90轮）

- 在新增SPIRV整数dot编译参数、XMX/W4A8 opt-in内核与探针之后，重新构建：
  - `build_sycl_server.bat`成功（luonnotar_http_server.exe）
  - `build_runtime.bat`成功（CPU runtime/session_probe）
  - git工作区clean，origin/moe-mistral5同步。
- 默认前向不启用任何实验开关（XMX/W4A8/tiled均关闭），16K prefill基线
  仍11.98tok/s；没有新的速度结果。下一步仍是XMX tile/GPU attention优化。

### 89. XMX专家tile改为8-subgroup工作组（第89轮）

- 将XMX FP16专家tile从WG8单subgroup改为WG64=8个subgroup，每个subgroup
  独立8×8 tile，共享同一工作组K循环；目标提高占用率。
- N8重复pattern：3759.95ms（XMX WG8为5201.42ms，原FP32为2795.36ms），
  比WG8快但不及原FP32。top1/top10同，max_abs0.006402/corr0.999999686。
- 随机N1024 layer-major chunk256 OMP6：100040.83ms（XMX WG8为98997.86ms，
  原FP32 100961.55ms）；没有进一步收益，仍只有约1%改善。默认保持原FP32；
  XMX仅LUONNOTAR_EXPERT_XMX=1实验。16K200tok/s远未达。

### 78-79. XeStrata源码正式纳入third_party（第78-79轮）

- 按用户授权，将XeStrata xe0.2.23-4的COPYING、LGPL/MIT许可、完整
  `include/strata`、`src/kernels/xe`以及选定prefill源（moe_mmq、gemm、
  gdn_chunk等）纳入受版本控制的`MoE/third_party/XeStrata-xe0.2.23-4/`
  （530文件，约20.7万行；提交4ff3123）。
- 目的：后续可直接复制/修改Intel XMX joint_matrix grouped MoE、Flash/QSA
  attention、chunked GDN源码并保留许可；不再受MXFP4不支持的阻碍（可用
  用户批准的无损/数值等价sidecar）。
- 尚未开始可编译的XMX集成；当前16K prefill基线仍11.98tok/s，中间目标
  >=200未达，完整128K验收暂停。

### 69. N16384真实fixture分段完成（第69轮）

- N16384后台运行约22.79min后正常完成：
  batch_forward**1367535.38ms**→prefill-only16384/1367.53538=**11.98tok/s**，
  约83.5ms/token。运行期间内存低水位但未OOM，结束后free约24.7GiB。
- 已启动N32768段。仍远低Prefill>=221.1；完整128K Q1/Decode未跑。
- 证据：[fixture-128k-prefix-baseline.txt](fixture-128k-prefix-baseline.txt)。

### 67-68. N8192真实fixture分段完成（第67-68轮）

- N8192后台运行约11.76min后正常完成：
  batch_forward**705514.75ms**→prefill-only8192/705.51475=**11.61tok/s**，
  约86.1ms/token（N4096约95.5ms），模型页变暖与更大批量摊薄固定开销。
  运行中内存free最低约1.07GiB，最终完成未OOM，随后free回25GiB。
- 下一段N16384已后台启动。仍远低于Prefill>=221.1；完整128K/Decode未跑。
- 证据：[fixture-128k-prefix-baseline.txt](fixture-128k-prefix-baseline.txt)。

### 65-66. N4096真实fixture分段完成（第65-66轮）

- 第65轮N4096运行中（3.5min时WS23.6GiB、free1.25GiB，最终正常完成，
  未OOM）。
- 第66轮结果：batch_forward**391039.56ms**→prefill-only
  4096/391.0396=**10.47tok/s**。每token约95.5ms，比N2304的105.1ms略好；
  模型文件页已在OS cache中变暖，说明基线对host page-cache状态敏感。
- 已后台启动N8192段；仍远低于Prefill>=221.1新门槛，完整128K Q1/Decode
  尚未执行。
- 证据：[fixture-128k-prefix-baseline.txt](fixture-128k-prefix-baseline.txt)。

### 64. 新Prefill/Decode目标确认与N2304真实fixture分段（第64轮）

- 用户确认新目标：128K下Prefill>=221.1tok/s、Decode>=15.4tok/s，替代旧
  综合15；只硬性验收严格HTTP冷Q1；Prefill计时=请求到首个可见token就绪，
  Decode=(completion_tokens-1)/首token后到最终token；Q2/Q3仅报告缓存/SSE；
  其余固定负载/SSE/质量口径不变；Qwen4以后同样新形式、数值待定。
  Goal更新为revision8；协议文档与harness已同步（记录first/last_content及
  P/D tok/s、Q1通过标记）。
- 真实fixture前缀N2304段（首次越过top2048）：
  batch_forward242230.64ms→prefill-only2304/242.2306=**9.51tok/s**。
  N2048段9.75tok/s；两段都远低于221.1。
- 已后台启动N4096段；旧N4096中断不是因为异常，而是新目标确认时主动停止。
  尚无完整128K严格Q1基线、无Decode基线（分段只测了引擎prefill）。
- 证据：[fixture-128k-prefix-baseline.txt](fixture-128k-prefix-baseline.txt)。

### 62. expert-tiled KS=64调参负结果（第62轮）

- 随机N1024层主序chunk256 OMP6、EXPERT_TILED=1：
  KS32 104790.82ms；KS64 116132.89ms（约慢10.8%）；默认旧桶内核100961.55ms。
- 更大local tile（16×64权重+16×64激活）降低occupancy/barrier效率；KS32
  已更好但仍慢于默认桶内核。已恢复KS32，experttiled仍opt-in关闭；默认不变。
- 128K仍未跑；15tok/s未达。
- 证据：[expert-tiled-ks64-negative.txt](expert-tiled-ks64-negative.txt)。

### 54. nth_element top-K分支强制对拍（第54轮）

- 增加`LUONNOTAR_DSA_NTH`阈值覆盖（默认4096）；将阈值强制设为1，使
  N6/topk4测试实际走nth_element+sort分支。
- CPU dsa_batch_probe仍out/k/v/indexer maxdiff=0（bit exact vs partial_sort
  顺序路径）。证明在选择分值无平局改变的情况下nth_element分支保持同样
  top-K顺序与数值。>=4096真实长历史仍未实际运行（耗时风险）。
- 仍主要为CPU indexer O(N²)/attention；128K未验证、15tok/s总口径未达。
- 证据：[dsa-topk-nth-element.txt](dsa-topk-nth-element.txt)（本文新增
  LUONNOTAR_DSA_NTH 对拍结果）。

## 已冻结的旧路线资料

- Qwen4 4K 19.107 tok/s 三题严格证据、Qwen4 16K约16.4最好结果、Mistral
  llama.cpp基线/缓存实验、失败尝试和崩溃诊断都保留在
  `MoE/reports/strict-baseline-2026-12-23/`。
- **不再继续做基于llama.cpp参数的Qwen4/Mistral性能调参**；后续只在需要时
  用本地llama.cpp Vulkan离线取参考logits/输出。
- 额外事实：虽然最初的CPUID位读取显示不支持AVX-VNNI，实际编译并执行
  `_mm256_dpbusd_avx_epi32` 成功（输出24）；先前判断有误。后续自研CPU内核
  可以使用AVX-VNNI。为ggml参考构建启用AVX-VNNI的A/B在Qwen上未看到提速
  （4GB cache/share0.95 Q1 decode17.17 vs旧构建约19.8-20，可能是代码路径
  或运行波动）；不影响自研方向。

## 下一步实施顺序

1. 在不用ggml的前向里实现嵌入、RMSNorm、宽残差3-stream读写与线性层；逐层
   用离线参考抓取对齐中间量。
2. 实现GDP（q/k/v/卷积/L2 norm/Householder delta-net、递归状态）与DSA
   （RoPE/attention/indexer top-k/top-k mask、KV/indexer状态）；和参考logits
   对拍。
3. 实现latent-MoE路由（sigmoid、score-space bias、top10、权重归一与3.16缩放）
   + MXFP4专家+shared expert+squared-ReLU clamped；再NextN。
4. 自研tokenizer（GPT2风格、tekken-num3预处理、262144词表、special tokens）
    + chat template渲染 + token级会话。
5. SYCL/Level Zero在A750上的自研内核、无损sidecar重排与GPU/RAM/SSD专家调度；
   自研HTTP SSE服务。
6. 冻结参考集、逐位置top1≥99%与人工rubric；跑Mistral 4K/16K严格三题、
   max_tokens256、无context shift，追到15 tok/s。

## 当前限制与风险

- 目前没有可用的完整自研Mistral前向；GPU阶段尚未开始；15 tok/s远未验证。
- 机器的32GB RAM已经多次被llama.cpp缓存实验推到很低；后续自研引擎绝不
  重现“把全部专家同时读入RAM”的行为，必须按专家有界缓存/流式读取。
- 本文只申报已经完成并实际对拍过的自研部分；不把旧ggml基线的速度算作
  自研引擎成绩。

## 第94轮（2026-12-24）：token-tiled 量化 GEMM，逐位一致地减少投影耗时

- 热点重定位：本轮随机 N=1024 分段基线（119.46s）中，MoE 的 proj 约
  13.15s，GDP/DSA 的投影也走同一 `gemm_raw`；该内核每个 (token,row)
  工作组都重新解码同一行权重。仅优化投影即可同时覆盖 GDP、DSA 与
  MoE 的共享/潜空间投影。
- 新增 `gemm_raw_token_tiled`（`sycl_gemv.cpp/.hpp`）：WG128 仍对应一个
  输出行、每线程保持 `gemm_raw` 的 strided K 顺序与 `reduce_over_group`，
  但每个 WG 覆盖 TN 个 token，一份权重解码结果供这 TN 个累加器使用。
  TN 必须作为**运行时**值（默认 16）：编译期 `constexpr TN=16` 时编译器
  会改变归约/融合，使单个 GEMM 出现约 1 ulp 差异，经 GDP 递推放大为
  logits `max_abs~0.1`；运行时 tn 后 `max_abs=0`、逐位一致。
- 默认启用（`n_tokens>1`；`LUONNOTAR_NO_EXACT_GEMM_TILE` 回退；
  `LUONNOTAR_EXACT_TILE_TN` 可调 1..32，默认 16）。`build_sycl_server.bat`
  / `build_sycl_session.bat` / `build_runtime.bat` 均 exit 0。
- 正确性（实际运行）：五种类型（F32/F16/Q4_K/Q6_K/MXFP4）GEMM probe
  `max_abs=0, ndiff=0`，覆盖 ntok=32/256 和余数 20；随机 N=256 与 N=1024
  整模型 logits 对旧基线 `max_abs=0`、字节相同、top1/top10 相同
  （`rand256-gdptrace0.bin`、`rand1024-layermajor-0.bin`）。
- 性能（同一机器、随机输入、单次记录，负载波动大）：N=1024 旧 119.46s
  → 新默认 69.38s（复测 80.20s），约 1.49–1.72×；N=256 旧
  36.16–40.55s → 19.33–38.31s。N=1024 的 MoE 子阶段 proj
  13.15→4.63s（2.84×），expert 仍约 41s。
- 保留 opt-in 的探索：grouped FFN（`LUONNOTAR_MOE_BATCH`）、逐行解码的
  expert bucket（`LUONNOTAR_EXPERT_ROWDECODE`）、TN=16 的 XMX expert
  tile（`LUONNOTAR_EXPERT_XMX16`）。本轮单次测量中 grouped 单独无收益，
  rowdecode 无收益，XMX16（84.8s）不如 XMX8（68.8s）；均未默认启用。
- 证据与命令：[exact-token-tiled-gemm.txt](exact-token-tiled-gemm.txt)。
  真实 fixture 前缀 N=4096 重测：318.27s（旧记录 391.04s，约 1.23×），
  prefill-only 10.47→12.87 tok/s；最终 logits 对旧基线 max_abs=0。
  N=16384 未重跑，16K 仍以旧 11.98 tok/s 基线为准。
  未完成：真实 N=16384 fixture 复测；top1≥99% 与人工 rubric 验证。

## 第95轮（暂停中）：expert 子组内核与 exact-tile 边界分支优化

- `gemm_raw_token_tiled` 内层 token 循环改为 `tlim`，完整 tile 不再逐元素
  判断 token 边界；五种类型的 GEMM probe 仍全部 `max_abs=0, ndiff=0`。
  整模型计时/数值复测因用户要求暂停而中断，未取得新的基准数字。
- 新增 opt-in `gemm_expert_buckets` 的 `LUONNOTAR_EXPERT_WARP=1` 分支：
  WG128 拆为 4 个 32-lane subgroup，并行处理同一 (bucket,row) 的 4 个
  token；权重行仍只装入 local 一次，归约改为 subgroup 内。
  实测 N=1024 random、grouped1024 + exact-tile：95.93s 总时间、
  expert 44.78s，未优于既有 exact-tile 运行（69.38/80.20s）；logits 对旧
  基线 `max_abs=0.0721`、top1/top10 相同。默认未启用。
- 用户要求暂停，等明确说继续再继续。已停止中断后残留的 benchmark 进程；
  待续：tlim 的整模型复检与计时、grouped+XMX 稳定收益复测。

## 第96轮（2026-12-24 晚）：更正 tlim 回退，确认 expert 上传瓶颈

- **更正/回退**：第95轮 `tlim` 改动在 N=1024 实测 268.996s，而回退后
  75.71s（约 3.5× 回退）；数值依旧 `max_abs=0`。原因是去掉每 token 的
  条件分支破坏了编译器对运行时 TN 循环的展开/谓词化。已恢复原分支循环。
- 安静机复测：N=1024 默认 75.71s、expert 38.17s；
  grouped1024 + XMX8 82.52s、expert 38.27s → **XMX8 无稳定收益**，
  之前 68.8s 是噪声（需在 STATUS 旧记录中注意）。
- expert 阶段拆分（224 次 bucket 调用合计）：host≈14.7–15.5s、
  q.wait 上传≈7.5s、kernel≈13.8–14.1s，总计≈35.9–37.2s。
  `ExpertPool` 4.5GB 固定槽不改善 host（15.5→14.7s），无收益；
  `LUONNOTAR_EXPERT_FULL_LAYER=1` 整层顺序预载：host 2.45s 但
  upload 30.97s（48GB vs 27GB），总 87.12s，N=1024 更慢（logits max_abs=0）。
  证据：[expert-upload-phase-2026-12-24.txt](expert-upload-phase-2026-12-24.txt)。
- Session trace 增加 `gdp=`/`dsa=`：N=1024 一次运行 attn=24.47s
  (GDP 22.13s + DSA 2.34s)；GDP trace 的 proj/conv/wo ≈13.14/10.33/1.12s。
- 下一个里程碑：用新计时跑一次真实 N=16384 更新 16K 基线和构成，再选
  I/O 预取重叠或 GPU DSA attention/indexer。

## 第97轮（2026-12-24 晚）：真实 N=16384 新默认基线

- 当前默认（exact-tile + 4.5GB ExpertPool，full-layer 关闭）真实 fixture
  N=16384：**1184.36s → 13.83 tok/s prefill-only**（旧 1367.54s / 11.98，
  1.155×）；exit 0，logits 对旧 16K logits `max_abs=0`。
- 拆分：attn 483.28s = GDP 350.94s + DSA 132.34s；ffn 661.63s =
  MoE 635.93s + dense 25.70s；embed 0.33 + read 8.86 + write 30.04s。
  GDP：proj 172.55s、conv/state 156.74s、wo 19.49s。
- expert bucket 3584 次：host 31.38s + 上传等待 27.14s + kernel 340.32s =
  398.85s。16K 时 kernel 成为 expert 的主要部分（85%）；down 投影
  (rows=768) kernel 211.41s，是 up (rows=4096) 128.91s 的 1.64×，而 N=1024
  时两者几乎相等（7.05 vs 6.72s）；原因待查。每 chunk 平均 279.9 个
  distinct buckets（N=1024 random 为 210.9）。
- MoE 其余约 237s（gate/proj/post，尚未在 16K 拆分）。距 200 tok/s 仍约
  14.5×；未做 decode/strict HTTP Q1。证据：
  [fixture-16384-exacttile-2026-12-24.txt](fixture-16384-exacttile-2026-12-24.txt)。

## 第98轮：expert bucket 按 token 数降序调度

- `moe_forward_batch` 的 SYCL 路径新增：按 bucket 的 `counts` 降序稳定重排
  `(starts,counts,up_weights,down_weights)`（x_packed 保持不变），让最长
  workgroup 先启动、减少尾部空转；默认启用，`LUONNOTAR_NO_BUCKET_SORT=1`
  禁用。N=1024 random 与 N=4096 fixture logits 均 `max_abs=0`。
- N=1024 同一时段：有排序 84.00s / expert 42.94s；无排序 87.78s /
  expert 45.47s（约 4–6% 改善，但时间受 CPU load 波动影响）。
- N=4096：有排序 300.09s（旧 318.27s，约 1.06×）；expert 的 up/down
  kernel 为 30.39/34.09s（1.12×），而 16K 未排序时为 128.91/211.41s
  （1.64×）→ 尾部不均或时钟漂移假说仍需 16K 重跑确认。
  证据：[bucket-sort-2026-12-24.txt](bucket-sort-2026-12-24.txt)。

## 第99轮（2026-12-25 凌晨）：排序后 16K 复测，OpenMP routed 激活

- 排序后 N=16384：1188.57s（13.78 tok/s）vs 排序前 1184.36s（13.83），
  总时间在噪声内持平；logits `max_abs=0`。MoE 619.58s（前 635.93s），
  expert_phase 373.54s（前 398.85s）：down kernel 186.90s（前 211.41s，
  -11.6%），up 128.40s 基本不变 → 排序确实缓解了 down 投影尾部慢。
  该次 attn（497.37s）/dense/write 偏慢抵消了总收益。
- 16K MoE 新拆分：gate 79.55、proj 78.48、expert-timer 437.57、post 11.31s；
  expert-timer 比 expert_phase 多 64.03s 非 GEMM 开销（routed 激活/聚合/
  rmsnorm 等）。`relu_square_clamped_f32` 加 OpenMP parallel for
  （`if(n>=65536)`，逐元素 std::tanh 语义不变）。
  N=1024 加 relu/agg 计时后：relu 112 次合计 0.554s、agg 0.124s；
  logits 逐位一致；本次总时间 95.57s（负载高，不可与安静时直接比）。
- 下一步：16K 验证 OpenMP 激活实际收益；可继续把 aggregation 并行化，
  再考虑 GPU DSA/GDP 等大项。证据：
  [round99-16k-sort-omp.txt](round99-16k-sort-omp.txt)。

## 第100轮：OpenMP relu 后 16K 复跑

- 同环境 N=16384：batch 1265.52s（12.95 tok/s），logits 仍 `max_abs=0`。
  但这次所有阶段都比上一跑慢（attn 520.7 vs497.4；moe 672.1 vs619.6），
  是机器更慢的时间窗口，无法据此判断 OpenMP 的总收益。
- MoE trace：gate 79.62、proj83.83、expert-timer479.06、post12.89s；
  relu（OpenMP）7.34s、agg/rmsnorm 1.67s；expert_phase 415.32s
  （kernel up137.52/down209.23）。
- 关键：expert-timer − expert_phase − relu − agg ≈ 54.7s 落在 up GEMM 前的
  CPU 路由/bucket 准备：每 token 对 512 ids 的 stable_sort、2560 条 packed
  排序、x_packed 拷贝，以及 up_all/act_all（各10.5M float）/down_all 的
  零初始化。→ 下一轮优化；证据 [round100-16k-omprelu.txt](round100-16k-omprelu.txt)。

## 第101轮：削减 up GEMM 前的 ~55s CPU setup

- `moe_forward_batch` SYCL 路径优化：
  1) 每 token 的 top-10 从 512-id `stable_sort` 改为 10 项稳定插入选择
     （分数降序，平分按 id 升序）；2) 2560 条 assignment 的 `stable_sort`
     改为按专家的计数排序（计数→前缀→按原 token/j 稳定放置），bucket 直接
     由计数/前缀构造；3) `x_packed/up_all/act_all/down_all` 改用未初始化
     `UninitF32`，省掉每 chunk ~100MB 零初始化；4) MOE_TRACE 新增 setup。
- 正确性：N=1024 logits 仍逐位一致 max_abs=0。
- N=1024（高负载窗口）总 90.96s、expert-timer 44.26s；setup 合计 0.386s、
  relu 0.870s、agg 0.126s。此前 16K 推算 setup ~54.7s（N1024 线性约3.4s），
  现在 N1024 setup 0.386s。下一轮跑 N=16384 验证端到端收益。
  证据：[fastsetup-routing-2026-12-25.txt](fastsetup-routing-2026-12-25.txt)。
