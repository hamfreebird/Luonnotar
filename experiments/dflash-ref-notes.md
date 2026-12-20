# Muse Glimmer 1.5 DFlash-2 NumPy 参考实现说明

本子任务只新增了以下实验文件，未修改现有源码，未执行 `git commit`：

- `experiments/dflash_ref.py`：独立的 GGUF 读取、反量化、DFlash-2 前向、候选 selector 与贪心提议。
- `experiments/test_dflash_ref.py`：快速合成单元测试，以及需要环境变量开启的真实权重测试。
- `experiments/dflash-ref-notes.md`：本说明。

实现只依据 `dflash-notes.md` 的数学说明、GGUF/GGML 格式定义和实际权重统计自行编写，没有拷用
llama.cpp、vLLM、SGLang 等推理源码。代码注释为英文。

## 1. 权重文件与格式核对

### 1.1 完成状态

下载的 Aria2 进程 PID 11556 已退出，`.aria2` 控制文件已删除，下载日志末尾为
`OK ... download completed.`。最终实测：

| 项目 | 实测值 |
|---|---|
| 文件大小 | `1,883,980,192` 字节 |
| SHA-256 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| GGUF 版本 / alignment / data_offset | v3 / 32 / `13,077,920` |
| tensor 数 | 81 |
| 张量类型分布 | 36 个 Q4_K（码 12）、13 个 BF16（码 30）、32 个 F32（码 0） |

下载中途文件长度曾先到达最终长度但 SHA-256 不匹配；所以确实必须等 Aria2 进程退出，不能按文件长度判断。
最终文件头、tensor dims/类型码/offset 与 `.tensors.json` 的 81 条记录逐项一致，所有数据 offset 32 字节对齐，
最后一张量的结束位置正好等于文件长度。

`.tensors.json` 的 `type_name` 有误，本实现完全不用它决定类型：

- 标成 `"Q6_K"` 的 type 12 按 `ggml.h` 枚举实际是 **Q4_K**。
- 标成 `"Q4_0_4_8"` 的 type 30 按枚举实际是 **BF16**。

`experiments/dflash_ref.py` 支持的类型码为 F32=0、F16=1、Q4_0=2、Q4_1=3、Q8_0=8、
Q4_K=12、Q6_K=14、BF16=30。**真实文件只用到 F32/Q4_K/BF16**；其余五种只做了合成块自检，
其中 Q6_K 解码器未被真实权重使用，不能算经过真实模型验证。其他 GGML 类型明确报错，不会猜格式。

### 1.2 Q4_K 块布局与子块 scale/min 审计

Q4_K 每 256 个权重一个 144 字节 super-block：FP16 `d`、FP16 `dmin`、12 字节压缩的
8 组 `(ds, ms)`、128 字节 nibble codes。12 字节 scales 按 `unpack_q4_k_scales` 解包；每个
32 字节 qs 块的低 nibble 是前 32 个权重、高 nibble 是后 32 个权重，四个块组成 8 个 32 权重子块。
数学上第 `j` 个子块为：

```text
w = (d * ds[j]) * q - (dmin * ms[j])
```

`audit_q4_k_group256` 逐块审计了实际 DFlash 文件全部 **36 个 Q4_K 张量**（`fc` 加每层
q/k/v/output/gate/up/down，共 `1 + 5*7 = 36`），合计 **9,984,000 个 super-block**、
`2,555,904,000` 个权重、`1,437,696,000` 字节 Q4_K 数据。结果：

| 审计项 | 结果 |
|---|---:|
| `ds[0..7]` 全部等于 `ds[0]` 的块 | 9,984,000 / 9,984,000 |
| `ms[0..7]` 全部等于 `ms[0]` 的块 | 9,984,000 / 9,984,000 |
| 同时相等（group-256 条件） | 9,984,000 / 9,984,000 |
| 所有 `ds[j]` 的实际取值 | 全部为 **1** |
| 所有 `ms[j]` 的实际取值 | 全部为 **1** |
| 不同 FP16 `d` 位型数 | 3,779 |
| 不同 FP16 `dmin` 位型数 | 3,939 |
| 相邻 super-block 的 16 字节前缀完全相同 | 35 / 9,983,964 对 |

结论要分两层理解：

1. **每个 256 权重 block 内部**，8 个子块的 scale/min 并非八个独立参数，而是全部为 `1`；等价地，
   整个 256 组只有一个 `d` 和一个 `dmin`。因此
   `w_i = q_i * float(d) + (-float(dmin))`，这就是无损的 group-256 仿射量化。
2. **不同 256 权重 block 之间**，FP16 `d`、`dmin` 并不复制成同一个值；每个 super-block 有自己的
   缩放和偏置。审计中 `d`、`dmin` 各有数千种位型，相邻完整前缀几乎从不相同。

因此，**现有 LNF1 的 group-256 Q4_K 预打包可以直接复用于 DFlash 的全部 36 个 Q4_K 张量**：
codes 保持原 128 字节 nibble 布局不变，每组写一个 FP32 `scale_g = float(d)` 和
`bias_g = -float(dmin)`，反量化数值与原 Q4_K 公式一致，不需要按 32 子块回退，也没有重舍入。
这不覆盖 DFlash 的 13 个 BF16 张量（selector 与 10 个 conv_proj）以及 F32 norms/conv base，
它们需要各自的存储路径。审计在 NumPy 中耗时约 **5.745 s**。

### 1.3 张量方向（GGUF `ne` → 本实现数组）

GGUF dims 的第一维 `ne[0]` 是内存连续维。`GGUFReader.load_tensor` 返回形状为
`tuple(reversed(dims))` 的 float32 数组：线性权重变成 `[out, in]`，前向用 `x @ W.T`。

| GGUF 名称 | GGUF dims | `load_tensor` 形状 | 本实现中的含义 |
|---|---|---|---|
| `fc.weight` | `[33280,6656]` | `[6656,33280]` | `c_t = RMSNorm(W_fc s_t)`，输出宽 6656 |
| `enc.output_norm.weight` | `[6656]` | `[6656]` | **fc 后的 context norm** |
| `output_norm.weight` | `[6656]` | `[6656]` | **五层之后最终 mask-hidden norm** |
| `selector_hidden.weight` | `[6656,256]` | `[256,6656]` | `g_i = hidden_i @ W.T` → `[256]` |
| `selector_predecessor/successor.weight` | `[256,202048]` | `[202048,256]` | 词表行、rank 列；按全局 token id 取行 |
| `blk.*.attn_q.weight` | `[6656,4096]` | `[4096,6656]` | 32 个 query head 行优先 |
| `blk.*.attn_k/v.weight` | `[6656,1024]` | `[1024,6656]` | 8 个 KV head 行优先 |
| `blk.*.attn_output.weight` | `[4096,6656]` | `[6656,4096]` | 输出回 hidden 6656 |
| `blk.*.ffn_gate/up.weight` | `[6656,19968]` | `[19968,6656]` | 输出 FFN 19968 |
| `blk.*.ffn_down.weight` | `[19968,6656]` | `[6656,19968]` | 输出回 hidden 6656 |
| `blk.*.conv_proj.weight` | `[6656,1664]` | `[1664,6656]` | 输出 `2 sides × 2 taps × 416 groups` |
| `blk.*.conv_base` | `[6656,2,2]` | `[2,2,6656]` | 解释为 `[side, tap, channel]` |
| `attn_q_norm/attn_k_norm.weight` | `[128]` | `[128]` | 每个 head 内独立 RMSNorm |

两种 norm 的实际数值也显示它们来自 BF16 取值的 F32 存储（如 `0.390625`），但本实现按文件中的 F32 精确读取。
前面关于 `enc.output_norm`/`output_norm` 的分工已与主代理核对一致，且与张量在文件中的位置相符：
前者紧跟 `fc.weight`，后者位于全部 `blk.*` 之后。

## 2. 已实现的 DFlash-2 数学

### 2.1 上下文与 KV 状态

```text
c_t = plain_rmsnorm(W_fc s_t, enc.output_norm.weight, eps)
k_ctx(l,t) = RoPE_split_half(plain_head_rmsnorm(W_k(l) c_t, attn_k_norm(l)), t)
v_ctx(l,t) = W_v(l) c_t
```

`project_context(features)` 是无状态投影，输入 `[T, 33280]`，返回 `[T, 6656]`。
`features` 必须由调用方按记录顺序拼接目标层 `[2,14,26,38,50]` **完整 block 输出 residual**
（mixer residual + FFN residual 后、下一层输入 norm 之前），不能传 norm 后张量或错位一层。

`update_context(features, base_pos)` 对已处理位置追加每层 context K/V。上下文只保留每层
最后 `S=2048` 个位置的 FP32 环形缓存；因此一次追加超过 2048 行时只对最后 2048 行做 K/V 投影。
首轮可从一个非负绝对位置 `base_pos` 开始（通常为 0）；之后必须 `base_pos == draft.frontier`。
`frontier` 是下一个未处理 anchor 的绝对位置 `F`。`propose` 不改变 frontier 或 context，
由调用方在目标提交并处理新 token 后再追加对应目标特征。`reset()` 清零 frontier/context，
保留权重缓存。`sliding_window_pattern` 必须五层全为 local，否则明确报 NotImplementedError。

RoPE 为全 head 维 128 的 split-half：配成 `(d, d+64)`，`inv_freq[d]=theta^(-2d/128)`，
`theta=500000`；位置是绝对 scalar。角度在 float64 计算，cos/sin 转 float32 后作用于 float32 张量。
context K 先做每 head 的 plain RMSNorm 再 RoPE，V 无 norm、无 RoPE；query K 复用相同 `attn_k_norm` 权重。

### 2.2 Query block 与每层

物理宽度 `W=K+1`，位置 `F..F+K`，输入为 `[embed(anchor=x_F), embed(MASK)×K]`，MASK id 来自元数据
`201818`。在每层：

1. `n = plain_rmsnorm(x, attn_norm)`。
2. 计算 attention 动态卷积 `delta_a = (n @ attn_conv_proj.T).reshape(W,2 sides,2 taps,416 groups)`；
   用 **side 0** 的 base/delta 对 `n` 做两 tap 卷积得到 `prepared_a`。
3. `q,k,v = W_{q,k,v} prepared_a`；q 重塑为 `[W,32,128]`，k/v 为 `[W,8,128]`；
   q、k 各自做 per-head RMSNorm，然后 q、k 做 RoPE，v 不处理。
4. Attention：GQA，32 个 q head 按每 4 个映射到同一个 KV head；scale `1/sqrt(128)`；
   键为当前层环形 context（绝对位置 `<F`）拼接全部 W 个 query 列。掩码是严格的
   `abs(p_key - p_query) < 2048`，无因果方向限制，所以所有 query 列互相可见；
   距离恰为 2048 的键被排除。softmax 为 float32。
5. `projected_a = W_output @ attention`，再用同一 `delta_a` 的 **side 1** 做输出侧卷积得到
   `finished_a`，`y = x + finished_a`。
6. `m = plain_rmsnorm(y, ffn_norm)`（`ffn_norm` 用作 post-attention norm）；同样计算
   `delta_m` 与 `prepared_m`（side 0）。
7. `z = W_down (SiLU(W_gate prepared_m) * (W_up prepared_m))`；`x_next = y + finish_side1(z, delta_m)`。
8. 五层后 `hidden = plain_rmsnorm(x, output_norm.weight, eps)`，`hidden[:, 1:]` 即 K 个 mask hidden。

动态卷积实现严格按以下广播：同一 group-16 内的 16 个通道共享一个动态增量 `delta[i,s,t,g]`；
base 逐通道变化；`i=0` 没有上一行 tap；没有跨轮/跨请求历史：

```text
y[i,g,j] = (base[s,0,g,j] + delta[i,s,0,g]) * x[i,g,j]
         + (i>0) * (base[s,1,g,j] + delta[i,s,1,g]) * x[i-1,g,j]
```

本实现取 `s=0` 为 prepare/输入侧、`s=1` 为 finish/输出侧，`attn_conv_base` 的物理数组按
`[side,tap,channel]` 解释。这是由输入/输出侧次序、GGUF dims 反向布局和架构公式确定的实现假设。
实际权重统计与该解释相容（例如 attention side 0 的 tap-1 均值约 -0.0033、std 约 0.0958，
side 1 的 tap-1 std 约 0.0208），但统计不是对官方 kernel 的证明；若端到端出现系统性偏差，
应优先复核这一轴次序以及下面的 unary 约定。

## 3. Candidate selector 与可保留的 q 接口

对每个 mask hidden `h_i`：

```text
g_i = W_hidden h_i                    # [K,256]，默认再按 BF16 round-to-nearest-even
u_i = unary_logits[i]                 # [K,202048]，已由回调/后处理给出的 FP32 unary
C_i = top-16 token id，按 u_i 降序稳定排序；同分按 token id 升序
E_i[p,c] = u_i[C_i[c]] + sum_r W_pred[pred_token(i,p), r] * g_i[r] * W_succ[C_i[c], r]
```

- `i=0` predecessor 是 anchor token id；`i>0` 使用上一步实际选中的 draft token（条件贪心游走，不是全局路径优化）。
- 每一步取 `edges=conditional_edges[i]` 的最大值；平局取候选排名最小者（`np.argmax` 首次出现），
  选中 `d_{i+1}=C_i[argmax]`。
- 默认把 selector 的投影 `g_i` 做 BF16 舍入，因为架构文档说明当前 selector 接收 BF16 `g_i`；
  可用 `selector_bf16_hidden=False`（模块函数用 `bf16_hidden=False`）关闭。
- codebook 权重从 BF16 无损扩成 FP32 后参与计算，候选/unary 为 FP32。
- `draft.selector_greedy(mask_hidden, unary_logits, anchor_token_id)` 返回 K 个 `int`；
  `return_details=True` 或直接调用模块级 `selector_greedy(..., selector_hidden=..., selector_predecessor=...,
  selector_successor=...)` 返回 `SelectorGreedyResult`。

`SelectorGreedyResult` 保留 `candidate_ids [K,16]`、`candidate_unary_scores [K,16]`、
`conditional_edges [K,16]`（实际选中 predecessor 那一行的 E）、`selected_indices`、
`predecessor_tokens` 与 BF16 舍入后的 `projected_hidden`。目标若要计算正温度的
`q_i = softmax(conditional_edges[i] / temperature)`，这些边分数已足够；本参考没有实现采样或完整
`[16,16]` 全 predecessor 表，只保留了计算 q 所需的实际路径条件分布接口。

## 4. Unary logits、目标 LM head 与可切换假设

DFlash 文件没有 embedding 和 LM head，因此 `propose` 要求调用方提供：

- `embedding_fn(token_ids) -> [len(ids),6656]`，或直接给 `anchor_embedding`、`mask_embedding` 两个长度 6656 的向量。
  必须来自**目标模型**的 token embedding（anchor 的 id 是当前未处理 token；其余是 mask id `201818`）。
- `lm_head_fn(mask_hidden) -> [K,202048]`（别名 `unary_logits_fn`），`mask_hidden` 为五层后最终 norm 的 K 个 mask 列。

核对同目录目标文件 `model-ded20b3bb3e9.gguf`（只读）得到：

| 目标侧项目 | 实测 |
|---|---|
| `output.weight` | Q4_K，GGUF dims `[6656,202048]`，物理 `[202048,6656]`，与 `token_embd.weight` 是两个独立张量 |
| `muse-glimmer.logit_scale` | `0.1961161345243454` |
| `muse-glimmer.final_logit_softcapping` | `20.0` |
| 目标文档的最终 head | `final RMSNorm → lm_head (output.weight) → 乘 output_multiplier → 20*tanh(x/20)` |

`dflash_ref.py` 不读目标文件；目标 head 由主代理的回调接入。为了明确且可切换 unary 假设，提供：

```python
postprocess_unary_logits(raw_logits, scale=1.0, softcap=None)
# 等价于可选： y = raw * scale；若 softcap 非 None： y = softcap * tanh(y / softcap)
```

`MuseDFlashDraft(..., unary_scale=1.0, unary_softcap=None)` 与
`propose(..., unary_scale=..., unary_softcap=...)` 均支持覆盖；省略时使用构造器默认值。默认
**原样使用回调返回值**，不偷偷乘系数或 softcap。三种接法：

1. 回调已经返回最终目标 scores（例如回调内已做 target multiply + softcap）：保持默认 `scale=1.0, softcap=None`。
2. 回调返回原始 `mask_hidden @ target_output_weight.T`：传
   `unary_scale=0.1961161345243454, unary_softcap=20.0`（模块导出常量
   `MUSE_GLIMMER_1_5_TARGET_LOGIT_SCALE` / `..._SOFTCAP`）。
3. 实验其他假设：只乘系数保持无 softcap、只 softcap 不缩放、或原始 logits。

不要对已经处理过的 scores 再处理第二次。`postprocess_unary_logits` 的乘法作用在 logits 上；数学上
等价于线性层前对 hidden 乘同一系数，但与融合内核的舍入位置可能不同。目标元数据里的键名是
`logit_scale`（文档叫 `output_multiplier`），两者数值相同。

Muse Glimmer 1.5 官方 DFlash-2 的 unary 究竟取 raw、scaled-only 还是 softcapped final scores，
**本任务没有官方运行时 logits 可直接对照，未下结论**。下面真实目标权重测试也显示不同假设可能改变
最终 draft 路径；这需要主代理用目标验证/接受率确认。软 cap 是单调的，通常不改变 top-16 集合本身，
但会改变 unary 与 selector interaction 的相对权重。

## 5. 调用方式与状态语义

```python
import sys
sys.path.insert(0, r"D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar\experiments")
import dflash_ref as ref

draft = ref.MuseDFlashDraft(r"...\dflash-f60ab6dee108.gguf", cache_weights=True)

# features: [T, 33280] float32，目标 [2,14,26,38,50] 完整 residual 拼接
# base_pos: 这批特征第一行的绝对位置；常规追加时等于 draft.frontier
draft.update_context(features, base_pos=previous_frontier)

def embed_target(token_ids):
    # 目标模型实际 embedding；返回值 [len(token_ids), 6656]
    ...

def raw_target_head(mask_hidden):
    # [K,6656] -> [K,202048]；这里假设返回未缩放的 raw output.weight logits
    ...

tokens = draft.propose(
    anchor_token_id,
    K=15,                              # 产生 15 个 draft，物理块宽 W=16
    lm_head_fn=raw_target_head,
    embedding_fn=embed_target,
    unary_scale=ref.MUSE_GLIMMER_1_5_TARGET_LOGIT_SCALE,
    unary_softcap=ref.MUSE_GLIMMER_1_5_TARGET_LOGIT_SOFTCAP,
)

# 目标验证/提交后，再追加新处理位置的 features，然后进入下一轮。
# 需要中间量时：
res = draft.propose(
    anchor_token_id, K=2, lm_head_fn=..., embedding_fn=...,
    return_details=True, unary_scale=..., unary_softcap=...,
)
# res.tokens, res.hidden [W,6656], res.mask_hidden [K,6656], res.unary_logits [K,202048], res.selector

# 单独调用 selector（使用当前 draft 的三张 BF16 selector 表）：
ids = draft.selector_greedy(mask_hidden, unary_logits, anchor_token_id)

# 状态管理：
draft.reset()                 # 清 frontier/context/ring，保留权重缓存
draft.clear_weight_cache()    # 只释放缓存的 float32 权重，保留 context
```

约束与行为：

- `K` 必须是 `[1,15]` 的整数；`K=15` 对应 metadata `block_size=16` 的 anchor+15 masks。
  proposal 不影响 frontier；同一状态/输入重复调用结果确定一致。
- `return_details=True` 时 `unary_logits` 是经过选定后处理的最终 `u`，不是回调的原始数组。
- `cache_weights=True` 默认懒加载并缓存反量化后的 FP32 权重；实测全部缓存为
  `11,088,638,976` 字节。较小的 F32 norms/bases 始终缓存。`cache_weights=False` 只缓存很小张量
  （实测 `1,389,568` 字节），大矩阵每次用时重新反量化，显著更慢但 RAM 占用低。
- 该参考仅支持当前非因果、五层全 local 的已校验 manifest；错误 metadata、类型、shape 会明确报错。
- 参考为单序列/单线程状态，不包含批处理、采样 q、目标验证、KV 书签或线程锁。

## 6. 自检结果

环境：`D:\Dev\Python\python.exe`，Python 3.12.4，NumPy 2.2.6（OpenBLAS），i5-12490F（6C/12T），
约 32 GB 内存；以下时间是本机单次参考测量，不是性能承诺。

### 6.1 合成测试

命令：

```powershell
& 'D:\Dev\Python\python.exe' -m pytest -q '.\Luonnotar\experiments\test_dflash_ref.py' -k 'not real'
```

结果：**11 个快速测试全部通过**。覆盖：

- BF16 扩宽与 RNE 舍入 tie-to-even；
- Q4_K 手工打包块对独立标量解包/反量化参考（含非均匀 8 对 scales/mins，证明通用路径没有假定相等）；
- F16 扩宽，以及 Q4_0/Q4_1/Q8_0/Q6_K 合成解码（这些类型仅合成测试，未用于真实权重）；
- 自制最小 GGUF v3 文件：metadata、跳过大型字符串数组、tensor info 与 F32 读取；
- plain RMSNorm、split-half RoPE（位置 0、旋转配对、保范数）、动态分组卷积对独立标量循环；
- unary 后处理开关；selector 的稳定 top-k、同分 token id、条件贪心路径、同边权最低排名；
- local GQA 环形缓存/边界 `|距离|<S`、query 列非因果互相可见，对显式逐 head 循环；
- 一个 1 层 tiny 模型的完整 `_forward_block` 组合（卷积 prepare→qkv→norm+RoPE→GQA→finish→FFN→最终 norm），
  对只用单独验证过的基础函数的独立组合参考，误差 `2e-5` 内。

真实权重可选 pytest：

```powershell
$env:DFLASH_REF_RUN_REAL='1'
& 'D:\Dev\Python\python.exe' -m pytest -q '.\Luonnotar\experiments\test_dflash_ref.py' -k real
Remove-Item Env:\DFLASH_REF_RUN_REAL
```

结果：真实 manifest 校验、全量 Q4_K group256 审计、`cache_weights=False` 的 K=1 前向测试 **1 个通过**。

### 6.2 真实权重前向与耗时

前向自检使用了真实 DFlash 权重、真实目标 `token_embd.weight` 的 anchor id `200000` 与 mask id `201818`
两行；context features 是固定种子生成的合成 `[3,33280]` 小数值，不是任何 prompt 的目标 residual。
unary 使用隐藏相关的确定性假回调（仅验证 `[K,202048]` 接线）。`cache_weights=True`：

| 操作 | 耗时 (s) | 备注 |
|---|---:|---|
| 构造/解析 header | 0.369 | 未加载大权重 |
| `project_context` T=3 | 2.020 | 含 `fc` 解量化/缓存，之后 cache 886,073,344 B |
| `update_context` T=3 | 0.780 | 追加三层 FC 后 KV，之后 cache 1,158,705,664 B |
| 首次 `propose(K=1)` | 25.012 | 含其余权重懒加载/缓存，结束 cache 11,088,638,976 B |
| 热 `propose(K=1)`，W=2 | 1.1883 | hidden 全有限，RMs≈0.448 |
| 热 `propose(K=2)`，W=3 | 0.5809 | hidden 全有限，RMs≈0.471 |
| 热 `propose(K=15)`，W=16 | 1.151 | hidden `[16,6656]` 全有限，RMs≈0.468 |

该合成自检的贪心输出（token id）：

- K=1：`[57009]`
- K=2：`[4711, 2037]`
- K=15：`[95857, 3419, 65796, 3419, 102433, 195390, 177851, 3419, 102433, 14010, 177461, 113275, 3419, 27779, 14010]`
- 热 K=1 两次 hidden 与 conditional_edges 逐位相同；`reset()` 后重新追加同一 context、重跑 K=2 得到相同
  `[4711, 2037]`。

这些 token id 只是数值路径自检，没有语义正确性或接受率含义。

低内存模式同机、同类合成输入：

| 操作 | 耗时 (s) | 备注 |
|---|---:|---|
| 构造 | 0.263 | `cache_weights=False` |
| `update_context` T=3 | 1.629 | cache 29,184 B |
| K=1 首次 / 第二次 | 12.342 / 11.866 | cache 仅 1,389,568 B，无跨调用大权重缓存 |

### 6.3 接入真实目标 `output.weight` 的数值自检

额外一次性脚本（不在快速测试内）用只读、按 4096 行分块的真实目标 `output.weight` Q4_K 反量化计算
raw unary `[15,202048]`，其余仍是相同固定种子的合成 context、真实 anchor/mask 嵌入。原始 logits
全有限：min `5.079497`、max `34.844517`、std `2.652042`；首次分块解量化+matmul 约 8.293 s，
后续约 5.917 s。K=15 首次整轮 `propose`（含首次 draft 权重加载）共约 21.645 s。最终无 NaNs/Infs。

同一个 `mask_hidden` 与 raw logits 下比较 unary 处理假设：

| 假设 | 参数 | 得到的 15 个 draft token |
|---|---|---|
| raw logits 原样 | `scale=1, softcap=None` | `[1043, 563, 1626, 30, 24, 220, 29, 73, 319, 220, 220, 220, 28, 70567, 14675]` |
| 只乘 logit_scale | `scale=0.1961161345, softcap=None` | `[5422, 29, 24, 29, 24, 372, 713, 9751, 220, 30, 73, 517, 41, 1043, 8437]` |
| 乘 scale 后 softcap20（目标文档最终 head） | `scale=0.1961161345, softcap=20` | `[5422, 29, 24, 29, 24, 372, 713, 9751, 220, 30, 73, 517, 41, 1043, 8437]` |
| 只 softcap20 | `scale=1, softcap=20` | `[5422, 29, 24, 29, 24, 372, 713, 9751, 220, 30, 73, 517, 41, 1043, 8437]` |

最终处理后的目标 unary 实测范围 `[0.995348, 6.579503]`、std `0.498897`。同一真实 head 回调重放时
tokens/hidden/edges 完全一致。该实验只证明真实 tensor 形状与后处理接口自洽，并展示假设确实可能影响
draft 路径；**不能据此断言哪种 unary 假设是官方训练/推理约定，也不是接受率测试**。

## 7. 未验证事项、风险与遗留问题

1. **尚无接受率/目标验证结果**。没有运行完整目标模型从真实 prompt 抽取五层 residual，也没有让目标
   逐 token 验证这些 draft。上面的 token 列表均来自合成 context，仅用于数值烟雾测试，不能声称任何
   acceptance rate、语义质量或加速。
2. **没有与官方 DFlash-2 运行时做 logits 数值对照**。本实现是纯 FP32 NumPy 参考：Q4_K 反量化到
   FP32 后做普通 float32 矩阵乘，BF16 权重转成精确的 FP32 值，未复刻 fused/ composed 路径的 BF16
   activation/中间舍入，也未做 W4A8。深层网络的小舍入差异在近乎并列的 argmax 上可能改变 token；
   最终正确性只能由目标验证/接受率判断。selector 默认 BF16 舍入 `g_i` 的假设已做成开关。
3. **Unary 约定待端到端确认**。已做成 `unary_scale`/`unary_softcap` 可切换并导出目标元数据常量；
   目标文档最终 head 是乘 `0.1961161345` 再做 `20*tanh(x/20)`。官方 DFlash-2 selector 的 `u_i`
   到底用 raw、仅缩放、还是最终 softcapped scores，需要主代理真实接受率/对照目标 logits 验证，
   本笔记不冒充已确认。
4. **动态卷积的轴次序是依据架构公式与 manifest 的实现假设**：`[side,tap,channel]`、delta
   `[side,tap,group]`、side0 prepare / side1 finish。未直接查看或复制官方推理源码；若真实 target
   验证出现系统性错误，这是与 unary 一起应首先复核的地方。两 tap 内 `i>=1` 与无跨轮历史已独立单测。
5. **目标 features 的采集约定由调用方负责**。必须是目标层 id `[2,14,26,38,50]` 的完整 residual
   输出、按记录顺序拼接。`target_layers` 是 block id；若误把下一层输入 norm 或 embedding boundary
   当 tap，参考前向本身再正确也会得到错误 draft。目标 1.5 的残差/activation 数值方案应与目标实际
   capture 对齐（本参考仅消费调用方给的 float32 features）。
6. **Q6_K 等未出现在真实文件的类型只做合成自检**；若未来换量化文件，需新增真实 round-trip/对照。
7. **性能/内存**：默认权重缓存约 10.33 GiB；与 15.7 GB 目标模型同机且 RAM 紧张时应使用
   `cache_weights=False`（本机 K=1 约 12 s/轮）或验证后清缓存。没有 GPU/多线程并行实现。
8. **q 接口范围**：只返回实际 greedy predecessor 的 conditional edge scores，足以算
   `softmax(edges/temperature)`；没有实现正温度采样、完整全 predecessor 矩阵或将 q 回传给 target
   correction 的集成逻辑。当前仅支持 greedy proposal。
