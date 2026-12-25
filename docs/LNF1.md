# LNF1 无损预打包格式

> **历史文档（2026-12-25 起冻结）：** LNF1 属于旧自研后端；当前 XeStrata 默认后端
> 不使用该格式承诺。当前方向见 [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

`lnr_prepare`（CLI：`python -m luonnotar prepare`）将 GGUF 元数据和张量转换为 `weights.lnf`。它只重排和重存，**不改变 Q4_K 权重的数值**。实现位于 `core/src/lnf.hpp`、`core/src/prepare.cpp`、`core/src/engine.cpp`。

LNF1 同时用于主模型和 DFlash drafter 的辅助张量（例如原始 BF16 权重）；不同模型的 header 维度字段按各自 GGUF 元数据填写。

## 文件布局

1. `LNFHeader`（136 字节，little-endian，packed）
2. `tensor_count` 个 `LNFTensorEntry`（每个 152 字节，packed）
3. 0 填充到 `data_offset`（4096 字节对齐）
4. 张量数据，各自 256 字节对齐。

### LNFHeader

- `magic = 0x31464E4C`（ASCII `LNF1`）、`version = 1`
- `header_bytes`、`tensor_count`、`data_offset`
- 模型维度：`n_layer`、`n_embd`、`n_ffn`、`n_head`、`n_head_kv`、`head_dim`、`n_vocab`、`n_ctx_train`、`n_swa`（主模型为 52/6656/19968/32/2/128/202048/1048576/2048）
- 数值超参数：`rms_eps=1e-5`、`post_eps=1e-8`、`rope_theta=500000`、`qk_scale=3.87`、`output_multiplier=0.19611613513818404`、`logit_softcap=20`
- 特殊 token：`bos_id=200000`、`eos_id=200001`、`eom_id=200007`、`eot_id=200008`、`pad_id=200018`
- 保留字段填 0。

### LNFTensorEntry

`name[64]`、`storage_type`、`ndim`、`rows`、`cols`、`group_size`、`offset`（绝对文件偏移）、`codes_bytes`、`scales_bytes`、`biases_bytes`、`data_bytes`、保留字段。

#### `storage_type=1`：`LNF_TENSOR_Q4_GROUP256`

- 2D 权重，GGUF 的 `dims=[K,N]` 转成 `rows=N`、`cols=K`，`group_size=256`。
- `groups = rows * cols / 256`
- `codes_bytes = groups * 128`；`scales_bytes = groups * 4`；`biases_bytes = groups * 4`。
- 从 `offset` 起依次为：codes 区、FP32 scales 区、FP32 biases 区。
- 每个 256 权重组有 128 字节 codes（与 GGUF Q4_K block 的 128 字节 `qs` 完全相同）：4 个 32 字节 chunk；每个 chunk 的低半字节是前 32 个权重，高半字节是后 32 个权重。权重 `q ∈ [0,15]`。
- 每个组一个 FP32 `scale_g` 和一个 FP32 `bias_g`，反量化：`w_i = q_i * scale_g + bias_g`。

#### `storage_type=2`：`LNF_TENSOR_F32`

- 一维 F32 向量（例如 RMSNorm 权重）：`rows = 元素个数`，`cols = 1`，`group_size=0`，`data_bytes = rows * 4`。

#### `storage_type=3`：`LNF_TENSOR_BF16`

- 原始 BF16 字（用于辅助模型/DFlash 的 conv 等非量化张量）：`rows = 元素个数`，`cols = 1`，`group_size=0`，`data_bytes = rows * 2`。不在此阶段做浮点转换或重舍入；运行时按 BF16 解释。
- 2D 形状由前端从 drafter GGUF 元数据传给内核（例如 `linear_bf16_batch` 的 `out_rows` / `cols`）；LNF1 entry 本身只记录元素数。

## Q4_K → group-256 仿射映射

每个 Q4_K block（144 字节，256 权重）：

```text
d     = fp16(blk[0:2])      // 超块 scale
dmin  = fp16(blk[2:4])      // 超块 min-scale
qs    = blk[16:144]         // 128 字节 nibble codes
scales[0..11] = blk[4:16]   // 8 个 6-bit scale + 8 个 6-bit min
```

从 `scales` 解码 8 个子块的 `ds[j]`、`ms[j]`：

```text
j=0..3: ds[j] = scales[j] & 63;  ms[j] = scales[j+4] & 63
j=0..3: ds[j+4] = (scales[j+8] & 15) | ((scales[j]   >> 2) & 0x30)
        ms[j+4] = (scales[j+8] >> 4) | ((scales[j+4] >> 2) & 0x30)
```

对每个 block 验证全部 `ds[j] == ds[0]` 且 `ms[j] == ms[0]`；不满足则预打包失败（不静默重舍入）。通过后写：

```text
scale_g = float(d)    * ds[0]
bias_g  = -float(dmin) * ms[0]
codes   = qs            (128 字节，原样)
```

`scale_g*q_i + bias_g == (d*ds[j])*q_i - (dmin*ms[j])`，与 Q4_K 的反量化公式等价。全部 418 个主模型 Q4_K 张量通过了实际模型校验；层 0 `q_proj` 第 0 行 codes 与官方 INT4 打包张量逐项一致。DFlash 的 36 个 Q4_K 张量也属于 group-256 仿射形式，可复用同一路径。

## 加载方式

`Engine::load` 只读 header/directory，随后以 `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile` 映射整个文件。权重访问不产生 15 GB 私有内存副本，OS 页缓存按访问换入；`data_offset` 之后的映射区按 entry 的绝对偏移切片。主模型 LNF1 缓存大小约 14,802,845,696 字节；DFlash LNF1 缓存约 1.79 GB（含 Q4_K 与 BF16 原始字）。

预打包缓存可由 `python -m luonnotar prepare --gguf <path>` 生成；`--force` 强制重建。模型 GGUF 与 LNF1 缓存不进入 Git。
