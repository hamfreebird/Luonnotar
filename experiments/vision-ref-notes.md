# Muse Glimmer 1.5 视觉参考实现笔记（实验性）

本任务只新增以下文件，未修改现有源码、未使用/拷贝 llama.cpp、vLLM、SGLang 等推理实现，未提交 git：

- `experiments/muse_vision_ref.py`：纯 Python + NumPy + Pillow 的静态图像 mmproj 参考推理；仅 GGUF 读取、反量化、预处理和逐层数学 forward。
- `experiments/test_muse_vision_ref.py`：本任务的小型自测（纯数学/张量格式/契约 + 可选真实权重 50 层 smoke）。
- `experiments/vision-ref-notes.md`：本文件。

参考权重：`D:\Dev\library-muse-glimmer-1.5-latest\mmproj-7b7ccaf0d057.gguf`，下载完成后实测 `1,664,293,760` 字节，SHA256 `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`，与本任务给定值一致。运行脚本用 `D:\Dev\Python\python.exe`（Python 3.12.4、NumPy 2.2.6、Pillow 13.0.0；SciPy 仅用于向量化精确 erf，见下文）。

---

## 1. 视觉 embedding 在 prompt token 序列中的精确插入布局

以下均从官方 `tokenizer.json` 的 `added_tokens`、官方 `chat_template.jinja`、官方 `config.json` 和 HF 模型文档核对/实测得到：

| 项 | 值 | 说明 |
| --- | --- | --- |
| `<|image_start|>` | **200080** | 每张图展开后的第一个 token（文本模型自己的 embedding，不是视觉行） |
| `<|image_end|>` | **200081** | 每张图展开后的最后一个 token |
| `<|patch|>` / `config.image_token_id` | **200092** | 每个 merged patch/token 一个；视觉 embedding 行替换这些位置 |
| `<|image|>` | 200090 | tokenizer 中存在，但**当前 chat template 不输出它，勿使用** |
| `<|video|>` / `config.video_token_id` | 200091 | 视频占位，首期不支持；视频另见 vid_start=200082、vid_end=200083、vid_frame_separator=200087 |

### 展开规则

1. 当前官方 `chat_template.jinja` 的 `render_content` 对 `image` / `input_image` / `image_url` 内容块只输出一个裸 `<|patch|>`（ID 200092）；用户文本里的 `<|` 会被模板转义，不会产生额外媒体占位。
2. 官方 `MuseGlimmerProcessor` 做媒体占位展开：把每个裸 `<|patch|>` 替换成
   `[<|image_start|>] + N × [<|patch|>] + [<|image_end|>]`，其中 **N = num_vision_tokens = merged_grid_h × merged_grid_w**。
3. 因此单图展开后的 prompt ID 片段是：

   ```text
   [200080] + [200092] * N + [200081]        (总长 N + 2)
   ```

4. 若该片段首 token 在完整 prompt 序列中的下标为 `s`，则：
   - `prompt_ids[s] == 200080`，`prompt_ids[s + N + 1] == 200081`（两端仍用文本模型自身的 embedding）；
   - `prompt_ids[s + 1 + k] == 200092`，用我们返回的 `embeddings[k]` 替换其文本 embedding，`k = 0..N-1`。
5. **顺序**：`k = mr * N_w + mc`，即 merged 网格的 raster row-major（行优先，行慢、列快）。每行 `embeddings[k]` 长度为 **6656**、dtype **float32**、C-contiguous，已经包含最终无权重 RMSNorm，可直接 scatter 到文本模型的 image-pad 位置。
6. 每行对应一个 28×28 像素的 merged cell（2×2 个 14×14 patch）。行内 6144 维投影器输入采用 **dim-major 像素洗牌**：对每个 hidden channel `c=0..1535`，依次放 `[左上, 右上, 左下, 右下]` 四个 patch 的该 channel，即 `merged[o, 4*c+s] = x[4*o+s, c]`；不是 Qwen 式“先放完整 patch 0 的 1536 维再放 patch 1”。

### 常用尺寸对应

| 输入/规划后尺寸 | patch 网格 (H,W) | merged/token 网格 (H,W) | N = 视觉行数 | 展开后 span 长度 |
| --- | --- | --- | --- | --- |
| 28×28（最小 1 cell） | 2×2 | 1×1 | 1 | 3 |
| 56×56 | 4×4 | 2×2 | 4 | 6 |
| 100×100（resize 到 112×112） | 8×8 | 4×4 | 16 | 18 |
| 896×896（无需调整） | 64×64 | 32×32 | 1024 | 1026 |
| 1024×1280（resize 到 1008×1260） | 72×90 | 36×45 | 1620 | 1622 |
| 1792×1792 / 4000×4000（默认上限） | 128×128 | 64×64 | 4096 | 4098 |

- `result.layout` 直接给出：`num_vision_tokens`、`token_grid_hw=[merged_h,merged_w]`、`patch_grid_hw=[patch_h,patch_w]`、`original_size_wh`、`resized_size_wh`、`image_start_token_id=200080`、`image_end_token_id=200081`、`image_token_id=200092`、`expanded_image_span_length=N+2`、`patch_span_within_expanded_image_span=[1,1+N]`、顺序说明等。
- 辅助函数 `expanded_image_token_ids(N)` 返回 `[200080] + [200092]*N + [200081]`。
- 多图：按 prompt 中媒体出现顺序分别展开、视觉行按同一顺序拼接。单图已实现/自检；多图这期未专门跑。

---

## 2. smart_resize / 预处理 / 位置插值 / 最终 norm 的约定

### 2.1 官方 processor_config 核对

从官方 `meta-models/Muse-Glimmer-1.5-30B` 的 `processor_config.json` 的 `image_processor` 核对（本机官方资料目录原先没有此文件，已通过镜像只读获取）：

```json
do_convert_rgb=true, do_resize=true, do_rescale=true, rescale_factor=1/255,
do_normalize=true, image_mean=[0.5,0.5,0.5], image_std=[0.5,0.5,0.5],
resample=1 (PIL LANCZOS), patch_size=14, temporal_patch_size=2, merge_size=2,
max_image_tokens=4096
```

GGUF metadata 的 `clip.vision.image_mean/std` 同为 0.5，`clip.vision.image_size=896` 只是元数据默认值，不是固定输入大小。`max_image_tokens` 是 **merged 后的视觉 token 数上限**，不是像素预算，也不是 patch 数。

### 2.2 `smart_resize`（本实现）

`unit = patch_size * merge_size = 28 px` 为一个 merged cell。

1. `ideal_h = H/28`, `ideal_w = W/28`；若 `ideal_h*ideal_w > cap`，两边同乘 `sqrt(cap/(ideal_h*ideal_w))` 保比例缩到预算内。
2. 对两边各取 `floor/ceil`（至少为 1），得到至多 4 个 cell 网格候选，丢弃 `h*w > cap` 的候选。
3. 用宽高比误差 `abs((w/h)/(W/H) - 1)` 选最小；**并列时优先面积更大者**，再按 `h,w` 大者确定（公开笔记报告 100×100→4×4 cell=112×112 px，需 ceil 胜出；phase0 笔记指出参考实现的 set 迭代在精确并列时顺序不确定）。
4. 输出像素为 `(h*28, w*28)`；`patch_grid=(h*2,w*2)`，`token_grid=(h,w)`。除 floor/ceil 外不额外放大或缩小，不做中心裁剪、不补边，保持整个原图宽高比。
5. 极端细长比时，若 `h,w>=1` 与预算矛盾（如 1×cap 仍比原图更方），本实现回退为长边 `1×cap`、短边 `1` 的方向；这是本实现的稳健性选择，**不是官方已确认行为**。

自检样例：1024×1280→1008×1260（72×90 patches→36×45=1620 tokens）；100×100→112×112（16 tokens）；1024×512→1008×504（36×18=648 tokens）；4000×4000 cap4096→1792×1792（128×128 patches→64×64=4096 tokens）；56×952→56×952（4×68 patches→2×34=68 tokens）；112×952→同上 8×68 patches→4×34=136 tokens。896×896→64×64 patches→32×32=1024 tokens（未跑完整 896×896 forward，见自检节）。

### 2.3 resize / normalize / patchify

- Pillow 打开或接收 `PIL.Image`，统一 `.convert("RGB")`；`resize((target_w, target_h), Image.Resampling.LANCZOS)`（`resample=1` 即 LANCZOS）；不自动做 EXIF 旋转。
- 像素转 `float32`，`x = pixel/255`，再 `(x - 0.5)/0.5`，即值域 `[-1,1]`，RGB 三通道各自同一 mean/std。
- **静态图在 temporal patch 维复制为 2 帧**。每个 patch 的行向量顺序为 `(T,C,P_h,P_w)`：temporal 最外、其后 channel、再 patch 内像素，长度 `2*3*14*14=1176`。patch 行按 raster row-major（先 patch 行再列）。
- GGUF 中 `v.patch_embd.weight` 与 `v.patch_embd.weight.1` 各为 F32 `[14,14,3,1536]`（逻辑 `[1536,3,14,14]`），就是原权重按 temporal 切的两片。与官方原 BF16 权重 `model.vision_tower.patch_embedder.patch_embedding.weight [1536,1176]` 做了只读 range 对比：原权重前 588 列==GGUF `.weight`、后 588 列==`.1`，转换回 float32 后 **maxabs 均为 0**；交换两片则 maxabs 0.084。静态图两帧像素相同，所以 patch 输出为 `frame @ (W0+W1)^T`；`_embed_patches` 会检查两个 temporal 槽的像素行完全相同，否则拒绝（首期仅静态图）。

### 2.4 可学习位置表与 `use_ij_pos_encoding=true`

- 权重 `v.position_embd.weight`：GGUF dims `[1536,1024]`（F32），逻辑 `[1024,1536]`；按 **行优先 `(row, col)`** reshape 为 `[32,32,1536]`。与官方原 BF16 `[1024,1536]` 转 float32 对比 **maxabs=0**。
- `config.vision_config.use_ij_pos_encoding=true`（1.5 的关键变化）：目标 patch 网格高 `gh` 映射到表的行、宽 `gw` 映射到表的列；非方形图不能把 H/W 交换。1.0 的旧 xy 交换语义不在本实现范围。
- **half-pixel centres + 零越界 tap**：对输出轴长度 `n`，中心 `src_i = (i+0.5)*(32/n) - 0.5`；`lo=floor(src_i)`, `hi=lo+1`；lo 权重 `1-frac`、hi 权重 `frac`，若 tap 不在 `[0,31]` 权重置 0（索引仅 clamp 防越界，**不做 edge replicate**）。四角 bilinear 权重为 y、x 权重乘积，结果 `[gh,gw,1536]` 再展平为 raster `[gh*gw,1536]`。
- 自检：32×32 输入与表完全相同；2×2 表仅右下角=3.0 插到 4×4 时右下角=3.0×0.75²=1.6875（0.5625）；2×4 非方形手算表一致。

### 2.5 最终输出 norm（重要）

官方 `get_image_features` 在 `vision_projection`（mm.2）之后还有一个 **无权重、无偏置的 RMSNorm**：`perception_emb_norm = MuseGlimmerRMSNorm(eps=text_config.rms_norm_eps=1e-5, with_scale=False)`，即

```text
out = y / sqrt(mean(y^2, axis=-1, keepdims=True) + 1e-5)
```

该 norm 没有 checkpoint tensor，容易漏掉；实际上视觉行是替换文本模型 image-pad 位置的 **已归一化** embedding。因此：

- `encode_image(..., apply_output_norm=True)` 是默认值，返回经过该 norm 的 `[N,6656] float32`，可直接 scatter。
- `apply_output_norm=False` 返回 mm.2 后的原始投影（仍 `[N,6656] float32`），供主引擎自行处理/核对。
- `VisionEmbeddingResult.applied_output_norm` 和 `layout["applied_output_norm"]` 标明所选路径；`layout["final_rmsnorm_eps"]` 在启用时为 1e-5，否则 `None`。
- 实测 28×28 渐变图（1 token）：原始投影行 RMS≈1.88271，norm 后≈0.99999857；用原始行手算 RMSNorm 与 `apply_output_norm=True` 的返回 **maxabs diff = 0.0**。

---

## 3. 已实现的视觉塔与 projector 数学

全部 float32 运算，权重按需从 GGUF 读取/反量化，逐层计算后释放，不缓存全部反量化权重。

1. `x = patch_embed(rows) + pos_interp(gh,gw)`；`x = LN_pre(x)`（LayerNorm，weight+bias，eps=1e-5）。
2. 50 个 pre-norm block，`layer_types` 从官方 config 读入并与默认校验：
   - **37 个 `window_attention`**；**13 个 `full_attention`**，索引 `[3,7,11,15,19,23,27,31,35,39,43,47,49]`（每第 4 个从 1 计，外加最后一层）。
   - Attention：独立 q/k/v 线性（均有 bias）+ 独立 out 投影（bias）；16 heads × 96 dim；双向 softmax；scale=`1/sqrt(96)`；V 不变换。
   - **窗口**：32×32 patches/窗口（`pos_emb_height=32`、公开文档/笔记确认）。按空间块 `(row//32, col//32)` 分组；边缘窗口只含真实 patch，**不补/不算 padding token**；窗口按 raster 的窗口行列顺序，窗口内 raster。本实现保持 residual 为 raster，仅在窗口层 gather 后分段计算再 scatter 回，数学上等价于全程 window-major 排列。例：34×36 patches→窗口形状 `(32,32),(32,4),(2,32),(2,4)`，长度 `1024,128,64,8`；50×40→`1024,256,576,144`；4×68→`(4,32),(4,32),(4,4)`，长度 `128,128,16`。
   - **Axial 2-D RoPE**（每层，q/k 都旋转，V 不转）：theta=10000，head_dim=96。每个轴 48 维、24 个频率对，`inv_freq[k]=10000^(-2k/48), k=0..23`。规范（HF/原始 BF16）head 布局为 `[w0..23 | h0..23 | w0..23 | h0..23]`（即 `[w first-half | h first-half | w second-half | h second-half]`）；位置 1-indexed：`col+1` 给 width/column，`row+1` 给 height/row，raster 顺序；`freqs=cat(angle_w,angle_h,angle_w,angle_h)`；`rotate_half(x)=cat(-x[48:],x[:48])`，`x_rot=x*cos+rotate_half(x)*sin`。对应配对：维度 0–23 与 48–71 配（列轴），24–47 与 72–95 配（行轴）。
   - **GGUF Q/K 行排列修正（关键，真实权重实测发现）**：GGUF 的 `attn_q.weight`/`attn_k.weight` 行以及 `attn_q.bias`/`attn_k.bias` 在每个 96 维 head 内按“相邻成对 RoPE”重排，**不是**原始 BF16 的规范顺序。GGUF head 内下标 `g=0..95` 对应规范下标序列 `[0,48,1,49,2,50,...,23,71, 24,72,25,73,...,47,95]`。`restore_gguf_qk_to_canonical()` 在加 bias 后的 q/k 输出上按每 head 恢复规范顺序，再 reshape/做上述规范 RoPE。V、attn_out、MLP、patch/position、projector 均不重排。
   - MLP：`fc1`（1536→8960，有 bias）→ **exact erf GELU** `0.5*x*(1+erf(x/sqrt(2)))`（非 tanh 近似）→ `fc2`（8960→1536，有 bias）。无 gate、无 bias 缺失。
   - Residual：`x = x + Attn(LN1(x))`；`x = x + MLP(LN2(x))`。两个 LN 都是 LayerNorm（weight+bias，eps=1e-5）。
3. `x = LN_post(x)`（weight+bias，eps=1e-5；在 raster 顺序）。
4. **Dim-major 2×2 pixel shuffle**：`x.reshape(Hm,2,Wm,2,D).transpose(0,2,4,1,3).reshape(Hm*Wm, D*4)`，即 `out[o,4*c+s]=x[4*o+s,c]`，`s=0..3` 为 `(左上,右上,左下,右下)`，`o` 为 raster merged cell。1536×4=6144，正好接 mm.0 输入。
5. **Projector**（全部 bias-free、精确 GELU）：
   - `mm.0.weight`（GGUF dims `[6144,4096]`，BF16，逻辑 `[4096,6144]`）：6144→4096 → GELU；
   - `mm.1.weight`（`[4096,4096]` BF16）：4096→4096 → GELU；
   - `mm.2.weight`（`[4096,6656]` BF16，逻辑 `[6656,4096]`）：4096→6656（其后无 GELU）；
   - 默认再做 2.5 节无权重 RMSNorm(eps=1e-5)。

### GGUF 格式/类型核对

- 文件为 GGUF v3，20 条 metadata，810 个 tensor；tensor info 结束偏移 45935，按默认 alignment=32 对齐后 **data_offset=45952**。
- 按实际数字 type code 统计：**F32=0：507；Q4_1=3：200；Q8_0=8：100；BF16=30：3**。工作区 `.tensors.json` 把 type 8 写成 `Q2_K`、type 30 写成 `Q4_0_4_8` 是**错误标签**；本实现只信 numeric type code 与 GGUF 二进制 header，不读该 sidecar 判定类型。
- Q4_1：官方 ggml-common.h 的 `block_q4_1`={fp16 d, fp16 m, uint8 qs[16]}，32 元素/块、20 字节；低 nibble 为元素 0..15、高 nibble 为 16..31，`x=d*q+m`。用于 q/k/out 与 ffn_up。
- Q8_0：`block_q8_0`={fp16 d, int8 qs[32]}，32 元素/块、34 字节；`x=d*q`。用于 v 与 ffn_down。
- BF16：取 uint16 左移 16 位视为 float32，精确无损；用于 mm.0/mm.1/mm.2。
- F32：直接小端 float32；用于 patch/position/LN/所有 bias。
- GGML dims 反序即 PyTorch shape；反量化 flat C-order 后 reshape 为 `dims[::-1]`，线性层权重为 `[out,in]`，`y = x @ W.T + bias`。

### 真实权重与官方原 BF16 checkpoint 的交叉核对（只读 range 读取 metadata/少量 tensor，不读推理源码）

| tensor | 对比结果 |
| --- | --- |
| patch `v.patch_embd.weight` / `.1` | 与原 BF16 `[1536,1176]` 前后两片逐元素 **maxabs=0 / 0**；交换两片 maxabs=0.0842 |
| position `v.position_embd.weight` | 与原 BF16 `[1024,1536]` **maxabs=0** |
| mm.0 `mm.0.weight` | 与原 BF16 `[4096,6144]` **maxabs=0**（类型确为 BF16） |
| `v.blk.0.attn_v.weight`（Q8_0） | 同位置全矩阵 corr **0.999972**，RMSE 0.000184（纯量化误差） |
| `v.blk.0.attn_out.weight`（Q4_1） | 同位置 corr **0.997246**，不重排 |
| `v.blk.0.ffn_up.weight`（Q4_1） | 同位置 corr **0.995708**，RMSE 0.002646，不重排（也验证 Q4_1 解码本身） |
| `v.blk.0.attn_q.weight`（Q4_1） | 未重排同位置 corr 仅 **0.031872**；按上述每 head 映射恢复后全矩阵 corr **0.996089**，RMSE 0.002458；行匹配推断出的 96 维映射与公式完全一致 |
| `v.blk.0.attn_k.weight`（Q4_1） | 恢复后 corr **0.995371**，RMSE 0.002474；行匹配一致 |
| 层 1/12/49 的 q、k | 恢复后 corr **0.99554–0.99742**；抽样行匹配均与同一映射一致 |
| 层 0/1/12/49 的 q、k bias（F32） | 恢复后与原 BF16 bias corr=1.0、**maxabs=0**；未恢复同位置 corr 仅 0.027–0.280 |

因此 Q/K 的 GGUF 重排不是猜测，是由真实 GGUF 反量化与官方原 BF16 权重对比验证得到的。原始模型完整 BF16 checkpoint 共 12 个 shard；视觉/投影权重都在 shard12（官方 index 可查）。

---

## 4. 可调用 API

脚本无仓库内部依赖；可把 `experiments` 加入 `sys.path`，或直接 `python experiments/muse_vision_ref.py ...`。

```python
import sys
sys.path.insert(0, r"D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar\experiments")
from PIL import Image
from muse_vision_ref import MuseVisionReference, encode_image, expanded_image_token_ids

GGUF = r"D:\Dev\library-muse-glimmer-1.5-latest\mmproj-7b7ccaf0d057.gguf"
CONFIG = r"C:\Users\freebird\AppData\Local\Temp\muse-official\config.json"  # 可省略，默认即 1.5 配置

with MuseVisionReference(GGUF, config_path=CONFIG, max_image_tokens=4096) as model:
    image = Image.open("your.png")               # 或直接传路径字符串/Path
    result = model.encode_image(image)           # 默认 apply_output_norm=True
    emb = result.embeddings                       # np.ndarray, [N,6656], float32, C-contiguous
    layout = result.layout                        # dict: token_grid_hw, patch_grid_hw, N, token ids/span, 顺序等

    # 原始 mm.2 投影（不做最后无权重 RMSNorm）
    raw = model.encode_image(image, apply_output_norm=False)

    # 可选：限制 merged token 上限，例如只给 1024 tokens
    small = model.encode_image(image, max_image_tokens=1024)

# 一次性函数（内部加载后关闭）
# result = encode_image(GGUF, "your.png", config_path=CONFIG)

# 单图 prompt 展开
# ids = expanded_image_token_ids(result.layout["num_vision_tokens"])
# 完整 prompt 中把该 span 位置的 patch token（不含两端 start/end）替换为 emb 的对应行。
```

CLI：

```powershell
D:\Dev\Python\python.exe D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar\experiments\muse_vision_ref.py `
  --gguf D:\Dev\library-muse-glimmer-1.5-latest\mmproj-7b7ccaf0d057.gguf `
  --image your.png --config C:\Users\freebird\AppData\Local\Temp\muse-official\config.json `
  --max-image-tokens 4096 --out embeddings.npy
```

CLI 打印 JSON：shape/dtype/是否 C-contiguous/是否全有限/min/max/mean/std/行 RMS 统计/完整 layout/耗时。`--raw-projection` 可跳过最后 RMSNorm。其他可单独调用的辅助：`smart_resize(H,W,...)`、`plan_image(H,W,...)`、`patchify_image(image,...) -> (patch_rows[N,1176], plan)`、`interpolate_position_embeddings(...)`、`vision_rope_cos_sin(gh,gw)`、`apply_axial_rope(...)`、`build_window_layout(gh,gw,32)`、`pixel_shuffle_dim_major(...)`、`expanded_image_token_ids(N)`、`dequantize_tensor(...)`、`MMProjGGUF(path).get_tensor(name)`。

构造时校验 metadata、全部 810 个 tensor 名称/dims/type code 和文件完整性；缺 tensor 或截断会报错，不会误读。

---

## 5. 已做自检及结果

### 5.1 单元/格式/契约自测

命令：`D:\Dev\Python\python.exe -m pytest -q D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar\experiments\test_muse_vision_ref.py`

- 默认：**10 passed, 1 skipped**（skipped 为需要 `MUSE_VISION_REF_FULL=1` 的真实 50 层 forward 测试；真实 tensor table 测试正常运行）。
- 设 `MUSE_VISION_REF_FULL=1` 再跑全文件：**11 passed**。
- 覆盖：
  - `smart_resize` 官方文档样例/预算/非方形/超小图；
  - 34×36、50×40 ragged window 长度与 permutation 完整性，单窗口 identity；
  - 位置表 identity、半像素零越界 corner=0.5625、非方形行列顺序手算；
  - 轴向 RoPE 配对/范数保持/同内容下相对位置点积不变；
  - dim-major pixel shuffle 公式逐元素；
  - GGUF Q/K 行恢复映射逐元素（含 head 偏移）；
  - prompt 展开 `[200080, 200092×N, 200081]` 和 layout 字段；
  - 合成 Q4_1/Q8_0/BF16/F32 位级反量化、错误长度拒绝；
  - LayerNorm/RMSNorm/精确 GELU 数值；
  - 56×56 渐变图 patchify 的 raster、时间复制、归一化像素值；
  - 真实 GGUF 打开、810 tensors、type counts、data_offset=45952、关键 dims/type、`_validate_mmproj`。

### 5.2 真实权重 50 层 forward

命令：`$env:MUSE_VISION_REF_FULL='1'; D:\Dev\Python\python.exe -m pytest -q -s experiments/test_muse_vision_ref.py -k "real_small_image_forward_optional or real_gguf_tensor_table"`

- **2 passed**；56×56 常量色图（4×4 patches→2×2=4 tokens）完整 50 层+projector 用时约 **12.07 s**（此前另一次 8.41 s；本机同时有其他任务负载，时间会波动）。输出 `(4,6656) float32 C-contiguous`、全有限、行 RMS≈1.0。
- CLI 也用 56×56 RGB 渐变 PNG 实跑并通过 `--out` 保存 `.npy`：`shape=(4,6656) dtype=float32 C-contiguous finite=True`，行 RMS 0.999986–0.999997，打印 `elapsed_seconds=7.1312`（另一次公开 API 对同尺寸常量图的完整测试为 8.16 s）。

另用真实渐变图调用同一公开 API（全部为修复 Q/K 行排列后的结果）：

| 输入 | patch 网格 | token 网格 | 输出 shape | 用时（含读权重/反量化/全部计算/投影/norm） | 检查 |
| --- | --- | --- | --- | --- | --- |
| 28×28，cap16，`apply_output_norm=False` | 2×2 | 1×1 | `(1,6656)` | 9.218 s | 全有限，行 RMS 1.88271 |
| 同上 `apply_output_norm=True` | 2×2 | 1×1 | `(1,6656)` | 11.025 s | 行 RMS 0.99999857；与手动 RMSNorm(raw) maxabs diff **0.0** |
| 56×952 非方形，宽向 ragged | 4×68 | 2×34 | `(68,6656)` | 20.119 s | 全有限/C-contiguous；行 RMS min 0.9993268、max 1.0；窗口长 128,128,16 |
| 952×112 非方形，高向 ragged | 68×8 | 34×4 | `(136,6656)` | 22.772 s | 全有限/C-contiguous；行 RMS min 0.9991516、max 1.0；窗口长 256,256,32 |

说明：以上非方形用例实际走过 50 层、非方形 half-pixel 位置插值、超过 32 的轴 RoPE、窗口 gather/scatter、ragged 32×32 窗口、dim-major 合并和完整 projector。没有跑完整 896×896（1024 tokens）或 4096-token 基准/全分辨率耗时；按任务要求优先交付正确性参考实现，不做慢速全套基准。

---

## 6. 未验证点 / 不确定性与边界

1. **没有与 HF/PyTorch 全精度或现有推理引擎做端到端数值/logits 对拍**。架构来自官方 config/processor/tokenizer/模型文档、公开技术说明和权重结构交叉核对；没有执行或拷贝现有推理实现。Q/K 重排和 patch/位置/BF16 权重已对官方 BF16 权重做数值核对，但这不等于最终 embedding 逐元素等于官方实现。最终接入若追求 bitwise/高精度一致，建议主代理用现有运行时对同一小图做一次余弦/最大误差抽检。
2. **计算精度**：本实现 uniform float32（权重反量化到 float32，矩阵乘/softmax/erf 均 float32）。官方 BF16 前向或 llama.cpp 的混合精度（BF16/FP16/量化激活）会有差异；Q4_1/Q8_0 权重本身也有量化误差（上表 q/k corr≈0.996 即量化误差，不是布局错误）。没有模拟 BF16 舍入或 KV 缓存。
3. **Q/K 重排公式**：在原始 BF16 上逐值核对了层 0、1、12、49 的 q/k 权重与 bias，以及层 0 的 v/out/ffn_up；假定全部 50 层遵守同一 converter 规则（运行全部 50 层均使用该恢复函数，未逐层下载全部原 BF16 权重作全量比对）。V/out/MLP 没有重排。
4. **RoPE 频率细节**：采用标准轴向推导 `theta^(-2k/48)`、每轴 48 维/24 频对、1-indexed、`[w|h|w|h]` 分布与 24/24 轴划分（来自公开文档/架构笔记与论文“2D RoPE + 原位置表”说明）；没有外部引擎输出 oracle。Q/K 权重排列修正本身已由真实权重确认。
5. **smart_resize 细节**：按公开笔记/文档重建。精确并列（如 100×100 的 3×3 vs 4×4）采用“较大面积优先”以符合公开的 112×112 报告，但官方参考遍历 Python set 的 tie 顺序不保证；极端细长比的 `(1,cap)` fallback 是本实现自定。`max_image_tokens>4096` 代码允许但超出官方默认上限，位置表外推和结果未验证；建议集成保持 4096。`clip.vision.image_size=896` 不是强制输入分辨率。
6. **预处理 bit-for-bit**：使用 Pillow 13 的 `LANCZOS`、RGB 转换、`/255` 与 mean/std=0.5。官方文档只给 resample=1/参数；没有与官方 Pillow/torchvision 版本逐像素对比，JPEG 解码/EXIF/alpha 合成等上游差异未测；不应用 EXIF orientation。
7. **像素洗牌顺序**：采用公开架构笔记给出的 `out[o,4c+s]=x[4o+s,c]` dim-major 通道主序，和少数 Qwen 风格说明不同；本实现用该公式，未对外部输出做数值 oracle（但它是公开笔记中用真实权重做 mutation 验证的关键点，且与 mm.0 输入 6144 匹配）。
8. **最终 norm**：默认包含 `perception_emb_norm`（无权重 RMSNorm eps=1e-5），并已用 raw 输出数值验证两者关系；若主引擎自己会对视觉投影再做 norm，应使用 `apply_output_norm=False` 或确认主文本 embedding 的接口约定。任务原始提示只列了 mm.0/1/2，此 norm 是从官方文档/公开说明补充发现，需集成时确认。
9. **首期只做静态图**：temporal=2 复制；不实现视频、多帧、多图/交错文本完整 processor。`expanded_image_token_ids` 给出单图展开契约；多图按出现顺序拼接是文档推断，未跑多图。`<|image|>` id 200090 不是当前模板占位符。
10. **性能/内存**：参考实现逐层反量化，单次 forward 重复读 GGUF；50 层小图约 9–23 s（含系统负载波动），高 token 数会明显变慢；未实现分块投影器/GEMM 缓存/GPU。softmax 已按 query block 避免一次性分配 `[16,N,N]`，但大图仍需较大 FFN 中间缓冲（例如 N=4096 patches 时约 147 MB 单个中间矩阵）。
11. **现有源码状态**：`git status` 里 `core/` 等已有其他代理的修改，不是本任务产生的；本任务只新增 `experiments/` 下三个文件，无 git commit。
