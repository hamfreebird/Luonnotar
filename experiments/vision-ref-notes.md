# Muse Glimmer 1.5 视觉参考实现说明

`muse_vision_ref.py` 是 mmproj 静态图像视觉塔与 projector 的独立 NumPy/Pillow 参考实现，用于检查格式、预处理、位置插值和最终 embedding。它不是 GPU 优化路径；生产集成见 `luonnotar/vision.py` 与 `docs/ARCHITECTURE.md`。

## 计算流程

```text
RGB image
  -> smart resize -> raster patches (repeat still across two temporal slots)
  -> patch embedding + 2D bilinear position-table interpolation
  -> LayerNorm
  -> 50 pre-norm transformer blocks
       (32×32 window attention or full attention, axial 2D RoPE, exact GELU MLP)
  -> LayerNorm
  -> dim-major 2×2 pixel shuffle
  -> 3-layer GELU MLP projector
  -> weightless RMSNorm
  -> [num_vision_tokens, 6656] float32 embeddings
```

关键约定：

- 仅静态图像；单张图按官方 processor 在两个 temporal patch 槽位重复；
- `smart_resize` 按 patch/merge 对齐与像素预算确定尺寸，再用半像素双线性插值从可学习位置表取 2D 位置编码；
- 视觉塔的 GGUF Q/K 权重含特定排列；参考实现通过 `gguf_vision_qk_local_restore_permutation` / `restore_gguf_qk_to_canonical` 恢复后再执行注意力；
- 空间合并为 dim-major 2×2 pixel shuffle，随后三层 GELU MLP projector 与最终无权重 RMSNorm；
- 图像在 prompt 中展开为 `[200080] + N×[200092] + [200081]`；参考 embedding 的 N 行要注入 `[200092]` 对应位置（不含两端 start/end token）；
- `--image-max-tokens`（默认 4096）限制每张图合并后的视觉 token 数。

## 参考 API

```python
from experiments.muse_vision_ref import encode_image, expanded_image_token_ids, plan_image

plan = plan_image(width=56, height=56)      # 尺寸/预算规划
ids = expanded_image_token_ids(plan.num_tokens)  # start + N×image-token + end
result = encode_image("mmproj-7b7ccaf0d057.gguf", "red.png")
# result.embeddings: [N, 6656] float32
```

`encode_image` 可接受可选 `config_path` 覆盖视觉配置；未提供时使用内置/GGUF 元数据。完整 `VisionEmbeddingResult` 字段以源码为准。

## 数值与自检

- `experiments/test_muse_vision_ref.py` 包含 `smart_resize` 文档示例/预算、GGUF/tensor 布局、patchify、位置插值、RoPE、pixel shuffle 等合成测试；
- 真实 mmproj 的 50 层小图前向测试为 opt-in（耗时较长）；设置 `MUSE_VISION_REF_GGUF` 指向 mmproj 文件、`MUSE_VISION_REF_FULL=1` 开启可选完整测试；
- 参考视觉路径未与 Hugging Face 全精度 logits 做最终对拍；真实权重可用性和 sha256 见 `docs/ENVIRONMENT.md`。

```powershell
python -m pytest -q experiments/test_muse_vision_ref.py
$env:MUSE_VISION_REF_GGUF = "D:\models\muse-glimmer\mmproj-7b7ccaf0d057.gguf"
$env:MUSE_VISION_REF_FULL = "1"
python -m pytest -q experiments/test_muse_vision_ref.py
```
