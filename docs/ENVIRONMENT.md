# 运行环境与模型参考

> **历史文档（2026-12-25 起冻结）：** 本文记录旧自研阶段环境与模型，不是当前
> Inkling-2-mini + XeStrata 的验证环境。当前方向见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

本文记录 Luonnotar 已验证的硬件/软件环境和模型文件。它是参考基线，不是最低保证；其他环境不保证可运行。模型权重不包含在 Git 仓库中。

## 1. 已验证硬件

| 项目 | 实测值 |
| --- | --- |
| 操作系统 | Windows 11 家庭版 Insider Preview（10.0.28020，x64） |
| CPU | Intel Core i5-12490F，6 核 12 线程；支持 SSE4.2、AVX、FMA、AVX2、BMI1/2、AVX-VNNI；无 AVX-512、无 AVX-VNNI-INT8 |
| 内存 | 32 GB DDR4（2×16 GB，系统可见约 31.8 GiB） |
| 主板 | ASUS ROG STRIX B760-G GAMING WIFI D4（BIOS 1220） |
| GPU | Intel Arc A750，设备 ID `0x56A1`，448 个计算单元，最大工作组 1024，支持子组 8/16/32 |
| GPU 驱动 | 32.0.101.9175；Level Zero 1.17.39894+6；SYCL 报告 12.55.8 |
| 显存 | Vulkan/llama-bench 报告 8098 MiB；Vulkan budget 约 7.16 GiB；PyTorch XPU 报告 7936 MiB |
| PCIe | Level Zero Sysman 报告 Gen4 ×16；最大带宽 31,507,692,304 B/s；Resizable BAR 报告 `rebar:1` |
| 其他设备特性 | 无 FP64 设备支持；`ext_intel_matrix`、`ext_intel_esimd`、USM 分配可用 |

## 2. 工具链

| 工具 | 实测版本 / 位置 | 说明 |
| --- | --- | --- |
| Visual Studio 2026 Community | 18.13.1；MSVC 14.52.37025 | 提供 `cl.exe`、`link.exe`、`vcvars64.bat` |
| Windows SDK | 10.1.26100.9457 | Windows 头文件/库 |
| Intel oneAPI DPC++/C++ | 2026.2.1 | `icpx`、`ocloc`；提供 SYCL/Level Zero 运行库 |
| oneAPI Level Zero SDK | 1.33.1 | 头文件、`ze_loader.lib`；系统有 `ze_loader.dll` |
| CMake / Ninja | 4.4.4 / 1.13.2 | 本仓库核心构建脚本主要调用 `icpx`；CMake/Ninja 供周边工具使用 |
| Python | 3.12.4 | 要求 ≥3.10 |
| Python 包（实测） | NumPy 2.2.6、Jinja2 3.1.6、regex 2026.12.19、threadpoolctl 3.8.0、setuptools 84.2.1 | 视觉/测试另需 Pillow、SciPy、tokenizers、pytest |
| Git | 已安装 | 提交源码、文档和测试；不要提交模型/缓存 |

可选工具（仅用于实验/评估，不属于核心运行依赖）：Vulkan SDK 1.4.363.0、PyTorch XPU、OpenVINO、ONNX Runtime 等在本机可能存在；Luonnotar 核心不依赖它们。核心不依赖 PyTorch、llama.cpp 或 XeStrata 的运行时。

构建步骤和路径配置见 [BUILD.md](BUILD.md)。

## 3. 模型文件

Luonnotar 使用用户自行获取的 GGUF 文件；仓库不分发权重。当前验证的模型组如下（名称中的 hash 来自下载文件名/清单）：

| 文件 | 大小（字节） | 说明 |
| --- | ---: | --- |
| `model-ded20b3bb3e9.gguf` | 15,686,273,440 | 主模型 Muse Glimmer 1.5 30B INT4（Q4_K），必需 |
| `mmproj-7b7ccaf0d057.gguf` | 1,664,293,760 | 视觉投影器，可选；SHA-256 `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| `dflash-f60ab6dee108.gguf` | 1,883,980,192 | DFlash-2 drafter，可选；SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

主模型来自 Ollama 清单的 `application/vnd.ollama.image.model`；源文件名为 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`。预打包生成的 LNF1 主缓存大小为 **14,802,845,696 字节**。DFlash drafter 的 Q4_K 张量（36 个）可复用相同 group-256 映射，同时缓存原始 BF16 辅助张量。

主模型规格：

- GGUF v3，731 个张量（418 个 Q4_K + 313 个 F32），总权重元素 27,854,794,240；
- 52 层 dense decoder，hidden 6656，FFN 19968，32 个 Q head / 2 个 KV head（GQA 16:1），head_dim 128，词表 202,048；
- 层型 `[local, local, local, global]` 重复：局部 39 层使用 window=2048 的 sliding window 与 RoPE；全局 13 层为 full attention 且 NoPE；
- RMSNorm、SwiGLU、Q/K per-head norm、QK 缩放 `1/sqrt(128)` 与 `qk_scale_factor=3.87`、attention gate、output multiplier 0.19611613513818404、最终 logit softcap 20；
- tokenizer：byte-level BPE，200,000 base tokens + 2,048 special tokens；BOS 200000、EOS 200001、EOM 200007、EOT 200008、pad 200018；聊天模板内嵌在 GGUF 中。

更详细的计算图与张量布局见 [ARCHITECTURE.md](ARCHITECTURE.md) 和 [LNF1.md](LNF1.md)。

## 4. 官方参考来源

- 官方模型卡与配置：<https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B>
- 官方 GGUF 仓库：<https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF>
- 官方 INT4 量化规范/配置：`qat_quantization_spec.json`、`packed_quant_config.json`（`meta-models/Muse-Glimmer-1.5-30B-INT4`）
- Transformers MuseGlimmer 文档：<https://huggingface.co/docs/transformers/v5.20.2/model_doc/muse_glimmer>
- 官方 tokenizer.json / tokenizer_config.json 仅作为数据/规范使用。

模型权重与下载的辅助文件受其发布方的许可证和使用政策约束，详见 [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 5. 模型与缓存的交叉验证

- 将 418 个 Q4_K 张量逐块解码后与 group-256 仿射 scale/min 比较，全部通过；层 0 `q_proj` 第 0 行与官方 INT4 打包张量的前 32 个 4-bit code 完全一致。
- GGUF 中 `attn_norm` / `ffn_norm` 已包含 `weight + 1` 预处理；`attn_q_norm` 的 128 个值在首层全为 3.87，`attn_k_norm` 全为 1.0。
- SYCL + Level Zero 探针在 A750 上成功查询 448 个计算单元、7936 MiB 显存与 PCIe Gen4 ×16；W4A8 XMX 验证与 CPU 参考的误差见 [BENCHMARKS.md](BENCHMARKS.md)。

模型/工具版本变化可能改变驱动、显存可用量、数值和性能；报告问题时请附上 `python -m luonnotar doctor` 输出及 [CONTRIBUTING.md](../CONTRIBUTING.md) 中列出的环境信息。
