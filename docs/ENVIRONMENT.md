# 本机环境审计（2026-12-21）

## 硬件与系统

- OS：Windows 11 家庭版 Insider Preview，10.0.28020，x64。
- CPU：Intel Core i5-12490F，6 核 12 线程。CPUID 实测：SSE4.2、AVX、FMA、AVX2、BMI1/2、AVX-VNNI；
  无 AVX-512、无 AVX-VNNI-INT8。
- 内存：32 GB（2×16 GB DDR4-3800，可见总量约 31.8 GiB）。
- 主板：ASUS ROG STRIX B760-G GAMING WIFI D4（BIOS 1220）。
- GPU：Intel Arc A750，设备 ID 0x56A1，448 个计算单元，最大工作组 1024，支持子组 8/16/32。
  - 驱动：32.0.101.9175；Level Zero 1.17.39894+6（SYCL 报告 12.55.8）。
  - 显存：Vulkan/llama-bench 报告 8098 MiB 总显存（约 7.9 GiB）；Vulkan budget 约 7.16 GiB；
    PyTorch XPU 报告 7936 MiB。
  - PCIe：Level Zero Sysman 实测当前/最大 Link Gen4 ×16，最大带宽 31,507,692,304 B/s。
  - Resizable BAR：ggml-vulkan 设备信息报告 `rebar: 1`。
  - 无 FP64 设备支持（`has_fp64=0`），设备内核不得使用 double。
  - Vulkan 设备能力：`shaderFloat16=1`、`shaderInt8=1`、`shaderIntegerDotProduct=1`、
    `VK_KHR_cooperative_matrix=1`（枚举到 fp16 8×8×16 与 int8 8×8×32），但本地 llama.cpp Vulkan
    后端报告 `matrix cores: none`，未利用这些矩阵核心。
  - SYCL 设备方面包含 `ext_intel_matrix`、`ext_intel_esimd`、USM 设备/主机/共享分配、队列剖析等。
- 磁盘：D: 约 675.5 GB，总空闲在审计期间约 190–209 GB；C: 约 40 GB 空闲。

## 工具链（均已验证存在；带“已验证”的项目实际编译/执行过探针）

### 编译器与构建

| 工具 | 位置/版本 | 说明 |
| --- | --- | --- |
| Visual Studio 2026 Community | `D:\Program Files\Microsoft Visual Studio`，18.13.1 | MSVC 14.52.37025（`cl.exe`/`link.exe`/`MSBuild.exe`） |
| Windows SDK | 10.1.26100.9457 | 头文件、库、DXC 依赖 |
| Intel oneAPI DPC++/C++ | 2026.2.1（`icx`/`icpx`/`clang-cl`/`ocloc`） | `C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin` |
| oneAPI Level Zero SDK | 1.33.1 | 头文件、`ze_loader.lib`；`C:\Program Files\LevelZeroSDK\1.33.1`；系统已有 `ze_loader.dll` |
| CMake | 4.4.4 | PATH 提供 |
| Ninja | 1.13.2 | PATH 提供 |
| MinGW-W64 GCC/G++ | 16.2.0（WinLibs UCRT） | 备用编译器，非首选 |
| Git / GitHub CLI / Git LFS | 2.55.0 / 2.100.0 / 3.8.1 | Git 用户已配置 |
| 其他 | Rust 1.100.1、Go 1.26.11、Node 26.7.0、.NET、JDK 21、Ruby 4.0 | 本任务未用 |

环境入口：`D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat` 与
`C:\Program Files (x86)\Intel\oneAPI\setvars.bat`。直接运行 SYCL 产物需要 oneAPI 运行时 DLL 在 PATH 中
（否则出现 0xC0000135）；后续交付会把所需 DLL 放到运行目录或自动设置环境。

### GPU API 与验证结果

- **SYCL + Level Zero**：最小向量加法探针用 `icpx -fsycl` 编译并在 A750 上执行通过；
  报告 `device=Intel(R) Arc(TM) A750 Graphics`、`backend=Level Zero`、`compute_units=448`、
  `global_mem=7936 MiB`、`max_wg=1024`。
- **Level Zero Sysman**：自写 C++ 探针查询到 PCIe Gen4 ×16、BDF 0000:03:00.0。
- **Vulkan SDK**：1.4.363.0（`C:\VulkanSDK\1.4.363.0`），驱动报告 Vulkan API 1.4.359，
  包含 `glslc`、`glslangValidator`、`slangc`、`dxc`、SPIRV-Tools；`vulkaninfo`。
- **OpenCL**：Intel OpenCL 3.0 GPU（Arc A750）与 OpenCL 3.1 CPU（i5-12490F）；`sycl-ls` 可见。
- **ocloc**：版本 32.0.101.9176 (26.43)，可用于离线编译设备代码（待验证具体 DPAS 内核路径）。
- **PyTorch XPU**：
  - `D:\Dev\Aurora\.venv`：Python 3.12.4，torch 2.9.0+xpu、torchvision 0.24.0+xpu、pytorch-triton-xpu 3.5.0；
  - `D:\Dev\freebird-ai-ch\.venv`：torch 2.15.0+xpu、triton-xpu 3.9.0、Intel runtime 2026.1.2；
  - 两者 `torch.xpu.is_available()` 均为 True，识别 Arc A750（448 CU、7936 MB、无 fp64）。
  - 仅作为原型/探针工具，Luonnotar 核心不依赖 PyTorch。
- **OpenVINO / ONNX Runtime**：当前默认 Python 未安装，不在本方案依赖内。
- **CUDA / ROCm**：不存在。

### D:\Dev 与 D:\freebird_app 中发现的 AI 资源

- `D:\freebird_app\freebird-ai\runtime\sycl`：llama.cpp `1.1.0-dev`，build 12939，commit `0df40737c`，
  Clang 22.1.8；SYCL 后端，`GGML_SYCL_SUPPORT_XMX=yes`、DNNL、Level Zero API、VMM；
  `llama-bench --list-devices` 报告 A750 8098 MiB、空闲 4763 MiB（查询时桌面占用后）。
- `D:\freebird_app\freebird-ai\runtime\vulkan`：同 build 的 Vulkan 后端；
  设备信息：`rebar:1`、`fp16:1`、`bf16:0`、`int dot:1`、`warp size:32`、`matrix cores:none`。
- `D:\Dev\freebird-qwen-3.5-0.8b\tools\llama-bin`：llama.cpp `1.1.1-dev`，build 13121，commit `ee08e615a`，
  CPU-only（`llama-bench` 列出的设备为 none）；`llama.dll` 字符串含 `muse-glimmer`、`inkling2`。
- `D:\Dev\freebird-qwen-3.5-0.8b\tools\llama.cpp-master`：本地 llama.cpp 源码树（包含 Muse Glimmer 支持）。
  只用于环境事实记录；Luonnotar 不引用、不链接、不拷贝其代码。
- `D:\Dev\Python`：Python 3.12.4；numpy 2.2.6、numba 0.68.1、jax/jaxlib 0.11.1、llama-cpp-python 0.3.19
  （CPU-only 且较旧，无 Muse 架构标记）、pytest、PySide6、FastAPI 等。
- `H:\Dev\ollama-dl`：ollama-dl 0.2.0（editable 安装到 D:\Dev\Python），正在下载模型；
  下载器只识别 model/projector? 实际 `media_type_to_file_template` 仅包含 license/model/params/system/template，
  **不包含** `application/vnd.ollama.image.projector` 与 `application/vnd.ollama.image.draft`。
- 审计期间的外部变化：`D:\Dev\freebird-qwen-4-35b-A3B`（含 XeStrata 0.2.23 源码、预编译包、构建目录）
  在 04:50 左右被外部进程移除；`D:\Dev\XeStrata` 现为空目录。此前查到的 XeStrata 信息不再作为当前可用依赖。
  `D:\freebird_app\freebird-ai` 下的两个 llama.cpp 运行时及上述 llama.cpp 资源仍存在。
- WSL2：有 `archlinux` 发行版（版本 2，Stopped）；本任务选择 Windows 原生，不依赖 WSL。

## 模型与下载现状

- 下载命令：`D:\Dev\Python\python.exe -m ollama_dl muse-glimmer-1.5:latest`。
- Ollama 清单（registry.ollama.ai，2026-12-21 查询）：
  - 主模型 `application/vnd.ollama.image.model`：sha256 `ded20b3bb3e98b...`，15,686,273,440 字节（14.61 GiB），
    源文件名 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`；
  - 视觉投影器 `...image.projector`：1,664,293,760 字节；
  - DFlash draft `...image.draft`：1,883,980,192 字节；
  - 4 个 license、params（temperature 1、top_k 64、top_p 0.95）。
- 当前下载器仅下主模型与许可证/参数；视觉与 draft 不会下载。
- GGUF v3：731 个张量，39 个元数据键；418 个 Q4_K 张量 + 313 个 F32 张量；按张量维度总计
  **27,854,794,240 个权重元素**（27.855 B；官方模型卡把含约 1.8B 视觉编码器的总参数量写作 ~29.6B）。
- 模型规格（官方 `config.json` 与 GGUF 互相印证）：
  - 52 层，hidden 6656，FFN 19968，32 个 Q 头 / 2 个 KV 头（GQA 16:1），head_dim 128，vocab 202048，
    FFN SiLU SwiGLU，RMSNorm eps 1e-5，后范数 eps 1e-8，RoPE theta 500000（仅局部层），
    qk_scale_factor=3.87，output_multiplier=0.19611613513818404，final_logit_softcapping=20；
  - 层型 `[local, local, local, global]` 重复；全局层索引 3,7,11,...,51（13 层），为 full attention 且 NoPE；
    其余 39 层为 window=2048 的局部 SWA 且使用 RoPE；最大上下文标称 1,048,576；
  - tokenizer：byte-level BPE（GPT-2 风格），200,000 base tokens + 2,048 special tokens；BOS=200000、
    EOS=200001、EOM=200007、EOT=200008、pad=200018；提前分词正则来自官方 tokenizer.json；
  - 聊天模板内嵌于 GGUF `tokenizer.chat_template`；默认 reasoning_effort=xhigh；默认生成参数见上。
- 模型下载进度（审计记录）：04:47 约 3.0 GB；05:00 7.68 GB；05:09 11.63 GB；05:11 12.46 GB（79.4%）。
- 原始权重与许可文件都在 `D:\Dev\library-muse-glimmer-1.5-latest`，不得提交到仓库。

## 与官方 GGUF 张量布局的交叉验证

- 首层 `blk.0.attn_q_norm.weight` 128 个 F32 全为 3.87；`blk.0.attn_k_norm.weight` 全为 1.0。
- Q4_K 解码检查（首层 q_proj 首块）：super-block 的 d=0.0016422272、dmin=0.0002300739；
  8 个子块的 6-bit scale 解码后全为 1，min 全为 59，即同一 256 组使用统一 scale/min。
- 与官方 INT4 仓库 `model-00001-of-00004.safetensors` 按 HTTP Range 读取的 q_proj 第 0 行交叉比较：
  - 官方 weight_packed 为 `(q_even = byte & 0xF, q_odd = byte >> 4)` 顺序；GGUF 按 Q4_K 的
    “每 32 字节低半字节=前 32 个权重、高半字节=后 32 个权重” 存放；
  - 对前 32 个权重，两者解码出的 4-bit code 完全一致（8,10,6,11,9,9,9,9,7,7,10,10,8,8,6,3,
    12,10,8,8,6,8,10,6,11,12,13,11,6,11,7,5）。
  - 官方 scale/offset（0.001642227, -8.265625）与 GGUF d、-dmin×m/scale 对应（fp16 舍入误差量级）。
  结论：GGUF 保留了官方 QAT 的 4-bit codes；Q4_K block 内的 scale/min 是官方 group-size-256
  scale/offset 的复制表示；可无损预打包为 group-256 仿射格式。

## 参考文档

- 官方模型卡与配置：`https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B`（通过 hf-mirror 获取 config/README）。
- 官方 GGUF 仓库：`https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`。
- 官方 INT4 量化规范：`qat_quantization_spec.json`、`packed_quant_config.json`
  （`meta-models/Muse-Glimmer-1.5-30B-INT4`，通过 hf-mirror 获取）。
- Transformers 文档 MuseGlimmer：`https://huggingface.co/docs/transformers/v5.20.2/model_doc/muse_glimmer`。
- 官方 tokenizer.json（28,129,897 字节）与 tokenizer_config.json：hf-mirror，仅作数据/规范使用。
