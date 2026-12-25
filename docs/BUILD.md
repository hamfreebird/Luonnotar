# 构建与安装

> **历史文档（2026-12-25 起冻结）：** 本文描述旧自研引擎的构建流程，不是当前
> Inkling-2-mini + XeStrata 默认后端的构建/安装说明。当前四模型白名单与需求见
> [CURRENT_DIRECTION.md](CURRENT_DIRECTION.md)。

Luonnotar 由两部分组成：

1. **C++20/SYCL 核心**：`core/build/bin/luonnotar_core.dll`（由 MSVC + Intel oneAPI DPC++ 构建）；
2. **Python 前端**：`luonnotar` 包（CLI、tokenizer/chat、HTTP 服务、视觉与 DFlash 运行时）。

模型权重和预打包缓存不包含在仓库内。

## 1. 前置条件

当前仅在以下环境验证，见 [ENVIRONMENT.md](ENVIRONMENT.md)：

- Windows 11 x64；
- Intel Arc A750（8 GB）与已安装的 Intel GPU 驱动 / Level Zero 运行时；
- Intel oneAPI Base Toolkit 2026.2（DPC++/C++ 编译器、SYCL、Level Zero）；
- Visual Studio / MSVC C++ 工具链（含 vcvars64.bat）；
- Python ≥ 3.10。

`scripts/build_core.bat` 目前直接调用下面两个安装入口：

```bat
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
```

如果你的安装路径不同，请修改 `scripts/build_core.bat` 中的路径，或在已加载相应环境的命令行里直接用等价的 `icpx` 命令构建。

## 2. 构建 C++ 核心

在仓库根目录运行：

```powershell
.\scripts\build_core.bat
```

脚本使用以下主要选项编译共享库：

```text
icpx -std=c++20 -O3 -march=alderlake -fiopenmp -fsycl \
  -fno-math-errno -fno-trapping-math \
  -DLNR_BUILD_DLL -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS \
  -Icore\include -Icore\src -shared \
  core\src\api.cpp core\src\engine.cpp core\src\gpu_sycl.cpp \
  core\src\prefill.cpp core\src\gguf_reader.cpp core\src\prepare.cpp \
  -o core\build\bin\luonnotar_core.dll
```

并复制 Intel OpenMP/运行库 DLL 到 `core\build\bin`。构建产物不会进入 Git。

注意：

- `-march=alderlake` 是本机特化选项；其他 CPU 可能需要调整指令集配置，且性能/正确性未验证。
- 直接运行 SYCL 产物需要 oneAPI 运行时 DLL 位于 DLL 搜索路径。`luonnotar/core.py` 会在加载核心 DLL 时尝试加入 `C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin`；如仍出现 `0xC0000135`，请先运行 oneAPI 的 `setvars.bat` 或手动设置 PATH。
- 可用环境变量 `LUONNOTAR_CORE_DLL` 指向其他位置的核心 DLL。

## 3. 安装 Python 包

在仓库根目录：

```powershell
python -m pip install -e .
```

视觉功能需要 Pillow 与 SciPy；测试/对照工具需要 tokenizers 和 pytest。可直接安装：

```powershell
python -m pip install -e ".[dev,vision]"
```

依赖项声明在 [../pyproject.toml](../pyproject.toml)。核心运行时依赖包括 Jinja2、NumPy、regex 和 threadpoolctl；`vision` 额外安装 Pillow 与 SciPy。

安装后可执行 `python -m luonnotar --help` 或使用 `luonnotar` 入口命令。

## 4. 准备模型

### 4.1 必需与可选文件

模型权重需自行从发布方获取（见 [ENVIRONMENT.md](ENVIRONMENT.md) 与 [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)），并放在仓库外，例如：

```text
D:\models\muse-glimmer\
  model-ded20b3bb3e9.gguf       主模型 GGUF（Q4_K）
  mmproj-7b7ccaf0d057.gguf      可选：静态视觉投影器
  dflash-f60ab6dee108.gguf      可选：DFlash-2 drafter
```

主模型是必需的。视觉投影器和 DFlash drafter 为可选组件：

- 如果同目录存在 `mmproj-*.gguf`（或唯一名字含 `mmproj` 的 GGUF），在首次图片输入时按需加载；
- DFlash 真实对话默认关闭；显式 `--dflash`（或非空 `LUONNOTAR_DFLASH`）时从同目录 `dflash-*.gguf`（或指定路径）启用；`--no-dflash` 可显式关闭；
- 也可以通过环境变量 `LUONNOTAR_GGUF`、`LUONNOTAR_MMPROJ`、`LUONNOTAR_DFLASH` 或 CLI 参数显式指定。

### 4.2 首次准备 LNF1 缓存

```powershell
python -m luonnotar prepare --gguf D:\models\muse-glimmer\model-ded20b3bb3e9.gguf
```

默认缓存位置为 `<gguf 目录>\luonnotar-cache\<gguf 文件名去扩展名>\weights.lnf`，可用 `--cache-dir` 覆盖，`--force` 强制重建。主模型缓存约 14.8 GB；首次准备需要读取并校验全部 Q4_K block，耗时约 20 秒量级（视磁盘而定）。

`prepare` 还会在主 GGUF 旁保存约 10 MB 的 `<文件名>.gguf.meta.json`（tokenizer/聊天模板/模型metadata，不含权重）。确认 LNF1 已生成且该 sidecar 存在后，可删除15GB的主模型原始 GGUF；服务会用 sidecar + LNF1 冷启动。DFlash/mmproj 原始 GGUF 仍分别用于 drafter BF16 辅助权重与视觉输入，不要删除。

`run`/`chat`/`serve` 等命令在缓存缺失时会自动准备；也可以先单独运行 `prepare` 以便观察进度。

DFlash drafter 使用同一个准备流程生成独立的 LNF1 缓存（其中包含 BF16 辅助张量），不再依赖 NumPy 反量化缓存。

## 5. 验证构建

```powershell
# 查看核心 DLL、GPU 与 GGUF 状态（不加载模型）
python -m luonnotar doctor --no-load

# 完整加载核心与模型（需要缓存或允许自动准备）
python -m luonnotar doctor --gguf D:\models\muse-glimmer\model-ded20b3bb3e9.gguf

# 单元测试
python -m pytest tests -q

# CPU-only 会话快照冒烟（ctx=64）
python scripts\smoke_session.py --lnf D:\models\muse-glimmer\luonnotar-cache\model-ded20b3bb3e9\weights.lnf

# 查看模型信息
python -m luonnotar tokens --gguf D:\models\muse-glimmer\model-ded20b3bb3e9.gguf --text "Hello" --tokens
```

GPU 是否可用、驻留层数等信息会出现在 `doctor` 与启动日志中。若显存不足，程序会根据预算回退，不会把失败分配当成致命错误；显式 `--cpu-only` 可完全禁用 SYCL GPU 后端。

## 6. 一键启动 OpenAI 兼容服务

启动脚本放在**工作区根目录**（仓库的父目录 `D:\Dev\library-muse-glimmer-1.5-latest\`），不再污染 `Luonnotar` 项目树：

- `..\start_server.bat`：双击或命令行运行；自动定位 `.\Luonnotar\scripts\launch_server.py` 并寻找 Python（优先 `LUONNOTAR_PYTHON`，其次 PATH，最后 `D:\Dev\Python\python.exe`）；
- `..\start_8k.bat`、`..\start_16k.bat`、`..\start_32k.bat`、`..\start_64k.bat`、`..\start_128k.bat`：对应上下文快捷入口；
- `server.conf`：仍在 `Luonnotar` 仓库内，KEY=VALUE 配置，默认模型、host/port、context、线程、GPU预算、DFlash、视觉和预设；
- `scripts/launch_server.py`：解析配置、合并预设与命令行、检查模型与核心 DLL，再启动 `python -m luonnotar serve`。

```powershell
cd D:\Dev\library-muse-glimmer-1.5-latest
.\start_server.bat                       # 使用 server.conf 的 PRESET（默认16k）
.\start_8k.bat                           # 固定8K快捷入口（8192）
.\start_16k.bat                          # 固定16K快捷入口（16384，当前硬目标）
.\start_32k.bat                          # 遗留32K快捷入口（32768，不作硬指标）
.\start_64k.bat                          # 遗留64K快捷入口（65536，不作硬指标）
.\start_128k.bat                         # 遗留128K快捷入口（131072，不作硬指标）
.\start_server.bat --preset 16k          # 覆盖为16K上下文
.\start_server.bat --port 8081 --context 4096 --no-dflash   # 命令行最终覆盖
.\start_server.bat --config D:\configs\luonnotar-server.conf --preset 16k
```

优先级：命令行 > `--preset` > `server.conf`。相对 `GGUF` 路径按仓库根目录解析；MMPROJ/DFlash路径留空则按主 GGUF 同目录自动发现。配置文件可在运行时编辑，然后重启 bat。当前服务单请求串行、无 API key（仅应绑定可信本地/内网地址）。

启动器会在子进程启动前打印详细诊断：预设/context/host/port/threads/GPU策略、解析后的 GGUF、`.gguf.meta.json`、LNF1、DFlash、mmproj、warm state 各文件的存在性/大小、DLL、最终命令与正文日志开关。HTTP 服务逐请求打印状态、prompt/completion/reused tokens、prefill/decode/TTFT、e2e tok/s 和 finish reason；默认不写 messages 或回复正文，只有显式设置 `LUONNOTAR_LOG_CONTENT=1` 才输出正文。

**删除主模型原始 GGUF 后启动**：只要保留了 `model-*.gguf.meta.json` metadata sidecar 和 `luonnotar-cache/<stem>/weights.lnf`，`start_server.bat`/各快捷入口仍可启动；文本、DFlash、视觉均可用（视觉/DFlash 的原始 GGUF 仍保留）。不要删除 metadata sidecar、LNF1、DFlash GGUF 或 mmproj GGUF。无主 GGUF 时 CLI 默认模型发现也会识别同目录的 `*.gguf.meta.json`；没有 LNF1 时仍需要原 GGUF 重新执行 `prepare`。

长上下文热启动：先在 `server.conf` 设置 `WARM_STATE=<前缀>`（或命令行 `--warm-state <前缀>`）和 `DRAFT_TOKENS=15`，启动时恢复 `.lnrs` KV、DFlash 特征和 prompt-end logits；前缀由 `scripts/bench_long_context.py --state-prefix` 或 `scripts/extend_warm_state.py` 生成。warm state 与模型/context/DFlash 配置需匹配；恢复后的最终轮不再重复计算已完成 prompt 的 prefill。

## 7. 常见问题

| 现象 | 排查 |
| --- | --- |
| 找不到 `luonnotar_core.dll` | 先运行 `.\scripts\build_core.bat`；或设置 `LUONNOTAR_CORE_DLL` 指向 DLL |
| 加载 DLL 时 `0xC0000135` / 缺少 DLL | 运行 oneAPI `setvars.bat`，确认编译器 bin/Level Zero 运行时位于 PATH；或检查 `core/build/bin` 中的依赖 DLL |
| `doctor` 找不到主 GGUF | 用 `--gguf` 或 `LUONNOTAR_GGUF` 指定；模型目录不要有多个候选主 GGUF |
| 视觉功能报缺少 Pillow/SciPy | 安装 `python -m pip install -e ".[vision]"` |
| DFlash 未启用 | 同目录是否有 `dflash-*.gguf`，或是否传了 `--no-dflash`；用 `--dflash-path` 显式指定 |
| GPU 初始化失败或预算不足 | 使用 `--cpu-only` 或降低 `--gpu-budget-mb`；查看启动日志的驻留层数说明 |
| 长上下文 prefill 很慢 | 当前 attention 为 CPU 路径，属于已知限制，见 [LIMITATIONS.md](LIMITATIONS.md) |

更多端口、会话和环境变量说明见 [USAGE.md](USAGE.md)。
