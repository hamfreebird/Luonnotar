# XeStrata 默认后端（嵌入与 OpenAI 服务）

> 状态（2026-12-26）：Inkling-2-mini 下载与 GGUF 审计已完成；固定
> **XeStrata xe0.2.23-4** 源码已纳入仓库，A750/Windows 自编引擎的
> **262,144 上下文服务可用，但完整的 262,144-token prompt 未验证（unverified）**。
> 按用户 2026-12-26 的决定，完整 262K prompt 验证已取消；已实测范围与未验证边界
> 分开记录如下。

## 目标与边界

- 活跃模型为 **Inkling-2-mini**（`inkling-2-mini:26b-a5b`），走 XeStrata 后端。
- 固定 A750 8GB VRAM + i5-12490F + 32GB RAM（Windows 11），目标 **262,144 tokens**。
- 首交付只做文本 OpenAI 兼容服务（`/v1/models`、`/v1/chat/completions`
  stream/non-stream、`/health`），支持 system/user/assistant、`max_tokens`、
  `temperature`、`top_p`、`stop`；不含 tools/vision/embeddings。
- 旧 Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 的自研后端保留为可选 `self` 后端；
  本后端只接 Inkling。

## 固定文件与实际运行目录

- 固定源码：`third_party/XeStrata-xe0.2.23-4/`（`LUONNOTAR_VENDOR.md` 记录来源；
  LGPL-3.0-or-later 与 MIT 组件）。
- 上游 OpenAI 服务：`third_party/XeStrata-xe0.2.23-4/serve/server.py`。
- Luonnotar 桥接：`luonnotar/xestrata_backend.py`，入口为
  `python -m luonnotar serve-xestrata`。
- 模型：`D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b\model-cbdf3fa9dc50.gguf`
  （17,627,940,768 字节；SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`）。
- A750 自编 runtime（不入 Git）：
  `D:\Dev\Luonnotar\external\xestrata-custom-runtime\app\engine`。
- 官方发行版只提供打包 Python：
  `D:\Dev\Luonnotar\external\XeStrata-win\extracted\XeStrata-0.2.23-4-windows-x64\python\python.exe`。
- 状态目录（tokenizer、配置、引擎/服务日志、SYCL cache）：
  `D:\Dev\Luonnotar\external\luonnotar-xestrata-state`。它位于仓库之外，
  因为打包的 XeStrata Python 在桌面环境里写不了沙盒内的 `.xestrata`。

## 已验证的启动命令

以下命令**不带任何手动环境变量、KV 覆盖或额外引擎参数**，即由桥接默认值复现
2026-12-26 的 256K 服务：

```powershell
python -m luonnotar serve-xestrata `
  --gguf "D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b\model-cbdf3fa9dc50.gguf" `
  --name inkling-2-mini --context 262144 `
  --state-dir "D:\Dev\Luonnotar\external\luonnotar-xestrata-state" `
  --runtime "D:\Dev\Luonnotar\external\xestrata-custom-runtime" `
  --python "D:\Dev\Luonnotar\external\XeStrata-win\extracted\XeStrata-0.2.23-4-windows-x64\python\python.exe" `
  --host 127.0.0.1 --port 8095
```

- `--state-dir` 默认是仓库下 `.xestrata/`（已忽略）。
- `--mock` 使用上游脚本引擎，只验证前端形状，不代表模型结果。
- `--dry-run` 只生成 tokenizer/配置并打印命令。
- 自编 runtime 没有打包 Python，所以当前要显式传 `--python` 与 `--runtime`。

### 一键启动与日志（Windows）

仓库根目录的 `start-inkling.bat` 封装了上面的命令。它先检查模型、自编引擎和
XeStrata Python，再把时间戳上下文写入
`<state-dir>/logs/context-<timestamp>.log`，把旧的 wrapper/engine 日志复制为
`previous-<timestamp>-*.log`，最后用 PowerShell `Tee-Object` 把 stdout/stderr
实时显示并写入 `<state-dir>/logs/start-<timestamp>.log`。窗口同时显示
`inkling-server.out.log`、`xestrata-inkling-2-mini.log` 的路径。脚本用环境变量
`LUONNOTAR_GGUF`、`LUONNOTAR_STATE_DIR`、`LUONNOTAR_RUNTIME`、
`LUONNOTAR_XESTRATA_PYTHON`、`LUONNOTAR_HOST`、`LUONNOTAR_PORT`、
`LUONNOTAR_PYTHON` 可覆盖默认路径/端口；额外参数会传给 `luonnotar`
（例如 `start-inkling.bat --dry-run`）。`--dry-run` 已验证通过配置生成与日志路径。

## 为什么需要 A750 自编引擎与源码补丁

官方 xe0.2.23-4 Windows 包在 A750 上不可用；按 2026-12-17 的本机成功记录，用
oneAPI 2026.2.1（`icx-cl` + Ninja、MSVC 构建的 zstd 1.5.7）从 vendored 源码重建。
本仓库在 `third_party/XeStrata-xe0.2.23-4` 中保留的本地补丁：

1. `CMakeLists.txt`：接受 IntelLLVM（oneAPI 2026.2），仍检查 libsycl 9。
2. 加回 `include/picojson.h` 与 `LICENSES/picojson-LICENSE.txt`。
3. `src/kernels/xe/kv_i4r.cpp`：设备 lambda 不再捕获带 `RopeScaling` double 的整个
   参数结构体，只捕获实际使用的指针/标量（A750 无 FP64）。
4. `src/kernels/xe/qsa_decode_attn_parts.hpp` + `qsa_decode_attn.cpp`：QSA shapes
   裁剪到 `(128,3)` 与 `(256,8)`，并限制对应 split 分派。
5. `src/kernels/xe/iq_kernels.cpp`：下载的 Inkling GGUF 的 gate/up 也是 IQ4_NL；
   上游 `Split<20>`/`Fmt<20>` 已有，但 gate/up 分派漏了 type 20。补上
   `EDGE_GU_TYPE(20)` 并放行 `native_expert_supported` 的 type 20（down 原本支持）。
6. `include/strata/core/expert_source.hpp` + `src/core/expert_source.cpp`：
   `FileExpertSource` 的 `--resident-budget-gib` 专家副本是 `sycl::malloc_host`
   分配并已映射；补上 `make_kernel_readable`，让 `--pcie-frac 1` 能把漏命中专家的
   RAM 副本用 PCIe 搬入 VRAM 计算，而不是回落到 CPU。补丁前引擎日志会打印
   `the experts stay registered for copies ... the CPU takes every missed expert`；
   补丁后该回落消失。

没有默认设置 `XESTRATA_NO_XMX`/`XESTRATA_HC_PREFILL_FUSE`；它们没有进入最终配方。

### 之前“启动卡死”的主要原因

不是 IGC 编译整晚：用 DbgHelp 对 0.2.23-4 引擎做真实栈回溯，CPU 自旋线程停在
`SYCL OSUtil::makeDir → fopen_s → CreateFileW → NtCreateFile`。默认的 oneAPI
persistent kernel cache 目录在本桌面沙盒里不可写，SYCL 就一直在建目录。桥接现在
强制把 `SYCL_CACHE_DIR` 放到 `state-dir/sycl-cache`（并创建目录），之后同一个自编
引擎在数秒内就进入模型加载。这个根因与内核/显卡驱动无关，不要再用“多等 IGC”解释。

## 256K 内存配置（桥接默认值）

### 环境变量（`server_environment`）

- A750 成功记录的三项：`SYCL_UR_USE_LEVEL_ZERO_V2=1`、
  `XESTRATA_MMVQ_TUNE=0`、`XESTRATA_PREFILL_MMQ=0`。
- `XESTRATA_PLAIN_MMQ=0`：强制专家 prompt 使用 FP16 路径。2026-12-26 07:42
  通过 `start-inkling.bat` 启动时，auto 计时选中了 int8（XMX SG8）prompt 路径
  （日志 `int8 below 152 rows an expert`），166/305-token 请求在首个 token 前
  连续两次得到 non-finite logits。强制 FP16 后，27、237、381-token 的请求均返回
  `content="OK"`、`finish_reason="stop"`，该起运行后没有新的 `non-finite` 日志。
- `ZES_ENABLE_SYSMAN=1`、`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`：让空闲显存
  可查询、允许大分配。
- `SYCL_CACHE_DIR=<state>/sycl-cache`；`TEMP/TMP=<state>/tmp`。
- `XESTRATA_ELASTIC_KV_SSD=1`：启用 Inkling loop 唯一的长上下文 KV 分层实现。
  其计划在当前机器上显示 **Tier2(NVMe SSD)=0**，只有 VRAM+RAM 两层。
- `XESTRATA_ELASTIC_KV_PREGROW=1`：本地 ElasticKV 补丁，首次需要 Tier1 时直接
  分配完整计划（251,904 tokens / 7.69 GiB），不按 16K→32K→64K 逐级扩。
  原因：首次完整 261,021-token 请求在 **10,240 + 65,536 = 75,776 tokens**
  的 Tier1 增长边界触发 `UR_RESULT_ERROR_DEVICE_LOST`（HTTP 503）；日志没有
  Tier2 或 RAM 上限失败。预分配后 11,021-token 请求成功触发
  `Tier1 RAM grown: 10240 VRAM + 251904 RAM = 262144 tok`，完整 261,021-token
  请求已越过 76,288 tokens，最终到 90,624 tokens 后按用户决定停止并取消完整验证。
- `XESTRATA_RAM_HEADROOM_MIB=7168`：把专家 RAM 预算的默认 12 GiB 余量降到 7 GiB。
  这是必要的：在 8 GiB 余量下一次启动时 Windows 只报告 19.19 GiB 可用，引擎把
  11.20 GiB 预算夹到 10.94 GiB，留下 0.02 GiB 专家仍需读模型文件。7 GiB 余量下
  完整 10.98 GiB 都能锁页。
- `XESTRATA_EXCHANGE_ROTATE=0`；adaptive tier 关闭后 exchange 暂存不再分配。

### 引擎参数（`build_engine_args`）

- `--native <gguf> --max-context 262144`
- `--resident-experts --resident-budget-gib 11.2`（桥接未指定时的默认值）
- `--kv-resident auto --kv q4_0 --spec 0 --draft off`
  - 注意：0.2.23-4 的 Inkling loop 路径实际把 global KV 存成 **FP16**，
    `--kv`/`--kv-resident` 不是它的内存来源；不要用 generic PlainModel 的
    `--kv-resident` 行为推断 loop 的 KV。`--kv i4r/i6r` 会被 loop 明确拒绝。
- `--pcie-frac 1 --prefill-cpu-share 0`：V RAM 专家 tier 的漏命中走 PCIe 取 RAM
  副本，prompt 部分的乘加也在 GPU 上。
- `--conversation-cache-mib 0`：关闭默认最多 4 GiB 的会话 RAM 缓存，给权重/KV 让内存。
- `--prompt-chunk 128`：把 prompt 的借用区从 8192-token 时的 557 个槽降到 35 个槽
  （0.18 GiB，全部由 RAM 备份覆盖）；更小的 64-token 实测只借 29 个槽（0.15 GiB），
  但预填充约慢一半。
- `--adapt-every 0 --adapt-swaps 0`：关闭 adaptive tier；否则默认 96 个 exchange
  暂存要锁 1.16 GiB RAM（关闭 rotation 后仍约 0.76 GiB），会挤掉 Elastic KV 的
  RAM 层空间。
- **不**传 `--mmap-experts`、`--low-ram on/mmap`、`--prefill`（qwen4exp 专用，
  Inkling 会拒绝），不传在磁盘上写会话的参数。

### 2026-12-26 实测启动日志要点

```
xestrata elastic-kv: 3-tier plan (visits=8, max_ctx=262144, slots=1, avail_ram=19.87 GiB):
  Tier0(VRAM)=10240 tok, Tier1(RAM cap)=251904 tok (7.69 GiB max),
  Tier2(NVMe SSD)=0 tok (0 pages x 8.00 MiB, ssd_base=262144)
FileExpertSource: the 10.98 GiB RAM copy is page-locked: of 18.75 GiB available,
  7.77 GiB stays beside it for the 0.00 GiB still read from the model's files
  and the 7 GiB headroom
FileExpertSource: mapped pinned cache complement ready: resident 10.98 GiB, pinned 10.98 GiB
FileExpertSource: 35 of the prompt path's 35 lendable slots keep their experts in RAM too
xestrata plain: 24 MoE layers x 128 experts, 816 VRAM slots (34 a layer, 3.91 GiB),
  5 CPU workers, 4415 MiB free before the tier
```

解读：10.98 GiB 是“不进 VRAM 的全部专家（2256 个）+ prompt 借用区 35 个槽的
RAM 副本”，全部 page-locked/host-USM 映射；`0.00 GiB still read from the model's
files` 表明启动时没有任何专家要靠模型文件的 page cache 回读。VRAM 里还有 816 个
专家槽（3.91 GiB）；Elastic KV 的热前缀 10240 tokens 在 VRAM，其余 251904 tokens
计划放在 7.69 GiB 的 host RAM 层，SSD 层 0 页。模型运行时**不得**再增加读盘路径。

`--pcie-frac 1` 在补上 `FileExpertSource::make_kernel_readable` 后，启动日志不再
出现 `the experts stay registered for copies ... the CPU takes every missed expert`
的 CPU 回落；因此当前配置对应“漏命中专家由 host USM 经 PCIe 复制到 VRAM 计算”，
而不是 CPU 专家池计算。`XESTRATA_PCIE_MIN1` 的计时提示仍然会出现，它只描述
1–2 misses 的默认/自动分流候选，不能替代 `--pcie-frac 1` 的固定份额。

## 已实测的 OpenAI 行为

- `GET /health` → 200，`status=ok`、`model=inkling-2-mini`、`max_context=262144`。
- `GET /v1/models` → `data[0].id=inkling-2-mini`。
- `POST /v1/chat/completions`（`stream=false`，`thinking.type=disabled`，
  `temperature=0`）→ 200，`message.content="OK"`，`finish_reason="stop"`，
  返回 usage。
- 同一请求 `stream=true` → 200，`text/event-stream` 形状的 `data:` 块，
  终止 `data: [DONE]`；首块有 role，随后是 reasoning/content delta。
- 曾用 11021-token prompt（`hello ` × 11000 + 指令）验证长 prompt 路径：
  HTTP 200，352.6 秒，`usage.prompt_tokens=11021`；在这一个 prompt 中 Elastic
  KV 从 10240 VRAM 前缀开始，打印
  `Tier-1 RAM grown: 10240 VRAM + 16384 RAM = 26624 tok`，且没有 Tier2 NVMe。

测试用默认 `thinking` 是可选的；服务是上游完整 OpenAI 文本服务，会返回
`reasoning_content` 字段。验收请求应设置 `thinking: {"type":"disabled"}` 或
相应开关以拿到纯 content 答案。

## 验证口径与未验证项（用户 2026-12-26 决定）

- **“可用（但未验证）”**：服务在 `--context 262144` 下 READY，`/health`、
  `/v1/models`、非流式与 `stream=true` 的 `/v1/chat/completions`（SSE 以
  `data: [DONE]` 结束）、system/user 消息、`max_tokens`、`temperature`、`top_p`、
  `stop` 字段的请求接受以及一次 11,021-token prompt 已实测。
- **完整 262,144-token prompt 未验证**：第一次 261,021-token 请求在
  **75,776 tokens**（10,240 VRAM + 65,536 Tier1）处发生 `device-lost`（HTTP 503）；
  加入本地 `XESTRATA_ELASTIC_KV_PREGROW=1` 后越过了该边界，跑到 **90,624 /
  261,021 tokens、5,984 秒**时，因为桌面 Explorer 发生一次
  `Windows.UI.Xaml.dll / 0xc000027b` 崩溃（07:18:36，07:18:50 重启）且用户要求
  停止 prompt 而终止。没有跑完 256K；用户随后取消完整 262K 验证。
- 完整的 pagefile/零回读验收未完成：97 个 60 秒采样的系统 pagefile `CurrentUsage`
  为 1,051–1,947 MB、`Page Writes/sec` 全为 0、峰值仍为 4,658 MB；可用内存
  3,167–11,423 MiB；但没有完成完整 Tier1 读取，故该项保留 unverified。
- 完整的 CPU/GPU 参数行为（例如非零 temperature/top_p 的数值效果、assistant 多轮、
  stop 实际触发）没有做穷举测试；只验证了这些字段的请求可被接受与基本响应。
- 上游 intel/llvm free+contrib 构建、full lint、CTest、跨 GPU 验证仍为 unverified。

## 不适用/已排除的路径

- **0.2.23-3 自编引擎**：启动快，但 `native_expert_supported` 缺少 IQ4_NL gate/up
  GPU 内核，当前下载的 Inkling GGUF（gate/up/down 都是 IQ4_NL）会立即被拒绝。
  用户允许 0.2.23-3 但模型不改量化的前提下无法使用。
- **i4r/i6r KV**：Inkling-2-Mini loop 明确拒绝；`--kv-resident` 是 generic
  PlainModel 的路径，loop 的 Elastic KV 才是当前方案。
- **ArenaExpertSource**（默认 `in_ram_` 路径）：会把全部约 14.7 GiB 专家再复制到
  RAM，无法和 7.69 GiB 的 256K KV 一起放进 32 GiB；所以当前用 `--resident-budget-gib`
  的 complement + 我们的 `make_kernel_readable` 补丁。

## 上游贡献（2026-12-26）

- 已 fork `hamfreebird/XeStrata` 并推送分支
  [`fix/inkling-2-mini-a750`](https://github.com/hamfreebird/XeStrata/tree/fix/inkling-2-mini-a750)，
  以 `upstream/main`（`8fc72cc51`，xe0.2.23-4）为基线，4 个聚焦 commit：
  ① `c7976bb71` picojson 在 grammar-off 构建中可用；② `87d231fbe` kv_i4r 去掉 FP64 捕获；
  ③ `ec7005fca` IQ4_NL gate/up（type 20）；④ `37554ad04` FileExpertSource 的 host-USM
  副本可被 kernel 读取。作者为 `hamfreebird`，每个 commit 都有
  `Co-authored-by: DeepSeek <noreply@deepseek.com>`。
- 仅本地的 CMake 接受 oneAPI IntelLLVM 与 QSA shape 裁剪**没有**放进上游贡献。
- 上游仓库的 `pull_request_creation_policy` 是 `collaborators_only`，外部 fork 不能创建
  PR（GitHub API 返回权限错误/404）。按用户确认改为公开贡献 issue：
  <https://github.com/MistVVK/XeStrata/issues/139>，附上 fork 分支、4 个提交和
  tested/`unverified` 清单（只有 oneAPI 2026.2 Windows A750 的构建与运行证据；
  intel/llvm free/contrib、full lint、CTest、跨 GPU 均标为 unverified）。
