# XeStrata 默认后端（嵌入与 OpenAI 服务）

> 状态（2026-12-25）：已纳入固定 **XeStrata xe0.2.23-4** 完整源码到
> `third_party/XeStrata-xe0.2.23-4`，并新增 `luonnotar serve-xestrata` 桥接命令
> 来生成运行配置、抽取 tokenizer 并启动上游 OpenAI 兼容文本服务。**Inkling 模型
> 尚在下载，实际引擎验证尚未完成；以下是已实现入口和当前运行约定，不是验收结果。**

## 目标与边界

- 活跃模型为 **Inkling-2-mini**（`inkling-2-mini:26b-a5b`），只走 XeStrata 后端。
- 固定 A750 8GB VRAM + i5-12490F + 32GB RAM（Windows 11），目标 **262,144 tokens**。
- 内存：按 token 路由激活参数在 VRAM；非激活权重常驻 RAM；KV/state 优先 VRAM，
  可溢到 RAM；推理不读 SSD/模型文件、不用 pagefile。
- 首交付只做文本 OpenAI 兼容服务（`/v1/models`、`/v1/chat/completions`
  stream/non-stream、`/health`）；不含 tools/vision/embeddings。
- 旧 Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5 的自研后端保留为可选 `self` 后端；
  本文的 XeStrata 后端不承接它们的新开发。

## 文件与运行入口

- 固定源码：`third_party/XeStrata-xe0.2.23-4/`（源码镜像说明见其中的
  `LUONNOTAR_VENDOR.md`；许可证为 LGPL-3.0-or-later 与 MIT 组件）。
- 上游 OpenAI 服务实现：`third_party/XeStrata-xe0.2.23-4/serve/server.py`。
- Luonnotar 桥接：`luonnotar/xestrata_backend.py`，CLI 入口为
  `python -m luonnotar serve-xestrata`。
- XeStrata 引擎和其依赖的运行目录（`.exe`、`.dll`、打包 Python）不提交进 Git；
  由 `LUONNOTAR_XESTRATA_RUNTIME` 指定，或放在以下查找路径之一：
  `MoE/vendor/xestrata-runtime/XeStrata-0.2.23-4-windows-x64`、
  `MoE/vendor/xestrata-win/XeStrata-0.2.23-4-windows-x64`、
  或原始本地发行版
  `D:\Dev\Luonnotar\external\XeStrata-win\extracted\XeStrata-0.2.23-4-windows-x64`。

本地源码从固定位置复制；上游版本号来自 `BUILD.json` 的
`version: 0.2.23-4`、`commit: 58b4325fa06b23f573855de15d0d6bc8de3d7822`。

## 启动

Inkling 下载完成后（当前文件为
`D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b\model-cbdf3fa9dc50.gguf.part`），
下载器会完成并保留完整文件。示例入口：

```powershell
python -m luonnotar serve-xestrata `
  --gguf "D:\Dev\Luonnotar\library-inkling-2-mini-26b-a5b\model-cbdf3fa9dc50.gguf" `
  --name inkling-2-mini --context 262144 `
  --resident-budget-gib <审计后确定，覆盖全部非VRAM权重> `
  --host 127.0.0.1 --port 8095
```

- `--state-dir` 默认是仓库下 `.xestrata/`（已忽略）；配置、XeStrata tokenizer
  产物、日志和临时目录都在其中。
- tokenizer 由 XeStrata 自带的 `tools/strata_tokenizer.py --gguf ...` 抽取；
  不需要 Luonnotar 的旧 tokenizer/模板。
- `--runtime` 或 `LUONNOTAR_XESTRATA_RUNTIME` 指向匹配的发行版目录；
  `--source` 或 `LUONNOTAR_XESTRATA_SOURCE` 可覆盖 vendored 源码位置。
- `--mock` 用 XeStrata 的脚本引擎启动同一 OpenAI 服务，仅用于前端连通性测试，
  不代表真实模型结果。
- `--dry-run` 只生成 tokenizer/配置并打印将执行的命令。

官方 xe0.2.23-4 Windows 包在 Arc A750 上实测会在模型装载阶段单核空转、长期不
READY；上游 issue #117/#110 也报告了 Windows Intel Arc 的 `expf`/启动卡死（修复
未包含在 xe0.2.23-4 官方包中）。本仓库因此按 2026-12-17 A750 成功记录，从
vendored 源码用本机 oneAPI 2026.2.1（`icx-cl` + Ninja，MSVC zstd）重建
`xestrata-engine.exe`：放宽 CMake 的 `IntelLLVM` 检查、修复 `kv_i4r.cpp` 设备
lambda 捕获 `RopeScaling` double 导致的 FP64 要求、并把 QSA decode 模板裁剪到
(128,3)/(256,8) 两个 shape。构建产物放在
`D:\Dev\Luonnotar\external\xestrata-custom-runtime\app\engine`（不入 Git）；
`--runtime` 指向它时 bridge 用该引擎，同时显式 `--python` 指向官方发行版自带的
Python。官方包曾试用的 `XESTRATA_HC_PREFILL_FUSE=0`/`XESTRATA_NO_XMX=1` 不再作为
默认，因为没有证据表明重建后还需要它们。

A750 成功运行记录把以下环境变量列为必要：`SYCL_UR_USE_LEVEL_ZERO_V2=1`
（绕开 Windows Level Zero v1 适配器崩溃）、`XESTRATA_MMVQ_TUNE=0`（跳过 IGC 在
MmvqRow2Kernel 上的卡死）和 `XESTRATA_PREFILL_MMQ=0`（避免 prefill 的
device_lost）。桥接现在默认设置这三个变量。重建引擎与 Inkling 的最终 READY／
生成实测仍在进行，不能把构建成功当成服务已验收。

## 配置如何落实内存约束

桥接命令把以下引擎参数写入 XeStrata 配置（见 `build_engine_args`）：

- `--native <gguf> --max-context 262144`
- `--resident-experts`，并在给出 `--resident-budget-gib` 时传入该预算：所有放不进
  VRAM 的权重都要求在 RAM 常驻；**不**传 `--mmap-experts`。
- `--kv-resident auto`：KV 放不下的部分放 RAM，不做 SSD KV 流。
- `--draft off`：首个服务不做 MTP/投机草稿，减少额外模型状态。
- 首版默认 `--kv int8 --spec 0`：沿用 A750 成功运行日志里的稳定 int8 KV 配置
  （避免某些低比特 KV 融合内核在 A750 上要求 FP64 的路径）；首版关闭投机窗口
  （因此不需要 expert profile）。`--prefill` 只属于 `qwen4exp`，Inkling 引擎会以
  “this model has no such part” 拒绝，所以桥接默认不传。
- 默认 `--pcie-frac 1` 与 `--prefill-cpu-share 0`：VRAM 专家 tier 未命中的本轮激活
  专家走 PCIe 搬到 GPU，而不让 CPU 专家池在 RAM 里计算；这是“本轮激活参数在
  VRAM”目标在 XeStrata 运行时上的对应配置，实际行为仍需 Inkling 实测确认。
- 可选 `--qsa-indexer <sidecar> --qsa on`；没有 Inkling QSA/Twindex sidecar 时
  不传，按模型自带的 hybrid attention 走。

注意：`--resident-budget-gib` 必须按下载完成后的实际 GGUF 审计结果计算并覆盖全部
非 VRAM 权重；预算不足时 XeStrata 的 auto 路径可能回读模型文件。没有传
`--mmap-experts`、`--low-ram on/mmap`、任何 conversation-save/磁盘缓存参数。
上述约定的实际 RSS/VRAM/无 pagefile 证据要在模型下载完成后测量，再写入验收记录。
不显式给 `--resident-budget-gib` 时，桥接按 GGUF 文件大小向上取 0.1 GiB 作为保守
上限（Inkling 的 17,627,940,768 字节 -> 16.5 GiB）；XeStrata 只填充 VRAM tier
未持有的专家。该自动值仍必须由实测确认不会触发 pagefile。

API 由 XeStrata `serve.server` 提供：`/v1/models`、`/v1/chat/completions`
（流式和非流式）、`/health`，以及上游额外的 `/v1/messages` 等。首个 Luonnotar
验收只要求前三个文本接口；vision、tools、embeddings 不在首版范围内。

## 已完成的最小验证（仍待真实模型）

- 新增桥接单元测试通过（参数/配置、mock 命令、临时目录环境）。
- 用归档 Qwen4 GGUF 验证了 XeStrata tokenizer 抽取和配置生成；它只证明工具链能
  读 GGUF 并写配置，不是 Inkling 推理结果。
- 用 XeStrata `serve.server --engine mock` 验证了 `/v1/models`、
  `/v1/chat/completions`、`/health` 的 OpenAI 响应形状。
- XeStrata 真实引擎首次启动/内核编译的验证当时仍在后台进行；结果和 Inkling
  实测必须在模型完成后记录。
