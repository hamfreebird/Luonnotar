[English](#english) | [日本語](#日本語)

## English

> [!WARNING]
> **Intel Arc B-series, Lunar Lake and Panther Lake on Linux:** the Intel graphics compiler (IGC) 2.27 to 2.30, which Ubuntu 26.04 and Debian 13 ship, miscompiles some GPU code. XeStrata turns the affected optimization off by itself, at a cost of up to 10% in the decode of short prompts. For full speed, install with **Podman** (below; its image brings a fixed IGC), use **Fedora 44 or 45** (Fedora 45's IGC is 2.41), or - on Ubuntu 24.04/26.04 with the HWE kernel - update the driver from Intel's graphics PPA: `xestrata --setup` prints the commands.
>
> **Every Intel GPU, a separate bug:** a compute-runtime older than 26.22 (Ubuntu 26.04 ships 26.05) can refuse device memory while the card's VRAM is free: the engine then fails to start, and only a reboot brings the card back. XeStrata retries the cache in pieces when the driver refuses the one big allocation, and starts with what the card gives. The way out is the same: update the driver (26.22 or later), or use Fedora 44 or 45 / Podman. On Ubuntu 24.04/26.04 with the HWE kernel, `xestrata --setup` stops before starting and prints the PPA commands; `--old-driver` starts anyway.
>
> **Ubuntu 26.04's kernel 7.0.0 from ABI 40 on, on Intel Arc GPUs:** the kernel's drm/pagemap bug can crash the kernel (Oops) or leak memory silently when the xe driver's SVM moves a page. XeStrata works around nothing; switch to Ubuntu 26.04's **HWE kernel (`linux-hwe-7.3`)**, use **Fedora 44 or 45**, or stay on a kernel without the error (Ubuntu's 7.0.0-38 or earlier). A container (Podman, incus) runs on the host's kernel, so it is no escape.

### Install

#### 1. Linux without an NVIDIA GPU (OBS: `xestrata-free` + optional GUI `xestrata-gui`)

For Intel Arc, AMD Radeon (RDNA2 or later), and CPU-only systems on Debian 13, Ubuntu 24.04 / 26.04 / 26.10, Fedora 44 / 45, openSUSE Leap 16.1 / Slowroll / Tumbleweed, and Arch Linux:

1. Register the OBS repository (`https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/`) using your distribution's commands in [docs/INSTALL.md](https://github.com/MistVVK/XeStrata/blob/main/docs/INSTALL.md#1-linux-without-an-nvidia-gpu-obs).
1. Install `xestrata-free` (and `xestrata-gui` alongside it if you want the GUI on Ubuntu 24.04 / 26.04 / 26.10, Fedora 44 / 45, or Arch Linux).
1. Run `xestrata --setup` (or open XeStrata from the application menu / `xestrata gui`).

#### 2. Linux with an NVIDIA GPU or a distribution not on OBS

##### Podman (recommended for NVIDIA GPUs and distributions not on OBS)

1. Run:
   ```bash
   git clone https://github.com/MistVVK/XeStrata && cd XeStrata/container
   mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
   export PODMAN_COMPOSE_PROVIDER=podman-compose
   podman compose -f compose.yaml -f compose.nvidia.yaml build
   podman compose -f compose.yaml -f compose.nvidia.yaml run --rm xestrata --setup
   podman compose -f compose.yaml -f compose.nvidia.yaml up -d
   ```
   - For AMD GPUs use `compose.amd.yaml` instead of `compose.nvidia.yaml`; for Intel GPUs omit the second `-f`.
   - Host needs the GPU driver, your user in `render` (`sudo usermod -aG render $USER`), and for NVIDIA the NVIDIA Container Toolkit CDI config (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`).
   - Uses `cuda13.5` inside the container (Pascal and Volta are not supported here).

##### apt / dnf (GitHub Releases `contrib-llvm` direct packages)

1. Download your package and `SHA256SUMS` from the table below.
1. Run `sha256sum -c SHA256SUMS --ignore-missing`.
1. Install it:
   - Ubuntu 26.04: `sudo apt install ./xestrata-contrib-cuda13.1_0.2.23-4_amd64.deb`
   - Fedora 45: `sudo dnf install ./xestrata-contrib-cuda13.5-0.2.23-4.fc45.x86_64.rpm`
1. Run `xestrata --setup`. If a GPU library or the `render` group is missing, it prints the command to install it and stops.

| GPU | Ubuntu 26.04 | Fedora 45 |
| --- | --- | --- |
| **Recommended:** Intel, AMD (RDNA2 or later), NVIDIA (Turing or later) | `xestrata-contrib-cuda13.1` | `xestrata-contrib-cuda13.5` |
| Intel, AMD (RDNA2 or later), NVIDIA Pascal and Volta | `xestrata-contrib-cuda12.4` | none |

- **Optional GUI (`xestrata-gui`):** install alongside the main package with `sudo apt install ./xestrata-gui_0.2.23-4_amd64.deb` or `sudo dnf install ./xestrata-gui-0.2.23-4.fc45.x86_64.rpm` (pulls in the distribution's .NET 10 runtime). Open with `xestrata gui`.

#### 3. Windows

1. Download `XeStrata-0.2.23-4-windows-x64.7z` and `SHA256SUMS`, verify, and extract to a folder.
1. Start `xestrata.exe` (or `xestrata-cli.exe` in a terminal).
   - Needs the [.NET 10 runtime](https://dotnet.microsoft.com/download/dotnet/10.0), [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), and your GPU driver (AMD: Adrenalin 26.5.1 or later).
   - Supports Intel, NVIDIA (Pascal or later), and AMD (RDNA2 or later). Settings go in `%APPDATA%\xestrata`, logs and models in `%LOCALAPPDATA%\xestrata`.

### What changed since `xe0.2.23-3`

- Saved conversations from earlier versions are not loaded after the version change.

#### New models and features

1. **Qwen4-35B-A3B MIX2 (6 tiers) & DFlash-2 speculative decoding:** replaces the MIX1 lineup with MIX2 (6 VRAM tiers), adds GPU INT4-packed DFlash-2 draft heads with CLI auto-selection, Top-2 branch tree verification with graph caching and zero-replay commit, FP16 KV rings, and INT4-G16 draft heads.
1. **Multi-GPU Tensor Parallel & layer-split orchestration:** adds topology probing, TP collectives, stage handoff, `CardLease` / `ElasticPool` serving integration, and a GPU status UI.
1. **Weight-Space Sampling (WSS) & Failure-Logit Extrapolation (FLEx):** adds core WSS/FLEx support with auto `flex-wss` scheduling in Serve and zero-copy partial-vocabulary draft heads with compact codebooks and `ColdBackup` offload.
1. **Asymmetric 4.75 bpw rotated KV cache (`--kv k5v4`) & Sink-16:** adds `--kv k5v4` and expands BF16 Attention Sink protection up to Sink-16.
1. **Automatic iGPU offload:** benchmarks CPU vs iGPU at startup for image encoder ViT and VRAM-overflow MoE experts and selects the faster path automatically.

#### Speed and stability

1. **Fixed Intel Arc Pro B70 hang under KV streaming with non-segmented graphs:** disabled 1-layer-ahead async QSA KV prefetch (`XESTRATA_KV_PREFETCH`) when running monolithic (non-segmented) graphs, eliminating the `pf_cs_` / `flag B` deadlock at `IQ3_XXS 262K` and `agent` (`--max-context 262144`).
1. **3-vendor IQR / MIX2 prefill and decode acceleration:** switched prefill residual stream `R` to FP16 (halving HC bandwidth) and GDN recurrent state to BF16, added layer-major QSA KV staging deduplication, `--ple-io auto` unlocked mmap when all experts fit in VRAM, and expanded Xe2 ESIMD XMX, CUDA PTX MMA, and RDNA4 WMMA fused kernels.
1. **Low-VRAM and 262K stability:** added HIP low-VRAM `hipBLASLt` OOM hang protection, fixed `T=1` graph eviction thrashing, improved `--kv-resident auto` step-down candidates and `--vram-reserve-gib` budget calculation, and added direct-reference MIX overflow decode.
1. **Packaging and license compliance:** bundled `LICENSES/Apache-2.0.txt` in distributed packages, added SPDX / Apache-2.0 §4(b) modification notices across derived sources and patches, and updated `NOTICE`.
1. **Script guard v3 & tooling/compatibility:** upgraded `ja strong*` to v3 with bundled SCOWL basic English word list, two-tier soft bias, kana/punctuation-context strengthening, `script_table=3` / `script_alt`, and fixed `auto`-mode timeout on long opening headings; also added the `<300 ms` streaming gap gate, MSVC compatibility fixes, and synced `setup.py` / GUI launcher / settings register.

### Speed comparison (Linux)

**Intel Arc Pro B70 (32 GB)**: upstream `v0.2.35` is the `sycl/` AOT build (`bmg-g31`).

**generate** (IQ3_XXS, temperature 0, tokens/s, vs upstream)

| Format / length | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | Diff | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 983 | 419 | ✅ ×2.3 | 100.0 | 63.8 | ✅ +57% |
| IQ3_XXS 4K | 1,802 | 813 | ✅ ×2.2 | 95.2 | 61.3 | ✅ +55% |
| IQ3_XXS 32K | 3,399 | 1,752 | ✅ ×1.9 | 100.3 | 67.4 | ✅ +49% |
| IQ3_XXS 262K | 3,233 | 1,877 | ✅ ×1.7 | 93.5 | 61.4 | ✅ +52% |

**serve and everyday use** (IQ3_XXS, temperature 0.7)

| Measure | XeStrata xe0.2.23-4 | upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- |
| serve 32K initial prefill (tok/s) | 3,483 | 1,743 | ✅ ×2.0 |
| serve 32K follow-up wait (ms) | 174 | 305 | ✅ −43% |
| serve 32K decode (tok/s) | 86.1 | 65.9 | ✅ +31% |
| chat-ja first token (s) | 0.51 | 0.59 | ✅ −14% |
| chat-ja decode (tok/s) | 81.5 | 45.6 | ✅ +79% |
| agent first token (s) | 2.24 | 2.38 | ✅ −6% |
| agent prefill (tok/s) | 1,606 | 1,630 | ❌ ×1.0 (−1.5%) |
| agent decode (tok/s) | 91.9 | 60.4 | ✅ +52% |

**Qwen4-35B-A3B (MIX2)** (mix-m, temperature 0, tokens/s, XeStrata only)

| Format / length | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 3,847 | 154.0 |
| mix-m 4K | 4,469 | 127.5 |
| mix-m 32K | 8,020 | 145.2 |
| mix-m 262K | 10,100 | 139.2 |

**image generation** (1024×1024, seconds, XeStrata only)

| Model | Engine | 1 image | sampling | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo (8 steps) | XeStrata xe0.2.23-4 (Q8_0) | 3.5 | 3.2 | 0.3 |
| P-H3 (w4a8) | XeStrata xe0.2.23-4 (w4a8) | 3.3 | 2.7 | 0.2 |

**NVIDIA GeForce RTX 4070 (12 GB)**: upstream `v0.2.35` is the CUDA build (`sm_89`).

**generate** (IQ3_XXS, temperature 0, tokens/s, vs upstream)

| Format / length | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | Diff | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 521 | 353 | ✅ ×1.5 | 62.7 | 55.9 | ✅ +12% |
| IQ3_XXS 4K | 842 | 692 | ✅ ×1.2 | 60.7 | 53.7 | ✅ +13% |
| IQ3_XXS 32K | 2,094 | 1,132 | ✅ ×1.8 | 68.3 | 64.4 | ✅ +6% |
| IQ3_XXS 262K | 1,653 | 889 | ✅ ×1.9 | 59.7 | 52.4 | ✅ +14% |

**serve and everyday use** (IQ3_XXS, temperature 0.7)

| Measure | XeStrata xe0.2.23-4 | upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- |
| serve 32K initial prefill (tok/s) | 1,635 | 927 | ✅ ×1.8 |
| serve 32K follow-up wait (ms) | 294 | 395 | ✅ −26% |
| serve 32K decode (tok/s) | 66.1 | 50.2 | ✅ +32% |
| chat-ja first token (s) | 0.64 | 0.99 | ✅ −35% |
| chat-ja decode (tok/s) | 61.7 | 49.9 | ✅ +24% |
| agent first token (s) | 4.54 | 5.43 | ✅ −16% |
| agent prefill (tok/s) | 852 | 660 | ✅ ×1.3 |
| agent decode (tok/s) | 57.5 | 51.2 | ✅ +12% |

**Qwen4-35B-A3B (MIX2)** (mix-m, temperature 0, tokens/s, XeStrata only)

| Format / length | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 960 | 68.7 |
| mix-m 4K | 1,444 | 73.3 |
| mix-m 32K | 5,450 | 73.0 |
| mix-m 262K | 4,857 | 72.5 |

**image generation** (1024×1024, seconds, XeStrata only)

| Model | Engine | 1 image | sampling | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo (8 steps) | XeStrata xe0.2.23-4 (Q6_K) | 5.6 | 3.7 | 0.6 |
| P-H3 (w4a8) | XeStrata xe0.2.23-4 (w4a8) | 4.3 | 3.3 | 0.5 |

**AMD Radeon RX 9060 XT (16 GB)**: upstream `v0.2.35` is the HIP build (`gfx1200`, ROCm 10.1).

**generate** (IQ3_XXS, temperature 0, tokens/s, vs upstream)

| Format / length | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | Diff | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 770 | 650 | ✅ ×1.2 | 64.2 | 55.8 | ✅ +15% |
| IQ3_XXS 4K | 1,285 | 77 | ✅ ×16.7 | 58.7 | 53.2 | ✅ +10% |
| IQ3_XXS 32K | 1,964 | 1,449 | ✅ ×1.4 | 59.6 | 59.7 | ≈ equal (−0.2%) |
| IQ3_XXS 262K | 1,996 | 1,025 | ✅ ×1.9 | 49.6 | 51.5 | ❌ −4% |

**serve and everyday use** (IQ3_XXS, temperature 0.7)

| Measure | XeStrata xe0.2.23-4 | upstream v0.2.35 | Diff |
| --- | ---: | ---: | --- |
| serve 32K initial prefill (tok/s) | 1,903 | 1,727 | ✅ ×1.1 |
| serve 32K follow-up wait (ms) | 315 | 308 | ≈ equal (+2%) |
| serve 32K decode (tok/s) | 63.1 | 54.1 | ✅ +17% |
| chat-ja first token (s) | 0.55 | 0.53 | ≈ equal (+4%) |
| chat-ja decode (tok/s) | 54.5 | 51.4 | ✅ +6% |
| agent first token (s) | 2.26 | 3.76 | ✅ −40% |
| agent prefill (tok/s) | 956 | 927 | ✅ ×1.0 |
| agent decode (tok/s) | 53.6 | 51.1 | ≈ equal (+5%) |

**Qwen4-35B-A3B (MIX2)** (mix-m, temperature 0, tokens/s, XeStrata only)

| Format / length | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 2,158 | 85.1 |
| mix-m 4K | 2,795 | 70.9 |
| mix-m 32K | 3,321 | 69.0 |
| mix-m 262K | 3,277 | 59.1 |

**image generation** (1024×1024, seconds, XeStrata only)

| Model | Engine | 1 image | sampling | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo (8 steps) | XeStrata xe0.2.23-4 (Q8_0) | 8.2 | 6.1 | 0.9 |
| P-H3 (w4a8) | XeStrata xe0.2.23-4 (w4a8) | 5.9 | 5.0 | 0.5 |

---

## 日本語

> [!WARNING]
> **Linux の Intel Arc B シリーズ・Lunar Lake・Panther Lake:** Ubuntu 26.04 と Debian 13 が入れる Intel のグラフィックスのコンパイラー（IGC）2.27〜2.30 は、GPU のコードの一部を誤ってコンパイルします。XeStrata は該当する最適化を自動で切るので動きますが、短い prompt の decode が最大 10% 遅くなります。本来の速さで使うには、**Podman** で入れる（下の手順。中の IGC は直った版です）、**Fedora 44 か 45**（45 は 2.41 です）を使う、または Ubuntu 24.04/26.04 で HWE カーネルなら Intel の graphics PPA でドライバーを更新してください（`xestrata --setup` がコマンドを出します）。
>
> **すべての Intel GPU に、別の不具合:** 26.22 より古い compute-runtime（Ubuntu 26.04 は 26.05 を入れます）は、カードの VRAM に空きがあっても GPU メモリの確保を断ることがあります。エンジンは起動に失敗し、カードは再起動しないと戻りません。エンジンは一括の確保を断られたときに expert cache を小分けで取り直し、確保できた分だけで起動します。抜け道は同じで、ドライバーを 26.22 以降に更新するか、Fedora 44 か 45 / Podman を使ってください。Ubuntu 24.04/26.04 で HWE カーネルなら、`xestrata --setup` は起動の前に止まって PPA のコマンドを出します（`--old-driver` でそのまま起動できます）。
>
> **Ubuntu 26.04 のカーネル 7.0.0 の ABI 40 以降、Intel Arc GPU で:** カーネルの drm/pagemap の誤りにより、xe ドライバーの SVM がページを移すとカーネルが落ちたり（Oops）、メモリーが黙って漏れたりします。XeStrata は何も回避しません。Ubuntu 26.04 の **HWE カーネル（`linux-hwe-7.3`）** に切り替えるか、**Fedora 44 か 45**、または誤りのないカーネル（Ubuntu の 7.0.0-38 以前）を使ってください。コンテナ（Podman、incus）はホストのカーネルで動くので抜け道になりません。

### インストール

#### 1. Linux（NVIDIA GPU なし：OBS の `xestrata-free` ＋ 任意で GUI `xestrata-gui`）

Debian 13、Ubuntu 24.04 / 26.04 / 26.10、Fedora 44 / 45、openSUSE Leap 16.1 / Slowroll / Tumbleweed、Arch Linux の Intel Arc・AMD Radeon（RDNA2 以降）・CPU 環境向けです。

1. [docs/INSTALL.ja.md](https://github.com/MistVVK/XeStrata/blob/main/docs/INSTALL.ja.md#1-linuxnvidia-gpu-%E3%81%AA%E3%81%97obs) の各ディストリビューション手順で OBS リポジトリ（`https://download.opensuse.org/repositories/home:/MistVVKs:/xestrata/`）を登録します。
1. `xestrata-free` を入れます（Ubuntu 24.04 / 26.04 / 26.10、Fedora 44 / 45、Arch Linux で GUI も使う場合は `xestrata-gui` を一緒に入れます）。
1. `xestrata --setup` を実行します（GUI はアプリメニューまたは `xestrata gui` から開けます）。

#### 2. Linux（NVIDIA GPU あり・OBS 非対象ディストリビューション）

##### Podman（NVIDIA GPU・OBS 非対象向け推奨）

1. 次を実行します：
   ```bash
   git clone https://github.com/MistVVK/XeStrata && cd XeStrata/container
   mkdir -p ~/.config/xestrata ~/.local/state/xestrata ~/.local/share/xestrata
   export PODMAN_COMPOSE_PROVIDER=podman-compose
   podman compose -f compose.yaml -f compose.nvidia.yaml build
   podman compose -f compose.yaml -f compose.nvidia.yaml run --rm xestrata --setup
   podman compose -f compose.yaml -f compose.nvidia.yaml up -d
   ```
   - AMD GPU は `compose.nvidia.yaml` の代わりに `compose.amd.yaml`、Intel GPU は 2 つ目の `-f` を省きます。
   - ホストに GPU ドライバーと `render` グループ（`sudo usermod -aG render $USER`）、NVIDIA は CDI 設定（`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`）が必要です。
   - コンテナ内は `cuda13.5` です（Pascal・Volta は非対応）。

##### apt / dnf（GitHub Releases の `contrib-llvm` 直接パッケージ）

1. 下の表から対応パッケージと `SHA256SUMS` をダウンロードします。
1. `sha256sum -c SHA256SUMS --ignore-missing` で検証します。
1. インストールします：
   - Ubuntu 26.04: `sudo apt install ./xestrata-contrib-cuda13.1_0.2.23-4_amd64.deb`
   - Fedora 45: `sudo dnf install ./xestrata-contrib-cuda13.5-0.2.23-4.fc45.x86_64.rpm`
1. `xestrata --setup` を実行します。GPU ライブラリや `render` グループが不足していれば、導入コマンドを表示して止まります。

| GPU | Ubuntu 26.04 | Fedora 45 |
| --- | --- | --- |
| **推奨:** Intel・AMD（RDNA2 以降）・NVIDIA（Turing 以降） | `xestrata-contrib-cuda13.1` | `xestrata-contrib-cuda13.5` |
| Intel・AMD（RDNA2 以降）・NVIDIA Pascal・Volta | `xestrata-contrib-cuda12.4` | なし |

- **任意 GUI（`xestrata-gui`）:** 本体パッケージと一緒に `sudo apt install ./xestrata-gui_0.2.23-4_amd64.deb` または `sudo dnf install ./xestrata-gui-0.2.23-4.fc45.x86_64.rpm` で入れます（ディストリビューションの .NET 10 ランタイムが一緒に入ります）。`xestrata gui` で開きます。

#### 3. Windows

1. `XeStrata-0.2.23-4-windows-x64.7z` と `SHA256SUMS` をダウンロードし、検証して任意のフォルダーへ展開します。
1. `xestrata.exe`（端末から使う場合は `xestrata-cli.exe`）を起動します。
   - [.NET 10 ランタイム](https://dotnet.microsoft.com/download/dotnet/10.0)、[Visual C++ 再頒布可能パッケージ](https://aka.ms/vs/17/release/vc_redist.x64.exe)、GPU ドライバー（AMD は Adrenalin 26.5.1 以降）が必要です。
   - Intel・NVIDIA（Pascal 以降）・AMD（RDNA2 以降）に対応します。設定は `%APPDATA%\xestrata`、ログとモデルは `%LOCALAPPDATA%\xestrata` に入ります。

### `xe0.2.23-3` からの変更点

- 版が変わるため、以前の版で保存した会話は読み込まれません。

#### 新モデル・新機能

1. **Qwen4-35B-A3B MIX2（6 ティア）と DFlash-2 投機的デコード:** MIX1 を MIX2（6 VRAM ティア）へ刷新し、DFlash-2 ドラフトヘッドの GPU INT4 パック・CLI 自動選択、Top-2 分岐ツリー検証（グラフキャッシュ・ゼロリプレイ commit）、FP16 KV リング、INT4-G16 ドラフトヘッドに対応しました。
1. **マルチ GPU テンソル並列（TP）・層分割編成:** トポロジ計測、TP 集合通信、ステージ受け渡し、Serve 基盤の `CardLease` / `ElasticPool`、GPU 状態 UI を追加しました。
1. **重み空間サンプリング（WSS）と失敗ロジット外挿（FLEx）:** WSS/FLEx のコアと Serve 自動 `flex-wss` スケジューリング、ゼロコピー部分語彙ドラフトヘッド（コンパクト codebook・`ColdBackup` 退避）を追加しました。
1. **非対称 4.75 bpw 回転 KV 形式（`--kv k5v4`）と Sink-16:** `--kv k5v4` を追加し、BF16 Attention Sink 保護を最大 Sink-16 へ拡張しました。
1. **iGPU 自動オフロード:** 画像エンコーダ ViT と VRAM 溢れ MoE エキスパートで CPU と iGPU を起動時に実測比較し、速い側を自動選択するようにしました。

#### 速度と安定性

1. **Intel Arc Pro B70 の KV streaming × 非 segmented グラフ時ハングを修正:** モノリシック（非 segmented）グラフ実行中の 1 層先行非同期 QSA KV prefetch（`XESTRATA_KV_PREFETCH`）を無効化し、`IQ3_XXS 262K` と `agent`（`--max-context 262144`）で起きていた `pf_cs_` / `flag B` デッドロックを解消しました。
1. **3 社 GPU での IQR / MIX2 prefill・decode 高速化:** prefill 残差ストリーム `R` の FP16 化（HC 帯域半減）・GDN 再帰状態の BF16 化・layer-major QSA KV staging 重複排除・`--ple-io auto` 非ロック mmap 自動選択と、Xe2 ESIMD XMX / CUDA PTX MMA / RDNA4 WMMA 融合カーネルを拡充しました。
1. **低 VRAM・262K 安定性:** HIP の低 VRAM `hipBLASLt` OOM ハング防止、`T=1` グラフ追い出しスラッシング修正、`--kv-resident auto` 段階縮小と `--vram-reserve-gib` 予算計算の改善、MIX オーバーフロー直接参照デコードを追加しました。
1. **配布物とライセンス整合:** パッケージ配布物へ `LICENSES/Apache-2.0.txt` を同梱し、Apache-2.0 由来ソース・外部パッチへ SPDX と §4(b) 変更通知を追記、`NOTICE` を更新しました。
1. **言語混在ガード（`script_guard`）v3 強化と計測・互換性改善:** `ja strong*` に SCOWL 英語基本語リスト同梱・英語二段ソフトバイアス・かな/句読点直後強化・エンジン側 `script_table=3` / `script_alt` を追加し、`auto` モードの長い先頭見出しタイムアウトを修正しました。あわせて `bench_core` へ `<300 ms` ストリーミング間隔ゲート計測を追加し、`IqrGemvMadgKernel` / `bf16_gemv` の MSVC 互換修正、セットアップ・GUI ランチャー・設定レジスタの同期を行いました。

### 速さの比較（Linux）

**Intel Arc Pro B70 (32 GB)**: upstream `v0.2.35` は `sycl/` AOT 版（`bmg-g31`）

**generate**（IQ3_XXS、温度 0、トークン/秒、対 upstream）

| 形式・長さ | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | 差 | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 983 | 419 | ✅ 2.3 倍 | 100.0 | 63.8 | ✅ +57% |
| IQ3_XXS 4K | 1,802 | 813 | ✅ 2.2 倍 | 95.2 | 61.3 | ✅ +55% |
| IQ3_XXS 32K | 3,399 | 1,752 | ✅ 1.9 倍 | 100.3 | 67.4 | ✅ +49% |
| IQ3_XXS 262K | 3,233 | 1,877 | ✅ 1.7 倍 | 93.5 | 61.4 | ✅ +52% |

**serve と通常使用**（IQ3_XXS、温度 0.7）

| 計測 | XeStrata xe0.2.23-4 | upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- |
| serve 32K 最初の prefill (tok/s) | 3,483 | 1,743 | ✅ 2.0 倍 |
| serve 32K 会話の続きの待ち (ms) | 174 | 305 | ✅ −43% |
| serve 32K decode (tok/s) | 86.1 | 65.9 | ✅ +31% |
| chat-ja 最初のトークン (s) | 0.51 | 0.59 | ✅ −14% |
| chat-ja decode (tok/s) | 81.5 | 45.6 | ✅ +79% |
| agent 最初のトークン (s) | 2.24 | 2.38 | ✅ −6% |
| agent prefill (tok/s) | 1,606 | 1,630 | ❌ 1.0 倍（−1.5%） |
| agent decode (tok/s) | 91.9 | 60.4 | ✅ +52% |

**Qwen4-35B-A3B (MIX2)**（mix-m、温度 0、トークン/秒、XeStrata 単独）

| 形式・長さ | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 3,847 | 154.0 |
| mix-m 4K | 4,469 | 127.5 |
| mix-m 32K | 8,020 | 145.2 |
| mix-m 262K | 10,100 | 139.2 |

**画像の生成**（1024×1024、秒、XeStrata 単独）

| モデル | エンジン | 1 枚 | サンプリング | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo（8 ステップ） | XeStrata xe0.2.23-4（Q8_0） | 3.5 | 3.2 | 0.3 |
| P-H3（w4a8） | XeStrata xe0.2.23-4（w4a8） | 3.3 | 2.7 | 0.2 |

**NVIDIA GeForce RTX 4070 (12 GB)**: upstream `v0.2.35` は CUDA 版（`sm_89`）

**generate**（IQ3_XXS、温度 0、トークン/秒、対 upstream）

| 形式・長さ | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | 差 | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 521 | 353 | ✅ 1.5 倍 | 62.7 | 55.9 | ✅ +12% |
| IQ3_XXS 4K | 842 | 692 | ✅ 1.2 倍 | 60.7 | 53.7 | ✅ +13% |
| IQ3_XXS 32K | 2,094 | 1,132 | ✅ 1.8 倍 | 68.3 | 64.4 | ✅ +6% |
| IQ3_XXS 262K | 1,653 | 889 | ✅ 1.9 倍 | 59.7 | 52.4 | ✅ +14% |

**serve と通常使用**（IQ3_XXS、温度 0.7）

| 計測 | XeStrata xe0.2.23-4 | upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- |
| serve 32K 最初の prefill (tok/s) | 1,635 | 927 | ✅ 1.8 倍 |
| serve 32K 会話の続きの待ち (ms) | 294 | 395 | ✅ −26% |
| serve 32K decode (tok/s) | 66.1 | 50.2 | ✅ +32% |
| chat-ja 最初のトークン (s) | 0.64 | 0.99 | ✅ −35% |
| chat-ja decode (tok/s) | 61.7 | 49.9 | ✅ +24% |
| agent 最初のトークン (s) | 4.54 | 5.43 | ✅ −16% |
| agent prefill (tok/s) | 852 | 660 | ✅ 1.3 倍 |
| agent decode (tok/s) | 57.5 | 51.2 | ✅ +12% |

**Qwen4-35B-A3B (MIX2)**（mix-m、温度 0、トークン/秒、XeStrata 単独）

| 形式・長さ | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 960 | 68.7 |
| mix-m 4K | 1,444 | 73.3 |
| mix-m 32K | 5,450 | 73.0 |
| mix-m 262K | 4,857 | 72.5 |

**画像の生成**（1024×1024、秒、XeStrata 単独）

| モデル | エンジン | 1 枚 | サンプリング | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo（8 ステップ） | XeStrata xe0.2.23-4（Q6_K） | 5.6 | 3.7 | 0.6 |
| P-H3（w4a8） | XeStrata xe0.2.23-4（w4a8） | 4.3 | 3.3 | 0.5 |

**AMD Radeon RX 9060 XT (16 GB)**: upstream `v0.2.35` は HIP 版（`gfx1200`、ROCm 10.1）

**generate**（IQ3_XXS、温度 0、トークン/秒、対 upstream）

| 形式・長さ | prefill XeStrata xe0.2.23-4 | prefill upstream v0.2.35 | 差 | decode XeStrata xe0.2.23-4 | decode upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| IQ3_XXS 1K | 770 | 650 | ✅ 1.2 倍 | 64.2 | 55.8 | ✅ +15% |
| IQ3_XXS 4K | 1,285 | 77 | ✅ 16.7 倍 | 58.7 | 53.2 | ✅ +10% |
| IQ3_XXS 32K | 1,964 | 1,449 | ✅ 1.4 倍 | 59.6 | 59.7 | ≒ 同等（−0.2%） |
| IQ3_XXS 262K | 1,996 | 1,025 | ✅ 1.9 倍 | 49.6 | 51.5 | ❌ −4% |

**serve と通常使用**（IQ3_XXS、温度 0.7）

| 計測 | XeStrata xe0.2.23-4 | upstream v0.2.35 | 差 |
| --- | ---: | ---: | --- |
| serve 32K 最初の prefill (tok/s) | 1,903 | 1,727 | ✅ 1.1 倍 |
| serve 32K 会話の続きの待ち (ms) | 315 | 308 | ≒ 同等（+2%） |
| serve 32K decode (tok/s) | 63.1 | 54.1 | ✅ +17% |
| chat-ja 最初のトークン (s) | 0.55 | 0.53 | ≒ 同等（+4%） |
| chat-ja decode (tok/s) | 54.5 | 51.4 | ✅ +6% |
| agent 最初のトークン (s) | 2.26 | 3.76 | ✅ −40% |
| agent prefill (tok/s) | 956 | 927 | ✅ 1.0 倍 |
| agent decode (tok/s) | 53.6 | 51.1 | ≒ 同等（+5%） |

**Qwen4-35B-A3B (MIX2)**（mix-m、温度 0、トークン/秒、XeStrata 単独）

| 形式・長さ | prefill (tok/s) | decode (tok/s) |
| --- | ---: | ---: |
| mix-m 1K | 2,158 | 85.1 |
| mix-m 4K | 2,795 | 70.9 |
| mix-m 32K | 3,321 | 69.0 |
| mix-m 262K | 3,277 | 59.1 |

**画像の生成**（1024×1024、秒、XeStrata 単独）

| モデル | エンジン | 1 枚 | サンプリング | VAE |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2.1-Turbo（8 ステップ） | XeStrata xe0.2.23-4（Q8_0） | 8.2 | 6.1 | 0.9 |
| P-H3（w4a8） | XeStrata xe0.2.23-4（w4a8） | 5.9 | 5.0 | 0.5 |
