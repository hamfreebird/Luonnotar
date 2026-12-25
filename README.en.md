# Luonnotar

> **Current status (2026-12-26):** Qwen4 development has stopped and is archived.
> Luonnotar's active research target is now **Inkling-2-mini**
> (`inkling-2-mini:26b-a5b`, download complete and audited). Inference work now moves to an
> **embedded XeStrata xe0.2.23-4 engine** as the default backend; no new
> self-developed low-level kernels will be written for Inkling. The previous
> self-developed backends for Qwen4, Mistral 5 Nano and Muse Glimmer 1.5 remain
> available as optional backends. See [docs/CURRENT_DIRECTION.md](docs/CURRENT_DIRECTION.md)
> (Chinese) for the confirmed requirements.

## Supported-model whitelist (only four)

| Model | Status | Default/available inference path | Notes |
| --- | --- | --- | --- |
| **Inkling-2-mini** (`inkling-2-mini:26b-a5b`) | **Active research target** | XeStrata (only) | Download complete and audited. The custom xe0.2.23-4 service is **usable but unverified** at a 262,144 context on the A750: basic OpenAI endpoints and an 11,021-token prompt were exercised; the full 262K prompt was not verified (verification cancelled by user decision). See [docs/XESTRATA.md](docs/XESTRATA.md). |
| **Qwen4 35B-A3B** (Q4_K_M) | Archived, frozen | XeStrata default; archived self backend optional | Archive: `K:\models\Qwen4 35B-A3B` |
| **Mistral 5 Nano 95B-A7B** (Q4_K_M) | Archived, frozen | XeStrata default; archived self backend optional | Archive: `K:\models\Mistral 5 nano` |
| **Muse Glimmer 1.5 30B** (Q4_K / INT4) | Archived, frozen | XeStrata default; archived self backend optional | Archive: `K:\models\Muse Glimmer 1.5` |

**Luonnotar lists and supports only these four models.** The XeStrata embedding
starts and generates text at a 262,144 context configuration; per the user's
2026-12-26 decision the full 262K prompt verification is cancelled and the
service is recorded as **usable but unverified**. See
[docs/XESTRATA.md](docs/XESTRATA.md). Historical Qwen4/Mistral/Muse numbers are
not current four-model performance claims.

## Current direction

- **XeStrata default backend:** pinned local source
  `D:\Dev\Luonnotar\XeStrata-xe0.2.23-4` (`xe0.2.23-4`), embedded into the
  Luonnotar project. Luonnotar retains model metadata, front-end interfaces,
  tests, benchmarks and documentation.
- **Optional self backend:** the previous Qwen4 / Mistral 5 Nano / Muse Glimmer 1.5
  self-developed implementations remain available through an explicit `self`
  backend switch. The intended default is XeStrata; the exact CLI/config fields
  will be defined by the embedding work.
- **Archives:**
  - [Qwen4 archive README](<K:/models/Qwen4 35B-A3B/README_ARCHIVE.md>)
  - [Mistral 5 Nano archive README](<K:/models/Mistral 5 nano/README_ARCHIVE.md>)
  - [Muse Glimmer 1.5 archive README](<K:/models/Muse Glimmer 1.5/README_ARCHIVE.md>)
- **Order of work:** archiving, download/audit, the A750 custom engine and the
  256K READY service are complete. The 262,144-context service is **usable but
  unverified**; full 262K prompt verification was cancelled by the user.
  `start-inkling.bat` at the repository root starts the service with detailed logs.
  Memory rules: active parameters in VRAM, the rest in RAM; KV/state prefers VRAM
  and may spill to RAM; never read SSD/model files during inference and never use
  the pagefile; correctness/usability before speed.

## How to read this repository

Luonnotar remains the model-management, front-end, test, benchmark and documentation
project. The legacy `MoE/runtime` self-developed C++20/DPC++ implementation, the
Muse Glimmer-era `docs/` engine documentation and `MoE/reports/` remain as history
and material for the optional self backend. They are **not** a self-engine
commitment for Inkling. The final Qwen4 state is in the
[Qwen4 archive report](<K:/models/Qwen4 35B-A3B/report/REPORT.md>); its unvalidated
paused WIP is on archive branch `archive/qwen4-2026-12-25` (commit `684fec2`,
parent `b1c3929`).

## Documentation

- [Confirmed current direction and requirements](docs/CURRENT_DIRECTION.md) (Chinese)
- [XeStrata backend and `serve-xestrata` entry point](docs/XESTRATA.md) (Chinese)
- [Documentation index](docs/README.md) (Chinese)
- [Qwen4 SYCL-stage evidence (historical)](MoE/reports/qwen4-sycl-2026-12-25.md)
- [Mistral/MoE research area (historical)](MoE/README.md)

## License

Luonnotar source and documentation are licensed under Apache License 2.0
(Copyright (c) 2026 hamfreebird); see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Model and auxiliary weights are not distributed with this repository; XeStrata and
other third-party notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
