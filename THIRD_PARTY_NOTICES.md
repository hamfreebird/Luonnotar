# Third-Party Notices

Luonnotar's own source code and documentation are licensed under Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). This file summarizes third-party software, reference implementations, and model weights. It is an attribution aid, not legal advice; always consult the upstream license texts and model cards for authoritative terms.

## 1. Not distributed in this repository

The repository does not vendor or include:

- model weights, projectors, drafters, or derived weight caches;
- third-party inference engines or their binaries;
- Intel oneAPI, Level Zero, Visual Studio, or Windows SDK runtime binaries.

Build outputs, model caches, and weights must be obtained/produced separately by the user.

## 2. Runtime and development dependencies

These are separate packages installed by the user via `pyproject.toml`; their licenses apply to those packages, not to Luonnotar's source.

| Component | Role | License / terms (upstream) |
| --- | --- | --- |
| Python | Runtime | PSF License |
| NumPy | Numerical arrays and reference/vision math | BSD-3-Clause |
| Jinja2 | GGUF chat-template rendering | BSD-3-Clause |
| regex | Unicode-aware text processing | Apache-2.0 |
| threadpoolctl | Limits OpenBLAS worker threads for draft GEMMs | BSD-3-Clause |
| Pillow (optional `vision`) | Image loading and resampling | HPND |
| SciPy (optional `vision`) | Special functions / reference implementation | BSD-3-Clause |
| tokenizers (optional `dev`) | Official-tokenizer parity tests | Apache-2.0 |
| pytest (optional `dev`) | Test runner | MIT |
| Intel oneAPI DPC++/C++ Compiler, SYCL, Level Zero runtime | Build and GPU runtime | Intel oneAPI / Intel and LLVM component licenses |
| Microsoft Visual Studio / MSVC, Windows SDK | Windows native build toolchain | Microsoft license terms |

NumPy wheels may bundle OpenBLAS and other components under their respective licenses; consult the installed package distribution metadata.

## 3. Reference implementations and public specifications

Luonnotar's legacy self-developed code was written independently. The current
2026-12-25 direction embeds XeStrata xe0.2.23-4 as the default inference backend;
the tracked subset under `MoE/third_party/XeStrata-xe0.2.23-4` and any future
embedded XeStrata source retain their upstream LGPL-3.0-or-later/MIT notices.
llama.cpp and the other projects below remain reference/specification material
unless a file explicitly carries their notice.

| Project / specification | License | Use in this project |
| --- | --- | --- |
| llama.cpp / ggml | MIT | Baseline/reference behavior and acceptance comparisons; not part of the embedded XeStrata default backend. |
| XeStrata | LGPL-3.0-or-later (with MIT components) | Selected for the embedded default inference backend, pinned to local `xe0.2.23-4`; tracked research subset in `MoE/third_party/XeStrata-xe0.2.23-4`. |
| GGUF / GGML tensor and Q4_K block format | Public ggml documentation and headers | File format, Q4_K quantized block layout, and model metadata. |
| Intel oneAPI SYCL / `joint_matrix` documentation | Intel oneAPI documentation | SYCL/Level Zero setup and XMX `joint_matrix` API usage. |

The precise wording of any upstream license terms is determined by those projects' own repositories; if a future contribution copies code from a third-party project, the contribution must retain that project's notices and be compatible with Apache-2.0.

## 4. Model weights and model-related assets

Model weights are not distributed under Luonnotar's Apache-2.0 license and are not
included in the repository. The supported-model whitelist is exactly four models:
Qwen4 35B-A3B, Mistral 5 Nano 95B-A7B, Muse Glimmer 1.5 30B and Inkling-2-mini.
Each model remains subject to its publisher's license/usage terms:

- **Muse Glimmer 1.5 30B** (base model, INT4 / Q4_K GGUF): `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B` and `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`
- Official INT4 quantization artifacts / configuration: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4`
- Auxiliary visual projector (`mmproj`) and DFlash-2 drafter (`dflash`) weights: obtained from the official Muse Glimmer distribution and verified locally; they are subject to the model publisher's licenses and usage policies.

Users must obtain model files from the official publisher, retain the distribution's
license/usage terms, and comply with the applicable policies. Model licenses may
differ from the Apache-2.0 license used for Luonnotar's source code. Local archives:
`K:\models\Qwen4 35B-A3B`, `K:\models\Mistral 5 nano`, `K:\models\Muse Glimmer 1.5`;
the active Inkling-2-mini download is user-controlled.

## 5. Attribution in source and documentation

Luonnotar's implementation and documentation were written for this project. References to llama.cpp, XeStrata, SYCL, GGUF, Muse Glimmer, and other names are for identification, comparison, and attribution only. All trademarks remain the property of their respective owners.
