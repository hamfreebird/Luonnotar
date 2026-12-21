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

Luonnotar is an independent implementation. The following public projects and specifications were studied for format understanding, algorithm/design comparison, and validation; **no source files or binaries from them are copied into, bundled with, or linked into the Luonnotar build in this repository**.

| Project / specification | License | Use in this project |
| --- | --- | --- |
| llama.cpp / ggml | MIT | Reference behavior and acceptance comparisons for DFlash-2; design comparison for Q4_K/AVX-VNNI GEMM and DFlash target-feature semantics (`layer_input` taps). |
| XeStrata | LGPL-3.0-or-later (with MIT components) | Studied for SYCL/XMX scheduling, weight-residency, and DFlash-2 concepts. |
| GGUF / GGML tensor and Q4_K block format | Public ggml documentation and headers | File format, Q4_K quantized block layout, and model metadata. |
| Intel oneAPI SYCL / `joint_matrix` documentation | Intel oneAPI documentation | SYCL/Level Zero setup and XMX `joint_matrix` API usage. |

The precise wording of any upstream license terms is determined by those projects' own repositories; if a future contribution copies code from a third-party project, the contribution must retain that project's notices and be compatible with Apache-2.0.

## 4. Model weights and model-related assets

Model weights are not distributed under Luonnotar's Apache-2.0 license and are not included in the repository:

- **Muse Glimmer 1.5 30B** (base model, INT4 / Q4_K GGUF): `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B` and `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`
- Official INT4 quantization artifacts / configuration: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4`
- Auxiliary visual projector (`mmproj`) and DFlash-2 drafter (`dflash`) weights: obtained from the official Muse Glimmer distribution and verified locally; they are subject to the model publisher's licenses and usage policies.

Users must obtain model files from the official publisher, retain the distribution's license/usage terms, and comply with the **Muse Glimmer Usage Policy** and any applicable acceptable-use terms. Model licenses may differ from the Apache-2.0 license used for Luonnotar's source code.

## 5. Attribution in source and documentation

Luonnotar's implementation and documentation were written for this project. References to llama.cpp, XeStrata, SYCL, GGUF, Muse Glimmer, and other names are for identification, comparison, and attribution only. All trademarks remain the property of their respective owners.
