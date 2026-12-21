# Contributing to Luonnotar

Thanks for considering a contribution. Luonnotar is an early, hardware-specialized inference project; reproducible results and small, reviewable changes are more valuable than broad unsupported claims.

## Development environment

- Windows 11 x64, Visual Studio MSVC build tools, Intel oneAPI 2026.2 (DPC++/SYCL + Level Zero runtime), Python ≥ 3.10.
- Build the core with `.\scripts\build_core.bat`; details and hardcoded tool paths are in [docs/BUILD.md](docs/BUILD.md).
- Install the Python package in editable mode:

  ```powershell
  python -m pip install -e ".[dev,vision]"
  ```

- Model weights, LNF1 caches, projectors, drafters, build outputs, and generated session files are not stored in Git. Keep large test assets outside the repository.

## Before submitting a change

1. Run the unit tests:

   ```powershell
   python -m pytest tests -q
   ```

2. If you change C++ kernels or the GPU path, rebuild `core/build/bin/luonnotar_core.dll` and run the relevant smoke tests on the validated A750 machine. Include exact driver/oneAPI versions if reporting a hardware-dependent change.
3. Add or update tests when changing tokenizer/chat template parsing, sampling, streaming, HTTP behavior, or numerical kernels.
4. Update the relevant documentation (`README.md`, `README.en.md`, `docs/`) and, for user-visible changes, `CHANGELOG.md`.
5. Do not commit weights, caches, `core/build/` outputs, `__pycache__`, test artifacts, API keys, or personal paths.

## Code and design expectations

- Write code and comments in English; project documentation is primarily Chinese with an English README summary.
- Preserve the distinction between **weights/preprocessing** and **runtime numerics**. Q4_K weights must never be silently re-quantized; any new kernel must document its activation precision, accumulation precision, and rounding behavior.
- Keep the CPU reference path and GPU paths comparable. For speculative decoding, losslessness is defined against the same target verification path logits, not against an unrelated legacy backend.
- Prefer general correctness and fallback behavior over benchmark-only special cases. Performance measurements must state context size, prompt/output length, thread count, GPU budget, DFlash settings, and whether prefill/model initialization is included.
- Do not copy code from another inference framework unless its license is compatible with Apache-2.0, the source and copyright notice are retained, and `THIRD_PARTY_NOTICES.md` is updated. Design references should be credited rather than copied.

## Reporting bugs and performance results

Please include:

- GPU/CPU/memory, Windows and driver versions, oneAPI/MSVC versions, Luonnotar commit;
- exact command line or request JSON, model and draft file hashes;
- whether DFlash/vision/mmproj weights were present and whether their caches were built;
- expected vs observed behavior, logs/tracebacks, and for performance results the complete timing table/timings object.

Open issues at <https://github.com/hamfreebird/Luonnotar/issues>.

## Licensing of contributions

By contributing, you agree that your contributions are licensed under the Apache License, Version 2.0, the same license as the project. No separate CLA is required. You are responsible for ensuring you have the right to submit the material.
