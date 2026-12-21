# Reference implementations and validation helpers

This directory contains research/reference implementations used to validate the production runtime. They are **not** on the fast production path and may use more memory/time than the C++/runtime implementations. Production code lives in `core/` and `luonnotar/`.

## Files

| File | Purpose |
| --- | --- |
| `dflash_ref.py` | Pure NumPy/Python DFlash-2 reference implementation: GGUF reading, dequantization, draft forward, selector, greedy proposal. Used for numerical comparison and by `FastDFlashDraft` as a base class. |
| `test_dflash_ref.py` | Synthetic unit tests plus optional real-weight DFlash checks. |
| `dflash-ref-notes.md` | Reference model/API notes for DFlash-2. |
| `dflash_spec_probe.py`, `dflash_unary_modes.py` | Probes for target/DFlash verification and unary-logit variants. |
| `dflash-target-probe.md` | Notes on target verification invariants and observed numerical behavior. |
| `muse_vision_ref.py` | Pure Python + NumPy + Pillow static-image vision tower/projector reference. |
| `test_muse_vision_ref.py` | Small math/tensor-layout tests and optional real-weight 50-layer smoke tests. |
| `vision-ref-notes.md` | Reference image layout, preprocessing, position interpolation and projector notes. |

## Running the checks

Install the development/vision extras first (`python -m pip install -e ".[dev,vision]"`), then from the repository root:

```powershell
python -m pytest -q experiments/test_dflash_ref.py
python -m pytest -q experiments/test_muse_vision_ref.py
```

Real-weight DFlash checks are opt-in because they audit/run the full draft in NumPy:

```powershell
$env:DFLASH_REF_GGUF = "D:\models\muse-glimmer\dflash-f60ab6dee108.gguf"
$env:DFLASH_REF_RUN_REAL = "1"
python -m pytest -q experiments/test_dflash_ref.py -k real
```

Vision real-weight tests use `MUSE_VISION_REF_GGUF` (default: a model next to the repository's parent directory) and `MUSE_VISION_REF_FULL=1` for the optional full small-image forward.

The reference implementations are covered by the repository's Apache-2.0 license; model weights are not included and remain under their own licenses (see [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
