"""Reference DFlash-2 drafter adapter for the Luonnotar runtime (experimental).

The numerical draft forward is the NumPy reference in .dflash_ref. This
adapter feeds target residual features and bridges target embedding/LM-head
callbacks. It is a correctness path; a fast C++/SYCL drafter is still needed
for the 20 tok/s target.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .dflash_ref import MuseDFlashDraft


def find_dflash_path(gguf_path: str | Path) -> Path | None:
    if os.environ.get("LUONNOTAR_DFLASH"):
        p = Path(os.environ["LUONNOTAR_DFLASH"]).expanduser()
        return p if p.is_file() else None
    parent = Path(gguf_path).resolve().parent
    candidates = sorted(p for p in parent.glob("*.gguf") if "dflash" in p.name.lower())
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        preferred = [p for p in candidates if p.name.startswith("dflash-")]
        if len(preferred) == 1:
            return preferred[0]
    return None


class DFlashService:
    """Thin adapter around MuseDFlashDraft and one target session."""

    _LOGIT_SCALE = 0.1961161345243454
    _LOGIT_SOFTCAP = 20.0

    def __init__(self, path: str | Path, engine, session):
        self.path = str(path)
        self.engine = engine
        self.session = session
        if os.environ.get("LUONNOTAR_DFLASH_NUMPY") == "1":
            from .dflash_ref import MuseDFlashDraft

            self.draft = MuseDFlashDraft(
                self.path,
                cache_weights=os.environ.get("LUONNOTAR_DFLASH_NUMPY_CACHE") == "1",
            )
        else:
            self.draft = FastDFlashDraft(self.path)
        self._n_vocab = int(self.engine.info()["n_vocab"])
        self._embedding_cache: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.draft.reset()

    @property
    def frontier(self) -> int:
        return int(self.draft.frontier)

    @property
    def sliding_window(self) -> int:
        return int(getattr(self.draft, "sliding_window", 0) or 0)

    def close(self) -> None:
        close = getattr(self.draft, "close", None)
        if close is not None:
            close()

    def update_context(self, features: np.ndarray, base_pos: int | None = None) -> None:
        f = np.asarray(features, dtype=np.float32)
        flat = f.reshape(f.shape[0], -1)
        if base_pos is None:
            self.draft.update_context(flat)
        else:
            self.draft.update_context(flat, base_pos=int(base_pos))

    def _embedding(self, tokens):
        rows = []
        for token in tokens:
            token = int(token)
            row = self._embedding_cache.get(token)
            if row is None:
                row = np.asarray(self.engine.embedding_row(token), dtype=np.float32).copy()
                self._embedding_cache[token] = row
            rows.append(row)
        return np.stack(rows).astype(np.float32)

    def _raw_unary(self, mask_hidden):
        # The reference DFlash unary convention with best measured acceptance is
        # raw target-head logits (before output_multiplier and softcap).
        hidden = np.ascontiguousarray(mask_hidden, dtype=np.float32)
        if hidden.ndim == 1:
            hidden = hidden.reshape(1, -1)
        final = self.session.linear_batch("output.weight", hidden, self._n_vocab)
        # linear_batch returns the raw output.weight dot product, i.e. exactly
        # the target-head logits before output_multiplier and softcap.
        return np.asarray(final, dtype=np.float32)

    def propose(self, anchor: int, k: int) -> list[int]:
        return list(
            self.draft.propose(
                int(anchor),
                K=int(k),
                lm_head_fn=self._raw_unary,
                embedding_fn=self._embedding,
            )
        )


class FastDFlashDraft(MuseDFlashDraft):
    """Hybrid drafter: DFlash math/ops in NumPy, Q4_K matmuls in C++ AVX-VNNI.

    The draft LNF1 cache stores the same group-256 Q4_K weights. The C++ batch
    linear quantizes draft activations to W4A8; this is a proposer, so target
    verification still owns every committed token and full losslessness.
    """

    def __init__(self, path: str | Path, threads: int = 8):
        from .core import CoreEngine, ensure_prepared

        super().__init__(path, cache_weights=False)
        # Small draft GEMMs (conv_proj etc.) are fastest with 4 OpenBLAS
        # threads on this CPU and they stop competing with the 10-thread
        # AVX-VNNI batch kernel between calls.
        self._blas_guard = None
        try:
            from threadpoolctl import threadpool_limits
            self._blas_guard = threadpool_limits(limits=4)
        except Exception:
            self._blas_guard = None
        self._linf = ensure_prepared(path)
        old_gpu = os.environ.get("LUONNOTAR_GPU")
        os.environ["LUONNOTAR_GPU"] = "0"
        try:
            self.cpu_engine = CoreEngine.open(self._linf, threads=threads)
            self.cpu_session = self.cpu_engine.session(4)
        finally:
            if old_gpu is None:
                os.environ.pop("LUONNOTAR_GPU", None)
            else:
                os.environ["LUONNOTAR_GPU"] = old_gpu
        self.preload()

    def preload(self) -> None:
        """Resident drafter: decode/cache all non-Q4 (BF16/F32) weights."""
        if getattr(self, "_preloaded", False):
            return
        for name, info in self.reader.tensors.items():
            if info.type_code != 12:
                self._weight(name)
        self._preloaded = True

    def _weight(self, name: str) -> np.ndarray:
        info = self.reader.tensors[name]
        if info.type_code == 12:
            raise RuntimeError(f"Q4_K weight {name} must go through the C++ linear path")
        cached = self._weight_cache.get(name)
        if cached is not None:
            return cached
        arr = np.asarray(self.reader.load_tensor(name), dtype=np.float32)
        self._weight_cache[name] = arr
        return arr

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        info = self.reader.tensors[name]
        if info.type_code != 12:
            return super()._linear(x, name)
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim not in (1, 2):
            raise ValueError(f"linear input must be 1D or 2D, got {xf.shape}")
        out_rows = int(info.dims[1])
        if xf.ndim == 1:
            y = self.cpu_session.linear_batch(name, xf, out_rows)
            return np.asarray(y, dtype=np.float32)
        return np.asarray(self.cpu_session.linear_batch(name, xf, out_rows), dtype=np.float32)

    def close(self) -> None:
        if getattr(self, "cpu_session", None) is not None:
            self.cpu_session.close()
            self.cpu_session = None
        if getattr(self, "cpu_engine", None) is not None:
            self.cpu_engine.close()
            self.cpu_engine = None
        close = getattr(self.reader, "close", None)
        if close is not None:
            close()
