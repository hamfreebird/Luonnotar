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
        from .dflash_ref import MuseDFlashDraft

        self.path = str(path)
        self.engine = engine
        self.session = session
        self.draft = MuseDFlashDraft(self.path)
        self._embedding_cache: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.draft.reset()

    def update_context(self, features: np.ndarray) -> None:
        f = np.asarray(features, dtype=np.float32)
        self.draft.update_context(f.reshape(f.shape[0], -1))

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
        rows = []
        scale = self._LOGIT_SCALE
        cap = self._LOGIT_SOFTCAP
        for hidden in mask_hidden:
            final = self.session.lm_head_hidden(np.asarray(hidden, dtype=np.float32))
            z = np.clip(final / cap, -0.9999999, 0.9999999)
            raw = (cap / scale) * np.arctanh(z)
            rows.append(raw.astype(np.float32))
        return np.stack(rows).astype(np.float32)

    def propose(self, anchor: int, k: int) -> list[int]:
        return list(
            self.draft.propose(
                int(anchor),
                K=int(k),
                lm_head_fn=self._raw_unary,
                embedding_fn=self._embedding,
            )
        )
