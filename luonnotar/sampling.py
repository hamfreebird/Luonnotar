"""Deterministic sampling helpers for Luonnotar."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np


@dataclass
class SamplingParams:
    max_tokens: int = 512
    temperature: float = 1.0
    top_k: int = 64
    top_p: float = 0.95
    seed: int = 0
    logprobs: bool = False
    top_logprobs: int = 0


def sample_token(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 64,
    top_p: float = 0.95,
    rng: random.Random | None = None,
) -> int:
    """Sample one token from float32 logits.

    temperature <= 0 performs greedy argmax. top_k <= 0 disables the k cutoff.
    top_p >= 1 disables nucleus truncation. The RNG is a caller-supplied stdlib
    ``random.Random`` so results are reproducible across NumPy versions.
    """

    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("logits must be a non-empty 1-D array")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits contain non-finite values")
    if temperature <= 0.0:
        return int(np.argmax(logits))
    if rng is None:
        rng = random.Random(0)
    vocab = int(logits.size)
    x = logits.astype(np.float64) / float(temperature)

    if top_k > 0 and top_k < vocab:
        part = np.argpartition(-x, top_k - 1)[:top_k]
        idx = part
        vals = x[part]
    else:
        idx = np.arange(vocab)
        vals = x
    order = np.argsort(-vals, kind="stable")
    idx = idx[order]
    vals = vals[order]
    vals -= vals[0]
    probs = np.exp(vals)
    probs /= probs.sum()

    if top_p < 1.0:
        if top_p <= 0.0:
            keep = 1
        else:
            cdf = np.cumsum(probs)
            # Smallest prefix whose cumulative probability reaches top_p.
            k = int(np.searchsorted(cdf, top_p, side="left"))
            keep = min(k + 1, probs.size)
        probs = probs[:keep]
        probs /= probs.sum()

    u = rng.random()
    cdf = np.cumsum(probs)
    pos = int(np.searchsorted(cdf, u, side="right"))
    if pos >= probs.size:
        pos = probs.size - 1
    return int(idx[pos])


def token_logprob_entry(
    logits: np.ndarray,
    token_id: int,
    *,
    top_n: int = 0,
    temperature: float = 1.0,
) -> dict:
    """Return OpenAI-style logprob data for one generated token.

    OpenAI reports log-probabilities over the model distribution (temperature
    does not change the reported logprobs). The chosen token's id/text is
    filled by the caller.
    """
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("logits must be a non-empty 1-D array")
    x = logits.astype(np.float64)
    m = float(np.max(x))
    lse = m + float(np.log(np.sum(np.exp(x - m))))
    lp = float(x[int(token_id)] - lse)
    top: list[tuple[int, float]] = []
    if top_n > 0:
        k = min(int(top_n), int(logits.size))
        if k < logits.size:
            part = np.argpartition(-x, k - 1)[:k]
        else:
            part = np.arange(logits.size)
        order = np.argsort(-x[part], kind="stable")
        idx = part[order]
        top = [(int(i), float(x[int(i)] - lse)) for i in idx]
    return {"token_id": int(token_id), "logprob": lp, "top": top}
