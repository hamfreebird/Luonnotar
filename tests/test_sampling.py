from __future__ import annotations

import random

import numpy as np
import pytest

from luonnotar.sampling import sample_token


def test_greedy() -> None:
    logits = np.array([-1.0, 2.0, 0.5, 2.0], dtype=np.float32)
    # np.argmax picks the first maximum.
    assert sample_token(logits, temperature=0.0) == 1


def test_top_k_one_is_argmax() -> None:
    logits = np.array([-1.0, 2.0, 0.5, 1.9], dtype=np.float32)
    for seed in range(20):
        assert sample_token(logits, top_k=1, rng=random.Random(seed)) == 1


def test_top_p_tiny_keeps_only_best() -> None:
    logits = np.array([0.0, 5.0, 1.0], dtype=np.float32)
    for seed in range(20):
        assert sample_token(logits, top_k=0, top_p=1e-6, rng=random.Random(seed)) == 1


def test_reproducible() -> None:
    logits = np.linspace(-2.0, 2.0, 101, dtype=np.float32)
    rng_a = random.Random(1234)
    rng_b = random.Random(1234)
    a = [sample_token(logits, temperature=0.8, top_k=20, top_p=0.9, rng=rng_a) for _ in range(50)]
    b = [sample_token(logits, temperature=0.8, top_k=20, top_p=0.9, rng=rng_b) for _ in range(50)]
    assert a == b
    assert all(0 <= int(t) < 101 for t in a)
    assert len(set(a)) > 1


def test_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, np.nan], dtype=np.float32), rng=random.Random(1))
