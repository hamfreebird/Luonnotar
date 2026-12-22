"""Weight-free, exactness-oriented building blocks for self-speculative decoding.

The target model will draft from its own built-in NextN/MTP block (no external
draft model). These helpers define exact verification and adaptive draft-budget
bookkeeping independently of the eventual sampler/graph implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random
from typing import Sequence


@dataclass(frozen=True)
class GreedyVerification:
    output_tokens: tuple[int, ...]
    accepted_draft_tokens: int
    bonus_or_correction_token: int | None
    fully_accepted: bool


def verify_greedy(draft_tokens: Sequence[int], target_argmax: Sequence[int]) -> GreedyVerification:
    """Verify a self-draft against target-model greedy argmax tokens.

    ``target_argmax`` must contain the target's argmax for every draft position
    plus one bonus position (length >= len(draft_tokens)+1). The returned
    sequence is the exact token stream a standard greedy target decode would
    emit through the verified window.
    """
    k = len(draft_tokens)
    if len(target_argmax) < k + 1:
        raise ValueError("target_argmax must contain k+1 positions")
    for i in range(k):
        if int(draft_tokens[i]) != int(target_argmax[i]):
            return GreedyVerification(
                output_tokens=tuple(int(x) for x in target_argmax[: i + 1]),
                accepted_draft_tokens=i,
                bonus_or_correction_token=int(target_argmax[i]),
                fully_accepted=False,
            )
    return GreedyVerification(
        output_tokens=tuple(int(x) for x in target_argmax[: k + 1]),
        accepted_draft_tokens=k,
        bonus_or_correction_token=int(target_argmax[k]),
        fully_accepted=True,
    )


@dataclass(frozen=True)
class SamplingVerification:
    output_tokens: tuple[int, ...]
    accepted_draft_tokens: int
    bonus_or_correction_token: int
    fully_accepted: bool


def _check_dist(p: Sequence[float], expected_len: int) -> None:
    if len(p) != expected_len:
        raise ValueError(f"distribution length {len(p)} != {expected_len}")
    if any((not math.isfinite(x)) or x < 0.0 for x in p):
        raise ValueError("probabilities must be finite and non-negative")
    total = sum(p)
    if not (abs(total - 1.0) <= 1e-6):
        raise ValueError(f"probabilities must sum to 1, got {total}")


def _sample(p: Sequence[float], rng: Random) -> int:
    u = rng.random()
    acc = 0.0
    for i, prob in enumerate(p):
        acc += prob
        if u < acc:
            return i
    return len(p) - 1


def verify_speculative_sampling(
    draft_tokens: Sequence[int],
    draft_probs: Sequence[Sequence[float]],
    target_probs: Sequence[Sequence[float]],
    rng: Random,
) -> SamplingVerification:
    """Exact speculative-sampling verification for a non-greedy target.

    ``draft_probs[i]`` is q_i for draft token i; ``target_probs`` has k+1 rows
    p_0..p_k (the last row supplies the bonus token if all drafts are accepted).
    This follows the standard accept-min(1,p/q) + residual max(p-q,0) rule and
    gives a distribution equal to sampling from the target in one pass.
    """
    k = len(draft_tokens)
    if len(draft_probs) != k or len(target_probs) != k + 1:
        raise ValueError("need k draft distributions and k+1 target distributions")
    if not k:
        raise ValueError("at least one draft token is required")
    vocab = len(draft_probs[0])
    for q in draft_probs:
        _check_dist(q, vocab)
    for p in target_probs:
        _check_dist(p, vocab)

    accepted = 0
    for i, tok in enumerate(draft_tokens):
        if not 0 <= tok < vocab:
            raise IndexError("draft token outside vocabulary")
        p = target_probs[i]
        q = draft_probs[i]
        qx = q[tok]
        px = p[tok]
        # The draft cannot emit a token with zero q. Treat a zero-q token as
        # rejected; the residual distribution is then target p (q has no mass).
        accept_prob = 1.0 if qx == 0.0 else min(1.0, px / qx)
        if rng.random() < accept_prob:
            accepted += 1
            continue
        residual = [max(0.0, p_j - q_j) for p_j, q_j in zip(p, q)]
        total = sum(residual)
        if total <= 0.0:
            # Numerical edge: q can only exceed p uniformly when q != p is
            # impossible after accept probability, fall back to target sample.
            residual = list(p)
            total = 1.0
        residual = [x / total for x in residual]
        tok_out = _sample(residual, rng)
        out = tuple(int(x) for x in draft_tokens[:accepted]) + (tok_out,)
        return SamplingVerification(out, accepted, tok_out, False)

    # All drafts accepted: draw an extra token from the target's next position.
    bonus = _sample(target_probs[k], rng)
    out = tuple(int(x) for x in draft_tokens[:accepted]) + (bonus,)
    return SamplingVerification(out, accepted, bonus, True)


@dataclass
class AdaptiveDraftBudget:
    """Heuristic draft length controller for a built-in MTP/NextN head.

    This is a planning heuristic, not a claimed speedup. It should be tuned on
    real acceptance traces once the model can run.
    """

    min_k: int = 1
    max_k: int = 5
    k: int = 3
    decay: float = 0.8
    up_threshold: float = 0.70
    down_threshold: float = 0.30
    acceptance_ewma: float | None = None

    def __post_init__(self) -> None:
        if not (1 <= self.min_k <= self.k <= self.max_k):
            raise ValueError("require 1 <= min_k <= k <= max_k")
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        if not 0.0 <= self.down_threshold < self.up_threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= down < up <= 1")

    def observe(self, draft_len: int, accepted: int) -> None:
        if draft_len <= 0 or not 0 <= accepted <= draft_len:
            raise ValueError("invalid draft acceptance observation")
        rate = accepted / draft_len
        self.acceptance_ewma = rate if self.acceptance_ewma is None else (
            self.decay * self.acceptance_ewma + (1.0 - self.decay) * rate
        )
        if rate >= self.up_threshold and self.acceptance_ewma >= self.up_threshold:
            self.k = min(self.max_k, self.k + 1)
        elif rate <= self.down_threshold or self.acceptance_ewma <= self.down_threshold:
            self.k = max(self.min_k, self.k - 1)

    def next_len(self) -> int:
        return self.k


def expected_tokens_per_round(acceptance_rate: float, draft_len: int) -> float:
    """Expected target tokens per self-speculative round under i.i.d. prefix accept.

    Includes the bonus token when all drafts are accepted. A rate of 0 yields 1
    token per round; a rate of 1 yields draft_len+1.
    """
    if not 0.0 <= acceptance_rate <= 1.0 or draft_len < 0:
        raise ValueError("invalid acceptance rate or draft length")
    return 1.0 + sum(acceptance_rate ** i for i in range(1, draft_len + 1))


def best_constant_draft_len(
    acceptance_rate: float,
    *,
    target_round_seconds: float,
    draft_token_seconds: float,
    max_k: int,
    min_k: int = 1,
) -> int:
    """Pick k maximizing expected tokens per estimated round cost.

    The simple cost model is target verification round + k draft steps. Real
    target verification is not constant with k, so this result is only a prior
    for the adaptive controller and must be replaced by measured timings.
    """
    if target_round_seconds <= 0 or draft_token_seconds < 0:
        raise ValueError("invalid cost model")
    if min_k < 1 or max_k < min_k:
        raise ValueError("invalid draft-length bounds")
    best_k = min_k
    best_score = -1.0
    for k in range(min_k, max_k + 1):
        score = expected_tokens_per_round(acceptance_rate, k) / (
            target_round_seconds + k * draft_token_seconds
        )
        if score > best_score:
            best_score = score
            best_k = k
    return best_k
