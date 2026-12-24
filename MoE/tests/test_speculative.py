from __future__ import annotations

from random import Random

from moe_research.speculative import (
    AdaptiveDraftBudget,
    best_constant_draft_len,
    expected_tokens_per_round,
    verify_greedy,
    verify_speculative_sampling,
)


def test_greedy_verify_accepts_prefix_and_corrects_mismatch():
    r = verify_greedy([1, 2, 3], [1, 2, 9, 4])
    assert r.output_tokens == (1, 2, 9)
    assert r.accepted_draft_tokens == 2
    assert r.bonus_or_correction_token == 9
    assert not r.fully_accepted

    r = verify_greedy([1, 2, 3], [1, 2, 3, 7])
    assert r.output_tokens == (1, 2, 3, 7)
    assert r.accepted_draft_tokens == 3
    assert r.bonus_or_correction_token == 7
    assert r.fully_accepted

    try:
        verify_greedy([1], [1])
    except ValueError:
        pass
    else:
        raise AssertionError("one bonus position is required")


def test_sampling_exact_when_draft_equals_target_accepts_all_and_adds_bonus():
    # q == p at position 0; forced bonus token 1 from target position 1.
    q0 = [0.5, 0.5]
    p1 = [0.0, 1.0]
    r = verify_speculative_sampling([0], [q0], [q0, p1], Random(7))
    assert r.output_tokens == (0, 1)
    assert r.accepted_draft_tokens == 1
    assert r.bonus_or_correction_token == 1
    assert r.fully_accepted


def test_sampling_rejects_impossible_draft_and_samples_residual():
    q0 = [1.0, 0.0]
    p0 = [0.0, 1.0]
    r = verify_speculative_sampling([0], [q0], [p0, [1.0, 0.0]], Random(1))
    assert r.output_tokens == (1,)
    assert r.accepted_draft_tokens == 0
    assert not r.fully_accepted
    assert r.bonus_or_correction_token == 1


def test_adaptive_budget_and_expected_tokens():
    assert expected_tokens_per_round(0.5, 2) == 1.75
    assert expected_tokens_per_round(1.0, 3) == 4.0
    b = AdaptiveDraftBudget(min_k=1, max_k=5, k=3)
    b.observe(3, 3)
    assert b.acceptance_ewma == 1.0 and b.next_len() == 4
    for _ in range(4):
        b.observe(4, 0)
    assert b.next_len() == 1
    # With zero overhead per draft the maximum budget maximizes expected tokens.
    assert best_constant_draft_len(0.6, target_round_seconds=1.0, draft_token_seconds=0.0, max_k=5) == 5
