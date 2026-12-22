from __future__ import annotations

from types import SimpleNamespace

from moe_research.capacity import (
    expected_expert_union_size,
    expert_slots_for_bytes,
    plan_capacity,
)


def _fake_layout():
    return SimpleNamespace(
        expert_pair_bytes=100,
        expert_layers={3: SimpleNamespace(n_experts=8), 4: SimpleNamespace(n_experts=8)},
        active_expert_bytes_per_token_trunk=250,
    )


def test_slot_accounting_and_cold_bytes():
    assert expert_slots_for_bytes(1000, 100) == 10
    p = plan_capacity(
        scenario="x", layout=_fake_layout(), routed_bytes=1600,
        vram_budget_bytes=300, ram_budget_bytes=500,
        vram_reserved_bytes=50, ram_reserved_bytes=0,
        static_on_gpu_bytes=50, static_on_ram_bytes=100,
    )
    assert p.vram_expert_slots == 2  # (300-50-50)//100
    assert p.ram_expert_slots == 4  # (500-0-100)//100
    assert p.total_expert_slots == 6
    assert p.total_routed_slots == 16
    assert p.cold_routed_expert_bytes == 1600 - 600
    assert p.active_routed_bytes_per_trunk_token == 250


def test_capacity_never_underflows_with_overcommitted_reserves():
    p = plan_capacity(scenario="x", layout=_fake_layout(), routed_bytes=1600,
                      vram_budget_bytes=10, ram_budget_bytes=10,
                      static_on_gpu_bytes=1000, ram_reserved_bytes=1000)
    assert p.vram_expert_slots == 0 and p.ram_expert_slots == 0
    assert p.cold_routed_expert_bytes == 1600


def test_uniform_union_values_and_validation():
    assert expected_expert_union_size(0) == 0
    assert abs(expected_expert_union_size(1) - 10) < 1e-9
    assert abs(expected_expert_union_size(512, n_experts=512, top_k=10) - 512) < 1
    try:
        expected_expert_union_size(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative token count must fail")
