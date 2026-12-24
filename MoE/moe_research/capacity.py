"""Capacity arithmetic for the routed-expert cache and memory tiers.

All results are conditional on the caller's budget assumptions. They are not
peak-memory measurements. Slots count whole up+down expert pairs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CapacityPlan:
    scenario: str
    vram_budget_bytes: int
    ram_budget_bytes: int
    vram_reserved_bytes: int
    ram_reserved_bytes: int
    static_on_gpu_bytes: int
    static_on_ram_bytes: int
    vram_expert_slots: int
    ram_expert_slots: int
    total_expert_slots: int
    total_routed_slots: int
    resident_fraction_of_routed_slots: float
    cold_routed_expert_bytes: int
    active_routed_bytes_per_trunk_token: int
    expert_pair_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def expert_slots_for_bytes(available_bytes: int, expert_pair_bytes: int) -> int:
    if available_bytes < 0:
        raise ValueError("available bytes must be non-negative")
    if expert_pair_bytes <= 0:
        raise ValueError("expert_pair_bytes must be positive")
    return available_bytes // expert_pair_bytes


def plan_capacity(
    *,
    scenario: str,
    layout: Any,
    routed_bytes: int,
    vram_budget_bytes: int,
    ram_budget_bytes: int,
    vram_reserved_bytes: int = 0,
    ram_reserved_bytes: int = 0,
    static_on_gpu_bytes: int = 0,
    static_on_ram_bytes: int = 0,
) -> CapacityPlan:
    for name, value in {
        "vram_budget_bytes": vram_budget_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "vram_reserved_bytes": vram_reserved_bytes,
        "ram_reserved_bytes": ram_reserved_bytes,
        "static_on_gpu_bytes": static_on_gpu_bytes,
        "static_on_ram_bytes": static_on_ram_bytes,
    }.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    slot = int(layout.expert_pair_bytes)
    gpu_avail = max(0, vram_budget_bytes - vram_reserved_bytes - static_on_gpu_bytes)
    ram_avail = max(0, ram_budget_bytes - ram_reserved_bytes - static_on_ram_bytes)
    gpu_slots = expert_slots_for_bytes(gpu_avail, slot)
    ram_slots = expert_slots_for_bytes(ram_avail, slot)
    total_routed_slots = sum(x.n_experts for x in layout.expert_layers.values())
    total_slots = gpu_slots + ram_slots
    cold_bytes = max(0, routed_bytes - total_slots * slot)
    return CapacityPlan(
        scenario=scenario,
        vram_budget_bytes=vram_budget_bytes,
        ram_budget_bytes=ram_budget_bytes,
        vram_reserved_bytes=vram_reserved_bytes,
        ram_reserved_bytes=ram_reserved_bytes,
        static_on_gpu_bytes=static_on_gpu_bytes,
        static_on_ram_bytes=static_on_ram_bytes,
        vram_expert_slots=gpu_slots,
        ram_expert_slots=ram_slots,
        total_expert_slots=total_slots,
        total_routed_slots=total_routed_slots,
        resident_fraction_of_routed_slots=total_slots / total_routed_slots if total_routed_slots else 0.0,
        cold_routed_expert_bytes=cold_bytes,
        active_routed_bytes_per_trunk_token=layout.active_expert_bytes_per_token_trunk,
        expert_pair_bytes=slot,
    )


def expected_expert_union_size(
    tokens: int, *, n_experts: int = 512, top_k: int = 10
) -> float:
    """Uniform-routing expected union size for a prefill chunk (a lower-model assumption)."""
    if tokens < 0 or n_experts <= 0 or not 1 <= top_k <= n_experts:
        raise ValueError("invalid routing-union parameters")
    return n_experts * (1.0 - (1.0 - top_k / n_experts) ** tokens)
