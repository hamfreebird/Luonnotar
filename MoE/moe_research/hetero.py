"""Fine-grained CPU/GPU work-partition planning for matrix-vector products.

The planner splits a single linear layer by output rows (not only by whole
layers). It is a cost model: hardware timings must be calibrated on the target
machine before relying on the chosen split for performance claims.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    bandwidth_bytes_per_s: float
    compute_flops_per_s: float
    launch_overhead_s: float = 0.0

    def __post_init__(self) -> None:
        if self.bandwidth_bytes_per_s <= 0 or self.compute_flops_per_s <= 0:
            raise ValueError("bandwidth and compute must be positive")
        if self.launch_overhead_s < 0:
            raise ValueError("launch overhead must be non-negative")

    def per_row_seconds(self, row_bytes: int, flops_per_row: int, *, bandwidth_bytes_per_s: float | None = None) -> float:
        if row_bytes < 0 or flops_per_row < 0:
            raise ValueError("work per row must be non-negative")
        bw = self.bandwidth_bytes_per_s if bandwidth_bytes_per_s is None else bandwidth_bytes_per_s
        if bw <= 0:
            raise ValueError("bandwidth must be positive")
        return max(row_bytes / bw, flops_per_row / self.compute_flops_per_s)


@dataclass(frozen=True)
class RowSplitPlan:
    gpu_rows: int
    cpu_rows: int
    makespan_s: float
    gpu_s: float
    cpu_s: float
    gpu_per_row_s: float
    cpu_per_row_s: float


def plan_row_split(
    rows: int,
    *,
    gpu_per_row_s: float,
    cpu_per_row_s: float,
    gpu_fixed_s: float = 0.0,
    cpu_fixed_s: float = 0.0,
    max_gpu_rows: int | None = None,
) -> RowSplitPlan:
    """Find the integer row split minimizing the slower device's finish time.

    A side assigned zero rows pays no fixed overhead. This is a static
    makespan-minimizing partition, not a queueing/async-overlap simulator.
    """
    if rows < 0:
        raise ValueError("rows must be non-negative")
    if gpu_per_row_s < 0 or cpu_per_row_s < 0 or gpu_fixed_s < 0 or cpu_fixed_s < 0:
        raise ValueError("times must be non-negative")
    if max_gpu_rows is not None and max_gpu_rows < 0:
        raise ValueError("max_gpu_rows must be non-negative")
    gpu_cap = rows if max_gpu_rows is None else min(rows, max_gpu_rows)
    best: RowSplitPlan | None = None
    for g in range(gpu_cap + 1):
        c = rows - g
        gt = 0.0 if g == 0 else gpu_fixed_s + g * gpu_per_row_s
        ct = 0.0 if c == 0 else cpu_fixed_s + c * cpu_per_row_s
        makespan = max(gt, ct)
        if best is None or makespan < best.makespan_s - 1e-15:
            best = RowSplitPlan(g, c, makespan, gt, ct, gpu_per_row_s, cpu_per_row_s)
        elif abs(makespan - best.makespan_s) <= 1e-15 and g > best.gpu_rows:
            # Prefer more GPU work on an exact tie; avoids needless CPU occupancy.
            best = RowSplitPlan(g, c, makespan, gt, ct, gpu_per_row_s, cpu_per_row_s)
    assert best is not None
    return best


def plan_linear(
    *,
    rows: int,
    row_bytes: int,
    flops_per_row: int,
    cpu: DeviceProfile,
    gpu: DeviceProfile,
    gpu_weight_resident: bool,
    pcie_bytes_per_s: float,
    max_gpu_rows: int | None = None,
) -> RowSplitPlan:
    """Plan one quantized linear GEMV/GEMM row partition for decode.

    When GPU weights are not resident they must cross PCIe each use, so the
    GPU-side bandwidth term is the link bandwidth (or the slower of VRAM/link
    in a streaming approximation). Resident GPU rows use device bandwidth.
    """
    if pcie_bytes_per_s <= 0:
        raise ValueError("pcie_bytes_per_s must be positive")
    gpu_bw = gpu.bandwidth_bytes_per_s if gpu_weight_resident else min(
        gpu.bandwidth_bytes_per_s, pcie_bytes_per_s
    )
    return plan_row_split(
        rows,
        gpu_per_row_s=gpu.per_row_seconds(row_bytes, flops_per_row, bandwidth_bytes_per_s=gpu_bw),
        cpu_per_row_s=cpu.per_row_seconds(row_bytes, flops_per_row),
        gpu_fixed_s=gpu.launch_overhead_s,
        cpu_fixed_s=cpu.launch_overhead_s,
        max_gpu_rows=max_gpu_rows,
    )
