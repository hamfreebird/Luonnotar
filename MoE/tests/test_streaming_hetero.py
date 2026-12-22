from __future__ import annotations

from pathlib import Path

from moe_research.hetero import DeviceProfile, plan_linear, plan_row_split
from moe_research.streaming import ExpertStreamer, RangeReader


def test_range_reader_and_futures(tmp_path: Path):
    p = tmp_path / "blob.bin"
    p.write_bytes(bytes(range(256)))
    with RangeReader(p, workers=2) as r:
        assert r.read_many([(5, 4), (200, 20)]) == [bytes(range(5, 9)), bytes(range(200, 220))]
        assert r.submit(250, 6).result() == bytes(range(250, 256))
        try:
            r.read_at(250, 10)
        except EOFError:
            pass
        else:
            raise AssertionError("short read must fail")
    try:
        r.read_at(0, 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("closed reader must reject work")


class _FakeExpertLayout:
    def expert_range(self, layer: int, expert: int):
        assert layer == 3 and expert == 1
        return (10, 4), (30, 4)


def test_expert_streamer_reads_up_and_down_slices(tmp_path: Path):
    p = tmp_path / "weights.bin"
    p.write_bytes(bytes(range(64)))
    with ExpertStreamer(_FakeExpertLayout(), p, workers=2, max_inflight=2) as s:
        up, down = s.read_expert_sync(3, 1)
        assert up == bytes(range(10, 14)) and down == bytes(range(30, 34))
        fu, fd = s.submit_expert(3, 1)
        assert fu.result() == up and fd.result() == down


def test_fine_grained_row_split_balances_devices():
    plan = plan_row_split(10, gpu_per_row_s=0.01, cpu_per_row_s=0.02)
    assert (plan.gpu_rows, plan.cpu_rows) == (7, 3)
    assert abs(plan.gpu_s - 0.07) < 1e-12 and abs(plan.cpu_s - 0.06) < 1e-12

    # Large GPU launch overhead makes CPU-only (or a tiny GPU share) cheaper.
    cpu = DeviceProfile("cpu", bandwidth_bytes_per_s=100e9, compute_flops_per_s=800e9, launch_overhead_s=0.0)
    gpu = DeviceProfile("gpu", bandwidth_bytes_per_s=1000e9, compute_flops_per_s=2000e9, launch_overhead_s=0.001)
    resident = plan_linear(rows=4096, row_bytes=2048, flops_per_row=4096, cpu=cpu, gpu=gpu,
                           gpu_weight_resident=True, pcie_bytes_per_s=20e9)
    assert resident.makespan_s > 0 and (resident.gpu_rows + resident.cpu_rows) == 4096

    # When each GPU row must come across a slow PCIe link it is much slower than
    # a CPU row, so only a tiny parallel share goes to the GPU.
    cpu2 = DeviceProfile("cpu", bandwidth_bytes_per_s=100e9, compute_flops_per_s=1000e9)
    gpu2 = DeviceProfile("gpu", bandwidth_bytes_per_s=1000e9, compute_flops_per_s=1000e9)
    streamed = plan_linear(rows=1000, row_bytes=1000, flops_per_row=1000, cpu=cpu2, gpu=gpu2,
                           gpu_weight_resident=False, pcie_bytes_per_s=1e9)
    assert 0 <= streamed.gpu_rows <= 10 and streamed.cpu_rows >= 990
