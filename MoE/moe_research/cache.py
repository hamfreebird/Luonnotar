"""Sparse-routing-aware, two-tier expert cache policies.

The cache stores one routed-expert pair (up+down, the unit needed by a MoE
layer) per slot. It is deliberately independent of GPU APIs and actual tensor
payloads so eviction/prefetch behaviour can be tested before the model arrives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, Sequence


ExpertKey = tuple[int, int]


@dataclass
class CacheStats:
    accesses: int = 0
    gpu_hits: int = 0
    ram_hits: int = 0
    misses: int = 0
    prefetched: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    prefetch_ignored: int = 0
    demotions: int = 0
    ram_evictions: int = 0
    gpu_evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return 0.0 if self.accesses == 0 else (self.gpu_hits + self.ram_hits) / self.accesses

    def as_dict(self) -> dict[str, int | float]:
        out: dict[str, int | float] = dict(self.__dict__)
        out["hit_rate"] = self.hit_rate
        return out


@dataclass
class _Entry:
    freq: float
    last_access: int
    prefetched: bool = False


class SparseAwareExpertCache:
    """GPU hot tier + RAM warm tier with LFU-aging and sparse-route prefetch.

    * ``gpu_slots`` / ``ram_slots`` are numbers of whole expert pairs.
    * A RAM hit promotes the expert into GPU (demoting the least useful GPU
      resident if needed).
    * Eviction uses aged access frequency, with recency as tie-breaker.
    * ``prefetch`` only admits router look-ahead candidates that are not
      already resident; it never changes which experts a token computes.
    """

    def __init__(self, gpu_slots: int, ram_slots: int, *, aging_interval: int = 4096) -> None:
        if gpu_slots < 0 or ram_slots < 0:
            raise ValueError("cache capacities must be non-negative")
        if aging_interval < 0:
            raise ValueError("aging_interval must be non-negative")
        self.gpu_slots = int(gpu_slots)
        self.ram_slots = int(ram_slots)
        self.aging_interval = int(aging_interval)
        self.gpu: dict[ExpertKey, _Entry] = {}
        self.ram: dict[ExpertKey, _Entry] = {}
        self.stats = CacheStats()
        self._tick = 0

    @classmethod
    def from_bytes(
        cls, gpu_bytes: int, ram_bytes: int, expert_pair_bytes: int, **kwargs
    ) -> "SparseAwareExpertCache":
        if expert_pair_bytes <= 0:
            raise ValueError("expert_pair_bytes must be positive")
        return cls(gpu_bytes // expert_pair_bytes, ram_bytes // expert_pair_bytes, **kwargs)

    def _worst(self, store: Mapping[ExpertKey, _Entry]) -> ExpertKey:
        return min(store, key=lambda k: (store[k].freq, store[k].last_access, -k[0], -k[1]))

    def _maybe_age(self) -> None:
        if self.aging_interval and self._tick and self._tick % self.aging_interval == 0:
            for store in (self.gpu, self.ram):
                for e in store.values():
                    e.freq *= 0.5

    def _drop_store(self, store: dict[ExpertKey, _Entry], key: ExpertKey, kind: str) -> _Entry:
        e = store.pop(key)
        if e.prefetched:
            self.stats.prefetch_wasted += 1
        if kind == "gpu":
            self.stats.gpu_evictions += 1
        else:
            self.stats.ram_evictions += 1
        return e

    def _demote_gpu_victim(self) -> None:
        if not self.gpu:
            return
        vk = self._worst(self.gpu)
        e = self.gpu.pop(vk)
        # A demoted item was useful before; it is no longer an unused prefetch.
        e.prefetched = False
        self.stats.demotions += 1
        if self.ram_slots <= 0:
            self.stats.gpu_evictions += 1
            return
        if len(self.ram) >= self.ram_slots:
            self._drop_store(self.ram, self._worst(self.ram), "ram")
        self.ram[vk] = e

    def _insert_gpu(self, key: ExpertKey, e: _Entry) -> None:
        if self.gpu_slots <= 0:
            return
        if key not in self.gpu and len(self.gpu) >= self.gpu_slots:
            self._demote_gpu_victim()
        self.gpu[key] = e

    def _insert_cold(self, key: ExpertKey, e: _Entry) -> None:
        if self.gpu_slots > 0 and len(self.gpu) < self.gpu_slots:
            self.gpu[key] = e
            return
        if self.ram_slots > 0 and len(self.ram) < self.ram_slots:
            self.ram[key] = e
            return
        if self.ram_slots > 0 and self.ram:
            vk = self._worst(self.ram)
            ve = self.ram[vk]
            if (e.freq, e.last_access) > (ve.freq, ve.last_access):
                self._drop_store(self.ram, vk, "ram")
                self.ram[key] = e
            return
        if self.gpu_slots > 0:
            # Only GPU exists: allow a new cold miss to replace a less useful item.
            vk = self._worst(self.gpu)
            ve = self.gpu[vk]
            if (e.freq, e.last_access) > (ve.freq, ve.last_access):
                self._drop_store(self.gpu, vk, "gpu")
                self.gpu[key] = e

    def access(self, layer: int, expert: int) -> str:
        """Record an access; return which tier supplied it before this access."""
        key: ExpertKey = (int(layer), int(expert))
        self.stats.accesses += 1
        self._tick += 1
        self._maybe_age()

        if key in self.gpu:
            e = self.gpu[key]
            e.freq += 1.0
            e.last_access = self._tick
            if e.prefetched:
                self.stats.prefetch_hits += 1
                e.prefetched = False
            self.stats.gpu_hits += 1
            return "gpu"

        if key in self.ram:
            e = self.ram.pop(key)
            e.freq += 1.0
            e.last_access = self._tick
            if e.prefetched:
                self.stats.prefetch_hits += 1
                e.prefetched = False
            self._insert_gpu(key, e)
            if self.gpu_slots <= 0:
                self.ram[key] = e
            self.stats.ram_hits += 1
            return "ram"

        self.stats.misses += 1
        self._insert_cold(key, _Entry(freq=1.0, last_access=self._tick))
        return "ssd"

    def prefetch(self, keys: Iterable[ExpertKey]) -> int:
        """Prefetch unselected look-ahead experts into the RAM warm tier.

        Returns the number of newly scheduled experts. Prefetch is best-effort:
        when no RAM slot exists and GPU has no free slot, the request is ignored
        and counted, never allowed to grow an unbounded queue.
        """
        self._tick += 1
        admitted = 0
        for raw in keys:
            key: ExpertKey = (int(raw[0]), int(raw[1]))
            if key in self.gpu or key in self.ram:
                continue
            e = _Entry(freq=0.0, last_access=self._tick, prefetched=True)
            if self.ram_slots > 0:
                if len(self.ram) >= self.ram_slots:
                    self._drop_store(self.ram, self._worst(self.ram), "ram")
                self.ram[key] = e
                admitted += 1
                self.stats.prefetched += 1
            elif self.gpu_slots > 0 and len(self.gpu) < self.gpu_slots:
                self.gpu[key] = e
                admitted += 1
                self.stats.prefetched += 1
            else:
                self.stats.prefetch_ignored += 1
        return admitted

    def resident_keys(self) -> dict[str, set[ExpertKey]]:
        return {"gpu": set(self.gpu), "ram": set(self.ram)}


def select_lookahead_experts(
    scores: Sequence[float],
    selected: Sequence[int],
    *,
    extra: int,
    min_ratio: float = 0.65,
) -> list[int]:
    """Pick cheap sparse-router look-ahead candidates for prefetch only.

    The model's real top-k is untouched. Candidates are unselected experts whose
    gate score is at least ``min_ratio`` of the weakest actually selected score.
    This is a heuristic for overlapping I/O with compute; acceptance must be
    evaluated on real router traces before tuning.
    """
    if extra <= 0 or not selected:
        return []
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be in [0, 1]")
    sel = set(int(i) for i in selected)
    if any(i < 0 or i >= len(scores) for i in sel):
        raise IndexError("selected expert out of range")
    threshold = min(float(scores[i]) for i in sel) * min_ratio
    cands = [
        (float(scores[i]), i)
        for i in range(len(scores))
        if i not in sel and float(scores[i]) >= threshold
    ]
    cands.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in cands[:extra]]
