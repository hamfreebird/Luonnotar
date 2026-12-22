from __future__ import annotations

from moe_research.cache import (
    SparseAwareExpertCache,
    select_lookahead_experts,
)


def test_tiny_cache_hits_promotion_and_miss():
    c = SparseAwareExpertCache(gpu_slots=1, ram_slots=2, aging_interval=0)
    assert c.access(0, 0) == "ssd"  # fills the free GPU slot
    assert c.access(0, 0) == "gpu"
    assert c.access(0, 1) == "ssd"  # GPU full, RAM has room
    assert c.access(0, 1) == "ram"  # RAM hit promotes, demoting (0,0)
    assert (0, 1) in c.gpu and (0, 0) in c.ram
    s = c.stats
    assert s.accesses == 4 and s.gpu_hits == 1 and s.ram_hits == 1 and s.misses == 2
    assert s.demotions == 1


def test_prefetch_counts_hits_and_wasted_unused():
    c = SparseAwareExpertCache(gpu_slots=0, ram_slots=2, aging_interval=0)
    assert c.prefetch([(0, 5), (0, 6)]) == 2
    assert c.stats.prefetched == 2
    assert c.access(0, 5) == "ram"
    assert c.stats.prefetch_hits == 1
    # Overfill RAM: the zero-frequency unused prefetch (0,6) gets evicted.
    c.prefetch([(0, 7)])
    assert c.stats.prefetch_wasted == 1
    assert c.stats.ram_evictions == 1
    assert (0, 6) not in c.ram


def test_zero_capacity_all_misses():
    c = SparseAwareExpertCache(gpu_slots=0, ram_slots=0)
    assert c.access(1, 1) == "ssd"
    assert c.access(1, 1) == "ssd"
    assert c.stats.misses == 2 and c.stats.hit_rate == 0.0
    assert c.prefetch([(1, 1)]) == 0
    assert c.stats.prefetch_ignored == 1


def test_lookahead_candidates_do_not_replace_real_topk():
    scores = [0.9, 0.8, 0.2, 0.7, 0.55]
    assert select_lookahead_experts(scores, [0, 1], extra=3, min_ratio=0.65) == [3, 4]
    assert select_lookahead_experts(scores, [0, 1], extra=0) == []
