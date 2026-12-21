"""CPU-only ownership, admission and eviction tests of the V1-based page pool."""

import random

import pytest

from dlmrt.runtime.prefix_cache import PrefixCache


def test_concurrent_sharing_and_private_tail():
    c = PrefixCache(20, 4)
    tokens = list(range(11))
    a = c.acquire(0, tokens, 16, 4)
    assert a.reused == 0
    c.publish(0)
    b = c.acquire(1, tokens[:8] + [99], 16, 4)
    assert b.reused == 8
    assert a.block_ids[:2] == b.block_ids[:2]
    assert set(a.block_ids[2:]).isdisjoint(b.block_ids[2:])
    assert [p.ref_cnt for p in a.blocks[:2]] == [2, 2]
    c.release(0)
    assert all(p.ref_cnt == 1 for p in b.blocks)
    c.release(1)
    assert c.free.num_free_blocks == 20


def test_uncomputed_and_diffusion_pages_are_never_hits():
    c = PrefixCache(20, 4)
    a = c.acquire(0, list(range(10)), 20, 4)
    b = c.acquire(1, list(range(10)), 20, 4)
    assert not b.reused  # in-flight causal prefill is not yet publishable
    c.publish(0)
    c.release(0)
    c.release(1)
    d = c.acquire(2, list(range(20)), 24, 4)
    assert d.reused == 8  # excludes partial prompt page and all generated pages
    assert d.block_ids[:2] == a.block_ids[:2]


def test_chunk_boundaries_and_parent_chain():
    c = PrefixCache(32, 4)
    tokens = list(range(18))
    c.acquire(0, tokens, 24, 8)
    c.publish(0)
    c.release(0)
    assert c.acquire(1, tokens, 24, 4).reused == 0  # other prefill pass
    assert c.acquire(2, tokens[:10], 16, 8).reused == 8
    assert c.acquire(3, [99] + tokens[1:], 24, 8).reused == 0


def test_admission_failure_is_atomic_and_active_pages_survive_eviction():
    c = PrefixCache(6, 4)
    a = c.acquire(0, list(range(8)), 12, 4)
    c.publish(0)
    b = c.acquire(1, list(range(8)), 16, 4)
    assert c.free.num_free_blocks == 1
    refs = [p.ref_cnt for p in c.blocks]
    assert not c.can_acquire([99] * 8, 8, 4)
    with pytest.raises(MemoryError):
        c.acquire(2, [99] * 8, 8, 4)
    assert [p.ref_cnt for p in c.blocks] == refs
    c.release(0)
    c.acquire(2, [99] * 4, 8, 4)
    assert b.block_ids[:2] == a.block_ids[:2]
    assert all(p.ref_cnt > 0 for p in b.blocks)


def test_eviction_and_clear():
    c = PrefixCache(3, 4)
    c.acquire(0, list(range(8)), 12, 4)
    c.publish(0)
    with pytest.raises(RuntimeError):
        c.clear()
    c.release(0)
    c.acquire(1, [42] * 8, 12, 4)
    assert c.stats["evictions"] == 2
    c.release(1)
    c.clear()
    assert not c.cached and all(b.block_hash is None for b in c.blocks)


def test_disabled_cache():
    c = PrefixCache(8, 4, enabled=False)
    for _ in range(3):
        assert c.acquire(0, list(range(8)), 12, 4).reused == 0
        c.publish(0)
        c.release(0)
    assert not c.cached


def test_evicted_chunk_tail_resumes_at_complete_chunk():
    c = PrefixCache(5, 4)
    tokens = list(range(16))
    c.acquire(0, tokens, 16, 8)
    c.publish(0)
    c.release(0)
    # The unused page and the last prefix page are allocated first.
    c.acquire(1, [99] * 8, 8, 8)
    c.release(1)
    assert len(c.cached) == 3
    # Three cached pages span one and a half prefill chunks. Recompute
    # the incomplete chunk instead of resuming in its middle.
    assert c.can_acquire(tokens, 16, 8)
    lease = c.acquire(2, tokens, 16, 8)
    assert lease.reused == 8
    c.publish(2)
    c.release(2)
    assert c.acquire(3, tokens, 16, 8).reused == 16


def test_evicting_cold_duplicate_keeps_active_prefix_index():
    c = PrefixCache(4, 4)
    tokens = list(range(8))
    original = c.acquire(0, tokens, 8, 4)
    duplicate = c.acquire(1, tokens, 8, 4)
    assert set(original.block_ids).isdisjoint(duplicate.block_ids)
    c.publish(0)
    c.publish(1)
    c.release(1)
    c.acquire(2, [99] * 8, 8, 4)  # recycle the duplicate's hashed pages
    assert c.stats["evictions"] == 2
    assert c.can_acquire(tokens, 8, 4)  # all physical pages are active
    shared = c.acquire(3, tokens, 8, 4)
    assert shared.reused == 8 and shared.block_ids == original.block_ids
    for slot in (0, 2, 3):
        c.release(slot)
    assert c.free.num_free_blocks == 4


def test_randomized_lease_lifetimes():
    rng = random.Random(1234)
    c = PrefixCache(40, 4)
    for _ in range(2000):
        slot = rng.randrange(8)
        if slot in c.leases:
            if rng.random() < .7:
                c.publish(slot)
            else:
                c.release(slot)
        else:
            tokens = [rng.randrange(3)] * rng.randrange(1, 20)
            positions = len(tokens) + rng.randrange(1, 16)
            if c.can_acquire(tokens, positions, 4):
                c.acquire(slot, tokens, positions, 4)
        expected = [0] * len(c.blocks)
        for lease in c.leases.values():
            for b in lease.blocks:
                expected[b.block_id] += 1
        assert expected == [b.ref_cnt for b in c.blocks]
        free = c.free.get_all_free_blocks()
        assert len(free) == c.free.num_free_blocks
        assert {b.block_id for b in free} == {i for i, n in enumerate(expected) if n == 0}
        for key, b in c.cached.items():
            assert b.block_hash == key
    for slot in list(c.leases):
        c.release(slot)
    assert c.free.num_free_blocks == len(c.blocks)
