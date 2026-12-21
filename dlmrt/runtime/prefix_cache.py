"""Request leases over a bounded, content-addressed KV page pool.

The free queue and block metadata are vLLM V1's. Like its BlockPool, zero-ref
cached pages remain in the free queue until allocation evicts them; acquiring a
hit removes it from that queue before any allocation can evict it.

Only complete causal prompt chunks are published. Partial prompt pages and all
diffusion canvas pages are private for the lease's entire lifetime. Reserving
the writable suffix up front keeps block tables stable inside CUDA WHILE graphs.
"""

import hashlib
import math
import struct
from dataclasses import dataclass

from .kv_blocks import FreeKVCacheBlockQueue, KVCacheBlock


@dataclass
class Lease:
    blocks: list
    hashes: list
    reused: int
    published: bool = False

    @property
    def block_ids(self):
        return [b.block_id for b in self.blocks]


class PrefixCache:
    def __init__(self, num_blocks, block_size, *, enabled=True):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("KV pool dimensions must be positive")
        self.block_size, self.enabled = block_size, enabled
        self.blocks = [KVCacheBlock(i) for i in range(num_blocks)]
        self.free = FreeKVCacheBlockQueue(self.blocks)
        self.cached = {}
        self.leases = {}
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(requests=0, prompt_tokens=0, reused_tokens=0, hits=0, evictions=0,
                          peak_shared_blocks=0,
                          peak_active_blocks=len(self.blocks) - self.free.num_free_blocks)

    def _hashes(self, tokens, chunk):
        # Include the causal pass boundaries. A shorter final chunk (including
        # its zero padding), committed canvas or denoised canvas is never cached.
        boundary = math.lcm(chunk, self.block_size)
        stop = len(tokens) // boundary * boundary
        parent = hashlib.sha256(struct.pack("<Q", chunk)).digest()
        hashes = []
        for at in range(0, stop, self.block_size):
            parent = hashlib.sha256(parent + struct.pack(
                f"<{self.block_size}Q", *tokens[at:at + self.block_size])).digest()
            hashes.append(parent)
        return hashes

    def _match(self, hashes, chunk):
        hit = []
        if self.enabled:
            for key in hashes:
                block = self.cached.get(key)
                if block is None:
                    break
                hit.append(block)
        # Resume on a prefill boundary even when eviction broke a chunk's chain.
        pages = math.lcm(chunk, self.block_size) // self.block_size
        return hit[:len(hit) // pages * pages]

    def can_acquire(self, tokens, positions, chunk):
        hashes = self._hashes(tokens, chunk) if self.enabled else []
        hits = self._match(hashes, chunk)
        needed = (positions + self.block_size - 1) // self.block_size
        # In-use hits are not in the free queue; zero-ref hits are.
        return needed - sum(b.ref_cnt > 0 for b in hits) <= self.free.num_free_blocks

    def acquire(self, slot, tokens, positions, chunk):
        if slot in self.leases:
            raise ValueError("slot already has a KV lease")
        if positions < len(tokens) or chunk < 1:
            raise ValueError("invalid request span or prefill chunk")
        hashes = self._hashes(tokens, chunk) if self.enabled else []
        hits = self._match(hashes, chunk)
        needed = (positions + self.block_size - 1) // self.block_size
        if needed - sum(b.ref_cnt > 0 for b in hits) > self.free.num_free_blocks:
            raise MemoryError("KV page pool cannot admit this request")
        for b in hits:
            if b.ref_cnt == 0:
                self.free.remove(b)
            b.ref_cnt += 1
        fresh = self.free.popleft_n(needed - len(hits))
        for b in fresh:
            if b.block_hash is not None:
                if self.cached.get(b.block_hash) is b:
                    del self.cached[b.block_hash]
                b.reset_hash()
                self.stats["evictions"] += 1
            b.ref_cnt = 1
        lease = Lease(hits + fresh, hashes, len(hits) * self.block_size)
        self.leases[slot] = lease
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += len(tokens)
        self.stats["reused_tokens"] += lease.reused
        self.stats["hits"] += bool(hits)
        self.stats["peak_active_blocks"] = max(self.stats["peak_active_blocks"],
                                               len(self.blocks) - self.free.num_free_blocks)
        self.stats["peak_shared_blocks"] = max(
            self.stats["peak_shared_blocks"],
            sum(len(x.blocks) for x in self.leases.values()) - len(self.blocks) + self.free.num_free_blocks)
        return lease

    def publish(self, slot):
        """Call only after the GPU has finished this lease's causal prefill."""
        lease = self.leases[slot]
        if lease.published:
            return
        for b, key in zip(lease.blocks, lease.hashes):
            if b.block_hash is None:
                b.block_hash = key
                # As in V1, racing cold misses keep their physical IDs stable.
                self.cached.setdefault(key, b)
        lease.published = True

    def release(self, slot):
        lease = self.leases.pop(slot)
        for b in reversed(lease.blocks):
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0
            if b.ref_cnt == 0:
                self.free.append(b)

    def clear(self):
        if self.leases:
            raise RuntimeError("cannot clear a prefix cache with active requests")
        self.cached.clear()
        for b in self.blocks:
            b.reset_hash()

    def metrics(self):
        return dict(self.stats, active_blocks=len(self.blocks) - self.free.num_free_blocks,
                    referenced_blocks=sum(len(x.blocks) for x in self.leases.values()),
                    cached_blocks=len(self.cached), capacity_blocks=len(self.blocks), block_size=self.block_size)
