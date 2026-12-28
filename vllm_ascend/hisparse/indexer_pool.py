# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Local HiSparse Indexer pages backed by the shared device BlockPool.

TODO: Switch to Core once per-group blocks_per_slab covers admission,
prefix reuse, eviction and zeroing (vllm-project/vllm#71224). Keep the C8
views in binding.py and verify them against Core's block ID mapping.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.kv_cache_interface import KVCacheGroup

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashList
    from vllm.v1.kv_cache_interface import ManagerConfig


class PackedIndexerGroup(KVCacheGroup):
    """Keep the logical page size. Binding splits the selected stride into native pages."""

    @property
    def blocks_per_slab(self) -> int:
        return self.manager_config.params.blocks_per_slab


class _IndexerPool(SharedEventQueueBlockPool):
    """Page IDs within slab s start at s * k.

    Core tracks logical references, hashes and reset eligibility here.
    Only the device pool reports available physical capacity for admission.
    """

    def __init__(self, device: BlockPool, blocks_per_slab: int):
        super().__init__(
            device.num_gpu_blocks * blocks_per_slab,
            device.enable_caching,
            device.hash_block_size,
            enable_kv_cache_events=device.enable_kv_cache_events,
            num_hash_lookahead_tokens=device.num_hash_lookahead_tokens,
            event_owner=device,
        )
        self.device = device
        self.blocks_per_slab = blocks_per_slab
        # Never overwrite a previously issued page while its slab is live.
        # This also protects cached branches and avoids zeroing a sibling.
        self._issued: dict[int, int] = {}

    def _pages(self, slab: int) -> list[KVCacheBlock]:
        first = slab * self.blocks_per_slab
        return self.blocks[first : first + self.blocks_per_slab]

    def _invalidate(self, block: KVCacheBlock) -> None:
        # Called by Core before repurposing the slab or resetting the cache.
        self._issued.pop(block.block_id, None)
        self.evict_blocks({page.block_id for page in self._pages(block.block_id) if page.block_hash is not None})

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        ids = dict.fromkeys(p.block_id // self.blocks_per_slab for p in blocks if not p.is_null)
        idle = [self.device.blocks[i] for i in ids if not self.device.blocks[i].ref_cnt]
        if idle:
            self.device.touch(idle)
        super().touch(blocks)

    def tail_space(self, last: KVCacheBlock | None) -> int:
        if last is None or last.is_null:
            return 0
        slab, offset = divmod(last.block_id, self.blocks_per_slab)
        if self._issued[slab] != offset + 1:
            return 0
        return self.blocks_per_slab - offset - 1

    def get_new_blocks(self, num_blocks: int, last: KVCacheBlock | None = None) -> list[KVCacheBlock]:
        k = self.blocks_per_slab
        tail = min(self.tail_space(last), num_blocks)
        fresh = self.device.get_new_blocks(cdiv(num_blocks - tail, k))
        pages = []
        if last is not None and tail:
            start = last.block_id + 1
            pages.extend(self.blocks[start : start + tail])
            self._issued[last.block_id // k] += tail
        for slab in fresh:
            count = min(k, num_blocks - len(pages))
            self._issued[slab.block_id] = count
            start = slab.block_id * k
            pages.extend(self.blocks[start : start + count])
        super().touch(pages)
        return pages

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock], **kwargs) -> None:
        blocks = list(ordered_blocks)
        super().free_blocks(blocks, **kwargs)
        # Core can return several pages of the same slab in a single batch.
        cached, uncached = [], []
        for slab in dict.fromkeys(b.block_id // self.blocks_per_slab for b in blocks if not b.is_null):
            pages = self._pages(slab)
            if any(page.ref_cnt for page in pages):
                continue
            physical = self.device.blocks[slab]
            if any(page.block_hash is not None for page in pages):
                cached.append(physical)
            else:
                del self._issued[slab]
                uncached.append(physical)
        if cached:
            self.device.unpin_blocks(cached, self._invalidate)
        if uncached:
            # Core prepends uncached blocks. Preserve the previous per-slab order.
            self.device.free_blocks(reversed(uncached))


class IndexerManager(FullAttentionManager):
    """Keep native full-attention lookup and report device demand in slabs."""

    @dataclass(frozen=True, slots=True)
    class Params(FullAttentionManager.Params):
        blocks_per_slab: int
        other_blocks: int

    supports_fine_grained_hash_lookup = False
    block_pool: _IndexerPool

    def __init__(self, kv_cache_group: PackedIndexerGroup, **kwargs):
        super().__init__(kv_cache_group, **kwargs)
        self.block_pool = _IndexerPool(self.block_pool, kv_cache_group.blocks_per_slab)
        self._null_block = self.block_pool.null_block

    @classmethod
    def max_allocated_blocks_per_request(
        cls, config: ManagerConfig, block_size: int, dcp_sharded: bool, vllm_config: VllmConfig
    ) -> int:
        pages = super().max_allocated_blocks_per_request(config, block_size, dcp_sharded, vllm_config)
        return cdiv(pages, config.params.blocks_per_slab)

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: _IndexerPool,
        block_size: int,
        manager_config: ManagerConfig,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        hits, length = super().find_longest_cache_hit(
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            block_size,
            manager_config,
            alignment_tokens,
            dcp_world_size,
            num_request_tokens,
        )
        # A fragmented prefix can cost more than recomputing it. As in
        # vLLM #71224, check whether this request fits on its own, leaving
        # the other device groups their full planned budget.
        capacity = block_pool.device.num_gpu_blocks - 1 - manager_config.params.other_blocks
        total = cdiv(num_request_tokens or max_length + 1, block_size)
        if not length or total <= capacity:
            return hits, length
        # Core may trim full-attention hits after consulting the recurrent
        # groups without asking us again. Every shorter prefix must fit too.
        (pages,) = hits
        slabs = set()
        k = block_pool.blocks_per_slab
        last_fit = 0
        for count, page in enumerate(pages, start=1):
            slabs.add(page.block_id // k)
            # Core can only trim a hit to an aligned prefix. A partial
            # prefix may cost more slabs than the next aligned one.
            if count * block_size % alignment_tokens:
                continue
            remaining = max(0, total - count - block_pool.tail_space(page))
            if len(slabs) + cdiv(remaining, k) > capacity:
                return (pages[:last_fit],), last_fit * block_size
            last_fit = count
        return hits, length

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        # Only full local pages are supported. Each idle hit slab consumes
        # one free device block when Core touches all groups' hits.
        pool = self.block_pool
        k = pool.blocks_per_slab
        blocks = new_computed_blocks or self.req_to_blocks.get(request_id, ())
        new = cdiv(num_tokens, self.block_size) - len(blocks)
        if new <= 0 and not new_computed_blocks:
            return 0
        idle = {
            b.block_id // k
            for b in new_computed_blocks
            if not b.is_null and not pool.device.blocks[b.block_id // k].ref_cnt
        }
        tail = pool.tail_space(blocks[-1]) if blocks else 0
        return len(idle) + cdiv(max(0, new - tail), k)

    def allocate_new_blocks(self, request_id: str, num_tokens: int, num_tokens_main_model: int) -> list[KVCacheBlock]:
        blocks = self.req_to_blocks[request_id]
        count = cdiv(num_tokens, self.block_size) - len(blocks)
        if count <= 0:
            return []
        pages = self.block_pool.get_new_blocks(count, blocks[-1] if blocks else None)
        blocks.extend(pages)
        if self._record_new_block_ids:
            # Worker zeroing takes physical IDs. Only newly claimed slabs
            # include page zero. A prefix hit or a tail must never be zeroed.
            k = self.block_pool.blocks_per_slab
            self.new_block_ids.extend(p.block_id // k for p in pages if p.block_id % k == 0)
        return pages
