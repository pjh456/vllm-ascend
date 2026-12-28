# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

import types

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector
from vllm.logger import logger

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


def _has_pending_restore(coordinator, state) -> bool:
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


def _protect_prefix_cached_gpu_blocks(coordinator) -> bool:
    """Keep host-backed unpinned resident pages evictable before cached blocks.

    In colocated prefill+decode with hybrid Mamba/GDN + sparse attention,
    prefill allocates thousands of GPU resident pages per long request and
    unpins them after host mirror completion. Upstream ``BlockPool.unpin_blocks``
    appends them to the tail of ``free_block_queue`` behind finished requests'
    prefix-cached Mamba boundary states (~30 blocks/req) and Indexer blocks,
    causing incoming prefills to evict Mamba states first and collapse
    multi-turn Host KV reuse to 0%.

    Placing unpinned resident pages into the middle tier
    (``insert_before_cached``) lets host-backed resident copies be reclaimed
    before prefix-cached GPU blocks while preserving LRU eviction of cached
    blocks whenever the pool truly fills up.
    """
    if coordinator is None or not getattr(coordinator, "resident_managers", ()):
        return False
    gpu_pool = getattr(coordinator, "gpu_pool", None)
    if gpu_pool is None or not getattr(gpu_pool, "enable_caching", False):
        return False
    free_queue = getattr(gpu_pool, "free_block_queue", None)
    if (
        free_queue is None
        or not hasattr(free_queue, "insert_before_cached")
        or not hasattr(gpu_pool, "unpin_blocks")
        or not hasattr(gpu_pool, "_reuse_watchers")
    ):
        return False
    if getattr(gpu_pool, "_hisparse_prefix_cache_protected", False):
        return True

    def _unpin_before_cached(self, blocks, on_reuse) -> None:
        released = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                released.append(block)
        self.free_block_queue.insert_before_cached(released)

    gpu_pool.unpin_blocks = types.MethodType(_unpin_before_cached, gpu_pool)

    if hasattr(gpu_pool, "get_num_uncached_free_blocks") and hasattr(free_queue, "iter_blocks_after"):
        owners = getattr(coordinator, "_owners", None)

        def _get_num_uncached_free_blocks(self, limit: int) -> int:
            count = 0
            for block in self.free_block_queue.iter_blocks_after(None):
                if count >= limit or block.block_hash is not None or (owners is not None and block.block_id in owners):
                    break
                count += 1
            return count

        gpu_pool.get_num_uncached_free_blocks = types.MethodType(_get_num_uncached_free_blocks, gpu_pool)

    gpu_pool._hisparse_prefix_cache_protected = True
    logger.info_once(
        "HiSparse GPU pool prefix-cache protection enabled: unpinned resident "
        "blocks evict before prefix-cached Mamba/Indexer blocks."
    )
    return True


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.connector_scheduler is not None:
            _protect_prefix_cached_gpu_blocks(self.connector_scheduler.coordinator)

    _restoring: set[str] | None = None

    def enable_async_restore(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.async_restore = True
        else:
            self._restoring = set()

    def filter_restoring_requests(self, connector_output, metadata) -> None:
        waiting = self._restoring
        if waiting is None or not (waiting or connector_output.finished_recving):
            return
        if not connector_output.finished_recving and not (
            metadata and (metadata.completed_transfer_counts or metadata.enqueued_transfer_counts)
        ):
            return
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        waiting.update(connector_output.finished_recving or ())
        ready = set()
        for request_id in waiting:
            state = coordinator.request_states.get(request_id)
            # Ordinary spills do not block decode.
            if state is None or not _has_pending_restore(coordinator, state):
                ready.add(request_id)
        waiting.difference_update(ready)
        connector_output.finished_recving = ready or None
