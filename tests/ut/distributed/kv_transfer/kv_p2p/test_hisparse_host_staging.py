# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparsePDWorker,
    _HiSparsePullThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_staging import HiSparseHostStaging
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport


def _make_staging(*, slot_bytes=8192, slots=2):
    staging = HiSparseHostStaging.__new__(HiSparseHostStaging)
    staging.host_pool_regions = {0x10000: 0x3000}
    staging.alignment = 4096
    staging.slot_bytes = slot_bytes
    staging.slots = slots
    staging.ptr = 0x20000000
    staging.nbytes = slot_bytes * slots
    return staging


def test_staging_reads_device_directly_and_lands_host_through_slots():
    staging = _make_staging()
    reads = []
    landings = []

    def read(_engine, _session, local, remote, lengths):
        reads.append((local.tolist(), remote.tolist(), lengths.tolist()))
        return 0

    def land(staging_ptrs, destinations, lengths):
        landings.append((list(staging_ptrs), list(destinations), list(lengths)))

    staging._land = land
    engine = object()
    # Device destination goes straight through; Host range (0x10400, 10000 bytes)
    # starts 0x400 into a 4 KiB page and splits across two 8 KiB slots.
    ret = staging.execute_read(
        engine,
        "peer",
        [0x50000000, 0x10400],
        [0x60000000, 0x20400],
        [4096, 10000],
        read_fn=read,
    )
    assert ret == 0
    assert reads[0] == ([0x50000000], [0x60000000], [4096])
    staged_reads = reads[1:]
    assert sum(sum(r[2]) for r in staged_reads) == 10000
    assert sum(sum(lengths) for _, _, lengths in landings) == 10000
    assert all(lengths and max(lengths) <= 8192 for _, _, lengths in landings)
    # Every staged read points inside the registered staging buffer and preserves source alignment.
    for local, remote, lengths in staged_reads:
        for ptr, src, length in zip(local, remote, lengths, strict=True):
            assert staging.ptr <= ptr < staging.ptr + staging.nbytes
            assert (ptr - staging.ptr) % 4096 == src % 4096
            assert length > 0


def test_staging_rejects_range_crossing_host_pool_boundary():
    staging = _make_staging()
    with pytest.raises(ValueError, match="crosses a Host pool boundary"):
        staging.execute_read(object(), "peer", [0x12F00], [0x20000], [0x200], read_fn=MagicMock())


def test_register_transfer_buffers_skips_host_pool_when_staging_enabled():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._host_pool_regions = {1000: 1000}
    worker._host_staging = NS(register_region=lambda: (5000, 256))
    with patch.object(transport, "global_memfabric_te") as engine:
        worker._register_transfer_buffers([1100, 1500, 3000], [100, 200, 400])
        engine.register_buffer.assert_called_once_with([3000, 5000], [400, 256])


def test_register_transfer_buffers_still_rejects_host_pool_crossing_with_staging():
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._host_pool_regions = {1000: 1000}
    worker._host_staging = NS(register_region=lambda: (5000, 256))
    with pytest.raises(ValueError, match="exceeds its Host pool"):
        worker._register_transfer_buffers([1900], [101])


def test_prepare_destination_caches_allocates_staging_when_requested():
    source = torch.zeros(256, dtype=torch.uint8)
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._qsa = False
    worker.kv_cache_config = NS(
        host_group_ids={0},
        kv_cache_groups=[NS(layer_names=["source"])],
    )
    worker.vllm_config = NS(compilation_config=NS(static_forward_context={}))
    worker.kv_transfer_config = NS(kv_connector_extra_config={"memfabric_host_staging": True})
    fake = object()
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_staging.HiSparseHostStaging",
        return_value=fake,
    ) as patched:
        worker._prepare_destination_caches({"source": source}, {0})
    patched.assert_called_once_with({source.untyped_storage().data_ptr(): source.untyped_storage().nbytes()})
    assert worker._host_staging is fake


def test_pull_thread_routes_through_host_staging():
    thread = _HiSparsePullThread.__new__(_HiSparsePullThread)
    thread.engine = object()
    thread._host_staging = MagicMock()
    thread._host_staging.execute_read.return_value = 0
    assert thread._execute_read_transfer("peer", [1], [2], [3]) == 0
    thread._host_staging.execute_read.assert_called_once_with(thread.engine, "peer", [1], [2], [3])
