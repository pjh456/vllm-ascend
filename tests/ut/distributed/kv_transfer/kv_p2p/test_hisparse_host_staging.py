# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparsePDWorker,
    _HiSparsePullThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_staging import (
    HiSparseHostStaging,
    _StagingBank,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import transport


def _make_staging(*, slot_bytes=8192, slots=2, banks=2, host_pool_regions=None):
    staging = HiSparseHostStaging.__new__(HiSparseHostStaging)
    staging.host_pool_regions = host_pool_regions or {0x10000: 0x3000}
    staging.alignment = 4096
    staging.slot_bytes = slot_bytes
    staging.slots = slots
    staging.ptr = 0x20000000
    staging.nbytes = slot_bytes * slots
    bank_count = min(banks, slots)
    bank_window = slots // bank_count
    staging._banks = tuple(
        _StagingBank(slot_base=index * bank_window, slot_count=bank_window, stream=None)
        for index in range(bank_count)
    )
    staging._stream = None
    return staging


class _FakeEvent:
    def synchronize(self):
        pass


def _bank_for_ptr(staging, ptr):
    offset = ptr - staging.ptr
    for index, bank in enumerate(staging._banks):
        start = bank.slot_base * staging.slot_bytes
        end = (bank.slot_base + bank.slot_count) * staging.slot_bytes
        if start <= offset < end:
            return index, bank
    raise AssertionError(f"staging pointer {ptr:#x} is outside the banks")


def test_staging_reads_device_directly_and_lands_host_through_slots():
    staging = _make_staging()
    reads = []
    landings = []

    def read(_engine, _session, local, remote, lengths):
        reads.append((local.tolist(), remote.tolist(), lengths.tolist()))
        return 0

    def submit_land(bank, staging_ptrs, destinations, lengths):
        landings.append((list(staging_ptrs), list(destinations), list(lengths)))
        bank.event = _FakeEvent()
        bank.pending = True

    staging._submit_land = submit_land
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
    # Final drain leaves no bank with an outstanding landing.
    assert all(not bank.pending for bank in staging._banks)


def test_staging_overlaps_next_read_with_previous_landing_and_waits_before_reuse():
    staging = _make_staging(slot_bytes=8192, slots=4, banks=2, host_pool_regions={0x10000: 0x30000})
    events = []
    pending_at_read = []

    def read(_engine, _session, local, remote, lengths):
        # No bank may be overwritten by a read while its previous landing is pending.
        for ptr in local.tolist():
            index, bank = _bank_for_ptr(staging, ptr)
            assert not bank.pending, f"read reused bank {index} before its landing finished"
        pending_at_read.append([bank.pending for bank in staging._banks])
        events.append(("read", len(local), sum(lengths.tolist())))
        return 0

    def submit_land(bank, staging_ptrs, destinations, lengths):
        bank.event = _FakeEvent()
        bank.pending = True
        events.append(("land", staging._banks.index(bank), len(staging_ptrs)))

    real_wait = staging._wait_bank

    def wait_bank(bank):
        if bank.pending:
            events.append(("wait", staging._banks.index(bank)))
        real_wait(bank)

    staging._submit_land = submit_land
    staging._wait_bank = wait_bank
    # Five aligned 8 KiB pieces -> batches of 2, 2, 1 -> banks 0, 1, 0.
    ret = staging.execute_read(
        object(),
        "peer",
        [0x10000],
        [0x20000],
        [5 * 8192],
        read_fn=read,
    )
    assert ret == 0
    assert [entry for entry in events if entry[0] == "read"] == [
        ("read", 2, 16384),
        ("read", 2, 16384),
        ("read", 1, 8192),
    ]
    # The second read runs while bank 0's first landing is still in flight.
    assert pending_at_read[1] == [True, False]
    # Reusing bank 0 for the third batch waits for the first landing first.
    assert events.index(("wait", 0)) < events.index(("read", 1, 8192))
    assert not any(bank.pending for bank in staging._banks)


def test_staging_drains_pending_landing_on_read_failure():
    staging = _make_staging(slot_bytes=8192, slots=4, banks=2, host_pool_regions={0x10000: 0x30000})
    calls = 0

    def read(_engine, _session, local, remote, lengths):
        nonlocal calls
        calls += 1
        return 0 if calls == 1 else -3

    def submit_land(bank, staging_ptrs, destinations, lengths):
        bank.event = _FakeEvent()
        bank.pending = True

    staging._submit_land = submit_land
    ret = staging.execute_read(
        object(),
        "peer",
        [0x10000],
        [0x20000],
        [5 * 8192],
        read_fn=read,
    )
    assert ret == -3
    assert calls == 2
    assert not any(bank.pending for bank in staging._banks)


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
