# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded HBM staging for HiSparse P/D Pull into a Host Source.

A2 SDMA cannot register Host DRAM with MemFabric TransferEngine.  Redirect
Host-destination reads through a registered NPU staging buffer, then land the
copied bytes into the Host pool with a local D2H copy.  Device destinations
such as the Indexer keep using the direct MemFabric path.

The staging window is split into banks, each with its own NPU landing stream
and completion event.  While a bank's D2H landing runs on its stream, the
calling thread issues the next bank's blocking SDMA read.  A bank is only
waited on before it is reused, and every bank is drained before returning so
the Host pool holds all bytes when the pull completes.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.logger import logger

_STAGING_ALIGNMENT = 2 * 1024 * 1024
_STAGING_SLOT_BYTES = 16 * 1024 * 1024
_STAGING_SLOTS = 8
_STAGING_BANKS = 2
_DIRECTION_D2H = 1


@dataclass
class _StagingBank:
    slot_base: int
    slot_count: int
    stream: Any
    event: Any = None
    pending: bool = False
    inflight_tensors: tuple[torch.Tensor, ...] | None = None


class HiSparseHostStaging:
    """Registered NPU HBM window that backs Host-destination Pull reads."""

    alignment = _STAGING_ALIGNMENT

    def __init__(
        self,
        host_pool_regions: Mapping[int, int],
        *,
        device: torch.device | str | None = None,
        slot_bytes: int = _STAGING_SLOT_BYTES,
        slots: int = _STAGING_SLOTS,
        banks: int = _STAGING_BANKS,
    ) -> None:
        if not host_pool_regions:
            raise ValueError("HiSparse Host staging requires a nonempty Host pool")
        if slots <= 0:
            raise ValueError("HiSparse Host staging requires at least one slot")
        if banks <= 0:
            raise ValueError("HiSparse Host staging requires at least one bank")
        if slot_bytes < self.alignment:
            raise ValueError("HiSparse Host staging slot is smaller than the 2 MiB alignment")
        self.host_pool_regions = {int(base): int(size) for base, size in host_pool_regions.items()}
        if any(base <= 0 or size <= 0 for base, size in self.host_pool_regions.items()):
            raise ValueError("HiSparse Host pool regions must be nonempty")
        self.slot_bytes = -(-int(slot_bytes) // self.alignment) * self.alignment
        self.slots = int(slots)
        total_bytes = self.slot_bytes * self.slots
        if device is None:
            device = torch.device("npu", torch.npu.current_device())
        storage = torch.empty(total_bytes + self.alignment, dtype=torch.uint8, device=device)
        offset = (-int(storage.data_ptr())) % self.alignment
        tensor = storage[offset : offset + total_bytes]
        if int(tensor.data_ptr()) % self.alignment:
            raise RuntimeError("HiSparse Host staging buffer is not 2 MiB aligned")
        self._storage = storage
        self.tensor = tensor
        self.ptr = int(tensor.data_ptr())
        self.nbytes = total_bytes
        # Round the bank count down to what the slot window can hold.  Slots
        # beyond banks * bank_window stay idle but remain inside the registered
        # allocation, mirroring the bounded staging window contract.
        bank_count = min(int(banks), self.slots)
        bank_window = self.slots // bank_count
        self._banks = tuple(
            _StagingBank(
                slot_base=index * bank_window,
                slot_count=bank_window,
                stream=torch.npu.Stream(),
            )
            for index in range(bank_count)
        )
        self._stream = self._banks[0].stream
        logger.info(
            "Allocated HiSparse Host staging buffer: bytes=%s slot_bytes=%s slots=%s banks=%s bank_slots=%s device=%s",
            self.nbytes,
            self.slot_bytes,
            self.slots,
            len(self._banks),
            bank_window,
            tensor.device,
        )

    def register_region(self) -> tuple[int, int]:
        """Return the HBM range to register with MemFabric TransferEngine."""
        return self.ptr, self.nbytes

    def _contains_host_destination(self, addr: int, length: int) -> bool:
        overlaps = False
        for base, size in self.host_pool_regions.items():
            end = base + size
            if base <= addr and addr + length <= end:
                return True
            if addr < end and addr + length > base:
                overlaps = True
        if overlaps:
            raise ValueError("HiSparse Host staging destination crosses a Host pool boundary")
        return False

    def _split_host_range(
        self, local_dst: int, remote_src: int, length: int
    ) -> list[tuple[int, int, int, int]]:
        """Split one transfer range so each staged piece fits one slot.

        Keep the source's page offset inside the aligned slot, matching the
        bounded staging contract used by Mooncake SFA Host landing.
        """
        pieces: list[tuple[int, int, int, int]] = []
        remaining = int(length)
        src = int(remote_src)
        dst = int(local_dst)
        while remaining > 0:
            page_offset = src % self.alignment
            capacity = self.slot_bytes - page_offset
            if capacity <= 0:
                raise ValueError("HiSparse Host staging slot cannot hold the source page offset")
            chunk = min(remaining, capacity)
            pieces.append((dst, src, chunk, page_offset))
            src += chunk
            dst += chunk
            remaining -= chunk
        return pieces

    @staticmethod
    def _read(
        engine: Any,
        session_id: str,
        local_destinations: Sequence[int],
        remote_sources: Sequence[int],
        lengths: Sequence[int],
        read_fn: Callable[..., int],
    ) -> int:
        return read_fn(
            engine,
            session_id,
            np.asarray(local_destinations, dtype=np.uint64),
            np.asarray(remote_sources, dtype=np.uint64),
            np.asarray(lengths, dtype=np.uint64),
        )

    def execute_read(
        self,
        engine: Any,
        session_id: str,
        local_destinations: Sequence[int],
        remote_sources: Sequence[int],
        lengths: Sequence[int],
        *,
        read_fn: Callable[..., int] | None = None,
    ) -> int:
        """Read P KV into Host destinations through the NPU staging window."""
        if read_fn is None:
            from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import batch_transfer_sync_read

            read_fn = batch_transfer_sync_read
        if not (len(local_destinations) == len(remote_sources) == len(lengths)):
            raise ValueError("HiSparse Host staging address and length lists must have equal sizes")

        direct_local: list[int] = []
        direct_remote: list[int] = []
        direct_lengths: list[int] = []
        staged_ranges: list[tuple[int, int, int]] = []
        for local_dst, remote_src, length in zip(local_destinations, remote_sources, lengths, strict=True):
            local_dst, remote_src, length = int(local_dst), int(remote_src), int(length)
            if length <= 0:
                continue
            if self._contains_host_destination(local_dst, length):
                staged_ranges.append((local_dst, remote_src, length))
            else:
                direct_local.append(local_dst)
                direct_remote.append(remote_src)
                direct_lengths.append(length)

        if direct_local:
            ret = self._read(engine, session_id, direct_local, direct_remote, direct_lengths, read_fn)
            if ret < 0:
                return ret
        if not staged_ranges:
            return 0

        pieces: list[tuple[int, int, int, int]] = []
        for local_dst, remote_src, length in staged_ranges:
            pieces.extend(self._split_host_range(local_dst, remote_src, length))

        banks = self._banks
        bank_count = len(banks)
        bank_window = banks[0].slot_count
        started = time.perf_counter()
        read_secs = 0.0
        wait_secs = 0.0
        ret = 0
        try:
            for batch_index, start in enumerate(range(0, len(pieces), bank_window)):
                bank = banks[batch_index % bank_count]
                batch = pieces[start : start + bank_window]
                wait_started = time.perf_counter()
                # Before reusing a bank, wait for its previous landing so the
                # next SDMA read cannot overwrite bytes still being copied out.
                self._wait_bank(bank)
                wait_secs += time.perf_counter() - wait_started

                staging_ptrs = [
                    self.ptr + (bank.slot_base + position) * self.slot_bytes + page_offset
                    for position, (_, _, _, page_offset) in enumerate(batch)
                ]
                remote_ptrs = [src for _, src, _, _ in batch]
                chunk_lengths = [chunk for _, _, chunk, _ in batch]
                read_started = time.perf_counter()
                ret = self._read(engine, session_id, staging_ptrs, remote_ptrs, chunk_lengths, read_fn)
                read_secs += time.perf_counter() - read_started
                if ret < 0:
                    logger.error(
                        "HiSparse Host staging batch read failed: session=%s batch=%s ranges=%s ret=%s",
                        session_id,
                        batch_index,
                        len(batch),
                        ret,
                    )
                    break
                self._submit_land(
                    bank,
                    staging_ptrs,
                    [dst for dst, _, _, _ in batch],
                    chunk_lengths,
                )
        finally:
            drain_started = time.perf_counter()
            self._drain_banks()
            wait_secs += time.perf_counter() - drain_started
        logger.debug(
            "HiSparse Host staging timing: session=%s batches=%s ranges=%s banks=%s total_ms=%.3f "
            "read_ms=%.3f wait_ms=%.3f ret=%s",
            session_id,
            -(-len(pieces) // bank_window),
            len(pieces),
            bank_count,
            (time.perf_counter() - started) * 1000.0,
            read_secs * 1000.0,
            wait_secs * 1000.0,
            ret,
        )
        return ret

    def _submit_land(
        self,
        bank: _StagingBank,
        staging_ptrs: Sequence[int],
        host_destinations: Sequence[int],
        lengths: Sequence[int],
    ) -> None:
        """Queue a D2H landing on the bank's stream and return immediately."""
        if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
            raise RuntimeError("HiSparse Host staging requires the Ascend swap_blocks_batch operator.")
        src = torch.tensor(list(staging_ptrs), dtype=torch.int64)
        dst = torch.tensor(list(host_destinations), dtype=torch.int64)
        sizes = torch.tensor(list(lengths), dtype=torch.int64)
        # Keep the descriptor tensors alive until the stream confirms the
        # landing completed, mirroring the other staged Host landers.
        bank.inflight_tensors = (src, dst, sizes)
        try:
            with torch.npu.stream(bank.stream):
                torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, _DIRECTION_D2H)
            if bank.event is None:
                bank.event = torch.npu.Event()
            bank.event.record(bank.stream)
            bank.pending = True
        except Exception:
            # A failed launch or record leaves the bank's stream in an unknown
            # state.  Confirm it stopped before another read may reuse the bank.
            bank.stream.synchronize()
            bank.pending = False
            bank.event = None
            bank.inflight_tensors = None
            raise

    @staticmethod
    def _wait_bank(bank: _StagingBank) -> None:
        """Wait for the bank's pending D2H landing to finish."""
        if not bank.pending:
            return
        try:
            bank.event.synchronize()
        except Exception:
            try:
                bank.stream.synchronize()
            except Exception:
                pass
            bank.pending = False
            bank.event = None
            bank.inflight_tensors = None
            raise
        bank.pending = False
        bank.inflight_tensors = None

    def _drain_banks(self) -> None:
        """Confirm every bank's submitted D2H landing completed."""
        first_error: BaseException | None = None
        for bank in self._banks:
            try:
                self._wait_bank(bank)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _land(self, staging_ptrs: Sequence[int], host_destinations: Sequence[int], lengths: Sequence[int]) -> None:
        """Synchronously land one batch through the first bank (single-bank fallback)."""
        bank = self._banks[0]
        self._wait_bank(bank)
        self._submit_land(bank, staging_ptrs, host_destinations, lengths)
        self._wait_bank(bank)
