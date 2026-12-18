# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded HBM staging for HiSparse P/D Pull into a Host Source.

A2 SDMA cannot register Host DRAM with MemFabric TransferEngine.  Redirect
Host-destination reads through a registered NPU staging buffer, then land the
copied bytes into the Host pool with a local D2H copy.  Device destinations
such as the Indexer keep using the direct MemFabric path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from vllm.logger import logger

_STAGING_ALIGNMENT = 2 * 1024 * 1024
_STAGING_SLOT_BYTES = 16 * 1024 * 1024
_STAGING_SLOTS = 8
_DIRECTION_D2H = 1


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
    ) -> None:
        if not host_pool_regions:
            raise ValueError("HiSparse Host staging requires a nonempty Host pool")
        if slots <= 0:
            raise ValueError("HiSparse Host staging requires at least one slot")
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
        self._stream = torch.npu.Stream()
        logger.info(
            "Allocated HiSparse Host staging buffer: bytes=%s slot_bytes=%s slots=%s device=%s",
            self.nbytes,
            self.slot_bytes,
            self.slots,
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
        for start in range(0, len(pieces), self.slots):
            batch = pieces[start : start + self.slots]
            staging_ptrs = [
                self.ptr + slot * self.slot_bytes + page_offset
                for slot, (_, _, _, page_offset) in enumerate(batch)
            ]
            remote_ptrs = [src for _, src, _, _ in batch]
            chunk_lengths = [chunk for _, _, chunk, _ in batch]
            ret = self._read(engine, session_id, staging_ptrs, remote_ptrs, chunk_lengths, read_fn)
            if ret < 0:
                return ret
            self._land(staging_ptrs, [dst for dst, _, _, _ in batch], chunk_lengths)
        return 0

    def _land(self, staging_ptrs: Sequence[int], host_destinations: Sequence[int], lengths: Sequence[int]) -> None:
        """Copy staged HBM bytes into the decoded Host Source via local D2H."""
        if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
            raise RuntimeError("HiSparse Host staging requires the Ascend swap_blocks_batch operator.")
        src = torch.tensor(list(staging_ptrs), dtype=torch.int64)
        dst = torch.tensor(list(host_destinations), dtype=torch.int64)
        sizes = torch.tensor(list(lengths), dtype=torch.int64)
        with torch.npu.stream(self._stream):
            torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, _DIRECTION_D2H)
        self._stream.synchronize()
