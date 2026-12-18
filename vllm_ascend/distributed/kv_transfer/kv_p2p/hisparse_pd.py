# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from typing_extensions import override
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.cache_config import is_qsa_hisparse_enabled
from vllm_ascend.utils import get_kv_cache_tensor_layers


class _BlockRegion(NamedTuple):
    base_addr: int
    block_stride_bytes: int

    def block_addr(self, block_id: int | np.uint64) -> int:
        return self.base_addr + int(block_id) * self.block_stride_bytes

    def block_addrs(self, block_ids: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        return np.uint64(self.base_addr) + block_ids * np.uint64(self.block_stride_bytes)


class _MLAComponent(NamedTuple):
    region: _BlockRegion  # P-side component base address and block stride.
    bytes_per_token: int  # Component size per token on both P and D.
    host_row_offset_bytes: int  # Byte offset within a D-side Host Source row.


_HostPageLayout = tuple[int, int, int, tuple[tuple[int, int], ...]]


@dataclass(frozen=True)
class _QSAC8Layer:
    kv_format: QSAKVCacheFormat
    head_dim: int
    num_kv_heads: int


class _MLAComponentLayout(Enum):
    # Each token's NoPE and RoPE are adjacent.
    # (base addr)      [NoPE0, RoPE0, NoPE1, RoPE1, NoPE2, RoPE2, ...]
    TOKEN_FUSED = auto()

    # (NoPE base addr) [NoPE0, NoPE1, NoPE2, ...]
    # (RoPE base addr) [RoPE0, RoPE1, RoPE2, ...]
    COMPONENT_MAJOR = auto()


def _mla_component_layout(components: Sequence[_MLAComponent]) -> _MLAComponentLayout:
    match len(components):
        case 1:
            return _MLAComponentLayout.TOKEN_FUSED
        case 2:
            return _MLAComponentLayout.COMPONENT_MAJOR
        case _:
            raise ValueError("HiSparse MLA requires one or two components")


@dataclass(slots=True)
class _WriteAddresses:
    """Accumulate the source address, destination address and byte count of each Push write."""

    src_addrs: list[int] = field(default_factory=list, init=False)
    dst_addrs: list[int] = field(default_factory=list, init=False)
    lengths: list[int] = field(default_factory=list, init=False)

    def _append_or_merge_into_last(self, src_addr: int, dst_addr: int, length: int, min_merge_index: int) -> None:
        if len(self.lengths) > min_merge_index:  # Only merge writes within the same request and region.
            previous_src = self.src_addrs[-1]
            previous_dst = self.dst_addrs[-1]
            previous_length = self.lengths[-1]
            # previous + current
            if previous_src + previous_length == src_addr and previous_dst + previous_length == dst_addr:
                self.lengths[-1] += length
                return
            # current + previous
            if src_addr + length == previous_src and dst_addr + length == previous_dst:
                self.src_addrs[-1], self.dst_addrs[-1] = src_addr, dst_addr
                self.lengths[-1] += length
                return

        self.src_addrs.append(src_addr)
        self.dst_addrs.append(dst_addr)
        self.lengths.append(length)

    def append_page_writes(
        self,
        req: LayerTransferRequest,
        kernel_block_size: int,
        source: _BlockRegion,
        destination: _BlockRegion,
        component_bytes_per_token: Sequence[int],
    ) -> None:
        """Append page writes for token-fused MLA or the Indexer.

        For token-fused MLA, ``component_bytes_per_token`` is ``(row_bytes,)``.

        Indexer's possible ``component_bytes_per_token``:
        - ``(key_bytes_per_token,)`` for Key only.
        - ``(scale_bytes_per_token,)`` for Scale only.
        - ``(key_bytes_per_token, scale_bytes_per_token)`` for packed Key/Scale.
        """
        min_merge_index = len(self.lengths)

        def append_page(index: int, start_row: int, stop_row: int) -> None:
            src_block_addr: int = source.block_addr(int(req.local_block_ids[index]))
            dst_block_addr: int = destination.block_addr(int(req.remote_block_ids[index]))
            if start_row == 0 and stop_row == kernel_block_size:
                page_bytes = kernel_block_size * sum(component_bytes_per_token)
                self._append_or_merge_into_last(src_block_addr, dst_block_addr, page_bytes, min_merge_index)
                return

            component_offset_bytes = 0
            for bytes_per_token in component_bytes_per_token:
                offset_bytes = component_offset_bytes + start_row * bytes_per_token
                self._append_or_merge_into_last(
                    src_block_addr + offset_bytes,
                    dst_block_addr + offset_bytes,
                    (stop_row - start_row) * bytes_per_token,
                    min_merge_index,
                )
                component_offset_bytes += kernel_block_size * bytes_per_token

        def append_vectorized_pages(first_page_index: int, page_stop_index: int) -> None:
            """Vectorize multiple full pages and coalesce contiguous pages."""
            local_block_ids, remote_block_ids = req.local_block_ids, req.remote_block_ids
            if first_page_index or page_stop_index < len(local_block_ids):
                local_block_ids = local_block_ids[first_page_index:page_stop_index]
                remote_block_ids = remote_block_ids[first_page_index:page_stop_index]
            page_bytes = kernel_block_size * sum(component_bytes_per_token)
            if source.block_stride_bytes == destination.block_stride_bytes == page_bytes:
                local_start_block_ids, remote_start_block_ids, counts = _contiguous_page_ranges(
                    local_block_ids, remote_block_ids
                )
                sizes = counts * page_bytes
            else:
                local_start_block_ids, remote_start_block_ids = local_block_ids, remote_block_ids
                sizes = np.full(len(local_block_ids), page_bytes, dtype=np.int64)

            src_block_addrs: npt.NDArray[np.uint64] = source.block_addrs(local_start_block_ids)
            dst_block_addrs: npt.NDArray[np.uint64] = destination.block_addrs(remote_start_block_ids)
            # Only the first range can merge with the preceding write.
            self._append_or_merge_into_last(
                int(src_block_addrs[0]), int(dst_block_addrs[0]), int(sizes[0]), min_merge_index
            )
            if len(sizes) > 1:
                self.src_addrs.extend(src_block_addrs[1:].tolist())
                self.dst_addrs.extend(dst_block_addrs[1:].tolist())
                self.lengths.extend(sizes[1:].tolist())

        _append_push_pages(req, kernel_block_size, append_page, append_vectorized_pages)

    def append_component_major_mla_page_writes(
        self,
        req: LayerTransferRequest,
        kernel_block_size: int,
        components: Sequence[_MLAComponent],
        row_bytes: int,
        host_region: _BlockRegion,
    ) -> None:
        """Write component-major NoPE and RoPE into token-fused Host Source rows."""
        src_addrs, dst_addrs, lengths = self.src_addrs, self.dst_addrs, self.lengths

        def append_page(index: int, start_row: int, stop_row: int) -> None:
            local_block_id = int(req.local_block_ids[index])
            host_page_addr: int = host_region.block_addr(int(req.remote_block_ids[index]))
            for component in components:
                src_block_addr = component.region.block_addr(local_block_id)
                dst_component_addr = host_page_addr + component.host_row_offset_bytes
                # Hoist attribute lookup out of the hot loop.
                component_bytes_per_token = component.bytes_per_token
                for row in range(start_row, stop_row):
                    src_addrs.append(src_block_addr + row * component_bytes_per_token)
                    dst_addrs.append(dst_component_addr + row * row_bytes)
                    lengths.append(component_bytes_per_token)

        def append_full_pages(first_page_index: int, page_stop_index: int) -> None:
            for index in range(first_page_index, page_stop_index):
                append_page(index, 0, kernel_block_size)

        _append_push_pages(req, kernel_block_size, append_page, append_full_pages)


def _append_push_pages(
    req: LayerTransferRequest,
    kernel_block_size: int,
    append_page: Callable[[int, int, int], None],
    append_full_pages: Callable[[int, int], None],
) -> None:
    """Write the first, full-middle, and last pages.

    Example: ``kernel_block_size=4``, ``[1, 15)``
    - the first partial page: ``[1, 4)``
    - full-middle-pages: ``[4, 12)``
    - the last partial page ``[12, 15)``
    """
    page_count = len(req.local_block_ids)
    if page_count != len(req.remote_block_ids):
        raise ValueError("HiSparse Push requires matching local and remote block counts")
    if not page_count:
        return

    first_page_start_row = req.start_token % kernel_block_size
    last_page_stop_row = (req.end_token - 1) % kernel_block_size + 1
    if page_count == 1:
        append_page(0, first_page_start_row, last_page_stop_row)
        return

    first_full_page_index = 0
    # 1. Append the partial first page.
    if first_page_start_row:
        append_page(0, first_page_start_row, kernel_block_size)
        first_full_page_index = 1

    has_partial_last_page = last_page_stop_row < kernel_block_size
    # 2. Append the full pages.
    full_page_stop_index = page_count - 1 if has_partial_last_page else page_count
    full_page_count = full_page_stop_index - first_full_page_index
    if full_page_count == 1:
        append_page(first_full_page_index, 0, kernel_block_size)
    elif full_page_count > 1:
        append_full_pages(first_full_page_index, full_page_stop_index)

    # 3. Append the partial last page.
    if has_partial_last_page:
        append_page(page_count - 1, 0, last_page_stop_row)


def _contiguous_page_ranges(
    local_ids: Sequence[int] | npt.NDArray[np.uint64],
    remote_ids: Sequence[int] | npt.NDArray[np.uint64],
):
    """Return the lowest page IDs and page count for each run of matching full pages.

    Examples:
    - ``local_ids=[1, 2, 3]``, ``remote_ids=[10, 11, 12]`` -> ``([1], [10], [3])``
    - ``local_ids=[5, 4, 3]``, ``remote_ids=[12, 11, 10]`` -> ``([3], [10], [3])``
    """
    local = np.asarray(local_ids, dtype=np.uint64)
    remote = np.asarray(remote_ids, dtype=np.uint64)
    local_steps, remote_steps = np.diff(local.view(np.int64)), np.diff(remote.view(np.int64))
    joins = (local_steps == remote_steps) & (np.abs(local_steps) == 1)
    # Adjacent legal steps in opposite directions would revisit a page.
    turns = joins[1:] & joins[:-1] & (local_steps[1:] != local_steps[:-1])
    joins[1:] &= ~turns
    starts = np.concatenate(([0], np.flatnonzero(~joins) + 1))
    stops = np.concatenate((starts[1:], [local.size]))
    low = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
    return local[low], remote[low], (stops - starts).astype(np.uint64)


class _HiSparsePullThread(MooncakePullRecvingThread):
    def __init__(
        self,
        *,
        qsa: bool = False,
        qsa_c8_layers: dict[int, _QSAC8Layer] | None = None,
        host_staging=None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._qsa = qsa
        self._qsa_c8_layers = qsa_c8_layers or {}
        self._host_staging = host_staging

    def _execute_read_transfer(self, session_id, local_destinations, remote_sources, lengths) -> int:
        staging = getattr(self, "_host_staging", None)
        if staging is not None:
            return staging.execute_read(self.engine, session_id, local_destinations, remote_sources, lengths)
        return super()._execute_read_transfer(session_id, local_destinations, remote_sources, lengths)

    def _get_layer_remote_tp_rank_groups(
        self,
        local_layer_index,
        remote_layer_index,
        spec,
        remote_metadata,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
    ):
        if local_layer_index in getattr(self, "_qsa_c8_layers", {}):
            self._validate_qsa_c8_pull_topology(remote_pcp_size, remote_tp_size, remote_dcp_size)
            # The opaque Host descriptor is a byte row, not a native head view.
            return [[self.tp_rank]]
        return super()._get_layer_remote_tp_rank_groups(
            local_layer_index,
            remote_layer_index,
            spec,
            remote_metadata,
            remote_pcp_size,
            remote_tp_size,
            remote_dcp_size,
        )

    def _validate_qsa_c8_pull_topology(self, remote_pcp_size, remote_tp_size, remote_dcp_size):
        if getattr(self, "pcp_size", 1) != 1 or remote_pcp_size != 1 or remote_tp_size != self.tp_size:
            raise ValueError("QSA HiSparse Pull requires matching P/D TP and PCP=1")
        if getattr(self, "dcp_size", 1) != 1 or remote_dcp_size != 1:
            raise ValueError("QSA C8 HiSparse Pull requires P/D DCP=1")

    def _check_p_dcp_d_hisparse_constraint(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]],
    ) -> None:
        """Ensure local kernel block size == remote kernel block size == Host Source page size."""
        for remote_pp_rank, layer_pairs in layer_pairs_by_pp_rank.items():
            pp_metadata: MooncakePPTransferMetadata = remote_metadata.metadata_by_pp_rank[remote_pp_rank]
            for local_index, remote_index in layer_pairs:
                kv_cache_group = self.kv_cache_config.kv_cache_groups[self.group_indices[local_index]]
                if not kv_cache_group.host_resident:
                    continue
                local_scale: int = self.block_size_scales[local_index][0]
                if local_scale != 1:
                    raise ValueError(
                        "HiSparse DCP Pull requires local kernel block size == Host Source page size "
                        f"(local_scale must be 1, got {local_scale})"
                    )
                host_source_page_size: int = self.kv_cache_specs[self.spec_indices[local_index]].block_size
                remote_layer_block_size: int = pp_metadata.layer_block_sizes[remote_index]
                remote_scale: int = pp_metadata.block_size_scales[remote_index][0]
                # check remote_layer_block_size // remote_scale == host_source_page_size
                if remote_scale <= 0 or remote_layer_block_size != host_source_page_size * remote_scale:
                    raise ValueError(
                        "HiSparse DCP Pull requires remote kernel block size "
                        "(remote_layer_block_size / remote_scale) == Host Source page size "
                        f"(remote_layer_block_size={remote_layer_block_size}, remote_scale={remote_scale}, "
                        f"host_source_page_size={host_source_page_size})"
                    )

    @override
    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        if self.pcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1")
        if remote_metadata.dcp_size > 1 and self.dcp_size != 1:
            raise ValueError("HiSparse Pull from a DCP producer requires D DCP=1")

        layout = super()._build_remote_transfer_layout(remote_metadata)
        if remote_metadata.dcp_size > 1:
            _, layer_pairs_by_pp_rank = layout
            self._check_p_dcp_d_hisparse_constraint(remote_metadata, layer_pairs_by_pp_rank)
        return layout

    @override
    def _append_spec_transfer_addresses(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
    ) -> Callable[[], None] | None:
        qsa = getattr(self, "_qsa", False)
        qsa_c8_layers = getattr(self, "_qsa_c8_layers", {})
        if qsa and (remote_pcp_size != 1 or remote_tp_size != self.tp_size):
            raise ValueError("QSA HiSparse Pull requires matching P/D TP and P PCP=1")
        host_layers = {
            pair: entries
            for pair, entries in transfer_entries_by_layer.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[pair[0]]].host_resident
        }
        if any(local_index in qsa_c8_layers for local_index, _ in host_layers):
            self._validate_qsa_c8_pull_topology(remote_pcp_size, remote_tp_size, remote_dcp_size)
            if self.tp_rank != remote_tp_rank:
                raise ValueError("QSA C8 HiSparse Pull requires the matching producer TP rank")
        ordinary = {pair: entries for pair, entries in transfer_entries_by_layer.items() if pair not in host_layers}
        if ordinary:
            super()._append_spec_transfer_addresses(
                spec_index,
                remote_pcp_rank,
                remote_tp_rank,
                remote_pcp_size,
                remote_tp_size,
                remote_dcp_size,
                ordinary,
                remote_metadata,
                src_list,
                dst_list,
                length_list,
            )
        if not host_layers:
            return None

        pages_to_reorder: dict[int, _HostPageLayout] = {}
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        for (local_index, remote_index), entries in host_layers.items():
            self._append_host_layer_reads(
                spec,
                local_index,
                remote_index,
                peer.kv_caches_base_addr[remote_index],
                remote_metadata,
                entries,
                local_chunks=src_list,
                remote_chunks=dst_list,
                length_chunks=length_list,
                pages_to_reorder=pages_to_reorder,
            )
        return partial(self._reorder_host_pages, pages_to_reorder) if pages_to_reorder else None

    def _append_host_layer_reads(
        self,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata: "MooncakePPTransferMetadata",
        entries,
        *,
        local_chunks,
        remote_chunks,
        length_chunks,
        pages_to_reorder,
    ):
        qsa = getattr(self, "_qsa", False)
        c8 = getattr(self, "_qsa_c8_layers", {}).get(local_index)
        if c8 is None:
            tokens = spec.block_size
            kv_heads = spec.num_kv_heads if qsa else 1
            row_bytes, components = self._host_pull_components(
                spec, local_index, remote_index, remote_bases, remote_metadata
            )
            payload_components = [
                (
                    component.region.base_addr,
                    component.region.block_stride_bytes,
                    component.bytes_per_token,
                    component.host_row_offset_bytes,
                )
                for component in components
            ]
            local_pages = remote_pages = None
        else:
            tokens, row_bytes, components = self._qsa_c8_host_pull_components(
                c8, local_index, remote_index, remote_bases, remote_metadata
            )
            kv_heads = c8.num_kv_heads
            local_pages = self.kv_cache_config.hisparse_host_num_blocks * self.block_size_scales[local_index][0]
            remote_pages = remote_metadata.num_blocks * remote_metadata.block_size_scales[remote_index][0]
            payload_components = components
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = tokens * row_bytes
        can_coalesce = len(payload_components) == 1 and local_stride == payload_components[0][1] == page_bytes
        if can_coalesce:
            remote_base, remote_stride = payload_components[0][0], payload_components[0][1]
            for _, local_blocks, remote_blocks in entries:
                if c8 is not None and (
                    any(not 0 <= block < local_pages for block in local_blocks)
                    or any(not 0 <= block < remote_pages for block in remote_blocks)
                ):
                    raise ValueError("QSA C8 HiSparse Pull block ID is outside the advertised page pool")
                if len(local_blocks) != len(remote_blocks):
                    raise ValueError("HiSparse Pull requires matching local and remote block counts")
                if not local_blocks:
                    continue
                self._append_block_transfer_addresses(
                    _contiguous_page_ranges(local_blocks, remote_blocks),
                    local_base,
                    remote_base,
                    local_stride,
                    remote_stride,
                    page_bytes,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
            return

        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        for _, local_blocks, remote_blocks in entries:
            if c8 is not None and (
                any(not 0 <= block < local_pages for block in local_blocks)
                or any(not 0 <= block < remote_pages for block in remote_blocks)
            ):
                raise ValueError("QSA C8 HiSparse Pull block ID is outside the advertised page pool")
            if len(local_blocks) != len(remote_blocks):
                raise ValueError("HiSparse Pull requires matching local and remote block counts")
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                local_page = local_base + local_block * local_stride
                local_dst = local_page
                for remote_base, remote_stride, token_bytes, _ in payload_components:
                    component_bytes = tokens * token_bytes
                    local_dsts.append(local_dst)
                    remote_srcs.append(remote_base + remote_block * remote_stride)
                    lengths.append(component_bytes)
                    local_dst += component_bytes
                if len(payload_components) > 1:
                    pages_to_reorder[local_page] = (
                        tokens,
                        row_bytes,
                        kv_heads,
                        tuple((size, offset) for _, _, size, offset in payload_components),
                    )
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _reorder_host_pages(pages: dict[int, _HostPageLayout]) -> None:
        # Reorder once after the READ has written all components into each page.
        # A retry must refill the page before reordering it again.
        scratch: npt.NDArray[np.uint8] = np.empty(
            max(tokens * row_bytes for tokens, row_bytes, _, _ in pages.values()), dtype=np.uint8
        )
        for local_page, (tokens, row_bytes, kv_heads, components) in pages.items():
            page_bytes = tokens * row_bytes
            page = np.frombuffer((ctypes.c_uint8 * page_bytes).from_address(local_page), dtype=np.uint8)
            payload_bytes = tokens * sum(size for size, _ in components)
            scratch[:payload_bytes] = page[:payload_bytes]
            # READ leaves head-major components. Keep per-head component order in each row.
            rows = page.reshape(tokens, kv_heads, -1)
            cursor = 0
            for size, offset in components:
                end = cursor + tokens * size
                head_start = offset // kv_heads
                head_end = head_start + size // kv_heads
                rows[..., head_start:head_end] = scratch[cursor:end].reshape(kv_heads, tokens, -1).transpose(1, 0, 2)
                cursor = end
            rows[..., payload_bytes // (tokens * kv_heads) :] = 0

    def _host_pull_components(
        self, spec, local_index, remote_index, bases, remote_metadata: "MooncakePPTransferMetadata"
    ) -> tuple[int, list[_MLAComponent]]:
        """Describe the producer components and their offsets within a D Host row."""
        if len(self.kv_caches_base_addr[local_index]) != 1 or len(bases) not in (1, 2):
            raise ValueError("HiSparse Pull requires one Host Source and one or two P components")

        page_bytes = self.block_lens[local_index][0]
        if getattr(self, "_qsa", False):
            tokens = spec.block_size
            shape = (spec.num_kv_heads, tokens, spec.head_size)
            row_bytes = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
            component_page_bytes = tokens * row_bytes
            strides = remote_metadata.block_strides[remote_index]
            if (
                len(bases) != 2
                or [tuple(shape) for shape in remote_metadata.block_shapes[remote_index]]
                != [tuple(shape), tuple(shape)]
                or list(remote_metadata.block_lens[remote_index]) != [component_page_bytes] * 2
                or page_bytes != 2 * component_page_bytes
            ):
                raise ValueError("QSA HiSparse Pull requires matching K and V pages")
            return 2 * row_bytes, [
                _MLAComponent(_BlockRegion(base, stride), row_bytes, i * row_bytes)
                for i, (base, stride) in enumerate(zip(bases, strides, strict=True))
            ]

        return _mla_components(
            spec.block_size,
            bases,
            remote_metadata,
            remote_index,
            page_bytes,
            spec,
            getattr(self, "model_config", None),
        )

    def _qsa_c8_host_pull_components(self, c8, local_index, remote_index, bases, remote_metadata):
        """Convert the producer's native QSA C8 planes to rank-local Host rows."""
        if c8.num_kv_heads != 1 or len(self.kv_caches_base_addr[local_index]) != 1:
            raise ValueError("QSA C8 HiSparse Pull requires one Host Source tensor and one KV head per TP rank")

        local_size = self.layer_block_sizes[local_index]
        local_scale = self.block_size_scales[local_index][0]
        remote_size = remote_metadata.layer_block_sizes[remote_index]
        remote_scales = remote_metadata.block_size_scales[remote_index]
        if (
            local_scale <= 0
            or local_size % local_scale
            or not remote_scales
            or remote_scales[0] <= 0
            or remote_size % remote_scales[0]
            or any(scale != remote_scales[0] for scale in remote_scales)
        ):
            raise ValueError("QSA C8 HiSparse Pull requires integral, matching component page geometry")
        tokens = local_size // local_scale
        if tokens != 128 or tokens != remote_size // remote_scales[0]:
            raise ValueError("QSA C8 HiSparse Pull requires matching 128-token physical K/V pages")

        dim = c8.head_dim
        k_scale_bytes = qsa_c8_key_scale_bytes(c8.kv_format, dim)
        row_bytes = qsa_c8_row_width(c8.kv_format, 1, dim)
        if (
            self.block_lens[local_index] != [tokens * row_bytes]
            or self.block_strides[local_index][0] < tokens * row_bytes
        ):
            raise ValueError("QSA C8 HiSparse Pull Host page does not match the packed C8 row layout")

        def _normalize_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
            # Current main exposes the INT8 K-scale plane as 4D HND
            # [pages, heads, tokens, 1]; older PR code used [pages, heads, tokens].
            while len(shape) > 1 and shape[-1] == 1:
                shape = shape[:-1]
            return shape

        kv_shape = (1, tokens, dim)
        expected_shapes = [kv_shape, kv_shape]
        expected_lens = [tokens * dim, tokens * dim, tokens * k_scale_bytes]
        if c8.kv_format is QSAKVCacheFormat.INT8_C8:
            expected_shapes.append((1, tokens))  # FP32 dynamic K scales.
        else:
            expected_shapes.extend(((1, tokens, k_scale_bytes), (1, 2, dim * 2)))
            expected_lens.append(4 * dim)  # Static E8M0 V scale, already loaded on D.

        shapes = remote_metadata.block_shapes[remote_index]
        sizes = remote_metadata.block_lens[remote_index]
        strides = remote_metadata.block_strides[remote_index]
        if (
            len(bases) != len(expected_shapes)
            or len(remote_scales) != len(bases)
            or len(strides) != len(bases)
            or any(base <= 0 for base in bases)
            or [_normalize_shape(tuple(shape)) for shape in shapes]
            != [_normalize_shape(shape) for shape in expected_shapes]
            or list(sizes) != expected_lens
            or any(stride < size for stride, size in zip(strides, sizes, strict=True))
        ):
            raise ValueError("QSA C8 HiSparse Pull producer components do not match the target format")

        # A5's fourth plane is the static checkpoint V scale, not a per-token payload.
        row_component_bytes = (dim, dim, k_scale_bytes)
        row_offsets = (0, dim, 2 * dim)
        return (
            tokens,
            row_bytes,
            [
                (base, stride, size, offset)
                for base, stride, size, offset in zip(
                    bases[:3], strides[:3], row_component_bytes, row_offsets, strict=True
                )
            ],
        )


def _mla_components(
    kernel_block_size: int,
    bases: Sequence[int],
    source: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    index: int,
    page_bytes: int,
    spec: AttentionSpec,
    model_config: ModelConfig | None,
) -> tuple[int, list[_MLAComponent]]:
    sizes = source.block_lens[index]
    strides = source.block_strides[index]
    if len(bases) == 1 and len(source.block_shapes[index][0]) == 1:
        # Component-major MLA is advertised as one flat slot.
        if model_config is None:
            raise ValueError("HiSparse requires a model configuration to unpack a flat MLA slot")
        hf = model_config.hf_text_config
        latent_bytes = kernel_block_size * hf.kv_lora_rank * spec.dtype.itemsize
        rope_bytes = kernel_block_size * hf.qk_rope_head_dim * spec.dtype.itemsize
        if latent_bytes + rope_bytes > sizes[0]:
            raise ValueError("P MLA slot is smaller than its NoPE/RoPE payload")
        bases = [bases[0], bases[0] + latent_bytes]
        sizes = [latent_bytes, rope_bytes]
        strides = [strides[0], strides[0]]

    total_bytes = sum(sizes)
    if total_bytes != page_bytes:
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} total {total_bytes} bytes, "
            f"but the Host Source page size is {page_bytes} bytes"
        )
    if any(size % kernel_block_size for size in sizes):
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} must each be divisible by {kernel_block_size} tokens per page"
        )

    row_offset = 0
    components = []
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // kernel_block_size
        components.append(_MLAComponent(_BlockRegion(base, stride), token_bytes, row_offset))
        row_offset += token_bytes
    return row_offset, components


def _memfabric_host_staging_requested(transfer) -> bool:
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    return bool(extra.get("memfabric_host_staging", False))


class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    _qsa = False

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        # URMA is communication-based: both P sources and D Host/Indexer destinations need MRs.
        # With SDMA HBM staging, Host DRAM is never registered: Host destinations land locally
        # from the registered staging window instead of entering TransferEngine.
        staging = getattr(self, "_host_staging", None)
        regions: dict[int, int] = {}
        for ptr, length in zip(ptrs, lengths, strict=True):
            host_region = False
            for base, size in getattr(self, "_host_pool_regions", {}).items():
                if base <= ptr < base + size:
                    if ptr + length > base + size:
                        raise ValueError("HiSparse transfer region exceeds its Host pool")
                    host_region = True
                    if staging is None:
                        # Register the owner once instead of overlapping per-layer Source views.
                        ptr, length = base, size
                    break
            if host_region and staging is not None:
                continue
            regions[ptr] = max(regions.get(ptr, 0), length)
        if staging is not None:
            staging_ptr, staging_length = staging.register_region()
            regions[staging_ptr] = max(regions.get(staging_ptr, 0), staging_length)
        super()._register_transfer_buffers(list(regions), list(regions.values()))

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        config = self.kv_cache_config
        transfer_group_ids = set(config.transfer_group_ids)
        if config.hisparse_shared_host_pool and self.tp_rank != 0:
            # TP rank 0 imports the shared Host allocation for all local ranks.
            transfer_group_ids.difference_update(config.host_group_ids)
        excluded_layers = {
            name
            for group_id, group in enumerate(config.kv_cache_groups)
            if group_id not in transfer_group_ids
            for name in group.layer_names
        }
        caches = {name: cache for name, cache in kv_caches.items() if name not in excluded_layers}
        if self.kv_transfer_config.is_kv_consumer:
            self._prepare_destination_caches(caches, transfer_group_ids)

        # Keep group IDs and allocation geometry intact while narrowing the
        # layer list seen by the ordinary Mooncake registration flow.
        tensors = []
        for tensor in config.kv_cache_tensors:
            layers = [name for name in get_kv_cache_tensor_layers(tensor) if name not in excluded_layers]
            if not layers:
                continue
            logical_blocks = config.num_blocks_of(tensor)
            for name in layers:
                for cache in as_kv_cache_tensors(caches.get(name)):
                    if cache.shape[0] % logical_blocks:
                        raise ValueError(
                            f"KV cache layer {name!r} has {cache.shape[0]} physical blocks "
                            f"for {logical_blocks} logical blocks."
                        )
            tensors.append(replace(tensor, layers=layers))

        self.kv_cache_config = replace(config, kv_cache_tensors=tensors)
        try:
            super().register_kv_caches(caches)
        finally:
            self.kv_cache_config = config

    def _prepare_destination_caches(
        self, caches: dict[str, torch.Tensor | list[torch.Tensor]], transfer_group_ids: set[int]
    ) -> None:
        config = self.kv_cache_config
        context = self.vllm_config.compilation_config.static_forward_context
        host_group_ids = transfer_group_ids.intersection(config.host_group_ids)
        source_parts = [
            cache
            for group_id in host_group_ids
            for name in config.kv_cache_groups[group_id].layer_names
            for cache in as_kv_cache_tensors(caches[name])
        ]
        if host_group_ids and (not source_parts or any(cache.device.type != "cpu" for cache in source_parts)):
            raise ValueError("HiSparse PD Source must consist of Host tensors")
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }
        self._host_staging = None
        if host_group_ids and _memfabric_host_staging_requested(getattr(self, "kv_transfer_config", None)):
            from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_staging import HiSparseHostStaging

            self._host_staging = HiSparseHostStaging(self._host_pool_regions)
        for group_id in transfer_group_ids - host_group_ids:
            group = config.kv_cache_groups[group_id]
            if self._qsa:
                # The bound views carry recurrent components and the compressed
                # indexer's kernel block remapping. Host keeps its allocator view.
                for name in group.layer_names:
                    kv_cache = getattr(context.get(name), "kv_cache", None)
                    parts = as_kv_cache_tensors(kv_cache) if kv_cache is not None else ()
                    if not parts or any(part.numel() == 0 for part in parts):
                        raise RuntimeError(f"QSA HiSparse P/D requires bound KV views for layer {name!r}")
                    if (
                        name.endswith(".indexer.compressed_key_cache")
                        and len(parts) == 1
                        and parts[0].dtype == torch.uint8
                    ):
                        # P publishes FP8 key and FP32 scale separately. Advertise
                        # compatible zero-copy views without changing the D indexer binding.
                        from vllm_ascend.models.qwen4_exp.lightning_indexer import indexer_cache_views

                        keys, scales = indexer_cache_views(parts[0])
                        parts = (keys, scales.unsqueeze(-1))
                    caches[name] = parts
            elif group.role == "hisparse_indexer":
                for name in group.layer_names:
                    stride = getattr(context[name], "hisparse_block_stride", 1)
                    if stride > 1:
                        caches[name] = [cache[::stride] for cache in as_kv_cache_tensors(caches[name])]

    def _set_host_handshake_layout(self) -> None:
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            if group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
        host_layers = tuple(sorted(name for i in host_groups for name in config.kv_cache_groups[i].layer_names))
        self.xfer_handshake_metadata = replace(
            metadata,
            block_size_scales=scales,
            hisparse_host_layers=host_layers,
            hisparse_shared_host=config.hisparse_shared_host_pool,
        )


class _HiSparsePDWorker(_HiSparseDestinationCaches, _MemFabricPullWorker):
    receiving_thread_cls = _HiSparsePullThread

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig, *, qsa: bool) -> None:
        self._qsa = qsa
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        staging = getattr(self, "_host_staging", None)
        staging_kwargs = {"host_staging": staging} if staging is not None else {}
        if not self._qsa:
            thread_cls = self.receiving_thread_cls or _HiSparsePullThread
            return self._build_recving_thread(thread_cls, ready_event, **staging_kwargs)

        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        context = self.vllm_config.compilation_config.static_forward_context
        source_layers = set(metadata.hisparse_host_layers)
        c8_layers = {}
        for index, name in enumerate(metadata.layer_names):
            if name not in source_layers:
                continue
            layer = context[name]
            kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
            if kv_format is not QSAKVCacheFormat.BF16:
                c8_layers[index] = _QSAC8Layer(kv_format, layer.head_dim, layer.num_kv_heads)

        return self._build_recving_thread(
            _HiSparsePullThread,
            ready_event,
            qsa=True,
            qsa_c8_layers=c8_layers,
            **staging_kwargs,
        )


class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if self.dcp_size != 1 or remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires DCP=1 and a single D PP/PCP stage")
            # The base Push worker selects an owning P replica for each D cache
            # and resolves its destination by global layer name. A P pipeline
            # stage contributes only the transfer layers registered on that stage.
            layers = set(remote.metadata_by_pp_rank[0].layer_names)
            local_layers = set(self._layer_indices)
            if not local_layers.issubset(layers) or (self.pp_size == 1 and layers != local_layers):
                raise ValueError("P and D layerwise HiSparse transfer layers differ")
        return remote

    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: MooncakePPTransferMetadata,
        worker: MooncakeTPTransferMetadata,
        spec: AttentionSpec,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        host_layer = batch.layer_name in pp.hisparse_host_layers
        if not pp.hisparse_host_layers or (not host_layer and not isinstance(spec, AscendSFAIndexerCacheSpec)):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        kernel_block_size = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            addresses = self._indexer_write_addresses(
                batch.requests, kernel_block_size, spec, local_index, pp, remote_index, remote_bases
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            row_bytes, components = _mla_components(
                kernel_block_size,
                local_bases,
                local,
                local_index,
                pp.block_lens[remote_index][0],
                spec,
                self.vllm_config.model_config,
            )
            addresses = self._host_write_addresses(
                batch.requests,
                kernel_block_size,
                components,
                row_bytes,
                _BlockRegion(remote_bases[0], pp.block_strides[remote_index][0]),
            )
        return (
            np.asarray(addresses.src_addrs, dtype=np.uint64),
            np.asarray(addresses.dst_addrs, dtype=np.uint64),
            np.asarray(addresses.lengths, dtype=np.uint64),
        )

    @staticmethod
    def _host_write_addresses(
        requests: Sequence[LayerTransferRequest],
        kernel_block_size: int,
        components: Sequence[_MLAComponent],
        row_bytes: int,
        host_region: _BlockRegion,
    ) -> _WriteAddresses:
        """Write only the valid rows of each page into the token-fused Host Source."""
        addresses = _WriteAddresses()
        match _mla_component_layout(components):
            case _MLAComponentLayout.TOKEN_FUSED:
                source = components[0].region
                mla_component_bytes_per_token = (row_bytes,)
                for req in requests:
                    addresses.append_page_writes(
                        req, kernel_block_size, source, host_region, mla_component_bytes_per_token
                    )
            case _MLAComponentLayout.COMPONENT_MAJOR:
                for req in requests:
                    addresses.append_component_major_mla_page_writes(
                        req, kernel_block_size, components, row_bytes, host_region
                    )
        return addresses

    @staticmethod
    def _indexer_component_bytes_per_token(spec: AscendSFAIndexerCacheSpec) -> tuple[int] | tuple[int, int]:
        key_bytes_per_token = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
        if not spec.scale_dim:
            return (key_bytes_per_token,)
        scale_bytes_per_token = spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize
        return key_bytes_per_token, scale_bytes_per_token

    def _indexer_write_addresses(
        self,
        requests: Sequence[LayerTransferRequest],
        kernel_block_size: int,
        spec: AscendSFAIndexerCacheSpec,
        local_index: int,
        pp: MooncakePPTransferMetadata,
        remote_index: int,
        remote_bases: Sequence[int],
    ) -> _WriteAddresses:
        """
        Consider 3 kinds of Indexer layouts:
        - Key-Only: [Key0, Key1, Key2, Key3]
        - Packed Key-Scale: [Key0, Key1, Key2, Key3, Scale0, Scale1, Scale2, Scale3]
        - Split Key-Scale:
            key base addr [Key0, Key1, Key2, Key3]
            scale base addr [Scale0, Scale1, Scale2, Scale3]
        """
        local_bases = self.transfer_metadata.kv_caches_base_addr[local_index]
        indexer_component_bytes_per_token = self._indexer_component_bytes_per_token(spec)
        component_block_bytes = [
            kernel_block_size * bytes_per_token for bytes_per_token in indexer_component_bytes_per_token
        ]
        packed_block_bytes = sum(component_block_bytes)

        single_region_transfer = len(local_bases) == len(remote_bases) == 1
        if single_region_transfer:  # Both Prefill and Decode's Indexers have only one base address.
            # Case 1: Prefill Key-Only -> Decode Key-Only
            # Case 2: Prefill Packed Key-Scale -> Decode Packed Key-Scale
            bytes_per_token_by_region: list[tuple[int, ...]] = [indexer_component_bytes_per_token]
        else:  # At least one Key-Scale.
            # Case 3: Prefill Packed Key-Scale -> Decode Split Key-Scale
            # Case 4: Prefill Split Key-Scale -> Decode Packed Key-Scale
            # Case 5: Prefill Split Key-Scale -> Decode Split Key-Scale
            if len(indexer_component_bytes_per_token) != 2:
                raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")
            key_bytes_per_token, scale_bytes_per_token = indexer_component_bytes_per_token
            bytes_per_token_by_region = [(key_bytes_per_token,), (scale_bytes_per_token,)]

        def component_regions(
            metadata: MooncakeTransferMetadata | MooncakePPTransferMetadata, index: int, bases: Sequence[int]
        ) -> tuple[_BlockRegion, ...]:
            """Return one region or separate Key and Scale regions, in transfer order."""
            block_lens = metadata.block_lens[index]
            strides = metadata.block_strides[index]
            if len(bases) == len(strides) == len(block_lens) == 1 and block_lens[0] == packed_block_bytes:
                region = _BlockRegion(bases[0], strides[0])
                if single_region_transfer:
                    return (region,)
                # Packed Key-Scale facing a split peer. Scale follows all Key rows and shares the block stride.
                key_block_bytes, _ = component_block_bytes
                return region, _BlockRegion(region.base_addr + key_block_bytes, region.block_stride_bytes)

            if len(bases) == len(strides) == 2 and block_lens == component_block_bytes:
                # Split Key-Scale. Each component has its own base and stride.
                return _BlockRegion(bases[0], strides[0]), _BlockRegion(bases[1], strides[1])
            raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")

        source_regions = component_regions(self.transfer_metadata, local_index, local_bases)
        destination_regions = component_regions(pp, remote_index, remote_bases)
        transfers = list(zip(source_regions, destination_regions, bytes_per_token_by_region, strict=True))

        addresses = _WriteAddresses()
        for req in requests:
            for source, destination, component_bytes_per_token in transfers:
                addresses.append_page_writes(req, kernel_block_size, source, destination, component_bytes_per_token)
        return addresses


class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish only the D Host Source owner and each rank's NPU Indexer."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config)
        super().register_kv_caches(kv_caches)
        self._set_host_handshake_layout()


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig, *, qsa: bool = False) -> None:
    """Validate the producer or consumer cache layout before creating its worker."""
    if not transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is not None:
            raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")
        return

    if kv_cache_config.hisparse_host_num_blocks is None:
        raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
    transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
    if (
        len(transferable) < 2
        or not transferable[0].host_resident
        or transferable[1].role != "hisparse_indexer"
        or (not qsa and len(transferable) != 2)
    ):
        raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
    if not qsa:
        return

    if kv_cache_config.hisparse_shared_host_pool:
        raise ValueError("QSA HiSparse Pull requires a rank-local Host Source")
    state_specs = [spec for group in transferable[2:] for spec in get_group_layer_layouts(group).values()]
    has_ring = any(isinstance(spec, CircularBufferSpec) for spec in state_specs)
    has_gdn = any(isinstance(spec, MambaSpec) and len(spec.shapes) == 2 for spec in state_specs)
    if not (has_ring and has_gdn):
        raise ValueError("QSA HiSparse Pull requires raw-key ring and GDN state transfer")


class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        if is_qsa_hisparse_enabled(vllm_config):
            # Decode receives both components into token-major Host rows.
            return None
        return super().get_required_kvcache_layout(vllm_config)

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        qsa = is_qsa_hisparse_enabled(vllm_config)
        validate_hisparse_pd_config(self.kv_transfer_config, kv_cache_config, qsa=qsa)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config, qsa=qsa)
