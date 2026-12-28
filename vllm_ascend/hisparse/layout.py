# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import replace
from itertools import groupby
from typing import Any, NamedTuple

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.hisparse.layout import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_HOT_SUFFIX,
    _fill_hisparse_groups,
    _partition_hisparse_specs,
    get_hisparse_kv_cache_groups,
    get_hisparse_layers,
)
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES
from vllm.v1.kv_cache_interface import (
    HiSparsePageSpec,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.c8 import restore_c8_indexer_pages
from vllm_ascend.hisparse.dspark import select_hisparse_groups_for_dspark
from vllm_ascend.hisparse.indexer_pool import IndexerManager, PackedIndexerGroup
from vllm_ascend.hisparse.utils import CANN_KPOOL_MAX_POOLED_ROWS, is_pooled_hisparse_indexer

HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


def _split_recurrent_bucket(names: Sequence[str], page_bytes: int, target_bytes: int) -> Iterator[list[str]]:
    max_layers = max(1, target_bytes // page_bytes)
    num_groups = cdiv(len(names), max_layers)
    # Balance layer counts across groups to keep the largest group small.
    for idx in range(num_groups):
        yield list(names[idx::num_groups])


class HiSparseLayout:
    """Default HiSparse layout delegates grouping to Core with Ascend C8/DSpark post-processing."""

    _align_c8_to_qsfa_tile = False
    _strip_mamba_padding = False

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec]) -> bool:
        return True

    def make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        """Build KV cache groups for this layout."""
        core_groups = kv_cache_planning.DefaultKVCacheConfigBuilder().get_kv_cache_groups(vllm_config, layers)
        groups = restore_c8_indexer_pages(core_groups, layers)
        speculative = getattr(vllm_config, "speculative_config", None)
        if speculative is not None and speculative.method == "dspark":
            groups = select_hisparse_groups_for_dspark(vllm_config, layers, groups, builder=builder)
        return groups

    def resolve_specs(
        self,
        vllm_config: VllmConfig,
        specs: dict[str, KVCacheSpec],
        attn_layers: Mapping[str, Any],
        configs: dict[str, Any],
        c8_sources: dict[str, KVCacheSpec],
    ) -> tuple[dict[str, KVCacheSpec], dict[str, Any]]:
        from vllm.v1.hisparse.binding import resolve_hisparse_specs

        if self._align_c8_to_qsfa_tile and c8_sources:
            specs = self._prepare_c8_sources(specs, c8_sources, attn_layers)
        resolved_configs = resolve_hisparse_specs(
            vllm_config,
            {name: replace(configs[name], spec=spec) for name, spec in specs.items()},
            attn_layers,
        )
        resolved_specs = {name: config.spec for name, config in resolved_configs.items()}
        return resolved_specs, resolved_configs

    def finalize_specs(self, vllm_config: VllmConfig, aligned_specs: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        """Return the aligned specs to publish in the layer configs."""
        if not self._strip_mamba_padding:
            return aligned_specs
        state_padding = getattr(getattr(vllm_config, "cache_config", None), "mamba_page_size_padded", None)
        if state_padding is None:
            return aligned_specs

        # Core may rebuild state specs when fitting checkpoint blocks. Drop the
        # paired-layout padding from those final specs after shared alignment.
        final_specs = aligned_specs.copy()
        for name, spec in aligned_specs.items():
            if isinstance(spec, MambaSpec) and spec.page_size_padded == state_padding:
                final_specs[name] = replace(spec, page_size_padded=None)
        return final_specs

    @staticmethod
    def _prepare_c8_sources(
        specs: dict[str, KVCacheSpec], c8_sources: dict[str, KVCacheSpec], attn_layers: Mapping[str, Any]
    ) -> dict[str, KVCacheSpec]:
        from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

        specs = specs.copy()
        for name, spec in c8_sources.items():
            impl = getattr(attn_layers[name], "impl", None)
            if impl is None or not getattr(impl, "enable_sparse_sfa_c8", False):
                continue
            if impl.sfa_qsfa_packed_kv_head_dim != spec.head_size:
                raise ValueError(f"Ascend HiSparse C8 layer {name} requires {spec.head_size} bytes per row.")
            # Core derives the hot layout from this source. Shared C8 slabs
            # must advance by whole QSFA pages even when the kernel accepts fewer rows.
            specs[name] = replace(
                spec,
                state_content_bytes=spec.head_size,
                block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), SFA_QSFA_TILE_SIZE * spec.head_size),
                page_size_padded=None,
            )
        return specs


class HybridSFAHiSparseLayout(HiSparseLayout):
    """Share the device pool across Indexer, Resident, Hot and recurrent groups.

    Source pages belong to a separate Host pool.
    """

    _align_c8_to_qsfa_tile = True
    _strip_mamba_padding = True

    @staticmethod
    def _is_native_indexer(spec: KVCacheSpec) -> bool:
        return isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_role is SparseCacheRole.INDEXER

    @staticmethod
    def _is_sparse_mla(spec: KVCacheSpec) -> bool:
        return isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec]) -> bool:
        return (
            any(cls._is_native_indexer(spec) for spec in specs)
            and any(isinstance(spec, MambaSpec) for spec in specs)
            and any(cls._is_sparse_mla(spec) for spec in specs)
        )

    def partition_layers(self, vllm_config: VllmConfig, layers: dict[str, KVCacheLayerConfig]):
        # TODO: Support DSpark speculative decoding with HiSparse.
        if any(layer.is_draft for layer in layers.values()):
            raise ValueError(
                "Ascend HiSparse with native SFA indexer and recurrent states does not support draft caches."
            )
        if (speculative_config := vllm_config.speculative_config) is not None and speculative_config.method not in (
            "ngram",
            "ngram_gpu",
        ):
            raise ValueError(
                "Ascend HiSparse with native SFA indexer and recurrent states only supports "
                f"ngram and ngram_gpu speculative decoding, got {speculative_config.method!r}."
            )

        sparse_layer_entries = {}
        # A recurrent bucket has one page size and one layer config. The
        # config also includes the manager policy required to share a block table.
        recurrent_buckets = defaultdict(list)
        for name, layer in layers.items():
            spec = layer.spec
            if isinstance(spec, MambaSpec):
                recurrent_buckets[spec.page_size_bytes, layer].append(name)
            elif self._is_native_indexer(spec) or self._is_sparse_mla(spec):
                sparse_layer_entries[name] = layer
            elif not isinstance(spec, HISPARSE_PAGE_TYPES):
                raise ValueError(
                    f"Unsupported cache spec in Ascend hybrid SFA HiSparse: {name} ({type(spec).__name__})."
                )
        return sparse_layer_entries, recurrent_buckets

    def make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        sparse_layer_entries, recurrent_buckets = self.partition_layers(vllm_config, layers)

        # The upstream layout uses regular groups to size the indexer manager block.
        # Keep them out of this call: Ascend's component-major indexer binds one
        # native kernel page per manager block and uses its own slot mapping.
        sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layer_entries)
        assert sparse_groups is not None

        def make_recurrent_groups(block_stride: int, group_cls: type[KVCacheGroup] = KVCacheGroup):
            grouped_names = [
                chunk
                for (page_bytes, _), names in recurrent_buckets.items()
                for chunk in _split_recurrent_bucket(names, page_bytes, block_stride)
            ]
            return [group_cls.from_layers({name: layers[name] for name in names}) for names in grouped_names]

        if vllm_config.cache_config.kv_cache_layout is None:
            # Before the physical layout is resolved, keep Core's sparse groups
            # and size the provisional recurrent groups from the largest sparse device group.
            largest_sparse_group_bytes = max(
                group.page_size_bytes for group in sparse_groups if not group.host_resident
            )
            return sparse_groups + make_recurrent_groups(largest_sparse_group_bytes)

        # With a resolved layout, score the full device grouping. Core returns
        # Host Source and Indexer before the Resident and Hot page groups.
        source_group, indexer_group, *page_groups = sparse_groups
        page_specs = {name: spec for group in page_groups for name, spec in group.kv_cache_specs.items()}
        page_entries = {
            name: KVCacheLayerConfig(group.manager_config, spec)
            for group in page_groups
            for name, spec in group.kv_cache_specs.items()
        }
        page_runs = _get_hisparse_page_runs(source_group, page_entries)
        indexer_specs = indexer_group.kv_cache_specs.values()
        recurrent_specs = [layers[name].spec for names in recurrent_buckets.values() for name in names]
        device_specs = [*indexer_specs, *page_specs.values(), *recurrent_specs]
        # HiSparse uses a block-outermost layout. Its alignment is common to all groups.
        alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in device_specs))
        candidate_strides = _get_candidate_block_strides(
            indexer_group.page_size_bytes,
            page_runs,
            [(page_bytes, len(names)) for (page_bytes, _), names in recurrent_buckets.items()],
            alignment,
        )

        # Local Resident and recurrent budgets apply even if only one Indexer page fits.
        can_pack = source_group.block_size == indexer_group.block_size and _can_pack_indexer(
            vllm_config, indexer_group, recurrent_buckets
        )
        resident_cls = _LocalResidentGroup if can_pack else KVCacheGroup
        state_cls: type[KVCacheGroup] = KVCacheGroup
        scoring_config = vllm_config
        if can_pack and vllm_config.cache_config.enable_prefix_caching:
            state_cls = _HiSparseMambaGroup
            scoring_config = _with_native_block_size(vllm_config, indexer_group.block_size)

        def make_candidate_groups(block_stride: int):
            packed_pages = _repack_hisparse_page_groups(page_runs, page_entries, block_stride, resident_cls)
            return [source_group, indexer_group, *packed_pages, *make_recurrent_groups(block_stride, state_cls)]

        scoring_builder = builder or kv_cache_planning.DefaultKVCacheConfigBuilder()
        # Core scores actual device memory use. Sorting prefers the smaller
        # candidate stride when two layouts have the same score.
        groups = min(
            (make_candidate_groups(stride) for stride in sorted(candidate_strides)),
            key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(
                scoring_builder, scoring_config, groups
            ),
        )
        if not can_pack:
            return groups

        # Fill only the slack in the selected device stride. Widening it
        # can increase recurrent padding and force an early Hot allocation.
        stride = kv_cache_planning._pool_bytes_per_block_from_builder(scoring_builder, scoring_config, groups)
        spec = next(iter(indexer_specs))
        alignment = spec.get_block_stride_alignment()
        # Each native page must start at an aligned offset within the slab.
        pages = next(n for n in range(stride // indexer_group.page_size_bytes, 0, -1) if stride % (n * alignment) == 0)
        if pages > 1:
            # An APC hit must leave room for the other device groups in the selected layout.
            other_blocks = sum(g.max_allocated_blocks_per_request(scoring_config) for g in groups[2:])
            groups[1] = _pack_indexer_group(indexer_group, pages, other_blocks)
        elif spec.block_table_block_size not in (None, indexer_group.block_size):
            # Hybrid resizing can leave the old table span on a single native page too.
            native = replace(spec, block_table_block_size=indexer_group.block_size)
            groups[1] = replace(indexer_group, kv_cache_specs=dict.fromkeys(indexer_group.layer_names, native))
        return groups


class PooledSFAHiSparseLayout(HiSparseLayout):
    """Pack compact recurrent groups, fill pooled Indexer pages like Core, and
    align recurrent blocks to the Indexer page for fine-grained prefix hits."""

    _align_c8_to_qsfa_tile = True
    _strip_mamba_padding = True

    @classmethod
    def matches(cls, specs: Collection[KVCacheSpec]) -> bool:
        return any(is_pooled_hisparse_indexer(spec) for spec in specs)

    def make_groups(
        self,
        vllm_config: VllmConfig,
        layers: dict[str, KVCacheLayerConfig],
        *,
        builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    ) -> list[KVCacheGroup]:
        del builder
        sparse_layers = get_hisparse_layers(layers)
        host_specs, indexer_specs = _partition_hisparse_specs({name: lc.spec for name, lc in sparse_layers.items()})
        if not all(
            is_pooled_hisparse_indexer(spec)
            and spec.tokens_per_state == 4
            and spec.scale_dim == 1
            and (spec.dtype, spec.scale_dtype) in ((torch.float8_e4m3fn, torch.float32), (torch.int8, torch.float16))
            for spec in indexer_specs.values()
        ):
            raise ValueError("Pooled HiSparse requires FP8/FP32 or INT8/FP16 pooled indexer scales.")

        # Pack recurrent (KDA) layers to fill the device block floor already set
        # by sparse Host pages and other non-Mamba groups without inflating the
        # shared pool stride. Small per-layer states (e.g. A3 TP16 BF16 SSM) pack
        # multiple layers per group, while larger states (A5 TP8 or TP1 pure DP)
        # stay at 1 layer/group to avoid bloating Resident/Hot and KPool blocks.
        other_layers = {
            name: lc
            for name, lc in layers.items()
            if name not in sparse_layers and not isinstance(lc.spec, HiSparsePageSpec)
        }
        mamba_layers = {name: lc for name, lc in other_layers.items() if isinstance(lc.spec, MambaSpec)}
        non_mamba_other = {name: lc for name, lc in other_layers.items() if name not in mamba_layers}

        regular_groups: list[KVCacheGroup] = (
            kv_cache_planning.get_kv_cache_groups(vllm_config, non_mamba_other) if non_mamba_other else []
        )
        host_page_bytes = sum(spec.page_size_bytes for spec in host_specs.values())
        target_bytes = max(host_page_bytes, max((g.page_size_bytes for g in regular_groups), default=0))
        for bucket in kv_cache_planning._bucket_layers(mamba_layers):
            names = list(bucket)
            layer_bytes = next(iter(bucket.values())).spec.page_size_bytes
            for chunk in _split_recurrent_bucket(names, layer_bytes, target_bytes):
                regular_groups.append(KVCacheGroup.from_layers({name: bucket[name] for name in chunk}))

        block_bytes = max(target_bytes, max((g.page_size_bytes for g in regular_groups), default=0))
        groups = _fill_hisparse_groups(
            vllm_config,
            sparse_layers,
            regular_groups,
            block_bytes,
            spread_indexer_pages=False,
        )

        # Bound pooled Indexer pages to CANN PoolKeyIndexer's 2048-row ceiling.
        (indexer_group,) = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
        sample_base = next(iter(indexer_specs.values()))
        max_tokens = (
            CANN_KPOOL_MAX_POOLED_ROWS * sample_base.tokens_per_state // sample_base.block_size
        ) * sample_base.block_size
        indexer_block_size = min(indexer_group.block_size, max_tokens)

        result: list[KVCacheGroup] = []
        for group in groups:
            if group.role is KVCacheGroupRole.HISPARSE_INDEXER and group.block_size > indexer_block_size:
                pages = {
                    name: indexer_specs[name].copy_with_new_block_size(indexer_block_size) for name in group.layer_names
                }
                group = replace(group, kv_cache_specs=pages, block_size=indexer_block_size)
            elif (
                vllm_config.cache_config.enable_prefix_caching
                and group.layer_names[0] in mamba_layers
                and group.block_size < indexer_block_size
                and indexer_block_size % group.block_size == 0
            ):
                pages = {
                    name: spec.copy_with_new_block_size(indexer_block_size)
                    for name, spec in group.kv_cache_specs.items()
                }
                group = replace(group, kv_cache_specs=pages, block_size=indexer_block_size)
            result.append(group)
        return result


def get_hisparse_layout(specs: Collection[KVCacheSpec]) -> HiSparseLayout:
    for layout_cls in (PooledSFAHiSparseLayout, HybridSFAHiSparseLayout):
        if layout_cls.matches(specs):
            return layout_cls()
    return HiSparseLayout()


class _PageUnit(NamedTuple):
    layer_names: list[str]
    size_bytes: int


def _get_hisparse_page_runs(source_group, page_entries) -> list[list[_PageUnit]]:
    """Keep each Indexer leader and its followers in one indivisible unit.

    A run contains adjacent units whose leader entries match for both
    Resident and Hot. Unit sizes come from the corresponding Source pages.
    """
    source_specs = source_group.kv_cache_specs
    index_groups: list[list[str]] = []
    for name, spec in source_specs.items():
        if not index_groups or spec.is_index_group_leader:
            index_groups.append([])
        index_groups[-1].append(name)

    def page_compatibility_key(layer_names: list[str]):
        return tuple(page_entries[layer_names[0] + suffix] for suffix in _HISPARSE_PAGE_SUFFIXES)

    return [
        [_PageUnit(names, sum(source_specs[name].page_size_bytes for name in names)) for names in run]
        for _, run in groupby(index_groups, key=page_compatibility_key)
    ]


def _iter_contiguous_group_sizes(unit_sizes: Sequence[int]) -> Iterator[int]:
    """Yield the byte thresholds for packing consecutive units in one group."""
    first_size = unit_sizes[0]
    if all(size == first_size for size in unit_sizes):
        yield from range(first_size, first_size * (len(unit_sizes) + 1), first_size)
        return

    for start in range(len(unit_sizes)):
        group_bytes = 0
        for end in range(start, len(unit_sizes)):
            group_bytes += unit_sizes[end]
            yield group_bytes


def _get_candidate_block_strides(
    indexer_bytes: int,
    page_runs: list[list[_PageUnit]],
    recurrent_page_counts: list[tuple[int, int]],
    alignment: int,
) -> set[int]:
    """Find aligned strides where a new group size becomes possible."""
    run_sizes = [[unit.size_bytes for unit in run] for run in page_runs]
    min_stride = round_up(
        max(
            indexer_bytes,
            max(max(sizes) for sizes in run_sizes),
            max(page_bytes for page_bytes, _ in recurrent_page_counts),
        ),
        alignment,
    )
    candidates = {min_stride}
    for page_bytes, num_layers in recurrent_page_counts:
        for count in range(min_stride // page_bytes + 1, num_layers + 1):
            candidates.add(round_up(page_bytes * count, alignment))
    for sizes in run_sizes:
        candidates.update(
            round_up(group_bytes, alignment)
            for group_bytes in _iter_contiguous_group_sizes(sizes)
            if group_bytes > min_stride
        )
    return candidates


class _LocalResidentGroup(KVCacheGroup):
    """Include pinned pages that overlap the next chunk in the device budget."""

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        # TODO: Drop this override when Core sizes the in-flight window
        # with the tail kept by HiSparseCoordinator._iter_releasable_pages.
        window = super().max_allocated_blocks_per_request(vllm_config)
        return min(window + ACTIVE_TAIL_PAGES, cdiv(vllm_config.model_config.max_model_len, self.block_size))


def _repack_hisparse_page_groups(
    page_runs: list[list[_PageUnit]], page_entries, block_stride: int, resident_group: type[KVCacheGroup] = KVCacheGroup
):
    """Build Resident and Hot groups from the same partitions."""
    partitions: list[list[str]] = []
    for run in page_runs:
        partition: list[str] = []
        used_bytes = 0
        for unit in run:
            if used_bytes + unit.size_bytes > block_stride:
                partitions.append(partition)
                partition = []
                used_bytes = 0
            partition.extend(unit.layer_names)
            used_bytes += unit.size_bytes
        partitions.append(partition)

    groups = []
    for suffix in _HISPARSE_PAGE_SUFFIXES:
        group_cls = resident_group if suffix == HISPARSE_DEVICE_SUFFIX else KVCacheGroup
        for partition in partitions:
            group_entries = {name + suffix: page_entries[name + suffix] for name in partition}
            groups.append(group_cls.from_layers(group_entries, enable_kv_transfer=False))
    return groups


def _with_native_block_size(vllm_config: VllmConfig, block_size: int) -> VllmConfig:
    # TODO: Drop this workaround when Core sizes the decode hold from the
    # scheduler block (vllm#70838). The global size may still be the
    # pre-HiSparse hybrid block even after all groups use native pages.
    if vllm_config.cache_config.block_size == block_size:
        return vllm_config
    config = copy(vllm_config)
    config.cache_config = copy(vllm_config.cache_config)
    config.cache_config.block_size = block_size
    return config


class _HiSparseMambaGroup(KVCacheGroup):
    """All local groups use the native page for checkpoint alignment."""

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        # Core can also score the selected groups with the original config.
        return super().max_allocated_blocks_per_request(_with_native_block_size(vllm_config, self.block_size))


def _can_pack_indexer(
    vllm_config: VllmConfig, group: KVCacheGroup, recurrent_buckets: Collection[tuple[int, KVCacheLayerConfig]]
) -> bool:
    transfer = vllm_config.kv_transfer_config
    cache = vllm_config.cache_config
    # TODO: Keep Indexer pages local until transfer supports blocks_per_slab.
    # Core currently budgets offload for a whole slab per logical page.
    if transfer is not None and transfer.connector_names() != ["HiSparseConnector"]:
        return False
    # _HiSparseMambaGroup budgets checkpoints on the native page boundary.
    if cache.enable_prefix_caching and any(
        entry.manager_cls is not MambaManager or entry.spec.block_size != group.block_size
        for _, entry in recurrent_buckets
    ):
        return False
    # Replacing a FullAttentionManager subclass would discard its policy.
    # _split_indexer_pages creates BLHNC views using the first layer's C8 spec.
    specs = iter(group.kv_cache_specs.values())
    spec = next(specs)
    return (
        group.manager_cls is FullAttentionManager
        and cache.get_resolved_kv_cache_layout() == KVCacheLayout.BLHNC
        and isinstance(spec, AscendSFAIndexerCacheSpec)
        and spec.cache_sparse_li_c8
        and spec.indexer_cp_size == 1
        and spec.tokens_per_state == 1
        and all(other == spec for other in specs)
    )


def _pack_indexer_group(group: KVCacheGroup, pages: int, other_blocks: int) -> PackedIndexerGroup:
    """Keep native table entries even if hybrid alignment previously enlarged the block."""
    spec = next(iter(group.kv_cache_specs.values()))
    assert isinstance(spec, AscendSFAIndexerCacheSpec)
    # mypy --follow-imports skip cannot see the inherited stride field.
    packed = replace(  # type: ignore[call-arg]
        spec,
        block_table_block_size=group.block_size,
        block_stride_alignment=spec.get_block_stride_alignment() * pages,
    )
    return PackedIndexerGroup(
        kv_cache_specs=dict.fromkeys(group.layer_names, packed),
        manager_config=IndexerManager.config(blocks_per_slab=pages, other_blocks=other_blocks),
        block_size=group.block_size,
        dcp_sharded=group.dcp_sharded,
        enable_kv_transfer=group.enable_kv_transfer,
        role=group.role,
    )
