# SPDX-License-Identifier: Apache-2.0
"""Run QSA over KV pages managed by the HiSparse connector."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparsePrefillStagingPlan
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparsePrefillMetadata,
    build_hisparse_prefill_staging_plan,
    finish_hisparse_kv_update,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.backend import packed_cache_row_capacity
from vllm_ascend.ops.triton.qwen4_exp.qsa import try_expand_qsa_decode_indices
from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices

from .c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
from .hisparse_c8 import (
    _fused_c8_decode_enabled,
    attend_resolved_qsa_c8,
    attend_staged_qsa_c8,
    pack_qsa_c8_rows,
    try_store_qsa_c8_hisparse_rows,
)
from .lightning_indexer import QSAIndexerMetadataProtocol
from .qsa import AscendQSABackend, AscendQSAMetadataBuilder, AscendQwen4ExpQSAAttention, _store_qsa_cache_rows


def _uniform_decode_query_len(
    query_start_loc_cpu: torch.Tensor | None,
    num_decodes: int,
    num_decode_tokens: int,
) -> int:
    """Return the shared decode query length when all decode requests have uniform q_len >= 2."""
    if num_decodes < 2 or num_decode_tokens <= num_decodes or num_decode_tokens % num_decodes != 0:
        return 1
    q_len = num_decode_tokens // num_decodes
    if query_start_loc_cpu is None or query_start_loc_cpu.numel() < num_decodes + 1:
        return 1
    starts = query_start_loc_cpu[: num_decodes + 1].tolist()
    if starts[0] != 0 or starts[-1] != num_decode_tokens:
        return 1
    if all(end - start == q_len for start, end in zip(starts, starts[1:])):
        return q_len
    return 1


# Bound temporary staged KV / unpacked K,V memory when many long prefix-hit
# requests share a single prefill step.
_MAX_STAGED_PREFILL_BLOCKS = 2048
# Keep small prefills on the direct single-stage path without pruning overhead.
_SPARSE_PRUNE_PREFILL_MIN_BLOCKS = 512


def _plan_prefill_request_chunks(
    lengths_cpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor | None,
    num_decodes: int,
    num_reqs: int,
    num_decode_tokens: int,
    block_size: int,
    max_blocks: int = _MAX_STAGED_PREFILL_BLOCKS,
) -> tuple[tuple[int, int, int, int], ...]:
    """Partition prefill requests into bounded-block chunks on CPU."""
    num_prefills = num_reqs - num_decodes
    if num_prefills <= 0 or query_start_loc_cpu is None or query_start_loc_cpu.numel() < num_reqs + 1:
        return ()
    starts = query_start_loc_cpu[num_decodes : num_reqs + 1].tolist()
    prefill_lengths = lengths_cpu[num_decodes:num_reqs].tolist()
    chunks: list[tuple[int, int, int, int]] = []
    chunk_req_start = 0
    chunk_blocks = 0
    for req_idx, seq_len in enumerate(prefill_lengths):
        req_blocks = max((int(seq_len) + block_size - 1) // block_size, 1)
        if req_idx > chunk_req_start and chunk_blocks + req_blocks > max_blocks:
            chunks.append(
                (
                    chunk_req_start,
                    req_idx,
                    int(starts[chunk_req_start]) - num_decode_tokens,
                    int(starts[req_idx]) - num_decode_tokens,
                )
            )
            chunk_req_start = req_idx
            chunk_blocks = 0
        chunk_blocks += req_blocks
    chunks.append(
        (
            chunk_req_start,
            num_prefills,
            int(starts[chunk_req_start]) - num_decode_tokens,
            int(starts[num_prefills]) - num_decode_tokens,
        )
    )
    return tuple(chunks)


def _gather_chunk_table_blocks(
    chunk_table: torch.Tensor,
    req_ids: torch.Tensor,
    logical_cols: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    num_reqs, num_cols = chunk_table.shape
    safe_req = req_ids.to(torch.int64).clamp(0, num_reqs - 1)
    safe_col = logical_cols.to(torch.int64).clamp(0, num_cols - 1)
    flat_idx = safe_req * num_cols + safe_col
    gathered = chunk_table.reshape(-1).index_select(0, flat_idx.reshape(-1))
    return torch.where(valid_mask.reshape(-1), gathered, gathered.new_zeros(()))


def _build_sparse_prefill_staging_plan(
    plan: HiSparsePrefillStagingPlan,
    req_start: int,
    req_end: int,
    compact_chunk: torch.Tensor,
    requests_chunk: torch.Tensor,
    positions_chunk: torch.Tensor,
    lengths_chunk: torch.Tensor,
) -> tuple[HiSparsePrefillStagingPlan, torch.Tensor]:
    """Prune a prefill staging plan to only blocks referenced by this query chunk."""
    block_size = plan.block_size
    total_blocks = plan.row_ids.shape[1] // block_size
    chunk_table = plan.block_table[req_start:req_end].contiguous()
    num_reqs, num_cols = chunk_table.shape
    device = chunk_table.device
    if total_blocks <= 1 or num_reqs == 0 or num_cols == 0:
        return plan, chunk_table

    # When queries are dense relative to the chunk's logical pages (e.g. an
    # 8192-token Turn-1 chunked prefill), almost every block in chunk_table is
    # touched; skip scanning millions of compact indices and keep chunk_table.
    if compact_chunk.shape[0] * 4 >= chunk_table.numel():
        candidate_blocks = torch.cat((chunk_table.new_zeros((1,)), chunk_table.reshape(-1)))
    else:
        groups_per_block = block_size // GBSA_COMPRESS_RATIO
        groups = compact_chunk[:, :-GBSA_RESIDUAL_TOKENS]
        tails = compact_chunk[:, -GBSA_RESIDUAL_TOKENS:]
        group_cols = groups.div(groups_per_block, rounding_mode="floor")
        tail_cols = tails.div(block_size, rounding_mode="floor")
        pos_cols = positions_chunk.div(block_size, rounding_mode="floor").unsqueeze(1)

        valid_groups = (groups >= 0) & (group_cols < num_cols)
        valid_tails = (tails >= 0) & (tail_cols < num_cols)
        valid_pos = (positions_chunk >= 0).unsqueeze(1) & (pos_cols < num_cols)

        all_cols = torch.cat((group_cols, tail_cols, pos_cols), dim=1)
        all_valid = torch.cat((valid_groups, valid_tails, valid_pos), dim=1)
        req_expanded = requests_chunk.unsqueeze(1).expand_as(all_cols)
        token_blocks = _gather_chunk_table_blocks(chunk_table, req_expanded, all_cols, all_valid)

        last_cols = (lengths_chunk - 1).clamp_min(0).div(block_size, rounding_mode="floor")
        last_valid = (lengths_chunk > 0) & (last_cols < num_cols)
        req_range = torch.arange(num_reqs, device=device, dtype=torch.int32)
        end_blocks = _gather_chunk_table_blocks(chunk_table, req_range, last_cols, last_valid)

        candidate_blocks = torch.cat((chunk_table.new_zeros((1,)), token_blocks, end_blocks))
    candidate_blocks = candidate_blocks.clamp(0, total_blocks - 1).to(torch.int64)
    used_mask = torch.zeros(total_blocks, dtype=torch.bool, device=device)
    used_mask.index_fill_(0, candidate_blocks, True)
    used_blocks = torch.nonzero(used_mask, as_tuple=False).squeeze(-1)
    num_used = int(used_blocks.shape[0])
    if num_used == total_blocks:
        return plan, chunk_table

    remap = torch.zeros(total_blocks, dtype=torch.int32, device=device)
    remap.index_copy_(0, used_blocks, torch.arange(num_used, dtype=torch.int32, device=device))
    sub_table = remap.index_select(0, chunk_table.reshape(-1).to(torch.int64).clamp(0, total_blocks - 1)).view_as(
        chunk_table
    )

    sub_row_ids = plan.row_ids.view(total_blocks, block_size).index_select(0, used_blocks).reshape(1, -1).contiguous()
    sub_miss_mask = (
        plan.miss_mask.view(total_blocks, block_size).index_select(0, used_blocks).reshape(1, -1).contiguous()
    )
    sub_gpu_row_ids = (
        plan.gpu_row_ids.view(total_blocks, block_size).index_select(0, used_blocks).reshape(1, -1).contiguous()
        if plan.gpu_row_ids is not None
        else None
    )
    sub_dst_rows = torch.arange(num_used * block_size, dtype=torch.int32, device=device).view(1, -1)
    extra = {"first_request": plan.first_request} if hasattr(plan, "first_request") else {}
    sub_plan = HiSparsePrefillStagingPlan(
        block_table=sub_table,
        row_ids=sub_row_ids,
        dst_rows=sub_dst_rows,
        miss_mask=sub_miss_mask,
        block_size=block_size,
        gpu_row_ids=sub_gpu_row_ids,
        **extra,
    )
    return sub_plan, sub_table


@dataclass
class AscendQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: AscendHiSparsePrefillMetadata | None
    hisparse_for_capture: bool = False
    uniform_decode_q_len: int = 1
    prefill_req_chunks: tuple[tuple[int, int, int, int], ...] = ()


class AscendQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int
    supports_update_block_table = False
    supports_draft_decode_metadata_update = False

    def __init__(
        self, kv_cache_spec: AttentionSpec, layer_names: list[str], vllm_config: VllmConfig, device: torch.device
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            ),
            dtype=torch.int32,
            device=device,
        )

    prepare_step_metadata = AscendQSAMetadataBuilder.prepare_step_metadata

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> AscendQSAHiSparseMetadata:
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        metadata.hisparse_for_capture = True
        return metadata

    def build(
        self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata, fast_build: bool = False
    ) -> AscendQSAHiSparseMetadata:
        common = common_attn_metadata
        metadata = super().build(common_prefix_len, common, fast_build)
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common, self.reorder_batch_threshold
        )
        block_size = self.kv_cache_spec.block_size
        prefill = None
        prefill_req_chunks: tuple[tuple[int, int, int, int], ...] = ()
        if num_prefills:
            from vllm.v1.hisparse.runtime import hisparse_staging_block_capacity

            # The V2 metadata builder supplies a CPU upper bound for every batch.
            lengths = cast(torch.Tensor, common.seq_lens_cpu_upper_bound)
            prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    common.block_table_tensor[num_decodes:],
                    common.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(lengths[num_decodes:], block_size),
                    first_request=num_decodes,
                )
            )
            prefill_req_chunks = _plan_prefill_request_chunks(
                lengths,
                getattr(common, "query_start_loc_cpu", None),
                num_decodes,
                common.num_reqs,
                num_decode_tokens,
                block_size,
            )
        uniform_decode_q_len = _uniform_decode_query_len(
            getattr(common, "query_start_loc_cpu", None),
            num_decodes,
            num_decode_tokens,
        )
        return AscendQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            block_size=block_size,
            req_id_per_token=common.token_to_req_indices(self.token_to_req_buffer),
            query_start_loc=common.query_start_loc,
            prefill=prefill,
            uniform_decode_q_len=uniform_decode_q_len,
            prefill_req_chunks=prefill_req_chunks,
        )


class AscendQSAHiSparseBackend(AscendQSABackend):
    uses_qsa_page_major_kv_view = False

    @staticmethod
    def get_builder_cls() -> type[AscendQSAHiSparseMetadataBuilder]:
        return AscendQSAHiSparseMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # HiSparse moves complete token rows with K and V adjacent.
        return spec

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLNHC,)


def bind_qsa_hisparse_kv_caches(forward_context: dict[str, AttentionLayerBase], layer_names: Iterable[str]) -> None:
    """Expose each side cache's layer view without changing the connector's allocation."""
    for layer_name in layer_names:
        # Connector-only allocations have no layer. Use the views that already
        # carry the kernel block remapping for the layers that do exist.
        layer = forward_context.get(layer_name)
        kv_cache = getattr(layer, "kv_cache", None)
        if not isinstance(kv_cache, torch.Tensor):
            continue
        if isinstance(layer, MambaBase) or (
            isinstance(layer, AscendQwen4ExpQSAAttention) and getattr(layer, "hisparse_cache", None) is None
        ):
            layer.bind_kv_cache(kv_cache)
        elif isinstance(layer, (qsa_indexer.QSARawKeyCache, qsa_indexer.QSACompressedKeyCache)):
            if kv_cache.ndim == 4 and kv_cache.shape[1] == 1:
                layer.bind_kv_cache(kv_cache)


_ARCH22_RESOLVER_ALIGN = 512
_ARCH22_MAX_HOT_SLOTS = 32766
_ARCH22_UB_BUDGET_BYTES = 196608 - 16 * 1024


def _arch22_resolver_scratch_fits(hot: int, max_union_rows: int) -> bool:
    """Mirror resolver_arch22_scratch_bytes(hot, max_union_rows + 1) <= ub_budget."""
    hash_size = max_union_rows + 1
    keys_bytes = ((hash_size * 4 + 31) // 32) * 32
    resident_cols = min(hash_size, 2048)
    slots_bytes = hash_size * 2
    resident_bytes = resident_cols * 4 if hot >= 3072 else 0
    values_bytes = ((max(slots_bytes, resident_bytes) + 31) // 32) * 32
    order_words = ((hot + 15) // 16) * 8 + 10 * 256
    order_bytes = order_words * 4
    total = keys_bytes + values_bytes + order_bytes + 2 * 256 * 4 + 512
    return total <= _ARCH22_UB_BUDGET_BYTES


def _qsa_hisparse_resolver_width(raw_width: int, config: VllmConfig) -> int:
    """Pad arch22 resolver width to 512 so AscendC uses the vectorized/cooperative path."""
    if raw_width <= 0 or raw_width % _ARCH22_RESOLVER_ALIGN == 0:
        return raw_width
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        return raw_width
    hisparse_cfg = getattr(getattr(config, "attention_config", None), "hisparse_config", None)
    if hisparse_cfg is None:
        return raw_width
    aligned = ((raw_width + _ARCH22_RESOLVER_ALIGN - 1) // _ARCH22_RESOLVER_ALIGN) * _ARCH22_RESOLVER_ALIGN
    spec_cfg = getattr(config, "speculative_config", None)
    num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) if spec_cfg is not None else 0
    extra_draft_slots = int(getattr(spec_cfg, "max_num_new_slots_for_drafting", 0) or 0) if spec_cfg is not None else 0
    max_query_len = max(1, 1 + num_spec + extra_draft_slots)
    max_union = max_query_len * aligned
    configured_size = getattr(hisparse_cfg, "device_buffer_size", None)
    hot = (max_query_len + 1) * aligned if configured_size is None else int(configured_size)
    if (
        hot < max_union
        or hot > _ARCH22_MAX_HOT_SLOTS
        or hot % _ARCH22_RESOLVER_ALIGN != 0
        or not _arch22_resolver_scratch_fits(hot, max_union)
    ):
        return raw_width
    return aligned


def init_qsa_hisparse(layer: AscendQwen4ExpQSAAttention, config: VllmConfig) -> None:
    kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
    if kv_format is QSAKVCacheFormat.BF16:
        if layer.kv_cache_torch_dtype != torch.bfloat16:
            raise NotImplementedError("Unquantized QSA HiSparse requires BF16 KV")
        row_width = layer.num_kv_heads * 2 * layer.head_dim
        cache_dtype = layer.kv_cache_dtype
    else:
        # Use the normal byte-copy resolver ABI and bypass the MLA-specific C8
        # runtime layout. These BF16 words are storage, never attention values.
        row_width = qsa_c8_row_width(kv_format, layer.num_kv_heads, layer.head_dim) // 2
        cache_dtype = "bfloat16"
    rows = get_sparse_mla_index_group_max_rows(config)
    selection_width = layer.indexer.token_topk + GBSA_RESIDUAL_TOKENS
    # The resolver also needs a slot for each token in the partial group.
    # Pad trailing columns to a multiple of 512 with -1 on arch22 so the
    # AscendC resolver dispatches its multi-core vectorized fast path.
    resolver_width = _qsa_hisparse_resolver_width(selection_width, config)
    scratch = layer.topk_indices_buffer.new_full((rows, resolver_width), -1)
    layer.index_group, _ = SparseMLAIndexGroupBuilder(scratch, rows).register_layer(
        True, config, row_width=row_width, kv_cache_dtype=cache_dtype
    )
    layer._hisparse_selection_width = selection_width
    layer.indexer.hisparse_enabled = True
    layer.hisparse_cache = layer.index_group.cache(0)
    if kv_format is QSAKVCacheFormat.BF16:
        layer.hisparse_cache.runtime._ascend_compact_attention_rows = True
    model_config = getattr(config, "model_config", None)
    parallel_config = getattr(config, "parallel_config", None)
    layer._hisparse_triton_decode_indices = (
        kv_format is not QSAKVCacheFormat.BF16
        and bool(getattr(model_config, "enforce_eager", False))
        and getattr(config, "speculative_config", None) is None
        and getattr(parallel_config, "prefill_context_parallel_size", 1) == 1
        and (get_ascend_device_type(), kv_format)
        in (
            (AscendDeviceType.A3, QSAKVCacheFormat.INT8_C8),
            (AscendDeviceType.A5, QSAKVCacheFormat.MXFP8_C8),
        )
    )
    if (
        layer._hisparse_triton_decode_indices
        and kv_format is QSAKVCacheFormat.INT8_C8
        and get_ascend_device_type() == AscendDeviceType.A3
    ):
        cache = layer.hisparse_cache
        # Core publishes these live flags before the connector invalidates slots.
        cache.runtime._ascend_qsa_eager_slot_invalidation = lambda: cache.decode_batch and not cache.dummy_batch
    layer.attn_backend = AscendQSAHiSparseBackend


def _expand_decode_indices(compact: torch.Tensor) -> torch.Tensor:
    groups = compact[:, :-GBSA_RESIDUAL_TOKENS].unsqueeze(-1)
    offsets = torch.arange(GBSA_COMPRESS_RATIO, device=compact.device, dtype=compact.dtype)
    tokens = groups * GBSA_COMPRESS_RATIO + offsets
    tokens.masked_fill_(groups < 0, -1)
    return torch.cat((tokens.flatten(1), compact[:, -GBSA_RESIDUAL_TOKENS:]), dim=1)


def _attend_resolved_rows(
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    num_kv_heads: int,
    output: torch.Tensor,
) -> None:
    """Attend to in-bounds rows compacted by the resolver, followed by -1 padding."""
    num_queries, _, dim = query.shape
    num_rows = packed_cache_row_capacity(packed)
    fallback = physical[:, :1]
    empty = fallback < 0

    gathered = None
    if num_kv_heads == 1 and dim == 256 and packed.device.type == "npu" and _fused_c8_decode_enabled():
        from vllm_ascend.ops.triton.qwen4_exp.c8_hisparse import try_gather_bf16_qsa_hisparse_rows

        gathered = try_gather_bf16_qsa_hisparse_rows(packed, physical, num_rows, dim)

    if gathered is not None:
        key, value, atten_mask = gathered
    else:
        rows = packed.as_strided((num_rows, num_kv_heads, 2 * dim), (packed.stride(1), 2 * dim, 1))
        invalid = physical < 0
        # Keep masked lanes away from unmapped storage, which may contain NaNs.
        source_indices = torch.where(invalid, fallback.clamp_min(0), physical)
        selected = rows.index_select(0, source_indices.long().flatten())
        key, value = selected.view(num_queries, -1, num_kv_heads, 2 * dim).transpose(1, 2).split(dim, dim=-1)
        key = key.contiguous()
        value = value.contiguous()
        atten_mask = invalid[:, None, None, :]

    result, _ = torch_npu.npu_fused_infer_attention_score(
        query.unsqueeze(2).contiguous(),
        key,
        value,
        num_heads=query.shape[1],
        num_key_value_heads=key.shape[1],
        input_layout="BNSD",
        scale=query.shape[-1] ** -0.5,
        atten_mask=atten_mask,
    )
    output.copy_(result.squeeze(2)).masked_fill_(empty[:, :, None], 0)


def run_qsa_hisparse(
    layer: AscendQwen4ExpQSAAttention,
    metadata: AscendQSAHiSparseMetadata,
    indexer_metadata: QSAIndexerMetadataProtocol,
    selected: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    group = layer.index_group
    cache = cast(HiSparseCacheHandle, layer.hisparse_cache)
    num_tokens = metadata.num_actual_tokens
    kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
    c8 = kv_format is not QSAKVCacheFormat.BF16
    group.prepare_for_batch(0, metadata)
    resident, slots, num_written = cache.write_target(num_tokens, metadata.slot_mapping.shape[0])
    if num_written > 0:
        key_rows, value_rows = key[:num_written], value[:num_written]
        if c8:
            if not try_store_qsa_c8_hisparse_rows(layer, resident, slots, key_rows, value_rows):
                packed = pack_qsa_c8_rows(layer, key_rows, value_rows)
                _store_qsa_cache_rows(resident.view(torch.uint8).unsqueeze(2), slots, packed)
        else:
            packed = torch.cat((key_rows, value_rows), dim=-1).flatten(1)
            _store_qsa_cache_rows(resident.unsqueeze(2), slots, packed)
    finish_hisparse_kv_update(cache, metadata)

    group_topk = layer.indexer.token_topk // GBSA_COMPRESS_RATIO
    compact = selected[:num_tokens, : group_topk + GBSA_RESIDUAL_TOKENS]
    num_decode_tokens = metadata.num_decode_tokens
    if num_decode_tokens:
        decode = slice(num_decode_tokens)
        logical = group.logical_topk_indices[decode]
        selection_width = getattr(layer, "_hisparse_selection_width", layer.indexer.token_topk + GBSA_RESIDUAL_TOKENS)
        logical_active = logical if logical.shape[1] == selection_width else logical[:, :selection_width]
        decode_indices = compact[decode]
        if c8:
            use_triton_indices = (
                getattr(layer, "_hisparse_triton_decode_indices", False)
                and not getattr(metadata, "hisparse_for_capture", False)
                and num_decode_tokens
                == num_tokens
                == getattr(metadata, "num_input_tokens", num_tokens)
                == getattr(metadata, "num_decodes", 1)
            )
            if not use_triton_indices or not try_expand_qsa_decode_indices(
                decode_indices, logical_active, GBSA_COMPRESS_RATIO
            ):
                if (
                    not use_triton_indices
                    and compact.device.type == "npu"
                    and num_decode_tokens <= 16
                    and decode_indices.stride(1) == 1
                ):
                    expand_qsa_decode_indices(decode_indices, logical_active, GBSA_COMPRESS_RATIO)
                else:
                    logical_active.copy_(_expand_decode_indices(decode_indices))
        elif compact.device.type == "npu":
            expand_qsa_decode_indices(decode_indices, logical_active, GBSA_COMPRESS_RATIO)
        else:
            logical_active.copy_(_expand_decode_indices(decode_indices))
        group.set_logical_topk_ready(0)
        physical = cache.resolve_residency(
            metadata.req_id_per_token[decode],
            block_table=cache.host_block_table,
            logical_topk_indices=logical,
            block_size=metadata.block_size,
            num_valid_rows=metadata.query_start_loc[-1:],
        )
        if physical.shape[1] > selection_width:
            physical = physical[:, :selection_width]
        physical_cache = group.physical_kv_cache(0)
        decode_output = output[decode]
        if c8:
            shared_q_len = (
                1 if getattr(layer.indexer, "skip_topk", False) else getattr(metadata, "uniform_decode_q_len", 1)
            )
            decode_positions = (
                indexer_metadata.logical_positions[decode]
                if indexer_metadata is not None and getattr(indexer_metadata, "logical_positions", None) is not None
                else None
            )
            lengths = attend_resolved_qsa_c8(
                layer,
                query[decode],
                physical_cache,
                physical,
                decode_output,
                allow_fused_gather=(kv_format is QSAKVCacheFormat.INT8_C8),
                compact=decode_indices,
                logical_positions=decode_positions,
                uniform_decode_q_len=shared_q_len,
            )
            decode_output.masked_fill_(lengths[:, None, None] == 0, 0)
        else:
            _attend_resolved_rows(query[decode], physical_cache, physical, layer.num_kv_heads, decode_output)
    if num_decode_tokens == num_tokens:
        return

    prefill = slice(num_decode_tokens, num_tokens)
    num_prefill_tokens = num_tokens - num_decode_tokens
    # Split the registered Host tensor's row axis without copying its storage.
    host = cache.runtime.host_cache.unflatten(0, (-1, metadata.block_size))
    positions = indexer_metadata.logical_positions[prefill]
    lengths = indexer_metadata.seq_lens[metadata.num_decodes : metadata.num_reqs]
    compact_prefill = compact[prefill]
    query_prefill = query[prefill]
    output_prefill = output[prefill]

    prefill_meta = getattr(metadata, "prefill", None)
    plan = getattr(prefill_meta, "host_staging_plan", None)
    num_plan_blocks = plan.row_ids.shape[1] // plan.block_size if plan is not None else 0
    chunks = getattr(metadata, "prefill_req_chunks", ())
    needs_chunking = len(chunks) > 1 or num_plan_blocks > _MAX_STAGED_PREFILL_BLOCKS
    needs_sparse_prune = num_plan_blocks > _SPARSE_PRUNE_PREFILL_MIN_BLOCKS and num_prefill_tokens * 4 < num_plan_blocks
    if plan is not None and (needs_chunking or needs_sparse_prune):
        resident_cache = None
        if cache.view is not None and cache.block_table is not None:
            cache.ensure_prefill_gpu_sources(plan, metadata.num_decodes)
            resident_cache = cache.view.cache
        requests = metadata.req_id_per_token[num_decode_tokens:num_tokens]
        if metadata.num_decodes > 0:
            requests = requests - metadata.num_decodes
        chunks = chunks or ((0, metadata.num_reqs - metadata.num_decodes, 0, num_prefill_tokens),)
        for req_start, req_end, tok_start, tok_end in chunks:
            tok_start = min(tok_start, num_prefill_tokens)
            tok_end = min(tok_end, num_prefill_tokens)
            if tok_start >= tok_end or req_start >= req_end:
                continue
            tok_slice = slice(tok_start, tok_end)
            req_chunk = requests[tok_slice]
            if req_start > 0:
                req_chunk = req_chunk - req_start
            compact_chunk = compact_prefill[tok_slice]
            pos_chunk = positions[tok_slice]
            len_chunk = lengths[req_start:req_end]
            sub_plan, sub_table = _build_sparse_prefill_staging_plan(
                plan, req_start, req_end, compact_chunk, req_chunk, pos_chunk, len_chunk
            )
            staged = cache.runtime.gather_prefill_cache(host, sub_plan, resident_cache=resident_cache)
            if c8:
                attend_staged_qsa_c8(
                    layer,
                    query_prefill[tok_slice],
                    staged,
                    compact_chunk,
                    sub_table,
                    req_chunk,
                    pos_chunk,
                    len_chunk,
                    output_prefill[tok_slice],
                )
                del staged, sub_plan, sub_table
            else:
                keys, values = staged.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim)).split(
                    layer.head_dim, dim=-1
                )
                keys = keys.contiguous()
                values = values.contiguous()
                del staged, sub_plan
                # Staging has already remapped the pages, including long prefill chunks.
                qsa_gbsa_attention(
                    query_prefill[tok_slice],
                    keys,
                    values,
                    compact_chunk,
                    sub_table,
                    req_chunk,
                    pos_chunk,
                    len_chunk,
                    output_prefill[tok_slice],
                )
                del keys, values, sub_table
        return

    staged, table, requests = group.stage_prefill_rows(0, host, metadata)
    requests = requests[:num_prefill_tokens]
    if c8:
        attend_staged_qsa_c8(
            layer, query_prefill, staged, compact_prefill, table, requests, positions, lengths, output_prefill
        )
        return
    keys, values = staged.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim)).split(layer.head_dim, dim=-1)
    keys = keys.contiguous()
    values = values.contiguous()
    del staged
    # Staging has already remapped the pages, including long prefill chunks.
    qsa_gbsa_attention(
        query_prefill,
        keys,
        values,
        compact_prefill,
        table,
        requests,
        positions,
        lengths,
        output_prefill,
    )
