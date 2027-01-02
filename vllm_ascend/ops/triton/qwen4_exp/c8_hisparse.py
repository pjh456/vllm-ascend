# SPDX-License-Identifier: Apache-2.0
"""Selected-row gather and eager Decode layout for QSA INT8 C8 HiSparse."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    QSAKVCacheFormat,
    qsa_c8_row_width,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_INT8_C8_DECODE_GROUPS = 512
_INT8_C8_LAYOUT_TILE_GROUPS = 128
# Below 2^22 pages, fp32 reciprocal division has |q_approx - q_exact| <= 1 for
# every valid physical ID (page_stride >= 128), so one correction step is exact.
_FAST_RECIP_MAX_PAGES = 1 << 22


@triton.jit(do_not_specialize=["num_queries", "source_rows"])
def _gather_qsa_int8_c8_pages_kernel(
    source_i32_ptr,
    row_ids_ptr,
    keys_i32_ptr,
    values_i32_ptr,
    key_scale_bits_ptr,
    num_queries,
    source_rows,
    source_page_stride_i32,
    row_ids_stride,
    SOURCE_PAGE_SIZE: tl.constexpr,
    SELECTED_ROWS: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    HEAD_DIM_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    query = row // PADDED_ROWS
    lane = row % PADDED_ROWS
    src = tl.load(row_ids_ptr + query * row_ids_stride + lane, (query < num_queries) & (lane < SELECTED_ROWS), -1)
    # Match the ordinary gather's padding convention. GBSA masks those rows.
    src = tl.maximum(src, 0).to(tl.int64)
    src_offset = src // SOURCE_PAGE_SIZE * source_page_stride_i32 + src % SOURCE_PAGE_SIZE * ROW_I32
    valid = (query < num_queries) & (src < source_rows)
    scale_bits = tl.load(source_i32_ptr + src_offset + 2 * HEAD_DIM_I32, valid, 0)
    tl.store(key_scale_bits_ptr + row, scale_bits, valid)

    dim = tl.arange(0, HEAD_DIM_I32)
    src_kv = src_offset[:, None] + dim[None, :]
    dst_kv = row.to(tl.int64)[:, None] * HEAD_DIM_I32 + dim[None, :]
    key = tl.load(source_i32_ptr + src_kv, valid[:, None], 0)
    tl.store(keys_i32_ptr + dst_kv, key, valid[:, None])
    value = tl.load(source_i32_ptr + src_kv + HEAD_DIM_I32, valid[:, None], 0)
    tl.store(values_i32_ptr + dst_kv, value, valid[:, None])


def supports_qsa_int8_c8_packed_pages(packed: torch.Tensor, head_dim: int) -> bool:
    """Check the opaque physical cache for the native single-head page gather."""
    if (
        not HAS_TRITON
        or packed.device.type != "npu"
        or head_dim != 256
        or packed.dtype not in (torch.bfloat16, torch.uint8)
        or packed.ndim != 3
        or packed.shape[1] != GBSA_PAGE_SIZE
        or packed.stride(-1) != 1
        or not packed.shape[0]
    ):
        return False
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, head_dim)
    element_size = packed.element_size()
    return (
        packed.shape[-1] * element_size == row_bytes
        and packed.stride(1) * element_size == row_bytes
        and packed.stride(0) * element_size % INT8_C8_SCALE_BYTES == 0
        and packed.storage_offset() * element_size % INT8_C8_SCALE_BYTES == 0
    )


def try_gather_qsa_int8_c8_pages(
    packed: torch.Tensor, row_ids: torch.Tensor, pages_per_query: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather virtual row IDs directly into single-head INT8 native GBSA pages."""
    page_size = GBSA_PAGE_SIZE
    if (
        not supports_qsa_int8_c8_packed_pages(packed, head_dim)
        or row_ids.device != packed.device
        or row_ids.dtype != torch.int32
        or row_ids.ndim != 2
        or row_ids.stride(1) != 1
        or not row_ids.shape[0]
        or not 0 < row_ids.shape[1] <= pages_per_query * page_size
    ):
        return None

    row_bytes = packed.shape[-1] * packed.element_size()
    page_stride = packed.stride(0) * packed.element_size()
    pages = row_ids.shape[0] * pages_per_query
    keys = packed.new_empty((pages, page_size, 1, head_dim), dtype=torch.int8)
    values = torch.empty_like(keys)
    scales = packed.new_empty((pages, 1, page_size), dtype=torch.float32)
    block_rows = 32
    _gather_qsa_int8_c8_pages_kernel[(triton.cdiv(pages * page_size, block_rows),)](
        packed.view(torch.int32),
        row_ids,
        keys.view(torch.int32),
        values.view(torch.int32),
        scales.view(torch.int32),
        row_ids.shape[0],
        packed.shape[0] * page_size,
        page_stride // INT8_C8_SCALE_BYTES,
        row_ids.stride(0),
        SOURCE_PAGE_SIZE=page_size,
        SELECTED_ROWS=row_ids.shape[1],
        PADDED_ROWS=pages_per_query * page_size,
        HEAD_DIM_I32=head_dim // INT8_C8_SCALE_BYTES,
        ROW_I32=row_bytes // INT8_C8_SCALE_BYTES,
        BLOCK_ROWS=block_rows,
        multibuffer=False,
    )
    return keys, values, scales


@triton.jit
def _qsa_c8_virtual_div(
    physical, source_pages, page_stride, inv_stride_f32, USE_F32_DIV: tl.constexpr, PAGE_SIZE: tl.constexpr
):
    safe = tl.maximum(physical, 0)
    if USE_F32_DIV:
        page = (safe.to(tl.float32) * inv_stride_f32).to(tl.int32)
        rem = safe - page * page_stride
        page = tl.where(rem >= page_stride, page + 1, tl.where(rem < 0, page - 1, page))
        rem = safe - page * page_stride
        page = tl.where(rem >= page_stride, page + 1, tl.where(rem < 0, page - 1, page))
        offset = safe - page * page_stride
    else:
        page = safe // page_stride
        offset = safe % page_stride
    ok = (physical >= 0) & (page < source_pages) & (offset < PAGE_SIZE)
    return page, offset, ok


@triton.jit
def _qsa_c8_virtual_row(
    physical, source_pages, page_stride, inv_stride_f32, USE_F32_DIV: tl.constexpr, PAGE_SIZE: tl.constexpr
):
    page, offset, ok = _qsa_c8_virtual_div(physical, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
    return tl.where(ok, page * PAGE_SIZE + offset, -1)


@triton.jit
def _qsa_c8_tail_row(offset, first, second, third, tail_count):
    value = tl.where(offset == 0, first, tl.where(offset == 1, second, third))
    return tl.where((offset >= 0) & (offset < tail_count), value, -1)


@triton.jit(do_not_specialize=["source_pages", "page_stride", "inv_stride_f32", "physical_stride"])
def _prepare_qsa_int8_c8_decode_layout_kernel(
    physical_ptr,
    virtual_ptr,
    compact_ptr,
    lengths_ptr,
    table_ptr,
    requests_ptr,
    positions_ptr,
    bounds_ptr,
    source_pages,
    page_stride,
    inv_stride_f32,
    physical_stride,
    USE_F32_DIV: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE_G: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PRIVATE_PAGES: tl.constexpr,
    TABLE_TILE: tl.constexpr,
):
    query = tl.program_id(0)
    tg = tl.arange(0, TILE_G)
    lane = tl.arange(0, GROUP_SIZE)
    group_width: tl.constexpr = GROUPS * GROUP_SIZE
    tail_width: tl.constexpr = GROUP_SIZE - 1
    logical_width: tl.constexpr = group_width + tail_width
    compact_width: tl.constexpr = GROUPS + tail_width
    row = physical_ptr + query * physical_stride
    virtual_row = virtual_ptr + query * logical_width
    compact_row = compact_ptr + query * compact_width
    tile_cols = tg[:, None] * GROUP_SIZE + lane[None, :]

    # Process 128-group tiles so full-valid tiles emit contiguous vector stores
    # (avoiding 2D indirect scatter stores on arch22) and fit comfortably in UB.
    out_pos = 0
    for g0 in range(0, GROUPS, TILE_G):
        source = tl.load(row + g0 * GROUP_SIZE + tile_cols)
        virtual = _qsa_c8_virtual_row(source, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
        valid_group = tl.min((virtual >= 0).to(tl.int32), 1)
        tile_valid = tl.sum(valid_group, 0)
        if tile_valid == TILE_G:
            tl.store(virtual_row + out_pos * GROUP_SIZE + tile_cols, virtual)
            tl.store(compact_row + out_pos + tg, out_pos + tg)
            out_pos += TILE_G
        elif tile_valid > 0:
            has_holes = tl.sum(((tg < tile_valid) & (valid_group == 0)).to(tl.int32), 0) > 0
            if not has_holes:
                tl.store(virtual_row + out_pos * GROUP_SIZE + tile_cols, virtual, mask=tg[:, None] < tile_valid)
                tl.store(compact_row + out_pos + tg, out_pos + tg, mask=tg < tile_valid)
            else:
                prefix = tl.cumsum(valid_group, 0)
                dest = out_pos + prefix - 1
                tl.store(
                    virtual_row + dest[:, None] * GROUP_SIZE + lane[None, :],
                    virtual,
                    mask=valid_group[:, None] != 0,
                )
                tl.store(compact_row + dest, dest, mask=valid_group != 0)
            out_pos += tile_valid

    group_count = out_pos
    t0 = _qsa_c8_virtual_row(
        tl.load(row + group_width), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    t1 = _qsa_c8_virtual_row(
        tl.load(row + group_width + 1), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    t2 = _qsa_c8_virtual_row(
        tl.load(row + group_width + 2), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    v0, v1, v2 = t0 >= 0, t1 >= 0, t2 >= 0
    tail_count = v0.to(tl.int32) + v1.to(tl.int32) + v2.to(tl.int32)
    first = tl.where(v0, t0, tl.where(v1, t1, t2))
    second = tl.where(v0 & v1, t1, t2)
    tail_start = group_count * GROUP_SIZE
    tail_values = _qsa_c8_tail_row(lane, first, second, t2, tail_count)

    # Fill invalid suffix [group_count .. GROUPS) in compact and virtual, and
    # attach residual tail tokens immediately after the last valid group.
    if group_count < GROUPS:
        neg_g = tl.full((TILE_G,), -1, dtype=tl.int32)
        neg_v = tl.full((TILE_G, GROUP_SIZE), -1, dtype=tl.int32)
        for g0 in range(0, GROUPS, TILE_G):
            if g0 + TILE_G > group_count:
                g_idx = g0 + tg
                inv_mask = g_idx >= group_count
                tl.store(compact_row + g_idx, neg_g, mask=inv_mask)
                tl.store(virtual_row + g0 * GROUP_SIZE + tile_cols, neg_v, mask=inv_mask[:, None])
        tl.store(virtual_row + tail_start + lane, tail_values, mask=lane < GROUP_SIZE)
        tl.store(virtual_row + group_width + lane, -1, mask=lane < tail_width)
    else:
        tl.store(virtual_row + group_width + lane, tail_values, mask=lane < tail_width)

    tl.store(compact_row + GROUPS + lane, tl.where(lane < tail_count, tail_start + lane, -1), mask=lane < tail_width)
    length = tail_start + tail_count
    tl.store(lengths_ptr + query, length)
    tl.store(positions_ptr + query, length - 1)
    tl.store(requests_ptr + query, query)
    tl.store(bounds_ptr + query, query.to(tl.int64))
    if query == 0:
        tl.store(bounds_ptr + tl.num_programs(0), tl.num_programs(0).to(tl.int64))
    page = tl.arange(0, TABLE_TILE)
    tl.store(table_ptr + query * PRIVATE_PAGES + page, query * PRIVATE_PAGES + page, mask=page < PRIVATE_PAGES)


def supports_qsa_int8_c8_decode_layout(
    physical: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> bool:
    """Check whether resolved IDs can use the group-preserving Decode layout kernel."""
    width = _INT8_C8_DECODE_GROUPS * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    return (
        HAS_TRITON
        and physical.device.type == "npu"
        and physical.dtype == torch.int32
        and physical.ndim == 2
        and physical.shape[0] > 0
        and physical.shape[1] == width
        and physical.stride(1) == 1
        and page_tokens == GBSA_PAGE_SIZE
        and 0 < source_pages <= torch.iinfo(torch.int32).max // page_tokens
        and page_tokens <= page_stride <= torch.iinfo(torch.int32).max
    )


def try_prepare_qsa_int8_c8_decode_layout(
    physical: torch.Tensor, lengths: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare stable, group-preserving virtual IDs and private GBSA page metadata."""
    groups = _INT8_C8_DECODE_GROUPS
    group_size = GBSA_COMPRESS_RATIO
    tail_size = GBSA_RESIDUAL_TOKENS
    width = groups * group_size + tail_size
    if (
        not supports_qsa_int8_c8_decode_layout(physical, source_pages, page_tokens, page_stride)
        or lengths.shape != (physical.shape[0],)
        or lengths.stride(0) != 1
        or lengths.dtype != torch.int32
        or lengths.device != physical.device
    ):
        return None
    queries = physical.shape[0]
    pages_per_query = triton.cdiv(width, page_tokens)
    virtual = physical.new_empty((queries, width))
    compact = physical.new_empty((queries, groups + tail_size))
    table = physical.new_empty((queries, pages_per_query))
    request_ids = physical.new_empty((queries,))
    positions = physical.new_empty((queries,))
    bounds = physical.new_empty((queries + 1,), dtype=torch.int64)
    use_f32_div = source_pages < _FAST_RECIP_MAX_PAGES
    _prepare_qsa_int8_c8_decode_layout_kernel[(queries,)](
        physical,
        virtual,
        compact,
        lengths,
        table,
        request_ids,
        positions,
        bounds,
        source_pages,
        page_stride,
        1.0 / float(page_stride),
        physical.stride(0),
        USE_F32_DIV=use_f32_div,
        GROUPS=groups,
        TILE_G=_INT8_C8_LAYOUT_TILE_GROUPS,
        GROUP_SIZE=group_size,
        PAGE_SIZE=page_tokens,
        PRIVATE_PAGES=pages_per_query,
        TABLE_TILE=triton.next_power_of_2(pages_per_query),
        multibuffer=False,
    )
    return virtual, compact, table, request_ids, positions, bounds


@triton.jit(
    do_not_specialize=["source_pages", "page_stride", "inv_stride_f32", "physical_stride", "source_page_stride_i32"]
)
def _fused_qsa_int8_c8_stage1_kernel(
    source_i32_ptr,
    physical_ptr,
    keys_i32_ptr,
    values_i32_ptr,
    scales_i32_ptr,
    sparse_idx_ptr,
    block_valid_ptr,
    source_pages,
    page_stride,
    inv_stride_f32,
    physical_stride,
    source_page_stride_i32,
    USE_F32_DIV: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    HEAD_DIM_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
):
    """Multi-core optimistic pass: map physical IDs, write identity sparse_idx, and gather K/V/scale."""
    pid = tl.program_id(0)
    query = pid // NUM_BLOCKS
    blk = pid % NUM_BLOCKS
    g0 = blk * BLOCK_GROUPS
    BLOCK_ROWS: tl.constexpr = BLOCK_GROUPS * GROUP_SIZE
    r = tl.arange(0, BLOCK_ROWS)
    row_id = g0 * GROUP_SIZE + r

    phys = tl.load(physical_ptr + query * physical_stride + row_id)
    page, offset, ok = _qsa_c8_virtual_div(phys, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
    tl.store(block_valid_ptr + query * NUM_BLOCKS + blk, tl.sum(ok.to(tl.int32), 0))

    tg = tl.arange(0, BLOCK_GROUPS)
    tl.store(sparse_idx_ptr + query * GROUPS + g0 + tg, g0 + tg)

    safe_page = tl.where(ok, page, 0).to(tl.int64)
    safe_off = tl.where(ok, offset, 0).to(tl.int64)
    src_offset = safe_page * source_page_stride_i32 + safe_off * ROW_I32
    dst_row = query.to(tl.int64) * PADDED_ROWS + row_id.to(tl.int64)

    scale_bits = tl.load(source_i32_ptr + src_offset + 2 * HEAD_DIM_I32, mask=ok, other=0)
    tl.store(scales_i32_ptr + dst_row, scale_bits)

    dim = tl.arange(0, HEAD_DIM_I32)
    src_kv = src_offset[:, None] + dim[None, :]
    dst_kv = dst_row[:, None] * HEAD_DIM_I32 + dim[None, :]
    tl.store(keys_i32_ptr + dst_kv, tl.load(source_i32_ptr + src_kv, mask=ok[:, None], other=0))
    tl.store(values_i32_ptr + dst_kv, tl.load(source_i32_ptr + src_kv + HEAD_DIM_I32, mask=ok[:, None], other=0))


@triton.jit(
    do_not_specialize=["source_pages", "page_stride", "inv_stride_f32", "physical_stride", "source_page_stride_i32"]
)
def _fused_qsa_int8_c8_stage2_kernel(
    source_i32_ptr,
    physical_ptr,
    keys_i32_ptr,
    values_i32_ptr,
    scales_i32_ptr,
    sparse_idx_ptr,
    sparse_count_ptr,
    lengths_ptr,
    used_q_ptr,
    block_valid_ptr,
    source_pages,
    page_stride,
    inv_stride_f32,
    physical_stride,
    source_page_stride_i32,
    USE_F32_DIV: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE_G: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    HEAD_DIM_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
):
    """Gather residual tail rows and, only if any group was invalid, compact valid groups in place."""
    query = tl.program_id(0)
    b = tl.arange(0, NUM_BLOCKS)
    total_ok = tl.sum(tl.load(block_valid_ptr + query * NUM_BLOCKS + b), 0)
    group_width: tl.constexpr = GROUPS * GROUP_SIZE
    tail_width: tl.constexpr = GROUP_SIZE - 1
    row = physical_ptr + query * physical_stride
    lane = tl.arange(0, GROUP_SIZE)
    dim = tl.arange(0, HEAD_DIM_I32)
    dst_base = query.to(tl.int64) * PADDED_ROWS

    tail_phys = tl.load(row + group_width + lane, mask=lane < tail_width, other=-1)
    tp, to, tok = _qsa_c8_virtual_div(tail_phys, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
    tail_virt = tl.where(tok, tp * PAGE_SIZE + to, -1)
    t0 = tl.sum(tl.where(lane == 0, tail_virt, 0), 0)
    t1 = tl.sum(tl.where(lane == 1, tail_virt, 0), 0)
    t2 = tl.sum(tl.where(lane == 2, tail_virt, 0), 0)
    v0, v1, v2 = t0 >= 0, t1 >= 0, t2 >= 0
    tail_count = v0.to(tl.int32) + v1.to(tl.int32) + v2.to(tl.int32)
    first = tl.where(v0, t0, tl.where(v1, t1, t2))
    second = tl.where(v0 & v1, t1, t2)
    c_tail = tl.where(lane == 0, first, tl.where(lane == 1, second, t2))
    t_ok = lane < tail_count

    if total_ok == group_width:
        out_g = GROUPS
    else:
        out_g = 0
        for g in range(0, GROUPS):
            phys = tl.load(row + g * GROUP_SIZE + lane)
            gp, go, gok = _qsa_c8_virtual_div(phys, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
            if tl.min(gok.to(tl.int32), 0) != 0:
                if out_g != g:
                    src_off = gp.to(tl.int64) * source_page_stride_i32 + go.to(tl.int64) * ROW_I32
                    dst_r = dst_base + out_g * GROUP_SIZE + lane.to(tl.int64)
                    tl.store(scales_i32_ptr + dst_r, tl.load(source_i32_ptr + src_off + 2 * HEAD_DIM_I32))
                    tl.store(
                        keys_i32_ptr + dst_r[:, None] * HEAD_DIM_I32 + dim[None, :],
                        tl.load(source_i32_ptr + src_off[:, None] + dim[None, :]),
                    )
                    tl.store(
                        values_i32_ptr + dst_r[:, None] * HEAD_DIM_I32 + dim[None, :],
                        tl.load(source_i32_ptr + src_off[:, None] + HEAD_DIM_I32 + dim[None, :]),
                    )
                out_g += 1
        tg = tl.arange(0, TILE_G)
        neg_g = tl.full((TILE_G,), -1, dtype=tl.int32)
        sp_row = sparse_idx_ptr + query * GROUPS
        for g0 in range(0, GROUPS, TILE_G):
            if g0 + TILE_G > out_g:
                g_idx = g0 + tg
                tl.store(sp_row + g_idx, neg_g, mask=g_idx >= out_g)

    tail_start = out_g * GROUP_SIZE
    safe_v = tl.where(t_ok, c_tail, 0).to(tl.int64)
    src_off = (safe_v // PAGE_SIZE) * source_page_stride_i32 + (safe_v % PAGE_SIZE) * ROW_I32
    dst_r = dst_base + tail_start + lane.to(tl.int64)
    tl.store(
        scales_i32_ptr + dst_r,
        tl.load(source_i32_ptr + src_off + 2 * HEAD_DIM_I32, mask=t_ok, other=0),
        mask=t_ok,
    )
    tl.store(
        keys_i32_ptr + dst_r[:, None] * HEAD_DIM_I32 + dim[None, :],
        tl.load(source_i32_ptr + src_off[:, None] + dim[None, :], mask=t_ok[:, None], other=0),
        mask=t_ok[:, None],
    )
    tl.store(
        values_i32_ptr + dst_r[:, None] * HEAD_DIM_I32 + dim[None, :],
        tl.load(source_i32_ptr + src_off[:, None] + HEAD_DIM_I32 + dim[None, :], mask=t_ok[:, None], other=0),
        mask=t_ok[:, None],
    )

    length = tail_start + tail_count
    tl.store(sparse_count_ptr + query, out_g)
    tl.store(lengths_ptr + query, length)
    tl.store(used_q_ptr + query, tl.where(length > 0, 1, 0))


_FUSED_PRIVATE_META_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _fused_private_meta(device: torch.device, queries: int, pages_per_query: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, queries, pages_per_query)
    cached = _FUSED_PRIVATE_META_CACHE.get(key)
    if cached is not None:
        return cached
    table = torch.arange(queries * pages_per_query, dtype=torch.int32, device=device).view(queries, pages_per_query)
    cu_q = torch.arange(queries + 1, dtype=torch.int64, device=device)
    if not (device.type == "npu" and torch.npu.is_current_stream_capturing()):
        _FUSED_PRIVATE_META_CACHE[key] = (table, cu_q)
    return table, cu_q


def try_fused_qsa_int8_c8_decode_gather(
    packed: torch.Tensor,
    physical: torch.Tensor,
    lengths: torch.Tensor,
    page_stride_rows: int,
    head_dim: int,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    """Fuse INT8 C8 layout resolution, page gather, and GBSA sparse-index prep."""
    groups = _INT8_C8_DECODE_GROUPS
    page_size = GBSA_PAGE_SIZE
    source_pages = packed.shape[0]
    if (
        not supports_qsa_int8_c8_packed_pages(packed, head_dim)
        or not supports_qsa_int8_c8_decode_layout(physical, source_pages, page_size, page_stride_rows)
        or physical.device != packed.device
        or lengths.shape != (physical.shape[0],)
        or lengths.stride(0) != 1
        or lengths.dtype != torch.int32
        or lengths.device != physical.device
    ):
        return None

    queries = physical.shape[0]
    pages_per_query = triton.cdiv(physical.shape[1], page_size)
    padded_rows = pages_per_query * page_size
    row_bytes = packed.shape[-1] * packed.element_size()
    src_page_stride_i32 = packed.stride(0) * packed.element_size() // INT8_C8_SCALE_BYTES
    block_groups = 16 if queries <= 2 else 32
    num_blocks = groups // block_groups

    keys = packed.new_empty((queries * pages_per_query, page_size, 1, head_dim), dtype=torch.int8)
    values = torch.empty_like(keys)
    scales = packed.new_empty((queries * pages_per_query, 1, page_size), dtype=torch.float32)
    sparse_idx = physical.new_empty((1, queries, groups))
    sparse_count = physical.new_empty((1, queries))
    used_q = physical.new_empty((queries,))
    block_valid = physical.new_empty((queries, num_blocks))
    table, cu_q = _fused_private_meta(physical.device, queries, pages_per_query)

    use_f32_div = source_pages < _FAST_RECIP_MAX_PAGES
    _fused_qsa_int8_c8_stage1_kernel[(queries * num_blocks,)](
        packed.view(torch.int32),
        physical,
        keys.view(torch.int32),
        values.view(torch.int32),
        scales.view(torch.int32),
        sparse_idx,
        block_valid,
        source_pages,
        page_stride_rows,
        1.0 / float(page_stride_rows),
        physical.stride(0),
        src_page_stride_i32,
        USE_F32_DIV=use_f32_div,
        GROUPS=groups,
        BLOCK_GROUPS=block_groups,
        NUM_BLOCKS=num_blocks,
        GROUP_SIZE=GBSA_COMPRESS_RATIO,
        PAGE_SIZE=page_size,
        PADDED_ROWS=padded_rows,
        HEAD_DIM_I32=head_dim // INT8_C8_SCALE_BYTES,
        ROW_I32=row_bytes // INT8_C8_SCALE_BYTES,
    )
    _fused_qsa_int8_c8_stage2_kernel[(queries,)](
        packed.view(torch.int32),
        physical,
        keys.view(torch.int32),
        values.view(torch.int32),
        scales.view(torch.int32),
        sparse_idx,
        sparse_count,
        lengths,
        used_q,
        block_valid,
        source_pages,
        page_stride_rows,
        1.0 / float(page_stride_rows),
        physical.stride(0),
        src_page_stride_i32,
        USE_F32_DIV=use_f32_div,
        GROUPS=groups,
        TILE_G=_INT8_C8_LAYOUT_TILE_GROUPS,
        NUM_BLOCKS=num_blocks,
        GROUP_SIZE=GBSA_COMPRESS_RATIO,
        PAGE_SIZE=page_size,
        PADDED_ROWS=padded_rows,
        HEAD_DIM_I32=head_dim // INT8_C8_SCALE_BYTES,
        ROW_I32=row_bytes // INT8_C8_SCALE_BYTES,
    )
    return keys, values, scales, sparse_idx, sparse_count, used_q, table, cu_q


_INT8_VALUE_MIN = -128.0


@triton.jit(
    do_not_specialize=(
        "slot_stride",
        "k_row_stride",
        "k_head_stride",
        "v_row_stride",
        "v_head_stride",
        "res_page_stride_u8",
        "res_tok_stride_u8",
        "num_rows",
        "capacity",
    )
)
def _store_qsa_int8_c8_hisparse_rows_kernel(
    keys_ptr,
    values_ptr,
    slots_ptr,
    resident_u8_ptr,
    resident_f32_ptr,
    v_scale_ptr,
    slot_stride,
    k_row_stride,
    k_head_stride,
    k_dim_stride,
    v_row_stride,
    v_head_stride,
    v_dim_stride,
    res_page_stride_u8,
    res_tok_stride_u8,
    num_rows,
    capacity,
    PAGE_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    VALUE_MIN: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    """Single-kernel quantize + pack + scatter for single-head INT8_C8 HiSparse rows."""
    dim = tl.arange(0, DIM)
    vs_cached = tl.load(v_scale_ptr + dim)
    res_page_stride_f32 = res_page_stride_u8 // 4
    res_tok_stride_f32 = res_tok_stride_u8 // 4
    pad_idx = tl.arange(0, 8)
    pad_n: tl.constexpr = (ROW_BYTES - 2 * DIM - 4) // 4

    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        slot = tl.load(slots_ptr + row.to(tl.int64) * slot_stride).to(tl.int64)
        if (slot >= 0) & (slot < capacity):
            page = slot // PAGE_SIZE
            tok = slot % PAGE_SIZE
            k_src = row.to(tl.int64) * k_row_stride
            v_src = row.to(tl.int64) * v_row_stride
            k_val = tl.load(keys_ptr + k_src + dim * k_dim_stride).to(tl.float32)
            k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_val), 0), QUANT_MAX), SCALE_MIN)
            k_q = round_c8_symmetric(k_val, k_sc)
            k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)

            v_val = tl.load(values_ptr + v_src + dim * v_dim_stride).to(tl.float32)
            v_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v_val, vs_cached))
            v_q = tl.minimum(tl.maximum(v_q, VALUE_MIN), QUANT_MAX).to(tl.int8)

            dst_u8 = page * res_page_stride_u8 + tok * res_tok_stride_u8
            tl.store(resident_u8_ptr + dst_u8 + dim, k_q.to(tl.uint8, bitcast=True))
            tl.store(resident_u8_ptr + dst_u8 + DIM + dim, v_q.to(tl.uint8, bitcast=True))

            dst_f32 = page * res_page_stride_f32 + tok * res_tok_stride_f32
            tl.store(resident_f32_ptr + dst_f32 + (2 * DIM) // 4, k_sc)
            if pad_n > 0:
                tl.store(
                    resident_f32_ptr + dst_f32 + (2 * DIM) // 4 + 1 + pad_idx,
                    tl.zeros((8,), dtype=tl.float32),
                    mask=pad_idx < pad_n,
                )


def try_store_qsa_int8_c8_hisparse_rows(
    resident: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    v_scale: torch.Tensor,
) -> bool:
    """Fuse INT8_C8 quantization, row packing, and scatter directly into HiSparse resident storage."""
    if (
        not HAS_TRITON
        or resident.device.type != "npu"
        or keys.ndim != 3
        or values.ndim != 3
        or keys.shape != values.shape
        or keys.shape[1] != 1
        or keys.shape[2] != 256
        or keys.device != resident.device
        or values.device != resident.device
        or slots.device != resident.device
        or slots.dtype not in (torch.int32, torch.int64)
        or v_scale.device != resident.device
        or v_scale.dtype != torch.float32
        or v_scale.numel() != 256
        or not v_scale.is_contiguous()
        or resident.ndim != 3
        or resident.dtype not in (torch.bfloat16, torch.uint8)
        or resident.stride(-1) != 1
        or not resident.shape[0]
        or not resident.shape[1]
    ):
        return False

    head_dim = keys.shape[2]
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, head_dim)
    elem_size = resident.element_size()
    if (
        resident.shape[-1] * elem_size != row_bytes
        or resident.stride(1) * elem_size != row_bytes
        or resident.stride(0) * elem_size % INT8_C8_SCALE_BYTES != 0
        or resident.storage_offset() * elem_size % INT8_C8_SCALE_BYTES != 0
    ):
        return False

    flat_slots = slots.reshape(-1)
    updates = min(flat_slots.shape[0], keys.shape[0])
    if updates <= 0:
        return True
    res_u8 = resident.view(torch.uint8)
    cores = min(updates, get_vectorcore_num())
    _store_qsa_int8_c8_hisparse_rows_kernel[(cores,)](
        keys,
        values,
        flat_slots,
        res_u8,
        resident.view(torch.float32),
        v_scale,
        flat_slots.stride(0),
        *keys.stride(),
        *values.stride(),
        res_u8.stride(0),
        res_u8.stride(1),
        updates,
        resident.shape[0] * resident.shape[1],
        PAGE_SIZE=resident.shape[1],
        DIM=head_dim,
        ROW_BYTES=row_bytes,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        VALUE_MIN=_INT8_VALUE_MIN,
        SCALE_MIN=INT8_C8_SCALE_MIN,
    )
    return True


@triton.jit(do_not_specialize=("num_rows", "phys_stride"))
def _gather_bf16_qsa_hisparse_rows_kernel(
    packed_i32_ptr,
    physical_ptr,
    keys_i32_ptr,
    vals_i32_ptr,
    invalid_u8_ptr,
    num_rows,
    phys_stride,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    DIM_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
):
    """Gather compacted BF16 K/V rows directly into contiguous BNSD K, V and invalid mask."""
    pid = tl.program_id(0)
    q = pid // NUM_BLOCKS
    blk = pid % NUM_BLOCKS
    w0 = blk * BLOCK_W
    dim = tl.arange(0, DIM_I32)
    p_row = physical_ptr + q * phys_stride
    n_w = tl.minimum(BLOCK_W, WIDTH - w0)
    dst_base = q.to(tl.int64) * WIDTH + w0

    w_vec = tl.arange(0, BLOCK_W)
    w_mask = (w0 + w_vec) < WIDTH
    phys_blk = tl.load(p_row + w0 + w_vec, mask=w_mask, other=-1)
    inv_blk = (phys_blk < 0) | (phys_blk >= num_rows)
    tl.store(invalid_u8_ptr + dst_base + w_vec, tl.where(inv_blk, 1, 0).to(tl.uint8), mask=w_mask)

    valid_cnt = tl.sum(tl.where(w_mask & (~inv_blk), 1, 0), 0)
    z = tl.zeros((DIM_I32,), dtype=tl.int32)
    if valid_cnt == 0:
        for i in range(0, n_w):
            drow = dst_base + i
            tl.store(keys_i32_ptr + drow * DIM_I32 + dim, z)
            tl.store(vals_i32_ptr + drow * DIM_I32 + dim, z)
        return

    k4 = tl.arange(0, 4)
    i = 0
    while i + 4 <= n_w:
        p0 = tl.load(p_row + w0 + i + 0)
        p1 = tl.load(p_row + w0 + i + 1)
        p2 = tl.load(p_row + w0 + i + 2)
        p3 = tl.load(p_row + w0 + i + 3)
        ok4 = (p0 >= 0) & (p1 == p0 + 1) & (p2 == p0 + 2) & (p3 == p0 + 3) & (p3 < num_rows)
        drow0 = dst_base + i
        if ok4:
            soff0 = p0.to(tl.int64) * ROW_I32
            src_4 = soff0 + k4[:, None] * ROW_I32 + dim[None, :]
            dst_4 = (drow0 + k4[:, None]) * DIM_I32 + dim[None, :]
            tl.store(keys_i32_ptr + dst_4, tl.load(packed_i32_ptr + src_4))
            tl.store(vals_i32_ptr + dst_4, tl.load(packed_i32_ptr + src_4 + DIM_I32))
        else:
            for k in tl.static_range(4):
                ph = tl.load(p_row + w0 + i + k)
                drow = drow0 + k
                if (ph >= 0) & (ph < num_rows):
                    soff = ph.to(tl.int64) * ROW_I32
                    tl.store(keys_i32_ptr + drow * DIM_I32 + dim, tl.load(packed_i32_ptr + soff + dim))
                    tl.store(vals_i32_ptr + drow * DIM_I32 + dim, tl.load(packed_i32_ptr + soff + DIM_I32 + dim))
                else:
                    tl.store(keys_i32_ptr + drow * DIM_I32 + dim, z)
                    tl.store(vals_i32_ptr + drow * DIM_I32 + dim, z)
        i += 4
    while i < n_w:
        ph = tl.load(p_row + w0 + i)
        drow = dst_base + i
        if (ph >= 0) & (ph < num_rows):
            soff = ph.to(tl.int64) * ROW_I32
            tl.store(keys_i32_ptr + drow * DIM_I32 + dim, tl.load(packed_i32_ptr + soff + dim))
            tl.store(vals_i32_ptr + drow * DIM_I32 + dim, tl.load(packed_i32_ptr + soff + DIM_I32 + dim))
        else:
            tl.store(keys_i32_ptr + drow * DIM_I32 + dim, z)
            tl.store(vals_i32_ptr + drow * DIM_I32 + dim, z)
        i += 1


def try_gather_bf16_qsa_hisparse_rows(
    packed: torch.Tensor,
    physical: torch.Tensor,
    num_rows: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather single-head BF16 HiSparse rows directly into contiguous BNSD K/V and bool mask."""
    if (
        not HAS_TRITON
        or packed.device.type != "npu"
        or packed.dtype != torch.bfloat16
        or packed.ndim != 3
        or head_dim != 256
        or packed.shape[-1] != 2 * head_dim
        or packed.stride(-1) != 1
        or packed.stride(1) != 2 * head_dim
        or packed.stride(0) % packed.stride(1) != 0
        or packed.storage_offset() % 2 != 0
        or physical.device != packed.device
        or physical.dtype != torch.int32
        or physical.ndim != 2
        or physical.stride(1) != 1
        or not physical.shape[0]
        or not physical.shape[1]
        or num_rows <= 0
    ):
        return None

    num_queries, width = physical.shape
    block_w = 128
    num_blocks = triton.cdiv(width, block_w)
    keys = packed.new_empty((num_queries, 1, width, head_dim), dtype=torch.bfloat16)
    values = packed.new_empty((num_queries, 1, width, head_dim), dtype=torch.bfloat16)
    invalid_u8 = physical.new_empty((num_queries, 1, 1, width), dtype=torch.uint8)
    _gather_bf16_qsa_hisparse_rows_kernel[(num_queries * num_blocks,)](
        packed.view(torch.int32),
        physical,
        keys.view(torch.int32),
        values.view(torch.int32),
        invalid_u8,
        num_rows,
        physical.stride(0),
        WIDTH=width,
        BLOCK_W=block_w,
        NUM_BLOCKS=num_blocks,
        DIM_I32=head_dim // 2,
        ROW_I32=head_dim,
    )
    return keys, values, invalid_u8.view(torch.bool)


__all__ = [
    "supports_qsa_int8_c8_decode_layout",
    "supports_qsa_int8_c8_packed_pages",
    "try_fused_qsa_int8_c8_decode_gather",
    "try_gather_bf16_qsa_hisparse_rows",
    "try_gather_qsa_int8_c8_pages",
    "try_prepare_qsa_int8_c8_decode_layout",
    "try_store_qsa_int8_c8_hisparse_rows",
]
