# SPDX-License-Identifier: Apache-2.0
"""Single-card A2/A3 QSA INT8 C8 HiSparse gather/layout parity tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend import envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.cache_ops import gather_resident_rows
from vllm_ascend.models.qwen4_exp import hisparse_c8
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.gbsa import (
    C8_PROBABILITY_QUANT_SCALE,
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_hisparse import (
    supports_qsa_int8_c8_decode_layout,
    supports_qsa_int8_c8_packed_pages,
    try_gather_qsa_int8_c8_pages,
    try_prepare_qsa_int8_c8_decode_layout,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)

FMT = QSAKVCacheFormat.INT8_C8
HEADS = 1
DIM = 256
ROW_BYTES = qsa_c8_row_width(FMT, HEADS, DIM)
GROUPS = 512
WIDTH = GROUPS * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
PAGES_PER_QUERY = (WIDTH + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE


def _make_physical(queries: int, pages: int, page_stride: int, seed: int) -> torch.Tensor:
    """Build rows with valid prefixes, internal holes, partial groups, tails and empty queries."""
    generator = torch.Generator().manual_seed(seed)
    physical = torch.full((queries, WIDTH), -1, dtype=torch.int32)

    def valid_token() -> int:
        page = int(torch.randint(0, pages, (1,), generator=generator))
        offset = int(torch.randint(0, GBSA_PAGE_SIZE, (1,), generator=generator))
        return page * page_stride + offset

    for query in range(queries):
        kind = query % 5
        if kind == 0:
            continue
        if kind == 1:
            group_mask = [group < 1 + query % 9 for group in range(GROUPS)]
        elif kind == 2:
            group_mask = [group % 3 == 0 for group in range(GROUPS)]
        elif kind == 3:
            group_mask = [True] * GROUPS
        else:
            group_mask = [group not in (0, GROUPS - 1) and group % 7 != 3 for group in range(GROUPS)]

        previous = None
        for group in range(GROUPS):
            base = group * GBSA_COMPRESS_RATIO
            if group_mask[group]:
                if kind == 4 and previous is not None and group % 11 == 0:
                    values = [previous] * GBSA_COMPRESS_RATIO
                else:
                    values = [valid_token() for _ in range(GBSA_COMPRESS_RATIO)]
                    if kind == 4 and group % 13 == 0:
                        values[2] = values[0]
                for lane, value in enumerate(values):
                    physical[query, base + lane] = value
                previous = values[-1]
            elif group % 2 == 0:
                physical[query, base] = valid_token()
                physical[query, base + 1] = valid_token()
                physical[query, base + 3] = valid_token()

        tail_base = GROUPS * GBSA_COMPRESS_RATIO
        if kind in (1, 3):
            tail = [valid_token(), valid_token(), valid_token()]
        elif kind == 2:
            tail = [valid_token(), -1, valid_token()]
        elif kind == 4:
            tail = [valid_token(), valid_token(), -1]
        else:
            tail = [valid_token(), valid_token(), valid_token()]
        for lane, value in enumerate(tail):
            physical[query, tail_base + lane] = value
        if kind == 2 and query % 2 == 0:
            physical[query, 1] = pages * page_stride + 3
            physical[query, 2] = 5 * page_stride + 200
    return physical


def _make_packed(pages: int, page_stride: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    backing = torch.randint(0, 256, (pages, page_stride, ROW_BYTES), dtype=torch.uint8, generator=generator)
    scales = torch.rand((pages, page_stride), generator=generator, dtype=torch.float32) * 0.15 + 0.02
    backing[:, :, 512:516].copy_(scales.view(torch.uint8).reshape(pages, page_stride, 4))
    return backing.npu()[:, :GBSA_PAGE_SIZE, :]


def _make_layer() -> SimpleNamespace:
    return SimpleNamespace(
        qsa_kv_format=FMT,
        num_kv_heads=HEADS,
        head_dim=DIM,
        fa_v=SimpleNamespace(scale=(torch.rand((HEADS, DIM), dtype=torch.float32) * 0.3 + 0.05).npu()),
        c8_p_scale=torch.full((1,), C8_PROBABILITY_QUANT_SCALE, dtype=torch.float32, device="npu"),
    )


@pytest.mark.parametrize("queries", [18, 32, 33, 56, 64, 65, 77])
@pytest.mark.parametrize("page_stride", [128, 136])
@torch.inference_mode()
def test_qsa_int8_c8_fused_layout_and_gather_match_fallback(queries: int, page_stride: int) -> None:
    init_device_properties_triton()
    pages = 8
    seed = queries * 100 + page_stride
    physical = _make_physical(queries, pages, page_stride, seed).npu()
    packed = _make_packed(pages, page_stride, seed + 1)
    assert supports_qsa_int8_c8_packed_pages(packed, DIM)
    assert supports_qsa_int8_c8_decode_layout(physical, pages, GBSA_PAGE_SIZE, page_stride)

    virtual, compact, lengths, table = hisparse_c8._resolved_qsa_c8_layout(physical, pages, GBSA_PAGE_SIZE, page_stride)
    lengths_fused = physical.new_empty(queries, dtype=torch.int32)
    layout = try_prepare_qsa_int8_c8_decode_layout(physical, lengths_fused, pages, GBSA_PAGE_SIZE, page_stride)
    assert layout is not None
    virtual_fused, compact_fused, table_fused, requests, positions, bounds = layout
    torch.testing.assert_close(virtual_fused, virtual, rtol=0, atol=0)
    torch.testing.assert_close(compact_fused, compact, rtol=0, atol=0)
    torch.testing.assert_close(table_fused, table, rtol=0, atol=0)
    torch.testing.assert_close(lengths_fused, lengths, rtol=0, atol=0)
    torch.testing.assert_close(requests, torch.arange(queries, dtype=torch.int32, device="npu"), rtol=0, atol=0)
    torch.testing.assert_close(positions, (lengths_fused - 1).to(torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(bounds, torch.arange(queries + 1, dtype=torch.int64, device="npu"), rtol=0, atol=0)

    gather_ids = virtual_fused.new_full((queries, PAGES_PER_QUERY * GBSA_PAGE_SIZE), -1)
    gather_ids[:, :WIDTH].copy_(virtual_fused)
    fused = try_gather_qsa_int8_c8_pages(packed, gather_ids, PAGES_PER_QUERY, DIM)
    assert fused is not None
    keys_fused, values_fused, scales_fused = fused
    native = packed.new_empty((queries * PAGES_PER_QUERY, GBSA_PAGE_SIZE, ROW_BYTES))
    gather_resident_rows(packed, native, gather_ids.flatten())
    keys_ref, values_ref, scales_ref = hisparse_c8._unpack_c8_pages(FMT, native, HEADS, DIM)
    torch.testing.assert_close(keys_fused, keys_ref, rtol=0, atol=0)
    torch.testing.assert_close(values_fused, values_ref, rtol=0, atol=0)
    torch.testing.assert_close(scales_fused.view(torch.int32), scales_ref.view(torch.int32), rtol=0, atol=0)


@torch.inference_mode()
def test_qsa_int8_c8_fused_attention_matches_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    init_device_properties_triton()
    pages, page_stride, queries = 8, 136, 77
    physical = _make_physical(queries, pages, page_stride, 424242).npu()
    packed = _make_packed(pages, page_stride, 999)
    layer = _make_layer()
    torch.manual_seed(7)
    query = (torch.randn((queries, 16, DIM), dtype=torch.float32) * 0.25).to(torch.bfloat16).npu()

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "0")
    output_ref = torch.empty_like(query)
    lengths_ref = hisparse_c8.attend_resolved_qsa_c8(
        layer, query, packed, physical, output_ref, allow_fused_gather=True
    )

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    output_fused = torch.empty_like(query)
    lengths_fused = hisparse_c8.attend_resolved_qsa_c8(
        layer, query, packed, physical, output_fused, allow_fused_gather=True
    )
    torch.npu.synchronize()
    torch.testing.assert_close(lengths_fused, lengths_ref, rtol=0, atol=0)
    assert torch.isfinite(output_ref.float()).all()
    assert torch.isfinite(output_fused.float()).all()
    torch.testing.assert_close(output_fused, output_ref, rtol=0, atol=0)

    # The same packed bytes also arrive as a BF16 storage view in the runtime.
    packed_bf16 = packed.view(torch.bfloat16)
    assert supports_qsa_int8_c8_packed_pages(packed_bf16, DIM)
    output_bf16 = torch.empty_like(query)
    lengths_bf16 = hisparse_c8.attend_resolved_qsa_c8(
        layer, query, packed_bf16, physical, output_bf16, allow_fused_gather=True
    )
    torch.npu.synchronize()
    torch.testing.assert_close(lengths_bf16, lengths_ref, rtol=0, atol=0)
    torch.testing.assert_close(output_bf16, output_ref, rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() is not AscendDeviceType.A2, reason="A2 chunk fallback check")
@torch.inference_mode()
def test_qsa_int8_c8_a2_keeps_chunk32(monkeypatch: pytest.MonkeyPatch) -> None:
    init_device_properties_triton()
    pages, page_stride, queries = 8, 136, 77
    physical = _make_physical(queries, pages, page_stride, 13579).npu()
    packed = _make_packed(pages, page_stride, 24680)
    layer = _make_layer()
    query = torch.zeros((queries, 16, DIM), dtype=torch.bfloat16, device="npu")
    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    assert hisparse_c8._fused_c8_decode_enabled()
    assert not get_current_hardware_profile().supports(HardwareCapability.QSA_INT8_C8_DECODE_CHUNK64)
    assert hisparse_c8._resolved_qsa_c8_chunk_size(layer, packed, physical, page_stride, True) == 32

    calls: list[int] = []
    original = hisparse_c8._attend_resolved_qsa_c8_chunk

    def counting_chunk(*args, **kwargs):
        calls.append(args[1].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(hisparse_c8, "_attend_resolved_qsa_c8_chunk", counting_chunk)
    hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, torch.empty_like(query), allow_fused_gather=True)
    torch.npu.synchronize()
    assert calls == [32, 32, 13]


@torch.inference_mode()
def test_qsa_int8_c8_pack_rows_smoke() -> None:
    init_device_properties_triton()
    rows = 128
    generator = torch.Generator().manual_seed(3)
    key = (torch.randn((rows, HEADS, DIM), generator=generator) * 0.2).to(torch.bfloat16).npu()
    value = (torch.randn((rows, HEADS, DIM), generator=generator) * 0.2).to(torch.bfloat16).npu()
    layer = SimpleNamespace(
        qsa_kv_format=FMT,
        num_kv_heads=HEADS,
        head_dim=DIM,
        fa_v=SimpleNamespace(scale=(torch.rand((HEADS, DIM), generator=generator) * 0.2 + 0.05).npu()),
    )
    packed = hisparse_c8.pack_qsa_c8_rows(layer, key, value)
    assert packed.shape == (rows, ROW_BYTES) and packed.dtype == torch.uint8
    keys, values, scales = hisparse_c8._unpack_c8_pages(FMT, packed.view(torch.bfloat16)[None], HEADS, DIM)
    assert keys.shape == (1, GBSA_PAGE_SIZE, HEADS, DIM)
    assert values.shape == keys.shape
    assert scales.shape == (1, HEADS, GBSA_PAGE_SIZE)


@torch.inference_mode()
def test_qsa_int8_c8_fused_strided_all_valid_and_expand_tiled(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.models.qwen4_exp.hisparse import _expand_decode_indices
    from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices

    init_device_properties_triton()
    pages, page_stride, queries = 8, 136, 4
    packed = _make_packed(pages, page_stride, 777)
    layer = _make_layer()
    gen = torch.Generator().manual_seed(99)
    valid_pages = torch.randint(0, pages, (queries, WIDTH), generator=gen, dtype=torch.int32)
    valid_offs = torch.randint(0, GBSA_PAGE_SIZE, (queries, WIDTH), generator=gen, dtype=torch.int32)
    padded = torch.full((queries, 2560), -1, dtype=torch.int32)
    padded[:, :WIDTH] = valid_pages * page_stride + valid_offs
    physical = padded.npu()[:, :WIDTH]
    query = (torch.randn((queries, 16, DIM), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).npu()

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "0")
    out_ref = torch.empty_like(query)
    len_ref = hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, out_ref, allow_fused_gather=True)

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    out_fused = torch.empty_like(query)
    len_fused = hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, out_fused, allow_fused_gather=True)
    torch.npu.synchronize()
    torch.testing.assert_close(len_fused, len_ref, rtol=0, atol=0)
    torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)

    # Verify tiled expand_qsa_decode_indices on strided 2560-wide resolver scratch.
    compact = torch.randint(-2, 4096, (queries, 515), generator=gen, dtype=torch.int32).npu()
    logical_triton = torch.full((queries, 2560), -1, dtype=torch.int32, device="npu")
    logical_ref = torch.full((queries, 2560), -1, dtype=torch.int32, device="npu")
    expand_qsa_decode_indices(compact, logical_triton[:, :WIDTH], 4)
    logical_ref[:, :WIDTH].copy_(_expand_decode_indices(compact))
    torch.npu.synchronize()
    torch.testing.assert_close(logical_triton, logical_ref, rtol=0, atol=0)
