# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for QSA INT8 C8 HiSparse row encoding, layout and fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import hisparse, hisparse_c8
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAKVCacheFormat,
    qsa_c8_key_scale_bytes,
    qsa_c8_row_width,
)
from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.utils import vllm_version_is


def test_c8_row_geometry_helpers():
    assert qsa_c8_key_scale_bytes(QSAKVCacheFormat.INT8_C8, 256) == 4
    assert qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, 256) == 544
    assert qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 2, 256) == 1088
    assert qsa_c8_key_scale_bytes(QSAKVCacheFormat.MXFP8_C8, 192) == 6
    assert qsa_c8_row_width(QSAKVCacheFormat.MXFP8_C8, 1, 192) == 416
    with pytest.raises(ValueError, match="aligned INT8 or MXFP8"):
        qsa_c8_key_scale_bytes(QSAKVCacheFormat.BF16, 256)
    with pytest.raises(ValueError, match="at least one KV head"):
        qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 0, 256)


@pytest.mark.parametrize("heads", [1, 2])
def test_c8_int8_pack_unpack_preserves_bits(heads):
    rows, dim = 128, 256
    row_width = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, heads, dim)
    key_codes = (
        torch.arange(rows * heads * dim, dtype=torch.int32).remainder(251).to(torch.int8).reshape(rows, heads, dim)
    )
    value_codes = (key_codes.to(torch.int32) ^ 19).to(torch.int8)
    scales = torch.arange(rows * heads, dtype=torch.float32).reshape(rows, heads) / 512 + 0.001
    packed = hisparse_c8._pack_c8_components(QSAKVCacheFormat.INT8_C8, key_codes, value_codes, scales)
    assert packed.shape == (rows, row_width)
    payload = heads * (2 * dim + 4)
    assert torch.count_nonzero(packed[:, payload:]) == 0
    restored_keys, restored_values, restored_scales = hisparse_c8._unpack_c8_pages(
        QSAKVCacheFormat.INT8_C8, packed.view(torch.bfloat16)[None], heads, dim
    )
    torch.testing.assert_close(restored_keys[0].view(torch.uint8), key_codes.view(torch.uint8))
    torch.testing.assert_close(restored_values[0].view(torch.uint8), value_codes.view(torch.uint8))
    assert restored_scales.is_contiguous()
    torch.testing.assert_close(restored_scales[0], scales.T)


def test_c8_mxfp8_pack_unpack_preserves_bits():
    rows, heads, dim = 128, 1, 192
    key_codes = (
        torch.arange(rows * heads * dim, dtype=torch.int32).remainder(127).to(torch.uint8).view(torch.float8_e4m3fn)
    )
    value_codes = (
        torch.arange(rows * heads * dim, dtype=torch.int32).remainder(113).to(torch.uint8).view(torch.float8_e4m3fn)
    )
    key_codes = key_codes.reshape(rows, heads, dim)
    value_codes = value_codes.reshape(rows, heads, dim)
    scales = torch.arange(rows * heads * (dim // 32), dtype=torch.int32).to(torch.uint8).reshape(rows, heads, -1)
    packed = hisparse_c8._pack_c8_components(QSAKVCacheFormat.MXFP8_C8, key_codes, value_codes, scales)
    assert packed.shape == (rows, 416)
    restored_keys, restored_values, restored_scales = hisparse_c8._unpack_c8_pages(
        QSAKVCacheFormat.MXFP8_C8, packed.view(torch.bfloat16)[None], heads, dim
    )
    torch.testing.assert_close(restored_keys[0].view(torch.uint8), key_codes.view(torch.uint8))
    torch.testing.assert_close(restored_values[0].view(torch.uint8), value_codes.view(torch.uint8))
    torch.testing.assert_close(restored_scales[0].view(torch.uint8).flatten(-2), scales)


def test_c8_pack_handles_singleton_scale_stride():
    rows = 7
    codes = torch.zeros((rows, 1, 256), dtype=torch.int8)
    storage = torch.arange(1, 129, dtype=torch.float32) / 128
    scale = storage.as_strided((rows, 1), (1, 128), storage_offset=3)
    assert scale.is_contiguous()
    packed = hisparse_c8._pack_c8_components(QSAKVCacheFormat.INT8_C8, codes, codes, scale)
    expected = storage[3 : 3 + rows].view(torch.uint8).reshape(rows, 4)
    torch.testing.assert_close(packed[:, 512:516], expected)
    assert torch.count_nonzero(packed[:, 516:]) == 0


def test_resolved_c8_layout_keeps_groups_tail_and_empty_queries():
    page_size, page_stride, pages = 128, 3133, 19
    width = 512 * 4 + GBSA_RESIDUAL_TOKENS
    physical = torch.full((4, width), -1, dtype=torch.int32)
    # Query 0: five full groups plus two tail rows.
    physical[0, :20] = torch.arange(20, dtype=torch.int32)
    physical[0, -3:-1] = torch.tensor([20, 21], dtype=torch.int32)
    # Query 1: one full group and a broken group that must be dropped.
    physical[1, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    physical[1, 4:8] = torch.tensor([4, 5, -1, 7], dtype=torch.int32)
    physical[1, -1] = 127
    # Query 2: empty.
    # Query 3: a valid page-gap id (page 1 offset 0 maps to virtual 128).
    physical[3, :4] = page_stride + torch.arange(4, dtype=torch.int32)
    virtual, compact, lengths, table = hisparse_c8._resolved_qsa_c8_layout(physical, pages, page_size, page_stride)
    assert lengths.tolist() == [22, 5, 0, 4]
    assert compact[0, :6].tolist() == [0, 1, 2, 3, 4, -1]
    assert compact[0, 512:].tolist() == [20, 21, -1]
    assert compact[1, :3].tolist() == [0, -1, -1]
    assert compact[1, 512:].tolist() == [4, -1, -1]
    assert virtual[0, :5].tolist() == [0, 1, 2, 3, 4]
    assert virtual[0, 20:22].tolist() == [20, 21]
    assert virtual[1, :5].tolist() == [0, 1, 2, 3, 127]
    assert virtual[3, :4].tolist() == [128, 129, 130, 131]
    assert table.shape == (4, (width + 127) // 128)
    assert table[0].tolist() == list(range(table.shape[1]))
    assert page_stride > page_size


def test_fused_c8_decode_fallback_on_a2(monkeypatch):
    from vllm_ascend import envs
    from vllm_ascend.device import device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    assert hisparse_c8._fused_c8_decode_enabled()
    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "0")
    assert not hisparse_c8._fused_c8_decode_enabled()
    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "0")
    assert hisparse_c8._fused_c8_decode_enabled()


def test_attend_resolved_c8_chunks_32_and_falls_back_on_a2(monkeypatch):
    monkeypatch.setattr(hisparse_c8, "_fused_c8_decode_enabled", lambda: False)
    layer = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        num_kv_heads=1,
        head_dim=256,
        fa_v=SimpleNamespace(scale=torch.ones((1, 256), dtype=torch.float32)),
        c8_p_scale=torch.ones((1,), dtype=torch.float32),
    )
    packed = torch.zeros((2, 128, 544), dtype=torch.uint8)
    physical = torch.zeros((77, 2051), dtype=torch.int32)
    query = torch.zeros((77, 1, 256), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    calls = []

    def capture(layer, q, packed_arg, physical_arg, out, lengths, page_stride_rows, allow_fused):
        calls.append(q.shape[0])
        assert not allow_fused
        lengths.fill_(0)

    monkeypatch.setattr(hisparse_c8, "_attend_resolved_qsa_c8_chunk", capture)
    lengths = hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, output, allow_fused_gather=True)
    assert calls == [32, 32, 13]
    assert lengths.tolist() == [0] * 77


def test_attend_resolved_c8_a2_fallback_gathers_and_unpacks_pages(monkeypatch):
    monkeypatch.setattr(hisparse_c8, "_fused_c8_decode_enabled", lambda: False)
    pages, tokens, dim = 2, 128, 256
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, dim)
    backing = (
        torch.arange(pages * tokens * row_bytes, dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .reshape(pages, tokens, row_bytes)
    )
    packed = backing.view(torch.bfloat16)
    physical = torch.full((1, 2051), -1, dtype=torch.int32)
    physical[0, :20] = torch.arange(20, dtype=torch.int32)
    physical[0, -3:-1] = torch.tensor([20, 21], dtype=torch.int32)
    layer = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        num_kv_heads=1,
        head_dim=dim,
        fa_v=SimpleNamespace(scale=torch.ones((1, dim), dtype=torch.float32)),
        c8_p_scale=torch.ones((1,), dtype=torch.float32),
    )
    query = torch.zeros((1, 1, dim), dtype=torch.bfloat16)
    output = torch.ones_like(query)
    gather_shapes = []

    def fake_gather(source, destination, row_ids):
        gather_shapes.append((source.shape, destination.shape, row_ids.shape))
        ids = row_ids.long().clamp_min(0)
        source_rows = source.view(-1, source.shape[-1])
        destination.view(-1, destination.shape[-1]).copy_(source_rows[ids])

    import vllm_ascend.hisparse.cache_ops as cache_ops

    monkeypatch.setattr(cache_ops, "gather_resident_rows", fake_gather)
    captured = {}

    def fake_attention(
        query,
        key_cache,
        value_cache,
        compact,
        table,
        req_ids,
        positions,
        seq_lens,
        output,
        v_scale,
        p_scale,
        *,
        key_scales,
        query_start_loc=None,
        max_query_len=None,
        **kwargs,
    ):
        captured.update(
            key_cache=key_cache,
            key_scales=key_scales,
            compact=compact,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
        )
        output.copy_(seq_lens[:, None, None].expand_as(output).to(output.dtype))
        return output

    monkeypatch.setattr(hisparse_c8, "qsa_int8_c8_attention", fake_attention)
    lengths = hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, output)
    assert lengths.tolist() == [22]
    assert output[0, 0, 0].item() == 22
    assert gather_shapes[0][0] == (pages, tokens, row_bytes // 2)
    assert gather_shapes[0][1] == (17, tokens, row_bytes // 2)
    assert gather_shapes[0][2] == (17 * tokens,)
    assert captured["key_cache"].dtype is torch.int8
    assert captured["key_cache"].shape == (17, tokens, 1, dim)
    assert captured["key_scales"].shape == (17, 1, tokens)
    assert captured["query_start_loc"].tolist() == [0, 1]
    assert captured["max_query_len"] == 1


def test_attend_resolved_c8_uses_chunk64_when_capability_and_layout_support(monkeypatch):
    from vllm_ascend.device import hardware_profile

    class NPUTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    fmt = QSAKVCacheFormat.INT8_C8
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        num_kv_heads=1,
        head_dim=256,
        fa_v=SimpleNamespace(scale=torch.ones((1, 256))),
        c8_p_scale=torch.ones((1,)),
    )
    physical = torch.empty((77, 2051), dtype=torch.int32).as_subclass(NPUTensor)
    packed = torch.empty((2, 128, 544), dtype=torch.uint8).as_subclass(NPUTensor)
    query = torch.empty((77, 1, 256), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    monkeypatch.setattr(hisparse_c8, "_fused_c8_decode_enabled", lambda: True)
    import vllm_ascend.ops.triton.qwen4_exp.c8_hisparse as c8k

    monkeypatch.setattr(c8k, "supports_qsa_int8_c8_packed_pages", lambda *a, **k: True)
    monkeypatch.setattr(c8k, "supports_qsa_int8_c8_decode_layout", lambda *a, **k: True)
    cap = object()
    monkeypatch.setattr(hardware_profile, "HardwareCapability", SimpleNamespace(QSA_INT8_C8_DECODE_CHUNK64=cap))
    monkeypatch.setattr(
        hardware_profile,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda value: value is cap),
    )
    calls = []

    def capture(layer, q, packed_arg, physical_arg, out, lengths, page_stride_rows, allow_fused):
        calls.append(q.shape[0])
        lengths.fill_(0)

    monkeypatch.setattr(hisparse_c8, "_attend_resolved_qsa_c8_chunk", capture)
    hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, output, allow_fused_gather=True)
    assert calls == [64, 13]


def test_qsa_int8_c8_attention_forwards_hisparse_request_boundaries(monkeypatch):
    from vllm_ascend.models.qwen4_exp import gbsa as gbsa_module

    captured = {}
    output = torch.empty((2, 1, 256), dtype=torch.bfloat16)

    def fake_attention(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return output

    monkeypatch.setattr(gbsa_module, "qsa_gbsa_attention", fake_attention)
    cu_q = torch.arange(3, dtype=torch.int64)
    result = gbsa_module.qsa_int8_c8_attention(
        torch.zeros((2, 1, 256), dtype=torch.bfloat16),
        torch.zeros((1, 128, 1, 256), dtype=torch.int8),
        torch.zeros((1, 128, 1, 256), dtype=torch.int8),
        torch.zeros((2, 5), dtype=torch.int32),
        torch.zeros((2, 1), dtype=torch.int32),
        torch.arange(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        torch.ones(2, dtype=torch.int32),
        output,
        torch.ones((1, 256), dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
        key_scales=torch.ones((1, 1, 128), dtype=torch.float32),
        query_start_loc=cu_q,
        max_query_len=1,
    )
    assert result is output
    assert captured["query_start_loc"] is cu_q
    assert captured["max_query_len"] == 1
    assert captured["p_scale"].shape == (1,)


@pytest.mark.parametrize(
    ("device", "enforce_eager", "expected_triton"),
    [
        ("A2", True, False),
        ("A3", True, True),
        ("A3", False, False),
    ],
)
def test_init_qsa_hisparse_c8_uses_bf16_carrier_and_a2_a3_gating(monkeypatch, device, enforce_eager, expected_triton):
    from vllm_ascend.device import device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    get_device = lambda: getattr(AscendDeviceType, device)
    monkeypatch.setattr(device_config, "get_ascend_device_type", get_device)
    monkeypatch.setattr(hisparse, "get_ascend_device_type", get_device)
    captured = {}

    class Builder:
        def __init__(self, scratch, rows):
            captured["scratch"] = scratch
            self.group = Mock()
            self.group.cache.return_value = Mock()

        def register_layer(self, *args, **kwargs):
            captured["register"] = kwargs
            return self.group, None

    monkeypatch.setattr(hisparse, "SparseMLAIndexGroupBuilder", Builder)
    monkeypatch.setattr(hisparse, "get_sparse_mla_index_group_max_rows", lambda _: 2)
    layer = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        kv_cache_torch_dtype=torch.int8,
        kv_cache_dtype="auto",
        num_kv_heads=1,
        head_dim=256,
        topk_indices_buffer=torch.empty(2, 2051, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=2048),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    hisparse.init_qsa_hisparse(layer, config)
    assert captured["register"]["row_width"] == 544 // 2
    assert captured["register"]["kv_cache_dtype"] == "bfloat16"
    assert captured["scratch"].shape == (2, 2051)
    assert layer._hisparse_triton_decode_indices is expected_triton


@pytest.mark.parametrize(
    ("hisparse_for_capture", "num_decodes", "num_decode_tokens"),
    [(False, 1, 1), (True, 1, 1), (True, 1, 4)],
)
def test_run_qsa_hisparse_c8_writes_opaque_rows_and_masks_decode(
    monkeypatch, hisparse_for_capture, num_decodes, num_decode_tokens
):
    fmt = QSAKVCacheFormat.INT8_C8
    width = qsa_c8_row_width(fmt, 1, 256)
    resident = torch.empty((2, 128, width // 2), dtype=torch.bfloat16)
    symbols = torch.arange(width, dtype=torch.int32).to(torch.uint8)[None, :]
    cache = Mock(all_context_pages_resident=True)
    cache.write_target.return_value = resident, torch.tensor([11]), 1
    physical = torch.tensor([[0, 1, 2, 3, 11, -1, -1]], dtype=torch.int32).repeat(num_decode_tokens, 1)
    resolve_name = "swap_in" if vllm_version_is("0.35.0") else "resolve_residency"
    getattr(cache, resolve_name).return_value = physical
    group = Mock(logical_topk_indices=torch.empty_like(physical))
    group.physical_kv_cache.return_value = resident
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        _hisparse_triton_decode_indices=True,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        indexer=SimpleNamespace(token_topk=4),
        fa_v=SimpleNamespace(scale=torch.ones((1, 256))),
        c8_p_scale=torch.ones((1,)),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=num_decode_tokens,
        num_input_tokens=num_decode_tokens,
        num_decode_tokens=num_decode_tokens,
        num_decodes=num_decodes,
        num_reqs=num_decodes,
        hisparse_for_capture=hisparse_for_capture,
        slot_mapping=torch.tensor([11] * num_decode_tokens),
        block_size=128,
        req_id_per_token=torch.zeros(num_decode_tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_decode_tokens], dtype=torch.int32),
    )
    selected = torch.tensor([[0, 11, -1, -1]], dtype=torch.int32).repeat(num_decode_tokens, 1)
    pack = Mock(return_value=symbols)
    store = Mock()
    attend = Mock(return_value=torch.zeros(num_decode_tokens, dtype=torch.int32))

    def launch_expansion(compact, logical, ratio):
        assert ratio == GBSA_COMPRESS_RATIO
        torch.testing.assert_close(compact, selected)
        logical.copy_(physical)
        return True

    expand = Mock(side_effect=launch_expansion)
    monkeypatch.setattr(hisparse, "try_expand_qsa_decode_indices", expand)
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", pack)
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", attend)
    query = torch.zeros((num_decode_tokens, 1, 256), dtype=torch.bfloat16)
    output = torch.ones_like(query)
    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, output)
    pack.assert_called_once()
    assert cache.finish_kv_update.call_count == (0 if hisparse_for_capture else 1)
    assert expand.call_count == (1 if not hisparse_for_capture and num_decode_tokens == num_decodes else 0)
    written_cache, written_slots, written_data = store.call_args.args
    assert written_cache.dtype == torch.uint8
    assert written_cache.data_ptr() == resident.data_ptr()
    assert written_slots.tolist() == [11] and written_data is symbols
    assert attend.call_args.kwargs["allow_fused_gather"] is True
    torch.testing.assert_close(output, torch.zeros_like(output))


def test_init_and_run_qsa_hisparse_512_aligns_arch22_resolver_and_mixed_batch_fused(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType

    monkeypatch.setattr(hisparse, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    # Default device_buffer_size (None) with MTP=3 aligns 2051 -> 2560 (hot=12800).
    cfg_default = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(device_buffer_size=None)),
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    assert hisparse._qsa_hisparse_resolver_width(2051, cfg_default) == 2560
    # Unaligned or undersized explicit device_buffer_size keeps raw width 2051.
    cfg_small = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(device_buffer_size=10255)),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
    )
    assert hisparse._qsa_hisparse_resolver_width(2051, cfg_small) == 2051
    cfg_aligned = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(device_buffer_size=10240)),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
    )
    assert hisparse._qsa_hisparse_resolver_width(2051, cfg_aligned) == 2560

    # Mixed batch (1 decode + 1 prefill) with a 512-wide resolver buffer slices
    # physical back to 7 and still passes allow_fused_gather=True for INT8_C8.
    fmt = QSAKVCacheFormat.INT8_C8
    width = qsa_c8_row_width(fmt, 1, 256)
    resident = torch.empty((2, 128, width // 2), dtype=torch.bfloat16)
    cache = Mock(all_context_pages_resident=True)
    cache.write_target.return_value = resident, torch.tensor([0, 1]), 2
    cache.runtime = SimpleNamespace(host_cache=torch.empty((256, width // 2), dtype=torch.bfloat16))
    physical_padded = torch.full((1, 512), -1, dtype=torch.int32)
    physical_padded[0, :7] = torch.tensor([0, 1, 2, 3, 11, -1, -1], dtype=torch.int32)
    resolve_name = "swap_in" if vllm_version_is("0.35.0") else "resolve_residency"
    getattr(cache, resolve_name).return_value = physical_padded
    logical_buf = torch.full((2, 512), -1, dtype=torch.int32)
    group = Mock(logical_topk_indices=logical_buf)
    group.physical_kv_cache.return_value = resident
    group.stage_prefill_rows.return_value = (
        torch.empty((1, 128, width // 2), dtype=torch.bfloat16),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
    )
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        _hisparse_triton_decode_indices=False,
        _hisparse_selection_width=7,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=4),
        fa_v=SimpleNamespace(scale=torch.ones((1, 256))),
        c8_p_scale=torch.ones((1,)),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_input_tokens=2,
        num_decode_tokens=1,
        num_decodes=1,
        num_reqs=2,
        hisparse_for_capture=False,
        slot_mapping=torch.tensor([0, 1]),
        block_size=128,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    indexer_meta = SimpleNamespace(
        logical_positions=torch.tensor([5, 0], dtype=torch.int32),
        seq_lens=torch.tensor([6, 1], dtype=torch.int32),
    )
    selected = torch.tensor([[0, 11, -1, -1], [0, -1, -1, -1]], dtype=torch.int32)
    attend_decode = Mock(return_value=torch.tensor([5], dtype=torch.int32))
    attend_prefill = Mock()
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", Mock(return_value=torch.zeros((2, width), dtype=torch.uint8)))
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", Mock())
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", attend_decode)
    monkeypatch.setattr(hisparse, "attend_staged_qsa_c8", attend_prefill)
    query = torch.zeros((2, 1, 256), dtype=torch.bfloat16)
    output = torch.ones_like(query)
    hisparse.run_qsa_hisparse(layer, metadata, indexer_meta, selected, query, query, query, output)
    # Resolver receives full 512-aligned width with trailing -1s intact.
    logical_passed = getattr(cache, resolve_name).call_args.kwargs["logical_topk_indices"]
    assert logical_passed.shape == (1, 512)
    assert (logical_passed[:, 7:] == -1).all()
    # Decode attention receives sliced 7-wide physical indices and allow_fused_gather=True even on mixed batch.
    assert attend_decode.call_args.args[3].shape == (1, 7)
    assert attend_decode.call_args.kwargs["allow_fused_gather"] is True
    attend_prefill.assert_called_once()


def test_hisparse_metadata_builder_exposes_prepare_step_metadata():
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder

    assert hisparse.AscendQSAHiSparseMetadataBuilder.prepare_step_metadata is (
        AscendQSAMetadataBuilder.prepare_step_metadata
    )


def test_uniform_decode_query_len_and_shared_dispatch(monkeypatch):
    # Uniform q_len >= 2 with >= 2 decode requests (including mixed decode+prefill).
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 4, 8, 12]), 3, 12) == 4
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 2, 4, 6, 100]), 3, 6) == 2
    # Single decode request, q_len=1, non-uniform decode lengths, or missing starts return 1.
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 4]), 1, 4) == 1
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 1, 2]), 2, 2) == 1
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 1, 5, 9]), 3, 9) == 1
    assert hisparse._uniform_decode_query_len(torch.tensor([0, 4, 5, 9]), 3, 9) == 1
    assert hisparse._uniform_decode_query_len(None, 4, 16) == 1

    # run_qsa_hisparse forwards compact, logical_positions, and uniform_decode_q_len (except under skip_topk).
    fmt = QSAKVCacheFormat.INT8_C8
    width = qsa_c8_row_width(fmt, 1, 256)
    resident = torch.empty((2, 128, width // 2), dtype=torch.bfloat16)
    cache = Mock(all_context_pages_resident=True)
    cache.write_target.return_value = resident, torch.arange(8), 8
    cache.runtime = SimpleNamespace(host_cache=torch.empty((256, width // 2), dtype=torch.bfloat16))
    resolve_name = "swap_in" if vllm_version_is("0.35.0") else "resolve_residency"
    getattr(cache, resolve_name).return_value = torch.zeros((8, 7), dtype=torch.int32)
    group = Mock(logical_topk_indices=torch.full((8, 7), -1, dtype=torch.int32))
    group.physical_kv_cache.return_value = resident
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        _hisparse_triton_decode_indices=False,
        _hisparse_selection_width=7,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=4, skip_topk=False),
        fa_v=SimpleNamespace(scale=torch.ones((1, 256))),
        c8_p_scale=torch.ones((1,)),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=8,
        num_input_tokens=8,
        num_decode_tokens=8,
        num_decodes=2,
        num_reqs=2,
        uniform_decode_q_len=4,
        hisparse_for_capture=False,
        slot_mapping=torch.arange(8),
        block_size=128,
        req_id_per_token=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
    )
    indexer_meta = SimpleNamespace(
        logical_positions=torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int32),
        seq_lens=torch.tensor([14, 24], dtype=torch.int32),
    )
    selected = torch.zeros((8, 4), dtype=torch.int32)
    attend_decode = Mock(return_value=torch.ones((8,), dtype=torch.int32))
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", Mock(return_value=torch.zeros((8, width), dtype=torch.uint8)))
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", Mock())
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", attend_decode)
    query = torch.zeros((8, 1, 256), dtype=torch.bfloat16)
    output = torch.ones_like(query)
    hisparse.run_qsa_hisparse(layer, metadata, indexer_meta, selected, query, query, query, output)
    kwargs = attend_decode.call_args.kwargs
    assert kwargs["uniform_decode_q_len"] == 4
    assert kwargs["compact"].shape == (8, 4)
    assert kwargs["logical_positions"].tolist() == [10, 11, 12, 13, 20, 21, 22, 23]

    # skip_topk must force uniform_decode_q_len=1.
    layer.indexer.skip_topk = True
    hisparse.run_qsa_hisparse(layer, metadata, indexer_meta, selected, query, query, query, output)
    assert attend_decode.call_args.kwargs["uniform_decode_q_len"] == 1

    # Opt-out env var disables shared decode.
    monkeypatch.setenv(hisparse_c8._SHARED_DECODE_ENV, "0")
    assert hisparse_c8._shared_c8_decode_enabled() is False
    monkeypatch.setenv(hisparse_c8._SHARED_DECODE_ENV, "1")
    assert hisparse_c8._shared_c8_decode_enabled() is True


def test_fused_pack_store_short_circuits_pack_and_store_rows(monkeypatch):
    fmt = QSAKVCacheFormat.INT8_C8
    width = qsa_c8_row_width(fmt, 1, 256)
    resident = torch.empty((2, 128, width // 2), dtype=torch.bfloat16)
    cache = Mock(all_context_pages_resident=True)
    cache.write_target.return_value = resident, torch.arange(4), 4
    cache.runtime = SimpleNamespace(host_cache=torch.empty((256, width // 2), dtype=torch.bfloat16))
    resolve_name = "swap_in" if vllm_version_is("0.35.0") else "resolve_residency"
    getattr(cache, resolve_name).return_value = torch.zeros((4, 7), dtype=torch.int32)
    group = Mock(logical_topk_indices=torch.full((4, 7), -1, dtype=torch.int32))
    group.physical_kv_cache.return_value = resident
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        _hisparse_triton_decode_indices=False,
        _hisparse_selection_width=7,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=4, skip_topk=False),
        fa_v=SimpleNamespace(scale=torch.ones((1, 256))),
        c8_p_scale=torch.ones((1,)),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        num_input_tokens=4,
        num_decode_tokens=4,
        num_decodes=1,
        num_reqs=1,
        uniform_decode_q_len=1,
        hisparse_for_capture=False,
        slot_mapping=torch.arange(4),
        block_size=128,
        req_id_per_token=torch.zeros((4,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
    )
    selected = torch.zeros((4, 4), dtype=torch.int32)
    pack_mock = Mock()
    store_mock = Mock()
    fused_store_mock = Mock(return_value=True)
    monkeypatch.setattr(hisparse, "try_store_qsa_c8_hisparse_rows", fused_store_mock)
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", pack_mock)
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store_mock)
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", Mock(return_value=torch.ones((4,), dtype=torch.int32)))
    query = torch.zeros((4, 1, 256), dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, output)
    fused_store_mock.assert_called_once()
    pack_mock.assert_not_called()
    store_mock.assert_not_called()


def test_gather_prefill_cache_uses_device_cache_keyword():
    import inspect

    from vllm.v1.hisparse.runtime import HiSparseRuntime

    params = inspect.signature(HiSparseRuntime.gather_prefill_cache).parameters
    assert "device_cache" in params
    assert "resident_cache" not in params


def test_prefill_gpu_sources_uses_plan_first_request():
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    calls = []
    plan = SimpleNamespace(
        first_request=2,
        ensure_gpu_sources=lambda *args: calls.append(args),
    )
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    state_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
    handle = SimpleNamespace(
        view=SimpleNamespace(block_size=128),
        block_table=block_table,
        runtime=SimpleNamespace(request_state_indices=state_indices),
    )
    HiSparseCacheHandle.ensure_prefill_gpu_sources(handle, plan)
    assert len(calls) == 1
    assert calls[0][0] is block_table
    assert calls[0][1].tolist() == [12]
    assert calls[0][2] == 128


def test_sparse_pruned_chunked_prefill_staging_bounds_blocks_and_preserves_kv(monkeypatch):
    from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan

    block_size = 128
    # 3 prefill requests (after 1 decode request), each 300 blocks -> total 900 > 512.
    # With max_blocks=400, chunks should be [0:1], [1:2], [2:3].
    chunks = hisparse._plan_prefill_request_chunks(
        lengths_cpu=torch.tensor([64, 300 * block_size, 300 * block_size, 300 * block_size], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 3, 5, 7], dtype=torch.int32),
        num_decodes=1,
        num_reqs=4,
        num_decode_tokens=1,
        block_size=block_size,
        max_blocks=400,
    )
    assert chunks == ((0, 1, 0, 2), (1, 2, 2, 4), (2, 3, 4, 6))

    # Build a synthetic staging plan with 601 blocks (block 0 null + 3x200 unique blocks).
    # Verify both C8 and BF16 paths chunk and sparse-prune to only referenced blocks
    # while preserving exact KV data for every selected group, tail, position, and end block.
    num_reqs = 3
    cols_per_req = 200
    total_blocks = 1 + num_reqs * cols_per_req
    block_table = torch.arange(1, total_blocks, dtype=torch.int32).view(num_reqs, cols_per_req)
    row_ids = torch.arange(total_blocks * block_size, dtype=torch.int32).view(1, -1)
    row_ids[0, :block_size] = -1
    dst_rows = torch.arange(total_blocks * block_size, dtype=torch.int32).view(1, -1)
    miss_mask = (row_ids >= 0).to(torch.int32)
    gpu_row_ids = torch.full_like(row_ids, -1)
    # Mark block 5 (req 0 col 4) as GPU-resident to verify gpu_row_ids slicing too.
    gpu_row_ids[0, 5 * block_size : 6 * block_size] = torch.arange(block_size, dtype=torch.int32)
    miss_mask[0, 5 * block_size : 6 * block_size] = 0
    plan = HiSparsePrefillStagingPlan(
        block_table=block_table,
        row_ids=row_ids,
        dst_rows=dst_rows,
        miss_mask=miss_mask,
        block_size=block_size,
        first_request=0,
        gpu_row_ids=gpu_row_ids,
    )

    host_kv = torch.arange(total_blocks * block_size * 16, dtype=torch.bfloat16).view(total_blocks, block_size, 16)
    resident_kv = torch.full((1, block_size, 16), -7.0, dtype=torch.bfloat16)

    def fake_gather(source_cache, sub_plan, device_cache=None):
        sub_blocks = sub_plan.row_ids.shape[1] // block_size
        out = torch.zeros((sub_blocks, block_size, source_cache.shape[-1]), dtype=source_cache.dtype)
        flat_src = source_cache.view(-1, source_cache.shape[-1])
        flat_out = out.view(-1, source_cache.shape[-1])
        rids = sub_plan.row_ids[0]
        mmask = sub_plan.miss_mask[0].bool()
        valid_host = mmask & (rids >= 0)
        flat_out[valid_host] = flat_src[rids[valid_host].long()]
        if sub_plan.gpu_row_ids is not None and device_cache is not None:
            gids = sub_plan.gpu_row_ids[0]
            valid_gpu = gids >= 0
            flat_out[valid_gpu] = device_cache.view(-1, source_cache.shape[-1])[gids[valid_gpu].long()]
        return out

    # Req 0 selects group 4*32=128 (col 4 -> block 5 GPU-resident) and tail in col 10 (block 11).
    # Req 1 selects group 7*32=224 (col 7 -> block 208).
    # Req 2 selects group 2*32=64 (col 2 -> block 403).
    selected = torch.tensor(
        [
            [4 * 32, 10 * block_size + 1, -1, -1],
            [4 * 32 + 1, -1, -1, -1],
            [7 * 32, -1, -1, -1],
            [7 * 32, -1, -1, -1],
            [2 * 32, -1, -1, -1],
            [2 * 32, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    positions = torch.tensor(
        [
            199 * block_size,
            199 * block_size + 1,
            199 * block_size,
            199 * block_size + 1,
            199 * block_size,
            199 * block_size + 1,
        ],
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([200 * block_size] * 3, dtype=torch.int32)
    req_chunks = ((0, 1, 0, 2), (1, 3, 2, 6))

    cache = Mock()
    cache.view = SimpleNamespace(cache=resident_kv, block_size=block_size)
    cache.block_table = torch.zeros((3, 1), dtype=torch.int32)
    gpu_source_plans = []

    def ensure_prefill_gpu_sources(plan):
        gpu_source_plans.append(plan)

    cache.ensure_prefill_gpu_sources = ensure_prefill_gpu_sources
    cache.write_target.return_value = resident_kv, torch.empty(0, dtype=torch.int64), 0
    cache.runtime = SimpleNamespace(host_cache=host_kv.view(-1, 16), gather_prefill_cache=Mock(side_effect=fake_gather))
    group = Mock()
    metadata = SimpleNamespace(
        num_actual_tokens=6,
        num_decode_tokens=0,
        num_decodes=0,
        num_reqs=3,
        hisparse_for_capture=False,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=block_size,
        req_id_per_token=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        prefill=SimpleNamespace(host_staging_plan=plan),
        prefill_req_chunks=req_chunks,
    )
    indexer_meta = SimpleNamespace(logical_positions=positions, seq_lens=seq_lens)
    layer = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.BF16,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        head_dim=8,
        indexer=SimpleNamespace(token_topk=4),
    )

    bf16_calls = []

    def fake_gbsa(q, k, v, compact, table, req_ids, pos, lens, out):
        bf16_calls.append((q.shape[0], k.shape[0], table.clone(), req_ids.clone(), k.clone(), v.clone()))
        out.fill_(float(len(bf16_calls)))

    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", fake_gbsa)
    query = torch.zeros((6, 1, 8), dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    hisparse.run_qsa_hisparse(layer, metadata, indexer_meta, selected, query, query, query, output)

    assert gpu_source_plans == [plan]
    assert len(bf16_calls) == 2
    # Chunk 0 (req 0): null(0) + col 4 (block 5, GPU) + col 10 (block 11) + col 199 (block 200) = 4 blocks!
    assert bf16_calls[0][0] == 2
    assert bf16_calls[0][1] == 4
    tbl0, reqs0, k0, v0 = bf16_calls[0][2], bf16_calls[0][3], bf16_calls[0][4], bf16_calls[0][5]
    assert reqs0.tolist() == [0, 0]
    # Col 4 came from resident_kv (-7.0), col 10 came from host_kv[11].
    torch.testing.assert_close(k0[tbl0[0, 4]], torch.full((block_size, 1, 8), -7.0, dtype=torch.bfloat16))
    expected_b11 = host_kv[11].view(block_size, 1, 16)
    torch.testing.assert_close(k0[tbl0[0, 10]], expected_b11[..., :8])
    torch.testing.assert_close(v0[tbl0[0, 10]], expected_b11[..., 8:])
    # Unreferenced col 1 safely remaps to null block 0.
    assert int(tbl0[0, 1]) == 0

    # Chunk 1 (reqs 1..2): null(0) + req1(col 7, col 199) + req2(col 2, col 199) = 5 blocks!
    assert bf16_calls[1][0] == 4
    assert bf16_calls[1][1] == 5
    tbl1, reqs1, k1, v1 = bf16_calls[1][2], bf16_calls[1][3], bf16_calls[1][4], bf16_calls[1][5]
    assert reqs1.tolist() == [0, 0, 1, 1]
    expected_r1c7 = host_kv[208].view(block_size, 1, 16)
    expected_r2c2 = host_kv[403].view(block_size, 1, 16)
    torch.testing.assert_close(k1[tbl1[0, 7]], expected_r1c7[..., :8])
    torch.testing.assert_close(v1[tbl1[1, 2]], expected_r2c2[..., 8:])
    assert output[:2].eq(1.0).all() and output[2:].eq(2.0).all()

    # Verify C8 path also chunks and prunes identically.
    layer.qsa_kv_format = QSAKVCacheFormat.INT8_C8
    c8_calls = []
    monkeypatch.setattr(
        hisparse,
        "attend_staged_qsa_c8",
        lambda _l, q, staged, _c, tbl, reqs, _p, _len, out: (
            c8_calls.append((q.shape[0], staged.shape[0], reqs.tolist())),
            out.fill_(3.0),
        ),
    )
    hisparse.run_qsa_hisparse(layer, metadata, indexer_meta, selected, query, query, query, output)
    assert c8_calls == [(2, 4, [0, 0]), (4, 5, [0, 0, 1, 1])]
    assert output.eq(3.0).all()

    # Single-chunk dense Turn-1 prefill (num_prefill_tokens * 4 >= num_plan_blocks, <= 2048 blocks)
    # must stay on the direct group.stage_prefill_rows fast path with zero pruning overhead.
    dense_tokens = 256
    dense_blocks = 600
    dense_bt = torch.arange(1, dense_blocks + 1, dtype=torch.int32).view(1, dense_blocks)
    dense_rids = torch.arange((dense_blocks + 1) * block_size, dtype=torch.int32).view(1, -1)
    dense_plan = HiSparsePrefillStagingPlan(
        block_table=dense_bt,
        row_ids=dense_rids,
        dst_rows=dense_rids.clone(),
        miss_mask=torch.ones_like(dense_rids),
        block_size=block_size,
        first_request=0,
    )
    group_dense = Mock()
    group_dense.stage_prefill_rows.return_value = (
        torch.zeros((1, block_size, 16), dtype=torch.bfloat16),
        dense_bt,
        torch.zeros(dense_tokens, dtype=torch.int32),
    )
    layer_dense = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.INT8_C8,
        index_group=group_dense,
        hisparse_cache=cache,
        num_kv_heads=1,
        head_dim=8,
        indexer=SimpleNamespace(token_topk=4),
    )
    meta_dense = SimpleNamespace(
        num_actual_tokens=dense_tokens,
        num_decode_tokens=0,
        num_decodes=0,
        num_reqs=1,
        hisparse_for_capture=False,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=block_size,
        req_id_per_token=torch.zeros(dense_tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, dense_tokens], dtype=torch.int32),
        prefill=SimpleNamespace(host_staging_plan=dense_plan),
        prefill_req_chunks=((0, 1, 0, dense_tokens),),
    )
    idx_dense = SimpleNamespace(
        logical_positions=torch.arange(dense_tokens, dtype=torch.int32),
        seq_lens=torch.tensor([dense_blocks * block_size], dtype=torch.int32),
    )
    c8_calls.clear()
    hisparse.run_qsa_hisparse(
        layer_dense,
        meta_dense,
        idx_dense,
        torch.zeros((dense_tokens, 4), dtype=torch.int32),
        torch.zeros((dense_tokens, 1, 8), dtype=torch.bfloat16),
        torch.zeros((dense_tokens, 1, 8), dtype=torch.bfloat16),
        torch.zeros((dense_tokens, 1, 8), dtype=torch.bfloat16),
        torch.zeros((dense_tokens, 1, 8), dtype=torch.bfloat16),
    )
    group_dense.stage_prefill_rows.assert_called_once()
    assert len(c8_calls) == 1
