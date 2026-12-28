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

    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "0")
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    assert not hisparse_c8._fused_c8_decode_enabled()
    monkeypatch.setattr(envs, "VLLM_ASCEND_QSA_C8_HISPARSE_FUSED_A2", "1")
    assert hisparse_c8._fused_c8_decode_enabled()
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A3)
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
