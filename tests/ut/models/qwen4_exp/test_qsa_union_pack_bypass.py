# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for skipping QSA group packing on pure Union prefill."""

from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import gbsa_union, qsa
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.ops.triton.qwen4_exp.union_cache import uses_request_superset_pages


def _plan(starts, tokens, phases):
    return build_qsa_request_plan(torch.tensor(starts), tokens, torch.tensor(phases))


def test_can_skip_union_group_pack_gates_paths():
    prefill = _plan([0, 4], 4, [True])
    layer = SimpleNamespace(
        layer_name="model.layers.0.self_attn.attn",
        is_mtp_qsa=False,
        hisparse_cache=None,
        indexer=SimpleNamespace(skip_topk=False),
    )
    metadata = SimpleNamespace(qsa_request_plan=prefill)

    assert qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=False)
    assert not qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=True)
    assert not qsa._can_skip_union_group_pack(layer, metadata, 0, fused_main_store=False)
    assert not qsa._can_skip_union_group_pack(layer, SimpleNamespace(qsa_request_plan=None), 4, fused_main_store=False)
    # Padded graph rows / partial coverage must keep the packed buffer contract.
    padded = SimpleNamespace(
        qsa_request_plan=SimpleNamespace(decode_spans=(), covered_rows=4, union_batches=(object(),))
    )
    assert not qsa._can_skip_union_group_pack(layer, padded, 5, fused_main_store=False)
    assert not qsa._can_skip_union_group_pack(
        layer,
        SimpleNamespace(qsa_request_plan=SimpleNamespace(decode_spans=(), covered_rows=4, union_batches=())),
        4,
        fused_main_store=False,
    )

    # A mixed batch needs the packed residual tail for its decode span.
    mixed = _plan([0, 4, 5], 5, [True, False])
    assert not qsa._can_skip_union_group_pack(layer, SimpleNamespace(qsa_request_plan=mixed), 5, fused_main_store=False)

    layer.indexer.skip_topk = True
    assert not qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=False)
    layer.indexer.skip_topk = False

    layer.hisparse_cache = object()
    assert not qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=False)
    layer.hisparse_cache = None

    layer.is_mtp_qsa = True
    assert not qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=False)
    layer.is_mtp_qsa = False
    layer.layer_name = "mtp.layers.0.self_attn.attn"
    assert not qsa._can_skip_union_group_pack(layer, metadata, 4, fused_main_store=False)


def _run_qsa_owner(
    monkeypatch, metadata_plan, *, layer_name="model.layers.0.self_attn.indexer", skip_topk=False, is_mtp=False
):
    indexer_kwargs = {}
    forward_kwargs = {}

    class Indexer:
        raw_key_cache = SimpleNamespace(prefix="raw")
        output_width = 515
        token_topk = 2048
        compress_ratio = 4

        def __init__(self):
            self.skip_topk = skip_topk

        def __call__(self, *args, **kwargs):
            indexer_kwargs.update(kwargs)
            if qsa._can_skip_union_group_pack(owner, main, 4, fused_main_store=False):
                selected = torch.arange(4 * 512, dtype=torch.int32).reshape(4, 512)
            else:
                selected = torch.arange(4 * 515, dtype=torch.int32).reshape(4, 515)
            return selected, None

    main = SimpleNamespace(
        num_actual_tokens=4,
        slot_mapping=torch.arange(4),
        qsa_request_plan=metadata_plan,
    )
    side = SimpleNamespace(
        num_actual_tokens=4,
        token_to_req=torch.zeros(4, dtype=torch.int32),
        logical_positions=torch.arange(4),
        seq_lens=torch.tensor([12], dtype=torch.int32),
    )
    monkeypatch.setattr(
        qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata={layer_name: main, "raw": side})
    )
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)

    @contextmanager
    def window():
        yield

    monkeypatch.setattr(qsa, "attention_transfer_window", window)
    buffer = torch.full((4, 515), 77, dtype=torch.int32)

    def forward(*args, **kwargs):
        forward_kwargs.update(kwargs)
        return args[-1] if args else None

    owner = SimpleNamespace(
        layer_name=layer_name,
        is_mtp_qsa=is_mtp,
        hisparse_cache=None,
        qsa_kv_format=QSAKVCacheFormat.BF16,
        indexer=Indexer(),
        kv_cache=(torch.zeros(2, 128, 1, 2), torch.zeros(2, 128, 1, 2)),
        topk_indices_buffer=buffer,
        _can_fuse_main_kv_store=lambda *args: False,
        impl=SimpleNamespace(
            do_kv_cache_update=lambda *args, **kwargs: None,
            forward=forward,
            forward_qsa=forward,
        ),
    )
    value = torch.zeros(4, 1, 2, dtype=torch.bfloat16)
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, value, torch.arange(4), value, value, value, value)
    return buffer, indexer_kwargs, forward_kwargs


def test_run_qsa_union_prefill_passes_raw_groups_without_packing(monkeypatch):
    plan = _plan([0, 4], 4, [True])

    buffer, indexer_kwargs, forward_kwargs = _run_qsa_owner(monkeypatch, plan)

    assert indexer_kwargs["pack_output"] is False
    selected = forward_kwargs["selected_indices"]
    assert selected.shape == (4, 512)
    assert selected.data_ptr() != buffer.data_ptr()
    assert torch.all(buffer == 77)


@pytest.mark.parametrize(
    "case",
    ["decode", "skip_topk", "mtp", "mixed"],
)
def test_run_qsa_non_union_or_reuse_paths_keep_packed_buffer(monkeypatch, case):
    if case == "decode":
        plan, skip_topk, is_mtp, layer_name = None, False, False, "model.layers.0.self_attn.indexer"
    elif case == "skip_topk":
        plan, skip_topk, is_mtp, layer_name = _plan([0, 4], 4, [True]), True, False, "model.layers.0.self_attn.indexer"
    elif case == "mtp":
        plan, skip_topk, is_mtp, layer_name = _plan([0, 4], 4, [True]), False, True, "mtp.layers.0.self_attn.indexer"
    else:
        plan, skip_topk, is_mtp, layer_name = (
            _plan([0, 4, 5], 5, [True, False]),
            False,
            False,
            "model.layers.0.self_attn.indexer",
        )

    _, indexer_kwargs, forward_kwargs = _run_qsa_owner(
        monkeypatch, plan, layer_name=layer_name, skip_topk=skip_topk, is_mtp=is_mtp
    )

    assert "pack_output" not in indexer_kwargs
    assert "selected_indices" not in forward_kwargs


def test_dispatch_qsa_consumes_raw_groups_without_tail(monkeypatch):
    plan = _plan([0, 4], 4, [True])
    captured = {}

    def dispatch(query, key_cache, value_cache, compact_indices, *args, **kwargs):
        captured["indices"] = compact_indices
        captured["residual_tokens"] = kwargs.get("residual_tokens")
        # The real call ends with (..., output[:num_tokens], request_plan); return
        # the live output buffer so the identity assertion below holds.
        return output

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", dispatch)
    impl = object.__new__(qsa.AscendQSAImpl)
    buffer = torch.full((4, 515), 77, dtype=torch.int32)
    layer = SimpleNamespace(
        topk_indices_buffer=buffer,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        qsa_kv_format=QSAKVCacheFormat.BF16,
    )
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        qsa_request_plan=plan,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
    )
    raw = torch.arange(4 * 512, dtype=torch.int32).reshape(4, 512)
    query = torch.zeros(4, 1, 2, dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    cache = (torch.zeros(2, 128, 1, 2, dtype=torch.bfloat16), torch.zeros(2, 128, 1, 2, dtype=torch.bfloat16))

    result = impl._dispatch_qsa(
        layer,
        query,
        cache,
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([12], dtype=torch.int32),
        selected_indices=raw,
    )

    assert result is output
    assert captured["indices"] is raw
    assert captured["residual_tokens"] == 0
    assert torch.all(buffer == 77)

    with pytest.raises(ValueError, match="decode spans"):
        mixed = _plan([0, 4, 5], 5, [True, False])
        metadata.qsa_request_plan = mixed
        impl._dispatch_qsa(
            layer,
            query,
            cache,
            metadata,
            output,
            torch.zeros(4, dtype=torch.int32),
            torch.arange(4),
            torch.tensor([12], dtype=torch.int32),
            selected_indices=raw,
        )
    with pytest.raises(ValueError, match="request plan"):
        metadata.qsa_request_plan = None
        impl._dispatch_qsa(
            layer,
            query,
            cache,
            metadata,
            output,
            torch.zeros(4, dtype=torch.int32),
            torch.arange(4),
            torch.tensor([12], dtype=torch.int32),
            selected_indices=raw,
        )


def test_dispatch_qsa_decode_uses_packed_buffer_with_tail(monkeypatch):
    captured = {}
    impl = object.__new__(qsa.AscendQSAImpl)
    buffer = torch.arange(4 * 515, dtype=torch.int32).reshape(4, 515)
    layer = SimpleNamespace(
        topk_indices_buffer=buffer,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        qsa_kv_format=QSAKVCacheFormat.BF16,
    )
    metadata = SimpleNamespace(
        num_actual_tokens=4, qsa_request_plan=None, block_table=torch.zeros(1, 2, dtype=torch.int32)
    )

    def gbsa(query, key_cache, value_cache, compact_indices, *args, **kwargs):
        captured["indices"] = compact_indices
        return args[-1]

    monkeypatch.setattr(qsa, "qsa_gbsa_attention", gbsa)
    query = torch.zeros(4, 1, 2, dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    cache = (torch.zeros(2, 128, 1, 2, dtype=torch.bfloat16), torch.zeros(2, 128, 1, 2, dtype=torch.bfloat16))
    impl._dispatch_qsa(
        layer,
        query,
        cache,
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([12], dtype=torch.int32),
    )

    indices = captured["indices"]
    assert indices.shape == (4, 515)
    assert indices.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(indices[:, 512:], buffer[:, 512:])


def test_cann_union_inputs_accepts_raw_groups_and_ignores_packed_tail(monkeypatch):
    captured = []
    module = ModuleType("cann_ops_nn")

    def union_sparse_gen(indices, *args, **kwargs):
        captured.append(indices)
        return (indices, torch.ones(1, 4, dtype=torch.int32), torch.zeros(1, 4, indices.shape[-1], dtype=torch.int32))

    module.union_sparse_gen = union_sparse_gen
    monkeypatch.setitem(__import__("sys").modules, "cann_ops_nn", module)
    prepared = SimpleNamespace(
        sparse_counts=torch.full((1, 4), 512, dtype=torch.int32),
        fixed_q_length=4,
        fixed_kv_length=12,
        cu_q_cpu=None,
        seq_lens_cpu=None,
    )
    raw = torch.arange(4 * 512, dtype=torch.int32).reshape(4, 512)
    packed = torch.empty((4, 515), dtype=torch.int32)
    packed[:, :512] = raw
    packed[:, 512:] = torch.tensor([900, 901, 902], dtype=torch.int32)

    gbsa_union._cann_union_inputs(packed, prepared)
    gbsa_union._cann_union_inputs(raw, prepared, residual_tokens=0)

    packed_inputs, raw_inputs = captured
    assert packed_inputs.shape == raw_inputs.shape == (1, 4, 512)
    torch.testing.assert_close(packed_inputs, raw.unsqueeze(0))
    torch.testing.assert_close(raw_inputs, raw.unsqueeze(0))
    assert raw_inputs.is_contiguous()


def test_union_group_width_counts_raw_groups_without_residual_tail():
    table = torch.zeros(2, 8, dtype=torch.int32)
    packed = torch.zeros(32, 515, dtype=torch.int32)
    raw = packed[:, :512]

    assert uses_request_superset_pages(packed, table)
    assert uses_request_superset_pages(raw, table, residual_tokens=0)
    # Without the explicit width the raw tensor loses three phantom tail columns.
    assert not uses_request_superset_pages(raw, table)


def test_prepare_step_union_layout_forwards_raw_group_width(monkeypatch):
    captured = {}

    def prepare(*args, **kwargs):
        captured.update(kwargs)
        return "layout"

    monkeypatch.setattr(qsa, "prepare_union_layout", prepare)
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        slot_mapping=torch.arange(4),
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        qsa_request_plan=_plan([0, 4], 4, [True]),
    )
    raw = torch.zeros(4, 512, dtype=torch.int32)
    result = qsa._prepare_step_union_layout(
        metadata,
        2,
        raw,
        torch.arange(4),
        torch.tensor([12], dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        residual_tokens=0,
    )

    assert result == "layout"
    assert captured["residual_tokens"] == 0
    qsa._prepare_step_union_layout(
        metadata,
        2,
        torch.zeros(4, 515, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([12], dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    )
    assert captured["residual_tokens"] == 3
