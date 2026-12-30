# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Packed DFlash2 draft page views for the Ascend FA3 KV write and read paths."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

B, L, H, D = 2, 4, 1, 8


@pytest.fixture()
def fa3(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "flash_attn_npu_3",
        SimpleNamespace(flash_attn_with_kvcache=None, get_scheduler_metadata=None),
    )
    from vllm_ascend.attention import flash_attention_v3 as module

    return module


def _impl(module, hnd: bool):
    impl = module.AscendFlashAttentionImpl.__new__(module.AscendFlashAttentionImpl)
    impl.head_size = D
    impl.num_heads = 16
    impl.num_kv_heads = H
    impl.scale = 0.125
    impl.logits_soft_cap = 0.0
    impl.sliding_window = None
    impl.kv_sharing_target_layer_name = None
    impl.vllm_config = None
    return impl


def _packed_page():
    return torch.arange(B * H * L * 2 * D, dtype=torch.float32).reshape(B, H, L, 2 * D)


def _capture_write(module, monkeypatch, hnd: bool):
    monkeypatch.setattr(module, "_uses_hnd_kv_cache", lambda config=None: hnd)
    captured = {}
    monkeypatch.setattr(module.DeviceOperator, "reshape_and_cache", lambda **kw: captured.update(kw))
    monkeypatch.setattr(module, "notify_kv_cache_written", lambda name: None)
    return _impl(module, hnd), captured


def test_do_kv_cache_update_packed_page_becomes_bnd_view(fa3, monkeypatch):
    impl, captured = _capture_write(fa3, monkeypatch, hnd=False)
    page = _packed_page()
    tokens = torch.zeros(B, L, H, D)
    impl.do_kv_cache_update(
        SimpleNamespace(layer_name="draft.0"),
        tokens,
        tokens,
        page,
        torch.zeros(B, L, dtype=torch.int64),
    )
    assert captured["key_cache"].shape == (B, L, H, D)
    assert torch.equal(captured["key_cache"], page[..., :D].permute(0, 2, 1, 3))
    assert torch.equal(captured["value_cache"], page[..., D:].permute(0, 2, 1, 3))


def test_do_kv_cache_update_tuple_page_is_untouched(fa3, monkeypatch):
    impl, captured = _capture_write(fa3, monkeypatch, hnd=False)
    k_page = torch.randn(B, L, H, D)
    v_page = torch.randn(B, L, H, D)
    tokens = torch.zeros(B, L, H, D)
    impl.do_kv_cache_update(
        SimpleNamespace(layer_name="draft.0"),
        tokens,
        tokens,
        (k_page, v_page),
        torch.zeros(B, L, dtype=torch.int64),
    )
    assert captured["key_cache"] is k_page
    assert captured["value_cache"] is v_page


def test_do_kv_cache_update_packed_page_hnd_layout(fa3, monkeypatch):
    impl, captured = _capture_write(fa3, monkeypatch, hnd=True)
    page = _packed_page()
    tokens = torch.zeros(B, L, H, D)
    impl.do_kv_cache_update(
        SimpleNamespace(layer_name="draft.0"),
        tokens,
        tokens,
        page,
        torch.zeros(B, L, dtype=torch.int64),
    )
    assert torch.equal(captured["key_cache"], page[..., :D])
    assert torch.equal(captured["value_cache"], page[..., D:])


def test_forward_packed_page_presents_bnd_to_fa3(fa3, monkeypatch):
    monkeypatch.setattr(fa3, "_uses_hnd_kv_cache", lambda config=None: False)
    impl = _impl(fa3, hnd=False)
    captured = {}

    def fake_fwd(query, k_cache, v_cache, **kwargs):
        captured["k_cache"] = k_cache
        captured["v_cache"] = v_cache
        return torch.zeros(query.shape[0], query.shape[1], query.shape[2])

    monkeypatch.setattr(fa3, "flash_attn_with_kvcache", fake_fwd)
    monkeypatch.setattr(fa3, "attention_transfer_window", nullcontext)
    query = torch.zeros(B, 16, D)
    page = _packed_page()
    metadata = SimpleNamespace(
        slot_mapping=torch.zeros(B, dtype=torch.int64),
        pcp_partitioned=False,
        num_actual_tokens=B,
        seq_lens=torch.tensor([L, L]),
        block_tables=torch.zeros(B, 1, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1, 2]),
        max_query_len=1,
        causal=True,
        scheduler_metadata={(16, H, D, torch.float32, 0.125, 0.0, None): torch.tensor([0])},
    )
    output = torch.zeros(B, 16, D)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    impl.forward(layer, query, None, None, page, metadata, output=output)
    assert captured["k_cache"].shape == (B, L, H, D)
    assert torch.equal(captured["k_cache"], page[..., :D].transpose(1, 2))
    assert torch.equal(captured["v_cache"], page[..., D:].transpose(1, 2))
