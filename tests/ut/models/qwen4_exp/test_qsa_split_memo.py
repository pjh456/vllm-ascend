# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for QSA indexer split memoization and MambaHybrid step caches."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.worker.v2.model_states import mamba_hybrid


def test_qsa_state_builder_shares_split_across_cache_groups(monkeypatch) -> None:
    """Every QSA indexer cache group in a step reuses one decode/prefill split,
    and in-place updates to query_start_loc_cpu invalidate the memo."""
    split_calls = []
    real_split = qsa.split_decodes_and_prefills

    def counting_split(*args, **kwargs):
        split_calls.append(args)
        return real_split(*args, **kwargs)

    monkeypatch.setattr(qsa, "split_decodes_and_prefills", counting_split)
    monkeypatch.setattr(qsa.AscendQSAStateMetadataBuilder, "_split_memo", None)

    query_start_loc_cpu = torch.zeros(4, dtype=torch.int32)
    steps = [
        ([3, 3, 10], (2, 1, 6, 10, 3)),
        ([3, 3, 10], (2, 1, 6, 10, 3)),
        ([10, 3, 3], (0, 3, 0, 16, 0)),
        ([3, 10, 3], (1, 2, 3, 13, 3)),
    ]
    expected_calls = 0
    previous = None
    for query_lens, expected in steps:
        query_start_loc_cpu[1:] = torch.tensor(query_lens, dtype=torch.int32).cumsum(0)
        common = CommonAttentionMetadata(
            query_start_loc=query_start_loc_cpu.clone(),
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=torch.full((3,), 100, dtype=torch.int32),
            num_reqs=3,
            num_actual_tokens=16,
            max_query_len=10,
            max_seq_len=100,
            block_table_tensor=torch.zeros(3, 4, dtype=torch.int32),
            slot_mapping=torch.zeros(16, dtype=torch.int64),
        )
        # Simulate 3 distinct QSA indexer cache groups in the same step.
        for _ in range(3):
            assert qsa.AscendQSAStateMetadataBuilder._compute_decode_prefill_split(common, 3) == expected
        if query_lens != previous:
            expected_calls += 1
        previous = query_lens
        assert len(split_calls) == expected_calls


def test_ascend_mamba_hybrid_metadata_shares_is_prefilling_view() -> None:
    """Every KV cache group of a step shares one is_prefilling slice view."""
    is_prefilling = torch.tensor([True, False, True, False])
    metadata = mamba_hybrid._AscendMambaHybridAttnMetadata(is_prefilling=is_prefilling)
    metadata.mamba_prefill_checkpoints = {1: {0: (16, 7)}}

    views = [metadata.get_extra_common_attn_kwargs(group_id, 2)["is_prefilling"] for group_id in range(3)]
    assert views[1] is views[0] and views[2] is views[0]
    assert views[0].data_ptr() == is_prefilling.data_ptr()
    assert views[0].tolist() == [True, False]
    assert metadata.get_extra_common_attn_kwargs(1, 2)["mamba_prefill_checkpoints"] == {0: (16, 7)}
    assert "mamba_prefill_checkpoints" not in metadata.get_extra_common_attn_kwargs(0, 2)

    assert metadata.get_extra_common_attn_kwargs(0, 3)["is_prefilling"].tolist() == [True, False, True]
    full_view = metadata.get_extra_common_attn_kwargs(0, 4)["is_prefilling"]
    assert full_view is is_prefilling

    metadata.is_prefilling = torch.tensor([False, True, True, True])
    assert metadata.get_extra_common_attn_kwargs(0, 3)["is_prefilling"].tolist() == [False, True, True]


def test_mamba_hybrid_caches_gdn_group_partition_across_steps(monkeypatch) -> None:
    """Repeated steps with the same attn_groups object skip rescanning GDN groups."""
    partition_calls = 0

    def counting_partition(attn_groups):
        nonlocal partition_calls
        partition_calls += 1
        return attn_groups, []

    monkeypatch.setattr(mamba_hybrid, "_partition_gdn_groups", counting_partition)
    monkeypatch.setattr(mamba_hybrid, "build_attn_metadata", lambda **kwargs: {})

    state = mamba_hybrid.AscendMambaHybridModelState.__new__(mamba_hybrid.AscendMambaHybridModelState)
    state.model_config = SimpleNamespace(max_model_len=128)
    state.vllm_config = SimpleNamespace(
        num_scheduled_spec_tokens=0,
        parallel_config=SimpleNamespace(),
        model_config=state.model_config,
    )
    state.prefix_caching = False
    state._xlite_graph_enabled = False
    state.with_idle_dp_attn_metadata = lambda m: m

    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=1,
        num_tokens_after_padding=1,
        is_dummy=False,
        is_prefilling_np=np.array([False]),
        prefill_runs_as_decode_np=None,
        mamba_prefill_checkpoints=None,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        seq_lens_np=np.array([8], dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.tensor([7], dtype=torch.int64),
        attn_state=None,
    )
    groups_a = [[object()], [object()]]
    groups_b = [[object()], [object()]]

    state._build_attn_metadata_for_batch(
        batch, CUDAGraphMode.NONE, (), torch.empty(0), groups_a, SimpleNamespace(), False, use_pcp_padding=False
    )
    state._build_attn_metadata_for_batch(
        batch, CUDAGraphMode.NONE, (), torch.empty(0), groups_a, SimpleNamespace(), False, use_pcp_padding=False
    )
    assert partition_calls == 1

    state._build_attn_metadata_for_batch(
        batch, CUDAGraphMode.NONE, (), torch.empty(0), groups_b, SimpleNamespace(), False, use_pcp_padding=False
    )
    assert partition_calls == 2
