# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for QSA C8 HiSparse PD pull adaptation."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import (
    make_circular_spec,
    make_full_spec,
    make_mamba_spec,
    make_pp_metadata,
    make_sfa_indexer_spec,
)
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_pull_worker import make_thread
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _HiSparseMooncakePullConnector,
    _HiSparsePDWorker,
    _HiSparsePullThread,
    _QSAC8Layer,
    validate_hisparse_pd_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks
from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec, QSAKVCacheFormat, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.hisparse_indexer import CompactQSAHiSparseIndexerSpec


def _flatten(local, peer, sizes):
    return (
        concat_uint64_chunks(local).tolist(),
        concat_uint64_chunks(peer).tolist(),
        concat_uint64_chunks(sizes).tolist(),
    )


def _c8_thread(*, local_blocks=2, local_scale=2, tokens=128, head_dim=256):
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, head_dim)
    local_buffer = ctypes.create_string_buffer(local_blocks * tokens * row_bytes)
    thread = _HiSparsePullThread.__new__(_HiSparsePullThread)
    thread._qsa = True
    thread._qsa_c8_layers = {0: _QSAC8Layer(QSAKVCacheFormat.INT8_C8, head_dim, 1)}
    thread.tp_rank, thread.tp_size = 0, 4
    thread.pcp_size, thread.dcp_size = 1, 1
    thread.group_indices = [0]
    thread.spec_indices = [0]
    thread.kv_cache_specs = [make_full_spec(block_size=tokens)]
    thread.kv_cache_config = NS(
        host_resident=True,
        hisparse_host_num_blocks=local_blocks,
        kv_cache_groups=[NS(host_resident=True)],
    )
    thread.kv_caches_base_addr = [[ctypes.addressof(local_buffer)]]
    thread.block_lens = [[tokens * row_bytes]]
    thread.block_strides = [[tokens * row_bytes]]
    thread.layer_block_sizes = [tokens * local_scale]
    thread.block_size_scales = [[local_scale]]
    return thread, local_buffer, row_bytes


def test_current_4d_hnd_scale_shape_transfers_as_three_components():
    spec = QSAInt8C8Spec(block_size=128, num_kv_heads=1, head_size=256, dtype=torch.int8)
    key = torch.empty((3, 1, 128, 256), dtype=torch.int8)
    scales = torch.empty((3, 1, 128, 1), dtype=torch.float32)
    assert MooncakeBaseConnectorWorker._get_transfer_block_shape(spec, key, "BLNHC") == (1, 128, 256)
    assert MooncakeBaseConnectorWorker._get_transfer_block_shape(spec, scales, "BLNHC") == (1, 128, 1)


def test_qsa_c8_pull_components_accept_current_4d_scale_shape():
    thread, _, row_bytes = _c8_thread()
    dim, tokens = 256, 128
    bases = [0x1000, 0x2000, 0x3000]
    strides = [tokens * dim + 11, tokens * dim + 13, tokens * 4 + 17]
    shapes = [(1, tokens, dim), (1, tokens, dim), (1, tokens, 1)]
    lens = [tokens * dim, tokens * dim, tokens * 4]
    remote = NS(
        layer_block_sizes=[tokens * 4],
        block_size_scales=[[4, 4, 4]],
        block_lens=[lens],
        block_strides=[strides],
        block_shapes=[shapes],
    )
    got_tokens, got_row_bytes, components = thread._qsa_c8_host_pull_components(
        thread._qsa_c8_layers[0], 0, 0, bases, remote
    )
    assert got_tokens == tokens and got_row_bytes == row_bytes
    assert components == [
        (bases[0], strides[0], dim, 0),
        (bases[1], strides[1], dim, dim),
        (bases[2], strides[2], 4, 2 * dim),
    ]
    # A 2D scale shape is normalized to the same logical shape.
    remote.block_shapes[0][2] = (1, tokens)
    assert thread._qsa_c8_host_pull_components(thread._qsa_c8_layers[0], 0, 0, bases, remote)[0] == tokens
    remote.block_shapes[0][2] = (tokens, 2)
    with pytest.raises(ValueError, match="producer components do not match"):
        thread._qsa_c8_host_pull_components(thread._qsa_c8_layers[0], 0, 0, bases, remote)


def test_qsa_c8_pull_topology_and_rank_override():
    thread, _, _ = _c8_thread()
    thread.tp_rank = 1
    assert thread._get_layer_remote_tp_rank_groups(0, 0, None, None, 1, 4, 1) == [[1]]
    with pytest.raises(ValueError, match="matching P/D TP"):
        thread._get_layer_remote_tp_rank_groups(0, 0, None, None, 1, 8, 1)
    with pytest.raises(ValueError, match="P/D DCP=1"):
        thread._get_layer_remote_tp_rank_groups(0, 0, None, None, 1, 4, 2)
    thread.pcp_size = 2
    with pytest.raises(ValueError, match="matching P/D TP"):
        thread._validate_qsa_c8_pull_topology(1, 4, 1)


def test_qsa_c8_pull_reorder_builds_token_rows_and_zeros_padding():
    tokens, dim = 128, 256
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, dim)
    k_data = bytes((i % 251) for i in range(tokens * dim))
    v_data = bytes(((i + 17) % 251) for i in range(tokens * dim))
    s_data = bytes(((i + 31) % 251) for i in range(tokens * 4))
    buf = ctypes.create_string_buffer(tokens * row_bytes)
    base = ctypes.addressof(buf)
    ctypes.memmove(base, k_data, len(k_data))
    ctypes.memmove(base + len(k_data), v_data, len(v_data))
    ctypes.memmove(base + 2 * len(k_data), s_data, len(s_data))
    _HiSparsePullThread._reorder_host_pages({base: (tokens, row_bytes, 1, ((dim, 0), (dim, dim), (4, 2 * dim)), False)})
    expected = b"".join(
        k_data[t * dim : (t + 1) * dim]
        + v_data[t * dim : (t + 1) * dim]
        + s_data[t * 4 : (t + 1) * 4]
        + b"\x00" * (row_bytes - 2 * dim - 4)
        for t in range(tokens)
    )
    assert buf.raw[: tokens * row_bytes] == expected


def test_qsa_c8_pull_reads_components_and_checks_rank_and_bounds():
    thread, local_buffer, row_bytes = _c8_thread(local_blocks=2, local_scale=2)
    tokens, dim = 128, 256
    lens = [tokens * dim, tokens * dim, tokens * 4]
    strides = [tokens * dim + 11, tokens * dim + 13, tokens * 4 + 17]
    shapes = [(1, tokens, dim), (1, tokens, dim), (1, tokens, 1)]
    remote_buffers = [ctypes.create_string_buffer(stride) for stride in strides]
    bases = [ctypes.addressof(buffer) for buffer in remote_buffers]
    remote = make_pp_metadata(
        layer_names=["layer0"],
        layer_block_sizes=[tokens * 4],
        block_size_scales=[[4, 4, 4]],
        block_shapes=[shapes],
        block_lens=[lens],
        block_strides=[strides],
        tp_base_addrs={0: [bases]},
    )
    local, peer, sizes = [], [], []
    callback = thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 4, 1, {(0, 0): [("req", [0], [1])]}, remote, local, peer, sizes
    )
    assert callback is not None
    local_addrs, remote_addrs, lengths = _flatten(local, peer, sizes)
    local_base = thread.kv_caches_base_addr[0][0]
    assert local_addrs == [local_base, local_base + tokens * dim, local_base + 2 * tokens * dim]
    assert remote_addrs == [base + stride for base, stride in zip(bases, strides, strict=True)]
    assert lengths == lens
    assert thread.group_indices == [0]

    # Simulate the MemFabric READ then run the reorder callback.
    payloads = [
        bytes((i % 251) for i in range(tokens * dim)),
        bytes(((i + 13) % 251) for i in range(tokens * dim)),
        bytes(((i + 29) % 251) for i in range(tokens * 4)),
    ]
    for dst, payload in zip(local_addrs, payloads, strict=True):
        ctypes.memmove(dst, payload, len(payload))
    callback()
    page = local_buffer.raw[: tokens * row_bytes]
    assert len(page) == tokens * row_bytes
    assert page[:dim] == payloads[0][:dim]

    with pytest.raises(ValueError, match="matching producer TP rank"):
        thread._append_spec_transfer_addresses(0, 0, 1, 1, 4, 1, {(0, 0): [("req", [0], [1])]}, remote, [], [], [])
    with pytest.raises(ValueError, match="outside the advertised page pool"):
        thread._append_spec_transfer_addresses(0, 0, 0, 1, 4, 1, {(0, 0): [("req", [99], [1])]}, remote, [], [], [])


def test_qsa_compact_indexer_pull_block_mapping():
    spec = CompactQSAHiSparseIndexerSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.int8,
        tokens_per_state=4,
    )
    thread = make_thread()

    def map_pages(prompt, already_computed=0, include_last_prompt_token=True):
        return thread._compute_group_block_ids(
            request_id="request",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=256,
            remote_block_size=1664,
            local_group_block_ids=[2, 1, 3],
            local_full_group_block_ids=[2, 1, 3],
            remote_group_block_ids=[0],
            local_num_prompt_tokens=prompt,
            remote_num_prompt_tokens=prompt,
            num_computed_tokens=already_computed,
            local_block_size_scale=2,
            remote_block_size_scale=13,
            spec=spec,
            selection_index=0,
            remote_interleave_size=128,
            include_last_prompt_token=include_last_prompt_token,
        )

    assert map_pages(513) == [(0, [4, 5, 2, 3, 6], [0, 1, 2, 3, 4])]
    assert map_pages(513, include_last_prompt_token=False) == [(0, [4, 5, 2, 3], [0, 1, 2, 3])]
    assert map_pages(514, already_computed=256) == [(0, [2, 3, 6], [2, 3, 4])]
    assert map_pages(512, already_computed=513) == []


@pytest.fixture
def qsa_pd_groups():
    return [
        KVCacheGroupSpec(["source"], make_full_spec(), host_resident=True, role="hisparse_source"),
        KVCacheGroupSpec(["indexer"], make_sfa_indexer_spec(), role=KVCacheGroupRole.HISPARSE_INDEXER),
        KVCacheGroupSpec(["ring"], make_circular_spec()),
        KVCacheGroupSpec(["gdn"], make_mamba_spec()),
    ]


@pytest.mark.parametrize("missing_state", ["ring", "gdn"])
def test_qsa_pd_requires_transferable_ring_and_gdn(qsa_pd_groups, missing_state):
    groups = [group for group in qsa_pd_groups if missing_state not in group.layer_names]
    groups.append(KVCacheGroupSpec(["unrelated"], make_full_spec()))
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hisparse_host_num_blocks=4,
        hisparse_shared_host_pool=False,
    )
    with pytest.raises(ValueError, match="raw-key ring and GDN state"):
        validate_hisparse_pd_config(NS(is_kv_consumer=True), config, qsa=True)


def test_qsa_pd_registers_rank_local_side_cache_views(qsa_pd_groups):
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._qsa = True
    source, ring = torch.empty(4, 1, 128, 16), torch.empty(2, 4, 1, 8)
    recurrent = (torch.empty(2, 8), torch.empty(2, 4))
    indexer = torch.empty(8, 32, 1, 8)
    worker.kv_cache_config = NS(host_group_ids=(0,), kv_cache_groups=qsa_pd_groups)
    worker.vllm_config = NS(
        compilation_config=NS(
            static_forward_context={
                "indexer": NS(kv_cache=indexer),
                "ring": NS(kv_cache=ring),
                "gdn": NS(kv_cache=recurrent),
            }
        )
    )
    indexer_manager_view = indexer.reshape(2, 128, 1, 8)
    caches = {
        "source": source,
        "indexer": indexer_manager_view,
        "ring": ring.transpose(1, 2),
        "gdn": torch.empty(2, 8),
    }
    worker._prepare_destination_caches(caches, {0, 1, 2, 3})
    assert caches["source"] is source
    # HEAD keeps the manager view for hisparse_indexer while validating kv_cache binding.
    assert caches["indexer"] is indexer_manager_view
    assert caches["ring"][0] is ring
    assert caches["gdn"] is recurrent
    del worker.vllm_config.compilation_config.static_forward_context["indexer"]
    with pytest.raises(RuntimeError, match="requires bound KV views for layer 'indexer'"):
        worker._prepare_destination_caches(caches, {0, 1, 2, 3})


def test_qsa_hisparse_pull_layout_and_worker_creation(qsa_pd_groups):
    config = NS(
        model_config=NS(hf_config=NS(model_type="qwen4_exp"), use_mla=False),
        attention_config=NS(hisparse_config=object()),
        kv_transfer_config=NS(is_kv_consumer=True, kv_connector_extra_config=None),
        parallel_config=NS(tensor_parallel_size=2),
    )
    assert _HiSparseMooncakePullConnector.get_required_kvcache_layout(config) is None
    config.attention_config.hisparse_config = None
    assert _HiSparseMooncakePullConnector.get_required_kvcache_layout(config) == "HND"

    connector = _HiSparseMooncakePullConnector.__new__(_HiSparseMooncakePullConnector)
    connector.engine_id = "consumer"
    connector.kv_transfer_config = NS(is_kv_consumer=True)
    config = NS(
        model_config=NS(hf_config=NS(model_type="qwen4_exp"), use_mla=False),
        attention_config=NS(hisparse_config=object()),
        kv_transfer_config=NS(is_kv_consumer=True, kv_connector_extra_config=None),
        parallel_config=NS(tensor_parallel_size=2),
    )
    cache = NS(kv_cache_groups=qsa_pd_groups, hisparse_host_num_blocks=4, hisparse_shared_host_pool=False)
    with patch.object(_HiSparsePDWorker, "__init__", return_value=None):
        assert isinstance(connector._create_worker(config, cache), _HiSparsePDWorker)
