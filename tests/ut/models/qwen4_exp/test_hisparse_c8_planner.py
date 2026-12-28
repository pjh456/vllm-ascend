# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for QSA C8 HiSparse transfer validation and cache planning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheGroupRole, MLAAttentionSpec, SparseCacheRole

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.models.qwen4_exp import hisparse_indexer, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAIndexerFormat, QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.cache_config import (
    get_qsa_hisparse_kv_cache_groups,
    is_qsa_hisparse_enabled,
    preserve_qsa_pd_indexer_pages,
    validate_qsa_c8_hisparse_transfer,
)


def _transfer(role: str, backend: str, layerwise: bool) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": role},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_connector_extra_config": {
                        "transfer_backend": backend,
                        "use_layerwise": layerwise,
                    },
                },
            ]
        },
    )


@pytest.mark.parametrize(
    ("role", "backend", "layerwise", "allowed"),
    [
        ("kv_consumer", "memfabric", False, True),
        ("kv_producer", "memfabric", False, False),
        ("kv_both", "memfabric", False, False),
        ("kv_consumer", "mooncake", False, False),
        ("kv_consumer", "memfabric", True, False),
    ],
)
def test_validate_qsa_c8_hisparse_transfer(role, backend, layerwise, allowed):
    config = SimpleNamespace(kv_transfer_config=_transfer(role, backend, layerwise))
    if allowed:
        validate_qsa_c8_hisparse_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match="Decode-side Mooncake MemFabric Pull"):
            validate_qsa_c8_hisparse_transfer(config)


@pytest.mark.parametrize(("role", "allowed"), [("kv_both", True), ("kv_consumer", False), ("kv_producer", False)])
def test_validate_qsa_c8_hisparse_standalone_transfer(role, allowed):
    config = SimpleNamespace(kv_transfer_config=KVTransferConfig(kv_connector="HiSparseConnector", kv_role=role))
    if allowed:
        validate_qsa_c8_hisparse_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match="Decode-side Mooncake MemFabric Pull"):
            validate_qsa_c8_hisparse_transfer(config)


def test_a2_int8_c8_format_validation_is_not_rejected(monkeypatch):
    from vllm_ascend.device import hardware_profile
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.models.qwen4_exp import c8_formats

    monkeypatch.setattr(c8_formats.torch, "npu", SimpleNamespace(is_available=lambda: True), raising=False)
    monkeypatch.setattr(
        c8_formats,
        "get_current_hardware_profile",
        lambda: hardware_profile.get_hardware_profile(AscendDeviceType.A2),
    )
    c8_formats.validate_qsa_format_hardware_support(QSAKVCacheFormat.INT8_C8, QSAIndexerFormat.INT8_DYNAMIC)
    assert hardware_profile.get_hardware_profile(AscendDeviceType.A2).supports(
        hardware_profile.HardwareCapability.INT8_QLI_V2_REQUEST_BATCHED_DECODE
    )
    assert not hardware_profile.get_hardware_profile(AscendDeviceType.A2).supports(
        hardware_profile.HardwareCapability.QSA_INT8_C8_DECODE_CHUNK64
    )


def _qsa_config() -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
        kv_transfer_config=_transfer("kv_consumer", "memfabric", False),
    )


@pytest.mark.parametrize("layerwise", [False, True])
def test_preserve_qsa_pd_indexer_pages(layerwise):
    name = "model.layers.3.self_attn.indexer.compressed_key_cache"
    original = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.int8,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    configs = make_layer_cache_configs({name: original})
    group = KVCacheGroup.from_layers(configs, role=KVCacheGroupRole.HISPARSE_INDEXER)
    packed = replace(group, block_size=1152, kv_cache_specs={name: replace(original, block_size=1152)})
    config = _qsa_config()
    config.kv_transfer_config = _transfer("kv_consumer", "memfabric", layerwise)
    result = preserve_qsa_pd_indexer_pages(config, [packed], configs)
    assert result[0] == group
    config.kv_transfer_config = _transfer("kv_consumer", "mooncake", False)
    assert preserve_qsa_pd_indexer_pages(config, [packed], configs)[0] == packed


def _compact_groups():
    page_bytes = 32 * 132
    slot_bytes = 1_704_352
    source = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.bfloat16,
        state_content_bytes=544,
        cache_role=SparseCacheRole.SPARSE,
    )
    index = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.int8,
        tokens_per_state=4,
        block_stride_alignment=MultipleOf(128),
        cache_role=SparseCacheRole.INDEXER,
    )
    regular = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
        page_size_padded=slot_bytes,
        block_stride_alignment=544,
    )
    groups = [
        KVCacheGroup.from_layers(make_layer_cache_configs({"qsa": source}), host_resident=True),
        KVCacheGroup.from_layers(
            make_layer_cache_configs({f"layer{i}.indexer.compressed_key_cache": index for i in range(12)}),
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
        KVCacheGroup.from_layers(make_layer_cache_configs({"regular": regular})),
    ]
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=SimpleNamespace(kv_cache_layout=None),
    )
    return groups, config, page_bytes, slot_bytes


def test_compact_qsa_hisparse_indexer_layout_and_fallback():
    groups, config, page_bytes, slot_bytes = _compact_groups()
    compact = hisparse_indexer.compact_qsa_hisparse_indexer(config, groups)
    assert compact is not groups
    assert [group.block_size for group in compact] == [128, 256, 128]
    assert compact[0] is groups[0] and compact[2] is groups[2]
    indexer = compact[1]
    assert indexer.page_size_bytes == 12 * 2 * page_bytes
    assert isinstance(next(iter(indexer.kv_cache_specs.values())), hisparse_indexer.CompactQSAHiSparseIndexerSpec)
    small = groups[:2]
    assert hisparse_indexer.compact_qsa_hisparse_indexer(config, small) is small
    config.speculative_config = SimpleNamespace()
    assert hisparse_indexer.compact_qsa_hisparse_indexer(config, groups) is groups

    # Binding splits each manager block into two affine 128-token kernel pages.
    num_blocks = 4
    group = compact[1]
    kv_cache_config = SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=[group])
    caches = {
        name: torch.arange(num_blocks * 64 * 132, dtype=torch.int8).reshape(num_blocks, 1, 64, 132)
        for name in group.layer_names
    }
    hisparse_indexer.bind_compact_qsa_hisparse_indexer(kv_cache_config, caches)
    any_name = group.layer_names[0]
    assert caches[any_name].shape == (2 * num_blocks, 1, 32, 132)
    assert caches[any_name].stride(0) == 32 * 132


def test_qsa_c8_hisparse_carrier_spec(monkeypatch):
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.qsa_kv_format = QSAKVCacheFormat.INT8_C8
    layer.num_kv_heads = 1
    layer.head_dim = 256
    layer.hisparse_cache = object()
    layer.index_group = SimpleNamespace(logical_topk_indices=torch.empty(1, 2051, dtype=torch.int32))
    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=256,
        dtype=torch.int8,
    )
    layer_config = make_layer_cache_configs({"dummy": spec})["dummy"]
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAAttention,
        "get_kv_cache_config",
        lambda self, vllm_config: layer_config,
    )
    result = layer.get_kv_cache_config(SimpleNamespace(cache_config=SimpleNamespace()))
    carrier = result.spec
    assert carrier.dtype is torch.bfloat16
    assert carrier.head_size_v == 0
    assert carrier.state_content_bytes == 544
    assert carrier.page_size_bytes == 128 * 544
    assert carrier.block_stride_alignment == 544
    assert carrier.cache_role is SparseCacheRole.SPARSE
    assert carrier.topk_buffer_width == 2051 and carrier.is_index_group_leader


@pytest.mark.parametrize(
    ("model_type", "hisparse_cfg", "expected"),
    [
        ("qwen4_exp", object(), True),
        ("qwen4_exp_mtp", object(), True),
        ("qwen4_exp_mtp", None, False),
        ("qwen3_5", object(), False),
    ],
)
def test_is_qsa_hisparse_enabled_includes_mtp_draft(model_type, hisparse_cfg, expected):
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=hisparse_cfg),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )
    assert is_qsa_hisparse_enabled(cfg) is expected


@pytest.mark.parametrize(
    ("indexer_block_size", "indexer_alignment", "expected_group_bs", "kernel_bs"),
    [
        (128, MultipleOf(128), 1280, 128),
        (512, MultipleOf(512), 1024, 512),
    ],
)
def test_heterogeneous_qsa_hisparse_mtp_groups_map_to_kernel_blocks(
    indexer_block_size, indexer_alignment, expected_group_bs, kernel_bs
):
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.hisparse.layout import get_hisparse_kv_cache_config
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import AttentionGroup, allocate_kv_cache

    c8_source = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.bfloat16,
        state_content_bytes=544,
        block_stride_alignment=544,
        cache_role=SparseCacheRole.SPARSE,
        topk_buffer_width=2051,
        is_index_group_leader=True,
    )
    c8_indexer = MLAAttentionSpec(
        block_size=indexer_block_size,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.int8,
        tokens_per_state=4,
        block_stride_alignment=indexer_alignment,
        cache_role=SparseCacheRole.INDEXER,
    )
    bf16_mtp_source = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=256,
        dtype=torch.bfloat16,
        block_stride_alignment=1024,
        cache_role=SparseCacheRole.SPARSE,
        topk_buffer_width=2051,
        is_index_group_leader=True,
    )
    bf16_mtp_indexer = MLAAttentionSpec(
        block_size=indexer_block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        block_stride_alignment=indexer_alignment,
        cache_role=SparseCacheRole.INDEXER,
    )
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    for idx in range(10):
        layer_configs.update(
            make_layer_cache_configs(
                {
                    f"model.layers.{idx}.self_attn": c8_source,
                    f"model.layers.{idx}.self_attn.indexer.compressed_key_cache": c8_indexer,
                }
            )
        )
    mtp_entries = make_layer_cache_configs(
        {
            "mtp.layers.40.self_attn": bf16_mtp_source,
            "mtp.layers.40.self_attn.indexer.compressed_key_cache": bf16_mtp_indexer,
        }
    )
    for name, lc in mtp_entries.items():
        layer_configs[name] = replace(lc, is_draft=True)
    mamba = MambaSpec(
        shapes=((4, 128, 128), (4, 2048)),
        dtypes=(torch.float32, torch.bfloat16),
        block_size=307200,
        page_size_padded=532480,
    )
    layer_configs["model.layers.0.linear_attn"] = MambaManager.layer_config(mamba)

    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig(eager_host_mirror=True)),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(index_topk=2048),
            max_model_len=307200,
            get_total_num_kv_heads=lambda: 2,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        parallel_config=SimpleNamespace(tensor_parallel_size=8, data_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False, max_num_seqs=32),
        cache_config=SimpleNamespace(
            kv_cache_layout=None,
            enable_prefix_caching=False,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
            prefix_cache_retention_interval=None,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 32, "transfer_backend": "memfabric"},
        ),
    )

    groups = get_qsa_hisparse_kv_cache_groups(vllm_config, layer_configs)
    assert groups is not None
    indexer_group = next(g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER)
    assert indexer_group.block_size == expected_group_bs
    device_groups = [g for g in groups if not g.host_resident]
    assert _get_kv_cache_bytes_per_block(device_groups, KVCacheLayout.BLNHC) == 539648
    kv_cfg = get_hisparse_kv_cache_config(vllm_config, groups, num_blocks=4, host_budget=32 * 2**30)
    device_cfg = replace(kv_cfg, kv_cache_tensors=[t for t in kv_cfg.kv_cache_tensors if not t.host_resident])
    caches = allocate_kv_cache(device_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)

    for layer_name in (
        "model.layers.0.self_attn.indexer.compressed_key_cache",
        "mtp.layers.40.self_attn.indexer.compressed_key_cache",
    ):
        spec = indexer_group.kv_cache_specs[layer_name]
        ag = AttentionGroup(qsa.AscendQSACompressedKeyBackend, [layer_name], spec, 1)
        ag.kernel_block_size = kernel_bs
        mapped = ag.map_kv_cache_to_kernel_blocks(caches[layer_name])
        assert mapped.shape[-2] == kernel_bs // 4
