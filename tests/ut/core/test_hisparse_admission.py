# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# ruff: noqa: E402

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.v1.hisparse.coordinator")

import torch
from vllm.config.attention import HiSparseConfig
from vllm.config.kv_events import KVEventsConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, HiSparseDeviceManager
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import get_group_layout, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import aligned_hisparse_allocation_config
from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views


def _device_managers(coordinator):
    return coordinator.device_managers


BLOCK_SIZE = 16


def _transfer_config(pool_connector):
    source = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 1},
    }
    if pool_connector is None:
        return KVTransferConfig(**source)
    pool = {"kv_connector": pool_connector, "kv_role": "kv_both"}
    if pool_connector == "AscendStoreConnector":
        pool["kv_connector_extra_config"] = {"backend": "memcache", "load_async": True}
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": [source, pool]},
    )


def _cache_configs(
    *,
    pool_connector="AscendStoreConnector",
    host_blocks=None,
    device_blocks=14,
    max_model_blocks=8,
    in_flight_blocks=2,
    block_size=BLOCK_SIZE,
    hot_units=1,
):
    # Register Core types before the combined builder adds its import-only spec.
    register_all_kvcache_specs(None)
    hf_text_config = SimpleNamespace(model_type="glm_moe_dsa", index_topk=16)
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig(device_buffer_size=2 * block_size)),
        model_config=SimpleNamespace(
            hf_config=hf_text_config,
            hf_text_config=hf_text_config,
            max_model_len=max_model_blocks * block_size,
            supports_kv_cache_grouping=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, decode_context_parallel_size=1, world_size=1),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=device_blocks,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=_transfer_config(pool_connector),
        max_in_flight_tokens=in_flight_blocks * block_size,
    )
    specs = {
        f"source{index}": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_index_group_leader=True,
            cache_role=SparseCacheRole.SPARSE,
        )
        for index in range(hot_units)
    }
    specs["indexer"] = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(
        config, {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    )
    cache = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=device_blocks)
    if host_blocks is not None:
        # Model the number of usable Host pages left after other requests.
        cache.hisparse_host_num_blocks = host_blocks
    return config, cache


def _cache_manager(config, cache):
    block_size = get_group_layout(cache.kv_cache_groups[0]).block_size
    scheduler_config = replace(cache, kv_cache_tensors=[])
    return KVCacheManager(
        scheduler_config,
        max_model_len=config.model_config.max_model_len,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        max_in_flight_tokens=config.max_in_flight_tokens,
        enable_caching=False,
    )


def test_hybrid_ascendstore_admission_replaces_resident_and_keeps_native_indexer():
    from tests.ut.core.test_kv_cache_config_builder import builder_inputs, make_hisparse_runtime, sparse_attention_specs
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
        AscendStoreHiSparseResidentSpec,
    )

    register_all_kvcache_specs(None)
    runtime = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    inputs = builder_inputs({**sparse_attention_specs(), "state": state})
    builder = AscendKVCacheConfigBuilder()

    runtime.kv_transfer_config = _transfer_config(None)
    source, indexer, resident, hot, recurrent = builder.get_kv_cache_groups(runtime, inputs)
    # Loading the same connector by module path does not change its KV access.
    runtime.kv_transfer_config.kv_connector_module_path = "vllm_ascend.hisparse.connector"
    assert builder.get_kv_cache_groups(runtime, inputs)[1] == indexer
    runtime.kv_transfer_config = _transfer_config("AscendStoreConnector")
    store_groups = builder.get_kv_cache_groups(runtime, inputs)

    store_source, store_indexer, store_resident, store_hot, store_recurrent = store_groups
    assert (store_source, store_hot, store_recurrent) == (source, hot, recurrent)
    assert store_indexer.layer_names == indexer.layer_names
    assert store_indexer.block_size == state.block_size == indexer.block_size
    assert indexer.page_size_bytes == store_indexer.page_size_bytes
    assert store_resident.layer_names == resident.layer_names
    assert not isinstance(get_group_layout(resident), AscendStoreHiSparseResidentSpec)
    assert isinstance(get_group_layout(store_resident), AscendStoreHiSparseResidentSpec)
    assert resident.manager_cls is HiSparseDeviceManager
    assert store_resident.manager_cls is AscendStoreHiSparseResidentManager


@pytest.mark.parametrize(("window", "sizing_pages", "hot_units"), [(0, 1, 1), (2, 3, 2), (8, 8, 1), (12, 8, 1)])
def test_registry_shares_the_spec_window_and_sizes_for_the_import_tail(window, sizing_pages, hot_units):
    config, cache = _cache_configs(in_flight_blocks=window, hot_units=hot_units)
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
    )

    managers = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    assert len(managers) == hot_units
    for manager in managers:
        assert type(manager) is AscendStoreHiSparseResidentManager
        group = cache.kv_cache_groups[manager.kv_cache_group_id]
        assert not group.enable_kv_transfer
        assert manager.max_admission_blocks_per_request == manager.max_admission_blocks(
            group.manager_config, group.block_size, config.max_in_flight_tokens, config.model_config.max_model_len
        )
        assert group.max_allocated_blocks_per_request(config) * group.page_size_bytes == (
            sizing_pages * group.page_size_bytes
        )
        assert manager.max_admission_blocks_per_request == min(window, 8)


@pytest.mark.parametrize(("window", "expected"), [(0, 0), (2, 2)])
def test_resident_admission_counts_existing_pages_before_partial_import(window, expected):
    block_size = 128
    config, cache = _cache_configs(block_size=block_size, in_flight_blocks=window)
    (manager,) = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    request_id = "running-request"
    manager.allocate_new_blocks(request_id, 4 * block_size, 4 * block_size)

    # The import ends inside four already resident pages; its tail needs no allocation.
    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            8 * block_size,
            (),
            2 * block_size,
            0,
            8 * block_size,
            apply_admission_cap=True,
        )
        == expected
    )


@pytest.mark.parametrize("device_sizes", [(), (128, 256)], ids=["no-device-tensors", "unequal-device-sizes"])
def test_slab_reservation_requires_one_shared_device_size(device_sizes):
    host_tensor = KVCacheTensor(64, ["host"], 0, 64, host_resident=True)
    tensors = [host_tensor] + [
        KVCacheTensor(size, [f"cache{index}"], 0, 128) for index, size in enumerate(device_sizes)
    ]
    cache = KVCacheConfig(1, tensors, [])
    with pytest.raises(ValueError, match="requires one shared device slab size"):
        aligned_hisparse_allocation_config(cache)
    assert cache.kv_cache_tensors is tensors


def test_slab_reservation_preserves_runner_config_on_failed_binding():
    _, cache = _cache_configs()
    tensors = cache.kv_cache_tensors
    device_tensor = next(tensor for tensor in tensors if not tensor.host_resident)
    # The Core runner deep-copies its config and binds the views on that copy.
    core_cache = deepcopy(aligned_hisparse_allocation_config(cache))
    with pytest.raises(ValueError, match="missing its reserved alignment padding"):
        assert core_cache.kv_cache_tensors[1].size > device_tensor.size
        name = device_tensor.layers[0]
        prepare_hisparse_cache_views(core_cache, {name: torch.empty(device_tensor.size, dtype=torch.int8)}, {})
    assert cache.kv_cache_tensors is tensors
    with pytest.raises(RuntimeError, match="slab alignment reservation"):
        prepare_hisparse_cache_views(cache, {}, {})


@pytest.mark.parametrize(
    ("tokens", "computed", "local", "admission", "tail_resident", "expected"),
    [
        (129, 32, 0, True, False, 3),  # Two window pages and a writable import tail.
        (129, 32, 0, False, False, 8),  # The per-step allocation remains uncapped.
        (129, 32, 0, True, True, 2),
        (129, 31, 16, True, False, 3),  # Unaligned external hit following a local hit.
        (33, 32, 0, True, False, 2),  # Uncached suffix already fits.
        (32, 32, 0, True, False, 1),  # Full external hit.
        (128, 32, 32, True, False, 0),  # Local-only hit.
        (128, 0, 0, True, False, 2),  # Cold request.
    ],
)
def test_registered_resident_admission(tokens, computed, local, admission, tail_resident, expected):
    config, cache = _cache_configs()
    (manager,) = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    request_id = "request"
    if tail_resident:
        manager.allocate_external_computed_blocks(request_id, local, computed - local)
    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            tokens,
            (),
            computed,
            local,
            tokens,
            apply_admission_cap=admission,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("pool_connector", "host_blocks", "admitted"),
    [
        pytest.param(None, None, False, id="core-baseline"),
        pytest.param("MooncakeConnector", None, False, id="other-connector"),
        pytest.param("AscendStoreConnector", 8, False, id="host-capacity-limit"),
        pytest.param("AscendStoreConnector", None, True, id="registered-partial-hit"),
    ],
)
def test_scheduler_cache_manager_admits_partial_import(pool_connector, host_blocks, admitted):
    config, cache = _cache_configs(pool_connector=pool_connector, host_blocks=host_blocks)
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
    )

    manager = _cache_manager(config, cache)
    (resident_manager,) = _device_managers(get_hisparse_coordinator(manager))
    expected_manager = (
        AscendStoreHiSparseResidentManager if pool_connector == "AscendStoreConnector" else HiSparseDeviceManager
    )
    assert type(resident_manager) is expected_manager
    request = Request(
        request_id="partial-hit",
        prompt_token_ids=list(range(8 * BLOCK_SIZE)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    result = manager.allocate_slots(
        request,
        num_new_tokens=0,
        num_external_computed_tokens=2 * BLOCK_SIZE,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )
    if admitted:
        assert result is not None
        source, indexer, resident, hot = manager.get_blocks(request.request_id).blocks
        assert len(source) == len(indexer) == len(resident) == len(hot) == 2
        assert resident[0].is_null and not resident[1].is_null
    else:
        assert result is None


def test_failed_resident_import_releases_reservation_and_can_retry_with_another_request():
    block = 128
    config, cache = _cache_configs(block_size=block, host_blocks=24, device_blocks=32)
    manager = _cache_manager(config, cache)
    coordinator = get_hisparse_coordinator(manager)
    (resident,) = _device_managers(coordinator)
    host = coordinator.host_manager
    assert host is not None
    pending_imports = coordinator._pending_import_tokens
    device_free = manager.block_pool.get_num_free_blocks()
    host_free = host.block_pool.get_num_free_blocks()
    requests = [Request(req_id, list(range(4 * block)), SamplingParams(max_tokens=1), None) for req_id in ("a", "b")]

    for request in requests:
        assert (
            manager.allocate_slots(
                request,
                num_new_tokens=0,
                num_external_computed_tokens=2 * block,
                delay_cache_blocks=True,
                full_sequence_must_fit=True,
            )
            is not None
        )
    assert set(pending_imports) == {request.request_id for request in requests}
    # Older Core releases keep the import ledger without a reservation counter.
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages > 0
    first, second = requests
    coordinator.finish_host_import(first.request_id, failed=True)
    manager.free(first)
    assert first.request_id not in host.req_to_blocks
    assert first.request_id not in resident.req_to_blocks
    assert set(pending_imports) == {second.request_id}
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages > 0
    assert second.request_id in host.req_to_blocks

    for computed in (0, block):
        first.num_computed_tokens = computed
        assert manager.allocate_slots(first, num_new_tokens=block, full_sequence_must_fit=True) is not None
        assert sum(not page.is_null for page in resident.get_residency_row(first.request_id)) <= (
            resident.max_admission_blocks_per_request
        )

    coordinator.finish_host_import(second.request_id, failed=True)
    for request in requests:
        manager.free(request)
        assert request.request_id not in coordinator.request_states
        assert request.request_id not in host.req_to_blocks
        assert request.request_id not in resident.req_to_blocks
    assert not pending_imports
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages == 0
    assert host.block_pool.get_num_free_blocks() == host_free
    assert manager.block_pool.get_num_free_blocks() == device_free


def test_hisparse_slab_padding_is_idempotent():
    _, cache = _cache_configs()
    aligned = aligned_hisparse_allocation_config(cache)
    repeated = aligned_hisparse_allocation_config(aligned)
    assert [t.size for t in repeated.kv_cache_tensors] == [t.size for t in aligned.kv_cache_tensors]
    assert [t.size for t in cache.kv_cache_tensors] != [t.size for t in aligned.kv_cache_tensors]


def test_packed_indexer_reuses_second_prompt_with_sparse_kda():
    from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes

    from tests.ut.core.test_kv_cache_config_builder import _hybrid_c8_inputs

    register_all_kvcache_specs(None)
    runtime, inputs = _hybrid_c8_inputs(24, 69, 795 * 1024, 131072, torch.float8_e4m3fn)
    runtime.max_in_flight_tokens = 2048
    runtime.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    config = KVCacheConfig(2048, [], groups, hisparse_host_num_blocks=2048, prefix_cache_retention_interval=0)
    block_size, hash_size = resolve_kv_cache_block_sizes(config, runtime)
    config.hash_block_size = hash_size
    config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(config, runtime, block_size, hash_size)
    manager = KVCacheManager(
        config,
        runtime.model_config.max_model_len,
        block_size,
        hash_size,
        max_in_flight_tokens=runtime.max_in_flight_tokens,
        enable_kv_cache_events=runtime.kv_events_config.enable_kv_cache_events,
    )

    coordinator = get_hisparse_coordinator(manager)

    def request(req_id):
        hashes = [i.to_bytes(4, "big") for i in range(4096 // hash_size)]
        return Request(req_id, list(range(4096)), SamplingParams(max_tokens=512), None, block_hashes=hashes)

    # Replay the 2048-token scheduler budget. Ascend KDA only emits state
    # at chunk ends, so there is no checkpoint at the 256-token grid's 3840.
    first = request("first")
    for chunk in (2048, 1920, 128):
        manager.new_step_starts()
        assert manager.allocate_slots(first, chunk) is not None
        first.num_computed_tokens += chunk
        coordinator.advance_scheduled([(first.request_id, first.num_computed_tokens)])
        command = coordinator.build_transfer_command()
        completed = {t.transfer_id: 1 for t in command.page_transfers}
        coordinator.update_transfers(completed, completed)
    manager.free(first)
    manager.new_step_starts()
    # Check before a second prefill can create the missing shared checkpoint.
    _, hit, _ = manager.get_computed_blocks(request("second"))
    assert hit == 3968
    assert groups[1].blocks_per_slab == 2

    # Each logical page must publish its own hash. Reusing the slabs after
    # draining the device queue must publish removals into the new queue.
    def indexer_hashes(event_type):
        return [
            h
            for event in manager.take_events()
            if isinstance(event, event_type) and event.group_idx == 1
            for h in event.block_hashes
        ]

    stored = indexer_hashes(BlockStored)
    assert stored == [maybe_convert_block_hash(h) for h in first.block_hashes]
    pool = manager.block_pool
    slabs = pool.get_new_blocks(pool.get_num_free_blocks())
    assert sorted(indexer_hashes(BlockRemoved)) == sorted(stored)
    pool.free_blocks(slabs)


def _packed_indexer(slab_budget):
    from vllm.v1.core.block_pool import BlockPool

    from tests.ut.core.test_kv_cache_config_builder import _hybrid_c8_inputs

    register_all_kvcache_specs(None)
    runtime, inputs = _hybrid_c8_inputs(24, 69, 795 * 1024, 131072, torch.float8_e4m3fn)
    _, indexer, *others = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    reserved = sum(g.max_allocated_blocks_per_request(runtime) for g in others)
    # 69 recurrent groups, three 8-page chunks with two pinned tail pages each, and three Hot groups.
    assert indexer.manager_config.params.other_blocks == reserved == 69 * 2 + 3 * (8 + 2) + 3 * 32
    assert indexer.blocks_per_slab == 2
    device = BlockPool(1 + reserved + slab_budget, True, 128)
    return indexer.manager_cls(
        kv_cache_group=indexer,
        block_pool=device,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=128,
        needs_kv_cache_zeroing=True,
    )


@pytest.mark.parametrize(("slab_budget", "expected_hit", "expected_cost"), [(2, 0, 2), (3, 384, 3)])
def test_packed_indexer_branch_admission(slab_budget, expected_hit, expected_cost):
    manager = _packed_indexer(slab_budget)
    pool = manager.block_pool
    device = pool.device
    # Physically occupy the other groups' budget too. An extra slab cannot
    # be borrowed from KDA/Resident/Hot when only two are available.
    others = device.get_new_blocks(manager.manager_config.params.other_blocks)
    pages = manager.allocate_new_blocks("a", 512, 512)
    assert len(manager.take_new_block_ids()) == 2
    request = Request("a", list(range(512)), SamplingParams(max_tokens=1), None, block_hashes=[b"a", b"b", b"c", b"d"])
    pool.cache_full_blocks(request, pages, 0, 4, 128, 1)
    device.free_blocks(manager.pop_blocks_for_free("a"))
    assert device.get_num_free_blocks() == slab_budget

    # A divergent fourth page cannot overwrite page d. With space for
    # three slabs the first three pages must still hit at native granularity.
    (hits,), length = manager.find_longest_cache_hit(
        [b"a", b"b", b"c", b"e"], 511, [1], pool, 128, manager.manager_config, 128, num_request_tokens=512
    )
    assert length == expected_hit
    assert manager.get_num_blocks_to_allocate("b", 512, hits, length, length, 512) == expected_cost
    manager.add_local_computed_blocks("b", hits, length, 0)
    manager.allocate_new_blocks("b", 512, 512)
    assert device.get_num_free_blocks() == slab_budget - expected_cost
    assert len(manager.take_new_block_ids()) == (1 if length else 2)
    if length:
        assert manager.req_to_blocks["b"][3] is not pages[3]
        assert pool.get_cached_block(b"d", [1]) == [pages[3]]
    device.free_blocks(manager.pop_blocks_for_free("b"))
    device.free_blocks(others)
    assert device.reset_prefix_cache()
    assert pool.get_cached_block(b"a", [1]) is None


def test_packed_indexer_tail_shared_hit_and_delayed_free():
    manager = _packed_indexer(3)
    pool = manager.block_pool
    device = pool.device
    free = device.get_num_free_blocks()
    (first,) = manager.allocate_new_blocks("a", 128, 128)
    (slab,) = manager.take_new_block_ids()
    assert first.block_id == 2 * slab
    assert manager.get_num_blocks_to_allocate("a", 256, [], 128, 128, 256) == 0
    (last,) = manager.allocate_new_blocks("a", 256, 256)
    assert last.block_id == first.block_id + 1
    assert not manager.take_new_block_ids()
    request = Request("a", list(range(256)), SamplingParams(max_tokens=1), None, block_hashes=[b"a", b"b"])
    pool.cache_full_blocks(request, [first, last], 0, 2, 128, 1)
    assert manager.get_num_blocks_to_allocate("b", 128, [first], 128, 128, 128) == 0
    manager.add_local_computed_blocks("b", [first], 128, 0)
    held = manager.pop_blocks_for_free("a")
    device.free_blocks(manager.pop_blocks_for_free("b"))
    assert device.get_num_free_blocks() == free - 1
    device.free_blocks(held)
    assert device.get_num_free_blocks() == free
    assert manager.get_num_blocks_to_allocate("c", 256, [first, last], 256, 256, 256) == 1
    other = device.get_new_blocks(free)
    assert pool.get_cached_block(b"a", [1]) is None
    assert pool.get_cached_block(b"b", [1]) is None
    device.free_blocks(other)


@pytest.mark.parametrize(("alignment", "expected"), [(128, 128), (256, 0)])
def test_packed_indexer_trims_fragmented_hits_at_aligned_boundaries(alignment, expected):
    manager = _packed_indexer(3)
    pool = manager.block_pool
    # One cached page from each of two different slabs. Neither tail is
    # writable. Two hit pages plus three new pages would cost four slabs.
    pages = manager.allocate_new_blocks("a", 512, 512)
    request = Request("a", list(range(256)), SamplingParams(max_tokens=1), None, block_hashes=[b"a", b"b"])
    pool.cache_full_blocks(request, pages[::2], 0, 2, 128, 1)
    pool.device.free_blocks(manager.pop_blocks_for_free("a"))
    (hits,), length = manager.find_longest_cache_hit(
        [b"a", b"b", b"c", b"d", b"e"], 639, [1], pool, 128, manager.manager_config, alignment, num_request_tokens=640
    )
    assert length == expected and hits == pages[: expected // 128]
    assert manager.get_num_blocks_to_allocate("b", 640, hits, length, length, 640) == 3


def test_packed_indexer_counts_only_reachable_hit_lengths():
    manager = _packed_indexer(2)
    pool = manager.block_pool
    # A one-page hit would need three slabs, but it is not a legal hit
    # at 256-token alignment. The complete pair fits in two slabs.
    pages = manager.allocate_new_blocks("a", 256, 256)
    request = Request("a", list(range(256)), SamplingParams(max_tokens=1), None, block_hashes=[b"a", b"b"])
    pool.cache_full_blocks(request, pages, 0, 2, 128, 1)
    pool.device.free_blocks(manager.pop_blocks_for_free("a"))
    (hits,), length = manager.find_longest_cache_hit(
        [b"a", b"b", b"c", b"d"], 511, [1], pool, 128, manager.manager_config, 256, num_request_tokens=512
    )
    assert length == 256 and hits == pages
    assert manager.get_num_blocks_to_allocate("b", 512, hits, length, length, 512) == 2


def test_packed_indexer_null_page_does_not_pin_a_slab():
    manager = _packed_indexer(1)
    assert manager.get_num_blocks_to_allocate("a", 128, [manager.block_pool.null_block], 128, 128, 128) == 0


@pytest.mark.parametrize("k", [2, 3, 5])
def test_packed_indexer_slab_lifetime(k):
    from vllm.v1.core.block_pool import BlockPool

    from vllm_ascend.hisparse.indexer_pool import _IndexerPool

    device = BlockPool(4, True, 128)
    pool = _IndexerPool(device, k)
    assert pool.tail_space(pool.null_block) == 0
    pages = pool.get_new_blocks(3 * k)
    hashes = [i.to_bytes(4, "big") for i in range(k)]
    request = Request("a", [1] * (128 * k), SamplingParams(max_tokens=1), None, block_hashes=hashes)
    pool.cache_full_blocks(request, pages, 0, k, 128, 1)
    device.free_blocks(pages)
    assert device.get_num_free_blocks() == 3

    # A hit on all pages in the first slab must take just one physical reference.
    pool.touch(pages[:k])
    assert device.blocks[1].ref_cnt == 1
    assert not pool.reset_prefix_cache()
    device.free_blocks(pages[: k - 1])
    assert device.get_num_free_blocks() == 2
    device.free_blocks([pages[k - 1]])
    assert device.get_num_free_blocks() == 3
    # The last uncached slab is reused first, followed by the other uncached
    # slab. Only reusing the cached slab should evict its logical pages.
    for block_id in (3, 2):
        assert device.get_new_blocks(1)[0].block_id == block_id
    assert pool.get_cached_block(hashes[0], [1]) == [pages[0]]
    assert device.get_new_blocks(1)[0].block_id == 1
    assert all(pool.get_cached_block(h, [1]) is None for h in hashes)
    device.free_blocks(device.blocks[1:])
    assert device.reset_prefix_cache()


def test_packed_indexer_rechecks_shared_tail_before_allocation():
    manager = _packed_indexer(2)
    pool = manager.block_pool
    prefix = manager.allocate_new_blocks("prefix", 128, 128)
    request = Request("prefix", [1] * 128, SamplingParams(max_tokens=1), None, block_hashes=[b"a"])
    pool.cache_full_blocks(request, prefix, 0, 1, 128, 1)
    manager.new_step_starts()

    def demand(rid):
        return manager.get_num_blocks_to_allocate(rid, 256, prefix, 128, 128, 256)

    assert demand("b") == demand("c") == 0
    manager.add_local_computed_blocks("b", prefix, 128, 0)
    (b,) = manager.allocate_new_blocks("b", 256, 256)
    assert demand("c") == 1
    manager.add_local_computed_blocks("c", prefix, 128, 0)
    (c,) = manager.allocate_new_blocks("c", 256, 256)
    assert b.block_id == prefix[0].block_id + 1
    assert c.block_id // 2 != b.block_id // 2
    for rid in ("b", "c", "prefix"):
        pool.device.free_blocks(manager.pop_blocks_for_free(rid))
    assert pool.device.get_num_free_blocks() == pool.device.num_gpu_blocks - 1
