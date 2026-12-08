# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Padded pure-decode steps must keep the full speculative window.

On a PD decode node the first decode step has ``num_computed_tokens == n - 1``
and ``num_tokens == n``, so the upstream Mamba block-aligned split still treats
it as a resumed prefill (``start < prefill_end``). When the step starts within
``num_spec`` tokens of the 128-token block boundary, the split clips the padded
``1 + num_spec`` window down to the boundary. Dropping the padding then forces
a 1-row eager step (~620 ms) instead of the captured FULL graph (~50 ms).

These tests drive a real ``RecomputeScheduler`` so the decision, not just a
private helper, is covered.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.kv_offload.utils import create_request, create_vllm_config
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs
from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

BLOCK_SIZE = 128
NUM_SPEC_TOKENS = 7


def _make_pd_decode_scheduler(monkeypatch, tmp_path):
    """Build a PD consumer scheduler with a Mamba group and spec padding."""

    def finalize_config(**kwargs):
        # Set fixture inputs before VllmConfig resolves connector capabilities
        # and speculative lookahead; avoid mutating derived config afterwards.
        kwargs["model_config"].max_model_len = 8192
        kwargs["scheduler_config"].enable_chunked_prefill = True
        kwargs["scheduler_config"].max_model_len = 8192
        kwargs["cache_config"].mamba_cache_mode = "align"
        kwargs["cache_config"].enable_prefix_caching = True
        kwargs["cache_config"].num_gpu_blocks = 1024
        kwargs["cache_config"].block_size = BLOCK_SIZE
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_consumer",
        )
        kwargs["additional_config"] = {
            "runtime_config_path": str(tmp_path / "runtime_config.json"),
            "runtime_report_dir": str(tmp_path / "report"),
            "runtime_config_hot_reload": False,
        }
        return VllmConfig(**kwargs)

    with patch("tests.ut.kv_offload.utils.VllmConfig", new=finalize_config):
        config = create_vllm_config(
            max_num_batched_tokens=8192,
            block_size=BLOCK_SIZE,
            speculative_method=None,
            num_speculative_tokens=NUM_SPEC_TOKENS,
        )

    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    monkeypatch.setattr(scheduler_module.KVConnectorFactory, "create_connector", lambda **kwargs: connector)

    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    groups = [
        KVCacheGroupSpec(
            ["attention"],
            FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32),
        ),
        KVCacheGroupSpec(
            ["state"],
            LegacyMambaSpec(
                block_size=BLOCK_SIZE,
                shapes=((1,),),
                dtypes=(torch.float32,),
                mamba_cache_mode="align",
            ),
        ),
    ]
    kv_cache_config = KVCacheConfig(num_blocks=1024, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler = RecomputeScheduler(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        structured_output_manager=StructuredOutputManager(config),
    )
    assert scheduler.need_mamba_block_aligned_split
    # No real drafter in the unit test; wire the spec-decode knobs the pad
    # decision reads.
    scheduler.num_spec_tokens = NUM_SPEC_TOKENS
    scheduler.num_lookahead_tokens = NUM_SPEC_TOKENS
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.dynamic_sd_lookup = None
    return scheduler


def _first_decode_request(num_tokens: int):
    request = create_request(
        request_id=num_tokens,
        num_tokens=num_tokens,
        block_size=BLOCK_SIZE,
    )
    # The decode node starts with the prompt KV loaded except the final token.
    request.num_computed_tokens = num_tokens - 1
    return request


# 121/129/130 are the already-fast starts ((n-1) % 128 < 121); 122/128/4096
# start within NUM_SPEC_TOKENS of the next block boundary and used to be
# clipped to 1-7 rows before the padding was dropped.
@pytest.mark.parametrize("num_tokens", [121, 122, 128, 129, 130, 4096])
def test_first_decode_step_keeps_full_spec_window(monkeypatch, tmp_path, num_tokens):
    scheduler = _make_pd_decode_scheduler(monkeypatch, tmp_path)
    request = _first_decode_request(num_tokens)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == 1 + NUM_SPEC_TOKENS
    assert output.scheduled_spec_decode_tokens[request.request_id] == [-1] * NUM_SPEC_TOKENS


@pytest.mark.parametrize(
    ("start", "num_tokens", "expected"),
    [
        # Mid-block resumed prefill still stops at the next block boundary.
        (121, 200, 7),
        # A plain chunk from a block boundary still snaps down to the grid.
        (0, 1000, 256),
    ],
)
def test_non_padded_prefill_chunks_still_stop_at_block_boundary(monkeypatch, tmp_path, start, num_tokens, expected):
    scheduler = _make_pd_decode_scheduler(monkeypatch, tmp_path)
    scheduler.max_num_scheduled_tokens = 300
    request = create_request(
        request_id=1000 + start,
        num_tokens=num_tokens,
        block_size=BLOCK_SIZE,
    )
    request.num_computed_tokens = start
    request.is_prefill_chunk = True
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == expected
    assert request.request_id not in output.scheduled_spec_decode_tokens
