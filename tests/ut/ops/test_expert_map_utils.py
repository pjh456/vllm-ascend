#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.expert_map_utils import (
    is_contiguous_local_expert_range,
    mark_expert_map_layout,
    routed_expert_mask,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.quantization.quant_type import QuantType


def _linear_expert_map(global_num_experts: int, local_num_experts: int, ep_rank: int):
    first = ep_rank * local_num_experts
    last = first + local_num_experts
    expert_map = torch.full((global_num_experts,), -1, dtype=torch.int32)
    expert_map[first:last] = torch.arange(local_num_experts, dtype=torch.int32)
    return expert_map, first, last


def _route_ids(global_num_experts: int, extra: list[int], seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    random_ids = torch.randint(0, global_num_experts, (4096,), generator=generator)
    return torch.cat([random_ids, torch.tensor(extra)]).to(torch.int32)


def _old_mask(expert_map: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    return expert_map[topk_ids] != -1


def test_contiguous_layout_matches_expert_map_gather():
    expert_map, first, last = _linear_expert_map(32, 8, ep_rank=1)
    mark_expert_map_layout(expert_map, first, last, trusted_linear=True)
    assert is_contiguous_local_expert_range(expert_map, first, last)

    # Include the block edges, ids before/after it, and the global edges.
    topk_ids = _route_ids(32, [0, first - 1, first, last - 1, last, 31])
    mask = routed_expert_mask(expert_map, topk_ids, first, last, global_redundant_expert_num=0)
    assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def test_contiguous_layout_matches_gather_on_every_rank():
    for ep_rank in range(4):
        expert_map, first, last = _linear_expert_map(32, 8, ep_rank=ep_rank)
        mark_expert_map_layout(expert_map, first, last, trusted_linear=True)
        topk_ids = _route_ids(32, [0, first, last - 1, min(last, 31), 31], seed=ep_rank)
        mask = routed_expert_mask(expert_map, topk_ids, first, last, 0)
        assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def test_round_robin_layout_keeps_gather():
    # Experts are interleaved across ranks, so local ids are not one block.
    expert_map = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32)
    first, last = 0, 4
    mark_expert_map_layout(expert_map, first, last, trusted_linear=False)
    assert not is_contiguous_local_expert_range(expert_map, first, last)

    topk_ids = _route_ids(8, [0, 3, 4, 7])
    mask = routed_expert_mask(expert_map, topk_ids, first, last, 0)
    assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def test_redundant_expert_layout_keeps_gather():
    # EPLB replica placement: the local block holds duplicated logical slots.
    expert_map = torch.tensor([0, 1, -1, -1, 2, 3, -1, -1], dtype=torch.int32)
    first, last = 0, 4
    mark_expert_map_layout(expert_map, first, last, trusted_linear=False)
    assert not is_contiguous_local_expert_range(expert_map, first, last)

    topk_ids = _route_ids(8, [0, 3, 4, 7])
    mask = routed_expert_mask(expert_map, topk_ids, first, last, 0)
    assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def test_redundant_expert_count_short_circuits_to_gather():
    expert_map, first, last = _linear_expert_map(32, 8, ep_rank=2)
    mark_expert_map_layout(expert_map, first, last, trusted_linear=True)
    topk_ids = _route_ids(32, [0, first, last, 31])

    # A redundant-expert run must never take the range-compare path.
    with patch(
        "vllm_ascend.ops.fused_moe.expert_map_utils.is_contiguous_local_expert_range",
        side_effect=AssertionError("range path used with redundant experts"),
    ):
        mask = routed_expert_mask(expert_map, topk_ids, first, last, global_redundant_expert_num=2)
    assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def test_offset_block_does_not_match_active_range():
    # A valid block for rank 1 but checked against rank 0's active range.
    expert_map, first, last = _linear_expert_map(32, 8, ep_rank=1)
    mark_expert_map_layout(expert_map, first, last, trusted_linear=True)
    assert not is_contiguous_local_expert_range(expert_map, 0, 8)

    topk_ids = _route_ids(32, [0, 7, 8, 15, 16, 31])
    mask = routed_expert_mask(expert_map, topk_ids, 0, 8, 0)
    assert torch.equal(mask, _old_mask(expert_map, topk_ids))


def _dispatch_input(expert_map, topk_weights, topk_ids, global_redundant_expert_num=0):
    return MoETokenDispatchInput(
        hidden_states=torch.randn(4, 16),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing=MoeRouterInput(
            expert_map=expert_map,
            global_redundant_expert_num=global_redundant_expert_num,
            mc2_mask=None,
            apply_router_weight_on_input=False,
        ),
        quant=MoEQuantParams(quant_type=QuantType.NONE),
    )


def _fake_init_routing(*_args, **_kwargs):
    return (
        torch.empty(0, 16),
        torch.empty(0, dtype=torch.int64),
        torch.empty(0, dtype=torch.int32),
        None,
    )


def test_token_dispatch_without_expert_map_keeps_weights():
    dispatcher = TokenDispatcherWithAllGather(top_k=2, num_experts=8, num_local_experts=2)
    topk_weights = torch.rand(4, 2)
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [6, 7]], dtype=torch.int32)

    with patch.object(DeviceOperator, "npu_moe_init_routing", side_effect=_fake_init_routing) as init_routing:
        output = dispatcher.token_dispatch(_dispatch_input(None, topk_weights, topk_ids))

    kwargs = init_routing.call_args.kwargs
    assert kwargs["expert_num"] == 2
    assert kwargs["active_expert_range"] == [0, 2]
    assert torch.equal(output.combine_metadata.topk_weights, topk_weights)


def test_token_dispatch_uses_range_mask_for_contiguous_expert_map():
    dispatcher = TokenDispatcherWithAllGather(top_k=2, num_experts=32, num_local_experts=8)
    expert_map, first, last = _linear_expert_map(32, 8, ep_rank=1)
    mark_expert_map_layout(expert_map, first, last, trusted_linear=True)
    topk_weights = torch.rand(4, 2)
    topk_ids = torch.tensor([[0, 8], [8, 15], [16, 31], [7, 9]], dtype=torch.int32)
    expected_weights = topk_weights * _old_mask(expert_map, topk_ids)

    with (
        patch.object(DeviceOperator, "npu_moe_init_routing", side_effect=_fake_init_routing) as init_routing,
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.get_ep_group",
            return_value=SimpleNamespace(rank_in_group=1),
        ),
    ):
        output = dispatcher.token_dispatch(_dispatch_input(expert_map, topk_weights, topk_ids))

    kwargs = init_routing.call_args.kwargs
    assert kwargs["expert_num"] == 32
    assert kwargs["active_expert_range"] == [first, last]
    assert torch.equal(output.combine_metadata.topk_weights, expected_weights)
