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
"""Cheap ownership masks for routed experts.

``expert_map[topk_ids] != -1`` is a gather along the routing hot path. When
the local experts form one contiguous block whose slots are stored in
ascending order, the same mask is two elementwise range compares. The layout
is decided once when the map is produced, never per decode step, so the hot
path never reads the map back to the host.
"""

import torch

# ``(version, first, last, contiguous)`` stored on the expert-map tensor.
_LAYOUT_CACHE_ATTR = "_vllm_ascend_contiguous_local_expert_range"


def _is_contiguous_local_block(
    values: list[int],
    first_expert_idx: int,
    last_expert_idx: int,
) -> bool:
    """Return True iff ``values`` is exactly one ordered local block."""
    if first_expert_idx < 0 or last_expert_idx <= first_expert_idx:
        return False
    if last_expert_idx > len(values):
        return False
    local_num_experts = last_expert_idx - first_expert_idx
    if values[first_expert_idx:last_expert_idx] != list(range(local_num_experts)):
        return False
    return all(value == -1 for value in values[:first_expert_idx]) and all(
        value == -1 for value in values[last_expert_idx:]
    )


def mark_expert_map_layout(
    expert_map: torch.Tensor,
    first_expert_idx: int,
    last_expert_idx: int,
    trusted_linear: bool,
) -> None:
    """Cache whether ``expert_map`` is a single contiguous local block.

    This runs where the map is created (model init or an EPLB rebalance), so
    reading the values back is not on the decode hot path. Host-resident maps
    are verified element by element. Device-resident maps cannot be read
    without a sync, so they rely on ``trusted_linear``: the map came from
    linear expert placement with no redundant experts and an even split.
    """
    if expert_map.device.type == "cpu":
        contiguous = _is_contiguous_local_block(
            expert_map.tolist(), first_expert_idx, last_expert_idx
        )
    else:
        contiguous = bool(trusted_linear)
    try:
        setattr(
            expert_map,
            _LAYOUT_CACHE_ATTR,
            (expert_map._version, first_expert_idx, last_expert_idx, contiguous),
        )
    except AttributeError:
        # Not every tensor backend exposes a writable __dict__. Falling back
        # to the gather is always correct, just slower.
        pass


def has_expert_map_layout(expert_map: torch.Tensor) -> bool:
    """Return True if ``expert_map`` already carries a layout decision."""
    return getattr(expert_map, _LAYOUT_CACHE_ATTR, None) is not None


def is_contiguous_local_expert_range(
    expert_map: torch.Tensor,
    first_expert_idx: int,
    last_expert_idx: int,
) -> bool:
    """Return True if the cached layout is the expected contiguous block."""
    cached = getattr(expert_map, _LAYOUT_CACHE_ATTR, None)
    if cached is None:
        return False
    version, cached_first, cached_last, contiguous = cached
    return (
        contiguous
        and version == expert_map._version
        and cached_first == first_expert_idx
        and cached_last == last_expert_idx
    )


def routed_expert_mask(
    expert_map: torch.Tensor,
    topk_ids: torch.Tensor,
    first_expert_idx: int,
    last_expert_idx: int,
    global_redundant_expert_num: int,
) -> torch.Tensor:
    """Mask routed experts that are not owned by this EP rank.

    Uses two range compares for a validated contiguous block and no redundant
    experts; every other layout (round-robin placement, EPLB replicas, an
    offset block, a map that was never marked) keeps the original gather. The
    two paths are elementwise identical for ids in ``[0, len(expert_map))``,
    which is the routing contract.
    """
    if global_redundant_expert_num == 0 and is_contiguous_local_expert_range(
        expert_map, first_expert_idx, last_expert_idx
    ):
        return (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)
    return expert_map[topk_ids] != -1
