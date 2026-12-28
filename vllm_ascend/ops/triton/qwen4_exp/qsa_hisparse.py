# SPDX-License-Identifier: Apache-2.0
"""Expand compact QSA selections into logical token IDs for HiSparse."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _expand_qsa_decode_indices_kernel(
    compact_ptr,
    output_ptr,
    compact_stride,
    output_stride,
    GROUPS: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    RESIDUAL_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    group_tokens = GROUPS * COMPRESS_RATIO
    full_group = lane < group_tokens
    column = tl.where(full_group, lane // COMPRESS_RATIO, GROUPS + lane - group_tokens)
    live = lane < group_tokens + RESIDUAL_TOKENS
    index = tl.load(compact_ptr + row * compact_stride + column, live, other=-1)
    token = tl.where(index >= 0, index * COMPRESS_RATIO + lane % COMPRESS_RATIO, -1)
    tl.store(output_ptr + row * output_stride + lane, tl.where(full_group, token, index), live)


@triton.jit(do_not_specialize=["compact_stride", "output_stride"])
def _expand_qsa_decode_indices_tiled_kernel(
    compact_ptr,
    output_ptr,
    compact_stride,
    output_stride,
    GROUPS: tl.constexpr,
    TILE_G: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    RESIDUAL_TOKENS: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = GROUPS // TILE_G
    row = pid // tiles_per_row
    tile = pid % tiles_per_row
    g0 = tile * TILE_G
    tg = tl.arange(0, TILE_G)
    lane = tl.arange(0, COMPRESS_RATIO)
    index = tl.load(compact_ptr + row * compact_stride + g0 + tg)
    token = tl.where(index[:, None] >= 0, index[:, None] * COMPRESS_RATIO + lane[None, :], -1)
    tl.store(
        output_ptr + row * output_stride + g0 * COMPRESS_RATIO + tg[:, None] * COMPRESS_RATIO + lane[None, :],
        token,
    )
    if tile == tiles_per_row - 1:
        r = tl.arange(0, COMPRESS_RATIO)
        rmask = r < RESIDUAL_TOKENS
        tail = tl.load(compact_ptr + row * compact_stride + GROUPS + r, mask=rmask, other=-1)
        tl.store(output_ptr + row * output_stride + GROUPS * COMPRESS_RATIO + r, tail, mask=rmask)


def expand_qsa_decode_indices(compact: torch.Tensor, out: torch.Tensor, compress_ratio: int) -> None:
    """Write expanded LI-v2 groups and their original tail into the resolver buffer."""
    if compact.ndim != 2 or out.ndim != 2 or compact.dtype != torch.int32 or out.dtype != torch.int32:
        raise ValueError("QSA decode expansion requires two 2-D int32 tensors")
    if compact.device != out.device:
        raise ValueError("QSA decode expansion requires both tensors on the same device")
    if compact.stride(1) != 1 or out.stride(1) != 1:
        raise ValueError("QSA decode expansion requires unit column stride")
    if compress_ratio <= 0:
        raise ValueError("QSA decode expansion requires a positive compression ratio")

    residual_tokens = compress_ratio - 1
    groups = compact.shape[1] - residual_tokens
    if groups <= 0:
        raise ValueError("QSA decode expansion requires at least one group before the residual slots")
    expected_shape = (compact.shape[0], groups * compress_ratio + residual_tokens)
    if out.shape != expected_shape:
        raise ValueError(f"QSA decode expansion output shape must be {expected_shape}, got {tuple(out.shape)}")
    if compact.shape[0] == 0:
        return
    tile_g = 64
    if compress_ratio == 4 and groups % tile_g == 0:
        tiles_per_row = groups // tile_g
        _expand_qsa_decode_indices_tiled_kernel[(compact.shape[0] * tiles_per_row,)](
            compact,
            out,
            compact.stride(0),
            out.stride(0),
            GROUPS=groups,
            TILE_G=tile_g,
            COMPRESS_RATIO=compress_ratio,
            RESIDUAL_TOKENS=residual_tokens,
        )
        return
    _expand_qsa_decode_indices_kernel[(compact.shape[0],)](
        compact,
        out,
        compact.stride(0),
        out.stride(0),
        GROUPS=groups,
        COMPRESS_RATIO=compress_ratio,
        RESIDUAL_TOKENS=residual_tokens,
        BLOCK=triton.next_power_of_2(out.shape[1]),
        num_warps=1,
    )
