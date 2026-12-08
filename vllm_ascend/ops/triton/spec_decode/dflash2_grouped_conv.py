# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Tiled DFlash2 grouped convolution for Ascend.

The reference kernel assigns one token row to each program.  Consequently a
program reloads the whole row once per tap, and the small per-tap kernel
(``base``) is re-read for every row.  On decode the draft only has a handful
of rows per request, so that launch geometry also exposes very little
parallelism.

This kernel keeps the same numerical contract but tiles ``ROWS`` token rows:

* the input window ``[ROWS + TAPS - 1, BLOCK]`` is loaded once and shifted in
  registers with ``tl.gather``;
* ``base`` is read once per program and broadcast over all ``ROWS``;
* the program count grows with ``ROWS * BLOCK`` instead of one row.

The tap masking intentionally happens *after* the product so a non-finite
value from the previous request can never leak into the current request.
"""

import os

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# Decode uses `num_query_tokens = num_speculative_tokens + 1` rows per request
# and `conv_kernel_size` taps.  Larger kernels fall back to the reference path.
_MAX_TAPS = 8
# The draft runs on 40-core A2 parts.  Aim for a few waves so the tail of the
# last wave does not dominate.
_NUM_CORES = 40
_TARGET_PROGRAMS = 3 * _NUM_CORES
_PREFERRED_BLOCK = 512
_MIN_BLOCK = 16
_TILED_ENABLED = os.environ.get("VLLM_ASCEND_DFLASH2_CONV_TILED", "1") != "0"


def _next_power_of_2(value: int) -> int:
    value = max(int(value), 1)
    return 1 << (value - 1).bit_length()


@triton.jit
def _dflash2_grouped_conv_tiled_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    num_rows,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    EXT: tl.constexpr,
):
    row_block = tl.program_id(1)
    col_block = tl.program_id(0)
    row_start = row_block * ROWS

    rows = row_start + tl.arange(0, ROWS)
    row_mask = rows < num_rows
    positions = rows % BLOCK_SIZE

    channels = col_block * BLOCK + tl.arange(0, BLOCK)
    channel_mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE

    # Load the input window once: local extended row ``e`` is global row
    # ``row_start - (TAPS - 1) + e``.  Lanes past the window (up to ``EXT``)
    # and rows outside the tensor are masked out.
    ext_rows = tl.arange(0, EXT)
    global_rows = row_start - (TAPS - 1) + ext_rows
    window_mask = (ext_rows < ROWS + TAPS - 1) & (global_rows >= 0) & (global_rows < num_rows)
    window = tl.load(
        x_ptr + global_rows[:, None] * x_stride_row + channels[None, :],
        mask=window_mask[:, None] & channel_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    window_flat = tl.reshape(window, (EXT * BLOCK,))

    flat = tl.arange(0, ROWS * BLOCK)
    local_rows = flat // BLOCK
    flat_channels = flat % BLOCK

    # Tap 0 is always live and initializes the accumulator directly.  Going
    # through ``0.0 + product`` would turn a ``-0.0`` product into ``+0.0``
    # whereas the reference kernel keeps the sign.
    base = tl.load(
        base_ptr + channels,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    delta = tl.load(
        delta_ptr + rows[:, None] * delta_stride_row + groups[None, :],
        mask=row_mask[:, None] & channel_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    gather_index = (local_rows + (TAPS - 1)) * BLOCK + flat_channels
    shifted = tl.reshape(tl.gather(window_flat, gather_index, axis=0), (ROWS, BLOCK))
    accumulator = (base[None, :] + delta) * shifted

    for tap in tl.static_range(1, TAPS):
        base = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        delta = tl.load(
            delta_ptr + rows[:, None] * delta_stride_row + tap * delta_stride_tap + groups[None, :],
            mask=row_mask[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        # Output local row ``i`` with ``tap`` reads window row
        # ``i + (TAPS - 1) - tap``, i.e. the same row shifted by ``tap``.
        gather_index = (local_rows + (TAPS - 1) - tap) * BLOCK + flat_channels
        shifted = tl.reshape(tl.gather(window_flat, gather_index, axis=0), (ROWS, BLOCK))
        # A tap is only live inside the current request block.  Masking after
        # the product means a cross-request NaN/Inf never reaches the sum.
        valid = positions >= tap
        accumulator += tl.where(valid[:, None], (base[None, :] + delta) * shifted, 0.0)

    tl.store(
        output_ptr + rows[:, None] * output_stride_row + channels[None, :],
        accumulator,
        mask=row_mask[:, None] & channel_mask[None, :],
    )


def _select_tiling(num_rows: int, num_channels: int, taps: int) -> tuple[int, int]:
    """Pick ``(ROWS, BLOCK)`` for one launch."""
    block = min(_PREFERRED_BLOCK, _next_power_of_2(num_channels))
    block = max(block, _MIN_BLOCK)
    col_blocks = triton.cdiv(num_channels, block)
    rows = 1
    for candidate in (8, 4, 2, 1):
        # A row window smaller than the tap count pads the window heavily.
        if candidate > 1 and candidate < taps - 1:
            continue
        rows = candidate
        if triton.cdiv(num_rows, candidate) * col_blocks >= _TARGET_PROGRAMS:
            break
    return rows, block


def _tiled_window(rows: int, taps: int) -> int:
    return _next_power_of_2(rows + taps - 1)


def dflash2_grouped_conv_tiled_supported(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> bool:
    """Static shape checks for the tiled path.

    Only properties that are known while tracing are inspected; the row count
    is dynamic and is handled by the kernel launch itself.
    """
    if not _TILED_ENABLED:
        return False
    if x.device.type != "npu" or x.dim() != 2 or delta.dim() != 3 or base.dim() != 2:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    taps = base.shape[0]
    if not 1 <= taps <= _MAX_TAPS:
        return False
    if block_size < 1 or group_size < 1:
        return False
    num_channels = x.shape[1]
    if num_channels < 1 or num_channels % group_size:
        return False
    if base.shape[1] != num_channels:
        return False
    if delta.shape[1] != taps or delta.shape[2] != num_channels // group_size:
        return False
    return x.stride(-1) == 1 and delta.stride(-1) == 1 and base.stride(-1) == 1


def dflash2_grouped_conv_tiled_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    num_rows, num_channels = x.shape
    output = torch.empty_like(x)
    if num_rows == 0:
        return output
    taps = base.shape[0]
    rows, block = _select_tiling(num_rows, num_channels, taps)
    ext = _tiled_window(rows, taps)
    grid = (triton.cdiv(num_channels, block), triton.cdiv(num_rows, rows))
    _dflash2_grouped_conv_tiled_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        num_rows,
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=taps,
        ROWS=rows,
        BLOCK=block,
        EXT=ext,
    )
    return output


def dflash2_grouped_conv_tiled_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "ascend_dflash2_grouped_conv_tiled")):
    direct_register_custom_op(
        op_name="ascend_dflash2_grouped_conv_tiled",
        op_func=dflash2_grouped_conv_tiled_impl,
        fake_impl=dflash2_grouped_conv_tiled_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )


def dflash2_grouped_conv_tiled(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.ascend_dflash2_grouped_conv_tiled(x, delta, base, block_size, group_size)
