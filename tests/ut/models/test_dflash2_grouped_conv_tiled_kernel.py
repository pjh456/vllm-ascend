# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Execution-equivalence checks for the tiled DFlash2 grouped convolution.

The arithmetic-only checks live in ``test_qwen3_dflash2.py``; this module runs
the real Triton kernel and is meant for ``TRITON_INTERPRET=1`` on a CPU host
(or an NPU host with Triton enabled).
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _load_kernel_module():
    """Prefer the installed package; fall back to loading the file directly.

    The fallback keeps the interpreter check runnable on a CPU-only host where
    importing ``vllm_ascend`` pulls in NPU-only modules.
    """
    try:
        from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv

        return dflash2_grouped_conv
    except Exception:
        pass

    import triton
    import triton.language
    import vllm.triton_utils as triton_utils

    if not getattr(triton_utils, "HAS_TRITON", False):
        triton_utils.tl = triton.language
        triton_utils.triton = triton
        triton_utils.HAS_TRITON = True

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/spec_decode/dflash2_grouped_conv.py"
    spec = importlib.util.spec_from_file_location("dflash2_grouped_conv_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tiled = _load_kernel_module()


def test_tiled_path_rejects_non_npu_tensors():
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    delta = torch.zeros(4, 4, 2, dtype=torch.bfloat16)
    base = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert not tiled.dflash2_grouped_conv_tiled_supported(x, delta, base, 4, 4)


def test_tiling_uses_several_rows_for_decode_shape():
    rows, block = tiled._select_tiling(128, 2048, 4)
    assert block == 512
    assert rows > 1
    assert tiled._tiled_window(rows, 4) >= rows + 3


def _reference_grouped_conv(x, delta, base, block_size, group_size):
    """Naive per-row implementation of the kernel contract (FP32 accumulate)."""
    rows, channels = x.shape
    taps = base.shape[0]
    group = torch.arange(channels) // group_size
    out = torch.empty_like(x)
    for row in range(rows):
        position = row % block_size
        acc = torch.zeros(channels, dtype=torch.float32)
        for tap in range(taps):
            if position >= tap:
                coefficient = base[tap].float() + delta[row, tap][group].float()
                acc = acc + coefficient * x[row - tap].float()
        out[row] = acc
    return out


def _make_inputs(num_rows, num_channels, taps, group_size, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(num_rows, num_channels, generator=generator, dtype=torch.bfloat16)
    delta = torch.randn(num_rows, taps, num_channels // group_size, generator=generator, dtype=torch.bfloat16)
    base = torch.randn(taps, num_channels, generator=generator, dtype=torch.bfloat16)
    return x, delta, base


@pytest.mark.skipif(not INTERPRET, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize(
    ("num_rows", "num_channels", "taps", "group_size", "block_size"),
    [
        (10, 8, 3, 2, 4),
        (8, 4, 4, 2, 4),
        (7, 6, 2, 3, 3),
        (5, 16, 4, 4, 4),
        (16, 32, 4, 8, 8),
        (33, 10, 4, 1, 16),
        (128, 2048, 4, 8, 8),
    ],
)
def test_tiled_kernel_matches_reference(num_rows, num_channels, taps, group_size, block_size):
    x, delta, base = _make_inputs(num_rows, num_channels, taps, group_size)
    # A non-finite row from the previous request must never leak across the
    # boundary, while a non-finite row inside a request must propagate.
    if num_rows > 3:
        x[3, 0] = float("nan")
    if num_rows > 5:
        x[5, 1] = float("inf")
    expected = _reference_grouped_conv(x, delta, base, block_size, group_size)
    actual = tiled.dflash2_grouped_conv_tiled_impl(x, delta, base, block_size, group_size)
    assert actual.dtype == x.dtype
    # Interpreter and reference both accumulate in FP32, but a target backend
    # may fuse the multiply-add; allow one BF16 ulp.
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2**-7, atol=2**-7, equal_nan=True)
