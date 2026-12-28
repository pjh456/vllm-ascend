# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@triton.jit(do_not_specialize=("start", "end", "out_row_stride"))
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    out_row_stride,
    out_col_stride,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index if GLOBAL_ROWS else index - start, 0)
    base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
    tl.store(out + row * out_row_stride + col.to(tl.int64) * out_col_stride, value, mask=col < WIDTH)


def _resolve_output_strides(output, ids) -> tuple[int, int]:
    if output.ndim != ids.ndim + 1 or tuple(output.shape[:-1]) != tuple(ids.shape):
        raise ValueError(
            f"PLE output shape must be (*ids.shape, width), got output={tuple(output.shape)} ids={tuple(ids.shape)}"
        )
    width = output.shape[-1]
    col_stride = output.stride(-1)
    if ids.numel() == 0 or width == 0:
        return 0, col_stride
    if width > 1 and col_stride <= 0:
        raise ValueError(
            f"PLE output last dimension must have a positive stride, "
            f"got shape={tuple(output.shape)} strides={output.stride()}"
        )
    row_stride: int | None = None
    expected = 0
    for dim_size, dim_stride in zip(reversed(output.shape[:-1]), reversed(output.stride()[:-1])):
        if dim_size <= 1:
            continue
        if dim_stride <= 0:
            raise ValueError(
                f"PLE output leading dimensions must have positive strides, "
                f"got shape={tuple(output.shape)} strides={output.stride()}"
            )
        if row_stride is None:
            row_stride = dim_stride
            expected = dim_stride * dim_size
        else:
            if dim_stride != expected:
                raise ValueError(
                    f"PLE output leading dimensions must have a uniform row stride, "
                    f"got shape={tuple(output.shape)} strides={output.stride()}"
                )
            expected *= dim_size
    return 0 if row_stride is None else row_stride, col_stride


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False):
    out_row_stride, out_col_stride = _resolve_output_strides(output, ids)
    width = output.shape[-1]
    if ids.numel() == 0 or width == 0:
        return
    init_device_properties_triton()
    ids = ids.contiguous()
    _lookup[(ids.numel(),)](
        ptrs,
        ids,
        output,
        start,
        end,
        out_row_stride,
        out_col_stride,
        global_rows,
        width,
        chunk,
        triton.next_power_of_2(width),
    )


class PleLookupKernel(AscendTritonJitKernel["PleLookupKernel.CompileKey"]):
    """JIT warmup owner for the BF16 PLE host-lookup kernel."""

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        chunk: int
        global_rows: bool
        ids_dtype: torch.dtype

    kernel = _lookup

    def get_warmup_keys(self, width: int, chunk: int, global_rows: bool) -> list[CompileKey]:
        return [self.CompileKey(width, chunk, global_rows, dtype) for dtype in (torch.int32, torch.int64)]

    def warmup_inputs(self, key: CompileKey) -> dict[str, dict[str, object]]:
        return {
            "launch_kwargs": {
                "ptrs": TritonWarmupTensor(torch.int64, shape=(1,), strides=(1,)),
                "ids": TritonWarmupTensor(key.ids_dtype, shape=(1,), strides=(1,)),
                "out": TritonWarmupTensor(torch.bfloat16, shape=(1, key.width), strides=(key.width, 1)),
                "start": 1,
                "end": 2,
                "out_row_stride": key.width,
                "out_col_stride": 1,
                "GLOBAL_ROWS": key.global_rows,
                "WIDTH": key.width,
                "CHUNK": key.chunk,
                "BLOCK": triton.next_power_of_2(key.width),
            }
        }

    def __call__(self, launch_kwargs: dict[str, object]):
        return self.launch(((1,), launch_kwargs), {})


_PLE_LOOKUP_KERNEL = PleLookupKernel()


def register_ple_lookup_warmup(width: int, chunk: int, *, global_rows: bool = False) -> bool:
    """Register the BF16 PLE lookup kernel for JIT warmup."""
    if (
        not isinstance(global_rows, bool)
        or isinstance(width, bool)
        or isinstance(chunk, bool)
        or not isinstance(width, int)
        or not isinstance(chunk, int)
        or width <= 0
        or chunk <= 0
    ):
        return False
    _PLE_LOOKUP_KERNEL.register_warmup(width, chunk, global_rows)
    return True

