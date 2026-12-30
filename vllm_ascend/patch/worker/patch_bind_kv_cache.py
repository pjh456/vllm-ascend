from typing import Any

import torch
from vllm.model_executor.layers.attention import Attention

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention


def _split_draft_packed_kv_cache(layer: Any, kv_cache: Any) -> Any:
    """Expose a packed dense draft cache as separate, plane-contiguous K/V views.

    The HiSparse allocation path returns upstream unified ``[B, H, N, C]``
    views whose trailing C packs K and V per token. That view is not contiguous
    for ``torch_npu.npu_scatter_pa_kv_cache`` (which requires the dense
    ``[B, N, H, D]`` K/V pages) and FA3 would copy the entire cache every step
    to build its BBND layout. Reinterpret each page's same bytes as a K plane
    followed by a V plane, which keeps the page stride and storage intact and
    gives both the writer and FA3 contiguous BBND views.
    """
    if not isinstance(layer, Attention) or not getattr(layer, "is_draft_layer", False):
        return kv_cache
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4:
        return kv_cache
    impl = getattr(layer, "impl", None)
    head_size = getattr(impl, "head_size", None)
    if head_size is None:
        return kv_cache
    num_blocks, num_kv_heads, block_size, content = kv_cache.shape
    if content != 2 * head_size or kv_cache.stride(3) != 1:
        return kv_cache
    # BLNHC physical order for one layer is [B, N, H, C]: each block is a
    # contiguous page with N outer, H inner and packed K/V content last.
    if kv_cache.stride(1) != content or kv_cache.stride(2) != num_kv_heads * content:
        return kv_cache
    page_elements = kv_cache.stride(0)
    plane_elements = block_size * num_kv_heads * head_size
    if page_elements < 2 * plane_elements:
        return kv_cache
    shape = (num_blocks, block_size, num_kv_heads, head_size)
    stride = (page_elements, num_kv_heads * head_size, head_size, 1)
    key_cache = torch.as_strided(kv_cache, shape, stride, kv_cache.storage_offset())
    value_cache = torch.as_strided(
        kv_cache,
        shape,
        stride,
        kv_cache.storage_offset() + plane_elements,
    )
    return key_cache, value_cache


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly. Known unpackers (including HY4 Flash
    with its one-element tuple) and opted-in layers receive these views through
    their hooks. A layer can register a ``kv_cache_adapter`` for extra setup
    without replacing its upstream hook.
    """
    unpacking_layers: tuple[type[Any], ...] = (
        DeepseekV41CacheLayer,
        AscendHYV4FlashAttention,
    )
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        kv_cache = _split_draft_packed_kv_cache(layer, kv_cache)
        if isinstance(layer, unpacking_layers) or getattr(layer, "binds_materialized_kv_cache", False) is True:
            layer.bind_kv_cache(kv_cache)
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache
