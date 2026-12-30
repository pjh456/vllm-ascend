"""Minimal probe: aclnnQuantLightningIndexerV2Metadata with num_heads_q=4 on A2."""

import torch
import torch_npu  # noqa: F401
import cann_ops_transformer  # noqa: F401  registers cann_ops_transformer ops

from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import (
    prepare_qli_metadata_inputs,
)

table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
reqs = torch.arange(2, dtype=torch.int32, device="npu")
positions = torch.tensor([130, 136], dtype=torch.int32, device="npu")
lengths = torch.tensor([131, 137], dtype=torch.int32, device="npu")
cu, vis, pt = prepare_qli_metadata_inputs(table, reqs, positions, lengths, 4)

meta = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
    4,
    1,
    128,
    2048,
    batch_size=2,
    quant_mode=2,
    max_seqlen_q=1,
    max_seqlen_k=128,
    cu_seqlens_q=cu,
    seqused_k=vis,
    layout_q="TND",
    layout_k="PA_BBND",
    mask_mode=0,
    cmp_ratio=1,
)
print("META_OK", meta.shape, meta.dtype)
