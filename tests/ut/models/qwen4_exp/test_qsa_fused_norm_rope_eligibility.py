# SPDX-License-Identifier: Apache-2.0

"""Eligibility tests for the QSA fused QKV norm+RoPE fast path.

The A2 hardware profile never advertises the ``QWEN4EXP_QSA_HOTPATH``
bundle, but the fused op itself is a device-side Triton JIT kernel. These
tests pin the shape contract that decides whether the fused kernel is used,
without importing the NPU-backed model module.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/qsa.py"


def _load_eligibility(use_qsa_hotpath):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    owner = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendQwen4ExpQSAAttention"
    )
    method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main_fused_norm_rope_eligible"
    )
    namespace = {"torch": torch, "use_qsa_hotpath": use_qsa_hotpath}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_main_fused_norm_rope_eligible"]


def _mk_layer(
    *,
    head_dim=256,
    num_heads=2,
    num_kv_heads=1,
    section=(11, 11, 10),
    rotary_dim=64,
    attn_output_gate=True,
):
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    return SimpleNamespace(
        attn_output_gate=attn_output_gate,
        q_size=q_size,
        kv_size=kv_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_emb=SimpleNamespace(
            mrope_section=list(section),
            rotary_dim=rotary_dim,
            is_neox_style=True,
            mrope_interleaved=True,
        ),
    )


def _mk_qkv(layer, tokens=7, dtype=torch.bfloat16):
    return torch.empty((tokens, 2 * layer.q_size + 2 * layer.kv_size), dtype=dtype)


def _eligible(layer, qkv, positions, hotpath=False):
    method = _load_eligibility(lambda: hotpath)
    return method(layer, qkv, positions)


@pytest.mark.parametrize("hotpath", [False, True])
def test_contract_matching_shapes_are_eligible_on_a2(hotpath):
    layer = _mk_layer()
    qkv = _mk_qkv(layer)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions, hotpath=hotpath) is True


def test_one_dimensional_positions_are_eligible():
    layer = _mk_layer()
    qkv = _mk_qkv(layer)
    positions = torch.zeros(qkv.shape[0], dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is True


def test_head_dim_must_be_256():
    layer = _mk_layer(head_dim=128)
    qkv = _mk_qkv(layer)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False


def test_dtype_must_be_bfloat16():
    layer = _mk_layer()
    qkv = _mk_qkv(layer, dtype=torch.float16)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False


def test_mrope_section_must_be_the_qwen4_layout():
    layer = _mk_layer(section=(11, 11, 9))
    qkv = _mk_qkv(layer)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False


def test_three_axis_positions_are_required_when_2d():
    layer = _mk_layer()
    qkv = _mk_qkv(layer)
    positions = torch.zeros((2, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False


def test_rotary_dim_must_be_64():
    layer = _mk_layer(rotary_dim=128)
    qkv = _mk_qkv(layer)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False


def test_output_gate_is_required():
    layer = _mk_layer(attn_output_gate=False)
    qkv = _mk_qkv(layer)
    positions = torch.zeros((3, qkv.shape[0]), dtype=torch.int64)
    assert _eligible(layer, qkv, positions) is False
