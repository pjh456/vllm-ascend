# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp port of the post-attention MTP MoE prune (upstream PR #29535)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.models.qwen4_exp import mtp as mtp_module
from vllm_ascend.models.qwen4_exp import model as model_module
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)

HIDDEN_SIZE = 4


@pytest.fixture(autouse=True)
def _fake_pipeline_group(monkeypatch):
    """UTs run without distributed groups; forward only checks the last rank."""
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1, rank=0)
    monkeypatch.setattr(mtp_module, "get_pp_group", lambda: group)
    monkeypatch.setattr(model_module, "get_pp_group", lambda: group)


class _FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []

    def forward(self, *, skip_post_attn=False, **kwargs):
        self.calls.append({"skip_post_attn": skip_post_attn, **kwargs})
        return kwargs["hidden_states"] * 2, None, None


class _FakeMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def combine_and_mix(self, hidden_states, block_output, injection):
        self.calls += 1
        return hidden_states, hidden_states, None


def _build_predictor():
    predictor = mtp_module.AscendQwen4ExpMultiTokenPredictor.__new__(
        mtp_module.AscendQwen4ExpMultiTokenPredictor
    )
    nn.Module.__init__(predictor)
    predictor.num_mtp_layers = 1
    predictor.layers = nn.ModuleList([_FakeLayer()])
    predictor.hyper_connection_mixer = _FakeMixer()
    predictor.use_hc_sequence_parallel = False
    predictor.hidden_size = HIDDEN_SIZE
    predictor._prefill_rows = None
    predictor._post_attn_prune = None
    return predictor


def test_post_attn_prune_context_sets_and_restores_state():
    predictor = _build_predictor()
    assert predictor._post_attn_prune is None
    with predictor.post_attn_prune_context(skip_sample=True, sample_rows=None):
        assert predictor._post_attn_prune == (True, None)
    assert predictor._post_attn_prune is None


def test_skip_sample_prunes_post_attention_moe():
    predictor = _build_predictor()
    positions = torch.tensor([1])
    with predictor.post_attn_prune_context(skip_sample=True, sample_rows=None):
        sample, multi = predictor(
            input_ids=None,
            positions=positions,
            intermediate_tensors={"hidden_states": torch.ones(2, HIDDEN_SIZE)},
        )
    layer = predictor.layers[0]
    assert layer.calls[-1]["skip_post_attn"] is True
    assert predictor.hyper_connection_mixer.calls == 0
    assert torch.equal(sample, multi)


def test_decode_step_keeps_post_attention_work():
    predictor = _build_predictor()
    positions = torch.tensor([1])
    predictor(
        input_ids=None,
        positions=positions,
        intermediate_tensors={"hidden_states": torch.ones(2, HIDDEN_SIZE)},
    )
    assert predictor.layers[0].calls[-1]["skip_post_attn"] is False
    assert predictor.hyper_connection_mixer.calls == 1


def _build_decoder_layer():
    layer = model_module.AscendQwen4ExpDecoderLayer.__new__(model_module.AscendQwen4ExpDecoderLayer)
    nn.Module.__init__(layer)
    layer.ple = None
    layer.layer_type = "indexed_attention"
    layer.use_hc_sequence_parallel = False
    layer.use_sequence_parallel = False
    layer.attn_hyper_connection = SimpleNamespace(
        mix=lambda hs: (hs, hs, None),
        combine_and_mix=lambda hs, attn, inj: (hs, attn, None),
    )
    layer.self_attn = lambda hidden_states, positions: hidden_states * 3
    layer.mlp_hyper_connection = SimpleNamespace(
        combine_and_mix=lambda hs, attn, inj: (hs + attn, attn, None),
    )
    layer.mlp = nn.Module()
    layer.mlp.forward = lambda block_input, already_sequence_parallel=False: block_input * 5
    return layer


def test_layer_skip_post_attn_returns_attention_only():
    layer = _build_decoder_layer()
    positions = torch.tensor([1])
    out = layer(
        hidden_states=torch.ones(2, HIDDEN_SIZE),
        prev_block_output=None,
        prev_injection=None,
        positions=positions,
        input_ids=None,
        query_start_loc=None,
        ngram_context=None,
        skip_post_attn=True,
    )
    attn_out, block_output, injection = out
    assert torch.equal(attn_out, torch.ones(2, HIDDEN_SIZE) * 3)
    assert block_output is None and injection is None


def test_layer_without_skip_runs_moe():
    layer = _build_decoder_layer()
    positions = torch.tensor([1])
    hidden_states, mlp_out, _ = layer(
        hidden_states=torch.ones(2, HIDDEN_SIZE),
        prev_block_output=None,
        prev_injection=None,
        positions=positions,
        input_ids=None,
        query_start_loc=None,
        ngram_context=None,
    )
    assert hidden_states.shape == (2, HIDDEN_SIZE)
    assert torch.equal(mlp_out, torch.ones(2, HIDDEN_SIZE) * 15)


def _build_speculator(predictor):
    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.method = "mtp"
    spec.pcp_manager = None
    spec.dp_size = 1
    spec._eplb_dummy_run = False
    spec.model = SimpleNamespace(model=predictor)
    return spec


def test_speculator_selects_single_layer_qwen4_predictor():
    predictor = _build_predictor()
    spec = _build_speculator(predictor)
    assert spec._get_single_layer_qwen4_mtp() is predictor


@pytest.mark.parametrize(
    ("num_mtp_layers", "dp_size"),
    [(2, 1), (1, 2)],
)
def test_speculator_rejects_unsupported_qwen4_configs(num_mtp_layers, dp_size):
    predictor = _build_predictor()
    predictor.num_mtp_layers = num_mtp_layers
    spec = _build_speculator(predictor)
    spec.dp_size = dp_size
    assert spec._get_single_layer_qwen4_mtp() is None
