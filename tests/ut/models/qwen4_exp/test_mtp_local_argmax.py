# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the AscendQwen4ExpMTP local-argmax LM-head startup checks."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


def test_mtp_load_model_rejects_unsupported_local_argmax_lm_head(monkeypatch: pytest.MonkeyPatch) -> None:
    nested_head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(nested_head)
    nested_head.parallel_mode = VocabParallelMode.PCP_X_TP

    draft_model = torch.nn.Module()
    draft_model.shared_head = torch.nn.Module()
    draft_model.shared_head.head = nested_head

    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.use_local_argmax_reduction = True
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))
    spec.model = draft_model  # type: ignore[assignment]
    monkeypatch.setattr(TargetDependentARSpeculator, "load_model", lambda self, _target: None)

    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        spec.load_model(torch.nn.Identity())

    # AscendQwen4ExpMTP keeps the self-contained TP pack/reduce get_top_tokens.
    assert hasattr(AscendQwen4ExpMTP, "get_top_tokens")
