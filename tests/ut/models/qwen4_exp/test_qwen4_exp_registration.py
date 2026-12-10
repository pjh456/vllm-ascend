# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import patch

from vllm_ascend import models


def _registrations() -> list[tuple[str, str]]:
    registrations: list[tuple[str, str]] = []
    with patch.object(
        models.ModelRegistry,
        "register_model",
        side_effect=lambda architecture, model_cls: registrations.append((architecture, model_cls)),
    ):
        models.register_model()
    return registrations


def test_qwen4_moe_architectures_resolve_to_the_ascend_model():
    registrations = _registrations()
    targets = dict(registrations)

    assert targets["Qwen4MoeForConditionalGeneration"] == (
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration"
    )
    assert targets["Qwen4MoeForCausalLM"] == "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForCausalLM"
    architectures = [architecture for architecture, _ in registrations]
    assert len(architectures) == len(set(architectures))
