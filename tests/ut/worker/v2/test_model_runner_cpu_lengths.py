# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Parity checks for the vectorised seq-lens CPU mirror update."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2.model_runner import NPUModelRunner, _write_seq_lens_cpu


def _old_loop(seq_lens: np.ndarray, num_computed: np.ndarray, idx_mapping: np.ndarray, scheduled: np.ndarray) -> None:
    """The previous per-request implementation, kept as the test oracle."""
    for i, req_index in enumerate(idx_mapping):
        seq_lens[i] = num_computed[req_index] + scheduled[i]


@pytest.mark.parametrize("num_reqs", [1, 8, 96])
@pytest.mark.parametrize("seed", [0, 1])
def test_vectorized_matches_loop(num_reqs: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    max_reqs = 128
    num_computed = rng.integers(0, 300_000, size=max_reqs, dtype=np.int32)
    # Shuffled batch order: row i belongs to a different request-state row.
    idx_mapping = rng.permutation(max_reqs)[:num_reqs].astype(np.int64)
    # Mix decode rows (1 token) with prefill/spec rows (up to 8).
    scheduled = rng.integers(1, 9, size=num_reqs, dtype=np.int32)

    expected = np.full(max_reqs, -1, dtype=np.int32)
    actual = np.full(max_reqs, -1, dtype=np.int32)
    _old_loop(expected, num_computed, idx_mapping, scheduled)
    _write_seq_lens_cpu(actual, num_computed, idx_mapping, scheduled)

    assert np.array_equal(actual[:num_reqs], expected[:num_reqs])
    # Graph-padding rows must stay untouched.
    assert np.all(actual[num_reqs:] == -1)


def test_method_prebuilt_batch_order() -> None:
    num_computed = torch.tensor([5, 100, 7, 42], dtype=torch.int32)
    seq_lens = np.zeros(4, dtype=np.int32)
    runner = SimpleNamespace(
        req_states=SimpleNamespace(
            req_id_to_index={"a": 2, "b": 0, "c": 3},
            num_computed_tokens_cpu=num_computed,
        ),
        input_buffers=SimpleNamespace(seq_lens_np=seq_lens),
        speculator=None,
        sync_spec_pp_cpu_counts=False,
    )
    NPUModelRunner._update_seq_lens_cpu(
        runner,
        SimpleNamespace(num_scheduled_tokens={}),
        ["a", "b", "c"],
        np.array([2, 0, 3], dtype=np.int64),
        np.array([4, 1, 8], dtype=np.int32),
    )
    # (7+4, 5+1, 42+8); the fourth request is not in the batch.
    assert seq_lens.tolist() == [11, 6, 50, 0]


def test_method_prebuilt_and_fallback_agree() -> None:
    num_computed = torch.tensor([5, 100, 7], dtype=torch.int32)
    req_ids = ["a", "b", "c"]
    scheduled_dict = {"a": 4, "b": 1, "c": 8}
    scheduled = np.array([4, 1, 8], dtype=np.int32)
    idx_mapping = np.array([0, 1, 2], dtype=np.int64)

    def make_runner() -> SimpleNamespace:
        return SimpleNamespace(
            req_states=SimpleNamespace(
                req_id_to_index={"a": 0, "b": 1, "c": 2},
                num_computed_tokens_cpu=num_computed,
            ),
            input_buffers=SimpleNamespace(seq_lens_np=np.zeros(3, dtype=np.int32)),
            speculator=None,
            sync_spec_pp_cpu_counts=False,
        )

    fast = make_runner()
    NPUModelRunner._update_seq_lens_cpu(
        fast, SimpleNamespace(num_scheduled_tokens=scheduled_dict), req_ids, idx_mapping, scheduled
    )
    slow = make_runner()
    NPUModelRunner._update_seq_lens_cpu(slow, SimpleNamespace(num_scheduled_tokens=scheduled_dict), req_ids)
    assert fast.input_buffers.seq_lens_np.tolist() == [9, 101, 15]
    assert np.array_equal(fast.input_buffers.seq_lens_np, slow.input_buffers.seq_lens_np)
