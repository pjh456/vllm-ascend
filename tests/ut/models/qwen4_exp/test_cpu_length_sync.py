# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for the Qwen4 optimistic CPU-length capability gate."""

import unittest

from vllm_ascend.models.qwen4_exp import cpu_length_sync
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


class _DFlash2Speculator:
    """Stands in for AscendDFlash2Speculator without importing the NPU drafter."""


class _DFlash2Subclass(_DFlash2Speculator):
    pass


class TestSpeculatorMayUseOptimisticLengths(unittest.TestCase):
    def test_mtp_speculator_may_use_bounds(self):
        speculator = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
        self.assertTrue(cpu_length_sync._speculator_may_use_optimistic_lengths(speculator))

    def test_dflash2_speculator_keeps_exact_lengths(self):
        # Qwen4 DFlash2's target feeds this mirror to FIA as an exact KV length,
        # so a fast-path patch that re-enables it must fail here.
        self.assertFalse(cpu_length_sync._speculator_may_use_optimistic_lengths(_DFlash2Speculator()))

    def test_dflash2_subclass_keeps_exact_lengths(self):
        self.assertFalse(cpu_length_sync._speculator_may_use_optimistic_lengths(_DFlash2Subclass()))

    def test_absent_speculator_keeps_exact_lengths(self):
        self.assertFalse(cpu_length_sync._speculator_may_use_optimistic_lengths(None))
