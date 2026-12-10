# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for the Qwen4 optimistic CPU-length capability gate."""

import unittest
from unittest import mock

from vllm_ascend.models.qwen4_exp import cpu_length_sync


class _FakeDFlash2Speculator:
    pass


class _FakeMTPSpeculator:
    pass


class TestRequiresExactCpuLengths(unittest.TestCase):
    def test_dflash2_speculator_requires_exact_lengths(self):
        with mock.patch.object(cpu_length_sync, "_dflash2_speculator_type", return_value=_FakeDFlash2Speculator):
            self.assertTrue(cpu_length_sync._requires_exact_cpu_lengths(_FakeDFlash2Speculator()))

    def test_other_speculator_may_use_optimistic_lengths(self):
        with mock.patch.object(cpu_length_sync, "_dflash2_speculator_type", return_value=_FakeDFlash2Speculator):
            self.assertFalse(cpu_length_sync._requires_exact_cpu_lengths(_FakeMTPSpeculator()))

    def test_unavailable_dflash2_module_keeps_previous_behavior(self):
        with mock.patch.object(cpu_length_sync, "_dflash2_speculator_type", return_value=None):
            self.assertFalse(cpu_length_sync._requires_exact_cpu_lengths(object()))
