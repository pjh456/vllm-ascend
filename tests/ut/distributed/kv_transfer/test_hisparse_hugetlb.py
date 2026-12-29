# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the hugetlb-backed HiSparse Host pool owner selection."""

import ctypes
from types import SimpleNamespace as NS

import pytest

from vllm_ascend.hisparse import host_pool

HP = 2 * 1024 * 1024

FAKE_MEMINFO = """MemTotal:       1048576000 kB
HugePages_Total:  331776
HugePages_Free:   331776
Hugepagesize:     2048 kB
"""


def test_parse_meminfo_hugepages_converts_kb_to_bytes():
    assert host_pool._parse_meminfo_hugepages(FAKE_MEMINFO) == (HP, 331776 * HP)


def test_parse_meminfo_missing_fields_returns_none():
    assert host_pool._parse_meminfo_hugepages("MemTotal: 1000 kB\nHugepagesize: 2048 kB\n") is None
    assert host_pool._parse_meminfo_hugepages("") is None


@pytest.fixture
def fake_libc(monkeypatch):
    """Serve hugetlb mmaps from plain anonymous 4K mappings, 2M-aligned."""
    real = ctypes.CDLL(None, use_errno=True)
    real.mmap.restype = ctypes.c_void_p
    real.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    calls = []

    class Callable:
        def __init__(self, fn):
            self.restype = None
            self.argtypes = None
            self._fn = fn

        def __call__(self, *args):
            return self._fn(*args)

    def do_mmap(addr, length, prot, flags, fd, offset):
        assert flags & host_pool._MAP_HUGETLB
        base = real.mmap(None, length + HP, prot, 0x22, -1, 0)
        aligned = -(-base // HP) * HP
        calls.append((aligned, length, flags))
        return aligned

    class Libc:
        mmap = Callable(do_mmap)
        mlock = Callable(lambda addr, length: state["mlock_rc"])
        munmap = Callable(lambda addr, length: 0)

    state = {"mlock_rc": 0}
    monkeypatch.setattr(host_pool, "_hugetlb_libc", lambda: Libc())
    return NS(calls=calls, state=state)


def test_hugetlb_owner_covers_request_and_is_hugepage_aligned(monkeypatch, fake_libc):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: (HP, 331776 * HP))
    nbytes = 5 * 1024 * 1024 + 123
    owner = host_pool._allocate_hugetlb_owner(nbytes)
    assert len(owner) == 3 * HP  # rounded up to a multiple of the hugepage size
    assert owner.data_ptr() % HP == 0
    assert fake_libc.calls[0][1] == 3 * HP


def test_hugetlb_owner_falls_back_when_reservation_is_too_small(monkeypatch):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: (HP, 2 * HP))
    with pytest.raises(MemoryError, match="free bytes"):
        host_pool._allocate_hugetlb_owner(10 * HP)


def test_hugetlb_owner_without_reservation_raises(monkeypatch):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: None)
    with pytest.raises(MemoryError):
        host_pool._allocate_hugetlb_owner(HP)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("auto", "auto"), ("1", "force"), ("0", "off"), ("TRUE", "force"), (" off ", "off")],
)
def test_hugetlb_env_override(monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_HUGETLB", value)
    assert host_pool._hugetlb_pool_mode() == expected


def test_select_hugetlb_owner_auto_falls_back_and_force_raises(monkeypatch):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: (HP, HP))
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_HUGETLB", "auto")
    assert host_pool._select_hugetlb_owner(10 * HP) is None
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_HUGETLB", "1")
    with pytest.raises(MemoryError):
        host_pool._select_hugetlb_owner(10 * HP)
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_HUGETLB", "0")
    assert host_pool._select_hugetlb_owner(10 * HP) is None


def test_select_hugetlb_owner_returns_locked_mapping_when_enough(monkeypatch, fake_libc):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: (HP, 331776 * HP))
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_HUGETLB", "auto")
    owner = host_pool._select_hugetlb_owner(HP + 1)
    assert owner is not None and len(owner) == 2 * HP


def test_hugetlb_owner_continues_unlocked_when_mlock_hits_rlimit(monkeypatch, fake_libc):
    monkeypatch.setattr(host_pool, "_probe_hugepage_reservation", lambda: (HP, 331776 * HP))
    fake_libc.state["mlock_rc"] = 1
    owner = host_pool._allocate_hugetlb_owner(HP)
    assert owner is not None and len(owner) == HP
