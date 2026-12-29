# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Own pinned HiSparse Host storage and its device mapping.

Core registers an aligned pageable allocation through ``pin_tensor``. AIV
mapping alone does not make that storage a valid asynchronous DMA destination
on Ascend. Use pinned storage and Core's existing release ownership.
Remove the allocation adapter when Core exposes a backend Host-allocation hook.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import socket
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.triton_utils import triton

from vllm_ascend import envs

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig

share_host_pool_for_planning: ContextVar[bool] = ContextVar("share_host_pool_for_planning", default=False)

_ACL_HOST_REGISTER_MAPPED = 0
_ACL_HAC_AIV = 3
_LEGACY_MEMFABRIC_POOL = Lock()

# Linux mmap flags for the hugetlb-backed HiSparse Host pool owner.
# MAP_HUGETLB is 0x40000 on asm-generic (arm64/x86); the kernel silently
# drops unknown flag bits, so a wrong value degrades to plain anon pages.
_MAP_PRIVATE = 0x02
_MAP_ANONYMOUS = 0x20
_MAP_HUGETLB = 0x40000
_PROT_READ = 0x1
_PROT_WRITE = 0x2

# One-shot info log per process: pool allocation runs once per worker, so the
# flag only gates the single "hugetlb chosen" log line.
_hugetlb_owner_logged = False


# shortcut: TransferEngine has process-lifetime MRs; retain shared owners until worker exit.
_shared_owners: list[torch.Tensor] = []
# TransferEngine keeps process-wide memory registrations even after cache unpin.
_pd_urma_owners: list[tuple[torch.Tensor, ExitStack]] = []
_active_dedup_host_state: tuple[bool, bool] = (False, True)


def get_hisparse_host_pool_dedup_state() -> tuple[bool, bool]:
    """Return (dedup_active, is_host_writer) for the active process-local HiSparse Host pool."""
    return _active_dedup_host_state


def validate_hisparse_pd_order(vllm_config) -> None:
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    extra = transfer.kv_connector_extra_config or {}
    children = (
        extra.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra}]
    )
    names = [child.get("kv_connector") for child in children]
    for index, child in enumerate(children):
        if (
            names[index] == "MooncakeConnectorV2"
            and (child.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        ):
            if "HiSparseConnector" not in names:
                raise ValueError("MemFabric requires Ascend's HiSparseConnector")
            if names.index("HiSparseConnector") > index:
                raise ValueError("Ascend HiSparseConnector must precede MooncakeConnectorV2 in MultiConnector")


class _KVHeadReplicaGroup:
    """Partition a TP group into contiguous KV-head replica subgroups over its CPU group."""

    def __init__(self, tp_group, replica_size: int) -> None:
        if replica_size <= 1 or tp_group.world_size % replica_size != 0:
            raise ValueError(f"Invalid KV-head replica_size={replica_size} for tp_size={tp_group.world_size}")
        self._tp_group = tp_group
        self.world_size = replica_size
        self.num_groups = tp_group.world_size // replica_size
        self.group_index = tp_group.rank_in_group // replica_size
        self.rank_in_group = tp_group.rank_in_group % replica_size
        self._leader_tp_rank = self.group_index * replica_size

    def allocate_port(self) -> int:
        """Allocate distinct TCP ports on TP rank 0 so sibling MemFabric groups never collide."""
        ports: list[int] | None = None
        if self._tp_group.rank_in_group == 0:
            sockets: list[socket.socket] = []
            try:
                ports = []
                for _ in range(self.num_groups):
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.bind(("127.0.0.1", 0))
                    ports.append(int(sock.getsockname()[1]))
                    sockets.append(sock)
            finally:
                for sock in sockets:
                    sock.close()
        ports = self._tp_group.broadcast_object(ports, src=0)
        if not ports or len(ports) != self.num_groups:
            raise RuntimeError("Failed to allocate distinct MemFabric ports for KV-head replica groups")
        return ports[self.group_index]

    def broadcast_object(self, obj, src: int = 0):
        gathered = [None] * self._tp_group.world_size
        torch.distributed.all_gather_object(gathered, obj, group=self._tp_group.cpu_group)
        return gathered[self._leader_tp_rank + src]

    def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
        self._tp_group.cpu_all_reduce_(tensor)

    def barrier(self) -> None:
        self._tp_group.barrier()


def _kv_head_replica_size(vllm_config, kv_cache_config) -> int:
    """Return TP replica count sharing identical GQA KV heads, or 1 if dedup is inapplicable."""
    if envs.VLLM_ASCEND_HISPARSE_DEDUP_KV_HEAD_HOST == "0":
        return 1
    if vllm_config is None or kv_cache_config is None:
        return 1
    if getattr(kv_cache_config, "hisparse_shared_host_pool", False):
        return 1
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if not _uses_memfabric(transfer) or uses_memfabric_pd(transfer):
        return 1
    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is None:
        return 1
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
    pcp_size = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
    if tp_size <= 1 or pcp_size != 1 or dcp_size != 1:
        return 1
    model_config = getattr(vllm_config, "model_config", None)
    get_total_kv = getattr(model_config, "get_total_num_kv_heads", None)
    if not callable(get_total_kv):
        return 1
    total_num_kv_heads = int(get_total_kv())
    if total_num_kv_heads <= 0 or tp_size <= total_num_kv_heads or tp_size % total_num_kv_heads != 0:
        return 1
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    if not groups:
        return 1

    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

    host_groups = [g for g in groups if getattr(g, "host_resident", False)]
    if not host_groups:
        host_groups = [
            g for g in groups if getattr(getattr(g, "manager_cls", None), "__name__", "") == "HiSparseSourceManager"
        ]
    if not host_groups:
        return 1
    saw_spec = False
    for group in host_groups:
        specs_map = getattr(group, "kv_cache_specs", None)
        if specs_map is not None:
            specs = tuple(specs_map.values())
        else:
            spec = getattr(group, "kv_cache_spec", None)
            inner = getattr(spec, "kv_cache_specs", None)
            specs = tuple(inner.values()) if inner is not None else ((spec,) if spec is not None else ())
        for layer_spec in specs:
            saw_spec = True
            if isinstance(layer_spec, MLAAttentionSpec) or not isinstance(layer_spec, AttentionSpec):
                return 1
            if int(getattr(layer_spec, "num_kv_heads", 0)) != 1:
                return 1
    if not saw_spec:
        return 1
    return tp_size // total_num_kv_heads


class MemFabricSharedHostRegion:
    """One Offload SHARED contribution, exposed through Core's region contract."""

    def __init__(self, tensor_sizes: list[int], *, group=None) -> None:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port
        from vllm.v1.hisparse.runtime import check_hisparse_host_memory

        self._size = sum(tensor_sizes)
        if self._size <= 0 or any(size <= 0 for size in tensor_sizes):
            raise ValueError("Shared HiSparse Host tensors must be nonempty")
        rank = group.rank_in_group if group is not None else 0
        leader = rank == 0
        pool_size = triton.cdiv(self._size, 1024**3) * 1024**3
        preallocated_port = group.allocate_port() if isinstance(group, _KVHeadReplicaGroup) else None
        port = error = None
        if leader:
            try:
                # Offload commits the physical pool in initialize(), before empty().
                check_hisparse_host_memory(pool_size)
                port = preallocated_port if preallocated_port is not None else get_open_port()
            except Exception as exc:
                error = str(exc)
        if group is not None:
            port, error = group.broadcast_object((port, error), src=0)
            if isinstance(group, _KVHeadReplicaGroup):
                prep_failures = torch.tensor([error is not None], dtype=torch.int32)
                group.cpu_all_reduce_(prep_failures)
                if bool(prep_failures.item()) and error is None:
                    error = "failed on another KV-head replica group"
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = pool_size
        config.alloc_size = pool_size if leader else 0
        config.world_size = group.world_size if group is not None else 1
        config.rank_id = rank
        config.scene = offload.Scene.SHARED
        config.flags = offload.OFFLOAD_FLAG_HOST_SHM
        config.store_url = f"tcp://127.0.0.1:{port}"
        # The SDK owns both the shared storage and its per-device mappings.
        try:
            status = offload.initialize(config)
            init_error = f"status {status}" if status != 0 else None
        except Exception as exc:
            init_error = str(exc)
        if group is not None:
            failures = torch.tensor([init_error is not None], dtype=torch.int32)
            group.cpu_all_reduce_(failures)
            failed = bool(failures.item())
        else:
            failed = init_error is not None
        if failed:
            detail = f": {init_error}" if init_error is not None else " on another TP rank"
            raise RuntimeError(f"MemFabric shared HiSparse Host pool initialization failed{detail}")
        if group is not None:
            group.barrier()
        self._bind_host_pool(offload, pool_size, group, leader=leader)

    def _bind_host_pool(self, offload, pool_size: int, group, *, leader: bool) -> None:
        result: tuple[int | None, int | None, int, str | None] | None = None
        owner = None
        if leader:
            try:
                owner = offload.empty([pool_size], dtype=torch.int8, pin_memory=True)
                if owner.numel() != pool_size or not owner.is_contiguous():
                    raise RuntimeError("MemFabric returned an invalid shared Host allocation")
                device_ptr = offload.get_dva(owner.data_ptr())
                if not device_ptr:
                    raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
                mapping = MappedHostTensor(owner, memfabric_device_ptr=device_ptr)
                result = (owner.data_ptr(), mapping.device_ptr, pool_size, None)
            except Exception as exc:
                result = (None, None, pool_size, str(exc))
        if group is not None:
            result = group.broadcast_object(result, src=0)
        assert result is not None
        address, device_ptr, registered_size, error = result
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        if not address or address % mmap.PAGESIZE:
            raise RuntimeError("MemFabric shared Host address is null or not page aligned")
        if registered_size != pool_size or not device_ptr:
            raise RuntimeError("MemFabric shared Host mapping differs from the initialized pool")
        if not leader:
            # Metadata-only view: SDK import supplies device access, not a follower CPU mapping.
            buffer = (ctypes.c_ubyte * pool_size).from_address(address)
            owner = torch.frombuffer(buffer, dtype=torch.int8)
            # Legacy VMM imports expose the common VA; mapped Host pools need a local DVA lookup.
            local_device_ptr = device_ptr if device_ptr == address else offload.get_dva(address)
            if not local_device_ptr:
                raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
            mapping = MappedHostTensor(owner, memfabric_device_ptr=local_device_ptr)
        if owner is None:
            raise RuntimeError("MemFabric shared HiSparse Host allocation is missing")
        self.base_tensor = owner
        self.base_tensor._hisparse_registration = mapping
        _shared_owners.append(owner)

    def cleanup(self) -> None:
        # TransferEngine MRs retain the backing until process exit.
        pass


@dataclass
class UrmaPool:
    arena: Any
    zero_address: int
    device: torch.device
    urma_resources: Any = None


class MappedHostTensor:
    """Retain mapped CPU storage until explicit close.

    Close only after all streams and graphs using this mapping have completed
    and been destroyed. No destructor unmaps memory behind asynchronous work.
    """

    def __init__(self, tensor: torch.Tensor, *, memfabric_device_ptr: int | None = None) -> None:
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse host mapping requires a contiguous CPU tensor")
        self.tensor = tensor
        self.host_address = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        if not self.nbytes:
            raise ValueError("Cannot register an empty HiSparse host allocation")
        device_index = torch.npu.current_device()
        self.device = torch.device("npu", device_index)
        self.closed = False
        self.offload_manager: AscendHiSparseOffloadManager
        self._urma_pool: UrmaPool | None = None
        self._memfabric_cleanup: ExitStack | None = None
        self._lib: ctypes.CDLL | None = None
        if memfabric_device_ptr is not None:
            # MemFabric provides AIV host-memory mapping on older HDK releases such as 25.5.1.
            # Reuse the device address from the MemFabric arena's existing mapping.
            # The arena releases the mapping during cleanup.
            self.device_ptr = memfabric_device_ptr
            return
        # Native ACL AIV host-memory mapping requires HDK 26.1 or later.
        # Check support, then register the pinned host range. close() unregisters it.
        self._lib = ctypes.CDLL("libascendcl.so")
        self._lib.aclrtHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.aclrtHostRegister.restype = ctypes.c_int
        self._lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
        self._lib.aclrtHostUnregister.restype = ctypes.c_int
        self._lib.aclrtHostMemMapCapabilities.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self._lib.aclrtHostMemMapCapabilities.restype = ctypes.c_int
        capability = ctypes.c_int()
        status = self._lib.aclrtHostMemMapCapabilities(device_index, _ACL_HAC_AIV, ctypes.byref(capability))
        if status or not capability.value:
            raise RuntimeError(
                f"HiSparse requires AIV host-memory mapping: status={status}, capability={capability.value}"
            )
        # The upstream host-pool allocator supplies an aligned subview of a
        # larger backing allocation. Register that range, not its unaligned
        # storage base; retained tensor ownership still retains the backing.
        mapped = ctypes.c_void_p()
        status = self._lib.aclrtHostRegister(
            self.host_address, self.nbytes, _ACL_HOST_REGISTER_MAPPED, ctypes.byref(mapped)
        )
        if status:
            raise RuntimeError(f"aclrtHostRegister for HiSparse failed: {status}")
        device_ptr = mapped.value
        if device_ptr is None:
            self._lib.aclrtHostUnregister(self.host_address)
            raise RuntimeError("aclrtHostRegister returned a null device pointer for HiSparse")
        self.device_ptr = device_ptr

    def address_of(self, tensor: torch.Tensor) -> int:
        offset = tensor.data_ptr() - self.host_address
        size = tensor.numel() * tensor.element_size()
        if self.closed or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse source must be a contiguous view of a live mapped allocation")
        if offset < 0 or offset + size > self.nbytes:
            raise ValueError("HiSparse source is outside its registered host allocation")
        return self.device_ptr + offset

    def close(self) -> None:
        if self.closed:
            return
        if self._urma_pool is not None and self._urma_pool.urma_resources is not None:
            self._urma_pool.urma_resources.close()
        if self._memfabric_cleanup is not None:
            self._memfabric_cleanup.close()
        elif self._lib is not None:
            status = self._lib.aclrtHostUnregister(self.host_address)
            if status:
                raise RuntimeError(f"aclrtHostUnregister for HiSparse failed: {status}")
        self.closed = True
        self._urma_pool = None


class _UrmaCleanupError(RuntimeError):
    """Raised when cleaning up a partially initialized AICPU pool fails."""


def _checked_cleanup(fn, *args) -> None:
    try:
        status = fn(*args)
    except Exception as exc:
        name = getattr(fn, "__name__", repr(fn))
        raise _UrmaCleanupError(f"AICPU pool cleanup failed in {name}: {exc}") from exc
    # Offload.free returns an integer status, uninitialize returns None.
    if status is not None and status != 0:
        name = getattr(fn, "__name__", repr(fn))
        raise _UrmaCleanupError(f"AICPU pool cleanup failed in {name}: status={status}")


def allocate_urma_host(size: int) -> MappedHostTensor:
    """Allocate an AICPU arena with an alias for ordinary AIV gathers."""
    from vllm.v1.hisparse.runtime import check_hisparse_host_memory

    from vllm_ascend.hisparse.urma_prefetch import _device_builder

    if size <= 0:
        raise ValueError("HiSparse Host KV size must be positive")
    try:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port

        # Each private worker / pure-DP replica owns one independent SHARED arena.
        # The Offload communicator does not include other TP or DP ranks.
        arena = offload.Offload()
        config = offload.OffloadConfig()
        config.executor = offload.Executor.AICPU
        config.scene = offload.Scene.SHARED
        config.world_size = 1
        config.rank_id = 0
        config.store_url = f"tcp://127.0.0.1:{get_open_port()}"
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("HiSparse URMA prefetch requires a compatible MemFabric AICPU executor") from exc
    # Check cleanup hooks before acquiring resources, and copy/DVA hooks before publishing or capture.
    for method in ("uninitialize", "free", "sparse_copy", "get_dva"):
        if not callable(getattr(arena, method, None)):
            raise AttributeError(f"MemFabric Offload requires a callable {method}")
    _device_builder()
    page = mmap.PAGESIZE
    # Reserve a separate zero row for misses with an out-of-range Host index.
    # The SDK's suballocation may start at an offset within a page.
    aligned_size = triton.cdiv(size, page) * page
    allocated = aligned_size + page + page - 1
    capacity = triton.cdiv(allocated, 1 << 30) * (1 << 30)
    check_hisparse_host_memory(capacity)
    config.device_id = torch.npu.current_device()
    config.reserve_size = config.alloc_size = capacity
    config.flags = 0
    with ExitStack() as cleanup:
        status = arena.initialize(config)
        if status:
            raise RuntimeError(f"Could not initialize the AICPU KV pool: {status}")
        cleanup.callback(_checked_cleanup, arena.uninitialize)
        block = arena.malloc(allocated)
        if not block:
            raise MemoryError(f"Could not allocate {allocated} bytes for the AICPU KV pool")
        cleanup.callback(_checked_cleanup, arena.free, block)
        host = triton.cdiv(block, page) * page
        zero = host + aligned_size
        # sparse_copy uses the original Host VA. AIV needs this worker's local DVA.
        alias = arena.get_dva(host)
        if not alias or not 0 < alias <= (1 << 64) - size or arena.get_dva(host + size - 1) != alias + size - 1:
            raise RuntimeError("MemFabric did not expose a contiguous AIV mapping for the Host KV pool")
        ctypes.memset(zero, 0, page)
        payload = torch.frombuffer((ctypes.c_int8 * size).from_address(host), dtype=torch.int8)
        mapping = MappedHostTensor(payload, memfabric_device_ptr=alias)
        mapping._urma_pool = UrmaPool(arena, zero, mapping.device)
        mapping._memfabric_cleanup = cleanup.pop_all()
        return mapping


def _parse_meminfo_hugepages(text: str) -> tuple[int, int] | None:
    """Parse (hugepage_size_bytes, free_bytes) from /proc/meminfo text, or None."""
    free_pages = page_size_kb = None
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        if fields[0] == "HugePages_Free:":
            free_pages = int(fields[1])
        elif fields[0] == "Hugepagesize:":
            # The kernel reports this in kB; convert to bytes.
            page_size_kb = int(fields[1])
    if not free_pages or not page_size_kb:
        return None
    return page_size_kb * 1024, free_pages * page_size_kb * 1024


def _probe_hugepage_reservation() -> tuple[int, int] | None:
    """Return (hugepage_size_bytes, free_bytes) from /proc/meminfo, or None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as meminfo:
            return _parse_meminfo_hugepages(meminfo.read())
    except OSError:
        return None


def _hugetlb_libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def _hugetlb_pool_mode() -> str:
    """Resolve VLLM_ASCEND_HISPARSE_HUGETLB to "force", "off", or "auto"."""
    value = str(envs.VLLM_ASCEND_HISPARSE_HUGETLB).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return "force"
    if value in ("0", "false", "no", "off", "disable", "disabled"):
        return "off"
    return "auto"


def _allocate_hugetlb_owner(nbytes: int) -> torch.Tensor:
    """Map nbytes of reserved hugetlb pages as a locked owner buffer.

    Deterministic 2M pages keep the registered HiSparse pool contiguous in
    physical memory and avoid 4K page splitting under aclrtHostRegister.
    Raises MemoryError when the reservation cannot cover nbytes.
    """
    probe = _probe_hugepage_reservation()
    if probe is None:
        raise MemoryError("no hugetlb reservation reported by /proc/meminfo")
    page_size, free_bytes = probe
    aligned = triton.cdiv(nbytes, page_size) * page_size
    if free_bytes < aligned:
        raise MemoryError(f"hugetlb reservation has {free_bytes} free bytes, need {aligned}")
    libc = _hugetlb_libc()
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    addr = libc.mmap(None, aligned, _PROT_READ | _PROT_WRITE, _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_HUGETLB, -1, 0)
    if addr is None or addr == ctypes.c_void_p(-1).value:
        raise OSError(f"hugetlb mmap failed: errno={ctypes.get_errno()}")
    libc.mlock.restype = ctypes.c_int
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if libc.mlock(ctypes.c_void_p(addr), aligned):
        # Container memlock rlimits (e.g. Docker's 64K default) reject this
        # even though hugetlb pages are unswappable; keep the mapping.
        logger.info(
            "HiSparse hugetlb owner mlock failed (errno=%d); continuing unlocked.",
            ctypes.get_errno(),
        )
    owner = torch.frombuffer((ctypes.c_char * aligned).from_address(addr), dtype=torch.uint8)
    global _hugetlb_owner_logged
    if not _hugetlb_owner_logged:
        _hugetlb_owner_logged = True
        logger.info(
            "HiSparse Host pool owner backed by hugetlb pages: %d bytes mapped (%d free at probe).",
            aligned,
            free_bytes,
        )
    return owner


def _select_hugetlb_owner(nbytes: int) -> torch.Tensor | None:
    """Return a hugetlb owner buffer, or None when the pinned path must run.

    "auto" silently falls back so machines without a hugepage reservation keep
    working; "force" propagates the failure.
    """
    mode = _hugetlb_pool_mode()
    if mode == "off":
        return None
    try:
        return _allocate_hugetlb_owner(nbytes)
    except (MemoryError, OSError) as exc:
        if mode == "force":
            raise
        logger.info("HiSparse hugetlb Host pool unavailable (%s); using pinned 4K pages.", exc)
        return None


def allocate_mapped_host(shape: tuple[int, ...], dtype: torch.dtype, *, memfabric: bool = False) -> torch.Tensor:
    """Allocate page-locked, aligned storage for both DMA and AIV access."""
    count = math.prod(shape)
    nbytes = count * torch.empty((), dtype=dtype).element_size()
    if nbytes <= 0:
        raise ValueError("HiSparse host allocation must be nonempty")
    allocated_bytes = triton.cdiv(nbytes, mmap.PAGESIZE) * mmap.PAGESIZE
    if memfabric:
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port

        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = triton.cdiv(allocated_bytes, 1024**3) * 1024**3
        config.alloc_size = config.reserve_size
        config.world_size = 1
        config.rank_id = 0
        config.scene = offload.Scene.SHARED
        config.flags = offload.OFFLOAD_FLAG_HOST_SHM
        config.store_url = f"tcp://127.0.0.1:{get_open_port()}"
        with ExitStack() as cleanup:
            # SDK 1.3.0 exposes only a process-wide allocator.
            if hasattr(offload, "Offload"):
                arena = offload.Offload()
            else:
                if not _LEGACY_MEMFABRIC_POOL.acquire(blocking=False):
                    raise RuntimeError("This MemFabric SDK supports one HiSparse Host pool per process")
                cleanup.callback(_LEGACY_MEMFABRIC_POOL.release)
                arena = offload
            status = arena.initialize(config)
            if status:
                raise RuntimeError(f"Failed to initialize the MemFabric HiSparse Host pool: {status}")
            cleanup.callback(arena.uninitialize)
            raw = arena.empty([allocated_bytes], dtype=torch.uint8, pin_memory=True)
            if raw.data_ptr() % mmap.PAGESIZE:
                raise RuntimeError("MemFabric HiSparse Host allocation is not page aligned")
            device_ptr = arena.get_dva(raw.data_ptr())
            if not device_ptr:
                raise RuntimeError("MemFabric did not provide a HiSparse device address")
            mapping = MappedHostTensor(raw, memfabric_device_ptr=device_ptr)
            mapping._memfabric_cleanup = cleanup.pop_all()
    else:
        # hugetlb gives deterministic 2M pages for the registered host pool;
        # the probe keeps machines without a hugepage reservation on the
        # existing pinned 4K path.
        owner = _select_hugetlb_owner(allocated_bytes)
        if owner is None:
            # Align a view of PTA's pinned allocation without creating a second pool.
            owner = torch.empty(allocated_bytes + mmap.PAGESIZE - 1, dtype=torch.uint8, pin_memory=True)
            offset = (-owner.data_ptr()) % mmap.PAGESIZE
            raw = owner[offset : offset + allocated_bytes]
        else:
            raw = owner
        mapping = MappedHostTensor(raw)
    tensor = raw[:nbytes].view(dtype).view(shape)
    # Both aliases retain the pinned allocation. Runtime owns the registration
    # through this base tensor until its explicit, drained shutdown.
    tensor._hisparse_registration = mapping
    return tensor


def _uses_memfabric(transfer: KVTransferConfig | None) -> bool:
    if transfer is None:
        return False
    extra = transfer.kv_connector_extra_config or {}
    if transfer.kv_connector == "MultiConnector":
        connectors = extra.get("connectors", [])
    else:
        connectors = [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra}]
    return any(
        connector.get("kv_connector") == "HiSparseConnector"
        and (connector.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        for connector in connectors
    )


def memfabric_pd_options(transfer: KVTransferConfig | None) -> tuple[bool, dict | None]:
    """Return whether this is MemFabric PD and the Decode options, if any."""
    if transfer is None or transfer.kv_connector != "MultiConnector":
        return False, None
    producer = False
    for child in (transfer.kv_connector_extra_config or {}).get("connectors", []):
        if child.get("kv_connector") != "MooncakeConnectorV2":
            continue
        extra = child.get("kv_connector_extra_config") or {}
        role = child.get("kv_role")
        if role in ("kv_consumer", "kv_both"):
            if extra.get("transfer_backend") == "memfabric":
                return True, extra
            if extra.get("hisparse_shared_urma") is True:
                raise ValueError("hisparse_shared_urma=true requires transfer_backend=memfabric")
        elif role == "kv_producer" and extra.get("transfer_backend") == "memfabric":
            producer = True
    return producer, None


def uses_memfabric_pd(transfer: KVTransferConfig | None) -> bool:
    _, consumer = memfabric_pd_options(transfer)
    return consumer is not None


def uses_shared_memfabric_host_pool(transfer: KVTransferConfig | None) -> bool:
    """Whether MemFabric should back one TP-shared HiSparse Host pool."""
    if transfer is None:
        return False
    if uses_memfabric_pd(transfer):
        return True
    return (
        transfer.kv_connector == "HiSparseConnector"
        and (transfer.kv_connector_extra_config or {}).get("transfer_backend") == "memfabric"
    )


@contextmanager
def plan_shared_host_pool(transfer: KVTransferConfig | None) -> Iterator[None]:
    """Select a TP-shared Host pool for MemFabric P/D or standalone MemFabric HiSparse."""
    token = share_host_pool_for_planning.set(uses_shared_memfabric_host_pool(transfer))
    try:
        yield
    finally:
        share_host_pool_for_planning.reset(token)


class AscendHiSparseOffloadManager:
    def __init__(
        self,
        size: int,
        *,
        shared: bool,
        singleton_urma: bool = False,
        allow_urma_fallback: bool = False,
        group=None,
    ) -> None:
        from vllm.distributed import get_tp_group

        if size <= 0:
            raise ValueError("HiSparse Source must be nonempty")
        if shared and singleton_urma:
            raise ValueError("A SHARED singleton cannot back a TP-shared HiSparse layout")
        if group is None and shared:
            group = get_tp_group()
        self.is_host_writer = group is None or group.rank_in_group == 0
        self.num_host_writers = group.num_groups if isinstance(group, _KVHeadReplicaGroup) else 1
        global _active_dedup_host_state
        _active_dedup_host_state = (isinstance(group, _KVHeadReplicaGroup), self.is_host_writer)
        registration = None
        fell_back = False
        if singleton_urma:
            # TransferEngine retains its first MR until process exit. Never replace a live owner.
            if _pd_urma_owners:
                raise RuntimeError("Restart the D worker before replacing a registered SHARED AICPU pool")
            try:
                registration = allocate_urma_host(size)
            except _UrmaCleanupError:
                raise
            except (ImportError, OSError, RuntimeError, MemoryError, ValueError, AttributeError, TypeError) as exc:
                if not allow_urma_fallback or _pd_urma_owners:
                    raise
                fell_back = True
                logger.warning(
                    "HiSparse PD SHARED+AICPU pool unavailable (%s: %s); falling back to SHARED+MTE.",
                    type(exc).__name__,
                    exc,
                )
        if registration is not None:
            self.shared_region = None  # Core TP sharing is disabled for independent DP requests.
            assert registration._memfabric_cleanup is not None
            _pd_urma_owners.append((registration.tensor, registration._memfabric_cleanup))
            registration._memfabric_cleanup = None
            logger.info(
                "HiSparse PD SHARED+AICPU pool ready (mode=%s): world_size=1 rank_id=0 payload=%d",
                "auto" if allow_urma_fallback else "explicit",
                size,
            )
        else:
            region = MemFabricSharedHostRegion([size], group=group)
            self.shared_region = region if group is not None else None
            registration = region.base_tensor._hisparse_registration
            logger.info(
                "HiSparse PD SHARED+MTE pool ready (mode=%s): shared=%s payload=%d",
                "auto_fallback" if fell_back else "mte",
                shared,
                size,
            )
        self.source = registration.tensor[:size]
        self.source._hisparse_registration = registration
        registration.offload_manager = self

    @classmethod
    def from_host_pool(cls, pool):
        registration = getattr(pool.registered, "_hisparse_registration", None)
        manager = getattr(registration, "offload_manager", None)
        if not isinstance(manager, cls):
            raise RuntimeError("Ascend HiSparse worker requires a manager-owned Source")
        return manager


def install() -> None:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.hisparse import runtime
    from vllm.v1.hisparse.backend import get_hisparse_backend

    from vllm_ascend import ascend_config
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    original_pinned = runtime.allocate_pinned_host_pool
    if getattr(original_pinned, "_ascend_pinned_private_pool", False):
        return

    @wraps(original_pinned)
    def allocate_pinned(size):
        backend = get_hisparse_backend()
        if isinstance(backend, AscendHiSparseBackend):
            config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
            transfer = config.kv_transfer_config if config is not None else None
            payload = allocate_mapped_host((size,), torch.int8, memfabric=_uses_memfabric(transfer))
            registration = payload._hisparse_registration
            registered = registration.tensor.view(torch.int8)
            registered._hisparse_registration = registration
            return registered[:size], registered
        return original_pinned(size)

    allocate_pinned.__dict__["_ascend_pinned_private_pool"] = True
    runtime.allocate_pinned_host_pool = allocate_pinned

    original = runtime.HiSparseHostPool.allocate
    if getattr(original, "_ascend_memfabric_host_pool", False):
        return

    @wraps(original)
    def allocate(pool, size):
        shared = pool.kv_cache_config.hisparse_shared_host_pool
        replica_size = _kv_head_replica_size(pool.vllm_config, pool.kv_cache_config)
        # Keep the deploy URMA-mode branches reachable for standalone collocated
        # workers (no shared pool, KV-head dedup or PD memfabric): iYusho's
        # shared/replica/PD gate would bypass the COLLOCATED arena and DISABLED
        # paths below and send them to Core's backend pool allocation.
        if pool.backing is not None or not isinstance(get_hisparse_backend(), AscendHiSparseBackend):
            return original(pool, size)
        from vllm_ascend.hisparse.urma_group import UrmaMode, profiled_urma_bank_state, resolve_urma_mode

        mode = resolve_urma_mode(pool.vllm_config)
        if mode.enabled:
            profiled, total_groups, ready_groups = profiled_urma_bank_state(pool.vllm_config)
            if profiled and ready_groups == 0:
                if mode.explicit:
                    raise RuntimeError("hisparse_shared_urma=true has no URMA-ready HiSparse decode groups")
                if mode is UrmaMode.PD_URMA_AUTO:
                    logger.info(
                        "HiSparse PD URMA auto skipped (0/%d profiled groups ready); using SHARED+MTE.",
                        total_groups,
                    )
                    mode = UrmaMode.PD_MTE
                else:
                    logger.info(
                        "HiSparse collocated URMA skipped (0/%d profiled groups ready); using mapped host memory.",
                        total_groups,
                    )
                    mode = UrmaMode.DISABLED
        if not shared and mode is UrmaMode.COLLOCATED and replica_size <= 1:
            try:
                registration = allocate_urma_host(size)
            except _UrmaCleanupError:
                raise
            except (ImportError, OSError, RuntimeError, MemoryError, ValueError, AttributeError, TypeError) as exc:
                if size <= 0:
                    raise
                # Core retries with the original size, without URMA's GiB rounding.
                logger.warning(
                    "HiSparse URMA host pool unavailable (%s: %s); falling back to mapped host memory.",
                    type(exc).__name__,
                    exc,
                )
                return original(pool, size)
            registered = registration.tensor
            registered._hisparse_registration = registration
            pool.registered = registered
            pool.pinned = [registered]
            pool.backing = registered[:size]
            return pool.backing
        if not shared and mode is UrmaMode.DISABLED and replica_size <= 1:
            return original(pool, size)
        if shared:
            manager = AscendHiSparseOffloadManager(
                size,
                shared=True,
                singleton_urma=mode.is_pd_urma,
                allow_urma_fallback=mode is UrmaMode.PD_URMA_AUTO,
            )
        elif replica_size > 1:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            replica_group = _KVHeadReplicaGroup(tp_group, replica_size)
            pool_gib = triton.cdiv(size, 1024**3)
            if tp_group.rank_in_group == 0:
                logger.info(
                    "HiSparse GQA KV-head Host DRAM dedup enabled: %d replica groups x %d TP ranks "
                    "(%dx reduction), pinning %d GiB/group (%d GiB total instead of %d GiB).",
                    replica_group.num_groups,
                    replica_size,
                    replica_size,
                    pool_gib,
                    pool_gib * replica_group.num_groups,
                    pool_gib * tp_group.world_size,
                )
            manager = AscendHiSparseOffloadManager(size, shared=True, group=replica_group)
        else:
            manager = AscendHiSparseOffloadManager(
                size,
                shared=False,
                singleton_urma=mode.is_pd_urma,
                allow_urma_fallback=mode is UrmaMode.PD_URMA_AUTO,
            )
        registration = manager.source._hisparse_registration
        registered = registration.tensor.view(torch.int8)
        registered._hisparse_registration = registration
        pool.registered = registered
        pool.pinned = [registered]
        pool.shared_region = manager.shared_region
        pool.backing = registered[:size]
        return pool.backing

    allocate.__dict__["_ascend_memfabric_host_pool"] = True
    runtime.HiSparseHostPool.allocate = allocate  # type: ignore[method-assign, assignment]
