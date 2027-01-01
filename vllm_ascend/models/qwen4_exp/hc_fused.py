# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The CANN and
Triton paths exchange final injection weights. If TextGatedResidual is
unavailable, delegate the whole operation to upstream, which uses logits.

The fused combine+mix dispatch is kept behind an opaque custom op so row-count
and backend selection happen at execution time, never during torch.compile
tracing. For the Qwen4 geometry (D=8192, R=256, rows <= 64) a TileLang@Ascend
kernel is enabled by default and can be disabled with
``VLLM_ASCEND_HC_TILELANG=0``; other geometries keep the CANN/Triton path.
"""

from functools import lru_cache
from typing import Any, cast

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

import vllm_ascend.envs as envs
from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    _textgr_mix,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
    try_hc_combine_mix,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

# The fused combine+mix kernel only supports decode-sized row counts. Row-count
# dispatch must stay opaque to torch.compile: vLLM drops Dynamo shape guards
# and traces the model once with the largest warmup shape, so a Python
# ``rows <= 256`` check would permanently freeze the prefill fallback path into
# the compiled graph for every decode step.
_HC_FUSED_COMBINE_MAX_ROWS = 256
_HC_FUSED_COMBINE_GEOMETRIES = ((10240, 320), (8192, 256))
# TileLang fused combine+mix microbench on 950PR: beats the CANN+Triton path
# only for the Qwen4 geometry at decode-sized row counts (<=64); Qwen3.8 and
# rows >=128 are slower, so they stay on the stock path.
_HC_TILELANG_GEOMETRIES = ((8192, 256),)
_HC_TILELANG_MAX_ROWS = 64
_HC_TILELANG_BUCKETS = (16, 32, 64)


class _HCFusedState:
    """Mutable runtime caches for HC fused combine+mix dispatch."""

    def __init__(self) -> None:
        self.fused_combine_op: Any = None
        self.fused_combine_mode: str | None = None
        self.tilelang_ops: Any = None
        self.tilelang_import_failed = False
        self.tilelang_failed = False
        self.tilelang_prepared: set[str] = set()
        self.tilelang_logged = False


_STATE = _HCFusedState()


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


# Keep the graph-only decomposition within the established Decode/MTP tuning
# range. Larger Prefill batches use the stock TextGatedResidual implementation;
# this is a rollout/performance boundary, not a kernel shape restriction.
# On Atlas A2 (910B4), cold-HBM serving profiling shows decomposed ND HC wins
# at M<=16 (c=1/c=2) while stock TextGatedResidual wins at M>=28 (c=4+).
_HC_DECOMPOSED_MAX_ROWS_A2 = 16
_HC_DECOMPOSED_MAX_ROWS = 256
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    # On Atlas A2, ND F.linear matches or beats FRACTAL_NZ for small decode rows,
    # so avoid duplicating ~700 MB of FRACTAL_NZ weights on A2.
    return get_ascend_device_type() in {AscendDeviceType.A3, AscendDeviceType.A5}


@lru_cache(maxsize=1)
def _textgr_decomposed_max_rows() -> int:
    dev = get_ascend_device_type()
    if dev == AscendDeviceType.A2:
        return _HC_DECOMPOSED_MAX_ROWS_A2
    if dev in {AscendDeviceType.A3, AscendDeviceType.A5}:
        return _HC_DECOMPOSED_MAX_ROWS
    return 0


def _hc_decomposed_scope_active() -> bool:
    # Dynamo traces the graph implementation, not the host capture lifecycle.
    # The caller already checks shape, dtype and prepared NZ weights. Keep the
    # decomposed implementation traceable without reading host ContextVars.
    if torch.compiler.is_compiling():
        return True
    return _in_aclgraph_capture_or_warmup()


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
    injection = None
    if use_combine and fuse_down_activation:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    gate = F.linear(activated, up)
    mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
    mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


def _can_run_decomposed_runtime(hidden_states: torch.Tensor, gamma: torch.Tensor) -> bool:
    max_rows = _textgr_decomposed_max_rows()
    return (
        max_rows > 0
        and hidden_states.device == gamma.device
        and hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= max_rows
        and hidden_states.stride(-1) == 1
        and _in_aclgraph_capture_or_warmup()
    )


def _ascend_textgr_mix_impl(
    hidden_states: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_run_decomposed_runtime(hidden_states, gamma):
        down = down_nz if (down_nz is not None and up_nz is not None) else down_nd
        up = up_nz if (down_nz is not None and up_nz is not None) else up_nd
        normalized = _grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            lowrank,
            hc_count,
            use_combine,
            fuse_down_activation=True,
        )
        if injection is None:
            injection = hidden_states.new_empty((0, hc_count))
        return mixed, injection

    if use_combine:
        w_down = down_nd[:lowrank]
        w_gate = down_nd[lowrank : lowrank + hc_count]
    else:
        w_down = down_nd
        w_gate = None
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0),
        w_down,
        up_nd,
        w_gate=w_gate,
        channels=hc_count,
        gamma=gamma,
        eps=eps,
        need_backward=False,
    )
    mixed = outputs[0].squeeze(0)
    injection = outputs[1].squeeze(0) if use_combine else hidden_states.new_empty((0, hc_count))
    return mixed, injection


def _hc_fused_combine_mode() -> str:
    """Return "off", "prefill" (eager only) or "all" for fused combine+mix.

    Device measurement on 950PR showed the fused kernel is slower than the
    two-stage CANN mix + Triton combine inside ACL-graph replay (26.1 us vs
    17.3 us per call at M=4), while it cuts eager host dispatch from ~370 us
    to ~87 us. "prefill" therefore skips fused dispatch during graph capture
    and only uses it in eager prefill; default stays "off" until A/B proves a
    win. TileLang dispatch for the Qwen4 geometry is controlled separately by
    ``VLLM_ASCEND_HC_TILELANG`` and runs before this mode check.
    """
    if _STATE.fused_combine_mode is None:
        raw = envs.VLLM_ASCEND_HC_FUSED_COMBINE.strip().lower()
        if raw in ("eager", "prefill"):
            _STATE.fused_combine_mode = "prefill"
        elif raw in ("1", "true", "yes", "on", "all"):
            _STATE.fused_combine_mode = "all"
        else:
            _STATE.fused_combine_mode = "off"
    return _STATE.fused_combine_mode


def _hc_tilelang_enabled() -> bool:
    if _STATE.tilelang_failed:
        return False
    raw = envs.VLLM_ASCEND_HC_TILELANG.strip().lower()
    return raw not in ("0", "false", "no", "off", "disable", "disabled")


def _hc_tilelang_geometry(dim: int, lowrank: int) -> bool:
    return (int(dim), int(lowrank)) in _HC_TILELANG_GEOMETRIES


def _get_hc_tilelang_ops():
    if _STATE.tilelang_ops is None and not _STATE.tilelang_import_failed:
        try:
            from . import hc_tilelang_ops

            _STATE.tilelang_ops = hc_tilelang_ops
        except Exception as exc:
            _STATE.tilelang_import_failed = True
            logger.warning_once("TileLang HC wrapper unavailable: %s", exc)
    return _STATE.tilelang_ops


def _prepare_hc_tilelang(device: torch.device) -> None:
    if not _hc_tilelang_enabled():
        return
    key = str(device)
    if key in _STATE.tilelang_prepared:
        return
    ops = _get_hc_tilelang_ops()
    if ops is None:
        return
    if not ops.HAS_TILELANG:
        _STATE.tilelang_failed = True
        logger.warning_once("TileLang is not installed; falling back to CANN/Triton HC")
        return
    try:
        ops.precompile(["qwen4"], _HC_TILELANG_BUCKETS, quiet=True)
        ops.prepare_workspaces(device, ["qwen4"], _HC_TILELANG_BUCKETS)
        _STATE.tilelang_prepared.add(key)
        logger.info(
            "Prepared TileLang HC fused combine+mix kernels for qwen4 buckets=%s on %s",
            _HC_TILELANG_BUCKETS,
            key,
        )
    except Exception as exc:
        _STATE.tilelang_failed = True
        logger.warning_once(
            "TileLang HC kernel preparation failed; falling back to CANN/Triton HC: %s",
            exc,
        )


def _get_hc_fused_combine_op():
    if _STATE.fused_combine_op is None:
        try:
            _STATE.fused_combine_op = torch.ops._C_ascend.hc_text_gated_residual
        except (AttributeError, RuntimeError):
            _STATE.fused_combine_op = False
    return _STATE.fused_combine_op or None


def _vendor_text_gated_residual(
    hidden_states: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0),
        w_down,
        w_up,
        w_gate=w_gate,
        channels=hc_count,
        gamma=gamma,
        eps=eps,
        need_backward=False,
    )
    mixed = outputs[0].squeeze(0)
    injection = outputs[1].squeeze(0) if use_combine else None
    return mixed, injection


def _ascend_textgr_mix_fake(
    hidden_states: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_nd, up_nd, down_nz, up_nz, gamma, lowrank, eps
    rows = hidden_states.shape[0]
    h = hidden_states.shape[1] // hc_count
    inj_rows = rows if use_combine else 0
    return (
        hidden_states.new_empty((rows, h)),
        hidden_states.new_empty((inj_rows, hc_count)),
    )


def _ascend_textgr_combine_and_mix_impl(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _can_run_decomposed_runtime(hidden_states, gamma) and prev_block_output.shape[0] == hidden_states.shape[0]:
        down = down_nz if (down_nz is not None and up_nz is not None) else down_nd
        up = up_nz if (down_nz is not None and up_nz is not None) else up_nd
        combine_args = (hidden_states, prev_block_output, prev_injection, gamma, eps, hc_count)
        if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
            combined, normalized = _hc_combine_final_norm_segmented(*combine_args)
        else:
            combined, normalized = _hc_combine_final_norm(*combine_args)
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            lowrank,
            hc_count,
            use_combine,
            fuse_down_activation=True,
        )
        if injection is None:
            injection = hidden_states.new_empty((0, hc_count))
        return combined, mixed, injection

    combined = combine_final(hidden_states, prev_block_output, prev_injection, hc_count)
    mixed, injection = _ascend_textgr_mix_impl(
        combined,
        down_nd,
        up_nd,
        down_nz,
        up_nz,
        gamma,
        lowrank,
        hc_count,
        eps,
        use_combine,
    )
    return combined, mixed, injection


def _hc_combine_and_mix_impl(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch fused decode combine+mix or the two-stage prefill fallback.

    Runs at execution time behind an opaque custom op, so row-count checks
    observe the real batch size for both eager and compiled/ACL-graph calls.
    """
    hc_count_int = int(hc_count)
    hidden_size = int(w_up.shape[0]) // hc_count_int
    dim = int(w_down.shape[1])
    lowrank = int(w_down.shape[0])
    rows = int(hidden_states.shape[0]) if hidden_states.dim() == 2 else -1
    if (
        _hc_tilelang_enabled()
        and hc_count_int == 4
        and 0 < rows <= _HC_TILELANG_MAX_ROWS
        and _hc_tilelang_geometry(dim, lowrank)
        and prev_block_output is not None
        and prev_injection is not None
    ):
        ops = _get_hc_tilelang_ops()
        if ops is not None and ops.can_run(
            hidden_states,
            prev_block_output,
            prev_injection,
            w_down,
            w_up,
            w_gate,
            gamma,
            eps,
            hc_count_int,
        ):
            try:
                result = ops.hc_combine_and_mix(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    w_down,
                    w_up,
                    w_gate,
                    gamma,
                    eps,
                    hc_count_int,
                )
                if not _STATE.tilelang_logged:
                    _STATE.tilelang_logged = True
                    logger.info(
                        "TileLang HC fused combine+mix active (rows=%d, D=%d, R=%d)",
                        rows,
                        dim,
                        lowrank,
                    )
                return result
            except Exception as exc:
                _STATE.tilelang_failed = True
                logger.warning_once(
                    "TileLang HC combine+mix failed; falling back to CANN/Triton HC: %s",
                    exc,
                )
    mode = _hc_fused_combine_mode()
    use_fused = mode == "all" or (mode == "prefill" and not _in_aclgraph_capture_or_warmup())
    if (
        use_fused
        and prev_block_output is not None
        and prev_injection is not None
        and 0 < rows <= _HC_FUSED_COMBINE_MAX_ROWS
        and hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.shape == (rows, dim)
        and hidden_states.is_contiguous()
        and prev_block_output.shape == (rows, hidden_size)
        and prev_block_output.device == hidden_states.device
        and prev_block_output.dtype == torch.bfloat16
        and prev_block_output.is_contiguous()
        and prev_injection.shape == (rows, hc_count_int)
        and prev_injection.device == hidden_states.device
        and prev_injection.dtype == torch.bfloat16
        and prev_injection.is_contiguous()
        and hc_count_int == 4
        and (dim, lowrank) in _HC_FUSED_COMBINE_GEOMETRIES
    ):
        op = _get_hc_fused_combine_op()
        if op is not None:
            mixed, injection, combined = op(
                hidden_states.unsqueeze(0),
                w_down,
                w_up,
                w_gate,
                gamma,
                prev_block_output.unsqueeze(0),
                prev_injection.unsqueeze(0),
                hc_count_int,
                eps,
            )
            return combined.squeeze(0), mixed.squeeze(0), injection.squeeze(0)
    combined = combine_final(hidden_states, prev_block_output, prev_injection, hc_count_int)
    mixed, injection = _vendor_text_gated_residual(
        combined,
        w_down,
        w_up,
        w_gate,
        gamma,
        eps,
        hc_count_int,
        use_combine=True,
    )
    return combined, mixed, injection


def _ascend_textgr_combine_and_mix_fake(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prev_block_output, prev_injection, down_nd, up_nd, down_nz, up_nz, gamma, lowrank, eps
    rows = hidden_states.shape[0]
    h = hidden_states.shape[1] // hc_count
    inj_rows = rows if use_combine else 0
    return (
        hidden_states.new_empty(hidden_states.shape),
        hidden_states.new_empty((rows, h)),
        hidden_states.new_empty((inj_rows, hc_count)),
    )


def _hc_combine_and_mix_fake(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w_down, w_up, w_gate, gamma, eps, hc_count
    return (
        hidden_states.new_empty(hidden_states.shape),
        prev_block_output.new_empty(prev_block_output.shape),
        prev_injection.new_empty(prev_injection.shape),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_mix",
    op_func=_ascend_textgr_mix_impl,
    fake_impl=_ascend_textgr_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_combine_and_mix",
    op_func=_ascend_textgr_combine_and_mix_impl,
    fake_impl=_ascend_textgr_combine_and_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_combine_and_mix",
    op_func=_hc_combine_and_mix_impl,
    fake_impl=_hc_combine_and_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
_hc_combine_and_mix_op = eager_bypass_custom_op(
    "qwen4_exp_ascend_hc_combine_and_mix",
    _hc_combine_and_mix_impl,
)


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_textgr_state()

    @classmethod
    def adapt_mtp_mixer(cls, mixer: GatedResidual) -> None:
        """Keep the predictor's registered parameters and loaders while switching to final injection weights."""
        if isinstance(mixer, cls):
            return
        if type(mixer) is not GatedResidual:
            raise TypeError(f"Unexpected Qwen4Exp MTP mixer: {type(mixer).__name__}")
        mixer.__class__ = cls
        cast(AscendTextGatedResidual, mixer)._init_textgr_state()

    def _init_textgr_state(self) -> None:
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        self._textgr_fused_combine = False
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        # Weight views and derived layouts must not be backed up as buffers
        # during level-2 sleep; prepare_textgr_weights refreshes them on reload.
        self._textgr_down = None
        self._textgr_gate = None
        self._textgr_up = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None
        self._prefill_nz_down = None
        self._prefill_nz_up = None

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        self._prefill_nz_down = None
        self._prefill_nz_up = None
        # Keep the up view for NZ preparation. The CANN and prefill paths
        # read live parameters; the TileLang/fused custom op uses immutable
        # contiguous down/gate views refreshed here on load and reload.
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()
        merged = self._merged_textgr_down().detach()
        if self.use_combine:
            lowrank = int(self.config.hc_lowrank)
            self._textgr_down = merged[:lowrank].contiguous()
            self._textgr_gate = merged[lowrank : lowrank + int(self.hc_count)].contiguous()
        else:
            self._textgr_down = merged.contiguous()
            self._textgr_gate = None
        dim = int(self._textgr_down.shape[1])
        lowrank = int(self._textgr_down.shape[0])
        # The extension op is resolved at execution time so prepare-time import
        # order cannot permanently disable fused dispatch.
        self._textgr_fused_combine = bool(
            _hc_fused_combine_mode() != "off"
            and self.use_combine
            and self._textgr_gate is not None
            and (dim, lowrank) in _HC_FUSED_COMBINE_GEOMETRIES
        )

    def _merged_textgr_down(self) -> torch.Tensor:
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        return down.weight

    def prepare_textgr_nz_weights(self) -> bool:
        """Build the BF16 NZ weight pair used by small decode graphs."""
        if not self._textgr_enabled or self._textgr_up is None:
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        down, up = self._merged_textgr_down().detach(), self._textgr_up
        if (
            any(
                weight.dtype != torch.bfloat16
                or weight.device.type != "npu"
                or weight.ndim != 2
                or any(dim == 0 or dim % 16 for dim in weight.shape)
                for weight in (down, up)
            )
            or not _textgr_decomposed_nz_supported()
        ):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        import torch_npu

        try:
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up, ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        # Preserve captured graph addresses when weights are reloaded.
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        self._prefill_nz_down = None
        self._prefill_nz_up = None
        return True

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and 0 < hidden_states.shape[0] <= _HC_DECOMPOSED_MAX_ROWS
            and hidden_states.stride(-1) == 1
            and _hc_decomposed_scope_active()
        )

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down().detach(), self._textgr_up
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if hidden_states.device.type == "npu":
            mixed, inj = torch.ops.vllm.qwen4_exp_ascend_textgr_mix(
                hidden_states,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._textgr_gamma,
                int(self.config.hc_lowrank),
                int(self.hc_count),
                float(self.config.rms_norm_eps),
                bool(self.use_combine),
            )
            return hidden_states, mixed, (inj if self.use_combine else None)
        if self._can_mix_textgr_nz(hidden_states):
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        return _textgr_mix(
            hidden_states,
            self._textgr_gamma,
            self._merged_textgr_down(),
            self.input_mix_weight_up.weight,
            hc_count=self.hc_count,
            rank=self.config.hc_lowrank,
            eps=self.config.rms_norm_eps,
            use_combine=self.use_combine,
        )

    def _get_or_prepare_prefill_nz_weights(
        self, rows: int | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return FRACTAL_NZ prefill weights on supported eager NPU paths, invalidating cleanly on reload."""
        if torch.compiler.is_compiling() or _hc_decomposed_scope_active():
            return None, None
        from vllm_ascend.ops.triton.qwen4_exp import hc_prefill

        if hc_prefill.TUNING is None or hc_prefill.TUNING.recompute_norm or not hc_prefill._has_ascendc_combine_norm():
            return None, None
        from vllm_ascend.ops.triton.qwen4_exp import hc as hc_ops

        if not hc_ops._hc_prefill_supported():
            return None, None
        raw_down = self._merged_textgr_down().detach()
        rank = self.config.hc_lowrank
        if rows is not None and not hc_prefill.supports_mix_rows(rows, raw_down.shape[1], rank):
            return None, None
        raw_up = self.input_mix_weight_up.weight.detach()
        streams = self.hc_count
        if streams <= 0 or raw_down.shape[1] % streams != 0:
            return None, None
        hidden = raw_down.shape[1] // streams
        if not hc_prefill._supports_ascendc_mix_columns(
            raw_down.shape[1], hidden, streams, raw_down.shape[1], raw_down.shape, raw_up.shape
        ):
            return None, None
        nz_down = getattr(self, "_textgr_nz_down", None)
        nz_up = getattr(self, "_textgr_nz_up", None)
        if nz_down is None:
            nz_down = getattr(self, "_prefill_nz_down", None)
            if nz_down is None:
                if (
                    raw_down.dtype == torch.bfloat16
                    and raw_down.device.type == "npu"
                    and raw_down.ndim == 2
                    and raw_down.shape[1] % 16 == 0
                ):
                    import torch_npu

                    is_capturing = getattr(torch_npu.npu, "is_current_stream_capturing", None)
                    if not (callable(is_capturing) and is_capturing()):
                        pad_rows = (16 - (raw_down.shape[0] % 16)) % 16
                        padded = (
                            torch.nn.functional.pad(raw_down, (0, 0, 0, pad_rows))
                            if pad_rows
                            else raw_down.contiguous()
                        )
                        try:
                            cand = torch_npu.npu_format_cast(padded.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                            if torch_npu.get_npu_format(cand) == ACL_FORMAT_FRACTAL_NZ:
                                nz_down = cand
                                self._prefill_nz_down = nz_down
                        except RuntimeError:
                            nz_down = None
        # Only prepare prefill NZ up weight for non-power-of-two low-rank widths (e.g. Qwen3.8 rank=320).
        if nz_up is None and (rank & (rank - 1)) != 0:
            nz_up = getattr(self, "_prefill_nz_up", None)
            if nz_up is None:
                if (
                    raw_up.dtype == torch.bfloat16
                    and raw_up.device.type == "npu"
                    and raw_up.ndim == 2
                    and raw_up.shape[0] % 16 == 0
                    and raw_up.shape[1] % 16 == 0
                ):
                    import torch_npu

                    is_capturing = getattr(torch_npu.npu, "is_current_stream_capturing", None)
                    if not (callable(is_capturing) and is_capturing()):
                        try:
                            cand = torch_npu.npu_format_cast(raw_up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                            if torch_npu.get_npu_format(cand) == ACL_FORMAT_FRACTAL_NZ:
                                nz_up = cand
                                self._prefill_nz_up = nz_up
                        except RuntimeError:
                            nz_up = None
        return nz_down, nz_up

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        # Fused norm consumes a full row of block output for every residual row.
        # Graph padding can leave fewer live block rows; combine_final handles
        # that case with masked loads, followed by the existing mix path.
        if self._can_mix_textgr_nz(hidden_states) and prev_block_output.shape[0] == hidden_states.shape[0]:
            combine_args = (
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, normalized = _hc_combine_final_norm_segmented(*combine_args)
            else:
                combined, normalized = _hc_combine_final_norm(*combine_args)
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        down = getattr(self, "_textgr_down", None)
        up = getattr(self, "_textgr_up", None)
        gate = getattr(self, "_textgr_gate", None)
        gamma = getattr(self, "_textgr_gamma", None)
        if (
            getattr(self, "use_combine", False)
            and gate is not None
            and down is not None
            and up is not None
            and gamma is not None
            and prev_block_output is not None
            and prev_injection is not None
            and (
                getattr(self, "_textgr_fused_combine", False)
                or _hc_tilelang_geometry(int(down.shape[1]), int(down.shape[0]))
            )
        ):
            return _hc_combine_and_mix_op(
                hidden_states,
                prev_block_output,
                prev_injection,
                down,
                up,
                gate,
                gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
        # Opaque npu op needs the Linear weight views built by weight
        # preparation; synthetic/unit modules without them fall through to
        # combine+mix. Keeps the HEAD dispatch for geometries the fused op
        # gate above does not claim.
        if hidden_states.device.type == "npu" and getattr(self, "input_mix_weight_up", None) is not None:
            if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
                raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
            if self._textgr_gamma is None:
                raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
            combined, mixed, inj = torch.ops.vllm.qwen4_exp_ascend_textgr_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._textgr_gamma,
                int(self.config.hc_lowrank),
                int(self.hc_count),
                float(self.config.rms_norm_eps),
                bool(self.use_combine),
            )
            return combined, mixed, (inj if self.use_combine else None)
        if getattr(self, "input_mix_weight_up", None) is None:
            hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
            return self.mix(hidden_states)
        inputs = (hidden_states, prev_block_output, prev_injection)
        if not self._can_mix_textgr_nz(hidden_states):
            prepare_nz = getattr(self, "_get_or_prepare_prefill_nz_weights", None)
            nz_down, nz_up = prepare_nz(hidden_states.shape[0]) if callable(prepare_nz) else (None, None)
            nz_kwargs = {}
            if nz_down is not None:
                nz_kwargs["nz_down"] = nz_down
            if nz_up is not None:
                nz_kwargs["nz_up"] = nz_up
            outputs = try_hc_combine_mix(
                *inputs,
                self._textgr_gamma,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                use_combine=self.use_combine,
                **nz_kwargs,
            )
            if outputs is not None:
                return outputs
        elif prev_block_output.shape[0] == hidden_states.shape[0]:
            norm_inputs = (*inputs, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
            if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, normalized = _hc_combine_final_norm_segmented(*norm_inputs)
            else:
                combined, normalized = _hc_combine_final_norm(*norm_inputs)
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        # Fused norm needs a full block row. The regular combine masks padding.
        return self.mix(self.combine(*inputs))

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    tilelang_device = None
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            down = getattr(module, "_textgr_down", None)
            if (
                tilelang_device is None
                and getattr(module, "use_combine", False)
                and getattr(module, "_textgr_gate", None) is not None
                and down is not None
                and getattr(module, "_textgr_gamma", None) is not None
            ):
                if down.ndim == 2 and _hc_tilelang_geometry(int(down.shape[1]), int(down.shape[0])):
                    device = down.device
                    if device.type == "npu":
                        tilelang_device = device
            if module.prepare_textgr_nz_weights():
                nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
                if nz_down is None or nz_up is None:
                    raise RuntimeError("TextGR NZ preparation succeeded without both weights")
                nz_modules += 1
                nz_bytes += sum(weight.untyped_storage().nbytes() for weight in (nz_down, nz_up))
    if tilelang_device is not None:
        _prepare_hc_tilelang(tilelang_device)
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)
