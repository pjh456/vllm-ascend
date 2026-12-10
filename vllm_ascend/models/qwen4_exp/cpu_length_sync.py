# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Identify Qwen consumers that accept optimistic CPU sequence lengths.

This is an initialization-time capability, not per-batch queue admission.
The runner skips both the exact-count D2H producer and its synchronized
consumer; rejection-corrected positions and execution lengths stay on device.

The optimistic value is the scheduler's CPU mirror of ``num_computed_tokens``,
which is an upper bound: it counts the scheduled draft tokens before rejection
sampling. Only consumers that tolerate an over-count may use it. The Qwen4
target does not: it passes the CPU per-request lengths to FIA as
``actual_seq_lengths_kv``, and with the right-aligned causal mask an over-count
of ``num_rejected`` makes every query row attend to its own not-yet-valid draft
rows. Device lengths are not a drop-in replacement either --
``npu_fused_infer_attention_score`` and its ``_v2`` variant declare
``actual_seq_lengths_kv`` as ``SymInt[]``, so a device tensor is copied back to
the host inside the call and the UpdatableGraph replay re-resolves it every
step. The exact D2H snapshot therefore stays enabled for Qwen4 DFlash2.
"""

from typing import Any


def _speculator_may_use_optimistic_lengths(speculator: Any) -> bool:
    """Return True only for the draft consumer validated against CPU bounds.

    Qwen4 DFlash2 must stay on the exact path: its target's FIA consumes the
    same CPU mirror as an exact KV length. Keeping the decision in one helper
    stops a future fast-path patch from silently re-enabling the optimistic
    mirror for a speculator whose target cannot tolerate the over-count.
    """
    from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator

    return type(speculator) is AscendMTPSpeculator


def can_skip_qwen_cpu_length_sync(runner: Any) -> bool:
    """Return False for consumers that still require exact CPU lengths."""
    config = getattr(runner, "ascend_config", None)
    if config is None:
        return False
    try:
        # The inventories and these worker-only dependencies exist only after
        # model/KV initialization. Keep CPU-only module imports lightweight.
        # main renamed the QSA side-cache module and its builder/backend; the
        # release tree still ships qsa_cache.py.
        import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAMetadataBuilder

        QSAIndexerMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder
        QSAIndexerBackend = qsa_indexer.QSAIndexerBackend
        from vllm.v1.attention.backends.short_conv_attn import (
            PleShortConvAttentionBackend,
            PleShortConvAttentionMetadataBuilder,
        )

        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionMetadataBuilder
        from vllm_ascend.attention.gdn_attn_builder import (
            AscendGDNAttentionBackend,
            AscendGDNAttentionMetadataBuilder,
            AscendGDNFusedAttentionBackend,
            AscendGDNHostMetadataBackend,
            AscendGDNHostMetadataBuilder,
        )
        from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.models.qwen4_exp.qsa import (
            AscendQSABackend,
            AscendQSAImpl,
            AscendQSAMetadataBuilder,
        )

        state = runner.model_state
        if (
            type(state) is not AscendQwen4ExpModelState
            or not _speculator_may_use_optimistic_lengths(runner.speculator)
            or runner.model_config.architecture
            not in (
                "Qwen4ExpForCausalLM",
                "Qwen4ExpForConditionalGeneration",
                "Qwen4MoeForConditionalGeneration",
            )
        ):
            return False

        # CP partitions CPU length metadata into local cache rows. Sparse KV
        # offload uses exact computed-token boundaries to restore cache tails.
        parallel = runner.parallel_config
        if (
            parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or config.sparse_kv_offload_config.enabled
        ):
            return False

        if runner.supports_mm_inputs:
            # Ordinary media embeddings live only in the prompt. Their existing
            # gather path skips completed prompts using the CPU upper bound;
            # real-time/interleaved media can still need an exact token window.
            encoder = getattr(state, "encoder_runner", None)
            if encoder is None or encoder.is_realtime is not False:
                return False

        qsa_state_builders: tuple[type, ...] = (QSAIndexerMetadataBuilder,)
        ascend_state_builder = getattr(ascend_qsa, "AscendQSAStateMetadataBuilder", None)
        if isinstance(ascend_state_builder, type) and issubclass(ascend_state_builder, QSAIndexerMetadataBuilder):
            qsa_state_builders += (ascend_state_builder,)
        allowed_builders = {
            AscendAttentionBackend: (AscendAttentionMetadataBuilder,),
            AscendQSABackend: (
                Qwen4ExpQSAMetadataBuilder,
                AscendQSAMetadataBuilder,
            ),
            QSAIndexerBackend: qsa_state_builders,
            ascend_qsa.AscendQSACompressedKeyBackend: qsa_state_builders,
            AscendGDNAttentionBackend: (AscendGDNAttentionMetadataBuilder,),
            AscendGDNHostMetadataBackend: (AscendGDNHostMetadataBuilder,),
            AscendGDNFusedAttentionBackend: (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder),
            PleShortConvAttentionBackend: (PleShortConvAttentionMetadataBuilder,),
        }
        target_pairs = tuple(
            (group.backend, type(group.get_metadata_builder(0)))
            for cache_groups in runner.attn_groups
            for group in cache_groups
        )
        draft_pairs = tuple(
            (group.backend, type(group.get_metadata_builder(0)))
            for cache_groups in runner.speculator.attn_groups
            for group in cache_groups
        )
        target_supported = (
            bool(target_pairs)
            and all(builder in allowed_builders.get(backend, ()) for backend, builder in target_pairs)
            and any(backend is AscendQSABackend for backend, _ in target_pairs)
            and AscendQSABackend.get_impl_cls() is AscendQSAImpl
        )
        if not target_supported or not draft_pairs:
            return False
        return (
            all(builder in allowed_builders.get(backend, ()) for backend, builder in draft_pairs)
            and any(backend is AscendQSABackend for backend, _ in draft_pairs)
            and runner.speculator.attn_architecture == "QSA"
            and runner.speculator.attn_backend is AscendQSABackend
        )
    except Exception:
        # Optional capability inspection must not make an otherwise supported
        # service fail to initialize; unknown consumers keep exact CPU counts.
        return False
