"""Tests for compiler configuration and npugraph_ex caching."""

import contextlib
import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

_installed_stub_names: tuple[str, ...] = ()
try:
    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist  # noqa: F401
except ImportError:
    # CPU CI has no npugraph_ex (vendored in torch_npu). Temporarily stub
    # the single symbol compiler_interface imports at module level so the
    # sym_range logic stays testable on CPU runners.

    class _StaticKernelStub(ModuleType):
        _set_static_kernel_blacklist = MagicMock()

    _installed_stub_names = (
        "npugraph_ex",
        "npugraph_ex._acl_concrete_graph",
        "npugraph_ex._acl_concrete_graph.static_kernel",
    )
    sys.modules.setdefault("npugraph_ex", ModuleType("npugraph_ex"))
    sys.modules.setdefault("npugraph_ex._acl_concrete_graph", ModuleType("npugraph_ex._acl_concrete_graph"))
    sys.modules["npugraph_ex._acl_concrete_graph.static_kernel"] = _StaticKernelStub(
        "npugraph_ex._acl_concrete_graph.static_kernel"
    )

from vllm_ascend.compilation import compiler_interface as ci  # noqa: E402
from vllm_ascend.compilation.compiler_interface import (  # noqa: E402
    AscendCompiler,
    _artifact_signature,
    _capture_npugraph_ex_artifact,
    _configure_backend,
    _save_npugraph_ex_artifact,
    npugraph_ex_compile,
)

for _name in _installed_stub_names:
    # Drop the temporary stubs again so importlib.util.find_spec() keeps
    # reporting npugraph_ex as absent for later collectors (a spec-less
    # sys.modules entry makes find_spec raise ValueError).
    sys.modules.pop(_name, None)


@pytest.fixture(autouse=True)
def _init_ascend_config_for_cache_tests():
    """npugraph_ex cache replay reads the global Ascend compilation config."""
    import vllm_ascend.ascend_config as ascend_config_module

    if ascend_config_module._ASCEND_CONFIG is None:
        ascend_config_module._ASCEND_CONFIG = ascend_config_module.AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False)
        )


def _run_configure_backend(mode, capture_sizes, enable_super_kernel=False):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=capture_sizes,
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=enable_super_kernel,
    )
    options = {}

    def process_kwargs_options(config, payload):
        options.update(payload["options"])

    _configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        process_kwargs_options,
    )
    return options


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_sym_range_uses_cudagraph_capture_sizes_under_piecewise(mode):
    """PIECEWISE pieces are captured and replayed exactly at the cudagraph
    capture sizes, so those sizes must form the static kernel sym_range."""
    capture_sizes = [16, 1024, 2048, 4096, 6400, 8192]
    options = _run_configure_backend(mode, capture_sizes)

    assert options["static_kernel_compile"] is True
    assert options["_vllm_aclnn_static_kernel_sym_range"] == capture_sizes


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.NONE,
    ],
)
def test_sym_range_uses_decode_batch_sizes_otherwise(mode):
    """Non-piecewise routes keep the original decode batch-size sym_range."""
    with patch(
        "vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes",
        return_value=[1, 2, 4],
    ) as mock_compute:
        options = _run_configure_backend(mode, [16, 1024])

    assert options["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4]
    mock_compute.assert_called_once()


def test_sym_range_covers_split_prefill_and_decode_grids():
    """Newer vllm resolves prefill token sizes and decode request sizes
    separately; under PIECEWISE both grids must enter the sym_range."""
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[4096],
            prefill_cudagraph_capture_token_sizes=[1024, 2048],
            decode_cudagraph_capture_request_sizes=[16, 2048],
        ),
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}

    def process_kwargs_options(config, payload):
        captured.update(payload["options"])

    _configure_backend(SimpleNamespace(), ascend_compilation_config, vllm_config, process_kwargs_options)
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 16]


def test_super_kernel_options_enabled():
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

    assert options["super_kernel_optimize"] is True


@pytest.mark.parametrize("cache_dir", ["cache", None])
def test_patch_restored_after_compile_failure(monkeypatch, cache_dir):
    original_aot = MagicMock(name="aot_module_simplified")

    class Compiler:
        _get_compiled_gm = MagicMock()

    def fail_compile(graph, example_inputs):
        if cache_dir is not None:
            # Capture arms the aot_module_simplified patch only when a cache
            # path exists; without one the compile runs unpatched.
            assert nfx_mod.aot_module_simplified is not original_aot
        else:
            assert nfx_mod.aot_module_simplified is original_aot
        raise RuntimeError("compile failed")

    nge = MagicMock()
    nfx_mod = SimpleNamespace(_NpuFxCompiler=Compiler, aot_module_simplified=original_aot)
    nge.npu_fx_compiler = nfx_mod
    nge.get_npu_backend.return_value = fail_compile
    monkeypatch.setitem(sys.modules, "npugraph_ex", nge)
    monkeypatch.setitem(sys.modules, "npugraph_ex.npu_fx_compiler", nge.npu_fx_compiler)
    monkeypatch.setitem(sys.modules, "npugraph_ex.configs.compiler_config", MagicMock())
    monkeypatch.setattr("torch.npu", MagicMock(), raising=False)
    monkeypatch.setattr("vllm_ascend.compilation.compiler_interface.graph_returns_tuple", lambda graph: True)

    with pytest.raises(RuntimeError, match="compile failed"):
        npugraph_ex_compile(
            graph=MagicMock(),
            example_inputs=[],
            compiler_config={},
            vllm_config=MagicMock(),
            ascend_compilation_config=SimpleNamespace(enable_static_kernel=False),
            compile_range=MagicMock(),
            key="backbone",
            cache_dir=cache_dir,
        )

    assert nfx_mod.aot_module_simplified is original_aot


def test_artifact_signature_is_stable_for_same_input_contract():
    first = [
        SimpleNamespace(dtype="torch.float16", shape=(1, 8)),
        SimpleNamespace(dtype="torch.int32", shape=(2,)),
    ]
    second = [
        SimpleNamespace(dtype="torch.float16", shape=(4, 32)),
        SimpleNamespace(dtype="torch.int32", shape=(16,)),
    ]

    assert _artifact_signature(first) == _artifact_signature(second)


def test_artifact_signature_changes_when_arity_changes():
    one_input = [SimpleNamespace(dtype="torch.float16")]
    two_inputs = [SimpleNamespace(dtype="torch.float16"), SimpleNamespace(dtype="torch.float16")]

    assert _artifact_signature(one_input) != _artifact_signature(two_inputs)


def test_artifact_signature_changes_when_dtype_changes():
    fp16_input = [SimpleNamespace(dtype="torch.float16")]
    bf16_input = [SimpleNamespace(dtype="torch.bfloat16")]

    assert _artifact_signature(fp16_input) != _artifact_signature(bf16_input)


def test_legacy_handle_resolves_the_current_artifact(tmp_path, monkeypatch):
    inputs = [torch.zeros(1, dtype=torch.float16)]
    legacy_path = tmp_path / "subgraph_0"
    legacy_path.write_text("arg0_1, arg1_1 = args", encoding="utf-8")
    signed_path = tmp_path / f"subgraph_0_aot_v1_{_artifact_signature(inputs)}"
    signed_code = "arg0_1, = args\n# signed snapshot"
    signed_path.write_text(signed_code, encoding="utf-8")
    backend = ModuleType("npugraph_ex.npu_fx_compiler")
    backend.__dict__["_CompiledFxArtifacts"] = SimpleNamespace
    backend.__dict__["_CompiledFxGraph"] = SimpleNamespace(load_artifacts=lambda artifacts: lambda: artifacts.py_code)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    graph = torch.fx.symbolic_trace(lambda x: (x,))

    compiled = AscendCompiler.load(None, (legacy_path.name, str(legacy_path)), graph, inputs, 0, None)

    assert compiled() == signed_code


def test_none_path_handle_recovers_artifact_from_cache_dir(tmp_path, monkeypatch):
    inputs = [torch.zeros(1, dtype=torch.float16)]
    key = "subgraph_0"
    signed_code = "arg0_1, = args\n# recovered snapshot"
    (tmp_path / f"{key}_aot_v1_{_artifact_signature(inputs)}").write_text(signed_code, encoding="utf-8")
    backend = ModuleType("npugraph_ex.npu_fx_compiler")
    backend.__dict__["_CompiledFxArtifacts"] = SimpleNamespace
    backend.__dict__["_CompiledFxGraph"] = SimpleNamespace(load_artifacts=lambda artifacts: lambda: artifacts.py_code)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    graph = torch.fx.symbolic_trace(lambda x: (x,))

    compiler = object.__new__(AscendCompiler)
    compiler.cache_dir = str(tmp_path)

    first = AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None)
    second = AscendCompiler.load(compiler, (key, None), graph, inputs, 0, None)

    assert first() == signed_code
    assert second() == signed_code


@pytest.fixture
def aot_module():
    module = ModuleType("test_npugraph_ex_compiler")

    def aot_module_simplified(graph, inputs, fw_compiler=None, *, inference_compiler=None):
        compiler = inference_compiler or fw_compiler
        return compiler(graph, inputs)

    module.__dict__["aot_module_simplified"] = aot_module_simplified
    return module


def test_cache_saves_outer_result_when_auxiliary_inputs_match(aot_module, tmp_path):
    inputs = [torch.zeros(1, dtype=torch.float16), 1]
    outer = SimpleNamespace(get_code=lambda: "outer code")
    auxiliary = SimpleNamespace(get_code=lambda: "auxiliary code")

    def compile_outer(graph, inputs):
        compiled = aot_module.aot_module_simplified(object(), inputs, inference_compiler=lambda *args: auxiliary)
        assert compiled is auxiliary
        return outer

    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        compiled = aot_module.aot_module_simplified(object(), inputs, inference_compiler=compile_outer)

    assert compiled is outer
    assert captured == [outer]
    cache_path = tmp_path / "outer"
    assert _save_npugraph_ex_artifact(str(cache_path), captured[0])
    assert cache_path.read_text(encoding="utf-8") == "outer code"


def test_failed_compilation_restores_aot_before_next_cache_write(aot_module, tmp_path):
    original_aot = aot_module.aot_module_simplified

    with (
        pytest.raises(RuntimeError, match="backend failed"),
        _capture_npugraph_ex_artifact(aot_module, cache_enabled=True),
    ):
        aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: object())
        raise RuntimeError("backend failed")

    assert aot_module.aot_module_simplified is original_aot
    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        aot_module.aot_module_simplified(
            object(), [], inference_compiler=lambda *args: SimpleNamespace(get_code=lambda: "next graph")
        )
    assert _save_npugraph_ex_artifact(str(tmp_path / "next"), captured[0])
    assert (tmp_path / "next").read_text(encoding="utf-8") == "next graph"


def test_concurrent_compile_cannot_supply_another_contexts_artifact(aot_module):
    outer = object()
    other = object()
    original_aot = aot_module.aot_module_simplified

    def compile_other():
        with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
            compiled = aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: other)
        return compiled, captured

    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured,
    ):
        assert executor.submit(compile_other).result(timeout=5) == (other, [])
        aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: outer)
    assert captured == [outer]
    assert aot_module.aot_module_simplified is original_aot


def test_cache_capture_rejects_multiple_top_level_aot_calls(aot_module):
    with _capture_npugraph_ex_artifact(aot_module, cache_enabled=True) as captured:
        for _ in range(2):
            aot_module.aot_module_simplified(object(), [], inference_compiler=lambda *args: object())

    assert not captured


def test_cache_capture_without_artifact_api_skips_save():
    with _capture_npugraph_ex_artifact(None, cache_enabled=True) as captured:
        pass

    assert not captured


def test_export_failure_skips_persistence(tmp_path):
    graph = SimpleNamespace(get_code=MagicMock(side_effect=RuntimeError("export failed")))
    assert not _save_npugraph_ex_artifact(str(tmp_path / "artifact"), graph)
    assert not list(tmp_path.iterdir())


def test_publish_failure_preserves_previous_artifact(tmp_path):
    path = tmp_path / "artifact"
    path.write_text("previous", encoding="utf-8")
    with patch("os.replace", side_effect=PermissionError("read only")):
        assert not _save_npugraph_ex_artifact(str(path), SimpleNamespace(get_code=lambda: "new"))
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]

# ---------------------------------------------------------------------------
# npugraph_ex compile-cache replay validation (AscendCompiler.load)
# ---------------------------------------------------------------------------


def _write_kernel_code(path, arity):
    args = ", ".join(f"arg{i}_1" for i in range(arity))
    path.write_text(f"def kernel(*args):\n    {args} = args\n")


@contextlib.contextmanager
def _stub_npu_fx(load_result):
    """Stub npugraph_ex.npu_fx_compiler so load() can replay on CPU."""

    class _CompiledFxArtifacts:
        version = 1

        def __init__(self):
            self.py_code = ""

    class _CompiledFxGraph:
        @staticmethod
        def load_artifacts(artifacts):
            return load_result

    mod = ModuleType("npugraph_ex.npu_fx_compiler")
    mod._CompiledFxArtifacts = _CompiledFxArtifacts  # type: ignore[attr-defined]
    mod._CompiledFxGraph = _CompiledFxGraph  # type: ignore[attr-defined]
    prev_npugraph = sys.modules.get("npugraph_ex")
    prev_npu_fx = sys.modules.get("npugraph_ex.npu_fx_compiler")
    if prev_npugraph is None:
        sys.modules["npugraph_ex"] = ModuleType("npugraph_ex")
    sys.modules["npugraph_ex.npu_fx_compiler"] = mod
    try:
        yield mod
    finally:
        if prev_npu_fx is None:
            sys.modules.pop("npugraph_ex.npu_fx_compiler", None)
        else:
            sys.modules["npugraph_ex.npu_fx_compiler"] = prev_npu_fx
        if prev_npugraph is None:
            sys.modules.pop("npugraph_ex", None)


def _make_compiler():
    """Build a compiler with only the attributes the validation path reads.

    ``__new__`` skips ``__init__`` on purpose: these tests target the replay
    guard, and the remaining ``load()`` dependencies are isolated by minimal
    stubs (see ``_stub_npu_fx``).
    """
    compiler = ci.AscendCompiler.__new__(ci.AscendCompiler)
    compiler.vllm_config = SimpleNamespace()
    compiler.cache_dir = None
    compiler.disable_cache = False
    return compiler


def _aot_cache_path(tmp_path, key, num_inputs):
    """Reconstructed artifact name load() derives from key + input contract."""
    return tmp_path / f"{key}_aot_v1_{ci._artifact_signature([object()] * num_inputs)}"


def test_load_ignores_stale_entry_on_signature_mismatch(tmp_path, monkeypatch):
    """Mismatched cached kernel arity must be ignored and recompiled."""
    path = _aot_cache_path(tmp_path, "artifact_compile_range_1_4096_subgraph_1", 11)
    _write_kernel_code(path, 8)

    recompiles = []

    def _compile(*args, **kwargs):
        recompiles.append(args)
        return "fresh_fn", None

    monkeypatch.setattr(ci, "npugraph_ex_compile", _compile)
    monkeypatch.setattr(
        ci,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace()),
    )
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    fn = _make_compiler().load(
        ("artifact_compile_range_1_4096_subgraph_1", str(path)),
        graph=None,
        example_inputs=[object()] * 11,
        graph_index=0,
        compile_range=None,
    )

    assert fn == "fresh_fn"
    assert len(recompiles) == 1
    assert path.exists()
    assert any("mismatched kernel signature" in str(c.args[0]) for c in logger_mock.warning.call_args_list)


def test_load_replays_cached_entry_when_signature_matches(tmp_path, monkeypatch):
    """Healthy cached entry must be replayed without recompiling."""
    path = _aot_cache_path(tmp_path, "artifact_ok", 9)
    _write_kernel_code(path, 9)
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("healthy cache entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    # Stubbed only to reach the replay branch; the real helper exists on main.
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    monkeypatch.setattr(ci, "logger", MagicMock())

    cache_open = MagicMock(wraps=open)
    monkeypatch.setattr(ci, "open", cache_open, raising=False)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_ok", str(path)),
            graph=None,
            example_inputs=[object()] * 9,
            graph_index=0,
            compile_range=None,
        )

    cache_open.assert_called_once_with(str(path), encoding="utf-8")
    assert fn is sentinel
    assert path.exists()


@pytest.mark.parametrize(
    "signature",
    [
        "arg0_1, = args",
        "arg0_1,\t=  args",
    ],
)
def test_load_replays_cached_entry_when_signature_matches_single_arg(tmp_path, monkeypatch, signature):
    """A one-argument cached kernel must pass the signature check and replay."""
    path = _aot_cache_path(tmp_path, "artifact_ok_single", 1)
    path.write_text(f"def kernel(*args):\n    {signature}\n")
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("healthy cache entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_ok_single", str(path)),
            graph=None,
            example_inputs=[object()] * 1,
            graph_index=0,
            compile_range=None,
        )

    assert fn is sentinel
    assert path.exists()
    # The single-argument form must be *parsed*, not skipped as a fail-open miss.
    assert not logger_mock.debug.called


def test_load_skips_validation_when_signature_pattern_absent(tmp_path, monkeypatch):
    """Unparsable cache entries keep the old replay behaviour (fail-open)."""
    path = _aot_cache_path(tmp_path, "artifact_nopattern", 7)
    path.write_text("def kernel(*args):\n    pass\n")
    sentinel = lambda *a, **k: None  # noqa: E731

    def _no_recompile(*args, **kwargs):
        raise AssertionError("unparsable entry must not recompile")

    monkeypatch.setattr(ci, "npugraph_ex_compile", _no_recompile)
    # Stubbed only to reach the replay branch; the real helper exists on main.
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda gm: True)
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    with _stub_npu_fx(sentinel):
        fn = _make_compiler().load(
            ("artifact_nopattern", str(path)),
            graph=None,
            example_inputs=[object()] * 7,
            graph_index=0,
            compile_range=None,
        )

    assert fn is sentinel
    assert logger_mock.debug.called


def test_load_falls_back_when_validation_errors(tmp_path, monkeypatch):
    """Any validation exception must fall back to a fresh compile, not crash."""
    path = tmp_path / "artifact_dir"
    path.mkdir()  # exists but open() raises IsADirectoryError

    monkeypatch.setattr(ci, "npugraph_ex_compile", lambda *a, **k: ("fresh_fn", None))
    monkeypatch.setattr(
        ci,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace()),
    )
    logger_mock = MagicMock()
    monkeypatch.setattr(ci, "logger", logger_mock)

    fn = _make_compiler().load(
        ("artifact_dir", str(path)),
        graph=None,
        example_inputs=[object()] * 5,
        graph_index=0,
        compile_range=None,
    )

    assert fn == "fresh_fn"
    assert logger_mock.warning.called


@pytest.mark.parametrize(
    ("body", "arity"),
    [
        ("# arg0_1 = args\n    x, sym, y = args", 3),
        ("x, y = args_other", None),
        ("x = args", None),
        ("x, *rest = args", None),
        ("args = other\n    x, y = args", None),
    ],
)
def test_cached_kernel_arity_uses_entry_unpack(body, arity):
    source = "def helper(*args):\n    x, = args\n" + f"def kernel(*args):\n    {body}\n"
    assert ci._cached_kernel_arity(source) == arity
