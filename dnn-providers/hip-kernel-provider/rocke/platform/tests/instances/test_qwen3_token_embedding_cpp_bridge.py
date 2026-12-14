# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250
token-embedding twin (``rocke_engine.qwen3_token_embedding_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp`` also pins that the cpp route
raises ``BackendError`` (never falls back to Python) when the engine cannot be
imported.

Argument-type domain, per field. Python's validator (``__post_init__``) tests
membership and ``<=`` / ``%`` only, and ``build_qwen3_token_embedding`` reads
the values by duck typing, so the Python domain is wider than a C struct. The
binding and the router (``qwen3_token_embedding_bridge.py``) hold the rule
"in the twin's domain: identical output; Python refuses: Python's exact error;
Python would build it but the struct cannot hold it: ``TypeError``, never a
quiet conversion". "Router" below means ``lower_qwen3_token_embedding(spec,
backend="cpp")`` on a constructed spec (``__post_init__`` already ran);
"native" means ``rocke_engine.qwen3_token_embedding_serialize_ir(dict, arch)``.

hidden (int)
  * ``int`` and ``int`` subclass: Python builds; twin builds the same IR.
  * ``bool`` (True with vec=1): Python's builder refuses (vec=1); router
    replays that exact error.
  * integral ``float`` (2048.0), ``int`` beyond 32 bits: Python builds (the name
    reads ``h2048.0``; constants wrap); the struct holds neither: router and
    native raise ``TypeError``.
  * ``str`` / ``None``: Python refuses in ``__post_init__`` (TypeError, its own
    text); native raises ``TypeError`` (the binding's text).
vec (int)
  * ``int`` / ``int`` subclass in {2, 4, 8}: identical IR. vec=1 is valid for
    the validator and refused by the builder (global_load_vN width): identical
    ValueError. vec=0 / 3: ``__post_init__``'s ValueError, identical text.
  * ``True`` (== 1): builder ValueError naming ``True``; router replays it.
    ``4.0`` (== 4): builder TypeError (align=float); router replays it.
  * ``str`` / ``None``: not in {1, 2, 4, 8}: ``__post_init__`` ValueError; native
    ``TypeError``.
block_size (int; never validated, only read as the max_workgroup_size hint and
  one i32 constant)
  * ``int`` / ``int`` subclass, including 0 and negatives: Python builds; twin
    builds the same IR.
  * ``bool``, non-integral ``float``, ``int`` beyond 32 bits: Python builds;
    router and native raise ``TypeError``.
  * ``str`` ("x") / ``None``: the builder refuses (int() conversion); router
    replays Python's error; native raises ``TypeError``.
dtype (str)
  * ``str`` / ``str`` subclass equal to fp16 / f16 / bf16: identical IR.
  * anything else: ``__post_init__`` ValueError "dtype must be fp16/bf16",
    identical text from native (control characters included, a NUL too).
    A non-``str`` is the same ValueError in Python; native raises ``TypeError``.
name (str or None)
  * ``str`` / ``str`` subclass, including non-ASCII, empty and control
    characters: identical IR (a control character stays in the kernel name).
    None and "" drop the prefix, as in Python. Any length builds (the twin
    sizes its name buffer from the name; 100000 characters, ASCII and
    multi-byte UTF-8, give identical IR and LLVM text).
  * a NUL inside the name: Python builds; a C string cannot carry it, so native
    and router raise ``ValueError``.
  * truthy non-str (5): Python's join raises TypeError; router replays it.
    Falsy non-str (0): Python builds (the prefix is dropped); router and native
    raise ``TypeError``.
arch (str)
  * a known gfx name: identical IR; unknown (including ""): the same
    ``NotImplementedError`` text, in full (289+ chars, carried in a caller
    buffer, not the builder's 256-byte record). A NUL inside: ``ValueError``.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import sys

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    build_qwen3_token_embedding,
)
from rocke.instances.gfx1250.qwen3_token_embedding_bridge import (
    lower_qwen3_token_embedding,
    qwen3_token_embedding_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from qwen3_token_embedding_emit import _spec as _parity_spec  # noqa: E402

_REQUIRED_SYMBOLS = (
    "qwen3_token_embedding_lower_llvm",
    "qwen3_token_embedding_serialize_ir",
    "qwen3_token_embedding_verify",
)

# Parity configs that build (0..22, 30..32) and the refusals the driver pins.
_VALID_INDICES = [*range(0, 23), 30, 31, 32]
# config -> (spec kwargs, arch) of the refusals the driver pins; 24 and 26..29
# are refused by __post_init__ (no spec exists), 23 and 25 by the builder.
_REFUSED = {
    23: ({}, "gfx000"),
    24: (dict(dtype="fp8"), "gfx1250"),
    25: (dict(vec=1), "gfx1250"),
    26: (dict(hidden=100), "gfx1250"),
    27: (dict(hidden=102, vec=3), "gfx1250"),
    28: (dict(vec=3), "gfx1250"),
    29: (dict(dtype="fp16\n"), "gfx1250"),
}


class _Int(int):
    pass


class _Str(str):
    pass


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, "gfx1250")


def _python_serialized(spec, arch):
    return serialize(build_qwen3_token_embedding(spec, arch=arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = qwen3_token_embedding_spec_to_dict(spec)

    py_kernel = build_qwen3_token_embedding(spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.qwen3_token_embedding_serialize_ir(fields, arch) == py_ir
    assert native.qwen3_token_embedding_lower_llvm(fields, arch) == py_ll
    assert native.qwen3_token_embedding_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_qwen3_token_embedding(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_qwen3_token_embedding(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_qwen3_token_embedding(spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps apart;
    some configs repeat the default or only change the arch, which the IR does
    not carry)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        native_irs.add(
            native.qwen3_token_embedding_serialize_ir(
                qwen3_token_embedding_spec_to_dict(spec), arch
            )
        )
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    assert len(native_irs) >= 15


@pytest.mark.parametrize("index", sorted(_REFUSED))
def test_refusals_identical(index):
    kwargs, arch = _REFUSED[index]

    # The table matches the parity driver: the spec constructor (or the build)
    # of that config raises what the table's fields raise.
    def python():
        spec = Qwen3TokenEmbeddingSpec(**kwargs)
        build_qwen3_token_embedding(spec, arch=arch)

    expected = _python_error(python)
    assert isinstance(expected, (ValueError, NotImplementedError))
    if index in (23, 25):
        spec, parity_arch = _case(index)
        assert parity_arch == arch
        _same_error(
            _python_error(lambda: build_qwen3_token_embedding(spec, arch=arch)),
            expected,
        )
    else:
        _same_error(_python_error(lambda: _parity_spec(index)), expected)

    # Native, from the field dict.
    fields = dict(Qwen3TokenEmbeddingSpec().__dict__) | kwargs
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_serialize_ir(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_lower_llvm(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_verify(fields, arch)),
        expected,
    )

    # Routed, for the refusals a built spec can reach (23 and 25).
    if index in (23, 25):
        spec, _ = _case(index)
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_qwen3_token_embedding(spec, arch=arch, backend=mode)
                ),
                expected,
            )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    expected = _python_error(
        lambda: build_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), arch="gfx000")
    )
    assert len(str(expected)) > 255
    got = _python_error(
        lambda: native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(Qwen3TokenEmbeddingSpec()), "gfx000"
        )
    )
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')


@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX1250",
        "gfx1250 ",
        "gfx" + "9" * 2000,
        "gfx" + "9" * 100000,
        "gfx\u00e9\u2603" * 500,
        # repr escaping, two layers deep (repr(arch) inside the KeyError text)
        "gfx'x",
        'gfx"x',
        "gfx'\"x",
        "'",
        '"',
        "gfx\\x",
        "gfx\nx",
        "gfx\tx",
        "gfx\rx",
        "gfx\x01x",
        "gfx\x1fx",
        "gfx\x7fx",
        "gfx\x85x",
        "gfx\x9fx",
        "gfx\u00e9\u2603\U0001f600x",
        "gfx\u00e9\u2603'\"\x01" * 500,
        "\n" * 3000,
    ],
)
def test_unknown_arch_spellings_refused_identically(arch):
    spec = Qwen3TokenEmbeddingSpec()
    expected = _python_error(lambda: build_qwen3_token_embedding(spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    for fn in (
        lambda: native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), arch
        ),
        lambda: lower_qwen3_token_embedding(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


def test_arch_with_nul_is_refused():
    with pytest.raises(ValueError, match="arch contains an embedded NUL"):
        native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(Qwen3TokenEmbeddingSpec()),
            "gfx1250\0junk",
        )


# --------------------------------------------------------- the engine is used


@pytest.fixture
def engine_calls(monkeypatch):
    """Count the imports of the engine and the calls of its three entries."""
    imports = []
    entries = []
    real_import = backend_mod.import_engine

    def spy_import(*args, **kwargs):
        imports.append(args)
        return real_import(*args, **kwargs)

    monkeypatch.setattr(backend_mod, "import_engine", spy_import)
    for name in _REQUIRED_SYMBOLS:
        real = getattr(native, name)

        def spy(spec, arch, _real=real, _name=name):
            entries.append((_name, dict(spec), arch))
            return _real(spec, arch)

        monkeypatch.setattr(native, name, spy)
    return imports, entries


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_twin_is_selected_under_cpp_and_both(monkeypatch, engine_calls, mode):
    imports, entries = engine_calls
    spec = Qwen3TokenEmbeddingSpec(hidden=4096, vec=4)
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_qwen3_token_embedding(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "qwen3_token_embedding_lower_llvm" in names
    assert "qwen3_token_embedding_serialize_ir" in names or mode == "cpp"
    assert all(s == qwen3_token_embedding_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == "gfx1250" for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_qwen3_token_embedding(
        Qwen3TokenEmbeddingSpec(), backend="cpp", want_ir=False
    )
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["qwen3_token_embedding_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_qwen3_token_embedding(
        Qwen3TokenEmbeddingSpec(), backend="python", want_ir=True
    )
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.qwen3_token_embedding_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "qwen3_token_embedding_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="cpp")
    assert res.llvm_text.endswith("; extra\n")


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_missing_engine_fails_under_cpp_and_both(monkeypatch, mode):
    """No fallback: an engine that cannot be imported is an error, not a skip
    and not the Python result."""
    real_import_module = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "rocke_engine":
            raise ImportError("simulated: no engine")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    with pytest.raises(BackendError, match="rocke_engine"):
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec())
    # The explicit python backend still works without it.
    assert (
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="python").backend
        == "python"
    )


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch="gfx1250"):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_qwen3_token_embedding(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_qwen3_token_embedding(spec, arch=arch), arch=arch, backend="python"
        )
    assert (
        native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), arch
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hidden=_Int(4096), vec=_Int(4), block_size=_Int(128)),
        dict(dtype=_Str("fp16")),
        dict(dtype=_Str("f16"), vec=_Int(2)),
        dict(dtype=_Str("bf16"), name=_Str("sub_named")),
        dict(name=None),
        dict(name=""),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 900),
        dict(block_size=0),
        dict(block_size=-3),
        dict(block_size=2**31 - 1),
        dict(block_size=-(2**31)),
        dict(hidden=8 * 2**27),
        dict(hidden=2**31 - 8),
        dict(hidden=8, vec=8),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(Qwen3TokenEmbeddingSpec(**kwargs))


@pytest.mark.parametrize(
    "kwargs, field",
    [
        (dict(hidden=2048.0), "hidden"),
        (dict(hidden=2**31), "hidden"),
        (dict(hidden=8 * 2**28, vec=8), "hidden"),
        (dict(block_size=True), "block_size"),
        (dict(block_size=2.5), "block_size"),
        (dict(block_size=2**40), "block_size"),
        (dict(block_size=-(2**31) - 1), "block_size"),
        (dict(name=0), "name"),
        (dict(name=False), "name"),
    ],
)
def test_python_builds_but_the_struct_cannot_hold_it_is_a_type_error(kwargs, field):
    spec = Qwen3TokenEmbeddingSpec(**kwargs)
    build_qwen3_token_embedding(spec)  # Python builds it ...
    fields = qwen3_token_embedding_spec_to_dict(spec)
    with pytest.raises(TypeError, match=field):
        native.qwen3_token_embedding_serialize_ir(fields, "gfx1250")
    for mode in ("cpp", "both"):  # ... and the twin refuses it, loudly.
        with pytest.raises(TypeError, match=field):
            lower_qwen3_token_embedding(spec, backend=mode)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(vec=1),
        dict(hidden=True, vec=1),
        dict(vec=True),
        dict(vec=4.0),
        dict(vec=8.0, hidden=16),
        dict(block_size="x"),
        dict(block_size=None),
        dict(name=5),
        dict(name=("a",)),
    ],
)
def test_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = Qwen3TokenEmbeddingSpec(**kwargs)
    expected = _python_error(lambda: build_qwen3_token_embedding(spec))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_token_embedding(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="fp8"),
        dict(dtype="FP16"),
        dict(dtype="fp16\n"),
        dict(dtype="fp16 "),
        dict(dtype=" fp16"),
        dict(dtype="fp16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype=""),
        dict(dtype=_Str("fp8")),
        dict(dtype=None),
        dict(vec=0),
        dict(vec=3),
        dict(vec=16),
        dict(vec=-4),
        dict(hidden=0),
        dict(hidden=-8),
        dict(hidden=100),
        dict(hidden=102, vec=3),
        dict(hidden=2, vec=4),
        dict(dtype="fp8", vec=3, hidden=1),
        dict(vec=3, hidden=100),
    ],
)
def test_post_init_refusals_have_the_same_text_natively(kwargs):
    """A value the spec validator refuses is refused with its text by the
    binding when called from the dict, in the validator's order."""
    expected = _python_error(lambda: Qwen3TokenEmbeddingSpec(**kwargs))
    assert isinstance(expected, ValueError)
    fields = dataclasses.asdict(Qwen3TokenEmbeddingSpec()) | kwargs
    if kwargs.get("dtype", "") is None:
        # A non-str dtype is the same ValueError in Python and a TypeError in
        # the binding (the struct holds a string).
        with pytest.raises(TypeError, match="dtype"):
            native.qwen3_token_embedding_serialize_ir(fields, "gfx1250")
        return
    _same_error(
        _python_error(
            lambda: native.qwen3_token_embedding_serialize_ir(fields, "gfx1250")
        ),
        expected,
    )


@pytest.mark.parametrize(
    "fields, field",
    [
        (dict(hidden="2048"), "hidden"),
        (dict(hidden=None), "hidden"),
        (dict(hidden=True), "hidden"),
        (dict(hidden=2048.0), "hidden"),
        (dict(vec="8"), "vec"),
        (dict(vec=None), "vec"),
        (dict(vec=True), "vec"),
        (dict(vec=8.0), "vec"),
        (dict(block_size="256"), "block_size"),
        (dict(block_size=None), "block_size"),
        (dict(block_size=False), "block_size"),
        (dict(dtype=b"fp16"), "dtype"),
        (dict(dtype=16), "dtype"),
        (dict(name=5), "name"),
        (dict(name=b"x"), "name"),
    ],
)
def test_binding_rejects_a_wrong_type_with_a_type_error(fields, field):
    spec_fields = dataclasses.asdict(Qwen3TokenEmbeddingSpec()) | fields
    with pytest.raises(TypeError, match=field):
        native.qwen3_token_embedding_serialize_ir(spec_fields, "gfx1250")


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(Qwen3TokenEmbeddingSpec(), "gfx1250")
    assert native.qwen3_token_embedding_serialize_ir({}, "gfx1250") == expected
    spec = Qwen3TokenEmbeddingSpec(hidden=1024)
    assert native.qwen3_token_embedding_serialize_ir(
        {"hidden": 1024}, "gfx1250"
    ) == _python_serialized(spec, "gfx1250")


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.qwen3_token_embedding_serialize_ir(
            {"hidden": 2048, "extra": 1}, "gfx1250"
        )


def test_name_with_nul_is_refused_natively():
    spec = Qwen3TokenEmbeddingSpec(name="a\0b")
    build_qwen3_token_embedding(spec)  # Python builds it
    with pytest.raises(ValueError, match="embedded NUL"):
        native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), "gfx1250"
        )
    with pytest.raises(ValueError, match="embedded NUL"):
        lower_qwen3_token_embedding(spec, backend="cpp")


@pytest.mark.parametrize(
    "name",
    [
        "n" * 1001,
        "n" * 1015,
        "n" * 1024,
        "n" * 5000,
        "n" * 100000,
        "\u00e9\u2603\U0001f600" * 400,
        "\u00e9\u2603\U0001f600" * 20000,
    ],
    ids=["a1001", "a1015", "a1024", "a5000", "a100000", "utf8_1200", "utf8_60000"],
)
def test_long_names_build_identically(name):
    """A name of any length builds in Python, so it builds through the twin,
    the binding and the router with identical IR and LLVM text."""
    _both_directions(Qwen3TokenEmbeddingSpec(name=name))


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.qwen3_token_embedding_serialize_ir([("hidden", 8)], "gfx1250")
