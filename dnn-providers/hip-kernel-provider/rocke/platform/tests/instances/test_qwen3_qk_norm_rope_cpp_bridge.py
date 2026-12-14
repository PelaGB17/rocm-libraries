# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250
QK-norm + RoPE twin (``rocke_engine.qwen3_qk_norm_rope_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp_and_both`` also pins that the cpp
route raises ``BackendError`` (never falls back to Python) when the engine
cannot be imported.

Argument-type domain, per field. Python's validator (``__post_init__``) tests
membership, ``<=`` and ``%`` only, and ``build_qwen3_qk_norm_rope`` reads the
values by duck typing, so the Python domain is wider than a C struct. The
binding and the router (``qwen3_qk_norm_rope_bridge.py``) hold the rule
"in the twin's domain: identical output; Python refuses: Python's exact error;
Python would build it but the struct cannot hold it: ``TypeError``, never a
quiet conversion". "Router" below means ``lower_qwen3_qk_norm_rope(spec,
backend="cpp")`` on a constructed spec (``__post_init__`` already ran);
"native" means ``rocke_engine.qwen3_qk_norm_rope_serialize_ir(dict, arch)``.

num_heads (int; no default)
  * ``int`` and ``int`` subclass: Python builds; twin builds the same IR.
  * ``bool`` (True == 1) and integral ``float`` (4.0): Python builds (the kernel
    name reads ``hTrue`` / ``h4.0``); the struct holds neither: router and
    native raise ``TypeError``. ``int`` beyond 32 bits: same.
  * ``str`` / ``None``: Python refuses in ``__post_init__`` (TypeError, its own
    text; no spec exists); native raises ``TypeError`` (the binding's text). A
    missing key is a ``TypeError`` natively, as the dataclass constructor's.
head_dim (int)
  * ``int`` / ``int`` subclass, even and positive: identical IR.
  * ``bool``: True is odd, so ``__post_init__``'s ValueError (no spec exists);
    native raises ``TypeError`` (the binding reads only ints).
  * ``8.0``: passes ``__post_init__`` (8.0 % 2 == 0) and fails in the builder
    (``range(float)``): router replays Python's TypeError.
  * zero, negative, odd: ``__post_init__`` ValueError, identical text.
block_size (int; never validated, only read as the max_workgroup_size hint and
  one i32 constant)
  * ``int`` / ``int`` subclass, including 0 and negatives and the extremes of a
    C int: Python builds; twin builds the same IR.
  * ``bool``, ``float``, a numeric ``str`` ("64"), ``int`` beyond 32 bits:
    Python builds; router and native raise ``TypeError``.
  * ``None``: the builder refuses (int() conversion); router replays Python's
    error; native raises ``TypeError``.
eps (float)
  * ``float`` / ``float`` subclass, including 0.0, negatives, NaN and
    infinities: Python builds; twin builds the same IR.
  * ``int`` (1) and ``bool`` (True): Python builds (``float(eps)``); the value
    is the double Python reads, so the twin builds the same IR.
  * a value that does not fit a binary32 (1e300, 2**200): Python builds, serializes
    and verifies it and raises OverflowError when the kernel is lowered; the
    router replays that, and native does the same per entry. ``10**400`` is the
    int-to-float OverflowError of the build, from every entry.
  * numeric ``str`` ("1e-6"): Python builds; router and native raise
    ``TypeError``. ``None``: Python's TypeError, replayed by the router.
dtype (str)
  * ``str`` / ``str`` subclass equal to fp16 / f16 / bf16: identical IR.
  * anything else: ``__post_init__`` ValueError "dtype must be fp16/bf16",
    identical text from native (control characters included, a NUL too).
    A non-``str`` is the same ValueError in Python; native raises ``TypeError``.
rope_layout (str)
  * ``str`` / ``str`` subclass equal to half / interleaved: identical IR.
  * anything else: ``__post_init__`` ValueError, identical text from native (a
    NUL included); a non-``str`` native raises ``TypeError``.
name (str or None)
  * ``str`` / ``str`` subclass, including non-ASCII, empty and control
    characters: identical IR (a control character stays in the kernel name);
    None and "" drop the prefix, as in Python. Any length: the twin sizes its
    kernel-name buffer from the name.
  * a NUL inside the name: Python builds; a C string cannot carry it, so
    native and router raise ``TypeError``.
  * truthy non-str (5, bytes): Python's join raises TypeError; router replays
    it. Falsy non-str (0): Python builds (the prefix is dropped); router and
    native raise ``TypeError``.
arch (str)
  * a known gfx name: identical IR; unknown (including ""): the same
    ``NotImplementedError`` text, in full (289+ chars, carried in a caller
    buffer, not the builder's 256-byte record). A NUL inside: ``ValueError``.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import sys

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
)
from rocke.instances.gfx1250.qwen3_qk_norm_rope_bridge import (
    lower_qwen3_qk_norm_rope,
    qwen3_qk_norm_rope_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity")
)
from qwen3_qk_norm_rope_emit import _spec as _parity_spec  # noqa: E402

_REQUIRED_SYMBOLS = (
    "qwen3_qk_norm_rope_lower_llvm",
    "qwen3_qk_norm_rope_serialize_ir",
    "qwen3_qk_norm_rope_verify",
)

# Parity configs that build (0..23).
_VALID_INDICES = list(range(0, 24))
# config -> (spec kwargs, arch) of the refusals the driver pins; 24..34 are
# refused by __post_init__ (no spec exists), 35 and 36 by the builder.
_REFUSED = {
    24: (dict(dtype="f32"), "gfx1250"),
    25: (dict(dtype="fp16\n"), "gfx1250"),
    26: (dict(head_dim=0), "gfx1250"),
    27: (dict(head_dim=-64), "gfx1250"),
    28: (dict(head_dim=63), "gfx1250"),
    29: (dict(num_heads=0), "gfx1250"),
    30: (dict(num_heads=-4), "gfx1250"),
    31: (dict(rope_layout="neox"), "gfx1250"),
    32: (dict(rope_layout="half\n"), "gfx1250"),
    33: (dict(dtype=""), "gfx1250"),
    34: (dict(dtype="BF16"), "gfx1250"),
    35: ({}, "gfx000"),
    36: (dict(num_heads=4, dtype="fp16"), ""),
}


class _Int(int):
    pass


class _Str(str):
    pass


class _Float(float):
    pass


def _spec(**kwargs):
    kwargs.setdefault("num_heads", 4)
    kwargs.setdefault("head_dim", 8)
    return Qwen3QkNormRopeSpec(**kwargs)


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, "gfx1250")


def _python_serialized(spec, arch):
    return serialize(build_qwen3_qk_norm_rope(spec, arch=arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def _fields(**kwargs):
    base = dict(num_heads=4, head_dim=8)
    return (
        dataclasses.asdict(Qwen3QkNormRopeSpec(**base))
        | dict(num_heads=4)
        | kwargs
    )


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = qwen3_qk_norm_rope_spec_to_dict(spec)

    py_kernel = build_qwen3_qk_norm_rope(spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.qwen3_qk_norm_rope_serialize_ir(fields, arch) == py_ir
    assert native.qwen3_qk_norm_rope_lower_llvm(fields, arch) == py_ll
    assert native.qwen3_qk_norm_rope_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_qwen3_qk_norm_rope(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_qwen3_qk_norm_rope(spec, arch=arch, backend="python", want_ir=True)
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
            native.qwen3_qk_norm_rope_serialize_ir(
                qwen3_qk_norm_rope_spec_to_dict(spec), arch
            )
        )
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    assert len(native_irs) >= 20


@pytest.mark.parametrize("index", sorted(_REFUSED))
def test_refusals_identical(index):
    kwargs, arch = _REFUSED[index]
    kwargs = {"num_heads": 32, **kwargs}

    # The table matches the parity driver: the spec constructor (or the build)
    # of that config raises what the table's fields raise.
    def python():
        spec = Qwen3QkNormRopeSpec(**kwargs)
        build_qwen3_qk_norm_rope(spec, arch=arch)

    expected = _python_error(python)
    assert isinstance(expected, (ValueError, NotImplementedError))
    if index in (35, 36):
        spec, parity_arch = _case(index)
        assert parity_arch == arch
        _same_error(
            _python_error(lambda: build_qwen3_qk_norm_rope(spec, arch=arch)), expected
        )
    else:
        _same_error(_python_error(lambda: _parity_spec(index)), expected)

    # Native, from the field dict.
    fields = dataclasses.asdict(Qwen3QkNormRopeSpec(num_heads=32)) | kwargs
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_serialize_ir(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_lower_llvm(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_verify(fields, arch)),
        expected,
    )

    # Routed, for the refusals a built spec can reach (35 and 36).
    if index in (35, 36):
        spec, _ = _case(index)
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode)
                ),
                expected,
            )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    expected = _python_error(
        lambda: build_qwen3_qk_norm_rope(_spec(), arch="gfx000")
    )
    assert len(str(expected)) > 255
    got = _python_error(
        lambda: native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(_spec()), "gfx000"
        )
    )
    _same_error(got, expected)
    assert str(got).endswith("Add a row to arch_specs.json.\"")
    # ... and through the routed entry under both backends.
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_qwen3_qk_norm_rope(_spec(), arch="gfx000", backend=mode)
            ),
            expected,
        )


@pytest.mark.parametrize("arch", ["", "gfx0", "GFX1250", "gfx1250 "])
def test_unknown_arch_spellings_refused_identically(arch):
    spec = _spec()
    expected = _python_error(lambda: build_qwen3_qk_norm_rope(spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    for fn in (
        lambda: native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        ),
        lambda: lower_qwen3_qk_norm_rope(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


def test_arch_with_nul_is_refused():
    with pytest.raises(ValueError, match="arch contains an embedded NUL"):
        native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(_spec()), "gfx1250\0junk"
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
    spec = _spec(num_heads=32, head_dim=128, dtype="fp16")
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_qwen3_qk_norm_rope(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "qwen3_qk_norm_rope_lower_llvm" in names
    assert "qwen3_qk_norm_rope_serialize_ir" in names or mode == "cpp"
    assert all(s == qwen3_qk_norm_rope_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == "gfx1250" for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_qwen3_qk_norm_rope(_spec(), backend="cpp", want_ir=False)
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["qwen3_qk_norm_rope_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_qwen3_qk_norm_rope(_spec(), backend="python", want_ir=True)
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_qk_norm_rope(_spec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.qwen3_qk_norm_rope_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "qwen3_qk_norm_rope_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_qwen3_qk_norm_rope(_spec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_qwen3_qk_norm_rope(_spec(), backend="cpp")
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
        lower_qwen3_qk_norm_rope(_spec())
    # The explicit python backend still works without it.
    assert lower_qwen3_qk_norm_rope(_spec(), backend="python").backend == "python"


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_qwen3_qk_norm_rope(_spec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch="gfx1250"):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_qwen3_qk_norm_rope(spec, arch=arch), arch=arch, backend="python"
        )
    assert (
        native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_heads=_Int(4), head_dim=_Int(8), block_size=_Int(128)),
        dict(dtype=_Str("fp16")),
        dict(dtype=_Str("f16"), rope_layout=_Str("interleaved")),
        dict(dtype=_Str("bf16"), name=_Str("sub_named")),
        dict(name=None),
        dict(name=""),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 1500),
        dict(name="n" * 4000),
        dict(block_size=0),
        dict(block_size=-3),
        dict(block_size=2**31 - 1),
        dict(block_size=-(2**31)),
        dict(num_heads=2**20),
        dict(num_heads=2**31 - 1),
        dict(head_dim=2),
        dict(eps=_Float(1e-5)),
        dict(eps=0.0),
        dict(eps=-1.0),
        dict(eps=1),
        dict(eps=True),
        dict(eps=_Int(3)),
        dict(eps=1e-45),
        dict(eps=1e-300),
        dict(eps=3.4028234663852886e38),
        dict(eps=math.nan),
        dict(eps=math.inf),
        dict(eps=-math.inf),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(_spec(**kwargs))


@pytest.mark.parametrize(
    "kwargs, field",
    [
        (dict(num_heads=True), "num_heads"),
        (dict(num_heads=4.0), "num_heads"),
        (dict(num_heads=2**31), "num_heads"),
        (dict(block_size=True), "block_size"),
        (dict(block_size=64.0), "block_size"),
        (dict(block_size="64"), "block_size"),
        (dict(block_size=2**40), "block_size"),
        (dict(block_size=-(2**31) - 1), "block_size"),
        (dict(eps="1e-6"), "eps"),
        (dict(name=0), "name"),
        (dict(name=False), "name"),
        (dict(name="a\0b"), "name"),
    ],
)
def test_python_builds_but_the_struct_cannot_hold_it_is_a_type_error(kwargs, field):
    spec = _spec(**kwargs)
    build_qwen3_qk_norm_rope(spec)  # Python builds it ...
    fields = qwen3_qk_norm_rope_spec_to_dict(spec)
    with pytest.raises(TypeError, match=field):
        native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250")
    for mode in ("cpp", "both"):  # ... and the twin refuses it, loudly.
        with pytest.raises(TypeError, match=field):
            lower_qwen3_qk_norm_rope(spec, backend=mode)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(head_dim=8.0),
        dict(block_size=None),
        dict(eps=None),
        dict(eps=1e300),
        dict(eps=-1e300),
        dict(eps=2**200),
        dict(eps=10**400),
        dict(name=5),
        dict(name=b"ab"),
        dict(name=("a",)),
    ],
)
def test_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = _spec(**kwargs)
    # What the Python route raises: the build, then the lowering.
    expected = _python_error(lambda: lower_qwen3_qk_norm_rope(spec, backend="python"))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_qk_norm_rope(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="f32"),
        dict(dtype="FP16"),
        dict(dtype="fp16\n"),
        dict(dtype="fp16 "),
        dict(dtype=" fp16"),
        dict(dtype="fp16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype=""),
        dict(dtype=_Str("f32")),
        dict(dtype=None),
        dict(head_dim=0),
        dict(head_dim=-2),
        dict(head_dim=3),
        dict(head_dim=True),
        dict(num_heads=0),
        dict(num_heads=-8),
        dict(rope_layout="neox"),
        dict(rope_layout="half\n"),
        dict(rope_layout="half\0"),
        dict(rope_layout="Interleaved"),
        dict(rope_layout=""),
        dict(rope_layout=None),
        dict(dtype="f32", head_dim=63, num_heads=0, rope_layout="x"),
        dict(head_dim=63, num_heads=0, rope_layout="x"),
        dict(num_heads=0, rope_layout="x"),
    ],
)
def test_post_init_refusals_have_the_same_text_natively(kwargs):
    """A value the spec validator refuses is refused with its text by the
    binding when called from the dict, in the validator's order."""
    expected = _python_error(lambda: _spec(**kwargs))
    assert isinstance(expected, ValueError)
    fields = _fields(**kwargs)
    non_str = [
        k for k in ("dtype", "rope_layout") if k in kwargs and kwargs[k] is None
    ]
    bool_int = [k for k in ("head_dim",) if kwargs.get(k) is True]
    if non_str:
        # A non-str string field is the same ValueError in Python and a
        # TypeError in the binding (the struct holds a string).
        with pytest.raises(TypeError, match=non_str[0]):
            native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250")
        return
    if bool_int:
        with pytest.raises(TypeError, match=bool_int[0]):
            native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250")
        return
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250")),
        expected,
    )


@pytest.mark.parametrize(
    "fields, field",
    [
        (dict(num_heads="4"), "num_heads"),
        (dict(num_heads=None), "num_heads"),
        (dict(num_heads=True), "num_heads"),
        (dict(num_heads=4.0), "num_heads"),
        (dict(head_dim="8"), "head_dim"),
        (dict(head_dim=None), "head_dim"),
        (dict(head_dim=8.0), "head_dim"),
        (dict(block_size="64"), "block_size"),
        (dict(block_size=None), "block_size"),
        (dict(block_size=False), "block_size"),
        (dict(eps="1e-6"), "eps"),
        (dict(eps=None), "eps"),
        (dict(eps=b"1"), "eps"),
        (dict(dtype=b"fp16"), "dtype"),
        (dict(dtype=16), "dtype"),
        (dict(rope_layout=b"half"), "rope_layout"),
        (dict(rope_layout=1), "rope_layout"),
        (dict(name=5), "name"),
        (dict(name=b"x"), "name"),
    ],
)
def test_binding_rejects_a_wrong_type_with_a_type_error(fields, field):
    with pytest.raises(TypeError, match=field):
        native.qwen3_qk_norm_rope_serialize_ir(_fields(**fields), "gfx1250")


@pytest.mark.parametrize("eps", [1e300, -1e300, 2**200])
def test_eps_beyond_binary32_builds_and_serializes_but_fails_to_lower(eps):
    """Python's const_f32 packs eps as a binary32 only when the kernel is
    lowered: the build, the IR and the verifier are fine, the lowering raises
    OverflowError. The binding does the same."""
    spec = _spec(eps=eps)
    fields = qwen3_qk_norm_rope_spec_to_dict(spec)
    assert native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250") == _python_serialized(
        spec, "gfx1250"
    )
    assert native.qwen3_qk_norm_rope_verify(fields, "gfx1250") == [
        str(d) for d in verify(build_qwen3_qk_norm_rope(spec))
    ]
    expected = _python_error(
        lambda: lower_kernel_to_llvm(
            build_qwen3_qk_norm_rope(spec), arch="gfx1250", backend="python"
        )
    )
    assert type(expected) is OverflowError
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_lower_llvm(fields, "gfx1250")),
        expected,
    )


@pytest.mark.parametrize("entry", ["lower_llvm", "serialize_ir", "verify"])
def test_eps_beyond_a_double_is_the_int_conversion_error(entry):
    spec = _spec(eps=10**400)
    expected = _python_error(lambda: build_qwen3_qk_norm_rope(spec))
    assert type(expected) is OverflowError
    _same_error(
        _python_error(
            lambda: getattr(native, f"qwen3_qk_norm_rope_{entry}")(
                qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
            )
        ),
        expected,
    )


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(Qwen3QkNormRopeSpec(num_heads=4), "gfx1250")
    assert native.qwen3_qk_norm_rope_serialize_ir({"num_heads": 4}, "gfx1250") == expected
    spec = Qwen3QkNormRopeSpec(num_heads=4, head_dim=32)
    assert native.qwen3_qk_norm_rope_serialize_ir(
        {"num_heads": 4, "head_dim": 32}, "gfx1250"
    ) == _python_serialized(spec, "gfx1250")


def test_binding_requires_num_heads_like_the_dataclass():
    # Python: Qwen3QkNormRopeSpec() is a TypeError (missing num_heads).
    _python_error(lambda: Qwen3QkNormRopeSpec())
    with pytest.raises(TypeError, match="num_heads"):
        native.qwen3_qk_norm_rope_serialize_ir({}, "gfx1250")
    with pytest.raises(TypeError, match="num_heads"):
        native.qwen3_qk_norm_rope_serialize_ir({"head_dim": 8}, "gfx1250")


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.qwen3_qk_norm_rope_serialize_ir({"num_heads": 4, "extra": 1}, "gfx1250")


def test_name_with_nul_is_refused_natively():
    spec = _spec(name="a\0b")
    build_qwen3_qk_norm_rope(spec)  # Python builds it
    with pytest.raises(TypeError, match="NUL"):
        native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
        )
    with pytest.raises(TypeError, match="NUL"):
        lower_qwen3_qk_norm_rope(spec, backend="cpp")


@pytest.mark.parametrize("length", [1015, 3000, 100000])
def test_long_names_are_built_whole(length):
    """Python builds any name; the twin sizes its kernel-name buffer from the
    name, so a long one is built, not refused and not cut."""
    spec = _spec(name="n" * length)
    _both_directions(spec)
    ir = native.qwen3_qk_norm_rope_serialize_ir(
        qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
    )
    assert ("n" * length + "_h4_d8_bf16_half") in ir


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.qwen3_qk_norm_rope_serialize_ir([("num_heads", 4)], "gfx1250")
