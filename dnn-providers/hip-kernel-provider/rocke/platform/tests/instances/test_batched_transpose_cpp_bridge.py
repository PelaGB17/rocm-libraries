# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the batched
2D transpose twin (``rocke_engine.batched_transpose_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp_and_both`` also pins that the cpp
route raises ``BackendError`` (never falls back to Python) when the engine
cannot be imported.

Argument-type domain, per field. ``BatchedTranspose2DSpec`` is a plain frozen
dataclass: nothing validates it at construction. ``is_valid_spec`` reads
``spec.block_size`` (``(tile_m * tile_n) // vec``), tests ``dtype`` and the
block size / vec for membership in tuples (``==``, so a ``str`` or ``int``
SUBCLASS of the right value is valid), compares the tiles and reads
``tile_m * (tile_n + lds_pad) * 2``; the builder formats every field into the
kernel name. The Python domain is therefore wider than a C struct. The binding
and the router (``batched_transpose_bridge.py``) hold the rule "in the twin's
domain: identical output; Python refuses: Python's exact error; Python would
build it but the struct cannot hold it: ``TypeError``, never a quiet
conversion". "Router" below means ``lower_batched_transpose2d(spec,
backend="cpp")``; "native" means ``rocke_engine.batched_transpose_serialize_ir
(dict, arch)``. The decisions were read off Python's own behaviour (probe
output kept with the commit message), not assumed:

tile_m, tile_n (int)
  * ``int`` and ``int`` subclass that fits a C int: identical output (the
    validator needs 16/32/64, equal, so only those build; every other value is
    a refusal with identical text).
  * ``int`` beyond 32 bits (2**40), the quoted block size included: Python
    refuses (block_size ... not in {...}, with its exact number); the router
    replays that exact error, native raises ``TypeError`` (the struct holds a C
    int). The twin's own arithmetic is 64-bit, so a product of two C ints is
    quoted exactly, never wrapped.
  * ``bool`` (True): Python refuses (tile 1 is not a 16/32/64 tile, the block
    size is not allowed); the router replays it; native raises ``TypeError``.
  * integral ``float`` (16.0): Python reads it like the int (it builds when the
    other tile is 16.0 too); the struct holds no float: router and native
    raise ``TypeError`` for a spec Python builds, and replay Python's error
    for one it refuses.
  * ``str`` / ``None``: Python raises its own ``TypeError`` from the
    arithmetic; the router replays it; native raises ``TypeError``.
vec (int)
  * ``int`` / ``int`` subclass in {2, 4, 8}: identical IR. Any other value:
    identical refusal, ``vec 16 not in {8, 2, 4}`` style. ``vec=0``: Python's
    ``ZeroDivisionError`` from ``spec.block_size`` (after the arch check, so an
    unknown arch wins), the same type and text natively, unwrapped.
  * ``bool`` / ``float`` / ``str`` / ``None``: as for the tiles (``True``:
    block size 4096 refused; ``4.0``: Python's ``TypeError`` from ``%``).
dtype (str)
  * ``str`` / ``str`` subclass equal to f16 / fp16 / bf16: identical IR.
  * any other ``str`` (case, whitespace, control characters, quotes,
    backslashes, non-ASCII, a NUL, a lone surrogate): Python's ``ValueError``
    ``unsupported dtype <repr>``. The C reason quotes the dtype raw, so the
    binding rebuilds that text with Python's own ``repr`` from the object; the
    text is identical, whole.
  * a non-``str`` (None, 5, bytes): Python's ``ValueError`` ``unsupported
    dtype <repr>``; the router replays it; native raises ``TypeError`` (the
    struct holds a string), except that None is read as Python's None.
lds_pad (int)
  * ``int`` / ``int`` subclass that fits a C int and leaves a positive LDS
    staging size (``tile_m * (tile_n + lds_pad) * 2``; so 0, and a negative
    pad down to ``-tile_n + 1``): identical output. A pad whose staging size
    exceeds the arch cap is refused with the LDS size quoted whole (64-bit in
    the twin: ``lds_pad=2**31 - 1`` is not wrapped).
  * a pad leaving a zero or negative staging size (``lds_pad <= -tile_n``):
    Python builds the kernel and its lowerer emits a ``[0 x i8]`` /
    ``[-128 x i8]`` LDS pool; the C++ lowerer drops it (or wraps a size past 32
    bits), so the texts would differ. The binding refuses it with
    ``NotImplementedError`` (native, router, ``cpp`` and ``both``), never a
    silently different kernel; the python backend still builds it.
  * ``bool`` (True / False) and an integral ``float`` (8.0): Python builds (the
    kernel name reads ``pTrue`` / ``p8.0``, constants coerce); the struct
    holds neither: router and native raise ``TypeError``.
  * ``int`` below -2**31: Python builds (a negative LDS size passes the cap);
    router and native raise ``TypeError`` (the struct holds a C int). Above
    2**31 - 1 Python refuses at the cap: router replays that exact error.
  * ``str`` / ``None``: Python's ``TypeError`` from ``+``; router replays it.
name (str or None)
  * ``str`` / ``str`` subclass, including non-ASCII, empty and control
    characters, a ``/`` (the join turns it into ``_``) and a very long one:
    identical IR (no length limit in the twin). ``None`` and ``""`` drop the
    prefix, as in Python.
  * a NUL inside the name, or a lone surrogate: Python builds; a C string
    cannot carry it, so router and native raise ``TypeError``.
  * truthy non-str (5, a tuple): Python's join raises ``TypeError``; the router
    replays it. Falsy non-str (0): Python builds (the prefix is dropped); router
    and native raise ``TypeError``.
arch (str)
  * a known gfx name: identical IR; an unknown one (including "", other case,
    trailing space or newline, quotes, non-ASCII, a NUL, a lone surrogate):
    Python's ``ValueError`` ``invalid batched_transpose2d spec:
    "unknown gfx target <repr>; known: [...]. ..."``, whole (the reason is 289
    characters; it travels in a caller buffer, not the builder's 256-byte
    error record) and with Python's repr of the arch, identical.
  * a non-``str``: replayed (router) / ``TypeError`` (native).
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
from rocke.instances.common.batched_transpose import (
    BatchedTranspose2DSpec,
    build_batched_transpose2d,
)
from rocke.instances.common.batched_transpose_bridge import (
    batched_transpose2d_spec_to_dict,
    lower_batched_transpose2d,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from batched_transpose_emit import _spec as _parity_spec  # noqa: E402

_REQUIRED_SYMBOLS = (
    "batched_transpose_lower_llvm",
    "batched_transpose_serialize_ir",
    "batched_transpose_verify",
)
_ARCH = "gfx950"

# Parity configs that build (0..8) and the ones both engines refuse (9..13).
_VALID_INDICES = list(range(0, 9))
_REFUSED_INDICES = list(range(9, 14))


class _Int(int):
    pass


class _Str(str):
    pass


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, _ARCH)


def _python_serialized(spec, arch=_ARCH):
    return serialize(build_batched_transpose2d(spec, arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def _native_ir(spec, arch=_ARCH):
    return native.batched_transpose_serialize_ir(
        batched_transpose2d_spec_to_dict(spec), arch
    )


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = batched_transpose2d_spec_to_dict(spec)

    py_kernel = build_batched_transpose2d(spec, arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.batched_transpose_serialize_ir(fields, arch) == py_ir
    assert native.batched_transpose_lower_llvm(fields, arch) == py_ll
    assert native.batched_transpose_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_batched_transpose2d(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_batched_transpose2d(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_batched_transpose2d(spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps
    apart)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        native_irs.add(_native_ir(spec, arch))
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    # Config 8 is config 1 on another arch, which the IR does not carry.
    assert len(native_irs) == len(_VALID_INDICES) - 1


def test_each_field_reaches_the_kernel():
    """Changing one field changes the native IR exactly when it changes
    Python's."""
    base = BatchedTranspose2DSpec()
    base_ir = _native_ir(base)
    for kwargs in (
        dict(tile_m=32, tile_n=32),
        dict(vec=4),
        dict(dtype="bf16"),
        dict(lds_pad=0),
        dict(name="other"),
    ):
        spec = BatchedTranspose2DSpec(**kwargs)
        assert _native_ir(spec) == _python_serialized(spec)
        assert _native_ir(spec) != base_ir, kwargs


@pytest.mark.parametrize("index", _REFUSED_INDICES)
def test_parity_refusals_identical(index):
    spec, arch = _case(index)
    expected = _python_error(lambda: build_batched_transpose2d(spec, arch))
    assert isinstance(expected, ValueError)
    assert str(expected).startswith("invalid batched_transpose2d spec: ")
    fields = batched_transpose2d_spec_to_dict(spec)
    for entry in (
        native.batched_transpose_serialize_ir,
        native.batched_transpose_lower_llvm,
        native.batched_transpose_verify,
    ):
        _same_error(_python_error(lambda: entry(fields, arch)), expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_transpose2d(spec, arch=arch, backend=mode)
            ),
            expected,
        )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    spec = BatchedTranspose2DSpec()
    expected = _python_error(lambda: build_batched_transpose2d(spec, "gfx000"))
    assert len(str(expected)) > 289
    got = _python_error(lambda: _native_ir(spec, "gfx000"))
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_batched_transpose2d(spec, arch="gfx000", backend=mode)
            ),
            expected,
        )


@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX950",
        "gfx950 ",
        "gfx950\n",
        " gfx950",
        "gfx9'50",
        'gfx9"50',
        "gfx9'50\"",
        "gfx950\\",
        "gfx950\x7f\x01",
        "gfx\u00e9\u2603",
        "gfx950\u200b",
        "gfx950\0junk",
        "\0",
        "gfx950\ud800",
        "g" * 3000,
        _Str("gfx000"),
    ],
)
def test_unknown_arch_spellings_refused_identically(arch):
    """The reason quotes the arch with Python's repr, twice (the KeyError's own
    repr), so quotes, backslashes, control characters, non-ASCII, a NUL and a
    lone surrogate must all read as Python prints them."""
    spec = BatchedTranspose2DSpec()
    expected = _python_error(lambda: build_batched_transpose2d(spec, arch))
    assert isinstance(expected, ValueError)
    for fn in (
        lambda: _native_ir(spec, arch),
        lambda: native.batched_transpose_lower_llvm(
            batched_transpose2d_spec_to_dict(spec), arch
        ),
        lambda: lower_batched_transpose2d(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1151", _Str("gfx950")])
def test_known_arches_build_identically(arch):
    spec = BatchedTranspose2DSpec(tile_m=32, tile_n=32, vec=4)
    expected = _python_serialized(spec, arch)
    assert _native_ir(spec, arch) == expected
    for mode in ("cpp", "both"):
        r = lower_batched_transpose2d(spec, arch=arch, backend=mode, want_ir=True)
        assert r.ir_text == expected


def test_non_str_arch_is_a_type_error_natively_and_replayed_by_the_router():
    spec = BatchedTranspose2DSpec()
    for arch in (None, 950, b"gfx950"):
        with pytest.raises(TypeError, match="arch"):
            _native_ir(spec, arch)
        expected = _python_error(lambda: build_batched_transpose2d(spec, arch))
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_batched_transpose2d(spec, arch=arch, backend=mode)
                ),
                expected,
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
    spec = BatchedTranspose2DSpec(tile_m=32, tile_n=32, vec=4)
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_batched_transpose2d(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "batched_transpose_lower_llvm" in names
    assert "batched_transpose_serialize_ir" in names
    assert all(s == batched_transpose2d_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == _ARCH for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_batched_transpose2d(
        BatchedTranspose2DSpec(), backend="cpp", want_ir=False
    )
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["batched_transpose_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_batched_transpose2d(
        BatchedTranspose2DSpec(), backend="python", want_ir=True
    )
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_batched_transpose2d(BatchedTranspose2DSpec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.batched_transpose_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "batched_transpose_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_batched_transpose2d(BatchedTranspose2DSpec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_batched_transpose2d(BatchedTranspose2DSpec(), backend="cpp")
    assert res.llvm_text.endswith("; extra\n")


def test_both_raises_on_an_ir_difference(monkeypatch):
    real = native.batched_transpose_serialize_ir

    def wrong(spec, arch):
        return real(spec, arch) + "\n; extra\n"

    monkeypatch.setattr(native, "batched_transpose_serialize_ir", wrong)
    with pytest.raises(BackendMismatch):
        lower_batched_transpose2d(BatchedTranspose2DSpec(), backend="both")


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
        lower_batched_transpose2d(BatchedTranspose2DSpec())
    # The explicit python backend still works without it.
    assert (
        lower_batched_transpose2d(BatchedTranspose2DSpec(), backend="python").backend
        == "python"
    )


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_batched_transpose2d(BatchedTranspose2DSpec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch=_ARCH):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_batched_transpose2d(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_batched_transpose2d(spec, arch), arch=arch, backend="python"
        )
    assert _native_ir(spec, arch) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile_m=_Int(32), tile_n=_Int(32), vec=_Int(4)),
        dict(tile_m=_Int(16), tile_n=16, vec=2, lds_pad=_Int(0)),
        dict(dtype=_Str("fp16")),
        dict(dtype=_Str("bf16"), name=_Str("sub_named")),
        dict(dtype="fp16"),
        dict(name=None),
        dict(name=""),
        dict(name="a/b/c"),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="nl\nname"),
        dict(name="x" * 400),
        dict(name="n" * 5000),
        dict(lds_pad=0),
        dict(lds_pad=_Int(8)),
        dict(lds_pad=-1),
        dict(lds_pad=-56),
        dict(lds_pad=-63),
        dict(lds_pad=1000),
        dict(tile_m=32, tile_n=32, vec=8, dtype="bf16", lds_pad=4),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(BatchedTranspose2DSpec(**kwargs))


@pytest.mark.parametrize(
    "kwargs, field",
    [
        (dict(lds_pad=True), "lds_pad"),
        (dict(lds_pad=False), "lds_pad"),
        (dict(lds_pad=8.0), "lds_pad"),
        (dict(lds_pad=-(2**31) - 1), "lds_pad"),
        (dict(lds_pad=-(2**40)), "lds_pad"),
        (dict(tile_n=64.0), "tile_n"),
        (dict(tile_m=64.0), "tile_m"),
        (dict(name=0), "name"),
        (dict(name=False), "name"),
        (dict(name="a\0b"), "name"),
        (dict(name="\ud800"), "name"),
    ],
)
def test_python_builds_but_the_struct_cannot_hold_it_is_a_type_error(kwargs, field):
    spec = BatchedTranspose2DSpec(**kwargs)
    build_batched_transpose2d(spec)  # Python builds it ...
    fields = batched_transpose2d_spec_to_dict(spec)
    with pytest.raises(TypeError, match=field):
        native.batched_transpose_serialize_ir(fields, _ARCH)
    for mode in ("cpp", "both"):  # ... and the twin refuses it, loudly.
        with pytest.raises(TypeError, match=field):
            lower_batched_transpose2d(spec, backend=mode)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile_m=True),
        dict(tile_n=True),
        dict(vec=True),
        dict(vec=4.0),
        dict(vec=8.0, tile_m=16, tile_n=16),
        dict(tile_m="32"),
        dict(tile_m=None),
        dict(vec="4"),
        dict(vec=None),
        dict(lds_pad="8"),
        dict(lds_pad=None),
        dict(tile_m=2**40),
        dict(tile_n=2**40, tile_m=2**40, vec=2**38),
        dict(vec=2**31),
        dict(lds_pad=2**31),
        dict(lds_pad=2**40),
        dict(dtype=None),
        dict(dtype=5),
        dict(dtype=b"f16"),
        dict(name=5),
        dict(name=("a",)),
        dict(name=b"x"),
    ],
)
def test_python_refuses_router_gives_its_exact_error(kwargs):
    spec = BatchedTranspose2DSpec(**kwargs)
    expected = _python_error(lambda: build_batched_transpose2d(spec))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_batched_transpose2d(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="f32"),
        dict(dtype="F16"),
        dict(dtype="f16\n"),
        dict(dtype="f16 "),
        dict(dtype=" f16"),
        dict(dtype="f16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype="f16\\"),
        dict(dtype="f'16"),
        dict(dtype='f"16'),
        dict(dtype="f'1\"6"),
        dict(dtype="\u00e9"),
        dict(dtype="\u2603\u200b"),
        dict(dtype="f16\ud800"),
        dict(dtype="\x00\x01\x1f"),
        dict(dtype=""),
        dict(dtype="x" * 3000),
        dict(dtype=_Str("fp8")),
        dict(dtype=_Str("x\n")),
        dict(vec=0),
        dict(vec=3),
        dict(vec=16),
        dict(vec=-4),
        dict(vec=-(2**31)),
        dict(vec=2**31 - 1),
        dict(tile_m=0, tile_n=0),
        dict(tile_m=-3, tile_n=1, vec=2),
        dict(tile_m=32, tile_n=16, vec=4),
        dict(tile_m=8, tile_n=8, vec=2),
        dict(tile_m=128, tile_n=2, vec=4),
        dict(tile_m=2**31 - 1, tile_n=2**31 - 1, vec=2),
        dict(tile_m=-(2**31), tile_n=2**31 - 1, vec=-2),
        dict(tile_m=-(2**31), tile_n=-(2**31), vec=2**31 - 1),
        dict(tile_m=2**31 - 1, tile_n=2, vec=2),
        dict(lds_pad=10**5),
        dict(lds_pad=2**31 - 1),
        dict(lds_pad=6000, tile_m=16, tile_n=16, vec=2),
        dict(dtype="f32", vec=3, tile_m=1, tile_n=7),
        dict(dtype="f32", vec=0),
    ],
)
def test_validator_refusals_have_the_same_text_natively(kwargs):
    """Every value in the C domain that ``is_valid_spec`` refuses is refused
    natively with its text (type and whole message), in its order: dtype after
    the zero division, then the block size, vec, tiles, cap and LDS size."""
    spec = BatchedTranspose2DSpec(**kwargs)
    expected = _python_error(lambda: build_batched_transpose2d(spec))
    assert isinstance(expected, (ValueError, ZeroDivisionError))
    _same_error(_python_error(lambda: _native_ir(spec)), expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_batched_transpose2d(spec, backend=mode)),
            expected,
        )


def test_vec_zero_is_pythons_zero_division_and_after_the_arch_check():
    spec = BatchedTranspose2DSpec(vec=0)
    expected = _python_error(lambda: build_batched_transpose2d(spec))
    assert type(expected) is ZeroDivisionError
    _same_error(_python_error(lambda: _native_ir(spec)), expected)
    # An unknown arch is reported first, as in Python.
    expected = _python_error(lambda: build_batched_transpose2d(spec, "gfx000"))
    assert type(expected) is ValueError
    _same_error(_python_error(lambda: _native_ir(spec, "gfx000")), expected)


@pytest.mark.parametrize(
    "fields, field",
    [
        (dict(tile_m="64"), "tile_m"),
        (dict(tile_m=None), "tile_m"),
        (dict(tile_m=True), "tile_m"),
        (dict(tile_m=64.0), "tile_m"),
        (dict(tile_n="64"), "tile_n"),
        (dict(tile_n=2**31), "tile_n"),
        (dict(vec="8"), "vec"),
        (dict(vec=None), "vec"),
        (dict(vec=False), "vec"),
        (dict(vec=8.0), "vec"),
        (dict(vec=-(2**31) - 1), "vec"),
        (dict(lds_pad="8"), "lds_pad"),
        (dict(lds_pad=None), "lds_pad"),
        (dict(lds_pad=True), "lds_pad"),
        (dict(dtype=b"f16"), "dtype"),
        (dict(dtype=16), "dtype"),
        (dict(dtype=None), "dtype"),
        (dict(name=5), "name"),
        (dict(name=b"x"), "name"),
        (dict(name="a\0b"), "name"),
    ],
)
def test_binding_rejects_a_wrong_type_with_a_type_error(fields, field):
    spec_fields = dataclasses.asdict(BatchedTranspose2DSpec()) | fields
    with pytest.raises(TypeError, match=field):
        native.batched_transpose_serialize_ir(spec_fields, _ARCH)


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(BatchedTranspose2DSpec())
    assert native.batched_transpose_serialize_ir({}, _ARCH) == expected
    spec = BatchedTranspose2DSpec(tile_m=32, tile_n=32)
    assert native.batched_transpose_serialize_ir(
        {"tile_m": 32, "tile_n": 32}, _ARCH
    ) == _python_serialized(spec)


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.batched_transpose_serialize_ir({"tile_m": 64, "extra": 1}, _ARCH)


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.batched_transpose_serialize_ir([("tile_m", 64)], _ARCH)


@pytest.mark.parametrize("length", [200, 255, 256, 1015, 5000])
def test_long_names_are_not_limited(length):
    """Python builds any name; so does the twin (no fixed-size name buffer)."""
    _both_directions(BatchedTranspose2DSpec(name="n" * length))


def test_verify_entry_matches_python_diagnostics():
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        expected = [str(d) for d in verify(build_batched_transpose2d(spec, arch))]
        got = native.batched_transpose_verify(
            batched_transpose2d_spec_to_dict(spec), arch
        )
        assert got == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lds_pad=-64),
        dict(lds_pad=-65),
        dict(lds_pad=-(10**5)),
        dict(lds_pad=-(2**31)),
        dict(tile_m=16, tile_n=16, vec=2, lds_pad=-16),
        dict(tile_m=32, tile_n=32, vec=4, lds_pad=-1000),
    ],
)
def test_non_positive_lds_staging_is_refused_not_lowered_differently(kwargs):
    """Python builds a kernel whose LDS pool is zero or negative; the C++
    lowerer cannot reproduce that text, so every cpp entry refuses it."""
    spec = BatchedTranspose2DSpec(**kwargs)
    build_batched_transpose2d(spec)  # Python builds it ...
    fields = batched_transpose2d_spec_to_dict(spec)
    for entry in (
        native.batched_transpose_serialize_ir,
        native.batched_transpose_lower_llvm,
        native.batched_transpose_verify,
    ):
        with pytest.raises(
            NotImplementedError, match="LDS staging size is not positive"
        ):
            entry(fields, _ARCH)
    for mode in ("cpp", "both"):
        with pytest.raises(NotImplementedError, match="lds_pad"):
            lower_batched_transpose2d(spec, backend=mode)
    # ... and the python backend still does.
    assert lower_batched_transpose2d(spec, backend="python").backend == "python"
