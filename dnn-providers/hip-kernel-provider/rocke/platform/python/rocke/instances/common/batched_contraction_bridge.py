# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the batched N-D contraction kernel.

:func:`lower_batched_contraction`, :func:`batched_contraction_kernel_name`,
:func:`batched_contraction_is_valid` and :func:`batched_contraction_grid_routed`
run one :class:`BatchedContractionSpec` through ``ROCKE_BACKEND`` (``python`` |
``cpp`` | ``both``, or an explicit ``backend=``, which wins over the
environment) the way the other families do (``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``batched_contraction.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.batched_contraction_*``
  (``platform/cpp/bindings/rocke_engine_batched_contraction.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays what the
translator reads.

Domain. The specs are plain dataclasses and nothing validates them at
construction, so Python builds specs the C struct cannot hold as they are: a
bool or a float where an int is meant, a truthy int for a flag, a non-str
pipeline, a name that is any object (it is only formatted), a batch shape that
is any iterable of numbers. The bridge keeps what Python does:

* a spec whose every field is in the twin's strict domain (an int that is not a
  bool and fits a C int, a bool for each flag, a str a C string can carry, a
  list or tuple of such ints for the batch shape) goes to the engine as it is,
  and the twin's own validator and builder decide;
* any other spec first goes through Python's own checks, in Python's order, by
  running the Python builder (or validator, name, grid): whatever it raises is
  raised, unchanged. A spec Python accepts is then carried to the twin as the
  values the Python objects stand for (``int(v)``, ``bool(v)``, ``str(v)``,
  ``format(name)``), and that carrying is PROVEN for the very spec at hand: the
  Python builder is run again on the carried spec and the two serialized IRs
  (the names, the validity verdicts, the grids) must be equal. If they are not,
  the value is one the C struct cannot carry without changing what Python
  emits, and it is a ``NotImplementedError``; never a quiet narrowing;
* a value outside a C int, a str with a NUL or a lone surrogate, and a type this
  module does not know how to read are the other ``NotImplementedError``s.

An arch is strict when it is a plain str (its ``repr`` is the string in single
quotes); any other arch takes its refusal from Python, which raises the
unknown-target error with the text only Python's ``repr`` gives.
"""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from typing import Any, Callable, Dict, Optional, Tuple

from .batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    is_valid_spec,
)
from .gemm_universal import TileSpec, TraitSpec

__all__ = [
    "batched_contraction_grid_routed",
    "batched_contraction_is_valid",
    "batched_contraction_kernel_name",
    "batched_contraction_native_args",
    "batched_contraction_spec_to_dict",
    "lower_batched_contraction",
]

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

_TILE_INT_FIELDS = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_k",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
)
_TRAIT_STR_FIELDS = ("pipeline", "scheduler", "epilogue")
_TRAIT_BOOL_FIELDS = (
    "pad_m",
    "pad_n",
    "pad_k",
    "persistent",
    "chiplet_swizzle",
    "preshuffle_b",
    "direct_to_lds",
    "dtl_prefetch",
    "active_tile_skip",
    "tdm",
    "lds_swizzle",
    "cshuffle_no_alias",
    "split_barrier",
    "tdm_alternate_issuers",
    "tdm_early_refill",
)
_TRAIT_INT_FIELDS = (
    "chiplet_wgm",
    "chiplet_num_xcds",
    "chiplet_chunk_size",
    "dtl_cache_a",
    "dtl_cache_b",
    "lds_k_pad",
    "tdm_depth",
    "split_k",
)
_TRAIT_OPT_INT_FIELDS = ("waves_per_eu", "ab_load_elem_bytes")
_TRAIT_OPT_BOOL_FIELDS = ("emit_sched_hints",)


# ------------------------------------------------------------ strict domain


def carriable(text: str) -> bool:
    """Whether a C string can carry ``text``: no NUL, and a UTF-8 form."""
    if "\0" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def is_c_int(v: object) -> bool:
    """An ``int`` (subclass included) that is not a ``bool``, fits a C int and
    formats as its value (a subclass that formats differently changes the
    kernel name)."""
    return (
        isinstance(v, int)
        and not isinstance(v, bool)
        and INT32_MIN <= v <= INT32_MAX
        and format(v, "") == int.__repr__(v)
    )


def _plain_str(v: object) -> bool:
    """A str a C string carries whose formatting is its own text."""
    return (
        isinstance(v, str)
        and carriable(v)
        and format(v, "") == str.__str__(v)
        and repr(v) == str.__repr__(v)
    )


def _plain_arch(v: object) -> bool:
    """A plain str whose ``repr`` is the string in single quotes, so a refusal
    that quotes it needs no escaping."""
    return _plain_str(v) and repr(v) == "'" + str.__str__(v) + "'"


def _is_exact_bool(v: object) -> bool:
    return isinstance(v, bool)


def _tile_is_strict(tile: object) -> bool:
    return type(tile) is TileSpec and all(
        is_c_int(getattr(tile, k)) for k in _TILE_INT_FIELDS
    )


def _trait_is_strict(trait: object) -> bool:
    if type(trait) is not TraitSpec:
        return False
    if not all(_plain_str(getattr(trait, k)) for k in _TRAIT_STR_FIELDS):
        return False
    if not all(_is_exact_bool(getattr(trait, k)) for k in _TRAIT_BOOL_FIELDS):
        return False
    if not all(is_c_int(getattr(trait, k)) for k in _TRAIT_INT_FIELDS):
        return False
    for k in _TRAIT_OPT_INT_FIELDS:
        v = getattr(trait, k)
        if v is not None and not is_c_int(v):
            return False
    for k in _TRAIT_OPT_BOOL_FIELDS:
        v = getattr(trait, k)
        if v is not None and not _is_exact_bool(v):
            return False
    return True


def _strict(spec: object, arch: object) -> bool:
    """Whether every field is in the twin's strict domain."""
    if type(spec) is not BatchedContractionSpec:
        return False
    if not _plain_arch(arch):
        return False
    if not (_tile_is_strict(spec.tile) and _trait_is_strict(spec.trait)):
        return False
    if not (is_c_int(spec.wave_size) and is_c_int(spec.block_size)):
        return False
    if not _plain_str(spec.name):
        return False
    shape = spec.batch_shape
    return type(shape) in (tuple, list) and all(is_c_int(d) for d in shape)


def batched_contraction_spec_to_dict(spec: BatchedContractionSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    tile = {k: getattr(spec.tile, k) for k in _TILE_INT_FIELDS}
    trait = {
        k: getattr(spec.trait, k)
        for k in (
            _TRAIT_STR_FIELDS
            + _TRAIT_BOOL_FIELDS
            + _TRAIT_INT_FIELDS
            + _TRAIT_OPT_INT_FIELDS
            + _TRAIT_OPT_BOOL_FIELDS
        )
    }
    return {
        "tile": tile,
        "batch_shape": list(spec.batch_shape),
        "trait": trait,
        "wave_size": spec.wave_size,
        "block_size": spec.block_size,
        "name": spec.name,
    }


# ------------------------------------------------------------- carrying


def _not_carried(what: str, value: object, why: str) -> NotImplementedError:
    return NotImplementedError(
        f"{what}={value!r} ({type(value).__name__}) is accepted by the Python "
        f"builder, but the C++ engine cannot carry it: {why}; use the python backend"
    )


def _to_c_int(what: str, v: object) -> int:
    if not isinstance(v, (bool, int, Real, Decimal)):
        raise _not_carried(what, v, "the engine reads only a real number there")
    try:
        n = int(v)
    except (OverflowError, ValueError):
        raise _not_carried(what, v, "it has no integer value") from None
    if not INT32_MIN <= n <= INT32_MAX:
        raise _not_carried(what, v, "its integer value is outside a C int")
    return n


def _to_c_bool(v: object) -> bool:
    return bool(v)


def _to_c_str(what: str, v: object) -> str:
    text = v if isinstance(v, str) else format(v, "")
    if not isinstance(text, str) or not carriable(text):
        raise _not_carried(what, v, "its text is not a C string (a NUL or no UTF-8 form)")
    return str.__str__(text) if isinstance(text, str) else text


def _carried_spec(spec: BatchedContractionSpec) -> BatchedContractionSpec:
    """The strict spec the Python objects of ``spec`` stand for."""
    tile = TileSpec(
        **{k: _to_c_int(f"tile.{k}", getattr(spec.tile, k)) for k in _TILE_INT_FIELDS}
    )
    t: Dict[str, Any] = {}
    for k in _TRAIT_STR_FIELDS:
        t[k] = _to_c_str(f"trait.{k}", getattr(spec.trait, k))
    for k in _TRAIT_BOOL_FIELDS:
        t[k] = _to_c_bool(getattr(spec.trait, k))
    for k in _TRAIT_INT_FIELDS:
        t[k] = _to_c_int(f"trait.{k}", getattr(spec.trait, k))
    for k in _TRAIT_OPT_INT_FIELDS:
        v = getattr(spec.trait, k)
        t[k] = None if v is None else _to_c_int(f"trait.{k}", v)
    for k in _TRAIT_OPT_BOOL_FIELDS:
        v = getattr(spec.trait, k)
        t[k] = None if v is None else _to_c_bool(v)
    shape = tuple(_to_c_int(f"batch_shape[{i}]", d) for i, d in enumerate(spec.batch_shape))
    return BatchedContractionSpec(
        tile=tile,
        batch_shape=shape,
        trait=TraitSpec(**t),
        wave_size=_to_c_int("wave_size", spec.wave_size),
        block_size=_to_c_int("block_size", spec.block_size),
        name=_to_c_str("name", spec.name),
    )


def _carried_arch(arch: object) -> str:
    """The arch Python resolved a known target from, as the plain str the
    engine reads. A non-plain arch never reaches here: Python refuses it."""
    if not isinstance(arch, str) or not _plain_arch(arch):
        raise _not_carried("arch", arch, "the engine reads only a plain str there")
    return str.__str__(arch)


def batched_contraction_native_args(
    spec: BatchedContractionSpec,
    arch: object,
    *,
    want_ll: bool = False,
) -> Tuple[dict, object]:
    """``(spec dict, arch)`` for the ``rocke_engine.batched_contraction_*``
    build entries, such that the engine's outcome is Python's.

    A spec outside the strict domain is first run through the Python builder:
    whatever Python raises for it is raised here, in Python's order (also
    whatever Python's serializer raises for the kernel it built, and with
    ``want_ll`` whatever Python's lowerer raises). A spec Python builds is
    carried as the plain values it stands for, once the Python builder has
    proven that the carried spec gives the same serialized IR
    (``NotImplementedError`` otherwise, and for a value a C int / C string
    cannot carry)."""
    if _strict(spec, arch):
        return batched_contraction_spec_to_dict(spec), arch
    from ...core.backend import BACKEND_PYTHON
    from ...core.ir_serialize import serialize
    from ...core.lower_llvm import lower_kernel_to_llvm

    kernel = build_batched_contraction(spec, arch)  # Python's own checks
    ir_of_spec = serialize(kernel)  # raises what Python's serializer raises
    if want_ll:
        lower_kernel_to_llvm(kernel, arch=arch, backend=BACKEND_PYTHON)
    carried_arch = _carried_arch(arch)
    carried = _carried_spec(spec)
    if serialize(build_batched_contraction(carried, carried_arch)) != ir_of_spec:
        raise NotImplementedError(
            "the kernel of this spec differs once its fields are carried as plain "
            "ints, bools and strs (it holds values that only Python's own objects "
            "express, e.g. a float or bool dimension that is part of the kernel "
            "name); the C++ engine cannot carry them; use the python backend"
        )
    return batched_contraction_spec_to_dict(carried), carried_arch


def lower_batched_contraction(
    spec: BatchedContractionSpec,
    *,
    arch: str = "gfx950",
    backend: Optional[str] = None,
    want_ir: bool = False,
):
    """Lower a :class:`BatchedContractionSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_batched_contraction(spec, arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        args = batched_contraction_native_args(
            spec, arch, want_ll=entry == "lower_llvm"
        )
        engine = import_engine()
        return getattr(engine, f"batched_contraction_{entry}")(*args)

    return lower_family(
        family="batched_contraction",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )


# ------------------------------------------- the host-side entries, routed


def _routed(
    what: str,
    backend: Optional[str],
    py_fn: Callable[[], Any],
    cpp_fn: Callable[[], Any],
    spec_name: str,
    arch: object,
):
    """The python / cpp / both driver of an entry that returns a value."""
    from ...core.backend import (
        BACKEND_BOTH,
        BACKEND_CPP,
        BackendMismatch,
        resolve_backend,
    )

    chosen = resolve_backend(backend)
    if chosen == BACKEND_CPP:
        return cpp_fn()
    py = py_fn()
    if chosen != BACKEND_BOTH:
        return py
    cpp = cpp_fn()
    if repr(py) != repr(cpp):
        raise BackendMismatch(
            f"python vs cpp engine disagree for batched_contraction {what} "
            f"'{spec_name}' on {arch}: python {py!r} vs cpp {cpp!r}"
        )
    return py


def _carry_value(spec, arch, py_value, python_value: Callable[[object], object], what):
    """The carried (dict, arch) of a spec outside the strict domain, with the
    proof that ``python_value`` is unchanged (``py_value`` is its result for
    ``spec``, already computed: Python raised otherwise)."""
    carried = _carried_spec(spec)
    carried_arch = _carried_arch(arch)
    if repr(python_value(carried)) != repr(py_value):
        raise NotImplementedError(
            f"the {what} of this spec differs once its fields are carried as plain "
            "ints, bools and strs (it holds values that only Python's own objects "
            "express); the C++ engine cannot carry them; use the python backend"
        )
    return batched_contraction_spec_to_dict(carried), carried_arch


def batched_contraction_is_valid(
    spec: BatchedContractionSpec,
    arch: str = "gfx950",
    *,
    backend: Optional[str] = None,
) -> Tuple[bool, str]:
    """``is_valid_spec(spec, arch)`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp() -> Tuple[bool, str]:
        if not _plain_arch(arch):
            # The refusal of an arch quotes it with Python's repr (the unknown
            # target error, nested in the reason): only Python's own text is it.
            return is_valid_spec(spec, arch)
        if _strict(spec, arch):
            args: Tuple[dict, object] = (batched_contraction_spec_to_dict(spec), arch)
        else:
            args = _carry_value(
                spec,
                arch,
                is_valid_spec(spec, arch),
                lambda s: is_valid_spec(s, _carried_arch(arch)),
                "validity verdict",
            )
        ok, why = import_engine().batched_contraction_is_valid(*args)
        return bool(ok), why

    return _routed(
        "is_valid_spec",
        backend,
        lambda: is_valid_spec(spec, arch),
        cpp,
        name_of(spec),
        arch,
    )


def batched_contraction_kernel_name(
    spec: BatchedContractionSpec, *, backend: Optional[str] = None
) -> str:
    """``BatchedContractionSpec.kernel_name()`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp() -> str:
        if _strict_no_arch(spec):
            d = batched_contraction_spec_to_dict(spec)
        else:
            d, _ = _carry_value(
                spec,
                "gfx950",
                spec.kernel_name(),
                lambda s: s.kernel_name(),
                "kernel name",
            )
        return import_engine().batched_contraction_kernel_name(d)

    return _routed("kernel_name", backend, spec.kernel_name, cpp, name_of(spec), "-")


def _strict_no_arch(spec: object) -> bool:
    return _strict(spec, "gfx950")


def batched_contraction_grid_routed(
    spec: BatchedContractionSpec,
    m: int,
    n: int,
    *,
    backend: Optional[str] = None,
):
    """``batched_contraction_grid(spec, m, n)`` through ``ROCKE_BACKEND``."""
    from ...core.backend import import_engine, name_of

    def cpp():
        if _strict_no_arch(spec) and is_c_int(m) and is_c_int(n):
            d = batched_contraction_spec_to_dict(spec)
            mm, nn = m, n
        else:
            py = batched_contraction_grid(spec, m, n)
            mm = _to_c_int("m", m)
            nn = _to_c_int("n", n)
            d, _ = _carry_value(
                spec,
                "gfx950",
                py,
                lambda s: batched_contraction_grid(s, mm, nn),
                "launch grid",
            )
        return tuple(import_engine().batched_contraction_grid(d, mm, nn))

    return _routed(
        "grid",
        backend,
        lambda: batched_contraction_grid(spec, m, n),
        cpp,
        name_of(spec),
        "-",
    )
