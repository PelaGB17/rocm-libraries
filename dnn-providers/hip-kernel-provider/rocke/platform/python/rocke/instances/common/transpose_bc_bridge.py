# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the no-LDS in-register transpose kernel.

:func:`lower_transpose_bc` runs one :class:`TransposeBcSpec` through
``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``transpose_bc.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.transpose_bc_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_transpose_bc.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays what the
translator reads.

Domain. The twin's spec is a C struct, so it holds fewer values than this
module's duck typing lets through: nothing checks the spec at construction and
``is_valid_spec`` only tests membership and arithmetic, so a bool or an integral
float builds in Python. ``_native_domain_error`` names the fields the struct
cannot hold. The cpp route first replays the Python builder for such a spec: a
spec Python refuses gets Python's exact error, and one Python would build is
refused with a ``TypeError`` (a result is never taken from the Python builder,
and a spec the twin cannot represent never builds silently).

``use_buffer_io`` is the one field read only for its truth value, so any object
is in the domain and the binding reads its truth value.
"""

from __future__ import annotations

from typing import Tuple

from .transpose_bc import TransposeBcSpec, build_transpose_bc

__all__ = [
    "lower_transpose_bc",
    "transpose_bc_spec_to_dict",
]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def transpose_bc_spec_to_dict(spec: TransposeBcSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    return {
        "tile_m": spec.tile_m,
        "tile_n": spec.tile_n,
        "vec": spec.vec,
        "dtype": spec.dtype,
        "use_buffer_io": spec.use_buffer_io,
        "name": spec.name,
    }


def _carriable(text: str) -> bool:
    """Whether a C string can carry ``text``: no NUL, and a UTF-8 form."""
    if "\0" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _native_domain_error(spec: TransposeBcSpec, arch: object) -> "str | None":
    """The first field of ``spec`` (or ``arch``) the C struct cannot hold, as
    the refusal text; None when every field is in the twin's domain.

    Mirrors ``read_int`` / ``read_str`` of the binding: an int field is an
    ``int`` that is not a ``bool`` and fits a C ``int``; ``dtype`` and ``arch``
    are a ``str`` (one a C string cannot carry equals no dtype name or arch, and
    the binding refuses it with Python's own text); ``name`` is a ``str`` a C
    string can carry, or None."""
    for key in ("tile_m", "tile_n", "vec"):
        v = getattr(spec, key)
        if (
            not isinstance(v, int)
            or isinstance(v, bool)
            or not _INT32_MIN <= v <= _INT32_MAX
        ):
            return f"{key} must be an int that fits a 32-bit C int"
    if not isinstance(spec.dtype, str):
        return "dtype must be a str"
    if spec.name is not None:
        if not isinstance(spec.name, str):
            return "name must be a str or None"
        if not _carriable(spec.name):
            return "name must be a str without an embedded NUL that has a UTF-8 form"
    if not isinstance(arch, str):
        return "arch must be a str"
    return None


def lower_transpose_bc(
    spec: TransposeBcSpec,
    *,
    arch: str = "gfx950",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`TransposeBcSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_transpose_bc(spec, arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        why = _native_domain_error(spec, arch)
        if why is not None:
            # Python's own verdict first: a spec it refuses is refused with its
            # exact error. One it builds is outside what the twin can hold.
            py_fn(False)
            raise TypeError(f"{why}: {spec!r}")
        engine = import_engine()
        return getattr(engine, f"transpose_bc_{entry}")(
            transpose_bc_spec_to_dict(spec), arch
        )

    return lower_family(
        family="transpose_bc",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
