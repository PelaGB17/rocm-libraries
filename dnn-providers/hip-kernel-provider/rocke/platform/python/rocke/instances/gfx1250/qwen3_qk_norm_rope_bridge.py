# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the gfx1250 fused QK-norm + RoPE kernel.

:func:`lower_qwen3_qk_norm_rope` runs one :class:`Qwen3QkNormRopeSpec` through
``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``qwen3_qk_norm_rope.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.qwen3_qk_norm_rope_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_qwen3_qk_norm_rope.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays what the
translator reads.

Domain. The twin's spec is a C struct, so it holds fewer values than this
module's duck typing lets through: nothing checks ``block_size`` or ``eps``
beyond what the builder reads, and ``num_heads`` is only compared and printed,
so a bool, an integral float or (for ``block_size``) a numeric string builds in
Python. ``_native_domain_error`` names the fields the struct cannot hold. The
cpp route first replays the Python builder for such a spec: a spec Python
refuses gets Python's exact error, and one Python would build is refused with a
``TypeError`` (a result is never taken from the Python builder, and a spec the
twin cannot represent never builds silently).
"""

from __future__ import annotations

import struct
from typing import Tuple

from .qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
)

__all__ = [
    "lower_qwen3_qk_norm_rope",
    "qwen3_qk_norm_rope_spec_to_dict",
]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def qwen3_qk_norm_rope_spec_to_dict(spec: Qwen3QkNormRopeSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    return {
        "num_heads": spec.num_heads,
        "head_dim": spec.head_dim,
        "dtype": spec.dtype,
        "eps": spec.eps,
        "rope_layout": spec.rope_layout,
        "block_size": spec.block_size,
        "name": spec.name,
    }


def _eps_fits_binary32(v) -> bool:
    """True when Python's ``const_f32`` can pack ``v`` (a float, or an int the
    float conversion accepts, that does not round to infinity)."""
    try:
        struct.pack("f", float(v))
    except OverflowError:
        return False
    return True


def _native_domain_error(spec: Qwen3QkNormRopeSpec) -> "str | None":
    """The first field of ``spec`` the C struct cannot hold, as the refusal
    text; None when every field is in the twin's domain.

    Mirrors ``read_int`` / ``read_eps`` / ``read_str`` of the binding: an int
    field is an ``int`` that is not a ``bool`` and fits a C ``int``; ``eps`` is
    a ``float`` or an ``int`` that fits a binary32; ``dtype`` and
    ``rope_layout`` are ``str``; ``name`` is a ``str`` without a NUL, or None.
    """
    for key in ("num_heads", "head_dim", "block_size"):
        v = getattr(spec, key)
        if (
            not isinstance(v, int)
            or isinstance(v, bool)
            or not _INT32_MIN <= v <= _INT32_MAX
        ):
            return f"{key} must be an int that fits a 32-bit C int"
    if not isinstance(spec.eps, (float, int)) or not _eps_fits_binary32(spec.eps):
        return "eps must be a float or an int that fits a binary32"
    if not isinstance(spec.dtype, str):
        return "dtype must be a str"
    if not isinstance(spec.rope_layout, str):
        return "rope_layout must be a str"
    if spec.name is not None:
        if not isinstance(spec.name, str):
            return "name must be a str or None"
        if "\0" in spec.name:
            return "name must not contain a NUL"
    return None


def lower_qwen3_qk_norm_rope(
    spec: Qwen3QkNormRopeSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3QkNormRopeSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_qwen3_qk_norm_rope(spec, arch=arch)
        ll = lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return ll, serialize(k) if wi else ""

    def cpp(entry: str) -> str:
        why = _native_domain_error(spec)
        if why is not None:
            # Python's own verdict first: a spec it refuses is refused with its
            # exact error. One it builds is outside what the twin can hold.
            py_fn(False)
            raise TypeError(f"{why}: {spec!r}")
        engine = import_engine()
        return getattr(engine, f"qwen3_qk_norm_rope_{entry}")(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        )

    return lower_family(
        family="qwen3_qk_norm_rope",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
