# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ROCKE_BACKEND routing of the gfx1250 token-embedding kernel.

:func:`lower_qwen3_token_embedding` runs one :class:`Qwen3TokenEmbeddingSpec`
through ``ROCKE_BACKEND`` (``python`` | ``cpp`` | ``both``, or an explicit
``backend=``, which wins over the environment) the way the other families do
(``rocke.core.backend.lower_family``):

* ``python`` builds and lowers with ``qwen3_token_embedding.py``;
* ``cpp`` builds and lowers with the C++ twin behind
  ``rocke_engine.qwen3_token_embedding_{lower_llvm,serialize_ir,verify}``
  (``platform/cpp/bindings/rocke_engine_qwen3_token_embedding.cpp``);
* ``both`` runs the two and raises ``BackendMismatch`` on any difference.

It lives beside the builder, not in it, so the builder module stays what the
translator reads.

Domain. The twin's spec is a C struct, so it holds fewer values than this
module's duck typing lets through: nothing checks ``hidden``, ``vec`` or
``block_size`` beyond what ``__post_init__`` reads, so a bool or an integral
float builds in Python. ``_native_domain_error`` names the fields the struct
cannot hold. The cpp route first replays the Python builder for such a spec:
a spec Python refuses gets Python's exact error, and one Python would build is
refused with a ``TypeError`` (a result is never taken from the Python builder,
and a spec the twin cannot represent never builds silently).
"""

from __future__ import annotations

from typing import Tuple

from .qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    build_qwen3_token_embedding,
)

__all__ = [
    "lower_qwen3_token_embedding",
    "qwen3_token_embedding_spec_to_dict",
]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def qwen3_token_embedding_spec_to_dict(spec: Qwen3TokenEmbeddingSpec) -> dict:
    """The field dict the C++ binding reads: every field, by name."""
    return {
        "hidden": spec.hidden,
        "dtype": spec.dtype,
        "vec": spec.vec,
        "block_size": spec.block_size,
        "name": spec.name,
    }


def _native_domain_error(spec: Qwen3TokenEmbeddingSpec) -> "str | None":
    """The first field of ``spec`` the C struct cannot hold, as the refusal
    text; None when every field is in the twin's domain.

    Mirrors ``read_int`` / ``read_str`` of the binding: an int field is an
    ``int`` that is not a ``bool`` and fits a C ``int``; ``dtype`` is a ``str``;
    ``name`` is a ``str`` or None."""
    for key in ("hidden", "vec", "block_size"):
        v = getattr(spec, key)
        if (
            not isinstance(v, int)
            or isinstance(v, bool)
            or not _INT32_MIN <= v <= _INT32_MAX
        ):
            return f"{key} must be an int that fits a 32-bit C int"
    if not isinstance(spec.dtype, str):
        return "dtype must be a str"
    if spec.name is not None and not isinstance(spec.name, str):
        return "name must be a str or None"
    return None


def lower_qwen3_token_embedding(
    spec: Qwen3TokenEmbeddingSpec,
    *,
    arch: str = "gfx1250",
    backend: "str | None" = None,
    want_ir: bool = False,
):
    """Lower a :class:`Qwen3TokenEmbeddingSpec` through ``ROCKE_BACKEND``
    (python | cpp | both); returns a ``GemmLowerResult`` (``backend``,
    ``llvm_text``, ``ir_text``)."""
    from ...core.backend import BACKEND_PYTHON, import_engine, lower_family, name_of

    def py_fn(wi: bool) -> Tuple[str, str]:
        from ...core.ir_serialize import serialize
        from ...core.lower_llvm import lower_kernel_to_llvm

        k = build_qwen3_token_embedding(spec, arch=arch)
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
        return getattr(engine, f"qwen3_token_embedding_{entry}")(
            qwen3_token_embedding_spec_to_dict(spec), arch
        )

    return lower_family(
        family="qwen3_token_embedding",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: cpp("lower_llvm"),
        cpp_ir_fn=lambda: cpp("serialize_ir"),
        spec_name=name_of(spec),
    )
