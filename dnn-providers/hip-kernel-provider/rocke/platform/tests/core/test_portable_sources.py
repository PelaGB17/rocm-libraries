# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The engine sources the MSVC build compiles use no GCC/Clang builtin.

``__builtin_add_overflow`` and its kin do not exist in MSVC; the checked
arithmetic the lowerer and the gfx1250 twins need is in
``rocke/checked_arith.h`` (plain C++, tested in ``test_lds_pool_64bit.cpp``).
The HIP lowerer's sources are exempt: their ``__builtin_`` is text the lowerer
writes for the device compiler, not code the host compiler sees.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_CPP = Path(__file__).resolve().parents[2] / "cpp"

_FILES = [
    "core/lower_llvm/core.cpp",
    "instances/gfx1250/rocke_py.hpp",
    "instances/common/rocke_py.hpp",
    "instances/common/rocke_py_adapters.hpp",
    "instances/gfx1250/rocke_py_adapters.hpp",
    "instances/gfx1250/qwen3_qk_norm_rope.cpp",
    "instances/gfx1250/qwen3_sampler.cpp",
    "instances/gfx1250/qwen3_token_embedding.cpp",
    "bindings/rocke_engine_qwen3_qk_norm_rope.cpp",
    "bindings/rocke_engine_qwen3_sampler.cpp",
    "bindings/rocke_engine_qwen3_token_embedding.cpp",
    "bindings/rocke_engine_batched_transpose.cpp",
    "bindings/rocke_engine_transpose_bc.cpp",
    "bindings/transpose_binding_glue.hpp",
    "instances/common/batched_transpose.cpp",
    "instances/common/transpose_bc.cpp",
    "instances/common/batched_contraction.cpp",
    "instances/common/gemm_spec.cpp",
    "helpers/spec.cpp",
    "bindings/rocke_engine_batched_contraction.cpp",
]

_BUILTIN = re.compile(r"__builtin_\w+|__int128|_BitInt")


def _code(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


@pytest.mark.parametrize("rel", _FILES)
def test_no_compiler_builtin(rel):
    path = _CPP / rel
    assert path.exists(), f"{rel} is gone: update the list"
    hits = _BUILTIN.findall(_code(path.read_text(encoding="utf-8")))
    assert not hits, f"{rel} uses {sorted(set(hits))}: use rocke/checked_arith.h"
