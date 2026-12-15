# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ conv builders get every field that shapes a kernel, or refuse.

``kernels.conv.engine_bridge`` turns a spec into the dict the
``rocke_library_engine`` builders read. A field the dict drops makes the C++
backend (the default) build another kernel under the spec's name, so:

* ``ImplicitGemmConvSpec.patch`` is forwarded, and the patch forward lowers
  byte-identically through both engines (its B load reads the filter rows
  through the runtime filter stride, so a filter whose rows are not packed is
  read as laid out);
* ``FwdFlexMfmaSpec``'s code-shaping knobs have no C++ form yet: they are
  forwarded and the binding refuses a spec that sets one.

The dict tests need no engine; the engine tests skip without
``rocke_library_engine``.
"""

from __future__ import annotations

import dataclasses

import pytest

from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_direct_fwd_flex_mfma import FwdFlexMfmaSpec
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec
from kernels.conv import engine_bridge as eb

_ARCH = "gfx950"


def _engine():
    from rocke.core import BackendError, import_engine

    try:
        return import_engine(eb.ENGINE_MODULE)
    except BackendError as e:
        pytest.skip(f"C++ engine not importable: {e}")


def _patch_spec(**kw) -> ImplicitGemmConvSpec:
    # A 4x4 stride-4 patch embedding folded to X == 1 (the parity emitter's
    # config 98).
    problem = ConvProblem(N=2, Hi=32, Wi=8, C=64, K=64, Y=4, X=1, sH=4, sW=1)
    base = dict(
        problem=problem,
        tile_m=32,
        tile_n=32,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        pipeline="mem",
        epilogue="cshuffle",
        patch=True,
    )
    base.update(kw)
    return ImplicitGemmConvSpec(**base)


def _flex_spec(**kw) -> FwdFlexMfmaSpec:
    problem = DirectConvProblem(
        N=2, H=20, W=24, groups=1, cpg=512, kpg=96, KH=3, KW=3, PAD=1, stride=2
    )
    return FwdFlexMfmaSpec(problem=problem, **kw)


# A non-default value of every knob of FWD_FLEX_MFMA_PYTHON_ONLY_KNOBS.
_FLEX_KNOB_VALUES = {
    "xcd": True,
    "kmaj": True,
    "c_tail": True,
    "bx": 128,
    "cs": 2,
    "wt": True,
    "ds": True,
    "h1": True,
    "zf": True,
    "k_tail": True,
    "flat": True,
    "xt8": True,
    "grp": True,
    "sw": True,
}


def test_the_implicit_gemm_dict_carries_patch():
    assert eb.conv_implicit_gemm_spec_to_dict(_patch_spec())["patch"] is True
    assert (
        eb.conv_implicit_gemm_spec_to_dict(_patch_spec(patch=False))["patch"] is False
    )


def test_the_flex_dict_carries_every_knob():
    fields = {f.name for f in dataclasses.fields(FwdFlexMfmaSpec)}
    knobs = fields - {"problem", "bk", "split_c", "name", "wave_size"}
    assert knobs == set(eb.FWD_FLEX_MFMA_PYTHON_ONLY_KNOBS) == set(_FLEX_KNOB_VALUES)
    d = eb.conv_direct_fwd_flex_mfma_spec_to_dict(_flex_spec())
    default = FwdFlexMfmaSpec(problem=_flex_spec().problem)
    for knob in eb.FWD_FLEX_MFMA_PYTHON_ONLY_KNOBS:
        assert d[knob] == int(getattr(default, knob)), knob


def test_the_patch_forward_lowers_alike_through_both_engines():
    _engine()
    spec = _patch_spec()
    py = eb.lower_conv_implicit_gemm(spec, arch=_ARCH, backend="python").llvm_text
    cpp = eb.lower_conv_implicit_gemm(spec, arch=_ARCH, backend="cpp").llvm_text
    assert cpp == py
    # The B load reads the runtime filter row stride (a patch spec read
    # without it would ignore a non-packed filter's rows).
    plain = _patch_spec(patch=False)
    assert (
        cpp != eb.lower_conv_implicit_gemm(plain, arch=_ARCH, backend="cpp").llvm_text
    )
    assert any(
        "p_B_stride_y" in line
        for line in py.splitlines()
        if not line.startswith("define")
    )


@pytest.mark.parametrize("knob", sorted(_FLEX_KNOB_VALUES))
def test_the_cpp_flex_builder_refuses_a_knob_it_cannot_build(knob):
    eng = _engine()
    d = eb.conv_direct_fwd_flex_mfma_spec_to_dict(_flex_spec())
    d[knob] = int(_FLEX_KNOB_VALUES[knob])
    with pytest.raises(
        ValueError, match=rf"FwdFlexMfmaSpec\.{knob}=.*backend=\"python\""
    ):
        eng.conv_direct_fwd_flex_mfma_lower_llvm(d, arch=_ARCH)
    with pytest.raises(ValueError, match=rf"FwdFlexMfmaSpec\.{knob}="):
        eng.conv_direct_fwd_flex_mfma_serialize_ir(d, arch=_ARCH)


def test_the_cpp_flex_builder_takes_the_default_knobs():
    eng = _engine()
    d = eb.conv_direct_fwd_flex_mfma_spec_to_dict(_flex_spec())
    assert eng.conv_direct_fwd_flex_mfma_lower_llvm(d, arch=_ARCH)
