# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Launch helpers the conv AOT packaging adapters share
(:mod:`builders.common.convolution_backward_data`,
:mod:`builders.common.convolution_backward_filter`): the bounds a plan's
launch must fit, the by-value kernargs of a ``ConvArgs`` step, and the FNV-1a
digest a native pack compares its plan against. Host arithmetic only.
"""

from __future__ import annotations

from collections.abc import Iterable

from kernels.common.launch_limits import HIP_GRID_YZ_MAX

__all__ = [
    "INT32_MAX",
    "MAX_BLOCK_THREADS",
    "MAX_DISPATCH_ITEMS",
    "fits_i32",
    "fnv1a64",
    "grid_reason",
    "launch_values",
]

INT32_MAX = (1 << 31) - 1
MAX_BLOCK_THREADS = 1024
#: gridDim.x * blockDim.x of one dispatch (HSA's 32-bit grid size).
MAX_DISPATCH_ITEMS = (1 << 32) - 1

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1

#: Kernargs a plan binds as buffers rather than passing by value: the dgrad
#: record table and the two-stage wgrad scratch.
_BOUND_POINTERS = ("sub_gemm_buf", "ws_ptr")


def fits_i32(values: Iterable[int]) -> bool:
    """Whether every value fits the signed 32-bit kernel ABI."""
    return all(-INT32_MAX - 1 <= v <= INT32_MAX for v in values)


def launch_values(conv_args, bytes_: tuple[int, int, int], **extra) -> tuple:
    """``ConvArgs.to_launch_values`` past the operands and their sizes, as
    ``(name, value)`` pairs in ABI order -- the by-value ones: the record-table
    pointer and a two-stage launch's ``ws_ptr`` are left out (the plan binds
    them as buffers)."""
    values = conv_args.to_launch_values(0, 0, 0, *bytes_, **extra)
    names = [name for name, _ in conv_args.arg_names(two_stage="ws_ptr" in extra)]
    return tuple(
        (name, values[name]) for name in names[6:] if name not in _BOUND_POINTERS
    )


def grid_reason(grid, block: int, x_cap: int, *, max_items: int | None = None) -> str:
    """Why a ``grid`` of ``block``-thread workgroups cannot launch, or ``""``.

    ``x_cap`` bounds grid x; ``max_items``, when given, also bounds
    ``grid x * block``; y and z are held to :data:`HIP_GRID_YZ_MAX`."""
    if not 1 <= block <= MAX_BLOCK_THREADS:
        return f"block of {block} threads exceeds {MAX_BLOCK_THREADS}"
    if min(grid) < 1:
        return f"empty grid {grid}"
    if grid[0] > x_cap or (max_items is not None and grid[0] * block > max_items):
        return f"grid x = {grid[0]} exceeds {x_cap}"
    for axis, extent in zip("yz", grid[1:]):
        if extent > HIP_GRID_YZ_MAX:
            return f"grid {axis} = {extent} exceeds {HIP_GRID_YZ_MAX}"
    return ""


def fnv1a64(values: Iterable[int]) -> int:
    """FNV-1a 64 over ``values``, each as 8 little-endian bytes (two's
    complement)."""
    h = _FNV_OFFSET
    for value in values:
        for byte in (value & _U64).to_bytes(8, "little"):
            h = ((h ^ byte) * _FNV_PRIME) & _U64
    return h
