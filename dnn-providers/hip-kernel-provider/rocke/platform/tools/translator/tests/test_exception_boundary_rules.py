# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting the three qwen3 kernels (gap G7): a Python exception the
C++ raises inside a generated entry (ZeroDivisionError from `//` by zero, an int
that does not fit the C `int` of an out parameter) never crosses the C boundary:
the entry returns its documented failure value and writes nothing. The real
qwen3_token_embedding grid (`hidden // vec`, `... // block_size`) is the probe."""

from __future__ import annotations

from entry_probe import GOOD, _compile_run, te  # noqa: F401


def test_grid_exception_boundary_runtime(te, tmp_path):
    run = _compile_run(
        te,
        tmp_path,
        GOOD
        + r"""
    int g[3] = {-1, -1, -1};
    CHECK(rocke_qwen3_token_embedding_grid(100, &good, g));
    CHECK(g[0] == 100 && g[1] == 1 && g[2] == 1);
    // ZeroDivisionError from `//` by a zero vec / zero block size: refused
    int u[3] = {-1, -1, -1};
    rocke_qwen3_token_embedding_spec_t z = good;
    z.vec = 0;
    CHECK(!rocke_qwen3_token_embedding_grid(100, &z, u));
    z = good;
    z.block_size = 0;
    CHECK(!rocke_qwen3_token_embedding_grid(100, &z, u));
    // a component past the C int: refused, out untouched (Python ints do not wrap)
    z = good;
    z.vec = 1;
    z.block_size = 1;
    CHECK(!rocke_qwen3_token_embedding_grid(INT_MAX, &z, u));
    CHECK(u[0] == -1 && u[1] == -1 && u[2] == -1);
    """,
    )
    assert run.returncode == 0, run.stdout + run.stderr
