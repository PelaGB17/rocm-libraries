# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting qwen3_sampler (gap G9): Python ints do not wrap, so
arithmetic over a C `int` field and a literal (`block_size - 1`) is formed in 64
bits, as the arithmetic of two C `int`s already is. In C `int` the validator's
`block_size & (block_size - 1)` overflows at INT_MIN, where Python's result is
nonzero (INT_MIN is not a power of two)."""

from __future__ import annotations

import re

import pytest

from entry_probe import _compile_run, _translate


@pytest.fixture(scope="module")
def sampler(tmp_path_factory, clang_format):
    return _translate(tmp_path_factory.mktemp("sampler"), "qwen3_sampler", "gfx1250")


def test_int_minus_literal_is_formed_in_64_bits(sampler):
    cpp = re.sub(r"\s+", " ", sampler[1])
    assert "(int64_t)self->block_size - 1" in cpp, cpp


def test_validator_at_int_min_runtime(sampler, tmp_path):
    run = _compile_run(
        sampler,
        tmp_path,
        r"""
    rocke_qwen3_sampler_spec_t s = rocke_qwen3_sampler_spec_default();
    char reason[128] = "";
    CHECK(rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason));
    s.block_size = INT_MIN;  // Python: -2**31 & (-2**31 - 1) != 0, not a power of two
    CHECK(!rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason));
    CHECK(std::string(reason) == "block_size must be a power of two");
    s.block_size = 1 << 30;
    CHECK(rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason));
    """,
        hdr="instance_qwen3_sampler.h",
    )
    assert run.returncode == 0, run.stdout + run.stderr
