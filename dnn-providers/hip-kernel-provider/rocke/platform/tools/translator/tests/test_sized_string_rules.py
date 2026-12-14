# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting the three qwen3 kernels (gap G8): a generated entry that
returns a string through a C twin (`kernel_name` via `kernel_name_join`) sizes
its storage from its inputs, never a fixed 1024-byte scratch: a name of 100000
characters builds, and a caller buffer that is too small is a refusal, not a cut
name."""

from __future__ import annotations

from entry_probe import GOOD, _compile_run, te  # noqa: F401


def test_string_result_is_not_a_fixed_scratch(te):
    assert "[1024]" not in te[1], te[1]


def test_long_kernel_name_runtime(te, tmp_path):
    run = _compile_run(
        te,
        tmp_path,
        GOOD
        + r"""
    std::string name(100000, 'n');
    good.name = name.c_str();
    std::vector<char> out(name.size() + 64, '\0');
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(&good, out.data(), out.size()) == ROCKE_OK);
    CHECK(std::string(out.data()) == name + "_h2048_bf16_v8");
    // too small a caller buffer is a refusal, never a cut name
    std::vector<char> small(1024, 'x');
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(&good, small.data(), small.size())
          != ROCKE_OK);
    CHECK(small[0] == '\0');
    """,
    )
    assert run.returncode == 0, run.stdout + run.stderr
