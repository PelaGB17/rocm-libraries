# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting the three qwen3 kernels (gap G11): a module with an
`_require_supported(arch) -> (bool, str)` validator gets a generated
`<kernel>_arch_supported(arch, reason, reason_cap)` entry that writes the whole
reason into a caller-sized buffer (the builder's error record is a fixed 256-byte
field and would cut the 289-character unknown-arch text). A module without such
a validator gets none."""

from __future__ import annotations

import re

from entry_probe import HDR, _compile_run, _flat, bt, te  # noqa: F401


def test_arch_supported_is_declared(te):
    h = _flat((te[2] / "rocke" / HDR).read_text())
    assert re.search(
        r"bool rocke_qwen3_token_embedding_arch_supported\( ?const char\* arch, "
        r"char\* reason, size_t reason_cap\);",
        h,
    ), h
    assert re.search(r"^translated +_require_supported$", te[0], re.M), te[0]


def test_no_arch_supported_without_a_validator(bt):
    h = (bt[2] / "rocke" / "instance_batched_transpose.h").read_text()
    assert "arch_supported" not in h, h
    assert "arch_supported" not in bt[1]


def test_arch_supported_runtime(te, tmp_path):
    run = _compile_run(
        te,
        tmp_path,
        r"""
    char reason[64] = "";
    CHECK(rocke_qwen3_token_embedding_arch_supported("gfx1250", reason, sizeof reason));
    CHECK(rocke_qwen3_token_embedding_arch_supported(nullptr, reason, sizeof reason));
    CHECK(rocke_qwen3_token_embedding_arch_supported("gfx1250", nullptr, 0));
    char small[16] = "";
    CHECK(!rocke_qwen3_token_embedding_arch_supported("gfx0", reason, sizeof reason));
    CHECK(std::string(reason).find("gfx0") != std::string::npos);
    CHECK(!rocke_qwen3_token_embedding_arch_supported("gfx0", small, sizeof small));
    CHECK(std::strlen(small) == sizeof small - 1);  // cut, terminated
    // the whole text arrives in a caller-sized buffer, however long the arch
    std::string arch(100000, 'x');
    std::vector<char> big(arch.size() * 4 + 8192, '\0');
    CHECK(!rocke_qwen3_token_embedding_arch_supported(arch.c_str(), big.data(), big.size()));
    CHECK(std::string(big.data()).find(arch) != std::string::npos);
    """,
    )
    assert run.returncode == 0, run.stdout + run.stderr
