# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting the three qwen3 kernels (gap G6): a generated C entry
refuses a NULL pointer argument (the spec, a required string, an out parameter,
a NULL string field of a spec that Python would see as None) with the failure
value its header comment documents, instead of dereferencing it. The real
qwen3_token_embedding module is translated; the runtime test compiles the
source with g++ and calls every entry with NULLs."""

from __future__ import annotations

import re

from entry_probe import (  # noqa: F401
    GOOD,
    HDR,
    _compile_run,
    _entry,
    _flat,
    bt,
    te,
)


def test_translates(te):
    assert "0 holes" in te[0], te[0]


def test_null_guard_runtime(te, tmp_path):
    run = _compile_run(
        te,
        tmp_path,
        GOOD
        + r"""
    char reason[128] = "";
    CHECK(!rocke_qwen3_token_embedding_spec_validate(nullptr, reason, sizeof reason));
    CHECK(reason[0] != '\0');
    CHECK(!rocke_qwen3_token_embedding_spec_validate(nullptr, nullptr, 0));
    rocke_qwen3_token_embedding_spec_t nd = good;
    nd.dtype = nullptr;  // Python's None: the validator's own refusal
    reason[0] = '\0';
    CHECK(!rocke_qwen3_token_embedding_spec_validate(&nd, reason, sizeof reason));
    CHECK(std::string(reason) == "dtype must be fp16/bf16");
    char out[128] = "keep";
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(nullptr, out, sizeof out) != ROCKE_OK);
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(&nd, out, sizeof out) != ROCKE_OK);
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(&good, nullptr, 0) != ROCKE_OK);
    int g[3] = {7, 7, 7};
    CHECK(!rocke_qwen3_token_embedding_grid(4, nullptr, g));
    CHECK(!rocke_qwen3_token_embedding_grid(4, &good, nullptr));
    // the grid never reads the dtype string, as Python's does not: a None dtype is fine there
    CHECK(g[0] == 7 && g[1] == 7 && g[2] == 7);
    CHECK(rocke_qwen3_token_embedding_grid(4, &nd, g));
    CHECK(g[0] == 4 && g[1] == 1 && g[2] == 1);
    CHECK(rocke_build_qwen3_token_embedding_new(nullptr, &good, "gfx1250") == nullptr);
    """,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_null_name_is_python_none_and_valid(te, tmp_path):
    run = _compile_run(
        te,
        tmp_path,
        GOOD
        + r"""
    good.name = nullptr;  // kernel_name_join drops a None prefix
    char reason[64];
    CHECK(rocke_qwen3_token_embedding_spec_validate(&good, reason, sizeof reason));
    char out[128] = "";
    CHECK(rocke_qwen3_token_embedding_spec_kernel_name(&good, out, sizeof out) == ROCKE_OK);
    CHECK(std::string(out) == "h2048_bf16_v8");
    """,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_kernel_entry_guards_the_spec_before_reading_it(te):
    e = _flat(_entry(te[1], "rocke_build_qwen3_token_embedding_new"))
    guard = e.index("spec == nullptr")
    assert guard < e.index("*spec"), e
    assert "NULL spec" in e, e


def test_header_documents_the_failure_values(te):
    h = _flat((te[2] / "rocke" / HDR).read_text())
    for name in ("grid", "spec_validate", "spec_kernel_name"):
        m = re.search(rf"/\* py: [^*]*\*/ [^;]*_{name}\(", h)
        assert m and "NULL" in m.group(0), (name, h)
