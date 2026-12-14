# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared by the tests of the generated-entry rules (NULL guards, exception
boundary, sized strings, `_arch_supported`, int width): translate a real
platform-instance module with its own annotations (no recorded types), compile
the generated source with g++ against stubs of the C helpers it calls, and run a
driver on it."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys

import pytest

from trtest import ROCKE, TR, platform_probe, strip_holes

PKG = "qwen3_token_embedding"
HDR = "instance_qwen3_token_embedding.h"


def _run(env, abi, package, out=None):
    run = None
    for args in (
        ["tr.abi", package, "--header", str(abi)],
        ["tr.translate", package, "--abi", str(abi)]
        + (["--out", str(out)] if out else ["--analyze"]),
    ):
        run = subprocess.run(
            [sys.executable, "-m", *args, "--rocke", str(ROCKE)],
            cwd=TR,
            env=env,
            capture_output=True,
            text=True,
        )
        if args[0] == "tr.abi":
            assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout + run.stderr


def _translate(root, package, arch):
    """(analysis, generated source, abi dir) of a real module of the tree."""
    env = platform_probe(root, "", package=package, arch=arch)
    facts = root / "data" / "facts"
    facts.mkdir(parents=True, exist_ok=True)
    (facts / f"{package}.json").write_text(json.dumps({"funcs": {}}))
    abi = root / "abi"
    (abi / "rocke").mkdir(parents=True)
    out = root / f"{package}.cpp"
    _run(env, abi / "rocke", package, out)
    cpp = out.read_text() if out.exists() else ""
    return _run(env, abi / "rocke", package), cpp, abi


@pytest.fixture(scope="module")
def te(tmp_path_factory, clang_format):
    """The real qwen3_token_embedding."""
    return _translate(tmp_path_factory.mktemp("te"), PKG, "gfx1250")


@pytest.fixture(scope="module")
def bt(tmp_path_factory, clang_format):
    """The same for batched_transpose: no `_require_supported` validator."""
    return _translate(tmp_path_factory.mktemp("bt"), "batched_transpose", "common")


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _entry(cpp, name):
    """The text of the extern "C" entry `name` (head to its closing brace)."""
    m = re.search(rf"^[^\n]*\b{name}\((?:[^;{{]*)\)\s*\{{.*?^\}}", cpp, re.M | re.S)
    assert m, (name, cpp)
    return m.group(0)


# the C helpers the generated source calls, as the runtime driver links them
STUBS = r"""
#include <cstdio>
#include <cstring>
#include <string>
extern "C" {
rocke_status_t rocke_kernel_name_join(const char* prefix, const char* const* parts,
                                      size_t num_parts, const char* const*, const int*,
                                      size_t, char* out, size_t out_cap, size_t* out_len)
{
    std::string s;
    if(prefix != nullptr && prefix[0] != '\0')
        s = prefix;
    for(size_t i = 0; i < num_parts; ++i)
        if(parts[i] != nullptr && parts[i][0] != '\0')
            s += (s.empty() ? "" : "_") + std::string(parts[i]);
    for(char& c : s)
        if(c == '/')
            c = '_';
    if(out == nullptr || s.size() + 1 > out_cap)
        return ROCKE_ERR_VALUE;
    memcpy(out, s.c_str(), s.size() + 1);
    if(out_len != nullptr)
        *out_len = s.size();
    return ROCKE_OK;
}
const rocke_arch_target_t* rocke_arch_target_from_gfx(const char* gfx)
{
    static int target;
    return gfx != nullptr && strcmp(gfx, "gfx1250") == 0 ? (const rocke_arch_target_t*)&target
                                                           : nullptr;
}
size_t rocke_unknown_arch_reason_cap(const char* gfx)
{
    return (gfx != nullptr ? strlen(gfx) : 4) * 8 + 8192;
}
void rocke_set_unknown_arch_reason(char* out, size_t cap, const char* gfx)
{
    if(out == nullptr || cap == 0)
        return;
    const std::string s = std::string("unknown gfx target '") + gfx + "'; known: ['gfx1250']";
    strncpy(out, s.c_str(), cap - 1);
    out[cap - 1] = '\0';
}
}
"""


def _compile_run(te, tmp_path, body, hdr=HDR):
    """Compile the translated source with a driver whose main() is `body`
    (CHECK(cond) counts failures) and run it."""
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "twin.cpp"
    src.write_text(strip_holes(te[1]))
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        f'#include "rocke/{hdr}"\n#include "rocke/arch_target.h"\n'
        '#include "rocke/helper_helper_rocke.helpers.spec.h"\n'
        "#include <climits>\n#include <cstdio>\n"
        "#include <cstring>\n#include <string>\n#include <vector>\n"
        + STUBS
        + "static int fails = 0;\n"
        '#define CHECK(c) do { if(!(c)) { std::printf("FAIL line %d: %s\\n", __LINE__, #c); '
        "++fails; } } while(0)\n" + "int main() {\n" + body + "\n return fails; }\n"
    )
    bin_path = tmp_path / "rt"
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-I",
            str(te[2]),
            "-I",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
            str(driver),
            "-Wl,--unresolved-symbols=ignore-all",
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    return subprocess.run([str(bin_path)], capture_output=True, text=True)


GOOD = "rocke_qwen3_token_embedding_spec_t good = rocke_qwen3_token_embedding_spec_default();\n"
