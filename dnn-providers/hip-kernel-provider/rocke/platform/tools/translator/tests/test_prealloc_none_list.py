# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A list preallocated as `[None] * n` and filled by index (gap G2, from
qwen3_qk_norm_rope): a std::vector of the stored element type, nullptr for an
element never stored, py::at bounds checks like Python's IndexError. A list
of None whose element type no store reveals stays a hole."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, overlay_root, platform_probe, strip_holes

import json

PROBE = """\
from rocke.core.ir import IRBuilder, Value


_PROBE_ARCH = "gfx1250"


def probe_str_default_const(n: int, *, arch: str = _PROBE_ARCH) -> int:
    return n if arch == "gfx1250" else 0


def probe_prealloc_value(b: IRBuilder, x: Value, n: int) -> Value:
    out = [None] * n
    for i in range(n):
        out[n - 1 - i] = b.fadd(x, x)
    return out[0]


def probe_prealloc_unassigned(b: IRBuilder, x: Value) -> int:
    out = [None] * 4
    out[1] = b.fadd(x, x)
    return 1 if out[2] is None else 0


def probe_prealloc_assigned_is_set(b: IRBuilder, x: Value) -> int:
    out = [None] * 4
    out[1] = b.fadd(x, x)
    return 1 if out[1] is not None else 0


def probe_prealloc_oob(b: IRBuilder, x: Value) -> int:
    out = [None] * 4
    out[4] = b.fadd(x, x)
    return 0


def probe_prealloc_int(n: int) -> int:
    out = [None] * n
    for i in range(n):
        out[i] = i * 3
    return out[n - 1]


def probe_prealloc_untyped(n: int) -> int:
    out = [None] * n
    return len(out)
"""


def _run(env, abi, out=None):
    run = None
    for args in (
        ["tr.abi", "batched_transpose", "--header", str(abi)],
        ["tr.translate", "batched_transpose", "--abi", str(abi)]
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


@pytest.fixture(scope="module")
def probe(tmp_path_factory, clang_format):
    root = tmp_path_factory.mktemp("prealloc_none")
    env = platform_probe(root, PROBE)
    probe_py = (
        root / "python" / "rocke" / "instances" / "common" / "batched_transpose.py"
    ).read_text()
    ov = overlay_root(
        root / "ov",
        {"platform/python/rocke/instances/common/batched_transpose.py": probe_py},
    )
    mine = subprocess.run(
        [sys.executable, "tools/mine_maps.py", "--rocke", str(ov)]
        + ["--out", str(root / "maps"), "--only", "sigmap", "--only", "twin_map"],
        cwd=TR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert mine.returncode == 0, mine.stdout + mine.stderr
    facts_dir = root / "data" / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    (facts_dir / "batched_transpose.json").write_text(json.dumps({"funcs": {}}))
    abi = root / "abi"
    (abi / "rocke").mkdir(parents=True)
    out = root / "batched_transpose.cpp"
    # the source is written even with holes left (they become #error lines)
    _run(env, abi / "rocke", out)
    cpp = out.read_text() if out.exists() else ""
    return _run(env, abi / "rocke"), re.sub(r"\s+", " ", cpp), cpp, abi


@pytest.mark.parametrize(
    "name",
    [
        "probe_prealloc_value",
        "probe_prealloc_unassigned",
        "probe_prealloc_assigned_is_set",
        "probe_prealloc_oob",
    ],
)
def test_translates(probe, name):
    assert re.search(rf"^translated +{re.escape(name)}$", probe[0], re.M), probe[0]


def test_int_fill_is_refused_clearly(probe):
    # no optional element type exists for an int list: a clear hole, not a
    # silently wrong vector
    assert re.search(
        r"^hole +probe_prealloc_int .*int64_t into a list of None", probe[0], re.M
    ), probe[0]


def test_string_default_naming_a_module_constant(probe):
    # the C entry falls back to the constant's value when the argument is NULL
    assert re.search(r"^translated +probe_str_default_const$", probe[0], re.M), probe[0]
    assert re.search(r'arch != nullptr \? arch : "gfx1250"', probe[1]), probe[1]


def test_untyped_list_of_none_still_a_hole(probe):
    assert re.search(
        r"^hole +probe_prealloc_untyped .*list of None only", probe[0], re.M
    ), probe[0]


def test_value_list_is_a_vector_of_pointers(probe):
    assert "std::vector<rocke_value_t*>" in probe[1], probe[1]


def _compile_run(probe, tmp_path, calls):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "rt.cpp"
    src.write_text(
        strip_holes(probe[2]).replace("} // namespace\n", calls + "} // namespace\n", 1)
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include "rocke/ir.h"\n'
        "static int dummies[8];\n"
        "static int ndummy = 0;\n"
        'extern "C" {\n'
        "int run_probe();\n"
        "rocke_value_t* rocke_b_fadd(rocke_ir_builder_t*, rocke_value_t*, rocke_value_t*) {\n"
        "    return reinterpret_cast<rocke_value_t*>(&dummies[ndummy++ % 8]);\n"
        "}\n"
        "}\n"
        "int main() { return run_probe(); }\n"
    )
    bin_path = tmp_path / "rt"
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-I",
            str(probe[3]),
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


def test_runtime_matches_python(probe, tmp_path):
    calls = (
        'extern "C" int run_probe() {\n'
        "    rocke_value_t* v = py_probe_prealloc_value(nullptr, nullptr, 3);\n"
        "    if(v == nullptr) return 1;\n"
        "    if(py_probe_prealloc_unassigned(nullptr, nullptr) != 1) return 2;\n"
        "    if(py_probe_prealloc_assigned_is_set(nullptr, nullptr) != 1) return 3;\n"
        "    try { py_probe_prealloc_oob(nullptr, nullptr); return 5; }\n"
        "    catch(...) { }\n"
        "    return 0;\n"
        "}\n"
    )
    run = _compile_run(probe, tmp_path, calls)
    assert run.returncode == 0, (run.returncode, run.stdout + run.stderr)
