# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rules found porting batched_contraction (gap G4): math.prod of an int
sequence, "sep".join over a generator expression."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, overlay_root, platform_probe, strip_holes

PROBE = """\
import math
from typing import Sequence


def probe_prod(shape: Sequence[int]) -> int:
    return math.prod(shape)


def probe_join_genexp(shape: Sequence[int]) -> str:
    return "x".join(str(d) for d in shape) or "scalar"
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
    root = tmp_path_factory.mktemp("bc_rules")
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
        'extern "C" int run_probe();\nint main() { return run_probe(); }\n'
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


def test_math_prod_translates(probe):
    assert re.search(r"^translated +probe_prod$", probe[0], re.M), probe[0]


def test_math_prod_runtime(probe, tmp_path):
    calls = (
        'extern "C" int run_probe() {\n'
        "    if(py_probe_prod(std::vector<int>{2, 3, 4}) != 24) return 1;\n"
        "    if(py_probe_prod(std::vector<int>{}) != 1) return 2;\n"
        "    if(py_probe_prod(std::vector<int>{5}) != 5) return 3;\n"
        "    return 0;\n"
        "}\n"
    )
    run = _compile_run(probe, tmp_path, calls)
    assert run.returncode == 0, (run.returncode, run.stdout + run.stderr)


def test_join_over_generator_translates(probe):
    assert re.search(r"^translated +probe_join_genexp$", probe[0], re.M), probe[0]


def test_join_over_generator_runtime(probe, tmp_path):
    # str(int) formatting, the empty join and `or` on the empty string
    calls = (
        'extern "C" int run_probe() {\n'
        '    if(py_probe_join_genexp(std::vector<int>{2, 3}) != "2x3") return 1;\n'
        '    if(py_probe_join_genexp(std::vector<int>{}) != "scalar") return 2;\n'
        '    if(py_probe_join_genexp(std::vector<int>{-7}) != "-7") return 3;\n'
        '    if(py_probe_join_genexp(std::vector<int>{10, 0, 123456}) != "10x0x123456") return 4;\n'
        "    return 0;\n"
        "}\n"
    )
    run = _compile_run(probe, tmp_path, calls)
    assert run.returncode == 0, (run.returncode, run.stdout + run.stderr)
