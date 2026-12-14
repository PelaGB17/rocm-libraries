# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rules found porting batched_contraction (gap G4): math.prod of an int
sequence, "sep".join over a generator expression, a method inherited from a
rocke.* helper mixin (WarpTileBlockSizeMixin._init_block_size), the sibling
package batched_gemm read by the batched_contraction maps."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, overlay_root, platform_probe, strip_holes

sys.path.insert(0, str(TR))
from tr.package import PACKAGES  # noqa: E402

# types recorded from the batched_contraction parity configs (tr.record), trimmed to
# what the translator reads: the module is translated against the real tree
BC_FACTS = {
    "attrs": {
        "BatchedContractionSpec": {
            "batch_shape": [
                "tuple[,...]",
                "tuple[int,int,int,int]",
                "tuple[int,int,int]",
                "tuple[int,int]",
                "tuple[int]",
            ],
            "block_size": ["int"],
            "name": ["str"],
            "tile": ["TileSpec"],
            "trait": ["TraitSpec"],
            "wave_size": ["int"],
        }
    },
    "funcs": {
        "BatchedContractionSpec.__post_init__": {
            "params": {"self": ["BatchedContractionSpec"]},
            "return": ["None"],
            "args": ["self"],
        },
        "BatchedContractionSpec.batch_count": {
            "params": {"self": ["BatchedContractionSpec"]},
            "return": ["int"],
            "args": ["self"],
        },
        "BatchedContractionSpec.to_batched_spec": {
            "params": {"self": ["BatchedContractionSpec"]},
            "return": ["BatchedGemmSpec"],
            "args": ["self"],
        },
        "BatchedContractionSpec.to_batched_spec.<locals>.<genexpr>#1": {
            "params": {".0": ["tuple_iterator"]},
            "return": ["None", "str"],
            "args": [".0"],
        },
        "_flatten_batch": {
            "params": {
                "shape": [
                    "tuple[,...]",
                    "tuple[int,int,int,int]",
                    "tuple[int,int,int]",
                    "tuple[int,int]",
                    "tuple[int]",
                ]
            },
            "return": ["int"],
            "args": ["shape"],
        },
        "build_batched_contraction": {
            "params": {"arch": ["str"], "spec": ["BatchedContractionSpec"]},
            "return": ["KernelDef"],
            "args": ["spec", "arch"],
        },
        "is_valid_spec": {
            "params": {"arch": ["str"], "spec": ["BatchedContractionSpec"]},
            "return": ["tuple[bool,str]"],
            "args": ["spec", "arch"],
        },
        "is_valid_spec.<locals>.<genexpr>#1": {
            "params": {".0": ["tuple_iterator"]},
            "return": ["None", "bool"],
            "args": [".0"],
        },
    },
}

PROBE = """\
import math
from dataclasses import dataclass
from typing import Sequence

from rocke.helpers.spec import WarpTileBlockSizeMixin


@dataclass(frozen=True)
class ProbeWarps:
    warp_m: int = 2
    warp_n: int = 2
    warp_k: int = 1


@dataclass(frozen=True)
class ProbeMixSpec(WarpTileBlockSizeMixin):
    tile: ProbeWarps
    wave_size: int = 64
    block_size: int = 0

    def __post_init__(self) -> None:
        self._init_block_size()


def probe_prod(shape: Sequence[int]) -> int:
    return math.prod(shape)


def probe_join_genexp(shape: Sequence[int]) -> str:
    return "x".join(str(d) for d in shape) or "scalar"
"""


def _run(env, abi, out=None, package="batched_transpose"):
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


@pytest.fixture(scope="module")
def probe(tmp_path_factory, clang_format):
    root = tmp_path_factory.mktemp("bc_rules")
    env = platform_probe(
        root,
        PROBE,
        # the classes are public: a private one is dropped as unused
        edits=[("__all__ = [", '__all__ = [\n    "ProbeWarps",\n    "ProbeMixSpec",')],
    )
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


@pytest.fixture(scope="module")
def bc(tmp_path_factory, clang_format):
    """The real batched_contraction module translated (with its recorded
    types) against the real tree: its calls into the sibling batched_gemm."""
    root = tmp_path_factory.mktemp("bc_pkg")
    env = platform_probe(root, "", package="batched_contraction")
    facts_dir = root / "data" / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    (facts_dir / "batched_contraction.json").write_text(json.dumps(BC_FACTS))
    abi = root / "abi"
    (abi / "rocke").mkdir(parents=True)
    out = root / "batched_contraction.cpp"
    _run(env, abi / "rocke", out, "batched_contraction")
    cpp = out.read_text() if out.exists() else ""
    return (
        _run(env, abi / "rocke", None, "batched_contraction"),
        re.sub(r"\s+", " ", cpp),
        cpp,
        abi,
    )


def test_sibling_is_valid_spec_translates(bc):
    # (bool, str) through `bool f(..., char* reason, size_t reason_cap)`
    assert re.search(r"^translated +is_valid_spec$", bc[0], re.M), bc[0]
    assert "rocke_batched_gemm_is_valid_spec(" in bc[1], bc[1]


def test_sibling_grid_translates(bc):
    # a status return and `int out[3]` for the (x, y, z) tuple
    assert re.search(r"^translated +batched_contraction_grid$", bc[0], re.M), bc[0]
    assert "rocke_batched_gemm_grid(" in bc[1], bc[1]
    assert "ROCKE_OK" in bc[1], bc[1]


def test_sibling_kernel_name_translates(bc):
    assert re.search(
        r"^translated +BatchedContractionSpec\.kernel_name$", bc[0], re.M
    ), bc[0]
    assert "rocke_batched_gemm_kernel_name(" in bc[1], bc[1]


def test_sibling_builder_translates(bc):
    assert re.search(r"^translated +build_batched_contraction$", bc[0], re.M), bc[0]
    # the twin that initialises the builder from the spec: the Python function
    # makes its own IRBuilder
    assert "rocke_build_batched_gemm_new(" in bc[1], bc[1]


def _compile_run(probe, tmp_path, calls, extra=""):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "rt.cpp"
    src.write_text(
        strip_holes(probe[2]).replace("} // namespace\n", calls + "} // namespace\n", 1)
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include <cstdint>\nextern "C" int run_probe();\n'
        + extra
        + "int main() { return run_probe(); }\n"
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


def test_inherited_mixin_method_translates(probe):
    assert re.search(
        r"^translated +ProbeMixSpec\.__post_init__$", probe[0], re.M
    ), probe[0]


def test_inherited_mixin_method_calls_the_twin(probe):
    assert "rocke_warp_tile_init_block_size(" in probe[1], probe[1]


def test_inherited_mixin_method_takes_self_by_mutable_pointer(probe):
    # the call stores into self, so the generated entry cannot keep a const self
    header = next((probe[3] / "rocke").glob("instance_batched_transpose.h")).read_text()
    m = re.search(r"\n(\w[^;]*probe_mix_spec_validate\([^)]*\));", header)
    assert m is not None, header
    assert "const rocke" not in m.group(1), m.group(1)


def test_inherited_mixin_method_runtime(probe, tmp_path):
    # block_size is derived from the warp grid while 0, kept when set
    calls = (
        'extern "C" int run_probe() {\n'
        "    rocke_batched_transpose_probe_mix_spec_t a{};\n"
        "    a.tile = {2, 3, 1};\n"
        "    a.wave_size = 64;\n"
        "    rocke_batched_transpose_probe_mix_spec_validate(&a);\n"
        "    if(a.block_size != 384) return 1;\n"
        "    rocke_batched_transpose_probe_mix_spec_t b = a;\n"
        "    b.block_size = 128;\n"
        "    rocke_batched_transpose_probe_mix_spec_validate(&b);\n"
        "    if(b.block_size != 128) return 2;\n"
        "    return 0;\n"
        "}\n"
    )
    twin = (
        'extern "C" int rocke_warp_tile_init_block_size(int cur, int m, int n, int k, int w)\n'
        "{\n"
        "    return cur == 0 ? m * n * k * w : cur;\n"
        "}\n"
    )
    run = _compile_run(probe, tmp_path, calls, twin)
    assert run.returncode == 0, (run.returncode, run.stdout + run.stderr)


def test_sibling_files_are_read_but_not_translated():
    p = PACKAGES["batched_contraction"]
    assert p.modules == ("batched_contraction",)
    assert p.prefix == "batched_contraction"
    assert "batched_gemm.py" in p.py_globs
    assert "instance_batched_gemm.h" in p.h_globs
    assert "batched_gemm.cpp" in p.cpp_globs
    # the other platform instances keep reading only their own files
    assert PACKAGES["batched_transpose"].py_globs == ("batched_transpose.py",)


def test_sibling_calls_pair_with_their_c_twins(tmp_path):
    env = dict(os.environ, TR_PACKAGE="batched_contraction")
    for k in ("TR_LIBRARY", "TR_MAPS", "TR_DATA", "TR_HOLES"):
        env.pop(k, None)
    mine = subprocess.run(
        [sys.executable, "tools/mine_maps.py", "--rocke", str(ROCKE)]
        + ["--out", str(tmp_path), "--only", "sigmap", "--only", "twin_map"],
        cwd=TR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert mine.returncode == 0, mine.stdout + mine.stderr
    helpers = json.loads((tmp_path / "sigmap.json").read_text())["helpers"]
    got = {k: v["c"]["name"] for k, v in helpers.items()}
    # Once the module's own twin is in the tree (platform/cpp/instances/common/
    # batched_contraction.cpp) its entries are mined as well: the rest of the
    # map is that module's, and nothing else.
    sibling = {k: v for k, v in got.items() if k.startswith("batched_gemm:")}
    assert all(
        k.startswith("batched_contraction:") for k in got if k not in sibling
    ), got
    assert sibling == {
        "batched_gemm:BatchedGemmSpec._data_spec": "rocke_batched_gemm_data_spec",
        "batched_gemm:BatchedGemmSpec.kernel_name": "rocke_batched_gemm_kernel_name",
        "batched_gemm:BatchedGemmSpec.to_universal_spec": "rocke_batched_gemm_to_universal_spec",
        "batched_gemm:batched_gemm_grid": "rocke_batched_gemm_grid",
        "batched_gemm:batched_gemm_signature": "rocke_batched_gemm_signature",
        "batched_gemm:build_batched_gemm": "rocke_build_batched_gemm",
        "batched_gemm:build_persistent_batched_gemm": "rocke_build_persistent_batched_gemm",
        "batched_gemm:is_valid_spec": "rocke_batched_gemm_is_valid_spec",
    }


def test_sibling_calls_runtime(bc, tmp_path):
    """The generated module compiles, and the sibling wrappers behave as the
    Python does: the (ok, reason) tuple, the grid's raise on a bad status, the
    kernel name through the sibling, a const spec finalized on a copy."""
    stubs = (
        "#include <cstdio>\n"
        '#include "rocke/instance_batched_gemm.h"\n'
        'extern "C" {\n'
        "int rocke_warp_tile_init_block_size(int cur, int m, int n, int k, int w)\n"
        "{\n"
        "    return cur == 0 ? m * n * k * w : cur;\n"
        "}\n"
        "bool rocke_batched_gemm_is_valid_spec(\n"
        "    const rocke_batched_gemm_spec_t* s, const char*, char* reason, size_t cap)\n"
        "{\n"
        "    if(s->tile.warp_m == 7)\n"
        "    {\n"
        '        snprintf(reason, cap, "bad warp");\n'
        "        return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "rocke_status_t rocke_batched_gemm_grid(\n"
        "    int batch, int m, int n, const rocke_batched_gemm_spec_t*, int out[3])\n"
        "{\n"
        "    if(m <= 0)\n"
        "        return ROCKE_ERR_VALUE;\n"
        "    out[0] = n;\n"
        "    out[1] = m;\n"
        "    out[2] = batch;\n"
        "    return ROCKE_OK;\n"
        "}\n"
        "rocke_status_t rocke_batched_gemm_kernel_name(\n"
        "    const rocke_batched_gemm_spec_t* s, char* out, size_t cap)\n"
        "{\n"
        '    snprintf(out, cap, "%s|%d", s->name, s->batch_size);\n'
        "    return ROCKE_OK;\n"
        "}\n"
        "}\n"
    )
    calls = (
        'extern "C" int run_probe() {\n'
        "    int shape[3] = {2, 3, 4};\n"
        "    rocke_batched_contraction_spec_t s{};\n"
        "    s.batch_shape = shape;\n"
        "    s.n_batch_shape = 3;\n"
        "    s.tile.warp_m = 2;\n"
        "    s.tile.warp_n = 2;\n"
        "    s.tile.warp_k = 1;\n"
        "    s.wave_size = 64;\n"
        '    s.name = "bc";\n'
        "    py_BatchedContractionSpec___post_init__(&s);\n"
        "    if(s.block_size != 256) return 1;\n"
        "    if(py_BatchedContractionSpec_batch_count(&s) != 24) return 2;\n"
        '    if(py_BatchedContractionSpec_kernel_name(&s) != "bc_b2x3x4|24") return 3;\n'
        '    auto ok = py_is_valid_spec(&s, "gfx950");\n'
        '    if(!std::get<0>(ok) || std::string(std::get<1>(ok)) != "ok") return 4;\n'
        "    s.tile.warp_m = 7;\n"
        '    auto bad = py_is_valid_spec(&s, "gfx950");\n'
        "    if(std::get<0>(bad)\n"
        '       || std::string(std::get<1>(bad)) != "base batched_gemm spec invalid: bad warp")\n'
        "        return 5;\n"
        "    s.tile.warp_m = 2;\n"
        "    auto g = py_batched_contraction_grid(&s, 128, 256);\n"
        "    if(g[0] != 256 || g[1] != 128 || g[2] != 24) return 6;\n"
        "    try { py_batched_contraction_grid(&s, 0, 256); return 7; }\n"
        "    catch(const ckc::ValueError&) { }\n"
        "    s.n_batch_shape = 0;\n"
        "    if(py_BatchedContractionSpec_batch_count(&s) != 1) return 8;\n"
        '    if(py_BatchedContractionSpec_kernel_name(&s) != "bc_bscalar|1") return 9;\n'
        "    return 0;\n"
        "}\n"
    )
    run = _compile_run(bc, tmp_path, calls, stubs)
    assert run.returncode == 0, (run.returncode, run.stdout + run.stderr)
