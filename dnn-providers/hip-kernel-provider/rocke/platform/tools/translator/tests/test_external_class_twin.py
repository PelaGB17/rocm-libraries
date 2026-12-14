# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule found porting qwen3_kv_cache (gap G10): a rocke.* class a module
imports (`PagedKvDescriptor` of rocke.helpers.attention) whose C twin sits in a
header that is not named after its module (attention_unified_selectors.h) and
whose header comments name the Python (`Python: @dataclass class
PagedKvDescriptor (helpers/attention.py)`, `Python: PagedKvDescriptor.offset(...)
-> Value`) pairs with its C struct and its methods with their C entries: the
miner reads those comments for the symbols a package imports, and a call of the
class and of its method goes through the twins."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest

from trtest import ROCKE, TR, platform_probe

PROBE = """\
from ...helpers.attention import PagedKvDescriptor


def probe_paged_offset(
    b: IRBuilder, blk: Value, tok: Value, head: Value, dim: Value, block_size: int
) -> Value:
    d = PagedKvDescriptor(
        block_size=block_size,
        stride_0=block_size * 256,
        stride_1=256,
        stride_2=64,
        stride_3=1,
    )
    return d.offset(b, physical_block=blk, token_in_block=tok, kv_head=head, dim=dim)
"""


@pytest.fixture(scope="module")
def kv(tmp_path_factory, clang_format):
    root = tmp_path_factory.mktemp("kv")
    env = platform_probe(root, PROBE, package="qwen3_kv_cache", arch="gfx1250")
    facts = root / "data" / "facts"
    facts.mkdir(parents=True, exist_ok=True)
    (facts / "qwen3_kv_cache.json").write_text(json.dumps({"funcs": {}}))
    abi = root / "abi"
    (abi / "rocke").mkdir(parents=True)
    out = root / "qwen3_kv_cache.cpp"
    runs = []
    for args in (
        ["tr.abi", "qwen3_kv_cache", "--header", str(abi / "rocke")],
        [
            "tr.translate",
            "qwen3_kv_cache",
            "--abi",
            str(abi / "rocke"),
            "--out",
            str(out),
        ],
        ["tr.translate", "qwen3_kv_cache", "--abi", str(abi / "rocke"), "--analyze"],
    ):
        runs.append(
            subprocess.run(
                [sys.executable, "-m", *args, "--rocke", str(ROCKE)],
                cwd=TR,
                env=env,
                capture_output=True,
                text=True,
            )
        )
    sigmap = json.loads((root / "maps" / "sigmap.json").read_text())
    cpp = out.read_text() if out.exists() else ""
    return sigmap, runs[-1].stdout + runs[-1].stderr, re.sub(r"\s+", " ", cpp)


def test_class_pairs_with_its_c_struct(kv):
    ent = kv[0]["external_helpers"]["rocke.helpers.attention"]["symbols"][
        "PagedKvDescriptor"
    ]
    assert ent["c"]["name"] == "rocke_unified_attn_paged_kv_descriptor_t", ent


def test_method_pairs_with_its_c_entry(kv):
    ent = kv[0]["external_helpers"]["rocke.helpers.attention"]["symbols"][
        "PagedKvDescriptor"
    ]
    m = ent["methods"]["offset"]
    assert m["c"]["name"] == "rocke_unified_attn_paged_kv_offset", m
    assert [s["py"] for s in m["c"]["slots"]] == [
        "physical_block",
        "token_in_block",
        "kv_head",
        "dim",
    ], m


def test_imported_function_entries_unchanged(kv):
    # a symbol the naming convention already paired keeps its pairing
    ent = kv[0]["external_helpers"]["rocke.helpers.attention"]["symbols"]
    assert ent["dequant_fp8x8_to_dtype"]["c"]["name"] == "rocke_dequant_fp8x8_to_dtype"


def test_call_of_the_class_and_its_method_translates(kv):
    assert re.search(r"^translated +probe_paged_offset$", kv[1], re.M), kv[1]
    assert "rocke_unified_attn_paged_kv_offset(" in kv[2], kv[2]
    assert "rocke_unified_attn_paged_kv_descriptor_t" in kv[2], kv[2]
