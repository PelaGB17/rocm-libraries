# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The kernel name round-trips through ``ckdsl.ir v1`` whatever it holds.

A name the line reader reads back as written stays bare on the kernel line, so
every kernel's text is unchanged; one with a newline or carriage return, a
leading quote or whitespace at either end is written as a quoted, escaped
string (``dsl_docs/architecture/ir_serialization_format.md`` 1.1). The table
below is the one ``ir_serialize_roundtrip.cpp`` checks for the C++ writer, so
both engines write the same line for each name.
"""

from __future__ import annotations

import pytest

from rocke.core.ir import IRBuilder
from rocke.core.ir_serialize import canonicalize, parse, serialize

# (kernel name, the kernel line both engines write)
_NAMES = [
    ("k", "kernel @k {"),
    ("a\nb", 'kernel @"a\\nb" {'),
    ("a\r\nb", 'kernel @"a\\r\\nb" {'),
    ("a\tb", "kernel @a\tb {"),
    ('q"x', 'kernel @q"x {'),
    ('"lead', 'kernel @"\\"lead" {'),
    ("\\x", "kernel @\\x {"),
    ("max_workgroup_size = i:1", "kernel @max_workgroup_size = i:1 {"),
    (
        "x\nattrs { max_workgroup_size = i:1 }\n",
        'kernel @"x\\nattrs { max_workgroup_size = i:1 }\\n" {',
    ),
    (" sp ", 'kernel @" sp " {'),
    ("a\x0bb", "kernel @a\x0bb {"),
    ("a\u2028b", "kernel @a\u2028b {"),
    ("\u00a0nb", 'kernel @"\u00a0nb" {'),
    ("nb\u3000", 'kernel @"nb\u3000" {'),
    ("\u00e9\u2603x", "kernel @\u00e9\u2603x {"),
    ("a{ b }", "kernel @a{ b } {"),
    ("x" * 5000, "kernel @" + "x" * 5000 + " {"),
]


def _text(name: str) -> str:
    b = IRBuilder(name)
    b.ret()
    return serialize(b.kernel)


@pytest.mark.parametrize("name, line", _NAMES, ids=[repr(n[:24]) for n, _ in _NAMES])
def test_kernel_line_and_round_trip(name, line):
    text = _text(name)
    assert text.split("\n")[1] == line
    kernel = parse(text)
    assert kernel.name == name
    assert serialize(kernel) == text
    assert canonicalize(kernel)  # the canonical-IR lane's form exists


def test_nul_in_a_name_round_trips_in_python():
    # A C string cannot hold it; the Python text can.
    name = "a\0b\nc"
    assert parse(_text(name)).name == name


def test_a_bare_name_is_unchanged_by_the_quoting_rule():
    # What every kernel has: no escaping, so the text is as it always was.
    assert _text("rocke_gemm_f16_128x128").split("\n")[1] == (
        "kernel @rocke_gemm_f16_128x128 {"
    )


def test_a_newline_name_cannot_inject_an_attr_line():
    text = _text("x\n  attrs { max_workgroup_size = i:1 }")
    assert parse(text).attrs == {}


@pytest.mark.parametrize(
    "line",
    ['kernel @"abc {', 'kernel @"abc" tail {', 'kernel @"a\\" {'],
)
def test_a_malformed_quoted_name_is_refused(line):
    with pytest.raises(ValueError):
        parse("ckdsl.ir v1\n" + line + "\n}\n")


def test_carriage_return_in_a_string_attr_round_trips():
    # The escape set gained \r so a CR in any string survives the reader's
    # CRLF folding.
    b = IRBuilder("k")
    b.ret()
    b.kernel.attrs["note"] = "a\r\nb\rc"
    assert parse(serialize(b.kernel)).attrs["note"] == "a\r\nb\rc"
