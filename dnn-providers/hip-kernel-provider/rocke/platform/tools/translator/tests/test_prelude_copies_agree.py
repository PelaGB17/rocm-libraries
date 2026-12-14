# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The translator's prelude is the master of the runtime headers its twins copy.

``tr/prelude/rocke_py.hpp`` and ``rocke_py_adapters.hpp`` are copied beside the
generated twins (``platform/cpp/instances/common``, ``.../gfx1250`` and
``library/cpp/instances/common``), and a regeneration (``test_regen_scaffold.py``)
writes the prelude's bytes. A fix made in one copy only is undone the next time
a package is regenerated, or reaches only some twins. The copies are therefore
byte-identical; there is NO intentional difference. A change goes into the
prelude first and is copied to the others (or the other way round, then back):

    for d in platform/cpp/instances/common platform/cpp/instances/gfx1250 \\
             library/cpp/instances/common; do
      cp platform/tools/translator/tr/prelude/rocke_py*.hpp $d/
    done
"""

from __future__ import annotations

from pathlib import Path

import pytest

_ROCKE = Path(__file__).resolve().parents[4]
_MASTER = _ROCKE / "platform" / "tools" / "translator" / "tr" / "prelude"
_COPIES = [
    _ROCKE / "platform" / "cpp" / "instances" / "common",
    _ROCKE / "platform" / "cpp" / "instances" / "gfx1250",
    _ROCKE / "library" / "cpp" / "instances" / "common",
]
_HEADERS = ["rocke_py.hpp", "rocke_py_adapters.hpp"]


@pytest.mark.parametrize("header", _HEADERS)
@pytest.mark.parametrize("copy", _COPIES, ids=lambda p: str(p.relative_to(_ROCKE)))
def test_a_copy_is_the_preludes_bytes(copy, header):
    assert (copy / header).read_bytes() == (_MASTER / header).read_bytes(), (
        f"{copy.relative_to(_ROCKE)}/{header} differs from the prelude: copy the "
        "prelude's file (see this module's docstring)"
    )


@pytest.mark.parametrize("header", _HEADERS)
def test_the_prelude_has_the_portable_fixes(header):
    text = (_MASTER / header).read_text(encoding="utf-8")
    assert "__builtin_" not in text
    if header == "rocke_py.hpp":
        assert "rocke_mul_overflow_i64" in text
        assert "out *= static_cast<int64_t>" not in text  # signed overflow is UB
    else:
        assert "rocke_unknown_arch_reason_cap" in text
        assert "* 4 + 4096" not in text
