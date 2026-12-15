# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emitted gfx950 MXFP6 subtile kernels: how canonical tiles are copied to LDS.

A 16x128 fp6 tile is 1536 B.  Tiles copy in pairs, three non-overlapping 1 KB
loads per two tiles, where that lowers a wave's load count; otherwise each
tile is two overlapping 1 KB loads.  A K step's LDS slot holds just its chunks:
a last round of loads that not every wave fills starts early instead.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit

pytestmark = pytest.mark.unit

_MT32x32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]    # one wave, 2 tiles per operand: paired
_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]    # 4 tiles over 4 waves: pairing saves nothing
_MT320x64 = [16, 16, 128, 1, 1, 10, 2, 2, 2]  # A: 20 tiles, 30 chunks over 4 waves


def _dtlLoads(src, tc):
    return [l for l in src.splitlines() if re.search(r"buffer_load_dwordx4 .*Srd%s.* lds" % tc, l)]


def _loadM0Offsets(src, tc):
    """The offset of the last m0 write before each of tc's direct-to-LDS loads
    (the scheduler may place other instructions between the two)."""
    m0 = None
    offsets = []
    for l in src.splitlines():
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
        elif re.search(r"buffer_load_dwordx4 .*Srd%s.* lds" % tc, l):
            assert m0 is not None and m0[0] == tc, l
            offsets.append(m0[1])
    return offsets


def _paired(src, tc):
    return "%s: fp6 packed-row paired GR offsets" % tc in src


def test_two_tiles_copy_as_three_loads(gp_gfx950, gfx950_iim, assembler):
    # Without prefetch the kernel copies each of DepthU 256's two K steps
    # once: 3 loads per operand per K step, not 4.
    src = emit(gfx950_iim, assembler, _MT32x32, PrefetchGlobalRead=0, PrefetchLocalRead=0)
    for tc in "AB":
        assert _paired(src, tc)
        assert len(_dtlLoads(src, tc)) == 2 * 3
        # The wave's first chunk is its own KB of the slot.
        assert "%s: wave * 1 KB" % tc in src
    # K step 1 starts after K step 0's 3 KB, less its 96 B global step that
    # rides in the load immediate.
    assert sorted(set(_loadM0Offsets(src, "A"))) == [0, 1024, 2048, 3072 - 96, 4096 - 96, 5120 - 96]


def test_prefetched_pairs_emit(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT32x32)
    assert _paired(src, "A") and _paired(src, "B")


def test_no_pairing_without_a_saving(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT64x64)
    for tc in "AB":
        assert not _paired(src, tc)
        assert "%s: fp6 packed-row GR offsets" % tc in src


def test_uneven_last_round_starts_early(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT320x64)
    assert _paired(src, "A") and not _paired(src, "B")
    starts = sorted(set(_loadM0Offsets(src, "A")))
    # K step 0: rounds of 4 waves at 0, 4, ... 24 KB, then the last round at
    # chunk 30 - 4 = 26 rather than 28, repeating chunks 26 and 27.
    assert starts[:8] == [k * 1024 for k in (0, 4, 8, 12, 16, 20, 24, 26)]
    # K step 1's slot starts at 30 KB: no padding after K step 0's 30 chunks.
    assert starts[8] == 30 * 1024 - 96


_STA = {"SwizzleTensorA": True}
_STB = {"SwizzleTensorB": True}


@pytest.mark.parametrize("mi,problem,tc,other", [
    (_MT32x32, _STA, "A", "B"),
    (_MT64x64, _STB, "B", "A"),
])
def test_pre_shuffled_operand_reads_by_panel(gp_gfx950, gfx950_iim, assembler, mi, problem, tc, other):
    # A pre-shuffled operand is laid out in 16-row panels of 12 * K bytes; a
    # lane's global offset is its tile's panel plus its chunk.
    src = emit(gfx950_iim, assembler, mi, problem=problem)
    stride = "StrideA0I" if tc == "A" else "StrideB1J"
    assert "s_mul_i32 s[sgprFp6PanelBytes%s], s[sgpr%s], 12" % (tc, stride) in src
    assert re.search(r"v_mul_lo_u32 v\d+, s\[sgprFp6PanelBytes%s\], v\d+" % tc, src)
    assert "Fp6PanelBytes%s" % other not in src


def test_pre_shuffled_k_step_past_the_immediate(gp_gfx950, gfx950_iim, assembler):
    # A pre-shuffled K step is 1536 B: at DepthU 512, K steps 1 and 2 fit the
    # 12-bit load immediate.  Copied in pairs, K step 3 (4608 B) adds its
    # offset into the load's address VGPR instead.
    src = emit(gfx950_iim, assembler, _MT64x64, depth_u=512, problem=_STA)
    loads = _dtlLoads(src, "A")
    assert _paired(src, "A") is False and "A: c0c1 paired GR offsets" in src
    assert any("offset:1536 lds" in l for l in loads)
    assert any("offset:3072 lds" in l for l in loads)
    adds = re.findall(r"v_add_u32 (v\d+), 0x1200, v\d+ +// A: K step 3", src)
    assert adds
    assert any(re.search(r"buffer_load_dwordx4 %s, .* 0 offen offset:0 lds // A fp6 K 3" % adds[0], l)
               for l in loads)


def _ldsDestsByKStep(src, tc):
    """LDS byte addresses (m0 plus the load immediate) of tc's chunk loads,
    by K step, from the main loop's 'fp6 K' load comments."""
    m0 = None
    dests = {}
    for l in src.splitlines():
        m = re.search(r"s_add_u32 m0, s\[sgprLocalWriteBaseAddr(\w+)\], (-?\d+)", l)
        if m:
            m0 = (m.group(1), int(m.group(2)))
            continue
        m = re.search(r"buffer_load_dwordx4 .*Srd%s.* offset:(\d+) lds // %s fp6 K (\d+)" % (tc, tc), l)
        if m:
            assert m0[0] == tc
            dests.setdefault(int(m.group(2)), set()).add(m0[1] + int(m.group(1)))
    return dests


_DU512_MT64x64 = dict(mi=_MT64x64, depth_u=512, PrefetchGlobalRead=1)


@pytest.mark.parametrize("plr", [1, 0])
def test_ring_slots_alternate_by_k_step(gp_gfx950, gfx950_iim, assembler, plr):
    # At DepthU 512 PGR1 the canonical operand is held as line planes and the
    # other one as a two-slot ring of K steps: K step k lands in slot k % 2.
    # A K step is 4 tiles = 6 chunks over 4 waves, so 6 KB a slot, its last
    # round starting at chunk 2.
    src = emit(gfx950_iim, assembler, problem=_STA, PrefetchLocalRead=plr, **_DU512_MT64x64)
    assert "B: fp6 line-plane GR offsets" in src
    slot = 6 * 1024
    assert _ldsDestsByKStep(src, "A") == {k: {(k % 2) * slot, (k % 2) * slot + 2048} for k in range(4)}


@pytest.mark.parametrize("plr", [1, 0])
def test_line_planes_for_a(gp_gfx950, gfx950_iim, assembler, plr):
    # Canonical A in line planes keeps one LDS buffer, which goes after the
    # double-buffered regions, so A's LDS addresses take a start offset.
    src = emit(gfx950_iim, assembler, problem=_STB, PrefetchLocalRead=plr, **_DU512_MT64x64)
    assert "A: fp6 line-plane GR offsets" in src
    assert "A: + ldsStartOffset" in src
    assert "A matrix offset in LDS" in src


@pytest.mark.parametrize("mi", [
    [16, 16, 128, 1, 1, 8, 4, 4, 1],    # MT512x64, 4x1 waves: two whole scale loads per thread
    [16, 16, 128, 1, 1, 10, 2, 2, 2],   # MT320x64: a partial second load
])
def test_scale_tile_over_several_loads(gp_gfx950, gfx950_iim, assembler, mi):
    # A scale tile larger than one 16 B load per thread takes several: load j
    # copies chunk serial + j * NumThreads, with its own global offset and m0.
    src = emit(gfx950_iim, assembler, mi, depth_u=512, problem=_STA, PrefetchGlobalRead=1)
    assert "MXSA: load 1 offset" in src
    assert "scaleMXSA: M0 for load 1" in src
