"""Independent tests on synthetic orthographic masks. No Blender, models or network."""
import json

import numpy as np
import pytest

from core_daemon.reference_parts import measure_view_parts


# Pixel dimensions match the dimensions used when authoring the test blocks.
# The three arrays use the actual top, side and front camera orientations.
def _fixture(*, bands=((20, 45, 16, 36),), solid=False, gray=False, tapered=False):
    views = {
        name: (np.full((h, w, 3), 245, np.uint8), np.zeros((h, w), bool))
        for name, h, w in (("top", 120, 160), ("side", 80, 160), ("front", 80, 120))
    }
    body = [93, 93, 93]
    for key, (rgb, fg) in views.items():
        if key == "side" or solid:
            fg[:] = True
        elif key == "top":
            fg[40:80, :] = True
        else:
            fg[:, 40:80] = True
        rgb[fg] = body

    def paint(key, rect, color):
        rgb, fg = views[key]
        rgb[rect] = color
        fg[rect] = True

    for y0, y1, z0, z1 in bands:
        paint("side", np.s_[-z1:-z0, y0:y1], body if gray else [55, 92, 166])
        for side, hue in enumerate(([70, 124, 212], [28, 50, 85])):
            color = body if gray else hue
            x = slice(90, 120) if side else slice(0, 30)
            paint("top", np.s_[x, y0:y1], color)
            if tapered:
                for step in range(30):
                    c = 119-step if side else step
                    z = round(z0 + (z1-z0-4)*step/29)
                    paint("front", np.s_[-(z+4):-z, c], body)
            else:
                paint("front", np.s_[-z1:-z0, x], color)
    return views


def test_same_paint_pairs_remain_separate_under_lighting_and_rescaling():
    views = _fixture(bands=((20, 45, 16, 36), (100, 125, 45, 65)))
    # Deliberately change each crop's margin and resolution independently.
    for factor, key in enumerate(("top", "front", "side"), 1):
        views[key] = tuple(np.pad(np.repeat(np.repeat(arr, factor, axis=0), factor, axis=1),
                                  [(7, 2), (0, 11)] + [(0, 0)]*(arr.ndim-2))
                           for arr in views[key])
    measured = measure_view_parts(views, target_length=1.6)
    json.dumps(measured, allow_nan=False)
    assert "estimate" in measured["pairing"]["uncertainty"]
    pairs = sorted(measured["pairedCandidates"], key=lambda p: p["members"][0]["bbox01"]["y"][0])
    assert len(pairs) == 2
    assert len({m["id"] for p in pairs for m in p["members"]}) == 4
    for p, y0, z0 in zip(pairs, (20, 100), (16, 45)):
        assert p["confidence"] >= .72
        assert p["evidence"]["mirrorIoU"] == pytest.approx(1.)
        assert len(p["sideOutline01"]) == 4
        neg, pos = p["members"]
        assert (neg["side"], pos["side"]) == ("negX", "posX")
        assert neg["bbox01"]["x"] == pytest.approx([0., .25])
        assert pos["bbox01"]["x"] == pytest.approx([.75, 1.])
        assert neg["bbox"]["x"] == pytest.approx([-.6, -.3])
        assert pos["bbox"]["x"] == pytest.approx([.3, .6])
        for part in p["members"]:
            assert part["bbox01"]["y"] == pytest.approx([y0/160, (y0+25)/160])
            assert part["bbox01"]["z"] == pytest.approx([z0/80, (z0+20)/80])
            assert len(part["outline01"]) == 4
            assert part["pivot"][1:] == pytest.approx([(y0+12.5-80)/100, (z0+10)/100])
            for coord, axis in zip(part["pivot01"], "xyz"):
                lo, hi = part["bbox01"][axis]
                assert lo <= coord <= hi


def test_tapered_pair_uses_inboard_pivot_even_with_achromatic_front():
    result = measure_view_parts(_fixture(tapered=True))
    [pair] = result["pairedCandidates"]
    assert pair["shape"] == "tapered"
    neg, pos = pair["members"]
    assert neg["pivot01"][0] == pytest.approx(neg["bbox01"]["x"][1])
    assert pos["pivot01"][0] == pytest.approx(pos["bbox01"]["x"][0])
    assert neg["pivot01"][2] > .35


def test_round_side_attachments_include_achromatic_end_caps():
    views = _fixture(bands=((12, 61, 16, 46),))
    rgb, mask = views["top"]
    x, y = np.indices(mask.shape)
    for xc in (14.5, 104.5):
        tip = ((x-xc)/15)**2 + ((y-36)/24.5)**2 <= 1
        paint = ((x-xc)/15)**2 + ((y-36)/13)**2 <= 1
        region = np.abs(x-xc) < 15
        mask[region] = tip[region]
        rgb[tip & ~paint] = [90, 90, 90]
    side, _ = views["side"]
    side[-46:-16, 12:61] = [90, 90, 90]
    side[-46:-16, 23:50] = [55, 92, 166]
    [pair] = measure_view_parts(views)["pairedCandidates"]
    assert pair["shape"] == "rounded"
    neg = pair["members"][0]
    paint_y = [p[1] for p in neg["outline01"]]
    y0, y1 = neg["bbox01"]["y"]
    assert y0 < min(paint_y)-.04 and y1 > max(paint_y)+.04
    assert neg["pivot01"][1] == pytest.approx((y0+y1)/2, abs=.0001)


def test_separate_monochrome_islands_and_budget():
    views = _fixture(gray=True)
    # A solid gray side projection of the main body supplies no height.
    assert not measure_view_parts(views)["pairedCandidates"]
    views["top"][1][40:80, :] = False
    views["front"][1][:, 40:80] = False
    views["side"][1][:] = False
    views["side"][1][-36:-16, 20:45] = True
    assert len(measure_view_parts(views)["pairedCandidates"]) == 1
    assert not measure_view_parts(views, max_parts=1)["pairedCandidates"]


@pytest.mark.parametrize("case", ["paint", "one_sided", "wrong_y", "ambiguous_z", "missing_front", "wrong_hue"])
def test_bilateral_anchors_require_unambiguous_cross_view_geometry(case):
    views = _fixture(solid=case == "paint")
    rgb, _ = views["top"]
    side, _ = views["side"]
    front, fg = views["front"]
    if case == "one_sided":
        rgb[90:, 20:45] = [101, 101, 101]
    if case == "wrong_y":
        side[:, :] = np.roll(side, 65, axis=1)
    if case == "ambiguous_z":
        side[-65:-45, 20:45] = side[-36:-16, 20:45]
    if case == "missing_front":
        front[:], fg[:] = np.roll(front, -34, axis=0), np.roll(fg, -34, axis=0)
    if case == "wrong_hue":
        side[-36:-16, 20:45] = [185, 171, 30]
    measured = measure_view_parts(views)
    assert measured["pairedCandidates"] == []
