import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon import turnaround
from core_daemon.store import Problem

sys.path.insert(0, str(Path(turnaround.__file__).with_name("scripts")))
import studio_views  # noqa: E402

BODY = (70, 110, 160)


def _sheet(path, *, width=0.6, depth=0.3, height=1.0, background=(255, 255, 255), antenna=False, gap=True):
    """A box drawn as front, side, back and top. One unit is 300 px."""
    cell, unit = 512, 300
    image = Image.new("RGB", (cell * 2, cell * 2), background)
    draw = ImageDraw.Draw(image)

    def rect(column, row, w, h):
        x = column * cell + (cell - w * unit) / 2
        y = row * cell + (cell - h * unit) / 2
        draw.rectangle((x, y, x + w * unit - 1, y + h * unit - 1), fill=BODY)
        return x, y

    x, y = rect(0, 0, width, height)
    if antenna:
        # Drawn only in the front view and off to one side, as image models tend to.
        draw.line((x + width * unit - 20, y, x + width * unit + 60, y - 70), fill=(20, 20, 20), width=3)
    rect(1, 0, depth, height)
    rect(0, 1, width, height)
    rect(1, 1, width, depth)
    if not gap:
        # Drawings that run into each other across both midlines.
        draw.rectangle((cell - 180, 200, cell + 180, 320), fill=BODY)
        draw.rectangle((200, cell - 180, 320, cell + 180), fill=BODY)
        draw.rectangle((cell + 200, cell - 180, cell + 320, cell + 180), fill=BODY)
    image.save(path)
    return path


def test_ingest_measures_one_metric_frame(tmp_path):
    result = turnaround.ingest(tmp_path / "views", sheet=_sheet(tmp_path / "sheet.png"), size=2.0)
    dims = result["dimensions"]
    assert dims["height"] == pytest.approx(2.0, abs=0.02)
    assert dims["width"] == pytest.approx(1.2, abs=0.03)
    assert dims["depth"] == pytest.approx(0.6, abs=0.03)
    assert result["consistency"]["consistent"]
    front, back = result["views"]["front"]["extent"], result["views"]["back"]["extent"]
    # The back view is mirrored: its left edge is the object's right side.
    assert front[0] < 0 < front[1] and back[0] > 0 > back[1]
    assert (tmp_path / "views" / "rulers.png").is_file()
    assert (tmp_path / "views" / "views.npz").is_file()


def test_thin_run_drawn_in_one_view_does_not_move_the_frame(tmp_path):
    result = turnaround.ingest(tmp_path / "views", sheet=_sheet(tmp_path / "sheet.png", antenna=True))
    assert result["consistency"]["consistent"]
    front, side, top = (result["views"][view]["extent"] for view in ("front", "side", "top"))
    # The antenna raises the front drawing only. The body still spans the same height everywhere.
    assert front[3] > side[3] * 1.1
    assert (side[1] - side[0]) / (side[3] - side[2]) == pytest.approx(0.3, abs=0.01)
    assert (top[1] - top[0]) / (top[3] - top[2]) == pytest.approx(2.0, abs=0.06)


def test_sheet_without_margins_is_rejected(tmp_path):
    with pytest.raises(Problem, match="gap"):
        turnaround.ingest(tmp_path / "views", sheet=_sheet(tmp_path / "sheet.png", gap=False))


def test_views_that_disagree_are_flagged(tmp_path):
    path = _sheet(tmp_path / "sheet.png")
    image = Image.open(path)
    draw = ImageDraw.Draw(image)
    draw.rectangle((512, 512, 1023, 1023), fill="white")
    # A top view far deeper than the side view allows.
    draw.rectangle((512 + 166, 512 + 106, 512 + 345, 512 + 405), fill=BODY)
    image.save(path)
    assert not turnaround.ingest(tmp_path / "views", sheet=path)["consistency"]["consistent"]


def _drawn(path, cells):
    """A sheet from rectangles (u0, v0, u1, v1) per cell, in units from the cell centre with v up."""
    cell, unit = 512, 300
    image = Image.new("RGB", (cell * 2, cell * 2), "white")
    draw = ImageDraw.Draw(image)
    for view, rects in cells.items():
        row, column = turnaround.CELLS[view]
        for u0, v0, u1, v1 in rects:
            draw.rectangle((column * cell + cell / 2 + u0 * unit, row * cell + cell / 2 - v1 * unit,
                            column * cell + cell / 2 + u1 * unit - 1, row * cell + cell / 2 - v0 * unit - 1), fill=BODY)
    image.save(path)
    return path


# A wide block at the rear with a low narrow tongue running to the front.
_TONGUE = {
    "front": [(-.3, -.3, .3, .3)],
    "side": [(.1, -.3, .3, .3), (-.3, -.3, .1, -.2)],
    "back": [(-.3, -.3, .3, .3)],
    "top": [(-.3, .1, .3, .3), (-.1, -.3, .1, .1)],
}


def test_side_view_facing_the_wrong_way_is_mirrored(tmp_path):
    kept = turnaround.ingest(tmp_path / "kept", sheet=_drawn(tmp_path / "kept.png", _TONGUE))["consistency"]
    assert kept["repairs"] == [] and kept["consistent"] and min(kept["agreement"].values()) > 99
    # The same object with its side view drawn facing right: the tall block now sits where the top view has the tongue.
    wrong = {**_TONGUE, "side": [(-u1, v0, -u0, v1) for u0, v0, u1, v1 in _TONGUE["side"]]}
    result = turnaround.ingest(tmp_path / "views", sheet=_drawn(tmp_path / "wrong.png", wrong))
    assert result["consistency"]["repairs"] == ["side_mirrored"] and "swap_front_rear" in result["consistency"]["note"]
    assert result["consistency"]["trusted"] == ["front", "side", "back", "top"]
    with np.load(tmp_path / "views" / "views.npz") as stored:
        side = stored["mask_side"]
    # Stored the way the frame reads it: front of the object at the left, so the block is at the right.
    assert side[:, -10:].all() and not side[:20, :10].any()


def test_top_view_that_contradicts_the_outline_is_not_a_target(tmp_path):
    # Front shows one solid block. The top shows two separate feet with nothing between them.
    cells = {**{view: [(-.3, -.3, .3, .3)] for view in ("front", "back")}, "side": [(-.15, -.3, .15, .3)],
             "top": [(-.3, -.15, -.2, .15), (.2, -.15, .3, .15)]}
    sheet = turnaround.ingest(tmp_path / "views", sheet=_drawn(tmp_path / "sheet.png", cells))["consistency"]
    # Its proportions fit, so only the outlines give it away.
    assert sheet["topAspect"] < turnaround.SPREAD_LIMIT and sheet["trusted"] == ["front", "side", "back"]
    assert not sheet["consistent"] and sheet["agreement"]["top"] < 50 and sheet["repairs"] == []
    (conflict,) = sheet["conflicts"]
    assert conflict["view"] == "front" and conflict["leftOut"] == "top"
    # The middle of the front drawing has nothing under it in the top drawing.
    assert conflict["box"][0] == pytest.approx(-0.33, abs=0.03) and conflict["box"][2] == pytest.approx(0.33, abs=0.03)


def test_placeholder_top_is_not_a_target(tmp_path):
    for view in ("front", "side"):
        image = Image.new("RGB", (600, 600), "white")
        ImageDraw.Draw(image).ellipse((150, 100, 450, 500), fill=BODY)
        image.save(tmp_path / f"{view}.png")
    result = turnaround.ingest(tmp_path / "views", images={view: tmp_path / f"{view}.png" for view in ("front", "side")})
    # No top was drawn. The rectangle that stands in for it would never match a round object.
    assert result["placeholders"] == ["top"] and result["consistency"]["trusted"] == ["front", "side", "back"]


def test_background_avoids_subject_colours(tmp_path):
    white = Image.new("RGB", (256, 256), (128, 128, 128))
    ImageDraw.Draw(white).ellipse((40, 40, 216, 216), fill=(250, 250, 250))
    white.save(tmp_path / "white.png")
    dark = Image.new("RGB", (256, 256), (200, 200, 200))
    ImageDraw.Draw(dark).ellipse((40, 40, 216, 216), fill=(40, 60, 30))
    dark.save(tmp_path / "dark.png")
    assert turnaround.key_colour(tmp_path / "white.png") != "white"
    assert turnaround.key_colour(tmp_path / "dark.png") == "white"
    assert "#ff00ff" in turnaround.prompt("magenta") and "pure white" in turnaround.prompt("white")


def test_key_coloured_gaps_inside_the_object_stay_open(tmp_path):
    path = _sheet(tmp_path / "sheet.png", background=(255, 0, 255))
    image = Image.open(path)
    # A see-through window in the front view.
    ImageDraw.Draw(image).rectangle((216, 180, 296, 330), fill=(255, 0, 255))
    image.save(path)
    turnaround.ingest(tmp_path / "views", sheet=path)
    sheet = studio_views.Sheet(tmp_path / "views" / "views.npz")
    loops = sheet.outline("front")
    assert [hole for _, hole in loops] == [False, True]
    assert len(loops[0][0]) == 4


def test_measurements_follow_the_rulers(tmp_path):
    turnaround.ingest(tmp_path / "views", sheet=_sheet(tmp_path / "sheet.png"))
    sheet = studio_views.Sheet(tmp_path / "views" / "views.npz")
    assert sheet.size == pytest.approx((0.6, 0.3, 1.0), abs=0.02)
    rows = sheet.spans("front", "v", steps=12)
    assert rows[0][0] < 0.05 and rows[-1][0] > 0.95
    assert all(low == pytest.approx(-0.3, abs=0.01) and high == pytest.approx(0.3, abs=0.01) for _, low, high in rows)
    # A box keeps only what lies inside it.
    upper = sheet.spans("side", "v", box=(-0.5, 0.5, 0.5, 2.0), steps=6)
    assert upper[0][0] >= 0.49
    with pytest.raises(ValueError, match="Nothing is drawn"):
        sheet.region("top", box=(2.0, 2.0, 3.0, 3.0))


def test_form_sections_take_one_extent_from_each_view(tmp_path):
    turnaround.ingest(tmp_path / "views", sheet=_sheet(tmp_path / "sheet.png"))
    sheet = studio_views.Sheet(tmp_path / "views" / "views.npz")
    rings = np.array(studio_views.form_rings(sheet, 2, ("front", None, None), ("side", None, None), 2.0, 8, 16))
    assert rings.shape == (8, 16, 3)
    assert np.ptp(rings[:, :, 0], axis=1) == pytest.approx(0.6, abs=0.02)
    assert np.ptp(rings[:, :, 1], axis=1) == pytest.approx(0.3, abs=0.02)
    with pytest.raises(ValueError, match="does not show"):
        studio_views.form_rings(sheet, 2, ("top", None, None), None, 2.0, 8, 16)


def test_sheet_of_another_object_is_flagged(tmp_path):
    concept = Image.new("RGB", (256, 256), (200, 200, 200))
    ImageDraw.Draw(concept).rectangle((60, 40, 200, 220), fill=BODY)
    concept.save(tmp_path / "concept.png")
    same = turnaround.ingest(tmp_path / "a", sheet=_sheet(tmp_path / "a.png"), concept=tmp_path / "concept.png")
    assert same["consistency"]["conceptPalette"] > 0.9 and same["consistency"]["consistent"]
    other = Image.open(_sheet(tmp_path / "b.png"))
    pixels = np.asarray(other).copy()
    pixels[(pixels == BODY).all(axis=2)] = (190, 120, 40)
    Image.fromarray(pixels).save(tmp_path / "b.png")
    wrong = turnaround.ingest(tmp_path / "b", sheet=tmp_path / "b.png", concept=tmp_path / "concept.png")
    assert wrong["consistency"]["conceptPalette"] < 0.1 and not wrong["consistency"]["consistent"]
    assert "shows this object" in wrong["consistency"]["note"]


def test_frame_and_ground_lines_are_not_part_of_the_object(tmp_path):
    plain = turnaround.ingest(tmp_path / "a", sheet=_sheet(tmp_path / "a.png"))
    path = _sheet(tmp_path / "b.png")
    image = Image.open(path)
    draw = ImageDraw.Draw(image)
    # Dividers through the middle, a frame, and a ground line under three of the views.
    draw.line((0, 511, 1023, 511), fill=(30, 30, 30), width=5)
    draw.line((511, 0, 511, 1023), fill=(30, 30, 30), width=5)
    draw.rectangle((0, 0, 1023, 1023), outline=(30, 30, 30), width=4)
    for x0, y in ((40, 408), (552, 408), (40, 920)):
        draw.line((x0, y, x0 + 430, y), fill=(60, 40, 80), width=4)
    image.save(path)
    ruled = turnaround.ingest(tmp_path / "b", sheet=path)
    assert ruled["dimensions"] == pytest.approx(plain["dimensions"], abs=0.02)
    assert ruled["consistency"]["consistent"]


def test_wide_side_by_side_views_are_not_mistaken_for_divider_lines(tmp_path):
    """Two wide drawings side by side (>85% combined width) with a center gap stay intact."""
    path = tmp_path / "wide_sheet.png"
    image = Image.new("RGB", (1024, 1024), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    # Each cell spans ~46% of total width (combined ~92% > 85%), separated by a clean center gap.
    cells = [
        (20, 120, 488, 490),   # front
        (536, 120, 1004, 490), # side
        (20, 632, 488, 1002),  # back
        (536, 536, 1004, 1004),# top
    ]
    for x0, y0, x1, y1 in cells:
        draw.rectangle((x0, y0, x1, y1), fill=(70, 110, 160))
        # Wide lower base flange on every view
        draw.rectangle((x0 - 8, y1 - 45, x1 + 8, y1), fill=(110, 170, 220))
    image.save(path)
    res = turnaround.ingest(tmp_path / "out", sheet=path)
    data = np.load(res["dataPath"])
    # No horizontal band should be wiped out inside the front or side silhouettes.
    assert data["mask_front"].mean(axis=1).min() > 0.5
    assert data["mask_side"].mean(axis=1).min() > 0.5
