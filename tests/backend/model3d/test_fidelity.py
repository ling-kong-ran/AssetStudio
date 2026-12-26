"""Tests for core_daemon.fidelity: split geometry/appearance/structure scoring and the reference ceiling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core_daemon.blueprint_vision import _foreground_mask, _sheet_split_lines
from core_daemon.fidelity import (
    _rows_meet,
    fidelity_report,
    hull_alignment,
    load_reference_views,
    reference_ceiling,
    reference_check,
    score_geometry_masks,
)

BG = (246, 248, 252)


def _shape(nL: int = 140, nW: int = 56, nH: int = 60, *, hole: bool = True, tower: bool = True, stretch_l: float = 1.0) -> np.ndarray:
    """Asymmetric voxel 'vehicle': tapered hull, an off-centre tower and a through-hole handle at the rear."""
    nL2 = int(round(nL * stretch_l))
    V = np.zeros((nL2 + 8, nW + 8, nH + 8), dtype=bool)
    o = 4
    for li in range(nL2):
        u = li / max(1, nL2 - 1)
        hw = (0.25 + 0.75 * np.sin(np.pi * min(1.0, u * 1.25 + 0.05)) ** 0.6) * nW / 2.0
        top = int((0.35 + 0.25 * u) * nH)
        w0, w1 = int(nW / 2 - hw), int(nW / 2 + hw)
        V[o + li, o + w0 : o + w1, o : o + top] = True
    if tower:
        l0, l1 = int(0.55 * nL2), int(0.75 * nL2)
        V[o + l0 : o + l1, o + int(0.3 * nW) : o + int(0.6 * nW), o : o + nH] = True
    if hole:
        # rear handle: a frame standing above the hull with a window through it (visible from the side)
        l0, l1 = int(0.04 * nL2), int(0.22 * nL2)
        z0, z1 = int(0.30 * nH), int(0.80 * nH)
        V[o + l0 : o + l1, o + int(0.42 * nW) : o + int(0.58 * nW), o + z0 : o + z1] = True
        V[o + l0 + 5 : o + l1 - 5, :, o + z0 + 6 : o + z1 - 6] = False
    return V


def _views(V: np.ndarray) -> dict[str, np.ndarray]:
    return {"top": V.any(2).T, "side": V.any(1).T[::-1], "front": V.any(0).T[::-1]}


def test_front_down_ceiling_matches_legacy_hull_and_returns_diagnostics_in_input_frame():
    masks = _views(_shape())
    legacy = reference_ceiling(masks, grid=64)
    down = reference_ceiling({**masks, "top": np.rot90(masks["top"])}, grid=64, top_front="down")
    for key in ("dimensionsRatio", "crossViewAspectErrorPct", "geometryCeiling", "flips"):
        assert legacy[key] == down[key]
    for drawn, original in zip(down["_hull"]["top"], legacy["_hull"]["top"]):
        assert np.array_equal(drawn, np.rot90(original))


def _colorize(mask: np.ndarray, body=(150, 152, 160), accent=(190, 60, 50), gain: float = 1.0) -> Image.Image:
    h, w = mask.shape
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:] = BG
    yy = np.linspace(1.08, 0.86, h)[:, None, None]
    col = np.where((np.arange(w) > 0.45 * w)[None, :, None], np.array(accent, np.float32), np.array(body, np.float32))
    col = np.broadcast_to(col, (h, w, 3)) * yy * gain
    arr[mask] = np.clip(col[mask], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def _place(img: Image.Image, scale: float, box: tuple[int, int], offset: tuple[int, int] = (0, 0)) -> Image.Image:
    w, h = img.size
    im = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.NEAREST)
    canvas = Image.new("RGB", box, BG)
    canvas.paste(im, ((box[0] - im.width) // 2 + offset[0], (box[1] - im.height) // 2 + offset[1]))
    return canvas


def _sheet(views: dict[str, np.ndarray], path: Path, scales=None, colorize_kw=None) -> Path:
    scales = scales or {"top": 2.0, "side": 2.2, "front": 2.6}
    qw, qh = 420, 320
    sheet = Image.new("RGB", (qw * 2, qh * 2), BG)
    kw = colorize_kw or {}
    sheet.paste(_place(_colorize(views["side"], **kw), 1.6, (qw, qh)), (0, 0))  # iso slot (unused by geometry)
    sheet.paste(_place(_colorize(views["top"], **kw), scales["top"], (qw, qh)), (qw, 0))
    sheet.paste(_place(_colorize(views["front"], **kw), scales["front"], (qw, qh)), (0, qh))
    sheet.paste(_place(_colorize(views["side"], **kw), scales["side"], (qw, qh)), (qw, qh))
    sheet.save(path)
    return path


def _renders(views: dict[str, np.ndarray], out_dir: Path, scale: float = 2.4, **kw) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, m in views.items():
        p = out_dir / f"{k}.png"
        _place(_colorize(m, **kw), scale, (640, 480), offset=(17, -9)).save(p)
        paths[k] = str(p)
    return paths


def test_same_geometry_scores_near_full_and_reference_is_consistent(tmp_path: Path):
    V = _shape()
    ref = _sheet(_views(V), tmp_path / "ref.png")
    rep = fidelity_report(ref, _renders(_views(V), tmp_path / "r"), out_sheet_path=tmp_path / "sheet.png")
    assert rep["geometryScore"] >= 96.0, rep["summary"]
    assert rep["structureScore"] >= 95.0
    assert rep["appearanceScore"] >= 85.0
    assert rep["reference"]["available"] is True
    assert rep["reference"]["verdict"] == "consistent", rep["reference"]
    assert rep["reference"]["geometryCeiling"] >= 95.0
    assert rep["reference"]["crossViewAspectErrorPct"] < 3.0
    assert Path(rep["sheetPath"]).is_file()


def test_geometry_score_drops_monotonically_with_proportion_error(tmp_path: Path):
    ref_views = _views(_shape())
    scores = []
    for s in (1.0, 1.03, 1.08, 1.16):
        cand = _views(_shape(stretch_l=s))
        scores.append(np.mean([score_geometry_masks(ref_views[k], cand[k], view=k)["score"] for k in ("top", "side")]))
    assert scores[0] > scores[1] > scores[2] > scores[3], scores
    assert scores[0] >= 97.0 and scores[3] < 85.0, scores


def test_ceiling_flags_cross_view_inconsistency(tmp_path: Path):
    views = _views(_shape())
    ok = reference_check(_sheet(views, tmp_path / "ok.png"))
    # Front view drawn 30% too wide: no single 3D shape satisfies all three views any more
    f = views["front"]
    wide = np.asarray(Image.fromarray(f.astype(np.uint8) * 255).resize((int(f.shape[1] * 1.3), f.shape[0]), Image.NEAREST)) > 127
    bad = reference_check(_sheet({**views, "front": wide}, tmp_path / "bad.png"), out_sheet_path=tmp_path / "bad_sheet.png")
    assert ok["verdict"] == "consistent"
    assert bad["verdict"] != "consistent", bad
    assert bad["geometryCeiling"] < ok["geometryCeiling"] - 4.0, (ok["geometryCeiling"], bad["geometryCeiling"])
    assert bad["crossViewAspectErrorPct"] > 8.0
    assert Path(bad["sheetPath"]).is_file()


def _gap_shape() -> np.ndarray:
    """Two separate blocks along the length: a mirrored top view no longer lines up with the side view."""
    V = np.zeros((150, 70, 70), dtype=bool)
    V[5:55, 5:65, 5:62] = True     # tall, wide rear block
    V[80:145, 22:48, 5:30] = True  # low, narrow front block
    return V


def test_ceiling_resolves_mirrored_top_view(tmp_path: Path):
    views = _views(_gap_shape())
    mirrored = {**views, "top": views["top"][:, ::-1]}
    assert reference_ceiling(mirrored, search=False)["geometryCeiling"] < 90.0  # wrong orientation is inconsistent
    rep = reference_check(_sheet(mirrored, tmp_path / "m.png"))
    assert rep["flips"]["topLengthMirrored"] is True
    assert rep["geometryCeiling"] >= 95.0, rep
    assert tuple(hull_alignment(views)["flip"]) == (False, False)
    # This vehicle fits either way: the drawing stays as it is
    either = _views(_shape())
    assert tuple(hull_alignment({**either, "top": either["top"][:, ::-1]})["flip"]) == (False, False)


def test_split_follows_the_gutter_when_a_view_crosses_the_centre(tmp_path: Path):
    V = _shape()
    views = _views(V)
    qw, qh = 420, 320
    sheet = Image.new("RGB", (qw * 2, qh * 2 + 60), BG)
    sheet.paste(_place(_colorize(views["side"]), 1.6, (qw, qh)), (0, 0))
    top = _place(_colorize(views["top"]), 2.0, (qw, qh + 40))  # taller panel: its part reaches past the centre line
    sheet.paste(top, (qw, 20))
    sheet.paste(_place(_colorize(views["front"]), 2.6, (qw, qh)), (0, qh + 60))
    sheet.paste(_place(_colorize(views["side"]), 2.2, (qw, qh)), (qw, qh + 60))
    # draw a fan-like disc on the top view that hangs below the exact centre row
    ImageDraw.Draw(sheet).ellipse((qw + 160, qh - 40, qw + 260, qh + 30), fill=(120, 90, 180))
    p = tmp_path / "crossing.png"
    sheet.save(p)
    rs, _, _ = _sheet_split_lines(sheet)
    arr = np.asarray(sheet, dtype=np.int16)
    art_rows = np.nonzero((np.abs(arr - np.array(BG)).max(axis=2) > 24).any(axis=1))[0]
    disc_bottom = qh + 30
    bottom_art_top = int(art_rows[art_rows > disc_bottom + 1].min())
    assert disc_bottom < rs < bottom_art_top  # in the blank gutter, below the part that crosses the centre
    side_mask = load_reference_views(p)["side"][1]
    ys, _ = np.nonzero(side_mask)
    # the side panel holds only the side view: no fragment of the disc at its top edge
    assert ys.min() > 20


def test_appearance_tolerates_lighting_but_catches_wrong_colours(tmp_path: Path):
    V = _shape()
    ref = _sheet(_views(V), tmp_path / "ref.png")
    darker = fidelity_report(ref, _renders(_views(V), tmp_path / "dark", gain=0.72), with_ceiling=False)
    recolor = fidelity_report(ref, _renders(_views(V), tmp_path / "hue", body=(70, 150, 90), accent=(60, 90, 200)), with_ceiling=False)
    assert darker["geometryScore"] >= 96.0 and recolor["geometryScore"] >= 96.0
    assert darker["appearanceScore"] >= 85.0, darker["perView"]["side"]["appearance"]
    assert recolor["appearanceScore"] < darker["appearanceScore"] - 15.0, (darker["appearanceScore"], recolor["appearanceScore"])


def test_structure_and_hints_catch_missing_part(tmp_path: Path):
    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    rep = fidelity_report(ref, _renders(_views(_shape(hole=False, tower=False)), tmp_path / "r"), with_ceiling=False)
    side = rep["perView"]["side"]
    assert side["structure"]["refHoles"] >= 1 and side["structure"]["renderHoles"] == 0
    assert rep["structureScore"] < 95.0
    assert rep["geometryScore"] < 90.0
    assert any(h["kind"] == "missing" and h["view"] == "side" for h in rep["hints"]), rep["hints"]


def test_held_out_views_set_the_headline(tmp_path: Path):
    """A model carved from top/side/front matches them by construction; only the unseen iso view counts."""
    V = _shape()
    vw = _views(V)
    ref = _sheet(vw, tmp_path / "ref.png")
    renders = _renders(vw, tmp_path / "r")
    # the sheet's iso slot draws the side view at 1.6x; a squashed copy stands in for a wrong 3D form
    bad_iso = _place(_colorize(vw["side"]), 1.0, (640, 480)).resize((640, 480)).transform(
        (640, 480), Image.AFFINE, (1.0, 0.0, 0.0, 0.0, 1.9, -200.0), fillcolor=BG)
    bad_iso.save(tmp_path / "iso_bad.png")
    renders["iso"] = str(tmp_path / "iso_bad.png")

    rep = fidelity_report(ref, renders, iso_camera_fitted=True, construction_views=["top", "side", "front"], with_ceiling=False)
    assert rep["isoScored"] is True
    assert rep["heldOutViews"] == ["iso"]
    assert rep["constructionViews"] == ["top", "side", "front"]
    assert rep["perView"]["iso"]["role"] == "held_out"
    assert rep["overallScore"] == rep["perView"]["iso"]["overall"]
    assert rep["constructionScore"] >= 90.0
    assert rep["overallScore"] < rep["constructionScore"] - 15.0, rep["summary"]
    assert rep["weights"]["views"] == {"iso": 1.0}


def test_without_named_roles_every_view_counts_and_iso_only_with_a_fitted_camera(tmp_path: Path):
    views = _views(_shape())
    ref = _sheet(views, tmp_path / "ref.png")
    renders = _renders(views, tmp_path / "r")
    renders["iso"] = renders["side"]
    unfitted = fidelity_report(ref, renders, with_ceiling=False)
    assert unfitted["isoScored"] is False and "iso" not in unfitted["perView"]
    each = [unfitted["perView"][k]["geometry"]["score"] for k in ("top", "side", "front")]
    assert abs(unfitted["geometryScore"] - sum(each) / 3) < 0.02
    assert unfitted["heldOutViews"] == [] and unfitted["constructionScore"] is None
    # iso counts twice as much as each orthographic view
    fitted = fidelity_report(ref, renders, iso_camera_fitted=True, with_ceiling=False)
    assert fitted["weights"]["views"] == {"top": 0.2, "side": 0.2, "front": 0.2, "iso": 0.4}


def test_reference_mask_drops_a_dark_cool_cast_shadow_but_keeps_grey_parts():
    w, h = 420, 320
    bg = np.array((240, 242, 250), np.float32)
    shade = np.array((120, 122, 136), np.float32)  # dark core of a studio contact shadow: lum ~123, bluish
    alpha = Image.new("L", (w, h), 0)
    ImageDraw.Draw(alpha).ellipse((60, 160, 370, 300), fill=255)
    # soft like a studio floor shadow (the real ones measure smag 0.03-0.05); a hard-edged one would count as an object
    a = np.asarray(alpha.filter(ImageFilter.GaussianBlur(30)), np.float32)[..., None] / 255.0
    arr = bg * (1 - a) + shade * a
    arr[60:180, 100:300] = (150, 60, 170)  # saturated body, crisp edges
    arr[90:150, 150:250] = (118, 120, 130)  # grey metal panel as dark and cool as the shadow
    m = _foreground_mask(Image.fromarray(arr.astype(np.uint8)), is_ref=True)
    assert m[120, 200] and m[70, 110], "body and its grey panel stay"
    assert not m[230, 215] and not m[200, 120], "the cast shadow under the body is removed"
    assert not m[181:].any()


def test_hull_projections_match_the_carved_voxels():
    """The projections of T & S & F are read off the drawings; they have to equal those of the voxels themselves."""
    rng = np.random.default_rng(5)
    for (length, width, height), filled in (((7, 8, 9), 0.5), ((70, 64, 129), 0.12)):
        top, side, front = (rng.random(shape) < filled for shape in ((length, width), (length, height), (width, height)))
        voxels = top[:, :, None] & side[:, None, :] & front[None, :, :]
        assert np.array_equal(voxels.any(2), top & _rows_meet(side, front))
        assert np.array_equal(voxels.any(1), side & _rows_meet(top, front.T))
        assert np.array_equal(voxels.any(0), front & _rows_meet(top.T, side.T))
        assert voxels.any() and not np.array_equal(voxels.any(2), top)
