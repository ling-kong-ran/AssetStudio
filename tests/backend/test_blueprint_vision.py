"""Measuring a four-view reference sheet and scoring renders against it, whatever the asset is."""

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon import blueprint_vision as bv
from core_daemon.store import Problem

BACKDROP = (246, 248, 252)
QUADRANTS = {"iso": (0, 0, 400, 300), "top": (400, 0, 800, 300), "front": (0, 300, 400, 600), "side": (400, 300, 800, 600)}


def tile(*shapes) -> Image.Image:
    """One view; a shape is a box or a polygon with its colour."""
    image = Image.new("RGB", (400, 300), BACKDROP)
    draw = ImageDraw.Draw(image)
    for points, colour in shapes:
        (draw.polygon if len(points) > 2 else draw.rectangle)(points, fill=colour)
    return image


def sheet(path: Path, views) -> Path:
    """A 2x2 sheet of these views, or of one view four times."""
    image = Image.new("RGB", (800, 600), BACKDROP)
    for name, box in QUADRANTS.items():
        view = views if isinstance(views, Image.Image) else views.get(name)
        if view:
            image.paste(view, box[:2])
    image.save(path)
    return path


def renders(reference: Path, folder: Path, **changed) -> dict[str, str]:
    """The views of a sheet as single pictures, some of them changed."""
    paths = {}
    with Image.open(reference) as image:
        for name, box in QUADRANTS.items():
            view = image.crop(box)
            paths[name] = str(folder / f"render_{name}.png")
            changed.get(name, lambda same: same)(view).save(paths[name])
    return paths


@pytest.fixture
def reference(tmp_path):
    """A grey hull with a warm deck, a violet stripe and two dark seams."""
    return sheet(tmp_path / "reference.png", tile(
        ([(60, 150), (160, 95), (340, 120), (340, 185), (160, 205)], (180, 178, 182)),
        ([(120, 125), (300, 175)], (198, 128, 48)),
        ([(230, 110), (325, 125)], (112, 72, 185)),
        ([(189, 100), (191, 200)], (48, 48, 56)),
        ([(249, 105), (251, 195)], (48, 48, 56)),
    ))


# ---------------------------------------------------------------- foreground


@pytest.mark.parametrize("bg, tint", [(104, [55, 50, 27]), (190, [70, 70, 70]), (250, [54, 68, 75])])
def test_soft_shadows_only_outside_solid_edges(bg, tint):
    y, x = np.ogrid[:160, :224]
    falloff = np.clip((62 - np.hypot(x - 133, y - 91)) / 21, 0, 1)
    pixels = np.rint(bg - falloff[..., None] * np.array(tint)).astype(np.uint8)
    pixels[34:124, 45:120] = [bg - int(t) for t in tint]
    pixels[34:124, 116:120] = [235, 200, 120]
    pixels[34:124, 45:49] = [230, 225, 214]
    pixels[34:38, 45:120] = [240, 230, 198]
    pixels[120:124, 45:120] = [195, 174, 129]
    mask = bv._foreground_mask(Image.fromarray(pixels))
    assert not mask[90, 160]  # exterior floor
    assert mask[45:118, 52:114].all()  # the exact same pigment behind a contour


def test_crisp_dark_solid_and_through_hole_survive():
    pixels = np.full((140, 180, 3), 126, np.uint8)
    pixels[20:120, 24:146] = [65, 73, 88]
    pixels[42:90, 60:100] = 126
    mask = bv._foreground_mask(Image.fromarray(pixels))
    assert mask.sum() == 100 * 122 - 48 * 40
    assert mask[35, 64] and not mask[50, 75]


def test_near_background_paint_does_not_cut_a_false_hole():
    pixels = np.full((160, 200, 3), 120, np.uint8)
    pixels[14:-14, 20:-20] = [52, 78, 195]
    pixels[45:52, 70:72] = [116, 122, 123]
    pixels[68:73, 67:72] = pixels[71, 88:96] = 120
    pixels[42:47, 131:135] = 121
    mask = bv._foreground_mask(Image.fromarray(pixels))
    assert mask[45:52, 70:72].all()
    assert not mask[68:73, 67:72].any() and not mask[71, 88:96].any() and not mask[42:47, 131:135].any()


def test_captions_at_the_border_are_dropped_but_detached_parts_stay():
    mask = np.zeros((221, 201), dtype=bool)
    mask[6:16, 22:166] = mask[40:190, 22:102] = mask[64:168, 125:168] = True
    filtered = bv._largest_island_mask(mask)
    assert not filtered[6:16].any() and filtered[60, 62] and filtered[120, 142]


def test_empty_and_tiny_pictures_and_diagonal_gaps_are_handled():
    assert bv._exterior_flood_fill(np.eye(9, dtype=bool)).sum() == 2  # the fill does not pass a corner
    assert not bv._exterior_flood_fill(np.empty((0, 2), dtype=bool)).size
    assert not bv._largest_island_mask(np.zeros((5, 5), dtype=bool)).any()
    assert bv._foreground_mask(Image.new("RGB", (3, 3), (245, 245, 245)), is_ref=True).shape == (3, 3)


# ---------------------------------------------------------------- measuring a sheet


def test_a_sheet_is_measured_and_its_own_views_match_it(tmp_path, reference):
    result = bv.analyze_4view_blueprint(str(reference), samples=17, out_debug_path=str(tmp_path / "debug.png"))
    assert (tmp_path / "debug.png").is_file() and "cameraAngles" in result
    assert result["views"]["top"]["detected"] is True and result["views"]["side"]["detected"] is True
    assert len(result["views"]["side"]["zTopCurve"]) == 17
    assert {"neutralBase", "chroma_amber", "chroma_violet"} <= set(result["materialPalette"])
    diff = bv.compute_dual_layer_diff(renders(reference, tmp_path), str(reference), tmp_path / "diff.png", tile_size=320)
    assert (tmp_path / "diff.png").is_file() and diff["contractViolations"] == []
    assert diff["orthoSilhouetteIoU"] >= 97 and diff["orthoInteriorEdgeRecall"] >= 90 and diff["orthoColorMatchPct"] >= 95


@pytest.mark.parametrize("axis", ["-y", "+y", "+x", "-x"])
def test_the_measures_are_given_in_the_frame_of_the_caller(reference, axis):
    frame = {"target_length": 6.0, "forward_axis": axis, "forward_origin": -3.0, "z_origin": 0.1}
    anchors = bv.extract_semantic_anchors(str(reference), **frame)
    assert anchors["coordinateFrame"] == {"targetLength": 6.0, "forwardAxis": axis, "forwardOrigin": -3.0, "zOrigin": 0.1}
    assert {name: len(rows) for name, rows in anchors["envelopeMeters"].items()} == dict.fromkeys(
        ("sideZTopM", "sideZBotM", "topHalfWidthM", "frontHalfWidthByZM"), 25)
    zone = anchors["topPrimaryZone"]
    assert zone["forwardStartM"] < zone["forwardEndM"] and zone["maxHalfWidthM"] > 0
    assert bv.analyze_4view_blueprint(str(reference), samples=17, **frame)["semanticAnchors"]["coordinateFrame"] == anchors["coordinateFrame"]


@pytest.mark.parametrize("axis", ["+Y", "+z", "diagonal"])
def test_an_unknown_forward_axis_is_refused(reference, axis):
    with pytest.raises(ValueError, match="forward_axis"):
        bv.extract_semantic_anchors(str(reference), target_length=4.5, forward_axis=axis)


def test_a_failed_camera_estimate_is_a_warning_of_the_result(reference, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("camera probe exploded")

    monkeypatch.setattr(bv, "estimate_reference_camera_angles", broken)
    result = bv.analyze_4view_blueprint(str(reference), samples=17, target_length=4.5, forward_axis="-y", forward_origin=-2.25)
    assert any("cameraAngles failed" in warning for warning in result["warnings"])


def test_the_camera_angles_of_a_tilted_view_are_solved_exactly(tmp_path):
    # A box of 240 x 144 x 96 seen at 42 degrees azimuth and 28 degrees elevation: its long side rises by atan(cot 42 * sin 28).
    slope, grey = math.radians(27.54), (150, 150, 155)
    along, across = np.array([math.cos(slope), -math.sin(slope)]) * 110, np.array([math.sin(slope), math.cos(slope)]) * 45
    corners = [tuple((np.array([200, 150]) + a * along + b * across).tolist()) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    path = sheet(tmp_path / "tilted.png", {
        "top": tile(([(80, 78), (320, 222)], grey)), "side": tile(([(80, 102), (320, 198)], grey)),
        "front": tile(([(128, 94), (272, 206)], grey)), "iso": tile((corners, grey))})
    angles = bv.estimate_reference_camera_angles(str(path))
    assert 34 <= angles["isoAzimuthDeg"] <= 52 and 2 <= angles["frontElevationDeg"] <= 12, angles


def test_outlines_are_sampled_along_each_view(reference):
    hull = bv.extract_visual_hull_polygons(str(reference), samples=24)["views"]
    assert min(len(hull["top"]["polyXY"]), len(hull["side"]["polyYZ"]), len(hull["front"]["polyXZ"])) >= 16
    curves = bv.extract_silhouette_envelope_curves(str(reference), samples=64)
    top, above, below = curves["top"]["halfWidthByU"], curves["side"]["zTopByU"], curves["side"]["zBotByU"]
    assert [len(rows) for rows in (top, above, below, curves["front"]["halfWidthByV"])] == [64] * 4 and curves["samples"] == 64
    assert max(v for _, v in top) > 0.15 and max(v for _, v in above) > 0.30 and min(v for _, v in below) < 0.05


def test_the_bundle_for_fitting_holds_masks_edges_and_accents_of_every_view(tmp_path, reference):
    info = bv.build_autofit_ref_bundle(str(reference), tmp_path / "bundle.npz", size=192)
    assert info["size"] == 192 and info["detected"] == {"top": True, "side": True, "front": True, "iso": True}
    assert "frontElevationDeg" in info["cameraAngles"] and info["chromaticPrototypes"]["side"]
    with np.load(info["bundleNpzPath"]) as data:
        expected = {f"{kind}_{view}" for view in ("top", "side", "front") for kind in ("mask", "edge", "edge_raw", "accent0", "accent1", "dark")}
        assert expected | {"mask_iso"} <= set(data.files) and all(data[name].shape == (192, 192) for name in expected | {"mask_iso"})
        assert all((data[f"mask_{view}"] > 0).sum() > 100 for view in ("top", "side", "front", "iso"))


# ---------------------------------------------------------------- textures taken from the sheet


def test_projection_maps_carry_the_edge_colour_into_the_transparent_part(tmp_path, reference):
    result = bv.prepare_triview_projection_maps(str(reference), tmp_path / "maps", bleed_iters=10, delight_strength=0.45)
    assert set(result["maps"]) == {"top", "side", "front"} and result["delightStrength"] == 0.45
    for path in result["maps"].values():
        with Image.open(path) as image:
            assert image.mode == "RGBA" and image.size[0] >= 256 and image.size[1] >= 100
            pixels = np.array(image)
        hidden = pixels[pixels[:, :, 3] == 0][:, :3]
        assert len(hidden) > 100 and hidden.mean() > 80  # black there would bleed into the mipmaps
    four = bv.prepare_triview_projection_maps(str(reference), tmp_path / "four", bleed_iters=8, include_iso=True)["maps"]
    assert set(four) == {"top", "side", "front", "iso"} and Path(four["iso"]).is_file()


def test_removing_the_light_keeps_the_materials_and_the_seams_apart():
    height, width = 128, 192
    albedo = np.zeros((height, width, 3), dtype=np.float32)
    albedo[:48] = [145, 146, 152]
    albedo[48:92] = [190, 122, 52]
    albedo[92:] = [108, 68, 178]
    albedo[:, 95:97] *= 0.40
    lit = np.clip(albedo * np.linspace(0.65, 1.35, width, dtype=np.float32)[None, :, None], 0, 255)
    even = bv._delight_material_aware(lit, np.ones((height, width), dtype=bool), strength=0.65)
    spread = [float(image[8:40, 12:width - 12].mean(axis=2).std()) for image in (lit, even)]
    assert even.shape == lit.shape and spread[1] < spread[0] * 0.72
    warm, violet = even[56:84, 30:160].mean(axis=(0, 1)), even[98:120, 30:160].mean(axis=(0, 1))
    assert warm[0] - warm[2] > 60 and violet[2] - violet[1] > 40
    assert even[12:36, 95:97].mean() < even[12:36, 84:90].mean() * 0.65


def test_the_light_estimate_stays_usable(reference):
    light = bv.estimate_reference_lighting(str(reference))
    assert -90 <= light["keyAzimuthDeg"] <= 90 and 20 <= light["keyElevationDeg"] <= 75
    assert 0.35 <= light["worldStrength"] <= 1.45 and len(light["worldTintRGB"]) == 3


# ---------------------------------------------------------------- scoring


def test_a_flat_slab_does_not_pass_for_a_round_body_with_the_same_outline(tmp_path):
    def side(profile) -> Image.Image:
        pixels = np.full((300, 400, 3), 246, dtype=np.uint8)
        pixels[90:210, 60:220] = 135
        pixels[90:210, 220:340] = profile
        return Image.fromarray(pixels)

    round_ = np.clip(92 + 96 * np.cos(np.linspace(-1, 1, 120) * 1.35), 85, 200).astype(np.uint8)[:, None, None]
    path = sheet(tmp_path / "round.png", {"side": side(round_)})
    side(142).save(tmp_path / "flat.png")  # the same mean brightness
    result = bv.compute_dual_layer_diff({"side": str(tmp_path / "flat.png")}, str(path), tmp_path / "diff.png", tile_size=384)
    assert result["orthoSilhouetteIoU"] >= 99
    assert any(spot["reason"] == "3d_surface_shading_curvature_mismatch" and spot["u"] >= 0.55
               for spot in result["perView"]["side"]["autoHotspots"])


@pytest.mark.parametrize("colour, name", [((205, 42, 48), "chroma_red"), ((36, 178, 86), "chroma_green"), ((48, 48, 52), None)],
                         ids=["red", "green", "no-colour"])
def test_the_colours_of_any_asset_are_found_and_scored(tmp_path, colour, name):
    def view(bottom: int) -> Image.Image:
        return tile(([(35, 115), (365, 200)], (168, 168, 172)), ([(190, 115), (340, 115), (332, bottom), (202, bottom)], colour))

    reference = sheet(tmp_path / "sheet.png", view(158))
    palette = bv.analyze_4view_blueprint(str(reference), samples=17)["materialPalette"]
    assert "neutralBase" in palette and [key for key in palette if key.startswith("chroma_")] == ([name] if name else [])
    scores = []
    for bottom in (158, 130):
        view(bottom).save(tmp_path / "side.png")
        scores.append(bv.compute_dual_layer_diff({"side": str(tmp_path / "side.png")}, str(reference), tmp_path / "diff.png", tile_size=320))
    assert scores[0]["contractViolations"] == [] and scores[0]["overallScore"] >= 95
    assert scores[1]["orthoColorMatchPct"] < scores[0]["orthoColorMatchPct"]


# ---------------------------------------------------------------- the critic

PROVIDERS = ("_call_byok_vlm_critic", "_call_ollama_vlm_critic", "_call_program_critic")


def reviewer(score):
    parsed = {"criticScore": score, "verdict": "ok", "defects": []}
    return lambda *args, **kwargs: ({"criticMode": "byok_gemini", "criticModel": "some-model", "parsed": parsed}, "ok")


def test_the_measured_critic_needs_no_model_and_one_that_was_asked_for_is_not_replaced(tmp_path, reference, monkeypatch):
    def squashed(view: Image.Image) -> Image.Image:
        canvas = Image.new("RGB", view.size, BACKDROP)
        canvas.paste(view.resize((400, 170)), (0, 65))
        return canvas

    views = renders(reference, tmp_path, front=squashed)
    diff = bv.compute_dual_layer_diff(views, str(reference), tmp_path / "diff.png", tile_size=320)
    closeup = bv.build_microscope_audit_sheet(views, str(reference), tmp_path / "closeup.png", tile_size=320, cell_size=220)
    assert Path(closeup["microscopeSheetPath"]).is_file() and {"SIDE_LEFT", "SIDE_CENTER", "SIDE_RIGHT"} <= set(closeup["zones"])

    def audit(provider):
        return bv.run_adversarial_critic_audit(closeup["microscopeSheetPath"], diff["dualDiffSheetPath"], critic_provider=provider,
                                               dual_diff=diff, microscope=closeup)

    local = audit("local_cv")
    assert local["criticMode"] == "local_cv_critic" and local["criticScore"] is not None
    assert local["passed"] is False and local["defects"]
    for provider in PROVIDERS[:2]:
        monkeypatch.setattr(bv, provider, lambda *args, **kwargs: (None, "not set up"))
    monkeypatch.setattr(bv, PROVIDERS[2], lambda images, program, *args, **kwargs: (None, f"{program} expired"))
    for asked, tiers in (("auto", ["byok", "ollama", "claude", "codex"]), ("codex", ["codex"])):
        with pytest.raises(Problem, match="codex expired") as refused:  # what each of them replied
            audit(asked)
        assert refused.value.status == 502 and refused.value.code == "CRITIC_NO_SCORE"
        assert [row["tier"] for row in refused.value.extra["providerTrace"]] == tiers
    # A model that is pleased cannot talk a measured failure away.
    monkeypatch.setattr(bv, PROVIDERS[0], reviewer(99.5))
    fused = audit("auto")
    assert fused["criticMode"] == "byok_gemini" and fused["passed"] is False
    assert fused["criticScore"] <= local["criticScore"] + 12


def test_no_model_is_asked_without_a_provider_and_an_unusable_score_or_name_is_an_error(tmp_path, monkeypatch):
    picture = tmp_path / "any.png"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(picture)
    measured = {"overallScore": 80.0, "passed": False}
    for provider in PROVIDERS:
        monkeypatch.setattr(bv, provider, lambda *args, **kwargs: pytest.fail("a model was asked"))
    assert bv.run_adversarial_critic_audit(picture, critic_provider="", dual_diff=measured)["criticMode"] == "local_cv_critic"
    monkeypatch.setattr(bv, PROVIDERS[0], reviewer(None))
    with pytest.raises(Problem, match="invalid_critic_score"):
        bv.run_adversarial_critic_audit(picture, critic_provider="byok", dual_diff=measured)
    with pytest.raises(Problem, match="local_cv, byok, ollama, claude, codex, auto") as unknown:
        bv.run_adversarial_critic_audit(picture, critic_provider="gemini")
    assert unknown.value.status == 422
