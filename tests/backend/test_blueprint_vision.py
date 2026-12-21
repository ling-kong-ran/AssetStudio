from pathlib import Path
from PIL import Image, ImageDraw

from core_daemon.blueprint_vision import (
    analyze_4view_blueprint,
    build_microscope_audit_sheet,
    compute_dual_layer_diff,
    extract_visual_hull_polygons,
)


def _make_mock_4view(path: Path, shift_px: int = 0, tint=(180, 178, 182), add_seams: bool = True) -> Path:
    im = Image.new("RGB", (800, 600), (246, 248, 252))
    draw = ImageDraw.Draw(im)
    # Draw synthetic boat shape in each of the 4 quadrants: iso(TL), top(TR), front(BL), side(BR)
    quads = [(0, 0), (400, 0), (0, 300), (400, 300)]
    for ox, oy in quads:
        # Outer silver hull
        draw.polygon(
            [(ox + 60 + shift_px, oy + 150), (ox + 160, oy + 95), (ox + 340, oy + 120), (ox + 340, oy + 185), (ox + 160, oy + 205)],
            fill=tint,
        )
        # Warm wood deck center
        draw.rectangle((ox + 120, oy + 125, ox + 300, oy + 175), fill=(198, 128, 48))
        # Purple accent stripe
        draw.rectangle((ox + 230, oy + 110, ox + 325, oy + 125), fill=(112, 72, 185))
        if add_seams:
            draw.line((ox + 190, oy + 100, ox + 190, oy + 200), fill=(48, 48, 56), width=3)
            draw.line((ox + 250, oy + 105, ox + 250, oy + 195), fill=(48, 48, 56), width=3)
    im.save(path)
    return path


def test_blueprint_analyze_and_dual_diff(tmp_path: Path):
    ref_p = _make_mock_4view(tmp_path / "ref_4view.png", shift_px=0, add_seams=True)
    dbg_p = tmp_path / "dbg.png"
    res = analyze_4view_blueprint(str(ref_p), samples=17, out_debug_path=str(dbg_p))
    assert dbg_p.is_file()
    assert res["views"]["top"]["detected"] is True
    assert res["views"]["side"]["detected"] is True
    assert len(res["views"]["side"]["zTopCurve"]) == 17
    assert "neutralBase" in res["materialPalette"]
    assert "chroma_amber" in res["materialPalette"]
    assert "chroma_violet" in res["materialPalette"]

    # Build individual render views matching the ref quadrants
    ref_im = Image.open(ref_p)
    views = {}
    for name, box in (("iso", (0, 0, 400, 300)), ("top", (400, 0, 800, 300)), ("front", (0, 300, 400, 600)), ("side", (400, 300, 800, 600))):
        vp = tmp_path / f"render_{name}.png"
        ref_im.crop(box).save(vp)
        views[name] = str(vp)

    diff_p = tmp_path / "diff.png"
    diff_res = compute_dual_layer_diff(views, str(ref_p), diff_p, tile_size=320)
    assert diff_p.is_file()
    assert diff_res["orthoSilhouetteIoU"] >= 97.0
    assert diff_res["orthoInteriorEdgeRecall"] >= 90.0
    assert diff_res["orthoColorMatchPct"] >= 95.0
    assert diff_res["contractViolations"] == []


def test_internal_blue_green_ruler_catches_inverted_height_and_angle_under_identical_silhouette(tmp_path: Path):
    """Astra 6.2 regression gate: keep outer silhouette 100% IDENTICAL while warping rear purple/lower split
    from ~1:1 (blue:green ~1.0) to ~1:3 (blue:green ~0.35) and lower seam slant from ~9 deg to ~24 deg.
    AssetStudio MUST automatically reject (passed=False) and pinpoint the exact ratio & slant errors!
    """
    def _draw_side(purple_bot_y: int, lead_dx: int, seam_dx: int) -> Image.Image:
        im = Image.new("RGB", (400, 300), (246, 248, 252))
        d = ImageDraw.Draw(im)
        # Identical outer hull silhouette (y in [100, 210], x in [40, 360])
        hull = [(40, 165), (90, 100), (360, 100), (335, 160), (295, 210), (95, 210)]
        d.polygon(hull, fill=(172, 170, 175))
        # Rear purple panel (top at y=108, bottom at purple_bot_y, front edge slanted by lead_dx)
        d.polygon(
            [(240, 108), (350, 108), (335, purple_bot_y), (240 + lead_dx, purple_bot_y)],
            fill=(102, 66, 178),
        )
        # Lower stern armor seam below purple panel (from y=purple_bot_y+2 down to y=206, slanted by seam_dx)
        d.line((255, purple_bot_y + 2, 255 - seam_dx, 206), fill=(42, 40, 46), width=4)
        d.line((278, purple_bot_y + 2, 278 - seam_dx, 206), fill=(42, 40, 46), width=4)
        return im

    # Reference: BLUE height ~55px (100->155), GREEN height ~55px (155->210) -> ratio ~1.0; lower seam ~9 deg (dx=9px)
    ref_side = _draw_side(purple_bot_y=155, lead_dx=22, seam_dx=9)
    sheet = Image.new("RGB", (800, 600), (246, 248, 252))
    sheet.paste(ref_side, (400, 300))  # side = bottom-right
    ref_p = tmp_path / "ref_blue_green.png"
    sheet.save(ref_p)

    # Bad Render: IDENTICAL outer silhouette, but purple squashed to y=128 (ratio ~0.34!) and seam slanted 26 deg (dx=38px)!
    bad_side = _draw_side(purple_bot_y=128, lead_dx=4, seam_dx=38)
    bad_p = tmp_path / "bad_side.png"
    bad_side.save(bad_p)

    diff_res = compute_dual_layer_diff({"side": str(bad_p)}, str(ref_p), tmp_path / "bad_diff.png", tile_size=384)
    assert diff_res["orthoSilhouetteIoU"] >= 98.0  # outer silhouette is identical!
    assert diff_res["passed"] is False
    assert len(diff_res["contractViolations"]) >= 2
    joined = " | ".join(diff_res["contractViolations"])
    assert "BLUE:GREEN vertical ratio mismatch" in joined
    assert "zone_bottom too high" in joined
    assert "GREEN lower-seam slant" in joined


def test_shading_curvature_detector_catches_flat_slab_vs_curved_cylinder(tmp_path: Path):
    """User-requested Shape-from-Shading regression gate:
    When Reference is a curved shaded cylinder (bright belly rolling smoothly to dark top/bottom)
    and Render is a flat slab with IDENTICAL outer silhouette and IDENTICAL mean brightness,
    autoHotspots MUST red-box it as '3d_surface_shading_curvature_mismatch'!
    """
    import numpy as np

    # Build 400x300 side view: identical hull rectangle x in [60, 340], y in [90, 210]
    def _make_side(curved_right_half: bool) -> Image.Image:
        arr = np.full((300, 400, 3), 246, dtype=np.uint8)
        # Left half: uniform medium grey on both ref and render
        arr[90:210, 60:220] = 135
        # Right half (stern): curved cylinder shading (mean ~135) vs flat grey slab (constant 135)!
        if curved_right_half:
            yy = np.linspace(-1.0, 1.0, 120)[:, None]
            # Smooth cylindrical highlight across belly (cos profile: 95 at top/bottom -> 185 at mid-belly, mean ~142)
            prof = np.clip(92.0 + 96.0 * np.cos(yy * 1.35), 85, 200).astype(np.uint8)
            arr[90:210, 220:340, :] = prof[:, :, None]
        else:
            # Flat vertical slab with IDENTICAL mean luminance ~142!
            arr[90:210, 220:340, :] = 142
        return Image.fromarray(arr)

    sheet = Image.new("RGB", (800, 600), (246, 248, 252))
    sheet.paste(_make_side(True), (400, 300))
    ref_p = tmp_path / "ref_cyl_shading.png"
    sheet.save(ref_p)

    flat_p = tmp_path / "flat_slab_render.png"
    _make_side(False).save(flat_p)

    res = compute_dual_layer_diff({"side": str(flat_p)}, str(ref_p), tmp_path / "shading_diff.png", tile_size=384)
    assert res["orthoSilhouetteIoU"] >= 99.0  # identical silhouette!
    hotspots = res["perView"]["side"]["autoHotspots"]
    assert len(hotspots) >= 1
    assert any(h["reason"] == "3d_surface_shading_curvature_mismatch" and h["u"] >= 0.55 for h in hotspots)


def test_microscope_sheet_and_visual_hull_polygons(tmp_path: Path):
    ref_p = _make_mock_4view(tmp_path / "ref_vh.png")
    ref_im = Image.open(ref_p)
    views = {}
    for name, box in (("iso", (0, 0, 400, 300)), ("top", (400, 0, 800, 300)), ("front", (0, 300, 400, 600)), ("side", (400, 300, 800, 600))):
        vp = tmp_path / f"v_{name}.png"
        ref_im.crop(box).save(vp)
        views[name] = str(vp)

    ms = build_microscope_audit_sheet(views, str(ref_p), tmp_path / "micro_4x.png", tile_size=320, cell_size=220)
    assert Path(ms["microscopeSheetPath"]).is_file()
    assert "SIDE_LEFT" in ms["zones"]
    assert "SIDE_CENTER" in ms["zones"]
    assert "SIDE_RIGHT" in ms["zones"]

    vh = extract_visual_hull_polygons(str(ref_p), samples=24)
    assert len(vh["views"]["top"]["polyXY"]) >= 16
    assert len(vh["views"]["side"]["polyYZ"]) >= 16
    assert len(vh["views"]["front"]["polyXZ"]) >= 16


def test_critic_audit_works_without_gpt_or_cloud_and_enforces_dual_gate(tmp_path: Path, monkeypatch):
    """Prove AssetStudio's critic_audit NEVER breaks when GPT/Codex expires or offline:
    1) Pure local_cv_critic produces quantitative score + structured P0/P1 defects;
    2) Dual-gate fusion prevents any VLM from inflating a pass over CV/ruler failures.
    """
    from core_daemon import blueprint_vision as bv

    ref_p = _make_mock_4view(tmp_path / "ref_no_gpt.png")
    ref_im = Image.open(ref_p)
    views = {}
    for name, box in (("iso", (0, 0, 400, 300)), ("top", (400, 0, 800, 300)), ("front", (0, 300, 400, 600)), ("side", (400, 300, 800, 600))):
        vp = tmp_path / f"v_{name}.png"
        crop = ref_im.crop(box)
        if name == "front":
            # Squash front view vertically on a white canvas to simulate a P0 proportion error
            sq = crop.resize((400, 170))
            canvas = Image.new("RGB", (400, 300), (245, 245, 248))
            canvas.paste(sq, (0, 65))
            crop = canvas
        crop.save(vp)
        views[name] = str(vp)

    dd = compute_dual_layer_diff(views, str(ref_p), tmp_path / "dd_nogpt.png", tile_size=320)
    ms = build_microscope_audit_sheet(views, str(ref_p), tmp_path / "ms_nogpt.png", tile_size=320, cell_size=220)

    # 1. Pure offline local_cv mode (ZERO GPT, ZERO API, ZERO CLI)
    res_local = bv.run_adversarial_critic_audit(
        ms["microscopeSheetPath"],
        dd["dualDiffSheetPath"],
        critic_provider="local_cv",
        dual_diff=dd,
        microscope=ms,
    )
    assert res_local["criticMode"] == "local_cv_critic"
    assert res_local["criticScore"] is not None
    assert res_local["passed"] is False
    assert len(res_local["defects"]) >= 1

    # 2. Simulate GPT/Codex expired + Ollama down + Claude down -> auto gracefully falls back to local_cv_critic
    monkeypatch.setattr(bv, "_call_byok_vlm_critic", lambda *a, **k: (None, "no_byok"))
    monkeypatch.setattr(bv, "_call_ollama_vlm_critic", lambda *a, **k: (None, "ollama_down"))
    monkeypatch.setattr(bv, "_call_claude_cli_critic", lambda *a, **k: (None, "claude_down"))
    monkeypatch.setattr(bv, "_call_codex_cli_critic", lambda *a, **k: (None, "codex_expired_401"))
    res_fallback = bv.run_adversarial_critic_audit(
        ms["microscopeSheetPath"],
        dd["dualDiffSheetPath"],
        critic_provider="auto",
        dual_diff=dd,
        microscope=ms,
    )
    assert res_fallback["criticMode"] == "local_cv_critic"
    assert any(t["tier"] == "codex" and "expired" in t["status"] for t in res_fallback["providerTrace"])
    assert res_fallback["criticScore"] == res_local["criticScore"]

    # 3. Dual-gate fusion: even if a mocked VLM hallucinates 99.5, CV failure clamps score & blocks pass!
    monkeypatch.setattr(
        bv,
        "_call_byok_vlm_critic",
        lambda *a, **k: ({"criticMode": "byok_gemini", "criticModel": "gemini-2.5-pro", "parsed": {"criticScore": 99.5, "verdict": "ok", "defects": []}}, "ok"),
    )
    res_fused = bv.run_adversarial_critic_audit(
        ms["microscopeSheetPath"],
        dd["dualDiffSheetPath"],
        critic_provider="auto",
        dual_diff=dd,
        microscope=ms,
    )
    assert res_fused["criticMode"] == "byok_gemini"
    assert res_fused["passed"] is False
    assert res_fused["criticScore"] <= res_local["criticScore"] + 12.0


def test_estimate_reference_camera_angles_detects_front_pitch(tmp_path: Path):
    from core_daemon import blueprint_vision as bv

    ref_p = _make_mock_4view(tmp_path / "ref_angles.png")
    ang = bv.estimate_reference_camera_angles(str(ref_p))
    assert "frontElevationDeg" in ang
    assert "isoAzimuthDeg" in ang
    assert 0.0 <= ang["frontElevationDeg"] <= 20.0
    assert 20.0 <= ang["isoAzimuthDeg"] <= 70.0


def test_prepare_triview_projection_maps_creates_bleed_padded_rgba(tmp_path: Path):
    import numpy as np
    from core_daemon import blueprint_vision as bv

    ref_p = _make_mock_4view(tmp_path / "ref_tvp.png")
    res = bv.prepare_triview_projection_maps(str(ref_p), tmp_path / "tvp_out", bleed_iters=10)
    assert set(res["maps"].keys()) == {"top", "side", "front"}
    for k, fp in res["maps"].items():
        with Image.open(fp) as im:
            assert im.mode == "RGBA"
            assert im.size[0] >= 256 and im.size[1] >= 100
            arr = np.array(im)
            # P0-1 regression gate: transparent pixels (alpha==0) MUST preserve edge-bleed RGB (NOT wiped to black 0,0,0!)
            trans_rgb = arr[arr[:, :, 3] == 0][:, :3]
            assert len(trans_rgb) > 100
            assert float(trans_rgb.mean()) > 80.0


def test_extract_semantic_anchors_and_analyze_integration(tmp_path: Path):
    from core_daemon import blueprint_vision as bv

    ref_p = _make_mock_4view(tmp_path / "ref_anchors.png")
    with Image.open(ref_p) as im0:
        im = im0.copy()
    draw = ImageDraw.Draw(im)
    # Add two bright patches on SIDE (bottom-right: ox=400, oy=300)
    draw.rectangle((400 + 165, 300 + 106, 400 + 185, 300 + 114), fill=(242, 182, 72))
    draw.rectangle((400 + 235, 300 + 106, 400 + 255, 300 + 114), fill=(242, 182, 72))
    # Add a dark patch in lower-mid flank on SIDE
    draw.rectangle((400 + 215, 300 + 150, 400 + 235, 300 + 168), fill=(32, 32, 36))
    # Add a neutral patch on TOP (top-right: ox=400, oy=0)
    draw.rectangle((400 + 132, 0 + 144, 400 + 150, 0 + 156), fill=(156, 156, 160))
    im.save(ref_p)

    anc = bv.extract_semantic_anchors(str(ref_p), asset_len=6.0, y_origin=-3.0, z_origin=0.1)
    assert anc["coordinateFrame"] == {"assetLen": 6.0, "yOrigin": -3.0, "zOrigin": 0.1}
    assert len(anc["envelopeMeters"]["sideZTopM"]) == 25
    assert len(anc["envelopeMeters"]["topHalfWidthM"]) == 25
    assert len(anc["envelopeMeters"]["frontHalfWidthByZM"]) == 25
    assert set(anc) == {"coordinateFrame", "envelopeMeters", "chromaticZones", "topPrimaryZone"}
    assert len(anc["chromaticZones"]) >= 1
    top = anc["topPrimaryZone"]
    assert set(top) == {"zoneName", "uRange", "yStartM", "yEndM", "maxHalfWidthM"}
    assert top["yStartM"] < top["yEndM"] and top["maxHalfWidthM"] > 0

    bp = analyze_4view_blueprint(str(ref_p), samples=17, asset_len=6.0, y_origin=-3.0, z_origin=0.1)
    assert "cameraAngles" in bp
    assert "semanticAnchors" in bp
    assert bp["semanticAnchors"]["coordinateFrame"]["assetLen"] == 6.0


def test_build_autofit_ref_bundle_exports_compact_npz(tmp_path: Path):
    import numpy as np
    from core_daemon import blueprint_vision as bv

    ref_p = _make_mock_4view(tmp_path / "ref_bundle.png")
    npz_p = tmp_path / "bundle.npz"
    info = bv.build_autofit_ref_bundle(str(ref_p), npz_p, size=192)
    assert Path(info["bundleNpzPath"]).is_file()
    assert info["size"] == 192
    assert info["detected"] == {"top": True, "side": True, "front": True, "iso": True}
    assert "frontElevationDeg" in info["cameraAngles"]
    assert isinstance(info["sideRulers"], list)
    assert len(info["sideRulers"]) >= 1
    with np.load(npz_p) as data:
        for vk in ("top", "side", "front"):
            for prefix in ("mask", "edge", "edge_raw", "accent0", "accent1", "dark"):
                k = f"{prefix}_{vk}"
                assert k in data.files
                assert data[k].shape == (192, 192)
            assert int((data[f"mask_{vk}"] > 0).sum()) > 100
        assert "mask_iso" in data.files
        assert data["mask_iso"].shape == (192, 192)
        assert int((data["mask_iso"] > 0).sum()) > 100
    assert "chromaticPrototypes" in info and len(info["chromaticPrototypes"]["side"]) >= 1


def test_review_p0_regressions_critic_default_iso_math_and_tiny_masks(tmp_path: Path, monkeypatch):
    """Verify clean-context review P0 fixes:
    1. Empty/None critic_provider stays strictly on zero-LLM 'local_cv' (never escapes to 'auto')!
    2. Non-numeric VLM criticScore falls back cleanly to 'local_cv' without crashing!
    3. Exact ISO projection solver returns accurate azimuth for 3/4 tilted iso views (not 64 deg error)!
    4. Tiny 3x3 crops do not crash _foreground_mask!
    """
    import math
    from core_daemon import blueprint_vision as bv

    # 1 & 2. critic_provider="" / None stays on local_cv; bad VLM score falls back cleanly
    called = []
    monkeypatch.setattr(bv, "_call_byok_vlm_critic", lambda *a, **k: (called.append("byok") or (None, "no")))
    dummy_img = tmp_path / "dummy.png"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(dummy_img)
    r_none = bv.run_adversarial_critic_audit(dummy_img, critic_provider="", dual_diff={"overallScore": 80.0, "passed": False})
    assert r_none["criticMode"] == "local_cv_critic"
    assert called == []

    monkeypatch.setattr(
        bv,
        "_call_byok_vlm_critic",
        lambda *a, **k: ({"criticMode": "byok_gemini", "criticModel": "x", "parsed": {"criticScore": None, "verdict": "bad"}}, "ok"),
    )
    r_bad = bv.run_adversarial_critic_audit(dummy_img, critic_provider="byok", dual_diff={"overallScore": 80.0, "passed": False})
    assert r_bad["criticMode"] == "local_cv_critic"

    # 3. Synthetic exact 3/4 ISO tilt: az=42 deg, el=28 deg -> screen slope alpha = atan(cot(42)*sin(28)) = 27.54 deg
    im = Image.new("RGB", (800, 600), (246, 248, 252))
    d = ImageDraw.Draw(im)
    # TOP (TR: 400..800, 0..300): length=240, width=144 -> w_over_l=0.60
    d.rectangle((480, 78, 720, 222), fill=(150, 150, 155))
    # SIDE (BR: 400..800, 300..600): length=240, height=96 -> h_over_l=0.40
    d.rectangle((480, 402, 720, 498), fill=(150, 150, 155))
    # FRONT (BL: 0..400, 300..600): width=144, height=112 -> front_hw=0.778 > theo(0.667) -> gentle positive pitch!
    d.rectangle((128, 394, 272, 506), fill=(150, 150, 155))
    # ISO (TL: 0..400, 0..300): elongated hull tilted at +27.54 deg (starboard 3/4 view)
    ang_r = math.radians(27.54)
    cx, cy = 200.0, 150.0
    dx, dy = math.cos(ang_r) * 110.0, -math.sin(ang_r) * 110.0
    nx, ny = math.sin(ang_r) * 45.0, math.cos(ang_r) * 45.0
    d.polygon([(cx - dx - nx, cy - dy - ny), (cx + dx - nx, cy + dy - ny), (cx + dx + nx, cy + dy + ny), (cx - dx + nx, cy - dy + ny)], fill=(150, 150, 155))
    iso_p = tmp_path / "iso_exact.png"
    im.save(iso_p)
    est = bv.estimate_reference_camera_angles(str(iso_p))
    assert 34.0 <= est["isoAzimuthDeg"] <= 52.0, est
    assert 2.0 <= est["frontElevationDeg"] <= 12.0, est

    # 4. Tiny 3x3 crop must not raise IndexError
    tiny_m = bv._foreground_mask(Image.new("RGB", (3, 3), (245, 245, 245)), is_ref=True)
    assert tiny_m.shape == (3, 3)


def test_option_a_delight_material_aware_and_silhouette_envelope_curves(tmp_path: Path):
    """Verify Option A upgrades:
    1. _delight_material_aware removes low-frequency directional lighting gradient while preserving
       inter-material albedo contrast (metal vs wood vs purple) and sharp dark seam grooves.
    2. prepare_triview_projection_maps propagates delight_strength and preserves bleed RGB.
    3. extract_silhouette_envelope_curves extracts 64-station normalized TOP/SIDE/FRONT envelopes.
    """
    import numpy as np
    from core_daemon import blueprint_vision as bv

    h, w = 128, 192
    albedo = np.zeros((h, w, 3), dtype=np.float32)
    albedo[:48, :, :] = [145.0, 146.0, 152.0]   # metallic neutral
    albedo[48:92, :, :] = [190.0, 122.0, 52.0]  # warm wood
    albedo[92:, :, :] = [108.0, 68.0, 178.0]    # purple accent
    albedo[:, 95:97, :] *= 0.40                 # crisp 2px dark seam

    ramp = np.linspace(0.65, 1.35, w, dtype=np.float32)[None, :, None]
    lit = np.clip(albedo * ramp, 0.0, 255.0)
    mask = np.ones((h, w), dtype=bool)

    delit = bv._delight_material_aware(lit, mask, strength=0.65)
    assert delit.shape == lit.shape
    metal_lit_std = float(lit[8:40, 12:w - 12].mean(axis=2).std())
    metal_delit_std = float(delit[8:40, 12:w - 12].mean(axis=2).std())
    assert metal_delit_std < metal_lit_std * 0.72
    wood_mean = delit[56:84, 30:160].mean(axis=(0, 1))
    purple_mean = delit[98:120, 30:160].mean(axis=(0, 1))
    assert wood_mean[0] - wood_mean[2] > 60.0
    assert purple_mean[2] - purple_mean[1] > 40.0
    seam_lum = float(delit[12:36, 95:97].mean())
    flank_lum = float(delit[12:36, 84:90].mean())
    assert seam_lum < flank_lum * 0.65

    ref_p = _make_mock_4view(tmp_path / "ref_opt_a.png")
    res_tvp = bv.prepare_triview_projection_maps(str(ref_p), tmp_path / "tvp_delit", bleed_iters=8, delight_strength=0.45)
    assert res_tvp["delightStrength"] == 0.45
    assert set(res_tvp["maps"].keys()) == {"top", "side", "front"}

    env = bv.extract_silhouette_envelope_curves(str(ref_p), samples=64)
    assert env["samples"] == 64
    assert len(env["top"]["halfWidthByU"]) == 64
    assert len(env["side"]["zTopByU"]) == 64
    assert len(env["side"]["zBotByU"]) == 64
    assert len(env["front"]["halfWidthByV"]) == 64
    assert max(v for _, v in env["top"]["halfWidthByU"]) > 0.15
    assert max(v for _, v in env["side"]["zTopByU"]) > 0.30
    assert min(v for _, v in env["side"]["zBotByU"]) < 0.05

    # Plan 1: Inverse studio lighting estimator & 4-view (include_iso=True) projection maps
    light_est = bv.estimate_reference_lighting(str(ref_p))
    assert -90.0 <= light_est["keyAzimuthDeg"] <= 90.0
    assert 20.0 <= light_est["keyElevationDeg"] <= 75.0
    assert 0.35 <= light_est["worldStrength"] <= 1.45
    assert len(light_est["worldTintRGB"]) == 3
    res_tvp4 = bv.prepare_triview_projection_maps(str(ref_p), tmp_path / "tvp_4v", bleed_iters=8, delight_strength=0.45, include_iso=True)
    assert set(res_tvp4["maps"].keys()) == {"top", "side", "front", "iso"}
    assert Path(res_tvp4["maps"]["iso"]).is_file()


def test_monotonic_ruler_penalty_never_rewards_missing_zones():
    """Making a dark/missing semantic zone visible with sub-errors MUST score strictly better than missing it."""
    from core_daemon.blueprint_vision import _compute_monotonic_ruler_penalty

    missing_pts, missing_u = _compute_monotonic_ruler_penalty([
        "RULER[purpleAccent_front_hi]: missing semantic zone in render (ref u=[0.05, 0.22])",
    ])
    visible_3err_pts, visible_3err_u = _compute_monotonic_ruler_penalty([
        "RULER[purpleAccent_front_hi]: BLUE:GREEN vertical ratio mismatch 0.56 vs ref 0.97 (-42.3%)",
        "RULER[purpleAccent_front_hi]: zone height 0.052L vs ref 0.078L (-33.3%)",
        "RULER[purpleAccent_front_hi]: GREEN lower-seam slant -15.4deg vs ref -26.9deg",
    ])
    visible_1err_pts, visible_1err_u = _compute_monotonic_ruler_penalty([
        "RULER[purpleAccent_front_hi]: GREEN lower-seam slant -19.5deg vs ref -26.9deg",
    ])
    assert missing_pts > visible_3err_pts > visible_1err_pts > 0.0
    assert missing_u > visible_3err_u > visible_1err_u > 0.0
    assert _compute_monotonic_ruler_penalty([]) == (0.0, 0.0)


def test_universal_asset_agnostic_scoring_red_rifle_and_green_mech(tmp_path: Path):
    """Prove the entire scoring, palette, chromatic ruler, and critique engine works with ZERO purple/wood:
    1. Red-and-charcoal sci-fi rifle (red optic/receiver accent + dark stock): auto-discovers `chroma_red`,
       passes at >=96 when matched, and FAILS via Layer-F BLUE:GREEN ruler when red receiver height is squashed!
    2. Emerald-green & white armored mech torso: auto-discovers `chroma_green` and builds valid rulers!
    3. Monochrome charcoal/silver mechanical prop (ZERO saturated colors): automatically falls back to
       `darkNeutral` structural rulers without crashing or returning empty checks!
    """
    # --- Case 1: Red & Charcoal Sci-Fi Rifle (ZERO purple, ZERO wood!) ---
    def _draw_rifle_side(red_bot_y: int) -> Image.Image:
        im = Image.new("RGB", (400, 300), (246, 248, 252))
        d = ImageDraw.Draw(im)
        # Main charcoal receiver + barrel + stock (x in [35..365], y in [100..210])
        d.rectangle((35, 115, 365, 200), fill=(96, 98, 104))
        # Crimson-red upper receiver shroud (completely non-purple, non-wood!)
        d.polygon([(190, 115), (340, 115), (332, red_bot_y), (202, red_bot_y)], fill=(205, 42, 48))
        # Vertical seam grooves below red shroud
        d.line((220, red_bot_y + 2, 212, 198), fill=(36, 38, 42), width=3)
        return im

    ref_rifle = _draw_rifle_side(red_bot_y=158)
    sheet_r = Image.new("RGB", (800, 600), (246, 248, 252))
    for ox, oy in ((0, 0), (400, 0), (0, 300), (400, 300)):
        sheet_r.paste(ref_rifle, (ox, oy))
    ref_rp = tmp_path / "ref_red_rifle.png"
    sheet_r.save(ref_rp)

    bp_r = analyze_4view_blueprint(str(ref_rp), samples=17)
    assert "chroma_red" in bp_r["materialPalette"], f"Expected chroma_red auto-discovered, got {bp_r['materialPalette']}"
    assert "purpleAccent" not in bp_r["materialPalette"]

    # Matching rifle render -> passes cleanly with 0 violations
    good_rp = tmp_path / "good_rifle_side.png"
    ref_rifle.save(good_rp)
    dd_good = compute_dual_layer_diff({"side": str(good_rp)}, str(ref_rp), tmp_path / "rifle_good.png", tile_size=320)
    assert dd_good["contractViolations"] == []
    assert dd_good["overallScore"] >= 95.0

    # Warped red receiver shroud (same silhouette, squashed red zone!) -> MUST fail universal Layer-F ruler!
    bad_rp = tmp_path / "bad_rifle_side.png"
    _draw_rifle_side(red_bot_y=130).save(bad_rp)
    dd_bad = compute_dual_layer_diff({"side": str(bad_rp)}, str(ref_rp), tmp_path / "rifle_bad.png", tile_size=320)
    assert dd_bad["passed"] is False
    assert any("chroma_red" in v for v in dd_bad["contractViolations"]), dd_bad["contractViolations"]

    # --- Case 2: Emerald-Green & White Armored Mech ---
    mech_tile = Image.new("RGB", (400, 300), (246, 248, 252))
    md = ImageDraw.Draw(mech_tile)
    md.rectangle((80, 70, 320, 230), fill=(210, 212, 216))
    md.rectangle((140, 85, 280, 160), fill=(36, 178, 86))
    sheet_m = Image.new("RGB", (800, 600), (246, 248, 252))
    for ox, oy in ((0, 0), (400, 0), (0, 300), (400, 300)):
        sheet_m.paste(mech_tile, (ox, oy))
    ref_mp = tmp_path / "ref_green_mech.png"
    sheet_m.save(ref_mp)
    bp_m = analyze_4view_blueprint(str(ref_mp), samples=17)
    assert "chroma_green" in bp_m["materialPalette"], bp_m["materialPalette"]
    assert len(bp_m["views"]["side"]["internalRulers"]) >= 1

    # --- Case 3: Pure Monochrome Prop (ZERO chromatic colors -> darkNeutral fallback rulers!) ---
    mono_tile = Image.new("RGB", (400, 300), (246, 248, 252))
    nd = ImageDraw.Draw(mono_tile)
    nd.rectangle((60, 80, 340, 220), fill=(168, 168, 172))
    nd.rectangle((190, 90, 310, 155), fill=(48, 48, 52))
    sheet_n = Image.new("RGB", (800, 600), (246, 248, 252))
    for ox, oy in ((0, 0), (400, 0), (0, 300), (400, 300)):
        sheet_n.paste(mono_tile, (ox, oy))
    ref_np = tmp_path / "ref_mono.png"
    sheet_n.save(ref_np)
    bp_n = analyze_4view_blueprint(str(ref_np), samples=17)
    assert any(r["zone"] == "darkNeutral" for r in bp_n["views"]["side"]["internalRulers"]), bp_n["views"]["side"]["internalRulers"]
