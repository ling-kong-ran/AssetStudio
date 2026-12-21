"""Non-projection texture, UV packing, glTF compaction, and engine-delivery infrastructure tests.

Concept-projection tests (`studio_views.project`, `turnaround_hires`, `studio_pbr`) were removed
when concept projection was replaced by the Standard Material Process (tested per-stage in
`test_material_bakes.py`, `test_material_masks.py`, `test_material_library.py`,
`test_material_seams.py`, `test_material_maps.py`, and `test_material_export.py`).
"""

import inspect
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import ai_keys, single_asset, turnaround, turnaround_draw
from core_daemon.store import Problem

sys.path.insert(0, str(Path(turnaround.__file__).with_name("scripts")))
import studio_bakes  # noqa: E402
import studio_materials  # noqa: E402
import studio_uv  # noqa: E402


def test_gemini_image_size_tier_and_channel_fallback(monkeypatch, tmp_path):
    calls = []

    def fake_post(url, body, headers, timeout=180.0):
        calls.append(body["generationConfig"].copy())
        if "imageConfig" in body["generationConfig"]:
            return 400, {"error": "imageConfig unsupported"}, "imageConfig unsupported"
        import base64

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return 200, {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64}}]}}]}, ""

    monkeypatch.setattr(ai_keys, "_http_post_json", fake_post)
    res = ai_keys.generate_image_direct(
        protocol="gemini_image",
        base_url="https://generativelanguage.googleapis.com",
        api_key="test-key",
        model="gemini-2.5-flash-image-preview",
        prompt="test",
        size="2048x2048",
    )
    assert res["protocol"] == "gemini_image"
    assert calls[0].get("imageConfig") == {"imageSize": "2K"}
    assert "imageConfig" not in calls[1]

    sizes = []

    def fake_gen(store_, text, refs, *, size="1024x1024", **kw):
        sizes.append(size)
        if size == "2048x2048":
            raise Problem(400, "invalid size")
        return {"imageBytes": b"PNG"}

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: {"protocol": "gemini_image", "baseUrl": "https://x"})
    monkeypatch.setattr(ai_keys, "generate_conditioned_image", fake_gen)
    out = tmp_path / "sheet.png"
    turnaround_draw._channel(None, tmp_path / "c.png", "prompt", out)
    assert sizes == ["2048x2048", "1024x1024"] and out.read_bytes() == b"PNG"


def test_turnaround_draw_has_no_local_provider(monkeypatch, tmp_path):
    assert turnaround_draw.PROVIDERS == ("channel",)
    assert not hasattr(turnaround_draw, "_local")

    monkeypatch.setattr(ai_keys, "is_image_generation_configured", lambda _s: False)
    assert turnaround_draw.available(None) == []

    monkeypatch.setattr(ai_keys, "is_image_generation_configured", lambda _s: True)
    assert turnaround_draw.available(None) == ["channel"]

    with pytest.raises(Problem, match="provider must be auto, channel"):
        turnaround_draw.draw(None, tmp_path / "c.png", "prompt", tmp_path / "out.png", provider="local")

    monkeypatch.setattr(
        ai_keys,
        "generate_conditioned_image",
        lambda *a, **kw: (_ for _ in ()).throw(Problem(422, "image channel not configured")),
    )
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: None)
    with pytest.raises(Problem) as exc_info:
        turnaround_draw.draw(None, tmp_path / "c.png", "prompt", tmp_path / "out.png")
    msg = str(exc_info.value)
    assert "Draw it with your own image tool" in msg
    assert "sheet_path" in msg
    assert exc_info.value.extra["tried"][0]["provider"] == "channel"


def test_part_b_compact_textures_preserves_pbr_extensions_and_deduplicates(tmp_path):
    from core_daemon.motion_edit import _load_glb

    def _png_bytes(color):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color).save(buf, format="PNG")
        return buf.getvalue()

    img_bc = _png_bytes((200, 80, 60))
    img_orm = _png_bytes((220, 110, 0))
    img_norm = _png_bytes((128, 128, 255))
    img_tr = _png_bytes((180, 180, 180))

    blobs = [img_bc, img_orm, img_norm, img_tr]
    bin_buf = bytearray()
    bvs = []
    imgs = []
    for i, b in enumerate(blobs):
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(b)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        imgs.append({"bufferView": i, "mimeType": "image/png", "name": f"img_{i}"})
    texs = [{"source": s} for s in (0, 0, 1, 1, 2, 2, 3, 3)]
    while len(bin_buf) % 4:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": [
            "KHR_materials_transmission",
            "KHR_materials_ior",
            "KHR_materials_emissive_strength",
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": bvs,
        "images": imgs,
        "textures": texs,
        "materials": [
            {
                "name": "GlassMat",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                },
                "occlusionTexture": {"index": 2},
                "normalTexture": {"index": 4},
                "extensions": {
                    "KHR_materials_transmission": {
                        "transmissionFactor": 0.32,
                        "transmissionTexture": {"index": 6},
                    },
                    "KHR_materials_ior": {"ior": 1.48},
                },
            },
            {
                "name": "GlowGlassMat",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 1},
                    "metallicRoughnessTexture": {"index": 3},
                },
                "occlusionTexture": {"index": 3},
                "normalTexture": {"index": 5},
                "emissiveTexture": {"index": 1},
                "extensions": {
                    "KHR_materials_transmission": {
                        "transmissionFactor": 0.32,
                        "transmissionTexture": {"index": 7},
                    },
                    "KHR_materials_ior": {"ior": 1.48},
                    "KHR_materials_emissive_strength": {"emissiveStrength": 2.2},
                },
            },
        ],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    glb_bytes = (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(bin_buf), 0x004E4942)
        + bytes(bin_buf)
    )
    glb_path = tmp_path / "pbr_dup.glb"
    glb_path.write_bytes(glb_bytes)

    single_asset.compact_textures(glb_path)
    doc = _load_glb(glb_path)
    g = doc.gltf
    assert len(g["images"]) == 4
    assert len(g["textures"]) == 4
    m0, m1 = g["materials"][0], g["materials"][1]
    assert m0["pbrMetallicRoughness"]["baseColorTexture"]["index"] == m1["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    assert m0["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == m1["occlusionTexture"]["index"]
    assert m0["normalTexture"]["index"] == m1["normalTexture"]["index"]
    t0 = m0["extensions"]["KHR_materials_transmission"]["transmissionTexture"]["index"]
    t1 = m1["extensions"]["KHR_materials_transmission"]["transmissionTexture"]["index"]
    assert t0 == t1 and 0 <= t0 < len(g["textures"])
    assert m1["extensions"]["KHR_materials_ior"]["ior"] == pytest.approx(1.48)
    assert m1["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == pytest.approx(2.2)


def test_item2_uv_margin_and_straighten_orientation():
    assert studio_uv.uv_margin_px(1024) == 2
    assert studio_uv.uv_margin_px(2048) == 4
    assert studio_uv.uv_margin_px(4096) == 8
    assert studio_uv.uv_margin_px(4096, min_bake_pad=True) == 32

    theta = math.radians(35.0)
    rect = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]])
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    tilted = rect @ rot.T
    ang = studio_uv.min_area_bbox_angle(tilted)
    c, s = math.cos(ang), math.sin(ang)
    aligned = np.column_stack((tilted[:, 0] * c - tilted[:, 1] * s, tilted[:, 0] * s + tilted[:, 1] * c))
    w = float(aligned[:, 0].max() - aligned[:, 0].min())
    h = float(aligned[:, 1].max() - aligned[:, 1].min())
    assert w == pytest.approx(4.0, abs=1e-4)
    assert h == pytest.approx(1.0, abs=1e-4)


def test_item5_clean_bake_all_seven_rules(tmp_path):
    """Pin clean-bake rules across Standard Material Process bake, retopo bake, engine packs and importers."""
    from core_daemon import deliver, delivery_audit, game_bundle

    # Rule 1: hard edge inside UV island is detected; splitting UV seam yields 0
    pts = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [0, 0, 0], [1, 0, 0], [0, 0, 1],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int64)
    norms = np.array([
        [0, 0, 1], [0, 0, 1], [0, 0, 1],
        [0, -1, 0], [0, -1, 0], [0, -1, 0],
    ], dtype=np.float32)
    uv_shared = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, -1]], dtype=np.float32)
    uv_split = np.array([[0, 0], [1, 0], [0, 1], [0.2, 0.2], [1.2, 0.2], [0.2, -0.8]], dtype=np.float32)
    assert delivery_audit._count_hard_edges_inside_uv_islands(pts, faces, norms, uv_shared) == 1
    assert delivery_audit._count_hard_edges_inside_uv_islands(pts, faces, norms, uv_split) == 0

    # Rule 2: Exporters emit MikkTSpace tangents and engine import scripts/guides import (not recompute) tangents
    root = Path(__file__).resolve().parents[2]
    assert "export_tangents=True" in (root / "core_daemon/scripts/blender_material_process.py").read_text("utf8")
    assert "export_tangents=True" in (root / "bridges/blender_deliver.py").read_text("utf8")
    assert "use_tspace=True" in (root / "bridges/blender_deliver.py").read_text("utf8")
    assert "ModelImporterTangents.Import" in (root / "bridges/unity/AssetStudioBridge.cs").read_text("utf8")
    assert "FBXNIM_IMPORT_NORMALS_AND_TANGENTS" in (root / "bridges/unreal/import_asset.py").read_text("utf8")
    assert "recompute_tangents" in (root / "bridges/unreal/import_parts.py").read_text("utf8")
    assert "ARRAY_FORMAT_TANGENT" in (root / "bridges/godot/import_model.gd").read_text("utf8")
    assert "MikkTSpace" in game_bundle._ENGINE_GUIDE and "OpenGL" in game_bundle._ENGINE_GUIDE

    # Rule 4: Float-target normal bake + TPDF dithering preserves flat (128,128,255) & breaks 8-bit bands
    assert "float_buffer=True" in inspect.getsource(studio_bakes._bake_cycles_passes)
    ramp = np.zeros((128, 256, 3), dtype=np.float32)
    ramp[:, :, 0] = 0.5 + np.linspace(0.0, 0.02, 256, dtype=np.float32)[None, :]
    ramp[:, :, 1] = 0.5
    ramp[:, :, 2] = 1.0
    ramp[:32, :, :] = (0.5, 0.5, 1.0)
    qd = studio_materials.quantize_u8_dithered(ramp, preserve_flat_normal=True)
    assert np.all(qd[:32, :, 0] == 128) and np.all(qd[:32, :, 1] == 128) and np.all(qd[:32, :, 2] == 255)
    col_means = qd[32:, :, 0].mean(axis=0) / 255.0
    assert float(np.abs(col_means - ramp[64, :, 0]).max()) < 0.0025

    # Rule 5: Retopo bake isolates part vs source and uses averaged-normal cage
    ref_src = (root / "bridges/blender_refine.py").read_text("utf8")
    assert "_quad_projection_cage" in ref_src and "other.hide_render = True" in ref_src and "MISS_RATIO_LIMIT" in ref_src

    # Rule 6 & 7: OpenGL green in GLB/generic/unity/godot, DirectX green (255 - G) in Unreal pack, same resolution
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    bc = np.full((64, 64, 3), (180, 120, 90), dtype=np.uint8)
    nrm_gl = np.full((64, 64, 3), (128, 170, 250), dtype=np.uint8)
    Image.fromarray(bc, "RGB").save(raw_dir / "albedo.png")
    Image.fromarray(nrm_gl, "RGB").save(raw_dir / "normal.png")
    packed = deliver.pack_engine_textures(
        {"files": {"albedo": str(raw_dir / "albedo.png"), "normal": str(raw_dir / "normal.png")}, "scalars": {}},
        64, tmp_path / "out", ["generic", "unreal", "unity", "godot"],
    )
    gl_n = np.asarray(Image.open(packed["generic"]["normal"]).convert("RGB"))
    ue_n = np.asarray(Image.open(packed["unreal"]["normal_dx"]).convert("RGB"))
    un_n = np.asarray(Image.open(packed["unity"]["normal"]).convert("RGB"))
    gd_n = np.asarray(Image.open(packed["godot"]["normal"]).convert("RGB"))
    assert gl_n.shape == (64, 64, 3) and ue_n.shape == (64, 64, 3)
    assert np.array_equal(gl_n, un_n) and np.array_equal(gl_n, gd_n)
    assert int(gl_n[0, 0, 1]) == 170 and int(ue_n[0, 0, 1]) == 255 - 170


def test_item1b_multiset_partition_and_engine_packs(tmp_path):
    from core_daemon import deliver

    assert studio_uv.choose_texture_set_count(1.2, 1024, budget_texel_density=1024, budget_tex_max=4096) == 1
    assert studio_uv.choose_texture_set_count(42.0, 688, budget_texel_density=1024, budget_tex_max=4096) == 2
    assert studio_uv.choose_texture_set_count(48.0, 688, budget_texel_density=1024, budget_tex_max=4096) == 3
    assert studio_uv.choose_texture_set_count(600.0, 512, budget_texel_density=512, budget_tex_max=4096) == 4

    parts = [
        {"index": i, "center": (float(i % 4) * 5.0, float(i // 4) * 5.0, 2.0), "area": 18.0 + (i % 3) * 4.0}
        for i in range(12)
    ]
    groups = studio_uv.partition_parts_into_sets(parts, 4)
    assert len(groups) == 4
    flat = [idx for g in groups for idx in g]
    assert sorted(flat) == list(range(12))
    g_areas = [sum(parts[idx]["area"] for idx in g) for g in groups]
    assert max(g_areas) / min(g_areas) < 1.6, f"Unbalanced set areas: {g_areas}"

    raw_sets = []
    for si, rgb in enumerate([(200, 60, 60), (60, 200, 60), (60, 60, 200)]):
        sd = tmp_path / f"raw_set{si}"
        sd.mkdir()
        Image.fromarray(np.full((32, 32, 3), rgb, dtype=np.uint8), "RGB").save(sd / "albedo.png")
        Image.fromarray(np.full((32, 32, 3), (128, 160, 255), dtype=np.uint8), "RGB").save(sd / "normal.png")
        raw_sets.append({
            "index": si,
            "name": f"Material_BaseColor_Set{si}",
            "materials": [f"Mat_Set{si}"],
            "files": {"albedo": str(sd / "albedo.png"), "normal": str(sd / "normal.png")},
            "scalars": {},
        })
    packed = deliver.pack_engine_textures(
        {"files": raw_sets[0]["files"], "scalars": {}, "sets": raw_sets, "textureSets": 3},
        64, tmp_path / "out", ["generic", "unreal", "unity", "godot"],
    )
    for eng in ("generic", "unreal", "unity", "godot"):
        assert len(packed[eng]["sets"]) == 3
        for si, s_ent in enumerate(packed[eng]["sets"]):
            assert s_ent["materials"] == [f"Mat_Set{si}"]
            assert Path(s_ent["files"]["albedo"]).is_file()
    for si in range(3):
        ue_n = np.asarray(Image.open(packed["unreal"]["sets"][si]["files"]["normal_dx"]).convert("RGB"))
        assert int(ue_n[0, 0, 1]) == 255 - 160
