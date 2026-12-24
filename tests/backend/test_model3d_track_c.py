"""Comprehensive tests and AGENTS.md counterexamples for Track C (3D Modeling: C1 + C2 + C3)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, install_cli, run_context
from stage_quality_helpers import make_box_mesh, make_checker_png, write_glb_parts

from core_daemon import (
    agent_cli,
    finish_layers,
    game_bundle,
    rig_linter,
    solid_bake,
    solid_model,
    solid_surfaces,
    stage_quality,
)
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import (
    agent_step,
    assemble,
    deliver_steps as ds,
    engineering,
    game_surface,
    material_source,
    module_build,
    module_lods,
    module_plan,
    module_repair,
    plan,
    surface_evidence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solid_png(rgb: tuple[int, int, int], size: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _make_open_foliage_card_glb(path: Path, *, transferred_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> Path:
    """Two crossed open quad leaf cards with alphaMode='MASK', doubleSided=True, and transferred canopy normals."""
    # Card 1 in XY plane (open 4 boundary edges), Card 2 tilted so geometric normal opposes transferred +Y normal.
    p1 = np.array([
        [-0.3, 0.0, 0.0],
        [0.3, 0.0, 0.0],
        [0.3, 0.6, 0.0],
        [-0.3, 0.6, 0.0],
    ], dtype=np.float32)
    f1 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    # Tilted downward-facing card whose geometric normal points -Y while transferred canopy normal points +Y
    p2 = np.array([
        [-0.25, 0.25, -0.25],
        [0.25, 0.25, -0.25],
        [0.25, 0.35, 0.25],
        [-0.25, 0.35, 0.25],
    ], dtype=np.float32)
    f2 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32) + 4
    pts = np.vstack([p1, p2])
    faces = np.vstack([f1, f2])
    n_vec = np.asarray(transferred_normal, dtype=np.float32)
    n_vec /= max(float(np.linalg.norm(n_vec)), 1e-8)
    norms = np.tile(n_vec, (len(pts), 1))
    uvs = np.array([
        [0.05, 0.05], [0.45, 0.05], [0.45, 0.95], [0.05, 0.95],
        [0.55, 0.05], [0.95, 0.05], [0.95, 0.95], [0.55, 0.95],
    ], dtype=np.float32)
    materials = [
        {
            "name": "LeafCutout",
            "alphaMode": "MASK",
            "alphaCutoff": 0.45,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.65,
            },
        }
    ]
    return write_glb_parts(
        path,
        [{"name": "LeafCluster", "positions": pts, "faces": faces, "normals": norms, "uvs": uvs, "material": 0}],
        materials=materials,
        images_png=[make_checker_png(128, 4)],
    )


def _build_two_prototype_master(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Store, dict[str, Any]]:
    """Build a real 2-prototype archived analytic master for selective rebake & disk-peak tests."""
    def fake_native(store, folder, scene, check, cancel=None):
        out = folder / "source.blend"
        out.write_bytes(b"blend-stub")
        return out

    monkeypatch.setattr(engineering, "_run", fake_native)
    store = Store(tmp_path / "store")
    palette = solid_surfaces.validate_palette({
        "coat": ["356b99", 0.42, 0.25, {"edge": [0.5, -0.1, 0.2], "contact": [0.4, 0.1, 0.0]}],
        "trim": ["8d949e", 0.28, 0.78, {}],
    })
    built: dict[str, Any] = {}
    components: dict[str, Any] = {}
    for idx, (cid, x_off, kind) in enumerate((("part_a", -0.6, "cylinder"), ("part_b", 0.6, "box"))):
        recipe = {
            "size": [0.5, 0.5, 0.5],
            "density": 1024,
            "tileSize": 512,
            "purpose": "highpoly",
            "constructionVersion": module_lods.CONSTRUCTION_VERSION,
            "palette": palette,
            "solids": [
                [kind, "coat", 0, 0, 0, 100, 100, 100, {"bevel": 4, "rim": "trim"}],
            ],
        }
        glb_path = tmp_path / f"{cid}.glb"
        glb_path.write_bytes(
            solid_surfaces.export_glb(module_lods.detail_shells(recipe), palette, tile_size=512)
        )
        rec_path = tmp_path / f"{cid}.json"
        rec_path.write_text(json.dumps(recipe), encoding="utf-8")
        built[cid] = {
            "glbPath": str(glb_path),
            "sha256": file_digest(glb_path),
            "constructionPath": str(rec_path),
            "constructionSha256": file_digest(rec_path),
            "backend": "procedural",
            "checks": {"ok": True, "issues": []},
        }
        components[cid] = {
            "id": cid,
            "label": cid,
            "assembly": "mod",
            "material": "coat trim",
            "placements": [
                {"id": f"{cid}_1", "centerYUp": [x_off, 0.25, 0.0], "sizeYUp": [0.5, 0.5, 0.5], "rotationYDeg": 0.0}
            ],
        }
    state: dict[str, Any] = {
        "name": "DualPart",
        "order": ["part_a", "part_b"],
        "targetLength": 1.8,
        "inputKind": "concept",
        "assetType": "rigid_assembly",
        "platform": "pc",
        "engines": ["generic"],
        "budget": {"source": "user", "maxTriangles": 2400, "category": "medium_prop"},
        "components": components,
        "modulePlan": {"titles": {"mod": "Module"}, "palette": palette, "surfaceProfile": finish_layers.PROFILE},
        "built": built,
    }
    with run_context(store) as ctx:
        ctx.node_id = "join"
        state.update(assemble.join(state))
        ctx.node_id = "arc"
        state.update(ds.arc(state))
    return store, state


# ---------------------------------------------------------------------------
# C1.1: Explicit palette refinement during finishOnly / "mat" rework
# ---------------------------------------------------------------------------

def test_c1_palette_patch_during_finish_only_rework_and_counterexample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_palette = solid_surfaces.validate_palette({
        "skin": ["445566", 0.55, 0.2, {}],
        "glass": ["88ccff", 0.15, 0.0, {"transmission": [0.7, 1.33]}, 0, 0.7],
    })
    updated, changed = solid_surfaces.apply_palette_patch(
        base_palette,
        {
            "skin": {
                "color": "#aabbcc",
                "roughness": 0.3,
                "metallic": 0.8,
                "clearcoat": [0.6, 0.1],
                "edge": [0.5, -0.1, 0.15],
            },
            "glass": {
                "transmission": 0.85,
                "ior": 1.48,
                "volume": ["77bbee", 0.4, 0.15],
            },
        },
    )
    assert set(changed) == {"skin", "glass"}
    assert updated["skin"][0] == "aabbcc"
    assert updated["skin"][1] == 0.3 and updated["skin"][2] == 0.8
    assert updated["skin"][3]["clearcoat"] == [0.6, 0.1]
    assert updated["glass"][3]["transmission"] == [0.85, 1.48]
    assert updated["glass"][3]["volume"] == ["77bbee", 0.4, 0.15]

    # Counterexample (AGENTS.md): renaming finish keys produces identical parameters for identical structured patch.
    renamed_base = solid_surfaces.validate_palette({"totally_unrelated_key": base_palette["skin"]})
    renamed_updated, _ = solid_surfaces.apply_palette_patch(
        renamed_base,
        {"totally_unrelated_key": {"color": "#aabbcc", "roughness": 0.3, "metallic": 0.8, "clearcoat": [0.6, 0.1], "edge": [0.5, -0.1, 0.15]}},
    )
    assert renamed_updated["totally_unrelated_key"] == updated["skin"]

    # Invalid patch values rejected strictly by validate_palette.
    with pytest.raises(ValueError):
        solid_surfaces.apply_palette_patch(base_palette, {"skin": {"roughness": 1.9}})
    with pytest.raises(ValueError):
        solid_surfaces.apply_palette_patch(base_palette, {"skin": {"ior": 1.5}})  # no transmission

    # finishOnly rework in module_build accepts pure palettePatch without changing geometry.
    ops = [["box", "skin", 0, 0, 0, 50, 50, 50]]
    mstate = {
        "moduleId": "housing",
        "members": {
            "a": {
                "component": {"id": "a", "placements": [{"id": "a_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 2]}]},
                "contract": {"bounds": {"sizeYUp": [1, 1, 2]}},
                "start": "mat",
                "assemblyRevision": 1,
                "previous": {"checks": {"ok": True}},
            }
        },
        "design": {"palette": base_palette, "style": "clean"},
        "layout": {},
        "camera": {},
        "conceptPath": str(tmp_path / "concept.png"),
    }
    Image.new("RGB", (64, 64), (100, 120, 140)).save(tmp_path / "concept.png")

    recipes = module_build._validate_answer(
        {"palettePatch": {"skin": {"color": "99aacc", "roughness": 0.22, "clearcoat": [0.5, 0.08]}}},
        mstate,
        ["a"],
        {"a": ops},
    )
    assert recipes["a"]["solids"] == ops
    assert recipes["a"]["palette"]["skin"][0] == "99aacc"
    assert recipes["a"]["palette"]["skin"][3]["clearcoat"] == [0.5, 0.08]

    # Modifying an unused finish key alone must still be rejected as a no-op for member "a".
    with pytest.raises(ValueError, match="actual surface"):
        module_build._validate_answer(
            {"palettePatch": {"glass": {"roughness": 0.05}}},
            mstate,
            ["a"],
            {"a": ops},
        )

    # Geometry edit in finishOnly is still strictly rejected even when palettePatch is present.
    with pytest.raises(ValueError, match="finishOnly"):
        module_build._validate_answer(
            {"patches": {"a": {"edit": {"0": {"w": 80}}}}, "palettePatch": {"skin": {"roughness": 0.2}}},
            mstate,
            ["a"],
            {"a": ops},
        )

    # assemble.apply_highpoly propagates palettePatch into modulePlan and schedules affected parts for "mat".
    asm_state = {
        "order": ["a", "b"],
        "components": {
            "a": {"id": "a", "material": "skin", "placements": [{"id": "a_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1]}]},
            "b": {"id": "b", "material": "glass", "placements": [{"id": "b_1", "centerYUp": [2, 0.5, 0], "sizeYUp": [1, 1, 1]}]},
        },
        "modulePlan": {"titles": {"m": "M"}, "palette": base_palette},
        "verdict": {
            "accept": False,
            "score": 7.0,
            "missing": [],
            "issues": [{"componentId": "a", "from": "mat", "what": "skin too matte"}],
            "palettePatch": {"skin": {"roughness": 0.25}},
        },
        "reviewRound": 0,
    }
    rev = assemble.apply_highpoly(asm_state, {"action": "revise", "selectedParts": ["a"]})
    assert rev["modulePlan"]["palette"]["skin"][1] == 0.25
    assert rev["buildFromByPart"]["a"] == "mat"
    assert rev["rebuild"] == ["a"]


# ---------------------------------------------------------------------------
# C1.2: Texel-space weathering tint in solid_bake.paint()
# ---------------------------------------------------------------------------

def test_c1_solid_bake_texel_weathering_tint_and_albedo(tmp_path: Path):
    # 4x4 atlas: left half material 1 (weathered), right half material 2 (clean uniform).
    # Top rows: high convex curvature (255), clean AO (255). Bottom rows: flat curvature (128), deep crevice AO (32).
    mat_id = np.array([[1, 1, 2, 2]] * 4, dtype=np.uint8)
    curv = np.array([[255] * 4, [255] * 4, [128] * 4, [128] * 4], dtype=np.uint8)
    ao = np.array([[255] * 4, [255] * 4, [32] * 4, [32] * 4], dtype=np.uint8)
    normal = np.full((4, 4, 3), [128, 128, 255], dtype=np.uint8)
    thickness = np.full((4, 4), 128, dtype=np.uint8)
    albedo = np.full((4, 4, 3), [120, 120, 120], dtype=np.uint8)

    maps = {}
    for name, arr in (
        ("material_id", mat_id),
        ("curvature", curv),
        ("ao", ao),
        ("normal", normal),
        ("thickness", thickness),
        ("albedo", albedo),
    ):
        p = tmp_path / f"{name}.png"
        Image.fromarray(arr).save(p)
        maps[name] = str(p)

    palette = solid_surfaces.validate_palette({
        "weathered": ["787878", 0.5, 0.2, {"edge": [0.8, -0.1, 0.2], "contact": [0.6, 0.1, 0.0]}, 0, 1, 1.0],
        "plain": ["787878", 0.5, 0.2, {}, 0, 1, 1.0],
    })
    out = solid_bake.paint({"maps": maps, "finishes": ["weathered", "plain"], "resolution": 4}, palette)
    assert out["weathered"] is True
    tint = out["tint"]
    # Material 1 exposed convex edge brightens (> 1.0)
    assert tint[0, 0, 0] > 1.2
    # Material 1 occluded crevice darkens (< 1.0)
    assert tint[3, 0, 0] < 0.6
    # Material 2 (no edge/contact authored) stays strictly 1.0 everywhere
    np.testing.assert_allclose(tint[:, 2:, :], 1.0, atol=1e-6)

    # Baked albedo PNG reflects texel-space brightening & darkening directly
    weathered_rgb = np.asarray(Image.open(io.BytesIO(out["albedo"])))
    assert weathered_rgb[0, 0, 0] > 120  # edge brightened
    assert weathered_rgb[3, 0, 0] < 100  # crevice darkened
    assert weathered_rgb[0, 3, 0] == 120 and weathered_rgb[3, 3, 0] == 120  # unweathered unchanged


# ---------------------------------------------------------------------------
# C1.3: Preserve faceEvidence on rebuild + expand surface_evidence accents
# ---------------------------------------------------------------------------

def test_c1_preserve_face_evidence_across_rebuild_and_4_accents(tmp_path: Path):
    # 1. surface_evidence detects up to 4 distinct accents and accepts regions up to 45% area.
    cam = {
        "target": [0, 0, 0],
        "azimuthDeg": 0.0,
        "elevationDeg": 0.0,
        "distance": 6.0,
        "image": {"aspect": [256, 256], "scale": 0.3, "offset": [0.5, 0.5]},
    }
    plate = {"id": "panel", "sizeYUp": [2.0, 2.0, 0.25], "centerYUp": [0.0, 0.0, 0.0], "imageBox": [0.05, 0.05, 0.95, 0.95]}
    rgb = np.full((256, 256, 3), 115, dtype=np.uint8)
    # Paint 4 distinct spatially separated accent patches inside the projected panel (~[89..166] px)
    rgb[95:110, 95:112] = [235, 60, 40]
    rgb[95:110, 140:157] = [40, 220, 60]
    rgb[140:155, 95:112] = [40, 110, 240]
    rgb[140:155, 140:157] = [240, 200, 30]
    fg = np.ones((256, 256), dtype=bool)
    obs = surface_evidence.observe(Image.fromarray(rgb), fg, cam, [plate], lambda: None)
    assert "panel" in obs and "+Z" in obs["panel"]
    # First 3 entries are [hex, p10, p90], followed by 4 accents
    assert len(obs["panel"]["+Z"]) == 3 + 4

    # Large accent covering ~36% of face area (between old 30% drop and new 45% cap) is preserved!
    rgb_big = np.full((256, 256, 3), 115, dtype=np.uint8)
    rgb_big[95:123, 92:164] = [235, 120, 20]
    obs_big = surface_evidence.observe(Image.fromarray(rgb_big), fg, cam, [plate], lambda: None)
    assert len(obs_big["panel"]["+Z"]) >= 4

    # 2. module_plan preserves faceEvidence on rebuild when concept image digest is unchanged, drops if changed.
    concept = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(concept)
    sha = file_digest(concept)
    comp = {
        "id": "body",
        "label": "Body",
        "assembly": "core",
        "description": "Main body",
        "details": ["rim"],
        "material": "coat",
        "placements": [{"id": "body_1", "centerYUp": [0, 0.5, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 0}],
    }
    base_state = {
        "assetType": "rigid_assembly",
        "order": ["body"],
        "components": {"body": comp},
        "modulePlan": {"titles": {"core": "Core"}, "palette": {"coat": ["445566", 0.5, 0.2, {}, 0, 1, 1]}, "conceptSha256": sha},
        "conceptPath": str(concept),
        "blockout": {"faceEvidence": {"body_1": {"+Z": ["505a64", 80, 100]}}},
        "rebuild": ["body"],
        "built": {},
    }
    member_spec = [{"graph": "build", "key": "body", "title": "Body", "required": True, "input": {"component": comp}}]
    jobs_same = module_plan.group_children(base_state, member_spec)
    assert jobs_same[0]["input"]["layout"]["body"]["faceEvidence"] == {"+Z": ["505a64", 80, 100]}

    # Change concept image bytes -> digest mismatch invalidates faceEvidence on rebuild.
    Image.new("RGB", (64, 64), (200, 50, 50)).save(concept)
    jobs_changed = module_plan.group_children(base_state, member_spec)
    assert "faceEvidence" not in jobs_changed[0]["input"]["layout"]["body"]


# ---------------------------------------------------------------------------
# C1.4: Full PBR material feature metadata propagation
# ---------------------------------------------------------------------------

def test_c1_full_pbr_material_metadata_deliver_and_game_bundle(tmp_path: Path):
    pos, faces, norms, uvs = make_box_mesh((0.5, 0.5, 0.5), center=(0.0, 0.25, 0.0))
    materials = [
        {
            "name": "FoliageMask",
            "alphaMode": "MASK",
            "alphaCutoff": 0.4,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.6},
        },
        {
            "name": "CrystalCoat",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.08},
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.9},
                "KHR_materials_ior": {"ior": 1.52},
                "KHR_materials_volume": {"thicknessFactor": 0.2, "attenuationDistance": 0.5, "attenuationColor": [0.7, 0.9, 1.0]},
                "KHR_materials_clearcoat": {"clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.05},
                "KHR_materials_sheen": {"sheenColorFactor": [0.9, 0.85, 0.8], "sheenRoughnessFactor": 0.35},
                "KHR_materials_subsurface": {"subsurfaceFactor": 0.4},
            },
        },
    ]
    glb = write_glb_parts(
        tmp_path / "pbr_rich.glb",
        [
            {"name": "Leaf", "positions": pos, "faces": faces, "normals": norms, "uvs": uvs, "material": 0},
            {"name": "Gem", "positions": pos, "faces": faces, "normals": norms, "uvs": uvs, "translation": [1.0, 0.0, 0.0], "material": 1},
        ],
        materials=materials,
        images_png=[_solid_png((120, 180, 90))],
    )

    raw_info, features = ds._extract_glb_textures_for_pack(glb, tmp_path / "raw")
    assert features["hasAlphaMask"] is True
    assert features["hasAlphaBlend"] is False  # MASK must NOT be folded into BLEND
    assert features["hasDoubleSided"] is True
    assert features["hasTransmission"] is True
    assert features["hasIor"] is True
    assert features["hasVolume"] is True
    assert features["hasClearcoat"] is True
    assert features["hasSheen"] is True
    assert features["hasSubsurface"] is True

    by_name = {s["name"]: s for s in raw_info["sets"]}
    assert by_name["FoliageMask"]["alphaMode"] == "MASK"
    assert by_name["FoliageMask"]["alphaCutoff"] == pytest.approx(0.4)
    assert by_name["FoliageMask"]["doubleSided"] is True
    assert by_name["CrystalCoat"]["features"]["ior"] == pytest.approx(1.52)
    assert by_name["CrystalCoat"]["features"]["clearcoat"]["factor"] == pytest.approx(0.8)
    assert by_name["CrystalCoat"]["features"]["sheen"] is not None
    assert by_name["CrystalCoat"]["features"]["subsurface"] is not None

    # Engine notes reflect cutout, double-sided, and advanced PBR features
    assert "Alpha Clip" in ds._material_note_for_engine("unity", features)
    assert "Masked" in ds._material_note_for_engine("unreal", features)
    assert "ALPHA_SCISSOR" in ds._material_note_for_engine("godot", features)
    assert "cull_disabled" in ds._material_note_for_engine("godot", features)

    # Aligned engine mapping in game_bundle
    mapping = game_bundle.engine_material_mapping(glb)
    g_leaf = next(m for m in mapping["godot"] if m["name"] == "FoliageMask")
    u_leaf = next(m for m in mapping["unity"] if m["name"] == "FoliageMask")
    ue_leaf = next(m for m in mapping["unreal"] if m["name"] == "FoliageMask")
    assert g_leaf["transparency"] == "ALPHA_SCISSOR" and g_leaf["cullMode"] == "cull_disabled"
    assert u_leaf["alphaClip"] is True and u_leaf["cullMode"] == "Off"
    assert ue_leaf["blendMode"] == "BLEND_Masked" and ue_leaf["twoSided"] is True

    # Godot bundle embeds ALPHA_SCISSOR_THRESHOLD + cull_disabled shader support and materialMapping in manifest.json
    stage = tmp_path / "stage"
    stage.mkdir()
    for lvl in range(3):
        (stage / f"lod{lvl}.glb").write_bytes(glb.read_bytes())
    (stage / "colliders.json").write_text('{"colliders": []}', encoding="utf-8")
    godot_zip = tmp_path / "foliage_godot.zip"
    game_bundle.bundle_project(stage, godot_zip)
    with ZipFile(godot_zip) as zf:
        asset_gd = zf.read("asset.gd").decode("utf-8")
        assert "ALPHA_SCISSOR_THRESHOLD" in asset_gd
        assert "render_mode cull_disabled;" in asset_gd
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["materialMapping"][0]["transparency"] == "ALPHA_SCISSOR"


# ---------------------------------------------------------------------------
# C2.1: Structured output_schema wiring in agent_cli, agent_step, plan, module_build, assemble
# ---------------------------------------------------------------------------

def test_c2_output_schema_wiring_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = FakeStore(tmp_path)
    schema = {
        "type": "object",
        "required": ["buildFrom"],
        "properties": {"buildFrom": {"type": "string", "enum": ["shape", "mat", "maps"]}},
        "additionalProperties": False,
    }
    work = tmp_path / "codex_split"
    cmd, env, _ = agent_cli.build_mcp_command(
        store, "codex", "/bin/codex", "plan it", work, "http://127.0.0.1:4178/mcp", "tok",
        workflow_stage="split", output_schema=schema,
    )
    assert "--output-schema" in cmd and "schema.json" in cmd
    assert "--output-last-message" in cmd and "result.json" in cmd
    assert (work / "schema.json").is_file()
    assert json.loads((work / "schema.json").read_text(encoding="utf-8")) == schema
    assert env["ASSETSTUDIO_OUTPUT_SCHEMA"] == str(work / "schema.json")

    # When workflow_stage == "shape" (MCP active), Codex must NOT override with --output-schema.
    work_shape = tmp_path / "codex_shape"
    cmd_shape, env_shape, _ = agent_cli.build_mcp_command(
        store, "codex", "/bin/codex", "build mesh", work_shape, "http://127.0.0.1:4178/mcp", "tok",
        workflow_stage="shape", output_schema=schema,
    )
    assert "--output-schema" not in cmd_shape
    assert env_shape["ASSETSTUDIO_OUTPUT_SCHEMA"] == str(work_shape / "schema.json")

    # Non-Codex provider keeps fallback cleanly without invalid flags.
    work_claude = tmp_path / "claude_split"
    cmd_claude, env_claude, _ = agent_cli.build_mcp_command(
        store, "claude", "/bin/claude", "plan it", work_claude, "http://127.0.0.1:4178/mcp", "tok",
        workflow_stage="split", output_schema=schema,
    )
    assert "--output-schema" not in cmd_claude
    assert env_claude["ASSETSTUDIO_OUTPUT_SCHEMA"] == str(work_claude / "schema.json")

    # ask_json passes output_schema to run_cli, reads result.json if present, and clears schema on RepairAnswer.
    seen_schemas: list[Any] = []

    def fake_run_cli(instruction, work_dir, *, cli, scope, timeout, cancel, on_event, syntax_only=False, output_schema=None):
        seen_schemas.append(output_schema)
        if len(seen_schemas) == 1:
            return '{"bad": 1}'
        (work_dir / "result.json").write_text('{"buildFrom": "mat"}', encoding="utf-8")
        return "ignored prose"

    monkeypatch.setattr(agent_step, "run_cli", fake_run_cli)

    def check_with_repair(raw):
        if raw.get("bad"):
            raise agent_step.RepairAnswer("fix", "repair now", lambda d: plan._check_build_from(d))
        return plan._check_build_from(raw)

    with run_context(FakeStore(tmp_path)):
        ans = agent_step.ask_json("build_from", "pick", check=check_with_repair, output_schema=schema)
    assert ans == {"buildFrom": "mat"}
    assert seen_schemas[0] == schema
    assert seen_schemas[1] is None  # cleared on RepairAnswer retry!


def test_codex_keeps_open_schemas_out_of_strict_mode(tmp_path: Path):
    closed = {"type": "object", "required": ["a", "b"], "additionalProperties": False, "properties": {
        "a": {"type": "array", "items": {"type": "string"}},
        "b": {"anyOf": [{"type": "null"}, {"type": "object", "required": [], "properties": {},
                                            "additionalProperties": False}]},
    }}
    assert agent_cli.codex_strict_schema(closed)
    for path, value in (
        (("properties", "b", "anyOf", 1, "additionalProperties"), True),  # open map below the root
        (("properties", "a", "items"), None),  # array without item type
        (("required",), ["a"]),  # optional field
    ):
        broken = json.loads(json.dumps(closed))
        node = broken
        for key in path[:-1]:
            node = node[key]
        if value is None:
            del node[path[-1]]
        else:
            node[path[-1]] = value
        assert not agent_cli.codex_strict_schema(broken), path

    # The module split carries dynamic finish and module maps, so it must not reach --output-schema.
    store = FakeStore(tmp_path)
    for schema in (plan.MODULE_SPLIT_SCHEMA, plan.MODULE_SECOND_LOOK_SCHEMA, plan.PLACEMENT_CORRECTION_SCHEMA):
        work = tmp_path / str(len(list(tmp_path.iterdir())))
        cmd, env, _ = agent_cli.build_mcp_command(
            store, "codex", "/bin/codex", "plan it", work, "http://127.0.0.1:4178/mcp", "tok",
            workflow_stage="split", output_schema=schema,
        )
        assert "--output-schema" not in cmd
        assert cmd[cmd.index("--output-last-message") + 1] == "result.json"
        assert json.dumps(schema, ensure_ascii=False, separators=(",", ":")) in cmd[-1]
        assert env["ASSETSTUDIO_OUTPUT_SCHEMA"] == str(work / "schema.json")


# ---------------------------------------------------------------------------
# C2.2: Dry-run incremental contact & penetration pre-check
# ---------------------------------------------------------------------------

def test_c2_dry_run_module_contacts_and_assemble_rework(tmp_path: Path):
    palette = solid_surfaces.validate_palette({"steel": ["606870", 0.4, 0.7]})
    box_glb = tmp_path / "box.glb"
    box_glb.write_bytes(
        solid_surfaces.export_glb(solid_model.construct([["box", "steel", 0, 0, 0, 100, 100, 100]], [1.0, 1.0, 1.0]), palette)
    )

    def make_state(top_center_y: float, *, embed: bool = False):
        comps = {
            "base": {
                "id": "base",
                "placements": [{"id": "base_1", "centerYUp": [0.0, 0.5, 0.0], "sizeYUp": [1.0, 1.0, 1.0], "rotationYDeg": 0.0}],
            },
            "top": {
                "id": "top",
                "mountOn": ["base"],
                "embedIn": ["base"] if embed else [],
                "placements": [{"id": "top_1", "centerYUp": [0.0, top_center_y, 0.0], "sizeYUp": [0.6, 0.6, 0.6], "rotationYDeg": 0.0}],
            },
        }
        return comps

    # 1. Clean contact (base y=[0,1], top y=[1.0,1.6]): passes both module dry-run and assemble dry-run.
    comps_ok = make_state(1.3)
    mstate = {
        "members": {"top": {"component": comps_ok["top"]}},
        "layout": {"base": {"component": comps_ok["base"]}, "top": {"component": comps_ok["top"]}},
        "siblingBuilt": {"base": {"glbPath": str(box_glb)}},
    }
    rep_ok = module_build.dry_run_module_contacts(mstate, {"top": {"glbPath": str(box_glb)}})
    assert rep_ok["ok"] is True and rep_ok["checkedSiblings"] == ["base"]

    # 2. Bad rework patch penetrating unchanged sibling (top center y=0.7 -> deeply inside base y=[0,1]): caught!
    comps_pen = make_state(0.7)
    mstate_pen = {
        "members": {"top": {"component": comps_pen["top"]}},
        "layout": {"base": {"component": comps_pen["base"]}, "top": {"component": comps_pen["top"]}},
        "siblingBuilt": {"base": {"glbPath": str(box_glb)}},
    }
    rep_pen = module_build.dry_run_module_contacts(mstate_pen, {"top": {"glbPath": str(box_glb)}})
    assert rep_pen["ok"] is False
    assert any(c["kind"] == "penetration" and c["member"] == "top" and c["peer"] == "base" for c in rep_pen["conflicts"])

    # Explicit embedIn permits the exact same overlap.
    comps_emb = make_state(0.7, embed=True)
    mstate_emb = {
        "members": {"top": {"component": comps_emb["top"]}},
        "layout": {"base": {"component": comps_emb["base"]}, "top": {"component": comps_emb["top"]}},
        "siblingBuilt": {"base": {"glbPath": str(box_glb)}},
    }
    assert module_build.dry_run_module_contacts(mstate_emb, {"top": {"glbPath": str(box_glb)}})["ok"] is True

    # 3. Detached mountOn seam (top floating at y=1.8 -> 0.5m gap): caught!
    comps_gap = make_state(1.8)
    asm_state = {
        "order": ["base", "top"],
        "targetLength": 1.6,
        "components": comps_ok,
        "built": {"base": {"glbPath": str(box_glb)}, "top": {"glbPath": str(box_glb)}},
    }
    rep_gap = assemble.dry_run_rework(asm_state, candidate_components={"top": comps_gap["top"]})
    assert rep_gap["ok"] is False
    assert any(c["kind"] == "mount_gap" and c["member"] == "top" for c in rep_gap["conflicts"])

    # 4. assemble.apply_highpoly blocks a conflicting placement move BEFORE committing to join/render!
    asm_state["verdict"] = {
        "accept": False,
        "score": 7.0,
        "missing": [],
        "issues": [{"componentId": "top", "from": "placement", "what": "move down"}],
        "placementUpdates": {"top": comps_pen["top"]},
    }
    rev = assemble.apply_highpoly(asm_state, {"action": "revise", "formValues": {"applyPlacements": True}})
    assert "components" not in rev  # bad placement move was rejected by dry-run!
    assert rev["history"][0]["reworkPrecheck"]["ok"] is False


# ---------------------------------------------------------------------------
# C2.3: Selective per-prototype rebake / re-splice reuses unchanged byte-for-byte
# ---------------------------------------------------------------------------

def test_c2_selective_prototype_rebake_reuses_unchanged_byte_for_byte(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, state = _build_two_prototype_master(tmp_path, monkeypatch)
    with run_context(store) as ctx:
        ctx.node_id = "retopo"
        state.update(ds.retopo(state))
        assert state["low"]["method"] == "analytic"
        ctx.node_id = "low_uv"
        state.update(game_surface.low_uv(state))
        ctx.node_id = "bake"
        state.update(ds.bake(state))
        ctx.node_id = "paint"
        state.update(game_surface.paint(state))

    prev_low_uv = state["lowUV"]
    prev_baked = state["baked"]
    a_atlas_path = prev_low_uv["prototypes"]["part_a"]["path"]
    a_atlas_sha = prev_low_uv["prototypes"]["part_a"]["sha256"]
    a_uv_glb = prev_low_uv["prototypes"]["part_a"]["prototypeGlbPath"]
    a_uv_glb_sha = prev_low_uv["prototypes"]["part_a"]["prototypeGlbSha256"]
    a_bake_maps = dict(prev_baked["prototypes"]["part_a"]["maps"])
    a_bake_hashes = dict(prev_baked["prototypes"]["part_a"]["hashes"])
    a_painted_glb = prev_baked["paintedPrototypes"]["part_a"]["glbPath"]
    a_painted_sha = prev_baked["paintedPrototypes"]["part_a"]["sha256"]

    # Spy on heavy compute helpers to prove untouched "part_a" is NEVER recomputed!
    atlas_calls: list[int] = []
    proj_calls: list[str] = []
    paint_calls: list[str] = []

    orig_atlas = game_surface._atlas
    orig_proj = game_surface._projection
    orig_sb_paint = solid_bake.paint

    def spy_atlas(ctx_, shells, recipe, size, cap):
        atlas_calls.append(len(shells))
        return orig_atlas(ctx_, shells, recipe, size, cap)

    def spy_proj(ctx_, source, target, rec, row, folder, base):
        proj_calls.append(folder.name)
        return orig_proj(ctx_, source, target, rec, row, folder, base)

    def spy_paint(info, palette):
        paint_calls.append(Path(info["maps"]["normal"]).parent.name)
        return orig_sb_paint(info, palette)

    monkeypatch.setattr(game_surface, "_atlas", spy_atlas)
    monkeypatch.setattr(game_surface, "_projection", spy_proj)
    monkeypatch.setattr(solid_bake, "paint", spy_paint)

    with run_context(store) as ctx:
        ctx.node_id = "low_uv_sel"
        uv_res = game_surface.low_uv(state, changed_prototypes={"part_b"}, previous_outputs=prev_low_uv)
        state.update(uv_res)
        assert state["lowUV"]["reusedPrototypes"] == ["part_a"]
        assert state["lowUV"]["recomputedPrototypes"] == ["part_b"]
        assert len(atlas_calls) == 1  # only part_b unwrapped!
        assert state["lowUV"]["prototypes"]["part_a"]["path"] == a_atlas_path
        assert state["lowUV"]["prototypes"]["part_a"]["sha256"] == a_atlas_sha
        assert state["lowUV"]["prototypes"]["part_a"]["prototypeGlbPath"] == a_uv_glb
        assert file_digest(Path(a_uv_glb)) == a_uv_glb_sha

        ctx.node_id = "bake_sel"
        bake_res = game_surface.project(
            state, ctx, Path(state["master"]["path"]), changed_prototypes={"part_b"}, previous_outputs=prev_baked
        )
        state.update(bake_res)
        assert state["baked"]["reusedPrototypes"] == ["part_a"]
        assert state["baked"]["recomputedPrototypes"] == ["part_b"]
        assert len(proj_calls) == 1  # only part_b raytraced!
        assert state["baked"]["prototypes"]["part_a"]["maps"] == a_bake_maps
        assert state["baked"]["prototypes"]["part_a"]["hashes"] == a_bake_hashes

        ctx.node_id = "paint_sel"
        paint_res = game_surface.paint(state, changed_prototypes={"part_b"}, previous_outputs=prev_baked)
        state.update(paint_res)
        assert state["baked"]["reusedPrototypes"] == ["part_a"]
        assert state["baked"]["recomputedPrototypes"] == ["part_b"]
        assert len(paint_calls) == 1  # only part_b repainted!
        assert state["baked"]["paintedPrototypes"]["part_a"]["glbPath"] == a_painted_glb
        assert file_digest(Path(a_painted_glb)) == a_painted_sha
        assert Path(state["baked"]["path"]).is_file()

    # Also verify QA subset fault routes through module_repair.selective_retopologize -> changedPrototypes=["part_b"]
    # and automatically flows into low_uv + ds.bake + paint reusing untouched part_a without passing explicit kwargs!
    from core_daemon.workflow.model3d import sample_repair

    def fake_refine(subset_recipes, subset_meshes, subset_copies, subset_limit, check):
        assert set(subset_recipes) == {"part_b"}  # NEVER touches part_a!
        return {"part_b": {"repaired": True, "reason": "test_subset_refine"}}

    monkeypatch.setattr(sample_repair, "refine", fake_refine)
    qa_fault_state = {
        **state,
        "qaRound": 1,
        "qa": {"passed": False, "faults": [{"part": "part_b_1", "fix": "retopo", "reason": "thin_edge"}]},
    }
    atlas_calls.clear()
    proj_calls.clear()
    paint_calls.clear()
    with run_context(store) as ctx:
        ctx.node_id = "retopo_sel"
        retopo_sel = ds.retopo(qa_fault_state)
        assert retopo_sel["low"]["method"] == "analytic"
        assert retopo_sel["low"]["changedPrototypes"] == ["part_b"]
        qa_fault_state.update(retopo_sel)
        ctx.node_id = "low_uv_auto"
        uv_auto = game_surface.low_uv(qa_fault_state)
        assert uv_auto["lowUV"]["reusedPrototypes"] == ["part_a"]
        assert uv_auto["lowUV"]["recomputedPrototypes"] == ["part_b"]
        qa_fault_state.update(uv_auto)
        ctx.node_id = "bake_auto"
        bake_auto = ds.bake(qa_fault_state)
        assert bake_auto["baked"]["reusedPrototypes"] == ["part_a"]
        assert bake_auto["baked"]["recomputedPrototypes"] == ["part_b"]
        qa_fault_state.update(bake_auto)
        ctx.node_id = "paint_auto"
        paint_auto = game_surface.paint(qa_fault_state)
        assert paint_auto["baked"]["reusedPrototypes"] == ["part_a"]
        assert paint_auto["baked"]["recomputedPrototypes"] == ["part_b"]
        assert len(proj_calls) == 1 and len(paint_calls) == 1


# ---------------------------------------------------------------------------
# C2.4: Disk peak reduction (skip copy on clean repair, hardlink, safe prune)
# ---------------------------------------------------------------------------

def test_c2_disk_peak_repair_skip_hardlink_and_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Hardlink on same volume + fallback to copy2 when os.link fails.
    src = tmp_path / "immutable.glb"
    src.write_bytes(b"glb-immutable-bytes-12345")
    dst_link = tmp_path / "linked.glb"
    mode = game_surface.link_or_copy(src, dst_link)
    assert mode == "hardlink"
    assert os.path.samefile(src, dst_link)

    def fail_link(a, b):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", fail_link)
    dst_copy = tmp_path / "copied.glb"
    assert game_surface.link_or_copy(src, dst_copy) == "copy"
    assert dst_copy.read_bytes() == src.read_bytes()

    # 2. Safe intermediate pruning removes only unprotected .npy/.glb files.
    old_npy = tmp_path / "old_atlas.npy"
    old_glb = tmp_path / "old_proto.glb"
    keep_glb = tmp_path / "master.glb"
    keep_json = tmp_path / "manifest.json"
    for p in (old_npy, old_glb, keep_glb, keep_json):
        p.write_bytes(b"0" * 128)
    report = ds.prune_superseded_intermediates([old_npy, old_glb, keep_glb, keep_json], keep=[keep_glb])
    assert not old_npy.exists() and not old_glb.exists()
    assert keep_glb.exists() and keep_json.exists()
    assert report["bytesFreed"] == 256

    # 3. deliver_steps.repair skips clean closed master WITHOUT allocating new_dir or copying high_source.glb!
    store = Store(tmp_path / "repair_store")
    pos, faces, norms, uvs = make_box_mesh((1.0, 1.0, 1.0), center=(0.0, 0.5, 0.0), subdiv=1)
    clean_glb = write_glb_parts(
        tmp_path / "clean_master.glb",
        [{"name": "Cube", "positions": pos, "faces": faces, "normals": norms, "uvs": uvs, "material": 0}],
        images_png=[make_checker_png(64, 4)],
    )
    with run_context(store) as ctx:
        ctx.node_id = "repair"
        rep_out = ds.repair({
            "assetType": "rigid_assembly",
            "master": {"path": str(clean_glb), "sha256": file_digest(clean_glb)},
            "budget": {"category": "medium_prop", "platform": "pc", "maxTriangles": 5000},
        })
        assert rep_out["repaired"]["repaired"] is False
        assert Path(rep_out["repaired"]["path"]) == clean_glb
        assert ctx._counter == 0  # Zero work dir created, zero high_source.glb duplicate written!


# ---------------------------------------------------------------------------
# C3.1 & C3.2: Explicit assetType dispatch + prompt counterexamples + organic_character rig handoff
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "prompt,name",
    [
        ("A heroic knight character with flowing hair and armor", "hero_character"),
        ("NOT a rigid machine, a lush green tree with leafy branches and ferns", "oak_foliage_tree"),
        ("organic humanoid creature elf warrior", "character_rig_mesh"),
    ],
)
def test_c3_asset_type_never_inferred_from_prompt_or_name(tmp_path: Path, prompt: str, name: str):
    store = Store(tmp_path / "store")
    concept = tmp_path / f"{name}.png"
    Image.new("RGB", (64, 64), (110, 120, 130)).save(concept)

    # Without an explicit assetType nothing is guessed from the wording or defaulted: it stays open for the planner.
    open_type = model_3d.prepare(store, {"conceptPath": str(concept), "prompt": prompt, "name": name})
    assert open_type["assetType"] is None
    with run_context(store):
        assert plan.intake(open_type)["assetType"] is None

    # Explicit assetType is preserved verbatim regardless of prompt/name wording.
    prepared = model_3d.prepare(
        store, {"conceptPath": str(concept), "prompt": prompt, "name": name, "assetType": "rigid_assembly"}
    )
    assert prepared["assetType"] == "rigid_assembly"
    with run_context(store):
        intake_out = plan.intake(prepared)
    assert intake_out["assetType"] == "rigid_assembly"
    assert ds._store_category(intake_out) == "scene_prop"

    # Invalid assetType rejected with clear structured error.
    with pytest.raises(Problem) as exc:
        model_3d.prepare(store, {"conceptPath": str(concept), "assetType": "guessed_type"})
    assert exc.value.code == "WORKFLOW_BAD_INPUT"


def test_c3_organic_character_dispatch_category_and_rig_linter_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = Store(tmp_path / "store")
    concept = tmp_path / "concept.png"
    Image.new("RGB", (96, 96), (120, 100, 90)).save(concept)

    # 1. Explicit organic_character skips rigid modular _module_split and routes to continuous "build" graph.
    prepared = model_3d.prepare(
        store,
        {"conceptPath": str(concept), "prompt": "a metal box crate", "name": "box_crate", "assetType": "organic_character"},
    )
    assert prepared["assetType"] == "organic_character"
    assert "module" in model_3d._inactive_graphs(prepared)

    split_reply = {
        "visibleKinds": 1,
        "targetLength": 1.8,
        "notes": "continuous character mesh",
        "parts": [
            {
                "id": "body",
                "label": "Body",
                "assembly": "main",
                "description": "Continuous humanoid body mesh",
                "details": ["head", "torso", "limbs"],
                "material": "cloth skin",
                "embedIn": [],
                "thin": False,
                "inferred": [],
                "placements": [{"id": "body_1", "centerYUp": [0, 0.9, 0], "sizeYUp": [0.6, 1.8, 0.4], "rotationYDeg": 0}],
            }
        ],
    }
    second_reply = {"missing": []}
    cli = install_cli(monkeypatch, [json.dumps(split_reply), json.dumps(second_reply)])
    with run_context(store) as ctx:
        ctx.node_id = "intake"
        st = {**prepared, **plan.intake(prepared)}
        ctx.node_id = "split"
        st.update(plan.split(st))
        assert st["assetType"] == "organic_character"
        assert st["modulePlan"] is None  # NEVER forced into rigid hard-surface modular splitting!
        assert "organic_character" in cli.calls[0]["instruction"]
        jobs = plan.part_children(st)
        assert len(jobs) == 1 and jobs[0]["graph"] == "build"
        assert jobs[0]["input"]["assetType"] == "organic_character"

    # 2. Store import preserves character category ("rigged_char") in arc & pack, and qa runs rig_linter.diagnose_asset!
    # Build a clean closed box with well-packed 3x2 non-overlapping UVs (>70% coverage, ~1000 px/m).
    pos, faces, norms, raw_uvs = make_box_mesh((0.5, 0.5, 0.5), center=(0.0, 0.25, 0.0), subdiv=1)
    packed_uvs = raw_uvs.copy()
    for fi in range(6):
        col, row = fi % 3, fi // 3
        u0, u1 = col * (1.0 / 3.0) + 0.02, (col + 1) * (1.0 / 3.0) - 0.02
        v0, v1 = row * 0.5 + 0.02, (row + 1) * 0.5 - 0.02
        sl = slice(fi * 4, (fi + 1) * 4)
        u = raw_uvs[sl, 0]
        v = raw_uvs[sl, 1]
        u = (u - u.min()) / max(1e-6, u.max() - u.min())
        v = (v - v.min()) / max(1e-6, v.max() - v.min())
        packed_uvs[sl, 0] = u0 + u * (u1 - u0)
        packed_uvs[sl, 1] = v0 + v * (v1 - v0)
    char_glb = write_glb_parts(
        tmp_path / "char.glb",
        [{"name": "Body", "positions": pos, "faces": faces, "normals": norms, "uvs": packed_uvs, "material": 0}],
        images_png=[make_checker_png(2048, 8)],
    )
    # Stub Blender engineering import so this unit test runs cleanly on headless CI runners without Blender.
    from core_daemon.workflow.model3d import engineering as _m3d_eng

    monkeypatch.setattr(_m3d_eng, "imported", lambda *a, **kw: {})
    with run_context(store) as ctx:
        ctx.node_id = "arc"
        arc_out = ds.arc({"name": "Hero", "assetType": "organic_character", "bestAssembly": {"glbPath": str(char_glb)}})
        stored_master = store.asset(arc_out["master"]["assetId"])
        assert stored_master["category"] == "rigged_char"
        assert "character" in (stored_master.get("tags") or [])
        assert ds.delivery_spec({"assetType": "organic_character"})["category"] == "character"

    # Stub Blender roundtrip & light check in QA so we isolate real topology + rig_linter handoff cleanly.
    def fake_roundtrip(glb_path, work_dir, engines, **kw):
        stats = ds._measure_glb_mesh_stats(glb_path)
        snap = {
            "triangles": stats["triangles"], "ngons": 0, "lodCount": 1, "longest": stats["longest"],
            "size": stats["size"], "names": ["Body"], "materialSlots": ["Mat0"], "materialCount": 1,
            "textureRefCount": 1, "nodeScales": [[1.0, 1.0, 1.0]],
        }
        return [{"engine": "generic", "format": "glb", "expected": snap, "reimported": snap}]

    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", fake_roundtrip)
    monkeypatch.setattr(ds.material_process, "run_light_check", lambda *a, **kw: {"passed": True, "failures": []})

    # Prepare LODs + colliders for QA
    lod_dir = tmp_path / "lods"
    lod_dir.mkdir()
    lod_paths = []
    levels = []
    for i in range(3):
        lp = lod_dir / f"lod{i}.glb"
        lp.write_bytes(char_glb.read_bytes())
        lod_paths.append(str(lp))
        levels.append({"level": i, "path": str(lp), "sha256": file_digest(lp), "triangles": 12, "target": 12})

    # Case A: Unrigged character -> NO_ARMATURE -> non-fatal diagnostic (needs_rigging), QA still passes!
    rig_calls: list[str] = []

    def fake_diagnose_unrigged(st_, aid, fps=30):
        rig_calls.append(aid)
        return {
            "ok": True,
            "healthScore": 65,
            "pass": False,
            "skeletonKind": "none",
            "boneCount": 0,
            "restPose": "unknown",
            "issues": [{"severity": "error", "code": "NO_ARMATURE", "message": "缺少骨骼", "autoFixable": False}],
        }

    monkeypatch.setattr(rig_linter, "diagnose_asset", fake_diagnose_unrigged)
    qa_state = {
        "name": "Hero",
        "assetType": "organic_character",
        "engines": ["generic"],
        "budget": {"category": "character", "platform": "pc", "maxTriangles": 12000},
        "master": arc_out["master"],
        "lods": {"dir": str(lod_dir), "lod0Path": lod_paths[0], "paths": lod_paths, "levels": levels},
        "colliders": {"colliders": [{"name": "Body", "nodeIndex": 0, "points": pos.tolist(), "matrix": np.eye(4).flatten().tolist()}]},
    }
    monkeypatch.setattr(ds.delivery_checks, "levels", lambda *a, **kw: {"passed": True, "defects": []})
    monkeypatch.setattr(ds.delivery_checks, "collision", lambda *a, **kw: {"passed": True, "defects": []})
    with run_context(store) as ctx:
        ctx.node_id = "qa"
        qa_unrigged = ds.qa(qa_state)
    assert len(rig_calls) == 1
    assert qa_unrigged["qa"]["passed"] is True
    assert qa_unrigged["rigReport"]["status"] == "needs_rigging"
    assert qa_unrigged["rigReport"]["needsRigging"] is True
    assert qa_unrigged["rigReport"]["motionStudioReady"] is False
    assert qa_unrigged["qa"]["checks"]["rig_handoff"]["nonFatal"] is True

    # Case B: Rigged humanoid GLB -> passes rig_linter cleanly for Motion Studio handoff!
    def fake_diagnose_rigged(st_, aid, fps=30):
        rig_calls.append(aid)
        return {
            "ok": True,
            "healthScore": 98,
            "pass": True,
            "skeletonKind": "Humanoid (52 骨)",
            "boneCount": 52,
            "restPose": "A-Pose",
            "issues": [],
        }

    monkeypatch.setattr(rig_linter, "diagnose_asset", fake_diagnose_rigged)
    with run_context(store) as ctx:
        ctx.node_id = "qa"
        qa_rigged = ds.qa(qa_state)
    assert qa_rigged["qa"]["passed"] is True
    assert qa_rigged["rigReport"]["status"] == "ready"
    assert qa_rigged["rigReport"]["motionStudioReady"] is True
    assert qa_rigged["rigReport"]["boneCount"] == 52

    # Pack preserves character store category ("rigged_char", never "scene_prop") and writes rigReport into delivery_manifest.json!
    with run_context(store) as ctx:
        ctx.node_id = "pack"
        marks: set[str] = set()
        ctx.mark = marks.add  # type: ignore[attr-defined]
        ctx.marked = marks.__contains__  # type: ignore[attr-defined]
        pack_out = ds.pack({**qa_state, **qa_rigged, "passed": True})
    stored_pkg = store.asset(pack_out["package"]["assetId"])
    assert stored_pkg["category"] == "rigged_char"
    assert "character" in (stored_pkg.get("tags") or [])
    manifest = json.loads(Path(pack_out["package"]["manifestPath"]).read_text(encoding="utf-8"))
    assert manifest["assetType"] == "organic_character"
    assert manifest["deliverySpec"]["category"] == "character"
    assert manifest["rigReport"]["motionStudioReady"] is True

    # Counterexample: rigid_assembly NEVER calls rig_linter even when named "HeroCharacter"!
    rig_calls.clear()
    with run_context(store) as ctx:
        ctx.node_id = "qa"
        qa_rigid = ds.qa({**qa_state, "name": "HeroCharacter", "assetType": "rigid_assembly"})
    assert rig_calls == []
    assert "rigReport" not in qa_rigid


# ---------------------------------------------------------------------------
# C3.3: Cutout foliage open double-sided MASK cards vs rigid_assembly closed enforcement
# ---------------------------------------------------------------------------

def test_c3_cutout_foliage_open_mask_cards_pass_qa_while_rigid_assembly_enforces_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. solid_surfaces accepts explicit alphaMode="MASK", alphaCutoff, doubleSided=True and passes check_uvs.
    foliage_palette = solid_surfaces.validate_palette({
        "leaf": ["3b8a3e", 0.65, 0.0, {}, 0, 1.0, 1.0, {"alphaMode": "MASK", "alphaCutoff": 0.45, "doubleSided": True}],
        "leaf_dict": {
            "color": "2f7333",
            "roughness": 0.7,
            "metallic": 0.0,
            "alphaMode": "MASK",
            "alphaCutoff": 0.35,
            "doubleSided": True,
        },
    })
    assert solid_surfaces.palette_render_flags(foliage_palette["leaf"]) == {
        "alphaMode": "MASK", "alphaCutoff": 0.45, "doubleSided": True,
    }
    assert solid_surfaces.palette_render_flags(foliage_palette["leaf_dict"]) == {
        "alphaMode": "MASK", "alphaCutoff": 0.35, "doubleSided": True,
    }
    solid_glb = tmp_path / "solid_leaf.glb"
    solid_glb.write_bytes(
        solid_surfaces.export_glb(
            solid_model.construct([["box", "leaf", 0, 0, 0, 100, 100, 100]], [0.5, 0.5, 0.5]),
            foliage_palette,
        )
    )
    doc = _load_glb(solid_glb)
    mat0 = doc.gltf["materials"][0]
    assert mat0["alphaMode"] == "MASK"
    assert mat0["alphaCutoff"] == pytest.approx(0.45)
    assert mat0["doubleSided"] is True
    # The material carries the whole palette entry, so its key matches the texture pages and the master scene.
    assert mat0["extras"]["studioTile"]["parameters"] == foliage_palette["leaf"]
    assert material_source.material_key(mat0["extras"]["studioTile"]["parameters"]) == material_source.material_key(
        foliage_palette["leaf"]
    )
    assert not stage_quality.check_uvs(solid_glb)["defects"]

    # 2. Open double-sided MASK foliage cards with transferred canopy normals:
    #    - cutout_foliage (require_closed=False) PASSES topology QA!
    #    - rigid_assembly (require_closed=True) FAILS closed_watertight!
    card_glb = _make_open_foliage_card_glb(tmp_path / "foliage_cards.glb")
    topo_foliage = stage_quality.check_topology(card_glb, require_closed=False)
    assert topo_foliage["passed"] is True, topo_foliage["defects"]
    assert topo_foliage["metrics"]["boundaryEdges"] > 0

    topo_rigid = stage_quality.check_topology(card_glb, require_closed=True)
    assert topo_rigid["passed"] is False
    assert any("closed_watertight" in d for d in topo_rigid["defects"])

    # 3. deliver_steps.qa dispatches require_closed from explicit assetType only.
    store = Store(tmp_path / "store")
    lod_dir = tmp_path / "lods"
    lod_dir.mkdir()
    lod_paths, levels = [], []
    for i in range(3):
        lp = lod_dir / f"lod{i}.glb"
        lp.write_bytes(card_glb.read_bytes())
        lod_paths.append(str(lp))
        levels.append({"level": i, "path": str(lp), "sha256": file_digest(lp), "triangles": 4, "target": 4})

    def fake_roundtrip(glb_path, work_dir, engines, **kw):
        stats = ds._measure_glb_mesh_stats(glb_path)
        snap = {
            "triangles": stats["triangles"], "ngons": 0, "lodCount": 1, "longest": stats["longest"],
            "size": stats["size"], "names": ["LeafCluster"], "materialSlots": ["LeafCutout"], "materialCount": 1,
            "textureRefCount": 1, "nodeScales": [[1.0, 1.0, 1.0]],
        }
        return [{"engine": "generic", "format": "glb", "expected": snap, "reimported": snap}]

    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", fake_roundtrip)
    monkeypatch.setattr(ds.material_process, "run_light_check", lambda *a, **kw: {"passed": True, "failures": []})
    monkeypatch.setattr(ds.delivery_checks, "levels", lambda *a, **kw: {"passed": True, "defects": []})
    monkeypatch.setattr(ds.delivery_checks, "collision", lambda *a, **kw: {"passed": True, "defects": []})
    base_qa_state = {
        "name": "FernBush",
        "engines": ["generic"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 2000},
        "lods": {"dir": str(lod_dir), "lod0Path": lod_paths[0], "paths": lod_paths, "levels": levels},
        "colliders": {"colliders": [{"name": "LeafCluster", "nodeIndex": 0, "points": [[0, 0, 0]], "matrix": np.eye(4).flatten().tolist()}]},
    }
    with run_context(store) as ctx:
        ctx.node_id = "qa"
        res_foliage = ds.qa({**base_qa_state, "assetType": "cutout_foliage"})
        res_rigid = ds.qa({**base_qa_state, "assetType": "rigid_assembly"})
    assert res_foliage["qa"]["checks"]["topology"]["status"] == "passed"
    assert res_rigid["qa"]["checks"]["topology"]["status"] == "failed"

    # 4. blender_session_runner.py does not flag doubleSided as defect on MASK / CLIP cutout materials.
    runner_src = Path("core_daemon/scripts/blender_session_runner.py").read_text(encoding="utf-8")
    assert "_is_cutout_mask_material" in runner_src
    assert 'blend_method' in runner_src and 'alphaMode' in runner_src
