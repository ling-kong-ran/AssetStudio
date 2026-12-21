"""Regression and counterexample tests for Blender script, material, and engine bridge cleanup."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_materials  # noqa: E402
from core_daemon import publish  # noqa: E402


def _write_glb(path: Path, doc: dict) -> Path:
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw)) % 4
    raw += b" " * pad
    total = 12 + 8 + len(raw)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, total, len(raw), b"JSON") + raw)
    return path


def test_runner_copies_byte_identical() -> None:
    for name in (
        "assetstudio_hardsurface_kit.py",
        "assetstudio_quad_kit.py",
        "assetstudio_topo_audit.py",
        "assetstudio_topo_optimizer.py",
        "blender_session_runner.py",
        "blender_assemble_runner.py",
        "blender_mcp_runner.py",
    ):
        src = (ROOT / "core_daemon" / "scripts" / name).read_bytes()
        dst = (ROOT / "bridges" / name).read_bytes()
        assert src == dst, f"bridges/{name} drifted from core_daemon/scripts/{name}"


def test_validate_direction_spec_accepts_canonical_only() -> None:
    for canonical in ("along_up", "along_horizontal", "along_depth", "along_long_axis", "along_short_axis"):
        assert studio_materials.validate_direction_spec(canonical, "layer[0]") == canonical

    assert studio_materials.validate_direction_spec(45.0, "layer[0]") == 45.0
    assert studio_materials.validate_direction_spec([0.0, 3.0, 4.0], "layer[0]") == [0.0, 0.6, 0.8]

    for rejected in (
        "up",
        "vertical",
        "horizontal",
        "z",
        "x",
        "y",
        "along_vertical",
        "along_z",
        "along the long axis",
        "long_axis",
        "short_axis",
        "forward",
    ):
        with pytest.raises(ValueError):
            studio_materials.validate_direction_spec(rejected, "layer[0]")


def test_publish_clip_loop_metadata_uses_explicit_flags_not_names(tmp_path: Path) -> None:
    # Clip named "Walk_Loop" / "Idle" must NOT loop unless explicitly marked
    glb_unmarked = _write_glb(
        tmp_path / "walk_unmarked.glb",
        {"asset": {"version": "2.0"}, "animations": [{"name": "Walk_Loop"}, {"name": "Idle"}]},
    )
    assert publish._collect_clip_loop_metadata(glb_unmarked, {"operation": {"kind": "import"}}) == {}

    # Arbitrary clip name "Zeta" DOES loop when producer sets loopBlendFrames > 0 or loop=True
    glb_custom = _write_glb(
        tmp_path / "zeta.glb",
        {"asset": {"version": "2.0"}, "animations": [{"name": "Zeta"}]},
    )
    assert publish._collect_clip_loop_metadata(glb_custom, {"operation": {"loopBlendFrames": 6}}) == {
        "Zeta": {"loop": True}
    }
    assert publish._collect_clip_loop_metadata(glb_custom, {"operation": {"loop": False}}) == {
        "Zeta": {"loop": False}
    }

    # Explicit glTF animation extras.loop overrides
    glb_extras = _write_glb(
        tmp_path / "extras.glb",
        {
            "asset": {"version": "2.0"},
            "animations": [
                {"name": "Alpha", "extras": {"loop": True}},
                {"name": "Walk_Loop", "extras": {"loop": False}},
            ],
        },
    )
    assert publish._collect_clip_loop_metadata(glb_extras, None) == {
        "Alpha": {"loop": True},
        "Walk_Loop": {"loop": False},
    }

    # VFX scene extras design.loop controls StudioTimeline explicitly
    glb_vfx_loop = _write_glb(
        tmp_path / "vfx_loop.glb",
        {
            "asset": {"version": "2.0"},
            "scenes": [{"extras": {"assetStudioVfx": {"items": [{"graph": {"design": {"loop": True}}}]}}}],
            "animations": [{"name": "StudioTimeline"}],
        },
    )
    assert publish._collect_clip_loop_metadata(glb_vfx_loop, None) == {"StudioTimeline": {"loop": True}}

    glb_vfx_once = _write_glb(
        tmp_path / "vfx_once.glb",
        {
            "asset": {"version": "2.0"},
            "scenes": [{"extras": {"assetStudioVfx": {"items": [{"graph": {"design": {"loop": False}}}]}}}],
            "animations": [{"name": "StudioTimeline"}],
        },
    )
    assert publish._collect_clip_loop_metadata(glb_vfx_once, None) == {"StudioTimeline": {"loop": False}}


def test_publish_gltf_collider_names_from_explicit_extras_only(tmp_path: Path) -> None:
    glb = _write_glb(
        tmp_path / "colliders.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [
                {"name": "Prop_Collider"},  # name suffix alone must NOT mark a collider
                {"name": "HullEnvelope", "extras": {"assetstudio_collider": True}},
                {"name": "ShieldHull", "mesh": 0},
            ],
            "meshes": [{"name": "ShieldMesh", "extras": {"assetstudio_collider": True}}],
        },
    )
    assert publish._collect_gltf_collider_names(glb) == ["HullEnvelope", "ShieldHull"]


def test_engine_importers_and_vfx_quality_contracts() -> None:
    gd = (ROOT / "bridges" / "godot" / "import_model.gd").read_text("utf-8")
    assert '"idle"' not in gd and '"walk"' not in gd and '"run"' not in gd
    assert "studio_timeline" not in gd
    assert 'manifest.get("clips"' in gd

    unity = (ROOT / "bridges" / "unity" / "AssetStudioBridge.cs").read_text("utf-8")
    assert 'EndsWith("_Collider"' not in unity
    assert "assetstudio_collider" in unity
    assert "job.colliders" in unity

    for rel in ("bridges/vfx/StudioEffect.cs", "bridges/vfx/Surface.cs"):
        cs = (ROOT / rel).read_text("utf-8")
        assert "Debug.LogError" in cs
        assert 's == "high"' in cs

    for rel in ("bridges/vfx/Surface.gd", "bridges/vfx/effect.gd"):
        gd_vfx = (ROOT / rel).read_text("utf-8")
        assert 'if s == "high":' in gd_vfx
        assert "push_error(" in gd_vfx


def test_studio_materials_rejects_unknown_blend_mode_and_missing_painted_image(tmp_path: Path) -> None:
    import numpy as np

    dst = np.array([[0.2, 0.4, 0.6]], dtype=np.float32)
    src = np.array([[0.8, 0.5, 0.1]], dtype=np.float32)
    alpha = np.array([0.5], dtype=np.float32)
    for valid in ("normal", "multiply", "screen", "add", "overlay"):
        out = studio_materials._blend_linear_rgb(dst, src, alpha, valid)
        assert out.shape == (1, 3)

    with pytest.raises(ValueError, match="Unknown blend mode"):
        studio_materials._blend_linear_rgb(dst, src, alpha, "darken_magic")

    # Missing painted_surface image must raise instead of silently ignoring layer color
    missing_img = tmp_path / "does_not_exist.png"
    with pytest.raises(FileNotFoundError):
        studio_materials.measure_emissive_part_color(
            {
                "layers": [
                    {"type": "painted_surface", "image_path": str(missing_img), "opacity": 1.0},
                ]
            },
            emissive_strength=1.0,
        )

    # Corrupt painted_surface image must also raise
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a valid png")
    with pytest.raises(Exception):
        studio_materials.measure_emissive_part_color(
            {
                "layers": [
                    {"type": "painted_surface", "image_path": str(corrupt_img), "opacity": 1.0},
                ]
            },
            emissive_strength=1.0,
        )


def test_unreal_importers_propagate_corrupt_glb_and_licence_json(tmp_path: Path) -> None:
    import importlib.util
    import types

    # Load bridges/unreal/import_asset.py with stubbed unreal module
    fake_ue = types.SimpleNamespace(log=lambda *a, **k: None)
    sys.modules.setdefault("unreal", fake_ue)
    spec_a = importlib.util.spec_from_file_location("test_ue_import_asset", ROOT / "bridges" / "unreal" / "import_asset.py")
    assert spec_a and spec_a.loader
    mod_a = importlib.util.module_from_spec(spec_a)
    spec_a.loader.exec_module(mod_a)

    assert mod_a._read_glb_licence(tmp_path / "absent.glb") is None
    corrupt = tmp_path / "corrupt.glb"
    corrupt.write_bytes(b"BAD!")
    with pytest.raises(ValueError, match="Incomplete GLB header"):
        mod_a._read_glb_licence(corrupt)

    # Load bridges/unreal/import_parts.py with stubbed unreal module
    fake_ue_parts = types.SimpleNamespace(
        get_editor_subsystem=lambda *a: None,
        get_engine_subsystem=lambda *a: None,
        EditorAssetSubsystem=object,
        BlueprintEditorLibrary=object,
        SubobjectDataSubsystem=object,
        SubobjectDataBlueprintFunctionLibrary=object,
        log=lambda *a, **k: None,
    )
    prev_ue = sys.modules.get("unreal")
    sys.modules["unreal"] = fake_ue_parts
    try:
        spec_p = importlib.util.spec_from_file_location("test_ue_import_parts", ROOT / "bridges" / "unreal" / "import_parts.py")
        assert spec_p and spec_p.loader
        mod_p = importlib.util.module_from_spec(spec_p)
        spec_p.loader.exec_module(mod_p)
    finally:
        if prev_ue is not None:
            sys.modules["unreal"] = prev_ue
        else:
            sys.modules.pop("unreal", None)

    with pytest.raises(ValueError):
        mod_p.log_licence_notice(tmp_path / "m.glb", {"asset": {"extras": {"assetstudio": "{bad json"}}})

    (tmp_path / "manifest.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError):
        mod_p.log_licence_notice(tmp_path / "m.glb", {"asset": {"extras": {}}})


def test_blender_scripts_reject_invalid_modes_and_ops_with_real_blender(tmp_path: Path) -> None:
    import subprocess
    from core_daemon.production import ProductionError, find_blender_executable

    try:
        blender = find_blender_executable()
    except ProductionError:
        pytest.skip("Blender not installed")

    # 1. blender_light_check rejects unknown mode instead of falling back to quick
    dummy_glb = _write_glb(tmp_path / "empty.glb", {"asset": {"version": "2.0"}})
    proc = subprocess.run(
        [
            str(blender),
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(ROOT / "core_daemon" / "scripts" / "blender_light_check.py"),
            "--",
            str(dummy_glb),
            str(tmp_path / "lc_out"),
            json.dumps({"mode": "invalid_mode_xyz"}),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "Unknown light check mode" in (proc.stderr + proc.stdout)

    # 2. blender_session_runner auto_fit rejects unknown op and unknown axis
    import numpy as np

    bundle_npz = tmp_path / "ref_bundle.npz"
    np.savez(bundle_npz, mask_top=np.ones((32, 32), dtype=np.uint8))
    cube_script = tmp_path / "cube.py"
    cube_script.write_text("import bpy\nbpy.ops.mesh.primitive_cube_add(size=1.0)\n", encoding="utf-8")
    session_blend = tmp_path / "session.blend"
    req_path = tmp_path / "req.json"
    meta_path = tmp_path / "meta.json"

    req_path.write_text(
        json.dumps(
            {
                "op": "auto_fit",
                "clear_scene": True,
                "script_path": str(cube_script),
                "autofit_spec": {
                    "bundleNpzPath": str(bundle_npz),
                    "transformGroups": [
                        {"name": "g1", "op": "bogus_op", "axis": "z", "objects": ["Cube"], "range": [-0.1, 0.1]}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    proc2 = subprocess.run(
        [
            str(blender),
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(ROOT / "core_daemon" / "scripts" / "blender_session_runner.py"),
            "--",
            str(session_blend),
            str(req_path),
            str(meta_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc2.returncode == 0, proc2.stderr
    res_data = json.loads(meta_path.read_text("utf-8"))
    assert res_data["ok"] is False
    assert "unknown op" in res_data["autoFit"]["error"]

    req_path.write_text(
        json.dumps(
            {
                "op": "auto_fit",
                "clear_scene": True,
                "script_path": str(cube_script),
                "autofit_spec": {
                    "bundleNpzPath": str(bundle_npz),
                    "transformGroups": [
                        {"name": "g1", "op": "translate", "axis": "w", "objects": ["Cube"], "range": [-0.1, 0.1]}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    proc3 = subprocess.run(
        [
            str(blender),
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(ROOT / "core_daemon" / "scripts" / "blender_session_runner.py"),
            "--",
            str(session_blend),
            str(req_path),
            str(meta_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc3.returncode == 0, proc3.stderr
    res_data3 = json.loads(meta_path.read_text("utf-8"))
    assert res_data3["ok"] is False
    assert "invalid axis" in res_data3["autoFit"]["error"]
