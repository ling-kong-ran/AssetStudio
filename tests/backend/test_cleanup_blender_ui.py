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
    for name in ("blender_session_runner.py", "blender_assemble_runner.py", "blender_mcp_runner.py"):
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
