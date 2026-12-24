"""Regression and counterexample tests for Blender script, material, and engine bridge cleanup."""
from __future__ import annotations

import json
import runpy
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_materials  # noqa: E402
from core_daemon import blender, publish  # noqa: E402


def _write_glb(path: Path, doc: dict) -> Path:
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw)) % 4
    raw += b" " * pad
    total = 12 + 8 + len(raw)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, total, len(raw), b"JSON") + raw)
    return path


def test_scripts_shared_with_the_bridges_are_byte_identical() -> None:
    bridges = ROOT / "bridges"
    shared = [path for path in SCRIPTS_DIR.glob("*.py") if (bridges / path.name).is_file()]
    assert shared
    assert [path.name for path in shared if path.read_bytes() != (bridges / path.name).read_bytes()] == []


def test_validate_direction_spec_accepts_canonical_only() -> None:
    for canonical in ("along_up", "along_horizontal", "along_depth", "along_long_axis", "along_short_axis"):
        assert studio_materials.validate_direction_spec(canonical, "layer[0]") == canonical

    assert studio_materials.validate_direction_spec(45.0, "layer[0]") == 45.0
    assert studio_materials.validate_direction_spec([0.0, 3.0, 4.0], "layer[0]") == [0.0, 0.6, 0.8]

    for rejected in ("up", "z", "along_z", "long_axis", "along the long axis"):
        with pytest.raises(ValueError):
            studio_materials.validate_direction_spec(rejected, "layer[0]")


def test_publish_clip_loop_metadata_uses_explicit_flags_not_names(tmp_path: Path) -> None:
    glb_unmarked = _write_glb(
        tmp_path / "walk_unmarked.glb",
        {"asset": {"version": "2.0"}, "animations": [{"name": "Walk_Loop"}, {"name": "Idle"}]},
    )
    assert publish._collect_clip_loop_metadata(glb_unmarked, {"kind": "import"}) == {}

    glb_custom = _write_glb(
        tmp_path / "zeta.glb",
        {"asset": {"version": "2.0"}, "animations": [{"name": "Zeta"}]},
    )
    assert publish._collect_clip_loop_metadata(glb_custom, {"loopBlendFrames": 6}) == {
        "Zeta": {"loop": True}
    }
    assert publish._collect_clip_loop_metadata(glb_custom, {"loop": False}) == {
        "Zeta": {"loop": False}
    }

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


def test_an_unknown_blend_mode_is_refused() -> None:
    below, above = np.array([[0.2, 0.4, 0.6]], np.float32), np.array([[0.8, 0.5, 0.1]], np.float32)
    alpha = np.array([0.5], np.float32)
    for mode in ("normal", "multiply", "screen", "add", "overlay"):
        assert studio_materials._blend_linear_rgb(below, above, alpha, mode).shape == (1, 3)
    with pytest.raises(ValueError, match="Unknown blend mode"):
        studio_materials._blend_linear_rgb(below, above, alpha, "darken_magic")


def test_a_painted_layer_needs_a_picture_that_opens(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a valid png")
    for picture, error in ((tmp_path / "missing.png", FileNotFoundError), (corrupt, Exception)):
        layer = {"type": "painted_surface", "image_path": str(picture), "opacity": 1.0}
        with pytest.raises(error):
            studio_materials.measure_emissive_part_color({"layers": [layer]}, emissive_strength=1.0)


def test_the_unreal_parts_importer_refuses_a_corrupt_glb(tmp_path: Path, monkeypatch) -> None:
    names = ("EditorAssetSubsystem", "BlueprintEditorLibrary", "SubobjectDataSubsystem", "SubobjectDataBlueprintFunctionLibrary")
    monkeypatch.setitem(sys.modules, "unreal", SimpleNamespace(
        get_editor_subsystem=lambda *a: None, get_engine_subsystem=lambda *a: None, log=lambda *a, **k: None,
        **dict.fromkeys(names, object)))
    importer = runpy.run_path(str(ROOT / "bridges" / "unreal" / "import_parts.py"), run_name="import_parts")
    corrupt = tmp_path / "corrupt.glb"
    corrupt.write_bytes(b"BAD!")
    with pytest.raises(ValueError, match="Incomplete GLB"):
        importer["_read_glb_json"](corrupt)


# Runs each script in one Blender, as if it had been started with those arguments, and records how it ended.
RUN_ALL = """
import json, runpy, sys
jobs, report = sys.argv[-2:]
ended = []
for script, arguments in json.load(open(jobs, encoding="utf-8")):
    sys.argv = ["blender", "--", *arguments]
    try:
        runpy.run_path(script, run_name="__main__")
        ended.append("")
    except Exception as exc:
        ended.append(str(exc))
json.dump(ended, open(report, "w", encoding="utf-8"))
"""


@pytest.mark.blender
def test_blender_scripts_refuse_unknown_modes_and_operations(tmp_path: Path) -> None:
    bundle, cube = tmp_path / "ref_bundle.npz", tmp_path / "cube.py"
    np.savez(bundle, mask_top=np.ones((32, 32), dtype=np.uint8))
    cube.write_text("import bpy\nbpy.ops.mesh.primitive_cube_add(size=1.0)\n", encoding="utf-8")
    model = _write_glb(tmp_path / "empty.glb", {"asset": {"version": "2.0"}})
    jobs = [(str(SCRIPTS_DIR / "blender_light_check.py"),
             [str(model), str(tmp_path / "light"), json.dumps({"mode": "invalid_mode_xyz"})])]
    for name, change in (("op", {"op": "bogus_op", "axis": "z"}), ("axis", {"op": "translate", "axis": "w"})):
        request = tmp_path / f"{name}.json"
        request.write_text(json.dumps({
            "op": "auto_fit", "clear_scene": True, "script_path": str(cube), "autofit_spec": {
                "bundleNpzPath": str(bundle),
                "transformGroups": [{"name": "g1", "objects": ["Cube"], "range": [-0.1, 0.1], **change}]}}), encoding="utf-8")
        jobs.append((str(SCRIPTS_DIR / "blender_session_runner.py"),
                     [str(tmp_path / f"{name}.blend"), str(request), str(tmp_path / f"{name}_meta.json")]))
    driver, listed, report = tmp_path / "driver.py", tmp_path / "jobs.json", tmp_path / "report.json"
    driver.write_text(RUN_ALL, encoding="utf-8")
    listed.write_text(json.dumps(jobs), encoding="utf-8")
    blender.run(driver, [listed, report], cwd=tmp_path, what="scripts", writes=[report], timeout=120)
    light, *fits = json.loads(report.read_text("utf-8"))
    assert "Unknown light check mode" in light and fits == ["", ""]
    for name, message in (("op", "unknown op"), ("axis", "invalid axis")):
        result = json.loads((tmp_path / f"{name}_meta.json").read_text("utf-8"))
        assert result["ok"] is False and message in result["autoFit"]["error"]
