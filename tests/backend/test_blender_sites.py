"""Places that start Blender with their own script text, each run once with the real program.

The other tests replace `blender.run_source`, so they do not see a script that reads another key than the caller sends,
or that hands back no result."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import pytest
from stage_quality_helpers import make_box_mesh, make_checker_png, write_glb_parts

from core_daemon import face_retopo, material_process, model_import, motion_library, motion_tools, rig_linter
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem, Store
from core_daemon.workflow.model3d import deliver_steps

pytestmark = pytest.mark.blender

ROOT = Path(__file__).resolve().parents[2]
MANNEQUIN = ROOT / "bridges/mannequins/female_mannequin.glb"
STANDARD = "assetstudio_mannequin"


def _has_graphics() -> bool:
    """Workbench and EEVEE need the system's EGL on Linux, which a server may not have; Cycles does without."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        return bool(ctypes.CDLL("libEGL.so.1"))
    except OSError:
        return False


needs_graphics = pytest.mark.skipif(not _has_graphics(), reason="needs the system library libEGL")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


def _box(path: Path, subdiv: int = 1) -> Path:
    points, faces, normals, uvs = make_box_mesh((0.8, 0.8, 0.8), center=(0.0, 0.4, 0.0), subdiv=subdiv)
    return write_glb_parts(path, [{"name": "Crate", "positions": points, "faces": faces, "normals": normals, "uvs": uvs,
                                   "material": 0}], images_png=[make_checker_png(256, 8)])


def test_a_model_of_another_format_becomes_a_glb(store, tmp_path):
    source = tmp_path / "Dreieck 三角.obj"
    source.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    target = model_import.convert_model_to_glb(source, tmp_path / "out.glb", store=store)
    assert len(_load_glb(target).gltf["meshes"]) == 1
    source.write_text("nothing", encoding="utf-8")
    with pytest.raises(Problem, match="Imported file contains no mesh geometry"):
        model_import.convert_model_to_glb(source, tmp_path / "none.glb", store=store)


def test_a_motion_file_becomes_a_clip(store, tmp_path):
    source = tmp_path / "nod.bvh"
    source.write_text(
        "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        " JOINT Spine\n {\n  OFFSET 0 10 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n  End Site\n  {\n   OFFSET 0 10 0\n  }\n }\n}\n"
        "MOTION\nFrames: 3\nFrame Time: 0.033333\n0 0 0 0 0 0 0 0 0\n0 0 0 0 0 0 0 20 0\n0 0 0 0 0 0 0 40 0\n", encoding="utf-8")
    asset = motion_library.import_mocap_file(store, source)["asset"]
    gltf = _load_glb(store.asset_path(asset["id"])).gltf
    assert gltf["animations"] and {"Hips", "Spine"} <= {node.get("name") for node in gltf["nodes"]}


def test_the_high_model_is_baked_onto_the_low_one(store, tmp_path):
    out = tmp_path / "baked.glb"
    report = deliver_steps._run_blender_high_to_low_bake(_box(tmp_path / "high.glb", 6), _box(tmp_path / "low.glb"), out, 512,
                                                        tmp_path, placement_limits={"Crate": 256}, store=store)
    assert [(part["name"], part["resolution"]) for part in report["parts"]] == [("Crate", 256)]
    material = _load_glb(out).gltf["materials"][0]
    assert "normalTexture" in material and "occlusionTexture" in material


def test_every_engine_gets_its_format_back(store, tmp_path):
    rows = deliver_steps._run_export_roundtrip_probe(_box(tmp_path / "box.glb", 6), tmp_path / "work", ["unity", "godot"], store=store)
    assert [(row["engine"], row["format"]) for row in rows] == [("unity", "fbx"), ("godot", "glb")]
    for row in rows:
        assert row["reimported"]["triangles"] == row["expected"]["triangles"] == 432


def test_materials_are_baked_for_delivery(store, tmp_path):
    layer = {"type": "base", "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal", "color": "#8a5a32", "roughness": 0.6,
             "metallic": 0, "height_strength": 0.0}
    baked = material_process.bake_glb_materials_for_delivery(
        _box(tmp_path / "box.glb"), tmp_path / "out.glb", materials={"Crate": {"layers": [layer]}},
        budget={"texelDensity": 256, "texMax": 512}, store=store)
    assert _load_glb(baked["path"]).gltf["images"] and baked["sets"] and baked["materialPlan"]


def test_a_rig_is_checked_and_repaired(store):
    ident = store.import_path(MANNEQUIN, name="female.glb", skeleton_standard=STANDARD)["id"]
    report = rig_linter.diagnose_asset(store, ident)
    assert report["assetId"] == ident and report["ok"] and isinstance(report["issues"], list)
    repaired = rig_linter.repair_asset(store, ident)
    assert repaired["cleanedVertices"] >= 0 and repaired["asset"]["id"] != ident
    assert _load_glb(store.asset_path(repaired["asset"]["id"])).gltf["skins"]


@needs_graphics
def test_a_motion_is_filmed_for_review(store):
    clip = motion_library.generate_preset_motion(store, "walk_cycle")["asset"]
    audit = motion_tools.render_motion_audit(store, clip["id"], num_frames=4, make_mp4=False, mannequin="female")
    assert audit["ok"] and Path(audit["frontSheetPath"]).is_file() and Path(audit["sideSheetPath"]).is_file()


@needs_graphics
def test_a_face_is_seen_from_both_sides(store, tmp_path):
    """Finding the landmarks in the pictures needs a further package, so only the pictures count here."""
    face_retopo.detect_face_landmarks_for_glb(MANNEQUIN, tmp_path, store=store, skeleton_standard=STANDARD)
    cameras = json.loads((tmp_path / "face_cameras.json").read_text(encoding="utf-8"))
    assert set(cameras) == {"front_minus_y", "front_plus_y"}
    assert all((tmp_path / f"{side}.png").is_file() for side in cameras)
