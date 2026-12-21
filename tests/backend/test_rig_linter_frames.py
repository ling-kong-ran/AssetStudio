"""The rig health check looks at every frame of the action, not a subsample."""

import json
import subprocess
from pathlib import Path

import pytest

from core_daemon import motion_doc, motion_tools, rig_linter
from core_daemon.production import ProductionError, find_blender_executable
from core_daemon.store import Store

# A chest box and a small prop on the hand. The prop is inside the chest on one frame only.
_BUILD = r"""
import bpy, json, sys
cfg = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
contact = cfg["contact"]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 90
bpy.ops.object.armature_add(enter_editmode=True)
arm = bpy.context.object
chest = arm.data.edit_bones[0]
chest.name, chest.head, chest.tail = "Chest", (0, 0, 1), (0, 0, 1.4)
hand = arm.data.edit_bones.new("Hand")
hand.head, hand.tail, hand.parent = (0, 0, 1), (0, 0, 1.2), chest
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 1))
body = bpy.context.object
body.scale = (0.2, 0.2, 1)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
body.parent = arm
body.vertex_groups.new(name="Chest").add(list(range(8)), 1, "REPLACE")
body.modifiers.new("Skin", "ARMATURE").object = arm
bpy.ops.mesh.primitive_cube_add(size=0.12)
prop = bpy.context.object
prop.name, prop.parent, prop.parent_type, prop.parent_bone = "Prop", arm, "BONE", "Hand"
prop.location = (0, -0.2, 0)
pose = arm.pose.bones["Hand"]
for f in (0, contact - 1, contact, contact + 1, 90):
    pose.location.x = 0 if f == contact else 1
    pose.keyframe_insert(data_path="location", frame=f)
bpy.ops.export_scene.gltf(filepath=cfg["out"], export_format="GLB", export_animations=True,
                          export_force_sampling=True, export_optimize_animation_size=False)
"""


@pytest.mark.parametrize("contact", [30, 31])
def test_a_one_frame_weapon_clip_is_found_on_any_frame(tmp_path, monkeypatch, contact):
    try:
        blender = find_blender_executable()
    except ProductionError as exc:
        pytest.skip(str(exc))
    glb = tmp_path / "action.glb"
    script, cfg = tmp_path / "build.py", tmp_path / "build.json"
    script.write_text(_BUILD, encoding="utf-8")
    cfg.write_text(json.dumps({"contact": contact, "out": str(glb)}), encoding="utf-8")
    subprocess.run([str(blender), "-b", "--factory-startup", "--python", str(script), "--", str(cfg)],
                   check=True, capture_output=True, timeout=180)
    monkeypatch.setattr(motion_tools, "_find_blender_exe", lambda *a: str(blender))
    store = Store(tmp_path / "store")
    asset = store.import_path(glb, source="local", name="action.glb")
    motion_doc.save_bone_map(
        store,
        asset["id"],
        {"version": 2, "rigType": "custom", "slotMap": {"chest": "Chest", "right_hand": "Hand"}},
    )
    report = rig_linter.diagnose_asset(store, asset["id"])
    assert report["attachedWeapons"] == ["Prop"]
    assert report["frameRange"] == [0, 90] and report["checkedFrames"] == 91
    assert report["weaponClipFrames"] == [contact]
    assert any(i["code"] == "WEAPON_TORSO_CLIP" for i in report["issues"])
