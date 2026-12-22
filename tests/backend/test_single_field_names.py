"""Every value has one name. The names a value used to be accepted under as well must be refused, not dropped."""
from __future__ import annotations

import ast
import asyncio
import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import scene_compose, scene_director, scenes, sfx_engine, vfx_export
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.graphs import scene as scene_graph
from vfx_designs import synthetic

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "t" * 32
GRAPH = synthetic("strike")["graph"]
EFFECT = {"id": "spark", "kind": "sparks", "color": "#ffaa22", "vfx": GRAPH}


def _refused(call, *fields: str) -> None:
    with pytest.raises(Problem) as err:
        call()
    assert err.value.status == 422
    for field in fields:
        assert field in str(err.value)


@pytest.mark.parametrize("retired", [
    {"vfxItems": [EFFECT]},
    {"sceneName": "Harbour"},
    {"cameraPreset": "closeup"},
    {"items": [{**EFFECT, "graph": GRAPH}]},
    {"actors": [{"id": "a", "playbackSpeed": 2.0}]},
    {"audioClips": [{"id": "c", "assetId": "abcd"}]},
])
def test_every_scene_request_refuses_a_second_name(tmp_path, retired):
    store = Store(tmp_path)
    scene = {"name": "Harbour", "durationFrames": 90, **retired}
    field = next(iter(retired))
    row = retired[field][0] if isinstance(retired[field], list) and field in ("items", "actors", "audioClips") else None
    name = {"items": "graph", "actors": "playbackSpeed", "audioClips": "assetId"}[field] if row else field
    _refused(lambda: scenes.save_scene(store, name="Harbour", scene=scene), name)
    _refused(lambda: scene_director.export_scene_bundle(store, {**scene, "target": "godot"}), name)
    _refused(lambda: scene_director.ai_edit_scene_frame(store, {**scene, "instruction": "brighter"}), name)
    _refused(lambda: scene_director.apply_scene_frame_patches(scene, 0, [{"targetId": "a", "field": "speed", "op": "set", "value": 2}]), name)
    _refused(lambda: sfx_engine.plan_auto_foley(store, scene), name)
    _refused(lambda: scene_compose.compose_scene(store, scene), name)
    _refused(lambda: scene_graph.prepare(store, {"scene": scene}), name)
    assert not scenes.list_scenes(store)


def test_scene_workflow_input_has_one_name_for_each_value(tmp_path):
    store = Store(tmp_path)
    for extra in ({"vfxItems": [EFFECT]}, {"sceneName": "Harbour"}, {"scene_id": "scene-1"}, {"cameraPreset": "top"}):
        _refused(lambda extra=extra: scene_graph.prepare(store, {"items": [EFFECT], **extra}), next(iter(extra)))
    ready = scene_graph.prepare(store, {"name": "Harbour", "items": [EFFECT], "prompt": "", "imageBase64": None})
    assert ready["name"] == "Harbour" and "sceneName" not in ready and ready["composeParams"]["items"] == [EFFECT]


def test_export_needs_a_name_and_a_camera_object(tmp_path):
    store = Store(tmp_path)
    scene = {"items": [EFFECT], "target": "godot"}
    with pytest.raises(Problem) as unnamed:
        scene_director.export_scene_bundle(store, scene)
    assert unnamed.value.code == "SCENE_NAME_REQUIRED"
    with pytest.raises(Problem) as text_camera:
        scene_director.export_scene_bundle(store, {**scene, "name": "Harbour", "camera": "closeup"})
    assert text_camera.value.code == "SCENE_BAD_CAMERA"
    done = scene_director.export_scene_bundle(store, {**scene, "name": "Harbour", "camera": {"preset": "closeup"}})
    assert json.loads(Path(done["manifestPath"]).read_text(encoding="utf-8"))["camera"]["preset"] == "closeup"


def test_scene_items_and_bake_items_do_not_stand_in_for_each_other(tmp_path):
    # A bake item carries `graph`. The scene's `vfx` is not read, and nothing empty is baked in its place.
    with pytest.raises(Problem):
        vfx_export.compile_vfx([EFFECT], tmp_path / "scene_item.glb")
    with pytest.raises(Problem):
        vfx_export.build_item(None, {"kind": "sparks", "color": "#ffaa22"})
    baked = scenes.bake_item(EFFECT)
    assert baked["graph"] is GRAPH and "vfx" not in baked
    assert vfx_export.compile_vfx([baked], tmp_path / "ok.glb").is_file()


def test_http_routes_refuse_a_second_name(tmp_path):
    client = TestClient(create_app(Store(tmp_path), TOKEN))
    headers = {"Authorization": f"Bearer {TOKEN}"}

    def post(path, body):
        return client.post(path, headers=headers, json=body)

    assert post("/production/export/preflight", {"target": "vfx_godot", "vfxItems": [EFFECT]}).status_code == 422
    assert post("/production/export/preflight", {"target": "vfx_godot", "items": [{**EFFECT, "graph": GRAPH}]}).status_code == 422
    assert post("/production/export/preflight", {"target": "vfx_godot", "items": [EFFECT]}).json()["containsPaid"] is False
    bake = post("/production/vfx/bake", {"name": "Spark", "items": [EFFECT]})
    assert bake.status_code == 400 and "1" in bake.json()["detail"]
    assert post("/production/sfx/auto-foley", {"vfxItems": []}).status_code == 422
    assert post("/production/scene/export-bundle", {"sceneName": "Harbour", "items": [EFFECT]}).status_code == 422


@pytest.mark.parametrize("tool, action, args, retired", [
    ("motion", "generate_preset", {"preset_id": "walk_cycle"}, {"left_hand_pose": "fist"}),
    ("motion", "generate_preset", {"preset_id": "walk_cycle"}, {"anti_clip": False}),
    ("motion", "extract_video", {"file_path": "/nowhere.mp4"}, {"foot_lock": False}),
    ("motion", "retarget", {"asset_id": "a", "target_model_id": "b"}, {"right_hand_pose": "fist"}),
    ("motion", "apply_hand_pose", {"asset_id": "a"}, {"left_hand_pose": "fist"}),
    ("motion", "stylize", {"asset_id": "a"}, {"arm_space": 0.1}),
    ("motion", "stylize", {"asset_id": "a"}, {"root_motion_mode": "in_place"}),
    ("motion", "trim_loop", {"asset_id": "a"}, {"start_frame": 4}),
    ("motion", "trim_loop", {"asset_id": "a"}, {"loop_blend_frames": 4}),
    ("motion", "get_doc", {"asset_id": "a"}, {"clip_index": 1}),
    ("motion", "update_rig_map", {"asset_id": "a"}, {"skeleton_standard": "mixamo"}),
    ("motion", "update_rig_map", {"asset_id": "a"}, {"slotMap": {"hips": "Hips"}}),
    ("sfx", "synthesize", {"sound_class": "impact"}, {"duration_sec": 1}),
    ("sfx", "import_audio", {}, {"wav_base64": "AAAA"}),
    ("sfx", "import_audio", {}, {"file_path": "/nowhere.wav"}),
    ("scene", "bind_vfx_socket", {"item_id": "v"}, {"actor_id": "a"}),
    ("scene", "set_camera", {}, {"camera": "top"}),
    ("scene", "export_bundle", {"name": "Harbour"}, {"vfxItems": [EFFECT]}),
])
def test_mcp_params_have_one_name(tmp_path, tool, action, args, retired):
    server = create_compact_mcp(Store(tmp_path))
    reply = asyncio.run(server.call_tool(tool, {"action": action, **args, "params": retired}))
    out = reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)
    assert out["ok"] is False and next(iter(retired)) in json.dumps(out["error"], ensure_ascii=False)


@pytest.mark.parametrize("row", [{"motionId": "a"}, {"id": "a"}, {"assetId": "a", "transitionFrames": 4}])
def test_mcp_sequence_rows_have_one_name(tmp_path, row):
    server = create_compact_mcp(Store(tmp_path))
    reply = asyncio.run(server.call_tool("motion", {"action": "sequence", "items": [row]}))
    out = reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)
    assert out["ok"] is False and "items[0]" in json.dumps(out["error"])


# These read documents other programs write (image services, agent command lines), or the proxy variables of the system.
FOREIGN = {"core_daemon/ai_keys.py", "core_daemon/agent_cli.py"}


def test_no_reader_accepts_one_name_in_two_spellings():
    """`targetLength` and `target_length` read from the same object in one function mean two names for one value."""
    found = []
    files = subprocess.check_output(["git", "ls-files", "core_daemon/*.py", "bridges/*.py"], text=True, cwd=ROOT).split()
    for name in files:
        if name in FOREIGN:
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.BoolOp, ast.IfExp, ast.Call)):
                continue
            keys = {}
            for node in ast.walk(scope):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    key = node.args[0].value
                    keys.setdefault((ast.unparse(node.func.value), re.sub(r"[^a-z0-9]", "", key.lower())), set()).add(key)
            found += [f"{name}:{scope.lineno}: {sorted(names)}" for names in keys.values() if len(names) > 1]
    assert not found, found
