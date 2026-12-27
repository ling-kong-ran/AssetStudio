"""Every value has one name. The names a value used to be accepted under as well must be refused, not dropped."""
from __future__ import annotations

import ast
import asyncio
import json
import re
import subprocess

import pytest
from fastapi.testclient import TestClient

from core_daemon import scene_compose, scene_director, scenes
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_design import engines
from core_daemon.sound_design import deal
from core_daemon.store import Problem, Store
from core_daemon.vfx import item as effect_item
from core_daemon.workflow.graphs import scene as scene_graph
from places import ROOT
from scene_fixtures import actor, effect, scene as whole_scene, shown
from vfx_designs import synthetic

TOKEN = "t" * 32
GRAPH = synthetic("lightning")["graph"]
EFFECT = {"id": "spark", "name": "Spark", "category": "战斗特效", "color": "#ffaa22", "vfx": GRAPH}


def _refused(call, *fields: str) -> None:
    with pytest.raises(Problem) as err:
        call()
    assert err.value.status == 422
    for field in fields:
        assert field in str(err.value)


def test_every_scene_request_refuses_a_second_name(tmp_path, subtests):
    store = Store(tmp_path)
    for retired in [
        {"vfxItems": [EFFECT]},
        {"sceneName": "Harbour"},
        {"camera": {"preset": "closeup"}},
        {"environment": "studio"},
        {"durationFrames": 90},
        {"items": [{**EFFECT, "graph": GRAPH}]},
        {"actors": [{"id": "a", "playbackSpeed": 2.0}]},
        {"audioClips": [{"id": "c", "assetId": "abcd"}]},
    ]:
        with subtests.test(retired=retired):
            scene = {**whole_scene([actor("a", "abcd")], items=[effect("spark")]), "name": "Harbour", **retired}
            field = next(iter(retired))
            row = retired[field][0] if isinstance(retired[field], list) and field in ("items", "actors", "audioClips") else None
            name = {"items": "graph", "actors": "playbackSpeed", "audioClips": "assetId"}[field] if row else field
            _refused(lambda: scenes.save_scene(store, name="Harbour", scene=scene), name)
            _refused(lambda: engines.given(store, scene=scene), name)
            _refused(lambda: scene_director.ai_edit_scene_frame(store, {**scene, "instruction": "brighter", "pictures": shown(0)}), name)
            _refused(lambda: scene_director.apply_scene_frame_patches(scene, 0, [{"targetId": "a", "field": "speed", "op": "set", "value": 2}]), name)
            _refused(lambda: deal.dealt(store, scene), name)
            _refused(lambda: scene_compose.compose_scene(store, scene), name)
            _refused(lambda: scene_graph.prepare(store, {"deliver": {"scene": scene, "target": "godot"}}), name)
            assert not scenes.list_scenes(store)


def test_scene_workflow_input_has_one_name_for_each_value(tmp_path):
    store = Store(tmp_path)
    for extra in ({"vfxItems": [EFFECT]}, {"sceneName": "Harbour"}, {"scene_id": "scene-1"}, {"cameraPreset": "top"}):
        _refused(lambda extra=extra: scene_graph.prepare(store, {"deliver": {"items": [EFFECT], "target": "godot", **extra}}), next(iter(extra)))
    ready = scene_graph.prepare(store, {"deliver": {"name": "Harbour", "items": [EFFECT], "target": "godot"}})["deliver"]
    assert ready["name"] == "Harbour" and "sceneName" not in ready and ready["composeParams"]["items"] == [EFFECT]


def test_scene_items_and_effect_records_do_not_stand_in_for_each_other():
    # An effect on its own carries `graph`, a scene item carries it as `vfx`; neither is read in the place of the other.
    with pytest.raises(Problem):
        effect_item.source(EFFECT)
    made = scenes.bake_item(EFFECT)
    assert made["graph"] is GRAPH and "vfx" not in made
    assert effect_item.source(made)["graph"] == GRAPH


def test_http_routes_refuse_a_second_name(tmp_path):
    client = TestClient(create_app(Store(tmp_path), TOKEN))
    headers = {"Authorization": f"Bearer {TOKEN}"}

    def post(path, body):
        return client.post(path, headers=headers, json=body)

    assert post("/production/vfx/native/godot", {"item": EFFECT}).status_code == 422
    assert post("/production/scene/sounds/deal", {"scene": whole_scene(), "rowId": "a"}).status_code == 422
    # An export has no price, so nobody can agree to one.
    for path, body in (("/production/motion/export", {"motionIds": ["m"], "format": "glb"}), ("/assets/a/publish/godot", {}),
                       ("/production/vfx/native/godot", {"item": {**EFFECT, "graph": GRAPH}}),
                       ("/production/vfx/send/godot", {"item": {**EFFECT, "graph": GRAPH}, "projectPath": "/nowhere"}),
                       ("/production/scene/export", {"name": "Harbour", "target": "godot", "format": "project", "scene": whole_scene()}),
                       ("/production/scene/send/godot", {"sceneId": "s", "projectPath": "/nowhere", "scene": whole_scene()})):
        refused = post(path, {**body, "expectedCredits": 5})
        assert refused.status_code == 422 and "expectedCredits" in refused.text, path
    assert post("/production/scene/export", {"sceneName": "Harbour", "target": "godot", "format": "project", "scene": whole_scene(items=[effect("spark")])}).status_code == 422


def test_mcp_params_have_one_name(tmp_path, subtests):
    server = create_compact_mcp(Store(tmp_path))
    for tool, action, args, retired in [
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
        ("sfx", "render", {}, {"design": {}, "take_number": 1}),
        ("sfx", "import", {"category": "sfx"}, {"audioBase64": "AAAA"}),
        ("sfx", "export", {}, {"ids": ["a"]}),
        ("scene", "deal_sounds", {}, {"row": "a"}),
        ("scene", "bind_vfx_socket", {"item_id": "v"}, {"actor_id": "a"}),
        ("scene", "set_shots", {}, {"camera": "top"}),
        ("scene", "export", {"name": "Harbour"}, {"vfxItems": [EFFECT]}),
    ]:
        with subtests.test(tool=tool, action=action, retired=retired):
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
FOREIGN = {"core_daemon/ai/image_channels.py", "core_daemon/ai/programs.py"}


def _key(node):
    """The name that `something.get("name")` reads."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
        return node.args[0].value
    return None


def _plain(key):
    return re.sub(r"[^a-z0-9]", "", key.lower())


def test_no_reader_accepts_one_name_in_two_spellings():
    """`targetLength` and `target_length` read from the same object in one function mean two names for one value."""
    found = []
    files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "core_daemon/*.py", "bridges/*.py"], text=True, cwd=ROOT).split()
    for name in files:
        if name in FOREIGN or not (ROOT / name).exists():  # deleted, and not committed yet
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        every = {_key(node) for node in ast.walk(tree)} - {None}
        if len(every) == len({_plain(key) for key in every}):
            continue
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.BoolOp, ast.IfExp, ast.Call)):
                continue
            keys = {}
            for node in ast.walk(scope):
                if (key := _key(node)) is not None:
                    keys.setdefault((ast.unparse(node.func.value), _plain(key)), set()).add(key)
            found += [f"{name}:{scope.lineno}: {sorted(names)}" for names in keys.values() if len(names) > 1]
    assert not found, found
