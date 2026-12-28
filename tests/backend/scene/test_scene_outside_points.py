"""Outside points of an effect that actors of a scene move: the contract and the pictures, which need Playwright Chromium and Node."""

import asyncio
import json
from pathlib import Path

import pytest
from glb_fixture import sample_glb
from places import TESTS
from scene_fixtures import actor, effect, scene as whole_scene
from vfx_designs import synthetic

from core_daemon import motion_library, scene_compose, scenes
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_design.engines import manifest
from core_daemon.store import Problem, Store

FIXTURES = TESTS / "fixtures/vfx"
MANNEQUIN = Path("bridges/mannequins/male_mannequin.glb").resolve()


def lines():
    return json.loads((FIXTURES / "held_lines.json").read_text(encoding="utf-8"))["graph"]


def item(**more):
    return {**effect("link", name="Link", vfx=lines()), **more}


def bind(point, actor="one", bone="Root", **more):
    return dict(point=point, actorId=actor, boneName=bone, **more)


@pytest.fixture
def library(tmp_path):
    store = Store(tmp_path / "library")
    body = store.import_path(MANNEQUIN, skeleton_standard="assetstudio_mannequin")
    walk = store.import_path(MANNEQUIN.with_name("demo_walk_cycle.glb"), skeleton_standard="assetstudio_mannequin")
    return store, motion_library.pack_clips_into_glb(store, body["id"], [{"name": "Walk", "assetId": walk["id"]}])["asset"]


def test_a_binding_names_a_point_and_an_actor(subtests):
    for rows, said in [
        ({"a": "one"}, "pointBindings"),
        ([{"point": "a", "actorId": "one"}], "boneName"),
        ([bind("a", bone=" ")], "boneName"),
        ([bind("a", mode="follow")], "mode"),
        ([bind("a"), bind("a", bone="Head")], "a"),
        ([bind("a", offset=[0, 1])], "offset"),
        ([bind("a", offset=[0, 1, True])], "offset"),
        ([bind("a", offset=[0, 1, 1000])], "offset"),
        ([bind("tip")], "a, b"),
        ([bind("a", "two")], "a"),
    ]:
        with subtests.test(rows=rows):
            with pytest.raises(Problem, match=said) as err:
                manifest.check_point_bindings(item(pointBindings=rows), lines(), {"one"})
            assert err.value.status == 422


def test_points_that_nothing_moves_are_told():
    check = lambda rows, graph=None: manifest.check_point_bindings(item(pointBindings=rows), graph or lines(), {"one"})
    assert check(None) == check([]) == ["a", "b"]
    assert check([bind("b")]) == ["a"] and check([bind("b"), bind("a", offset=[0, 1, 0.5])]) == []
    # The order of the actors and of the bindings does not matter, and an effect without outside points needs none.
    assert manifest.check_point_bindings(item(), synthetic("shield")["graph"], set()) == []


def test_a_scene_that_saves_also_opens(tmp_path):
    store = Store(tmp_path)
    scene = whole_scene([actor("one", "sign")], items=[item(pointBindings=[bind("a", offset=[0, 1, 0])])])
    saved = scenes.save_scene(store, name="Links", scene=scene)
    assert scenes.get_scene(store, saved["id"])["scene"]["items"][0]["pointBindings"] == [bind("a", offset=[0, 1, 0])]
    scene["items"][0]["pointBindings"][0].pop("boneName")
    with pytest.raises(Problem, match=r"items\[0\]\.pointBindings\[0\]"):
        scenes.save_scene(store, name="Links", scene=scene)


def test_compose_keeps_the_bindings_and_tells_what_is_loose(tmp_path):
    store = Store(tmp_path / "library")
    (tmp_path / "sign.glb").write_bytes(sample_glb())
    model = store.import_path(tmp_path / "sign.glb")
    params = {"actors": [{"id": "one", "assetId": model["id"]}], "items": [{k: v for k, v in item(pointBindings=[bind("a")]).items() if k != "id"}]}
    made = scene_compose.compose_scene(store, params, name="Links")
    assert scenes.get_scene(store, made["sceneId"])["scene"]["items"][0]["pointBindings"] == [bind("a")]
    assert [n["code"] for n in made["effects"]] == ["VFX_POINTS"]
    exported = scene_compose.compose_scene(store, {**params, "target": "godot"}, name="Links")
    assert [sum(n["message"] == w for w in out["warnings"]) for out in (made, exported) for n in out["effects"]] == [1, 1]
    params["items"][0]["pointBindings"] = [bind("a", "nobody")]
    with pytest.raises(Problem, match="a"):
        scene_compose.compose_scene(store, params, name="Links")


def test_the_agent_tool_checks_before_it_asks_the_app(tmp_path):
    server = create_compact_mcp(Store(tmp_path))

    def call(params):
        reply = asyncio.run(server.call_tool("scene", {"action": "bind_vfx_points", "item_id": "link", "params": params}))
        return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)
    for params, said in (({}, "pointBindings"), ({"pointBindings": [{"point": "a"}]}, "actorId"), ({"points": []}, "points")):
        out = call(params)
        assert out["ok"] is False and said in json.dumps(out["error"], ensure_ascii=False)
