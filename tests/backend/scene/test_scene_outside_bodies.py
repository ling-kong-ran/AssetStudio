"""Outside models of an effect that actors of a scene are: the contract, and the picture, which needs Playwright Chromium and Node."""

import asyncio
import io
import json

import numpy as np
import pytest
from PIL import Image
from scene_fixtures import actor, box, effect, scene as whole_scene
from vfx_designs import synthetic

from core_daemon import scene_compose, scenes
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.scene_design import camera, look
from core_daemon.scene_design.engines import manifest
from core_daemon.store import Problem, Store
from core_daemon.vfx.compile import compile_design


def layers():
    return synthetic("on_a_body")["graph"]


def item(**more):
    return effect("worn", "on_a_body", **more)


def bind(body, actor="one", **more):
    return dict(body=body, actorId=actor, **more)


def imported(tmp_path, name="one", size=(1, 1, 1)):
    store = Store(tmp_path / "library")
    (tmp_path / f"{name}.glb").write_bytes(box(size))
    return store, store.import_path(tmp_path / f"{name}.glb")["id"]


@pytest.mark.parametrize("rows, said", [
    ({"a": "one"}, "bodyBindings"),
    ([{"body": "a"}], "actorId"),
    ([bind("a", boneName="Root")], "boneName"),
    ([bind("a"), bind("a")], "a"),
    ([bind("tip")], "a, b"),
    ([bind("a", "two")], "a"),
])
def test_a_binding_names_a_model_of_the_design_and_an_actor(rows, said):
    with pytest.raises(Problem, match=said) as err:
        manifest.check_body_bindings(item(bodyBindings=rows), layers(), {"one"})
    assert err.value.status == 422


def test_models_that_nothing_gives_are_told():
    check = lambda rows, graph=None: manifest.check_body_bindings(item(bodyBindings=rows), graph or layers(), {"one"})
    assert check(None) == check([]) == ["a", "b"]
    assert check([bind("b")]) == ["a"] and check([bind("b"), bind("a")]) == []
    hidden = layers()
    next(l for l in hidden["layers"] if l["id"] == "cover")["visible"] = False
    assert check([], hidden) == ["b"], "one that no visible layer uses need not be given"
    assert manifest.check_body_bindings(item(), synthetic("shield")["graph"], set()) == []


def test_a_scene_that_saves_also_opens(tmp_path):
    store = Store(tmp_path)
    scene = whole_scene([actor("one", "sign")], items=[item(bodyBindings=[bind("a")])])
    saved = scenes.save_scene(store, name="Worn", scene=scene)
    assert scenes.get_scene(store, saved["id"])["scene"]["items"][0]["bodyBindings"] == [bind("a")]
    scene["items"][0]["bodyBindings"][0]["actorId"] = "nobody"
    with pytest.raises(Problem, match=r"items\[0\]\.bodyBindings\[0\]"):
        scenes.save_scene(store, name="Worn", scene=scene)


def test_compose_keeps_the_bindings_tells_what_is_loose_and_does_not_export(tmp_path):
    store, model = imported(tmp_path)
    params = {"actors": [{"id": "one", "assetId": model}], "items": [{k: v for k, v in item(bodyBindings=[bind("a")]).items() if k != "id"}]}
    made = scene_compose.compose_scene(store, params, name="Worn")
    assert scenes.get_scene(store, made["sceneId"])["scene"]["items"][0]["bodyBindings"] == [bind("a")]
    assert [n["code"] for n in made["effects"]] == ["VFX_BODIES"] and " b " in made["effects"][0]["message"]
    params["items"][0]["bodyBindings"] = [bind("a"), bind("b")]
    assert not scene_compose.compose_scene(store, params, name="Worn")["effects"]
    # Until the players in the engines have such layers, a scene with them stops and names them.
    with pytest.raises(Problem, match="cover、leaving"):
        scene_compose.compose_scene(store, {**params, "target": "godot"}, name="Worn")
    params["items"][0]["bodyBindings"] = [bind("a", "nobody")]
    with pytest.raises(Problem, match="a"):
        scene_compose.compose_scene(store, params, name="Worn")


def test_the_agent_tool_checks_before_it_asks_the_app(tmp_path):
    server = create_compact_mcp(Store(tmp_path))

    def call(params):
        reply = asyncio.run(server.call_tool("scene", {"action": "bind_vfx_bodies", "item_id": "worn", "params": params}))
        return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)
    for params, said in (({}, "bodyBindings"), ({"bodyBindings": [{"body": "a"}]}, "actorId"), ({"bodies": []}, "bodies")):
        out = call(params)
        assert out["ok"] is False and said in json.dumps(out["error"], ensure_ascii=False)


def test_the_picture_puts_the_layers_on_the_bound_actor(page_browser, tmp_path):
    store, model = imported(tmp_path)
    graph = layers()
    graph["layers"] = [l for l in graph["layers"] if l["id"] == "cover"]
    graph["layers"][0]["look"] = dict(blend="mix", color=[[0, "#ff0000"], [1, "#ff0000"]], colorBy="life", glow=1, opacity=1, mask=dict(type="full"))
    rows, on = [actor("left", model, x=-1.5), actor("right", model, x=1.5, scale=1.5)], {}
    for who in ("left", "right", "gone"):
        made = whole_scene(rows, [dict(id="one", name="one", lens=dict(mm=50), pose=dict(position=[0, 1, 9], target=[0, .7, 0], roll=0), **{"from": 0})],
                           [item(vfx=graph, bodyBindings=[bind("a", "left" if who == "gone" else who)])])
        files = {row["id"]: box((1, 1, 1)) for row in rows if who != "gone" or row["id"] == "right"}
        track, effects = camera.bake(store, made), {"worn": compile_design(graph).pack()}
        with_it, without = (np.asarray(Image.open(io.BytesIO(look.stills(store, made, track, {**files, **more}, [10], width=480)[10])).convert("RGB"), float)
                            for more in (effects, {}))
        mask = np.abs(with_it - without).max(2) > 40
        on[who] = mask.sum(), np.argwhere(mask).mean(0)[1] - mask.shape[1] / 2 if mask.any() else None
    assert on["left"][1] < -30 and on["right"][1] > 30
    assert on["right"][0] == pytest.approx(2.25 * on["left"][0], rel=.25), "it has the size of the actor"
    assert on["gone"][0] == 0, "it is left out with the actor it needs"
