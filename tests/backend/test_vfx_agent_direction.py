"""Frozen model messages. No provider, generation, viewport or asset store writes."""
from copy import deepcopy
import json

import pytest

from core_daemon import (
    agent_cli, planner, scene_compose, vfx_art, vfx_atmosphere, vfx_design,
    vfx_direction, vfx_library, vfx_materials, vfx_model, vfx_volume,
)
from core_daemon.store import Problem, Store
from core_daemon.workflow.vfx_steps import steps


def message():
    return dict(title="M", kind="fissure", category="战斗特效", color="#a1b2c3",
                frames=90, radius=4.2, event=18, loop=False, seed=37, excludeParticles=False,
                intent=dict(role="r", source="s", contact="c", exit="e"))


def direct():
    part = dict(name="P", shape="shard", motion="burst", layout="center", order="all",
                tone="base", count=1, size=.28, opacity=.88, speed=1, spin=0)
    return dict(message(), surface="flow", spatial=True, roof=None, parts=[part, dict(part, name="Q")])


def spatial():
    layer = dict(name="A", mode="fault", rig="split", start=13, end=84, count=1, bind=None,
                 heading=-37.2, spread=0, x=.4, z=.2, height=.25, width=.26, bend=.15,
                 reach=1, stagger=0, opacity=.9, color="#a5c2d2",
                 controls=[{"front": {"travel": .32, "heat": .23, "uplift": .61}}])
    return dict(message(), materials={k: k for k in vfx_direction.SLOTS}, layers=[
        layer, dict(layer, name="B", heading=71, x=-.75, controls=[]),
        dict(layer, name="C", mode="spall", rig=None, controls=[], count=7,
             bind=dict(source="form1", relation="surface")),
        dict(layer, name="D", mode="spark", rig="dust", count=5, controls=[]),
    ])


@pytest.fixture
def offline(monkeypatch, tmp_path):
    store = Store(tmp_path / "test")
    monkeypatch.setattr(planner, "_should_use_agy", lambda: True)
    monkeypatch.setattr(vfx_model, "active", lambda _: None)
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda _: ("codex", "test"))
    calls = []

    def answer(instruction, **kwargs):
        calls.append((instruction, kwargs))
        return deepcopy(answer.raw)

    answer.raw = spatial()
    monkeypatch.setattr(agent_cli, "invoke_json", answer)
    monkeypatch.setattr(vfx_model, "request", lambda config, instruction, **kwargs: answer(instruction, **kwargs))
    return store, answer, calls


@pytest.mark.parametrize("prompt", [
    "第3帧蓄力，第18帧砸地，总长3秒，尾烟半秒，没有屋顶，不要从左下到右上，不要火焰",
    "尾烟持续半秒。第十八帧命中，第三帧开始蓄力。排除屋顶与火焰，三秒收完。",
    "No roof. No fire. Windup at frame 3. Impact at 18. A half-second tail within three seconds.",
])
def test_spatial_only_compiles_the_returned_timeline(offline, prompt):
    store, answer, calls = offline
    plan = steps._plan(store, prompt, dict(mediaChannel="google_flow"), None)
    assert len(calls) == 1
    text, opts = calls[0]
    assert json.loads(text.splitlines()[-1])["request"] == prompt
    assert vfx_direction.guide(store, spatial=True)[0] in text
    assert {"frames", "event", "radius"} <= set(opts["output_schema"]["required"])
    graph = plan["graph"]
    assert plan["kind"] == "fissure" and plan["color"].lower() == "#a1b2c3"
    assert plan["materials"] == answer.raw["materials"]
    assert graph["design"] == dict(version=1, surface="flow", spatial=True, frames=90,
                                   event=18, radius=4.2, seed=37, loop=False, excludeParticles=False)
    a, b, c, d = [l["medium"] for l in graph["layers"]]
    assert a["heading"] == -37.2 and b["heading"] == 71
    assert a["start"] == 13 and a["end"] == 84 and a["x"] == .4
    assert a["front"] == answer.raw["layers"][0]["controls"][0]["front"]
    assert "front" not in b and c["bind"] == dict(source="form1", relation="surface")
    assert "bind" not in d and d["mode"] == "spark"
    assert all(l["tint"].lower() == "#a5c2d2" for l in graph["layers"])


@pytest.mark.parametrize("invalid", [
    lambda m: m.pop("frames"), lambda m: m.pop("radius"), lambda m: m.pop("event"),
    lambda m: m["layers"][0].pop("heading"), lambda m: m["layers"][0].update(count=2),
    lambda m: m["layers"][2]["bind"].update(source="form2"),
    lambda m: m["layers"][2]["bind"].update(source="form9"),
    lambda m: m["layers"][2]["bind"].update(source="form3"),
    lambda m: m["layers"][2]["bind"].update(relation="shed"),
    lambda m: m["layers"][3].update(rig=None), lambda m: m.update(event=90),
    lambda m: m["materials"].pop("ground"), lambda m: m.update(unrequested={}),
])
def test_invalid_plan_fails_once_without_repair_or_substitution(offline, invalid):
    store, answer, calls = offline
    invalid(answer.raw)
    with pytest.raises(planner.PlannerValidationError):
        vfx_materials.plan(store, "test", "auto", None, "", None)
    assert len(calls) == 1


@pytest.mark.parametrize("atlas", [True, False])
def test_revision_goes_to_model_and_changes_only_unlocked_layers(offline, atlas):
    store, answer, calls = offline
    answer.raw = spatial() if atlas else direct()
    state = dict(mediaChannel="google_flow" if atlas else "agent")
    old = steps._plan(store, "a", state, None)["graph"]
    old["layers"][0]["locked"] = True
    old["design"]["locks"] = ["event"]
    saved = deepcopy(old)
    answer.raw.update(event=33, color="#caed90", category="环境特效", kind="mist")
    for layer in (answer.raw["layers"] if atlas else answer.raw["parts"])[:2]:
        layer.update(name="changed")
    if atlas:
        answer.raw["layers"][1]["heading"] = 21
    else:
        answer.raw["parts"][1]["size"] = 1.25
    state.update(revision="修改第二层", color="#222222", category="战斗特效", kind="fissure")
    new = steps._plan(store, "a", state, old)
    assert len(calls) == 2
    ctx = json.loads(calls[1][0].splitlines()[-1])
    assert ctx["previous"]["layers"][0]["locked"] and ctx["feedback"] == state["revision"]
    assert new["color"].lower() == "#caed90" and new["kind"] == "mist"
    graph = new["graph"]
    assert old == saved and graph["design"]["event"] == 18
    assert graph["layers"][0] == old["layers"][0]
    assert graph["layers"][1]["name"] == "changed"
    if atlas:
        assert graph["layers"][1]["medium"]["heading"] == 21
    else:
        assert graph["layers"][1]["nodes"][0]["params"]["size"] == 1.25


def test_missing_model_and_partial_direct_plan_never_create_a_design(offline, monkeypatch):
    store, answer, calls = offline
    with pytest.raises(planner.PlannerUnavailableError):
        planner.plan_vfx("test", "auto", None, mode="local", store=store)
    assert not calls
    answer.raw = direct()
    answer.raw["parts"][0].pop("tone")
    with pytest.raises(planner.PlannerValidationError):
        planner.plan_vfx("test", "auto", None, store=store)
    assert len(calls) == 1
    monkeypatch.setattr(planner, "_should_use_agy", lambda: False)
    with pytest.raises(planner.PlannerUnavailableError):
        planner.plan_vfx("test", "auto", None, store=store)
    assert len(calls) == 1


def test_explicit_graph_and_scene_requests_have_no_preset_or_text_fallback(offline, monkeypatch):
    store, answer, calls = offline
    answer.raw = direct()
    spec = dict(title="my asset", kind="mist", color="#123abc", category="环境特效",
                design=dict(version=1, frames=34, radius=2, loop=False, seed=456), parts=direct()["parts"])
    assert vfx_design.explicit_plan(spec)["kind"] == "mist"
    with pytest.raises(planner.PlannerValidationError):
        vfx_design.explicit_plan(dict(parts=spec["parts"]))
    assert not calls
    monkeypatch.setattr(vfx_library, "presets", lambda: pytest.fail("unrequested catalogue"))
    monkeypatch.setattr(vfx_library, "design", lambda *_: pytest.fail("unrequested preset"))
    with pytest.raises(Problem):
        scene_compose._effects(store, [{"kind": "mist"}], [])
    items, _ = scene_compose._effects(store, [{"id": "first", "startFrame": 0, "prompt": "no fire"}], [])
    assert len(calls) == 1 and items[0]["vfx"]["design"]["frames"] == 90


@pytest.mark.parametrize("shape,motion", [
    ("star", "wisp"), ("star", "flare"), ("mist", "wave"), ("flare", "hit"),
    ("shard", "helix"), ("wake", "orbit"), ("ring", "front"), ("flake", "pulse"),
])
def test_non_atlas_rendering_ignores_neighbors_and_visibility(shape, motion):
    layer = dict(shape=shape, motion=motion, layout="center")
    for shown in (True, False):
        peers = [dict(shape=x, motion=y, layout="center", visible=shown) for x, y in
                 (("coil", "orbit"), ("halo", "front"), ("ice", "eruption"), ("flame", "burn"), ("mist", "billow"))]
        for layers in ([layer], [layer, *peers], [*peers, layer]):
            graph = dict(layers=layers)
            assert vfx_art.role(layer, graph) is None
            assert vfx_atmosphere.role(layer, graph) is None
            assert vfx_art.role(dict(layer, art="ribbons"), graph) == "ribbons"
            assert vfx_atmosphere.role(dict(layer, atmosphere="embers"), graph) == "embers"
    assert not vfx_volume.volume_layer(dict(shape="flame", motion="burn", layout="center"))

def test_stream_binding_requires_an_explicit_compatible_source():
    first = dict(direct()["parts"][0], motion="stream", impactResponse="burst")
    second = dict(direct()["parts"][1], motion="advect", emitter={"followStream": "form0"})
    graph = vfx_design.compose_ai("x", "auto", None, lambda _: dict(direct(), parts=[first, second]))["graph"]
    assert graph["layers"][1]["emitter"]["followStream"] == "form0"
    for source in ("form1", "form9", True, "", "unknown"):
        candidate = deepcopy(graph)
        candidate["layers"][1]["emitter"]["followStream"] = source
        with pytest.raises(ValueError):
            vfx_design.validate(candidate)


def test_null_event_does_not_create_a_global_flash():
    from core_daemon import vfx_native
    raw = dict(direct(), event=None)
    plan = vfx_design.compose_ai("x", "auto", None, lambda _: raw)
    design = plan["graph"]["design"]
    assert "event" not in design
    pulse, _ = vfx_native._art_clock(design, design["frames"])
    assert set(pulse) == {1.0}
