"""The same authoring contract through workshop questions, MCP, rendering, and a saved graph."""
import base64
import copy
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from glb_fixture import sample_glb
from vfx_designs import synthetic, textured

from core_daemon import ai
from core_daemon.formats import SpecError
from core_daemon.store import Problem, Store
from core_daemon.vfx import design, meshes, parts, prototype
from core_daemon.vfx.compile import compile_design


def session(store, job, previous=None):
    folder = store.root / "workflow_runs" / job / "design" / "_" / "1"
    folder.mkdir(parents=True, exist_ok=True)
    desk = prototype.Workshop(store, previous)
    return desk, folder, {"scope": desk.scope, "appRun": True, "workDir": str(folder)}


def test_drafts_are_scoped_and_selection_is_explicit(tmp_path):
    store = Store(tmp_path)
    a, folder, caller = session(store, "a")
    b, other, elsewhere = session(store, "b")
    graph = synthetic("melee_slash")["graph"]
    with a.open(folder, lambda: None), b.open(other, lambda: None):
        d = prototype.call(store, caller, dict(graph=graph, frames=[]))
        assert d["totalFrames"] == compile_design(graph).header["total"] and d["pictures"] == []
        picked = {"title": "x", "graph": {"draft": d["draft"]}}
        changed = prototype.call(store, caller, dict(draft=d["draft"], changes={"design": {"seed": 16}}, frames=[]))
        assert changed["draft"] != d["draft"]
        assert a.select(picked) == {"title": "x", "graph": graph}
        assert b.select(picked) == picked
        assert a.select({"title": "x"}) == {"title": "x"}
        with pytest.raises(Problem, match="draft"):
            prototype.call(store, elsewhere, dict(draft=d["draft"], frames=[]))
        for wrong in ({"scope": "vfx"}, {"appRun": False}, {"workDir": ""}):
            with pytest.raises(Problem) as err:
                prototype.call(store, {**caller, **wrong}, dict(graph=graph, frames=[]))
            assert err.value.code == "VFX_SESSION"
        with pytest.raises(RuntimeError), b.open(folder, lambda: None):
            pass
    with pytest.raises(Problem):
        prototype.call(store, caller, dict(draft=d["draft"], frames=[]))
    with a.open(folder, lambda: None):
        assert a.select(picked) == picked


def test_preview_can_include_only_declared_results_and_never_imports_them_into_a_draft(tmp_path, monkeypatch):
    from core_daemon.workflow.vfx_steps import steps

    store = Store(tmp_path)
    graph = synthetic("melee_slash")["graph"]
    source = tmp_path / "approved"
    source.mkdir()
    ctx = SimpleNamespace(new_dir=lambda: source, kept=lambda key, fn: fn())
    ref = steps._render_source(ctx, {"graph": graph, "textures": {}})
    order = [{"id": k, "locked": False} for k in ("part", "up")]
    state = {"componentContract": {"id": "part", "design": graph["design"]},
             "renderParts": {"order": order, "sources": {"up": ref}}}
    _, folder, identity = session(store, "part")
    def assembly(candidate, selected):
        combined = steps._render_with(state)(candidate, selected)
        return SimpleNamespace(header={**combined.header, "notes": ["assembly warning"], "extent": 9})

    desk = prototype.Workshop(store, None, render_with=assembly)
    seen = []

    def render(compiled, frames, stop, *, view):
        seen.append([draw["layer"] for phase in compiled.header["phases"] for draw in phase["draws"]])
        yield frames[0], b"frame"

    monkeypatch.setattr(prototype.review, "samples", render)
    with desk.open(folder, lambda: None):
        one = prototype.call(store, identity, dict(graph=graph, frames=[1]))
        again = dict(draft=one["draft"], frames=[1])
        both = prototype.call(store, identity, dict(**again, withComponents=["up"]))
        assert both["withComponents"] == ["up"]
        assert "assemblyNotes" not in one and "assemblyExtent" not in one
        assert both["assemblyNotes"] == ["assembly warning"] and both["assemblyExtent"] == 9
        assert one["notes"] == both["notes"] and one["extent"] == both["extent"]
        assert seen[1] == [f"{key}_{layer}" for key in ("c4_part", "c2_up") for layer in seen[0]]
        assert desk.select({"graph": {"draft": both["draft"]}})["graph"] == graph
        for wrong in [None, [], 4, ["part"], ["up", "up"], ["up", "undeclared"]]:
            with pytest.raises(Problem, match="withComponents"):
                prototype.call(store, identity, dict(**again, withComponents=wrong))
        with pytest.raises(Problem, match="withComponents"):
            prototype.call(store, identity, {**again, "frames": [], "withComponents": ["up"]})
        (source / "prerequisite.json").write_bytes(b"{}")
        with pytest.raises(Problem, match="withComponents"):
            prototype.call(store, identity, dict(**again, withComponents=["up"]))
        assert len(seen) == 2


def test_draft_uses_the_actual_rendered_frames_and_revises_without_replacing_the_graph(tmp_path, monkeypatch):
    store = Store(tmp_path)
    before = textured()["graph"]
    raw = copy.deepcopy(before)
    desk, folder, who = session(store, "timing", before)
    seen = []
    eye = {"eye": [0, 0, 2], "target": [1, 1, 0]}

    def render(compiled, frames, stop, *, view):
        assert compiled.images and view == eye
        seen.extend(frames)
        for f in frames:
            stop()
            yield f, f"frame {f}".encode()

    monkeypatch.setattr(prototype.review, "samples", render)
    delta = {"design": {"seed": 9}}
    for dialogue in (False, True):
        with desk.open(folder, lambda: None, dialogue=dialogue):
            reply = prototype.call(store, who, dict(changes=delta, view=eye, frames=[5, 0, 5]))
            names = [p["file"] for p in reply["pictures"]]
            assert len(set(names)) == 3 and [p["frame"] for p in reply["pictures"]] == [5, 0, 5]
            images = dict(desk.images())
            for name, frame in zip(names, [5, 0, 5]):
                if dialogue:
                    assert (folder / name).read_bytes() == images[name]
                else:
                    assert not images
                assert (images[name] if dialogue else (folder / name).read_bytes()) == f"frame {frame}".encode()
            assert desk.images() == []
            patch = desk.select(dict(graph={"draft": reply["draft"]}))["graph"]
            assert patch == delta and parts.put(patch, before)[0]["textures"] == before["textures"]
    assert seen == [5, 0, 5] * 2 and before == raw


def test_each_camera_and_daylight_uses_the_same_actual_draft_and_keeps_full_frames(tmp_path, page_browser, monkeypatch):
    store = Store(tmp_path)
    graph = synthetic("shield")["graph"]
    desk, folder, who = session(store, "multiple", graph)
    shots = [
        dict(eye=[0, 1, 5], target=[0, 1, 0], daylight=.25),
        dict(eye=[2, 3, 1], target=[0, 1, 0], daylight=1, ruled=True),
    ]
    starts = []
    stage = prototype.review._on_stage

    def count(*args):
        starts.append(True)
        return stage(*args)

    monkeypatch.setattr(prototype.review, "_on_stage", count)
    with desk.open(folder, lambda: None, dialogue=True):
        reply = prototype.call(store, who, dict(view=shots, frames=[2, 1, 2, 0, 4], sheet=True))
        assert starts == [True]
        rows = reply["pictures"]
        assert [(r["frame"], r["view"]) for r in rows] == [(f, v) for f in [2, 1, 2, 0, 4] for v in (1, 2)]
        png = [(folder / r["file"]).read_bytes() for r in rows]
        # Raster rounding of a repeated lit frame can differ by one 8-bit step across GPU runs.
        pixels = prototype.review._pixels
        assert np.max(np.abs(pixels(png[0]) - pixels(png[1]))) > 1
        for earlier, later in zip(png[:2], png[4:6], strict=True):
            np.testing.assert_allclose(pixels(earlier), pixels(later), atol=1, rtol=0)
        assert [label for group in reply["sheets"] for label in group["labels"]] == [
            f"F{r['frame']}  V{r['view']}" for r in rows]
        assert len(reply["sheets"]) == 2
        assert desk.images() == [(s["file"], (folder / s["file"]).read_bytes()) for s in reply["sheets"]]
        again = prototype.call(store, who, dict(draft=reply["draft"], view=shots[1], frames=[2]))
        np.testing.assert_allclose(pixels((folder / again["pictures"][0]["file"]).read_bytes()), pixels(png[1]), atol=1, rtol=0)


def test_camera_size_and_inspection_do_not_change_the_next_camera_or_graph(tmp_path, page_browser):
    store = Store(tmp_path)
    graph = synthetic("shield")["graph"]
    before = copy.deepcopy(graph)
    desk, folder, who = session(store, "inspection", graph)
    camera = dict(eye=[0, 1, 5], target=[0, 1, 0], size=[512, 320], daylight=.35)
    shots = [camera, dict(camera, channel="final", ev=-3), dict(camera, channel="rgb"),
             dict(camera, channel="rgb", ev=-3.5), dict(camera, channel="alpha"), dict(camera, channel="depth"),
             dict(camera, size=[241, 397], daylight=-1), camera]
    with desk.open(folder, lambda: None, dialogue=True):
        reply = prototype.call(store, who, dict(view=shots, frames=[2], sheet=True))
        frames = [prototype.review._pixels((folder / pic["file"]).read_bytes()) for pic in reply["pictures"]]
        assert [p.shape[:2] for p in frames] == [(height, width) for width, height in (c["size"] for c in shots)]
        full, dim, rgb, dim_rgb, alpha, depth, _, restored = frames
        assert full.mean() > dim.mean() and rgb.sum() > dim_rgb.sum() > 0
        assert np.max(np.abs(rgb - full)) > 1
        for grey in (alpha, depth):
            np.testing.assert_array_equal(grey[..., 0], grey[..., 1])
            np.testing.assert_array_equal(grey[..., 1], grey[..., 2])
        assert np.any(alpha != depth)
        np.testing.assert_allclose(full, restored, atol=1, rtol=0)
        assert graph == before


@pytest.mark.parametrize("settings", [
    {"size": [1024]}, {"size": [1, 0]}, {"size": [False, 2]}, {"size": [12.5, 1]},
    {"size": [16385, 1]}, {"size": [4096, 4096]}, {"channel": "RGBA"}, {"channel": []},
    {"ev": -127}, {"ev": 128}, {"channel": "alpha", "ev": 0}, {"channel": "depth", "ev": -2},
    {"ev": False}, {"ev": float("nan")}, {"daylight": -1.01},
])
def test_camera_rejects_an_indeterminate_or_unrenderable_inspection(settings):
    with pytest.raises(SpecError):
        prototype._view(dict(eye=[0, 1, 5], target=[0, 1, 0], **settings))


def test_tool_picture_goes_only_to_its_own_dialogue(tmp_path):
    from core_daemon.vfx.prototype import show_tool_picture
    store = Store(tmp_path)
    left, folder, who = session(store, "left")
    right, other, caller = session(store, "right")
    png = folder / "audit.png"
    png.write_bytes(b"only left")
    with left.open(folder, lambda: None, dialogue=True), right.open(other, lambda: None, dialogue=True):
        show_tool_picture(store, who, png)
        with pytest.raises(Problem):
            show_tool_picture(store, caller, png)
        assert right.images() == []
        assert left.images() == [(png.name, png.read_bytes())]
        assert left.images() == []
    with left.open(folder, lambda: None):
        show_tool_picture(store, who, png)
        assert left.images() == []


def test_patterns_only_require_the_requested_layers_picture_and_return_real_files(tmp_path):
    store = Store(tmp_path)
    graph = design.without_pictures(textured()["graph"])
    foot = next(layer for layer in graph["layers"] if layer["id"] == "foot")
    foot["look"]["mask"] = dict(type="stack", base=dict(type="full"), operations=[
        dict(write="value", apply=dict(type="bend", path=[[.5, 0], [.5, 1]], width=.25, smooth=False))
    ])
    desk, folder, who = session(store, "masks")
    with desk.open(folder, lambda: None, dialogue=True):
        got = prototype.call(store, who, dict(graph=graph, frames=[], patterns=[{"layer": "foot"}]))
        row, = got["patterns"]
        assert row["layer"] == "foot" and row["size"] == [512, 512]
        assert got["texturesToDraw"] == ["ramp"] and got["pictures"] == []
        file = folder / row["file"]
        trace, = row["paths"]
        assert trace["covered"] == 128 * 512 and trace["overlaps"] == 0
        map_file = folder / trace["file"]
        assert desk.images() == [(file.name, file.read_bytes()), (map_file.name, map_file.read_bytes())]
        with pytest.raises(Problem, match="ramp"):
            prototype.call(store, who, dict(draft=got["draft"], frames=[], patterns=[{"layer": "dome"}]))
        assert not desk.images()
        assert desk.select(dict(graph={"draft": got["draft"]}))["graph"] == graph


def test_missing_texture_is_reported_never_rendered(tmp_path, monkeypatch):
    store = Store(tmp_path)
    graph = design.without_pictures(textured()["graph"])
    desk, folder, who = session(store, "pending")
    monkeypatch.setattr(prototype.review, "samples", lambda *_a, **_kw: pytest.fail("no pictures yet"))
    with desk.open(folder, lambda: None):
        d = prototype.call(store, who, dict(graph=graph, frames=[]))
        assert d["texturesToDraw"] == ["ramp"]
        with pytest.raises(Problem, match="ramp"):
            prototype.call(store, who, dict(draft=d["draft"], frames=[1]))
        assert desk.select(dict(graph={"draft": d["draft"]}))["graph"] == graph


@pytest.mark.parametrize("bad", [
    {"frames": None}, {"frames": [-1]}, {"frames": [False]}, {"frames": [0.5]}, {"frames": [100000]},
    {"frames": [], "draft": {}}, {"frames": [], "view": []},
    {"frames": [], "sheet": 1}, {"frames": [], "view": [None]},
    {"frames": [], "view": [{"eye": [1, 0, 0], "target": [0, 0, 0], "ruled": 0}]},
    {"frames": [], "view": {"eye": [1, 0, 0], "target": [0, 0, 0], "daylight": 2}},
    {"frames": [], "view": {"eye": [1, 0, 0], "target": [1, 0, 0]}},
    {"frames": [], "view": {"eye": [1, float("nan"), 0], "target": [0, 0, 0]}},
    {"frames": [], "changes": {}, "script": "pass"}, {"frames": [], "unknown": True},
    {"frames": [], "graph": {"meshes": {}}}, {"frames": [], "graph": {}}, {"frames": [], "changes": []},
])
def test_no_invalid_parameters_turn_into_a_default_draft(tmp_path, bad):
    store = Store(tmp_path)
    desk, folder, who = session(store, "bad", synthetic("shield")["graph"])
    with desk.open(folder, lambda: None), pytest.raises(Problem):
        prototype.call(store, who, bad)


def test_cancellation_and_validation_before_blender(tmp_path, monkeypatch):
    store = Store(tmp_path)
    desk, folder, who = session(store, "cancel")
    monkeypatch.setattr(prototype.blender, "run_source", lambda *_a, **_k: pytest.fail("unchecked code ran"))

    def cancelled():
        raise InterruptedError

    with desk.open(folder, cancelled), pytest.raises(InterruptedError):
        prototype.call(store, who, {"script": "graph = {}", "frames": []})
    with desk.open(folder, lambda: None), pytest.raises(Problem):
        prototype.call(store, who, {"script": "import subprocess", "frames": []})


def test_dialogue_and_cli_have_the_same_workshop_tools(tmp_path):
    from core_daemon.mcp_compact import dialogue_tools

    store = Store(tmp_path)
    desk, folder, _ = session(store, "tools", synthetic("melee_slash")["graph"])
    with desk.open(folder, lambda: None, dialogue=True):
        tools = {t.name: t for t in dialogue_tools(ai.Outside(store), desk.scope, folder)}
        assert set(tools) == {"vfx", "model_3d", "assets"}
        assert set(tools["vfx"].schema["properties"]["action"]["enum"]) == {"check", "prototype", "blender_texture", "set_texture"}
        assert tools["model_3d"].schema["properties"]["action"]["enum"] == ["blender_build"]
        reply = tools["vfx"].run(dict(action="prototype", params=dict(changes={"design": {"seed": 76}}, frames=[])))
        assert reply["ok"]
        assert desk.select(dict(graph={"draft": reply["data"]["draft"]})) == {"graph": {"design": {"seed": 76}}}


def test_blender_revisions_are_per_session_and_action_and_only_full_scripts_reach_the_builder(tmp_path, monkeypatch):
    from core_daemon import vfx_textures
    from core_daemon.mcp_compact import dialogue_tools

    store = Store(tmp_path)
    desk, folder, _ = session(store, "editing", synthetic("shield")["graph"])
    builds = []

    def build(store, script, graph):
        builds.append(script)
        graph["design"]["seed"] = len(builds) + 100
        return graph

    def texture(store, *, script, prompt, **kwargs):
        builds.append(script)
        return {"textureId": "stamp", "prompt": prompt, "url": "data:image/png;base64,"}

    monkeypatch.setattr(prototype, "_build", build)
    monkeypatch.setattr(vfx_textures, "blender_texture", texture)

    def run(action="prototype", **params):
        extra = {"grid": [1, 1]} if action == "blender_texture" else {}
        return tool.run(dict(action=action, prompt="texture", params=dict(frames=[], **extra, **params)))

    with desk.open(folder, lambda: None, dialogue=True):
        tool = next(t for t in dialogue_tools(ai.Outside(store), desk.scope, folder) if t.name == "vfx")
        source = "# verbatim\r\nseed = 1\r\n# end"
        path = folder / "build.py"
        path.write_bytes(source.encode())
        first = run(script_path=str(path))
        assert first["ok"], first
        receipt = first["data"]["scriptSource"]
        assert (folder / receipt["file"]).read_bytes() == source.encode()
        assert receipt["lines"] == 3 and not receipt["finalNewline"]
        patch = dict(baseSha256=receipt["sha256"], edits=[dict(line=2, remove=1, text="seed = 4\n")])
        for bad in (dict(script="pass"), dict(script_path=str(path)), dict(changes={}), dict(graph={})):
            assert not run(script_patch=patch, **bad)["ok"]
        assert not run("blender_texture", script_patch=patch)["ok"]
        second = run(script_patch=patch)
        assert second["ok"], second
        assert second["data"]["scriptSource"]["sha256"] != receipt["sha256"]
        assert desk.select(dict(graph={"draft": second["data"]["draft"]})) == {"graph": {"design": {"seed": 102}}}
        assert builds == [source, "# verbatim\r\nseed = 4\n# end"]
        result = run("blender_texture", script=source)
        assert result["ok"] and result["data"]["scriptSource"]["sha256"] == receipt["sha256"]
        painted = run("blender_texture", script_patch=patch)
        assert painted["ok"] and "scriptSource" not in painted["data"]["entry"]
        assert builds[2:] == builds[:2]

    with desk.open(folder, lambda: None, dialogue=True):
        assert not run(script_patch=patch)["ok"]
        assert not run("blender_texture", script_patch=patch)["ok"]
        assert len(builds) == 4


def test_only_the_selected_build_can_cross_a_revision_and_only_with_its_own_input(tmp_path, monkeypatch):
    from core_daemon.mcp_compact import dialogue_tools
    from core_daemon.workflow.vfx_steps import steps

    store = Store(tmp_path)
    start = synthetic("shield")["graph"]
    start["design"]["seed"] = 11
    desk, folder, who = session(store, "first", start)
    built = []

    def build(store, script, graph):
        built.append((script, graph["design"]["seed"]))
        graph["design"]["seed"] += 1
        return graph

    monkeypatch.setattr(prototype, "_build", build)
    chosen = "def adjust():\r\n    return 1\r\n\n# last"
    other = "# unrelated"
    with desk.open(folder, lambda: None):
        candidate = prototype.call(store, who, dict(script=chosen, frames=[]))
        inspected = prototype.call(store, who, dict(draft=candidate["draft"], frames=[]))
        prototype.call(store, who, dict(script=other, frames=[]))
        chosen_result = desk.select(dict(graph=dict(draft=inspected["draft"])))
        assert chosen_result["graph"]["design"]["seed"] == 12
    assert desk.selected == dict(script=chosen, input=start)
    ctx = SimpleNamespace(run_dir=tmp_path / "root")
    state = {"componentContract": {"id": "one"}}
    state["plan"] = steps._save_build(ctx, state, desk.selected)
    assert chosen not in str(state) and other not in str(state)
    with pytest.raises(Problem, match="制作记录"):
        steps._load_build(ctx, {**state, "componentContract": {"id": "another"}})
    with pytest.raises(Problem, match="制作记录"):
        steps._load_build(ctx, {"plan": state["plan"]})
    with pytest.raises(Problem, match="制作记录"):
        steps._load_build(ctx, {**state, "plan": {"buildId": "../outside"}})
    assert steps._load_build(ctx, {}) is None
    later = copy.deepcopy(start)
    later["design"]["seed"] = 12
    second = prototype.Workshop(store, later, earlier=steps._load_build(ctx, state))
    info = second.describe_build()
    assert info["sections"] == [{"name": "adjust", "line": 1, "end": 2}] and info["lines"] == 4
    sha = info["sha256"]
    _, target, _ = session(store, "second")
    with second.open(target, lambda: None, dialogue=True):
        tool = next(t for t in dialogue_tools(ai.Outside(store), second.scope, target) if t.name == "vfx")

        def run(**params):
            return tool.run(dict(action="prototype", params=params))

        section = run(readSource=dict(sha256=sha, line=2, count=2))
        assert section["ok"] and section["data"]["text"] == "    return 1\r\n\n"
        assert run(readSource=dict(sha256=sha))["data"]["text"] == chosen
        assert not run(readSource=dict(sha256=sha), frames=[])["ok"]
        for bad in (dict(sha256="x"), dict(sha256=sha, line=0), dict(sha256=sha, count=False),
                    dict(sha256=sha, line=5), dict(sha256=sha, path="anything")):
            assert not run(readSource=bad)["ok"]
        assert not run(fromBuild=sha, frames=[])["ok"]
        assert not run(fromBuild=sha, draft=inspected["draft"], script=chosen, frames=[])["ok"]
        assert not run(fromBuild="x", script=chosen, frames=[])["ok"]
        patch = dict(baseSha256=sha, edits=[dict(line=2, remove=1, text="    return 2\r\n")])
        modified = chosen.replace("return 1", "return 2")
        revision = run(script_patch=patch, fromBuild=sha, frames=[])
        assert revision["ok"], revision
        assert built[-1] == (modified, 11)
        assert run(script_patch=patch, frames=[])["ok"] and built[-1] == (modified, 12)
        second.select({"graph": {"draft": revision["data"]["draft"]}})
        assert second.selected["input"] == start and second.selected["script"] == modified
        second.select({"graph": {"draft": "absent"}})
        assert second.selected is None
        assert not tool.run(dict(action="blender_texture", prompt="x", params=dict(script_patch=patch)))["ok"]
    assert start["design"]["seed"] == 11
    record = ctx.run_dir / "prototypes" / (state["plan"]["buildId"] + ".json")
    record.write_text("{}", encoding="utf8")
    with pytest.raises(Problem, match="制作记录"):
        steps._load_build(ctx, state)


def test_tool_choice_and_model_response_are_replayed_together_and_failed_attempts_stay_private(tmp_path, monkeypatch):
    from core_daemon import designing
    from core_daemon.workflow import gates

    store = Store(tmp_path)
    values = {}
    desk, _, _ = session(store, "replay")

    def kept(k, fn):
        if k not in values:
            values[k] = json.loads(json.dumps(fn()))
        return values[k]

    who = SimpleNamespace(kept=kept)
    monkeypatch.setattr(gates, "current", lambda: who)
    monkeypatch.setattr(gates, "task_id", lambda: "test")
    monkeypatch.setattr(designing, "task_for", lambda ctx, name: name)
    calls = []

    def answer(question):
        assert "first_script" not in question and "second_script" not in question
        calls.append(question)
        desk.selected = dict(script="first_script" if len(calls) == 1 else "second_script", input=None)
        return {"ok": len(calls) == 2}

    def run(workshop):
        def check(data):
            return data, [] if data == {"ok": True} else [SpecError("ok", "bad")]

        return designing.ask(store, "review", check, invoke=answer, workshop=workshop)

    assert run(desk) == ({"ok": True}, 2)
    fresh, _, _ = session(store, "restored")
    assert run(fresh) == ({"ok": True}, 2)
    assert fresh.selected == desk.selected == dict(script="second_script", input=None)
    assert len(calls) == 2


def test_edited_script_is_checked_before_blender(tmp_path, monkeypatch):
    from core_daemon import agent_files
    from core_daemon.mcp_compact import dialogue_tools

    store = Store(tmp_path)
    desk, folder, who = session(store, "validate", synthetic("shield")["graph"])
    monkeypatch.setattr(prototype.blender, "run_source", lambda *_a, **_k: pytest.fail("unchecked script reached Blender"))
    with desk.open(folder, lambda: None, dialogue=True):
        tool = next(t for t in dialogue_tools(ai.Outside(store), desk.scope, folder) if t.name == "vfx")
        for action, params in (("prototype", dict(frames=[])), ("blender_texture", dict(grid=[1, 1], frames=[0]))):
            sources = agent_files.tool_sources(store, who, desk.scope, action)
            base = sources.record("# okay\npass\n")
            patch = dict(baseSha256=base["sha256"], edits=[dict(line=2, remove=1, text="import subprocess\n")])
            result = tool.run(dict(action=action, prompt="pattern", params=dict(**params, script_patch=patch)))
            assert not result["ok"] and "subprocess" in str(result), result
            assert len(list(folder.glob("source_*.txt"))) == (1 if action == "prototype" else 2)


def test_mesh_round_trip_embeds_geometry_once_without_looking_up_the_name_again():
    raw = sample_glb()
    seen = []
    store = SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda key, *, purpose: seen.append((key, purpose)) or raw)
    g = synthetic("shield")["graph"]
    for layer in g["layers"]:
        if layer["kind"] == "mesh":
            layer["shape"] = {"type": "asset", "asset": "xyz", "size": 2, "projection": "cylindrical"}
    saved = json.loads(json.dumps(meshes.attached(store, g)))
    assert seen == [("xyz", "internal")]
    assert set(saved["meshes"]) == {"xyz"} and "meshes" not in design.without_pictures(saved)
    p, n, uv, idx = meshes.unpack(saved["meshes"]["xyz"], "m")
    assert p.shape == (3, 3) and uv is None and idx.tolist() == [0, 1, 2]
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
    assert compile_design(meshes.attached(None, saved)).pack() == compile_design(saved).pack()
    with pytest.raises(SpecError, match="TEXCOORD"):
        del saved["layers"][0]["shape"]["projection"]
        meshes.check(saved)
    with pytest.raises(SpecError, match="asset"):
        meshes.attached(None, g)
    with pytest.raises(SpecError):
        meshes.attached(SimpleNamespace(asset=lambda _: {"protected": True}), g)
    target = {"layers": [], "meshes": saved["meshes"]}
    meshes.include(saved, target)
    assert target == {"layers": []}


def test_mesh_bytes_checked_before_use():
    mesh = meshes.snapshot(SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **kw: sample_glb()), "k")
    original = base64.b64decode(mesh["data"])
    for bad in (original[:-1], struct.pack("<f", float("nan")) + original[4:], original[:-4] + struct.pack("<I", 3)):
        with pytest.raises(SpecError, match="mesh.data"):
            meshes.unpack({**mesh, "data": base64.b64encode(bad).decode()}, "mesh")


def test_source_coordinates_and_fit_are_distinct_and_require_an_explicit_choice():
    from core_daemon.vfx import geometry, schema

    mesh = meshes.snapshot(SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **kw: sample_glb()), "k")
    shape = {"type": "asset", "asset": "a", "projection": "cylindrical"}
    load = lambda key: meshes.unpack(mesh, key)
    original = load("a")[0]
    a = geometry.build({**shape, "fileScale": 2}, 0, load)[0]
    b = geometry.build({**shape, "size": 2}, 0, load)[0]
    np.testing.assert_allclose(a, 2 * original)
    np.testing.assert_allclose(b, 2 * original - [0, 1, 0])
    for wrong in ({}, {"fileScale": 0}, {"fileScale": 1, "size": 2}):
        with pytest.raises(SpecError, match="here"):
            schema.check_shape({**shape, **wrong}, "here")


def test_generated_images_are_in_the_actual_question_folder(tmp_path):
    from core_daemon import agent_files
    from core_daemon.mcp_compact import MCP_CLIENT_INFO

    store = Store(tmp_path)
    _, folder, who = session(store, "good")
    archive = store.root / "vfx_textures"
    archive.mkdir(exist_ok=True)
    path = archive / "x.png"
    path.write_bytes(b"art")
    token = MCP_CLIENT_INFO.set(who)
    try:
        assert agent_files.preview_folder(store) == folder
        visible = agent_files.show_picture(store, path)
        assert visible.parent == folder and visible.read_bytes() == b"art"
        assert not any(archive.is_relative_to(d) for d in agent_files.read_dirs(store))
        assert agent_files.show_picture(store, visible) == visible
        MCP_CLIENT_INFO.set({**who, "workDir": str(archive)})
        with pytest.raises(Problem):
            agent_files.show_picture(store, path)
    finally:
        MCP_CLIENT_INFO.reset(token)
    assert agent_files.show_picture(store, path) == path
