"""The VFX workflow on the real runtime and checkpoints. The design model, the image provider and the browser are fakes."""

from __future__ import annotations

import base64
import copy
import io
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from core_daemon import media, planner, vfx_model
from core_daemon.store import Problem, Store
from core_daemon.vfx import gas, review, schema
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import Cancelled
from core_daemon.workflow.vfx_steps import library
from core_daemon.workflow.vfx_steps.state import VfxState

FIXTURES = Path(__file__).parents[1] / "fixtures/vfx"
CATEGORY = planner.VFX_PRIMARY_CATEGORIES[0]


def fixture(name="lightning"):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["graph"]


def png(shade=200):
    data = io.BytesIO()
    Image.new("RGB", (64, 64), (shade,) * 3).save(data, "PNG")
    return data.getvalue()


def textured(prompt="a crack"):
    """A design whose first masked layer draws a picture instead of its built-in pattern."""
    graph = fixture("shield")
    layer = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask"))
    layer["look"]["mask"] = {"type": "image", "texture": "sign", "grid": [1, 1], "cycles": 1}
    graph["textures"] = {"sign": {"prompt": prompt}}
    return graph


FILMED = {"part": [0, 0, 1, 1], "down": 30, "width": 8, "aim": 1}


class World:
    """Everything outside the workflow, with what it was asked."""

    def __init__(self):
        self.graph, self.questions, self.sheets = fixture(), [], []
        self.drawn, self.captures, self.views, self.blocked, self.issues = [], [], [], False, []

    def model(self, config, instruction, **options):
        self.questions.append(instruction)
        self.sheets.append(options["study_png"])
        phase = self.graph["design"]["phases"][0]["id"]
        filmed = {"view": FILMED} if '"view": {"part"' in instruction else {}
        return {**filmed, "title": "Title", "category": CATEGORY, "graph": copy.deepcopy(self.graph),
                "beats": [{"phase": phase, "frame": f, "shows": "x"} for f in (0, 2)]}

    def image(self, ctx, prompt, refs, task, *, channel):
        self.drawn.append((prompt, task, channel))
        target = ctx.new_dir() / "original.png"
        target.write_bytes(png(100 + len(self.drawn)))
        return {"path": str(target), "channel": channel, "media": {}}

    def capture(self, compiled, folder, *, layers, beats, references, view, check_cancelled, log):
        self.captures.append(compiled)
        self.views.append(view)
        paths = {key: folder / name for key, name in (("heroPath", "stage.png"), ("motionPath", "sequence.webp"),
                                                      ("sheetPath", "moments.png"), ("anglesPath", "angles.png"))}
        moments = [{"seconds": s, "path": str(folder / f"moment-{i}.png")} for i, s in enumerate((0.0, 0.17))]
        pairs = [{"seconds": s, "path": str(folder / f"pair-{i}.png"), "measured": {"reference": {"mean": 0.5}, "current": {"mean": 0.25}}}
                 for i, (s, _) in enumerate(references)]
        compare = [folder / "compare.png"] if pairs else []
        for path in [*paths.values(), *(Path(row["path"]) for row in moments + pairs), *compare]:
            path.write_bytes(png(len(self.captures)))
        return {**{k: str(v) for k, v in paths.items()}, "moments": moments, "pairs": pairs,
                "comparePath": str(compare[0]) if compare else None, "keyFrames": [0, 5], "peakFrame": 5, "totalFrames": 30, "blocked": self.blocked,
                "issues": copy.deepcopy(self.issues), "notes": [], "cost": {"milliseconds": 2.4, "drawCalls": 3, "pieces": 9, "volumes": 0, "lights": 1}}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def world(monkeypatch):
    fake = World()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(vfx_model, "request", fake.model)
    monkeypatch.setattr(media, "image", fake.image)
    monkeypatch.setattr(media, "image_route", lambda store, **_: "image_channel")
    monkeypatch.setattr(review, "capture", fake.capture)
    monkeypatch.setattr(gas, "obstacle", lambda again=False: None)
    return fake


@pytest.fixture
def runtime(store, world):
    registry.register(vfx.DEFINITION)
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


def wait(runtime, run_id, *statuses, timeout=40):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        run = runtime.records.run(run_id)
        if run["status"] in (statuses or ("completed", "failed", "cancelled")):
            return run
        time.sleep(0.03)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


def drive(runtime, run_id, decide=lambda request: {"action": "approve"}, timeout=40):
    """Answers every question with `decide` until the run ends."""
    asked, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        run = runtime.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            return run, asked
        for item in runtime.records.pending_interrupts(run_id):
            asked.append(item["payload"])
            runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], **decide(item["payload"])}, "in_app")
        time.sleep(0.03)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


def pending(runtime, run_id):
    wait(runtime, run_id, "waiting_human")
    (item,) = runtime.records.pending_interrupts(run_id)
    return item


def state_of(runtime, run_id):
    run = runtime.records.run(run_id)
    return runtime._graph(run).get_state(runtime._config(run_id)).values


def said(runtime, run_id, *, before):
    """What the run told the user up to the line that begins with `before` or the end."""
    lines = [e["payload"]["text"] for e in runtime.records.events(run_id) if e["kind"] == "log"]
    end = next((i for i, line in enumerate(lines) if line.startswith(before)), len(lines))
    return lines[:end]


def start(runtime, mode="auto", **given):
    policy = given.pop("policy", {"mode": mode})
    return runtime.start("vfx.standard", {"prompt": "a brief", **given}, policy=policy)["run_id"]


# ------------------------------------------------------------------------------------------------------- structure
def test_the_definition_loads_and_every_target_exists():
    registry.unregister("vfx.standard")
    sys.modules.pop("core_daemon.workflow.graphs.vfx")
    registry.load_builtin()
    defn = registry.get("vfx.standard")
    graph = defn.graphs["main"]
    ids = [spec.id for spec in graph.nodes if not spec.hidden]
    assert ids == ["design", "textures", "preview", "confirm", "deliver"]
    assert defn.key_stops <= defn.every_stops <= set(ids)
    gates.build(graph, defn).compile()
    for spec in graph.nodes:
        assert spec.stage in {s.id for s in defn.stages}
        assert all(t is None or t in ids or t in ("__end__", "batch_next") for t in (*spec.routes, spec.next))
        if spec.review:
            assert spec.judge and spec.apply and spec.validate_decision, spec.id
    assert {spec.id for spec in graph.nodes if spec.by == "ai"} == {"design", "textures"}


def test_bad_input_is_refused_before_anything_starts(store, world):
    good = {"prompt": "x"}
    for bad in ({}, {**good, "kind": "flame"}, {**good, "engines": ["quake"]}, {**good, "color": "blue"}, {**good, "category": "fire"},
                {**good, "change": "bigger"}, {**good, "graph": "no", "name": "n", "category": CATEGORY}, {**good, "graph": fixture()},
                {**good, "graph": {"version": 1, "layers": []}, "name": "n", "category": CATEGORY}, {**good, "batch": ["one"]},
                {"batch": ["Same line", "same  LINE"]}):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad
    assert not world.questions


# ------------------------------------------------------------------------------------------------------- a whole run
def test_unattended_run_delivers_the_effect_and_its_packages(runtime, store, world):
    run, asked = drive(runtime, start(runtime, engines=["godot"]))
    assert run["status"] == "completed", run["error"]
    digest = run["output"]["digest"]
    assert digest["passed"] and not asked and digest["native"] == ["godot"]
    (row,) = library.finished(store, runtime.records, None)["items"]
    folder = store.root / "workflow_runs" / row["runId"]
    item = json.loads((folder / row["file"]).read_text(encoding="utf-8"))
    assert item["graph"] == world.graph and item["name"] == "Title" and (folder / row["preview"] / "stage.png").is_file()
    with zipfile.ZipFile(folder / Path(row["file"]).parent / digest["packages"][0]) as files:
        assert any(n.endswith("/effect.tscn") for n in files.namelist())


@pytest.fixture
def swap():
    """Replaces functions of a step. The graph is built when a run starts, so they have to be in the definition."""
    changed = []

    def put(spec, name, fn):
        changed.append((spec, name, getattr(spec, name)))
        object.__setattr__(spec, name, fn)

    yield put
    for spec, name, fn in reversed(changed):
        object.__setattr__(spec, name, fn)


def test_every_key_a_step_writes_is_declared(store, world, swap):
    """LangGraph drops undeclared keys without a word."""
    world.graph, seen = textured(), set()
    world.issues = [{"code": "X", "layerId": "", "what": "something"}]
    for spec in vfx.NODES:
        for name in ("fn", "apply"):
            if fn := getattr(spec, name):
                def watched(*args, fn=fn):
                    out = fn(*args)
                    seen.update(out)
                    return out

                swap(spec, name, watched)
    registry.register(vfx.DEFINITION)
    runtime = WorkflowRuntime.for_store(store)
    answers = iter([{"action": "revise", "note": "larger"}, {"action": "approve"},
                    {"action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}}, {"action": "approve"},
                    {"action": "revise", "note": "brighter"}, {"action": "approve"}, {"action": "approve"}, {"action": "approve"}])
    try:
        run, asked = drive(runtime, start(runtime, "every"), lambda request: next(answers))
    finally:
        runtime.close()
    assert run["status"] == "completed", run["error"]
    assert len(asked) == 8
    assert {"graph", "textures", "preview", "approved", "delivered", "redraw", "change", "rounds"} <= seen <= set(VfxState.__annotations__)


def test_the_state_holds_paths_and_never_pictures(runtime, world):
    world.graph = textured()
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed", run["error"]
    state = state_of(runtime, run["run_id"])
    assert "base64" not in json.dumps(state)
    delivered = json.loads(Path(state["delivered"]["path"]).read_text(encoding="utf-8"))
    assert delivered["graph"]["textures"]["sign"]["url"].startswith("data:image/png;base64,")
    assert schema.validate(delivered["graph"])


# -------------------------------------------------------------------------------------------------- pictures to the model
def test_references_and_the_current_view_reach_the_model(runtime, store, world):
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "still.png").write_bytes(png())
    answers = iter([{"action": "revise", "note": "slower"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=[{"path": str(folder / "still.png")}]), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    first, second = world.questions
    assert '"pictures":["REFERENCE 1"]' in first and '"pictures":["REFERENCE 1","CURRENT at 0 s",' in second
    assert '"change":"slower"' in second and '"currentDesign"' in second and '"change"' not in first
    assert all(world.sheets)


def test_a_reference_video_becomes_moments_with_their_time(store, world):
    import cv2
    import numpy as np

    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(folder / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(40):
        video.write(np.full((48, 64, 3), i * 6, np.uint8))
    video.release()
    pictures = vfx.prepare(store, {"prompt": "x", "attachments": [{"path": str(folder / "clip.mp4")}]})["pictures"]
    times = [p["seconds"] for p in pictures]
    assert len(times) == 16 and times[0] == 0 and times[-1] == 3.9 and times == sorted(times)
    shades = [np.asarray(Image.open(p["path"]).convert("L")).mean() for p in pictures]
    assert shades == sorted(shades) and shades[-1] - shades[0] > 150


def test_a_short_flash_in_a_reference_video_is_not_missed(tmp_path):
    import cv2
    import numpy as np

    from core_daemon.flow_media.references import video_frames

    def film(name, bright):
        video = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        for i in range(300):
            video.write(np.full((48, 64, 3), 230 if i in bright else 20, np.uint8))
        video.release()
        return {seconds: np.asarray(image.convert("L")).mean() for seconds, image in video_frames(tmp_path / name)}

    # Sixteen even moments of ten seconds are 20 frames apart.
    flash = film("flash.mp4", range(131, 134))
    assert len(flash) == 16 and any(level > 150 for level in flash.values()) and min(flash) == 0 and max(flash) == 9.97
    still = film("still.mp4", ())
    assert len(still) == 16 and max(b - a for a, b in zip(sorted(still), sorted(still)[1:])) < 0.75


def test_a_reference_video_is_shown_beside_the_same_moments(runtime, store, world):
    import cv2
    import numpy as np

    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(folder / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(60):
        video.write(np.full((48, 64, 3), i * 4, np.uint8))
    video.release()
    seen, answers = [], iter([{"action": "revise", "note": "slower"}, {"action": "approve"}])

    def decide(request):
        seen.append({item["id"] for item in request["items"]})
        return next(answers)

    run, _ = drive(runtime, start(runtime, "key", attachments=[{"path": str(folder / "clip.mp4")}]), decide)
    assert run["status"] == "completed", run["error"]
    assert all("compare" in items for items in seen)
    first, second = world.questions
    assert "REFERENCE at 0 s" in first and "0 s: above REFERENCE, below CURRENT" in second and "REFERENCE at" not in second
    # How the video was filmed is asked for once and holds for every later look.
    asks, known = '"view": {"part"', '"view":{"part":[0,0,1,1],"down":30,"width":8,"aim":1}'
    assert asks in first and known not in first and asks not in second and known in second and world.views == [FILMED] * 2
    # The first design gets the moments of the video in numbers, a revision those of the current state as well.
    assert '"measured":[{"seconds":0' in first and '"current":{' not in first
    assert '{"seconds":0.0,"reference":{"mean":0.5},"current":{"mean":0.25}}' in second.replace('"seconds":0,', '"seconds":0.0,')
    preview = state_of(runtime, run["run_id"])["preview"]
    assert len(preview["pairs"]) == 16 and all(Path(row["path"]).is_file() for row in preview["pairs"])
    detail = runtime.detail(run["run_id"])
    assert detail["inputPicture"], "the run page shows the first reference while it works"


def clip(store, name="clip.mp4", frames=30):
    import cv2
    import numpy as np

    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(frames):
        video.write(np.full((48, 64, 3), i * 4, np.uint8))
    video.release()
    return [{"path": str(folder / name)}]


def test_a_video_alone_says_what_to_make(runtime, store, world):
    run_id = runtime.start("vfx.standard", {"prompt": "", "attachments": clip(store)}, policy={"mode": "auto"})["run_id"]
    run = wait(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    assert all('"request":null' in question and "design the effect that the pictures marked REFERENCE show" in question for question in world.questions)
    world.questions.clear()
    drive(runtime, start(runtime, attachments=clip(store)))
    assert world.questions and not any('"request":null' in question or "marked REFERENCE show" in question for question in world.questions)
    for nothing in ({"prompt": ""}, {"prompt": "", "attachments": []}, {"attachments": clip(store)}, {"prompt": 3, "attachments": clip(store)}):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, nothing)
        assert err.value.status == 422


def test_without_a_person_a_reference_video_is_compared_once(runtime, store, world):
    world.issues = [{"code": "ANY", "layerId": "", "what": "measured by a check"}]
    run, asked = drive(runtime, start(runtime, attachments=clip(store)))
    assert run["status"] == "completed" and run["output"]["digest"]["passed"] and not asked
    first, second = world.questions
    assert vfx.steps.COMPARE not in first and "measuredProblems" not in first.split("# Task")[1]
    assert vfx.steps.COMPARE in second and "above REFERENCE, below CURRENT" in second and '"measuredProblems":["measured by a check"]' in second
    assert len(world.captures) == 2 and state_of(runtime, run["run_id"])["previousMotionPath"]
    said = [e["payload"]["text"] for e in runtime.records.events(run["run_id"]) if e["kind"] == "log"]
    assert said.count("正在按参考和需求设计方案") == 1 and said.count("正在对照参考修改方案") == 1, "the run says that it compares"
    # Neither pictures without a time nor a limit of no rework bring a second paid design.
    picture = store.exports / "agent_attachments/still.png"
    picture.write_bytes(png(40))
    for given in (dict(attachments=[{"path": str(picture)}]), dict(attachments=clip(store), policy={"mode": "auto", "maxRework": 0})):
        world.questions.clear()
        run, _ = drive(runtime, start(runtime, **given))
        assert run["status"] == "completed" and len(world.questions) == 1, given
    # A design that is handed over without asking for a change is not changed, whatever the video shows.
    world.questions.clear()
    run, _ = drive(runtime, start(runtime, attachments=clip(store), graph=fixture(), name="Given", category=CATEGORY))
    assert run["status"] == "completed" and not world.questions and state_of(runtime, run["run_id"])["graph"] == fixture()


def test_a_person_asks_for_another_comparison_without_writing_anything(runtime, store, world):
    seen, answers = [], iter([{"action": "review"}, {"action": "approve"}])

    def decide(request):
        seen.append([option["action"] for option in request["options"]])
        return next(answers)

    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store)), decide)
    assert run["status"] == "completed" and seen[0].count("review") == 1 and vfx.steps.COMPARE in world.questions[1] and len(world.questions) == 2
    # Without a video there is nothing to compare: it is not offered, and refused when it is sent all the same.
    run_id = start(runtime, "key")
    item = pending(runtime, run_id)
    assert "review" not in {option["action"] for option in item["payload"]["options"]}
    with pytest.raises(Problem) as err:
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "review"}, "in_app")
    assert err.value.status == 422 and pending(runtime, run_id)["interrupt_id"] == item["interrupt_id"]


def test_without_an_image_channel_the_design_is_the_same_and_waits_for_its_textures(runtime, world, monkeypatch):
    routes = ["image_channel"]
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])
    drive(runtime, start(runtime))
    routes[0] = "default"
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed" and not run["output"]["digest"]["notices"], "nothing in it has to be drawn"
    world.graph = textured()
    run_id = start(runtime)
    run = wait(runtime, run_id)
    assert run["status"] == "failed" and "生图渠道" in run["error"] and not world.drawn
    assert len(set(world.questions)) == 1, "the model is asked the same with and without a channel"
    kept = state_of(runtime, run_id)
    assert kept["graph"]["textures"] == {"sign": {"prompt": "a crack"}}
    assert "生图渠道" in said(runtime, run_id, before="方案来自")[-1], "the last line in sight while the model works"
    asked = pending(runtime, start(runtime, "every"))
    assert "生图渠道" in asked["payload"]["summary"]
    routes[0] = "image_channel"
    monkeypatch.setattr(vfx_model, "request", lambda *a, **k: pytest.fail("the design was paid for already"))
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.drawn) == 1, run["error"]
    assert "生图渠道" not in str(run["output"]["digest"]["notices"]), "what was put right is not reported any more"


def test_finished_pictures_stay_when_another_channel_goes_on(runtime, world, monkeypatch, simulated):
    world.graph, routes, paid = signs(3), ["default"], []
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])

    def image(ctx, prompt, refs, task, *, channel):
        def pay():
            paid.append((channel, prompt.split("sign number ")[1][0]))
            if len(paid) == 3:
                refused = Problem(422, "refused by the provider")
                refused.media_not_submitted = True
                raise refused
            return world.image(ctx, prompt, refs, task, channel=channel)

        return media.once(ctx, "global-image:" + task, pay)

    monkeypatch.setattr(media, "image", image)
    run_id = start(runtime)
    assert wait(runtime, run_id)["status"] == "failed" and not paid
    for route in ("image_channel", "google_flow"):
        routes[0] = route
        runtime.recover(run_id)
        run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and [channel for channel, _ in paid] == ["image_channel"] * 3 + ["google_flow"], paid
    assert paid[3][1] == paid[2][1] and len({sign for _, sign in paid}) == 3, "only the refused one was asked for again"


OPENAI = {"protocol": "openai_image", "baseUrl": "", "apiKey": "", "model": "m"}


@pytest.mark.parametrize("first, then, wrong, unclear", [
    (OPENAI, {"protocol": "google_flow"}, Problem(401, "wrong key"), False),
    (OPENAI, {"protocol": "google_flow"}, Problem(502, "no answer"), True),  # may have been billed: a person has to agree first
    ({"protocol": "google_flow"}, OPENAI, Cancelled(), False),  # stopped before Flow submitted anything
    ("codex", OPENAI, Problem(503, "not signed in"), False),
    ("codex", OPENAI, Cancelled(), True),  # stopped while Codex was drawing
])
def test_a_channel_found_later_that_drew_nothing_can_be_changed(runtime, world, monkeypatch, tmp_path, first, then, wrong, unclear):
    from core_daemon import ai_keys
    from core_daemon.flow_media import codex

    monkeypatch.undo()
    world.__init__()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    for target, name, value in ((vfx_model, "request", world.model), (review, "capture", world.capture), (gas, "obstacle", lambda again=False: None)):
        monkeypatch.setattr(target, name, value)
    world.graph, channel, asked = textured(), [None], []

    def draw(*_, **__):
        asked.append(channel[0])
        if channel[0] is first:
            raise wrong
        return {"imageBytes": png(), "imageBase64": base64.b64encode(png()).decode(), "media": {"provider": "p", "model": "m"}}

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: channel[0] if isinstance(channel[0], dict) else None)
    for name in ("generate_image_direct", "generate_conditioned_image"):
        monkeypatch.setattr(ai_keys, name, draw)

    def picture(ctx, prompt, references, task):
        if unclear:
            ctx.records.once_done(ctx.run_id, codex.RECEIPT + task, {"start": 0, "journal": str(tmp_path / "cut off")})
        draw()

    monkeypatch.setattr(codex, "picture", picture)
    monkeypatch.setattr(media.agent_cli, "resolve_cli", lambda *a: ("codex" if channel[0] == "codex" else "other", "/unused"))
    run_id = start(runtime)
    assert "生图渠道" in wait(runtime, run_id)["error"] and not asked
    channel[0] = first
    runtime.recover(run_id)
    assert wait(runtime, run_id)["status"] == ("cancelled" if isinstance(wrong, Cancelled) else "failed") and asked == [first]
    channel[0] = then
    runtime.recover(run_id)
    run, questions = drive(runtime, run_id)
    assert run["status"] == "completed" and asked == [first, then] and len(world.questions) == 1, run["error"]
    assert ["上次出图中断" in q["title"] for q in questions].count(True) == unclear


@pytest.mark.parametrize("then", ["the host answers", "the address is refused", "another channel"])
def test_a_picture_that_was_made_and_not_downloaded_is_paid_once(runtime, world, monkeypatch, then):
    """The channel answers with an address, and the host of the picture is out of reach."""
    from core_daemon import ai_keys

    monkeypatch.undo()
    world.__init__()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    for target, name, value in ((vfx_model, "request", world.model), (review, "capture", world.capture), (gas, "obstacle", lambda again=False: None)):
        monkeypatch.setattr(target, name, value)
    world.graph, paid, fetched = textured(), [], []
    channel = {**OPENAI, "id": "relay", "name": "Relay"}
    host = [Problem(502, "no route", code="PICTURE_WAITING")]

    def order(**_):
        paid.append(channel["id"])
        return {"address": f"https://pictures.example.invalid/{len(paid)}.png", "model": "m"} if channel["id"] == "relay" else {
            "imageBase64": base64.b64encode(png()).decode(), "model": "m"}

    def fetch(address):
        fetched.append(address)
        if host[0]:
            raise host[0]
        return png()

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: dict(channel))
    monkeypatch.setattr(ai_keys, "generate_image_direct", order)
    monkeypatch.setattr(ai_keys, "fetch_picture", fetch)
    run_id = start(runtime)
    assert "不会再次计费" in wait(runtime, run_id)["error"] and paid == ["relay"]
    if then == "the host answers":
        host[0] = None
    elif then == "the address is refused":
        host[0] = Problem(502, "HTTP 404", code="PICTURE_LOST")
    else:
        channel["id"] = "other"
    runtime.recover(run_id)
    run, questions = drive(runtime, run_id)
    if then != "the host answers":
        assert run["status"] == "failed" and "取不回来" in run["error"] and paid == ["relay"] and not questions
        host[0] = None
        runtime.recover(run_id)
        run, questions = drive(runtime, run_id)
    assert run["status"] == "completed" and set(fetched[:2]) == {"https://pictures.example.invalid/1.png"}, run["error"]
    asked = ["上次出图中断" in q["title"] for q in questions].count(True)
    assert (len(paid), asked) == ((1, 0) if then == "the host answers" else (2, 1)), "a second order needs a person"


def test_a_picture_is_drawn_again_by_whoever_is_set_up_by_then(runtime, world, monkeypatch):
    world.graph, routes = textured(), ["default"]
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])
    run_id = start(runtime, "every")
    pending(runtime, run_id)
    routes[0] = "image_channel"

    def answer(request):
        if request["title"] == "特效贴图" and len(world.drawn) == 1:
            routes[0] = "google_flow"
            return {"action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}}
        return {"action": "approve"}

    run, _ = drive(runtime, run_id, answer)
    assert run["status"] == "completed" and [channel for _, _, channel in world.drawn] == ["image_channel", "google_flow"], run["error"]


@pytest.mark.parametrize("answer", ["approve", "abort"])
def test_a_picture_that_another_channel_still_has_is_asked_about(runtime, world, monkeypatch, answer):
    """Flow was asked and has not answered. Another channel would charge for the picture again."""
    from core_daemon import ai_keys
    from core_daemon.flow_media import provider

    world.graph, routes, sent = textured(), ["google_flow"], []
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: {"name": "Mine"})
    monkeypatch.setattr(provider, "submitted", lambda ctx, kind, task: any(channel == "google_flow" for channel, _ in sent))

    def image(ctx, prompt, refs, task, *, channel):
        sent.append((channel, task))
        if len(sent) == 1:
            raise Problem(504, "no answer yet")
        return world.image(ctx, prompt, refs, task, channel=channel)

    monkeypatch.setattr(media, "image", image)
    run_id = start(runtime)
    assert wait(runtime, run_id, "failed")
    routes[0] = "image_channel"
    runtime.recover(run_id)
    item = pending(runtime, run_id)
    assert item["payload"]["title"] == "上次出图中断" and len(sent) == 1
    assert "Google Flow" in item["payload"]["summary"] and "Mine" in item["payload"]["summary"]
    runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": answer}, "in_app")
    if answer == "abort":
        assert wait(runtime, run_id, "cancelled") and len(sent) == 1
        routes[0] = "google_flow"
        runtime.recover(run_id)
    run, questions = drive(runtime, run_id)
    assert run["status"] == "completed" and not questions, run["error"]
    assert sent[1] == (routes[0], sent[0][1]), "the same request goes on" if answer == "abort" else "the one set up now draws"


def test_an_existing_design_is_used_as_it_is_until_a_change_is_asked(runtime, world):
    given = dict(graph=fixture("shield"), name="Mine", category=CATEGORY)
    run, _ = drive(runtime, start(runtime, **given))
    assert run["status"] == "completed" and not world.questions
    assert state_of(runtime, run["run_id"])["graph"] == given["graph"]
    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, change="rain instead", **given))
    state = state_of(runtime, run["run_id"])
    assert len(world.questions) == 1 and state["graph"] == world.graph and state["effect"]["name"] == "Mine"


def test_a_given_design_has_only_the_textures_drawn_that_are_missing(runtime, store, world):
    from core_daemon import vfx_textures

    have = vfx_textures.archive_texture_png(store, vfx_textures.process_texture_bytes(png())[0], source="test", prompt="sign number 0")
    graph = signs(2)
    graph["layers"].pop()  # its gas
    graph["textures"]["sign_0"]["textureId"] = have["textureId"]
    run, _ = drive(runtime, start(runtime, graph=graph, name="Mine", category=CATEGORY))
    assert run["status"] == "completed" and not world.questions and len(world.drawn) == 1 and "number 1" in world.drawn[0][0], run["error"]
    assert state_of(runtime, run["run_id"])["textures"]["sign_0"]["textureId"] == have["textureId"]


def test_a_finished_design_can_be_changed_whatever_becomes_of_its_pictures(runtime, store, world):
    """Only a picture that has to be ordered needs a layer and one layout of frames."""
    from core_daemon import vfx_textures

    have = vfx_textures.archive_texture_png(store, vfx_textures.process_texture_bytes(png())[0], source="test", prompt="a crack")
    given = textured()
    given["textures"]["sign"]["textureId"] = have["textureId"]
    layer = next(x for x in given["layers"] if (x.get("look") or {}).get("mask", {}).get("type") == "image")
    unused = {**fixture("shield"), "textures": {"sign": {"prompt": "a crack"}}}
    twice = textured()
    twice["layers"].append({**layer, "id": "other", "look": {**layer["look"], "mask": {**layer["look"]["mask"], "grid": [2, 2]}}})
    for world.graph in (unused, twice):
        world.questions.clear()
        run, _ = drive(runtime, start(runtime, graph=given, name="Mine", category=CATEGORY, change="bigger"))
        assert run["status"] == "completed" and len(world.questions) == 1 and not world.drawn, run["error"]
        # A picture that no layer draws in one way cannot be ordered: the question stays open.
        run_id = start(runtime, "every", graph=given, name="Mine", category=CATEGORY, change="bigger")
        while (item := pending(runtime, run_id))["payload"]["title"] != "特效贴图":
            runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
            time.sleep(0.2)
        with pytest.raises(Problem, match="帧格布局"):
            runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}}, "in_app")
        assert drive(runtime, run_id)[0]["status"] == "completed" and not world.drawn


# ------------------------------------------------------------------------------------------------------------- textures
def test_only_missing_and_rejected_textures_are_drawn(runtime, world):
    world.graph = textured()
    answers = iter([{"action": "approve"}, {"action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}},
                    {"action": "approve"}, {"action": "revise", "note": "slower"}, {"action": "approve"}, {"action": "approve"},
                    {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "every"), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    # Drawn, drawn again with the remark. The new design described the first picture again, so that one is drawn as well.
    prompts = [prompt for prompt, _, _ in world.drawn]
    assert "thinner" not in prompts[0] and "thinner" in prompts[1] and len({task for _, task, _ in world.drawn}) == len(world.drawn)


def test_a_texture_request_that_was_cut_off_is_only_repeated_after_asking(runtime, world, monkeypatch):
    world.graph = textured()
    began = threading.Event()

    def cut_off(ctx, prompt, refs, task, *, channel):
        ctx.records.once_begin(ctx.run_id, "global-image:" + task)
        began.set()
        raise RuntimeError("connection lost")

    monkeypatch.setattr(media, "image", cut_off)
    run_id = start(runtime)
    assert wait(runtime, run_id, "failed")
    monkeypatch.setattr(media, "image", world.image)
    runtime.recover(run_id)
    item = pending(runtime, run_id)
    assert item["payload"]["personOnly"] and not world.drawn
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.drawn) == 1


def test_every_request_that_was_cut_off_has_its_own_question(runtime, world, monkeypatch):
    """LangGraph gives a step that runs again the answers it had before."""
    world.graph, sent = textured(), []

    def image(ctx, prompt, refs, task, *, channel):
        ctx.records.once_begin(ctx.run_id, "global-image:" + task)
        sent.append(task)
        if len(sent) < 3:
            raise RuntimeError("connection lost")
        return world.image(ctx, prompt, refs, task, channel=channel)

    monkeypatch.setattr(media, "image", image)
    run_id = start(runtime)
    for number in (1, 2):
        wait(runtime, run_id, "failed")
        assert len(sent) == number
        runtime.recover(run_id)
        item = pending(runtime, run_id)
        assert item["payload"]["title"] == "上次出图中断" and len(sent) == number, "nothing is sent before the answer"
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(sent) == 3, run["error"]


def test_a_picture_that_cannot_be_used_is_drawn_anew_only_on_the_next_run_of_the_step(runtime, world, monkeypatch):
    world.graph = textured()
    pictures, requests = [b"not a picture", png(), png()], []

    def once(ctx, prompt, refs, task, *, channel):
        """Like the real one: a request that was answered is not sent again."""
        def draw():
            requests.append(task)
            target = ctx.new_dir() / "original.png"
            target.write_bytes(pictures.pop(0))
            return {"path": str(target), "channel": channel, "media": {}}

        return media.once(ctx, "global-image:" + task, draw)

    monkeypatch.setattr(media, "image", once)
    run_id = start(runtime)
    assert wait(runtime, run_id, "failed") and len(requests) == 1
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(requests) == 2


# ------------------------------------------------------------------------------------------------------------- decisions
def test_an_answer_that_cannot_be_carried_out_leaves_the_question_open(runtime, world):
    world.graph = textured()
    run_id = start(runtime, "every", policy={"mode": "every", "maxRework": 1})
    refused = {
        "design": [{"action": "revise"}],
        "textures": [{"action": "revise"}, {"action": "revise", "itemDecisions": {"sign": {"accept": False}}},
                     {"action": "revise", "itemDecisions": {"other": {"accept": False, "note": "x"}}}],
        "confirm": [{"action": "revise", "note": " "}],
    }
    for node, answers in refused.items():
        item = pending(runtime, run_id)
        assert item["payload"]["nodeId"] == node
        for answer in answers:
            with pytest.raises(Problem) as err:
                runtime.resume(run_id, {"interruptId": item["interrupt_id"], **answer}, "in_app")
            assert err.value.status == 422
            assert pending(runtime, run_id)["interrupt_id"] == item["interrupt_id"]
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
        end = time.monotonic() + 20
        while time.monotonic() < end and any(p["interrupt_id"] == item["interrupt_id"] for p in runtime.records.pending_interrupts(run_id)):
            time.sleep(0.02)
    assert wait(runtime, run_id)["status"] == "completed"


def test_rework_ends_at_the_limit_with_a_reason(runtime, world):
    run_id = start(runtime, policy={"mode": "key", "maxRework": 1})
    item = pending(runtime, run_id)
    runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "revise", "note": "slower"}, "in_app")
    end = time.monotonic() + 20
    while time.monotonic() < end and len(world.questions) < 2:
        time.sleep(0.02)
    item = pending(runtime, run_id)
    with pytest.raises(Problem) as err:
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "revise", "note": "again"}, "in_app")
    assert err.value.code == "WORKFLOW_REWORK_LIMIT"
    run, _ = drive(runtime, run_id, lambda request: {"action": "retain"})
    assert run["status"] == "completed" and run["output"]["digest"]["draft"] and not run["output"]["digest"]["passed"]


def test_an_effect_nobody_can_see_is_never_delivered(runtime, store, world):
    world.blocked, world.issues = True, [{"code": "NOTHING_SEEN", "layerId": "", "what": "nothing"}]
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed" and not run["output"]["digest"]["passed"]
    assert library.finished(store, runtime.records, None) == {"items": [], "missing": 0}
    run_id = start(runtime, "key")
    item = pending(runtime, run_id)
    assert "approve" not in {o["action"] for o in item["payload"]["options"]}
    with pytest.raises(Problem):
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")


# ------------------------------------------------------------------------------------------------------ stop and go on
@pytest.mark.parametrize("node", ["design", "textures", "preview", "deliver"])
def test_a_run_stopped_in_any_step_goes_on_to_the_end(store, world, swap, node):
    world.graph = textured()
    begun, release = threading.Event(), threading.Event()
    spec = next(n for n in vfx.NODES if n.id == node)
    fn, calls = spec.fn, []

    def held(state):
        calls.append(1)
        if len(calls) == 1:
            begun.set()
            release.wait(20)
        return fn(state)

    swap(spec, "fn", held)
    registry.register(vfx.DEFINITION)
    runtime = WorkflowRuntime.for_store(store)
    try:
        run_id = start(runtime, engines=["godot"])
        assert begun.wait(20)
        runtime.cancel(run_id)
        release.set()
        wait(runtime, run_id, "cancelled", "interrupted")
        end = time.monotonic() + 20
        while runtime.records.run(run_id)["status"] != "queued" and time.monotonic() < end:
            try:
                runtime.recover(run_id)
                break
            except Problem as exc:  # the stopped worker is still on its way out
                assert exc.status == 409, exc
                time.sleep(0.05)
        run, _ = drive(runtime, run_id)
    finally:
        runtime.close()
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run


# ------------------------------------------------------------------------------------------------------- side by side
def signs(count):
    """A design with that many textures and one gas that is simulated from numbers."""
    from test_vfx_gas import STEAM

    graph = textured()
    graph["textures"] = {f"sign_{i}": {"prompt": f"sign number {i}"} for i in range(count)}
    masked = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask", {}).get("type") == "image")
    masked["look"]["mask"]["texture"] = "sign_0"
    graph["layers"] += [{**copy.deepcopy(masked), "id": f"sign_{i}", "look": {**copy.deepcopy(masked["look"]), "mask": {
        **masked["look"]["mask"], "texture": f"sign_{i}"}}} for i in range(1, count)]
    phase = graph["design"]["phases"][0]
    graph["layers"].append(dict(id="steam", name="steam", kind="volume", phase=phase["id"], marker=None, start=0, length=min(30, phase["frames"]),
                                position=[0, 1.5, 0], size=[2, 3, 2], field=STEAM, detail=0, detailScale=1, drift=[0, 0, 0],
                                scattering=dict(color=[[0, "#dfe8ee"]], density=2)))
    assert not schema.problems(vfx.steps.planning.with_blanks(graph))
    return graph


@pytest.fixture
def simulated(monkeypatch, tmp_path):
    kept, asked = list(gas._folder), []
    gas.attach(tmp_path)
    monkeypatch.setattr(gas, "png", lambda name: asked.append(name))
    yield asked
    gas._folder[:] = kept


def test_textures_and_gas_are_made_at_the_same_time(runtime, world, monkeypatch, simulated):
    world.graph = signs(3)
    meet, draw = threading.Barrier(4), world.image  # opens only when three pictures and the gas are under way together
    monkeypatch.setattr(media, "image", lambda *a, **k: (meet.wait(20), draw(*a, **k))[1])
    monkeypatch.setattr(gas, "png", lambda name: (meet.wait(20), simulated.append(name)))
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed", run["error"]
    made = state_of(runtime, run["run_id"])["textures"]
    assert list(made) == ["sign_0", "sign_1", "sign_2"] and len(simulated) == 1
    prompts = {name: next(p for p, *_ in world.drawn if f"number {name[-1]}" in p) for name in made}
    assert len(set(prompts.values())) == 3 and all(f"number {name[-1]}" in made[name]["prompt"] for name in made), "each keeps its own picture"


def test_without_a_graphics_card_the_run_stops_before_it_pays_and_goes_on_once_there_is_one(runtime, world, monkeypatch, simulated):
    world.graph, found, kept_answer = signs(2), ["no adapter"], []

    def obstacle(again=False):  # as the real one: a no is kept until somebody asks again
        if again or not kept_answer:
            kept_answer[:] = found
        return gas._refused(kept_answer[0]) if kept_answer[0] else None

    monkeypatch.setattr(gas, "obstacle", obstacle)
    run_id = start(runtime)
    run = wait(runtime, run_id)
    assert run["status"] == "failed" and "no adapter" in run["error"] and not world.drawn and not simulated
    assert "no adapter" in said(runtime, run_id, before="方案来自")[-1]
    kept = state_of(runtime, run_id)["graph"]
    assert any((layer.get("field") or {}).get("type") == "simulated" for layer in kept["layers"]), "nothing took the place of the gas"
    found[0] = ""
    monkeypatch.setattr(vfx_model, "request", lambda *a, **k: pytest.fail("the design was paid for already"))
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.drawn) == 2 and len(simulated) == 1, run["error"]
    assert "no adapter" not in str(run["output"]["digest"]["notices"]), "what was put right is not reported any more"


def test_a_failed_texture_does_not_cost_the_others_again(runtime, world, monkeypatch, simulated):
    world.graph, tries = signs(3), []

    def image(ctx, prompt, refs, task, *, channel):
        def pay():
            tries.append(prompt)
            if "number 1" in prompt and sum("number 1" in t for t in tries) == 1:
                raise Problem(422, "refused by the provider")
            return world.image(ctx, prompt, refs, task, channel=channel)

        try:
            return ctx.once("global-image:" + task, pay)
        except Problem:
            ctx.records.once_clear(ctx.run_id, "global-image:" + task)
            raise

    monkeypatch.setattr(media, "image", image)
    run_id = start(runtime)
    assert wait(runtime, run_id)["status"] == "failed" and "refused by the provider" in runtime.records.run(run_id)["error"]
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"]
    assert sorted(sum(f"number {i}" in t for t in tries) for i in range(3)) == [1, 1, 2]


def test_a_smaller_texture_is_named_once_and_again_after_going_back(runtime, world, monkeypatch, simulated):
    """The page of the run lists what somebody should look at. Trying the step again adds nothing to it. Going back to the step
    clears its lines, and the kept pictures are used once more, so they have to be named once more."""
    world.graph, broken = signs(2), ["number 1"]

    def image(ctx, prompt, refs, task, *, channel):
        if any(part in prompt for part in broken):
            raise Problem(400, "THE WHOLE REASON " * 40, code="IMAGE_REFUSED")
        return {**world.image(ctx, prompt, refs, task, channel=channel), "warning": "came out smaller"}

    def noted():
        return sorted((row["componentId"], row["what"]) for row in runtime.records.doubts(run_id))

    monkeypatch.setattr(media, "image", image)
    run_id = start(runtime)
    failed = wait(runtime, run_id)
    assert failed["status"] == "failed" and failed["error"] == ("THE WHOLE REASON " * 40).strip()
    assert noted() == [("sign_0", "came out smaller")]
    broken.clear()
    runtime.recover(run_id)
    assert drive(runtime, run_id)[0]["status"] == "completed"
    assert noted() == [("sign_0", "came out smaller"), ("sign_1", "came out smaller")]
    runtime.rollback(run_id, node_id="textures")
    assert drive(runtime, run_id)[0]["status"] == "completed"
    assert noted() == [("sign_0", "came out smaller"), ("sign_1", "came out smaller")]


def test_several_runs_work_at_the_same_time_and_keep_apart(runtime, world, monkeypatch):
    meet, model = threading.Barrier(2), world.model

    def both(config, instruction, **options):
        meet.wait(20)  # opens only when both designs are being made
        return {**model(config, instruction, **options), "title": "First" if "one brief" in instruction else "Second"}

    monkeypatch.setattr(vfx_model, "request", both)
    ids = [runtime.start("vfx.standard", {"prompt": text}, policy={"mode": "auto"})["run_id"] for text in ("one brief", "another brief")]
    runs = [wait(runtime, run_id) for run_id in ids]
    assert [r["status"] for r in runs] == ["completed"] * 2
    states = [state_of(runtime, run_id) for run_id in ids]
    assert [s["effect"]["name"] for s in states] == ["First", "Second"]
    folders = [{part for part in ids if part in s["delivered"]["path"] or part in s["preview"]["heroPath"]} for s in states]
    assert folders == [{ids[0]}, {ids[1]}]


def test_a_failed_run_leaves_the_one_beside_it_alone(runtime, world, monkeypatch):
    model = world.model

    def request(config, instruction, **options):
        if "broken brief" in instruction:
            raise planner.PlannerUnavailableError("gone")
        return model(config, instruction, **options)

    monkeypatch.setattr(vfx_model, "request", request)
    bad, good = (runtime.start("vfx.standard", {"prompt": text}, policy={"mode": "auto"})["run_id"] for text in ("broken brief", "good brief"))
    assert wait(runtime, bad)["status"] == "failed"
    assert wait(runtime, good)["output"]["digest"]["passed"]


def test_the_rest_of_a_batch_is_made_side_by_side(runtime, world, monkeypatch):
    model, alone, meet = world.model, [], threading.Barrier(2)

    def request(config, instruction, **options):
        if "first brief" in instruction:
            alone.append(len(world.questions))
        else:
            meet.wait(20)
        return model(config, instruction, **options)

    monkeypatch.setattr(vfx_model, "request", request)
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief", "third brief"]}, policy={"mode": "auto"})["run_id"]
    run, _ = drive(runtime, run_id)
    assert run["output"]["digest"]["passed"] and [r["name"] for r in run["output"]["digest"]["batchResults"]] == ["first brief", "second brief", "third brief"]
    assert alone == [0]


def test_a_batch_that_stopped_for_a_missing_channel_goes_on_from_there(runtime, world, monkeypatch):
    routes, world.graph = ["default"], textured()
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief"]}, policy={"mode": "auto"})["run_id"]
    assert wait(runtime, run_id)["status"] == "failed" and len(world.questions) == 1 and not world.drawn
    routes[0] = "image_channel"
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and [r["passed"] for r in run["output"]["digest"]["batchResults"]] == [True, True], run["error"]
    assert len(world.questions) == 2 and len(world.drawn) == 2, "the first design was not paid for again"


def test_a_batch_collects_the_picture_of_the_first_channel_after_switching_back(runtime, world, monkeypatch):
    """Flow has not answered yet, and another channel was chosen since. Nothing is given up, and nothing is paid for twice."""
    from core_daemon import ai_keys
    from core_daemon.flow_media import provider

    world.graph, routes, sent = textured(), ["google_flow"], []
    monkeypatch.setattr(media, "image_route", lambda store, **_: routes[0])
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: {"name": "Mine"})
    monkeypatch.setattr(provider, "submitted", lambda ctx, kind, task: (ctx.run_id, task, "google_flow") in sent)

    def image(ctx, prompt, refs, task, *, channel):
        sent.append((ctx.run_id, task, channel))
        if len(sent) == 1:
            raise Problem(504, "no answer yet")
        return world.image(ctx, prompt, refs, task, channel=channel)

    monkeypatch.setattr(media, "image", image)
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief", "third brief"]}, policy={"mode": "auto"})["run_id"]
    assert wait(runtime, run_id)["status"] == "failed"
    routes[0] = "image_channel"
    runtime.recover(run_id)
    seen, end = set(), time.monotonic() + 40
    while len(seen) < 2 and time.monotonic() < end:
        for item in runtime.records.pending_interrupts(run_id):
            assert item["payload"]["title"] == "上次出图中断" and item["interrupt_id"] not in seen and len(sent) == 1
            seen.add(item["interrupt_id"])
            if len(seen) == 2:  # the first click came before the channel was changed: the question comes again
                routes[0] = "google_flow"
            runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "retain"}, "in_app")
        time.sleep(0.03)
    run, questions = drive(runtime, run_id)
    assert run["status"] == "completed" and "上次出图中断" not in [q["title"] for q in questions], run["error"]
    assert [r["passed"] for r in run["output"]["digest"]["batchResults"]] == [True] * 3
    assert sent[1] == sent[0] and len(sent) == 4 and {channel for *_, channel in sent} == {"google_flow"}
    assert len(world.questions) == 3, "no piece was designed again"


def test_a_piece_that_a_person_gives_up_ends_the_batch_with_what_is_finished(runtime, world):
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief", "third brief"]}, policy={"mode": "auto"})["run_id"]
    run, _ = drive(runtime, run_id, lambda request: {"action": "abort"})
    assert run["status"] == "completed", run["error"]
    digest = run["output"]["digest"]
    assert not digest["passed"] and [r["status"] for r in digest["batchResults"]] == ["cancelled"] and len(world.questions) == 1


def test_a_piece_that_was_given_up_stays_so_when_the_one_beside_it_is_tried_again(runtime, world, monkeypatch):
    model, broken = world.model, [True]

    def request(config, instruction, **options):
        if "third brief" in instruction and broken[0]:
            raise planner.PlannerUnavailableError("gone")
        return model(config, instruction, **options)

    monkeypatch.setattr(vfx_model, "request", request)
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief", "third brief"]}, policy={"mode": "key"})["run_id"]
    pieces = lambda: {r["title"]: r for r in runtime.records.children(run_id)}
    answers = lambda request: {"action": "abort" if pieces().get("second brief", {}).get("run_id") == request["runId"] else "approve"}
    run, _ = drive(runtime, run_id, answers)
    assert run["status"] == "failed" and {k: v["status"] for k, v in pieces().items()} == {
        "first brief": "completed", "second brief": "cancelled", "third brief": "failed"}
    broken[0] = False
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id, answers)
    assert run["status"] == "completed" and [r["status"] for r in run["output"]["digest"]["batchResults"]] == ["completed", "cancelled", "completed"]


def test_a_piece_that_was_given_up_and_taken_back_belongs_to_the_batch_again(runtime, world, monkeypatch):
    model, again, began, hold = world.model, [], threading.Event(), threading.Event()

    def request(config, instruction, **options):
        if "second brief" in instruction and again:
            began.set()
            hold.wait(20)
        return model(config, instruction, **options)

    monkeypatch.setattr(vfx_model, "request", request)
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief", "third brief"]}, policy={"mode": "key"})["run_id"]
    pieces = lambda: {r["title"]: r for r in runtime.records.children(run_id)}
    end = time.monotonic() + 40
    while time.monotonic() < end and pieces().get("second brief", {}).get("status") != "cancelled":
        for item in runtime.records.pending_interrupts(run_id):
            title = runtime.records.run(item["run_id"])["title"]
            if title != "third brief":
                runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "abort" if title == "second brief" else "approve"}, "in_app")
        time.sleep(0.03)
    again.append(True)
    given_up = pieces()["second brief"]["run_id"]
    while time.monotonic() < end and given_up in runtime._active:
        time.sleep(0.03)  # the run is marked as cancelled a moment before its thread is done
    runtime.rollback(given_up, node_id="design")
    assert began.wait(20)
    runtime.cancel(run_id)
    hold.set()
    wait(runtime, run_id, "cancelled")
    wait(runtime, given_up, "cancelled")
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and [r["status"] for r in run["output"]["digest"]["batchResults"]] == ["completed"] * 3, run["error"]


def test_a_batch_goes_on_only_after_its_first_piece_was_accepted(runtime, world):
    run_id = runtime.start("vfx.standard", {"batch": ["first brief", "second brief"]}, policy={"mode": "auto"})["run_id"]
    item = None
    end = time.monotonic() + 20
    while time.monotonic() < end and not item:
        item = next(iter(runtime.records.pending_interrupts(run_id)), None)
        time.sleep(0.02)
    assert item["payload"]["personOnly"] and len(world.questions) == 1
    runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
    run = wait(runtime, run_id)
    assert run["output"]["digest"]["passed"] and [r["passed"] for r in run["output"]["digest"]["batchResults"]] == [True, True]
