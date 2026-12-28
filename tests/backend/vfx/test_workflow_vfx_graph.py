"""The VFX workflow on the real runtime and checkpoints. The design model, the image provider and the browser are fakes."""

from __future__ import annotations

import copy
import io
import json
import re
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from app_window import Window
from core_daemon import ai, designing, installed_browser, vfx_textures
from core_daemon.ai import pictures
from core_daemon.const import const
from core_daemon.store import Problem, Store
from core_daemon.vfx import against, concept, gas, judge, parts, review, schema, sift
from core_daemon.workflow import registry
from core_daemon.workflow.graphs import vfx
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.vfx_steps import library
from image_channel import FLOW, MINE, artist
from limits_fixture import changed as changed_limits
from places import TESTS

FROM_CHANNEL = pictures.from_channel  # the real one; `world` replaces it

FIXTURES = TESTS / "fixtures/vfx"
TITLE = "很长的名字 " * 60 + "end"  # longer than a file name can be
CATEGORY = schema.CATEGORIES[0]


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


SHADE = 25  # of the pictures of a version, for every one before it


def seen_version(data):
    """Which version a picture or a sheet of several shows."""
    shades = Image.open(io.BytesIO(data)).convert("L").histogram()
    return max(range(1, 10), key=lambda number: shades[SHADE * number])


FILMED = {"part": [0, 0, 1, 1], "down": 30, "width": 8, "aim": 1, "quiet": 0}


class World:
    """Everything outside the workflow, with what it was asked."""

    def __init__(self):
        self.graph, self.questions, self.files = fixture(), [], []
        self.drawn, self.captures, self.views, self.blocked, self.issues = [], [], [], False, []
        self.closer, self.asks, self.layers = [], [], [{"seconds": 0.5, "mark": 1, "layers": {}, "unseen": []}]
        self.stood = []  # the marked effects that were looked at before their change
        self.named = []  # what the preview calls the layers in the texts of its checks
        self.requested = []
        # How far every version looks from what is wanted to whoever compares two of them, who sees no difference between equal ones; what they
        # were asked; and whether the number of a version is its seed.
        self.far, self.compared, self.numbered = [30], [], False
        self.checks = None  # what the design says about its pictures when it is held against stills
        # What is drawn before the design for a request in words alone, how that was asked for, and what was drawn: prompt and task.
        self.moments, self.planned, self.sketched = [{"seconds": 0.1, "prompt": "how it looks"}], [], []

    def model(self, ctx, instruction, **options):
        self.questions.append(instruction)
        self.files.append(options["files"])
        phase = self.graph["design"]["phases"][0]["id"]
        filmed = {**({"view": FILMED} if '"view": {"part"' in instruction else {}), **({"closer": self.asks} if '"closer": [[' in instruction else {})}
        if self.numbered:
            self.graph["design"]["seed"] = len(self.questions)
        graph, now = copy.deepcopy(self.graph), json.loads(instruction.rpartition("\n")[2]).get("currentDesign")
        task = json.loads(instruction.rpartition("\n")[2])
        if task.get("stills") and not task.get("referenceChecks"):
            filmed["referenceChecks"] = self.checks or [{"type": "style", "picture": i} for i in task["stills"]]
        return {**filmed, "title": TITLE, "category": CATEGORY, "graph": graph if now is None else parts.between(now, graph),
                "beats": [{"phase": phase, "frame": f, "shows": "x"} for f in (0, 2)]}

    def sketch(self, ctx, one, *, task, **more):
        """One picture of what is wanted, for the tests of what comes after: whoever draws there draws textures."""
        self.sketched.append((one["prompt"], task))
        path = ctx.new_dir() / "sketch.png"
        path.write_bytes(png(150 + len(self.sketched)))
        return SimpleNamespace(path=path, warning=None)

    def compare(self, ctx, question, check, *, files, review):
        """Knows the versions by the shade of their pictures, as a person knows them by their looks."""
        task = json.loads(question.rpartition("\n")[2])
        self.compared.append((question, files))
        said = {name: label if isinstance(label, str) else label[0] for name, label in task["pictures"].items()}
        one, two = (seen_version(files[next(name for name in said if said[name].startswith(side))]) for side in ("ONE ", "TWO "))
        far = lambda number: self.far[min(number, len(self.far)) - 1]
        side = "same" if far(one) == far(two) else "one" if far(one) < far(two) else "two"
        won, lost = (one, two) if side == "one" else (two, one)
        aspects = {name: {"seen": "x", "nearer": side} for name in judge.ORDER}
        return SimpleNamespace(value=check({"compared": aspects, "nearer": side, "why": f"the outline of {won} is right",
                                            **({} if side == "same" else {"worse": f"the colour of {lost} is better"})}))

    def image(self, prompt, task):
        self.drawn.append((prompt, task, self.images.chosen["id"]))
        return png(100 + len(self.drawn))

    def capture(self, compiled, folder, *, layers, beats, at, films, view, closer, private, check_cancelled, log, record=None, matching=()):
        self.captures.append(compiled)
        self.requested.append(at)
        if record:
            record((Image.new("RGB", (32, 32), (number * 5,) * 3) for number in range(30)), 30, 30)
        self.named.append([layer["name"] for layer in layers])
        self.views.append(view)
        self.closer.append(closer)
        paths = {key: folder / name for key, name in (("heroPath", "stage.png"), ("motionPath", "sequence.webp"),
                                                      ("sheetPath", "moments.png"), ("anglesPath", "angles.png"))}
        moments = [{"seconds": s, "path": str(folder / f"moment-{i}.png")}
                   for i, s in enumerate(sorted({0.0, 0.17, *(round(f / schema.FPS, 2) for f in at)}))]
        pairs = [{"seconds": s, "reference": {"mean": 0.5}, "current": {"mean": 0.25}} for one in films for s, _ in one.moments]
        beside = {key: str(folder / name) if pairs else None for key, name in (
            ("comparePath", "compare.png"), ("differencePath", "differences.png"), ("closePath", "close.png"))}
        beside["alonePath"] = private("alone.png", png(77)) if pairs else None
        beside["layersPath"] = private("layers.json", json.dumps(self.layers).encode()) if pairs else None
        beside["differences"], beside["motion"] = ([{"mark": 1, "what": ["darker"]}], [{"changes": {"reference": [], "current": []}, "moves": []}]) if pairs else ([], [])
        filmed = [{"film": i, "seconds": s, "path": str(folder / f"film-{i}-{n}.png")} for i, one in enumerate(films) for n, (s, _) in enumerate(one.moments)]
        for row in [*moments, *filmed]:
            Path(row["path"]).write_bytes(png(SHADE * len(self.captures)))
        for path in [*paths.values(), *([folder / n for n in ("compare.png", "differences.png", "close.png")] if pairs else [])]:
            path.write_bytes(png(len(self.captures)))
        camera = {"eye": [0, 1.2, 4], "target": [0, 1, 0], "phases": []}
        return {**{k: str(v) for k, v in paths.items()}, "moments": moments, "pairs": pairs, "filmed": filmed, "camera": camera, "fitted": camera,
                **beside, "keyFrames": [0, 5], "peakFrame": 5, "totalFrames": 30, "blocked": self.blocked,
                "issues": copy.deepcopy(self.issues), "notes": [], "cost": {"milliseconds": 2.4, "drawCalls": 3, "pieces": 9, "volumes": 0, "lights": 1}}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def world(monkeypatch):
    fake = World()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(designing, "ask_once", fake.model)
    monkeypatch.setattr(judge, "ai", SimpleNamespace(ask=fake.compare))
    monkeypatch.setattr(ai, "media_types", lambda ctx, **_: frozenset())  # who looks at the finished film: tests/backend/workflow/test_media_review.py
    fake.images = artist(monkeypatch, lambda prompt, task: fake.image(prompt, task))
    monkeypatch.setattr(concept, "moments", lambda *_, **more: copy.deepcopy(fake.moments))
    monkeypatch.setattr(concept, "draw", fake.sketch)
    monkeypatch.setattr(review, "capture", fake.capture)
    monkeypatch.setattr(review, "moments", lambda compiled, _check: fake.stood.append(compiled) or [(0.0, png(210)), (0.17, png(211))])
    monkeypatch.setattr(gas, "obstacle", lambda names, again=False: None)
    return fake


@pytest.fixture
def scene(store, monkeypatch):
    """The effects that are open in the app window, by item id."""

    class Scene(Window):
        def place(self, graph, ident="placed", **more):
            items = self.shown("vfx")["items"]
            items[:] = [item for item in items if item["id"] != ident]
            items.append({"id": ident, "name": "Mine", "category": CATEGORY, "color": "#ffffff", "description": "a brief", "vfx": copy.deepcopy(graph), **more})
            return {"itemId": ident}

        def __getitem__(self, ident):
            return next(item for item in self.shown("vfx")["items"] if item["id"] == ident)

    scene, submit = Scene({"items": []}), store.submit

    def answered(ident, command, **paid):
        submit(ident, command, **paid)
        if job := store.claim("window"):
            store.ack(ident, "window", job["lease"], scene(job["command"], ident))
        return store.job(ident)

    monkeypatch.setattr(store, "submit", answered)
    return scene


@pytest.fixture
def runtime(store, world):
    registry.load_builtin()
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


def wait(runtime, run_id, *statuses, timeout=240):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        run = runtime.records.run(run_id)
        if run["status"] in (statuses or ("completed", "failed", "cancelled")):
            return run
        time.sleep(0.03)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


def drive(runtime, run_id, decide=lambda request: {"action": "approve"}, timeout=240):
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


def after_the_drawing(runtime, run_id):
    """Says yes to what was drawn before the design, and gives the next question."""
    first = pending(runtime, run_id)
    assert first["payload"]["nodeId"] == "concept"
    runtime.resume(run_id, {"interruptId": first["interrupt_id"], "action": "approve"}, "in_app")
    end = time.monotonic() + 40
    while time.monotonic() < end:
        if found := [item for item in runtime.records.pending_interrupts(run_id) if item["interrupt_id"] != first["interrupt_id"]]:
            return found[0]
        time.sleep(0.02)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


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


def attachment(store, name):
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def film(path, shades):
    """A video of 30 frames a second in which each frame is one shade of grey."""
    import cv2
    import numpy as np

    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for shade in shades:
        video.write(np.full((48, 64, 3), shade, np.uint8))
    video.release()


def clip(store, frames=30):
    """A reference video that grows brighter."""
    film(attachment(store, "clip.mp4"), range(0, frames * 4, 4))
    return [{"path": str(attachment(store, "clip.mp4"))}]


def still(store):
    attachment(store, "still.png").write_bytes(png())
    return [{"path": str(attachment(store, "still.png"))}]


def test_bad_input_is_refused_before_anything_starts(store, world):
    good = {"prompt": "x"}
    for bad in ({}, {**good, "kind": "flame"}, {**good, "engines": ["quake"]}, {**good, "color": "blue"}, {**good, "category": "fire"},
                {**good, "change": "bigger"}, {**good, "context": {"layerId": "a"}},
                {**good, "context": {"itemId": "a"}, "name": "n"}, {**good, "context": {"itemId": "a"}, "graph": fixture()}, {**good, "graph": "no", "name": "n", "category": CATEGORY}, {**good, "graph": fixture()},
                {**good, "graph": {"version": 1, "layers": []}, "name": "n", "category": CATEGORY}, {**good, "batch": ["one", "two"]}):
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
    assert row["mediaDecision"] == digest["mediaDecision"] == "skipped" and not row["hasReferenceChecks"]
    folder = store.root / "workflow_runs" / row["runId"]
    item = json.loads((folder / row["file"]).read_text(encoding="utf-8"))
    assert item["graph"] == world.graph and item["name"] == TITLE and (folder / row["preview"] / "stage.png").is_file()
    with zipfile.ZipFile(folder / Path(row["file"]).parent / digest["packages"][0]) as files:
        assert any(n.endswith("/effect.tscn") for n in files.namelist())


def test_an_engine_whose_package_failed_does_not_cost_the_finished_ones(runtime, store, world, monkeypatch):
    from core_daemon.vfx import native

    package, asked = native.package, []

    def pack(item, target, **about):
        asked.append(target)
        if asked == ["godot", "unity"]:
            raise Problem(500, "no room for unity")
        return package(item, target, **about)

    monkeypatch.setattr(native, "package", pack)
    run, _ = drive(runtime, start(runtime, engines=["godot", "unity"]))
    assert run["status"] == "failed" and "no room for unity" in run["error"]
    runtime.recover(run["run_id"])
    run, _ = drive(runtime, run["run_id"])
    assert run["status"] == "completed" and asked == ["godot", "unity", "unity"], run["error"]
    # Where the page looks for them: next to the effect itself.
    (row,) = library.finished(store, runtime.records, None)["items"]
    folder = (store.root / "workflow_runs" / row["runId"] / row["file"]).parent
    assert run["output"]["digest"]["native"] == ["godot", "unity"]
    assert all(zipfile.is_zipfile(folder / name) for name in run["output"]["digest"]["packages"])


# -------------------------------------------------------------------------------------------------- pictures to the model
def test_references_and_the_current_view_reach_the_model(runtime, store, world):
    answers = iter([{"action": "revise", "note": "slower"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=still(store)), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    first, second = world.questions
    assert '"pictures":{"picture-1.png":"REFERENCE 1"}' in first and '"pictures":{"picture-1.png":"REFERENCE 1","picture-2.png":["CURRENT at 0 s",' in second
    assert '"change":"slower"' in second and '"currentDesign"' in second and '"change"' not in first
    assert all(world.files)


def test_a_reference_video_becomes_moments_with_their_time(store, world):
    import numpy as np

    ready = vfx.prepare(store, {"prompt": "x", "attachments": clip(store, 60)})
    pictures = ready["pictures"]
    assert vfx.prepare(store, ready)["pictures"] == pictures  # the same run once more
    times = [p["seconds"] for p in pictures]
    assert len(times) == 16 and times[0] == 0 and times[-1] == 1.97 and times == sorted(times)
    shades = [np.asarray(Image.open(p["path"]).convert("L")).mean() for p in pictures]
    assert shades == sorted(shades) and shades[-1] - shades[0] > 150


def test_a_short_flash_in_a_reference_video_is_not_missed(tmp_path):
    import numpy as np

    from core_daemon.references import video_frames

    def levels(bright):
        film(tmp_path / "film.mp4", (230 if i in bright else 20 for i in range(300)))
        return {seconds: np.asarray(image.convert("L")).mean() for seconds, image in video_frames(tmp_path / "film.mp4")}

    # Sixteen even moments of ten seconds are 20 frames apart.
    flash = levels(range(131, 134))
    assert len(flash) == 16 and any(level > 150 for level in flash.values()) and min(flash) == 0 and max(flash) == 9.97
    dark = levels(())
    assert len(dark) == 16 and max(b - a for a, b in zip(sorted(dark), sorted(dark)[1:])) < 0.75


def test_a_reference_video_is_shown_beside_the_same_moments(runtime, store, world):
    seen, answers = [], iter([{"action": "revise", "note": "slower"}, {"action": "approve"}])

    def decide(request):
        seen.append({item["id"] for item in request["items"]})
        return next(answers)

    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store, 60)), decide)
    assert run["status"] == "completed", run["error"]
    assert all("compare" in items for items in seen)
    first, second = world.questions
    assert "REFERENCE at 0 s" in first and "above REFERENCE, below CURRENT" in second and "REFERENCE at" not in second
    assert set(world.files[0]) == {"picture-1.png", "picture-2.png", "close-1.png", "close-2.png", "close-3.png"}  # the stretches and what happens between them
    assert set(world.files[1]) == {"compare.png", "differences.png", "close.png", "alone.png"} and '"morePictures":{"compare.png":' in second
    # How the video was filmed is asked for once and holds for every later look.
    asks, known = '"view": {"part"', '"view":{"part":[0,0,1,1],"down":30,"width":8,"aim":1,"quiet":0}'
    assert asks in first and known not in first and asks not in second and known in second and world.views == [FILMED] * 2
    # The first design gets the moments of the video in numbers, a revision those of the current state as well.
    assert '"measured":[{"seconds":0' in first and '"current":{' not in first
    assert '{"seconds":0.0,"reference":{"mean":0.5},"current":{"mean":0.25}}' in second.replace('"seconds":0,', '"seconds":0.0,')
    preview = state_of(runtime, run["run_id"])["preview"]
    assert len(preview["pairs"]) == 16 and Path(preview["comparePath"]).is_file()
    detail = runtime.detail(run["run_id"])
    assert detail["inputPicture"], "the run page shows the first reference while it works"


def test_a_video_alone_says_what_to_make(runtime, store, world):
    run_id = runtime.start("vfx.standard", {"prompt": "", "attachments": clip(store)}, policy={"mode": "auto", "maxRework": 1})["run_id"]
    run = wait(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    assert all('"request":' not in question and "design the effect that the pictures marked REFERENCE show" in question for question in world.questions)
    world.questions.clear()
    drive(runtime, start(runtime, attachments=clip(store), policy={"mode": "auto", "maxRework": 1}))
    assert world.questions and all('"request":"a brief"' in question and "marked REFERENCE show" not in question for question in world.questions)
    for nothing in ({"prompt": ""}, {"prompt": "", "attachments": []}, {"attachments": clip(store)}, {"prompt": 3, "attachments": clip(store)}):
        with pytest.raises(Problem) as err:
            vfx.prepare(store, nothing)
        assert err.value.status == 422


def test_without_a_person_a_reference_video_is_compared_until_two_rounds_bring_nothing(runtime, store, world):
    world.issues = [{"code": "ANY", "layerId": "", "what": "measured by a check"}]
    run, asked = drive(runtime, start(runtime, attachments=clip(store)))
    assert run["status"] == "completed" and run["output"]["digest"]["passed"] and not asked
    first, second, third = world.questions
    assert vfx.steps.COMPARE in third and vfx.steps.COMPARE not in first and "measuredProblems" not in first.split("# Task")[1]
    assert vfx.steps.COMPARE in second and "above REFERENCE, below CURRENT" in second and '"measuredProblems":["measured by a check"]' in second
    assert len(world.captures) == 3 and state_of(runtime, run["run_id"])["previousMotionPath"] and '"differences":[{"mark":1' in second and '"distance"' not in second
    said = [e["payload"]["text"] for e in runtime.records.events(run["run_id"]) if e["kind"] == "log"]
    assert said.count("正在按参考和需求设计方案") == 1 and said.count("正在对照参考修改方案") == 2, "the run says that it compares"
    # Neither pictures without a time nor a limit of no rework bring a second design.
    for given in (dict(attachments=still(store)), dict(attachments=clip(store), policy={"mode": "auto", "maxRework": 0})):
        world.questions.clear()
        run, _ = drive(runtime, start(runtime, **given))
        assert run["status"] == "completed" and len(world.questions) == 1, given
    # A design that is handed over without asking for a change is not changed, whatever the video shows.
    world.questions.clear()
    run, _ = drive(runtime, start(runtime, attachments=clip(store), graph=fixture(), name="Given", category=CATEGORY))
    assert run["status"] == "completed" and not world.questions and state_of(runtime, run["run_id"])["graph"] == fixture()


def seed(runtime, run):
    """The number of the version that was delivered."""
    return state_of(runtime, run["run_id"])["graph"]["design"]["seed"]


@pytest.mark.parametrize("far, versions, kept", [
    ([40, 30, 35, 20], 4, 4), ([40, 41, 20, 21], 4, 3),  # as often as the settings allow; what lost is dropped, and the next round starts from the version that won
    ([40, 41, 42, 1], 3, 1),  # two rounds in a row bring nothing
    ([40, 40, 40, 1], 3, 3), ([40, 40, 45, 1], 3, 2), ([40, 40, 39, 39], 4, 4),  # nobody can say which one is better: the later one goes on, and it was in vain
])
def test_without_a_person_rounds_go_on_while_their_versions_win(runtime, store, world, far, versions, kept):
    world.far, world.numbered = far, True
    run, asked = drive(runtime, start(runtime, attachments=clip(store), policy={"mode": "auto", "maxRework": 3}))
    digest = run["output"]["digest"]
    assert run["status"] == "completed" and not asked, run["error"]
    state = state_of(runtime, run["run_id"])
    assert len(world.questions) == len(world.captures) == versions and seed(runtime, run) == versions
    assert state["best"]["preview"]["version"] == kept
    best, first, rows = 1, *state["looks"][:1], state["looks"][1:]
    assert first == {"version": 1} and len(rows) == versions - 1
    for number, row in enumerate(rows, 2):
        won = None if far[best - 1] == far[number - 1] else min(best, number, key=lambda one: far[one - 1])
        assert (row["version"], row["against"], row["nearer"]) == (number, best, won)
        if won:
            assert (row["why"], row["worse"]) == (f"the outline of {won} is right", f"the colour of {best + number - won} is better")
        best = won or number
    assert not any(row["decision"] == "fallback" for row in state["history"])
    if kept < versions:
        # The version that won used to replace a failed revision automatically. Its
        # evidence survives, but only an explicit fallback may restore and deliver it.
        assert not digest["passed"] and digest["draft"] and not state["delivered"]
        assert state["best"]["graph"]["design"]["seed"] == kept
    else:
        assert digest["passed"]
        assert json.loads(Path(state["delivered"]["path"]).read_text(encoding="utf-8"))["graph"]["design"]["seed"] == kept
        line, why = [text for text in digest["notices"] if f"第 {kept} 版" in text]
        assert f"做了 {versions} 版" in line and ("分不出" in why if not rows[-1]["nearer"] else f"the outline of {kept} is right" in why)
        assert {line, why} <= set(said(runtime, run["run_id"], before="至此"))


def test_a_round_after_one_that_lost_starts_from_the_better_version_and_knows_why(runtime, store, world):
    world.far, world.numbered = [40, 45, 30, 20], True
    run, _ = drive(runtime, start(runtime, attachments=clip(store), policy={"mode": "auto", "maxRework": 3}))
    assert run["status"] == "completed" and seed(runtime, run) == 4, run["error"]
    first, second, third, fourth = (json.loads(question.rpartition("\n")[2]) for question in world.questions)
    assert "lost" not in first and "lost" not in second and "lost" not in fourth, "a better version makes a new start"
    assert second["currentDesign"] == third["currentDesign"] and third["currentDesign"]["design"]["seed"] == 1
    assert third["lost"] == [{"change": {"design": {"seed": 2}}, "why": "the outline of 1 is right", "better": "the colour of 2 is better", "stands": False}]
    assert against.HELP["lost"] in world.questions[2] and against.HELP["lost"] not in world.questions[1]


def test_a_person_who_goes_on_from_a_version_that_lost_has_the_model_hear_why(runtime, store, world):
    world.far, world.numbered = [40, 45], True
    answers = iter([{"action": "review"}, {"action": "review"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store)), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    third = json.loads(world.questions[2].rpartition("\n")[2])
    assert third["currentDesign"]["design"]["seed"] == 2 and [(row["change"], row["stands"]) for row in third["lost"]] == [({"design": {"seed": 2}}, True)]


def test_two_versions_are_compared_by_their_pictures_beside_the_reference(runtime, store, world):
    """Twice, with the two exchanged, and by nothing but what is to be seen and what was asked for."""
    world.far, world.numbered = [40, 30], True
    answers = iter([{"action": "review"}, {"action": "approve"}])
    run, asked = drive(runtime, start(runtime, "key", attachments=clip(store)), lambda request: next(answers))
    assert run["status"] == "completed" and len(world.compared) == 2, run["error"]
    seconds, order = [row["seconds"] for row in state_of(runtime, run["run_id"])["pictures"]], []
    for question, files in world.compared:
        task = json.loads(question.rpartition("\n")[2])
        assert set(task) == {"request", "pictures"} and task["request"] == "a brief" and set(task["pictures"]) == set(files)
        shown = {side: [(name, one) for name, label in task["pictures"].items() for one in ([label] if isinstance(label, str) else label) if one.startswith(side)]
                 for side in ("REFERENCE", "ONE", "TWO")}
        assert all([label for _, label in rows] == [f"{side} at {second:g} s" for second in seconds] for side, rows in shown.items())
        order.append([{seen_version(files[name]) for name, _ in shown[side]} for side in ("ONE", "TWO")])
        assert "version 1" not in question and "version 2" not in question
    assert sorted(order, key=str) == [[{1}, {2}], [{2}, {1}]]
    assert "第 2 版比第 1 版更像参考：the outline of 2 is right" in asked[1]["summary"] and "第 1 版也有更好的地方：the colour of 1 is better" in asked[1]["summary"]
    assert "版" not in asked[0]["summary"] and any(text.startswith("第 2 版比第 1 版更像参考") for text in said(runtime, run["run_id"], before="至此"))


def test_with_words_alone_the_versions_are_held_against_the_drawing_and_all_that_was_asked_for(runtime, world):
    world.far, world.numbered = [40, 30, 35], True
    answers = iter([{"action": "approve"}, {"action": "revise", "note": "and red"}, {"action": "revise", "note": "slower"}, {"action": "fallback"}, {"action": "approve"}])
    run, asked = drive(runtime, start(runtime, "key"), lambda request: next(answers))
    assert run["status"] == "completed" and seed(runtime, run) == 2 and len(world.compared) == 4, run["error"]
    tasks = [json.loads(question.rpartition("\n")[2]) for question, _ in world.compared]
    assert all("REFERENCE" in question for question, _ in world.compared), "the picture that was drawn before the design"
    assert all("and red" in task["request"] and "a brief" in task["request"] for task in tasks) and ["slower" in task["request"] for task in tasks] == [False, False, True, True]
    assert all([label[0] for label in task["pictures"].values() if label[0].startswith(("ONE", "TWO"))] == ["ONE at 0 s", "TWO at 0 s"] for task in tasks)
    assert "第 2 版比第 1 版更像参考" in asked[2]["summary"] and "第 2 版比第 3 版更像参考" in asked[3]["summary"]
    assert [option["label"] for option in asked[3]["options"] if option["action"] == "fallback"] == ["回到第 2 版"]


def test_notes_on_the_film_take_the_actual_frames_to_the_designer_and_back_to_the_next_review(runtime, world):
    notes = [{"frame": 23, "note": "keep the two shapes apart"}, {"frame": 0, "note": "no delay, not at 0.5 s"}]
    answers = iter([{"action": "approve"}, {"action": "revise", "formValues": {"frameNotes": notes}}, {"action": "approve"}])
    run, asked = drive(runtime, start(runtime, "key"), lambda request: next(answers))
    assert run["status"] == "completed", run["error"]
    first, second = [question["data"] for question in asked[1:]]
    assert first["clip"]["count"] == first["clip"]["fps"] == 30 and first["previousClip"] is None
    assert second["previousClip"] == first["clip"] and second["clip"]["src"] != first["clip"]["src"]
    assert not Path(first["clip"]["src"]).is_absolute() and second["frameNotes"] == notes
    change = json.loads(world.questions[-1].splitlines()[-1])
    assert change["frameNotes"] == notes and "F23" in change["change"] and "no delay" in change["change"]
    assert any(isinstance(labels, list) and labels == ["CURRENT F0 at 0 s (frameNotes)", "CURRENT F23 at 0.766667 s (frameNotes)"]
               for labels in change["pictures"].values())
    assert world.requested[-1] == [0, 3, 23]


@pytest.mark.parametrize("notes", [[{"frame": f, "note": "change"}] for f in [-1, 30, True, 0.25, "2"]] +
                         [[{"frame": 8, "note": " "}], [{"note": "?"}], [{"frame": 4, "note": "x", "time": 1}], "x"])
def test_invalid_frame_notes_do_not_turn_into_an_unmarked_revision(notes):
    from core_daemon.workflow.vfx_steps.steps import validate_confirm
    state = {"preview": {"screenPath": "review.webm", "totalFrames": 30}}
    with pytest.raises(Problem, match=".+"):
        validate_confirm({"action": "revise", "note": "a separate request", "formValues": {"frameNotes": notes}}, state)


@pytest.mark.parametrize("damage", ["unchanged", "removed", "altered"])
def test_review_recovery_reuses_only_the_same_intact_render(runtime, store, world, monkeypatch, damage):
    media_review = vfx.steps.media_review
    assess = media_review.Review.assess
    screens = []

    def interrupt(self, path, **options):
        screens.append(path.with_name("review.webm"))
        if len(screens) == 1:
            raise Problem(502, "interrupted assessment")
        return assess(self, path, **options)

    monkeypatch.setattr(media_review.Review, "assess", interrupt)
    run_id = start(runtime, attachments=still(store))
    run, _ = drive(runtime, run_id)
    assert run["status"] == "failed" and len(world.captures) == 1
    if damage == "removed":
        screens[0].unlink()
    elif damage == "altered":
        screens[0].write_bytes(b"x" * screens[0].stat().st_size)
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed", run["error"]
    assert len(screens) == 2 and (screens[1] == screens[0]) == (damage == "unchanged")
    assert len(world.captures) == (1 if damage == "unchanged" else 2)


def test_a_comparison_that_gets_no_answer_stops_the_run_and_only_that_question_is_asked_again(runtime, store, world, monkeypatch):
    ask, broken = world.compare, []

    def fails(ctx, question, check, **options):
        first = json.loads(question.rpartition("\n")[2])["pictures"]
        if not broken and seen_version(options["files"][next(name for name, label in first.items() if label[0].startswith("ONE "))]) == 1:
            broken.append(question)
            raise Problem(503, "nobody answers")
        return ask(ctx, question, check, **options)

    monkeypatch.setattr(judge, "ai", SimpleNamespace(ask=fails))
    monkeypatch.setattr("core_daemon.workflow.runtime.const", lambda name: {"again.effect_look": 1}.get(name) or const(name))
    run_id = start(runtime, attachments=clip(store))
    run, _ = drive(runtime, run_id)
    assert run["status"] == "failed" and "nobody answers" in run["error"] and len(state_of(runtime, run_id)["looks"]) == 1
    assert len(world.captures) == 2
    monkeypatch.setattr(review, "capture", lambda *a, **kw: pytest.fail("the same version was rendered twice"))
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.compared) == 2 and len(state_of(runtime, run_id)["looks"]) == 2, run["error"]


def test_a_version_that_keeps_to_the_checks_is_not_left_for_one_that_does_not(runtime, store, world, monkeypatch):
    judged(world, monkeypatch, 0.5, 0.05)
    world.checks, world.far, world.numbered = [match()], [30, 40], True
    run, _ = drive(runtime, start(runtime, attachments=still(store)))
    state = state_of(runtime, run["run_id"])
    assert run["status"] == "completed" and state["best"]["preview"]["version"] == 1 and state["preview"]["version"] == 2, run["error"]
    assert run["output"]["digest"]["passed"] and seed(runtime, run) == 2


def sieve(world, monkeypatch, *keeps):
    """The effect is held against a still as well, and `keeps` are the colours, sizes and layers of each round that do not go beyond its limits.
    Returns what was asked."""
    asked, rounds = [], iter(keeps)
    judged(world, monkeypatch, 0.05)
    world.checks = [match()]

    def snapshots(old, new, checks, stills, make, *, check_cancelled, log):
        asked.append((old, new, checks, stills))
        graph, left, keep = old, [], next(rounds)
        for _, part in sift.singles(parts.between(old, new)):
            name = next(iter(part.get("design", {}))) if "design" in part else part["layers"][0]["id"]
            if name in keep:
                graph, _ = parts.put(part, graph)
            else:
                left.append({"change": part, "farther": 3.5})
        make(graph)
        return sift.Sifted(graph, len(left) + len(keep), left)

    monkeypatch.setattr(sift, "snapshots", snapshots)
    return asked


def both(store):
    """A still, by number the first picture, and a video."""
    return [*still(store), *clip(store)]


def test_of_a_comparison_the_parts_that_keep_to_the_checks_stay_and_the_next_round_knows_the_others(runtime, store, world, monkeypatch):
    asked = sieve(world, monkeypatch, {"seed"}, {"seed"}, {"seed"})
    world.far, world.numbered = [40, 30, 35, 36], True
    first, name = fixture(), fixture()["layers"][0]["id"]
    ask, colours = world.model, iter(("#111111", "#222222", "#333333", "#444444"))

    def model(ctx, instruction, **options):
        world.graph["design"]["color"] = next(colours)
        world.graph["layers"][0] = {**first["layers"][0], "name": f"round {len(world.questions) + 1}"}
        return ask(ctx, instruction, **options)

    monkeypatch.setattr(designing, "ask_once", model)
    run, _ = drive(runtime, start(runtime, attachments=both(store), policy={"mode": "auto", "maxRework": 3}))
    assert run["status"] == "completed" and len(world.captures) == 4, run["error"]
    state = state_of(runtime, run["run_id"])
    assert not state["delivered"] and state["draft"] and state["graph"]["design"]["seed"] == 4
    made = state["best"]["graph"]
    assert (made["design"]["seed"], made["design"]["color"], made["layers"][0]["name"]) == (2, "#111111", "round 1")
    assert [(old["design"]["seed"], new["design"]["seed"]) for old, new, _, _ in asked] == [(1, 2), (2, 3), (3, 4)]
    assert all(checks == [match()] and list(stills) == [1] for *_, checks, stills in asked)
    told = [json.loads(question.rpartition("\n")[2]) for question in world.questions]
    taken = lambda row: {key: row[key] for key in ("why", "better", "stands")}
    beyond = {"why": "it went farther beyond the limits of `referenceChecks`", "better": None, "stands": False}
    assert "lost" not in told[0] and "lost" not in told[1] and told[2]["currentDesign"]["design"]["color"] == "#111111"
    colour, layer = told[2]["lost"]
    assert colour == {"change": {"design": {"color": "#222222"}}, **beyond} and [row["id"] for row in layer["change"]["layers"]] == [name] and taken(layer) == beyond
    # The third round did not win: what was taken out of it, and what was in it and still is.
    assert told[3]["lost"][:2] == told[2]["lost"] and told[3]["lost"][2]["change"] == {"design": {"color": "#333333"}} and len(told[3]["lost"]) == 5
    assert told[3]["lost"][4] == {"change": {"design": {"seed": 3}}, "why": "the outline of 2 is right", "better": "the colour of 3 is better", "stands": True}
    assert any("改了 3 处" in text and "2 处" in text for text in said(runtime, run["run_id"], before="至此"))


def test_what_a_person_asks_for_is_done_whatever_the_video_shows(runtime, store, world, monkeypatch):
    asked = sieve(world, monkeypatch, ())
    world.numbered, world.far = True, [40, 60, 70]
    answers = iter([{"action": "revise", "note": "larger"}, {"action": "revise", "note": "and red"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=both(store)), lambda request: next(answers))
    assert run["status"] == "completed" and seed(runtime, run) == 3 and not asked, run["error"]
    # Why a version lost that has more of what was asked for is not told: the model would turn that back.
    assert all("lost" not in json.loads(question.rpartition("\n")[2]) for question in world.questions)


def test_a_picture_a_person_sent_back_in_a_comparison_stays_whatever_the_video_shows(runtime, store, world, monkeypatch):
    asked = sieve(world, monkeypatch, ())
    world.graph, world.numbered, world.far = textured(), True, [40, 60]
    answers = iter([*[{"action": "approve"}] * 2, {"action": "review"}, {"action": "approve"},
                    {"action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}}, *[{"action": "approve"}] * 2])
    run, _ = drive(runtime, start(runtime, "every", attachments=both(store)), lambda request: next(answers))
    state = state_of(runtime, run["run_id"])
    assert run["status"] == "completed" and not asked and len(world.drawn) == 2, run["error"]
    assert state["textures"]["sign"]["prompt"].endswith("thinner") and seed(runtime, run) == 2


@pytest.mark.parametrize("far, nearest", [([40, 60, 50], 3), ([40, 60, 70], 2)])
def test_without_a_person_a_nearer_version_that_lacks_what_was_asked_for_does_not_count(runtime, store, world, far, nearest):
    """Somebody looks at the designs only: the words said there hold, and the rounds after them are held against each other."""
    world.numbered, world.far = True, far
    answers = iter([{"action": "approve"}, {"action": "revise", "note": "and red"}])
    run, _ = drive(runtime, start(runtime, policy={"mode": "custom", "stops": {"design": True}, "maxRework": 2}, attachments=clip(store)), lambda request: next(answers, {"action": "approve"}))
    state = state_of(runtime, run["run_id"])
    assert run["status"] == "completed" and len(world.captures) == 3, run["error"]
    # The first version is nearer than all others in both cases and has not what was asked for. The last one is delivered when it is the
    # nearest of those that have it; otherwise it stays a draft, for only a person goes back.
    digest = run["output"]["digest"]
    assert state["best"]["preview"]["version"] == nearest and state["preview"]["version"] == 3 and digest["passed"] == bool(state["delivered"]) == (nearest == 3)
    assert any("留下第 3 版" in said for said in digest["notices"]) == digest["passed"]
    # A round that compares hears it too: it would turn it back, as the video shows something else.
    tasks = [json.loads(question.splitlines()[-1]) for question in world.questions]
    assert tasks[2]["change"] == "and red" and "change" not in tasks[0] and "and red" not in tasks[1]["change"]
    assert all(task["change"].startswith(vfx.steps.COMPARE) and "and red" in task["change"] for task in tasks[3:])


def test_what_was_asked_for_goes_with_the_version_a_person_leaves(runtime, store, world):
    world.far = [40, 60, 30]
    answers = iter([{"action": "revise", "note": "and red"}, {"action": "fallback"}, {"action": "review"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store)), lambda request: next(answers))
    assert run["status"] == "completed" and len(world.captures) == 3, run["error"]
    assert "and red" in world.questions[1] and "and red" not in world.questions[2]


def test_a_preview_that_broke_does_not_look_through_the_parts_again(runtime, store, world, monkeypatch):
    asked = sieve(world, monkeypatch, {"seed"})
    film_ = review.capture
    world.numbered = True

    def breaks(*given, **options):
        if len(asked) == 1 and not broken:
            broken.append(1)
            raise Problem(503, "the browser is gone")
        return film_(*given, **options)

    broken: list[int] = []
    monkeypatch.setattr(review, "capture", breaks)
    monkeypatch.setattr("core_daemon.workflow.runtime.const", lambda name: {"again.effect_look": 1}.get(name) or const(name))
    run_id = start(runtime, attachments=both(store))
    run, _ = drive(runtime, run_id)
    if run["status"] == "failed":
        runtime.recover(run_id)
        run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and broken and len(asked) == 1 and seed(runtime, run) == 2, run["error"]


def test_a_texture_goes_with_the_part_it_was_drawn_for(runtime, store, world, monkeypatch):
    world.graph = textured()
    ident = next(row["id"] for row in world.graph["layers"] if ((row.get("look") or {}).get("mask") or {}).get("type") == "image")
    ask = world.model

    def model(ctx, instruction, **options):
        if world.questions:
            world.graph["textures"] = {"other": {"prompt": "a star"}}
            next(row for row in world.graph["layers"] if row["id"] == ident)["look"]["mask"]["texture"] = "other"
        return ask(ctx, instruction, **options)

    kept = []
    judged(world, monkeypatch, 0.05)
    world.checks = [match()]

    def snapshots(old, new, *given, **options):
        kept.append((set(old["textures"]), set(new["textures"]), old["textures"]["sign"]["url"]))
        return sift.Sifted(old, 1, [{"change": {"textures": new["textures"]}, "farther": 1.0}])

    monkeypatch.setattr(designing, "ask_once", model)
    monkeypatch.setattr(sift, "snapshots", snapshots)
    monkeypatch.setattr("core_daemon.workflow.runtime.const", lambda name: {"again.effect_look": 1}.get(name) or const(name))
    run, _ = drive(runtime, start(runtime, attachments=both(store)))
    state = state_of(runtime, run["run_id"])
    assert run["status"] == "completed" and len(world.drawn) == 2 and kept[0][:2] == ({"sign"}, {"other"}), run["error"]
    assert set(state["textures"]) == set(state["graph"]["textures"]) == {"sign"} and "url" not in state["graph"]["textures"]["sign"]
    assert json.loads(Path(state["delivered"]["path"]).read_text(encoding="utf-8"))["graph"]["textures"]["sign"]["url"] == kept[0][2]
    assert "base64" not in Path(state["lost"]).read_text(encoding="utf-8"), "the pictures of what was taken back say nothing to a model"


RED, BLUE, GREEN = (220, 20, 20), (20, 20, 220), (20, 200, 20)


def halves(store, name="halves.mp4"):
    """A video whose first half second is red on the left and blue on the right, and green after that."""
    import cv2
    import numpy as np

    video = cv2.VideoWriter(str(attachment(store, name)), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for number in range(30):
        frame = np.full((180, 320, 3), GREEN[::-1], np.uint8)
        if number < 15:
            frame[:, :160], frame[:, 160:] = RED[::-1], BLUE[::-1]
        video.write(frame)
    video.release()
    return [{"path": str(attachment(store, name))}]


def colour(data):
    """Size and mean colour of a picture."""
    with Image.open(io.BytesIO(data)) as image:
        return image.size, image.convert("RGB").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))


def is_(data, wanted):
    return max(abs(a - b) for a, b in zip(colour(data)[1], wanted)) < 25


def after(*places, prompts=("the ring", "the other ring")):
    """A design with one texture for every place of a reference; None leaves the place out."""
    graph = textured()
    layer = next(row for row in graph["layers"] if (row.get("look") or {}).get("mask", {}).get("type") == "image")
    graph["textures"] = {}
    for number, (place, prompt) in enumerate(zip(places, prompts)):
        graph["layers"].append({**copy.deepcopy(layer), "id": f"copy_{number}"})
        graph["layers"][-1]["look"]["mask"]["texture"] = f"ring_{number}"
        graph["textures"][f"ring_{number}"] = {"prompt": prompt, **({"reference": copy.deepcopy(place)} if place else {})}
    layer["look"]["mask"]["texture"] = "ring_0"
    return graph


LEFT = {"seconds": 0.2, "across": [-0.45, -0.05], "up": [-0.2, 0.2], "flat": False}
RIGHT = {**LEFT, "across": [0.05, 0.45]}


def test_a_texture_is_painted_after_the_place_of_the_video_the_design_names(runtime, store, world):
    world.graph = after(LEFT, RIGHT)
    run_id = start(runtime, "every", attachments=halves(store))
    asked = pending(runtime, run_id)
    assert asked["payload"]["title"] == "特效方案" and not world.drawn
    runtime.resume(run_id, {"interruptId": asked["interrupt_id"], "action": "approve"}, "in_app")
    asked = pending(runtime, run_id)
    shown = {prompt.split('"brief": "')[1].split('"')[0]: given for prompt, given in world.images.shown}
    assert {name: len(given) for name, given in shown.items()} == {"the ring": 1, "the other ring": 1}
    assert is_(shown["the ring"][0], RED) and is_(shown["the other ring"][0], BLUE), "each has its own place"
    assert all(side in (128, 129) for side in colour(shown["the ring"][0])[0]), "in the size of the video"
    assert all(f"Picture 1 is {vfx_textures.PLACE}." in prompt and "Picture 2" not in prompt for prompt, _ in world.images.shown)
    # The person sees the place beside what was painted after it.
    folder = store.root / "workflow_runs" / run_id
    assert all(is_((folder / row["referenceUrl"]).read_bytes(), wanted) and (folder / row["imageUrl"]).is_file()
               for row, wanted in zip(asked["payload"]["items"], (RED, BLUE))), asked["payload"]["items"]
    runtime.resume(run_id, {"interruptId": asked["interrupt_id"], "action": "approve"}, "in_app")
    run, _ = drive(runtime, run_id)
    state = state_of(runtime, run_id)
    assert run["status"] == "completed" and state["graph"]["textures"]["ring_0"]["reference"] == LEFT, run["error"]
    delivered = json.loads(Path(state["delivered"]["path"]).read_text(encoding="utf-8"))["graph"]["textures"]
    assert all(set(entry) == {"prompt", "textureId", "url"} for entry in delivered.values()), "the references stay with the run"


def test_a_place_on_the_ground_is_straightened_with_the_camera_the_design_gives_with_it(runtime, store, world):
    world.graph = after({**LEFT, "up": [-0.25, 0.0], "flat": True})
    run, _ = drive(runtime, start(runtime, attachments=halves(store)))
    (made,) = state_of(runtime, run["run_id"])["textures"].values()
    (_, (place,)), = world.images.shown
    wide, high = colour(place)[0]
    assert run["status"] == "completed" and high > 1.5 * 0.25 * 320, "seen from above it is deeper than on the slanted ground"
    assert Path(made["cutout"]).read_bytes() == place
    # A design handed in without a word on the camera cannot ask for it.
    given = {"prompt": "x", "name": "n", "category": CATEGORY, "attachments": halves(store)}
    with pytest.raises(Problem, match="textures.ring_0.reference.flat"):
        vfx.prepare(store, {**given, "graph": world.graph})
    assert vfx.prepare(store, {**given, "graph": after(LEFT)})["graph"]["textures"]["ring_0"]["reference"] == LEFT


def test_a_changed_place_is_painted_anew_and_what_did_not_change_keeps_its_picture(runtime, store, world):
    world.graph = after(LEFT, RIGHT)
    changes, seen = iter([{"seconds": 0.8}, {}]), []

    def decide(request):
        if request["nodeId"] != "confirm":
            return {"action": "approve"}
        seen.append(state_of(runtime, request["runId"])["textures"])
        if (change := next(changes, None)) is None:
            return {"action": "approve"}
        world.graph["textures"]["ring_0"]["reference"].update(change)
        return {"action": "revise", "note": "closer"}

    run, _ = drive(runtime, start(runtime, "key", attachments=halves(store)), decide)
    first, second, third = seen
    assert run["status"] == "completed" and len(world.drawn) == 3 and second == third, run["error"]
    assert first["ring_1"] == second["ring_1"] and first["ring_0"]["textureId"] != second["ring_0"]["textureId"]
    asked, (place, so_far) = world.images.shown[2]
    assert is_(place, GREEN) and "the ring" in asked
    with Image.open(first["ring_0"]["path"]) as before, Image.open(io.BytesIO(so_far)) as shown:
        assert shown.convert("L").tobytes() == before.convert("L").tobytes()
    assert f"Picture 2 is {vfx_textures.SO_FAR}." in asked


def test_whoever_paints_a_rejected_texture_again_sees_it(runtime, store, world):
    world.graph = after(LEFT, None)
    answers = iter([{"action": "approve"}, {"action": "revise", "itemDecisions": {"ring_0": {"accept": False, "note": "thinner"}, "ring_1": {"accept": True}}}])
    run, asked = drive(runtime, start(runtime, "every", attachments=halves(store)), lambda request: next(answers, {"action": "approve"}))
    assert run["status"] == "completed" and len(world.drawn) == 3, run["error"]
    again, (place, so_far) = world.images.shown[2]
    assert is_(place, RED) and [place] in [given for _, given in world.images.shown[:2]]
    first = next(row for row in asked if row["title"] == "特效贴图")["items"][0]
    with Image.open(store.root / "workflow_runs" / run["run_id"] / first["imageUrl"]) as before, Image.open(io.BytesIO(so_far)) as shown:
        assert shown.convert("L").tobytes() == before.convert("L").tobytes()
    assert all(said in again for said in ("the ring thinner", f"Picture 1 is {vfx_textures.PLACE}.", f"Picture 2 is {vfx_textures.SO_FAR}."))


def test_a_texture_without_a_place_is_painted_with_all_references_in_view(runtime, store, world):
    world.graph = textured()
    drive(runtime, start(runtime))
    (words, (one,)), = world.images.shown
    assert colour(one) == colour(png(151)) and f"Picture 1 is {vfx_textures.DRAWN.format(at=0.1)}." in words, "what was drawn before the design"
    drive(runtime, start(runtime, attachments=still(store)))
    words, (one,) = world.images.shown[1]
    assert colour(one) == ((64, 64), (200,) * 3) and f"Picture 1 is {vfx_textures.GIVEN}." in words
    run, _ = drive(runtime, start(runtime, attachments=[*still(store), *halves(store)]))
    words, (picture, *moments) = world.images.shown[2]
    assert run["status"] == "completed" and colour(picture) == ((64, 64), (200,) * 3), run["error"]
    assert all(f"Picture {n} is {what}." in words for n, what in enumerate((vfx_textures.GIVEN, *[vfx_textures.MOMENTS] * len(moments)), 1))
    seen = []
    for sheet in moments:
        with Image.open(io.BytesIO(sheet)) as image:
            seen += [one for _, one in image.convert("RGB").getcolors(1 << 24)]
    assert all(any(max(abs(a - b) for a, b in zip(one, wanted)) < 25 for one in seen) for wanted in (RED, BLUE, GREEN)), "all of the video"


def test_a_painter_that_takes_no_pictures_stops_the_run_and_paints_nothing_from_words(runtime, store, world, monkeypatch):
    from core_daemon.ai import image_channels

    called = []
    tool = image_channels.read(SimpleNamespace(name="draw", inputSchema={"properties": {"prompt": {"type": "string"}}}))

    def request(ctx, protocol, address, key, model, prompt, *, size, references=(), **more):
        called.append(image_channels._arguments(tool, image_channels.ToolInputs(), prompt, size, references))
        return image_channels.Drawn(png(), model)

    monkeypatch.setattr(pictures, "from_channel", FROM_CHANNEL)
    monkeypatch.setattr(image_channels, "request", request)
    world.images.chosen, world.graph = {**MINE, "protocol": "mcp_image"}, after(LEFT)
    run, _ = drive(runtime, start(runtime, attachments=halves(store)))
    assert run["status"] == "failed" and "不收参考图" in run["error"] and not called
    world.graph = textured()
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "failed" and "不收参考图" in run["error"] and not called, "nor without what was drawn before the design"


@pytest.mark.parametrize("rounds", [1, 4])
def test_how_many_rounds_there_are_without_a_person_is_a_setting(runtime, store, world, tmp_path, rounds):
    world.far = [40, 30, 20, 10, 5, 1]
    with changed_limits(tmp_path, again__effect_look=rounds, again__rework=2):  # the second one is of the other workshops
        run, _ = drive(runtime, start(runtime, attachments=clip(store)))
    assert run["status"] == "completed" and len(world.captures) == rounds + 1


def shown_graph(runtime, request):
    data = request["data"]
    assert "graph" not in data
    return json.loads((runtime.tree_dir(request["runId"]) / data["file"]).read_text(encoding="utf-8"))["graph"]


def test_a_person_can_go_back_to_the_version_that_won_when_the_last_one_lost(runtime, store, world):
    world.far, world.numbered = [40, 45], True
    seen, answers = [], iter([{"action": "review"}, {"action": "fallback"}, {"action": "approve"}])

    def decide(request):
        seen.append((request["summary"], {option["action"]: option["label"] for option in request["options"]}, shown_graph(runtime, request)["design"]["seed"]))
        return next(answers)

    run_id = start(runtime, "key", attachments=clip(store))
    item = pending(runtime, run_id)  # the first version: nothing is nearer
    with pytest.raises(Problem) as err:
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "fallback"}, "in_app")
    assert err.value.status == 422 and pending(runtime, run_id)["interrupt_id"] == item["interrupt_id"]
    run, _ = drive(runtime, run_id, decide)
    assert run["status"] == "completed" and len(world.captures) == 2 and seed(runtime, run) == 1, run["error"]
    first, worse, back = seen
    assert "fallback" not in first[1] and "第 1 版比第 2 版更像参考：the outline of 1 is right" in worse[0] and worse[1]["fallback"] == "回到第 1 版"
    assert back[2] == 1 and "fallback" not in back[1] and "第 2 版" not in back[0]
    assert "回到第 1 版" in said(runtime, run["run_id"], before="至此")


def test_going_back_brings_the_pictures_of_that_version_along(runtime, store, world, monkeypatch):
    """The second version is drawn anew and farther away: the first comes back with its own texture."""
    world.graph, world.far = textured("a crack"), [40, 45]
    model = world.model

    def changed(ctx, instruction, **options):
        if world.questions:
            world.graph = textured("a star")
        return model(ctx, instruction, **options)

    monkeypatch.setattr(designing, "ask_once", changed)
    answers = iter([{"action": "review"}, {"action": "fallback"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store)), lambda request: next(answers))
    state = state_of(runtime, run["run_id"])
    assert run["status"] == "completed" and state["preview"]["version"] == 1 and len(world.drawn) == 2, run["error"]
    (made,) = state["textures"].values()
    assert made["prompt"] == "a crack" and Path(made["path"]).is_file()


def test_the_reference_video_stays_with_its_runs_and_goes_with_the_last_one(runtime, store, world):
    from core_daemon.references import workshop_pictures

    first, second = (drive(runtime, start(runtime, attachments=clip(store)))[0]["run_id"] for _ in range(2))
    (film,) = {row["film"] for run_id in (first, second) for row in state_of(runtime, run_id)["pictures"]}
    assert Path(film).read_bytes() == attachment(store, "clip.mp4").read_bytes()
    runtime.delete(first)
    assert Path(film).is_file(), "the other run still needs it"
    runtime.delete(second)
    assert not Path(film).exists()
    # Only the effect workflow looks at the video again.
    assert all("film" not in row for row in workshop_pictures(store, clip(store))) and not list(Path(film).parent.iterdir())


def test_what_the_model_wants_to_see_closely_is_filmed_in_the_next_look(runtime, store, world):
    world.asks = [[0.2, 0.4]]
    run, _ = drive(runtime, start(runtime, attachments=clip(store)))
    assert run["status"] == "completed" and world.closer == [[[0.2, 0.4]]] * 3 and all('"closer": [[' in question for question in world.questions)
    world.questions.clear()
    drive(runtime, start(runtime, attachments=still(store)))
    assert all('"closer"' not in question for question in world.questions)


def test_a_person_asks_for_another_comparison_without_writing_anything(runtime, store, world):
    seen, answers = [], iter([{"action": "review"}, {"action": "approve"}])

    def decide(request):
        seen.append([option["action"] for option in request["options"]])
        return next(answers)

    run, _ = drive(runtime, start(runtime, "key", attachments=clip(store)), decide)
    assert run["status"] == "completed" and seen[0].count("review") == 1 and vfx.steps.COMPARE in world.questions[1] and len(world.questions) == 2
    # Without a video there is nothing to compare: it is not offered, and refused when it is sent all the same.
    run_id = start(runtime, "key")
    item = after_the_drawing(runtime, run_id)
    assert "review" not in {option["action"] for option in item["payload"]["options"]}
    with pytest.raises(Problem) as err:
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "review"}, "in_app")
    assert err.value.status == 422 and pending(runtime, run_id)["interrupt_id"] == item["interrupt_id"]


def test_without_an_image_channel_the_design_is_the_same_and_waits_for_its_textures(runtime, store, world, monkeypatch):
    drive(runtime, start(runtime, attachments=still(store)))
    world.images.chosen = None
    run, _ = drive(runtime, start(runtime, attachments=still(store)))
    assert run["status"] == "completed" and not run["output"]["digest"]["notices"], "nothing in it has to be drawn"
    world.graph = textured()
    run_id = start(runtime, attachments=still(store))
    run = wait(runtime, run_id)
    assert run["status"] == "failed" and "生图渠道" in run["error"] and not world.drawn
    assert len(set(world.questions)) == 1, "the model is asked the same with and without a channel"
    kept = state_of(runtime, run_id)
    assert kept["graph"]["textures"] == {"sign": {"prompt": "a crack"}}
    assert "生图渠道" in said(runtime, run_id, before="方案来自")[-1], "the last line in sight while the model works"
    asked = pending(runtime, start(runtime, "every", attachments=still(store)))
    assert "生图渠道" in asked["payload"]["summary"]
    world.images.chosen = MINE
    monkeypatch.setattr(designing, "ask_once", lambda *a, **k: pytest.fail("the design is there already"))
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.drawn) == 1, run["error"]
    assert "生图渠道" not in str(run["output"]["digest"]["notices"]), "what was put right is not reported any more"


def test_finished_pictures_stay_when_another_channel_goes_on(runtime, store, world, monkeypatch, simulated):
    world.graph, asked, world.images.chosen = signs(3), [], None

    def image(prompt, task):
        asked.append((world.images.chosen["id"], prompt.split("sign number ")[1][0]))
        if len(asked) == 3:
            raise Problem(502, "no answer")
        return png()

    world.image = image
    run_id = start(runtime, attachments=still(store))
    assert wait(runtime, run_id)["status"] == "failed" and not asked
    for channel in (MINE, FLOW):
        world.images.chosen = channel
        runtime.recover(run_id)
        run, questions = drive(runtime, run_id)
    assert run["status"] == "completed" and [channel for channel, _ in asked] == ["mine"] * 3 + ["google_flow"], asked
    assert asked[3][1] == asked[2][1] and len({sign for _, sign in asked}) == 3, "only the missing one was asked for again"
    assert not questions


def test_an_existing_design_is_checked_and_added_as_it_is(runtime, world):
    given = dict(graph=fixture("shield"), name="Mine", category=CATEGORY)
    run, _ = drive(runtime, start(runtime, **given))
    assert run["status"] == "completed" and not world.questions
    assert state_of(runtime, run["run_id"])["graph"] == given["graph"]


# ------------------------------------------------------------------------------------------------------------ a change
def test_the_marked_effect_is_changed_where_it_stands(runtime, store, world, scene):
    """The mark decides that it is a change, whatever the words say."""
    words = "a new effect, leave Mine alone"
    world.graph, context = fixture("weather"), scene.place(fixture("shield"))
    scene.place(fixture("shield"), "other")
    other = copy.deepcopy(scene["other"])
    run, asked = drive(runtime, start(runtime, prompt=words, context=context))
    digest = run["output"]["digest"]
    assert run["status"] == "completed" and not asked, run["error"]
    # Its design was the one to change, and the words were the change; the scene got the answer in one step.
    task = json.loads(world.questions[0].splitlines()[-1])
    assert (task["change"], task["request"]) == (words, "a brief") and task["currentDesign"]["layers"] == fixture("shield")["layers"]
    assert len(scene.made_outside()) == 1 and scene["placed"]["vfx"] == world.graph and scene["other"] == other
    assert (digest["resultId"], digest["name"]) == ("placed", "Mine") and digest["passed"]
    shown = [node["id"] for node in runtime.detail(run["run_id"])["nodes"]]
    assert shown == ["open_effect", "design", "textures", "preview", "confirm", "deliver"]


def test_whoever_changes_the_marked_effect_sees_how_it_looks_now(runtime, store, world, scene, monkeypatch):
    """First as it stands in the scene, once there is a preview as it is there, and never the old one beside a new design."""
    shown, ask = [], designing.shown
    monkeypatch.setattr(designing, "shown", lambda pictures: shown.append({one.label: one.png for one in pictures}) or ask(pictures))
    world.graph, answers = fixture("weather"), iter([{"action": "revise", "note": "slower"}, {"action": "approve"}, {"action": "revise", "note": "darker"}])
    run, _ = drive(runtime, start(runtime, policy={"mode": "custom", "stops": {"design": True, "confirm": True}}, attachments=still(store),
                                  context=scene.place(fixture("lightning"))), lambda request: next(answers, {"action": "approve"}))
    assert run["status"] == "completed" and len(world.stood) == 1, run["error"]
    assert all(one.pop("REFERENCE 1") for one in shown)
    designed = [one for one in shown if "ONE at 0 s" not in one]  # the others are the two versions beside each other
    assert designed == [{"CURRENT at 0 s": png(210), "CURRENT at 0.17 s": png(211)}, {}, {"CURRENT at 0 s": png(SHADE), "CURRENT at 0.17 s": png(SHADE)}]
    assert len(shown) == len(designed) + 2


@pytest.mark.parametrize("fault", [Problem(503, "no browser is here to draw it"), None])
def test_a_marked_effect_that_cannot_be_shown_is_changed_and_the_person_hears_of_it(runtime, world, scene, monkeypatch, fault):
    def fails(*_):
        raise fault from installed_browser.BrowserMissing()

    if fault:
        monkeypatch.setattr(review, "moments", fails)
    else:
        monkeypatch.setattr(vfx.steps.planning, "to_simulate", lambda graph: ["gas"] if graph == fixture("lightning") else [])
    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, context=scene.place(fixture("lightning"))))
    why = str(fault) if fault else "它的气体还没有在这台电脑上模拟"
    assert run["status"] == "completed" and any(why in said for said in run["output"]["digest"]["notices"]), run["error"]
    assert "pictures" not in json.loads(world.questions[0].splitlines()[-1]) and not world.stood


def test_only_the_marked_layer_may_change_unless_the_model_says_why(runtime, world, scene, monkeypatch):
    before = fixture("shield")
    first, second = before["layers"][0]["id"], before["layers"][1]["id"]
    both, one = copy.deepcopy(before), copy.deepcopy(before)
    for graph, count in ((both, 2), (one, 1)):
        for layer in graph["layers"][:count]:
            layer["name"] = "changed"
    phase, answers = before["design"]["phases"][0]["id"], []
    monkeypatch.setattr(designing, "ask_once", lambda _ctx, said, **_: world.questions.append(said) or {
        "title": "Title", "category": CATEGORY, "beats": [{"phase": phase, "frame": f, "shows": "x"} for f in (0, 2)], **copy.deepcopy(answers.pop(0))})
    both, one = parts.between(before, both), parts.between(before, one)
    answers[:] = [{"graph": both}, {"graph": one}]
    run, _ = drive(runtime, start(runtime, prompt="brighter", context={**scene.place(before), "layerId": first}))
    assert run["status"] == "completed" and second in world.questions[1], run["error"]
    assert [layer["name"] for layer in scene["placed"]["vfx"]["layers"][:2]] == ["changed", before["layers"][1]["name"]]
    # With the reason it is taken, and the person reads the reason.
    answers[:] = [{"graph": both, "outside": "the second one covers it"}]
    run, _ = drive(runtime, start(runtime, prompt="brighter", context={**scene.place(before), "layerId": first}))
    assert any("the second one covers it" in said for said in run["output"]["digest"]["notices"])
    assert [layer["name"] for layer in scene["placed"]["vfx"]["layers"][:2]] == ["changed"] * 2
    run, _ = drive(runtime, start(runtime, prompt="brighter", context={**scene.place(before), "layerId": "nothing"}))
    assert run["status"] == "failed" and first in run["error"]


def test_what_had_to_change_beside_the_mark_is_said_whichever_round_did_it(runtime, store, world, scene, monkeypatch):
    before, model = fixture("shield"), world.model
    first, second = before["layers"][0]["id"], before["layers"][1]["id"]
    given = {"prompt": "wider", "attachments": clip(store)}
    world.graph = copy.deepcopy(before)

    def changed(at):
        def ask(ctx, instruction, **options):
            number = len(world.questions) + 1
            world.graph["layers"][0]["name"] = f"version {number}"
            if number == at:
                world.graph["layers"][1]["name"] = "moved"
            return {**model(ctx, instruction, **options), **({"outside": "it covers the other one"} if number == at else {})}
        return ask

    monkeypatch.setattr(designing, "ask_once", changed(1))
    answers = iter([{"action": "revise", "note": "wider still"}, {"action": "approve"}])
    run, asked = drive(runtime, start(runtime, "key", context={**scene.place(before), "layerId": first}, **given), lambda request: next(answers))
    assert all(sum("it covers the other one" in said for said in request["data"]["notes"]) == 1 for request in asked)  # before it is approved
    assert run["status"] == "completed" and scene["placed"]["vfx"]["layers"][1]["name"] == "moved", run["error"]
    assert [second in said and "it covers the other one" in said for said in run["output"]["digest"]["notices"]].count(True) == 1

    # What the checks took out again did not change.
    judged(world, monkeypatch, 0.05)
    world.checks, given["attachments"] = [match()], both(store)
    world.questions.clear()
    world.graph = copy.deepcopy(before)
    monkeypatch.setattr(designing, "ask_once", changed(2))
    monkeypatch.setattr(sift, "snapshots", lambda old, new, *_given, **_options: sift.Sifted(old, 1))
    answers = iter([{"action": "review"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", context={**scene.place(before), "layerId": first}, **given), lambda request: next(answers))
    assert run["status"] == "completed" and scene["placed"]["vfx"]["layers"][1] == before["layers"][1], run["error"]
    assert not any("it covers the other one" in said for said in run["output"]["digest"]["notices"])


def test_a_marked_layer_that_is_locked_is_not_changed_in_silence(runtime, world, scene):
    graph = fixture("shield")
    graph["layers"][0]["locked"] = True
    run, _ = drive(runtime, start(runtime, prompt="wider", context={**scene.place(graph), "layerId": graph["layers"][0]["id"]}))
    assert run["status"] == "failed" and "解锁" in run["error"] and not world.questions and scene["placed"]["vfx"] == graph


@pytest.fixture
def compared_mark(store, world, scene, monkeypatch):
    """A marked layer that every design changes and gives a layer more, held against a video. The effect as it stands, and what is asked."""
    before, model = fixture("shield"), world.model
    count = len(before["layers"])
    world.graph = copy.deepcopy(before)

    def changed(ctx, instruction, **options):
        number = len(world.questions) + 1
        world.graph["layers"][0]["name"] = f"version {number}"
        world.graph["layers"][count:] = [{**copy.deepcopy(before["layers"][0]), "id": f"added_{number}"}]
        return model(ctx, instruction, **options)

    monkeypatch.setattr(designing, "ask_once", changed)
    return before, dict(prompt="like this, but blue", attachments=clip(store), context={**scene.place(before), "layerId": before["layers"][0]["id"]})


def test_a_marked_layer_is_held_against_a_video_and_the_version_a_person_goes_back_to_takes_its_place(runtime, world, scene, compared_mark):
    """Everything a comparison does for a new effect holds for a change of a marked one, and going back brings back what the mark covers."""
    before, given = compared_mark
    first, count, world.far = before["layers"][0]["id"], len(before["layers"]), [40, 30, 35, 36]
    answers = iter([*[{"action": "review"}] * 3, {"action": "fallback"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, policy={"mode": "key", "maxRework": 3}, **given), lambda request: next(answers))
    assert run["status"] == "completed" and len(world.captures) == 4, run["error"]
    state, now = state_of(runtime, run["run_id"]), scene["placed"]["vfx"]["layers"]
    assert state["preview"]["version"] == 2 and state["own"] == [first, "added_2"]
    assert (now[0]["name"], [layer["id"] for layer in now[count:]]) == ("version 2", ["added_2"]) and now[1:count] == before["layers"][1:]
    assert any("第 2 版" in said for said in run["output"]["digest"]["notices"]) and len(scene.made_outside()) == 1
    # What the person asked for holds in the rounds that compare as well: `request` is only what the effect was once made from.
    tasks = [json.loads(question.splitlines()[-1]) for question in world.questions]
    assert [task["request"] for task in tasks] == ["a brief"] * 4 and tasks[0]["change"] == "like this, but blue"
    assert all(task["change"].startswith(vfx.steps.COMPARE) and task["change"].endswith("like this, but blue") for task in tasks[1:])
    assert '"differences":[{"mark":1' in world.questions[1] and set(world.files[1]) == {"compare.png", "differences.png", "close.png", "alone.png"}


@pytest.mark.parametrize("far, version", [([40, 30, 25], 3), ([40, 41, 42], None)])
def test_without_a_person_a_marked_effect_stays_as_it_was_when_the_last_version_led_away_from_the_video(runtime, world, scene, compared_mark, far, version):
    before, given = compared_mark
    world.far = far
    run, asked = drive(runtime, start(runtime, policy={"mode": "auto", "maxRework": 2}, **given))
    state, digest = state_of(runtime, run["run_id"]), run["output"]["digest"]
    assert run["status"] == "completed" and not asked and len(world.captures) == 3, run["error"]
    # A round that follows one that went too far starts from the nearest version, with the layers that one covers.
    nearest = min(range(3), key=far.__getitem__) + 1
    assert state["best"]["preview"]["version"] == nearest and state["best"]["own"] == [before["layers"][0]["id"], f"added_{nearest}"]
    assert json.loads(world.questions[2].splitlines()[-1])["currentDesign"]["layers"][0]["name"] == f"version {min((0, 1), key=far.__getitem__) + 1}"
    assert digest["passed"] == bool(version) and digest["draft"] == (not version) and len(scene.made_outside()) == bool(version)
    if version:
        assert scene["placed"]["vfx"]["layers"][0]["name"] == f"version {version}" and digest["resultId"] == "placed"
    else:
        assert scene["placed"]["vfx"] == before and "resultId" not in digest


def test_the_mark_covers_what_is_left_after_the_parts_were_looked_through(runtime, store, world, scene, monkeypatch):
    """A layer that a round adds and that goes beyond the checks is gone from the mark too, and one that it took away and that comes back is in it again."""
    before, model = fixture("shield"), world.model
    first = before["layers"][0]["id"]
    added = {**copy.deepcopy(before["layers"][0]), "id": "added"}
    designs = iter([[*before["layers"], added], [*before["layers"][1:], {**added, "id": "useless"}]])
    monkeypatch.setattr("core_daemon.workflow.runtime.const", lambda name: {"again.effect_look": 1}.get(name) or const(name))
    asked = []
    judged(world, monkeypatch, 0.05)
    world.checks = [match()]

    def changed(ctx, instruction, **options):
        world.graph = {**copy.deepcopy(before), "layers": copy.deepcopy(next(designs))}
        return model(ctx, instruction, **options)

    def nothing_helps(old, new, *_given, **_options):
        asked.append([row["id"] for row in new["layers"]])
        return sift.Sifted(old, 3, [])

    monkeypatch.setattr(designing, "ask_once", changed)
    monkeypatch.setattr(sift, "snapshots", nothing_helps)
    run, _ = drive(runtime, start(runtime, attachments=both(store), context={**scene.place(before), "layerId": first}))
    assert run["status"] == "completed" and len(asked) == 1 and first not in asked[0] and "useless" in asked[0], run["error"]
    state = state_of(runtime, run["run_id"])
    assert state["own"] == [first, "added"] and [row["id"] for row in scene["placed"]["vfx"]["layers"]] == [row["id"] for row in [*before["layers"], added]]


def test_a_video_alone_says_how_to_change_the_marked_effect(runtime, store, world, scene):
    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, prompt="", attachments=clip(store), context=scene.place(fixture("shield")), policy={"mode": "auto", "maxRework": 1}))
    assert run["status"] == "completed" and scene["placed"]["vfx"] == world.graph, run["error"]
    assert [json.loads(question.splitlines()[-1])["change"] for question in world.questions] == [vfx.steps.LIKE, vfx.steps.COMPARE]
    with pytest.raises(Problem):
        vfx.prepare(store, {"prompt": "", "context": {"itemId": "placed"}})


def judged(world, monkeypatch, *brightness):
    """The checks against the stills, with how far the brightness of the only one is off in every version."""
    seen = []

    def capture(*args, checks=(), stills=None, **kwargs):
        result, far = world.capture(*args, **kwargs), brightness[min(len(world.captures), len(brightness)) - 1]
        seen.append((list(checks), stills))
        return {**result, "checks": [{**check, "status": "failed", "measured": {"brightness": far}, "rawOffsetPx": None, "alignment": "none",
                                      "path": result["heroPath"]} for check in checks]}

    def compared(old, new, checks, stills, make, **_options):
        make(new)
        return sift.Sifted(new, 1)

    monkeypatch.setattr(review, "capture", capture)
    monkeypatch.setattr(sift, "snapshots", compared)
    return seen


@pytest.mark.parametrize("name, brightness, passed", [("shield", [0.5, 0.05], True), ("weather", [0.5, 0.4, 0.3], False)])
def test_a_change_of_a_marked_effect_has_to_hold_against_a_still_as_a_new_one_has(runtime, store, world, scene, monkeypatch, name, brightness, passed):
    """The new design says how its pictures are checked. The rounds after it hear what was measured, and the checks stay as they are."""
    before, model, seen = fixture(name), world.model, judged(world, monkeypatch, *brightness)
    world.graph = copy.deepcopy(before)

    def changed(ctx, instruction, **options):
        world.graph["layers"][0]["name"] = f"version {len(world.questions) + 1}"
        answer = model(ctx, instruction, **options)
        return {**answer, "referenceChecks": [match()]} if "referenceChecks" in answer else answer

    monkeypatch.setattr(designing, "ask_once", changed)
    run, asked = drive(runtime, start(runtime, prompt="like this", attachments=still(store), context=scene.place(before),
                                       policy={"mode": "auto", "maxRework": 2}))
    digest, tasks = run["output"]["digest"], [json.loads(question.splitlines()[-1]) for question in world.questions]
    assert run["status"] == "completed" and not asked and len(tasks) == len(brightness), run["error"]
    assert tasks[0]["stills"] == [1] and "referenceChecks" not in tasks[0] and tasks[0]["change"] == "like this"
    for task, far in zip(tasks[1:], brightness):
        assert task["referenceChecks"] == [match()] and task["stillResults"][0]["measured"] == {"brightness": far}
        assert task["change"].startswith(vfx.steps.COMPARE) and task["change"].endswith("like this")
    assert all(checks == [match()] and list(stills) == [1] for checks, stills in seen) and len(seen) == len(brightness)
    assert (digest["passed"], digest["referenceStatus"]) == (passed, "passed" if passed else "failed") and digest["checks"][0]["source"] == "design"
    assert scene["placed"]["vfx"] == (world.graph if passed else before) and len(scene.made_outside()) == passed


FADES = {"decision": "accept", "observation": "it fades", "start": 0, "end": 1, "correction": ""}


def watched(world, monkeypatch, *verdicts):
    """Somebody who watches the film of every version and answers in turn. What they were asked."""
    from core_daemon import ai
    from core_daemon.workflow import media_review

    asked, verdicts = [], iter(verdicts)

    def ask(ctx, instruction, check, **options):
        asked.append(instruction)
        return SimpleNamespace(value=check(next(verdicts)), by=ai.Helper("channel", "id", "label", "model"))

    def capture(*args, record, **kwargs):
        result = world.capture(*args, **kwargs)
        version = len(world.captures)  # the same film would get the same verdict again
        record((Image.new("RGB", (64, 64), (number * 4 * version,) * 3) for number in range(30)), 30, 30)
        return result

    monkeypatch.setattr(ai, "media_types", lambda ctx, **_options: {media_review.VIDEO})
    monkeypatch.setattr(ai, "media_identity", lambda ctx, **_options: "one")
    monkeypatch.setattr(ai, "ask", ask)
    monkeypatch.setattr(review, "capture", capture)
    return asked


@pytest.mark.parametrize("words, description", [("rain instead", "a brief"), ("keep the colour, slower", "")])
def test_whoever_watches_the_whole_change_sends_it_back_and_hears_what_was_asked_for(runtime, world, scene, monkeypatch, words, description):
    asked = watched(world, monkeypatch, {"decision": "revise", "observation": "it stops dead", "start": 0, "end": 0.5, "correction": "let it fade"}, FADES)
    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, prompt=words, context=scene.place(fixture("shield"), description=description)))
    assert run["status"] == "completed" and len(world.captures) == 2, run["error"]
    # The goal is what the effect was made from together with the change, in the second round too.
    goal = json.dumps(f"{description}\nRevision requested: {words}" if description else words, ensure_ascii=False)
    assert len(asked) == 2 and all(f"Goal: {goal}" in instruction and "may change" not in instruction for instruction in asked)
    first, second = (json.loads(question.splitlines()[-1])["change"] for question in world.questions)
    assert first == words and "let it fade" in second and second.endswith(words)
    assert run["output"]["digest"]["passed"] and "it fades" in run["output"]["digest"]["summary"] and scene["placed"]["vfx"] == world.graph


@pytest.mark.parametrize("name, gone", [("shield", False), ("weather", False), ("shield", True)])
def test_whoever_watches_a_change_of_one_layer_knows_that_the_others_stay(runtime, world, scene, monkeypatch, name, gone):
    asked, before = watched(world, monkeypatch, FADES), fixture(name)
    world.graph = copy.deepcopy(before)
    if gone:
        world.graph["layers"].pop()
    else:
        world.graph["layers"][-1]["name"] = "changed"
    run, _ = drive(runtime, start(runtime, prompt="another one", context={**scene.place(before), "layerId": before["layers"][-1]["id"]}))
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    which = "that are gone from it by now" if gone else '["changed"]'
    assert len(asked) == 1 and f"Only the layers {which} may change" in asked[0]


def test_a_texture_of_a_marked_effect_is_painted_after_the_place_of_the_reference_and_what_is_there(runtime, store, world, scene):
    have = vfx_textures.archive_texture_png(store, vfx_textures.process_texture_bytes(png())[0], source="test", prompt="the ring")
    before = after(None)
    before["textures"]["ring_0"]["textureId"] = have["textureId"]
    # A place that came along with it is one in the references of another run.
    before["textures"]["ring_0"]["reference"] = RIGHT
    world.graph = after(LEFT)
    run, _ = drive(runtime, start(runtime, prompt="like the video", attachments=halves(store), context=scene.place(before)))
    assert run["status"] == "completed" and len(world.drawn) == 1, run["error"]
    (_, (place, so_far)), = world.images.shown
    assert is_(place, RED) and colour(so_far)[1] == (200,) * 3
    assert "reference" not in json.loads(world.questions[0].splitlines()[-1])["currentDesign"]["textures"]["ring_0"]
    now = scene["placed"]["vfx"]["textures"]["ring_0"]
    assert now["textureId"] != have["textureId"] and "reference" not in now


def test_what_only_a_new_effect_takes_is_refused_for_a_marked_one(store, world):
    contract = dict(title="Test", category=CATEGORY, design=fixture("shield")["design"], outputs=[],
                    components=[dict(id="x", references=["image1"], goal="task", after=[], locked=False)],
                    referenceChecks=[{"type": "style", "picture": 1}])
    for name, value in {"referenceChecks": [match()], "assembly": contract, "profile": {"counts": [{"instances": 1}]}, "category": CATEGORY}.items():
        vfx.prepare(store, {"prompt": "x", "attachments": still(store), name: value})
        with pytest.raises(Problem, match=name) as err:
            vfx.prepare(store, {"prompt": "x", "attachments": still(store), "context": {"itemId": "a"}, name: value})
        assert err.value.code == "WORKFLOW_BAD_INPUT"


def test_what_somebody_changed_meanwhile_is_not_lost_without_a_word(runtime, world, scene):
    context = scene.place(fixture("shield"))

    def answer(_request):
        scene.change("vfx", {"color": "#00ff00"})
        return {"action": "approve"}

    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, "key", context=context), answer)
    assert scene["placed"]["vfx"] == world.graph and any("撤销一步" in said for said in run["output"]["digest"]["notices"])


def test_a_result_that_is_made_again_takes_the_place_of_the_first_and_never_of_what_a_person_did_to_it(runtime, world, scene):
    world.graph = fixture("weather")
    run, _ = drive(runtime, start(runtime, context=scene.place(fixture("shield"))))
    world.graph = fixture("shield")
    runtime.rollback(run["run_id"], node_id="design")
    run, _ = drive(runtime, run["run_id"])
    assert run["status"] == "completed" and len(scene.made_outside()) == 1, run["error"]
    assert scene["placed"]["vfx"] == world.graph and not any("撤销一步" in said for said in run["output"]["digest"]["notices"])
    scene.change("vfx", {"color": "#00ff00"})
    mine = scene.shown("vfx")
    runtime.rollback(run["run_id"], node_id="deliver")
    run, _ = drive(runtime, run["run_id"])
    assert run["status"] == "failed" and "你又改过" in run["error"] and scene.shown("vfx") == mine


def test_a_given_design_has_only_the_textures_drawn_that_are_missing(runtime, store, world):
    from core_daemon import vfx_textures

    have = vfx_textures.archive_texture_png(store, vfx_textures.process_texture_bytes(png())[0], source="test", prompt="sign number 0")
    graph = signs(2)
    graph["layers"].pop()  # its gas
    graph["textures"]["sign_0"]["textureId"] = have["textureId"]
    run, _ = drive(runtime, start(runtime, graph=graph, name="Mine", category=CATEGORY))
    assert run["status"] == "completed" and not world.questions and len(world.drawn) == 1 and "number 1" in world.drawn[0][0], run["error"]
    assert state_of(runtime, run["run_id"])["textures"]["sign_0"]["textureId"] == have["textureId"]


def test_a_finished_design_can_be_changed_whatever_becomes_of_its_pictures(runtime, store, world, scene):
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
        run, _ = drive(runtime, start(runtime, prompt="bigger", context=scene.place(given)))
        assert run["status"] == "completed" and len(world.questions) == 1 and not world.drawn, run["error"]
        # A picture that no layer draws in one way cannot be ordered: the question stays open.
        run_id = start(runtime, "every", prompt="bigger", context=scene.place(given))
        while (item := pending(runtime, run_id))["payload"]["title"] != "特效贴图":
            runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")
            time.sleep(0.2)
        with pytest.raises(Problem, match="帧格布局"):
            runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}}, "in_app")
        assert drive(runtime, run_id)[0]["status"] == "completed" and not world.drawn


# ------------------------------------------------------------------------------------------------------------- textures
def test_only_missing_and_rejected_textures_are_drawn_by_whoever_is_set_up_then(runtime, world):
    world.graph = textured()
    answers = iter([{"action": "approve"}, {"action": "approve"}, {"action": "revise", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}},
                    {"action": "approve"}, {"action": "revise", "note": "slower"}, {"action": "approve"}, {"action": "approve"},
                    {"action": "approve"}])

    def answer(request):
        if world.drawn:
            world.images.chosen = FLOW
        return next(answers)

    run, _ = drive(runtime, start(runtime, "every"), answer)
    assert run["status"] == "completed", run["error"]
    # Drawn, drawn again with the remark. The new design described the first picture again, so that one is drawn as well.
    prompts = [prompt for prompt, _, _ in world.drawn]
    assert [channel for _, _, channel in world.drawn] == ["mine"] + ["google_flow"] * (len(prompts) - 1)
    assert "thinner" not in prompts[0] and "thinner" in prompts[1] and len({task for _, task, _ in world.drawn}) == len(world.drawn)
    # The state keeps paths; the delivered file carries the picture itself.
    state = state_of(runtime, run["run_id"])
    delivered = json.loads(Path(state["delivered"]["path"]).read_text(encoding="utf-8"))["graph"]
    assert "base64" not in json.dumps(state) and delivered["textures"]["sign"]["url"].startswith("data:image/png;base64,")
    assert schema.validate(delivered)


@pytest.mark.parametrize("bad, tries", [(1, 0), (4, 1)])
def test_a_picture_that_cannot_be_used_is_drawn_anew(runtime, world, monkeypatch, bad, tries):
    """Twice by the step itself, then when the person has it done again."""
    world.graph = textured()
    answers, requests = [*[b"not a picture"] * bad, png()], []
    world.image = lambda prompt, task: (requests.append(task), answers.pop(0))[1]
    run_id = start(runtime)
    for number in range(tries):
        assert wait(runtime, run_id, "failed") and len(requests) == 3 * (number + 1)
        runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(requests) == len(set(requests)) == bad + 1


# ------------------------------------------------------------------------------------------------------------- decisions
def test_an_answer_that_cannot_be_carried_out_leaves_the_question_open(runtime, world):
    world.graph = textured()
    run_id = start(runtime, "every", policy={"mode": "every", "maxRework": 0})
    refused = {
        "concept": [{"action": "revise"}, {"action": "revise", "itemDecisions": {"9": {"accept": False, "note": "x"}}}],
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


def test_words_from_the_box_are_about_the_pictures_that_are_sent_back(runtime, world):
    world.graph = textured()
    answers = iter([{"action": "approve"}, {"action": "approve"}, {"action": "revise", "note": "less contrast", "itemDecisions": {"sign": {"accept": False, "note": "thinner"}}},
                    {"action": "revise", "note": "rounder", "itemDecisions": {"sign": {"accept": True}}}])
    run, _ = drive(runtime, start(runtime, "every"), lambda request: next(answers, {"action": "approve"}))
    assert run["status"] == "completed" and len(world.drawn) == 3, run["error"]
    assert state_of(runtime, run["run_id"])["textures"]["sign"]["prompt"].endswith("thinner; less contrast rounder")


def test_a_person_gets_another_round_whatever_the_limit(runtime, world):
    answers = iter([{"action": "approve"}, {"action": "revise", "note": "slower"}, {"action": "revise", "itemDecisions": {"moments": {"note": "longer"}}}])
    run, asked = drive(runtime, start(runtime, policy={"mode": "key", "maxRework": 0}), lambda request: next(answers, {"action": "retain"}))
    assert run["status"] == "completed" and len(asked) == 1 + len(world.questions) == 4, run["error"]
    assert "slower" in world.questions[1] and "- moments: longer" in world.questions[2]
    assert run["output"]["digest"]["draft"] and not run["output"]["digest"]["passed"]


def test_a_new_effect_has_the_name_it_can_be_changed_by_once_it_is_placed(runtime, store, world, scene):
    run, _ = drive(runtime, start(runtime))
    (row,), named = library.finished(store, runtime.records, None)["items"], run["output"]["digest"]["resultId"]
    assert row["itemId"] == named and named != drive(runtime, start(runtime))[0]["output"]["digest"]["resultId"]
    change = {"prompt": "slower", "context": {"itemId": named}}
    run, _ = drive(runtime, start(runtime, **change))
    assert run["status"] == "failed" and "资产库" in run["error"], "nothing has placed it yet"
    scene.place(world.graph, named)
    run, _ = drive(runtime, start(runtime, **change))
    assert run["status"] == "completed" and run["output"]["digest"]["itemId"] == named, run["error"]


def test_an_effect_nobody_can_see_is_never_delivered(runtime, store, world):
    world.blocked, world.issues = True, [{"code": "NOTHING_SEEN", "layerId": "", "what": "nothing"}]
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed" and not run["output"]["digest"]["passed"]
    assert library.finished(store, runtime.records, None) == {"items": [], "missing": 0}
    run_id = start(runtime, "key")
    item = after_the_drawing(runtime, run_id)
    assert "approve" not in {o["action"] for o in item["payload"]["options"]}
    with pytest.raises(Problem):
        runtime.resume(run_id, {"interruptId": item["interrupt_id"], "action": "approve"}, "in_app")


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
    kept, asked = list(gas._library), []
    gas.attach(SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(gas, "png", lambda name: asked.append(name))
    yield asked
    gas._library[:] = kept


def test_textures_and_gas_are_made_at_the_same_time(runtime, world, monkeypatch, simulated):
    world.graph = signs(3)
    meet, draw = threading.Barrier(4), world.image  # opens only when three pictures and the gas are under way together
    world.image = lambda *a: (meet.wait(20), draw(*a))[1]
    monkeypatch.setattr(gas, "png", lambda name: (meet.wait(20), simulated.append(name)))
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed", run["error"]
    made = state_of(runtime, run["run_id"])["textures"]
    assert list(made) == ["sign_0", "sign_1", "sign_2"] and len(simulated) == 1
    prompts = {name: next(p for p, *_ in world.drawn if f"number {name[-1]}" in p) for name in made}
    assert len(set(prompts.values())) == 3 and all(f"number {name[-1]}" in made[name]["prompt"] for name in made), "each keeps its own picture"


def test_without_a_graphics_card_the_run_stops_before_it_pays_and_goes_on_once_there_is_one(runtime, world, monkeypatch, simulated):
    world.graph, found, kept_answer = signs(2), ["no adapter"], []

    def obstacle(names, again=False):  # as the real one: a no is kept until somebody asks again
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
    monkeypatch.setattr(designing, "ask_once", lambda *a, **k: pytest.fail("the design is there already"))
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and len(world.drawn) == 2 and len(simulated) == 1, run["error"]
    assert "no adapter" not in str(run["output"]["digest"]["notices"]), "what was put right is not reported any more"


def test_a_failed_texture_leaves_the_others_as_they_are(runtime, world, monkeypatch, simulated):
    world.graph, tries = signs(3), []

    def image(prompt, task):
        tries.append(prompt)
        if "number 1" in prompt and sum("number 1" in t for t in tries) == 1:
            raise Problem(422, "refused by the provider")
        return png()

    world.image = image
    run_id = start(runtime)
    assert wait(runtime, run_id)["status"] == "failed" and "refused by the provider" in runtime.records.run(run_id)["error"]
    runtime.recover(run_id)
    run, _ = drive(runtime, run_id)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"]
    assert sorted(sum(f"number {i}" in t for t in tries) for i in range(3)) == [1, 1, 2]


def test_a_smaller_texture_is_named_once_and_again_after_going_back(runtime, world, monkeypatch, simulated):
    """The page of the run lists what somebody should look at. Trying the step again adds nothing to it. Going back to the step
    clears its lines and makes the textures anew, which names them once more."""
    world.graph, broken, world.images.warning = signs(2), ["number 1"], "came out smaller"

    def image(prompt, task):
        if any(part in prompt for part in broken):
            raise Problem(400, "THE WHOLE REASON " * 40, code="IMAGE_REFUSED")
        return png()

    def noted():
        return sorted((row["componentId"], row["what"]) for row in runtime.records.doubts(run_id))

    world.image = image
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


def test_runs_beside_each_other_keep_apart_and_one_that_fails_stops_no_other(runtime, world, monkeypatch):
    meet, model = threading.Barrier(2), world.model

    def request(ctx, instruction, **options):
        if "broken brief" in instruction:
            raise Problem(503, "gone")
        meet.wait(20)  # opens only when both designs are being made
        return {**model(ctx, instruction, **options), "title": "First" if "one brief" in instruction else "Second"}

    monkeypatch.setattr(designing, "ask_once", request)
    bad, *ids = [runtime.start("vfx.standard", {"prompt": text}, policy={"mode": "auto"})["run_id"]
                 for text in ("broken brief", "one brief", "another brief")]
    assert wait(runtime, bad)["status"] == "failed"
    assert all(wait(runtime, run_id)["output"]["digest"]["passed"] for run_id in ids)
    states = [state_of(runtime, run_id) for run_id in ids]
    assert [s["effect"]["name"] for s in states] == ["First", "Second"]
    folders = [{part for part in ids if part in s["delivered"]["path"] or part in s["preview"]["heroPath"]} for s in states]
    assert folders == [{ids[0]}, {ids[1]}]


def match(frame=2, **overrides):
    return {"type": "match", "picture": 1, "target": {"type": "composite"}, "frame": frame, "required": True,
            "part": [0, 0, 1, 1], "mask": "none", "down": 30, "aim": 1, "width": 5, "daylight": 0,
            "limits": {"brightness": 0.1}, **overrides}


def test_still_check_must_name_the_target_and_criteria(store, world):
    good = dict(prompt="x", graph=world.graph, category=CATEGORY, name="a", attachments=still(store))
    for bad in [None, [], [match(target={"type": "layer", "id": "deleted"})], [match(limits={})], [match(frame=99999)],
                [match(picture=2)], [match(limits={"motion": 1})], [match(part=[0, 1, 1, 0])]]:
        with pytest.raises(Problem, match="referenceChecks"):
            vfx.prepare(store, {**good, "referenceChecks": bad})
    for bad in [{}, {"counts": []}, {"counts": [{"instances": 0}]}, {"counts": [{"instances": 1}], "budgetMs": -1}]:
        with pytest.raises(Problem, match="profile"):
            vfx.prepare(store, {**good, "referenceChecks": [match()], "profile": bad})
    prepared = vfx.prepare(store, {**good, "referenceChecks": [match()], "profile": {"counts": [{"instances": 1}]}})
    assert vfx.prepare(store, prepared)["referenceChecks"] == [match()]


def test_required_still_blocks_delivery_and_keeps_manual_evidence(runtime, store, world, monkeypatch):
    def capture(*args, checks, stills, **kwargs):
        result = world.capture(*args, **kwargs)
        return {**result, "checks": [{**checks[0], "status": "failed", "measured": {"brightness": 0.5},
                                     "rawOffsetPx": None, "alignment": "none", "path": result["heroPath"]}]}
    monkeypatch.setattr(review, "capture", capture)
    run_id = start(runtime, "key", attachments=still(store), referenceChecks=[match()])
    request = pending(runtime, run_id)
    assert "approve" not in [row["action"] for row in request["payload"]["options"]]
    assert request["payload"]["data"]["checks"][0]["measured"]["brightness"] == 0.5
    with pytest.raises(Problem):
        runtime.resume(run_id, {"interruptId": request["interrupt_id"], "action": "approve"}, "in_app")
    runtime.resume(run_id, {"interruptId": request["interrupt_id"], "action": "retain"}, "in_app")
    digest = wait(runtime, run_id)["output"]["digest"]
    assert not digest["passed"] and digest["referenceStatus"] == "failed" and digest["draft"]
    assert digest["checks"][0]["source"] == "user" and "file" not in digest


def test_a_design_that_is_handed_over_is_held_against_its_stills_and_not_changed(runtime, store, world, monkeypatch):
    judged(world, monkeypatch, 0.05, 0.5)
    for passed in (True, False):
        run, _ = drive(runtime, start(runtime, attachments=still(store), graph=fixture(), name="Given", category=CATEGORY, referenceChecks=[match()]))
        digest = run["output"]["digest"]
        assert run["status"] == "completed" and not world.questions and digest["checks"][0]["source"] == "user", run["error"]
        assert (digest["passed"], digest["referenceStatus"]) == (passed, "passed" if passed else "failed")


def test_a_run_without_components_does_not_wait_for_any(runtime, store, world):
    run, _ = drive(runtime, start(runtime))
    status = {node["id"]: node["status"] for node in runtime.detail(run["run_id"])["nodes"]}
    assert run["status"] == "completed" and set(status.values()) <= {"done", "skipped"}, (status, run["error"])
    assert {name for name, one in status.items() if one == "done"} >= {"design", "textures", "preview", "confirm", "deliver"}
    assert status["component_design"] == status["component_confirm"] == "skipped"


def test_refusal_to_check_does_not_count_as_success(runtime, store, world, monkeypatch):
    def missing(*args, checks, stills, **kwargs):
        return world.capture(*args, **kwargs)
    monkeypatch.setattr(review, "capture", missing)
    run = wait(runtime, start(runtime, attachments=still(store), referenceChecks=[match()]))
    assert run["status"] == "failed" and "referenceChecks" in run["error"]


@pytest.mark.parametrize("mode, stops", [("auto", []), ("key", ["concept"] + ["component_confirm"] * 2 + ["confirm"]),
                                         ("every", ["concept"] + ["component_confirm"] * 2 + ["component_design"] * 2 + ["confirm", "design"])])
def test_a_component_stops_where_a_whole_effect_does_and_is_changed_by_itself(runtime, world, monkeypatch, mode, stops):
    shield, ids, asked = fixture("shield"), ["left", "right"], []
    contract = dict(title="Combined", category=CATEGORY, design=shield["design"], outputs=[],
                    components=[dict(id=x, references=[], layers=[x], goal=x, after=[], locked=False) for x in ids])

    def model(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        asked.append((ident := job["componentContract"]["id"], job.get("change")))
        layer = {**shield["layers"][0], "id": ident, "name": job.get("change") or "first"}
        return dict(title=ident, category=CATEGORY, beats=[dict(phase=shield["design"]["phases"][0]["id"], frame=f, shows="x") for f in (0, 1)],
                    graph={"layers": [layer]} if job.get("currentDesign") else dict(version=schema.VERSION, design=shield["design"], layers=[layer]))

    def decide(request):
        sent_back = request["nodeId"] == "component_confirm" and [(row["id"], row["name"]) for row in shown_graph(runtime, request)["layers"]] == [("left", "first")]
        return {"action": "revise", "note": "wider"} if sent_back else {"action": "approve"}

    monkeypatch.setattr(designing, "ask_once", model)
    run, seen = drive(runtime, start(runtime, mode, assembly=contract), decide)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    # The one that was sent back is designed and looked at once more, the other one and the whole are not.
    again = [] if mode == "auto" else ["component_confirm"] if mode == "key" else ["component_confirm", "component_design"]
    assert sorted(request["nodeId"] for request in seen) == sorted(stops + again)
    assert sorted(asked, key=str) == sorted([("left", None), ("right", None), *([("left", "wider")] if again else [])], key=str)
    now = {layer["id"]: layer["name"] for layer in state_of(runtime, run["run_id"])["graph"]["layers"]}
    assert now == {"left": "wider" if again else "first", "right": "first"}


def test_active_stage_compiles_only_its_own_file_and_declared_inputs(store, world, monkeypatch):
    from urllib.parse import quote

    from fastapi.testclient import TestClient

    from core_daemon.api import create_app
    from core_daemon.vfx.compile import packed_header
    from core_daemon.workflow import api

    original = fixture("shield")
    base = original["design"]
    contract = dict(title="Combined", category=CATEGORY, design=base,
                    components=[dict(id=x, references=[], goal=x, after=["blue"] if x == "white" else [], locked=False)
                                for x in ("green", "blue", "white")], outputs=[])

    def model(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        if "componentContract" not in job:
            return {"assembly": contract}
        ident = job["componentContract"]["id"]
        graph = dict(version=schema.VERSION, design=base, layers=[{**original["layers"][0], "id": "local", "name": ident}])
        return dict(title=ident, category=CATEGORY, graph=graph,
                    beats=[dict(phase=base["phases"][0]["id"], frame=f, shows="x") for f in (0, 1)])

    monkeypatch.setattr(designing, "ask_once", model)
    checked = []
    with TestClient(create_app(store, "t"), headers={"Authorization": "Bearer t"}) as client:
        runtime = api.services(store).runtime
        run_id = start(runtime, "key")

        def decide(request):
            if request["nodeId"] != "component_confirm":
                return {"action": "approve"}
            task = request["runId"]
            path = f"/workflow/runs/{quote(task)}/vfx/{request['interruptId']}"
            got = client.get(path)
            assert got.status_code == 200, got.content[:200]
            header = packed_header(got.content)
            own = header["review"]
            assert not own["together"] and [x["id"] for x in own["graph"]["layers"]] == ["local"]
            assert {row["layer"] for phase in header["phases"] for row in phase["draws"]} == {"local"}
            assert client.get(f"/workflow/runs/{run_id}/vfx/{request['interruptId']}").status_code == 404
            pair = client.get(path, params={"together": True})
            name = own["graph"]["layers"][0]["name"]
            if name != "white":
                assert not own["upstream"] and pair.status_code == 422
            else:
                assert own["upstream"] == ["blue"] and pair.status_code == 200, pair.content[:200]
                joined = packed_header(pair.content)
                assert joined["review"] == {**own, "together": True}
                assert len({row["layer"] for phase in joined["phases"] for row in phase["draws"]}) == 2
                original_file = runtime.tree_dir(task) / request["data"]["file"]
                body = original_file.read_bytes()
                original_file.write_bytes(body + b" ")
                assert client.get(path).status_code == 422
                original_file.write_bytes(body)
                ref = runtime.records.run(task)["input"]["renderParts"]["sources"]["blue"]
                resource = Path(ref["file"])
                body = resource.read_bytes()
                resource.write_bytes(body + b" ")
                assert client.get(path, params={"together": True}).status_code == 422
                assert client.get(path).content == got.content
                resource.write_bytes(body)
            checked.append(path)
            return {"action": "approve"}

        run, _ = drive(runtime, run_id, decide)
        assert run["status"] == "completed", run["error"]
        assert len(checked) == 3
        assert all(client.get(path).status_code == 404 for path in checked)


def test_trial_uses_bound_component_and_labels_prior_siblings_without_approving_draft(tmp_path):
    original = fixture("shield")
    design = original["design"]
    names = ["outside", "shared", "current"]
    contract = dict(title="Combined", design=design, components=[
        dict(id=x, layers=[x], locked=False) for x in names])

    def result(key, passed):
        graph = dict(version=schema.VERSION, design=design, layers=[{**original["layers"][0], "id": key}])
        return dict(graph=graph, passed=passed, textures={}, plan={"beats": [], "notices": []})

    path = tmp_path / "preview" / "test" / "v" / "review.webm"
    child = {**result("current", False), "componentContract": {"id": "current"},
             "preview": dict(version=5, totalFrames=90, screenPath=str(path))}
    parent = dict(assembly=contract, components={"shared": result("shared", True)},
                  repairs={"outside": {"previous": result("outside", True)}},
                  preview={"mediaReview": {"decision": "revise"}})
    saved = copy.deepcopy((parent, child))
    clip = vfx.steps._clip(child["preview"])["src"]
    packed = vfx.steps.trial(parent, child, "current", 5, clip)
    header = json.loads(packed[8:8 + int.from_bytes(packed[4:8], "little")].rstrip(b"\x00 "))
    trial = header["review"]["trial"]
    assert trial["components"] == names and trial["previous"] == ["outside"]
    assert trial["lastDecision"] == "revise" and trial["version"] == 5
    assert saved == (parent, child)
    with pytest.raises(Problem):
        vfx.steps._assemble(contract, dict(parent["components"], current=child, outside=result("outside", True)))
    for key, version, source in [("shared", 5, clip), ("current", 4, clip), ("current", 5, "other")]:
        with pytest.raises(Problem):
            vfx.steps.trial(parent, child, key, version, source)
    for repairs in [{}, {"outside": {"previous": result("outside", False)}}]:
        with pytest.raises(Problem, match="outside"):
            vfx.steps.trial({**parent, "repairs": repairs}, child, "current", 5, clip)


def test_component_runs_join_in_declared_order_with_actual_dependencies(runtime, store, world, monkeypatch):
    original = fixture("shield")
    base = original["design"]
    ids = ["alpha", "beta", "gamma"]
    contract = dict(title="Combined", category=CATEGORY, design=base,
                    components=[dict(id=x, references=[], layers=[x], goal=x, after=["beta"] if x == "alpha" else [], locked=x == "beta") for x in ids],
                    outputs=[dict(id="pair", components=["alpha", "gamma"])])
    with pytest.raises(Problem, match="after"):
        vfx.prepare(store, dict(prompt="x", assembly={**contract, "components": [{**contract["components"][0], "after": ["alpha"]}]}))

    def model(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        if "componentContract" not in job:
            assert job["componentSources"] == {"image1": {"picture": 1, "at": 0.1}}
            return {"assembly": contract}
        part = job["componentContract"]
        ident = part["id"]
        if ident == "alpha":
            assert part["upstream"]["beta"]["layers"][0]["id"] == "beta"
        else:
            assert not part["upstream"]
        graph = dict(version=schema.VERSION, design=base, layers=[{**original["layers"][0], "id": ident}])
        return dict(title=ident, category=CATEGORY, graph=graph,
                    beats=[dict(phase=base["phases"][0]["id"], frame=f, shows="x") for f in (0, 1)])

    monkeypatch.setattr(designing, "ask_once", model)
    run, _ = drive(runtime, start(runtime))
    assert run["status"] == "completed", run["error"]
    state = state_of(runtime, run["run_id"])
    assert [x["id"] for x in state["graph"]["layers"]] == ids and state["graph"]["layers"][1]["locked"]
    assert len(world.captures) == 4
    digest = run["output"]["digest"]
    pair = Path(store.root) / "workflow_runs" / run["run_id"] / digest["outputs"][0]["file"]
    assert [x["id"] for x in json.loads(pair.read_text(encoding="utf-8"))["graph"]["layers"]] == ["alpha", "gamma"]


def test_what_was_made_of_components_can_get_and_lose_layers_afterwards(runtime, store, world, monkeypatch):
    original = fixture("shield")
    base, phase = original["design"], original["design"]["phases"][0]["id"]
    beats = [dict(phase=phase, frame=f, shows="x") for f in (0, 1)]

    def layer(ident):
        return {**original["layers"][0], "id": ident}

    def changed(components, **graph):
        return dict(title="Combined", category=CATEGORY, beats=beats, components=components, graph=graph)

    contract = dict(title="Combined", category=CATEGORY, design=base, outputs=[dict(id="own", components=["alpha"])],
                    components=[dict(id=x, references=[], layers=[x], goal=x, after=[], locked=False) for x in ("alpha", "beta")])
    new, turned = {"layers": [layer("delta")]}, {"seed": base["seed"] + 1}
    answers = [changed({}, **new), changed({"delta": "beta"}, **new, remove={"layers": ["alpha"]}),
               changed({"delta": "alpha"}, **new, design=turned, remove={"layers": ["beta"]}, order={"layers": ["delta", "alpha"]})]
    told = []

    def model(ctx, instruction, **options):
        if "localIds" in json.loads(instruction.rpartition("\n")[2]):
            return {"whole": True}
        if '"change":' in instruction:
            told.append(instruction)
            return answers[len(told) - 1]
        job = json.loads(instruction.rpartition("\n")[2])
        assert "components" not in job
        part = job["componentContract"]["id"]
        return dict(title=part, category=CATEGORY, graph=dict(version=schema.VERSION, design=base, layers=[layer(part)]), beats=beats)

    monkeypatch.setattr(designing, "ask_once", model)
    whole = iter([{"action": "revise", "note": "one more"}, {"action": "approve"}])
    run, _ = drive(runtime, start(runtime, "key", assembly=contract),
                   lambda request: next(whole) if len(world.captures) > 2 else {"action": "approve"}, timeout=120)
    assert run["status"] == "completed", run["error"]
    assert json.loads(told[0].rpartition("\n")[2])["components"] == {"layers": {"alpha": "alpha", "beta": "beta"}, "outputs": contract["outputs"]}
    assert "delta" in told[1] and "own" in told[2] and len(told) == 3
    state = state_of(runtime, run["run_id"])
    assert [row["id"] for row in state["graph"]["layers"]] == ["delta", "alpha"] and state["graph"]["design"]["seed"] == turned["seed"]
    own = Path(store.root) / "workflow_runs" / run["run_id"] / run["output"]["digest"]["outputs"][0]["file"]
    kept = json.loads(own.read_text(encoding="utf-8"))["graph"]
    assert [row["id"] for row in kept["layers"]] == ["delta", "alpha"] and kept["design"]["seed"] == turned["seed"]


def test_auto_tasks_are_isolated_and_only_the_changed_task_and_its_dependents_are_rebuilt(runtime, world, monkeypatch):
    graph = textured()
    base, phase = graph["design"], graph["design"]["phases"][0]["id"]
    one = next(row for row in graph["layers"] if (row.get("look") or {}).get("mask", {}).get("type") == "image")
    world.moments = [{"seconds": 0.1, "prompt": "first"}, {"seconds": 0.3, "prompt": "second"}]
    jobs = [dict(id="b", references=[], after=["a"], goal="only-b", locked=False),
            dict(id="a", references=["image2"], after=[], goal="only-a", locked=False),
            dict(id="c", references=["image1"], after=[], goal="only-c", locked=False)]
    prompts, tasks = [], {}
    overlap = threading.Barrier(2)
    runtime._given = 2
    prompt = "independent test request, without reading a file"

    def model(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        if "componentContract" not in job:
            assert job["request"] == prompt and set(job["componentSources"]) == {"image1", "image2"}
            return {"assembly": {"title": "joined", "category": CATEGORY, "design": base, "components": jobs, "outputs": []}}
        task = job["componentContract"]
        key = task["id"]
        revised = "change" in job
        tasks.setdefault(key, []).append(ctx.run_id)
        prompts.append((key, revised, job, options["files"]))
        assert job["request"] == "only-" + key and task["request"] == prompt
        assert "componentSources" not in job and "projectBrief" not in job
        assert set(task["upstream"]) == set(task["after"])
        if key in ("a", "c") and not revised:
            assert len(options["files"]) == 1
            overlap.wait(timeout=10)
        if key == "b":
            assert len(tasks["a"]) == len(tasks["b"])
            assert task["upstream"]["a"]["layers"][0]["name"] == ("new a" if revised else "a")
            assert any("PREREQUISITE a" in label for label in job["pictures"].values())
        main = {**one, "id": "shared", "name": "new " + key if revised else key}
        tail = {**one, "id": "tail", "name": "child-" + key, "follow": "shared"}
        result = dict(version=schema.VERSION, design=base, layers=[main, tail], textures={"sign": {"prompt": key}})
        return dict(title=key, category=CATEGORY, graph={"layers": [main]} if revised else result,
                    beats=[dict(phase=phase, frame=0, shows="visible")])

    def decide(request):
        if request["nodeId"] == "confirm" and len(tasks["a"]) == 1:
            target = next(row["id"] for row in request["data"]["frameTargets"] if row["label"] == "a")
            return {"action": "revise", "formValues": {"frameNotes": [{"frame": 3, "note": "stronger", "target": target}]}}
        return {"action": "approve"}

    monkeypatch.setattr(designing, "ask_once", model)
    run, seen = drive(runtime, start(runtime, "key", prompt=prompt), decide, timeout=60)
    assert run["status"] == "completed" and run["output"]["digest"]["passed"], run["error"]
    assert {k: len(v) for k, v in tasks.items()} == {"a": 2, "b": 2, "c": 1}
    assert len({name for rows in tasks.values() for name in rows}) == 5
    assert sum(item["nodeId"] == "component_confirm" for item in seen) == 5
    for key, revised, job, files in prompts:
        assert ("PREVIOUS ASSEMBLY: rendered timeline" in json.dumps(job)) == revised
        assert ("PREVIOUS ASSEMBLY F3" in json.dumps(job)) == (key == "a" and revised)
        if key == "a" and revised:
            assert "stronger" in job["change"] and "shared" in job["change"]
        if key == "c":
            assert all(word not in json.dumps(job) for word in ["only-a", "only-b", "stronger"])
        if not revised and key in ("a", "c"):
            assert Image.open(io.BytesIO(next(iter(files.values())))).getpixel((0, 0))[0] == (152 if key == "a" else 151)
    state = state_of(runtime, run["run_id"])
    assert [layer["name"] for layer in state["graph"]["layers"]] == ["new b", "child-b", "new a", "child-a", "c", "child-c"]
    ids = state["members"]
    distinct = set()
    for layer in state["graph"]["layers"]:
        if "follow" in layer:
            assert ids[layer["follow"]] == ids[layer["id"]]
        distinct.add(layer["look"]["mask"]["texture"])
    assert len(distinct) == 3 and distinct == state["textures"].keys()
    assert len(world.captures) == 7


def test_legacy_planning_flag_is_only_migrated_on_restart(store):
    with pytest.raises(Problem, match="assembly"):
        vfx.prepare(store, {"prompt": "unchanged request", "assembly": "plan"})
    definition = registry.get("vfx.standard")
    assert definition.migrate_input({"prompt": "p", "assembly": "plan"}, 6) == {"prompt": "p"}
    assert definition.accepts_checkpoint(6, {"prompt": "v6"})
    assert not definition.accepts_checkpoint(6, {"assembly": "plan"})
    assert not definition.accepts_checkpoint(6, {"componentContract": {}})
    assert not definition.accepts_checkpoint(5, {"prompt": "v5"})
    inputs = {"pictures": [{"seconds": None}, {"video": 2, "seconds": 0.1}, {"video": 2, "seconds": 0.2}],
              "assembly": {"components": [{"id": "part"}]}}
    assert definition.migrate_input(inputs, 6)["assembly"]["components"][0]["references"] == ["image1", "video2"]


def _supplied_glbs(store):
    from glb_fixture import sample_glb

    data = sample_glb()
    return [store.import_bytes(raw, name) for raw, name in
            [(data, "also.glb"), (data.replace(b"Signal", b"Strand"), "another.glb")]]


@pytest.mark.parametrize("split", [False, True])
def test_selected_models_render_in_place_and_only_reach_their_assignees(runtime, world, store, monkeypatch, split):
    """Use real asset files, projection sheets, snapshots, split scheduling and final delivery."""
    from core_daemon.workflow.vfx_steps import steps

    assets = _supplied_glbs(store)
    ids = [row["id"] for row in assets]
    original, seen = fixture("shield"), []
    base = original["design"]
    runtime._given = 2

    def respond(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        part = job.get("componentContract")
        assigned = part["references"] if part else ["model1", "model2"]
        assert set(job["libraryModels"]) == set(assigned)
        assert len(options["files"]) == len(assigned)
        assert all(Image.open(io.BytesIO(p)).width > 0 for p in options["files"].values())
        if split and not part:
            jobs = [dict(id=key, references=[ref], after=[], goal=key, locked=False)
                    for key, ref in (("left", "model2"), ("right", "model1"))]
            return {"assembly": dict(title="combined", category=CATEGORY, design=base, components=jobs, outputs=[])}
        if part:
            assert ids[0 if part["id"] == "left" else 1] not in instruction
        layers = []
        for ref in assigned:
            info = job["libraryModels"][ref]
            assert info["assetId"] == ids[0 if ref == "model1" else 1]
            assert info["triangles"] == 1 and "path" not in info
            layer = copy.deepcopy(next(x for x in original["layers"] if x["kind"] == "mesh"))
            layer.update(id=ref, shape=dict(type="asset", asset=info["assetId"], fileScale=1, projection="cylindrical"))
            layers.append(layer)
            seen.append(ref)
        return dict(title="source", category=CATEGORY, graph=dict(version=schema.VERSION, design=base, layers=layers),
                    beats=[dict(phase=base["phases"][0]["id"], frame=0, shows="test")])

    monkeypatch.setattr(designing, "ask_once", respond)
    run, _ = drive(runtime, start(runtime, prompt="do not read a filename", modelIds=ids), timeout=50)
    assert run["status"] == "completed", run["error"]
    assert not world.sketched and sorted(seen) == ["model1", "model2"]
    state = state_of(runtime, run["run_id"])
    final = steps._design(state)
    assert set(final["meshes"]) == set(ids)
    assert [row["shape"]["asset"] for row in final["layers"]] == (ids[::-1] if split else ids)
    assert json.loads(Path(state["delivered"]["path"]).read_text("utf-8"))["graph"]["meshes"] == final["meshes"]


def test_model_selection_is_explicit_and_pinned_across_restarts_and_edits(store):
    from core_daemon.workflow.vfx_steps import steps
    from core_daemon.vfx import meshes

    a, b = _supplied_glbs(store)
    key = a["id"]
    for bad in [None, [], "bad", [None], [""], [key, key]]:
        with pytest.raises(Problem, match="modelIds"):
            vfx.prepare(store, dict(prompt="same", modelIds=bad))
    with pytest.raises(Problem, match="modelIds"):
        vfx.prepare(store, dict(prompt="same", modelIds=[key], graph=fixture()))
    with pytest.raises(Problem, match="modelIds"):
        vfx.prepare(store, dict(prompt="same", modelIds=[key], context={"itemId": "marked"}))
    prepared = vfx.prepare(store, dict(prompt="unrelated", modelIds=[key]))
    selected = prepared["libraryModels"]
    assert selected["model1"]["sha256"] == a["sha256"]
    assert vfx.prepare(store, prepared)["libraryModels"] == selected
    with pytest.raises(Problem, match="重新选择"):
        vfx.prepare(store, {**prepared, "modelIds": [b["id"]]})
    contract = dict(title="combined", category=CATEGORY, design=fixture("shield")["design"], outputs=[],
                    components=[dict(id="one", references=[], after=[], goal="x", locked=False)])
    assert "model1" in str(steps.assembly_problems(contract, prepared)[0])
    contract["components"][0]["references"] = ["model1"]
    assert not steps.assembly_problems(contract, prepared)
    graph = dict(layers=[dict(kind="mesh", shape=dict(type="asset", asset=key))])
    held = meshes.attached(store, graph, pinned={key: a["sha256"]})
    store.asset_path(key).write_bytes(store.asset_path(b["id"]).read_bytes())
    with pytest.raises(Problem):
        vfx.prepare(store, prepared)
    with pytest.raises(schema.SpecError, match="模型"):
        meshes.attached(store, graph, pinned={key: a["sha256"]})
    assert meshes.attached(store, held, pinned={key: a["sha256"]}) == held


@pytest.mark.parametrize("case", ["accepted", "not_reviewed", "changed"])
def test_an_effect_commissions_only_an_explicitly_bound_reviewed_model(runtime, world, store, monkeypatch, case):
    """Exercise real cross-workflow scheduling, input preparation and GLB loading. The modelling steps have fixed replies."""
    from dataclasses import replace
    from glb_fixture import sample_glb
    from core_daemon.workflow.types import GraphSpec, NodeSpec
    from core_daemon.workflow.graphs.model_3d import ModelRunState

    asset = store.import_bytes(sample_glb(), "renamed.glb")
    master = {"passed": case != "not_reviewed", "modelSha256": asset["sha256"] if case != "changed" else "0" * 64}
    original = fixture("shield")
    base = original["design"]
    pair = threading.Barrier(2, timeout=15)
    used = []
    runtime._given = 2
    world.moments = [{"seconds": 0.1, "prompt": "one"}, {"seconds": 0.3, "prompt": "two"}]

    def build(state):
        assert state["masterOnly"] is True and state["inputKind"] == "concept"
        assert "other-action" not in state["prompt"] and "model-action" in state["prompt"]
        assert Image.open(state["conceptPath"]).getpixel((0, 0))[0] == 152 and state["pictures"] == []
        used.append("model")
        if used.count("model") == 1:
            pair.wait()
        return {"master": {"assetId": asset["id"]}}

    graph = GraphSpec("main", ModelRunState, "build_test", (NodeSpec("build_test", "build", "plan", fn=build),))
    model = registry.get("model_3d.standard")
    dummy = replace(model, graphs={"main": graph}, digest=lambda state: {
        "assetId": state["master"]["assetId"], "passed": True, "masterReview": master})
    monkeypatch.setitem(registry._definitions, model.id, dummy)

    def respond(ctx, instruction, **options):
        job = json.loads(instruction.rpartition("\n")[2])
        if "componentContract" not in job:
            jobs = [dict(id="geometry", workflow="model_3d.standard", references=["image2"], concept="image2",
                         after=[], goal="model-action", locked=False),
                    dict(id="other", references=["image1"], after=[], goal="other-action", locked=False),
                    dict(id="uses", references=[], after=["geometry"], goal="uses-action", locked=True)]
            return {"assembly": dict(title="combined", category=CATEGORY, design=base, components=jobs, outputs=[])}
        task = job["componentContract"]
        used.append(task["id"])
        layer = copy.deepcopy(next(x for x in original["layers"] if x["kind"] == "mesh"))
        if task["id"] == "other":
            assert "models" not in task and "model-action" not in instruction
            pair.wait()
        else:
            assert task["upstream"] == {} and list(task["models"]) == ["geometry"]
            info = task["models"]["geometry"]
            assert info["vertices"] == 3 and info["triangles"] == 1 and info["assetId"] == asset["id"]
            assert not info["uv"] and len(info["min"]) == len(info["max"]) == 3
            layer["shape"] = dict(type="asset", asset=info["assetId"], fileScale=1, projection="cylindrical")
        return dict(title=task["id"], category=CATEGORY, graph=dict(version=schema.VERSION, design=base, layers=[layer]),
                    beats=[dict(phase=base["phases"][0]["id"], frame=0, shows="test")])

    monkeypatch.setattr(designing, "ask_once", respond)
    run, _ = drive(runtime, start(runtime, prompt="don’t bind things by a name"), timeout=45)
    if case == "accepted":
        assert run["status"] == "completed", run["error"]
        from core_daemon.workflow.vfx_steps import steps

        checkpoint = state_of(runtime, run["run_id"])
        assert "meshes" not in checkpoint["graph"] and list(checkpoint["meshFiles"]) == [asset["id"]]
        final = steps._design(checkpoint)
        delivered = json.loads(Path(checkpoint["delivered"]["path"]).read_text(encoding="utf-8"))["graph"]
        assert delivered["meshes"] == final["meshes"]
        assert len(final["layers"]) == 2 and list(final["meshes"]) == [asset["id"]]
        assert final["layers"][1]["shape"]["asset"] == asset["id"] and final["layers"][1]["locked"]
        assert used[-1] == "uses"
    else:
        assert run["status"] == "failed" and sorted(used) == ["model", "other"], run["error"]
        assert ("复核" in run["error"]) and "uses" not in used
        master.update(passed=True, modelSha256=asset["sha256"])
        runtime.recover(run["run_id"])
        resumed, _ = drive(runtime, run["run_id"], timeout=45)
        assert resumed["status"] == "completed", resumed["error"]
        assert used.count("model") == 2 and used.count("other") == 1 and used[-1] == "uses"
        assert state_of(runtime, run["run_id"])["plan"]["commissionedModels"]["geometry"]["assetId"] == asset["id"]


def test_retry_revises_only_the_unapproved_component_without_passing_it_or_restarting_the_sibling(tmp_path, monkeypatch):
    from core_daemon.workflow.vfx_steps import steps

    part, sibling = [dict(id=k, goal=k, after=[], references=[], locked=False) for k in ("a", "b")]
    sheet = tmp_path / "current.png"
    Image.new("RGB", (4, 4)).save(sheet)
    goal = dict(view={}, goal="own goal", buildId="a" * 64, calls=["private"])
    report = dict(decision="revise", note="own observation", correction="correction", start=0.0, end=0.1)
    seen = dict(heroPath="hero", sheetPath=str(sheet), screenPath="own", mediaReview={**report, "private": "private"},
                issues=[{"what": "own issue", "log": "private"}], totalFrames=3)
    draft = steps.component_output(dict(effect={}, graph={"layers": []}, plan=goal, preview=seen, textures={}, passed=False))
    accepted = dict(b=dict(passed=True, graph={"private": "other component"}))
    state = dict(prompt="together", assembly=dict(components=[part, sibling], category=CATEGORY, design={"color": "test"}),
                 components=accepted)
    logs, result = [], dict(key="a", output=draft)

    def wait(needs, done, make, receive):
        assert done == accepted and make("a")["input"]["name"] == "a"
        assert receive(result) is False

    monkeypatch.setattr(steps.gates, "context", lambda: SimpleNamespace(log=logs.append))
    monkeypatch.setattr(steps.gates, "wait_plan", wait)
    monkeypatch.setattr(steps.gates, "retrying", lambda: False)
    with pytest.raises(Problem):
        steps.wait_components(state)
    assert not logs
    monkeypatch.setattr(steps.gates, "retrying", lambda: True)
    renewed = steps.wait_components(state)
    assert renewed["components"] == accepted and renewed["goto"] == "wait_components"
    assert logs and set(renewed["repairs"]) == {"a"}
    job = steps._component_job({**state, **renewed}, part, accepted)
    assert job["stood"]["retained"] and job["stood"]["issues"] == [{"what": "own issue"}]
    assert job["change"] and job["plan"]["buildId"] == goal["buildId"] and job["plan"]["goal"] == goal["goal"]
    assert "private" not in json.dumps(job) and "assemblyView" not in job and "history" not in job
    assert steps._measured(job)["assessment"] == report
    monkeypatch.setattr(steps.film, "picked", lambda path, frames: {f: Image.new("RGB", (2, 2)) for f in frames if path == "own"})
    assert len(steps._pictures(job)) == 4
    renewed["repairs"]["a"]["change"] = "keep the request"
    assert steps.wait_components({**state, **renewed})["repairs"]["a"]["change"] == "keep the request"
    for missing in ("passed", "timeline", "plan"):
        result["output"] = {k: v for k, v in draft.items() if k != missing}
        with pytest.raises(Problem):
            steps.wait_components(state)


def test_assembly_revision_sends_the_assessment_to_the_director_and_only_selected_frames_to_the_model(store, tmp_path, monkeypatch):
    from core_daemon.workflow.vfx_steps import steps

    parts = [dict(id="g", workflow="model_3d.standard", goal="shape", after=[], references=[], locked=False),
             dict(id="e", goal="time", after=[], references=[], locked=False),
             dict(id="untouched", goal="locked", after=[], references=[], locked=True)]
    sheet = tmp_path / "sheet.png"
    Image.new("RGB", (8, 8)).save(sheet)
    report = {"decision": "revise", "start": 0.1, "end": 0.2, "note": "only the assembly", "correction": "inspect transition"}
    current = dict(totalFrames=10, mediaReview={**report, "path": "private"}, screenPath="rendered", sheetPath=str(sheet),
                   pairs=[{}], differences=[], motion=[], layersPath=None)
    state = dict(prompt="together", change=steps.COMPARE, preview=current, graph={"layers": []},
                 assembly=dict(components=parts, outputs=[], category=CATEGORY, design={"color": "test"}),
                 plan={"goal": "approved change"}, members={}, localIds={})
    monkeypatch.setattr(steps.gates, "context", lambda: SimpleNamespace(store=store, program="test", new_dir=lambda: tmp_path))
    monkeypatch.setattr(steps.gates, "other_workflow", lambda ctx, spec, workflow, given: given)

    def pick(path, frames):
        assert path == "rendered"
        return {f: Image.new("RGB", (8, 8), (f, 0, 0)) for f in frames}

    def ask(current_store, instruction, check, *, files):
        job = json.loads(instruction.rpartition("\n")[2])
        assert job["assessment"] == report and job["goal"] == "approved change"
        assert set(files) == set(job["pictures"]) and "CURRENT ASSEMBLY" in instruction
        assert "REVIEW F2 " in instruction and "REVIEW F7 " in instruction and "(frameNotes)" not in instruction
        for wrong in ({"untouched": "locked"}, {"unknown": "absent"}):
            assert check({"changes": wrong})[1]
        for wrong in ({"e": [0]}, {"g": [10]}, {"g": [-1]}, {"g": [True]}, {"g": ["1"]}):
            assert check({"changes": {"g": "change"}, "frames": wrong})[1]
        result, errors = check({"changes": {"g": "target shape", "e": "target time"}, "frames": {"g": [7, 3, 3]}})
        assert not errors
        return result, []

    monkeypatch.setattr(steps.film, "picked", pick)
    monkeypatch.setattr(steps.designing, "ask", ask)
    assert steps._measured(state)["assessment"] == report
    changes = steps._repair_order(state)
    state["repairs"] = {"g": {**changes["g"], "previous": {"model": {"id": "approved"}}},
                        "e": {**changes["e"], "previous": dict(effect={}, graph={}, textures={}, plan={}, timeline=str(sheet))}}
    model = steps._child_spec(state, parts[0], {})
    assert "target shape" in model["prompt"] and "target time" not in model["prompt"] and "only the assembly" not in model["prompt"]
    extra = json.loads(model["prompt"].rpartition("\n")[2])["additionalReferences"]
    assert extra == [{"picture": 1, "previousAssembly": True},
                     {"picture": 2, "previousAssemblyFrame": 3, "fps": schema.FPS},
                     {"picture": 3, "previousAssemblyFrame": 7, "fps": schema.FPS}]
    assert [Image.open(item["path"]).getpixel((0, 0))[0] for item in model["pictures"]] == [0, 3, 7]
    effect = steps._child_spec(state, parts[1], {})["input"]
    assert effect["change"] == "target time" and "target shape" not in json.dumps(effect)
    assert effect["assemblyView"] == {"timeline": str(sheet)}
    assert steps._review_frames({"mediaReview": {"decision": "accept"}}) == set()
    assert steps._review_frames({**current, "mediaReview": {**report, "start": 0, "end": 1 / schema.FPS}}) == {0, 1, 2}
    monkeypatch.setattr(steps.film, "picked", lambda path, frames: {})
    with pytest.raises(Problem, match="3, 7"):
        steps._child_spec(state, parts[0], {})


def test_model_tasks_cannot_get_a_layer_list_an_unassigned_concept_or_a_standalone_effect_output():
    model = dict(id="name", workflow=schema.MODEL_WORKFLOW, goal="a", after=[], locked=False, references=["image"])
    consumer = dict(id="other", goal="b", after=["name"], locked=False, references=[])
    def check(task, effects, outputs=()):
        schema.assembly(dict(design=fixture("shield")["design"], category=CATEGORY, title="x", components=[task, *effects],
                             outputs=list(outputs)), category=None, color=None, films=False, stills=[], checks=None,
                        sources={"image": {"picture": 1}, "video": {"video": 2}})
    check(model, [consumer])
    for patch in [{"workflow": "other"}, {"concept": "another"}, {"concept": "video", "references": ["video"]},
                  {"layers": ["x"]}, {"concept": ["image"]}]:
        with pytest.raises(schema.SpecError):
            check({**model, **patch}, [consumer])
    with pytest.raises(schema.SpecError, match="after"):
        check(model, [{**consumer, "after": []}])
    with pytest.raises(schema.SpecError, match="outputs"):
        check(model, [consumer], [dict(id="extra", components=["name"])])


def test_a_component_that_is_delivered_alone_has_to_work_alone():
    from core_daemon.vfx import design

    graph = fixture("shield")
    first, second = [row["id"] for row in graph["layers"]][:2]
    belongs = {row["id"]: "rest" for row in graph["layers"]} | {first: "one"}
    out = design.alone(graph, belongs, [{"id": "a", "components": ["one"]}, {"id": "b", "components": ["rest", "one"]}])
    assert [row["id"] for row in out["a"]["layers"]] == [first] and out["b"]["layers"] == graph["layers"]
    tied = {**graph, "layers": [{**row, "follow": second} if row["id"] == first else row for row in graph["layers"]]}
    with pytest.raises(schema.SpecError, match="a 不能单独成立"):
        design.alone(tied, belongs, [{"id": "a", "components": ["one"]}])
    with pytest.raises(schema.SpecError, match="至少要有一个图层"):
        design.alone(graph, belongs, [{"id": "c", "components": ["nobody"]}])
    made_of = {"layers": {ident: part for ident, part in belongs.items() if ident != second}}
    assert design._joined({second: "one"}, graph, made_of) == []
    assert [one.path for wrong in ({}, {second: "other"}, {second: "one", first: "one"}) for one in design._joined(wrong, graph, made_of)] == [
        "components", f"components.{second}", "components"]


# ------------------------------------------------------------------------------------------------- drawn before the design
MOMENTS, DRAW = concept.moments, concept.draw


@pytest.fixture
def drawn_first(world, monkeypatch):
    """The step itself, with somebody who says what is drawn and somebody who draws."""
    design, texture = world.model, world.image

    def model(ctx, instruction, **options):
        if "Say which pictures are drawn" not in instruction:
            return design(ctx, instruction, **options)
        world.planned.append(instruction)
        return {"pictures": copy.deepcopy(world.moments)}

    def image(prompt, task):
        if not task.startswith("vfx-concept:"):
            return texture(prompt, task)
        world.sketched.append((prompt, task))
        return png(150 + len(world.sketched))

    monkeypatch.setattr(concept, "moments", MOMENTS)
    monkeypatch.setattr(concept, "draw", DRAW)
    monkeypatch.setattr(designing, "ask_once", model)
    monkeypatch.setattr(world, "image", image)
    return world


def test_words_alone_are_drawn_first_and_a_person_looks_before_anything_is_designed(runtime, store, world, drawn_first):
    world.moments = [{"seconds": 0.4, "prompt": "it is strongest"}, {"seconds": 0.1, "prompt": "it begins"}, {"seconds": 0.8, "prompt": "it ends"}]
    ident = start(runtime, mode="key")
    asked = pending(runtime, ident)["payload"]
    assert asked["title"] == "效果图" and not world.questions and [item["meta"]["description"] for item in asked["items"]] == ["it begins", "it is strongest", "it ends"]
    assert len({Path(item["imagePath"]).read_bytes() for item in asked["items"]}) == 3
    # The one the model named first is drawn by itself, the others see it; a person sees them as the effect goes.
    drawn = {prompt.partition(" The picture")[0]: [colour(one) for one in shown] for prompt, shown in world.images.shown}
    first = colour(png(151))
    assert drawn["it is strongest"] == [] and drawn["it begins"] == drawn["it ends"] == [first]
    run, rest = drive(runtime, ident)
    assert run["status"] == "completed" and [one["title"] for one in rest] == ["效果图", "效果确认"], run["error"]
    assert world.requested == [[3, 12, 24]]
    assert [item["meta"]["frame"] for item in rest[-1]["items"] if item.get("meta")] == [3, 12, 24]
    # The design sees each of them with its second. It has not to hold itself against them by numbers.
    (question,), (files,) = world.questions, world.files
    labels = [label for label in json.loads(question.rpartition("\n")[2])["pictures"].values()]
    assert [label.partition(",")[0] for label in labels] == ["REFERENCE 1", "REFERENCE 2", "REFERENCE 3"]
    assert ["0.1 s" in labels[0], "0.4 s" in labels[1], "0.8 s" in labels[2]] == [True] * 3 and len(files) == 3
    assert '"referenceChecks"' not in question and "stills" not in json.loads(question.rpartition("\n")[2])


def test_only_the_pictures_a_person_sends_back_are_drawn_anew_after_their_words(runtime, store, world, drawn_first):
    world.moments = [{"seconds": 0.1, "prompt": "it begins"}, {"seconds": 0.4, "prompt": "it is strongest"}]
    ident, rounds = start(runtime, mode="key"), []

    def decide(request):
        if request["title"] != "效果图":
            return {"action": "approve"}
        rounds.append([Path(item["imagePath"]).read_bytes() for item in request["items"]])
        return {"action": "approve"} if len(rounds) == 2 else {"action": "revise", "itemDecisions": {"2": {"accept": False, "note": "thinner at the end"}}}

    run, _ = drive(runtime, ident, decide)
    assert run["status"] == "completed" and len(world.planned) == 1 and len(world.sketched) == 3, run["error"]
    (before, after), again = rounds, world.images.shown[2]
    assert before[0] == after[0] and before[1] != after[1]
    assert again[0].startswith("it is strongest") and "thinner at the end" in again[0] and again[1] == before
    assert after[1] in world.files[0].values() and before[1] not in world.files[0].values()
    # What was asked for there also holds in the rounds that follow.
    assert state_of(runtime, ident)["wishes"] == [{"words": "thinner at the end", "after": 0}]


def test_sending_pictures_back_without_a_word_is_refused_and_asked_again(runtime, store, world, drawn_first):
    ident = start(runtime, mode="key")
    asked = pending(runtime, ident)
    with pytest.raises(Problem, match="请写下要改什么"):
        runtime.resume(ident, {"interruptId": asked["interrupt_id"], "action": "revise"}, "in_app")
    assert len(world.sketched) == 1 and drive(runtime, ident)[0]["status"] == "completed"


def test_without_a_person_the_drawn_pictures_are_gone_by_at_once(runtime, store, world, drawn_first):
    run, asked = drive(runtime, start(runtime))
    assert run["status"] == "completed" and not asked and len(world.sketched) == 1 and len(world.files[0]) == 1, run["error"]


@pytest.mark.parametrize("given", ["picture", "video", "design"])
def test_who_shows_what_is_wanted_gets_nothing_drawn(runtime, store, world, drawn_first, given):
    more = {"picture": lambda: {"attachments": still(store)}, "video": lambda: {"attachments": clip(store)},
            "design": lambda: {"graph": fixture(), "name": "Mine", "category": CATEGORY}}[given]()
    run, _ = drive(runtime, start(runtime, **more, policy={"mode": "auto", "maxRework": 0}))
    assert run["status"] in ("completed", "failed") and not world.planned and not world.sketched


def test_without_anybody_who_draws_the_run_stops_before_it_asks_and_goes_on_later(runtime, store, world, drawn_first):
    chosen, world.images.chosen = world.images.chosen, None
    ident = start(runtime)
    run = wait(runtime, ident)
    assert run["status"] == "failed" and "只有文字时要先画出效果图" in str(run["error"]) and not world.planned and not world.questions
    world.images.chosen = chosen
    runtime.recover(ident)
    assert drive(runtime, ident)[0]["status"] == "completed" and len(world.sketched) == 1


@pytest.mark.parametrize("answer, wrong", [
    ([], "pictures"), ([{"seconds": -1, "prompt": "a"}], "pictures[0].seconds"), ([{"seconds": 0, "prompt": " "}], "pictures[0].prompt"),
    ([{"seconds": 0, "prompt": "a", "style": "b"}], "pictures[0]")])
def test_a_plan_of_pictures_that_cannot_be_drawn_goes_back(answer, wrong):
    assert [one.path for one in concept._checked({"pictures": answer})[1]] == [wrong]


def test_whoever_plans_and_paints_hears_what_the_pictures_are_for_and_nothing_about_their_looks(runtime, store, world, drawn_first):
    drive(runtime, start(runtime, color="#33ccff"))
    (plan,), (painted, _) = world.planned, world.images.shown[0]
    assert '"mainColour":"#33ccff"' in plan and painted.startswith("how it looks ")
    for said in (plan.partition("# Task")[0], painted):
        assert not re.search(r"\b(should|centred|centered|dramatic|cinematic|beautiful|style|background|avoid|at least|at most|typical)\b", said, re.I), said
