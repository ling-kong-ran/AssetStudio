"""The part build graph (owner C): choose, shape, submit + collect, uv, mat, maps, partcheck, partreview.

Only the agent CLI (`agent_step.run_cli`) and the desktop's provider worker are faked. Stores, records, runtime, GLB
files, the program checks and (where it is installed) Blender are real.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
from blender_env import has_blender
from material_fixtures import build_fixture_part
from stage_quality_helpers import make_box_mesh, write_glb_parts
from workflow_fixture import wait_for

from core_daemon import provider_login
from core_daemon import store as store_module
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import agent_step, build, surface
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import RunCtx, WorkflowRuntime
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

ICE = {"tower_body": build_fixture_part("ice_glacier")}
STEEL = {"tower_body": build_fixture_part("metal_painted")}
TRANSMISSION = {"transmissionFactor": 0.9}


class Crash(BaseException):
    """The process dies here: nothing of the node's own handling may run."""


# ------------------------------------------------------------------ harness


class Harness:
    def __init__(self, tmp_path: Path, *, mode: str = "auto", project: str | None = "proj"):
        self.tmp = tmp_path
        self.store = Store(tmp_path / "lib")
        self.runtime = WorkflowRuntime(self.store, workers=2)
        self.records: Records = self.runtime.records
        self.mode, self.project = mode, project
        self.count = 0

    def run_row(self, node: str, component: str = "tower", max_rework: int = 2, root: str | None = None) -> dict:
        self.count += 1
        run_id = f"build-{self.count}"
        policy = {"mode": self.mode, "stops": {}, "maxRework": max_rework, "spendCap": {}}
        return self.records.create_run(
            run_id=run_id,
            project_id=self.project,
            workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
            graph="build",
            status="running",
            component_id=component,
            root_run_id=root or run_id,
            policy=policy,
        )

    def ctx(self, node: str, **kw) -> RunCtx:
        ctx = RunCtx(self.runtime, self.run_row(node, **kw), threading.Event())
        ctx.node_id = node
        return ctx

    @contextmanager
    def node(self, node: str, ctx: RunCtx | None = None, **kw):
        ctx = ctx or self.ctx(node, **kw)
        token = gates.set_context(ctx)
        try:
            yield ctx
        finally:
            gates.reset_context(token)

    def online(self) -> None:
        """What the desktop's poll does: the provider worker counts as connected."""
        self.store.claim("desktop", consumer="provider")

    def offline(self) -> None:
        store_module._PROVIDER_SEEN.pop(str(self.store.root), None)

    def close(self) -> None:
        self.runtime.close()


@pytest.fixture(autouse=True)
def quick_login_checks(monkeypatch):
    """No desktop answers the sign-in check in most tests: it stays open and is not waited for."""
    monkeypatch.setattr(provider_login, "CLAIM_WAIT_S", 0.05)
    monkeypatch.setattr(provider_login, "POLL_S", 0.01)


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path)
    yield h
    h.close()


class FakeAgent:
    """Stands in for `agent_step.run_cli`: the first rule whose needle is in the instruction answers."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.rules: list[tuple[str, object]] = []

    def when(self, needle: str, *replies) -> None:
        self.rules.append((needle, list(replies)))

    def __call__(self, instruction, work_dir, *, cli, scope, timeout, cancel, on_event) -> str:
        work_dir = Path(work_dir)
        call = {
            "instruction": instruction,
            "dir": work_dir,
            "cli": cli,
            "files": sorted(p.name for p in work_dir.iterdir()),
        }
        self.calls.append(call)
        for needle, replies in self.rules:
            if needle in instruction:
                reply = replies.pop(0) if len(replies) > 1 else replies[0]
                if callable(reply):
                    reply = reply(call)
                if isinstance(reply, dict):
                    (work_dir / "result.json").write_text(json.dumps(reply), encoding="utf-8")
                    return json.dumps(reply)
                return reply or ""
        raise AssertionError(f"no rule for: {instruction[:120]}")

    def asked(self, needle: str) -> list[dict]:
        return [c for c in self.calls if needle in c["instruction"]]


@pytest.fixture
def agent(monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(agent_step, "run_cli", fake)
    return fake


def box_glb(path: Path, names=("tower_body",), size=(1.0, 2.0, 1.0), material=None) -> Path:
    parts = []
    for index, name in enumerate(names):
        pos, faces, normals, uvs = make_box_mesh(size, (0.0, 0.0, 0.0))
        parts.append(
            {
                "name": name,
                "positions": pos,
                "faces": faces,
                "normals": normals,
                "uvs": uvs,
                "translation": [index * 3.0, 0, 0],
                "material": 0,
            }
        )
    return write_glb_parts(path, parts, materials=[material] if material else None)


def ice_material() -> dict:
    return {
        "name": "ice",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.6, 0.8, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.1,
        },
        "extensions": {"KHR_materials_transmission": TRANSMISSION},
    }


def part_state(tmp: Path, **over) -> dict:
    sheet = tmp / "sheet.png"
    sheet.write_bytes(b"\x89PNG\r\n\x1a\n")
    isolated = tmp / "isolated.png"
    isolated.write_bytes(sheet.read_bytes())
    state = {
        "component": {
            "id": "tower",
            "label": "炮塔",
            "description": "a gun turret",
            "material": "weathered steel",
            "details": ["a round hatch on top", "two barrels"],
        },
        "contract": {
            "id": "tower",
            "bounds": {"sizeYUp": [1.0, 2.0, 1.0], "centerYUp": [0, 1, 0], "pivotYUp": [0, 1, 0]},
            "budget": {"triangleBudget": 200, "textureBudgetPx": 1024},
        },
        "sheet": {"path": str(sheet)},
        "singlePath": str(isolated),
        "platform": "pc",
        "attempt": 1,
        "tried": [],
    }
    state.update(over)
    return state


def good_shape(tmp: Path, name: str = "shape.glb") -> dict:
    glb = box_glb(tmp / name)
    return {"glbPath": str(glb), "scriptPath": None, **surface.glb_summary(glb)}


def choose_reply(backend: str, reason: str = "因为它更适合"):
    return {"backend": backend, "reason": reason}


# ------------------------------------------------------------------ choose


def test_user_fixed_backend_is_used_without_an_ai_call(harness, agent, tmp_path):
    state = part_state(tmp_path)
    state["component"].update(backend="meshy", backendChoice={"by": "user"})
    harness.online()
    with harness.node("choose"):
        update = build.choose(state)
    assert agent.calls == []
    assert update["backend"] == "meshy"
    assert update["component"]["backendChoice"]["by"] == "user"
    assert build.route_choose({**state, **update}) == "ready"


def test_only_blender_available_needs_no_ai_call(harness, agent, tmp_path):
    harness.offline()
    with harness.node("choose"):
        update = build.choose(part_state(tmp_path))
    assert agent.calls == []
    assert update["backend"] == "blender" and update["component"]["backendChoice"]["reason"]
    assert update["component"]["backendChoice"]["by"] == "agent"
    assert build.route_choose(update) == "shape"


def test_agent_decides_from_facts_and_the_reason_is_kept(harness, agent, tmp_path):
    harness.online()
    ctx = harness.ctx("choose")
    # a finished build of the same project: the agent must see how each backend did before
    harness.records.create_run(
        run_id="old-part",
        project_id="proj",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        graph="build",
        status="completed",
        output={"output": {"backend": "tripo", "review": {"score": 8.5}, "checks": {"score": 9}}, "digest": None},
    )
    agent.when("Decide how the 3D part", choose_reply("tripo", "冰刺的自然形状让它生成底模更省事"))
    with harness.node("choose", ctx):
        update = build.choose(part_state(tmp_path))
    prompt = agent.calls[0]["instruction"]
    assert update["backend"] == "tripo"
    choice = update["component"]["backendChoice"]
    assert choice["by"] == "agent" and choice["reason"] == "冰刺的自然形状让它生成底模更省事"
    assert choice["available"] == ["blender", "tripo", "meshy"]
    facts = json.loads(prompt[prompt.index("{\n") : prompt.index("\nThe part (JSON)")])
    assert facts["pastScoresByBackend"]["tripo"]["meanScore"] == 8.5
    assert facts["providers"]["tripo"]["desktopOnline"] is True
    assert facts["agent"]
    assert build.route_choose({"backend": "tripo"}) == "ready"


def test_no_rule_by_shape_exists(harness, agent, tmp_path):
    harness.online()
    agent.when("Decide how the 3D part", choose_reply("blender"))
    with harness.node("choose"):
        build.choose(part_state(tmp_path))
    texts = [agent.calls[0]["instruction"]]
    texts += [Path(build.__file__).read_text(encoding="utf-8"), Path(surface.__file__).read_text(encoding="utf-8")]
    for text in texts:
        assert "organic" not in text.lower() and "hard surface" not in text.lower()


def test_an_answer_outside_the_candidates_is_sent_back(harness, agent, tmp_path):
    harness.online()
    agent.when("Decide how the 3D part", {"backend": "zbrush", "reason": "x"}, choose_reply("meshy"))
    with harness.node("choose"):
        update = build.choose(part_state(tmp_path))
    assert update["backend"] == "meshy" and len(agent.calls) == 2
    assert "must be one of" in agent.calls[1]["instruction"]


def test_a_backend_that_failed_twice_is_not_offered_again(harness, agent, tmp_path):
    harness.online()
    state = part_state(tmp_path, tried=["blender", "blender", "tripo", "tripo"], backend="blender")
    state["component"]["backendChoice"] = {"by": "agent", "switch": True}
    agent.when("Decide how the 3D part", choose_reply("meshy"))
    with harness.node("choose"):
        update = build.choose(state)
    assert agent.calls == [] and update["backend"] == "meshy"
    assert update["component"]["backendChoice"]["switch"] is False


def test_same_backend_is_kept_on_rework_without_a_new_decision(harness, agent, tmp_path):
    harness.online()
    state = part_state(tmp_path, backend="tripo", tried=["tripo"])
    state["component"]["backendChoice"] = {"by": "agent", "reason": "alt"}
    with harness.node("choose"):
        update = build.choose(state)
    assert agent.calls == [] and update["backend"] == "tripo"


# ------------------------------------------------------------------ shape (Blender backend)


def builder(call: dict) -> str:
    box_glb(call["dir"] / "output.glb")
    (call["dir"] / "build.py").write_text("# the script", encoding="utf-8")
    return "built"


def restart(h: Harness, ctx: RunCtx) -> RunCtx:
    """The same run in a new process: a new context object, whatever the node wrote to its state is gone."""
    again = RunCtx(h.runtime, h.records.run(ctx.run_id), threading.Event())
    again.node_id = ctx.node_id
    return again


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
@pytest.mark.parametrize("primitive", ["box", "cylinder", "sphere"])
def test_direct_primitive_build_skips_agent(harness, agent, tmp_path, primitive):
    state = part_state(tmp_path)
    state["sheet"] = {"direct": True}
    state["component"].update(primitive=primitive, details=["smooth surface"])
    with harness.node("shape"):
        shape = build.shape(state)["shape"]
    assert not agent.calls and shape["parts"] == ["tower"]
    # Game triangle budgets must not reduce the editable master.
    assert shape["triangles"] == {"box": 12, "cylinder": 252, "sphere": 1280}[primitive]
    rich = {**state, "contract": {**state["contract"], "budget": {"triangleBudget": 100_000}}}
    assert build._direct_script(state) == build._direct_script(rich)
    assert Path(shape["glbPath"]).is_file() and Path(shape["scriptPath"]).is_file()
    assert build._direct_script({**state, "attempt": 2}) is None
    assert build._direct_script({**state, "feedback": "adjust the edges"}) is None


def test_shape_builds_grey_named_parts_to_the_contract(harness, agent, tmp_path):
    agent.when("Build the 3D part", builder)
    with harness.node("shape"):
        update = build.shape(part_state(tmp_path))
    prompt = agent.calls[0]["instruction"]
    assert (
        "GREY" in prompt
        and "[1.0, 2.0, 1.0]" in prompt
        and "snake_case" in prompt
        and "editable high-poly master" in prompt
        and "leave game reduction for delivery" in prompt
        and "200 triangles" not in prompt
    )
    assert "a round hatch on top" in prompt and "two barrels" in prompt
    assert {"contract.json", "sheet.png"} <= set(agent.calls[0]["files"]) or "contract.json" in agent.calls[0]["files"]
    shape = update["shape"]
    assert shape["parts"] == ["tower_body"] and shape["triangles"] == 12 and Path(shape["glbPath"]).is_file()
    assert shape["scriptPath"].endswith("build.py")
    assert update["tried"] == ["blender"] and update["backend"] == "blender" and update["checks"]["next"] is None


def test_a_failed_session_becomes_a_fault_instead_of_a_crash(harness, agent, tmp_path):
    agent.when("Build the 3D part", "I could not do it")
    with harness.node("shape"):
        update = build.shape(part_state(tmp_path))
    assert update["shape"]["error"] and "glbPath" not in update["shape"]
    with harness.node("partcheck"):
        checks = surface.partcheck({**part_state(tmp_path), **update})["checks"]
    assert not checks["ok"] and {f["fix"] for f in checks["faults"]} == {"shape"}
    assert build.route_shape(update) == "partcheck"  # there is nothing to unwrap or to paint


def test_a_part_that_is_never_built_stops_the_run_and_the_retry_builds_it(harness, agent, tmp_path):
    agent.when("Build the 3D part", "I could not do it", builder)
    state, ctx = part_state(tmp_path, attempt=3), harness.ctx("shape")  # no rework is left
    with harness.node("shape", ctx), pytest.raises(Problem) as err:
        build.shape(state)
    assert "没有留下建好的模型文件" in str(err.value) and harness.records.doubts(ctx.root_run_id) == []
    with harness.node("shape", restart(harness, ctx)):
        update = build.shape(state)
    assert Path(update["shape"]["glbPath"]).is_file() and len(agent.calls) == 2


def test_a_rework_that_gives_nothing_keeps_the_version_it_was_to_improve(harness, agent, tmp_path):
    agent.when("Build the 3D part", "I could not do it")
    best = {**good_shape(tmp_path, "first.glb"), "attempts": 2, "checks": {"ok": False, "score": 5.0, "issues": ["old fault"]}}
    state = part_state(tmp_path, attempt=3, best=best, backend="blender")
    with harness.node("shape"):
        state.update(build.shape(state))
    with harness.node("partcheck"):
        state.update(surface.partcheck(state))
    _, update, route, ctx = decide(harness, state)
    out = surface.part_output({**state, **update})
    assert route is None and out["glbPath"] == best["glbPath"] and out["attempts"] == 2
    assert out["checks"]["issues"] == ["old fault"]  # still open, and not taken for an improvement
    assert "没有留下建好的模型文件" in harness.records.doubts(ctx.root_run_id)[0]["what"]


def test_a_crashed_session_is_resumed_from_its_folder(harness, agent, tmp_path):
    def dies(call):
        (call["dir"] / "build.py").write_text("# half done", encoding="utf-8")
        (call["dir"] / "notes.md").write_text("open: the hatch", encoding="utf-8")
        raise Crash()

    agent.when("Build the 3D part", dies, builder)
    state = part_state(tmp_path)
    ctx = harness.ctx("shape")
    with harness.node("shape", ctx), pytest.raises(Crash):
        build.shape(state)
    with harness.node("shape", restart(harness, ctx)):
        update = build.shape(state)
    first, second = agent.calls
    assert first["dir"] != second["dir"] and "previous" in second["files"]
    assert "previous/build.py" in second["instruction"] and "previous/notes.md" in second["instruction"]
    assert (second["dir"] / "previous" / "build.py").read_text(encoding="utf-8") == "# half done"
    assert Path(update["shape"]["glbPath"]).parent == second["dir"]


def test_a_second_crash_resumes_from_the_newest_session_that_has_a_script(harness, agent, tmp_path):
    def dies(text):
        def run(call):
            (call["dir"] / "build.py").write_text(text, encoding="utf-8")
            raise Crash()

        return run

    agent.when("Build the 3D part", dies("# first"), dies("# second"), builder)
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    for _ in range(2):
        with harness.node("shape", ctx), pytest.raises(Crash):
            build.shape(state)
        ctx = restart(harness, ctx)
    with harness.node("shape", ctx):
        build.shape(state)
    assert (agent.calls[2]["dir"] / "previous" / "build.py").read_text(encoding="utf-8") == "# second"


def test_a_finished_session_is_not_run_again_after_a_restart(harness, agent, tmp_path):
    agent.when("Build the 3D part", builder)
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    with harness.node("shape", ctx):
        first = build.shape(state)
    with harness.node("shape", restart(harness, ctx)):
        second = build.shape(state)
    assert len(agent.calls) == 1 and second["shape"]["glbPath"] == first["shape"]["glbPath"]


def test_a_rework_gets_the_last_model_the_script_and_the_fixes(harness, agent, tmp_path):
    earlier = good_shape(tmp_path, "earlier.glb")
    script = tmp_path / "earlier_build.py"
    script.write_text("# earlier", encoding="utf-8")
    best = {"glbPath": earlier["glbPath"], "scriptPath": str(script), "attempts": 1}
    agent.when("Build the 3D part", builder)
    with harness.node("shape"):
        build.shape(part_state(tmp_path, attempt=2, feedback="- the hatch is missing", best=best))
    call = agent.calls[0]
    assert {"previous.glb", "previous_build.py"} <= set(call["files"])
    assert "REQUIRED FIXES" in call["instruction"] and "the hatch is missing" in call["instruction"]


def test_an_edit_that_starts_at_a_surface_node_skips_the_geometry():
    assert build.enter({"start": "mat"}) == "mat"
    assert build.enter({"start": "maps", "previous": {"materials": ICE}}) == "maps"
    assert build.enter({"start": "maps", "previous": {}}) == "mat", "there is no recipe to bake yet"
    assert build.enter({"start": "uv"}) == "uv"
    assert build.enter({"start": "shape"}) == "choose" and build.enter({}) == "choose"


def test_a_person_can_send_the_shape_back_with_a_note(harness, tmp_path):
    state = part_state(tmp_path, shape=good_shape(tmp_path))
    update = build.apply_shape(state, {"action": "revise", "note": "make the hatch bigger"})
    assert update["feedback"] == "make the hatch bigger" and update["attempt"] == 2
    assert build.route_shape({**state, **update}) == "shape"
    assert build.apply_shape(state, {"action": "approve"}) == {} and build.route_shape(state) is None


# ------------------------------------------------------------------ submit + collect (provider backends)


class Desktop:
    """The desktop app's provider worker: it polls (which makes it count as online), claims a command and answers it."""

    def __init__(self, h: Harness):
        self.h = h

    def poll(self):
        """The next paid command; sign-in checks on the way are answered with "signed in"."""
        while claim := self.h.store.claim("desktop", consumer="provider"):
            if claim["command"]["type"] != "provider.login":
                return claim
            self.h.store.ack(claim["id"], "desktop", claim["lease"], {"ok": True, "loggedIn": True})
        return None

    def finish(self, claim: dict, glb: Path) -> str:
        record = self.h.store.import_path(glb, name="provider_model", source="test")
        self.h.store.ack(claim["id"], "desktop", claim["lease"], {"ok": True, "asset": {"id": record["id"]}})
        return record["id"]

    def fail(self, claim: dict, code: str = "TIMEOUT", error: str = "needs login") -> None:
        self.h.store.ack(claim["id"], "desktop", claim["lease"], {"ok": False, "code": code, "error": error})


def jobs(h: Harness) -> list[dict]:
    """The paid commands; the free sign-in checks are left out."""
    from contextlib import closing

    with closing(h.store.connect()) as db:
        return [dict(r) for r in db.execute(
            "SELECT id, status, body FROM jobs WHERE json_extract(body,'$.type')='provider.automate' ORDER BY created")]


def signed_in(h: Harness, **sites: bool) -> None:
    """The desktop looked at these websites a moment ago."""
    for provider, answer in sites.items():
        ident = f"look_{provider}_{time.time_ns()}"
        h.store.submit(ident, {"type": "provider.login", "provider": provider})
        claim = h.store.claim("desktop", consumer="provider")
        h.store.ack(ident, "desktop", claim["lease"], {"ok": True, "loggedIn": answer})


def provider_state(tmp: Path, backend: str = "tripo", **over) -> dict:
    from PIL import Image

    crop = tmp / "crop.png"
    Image.new("RGB", (64, 64), (200, 200, 210)).save(crop)
    state = part_state(tmp, backend=backend, tried=[], **over)
    state["component"]["cropPath"] = str(crop)
    state["singlePath"] = str(crop)
    return state


def ask(monkeypatch, *answers) -> list[dict]:
    """The person's answers, in order; an answer can also be a function that does something first. Returns the questions."""
    asked, left = [], list(answers)

    def person(question):
        asked.append(question)
        answer = left.pop(0)
        return {"action": answer() if callable(answer) else answer}

    monkeypatch.setattr(gates, "ask_person", person)
    return asked


@pytest.fixture
def fast_polls(monkeypatch):
    monkeypatch.setattr(build, "POLL_S", 0.02)


def test_only_the_picture_of_the_part_alone_is_ever_sent(harness, tmp_path):
    harness.online()
    state = {**provider_state(tmp_path), "singlePath": None}
    state["conceptPath"] = state["component"]["cropPath"]
    for sheet in ({}, {"path": state["conceptPath"]}):
        with harness.node("submit"), pytest.raises(Problem) as err:
            build.submit({**state, "sheet": sheet})
        assert err.value.code == "WORKFLOW_PART_IMAGE_REQUIRED"
    assert not jobs(harness)
    assert build.route_ready({**state, "ready": True}) == "picture"
    assert build.route_ready({**provider_state(tmp_path), "ready": True}) == "submit"


# ------------------------------------------------------------------ the single picture a website needs


class Painter:
    """The image channel of the settings."""

    def __init__(self, monkeypatch, *pictures):
        from core_daemon import ai_keys

        self.pictures, self.prompts = list(pictures), []
        monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: {
            "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})
        monkeypatch.setattr(ai_keys, "generate_conditioned_image", self.generate)

    def generate(self, store, prompt, refs, **kwargs):
        self.prompts.append(prompt)
        picture = self.pictures.pop(0)
        if isinstance(picture, Exception):
            raise picture
        return {"imageBytes": picture, "channelName": "fake", "model": "fake"}


def png(color) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_a_missing_picture_is_drawn_once_and_kept_with_the_part(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, png((10, 20, 30)))
    state, ctx = {**provider_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    with harness.node("picture", ctx):
        update = build.picture(state)
    with harness.node("picture", restart(harness, ctx)):
        assert build.picture(state) == update
    assert len(painter.prompts) == 1 and "a gun turret" in painter.prompts[0]
    assert build._part_reference({**state, **update}) == Path(update["singlePath"])
    with harness.node("partcheck"):
        part = surface.candidate_part({**state, **update, "shape": good_shape(tmp_path)})
    assert build._part_reference({**part_state(tmp_path), "singlePath": None, "previous": part}) == Path(update["singlePath"])


def test_a_change_reaches_the_picture_and_the_website_and_is_drawn_once(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, png((10, 20, 30)), png((40, 50, 60)))
    refs = []
    from core_daemon import ai_keys

    monkeypatch.setattr(ai_keys, "generate_conditioned_image", lambda store, prompt, given, **kw: (
        refs.append([Path(p).name for p in given]), painter.generate(store, prompt, given, **kw))[1])
    before = tmp_path / "before.png"
    before.write_bytes(png((1, 2, 3)))
    state = {**provider_state(tmp_path), "singlePath": None, "previous": {"glbPath": "x", "singlePath": str(before)}}
    state["component"]["description"] = "turret " * 200
    assert build._part_reference(state) == before, "nothing is to change: the picture there is serves again"
    state["request"] = "make the barrel twice as long"
    ctx = harness.ctx("picture")
    assert build.route_ready({**state, "ready": True}) == "picture"
    for _ in (1, 2):
        with harness.node("picture", restart(harness, ctx) if _ == 2 else ctx):
            drawn = build.picture(state)
    assert len(painter.prompts) == 1 and state["request"] in painter.prompts[0] and refs[0][-1] == "before.png"
    state.update(drawn)
    assert state["request"] in build._command(state, "tripo", True)["prompt"]
    # The check refuses that version: what is wrong with it comes on top, in a picture of its own.
    with harness.node("partcheck"):
        state["best"] = surface.candidate_part({**state, "shape": good_shape(tmp_path)})
        state.update(surface.prepare_rework(state, "shape", "the muzzle is closed", "checks"))
    assert build.route_ready({**state, "ready": True}) == "picture"
    with harness.node("picture", ctx):
        again = build.picture(state)
    assert again["singlePath"] != drawn["singlePath"] and len(painter.prompts) == 2
    for text in (painter.prompts[1], build._command({**state, **again}, "tripo", True)["prompt"]):
        assert state["request"] in text and "the muzzle is closed" in text


def test_the_same_fault_found_twice_gets_a_new_picture_each_time(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, *(png((shade, 0, 0)) for shade in (50, 100, 150)))
    state, ctx = {**provider_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    for attempt in (1, 2, 3):
        for _ in ("the attempt", "its retry"):
            with harness.node("picture", ctx):
                drawn = build.picture(state)
            assert len(painter.prompts) == attempt
        state.update(drawn, shape=good_shape(tmp_path), checks=failing(tmp_path, fault("names", "shape"))["checks"])
        with harness.node("partcheck"):
            decision = surface.judge_partcheck({**state, "attempt": 1})
            state.update(surface.apply_partcheck(state, {**decision, "sourceChannel": "autopilot"}))
        assert state["feedback"] == "- names is wrong" and state["attempt"] == attempt + 1 and state["singlePath"] is None


def test_a_website_is_still_offered_for_a_changed_part_when_somebody_can_draw_it(harness, monkeypatch, tmp_path):
    from core_daemon import agent_cli, ai_keys

    Painter(monkeypatch)
    signed_in(harness, tripo=True)
    harness.online()
    state = {**provider_state(tmp_path), "request": "a longer barrel"}
    state = {**state, "previous": {"glbPath": "x", "singlePath": state["singlePath"]}, "singlePath": None}
    with harness.node("choose") as ctx:
        assert "tripo" in build.gather_facts(ctx, state)["available"]
        monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: None)
        monkeypatch.setattr(agent_cli, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
        assert build.gather_facts(ctx, state)["available"] == ["blender"]


def test_a_picture_that_cannot_be_drawn_stops_the_part_with_the_reason(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, Problem(402, "quota used up"), b"no picture", png((10, 20, 30)))
    state, ctx = {**provider_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    with harness.node("picture", ctx), pytest.raises(Problem, match="quota used up"):
        build.picture(state)
    with harness.node("picture", ctx), pytest.raises(Problem):
        build.picture(state)
    asked = ask(monkeypatch, "approve")  # that answer came, so it may have been billed
    monkeypatch.setattr(gates, "task_id", lambda: "t")
    with harness.node("picture", ctx):
        assert Path(build.picture(state)["singlePath"]).is_file()
    assert len(painter.prompts) == 3 and "可能已经计费" in asked[0]["summary"] and jobs(harness) == []


def test_nobody_to_draw_the_picture_stops_and_never_changes_the_builder(harness, monkeypatch, tmp_path):
    from core_daemon import agent_cli, ai_keys

    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
    with harness.node("picture") as ctx, pytest.raises(Problem) as err:
        build.picture({**provider_state(tmp_path), "singlePath": None})
    assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "Tripo" in str(err.value) and "炮塔" in str(err.value)
    assert jobs(harness) == [] and harness.records.doubts(ctx.root_run_id) == []


def test_submit_queues_exactly_one_task_without_tracking_provider_credits(harness, tmp_path):
    harness.online()
    state = provider_state(tmp_path)
    ctx = harness.ctx("submit")
    with harness.node("submit", ctx):
        update = build.submit(state)
        again = build.submit(state)
    assert update["task"] == again["task"] and update["tried"] == ["tripo"]
    (job,) = jobs(harness)
    command = json.loads(job["body"])
    assert command["type"] == "provider.automate" and command["provider"] == "tripo"
    assert Path(command["imagePath"]).name == "crop.png" and "a gun turret" in command["prompt"]
    assert job["id"] == update["task"]["jobId"] and "tower" in job["id"] and "_1_" in job["id"]
    assert harness.records.spent(ctx.root_run_id) == {}


def test_a_process_killed_between_queueing_and_recording_never_pays_twice(harness, monkeypatch, tmp_path):
    harness.online()
    state, ctx = provider_state(tmp_path), harness.ctx("submit")
    real_submit, queued = harness.store.submit, []
    raised = []
    real_once = RunCtx.once

    def spy_once(self, key, action):
        try:
            return real_once(self, key, action)
        except gates.Unsure as exc:
            raised.append(exc.key)
            raise

    def dies_after_queueing(ident, command):
        if command["type"] == "provider.login":
            return real_submit(ident, command)
        queued.append(ident)
        real_submit(ident, command)
        raise Crash()

    monkeypatch.setattr(RunCtx, "once", spy_once)
    monkeypatch.setattr(harness.store, "submit", dies_after_queueing)
    with harness.node("submit", ctx), pytest.raises(Crash):
        build.submit(state)
    assert len(jobs(harness)) == 1 and harness.records.once_get(ctx.run_id, "submit:tower:1:1")["state"] == "started"

    def no_second(ident, command):
        if command["type"] != "provider.login":
            pytest.fail("a second paid submit")
        return real_submit(ident, command)

    monkeypatch.setattr(harness.store, "submit", no_second)
    with harness.node("submit", restart(harness, ctx)):
        update = build.submit(state)
    assert raised == ["submit:tower:1:1"]
    assert len(jobs(harness)) == 1 and update["task"]["jobId"] == queued[0]
    assert harness.records.once_get(ctx.run_id, "submit:tower:1:1")["state"] == "done"
    with harness.node("submit", restart(harness, ctx)):
        assert build.submit(state)["task"] == update["task"]


def test_a_kill_before_anything_was_queued_submits_once(harness, monkeypatch, tmp_path):
    harness.online()
    state, ctx = provider_state(tmp_path), harness.ctx("submit")
    real_submit = harness.store.submit

    def dies_first(ident, command):
        if command["type"] == "provider.login":
            return real_submit(ident, command)
        raise Crash()

    monkeypatch.setattr(harness.store, "submit", dies_first)
    with harness.node("submit", ctx), pytest.raises(Crash):
        build.submit(state)
    assert jobs(harness) == []
    monkeypatch.setattr(harness.store, "submit", real_submit)
    with harness.node("submit", restart(harness, ctx)):
        build.submit(state)
    assert len(jobs(harness)) == 1


def test_an_offline_website_is_put_to_the_person_even_in_an_unattended_run(harness, monkeypatch, tmp_path):
    harness.offline()
    state, ctx = provider_state(tmp_path), harness.ctx("ready")
    asked = ask(monkeypatch, "approve", "fallback")
    with harness.node("ready", ctx):
        update = build.ready(state)
    assert len(asked) == 2 and all(q["personOnly"] and "桌面版没有在线" in q["summary"] for q in asked)
    assert [o["action"] for o in asked[0]["options"]] == ["approve", "fallback", "abort"]
    assert "积分" not in asked[0]["summary"]  # nothing was started yet
    assert jobs(harness) == [] and update["backend"] == "blender" and not update.get("task")
    assert update["component"]["backendChoice"]["failed"] == ["tripo"]
    assert build.route_ready({**state, **update}) == "shape"
    (doubt,) = harness.records.doubts(ctx.root_run_id)
    assert doubt["componentId"] == "tower" and "tripo" in doubt["what"] and "blender" in doubt["what"]


def test_the_builder_that_was_chosen_goes_on_as_soon_as_it_can(harness, monkeypatch, tmp_path):
    harness.offline()
    state = provider_state(tmp_path)
    ask(monkeypatch, lambda: harness.online() or "approve")
    with harness.node("ready") as ctx:
        update = build.ready(state)
    assert update == {"ready": True} and build.route_ready({**state, **update}) == "submit"
    assert harness.records.doubts(ctx.root_run_id) == []


def test_collect_waits_for_the_recorded_job_again_after_a_restart(harness, tmp_path, fast_polls):
    desktop, state = Desktop(harness), provider_state(tmp_path)
    harness.online()
    with harness.node("submit"):
        task = build.submit(state)["task"]
    state["task"] = task
    claim = desktop.poll()
    assert claim["id"] == task["jobId"]
    first, second = harness.ctx("collect"), harness.ctx("collect")
    box_glb(tmp_path / "provider.glb", size=(10.0, 20.0, 10.0))
    errors = []

    def run(ctx, out):
        with harness.node("collect", ctx):
            try:
                out.append(build.collect(state))
            except BaseException as exc:  # noqa: BLE001 - the thread reports to the test
                errors.append(exc)

    out1: list = []
    t1 = threading.Thread(target=run, args=(first, out1))
    t1.start()
    time.sleep(0.2)
    first.cancel.set()
    t1.join(10)
    assert [type(e).__name__ for e in errors] == ["Cancelled"]
    assert harness.store.job(task["jobId"])["status"] == "dispatched"  # a running task cannot be taken back
    out2: list = []
    t2 = threading.Thread(target=run, args=(second, out2))
    t2.start()
    time.sleep(0.2)
    assert t2.is_alive()
    asset_id = desktop.finish(claim, tmp_path / "provider.glb")
    t2.join(20)
    shape = out2[0]["shape"]
    assert len(jobs(harness)) == 1 and shape["assetId"] == asset_id and Path(shape["glbPath"]).is_file()
    from core_daemon.delivery_audit import audit_delivery

    size = audit_delivery(Path(shape["glbPath"]))["bounds"]["size"]
    assert max(size) == pytest.approx(2.0, rel=0.01) and shape["parts"] == ["tower_body"]
    assert build.route_collect({**state, **out2[0]}) == "uv"


def test_cancel_withdraws_a_command_nobody_has_claimed(harness, tmp_path, fast_polls):
    state = provider_state(tmp_path)
    harness.online()
    with harness.node("submit"):
        task = build.submit(state)["task"]
    state["task"] = task
    ctx = harness.ctx("collect")
    errors = []

    def run():
        with harness.node("collect", ctx):
            try:
                build.collect(state)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.2)
    ctx.cancel.set()
    thread.join(10)
    assert [type(e).__name__ for e in errors] == ["Cancelled"]
    job = harness.store.job(task["jobId"])
    assert job["status"] == "failed" and job["result"]["code"] == "WITHDRAWN"
    assert Desktop(harness).poll() is None


def collecting(h: Harness, tmp_path: Path, answer: dict | None = None) -> dict:
    """A part whose task was handed to the desktop, and what the desktop answered."""
    h.online()
    state = provider_state(tmp_path)
    with h.node("submit"):
        state["task"] = build.submit(state)["task"]
    if answer:
        claim = Desktop(h).poll()
        h.store.ack(claim["id"], "desktop", claim["lease"], {"ok": False, **answer})
    return state


def test_a_command_the_desktop_never_claims_is_withdrawn_and_put_to_the_person(harness, tmp_path, monkeypatch, fast_polls):
    monkeypatch.setattr(build, "CLAIM_WAIT_S", 0.1)
    state = collecting(harness, tmp_path)
    asked = ask(monkeypatch, "approve")
    with harness.node("collect") as ctx:
        update = build.collect(state)
    assert harness.store.job(state["task"]["jobId"])["result"]["code"] == "WITHDRAWN"
    (question,) = asked
    assert question["personOnly"] and "桌面版没有接任务" in question["summary"] and "积分" not in question["summary"]
    assert Desktop(harness).poll() is None, "nobody can take it any more, whatever the person answers"
    # Trying again is with the same website.
    assert update == {"task": None, "shape": {}} and build.route_collect({**state, **update}) == "ready"
    assert harness.records.doubts(ctx.root_run_id) == []


@pytest.mark.parametrize("answer, charged", [
    ({"code": "LOGIN_REQUIRED", "error": "not signed in", "submitted": False}, False),
    ({"code": "TIMEOUT", "error": "late", "submitted": True}, True),
    ({"code": "OUTCOME_UNKNOWN", "error": "window closed"}, True),
])
def test_a_failed_task_is_put_to_the_person_who_hears_whether_credits_may_be_gone(
    harness, tmp_path, monkeypatch, fast_polls, answer, charged
):
    state = collecting(harness, tmp_path, answer)
    asked = ask(monkeypatch, "fallback")
    with harness.node("collect") as ctx:
        update = build.collect(state)
    (question,) = asked
    assert question["personOnly"] and answer["error"] in question["summary"]
    assert ("可能已经扣了 Tripo 的积分，重试会重新生成，再扣一次" in question["summary"]) is charged
    assert update["backend"] in ("blender", "meshy") and update["task"] is None
    assert answer["error"] in harness.records.doubts(ctx.root_run_id)[0]["what"]
    assert harness.records.spent(ctx.root_run_id) == {} and len(jobs(harness)) == 1


def lapse(h: Harness, job_id: str) -> None:
    """The desktop has not been heard of for a while."""
    with h.store.write() as db:
        db.execute("UPDATE jobs SET until=0 WHERE id=?", (job_id,))


def until_asked(h: Harness, ctx, state: dict, monkeypatch) -> None:
    """Runs `collect` up to its question. LangGraph leaves the node there, and runs it again for the answer."""
    def stops(question):
        raise Crash()

    monkeypatch.setattr(gates, "ask_person", stops)
    with h.node("collect", ctx), pytest.raises(Crash):
        build.collect(state)


def test_a_model_that_arrives_while_the_question_stands_is_used(harness, tmp_path, monkeypatch, fast_polls):
    monkeypatch.setattr(build, "LOST_LEASE_S", 0.0)
    state, ctx = collecting(harness, tmp_path), harness.ctx("collect")
    claim = Desktop(harness).poll()
    lapse(harness, claim["id"])
    until_asked(harness, ctx, state, monkeypatch)
    Desktop(harness).finish(claim, box_glb(tmp_path / "provider.glb"))
    asked = ask(monkeypatch, "approve")
    with harness.node("collect", restart(harness, ctx)):
        assert Path(build.collect(state)["shape"]["glbPath"]).is_file()
    assert len(asked) == 1 and "断开" in asked[0]["summary"] and len(jobs(harness)) == 1
    assert "先取这次的结果" in asked[0]["summary"] and "重试会重新生成" not in asked[0]["summary"]


def test_a_task_that_stays_lost_after_the_answer_is_given_up(harness, tmp_path, monkeypatch, fast_polls):
    monkeypatch.setattr(build, "LOST_LEASE_S", 0.0)
    state = collecting(harness, tmp_path)
    lapse(harness, Desktop(harness).poll()["id"])
    asked = ask(monkeypatch, "approve")
    with harness.node("collect"):
        assert build.collect(state) == {"task": None, "shape": {}} and len(asked) == 1


@pytest.mark.parametrize("over", ["lease", "time"])
def test_after_done_the_task_the_desktop_still_runs_is_waited_for(runtime_flow, tmp_path, monkeypatch, fast_polls, over):
    """The desktop was silent for a while, or slow. A second task would pay for the part twice."""
    h, desktop = runtime_flow, Desktop(runtime_flow)
    h.online()
    run_id = start_part(h, tmp_path, "key")
    claim = wait_for(desktop.poll)
    if over == "lease":
        monkeypatch.setattr(build, "LOST_LEASE_S", 0.1)
        lapse(h, claim["id"])
    else:
        monkeypatch.setattr(build, "TOTAL_WAIT_S", -120.0)
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    assert ("断开" if over == "lease" else "超时") in pending["summary"]
    assert "先取这次的结果" in pending["summary"] and "重试会重新生成" not in pending["summary"]
    h.store.renew(claim["id"], "desktop", claim["lease"])
    monkeypatch.setattr(build, "TOTAL_WAIT_S", 1800.0)
    h.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "approve"}, "in_app")
    time.sleep(0.5)
    assert h.records.run(run_id)["status"] == "running" and len(jobs(h)) == 1 and desktop.poll() is None
    desktop.finish(claim, box_glb(tmp_path / "provider.glb"))
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    assert digest_of(h, run_id) == {"backend": "tripo", "glb": True, "task": True} and len(jobs(h)) == 1


@pytest.mark.parametrize("arrived", [False, True])
def test_another_way_is_taken_at_once_whatever_the_desktop_does(harness, tmp_path, monkeypatch, fast_polls, arrived):
    monkeypatch.setattr(build, "LOST_LEASE_S", 0.0)
    state, ctx = collecting(harness, tmp_path), harness.ctx("collect")
    claim = Desktop(harness).poll()
    lapse(harness, claim["id"])
    until_asked(harness, ctx, state, monkeypatch)
    if arrived:
        Desktop(harness).finish(claim, box_glb(tmp_path / "provider.glb"))
    else:
        harness.store.renew(claim["id"], "desktop", claim["lease"])
    ask(monkeypatch, "fallback")
    monkeypatch.setattr(build, "_wait_job", lambda *a: pytest.fail("the answer is not followed by another wait"))
    with harness.node("collect", restart(harness, ctx)):
        update = build.collect(state)
    assert update["backend"] != "tripo" and update["task"] is None and not update["shape"] and len(jobs(harness)) == 1


# ------------------------------------------------------------------ signed in or not


@pytest.mark.parametrize("sites, expected", [
    ({"tripo": True, "meshy": False}, ["blender", "tripo"]),
    ({"tripo": False, "meshy": True}, ["blender", "meshy"]),
    ({"tripo": True, "meshy": True}, ["blender", "tripo", "meshy"]),
    ({"tripo": False, "meshy": False}, ["blender"]),
])
def test_only_the_websites_the_user_is_signed_in_to_are_offered(harness, agent, tmp_path, sites, expected):
    signed_in(harness, **sites)
    agent.when("Decide how the 3D part", choose_reply("blender"))
    ctx = harness.ctx("choose")
    with harness.node("choose", ctx):
        update = build.choose(part_state(tmp_path))
    assert update["component"]["backendChoice"]["available"] == expected
    assert len(agent.calls) == (len(expected) > 1)
    logs = " ".join(e["payload"].get("text", "") for e in harness.records.events(ctx.root_run_id) if e["kind"] == "log")
    assert ("Tripo" in logs, "Meshy" in logs) == (not sites["tripo"], not sites["meshy"])


def test_a_website_that_keeps_failing_is_not_offered(harness, agent, tmp_path):
    signed_in(harness, tripo=True, meshy=False)
    desktop = Desktop(harness)
    for n in range(provider_login.FAILURES_TO_REST):
        harness.store.submit(f"old{n}", {"type": "provider.automate", "provider": "tripo"})
        desktop.fail(desktop.poll(), "TIMEOUT", "no export button")
    with harness.node("choose"):
        assert build.choose(part_state(tmp_path))["component"]["backendChoice"]["available"] == ["blender"]


def test_a_part_chosen_for_a_signed_out_website_asks_before_anything_is_submitted(harness, monkeypatch, tmp_path):
    signed_in(harness, tripo=False, meshy=True)
    asked = ask(monkeypatch, lambda: signed_in(harness, tripo=True) or "approve")
    monkeypatch.setattr(provider_login, "check", lambda store, provider, fresh=False, cancel=None: fresh)
    with harness.node("ready") as ctx:
        assert build.ready(provider_state(tmp_path)) == {"ready": True}
    assert len(asked) == 1 and "没有登录 Tripo" in asked[0]["summary"]
    assert jobs(harness) == [] and harness.records.doubts(ctx.root_run_id) == []


# ------------------------------------------------------------------ provider flow through the real runtime


def provider_definition() -> WorkflowDefinition:
    keep = ("choose", "shape", "ready", "picture", "submit", "collect")
    nodes = [n for n in build.part_nodes() if n.id in keep]
    nodes += [NodeSpec(n, n, "high", "program", fn=lambda state: {}) for n in ("uv", "partcheck")]

    def digest(state: dict) -> dict:
        shape = state.get("shape") or {}
        summary = json.dumps(
            {"backend": state.get("backend"), "glb": bool(shape.get("glbPath")), "task": bool(state.get("task"))}
        )
        return {"assetId": None, "summary": summary, "passed": True}

    graph = GraphSpec(name="build", state=surface_state(), entry="choose", nodes=nodes, enter=build.enter, enters=("uv",))
    return WorkflowDefinition(
        id="model_3d.standard", domain="model_3d",
        label="part",
        graphs={"build": graph},
        main="build",
        stages=(StageSpec("high", "High"),),
        digest=digest,
    )


def surface_state():
    from core_daemon.workflow.model3d.state import PartState

    return PartState


@pytest.fixture
def runtime_flow(harness, agent):
    registry.register(provider_definition())
    agent.when("Build the 3D part", builder)
    yield harness
    registry.unregister("model_3d.standard")


def start_part(h: Harness, tmp: Path, mode: str):
    state = provider_state(tmp)
    state["component"]["backendChoice"] = {"by": "user"}
    policy = {"mode": mode, "stops": {}, "maxRework": 2, "spendCap": {}}
    run = h.runtime.start("model_3d.standard", state, policy=policy)
    return run["run_id"]


def digest_of(h: Harness, run_id: str) -> dict:
    return json.loads(h.runtime.detail(run_id)["digest"]["summary"])


def test_offline_provider_asks_a_person_and_the_fallback_answer_builds_with_blender(runtime_flow, tmp_path):
    h = runtime_flow
    h.offline()
    run_id = start_part(h, tmp_path, "key")
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    assert pending["kind"] == "manual_action" and "Tripo" in pending["title"]
    h.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "fallback"}, "in_app")
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    assert digest_of(h, run_id) == {"backend": "blender", "glb": True, "task": False}
    assert jobs(h) == [] and len(h.records.doubts(run_id)) == 1


def test_offline_provider_then_login_continues_with_the_same_provider(runtime_flow, tmp_path):
    h, desktop = runtime_flow, Desktop(runtime_flow)
    h.offline()
    run_id = start_part(h, tmp_path, "key")
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    desktop.poll()  # the person starts the desktop app
    box_glb(tmp_path / "provider.glb", size=(5.0, 10.0, 5.0))
    h.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "approve"}, "in_app")
    claim = wait_for(desktop.poll)
    desktop.finish(claim, tmp_path / "provider.glb")
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    assert digest_of(h, run_id) == {"backend": "tripo", "glb": True, "task": True}
    assert len(jobs(h)) == 1


def test_an_unattended_run_waits_for_the_person_too(runtime_flow, tmp_path):
    h = runtime_flow
    h.offline()
    run_id = start_part(h, tmp_path, "auto")
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    assert jobs(h) == [] and h.records.doubts(run_id) == []
    h.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "fallback"}, "in_app")
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    assert digest_of(h, run_id)["backend"] == "blender" and jobs(h) == []


def test_the_picture_is_only_paid_for_once_the_website_can_take_it(runtime_flow, monkeypatch, tmp_path):
    h, desktop = runtime_flow, Desktop(runtime_flow)
    painter = Painter(monkeypatch, png((10, 20, 30)))
    h.offline()
    state = {**provider_state(tmp_path), "singlePath": None}
    state["component"]["backendChoice"] = {"by": "user"}
    policy = {"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
    run_id = h.runtime.start("model_3d.standard", state, policy=policy)["run_id"]
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    assert painter.prompts == []
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    desktop.poll()
    h.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "approve"}, "in_app")
    claim = wait_for(desktop.poll)
    assert len(painter.prompts) == 1 and Path(claim["command"]["imagePath"]).name == "original.png"
    box_glb(tmp_path / "provider.glb")
    desktop.finish(claim, tmp_path / "provider.glb")
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    assert digest_of(h, run_id) == {"backend": "tripo", "glb": True, "task": True} and len(painter.prompts) == 1


# ------------------------------------------------------------------ mat


def unwrapped_state(tmp: Path, **over) -> dict:
    glb = box_glb(tmp / "unwrapped.glb", material=ice_material())
    return part_state(tmp, backend="blender", shape=good_shape(tmp), unwrapped={"glbPath": str(glb)}, **over)


def test_review_routes_finish_defects_without_geometry_rebuild():
    items = [{"id": "a", "kind": "mat", "text": "finish"}]
    raw = {"score": 9.2, "checklist": [{"id": "a", "present": "no", "note": "wrong colour"}],
           "issues": ["a nearby part appears in the crop"]}
    assert surface._targets(surface._review_faults(surface._check_review(raw, items)), {}) == ["mat"]
    raw["checklist"][0]["present"] = "yes"
    raw["issues"] = [{"from": "mat", "what": "reduce roughness on the polished band"}]
    checked = surface._check_review(raw, items)
    assert not checked["accept"]
    assert surface._targets(surface._review_faults(checked), {}) == ["mat"]
    raw["issues"][0]["from"] = "unknown"
    with pytest.raises(ValueError):
        surface._check_review(raw, items)


def test_route_mixed_detail_failures_to_their_own_step():
    items = [{"id": "a", "kind": "shape", "text": "painted pattern"},
             {"id": "b", "kind": "shape", "text": "raised rim"},
             {"id": "m", "kind": "mat", "text": "finish"}]
    rows = [{"id": "a", "present": "no", "fix": "mat"},
            {"id": "b", "present": "yes"}, {"id": "m", "present": "no", "fix": "shape"}]
    raw = {"score": 8, "checklist": rows}
    checked = surface._check_review(raw, items)
    assert surface._targets(surface._review_faults(checked), {}) == ["mat"]
    rows[1]["present"] = "no"
    checked = surface._check_review(raw, items)
    faults = surface._review_faults(checked)
    assert surface._targets(faults, {}) == ["shape", "mat"]
    state = {"component": {"id": "component"}, "review": {**checked, "next": "shape"},
             "feedback": surface._feedback(faults, ["shape"])}
    instruction = surface._mat_instruction(state, ["domain"])
    assert "painted pattern" in instruction and "raised rim" not in instruction
    rows.append(rows[0])
    with pytest.raises(ValueError):
        surface._check_review(raw, items)
    rows.pop()
    rows[0]["fix"] = "bad"
    with pytest.raises(ValueError):
        surface._check_review(raw, items)


def test_outer_visual_rework_cannot_multiply_inner_budget(monkeypatch):
    monkeypatch.setattr(surface, "_max_rework", lambda: 2)
    review = {"score": 8, "accept": False, "corrections": [{"from": "mat", "what": "too shiny"}]}
    state = {"assemblyRevision": 1, "previous": {"glbPath": "prior.glb"}, "review": review}
    assert surface.judge_partreview(state)["action"] == "approve"
    assert not review["accept"]
    state["checks"] = {"ok": False, "faults": [surface.fault("uv", "folded", "uv")]}
    assert surface.judge_partcheck(state)["action"] == "revise"
    assert surface.judge_partreview({**state, "assemblyRevision": 0})["action"] == "revise"
    assert surface.judge_partreview({**state, "previous": None})["action"] == "revise"


def test_contract_aspect_conflict_is_kept_for_assembly_without_rebuilding_the_same_box():
    review = surface._check_review({"score": 8.0, "checklist": [],
                                    "issues": [{"from": "placement", "what": "contract too tall"}]}, [])
    assert not review["accept"]
    assert surface._review_faults(review)[0]["fix"] == "placement"
    assert surface.judge_partreview({"review": review})["action"] == "approve"


def test_uncertain_calibration_penalty_does_not_depend_on_mesh_count():
    warning = surface.fault("concept", "crop", "mat", "warning")
    assert surface._program_score([warning] * 100) == surface._program_score([warning]) < 10
    assert surface._program_score([surface.fault("concept", "bad", "mat")] * 2) == 4


def test_unregistered_crop_needs_independent_material_review():
    gate = {"registration": "extent_only", "parts": {"surface": {"pixels": 112}},
            "failedParts": [{"part": "surface", "metrics": {"deltaE": 48}}]}
    state = {"component": {"id": "part"}, "textured": {"concept": gate},
             "best": {"checks": {"concept": gate}}}
    assert surface._earlier_faults(state)[0]["severity"] == "warning"
    item = surface._checklist(state)[-1]
    assert item["id"] == "surface_match" and item["kind"] == "mat"
    answer = {"score": 9, "checklist": [{"id": "surface_match", "present": "no", "note": "wrong finish"}]}
    review = surface._check_review(answer, [item])
    assert not review["accept"] and surface._review_faults(review)[0]["fix"] == "mat"
    del gate["registration"]
    assert surface._earlier_faults(state)[0]["severity"] == "error"


def test_partial_palette_requires_explicit_surface_assignment_and_drops_stale_proximity():
    layer = STEEL["tower_body"]["layers"][0]
    stale = {"layers": [{**layer, "mask": {"source": "near_part", "parts": ["removed"]}}]}
    parts = ["stable", "new", "close"]
    groups = surface._recipe_groups(parts, {"stable": STEEL["tower_body"], "removed": stale, "close": stale})
    assert [g["indices"] for g in groups] == [[0]]
    add = {"indices": [1, 2], "copyGroup": 0}
    result = surface._revise_recipe({"additions": [add]}, parts, groups)
    assert result["stable"] == result["new"] == result["close"]
    for wrong in ({"indices": [1]}, {"indices": [0, 1, 2]}, {"copyGroup": True}, {"copyGroup": 1}):
        with pytest.raises(ValueError):
            surface._revise_recipe({"additions": [{**add, **wrong}]}, parts, groups)


def test_revision_edits_only_targeted_palette_and_revalidates_every_layer():
    parts = ["a", "b", "c"]
    layer = {**STEEL["tower_body"]["layers"][0], "roughness": 0.45}
    baseline = {"layers": [layer]}
    other = {"layers": [{**layer, "roughness": 0.35}]}
    groups = surface._recipe_groups(parts, {"a": baseline, "b": other, "c": baseline})
    assert [g["indices"] for g in groups] == [[0, 2], [1]]
    edit = {"group": 0, "layer": 0, "set": {"roughness": 0.7}}
    result = surface._revise_recipe({"edits": [edit]}, parts, groups)
    assert result["a"] == result["c"] and result["a"]["layers"][0]["roughness"] == 0.7
    assert result["b"]["layers"][0]["roughness"] == 0.35 and layer["roughness"] == 0.45
    for change in ([], [edit, edit], [{**edit, "layer": -1}], [{**edit, "group": True}],
                   [{**edit, "set": {"roughness": 2}}], [{**edit, "set": {"type": "noise"}}]):
        with pytest.raises(ValueError):
            surface._revise_recipe({"edits": change}, parts, groups)


def test_grouped_recipe_is_explicit_and_validated():
    keys = ["mount:paint", "panel:paint"]
    stack = STEEL["tower_body"]
    nested = {**stack, "layers": [{"type": layer["type"],
               "params": {k: v for k, v in layer.items() if k != "type"}} for layer in stack["layers"]]}
    result = surface._check_recipe({"groups": [{"indices": [0, 1], **nested}]}, keys)
    assert result == surface._check_recipe(dict.fromkeys(keys, stack), keys)
    for indices in ([0], [1, 1], [0, 2], [-1], [True, 0]):
        with pytest.raises(ValueError):
            surface._check_recipe({"groups": [{"indices": indices, **stack}]}, keys)
    with pytest.raises(ValueError, match="Conflicting"):
        surface._check_recipe({"groups": [{"indices": [0, 1], "layers": [
            {"type": "base", "roughness": 0.2, "params": {"roughness": 0.3}}]}]}, keys)


def test_repeated_uv_overlap_matches_separate_triangles():
    from core_daemon.delivery_diagnostics import _rasterize_uv_triangles
    import numpy as np
    uv = np.array([[[0.0, 0.0], [0.9, 0.0], [0.1, 0.8]],
                   [[0.2, 0.4], [0.4, 1.1], [1.0, 0.8]]])
    for group in (-1, 0):
        many = np.tile(uv, (100, 1, 1))
        actual = _rasterize_uv_triangles(many, 64, group_ids=np.full(len(many), group))
        expected = _rasterize_uv_triangles(np.tile(uv, (2, 1, 1)), 64, group_ids=np.full(4, group))
        assert all(np.array_equal(actual[key], val) for key, val in expected.items())
    mixed = _rasterize_uv_triangles(many, 64, group_ids=np.arange(len(many)) // 4,
                                    values=np.arange(len(many)), flat_mask=np.ones(len(many), dtype=bool))
    assert mixed["overlap_shared"].any() and mixed["overlap_accidental"].any()
    assert mixed["scalar_map"].max() == len(many) - 1


def test_shape_only_revision_reuses_verified_recipe_and_keeps_new_bake(harness, agent, tmp_path):
    review = {"accept": False, "score": 8.5, "checklist": [{"kind": "mat", "present": "yes"}],
              "corrections": [{"from": "shape", "what": "round the top"}]}
    state = unwrapped_state(tmp_path, best={"checks": {"ok": True}, "materials": STEEL, "review": review},
                            review={**review, "next": "shape"}, feedback="- round the top")
    with harness.node("mat"):
        result = surface.mat(state)
    assert result["materials"] == surface._check_recipe(STEEL, ["tower_body"])
    assert result["textured"] == {} and not agent.calls
    assert surface._reuse_surface(state, ["different"]) is None
    assert surface._reuse_surface({**state, "feedback": "change the colour"}, ["tower_body"]) is None
    review["checklist"][0]["present"] = "unsure"
    assert surface._reuse_surface(state, ["tower_body"]) is None


def test_review_never_prefers_a_broken_candidate_solely_for_being_unreviewed():
    first = {"attempts": 1, "checks": {"ok": True, "score": 9}, "review": {"accept": False, "score": 8}}
    broken = {"attempts": 2, "checks": {"ok": False, "score": 1}}
    assert surface.promote(first, broken)["attempts"] == 1


def test_mat_writes_a_validated_recipe_for_every_part(harness, agent, tmp_path):
    agent.when("Author the PBR material recipe", ICE)
    state = unwrapped_state(tmp_path)
    with harness.node("mat"):
        update = surface.mat(state)
    prompt = agent.calls[0]
    assert update["materials"]["tower_body"]["layers"] and update["checks"]["next"] is None
    assert "tower_body" in (prompt["dir"] / "parts.json").read_text(encoding="utf-8")
    assert {"parts.json", "vocabulary.json"} <= set(prompt["files"])
    assert "transmission" in prompt["instruction"] and "weathered steel" in prompt["instruction"]
    assert any(layer["type"] == "transmission" for layer in update["materials"]["tower_body"]["layers"])


def test_the_validator_message_goes_back_to_the_ai(harness, agent, tmp_path):
    broken = {
        "tower_body": {"layers": [{"type": "base", "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal"}]}
    }
    agent.when("Author the PBR material recipe", broken, {"nothing_for_the_part": STEEL["tower_body"]}, STEEL)
    with harness.node("mat"):
        update = surface.mat(unwrapped_state(tmp_path))
    assert update["materials"] == surface.material_process.validate_authored_materials(STEEL)
    assert "missing required parameter" in agent.calls[1]["instruction"]
    assert (
        "tower_body" in agent.calls[2]["instruction"]
        and "missing authored material stack" in agent.calls[2]["instruction"]
    )


def test_a_persons_note_redoes_only_the_material(harness, tmp_path):
    state = unwrapped_state(tmp_path)
    update = surface.apply_mat(state, {"action": "revise", "note": "less shiny"})
    assert update["feedback"] == "less shiny" and surface.route_mat({**state, **update}) == "mat"
    assert surface.route_mat(state) is None


# ------------------------------------------------------------------ partcheck


def checked_state(tmp: Path, glb: Path, recipe=ICE, **over) -> dict:
    return part_state(
        tmp, backend="blender", shape=good_shape(tmp), materials=recipe, textured={"glbPath": str(glb)}, **over
    )


def test_partcheck_passes_a_clean_part_and_keeps_translucent_ice_translucent(harness, tmp_path):
    glb = box_glb(tmp_path / "textured.glb", material=ice_material())
    with harness.node("partcheck"):
        update = surface.partcheck(checked_state(tmp_path, glb))
    checks = update["checks"]
    assert checks["ok"], checks["issues"]
    assert not [f for f in checks["faults"] if f["id"] == "translucency"]
    assert checks["glbPath"] == str(glb) and update["renders"]["iso_color"].endswith("iso-color.png")
    assert Path(update["renders"]["iso_clay"]).is_file()


def test_partcheck_names_each_fault_and_the_node_that_can_fix_it(harness, tmp_path):
    glb = box_glb(tmp_path / "textured.glb", names=("Cube.001",), size=(10.0, 20.0, 10.0))  # opaque, wrong unit
    recipe = {"Cube.001": ICE["tower_body"]}
    with harness.node("partcheck"):
        checks = surface.partcheck(checked_state(tmp_path, glb, recipe))["checks"]
    fixes = {f["id"]: f["fix"] for f in checks["faults"] if f["severity"] == "error"}
    assert fixes["names"] == "shape" and fixes["scale"] == "shape" and fixes["translucency"] == "mat"
    assert not checks["ok"] and checks["score"] < 5
    assert any("半透明" in text for text in checks["issues"])


def test_partcheck_reports_what_earlier_steps_could_not_do(harness, tmp_path):
    # The code of the script says which step can solve it, whatever words the message has.
    for textured, fix in (({"error": "blocked", "code": "UV_INVALID"}, "uv"),
                          ({"error": "the brush for part `louvre` is unknown", "code": None}, "mat")):
        state = part_state(tmp_path, backend="blender", shape=good_shape(tmp_path), textured=textured)
        with harness.node("partcheck"):
            checks = surface.partcheck(state)["checks"]
        assert [f["fix"] for f in checks["faults"] if f["id"] == "textured"] == [fix]


def test_partcheck_without_any_model_asks_for_the_shape(harness, tmp_path):
    with harness.node("partcheck"):
        checks = surface.partcheck(part_state(tmp_path))["checks"]
    assert not checks["ok"] and checks["glbPath"] is None
    assert [(f["id"], f["fix"]) for f in checks["faults"]] == [("no_model", "shape")]


# ------------------------------------------------------------------ rework, best version, limits


def fault(fid: str, fix: str, severity: str = "error") -> dict:
    return {"id": fid, "text": f"{fid} is wrong", "fix": fix, "severity": severity}


def failing(tmp: Path, *faults: dict, glb: Path | None = None, score: float = 4.0, **over) -> dict:
    glb = glb or box_glb(tmp / f"v{over.get('attempt', 1)}.glb")
    checks = {
        "ok": not [f for f in faults if f["severity"] == "error"],
        "score": score,
        "faults": list(faults),
        "issues": [f["text"] for f in faults if f["severity"] == "error"],
        "next": None,
    }
    return part_state(tmp, backend="blender", shape={"glbPath": str(glb), "scriptPath": None}, checks=checks, **over)


def decide(h: Harness, state: dict, node: str = "partcheck", **kw):
    with h.node(node, **kw) as ctx:
        judge = surface.judge_partcheck if node == "partcheck" else surface.judge_partreview
        apply = surface.apply_partcheck if node == "partcheck" else surface.apply_partreview
        route = surface.route_partcheck if node == "partcheck" else surface.route_partreview
        decision = judge(state)
        update = apply(state, {**decision, "sourceChannel": "autopilot"})
    return decision, update, route({**state, **update}), ctx


def test_a_shape_fault_goes_back_to_shape_and_wipes_everything_after_it(harness, tmp_path):
    state = failing(
        tmp_path,
        fault("names", "shape"),
        fault("uv", "mat"),
        unwrapped={"glbPath": "x"},
        textured={"glbPath": "y"},
        materials=ICE,
    )
    decision, update, route, _ = decide(harness, state)
    assert decision["action"] == "revise" and decision["formValues"]["goto"] == "shape"
    assert route == "shape" and update["attempt"] == 2 and "names is wrong" in update["feedback"]
    assert "uv is wrong" not in update["feedback"]
    assert (
        update["shape"] == {} and update["unwrapped"] == {} and update["textured"] == {} and update["materials"] is None
    )
    assert update["best"]["glbPath"] == state["shape"]["glbPath"]


def test_a_provider_part_is_resubmitted_instead_of_rebuilt(harness, tmp_path):
    state = failing(tmp_path, fault("scale", "shape"))
    state["backend"] = "tripo"
    assert decide(harness, state)[2] == "ready"


def test_a_surface_fault_goes_back_to_mat_and_keeps_the_geometry(harness, tmp_path):
    state = failing(tmp_path, fault("uv", "mat"), unwrapped={"glbPath": "x"}, textured={"glbPath": "y"}, materials=ICE)
    decision, update, route, _ = decide(harness, state)
    assert decision["formValues"]["goto"] == "mat" and route == "mat" and update["attempt"] == 2
    assert (
        update["materials"] is None and update["textured"] == {} and "shape" not in update and "unwrapped" not in update
    )


def test_warnings_alone_never_cause_a_rework(harness, tmp_path):
    state = failing(tmp_path, fault("aspect", "shape", "warning"))
    decision, update, route, ctx = decide(harness, state)
    assert decision == {"action": "approve"} and route is None and update["best"]["attempts"] == 1
    assert harness.records.doubts(ctx.root_run_id) == []


def test_rework_stops_at_max_rework_keeps_the_part_and_says_what_is_wrong(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), attempt=3)  # two reworks are already done
    decision, update, route, ctx = decide(harness, state)
    assert decision == {"action": "approve"} and route is None
    assert update["best"]["glbPath"] == state["shape"]["glbPath"]
    (doubt,) = harness.records.doubts(ctx.root_run_id)
    assert "炮塔" in doubt["what"] and "names is wrong" in doubt["what"] and doubt["componentId"] == "tower"


def test_the_limit_is_the_policy_value_for_the_whole_run(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), attempt=2)
    assert decide(harness, state, max_rework=1)[0]["action"] == "approve"
    assert decide(harness, state, max_rework=0)[0]["action"] == "approve"
    assert decide(harness, state, max_rework=2)[0]["action"] == "revise"


def test_reworks_by_the_check_and_by_the_review_share_one_budget(harness, tmp_path):
    review = {
        "accept": False,
        "score": 3.0,
        "next": None,
        "issues": [],
        "checklist": [{"id": "d1", "text": "a hatch", "kind": "shape", "present": "no", "note": ""}],
    }
    best = {"glbPath": str(box_glb(tmp_path / "b.glb")), "attempts": 3, "checks": {"score": 8}, "renders": {}}
    state = failing(tmp_path, attempt=3, review=review, best=best)  # one rework by partcheck, one by partreview before
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision == {"action": "approve"} and route is None and update["best"]["glbPath"] == best["glbPath"]


def test_after_two_failures_with_one_backend_another_one_is_tried(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), attempt=2, tried=["blender", "blender"])
    state["component"]["backendChoice"] = {"by": "agent", "available": ["blender", "tripo"]}
    decision, update, route, _ = decide(harness, state)
    assert decision["action"] == "fallback" and route == "choose"
    assert update["component"]["backendChoice"]["switch"] is True and update["attempt"] == 3


def test_a_backend_chosen_by_the_user_is_never_switched(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), attempt=2, tried=["blender", "blender"])
    state["component"]["backendChoice"] = {"by": "user", "available": ["blender", "tripo"]}
    assert decide(harness, state)[0]["action"] == "revise"


def test_no_switch_when_nothing_else_is_available(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), attempt=2, tried=["blender", "blender"])
    state["component"]["backendChoice"] = {"by": "agent", "available": ["blender"]}
    assert decide(harness, state)[0]["action"] == "revise"


def test_the_best_scoring_version_is_kept_not_the_last(harness, tmp_path):
    first = failing(tmp_path, fault("names", "shape"), score=8.0, attempt=1)
    _, update, _, _ = decide(harness, first)
    second = failing(tmp_path, fault("names", "shape"), score=3.0, attempt=2, best=update["best"])
    _, update2, _, _ = decide(harness, second)
    assert update2["best"]["attempts"] == 1 and update2["best"]["checks"]["score"] == 8.0
    assert [p["attempts"] for p in update2["best"]["others"]] == [2]
    third = failing(tmp_path, fault("names", "shape"), score=9.5, attempt=3, best=update2["best"])
    assert decide(harness, third)[1]["best"]["attempts"] == 3


def test_a_version_the_reviewer_rejected_ranks_below_an_unreviewed_one(tmp_path):
    rejected = {"attempts": 1, "checks": {"score": 9.0}, "review": {"accept": False, "score": 4.0}, "glbPath": "a"}
    newer = {"attempts": 2, "checks": {"score": 7.0}, "glbPath": "b"}
    assert surface.promote(rejected, newer)["attempts"] == 2
    reviewed = {"attempts": 2, "checks": {"score": 7.0}, "review": {"accept": True, "score": 7.0}, "glbPath": "b"}
    assert (
        surface.promote(
            {"attempts": 1, "checks": {"score": 9.0}, "review": {"accept": True, "score": 9.0}, "glbPath": "a"},
            reviewed,
        )["attempts"]
        == 1
    )


def test_a_part_without_any_model_can_never_be_accepted(harness, tmp_path):
    state = part_state(
        tmp_path,
        backend="blender",
        attempt=3,
        checks={"ok": False, "score": 0, "faults": [fault("no_model", "shape")], "issues": ["no model"], "next": None},
    )
    for wrong in (state, {**state, "previous": good_shape(tmp_path)}):  # an older version is not this build's result
        with harness.node("partcheck"), pytest.raises(Problem) as err:
            surface.validate_partcheck({"action": "approve"}, wrong)
        assert err.value.code == "WORKFLOW_PART_NOT_BUILT"
        with harness.node("partcheck"), pytest.raises(Problem):
            surface.apply_partcheck(wrong, surface.judge_partcheck(wrong))
    with harness.node("partcheck"):
        surface.validate_partcheck({"action": "revise"}, state)
        surface.validate_partcheck({"action": "approve"}, {**state, "best": {"glbPath": "earlier.glb"}})


def test_an_edit_that_starts_at_mat_never_reshapes(harness, tmp_path):
    only_shape = failing(tmp_path, fault("names", "shape"), start="mat")
    decision, _, route, ctx = decide(harness, only_shape)
    assert decision == {"action": "approve"} and route is None and len(harness.records.doubts(ctx.root_run_id)) == 1
    mixed = failing(tmp_path, fault("names", "shape"), fault("uv", "mat"), start="mat")
    assert decide(harness, mixed)[0]["formValues"]["goto"] == "mat"


def test_the_request_of_an_edit_stays_when_the_first_try_gave_nothing(tmp_path):
    """The next try starts from the old part again, so it has to be told what to change."""
    state = part_state(tmp_path, request="add a hatch", feedback="Blender crashed")
    for text in (build._shape_instruction(state, True), surface._mat_instruction(state, ["body"])):
        assert "add a hatch" in text and "Blender crashed" in text


def test_an_edit_whose_texturing_fails_never_passes_the_old_part_off_as_new(harness, tmp_path, monkeypatch):
    old = box_glb(tmp_path / "old.glb")
    working = []
    monkeypatch.setattr(surface, "_run_blender", lambda ctx, script, args, *, writes, **_: (
        [Path(p).write_text("{}") if Path(p).suffix == ".json" else box_glb(Path(p)) for p in writes] and None
        if working else {"error": "out of memory", "code": None}))
    monkeypatch.setattr(surface, "_concept_check", lambda *a, **k: {})
    state = part_state(tmp_path, backend="blender", start="mat", request="make it red", materials=ICE, attempt=1,
                       previous={"glbPath": str(old), "materials": ICE, "checks": {"ok": True}})
    with harness.node("maps") as ctx:
        state.update(surface.maps(state))
        assert state["textured"] == {"error": "out of memory", "code": None}
        state.update(surface.partcheck(state))
        assert surface.final_glb(state) is None and surface.candidate_part(state) is None
        with pytest.raises(Problem) as refused:
            surface.validate_partcheck({"action": "approve"}, state)
        assert refused.value.code == "WORKFLOW_PART_NOT_BUILT"
        decision = surface.judge_partcheck(state)
        assert decision["formValues"]["goto"] == "mat" and "out of memory" in decision["note"]
        state.update(surface.apply_partcheck(state, {**decision, "sourceChannel": "autopilot"}), materials=ICE, attempt=3)
        with pytest.raises(Problem, match="out of memory"):
            surface.maps(state)
        working.append(True)  # what stopped it is put right, and the run is taken up again
        assert Path(surface.maps(state)["textured"]["glbPath"]).is_file()
        assert harness.records.doubts(ctx.root_run_id) == []


def test_the_version_a_person_accepted_is_delivered_and_not_a_higher_scoring_one(harness, tmp_path):
    better = {"glbPath": str(box_glb(tmp_path / "better.glb")), "attempts": 1, "checks": {"ok": True, "score": 9.0},
              "review": {"accept": True, "score": 9.0}}
    state = failing(tmp_path, fault("names", "mat"), score=3.0, attempt=2, best=better)
    said = lambda ctx: [d["what"] for d in harness.records.doubts(ctx.root_run_id)]
    with harness.node("partcheck") as ctx:
        kept = surface.apply_partcheck(state, {"action": "approve", "sourceChannel": "autopilot"})
        assert kept["best"]["attempts"] == 1, "nobody chose: the best one it is"
        assert "得分最高" in said(ctx)[-1]
        state.update(surface.apply_partcheck(state, {"action": "approve", "sourceChannel": "in_app"}))
        assert "names is wrong" in said(ctx)[-1] and "你接受的一版" in said(ctx)[-1] and "得分最高" not in said(ctx)[-1]
        # A rework after it that is worse says nothing about the version that is used.
        worse = failing(tmp_path, fault("uv", "mat"), score=1.0, attempt=3, best=state["best"])
        assert surface.apply_partcheck(worse, {"action": "approve", "sourceChannel": "autopilot"})["best"]["attempts"] == 2
        assert "names is wrong" in said(ctx)[-1] and "uv is wrong" not in said(ctx)[-1]
    assert state["best"]["attempts"] == 2
    state["review"] = {"accept": False, "score": 2.0, "checklist": [], "issues": [], "corrections": []}
    with harness.node("partreview"):
        out = surface.part_output({**state, **surface.apply_partreview(state, {"action": "approve", "sourceChannel": "autopilot"})})
        assert out["attempts"] == 2 and out["accepted"] is True
        # Sent back by the person after all: the acceptance is gone, and the best version counts again.
        redo = surface.apply_partreview(state, {"action": "revise", "note": "x", "formValues": {"goto": "mat"}, "sourceChannel": "in_app"})
    later = failing(tmp_path, fault("names", "mat"), score=5.0, attempt=3, best=redo["best"])
    assert decide(harness, later)[1]["best"]["attempts"] == 1


def test_a_person_at_the_gate_can_accept_rework_or_switch(harness, tmp_path):
    state = failing(tmp_path, fault("names", "shape"), fault("uv", "mat"))
    with harness.node("partcheck"):
        request = surface.review_partcheck(state)
        accepted = surface.apply_partcheck(state, {"action": "approve"})
        redo = surface.apply_partcheck(state, {"action": "revise", "note": "the hatch", "formValues": {"goto": "mat"}})
        switch = surface.apply_partcheck(state, {"action": "fallback"})
    assert {o["action"] for o in request["options"]} == {"approve", "revise", "fallback", "abort"}
    assert request["kind"] == "gallery_review" and "names is wrong" in request["summary"]
    assert accepted["best"]["glbPath"] == state["shape"]["glbPath"] and "attempt" not in accepted
    assert redo["checks"]["next"] == "mat" and redo["feedback"] == "the hatch"
    assert switch["checks"]["next"] == "choose"


# ------------------------------------------------------------------ partreview


def reviewable(tmp: Path, **over) -> dict:
    from PIL import Image

    crop, render = tmp / "crop.png", tmp / "iso_color.png"
    Image.new("RGB", (32, 32), (180, 180, 190)).save(crop)
    Image.new("RGB", (32, 32), (90, 90, 100)).save(render)
    glb = box_glb(tmp / "best.glb", material=ice_material())
    best = {
        "glbPath": str(glb),
        "attempts": 1,
        "checks": {"score": 9.0, "ok": True},
        "renders": {"iso_color": str(render)},
        "backend": "blender",
    }
    state = part_state(tmp, backend="blender", best=best, **over)
    state["component"]["cropPath"] = str(crop)
    return state


def answers(detail1="yes", detail2="yes", surface_="yes", score=8.0, issues=()) -> dict:
    return {
        "checklist": [
            {"id": "d1", "present": detail1, "note": ""},
            {"id": "d2", "present": detail2, "note": ""},
            {"id": "m1", "present": surface_, "note": ""},
        ],
        "score": score,
        "issues": list(issues),
    }


@pytest.fixture
def ask_spy(monkeypatch):
    seen = []
    real = agent_step.ask_json

    def spy(name, instruction, **kw):
        seen.append(kw)
        return real(name, instruction, **kw)

    monkeypatch.setattr(agent_step, "ask_json", spy)
    return seen


def test_partreview_goes_through_a_checklist_with_a_fresh_reviewer(harness, agent, ask_spy, tmp_path):
    agent.when("Review the 3D part", answers())
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        update = surface.partreview(state)
    assert ask_spy[0]["fresh_reviewer"] is True
    call = agent.calls[0]
    listing = json.loads((call["dir"] / "checklist.json").read_text(encoding="utf-8"))["items"]
    assert [i["text"] for i in listing] == [
        "a round hatch on top",
        "two barrels",
        "surface looks like: weathered steel",
    ]
    assert "iso_color.png" in call["files"] and "concept_crop.png" in call["files"]
    assert "Do NOT judge whether it looks similar" in call["instruction"]
    review = update["review"]
    assert (
        review["accept"] is True
        and review["score"] == 8.0
        and [r["present"] for r in review["checklist"]] == ["yes"] * 3
    )


def test_a_missing_detail_rejects_the_part_whatever_the_score(harness, agent, tmp_path):
    agent.when("Review the 3D part", answers(detail2="no", score=9.0))
    with harness.node("partreview"):
        review = surface.partreview(reviewable(tmp_path))["review"]
    assert review["accept"] is False
    agent.rules.clear()
    agent.when("Review the 3D part", answers(score=5.9))
    with harness.node("partreview"):
        assert surface.partreview(reviewable(tmp_path))["review"]["accept"] is False


def test_an_incomplete_answer_is_sent_back(harness, agent, tmp_path):
    agent.when("Review the 3D part", {"checklist": [{"id": "d1", "present": "yes"}], "score": 7}, answers())
    with harness.node("partreview"):
        surface.partreview(reviewable(tmp_path))
    assert "no answer for checklist item" in agent.calls[1]["instruction"]
    agent.rules.clear()
    agent.when("Review the 3D part", answers(detail1="maybe"), answers())
    with harness.node("partreview"):
        surface.partreview(reviewable(tmp_path))
    assert '"present" must be' in agent.calls[-1]["instruction"]


def test_a_rejected_part_goes_back_to_the_node_named_by_the_missing_item(harness, agent, tmp_path):
    agent.when("Review the 3D part", answers(detail2="no", score=7.0))
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        state["review"] = surface.partreview(state)["review"]
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision["formValues"]["goto"] == "shape" and route == "shape" and update["attempt"] == 2
    assert "two barrels" in update["feedback"]
    assert update["best"]["review"]["accept"] is False
    agent.rules.clear()
    agent.when("Review the 3D part", answers(surface_="no", score=7.0))
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        state["review"] = surface.partreview(state)["review"]
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision["formValues"]["goto"] == "mat" and route == "mat" and update["materials"] is None


def test_an_accepted_part_is_finished_with_an_asset_and_doubts_for_what_could_not_be_seen(harness, agent, tmp_path):
    agent.when("Review the 3D part", answers(detail1="unsure", score=8.0))
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        state["review"] = surface.partreview(state)["review"]
    decision, update, route, ctx = decide(harness, state, "partreview")
    assert decision == {"action": "approve"} and route is None
    out = surface.part_output({**state, **update})
    assert out["assetId"] and harness.store.asset(out["assetId"])["name"].endswith("tower")
    assert "others" not in out and out["review"]["score"] == 8.0
    (doubt,) = harness.records.doubts(ctx.root_run_id)
    assert "a round hatch on top" in doubt["what"] and "炮塔" in doubt["what"]
    with harness.node("partreview", restart(harness, ctx)):  # a restart in this node imports the part only once
        again = surface.apply_partreview(state, decision)
    assert again["best"]["assetId"] == out["assetId"] and not harness.store.list_assets()
    assert harness.store.asset(out["assetId"])["workflowIntermediate"]


def test_a_part_still_rejected_at_the_limit_is_kept_with_a_doubt(harness, agent, tmp_path):
    agent.when("Review the 3D part", answers(detail2="no", score=4.0))
    state = reviewable(tmp_path, attempt=3)
    with harness.node("partreview"):
        state["review"] = surface.partreview(state)["review"]
    decision, update, route, ctx = decide(harness, state, "partreview")
    out = surface.part_output({**state, **update})
    assert decision == {"action": "approve"} and route is None and out["assetId"]
    (doubt,) = harness.records.doubts(ctx.root_run_id)
    assert "two barrels" in doubt["what"]


def test_a_person_can_accept_a_rejected_part_or_send_it_back(harness, tmp_path):
    review = {
        "accept": False,
        "score": 5.0,
        "next": None,
        "issues": ["too plain"],
        "checklist": [{"id": "d1", "text": "a hatch", "kind": "shape", "present": "no", "note": ""}],
    }
    state = {**reviewable(tmp_path), "review": review}
    with harness.node("partreview"):
        request = surface.review_partreview(state)
        accepted = surface.apply_partreview(state, {"action": "approve"})
        redo = surface.apply_partreview(state, {"action": "revise", "note": "add the hatch"})
    assert {o["action"] for o in request["options"]} == {"approve", "revise", "abort"} and "a hatch" in request[
        "summary"
    ]
    assert request["items"][0]["imagePath"].endswith("iso_color.png")
    assert accepted["best"]["assetId"] and redo["review"]["next"] == "shape" and redo["feedback"] == "add the hatch"


# ------------------------------------------------------------------ the gate after partcheck, in the real runtime


def gate_definition() -> WorkflowDefinition:
    """partcheck and partreview are the real nodes; the nodes a rework can lead to just end the run."""
    from core_daemon.workflow.model3d.state import PartState

    real = [n for n in build.part_nodes() if n.id in ("partcheck", "partreview")]
    ends = [
        NodeSpec(node, node, "high", "program", fn=lambda state: {}) for node in ("shape", "ready", "uv", "mat", "choose")
    ]

    def digest(state: dict) -> dict:
        summary = json.dumps(
            {
                "attempt": state.get("attempt"),
                "next": (state.get("checks") or {}).get("next"),
                "best": (state.get("best") or {}).get("attempts"),
            }
        )
        return {"assetId": None, "summary": summary, "passed": True}

    graph = GraphSpec(name="build", state=PartState, entry="partcheck", nodes=[*real, *ends])
    return WorkflowDefinition(
        id="model_3d.standard", domain="model_3d",
        label="part",
        graphs={"build": graph},
        main="build",
        stages=(StageSpec("high", "High"),),
        digest=digest,
    )


def test_an_unattended_run_reworks_at_the_gate_by_the_judge(harness, tmp_path):
    registry.register(gate_definition())
    try:
        glb = box_glb(tmp_path / "t.glb", names=("Cube.001",))
        state = part_state(
            tmp_path,
            backend="blender",
            shape=good_shape(tmp_path),
            textured={"glbPath": str(glb)},
            materials={"Cube.001": STEEL["tower_body"]},
        )
        run_id = harness.runtime.start(
            "model_3d.standard", state, policy={"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
        )["run_id"]
        wait_for(lambda: harness.records.run(run_id)["status"] == "completed", timeout=60)
        assert digest_of(harness, run_id) == {"attempt": 2, "next": "shape", "best": 1}
    finally:
        registry.unregister("model_3d.standard")


def test_a_person_at_the_partcheck_gate_decides(harness, tmp_path):
    registry.register(gate_definition())
    try:
        glb = box_glb(tmp_path / "t.glb")  # opaque, but the recipe says ice
        state = part_state(
            tmp_path, backend="blender", shape=good_shape(tmp_path), textured={"glbPath": str(glb)}, materials=ICE, sheet={}
        )
        policy = {"mode": "custom", "stops": {"partcheck": True}, "maxRework": 2, "spendCap": {}}
        run_id = harness.runtime.start("model_3d.standard", state, policy=policy)["run_id"]
        wait_for(lambda: harness.records.run(run_id)["status"] == "waiting_human", timeout=60)
        (pending,) = harness.runtime.detail(run_id)["interrupts"]
        assert pending["nodeId"] == "partcheck" and pending["kind"] == "gallery_review"
        assert pending["data"]["faults"][0]["id"] == "translucency"
        harness.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "revise"}, "in_app")
        wait_for(lambda: harness.records.run(run_id)["status"] == "completed", timeout=60)
        assert digest_of(harness, run_id) == {"attempt": 2, "next": "mat", "best": 1}
    finally:
        registry.unregister("model_3d.standard")


# ------------------------------------------------------------------ real Blender


needs_blender = pytest.mark.skipif(not has_blender(), reason="Blender executable not available")


def two_node_glb(path: Path) -> Path:
    """A rotated child below a moved parent: the unwrap must give both UVs and change neither the names nor the tree."""
    body, arm = make_box_mesh((1.0, 2.0, 1.0), (0, 0, 0)), make_box_mesh((0.5, 0.5, 2.0), (0, 0, 0))
    return write_glb_parts(
        path,
        [
            {
                "name": "tower_body",
                "positions": body[0],
                "faces": body[1],
                "normals": body[2],
                "uvs": body[3],
                "translation": [1, 1, 0],
                "children": [1],
            },
            {
                "name": "tower_arm",
                "positions": arm[0],
                "faces": arm[1],
                "normals": arm[2],
                "uvs": arm[3],
                "translation": [0, 1.5, 0],
                "rotation": [0, 0.3826834, 0, 0.9238795],
            },
        ],
    )


def tree(glb: Path) -> dict:
    from core_daemon.motion_edit import _load_glb

    gltf = _load_glb(glb).gltf
    nodes = gltf["nodes"]
    return {
        n["name"]: {
            "translation": [round(v, 5) for v in n.get("translation", [0, 0, 0])],
            "rotation": [round(v, 5) for v in n.get("rotation", [0, 0, 0, 1])],
            "children": sorted(nodes[c]["name"] for c in n.get("children", [])),
            "uv": "TEXCOORD_0" in gltf["meshes"][n["mesh"]]["primitives"][0]["attributes"],
        }
        for n in nodes
    }


@pytest.mark.blender
@needs_blender
def test_unwrap_script_keeps_names_transforms_and_hierarchy(harness, tmp_path):
    from core_daemon.stage_quality import check_uvs

    source = two_node_glb(tmp_path / "grey.glb")
    state = part_state(tmp_path, backend="blender", shape={"glbPath": str(source)})
    with harness.node("uv"):
        update = surface.uv(state)
    unwrapped = Path(update["unwrapped"]["glbPath"])
    assert tree(unwrapped) == {**tree(source), **{n: {**v, "uv": True} for n, v in tree(source).items()}}
    report = update["unwrapped"]["report"]
    assert (
        sorted(o["name"] for o in report["objects"]) == ["tower_arm", "tower_body"] and report["unwrap"]["flatIslands"]
    )
    rows = {c["name"]: c for c in check_uvs(unwrapped)["checks"]}
    assert rows["every_face_mapped"]["passed"] and rows["no_overlap"]["passed"]
    assert source.read_bytes() != unwrapped.read_bytes() and Path(source).is_file()  # the input is untouched


@pytest.mark.blender
@needs_blender
def test_unwrap_failure_is_reported_not_raised(harness, tmp_path):
    broken = tmp_path / "broken.glb"
    broken.write_bytes(b"glTF\x02\x00\x00\x00not really")
    with harness.node("uv"):
        update = surface.uv(part_state(tmp_path, shape={"glbPath": str(broken)}))
    assert update["unwrapped"]["error"] and "glbPath" not in update["unwrapped"]


@pytest.mark.blender
@needs_blender
def test_the_material_script_says_when_only_another_unwrap_helps(harness, tmp_path):
    source = two_node_glb(tmp_path / "grey.glb")  # it has no UVs
    recipe = {name: STEEL["tower_body"] for name in ("tower_body", "tower_arm")}
    state = part_state(tmp_path, backend="blender", unwrapped={"glbPath": str(source)}, materials=recipe)
    with harness.node("maps"):
        state.update(surface.maps(state))
    assert state["textured"]["code"] == "UV_INVALID" and "UV" in state["textured"]["error"]
    assert surface._earlier_faults(state)[0]["fix"] == "uv"


def full_definition() -> WorkflowDefinition:
    from core_daemon.workflow.model3d.state import PartState

    graph = GraphSpec(
        name="build",
        state=PartState,
        entry="choose",
        nodes=build.part_nodes(),
        enter=build.enter,
        enters=("uv", "mat", "maps"),
        output=surface.part_output,
    )
    return WorkflowDefinition(
        id="model_3d.standard", domain="model_3d", label="part", graphs={"build": graph}, main="build", stages=(StageSpec("high", "High"),)
    )


@pytest.mark.blender
@needs_blender
def test_the_whole_part_graph_with_blender_and_an_edit_that_starts_at_mat(harness, agent, tmp_path):
    registry.register(full_definition())
    try:
        agent.when("Build the 3D part", builder)
        agent.when("Author the PBR material recipe", ICE)
        agent.when("Review the 3D part", answers(score=8.0))
        state = part_state(tmp_path)
        state["component"].update(backend="blender", backendChoice={"by": "user"})
        policy = {"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
        run_id = harness.runtime.start("model_3d.standard", state, policy=policy)["run_id"]
        wait_for(lambda: harness.records.run(run_id)["status"] in ("completed", "failed"), timeout=400)
        run = harness.records.run(run_id)
        assert run["status"] == "completed", run["error"]
        part = run["output"]["output"]
        assert part["assetId"] and part["backend"] == "blender" and part["attempts"] == 1
        assert part["checks"]["ok"] and part["review"]["accept"] and "others" not in part
        assert any(layer["type"] == "transmission" for layer in part["materials"]["tower_body"]["layers"])
        gltf = surface._load_glb(Path(part["glbPath"])).gltf
        assert [n["name"] for n in gltf["nodes"]] == ["tower_body"]
        assert "KHR_materials_transmission" in gltf["extensionsUsed"]  # the ice is still see-through in the GLB
        built_before = len(agent.asked("Build the 3D part"))
        assert harness.records.doubts(run_id) == []

        edit = part_state(tmp_path, start="mat", previous=part)
        edit["component"].update(backend="blender", backendChoice={"by": "user"})
        agent.rules.clear()
        agent.when("Author the PBR material recipe", STEEL)
        agent.when("Review the 3D part", answers(score=8.0))
        edit_id = harness.runtime.start("model_3d.standard", edit, policy=policy)["run_id"]
        wait_for(lambda: harness.records.run(edit_id)["status"] in ("completed", "failed"), timeout=400)
        edited = harness.records.run(edit_id)
        assert edited["status"] == "completed", edited["error"]
        assert len(agent.asked("Build the 3D part")) == built_before  # no shape step, the geometry is not touched
        out = edited["output"]["output"]
        assert out["sha256"] != part["sha256"]
        assert [n["name"] for n in surface._load_glb(Path(out["glbPath"])).gltf["nodes"]] == ["tower_body"]
        assert "KHR_materials_transmission" not in (
            surface._load_glb(Path(out["glbPath"])).gltf.get("extensionsUsed") or []
        )
    finally:
        registry.unregister("model_3d.standard")
