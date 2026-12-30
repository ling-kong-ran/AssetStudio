"""The part build graph (owner C): choose, shape, ready + picture + website, uv, mat, maps, partcheck, partreview.

Only the agent CLI (`ai.agent.run_session`) and the desktop app (scripted_websites.py) are faked. Stores, records, runtime, GLB
files, the program checks and (where it is installed) Blender are real.
"""

from __future__ import annotations

import io
import json
import threading
from contextlib import contextmanager
from pathlib import Path

import image_channel
import numpy as np
import pytest
from PIL import Image
from _workflow_model3d_helpers import assert_shown, fake_sheet_png, given_pictures, measured_drawings, said, select_trial
from blender_env import has_blender
from material_fixtures import build_fixture_part
from other_programs import installed
from scripted_websites import Websites, websites  # noqa: F401  (fixture)
from stage_quality_helpers import box_part, write_glb_parts
from workflow_fixture import wait_for

from core_daemon import ai, blender, material_process, provider_login, website_task
from core_daemon.ai import channels, programs
from core_daemon.delivery_audit import audit_delivery
from core_daemon.stage_quality import check_uvs
from core_daemon.store import Problem, Store, file_digest
from core_daemon.website_task import Outcome
from core_daemon.workflow import gates, registry, website_steps
from core_daemon.workflow.model3d import build, surface
from core_daemon.workflow.model3d.state import PartState
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import RunCtx, WorkflowRuntime
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

ICE = {"tower_body": build_fixture_part("ice_glacier")}
STEEL = {"tower_body": build_fixture_part("metal_painted")}


class Crash(BaseException):
    """The process dies here: nothing of the node's own handling may run."""


# ------------------------------------------------------------------ harness


class Harness:
    def __init__(self, tmp_path: Path, sites: Websites, *, mode: str = "auto", project: str | None = "proj"):
        registry.load_builtin()
        self.tmp, self.sites = tmp_path, sites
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
            workflow_id="model_3d.standard", workflow_version=registry.get("model_3d.standard").version, domain="model_3d",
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
        self.sites.online(self.store)

    def offline(self) -> None:
        self.sites.offline()

    def close(self) -> None:
        self.runtime.close()


@pytest.fixture(autouse=True)
def sites(websites, monkeypatch) -> Websites:  # noqa: F811
    monkeypatch.setattr(website_steps, "PROVIDER_SEEN_WINDOW_S", 0.1)  # a desktop app that was never there is not waited for
    return websites


@pytest.fixture
def harness(tmp_path, sites):
    h = Harness(tmp_path, sites)
    yield h
    h.close()


class FakeAgent:
    """Stands in for `ai.agent.run_session`: the first rule whose needle is in the instruction answers."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.rules: list[tuple[str, object]] = []

    def when(self, needle: str, *replies) -> None:
        self.rules.append((needle, list(replies)))

    def __call__(self, ctx, instruction, work_dir, *, program=None, **_options):
        work_dir = Path(work_dir)
        (work_dir / "result.json").unlink(missing_ok=True)
        call = {
            "store": ctx.store,
            "instruction": instruction,
            "dir": work_dir,
            "cli": program or ctx.program,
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
                    return said(work_dir, None)
                return said(work_dir, reply)
        raise AssertionError(f"no rule for: {instruction[:120]}")

    def asked(self, needle: str) -> list[dict]:
        return [c for c in self.calls if needle in c["instruction"]]


@pytest.fixture
def agent(sites):
    fake = sites.others = FakeAgent()
    return fake


def box_glb(path: Path, names=("tower_body",), size=(1.0, 2.0, 1.0), material=None) -> Path:
    parts = [box_part(name, size, translation=[n * 3.0, 0, 0], material=0) for n, name in enumerate(names)]
    return write_glb_parts(path, parts, materials=[material] if material else None)


def ice_material() -> dict:
    return {"name": "ice", "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.9}},
            "pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.8, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.1}}


def part_state(tmp: Path, **over) -> dict:
    sheet = tmp / "sheet.png"
    sheet.write_bytes(fake_sheet_png([1.0, 2.0, 1.0], n=256))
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
        "sheet": {"path": str(sheet), "sha256": file_digest(sheet), "componentId": "tower"},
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


@pytest.mark.parametrize("tried, chosen, expected", [
    pytest.param([], {"backend": "meshy", "backendChoice": {"by": "user"}}, "meshy", id="chosen-by-the-user"),
    pytest.param([], {"backend": "tripo", "backendChoice": {"by": "request"}}, "tripo", id="named-in-the-request"),
    pytest.param(["tripo"], {"backendChoice": {"by": "agent", "reason": "alt"}}, "tripo", id="rework-with-the-same-one"),
    pytest.param(["blender", "blender", "tripo", "tripo"], {"backendChoice": {"by": "agent", "switch": True}}, "meshy",
                 id="only-one-that-has-not-failed-twice"),
])
def test_a_settled_backend_is_used_without_an_ai_call(harness, agent, sites, tmp_path, tried, chosen, expected):
    state = part_state(tmp_path, tried=tried, **({"backend": tried[0]} if tried else {}))
    state["component"].update(chosen)
    harness.online()
    with harness.node("choose"):
        update = build.choose(state)
    assert agent.calls == [] and update["backend"] == expected
    # The websites are only asked who is signed in while the builder is still open.
    assert bool(sites.checked) is bool(chosen["backendChoice"].get("switch"))
    choice = {**state["component"], **update.get("component", {})}["backendChoice"]
    assert choice["by"] == chosen["backendChoice"]["by"] and not choice.get("switch")
    assert build.route_choose({**state, **update}) == "ready"


def test_agent_decides_from_facts_and_the_reason_is_kept(harness, agent, tmp_path):
    harness.online()
    ctx = harness.ctx("choose")
    # A different task in the same project must not leak into this worker.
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
    assert "pastScoresByBackend" not in facts and "old-part" not in prompt
    assert facts["providers"]["tripo"] == {"loggedIn": True, "keepsFailing": False}
    assert facts["agent"]
    with pytest.raises(ValueError, match="must be one of"):
        build._check_choice({"backend": "zbrush", "reason": "x"}, choice["available"])


@pytest.mark.parametrize("form, tried, by, expected", [
    pytest.param("organic", ["tripo", "tripo"], "form", "meshy", id="the-other-website"),
    pytest.param("organic", ["tripo", "tripo", "meshy", "meshy"], "form", "blender", id="blender-after-both"),
    pytest.param("organic", ["tripo"], "form", None, id="one-more-try"),
    pytest.param("organic", ["tripo", "tripo"], "request", None, id="named-in-the-request"),
    pytest.param("hard_surface", ["blender", "blender"], "form", None, id="hard-surface-stays-with-blender"),
])
def test_poor_results_change_the_builder_only_where_the_order_allows_it(harness, agent, monkeypatch, tmp_path, form, tried, by, expected):
    harness.online()
    monkeypatch.setattr(build.pictures, "drawer", lambda _ctx: "somebody")  # what was wrong needs a new picture of the part
    state = part_state(tmp_path, backend=tried[-1], tried=tried, attempt=len(tried), conceptPath=str(tmp_path / "sheet.png"))
    available = ["blender"] if form == "hard_surface" else ["blender", "tripo", "meshy"]
    state["component"].update(formType=form, backend=tried[-1], backendChoice={"by": by, "available": available})
    assert surface._can_switch(state) is (expected is not None)
    if expected:
        with harness.node("partcheck"):
            state.update(surface.prepare_rework(state, "choose", "- poor", "checks"))
        with harness.node("choose") as ctx:
            update = build.choose(state)
        assert update["backend"] == expected
        doubts = [d["what"] for d in harness.records.doubts(ctx.root_run_id)]
        assert ["Tripo 做的 2 版都不合格；Meshy 做的 2 版都不合格" in what for what in doubts] == ([True] if expected == "blender" else [])


def test_a_person_who_wants_another_way_gets_one_whatever_was_chosen_before(harness, agent, tmp_path):
    harness.online()
    agent.when("Decide how the 3D part", choose_reply("meshy"))
    for form, chosen in (("hard_surface", {"by": "form"}), ("organic", {"by": "user"})):
        so_far = "blender" if form == "hard_surface" else "tripo"
        state = part_state(tmp_path, backend=so_far, tried=[so_far])
        state["component"].update(formType=form, backend=so_far, backendChoice={**chosen, "switch": True})
        with harness.node("choose"):
            assert build.choose(state)["backend"] == "meshy"


def test_who_a_person_chose_while_the_part_was_built_holds_for_its_rework(harness, sites, tmp_path):
    harness.online()
    state = part_state(tmp_path, backend="blender", best={"glbPath": "p.glb", "backend": "blender"})
    state["component"].update(formType="organic", backend="blender", backendChoice={"by": "user"})
    built = surface.part_output(state)
    again = part_state(tmp_path, previous=built)
    again["component"].update(formType="organic")
    with harness.node("choose"):
        assert build.choose(again)["backend"] == "blender"
    assert not sites.checked


# ------------------------------------------------------------------ shape (Blender backend)


def builder(call: dict) -> str:
    select_trial(call["store"], call["dir"], box_glb(call["dir"] / "trial.glb"), "# the script")
    return "built"


def restart(h: Harness, ctx: RunCtx) -> RunCtx:
    """The same run in a new process: a new context object, whatever the node wrote to its state is gone."""
    again = RunCtx(h.runtime, h.records.run(ctx.run_id), threading.Event())
    again.node_id = ctx.node_id
    return again


@pytest.mark.blender
@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_direct_primitive_build_skips_agent(harness, agent, tmp_path):
    state = part_state(tmp_path)
    state["sheet"]["verified"] = True
    state["component"].update(primitive="cylinder", details=["smooth surface"])
    with harness.node("shape"):
        shape = build.shape(state)["shape"]
    assert not agent.calls and shape["parts"] == ["tower"]
    assert Path(shape["glbPath"]).is_file() and Path(shape["scriptPath"]).is_file()
    # Game triangle budgets must not reduce the editable master.
    assert shape["triangles"] == 252 > state["contract"]["budget"]["triangleBudget"]
    assert build._direct_script({**state, "attempt": 2}) is None
    assert build._direct_script({**state, "feedback": "adjust the edges"}) is None


def test_shape_builds_named_parts_to_the_contract(harness, agent, tmp_path):
    agent.when("Build the 3D part", builder)
    with harness.node("shape"):
        update = build.shape(part_state(tmp_path))
    call, = agent.calls
    assert "[1.0, 2.0, 1.0]" in call["instruction"] and "a round hatch on top" in call["instruction"]
    assert "200 triangles" not in call["instruction"], "the budget of the game model does not limit the master"
    assert "contract.json" in call["files"]
    shape = update["shape"]
    assert shape["parts"] == ["tower_body"] and shape["triangles"] == 12 and Path(shape["glbPath"]).is_file()
    assert shape["scriptPath"].endswith("build.py")
    assert update["tried"] == ["blender"] and update["backend"] == "blender" and update["checks"]["next"] is None


def test_a_directly_written_pair_does_not_count_as_a_selected_trial(harness, agent, tmp_path):
    def rogue(call):
        box_glb(call["dir"] / "output.glb")
        (call["dir"] / "build.py").write_text("# same name")
        return "built"

    agent.when("Build the 3D part", rogue)
    with harness.node("shape"), pytest.raises(Problem) as caught:
        build.shape(part_state(tmp_path))
    assert caught.value.code == "INVALID_BUILD_RECEIPT"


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


def test_a_crashed_session_is_resumed_from_the_newest_folder_that_has_a_script(harness, agent, tmp_path):
    def dies(script):
        def run(call):
            (call["dir"] / "build.py").write_text(script, encoding="utf-8")
            (call["dir"] / "notes.md").write_text("open: the hatch", encoding="utf-8")
            raise Crash()

        return run

    agent.when("Build the 3D part", dies("# first"), dies("# second"), builder)
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    for _ in range(2):
        with harness.node("shape", ctx), pytest.raises(Crash):
            build.shape(state)
        ctx = restart(harness, ctx)
    with harness.node("shape", ctx):
        update = build.shape(state)
    first, second, third = agent.calls
    assert len({call["dir"] for call in agent.calls}) == 3 and "previous" not in first["files"]
    for call, script in ((second, "# first"), (third, "# second")):
        assert "previous/build.py" in call["instruction"] and "previous/notes.md" in call["instruction"]
        assert (call["dir"] / "previous" / "build.py").read_text(encoding="utf-8") == script
    assert Path(update["shape"]["glbPath"]).parent == third["dir"]


BROKE_OFF = Problem(502, "the program ended: connection reset")
TOO_LONG = Problem(504, "not done after 1500 seconds", code="AGENT_TIMEOUT")


def session(harness, monkeypatch, *heights: float, then: Problem | None = None):
    """An agent that builds a part of each height, one after the other, and then ends like this."""
    def run(call: dict) -> str:
        for index, height in enumerate(heights):
            made = box_glb(harness.tmp / f"{height}.glb", size=(1, height, 1))
            select_trial(harness.store, call["dir"], made, f"# {height}", choose=index == len(heights) - 1)
        if then:
            raise then
        return "done"

    return run


@pytest.mark.parametrize("ended", [BROKE_OFF, TOO_LONG], ids=["broke-off", "time-limit"])
def test_what_a_session_built_before_it_broke_off_is_used(harness, agent, monkeypatch, tmp_path, ended):
    agent.when("Build the 3D part", session(harness, monkeypatch, 1.5, 2.0, then=ended))
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    with harness.node("shape", ctx):
        made = build.shape(state)["shape"]
    glb, script = Path(made["glbPath"]), Path(made["scriptPath"])
    assert "error" not in made and script.read_text() == "# 2.0" and glb.read_bytes() == (tmp_path / "2.0.glb").read_bytes()
    assert made["scriptSha256"] == file_digest(script)
    with harness.node("shape", restart(harness, ctx)):
        assert build.shape(state)["shape"]["glbPath"] == made["glbPath"] and len(agent.calls) == 1


def test_a_session_that_broke_off_without_a_model_costs_no_attempt(harness, agent, monkeypatch, tmp_path):
    agent.when("Build the 3D part", session(harness, monkeypatch, then=BROKE_OFF), builder)
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    with harness.node("shape", ctx), pytest.raises(Problem) as err:
        build.shape(state)
    assert err.value is BROKE_OFF
    with harness.node("shape", restart(harness, ctx)):
        update = build.shape(state)
    assert Path(update["shape"]["glbPath"]).is_file() and update["attempt"] == 1 and len(agent.calls) == 2


def test_builds_that_can_no_longer_be_read_are_built_again_by_the_next_try(harness, agent, monkeypatch, tmp_path):
    agent.when("Build the 3D part", session(harness, monkeypatch, 1.5, then=BROKE_OFF), builder)
    state, ctx = part_state(tmp_path), harness.ctx("shape")
    from core_daemon.workflow.model3d import build_choices
    original = build_choices._install
    def lost(store, owner, folder, entry):
        with monkeypatch.context() as m:
            m.setattr(Store, "asset_path", lambda self, ident: (_ for _ in ()).throw(Problem(404, "deleted from the library")))
            return original(store, owner, folder, entry)

    monkeypatch.setattr(build_choices, "_install", lost)
    with harness.node("shape", ctx), pytest.raises(Problem) as err:
        build.shape(state)
    assert err.value.code == "INVALID_BUILD_RECEIPT"
    monkeypatch.setattr(build_choices, "_install", original)
    with harness.node("shape", restart(harness, ctx)):
        assert Path(build.shape(state)["shape"]["glbPath"]).is_file() and len(agent.calls) == 2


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


def test_finish_only_keeps_the_original_source_and_refuses_changes_before_a_geometry_edit(harness, agent, tmp_path):
    agent.when("Build the 3D part", builder)
    state = part_state(tmp_path)
    with harness.node("shape"):
        shape = build.shape(state)["shape"]
    digest = file_digest(Path(shape["scriptPath"]))
    assert shape["scriptSha256"] == digest
    first = surface.candidate_part({**state, "shape": shape})
    painted = surface.candidate_part({**state, "previous": first, "start": "mat",
                                      "textured": good_shape(tmp_path, "painted.glb")})
    assert painted["scriptSha256"] == first["scriptSha256"] == digest
    assert painted["scriptPath"] == first["scriptPath"] == shape["scriptPath"]
    Path(shape["scriptPath"]).write_bytes(b"# external edit")
    with harness.node("shape"), pytest.raises(Problem) as caught:
        build.shape({**state, "previous": painted, "request": "revise the shape", "attempt": 2})
    assert caught.value.code == "INVALID_BUILD_RECEIPT" and len(agent.calls) == 1


def rendered(tmp: Path, name: str, shade: int) -> dict:
    views = {}
    for view, blue in (("iso_color", 0), ("back_color", 99)):
        views[view] = str(tmp / f"{name}_{view}.png")
        Image.new("RGB", (64, 48), (shade, 0, blue)).save(views[view])
    return views


def contents(folder: Path, renders: dict) -> bool:
    return all((folder / f"last_version_{view}.png").read_bytes() == Path(path).read_bytes() for view, path in renders.items())


def test_a_rebuild_sees_the_version_in_which_the_faults_were_found(harness, agent, tmp_path):
    """The check sends the second attempt back, while the first one stays the best: the pictures are of the second."""
    agent.when("Build the 3D part", builder)
    agent.when("Author the PBR material recipe", ICE)
    first, second = rendered(tmp_path, "first", 40), rendered(tmp_path, "second", 200)
    kept = {"glbPath": good_shape(tmp_path, "kept.glb")["glbPath"], "attempts": 1, "renders": first,
            "checks": {"ok": True, "score": 9.0}, "review": {"accept": False, "score": 5.0}}
    state = failing(tmp_path, fault("names", "shape"), attempt=2, best=kept, renders=second)
    _, update, route, _ = decide(harness, state)
    assert route == "shape" and update["best"]["attempts"] == 1
    state.update(update)
    for step in ("shape", "mat"):
        with harness.node(step):
            state.update(getattr(build, step)(state))
        call = agent.calls[-1]
        assert contents(call["dir"], second)
        assert "last_version_back_color.png shows the last version of this part" in call["instruction"]
    assert "previous.glb is attempt 1, which was better than the last version, attempt 2" in agent.calls[0]["instruction"]
    # What the reviewer refused is the version the reviewer looked at.
    with harness.node("partreview"):
        update = surface.apply_partreview({**state, "best": {**kept, "glbPath": state["shape"]["glbPath"]}, "review": REJECTED},
                                          {"action": "revise", "note": "x", "formValues": {"goto": "shape"}, "sourceChannel": "autopilot"})
    assert update["refused"] == {"attempts": 1, "renders": first}


def test_a_part_sent_back_by_the_review_of_the_whole_sees_itself_and_the_whole(harness, agent, monkeypatch, tmp_path):
    agent.when("Build the 3D part", builder)
    agent.when("Author the PBR material recipe", ICE)
    renders, whole = rendered(tmp_path, "part", 90), rendered(tmp_path, "whole", 150)["iso_color"]
    previous = {"glbPath": good_shape(tmp_path, "before.glb")["glbPath"], "attempts": 1, "renders": renders, "materials": ICE}
    asked = {"request": "the hatch is too small", "previous": previous, "assemblyComparison": whole, "assemblyRevision": 1}
    asked["circled"] = circled = list(rendered(tmp_path, "circled", 210).values())
    for step, state in (("shape", part_state(tmp_path, **asked)), ("mat", unwrapped_state(tmp_path, **asked))):
        with harness.node(step):
            getattr(build, step)(state)
        call = agent.calls[-1]
        assert contents(call["dir"], renders)
        assert (call["dir"] / "assembly_comparison.png").read_bytes() == Path(whole).read_bytes()
        assert [(call["dir"] / f"circled_{number}.png").read_bytes() for number in (1, 2)] == [Path(path).read_bytes() for path in circled]
    painter = Painter(monkeypatch, png((10, 20, 30)))
    with harness.node("picture"):
        build.picture({**site_state(tmp_path), **asked, "singlePath": None})
    assert painter.refs[0][-5:] == [Path(path).read_bytes() for path in (*renders.values(), whole, *circled)]
    # A part that is built for the first time has none, and the shape a person sends back is the model that is handed over.
    with harness.node("shape"):
        build.shape(part_state(tmp_path))
    assert not [name for name in agent.calls[-1]["files"] if name.startswith(("last_version", "assembly_comparison", "circled"))]
    state = part_state(tmp_path, shape=good_shape(tmp_path, "sent_back.glb"), best={**previous, "attempts": 1}, attempt=2)
    state.update(build.apply_shape(state, {"action": "revise", "note": "wider"}))
    with harness.node("shape"):
        build.shape(state)
    assert (agent.calls[-1]["dir"] / "previous.glb").read_bytes() == (tmp_path / "sent_back.glb").read_bytes()
    assert not [name for name in agent.calls[-1]["files"] if name.startswith("last_version")]


@pytest.mark.parametrize("node, apply, route", [("shape", build.apply_shape, build.route_shape),
                                                ("mat", surface.apply_mat, surface.route_mat)], ids=["shape", "mat"])
def test_a_persons_note_redoes_only_that_step(harness, tmp_path, node, apply, route):
    state = unwrapped_state(tmp_path)
    update = apply(state, {"action": "revise", "note": "make the hatch bigger"})
    assert update["feedback"] == "make the hatch bigger" and update["attempt"] == 2
    assert route({**state, **update}) == node
    assert not apply(state, {"action": "approve"}) and route(state) is None


# ------------------------------------------------------------------ ready + picture + website (the model websites)


def site_state(tmp: Path, backend: str = "tripo", **over) -> dict:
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
    monkeypatch.setattr(gates, "task_id", lambda: "t")  # these nodes run outside a graph
    return asked


def on_site(h: Harness, sites: Websites, state: dict, glb: Path, ctx: RunCtx | None = None) -> dict:
    """The part from a website whose agent succeeds at once."""
    sites.script.append(lambda visit: visit.make(glb))
    with h.node("website", ctx):
        return build.website(state)


def test_only_the_picture_of_the_part_alone_is_ever_sent(harness, sites, tmp_path):
    harness.online()
    state = {**site_state(tmp_path), "singlePath": None}
    state["conceptPath"] = state["component"]["cropPath"]
    for sheet in ({}, {"path": state["conceptPath"]}):
        with harness.node("website"), pytest.raises(Problem) as err:
            build.website({**state, "sheet": sheet})
        assert err.value.code == "WORKFLOW_PART_IMAGE_REQUIRED"
    assert not sites.visits
    assert build.route_ready({**state, "ready": True}) == "picture"
    assert build.route_ready({**site_state(tmp_path), "ready": True}) == "website"


def test_the_website_gets_the_part_and_its_model_is_fitted_to_the_contract(harness, sites, monkeypatch, tmp_path):
    harness.online()
    ask(monkeypatch)
    state, ctx = site_state(tmp_path), harness.ctx("website")
    update = on_site(harness, sites, state, box_glb(tmp_path / "site.glb", size=(10.0, 20.0, 10.0)), ctx)
    (visit,) = sites.visits
    task = visit.task
    assert (task.site, task.picture, task.label) == ("tripo", Path(state["singlePath"]), "炮塔")
    assert "a gun turret" in task.description and "Only the shape counts" in task.good
    shape = update["shape"]
    assert shape["assetId"] == website_task.delivered(harness.store, task).asset_id and shape["parts"] == ["tower_body"]
    assert max(audit_delivery(Path(shape["glbPath"]))["bounds"]["size"]) == pytest.approx(2.0, rel=0.01)
    assert update["tried"] == ["tripo"] and build.route_website({**state, **update}) == "uv"
    said = " ".join(e["payload"].get("text", "") for e in harness.records.events(ctx.root_run_id) if e["kind"] == "log")
    assert "炮塔 在 Tripo 上建好了：low-poly model without texture, 20 credits" in said
    # Run again after a crash, the same step finds its model; another attempt orders another one.
    with harness.node("website", restart(harness, ctx)):
        assert build.website(state)["shape"]["assetId"] == shape["assetId"]
    assert len(sites.visits) == 1
    on_site(harness, sites, {**state, "tried": ["tripo"], "attempt": 2}, box_glb(tmp_path / "next.glb", size=(1.0, 1.0, 1.0)), ctx)
    assert sites.visits[1].task.id != task.id


# ------------------------------------------------------------------ the single picture a website needs


class Painter:
    """The image channel of the settings."""

    def __init__(self, monkeypatch, *pictures):
        self.pictures, self.prompts, self.refs = list(pictures), [], []
        monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: {
            "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})
        image_channel.painter(monkeypatch, self.draw)

    def draw(self, prompt, refs):
        self.prompts.append(prompt)
        self.refs.append(refs)
        picture = self.pictures.pop(0)
        if isinstance(picture, Exception):
            raise picture
        return picture


def png(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_a_missing_picture_is_drawn_once_and_kept_with_the_part(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, png((10, 20, 30)))
    state, ctx = {**site_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    with harness.node("picture", ctx):
        update = build.picture(state)
    with harness.node("picture", restart(harness, ctx)):
        assert build.picture(state) == update
    assert len(painter.prompts) == 1 and "a gun turret" in painter.prompts[0]
    assert build._part_reference({**state, **update}) == Path(update["singlePath"])
    with harness.node("partcheck"):
        part = surface.candidate_part({**state, **update, "shape": good_shape(tmp_path)})
    assert build._part_reference({**part_state(tmp_path), "singlePath": None, "previous": part}) == Path(update["singlePath"])


def test_a_change_reaches_the_picture_and_the_website_and_is_drawn_once(harness, sites, monkeypatch, tmp_path):
    harness.online()
    ask(monkeypatch)
    glb = box_glb(tmp_path / "site.glb")
    painter = Painter(monkeypatch, png((10, 20, 30)), png((40, 50, 60)))
    before = tmp_path / "before.png"
    before.write_bytes(png((1, 2, 3)))
    state = {**site_state(tmp_path), "singlePath": None, "previous": {"glbPath": "x", "singlePath": str(before)}}
    state["component"]["description"] = "turret " * 200
    assert build._part_reference(state) == before, "nothing is to change: the picture there is serves again"
    state["request"] = "make the barrel twice as long"
    ctx = harness.ctx("picture")
    assert build.route_ready({**state, "ready": True}) == "picture"
    for _ in (1, 2):
        with harness.node("picture", restart(harness, ctx) if _ == 2 else ctx):
            drawn = build.picture(state)
    assert len(painter.prompts) == 1 and state["request"] in painter.prompts[0] and painter.refs[0][-1] == before.read_bytes()
    state.update(drawn)
    on_site(harness, sites, state, glb)
    assert state["request"] in sites.visits[-1].task.description
    # The check refuses that version: what is wrong with it comes on top, in a picture of its own.
    with harness.node("partcheck"):
        state["best"] = surface.candidate_part({**state, "shape": good_shape(tmp_path)})
        state.update(surface.prepare_rework(state, "shape", "the muzzle is closed", "checks"))
    assert build.route_ready({**state, "ready": True}) == "picture"
    with harness.node("picture", ctx):
        again = build.picture(state)
    assert again["singlePath"] != drawn["singlePath"] and len(painter.prompts) == 2
    on_site(harness, sites, {**state, **again}, box_glb(tmp_path / "next.glb", size=(1.0, 3.0, 1.0)))
    for text in (painter.prompts[1], sites.visits[-1].task.description):
        assert state["request"] in text and "the muzzle is closed" in text


def test_the_same_fault_found_twice_gets_a_new_picture_each_time(harness, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, *(png((shade, 0, 0)) for shade in (50, 100, 150)))
    state, ctx = {**site_state(tmp_path), "singlePath": None}, harness.ctx("picture")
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


@pytest.mark.parametrize("changed", [True, False])
def test_a_website_is_offered_for_a_part_without_a_picture_when_somebody_can_draw_it(harness, monkeypatch, tmp_path, changed):
    Painter(monkeypatch)
    harness.online()
    state = site_state(tmp_path)
    if changed:
        state.update(request="a longer barrel", previous={"glbPath": "x", "singlePath": state["singlePath"]})
    state["singlePath"] = None
    with harness.node("choose") as ctx:
        assert "tripo" in build.gather_facts(ctx, state)["available"]
        monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: None)
        monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
        assert build.gather_facts(ctx, state)["available"] == ["blender"]


def test_a_picture_that_cannot_be_drawn_stops_the_part_with_the_reason(harness, sites, monkeypatch, tmp_path):
    painter = Painter(monkeypatch, Problem(402, "quota used up"), *[b"no picture"] * 4, png((10, 20, 30)))
    asked = ask(monkeypatch)
    state, ctx = {**site_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    with harness.node("picture", ctx), pytest.raises(Problem, match="quota used up"):
        build.picture(state)
    with harness.node("picture", ctx), pytest.raises(Problem):
        build.picture(state)
    with harness.node("picture", ctx):
        assert Path(build.picture(state)["singlePath"]).is_file()
    assert len(painter.prompts) == 6 and not asked and not sites.visits


def test_a_reference_that_comes_back_unchanged_is_drawn_anew(harness, monkeypatch, tmp_path):
    state, ctx = {**site_state(tmp_path), "singlePath": None}, harness.ctx("picture")
    crop = Path(state["component"]["cropPath"])
    Image.new("RGBA", (64, 64), (200, 200, 210, 255)).save(crop)
    painter = Painter(monkeypatch, crop.read_bytes(), png((10, 20, 30)))
    with harness.node("picture", ctx):
        drawn = Path(build.picture(state)["singlePath"])
    assert len(painter.prompts) == 2 and Image.open(drawn).convert("RGB").getpixel((0, 0)) == (10, 20, 30)


def test_nobody_to_draw_the_picture_stops_and_never_changes_the_builder(harness, sites, monkeypatch, tmp_path):
    monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: ("claude", "mock"))
    with harness.node("picture") as ctx, pytest.raises(Problem) as err:
        build.picture({**site_state(tmp_path), "singlePath": None})
    assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "生图渠道" in str(err.value)
    assert not sites.visits and harness.records.doubts(ctx.root_run_id) == []


def test_an_offline_website_is_put_to_the_person_even_in_an_unattended_run(harness, sites, monkeypatch, tmp_path):
    harness.offline()
    state, ctx = site_state(tmp_path), harness.ctx("ready")
    asked = ask(monkeypatch, "approve", "fallback")
    with harness.node("ready", ctx):
        update = build.ready(state)
    assert len(asked) == 2 and all(q["personOnly"] and "桌面版没有在线" in q["summary"] for q in asked)
    assert [(o["action"], o["label"]) for o in asked[0]["options"]] == [
        ("approve", "已处理，继续"), ("fallback", "改用 Blender 建"), ("abort", "停止")]
    assert not sites.visits and update["backend"] == "blender"
    # The person's own choice: the agent does not go back to the website later.
    assert update["component"]["backendChoice"]["by"] == "user" and not surface._can_switch({**state, **update})
    assert build.route_ready({**state, **update}) == "shape"
    (doubt,) = harness.records.doubts(ctx.root_run_id)
    assert doubt["componentId"] == "tower" and all(word in doubt["what"] for word in ("Tripo", "Blender", "桌面版没有在线"))


def test_the_builder_that_was_chosen_goes_on_as_soon_as_it_can(harness, monkeypatch, tmp_path):
    harness.offline()
    state = site_state(tmp_path)
    ask(monkeypatch, lambda: harness.online() or "approve")
    with harness.node("ready") as ctx:
        update = build.ready(state)
    assert update == {"ready": True} and build.route_ready({**state, **update}) == "website"
    assert harness.records.doubts(ctx.root_run_id) == []


def test_giving_the_website_up_builds_with_blender_and_leaves_a_doubt(harness, sites, monkeypatch, tmp_path):
    harness.online()
    state, ctx = site_state(tmp_path, "meshy"), harness.ctx("website")
    asked = ask(monkeypatch, "fallback")
    sites.script = [lambda visit: visit.finish(Outcome("failed", reason="这张图被网站拒绝了"))]
    with harness.node("website", ctx):
        update = build.website(state)
    assert asked[0]["data"] == {"provider": "meshy", "componentId": "tower"} and "炮塔：这张图被网站拒绝了" in asked[0]["summary"]
    assert (update["backend"], update["tried"], update["shape"]) == ("blender", ["meshy"], {})
    assert build.route_website({**state, **update}) == "shape"
    assert "这张图被网站拒绝了" in harness.records.doubts(ctx.root_run_id)[0]["what"]


def test_a_model_that_cannot_be_used_is_followed_by_another_one(harness, sites, monkeypatch, tmp_path):
    harness.online()
    asked, fetch, broken = ask(monkeypatch, "approve"), build._fetch_model, []

    def refuses(ctx, state, asset_id):
        if asset_id in broken:
            raise ValueError("no mesh in it")
        return fetch(ctx, state, asset_id)

    def useless(visit):
        glb = box_glb(tmp_path / f"useless{len(broken)}.glb", size=(1.0, 1.0, 1.0 + len(broken)))
        broken.append(visit.download(glb))
        visit.finish(Outcome("model", asset_id=broken[-1], reason="x"))

    monkeypatch.setattr(build, "_fetch_model", refuses)
    good = box_glb(tmp_path / "good.glb", size=(1.0, 3.0, 1.0))
    sites.script = [useless, lambda visit: visit.make(good)]
    with harness.node("website"):
        assert build.website(site_state(tmp_path))["shape"]["assetId"] not in broken
    assert not asked and "no mesh in it" in sites.visits[1].task.good and "Only the shape counts" in sites.visits[1].task.good
    # Three of them in a row are more than a slip: then the person hears about it.
    better = box_glb(tmp_path / "better.glb", size=(1.0, 4.0, 1.0))
    sites.script = [useless, useless, useless, lambda visit: visit.make(better)]
    with harness.node("website"):
        assert build.website(site_state(tmp_path))["shape"]["assetId"] not in broken
    assert len(asked) == 1 and "不能用" in asked[0]["title"] and "no mesh in it" in asked[0]["summary"]


# ------------------------------------------------------------------ signed in or not


@pytest.mark.parametrize("signed, expected", [
    pytest.param({"tripo": True, "meshy": False}, ["blender", "tripo"], id="tripo"),
    pytest.param({"tripo": True, "meshy": None}, ["blender", "tripo", "meshy"], id="one-that-does-not-say"),
    pytest.param({"tripo": False, "meshy": False}, ["blender"], id="neither"),
    pytest.param(None, ["blender"], id="no-desktop-app"),
])
def test_only_the_websites_the_user_is_signed_in_to_are_offered(harness, agent, sites, tmp_path, signed, expected):
    harness.online()
    if signed:
        sites.signed.update(signed)
    else:
        harness.offline()
    agent.when("Decide how the 3D part", choose_reply("blender"))
    ctx = harness.ctx("choose")
    with harness.node("choose", ctx):
        update = build.choose(part_state(tmp_path))
    choice = update["component"]["backendChoice"]
    assert update["backend"] == "blender" and build.route_choose(update) == "shape"
    assert choice["available"] == expected and choice["by"] == "agent" and choice["reason"]
    assert len(agent.calls) == (len(expected) > 1)
    logs = " ".join(e["payload"].get("text", "") for e in harness.records.events(ctx.root_run_id) if e["kind"] == "log")
    if signed:
        assert ("Tripo" in logs, "Meshy" in logs) == (signed["tripo"] is False, signed["meshy"] is False)
    else:
        assert not sites.checked and "桌面版没有在线" in logs


def test_a_website_that_keeps_failing_is_not_offered(harness, agent, sites, tmp_path):
    harness.online()
    sites.signed["meshy"] = False
    for _ in range(provider_login.FAILURES_TO_REST):
        provider_login.session_ended(harness.store, "tripo", "failed")
    with harness.node("choose"):
        assert build.choose(part_state(tmp_path))["component"]["backendChoice"]["available"] == ["blender"]


def test_a_program_that_cannot_work_on_a_page_gets_no_website_offered_and_the_run_says_why(harness, agent, sites, monkeypatch, tmp_path):
    harness.online()
    installed(monkeypatch, "cursor")
    with harness.node("choose") as ctx:
        assert build.choose(part_state(tmp_path))["component"]["backendChoice"]["available"] == ["blender"]
    assert not sites.checked
    assert any("Cursor Agent 不能操作建模网站" in e["payload"].get("text", "") for e in harness.records.events(ctx.root_run_id))


def test_a_part_chosen_for_a_signed_out_website_asks_before_a_picture_is_drawn(harness, sites, monkeypatch, tmp_path):
    harness.online()
    sites.signed["tripo"] = False
    asked = ask(monkeypatch, lambda: sites.signed.update(tripo=True) or "approve")
    with harness.node("ready") as ctx:
        assert build.ready(site_state(tmp_path)) == {"ready": True}
    assert len(asked) == 1 and "没有登录 Tripo" in asked[0]["summary"]
    assert not sites.visits and harness.records.doubts(ctx.root_run_id) == []


# ------------------------------------------------------------------ the websites through the real runtime


def part_definition(*names: str, stand_ins=(), digest=None, entry="choose", **graph) -> WorkflowDefinition:
    """The real steps with these names (all of them without any), and steps that do nothing where the others were."""
    nodes = [n for n in build.part_nodes() if not names or n.id in names]
    nodes += [NodeSpec(name, name, "high", "program", fn=lambda state: {}) for name in stand_ins]
    return WorkflowDefinition(
        id="model_3d.standard", domain="model_3d", label="part", main="build", stages=(StageSpec("high", "High"),), digest=digest,
        graphs={"build": GraphSpec(name="build", state=PartState, entry=entry, nodes=nodes, **graph)})


@pytest.fixture
def define():
    yield lambda *names, **kw: registry.register(part_definition(*names, **kw))
    registry.unregister("model_3d.standard")


@pytest.fixture
def runtime_flow(harness, agent, define):
    def digest(state: dict) -> dict:
        shape = state.get("shape") or {}
        summary = {"backend": state.get("backend"), "glb": bool(shape.get("glbPath"))}
        return {"assetId": None, "summary": json.dumps(summary), "passed": True}

    define("choose", "shape", "ready", "picture", "website", stand_ins=["uv", "partcheck"], enter=build.enter,
           enters=("uv",), digest=digest)
    agent.when("Build the 3D part", builder)
    return harness


def start_part(h: Harness, tmp: Path, mode: str, **over):
    state = {**site_state(tmp), **over}
    state["component"]["backendChoice"] = {"by": "user"}
    policy = {"mode": mode, "stops": {}, "maxRework": 2, "spendCap": {}}
    run = h.runtime.start("model_3d.standard", state, policy=policy)
    return run["run_id"]


def digest_of(h: Harness, run_id: str) -> dict:
    wait_for(lambda: h.records.run(run_id)["status"] == "completed")
    return json.loads(h.runtime.detail(run_id)["digest"]["summary"])


def question_of(h: Harness, run_id: str) -> dict:
    wait_for(lambda: h.records.run(run_id)["status"] == "waiting_human")
    (pending,) = h.runtime.detail(run_id)["interrupts"]
    return pending


def answer(h: Harness, run_id: str, action: str) -> None:
    h.runtime.resume(run_id, {"interruptId": question_of(h, run_id)["interruptId"], "action": action}, "in_app")


def test_offline_website_asks_a_person_even_in_an_automatic_run_and_the_other_way_builds_with_blender(runtime_flow, sites, tmp_path):
    h = runtime_flow
    h.offline()
    run_id = start_part(h, tmp_path, "auto")
    asked = question_of(h, run_id)
    assert asked["kind"] == "manual_action" and "Tripo" in asked["title"] and h.records.doubts(run_id) == []
    answer(h, run_id, "fallback")
    assert digest_of(h, run_id) == {"backend": "blender", "glb": True}
    assert not sites.visits and len(h.records.doubts(run_id)) == 1


def test_the_picture_is_only_paid_for_once_the_website_can_take_it(runtime_flow, sites, monkeypatch, tmp_path):
    h, painter = runtime_flow, Painter(monkeypatch, png((10, 20, 30)))
    h.offline()
    run_id = start_part(h, tmp_path, "auto", singlePath=None)
    question_of(h, run_id)
    assert painter.prompts == []
    h.online()  # the person starts the desktop app
    glb = box_glb(tmp_path / "site.glb", size=(5.0, 10.0, 5.0))
    sites.script = [lambda visit: visit.finish(Outcome("needs_person", what="payment", reason="没有积分了")), lambda visit: visit.make(glb)]
    answer(h, run_id, "approve")
    wait_for(lambda: len(sites.visits) == 1)
    assert "没有积分了" in question_of(h, run_id)["summary"]
    answer(h, run_id, "approve")
    assert digest_of(h, run_id) == {"backend": "tripo", "glb": True}
    assert len(painter.prompts) == 1 and {visit.task.picture.name for visit in sites.visits} == {"original.png"}
    assert len({visit.task.id for visit in sites.visits}) == 1


# ------------------------------------------------------------------ mat


def unwrapped_state(tmp: Path, **over) -> dict:
    glb = box_glb(tmp / "unwrapped.glb", material=ice_material())
    return part_state(tmp, backend="blender", shape=good_shape(tmp), unwrapped={"glbPath": str(glb)}, **over)


ITEMS = [{"id": "a", "kind": "shape", "text": "painted pattern"}, {"id": "b", "kind": "shape", "text": "raised rim"},
         {"id": "m", "kind": "mat", "text": "finish"}]


def review_answer(a="yes", b="yes", m="yes", *, score=9.2, issues=(), fix="mat") -> dict:
    return {"visualPass": True, "score": score, "issues": list(issues), "checklist": [
        {"id": key, "present": value, **({"fix": fix} if value == "no" and key != "b" else {})}
        for key, value in (("a", a), ("b", b), ("m", m))]}


@pytest.mark.parametrize("answer, accept, targets", [
    pytest.param(review_answer(issues=[{"from": "mat", "what": "an alternate finish", "optional": True,
                                       "priority": "minor", "kind": "other"}]), True, [], id="optional"),
    pytest.param(review_answer(score=5.9), True, [], id="informational-score"),
    # The finish is never repaired by a new shape, and a detail that is only painted needs none.
    pytest.param(review_answer(m="no", fix="shape"), False, ["mat"], id="finish"),
    pytest.param(review_answer(a="no"), False, ["mat"], id="painted-detail"),
    pytest.param(review_answer(a="no", b="no"), False, ["shape", "mat"], id="painted-and-built-detail"),
    pytest.param(review_answer(issues=[{"from": "mat", "what": "reduce roughness"}]), False, ["mat"], id="correction"),
])
def test_a_review_accepts_only_a_complete_part_and_sends_each_defect_to_its_step(answer, accept, targets):
    checked = surface._check_review(answer, ITEMS)
    faults = surface._review_faults(checked)
    assert checked["accept"] is accept and (targets is None or surface._targets(faults, {}) == targets)
    if targets == ["shape", "mat"]:
        state = {"component": {"id": "component"}, "review": {**checked, "next": "shape"},
                 "feedback": surface._feedback(faults, ["shape"])}
        instruction = surface._mat_instruction(state, ["domain"])
        assert "painted pattern" in instruction and "raised rim" not in instruction


@pytest.mark.parametrize("answer, message", [
    pytest.param({**review_answer(), "checklist": review_answer()["checklist"][:1]}, "no answer for checklist item", id="missing"),
    pytest.param({**review_answer(), "checklist": review_answer()["checklist"] * 2}, "exactly once", id="twice"),
    pytest.param({**review_answer(), "visualPass": None}, "visualPass", id="missing-visual-decision"),
    pytest.param({**review_answer(), "visualPass": False}, "concrete required", id="unexplained-refusal"),
    pytest.param(review_answer(issues=["unrouted"]), 'needs "from"', id="unstructured"),
    pytest.param(review_answer(a="maybe"), '"present" must be', id="unknown-answer"),
    pytest.param(review_answer(a="no", fix="bad"), "to mat or shape", id="unknown-step"),
    pytest.param(review_answer(issues=[{"from": "unknown", "what": "x"}]), 'needs "from"', id="correction-from-nowhere"),
])
def test_a_review_that_cannot_be_used_is_refused(answer, message):
    with pytest.raises(ValueError, match=message):
        surface._check_review(answer, ITEMS)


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
    review = surface._check_review({"visualPass": False, "score": 8.0, "checklist": [],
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
    assert item["id"] == "surface_1" and item["kind"] == "mat"
    answer = {"visualPass": False, "issues": [], "score": 9, "checklist": [{"id": "surface_1", "present": "no", "note": "wrong finish"}]}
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


def test_mat_writes_a_validated_recipe_for_every_part(harness, agent, tmp_path):
    incomplete = {"tower_body": {"layers": [{"type": "base", "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal"}]}}
    agent.when("Author the PBR material recipe", incomplete, {"another_part": STEEL["tower_body"]}, ICE)
    with harness.node("mat"):
        update = surface.mat(unwrapped_state(tmp_path))
    first, second, third = agent.calls
    listed = json.loads((first["dir"] / "parts.json").read_text(encoding="utf-8"))
    assert "tower_body" in listed["parts"].values()
    assert len(listed["objectFrames"]["tower_body"]["principalAxes"]) == 3
    assert "localOriginM" in first["instruction"] and "principalAxes" in first["instruction"]
    assert {"parts.json", "vocabulary.json"} <= set(first["files"]) and "weathered steel" in first["instruction"]
    # What the validator says goes back to the model.
    assert "missing required parameter" in second["instruction"]
    assert "tower_body" in third["instruction"] and "missing authored material stack" in third["instruction"]
    assert update["materials"] == surface.material_process.validate_authored_materials(ICE)
    assert update["checks"]["next"] is None


def test_material_repair_sees_the_measured_mask_coverage_and_exact_targets(harness, agent, tmp_path):
    meta = [{"atlas": 0, "proximityFalloffM": .44, "surfaces": {"tower_body": {
        "texels": 100, "layerCoverage": [{"activeTexels": 82, "meanWeight": .74, "maxWeight": 1}],
        "medianBaseColor": "#456789", "proximity": []}}}]
    previous = {"checks": {"surfaceCoverage": meta}, "materials": STEEL}
    state = unwrapped_state(tmp_path, best=previous, feedback="adjust the finish")
    agent.when("Author the PBR material recipe", ICE)
    with harness.node("mat"):
        surface.mat(state)
    call, = agent.calls
    assert json.loads((call["dir"] / "previous_masks.json").read_text(encoding="utf-8")) == meta
    assert "R = 0.44 m" in call["instruction"] and "meanWeight" in call["instruction"]
    part = STEEL["tower_body"]
    stale = {"layers": [{**part["layers"][0], "mask": {
        "source": "near_part", "parts": ["Body"], "low": .1, "high": .2}}]}
    with pytest.raises(ValueError, match="Unknown near_part"):
        surface._check_recipe({"Body:front": stale}, ["Body:front"], nodes=["body"])
    assert surface._check_recipe({"Body:front": stale}, ["Body:front"], nodes=["Body"])


# ------------------------------------------------------------------ partcheck


def checked_state(tmp: Path, glb: Path, recipe=ICE, **over) -> dict:
    return part_state(
        tmp, backend="blender", shape=good_shape(tmp), materials=recipe, textured={"glbPath": str(glb)}, **over
    )


def test_partcheck_passes_a_clean_part_and_keeps_translucent_ice_translucent(harness, tmp_path):
    glb = box_glb(tmp_path / "textured.glb", material=ice_material())
    state = checked_state(tmp_path, glb)
    frame = {"principalAxes": [[0, 0, 1], [1, 0, 0], [0, 1, 0]], "localSpanM": [2, 1, .2]}
    state["textured"]["meta"] = {
        "partMeasurements": {"tower_body": frame, "other": frame},
        "textureSets": [{"parts": ["tower_body"], "index": 0, "proximityFalloffM": .44,
                         "partMeta": {"tower_body": {"texels": 64, "medianBaseColor": "#654321", "proximity": [],
                                                     "layerCoverage": [{"activeTexels": 64}]}}}],
    }
    with harness.node("partcheck"):
        update = surface.partcheck(state)
    checks = update["checks"]
    assert checks["surfaceCoverage"][0]["bakedFrames"] == {"tower_body": frame}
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


@pytest.mark.parametrize("textured, found", [
    # The code of the script says which step can solve it, whatever words the message has.
    pytest.param({"error": "blocked", "code": "UV_INVALID"}, ("textured", "uv"), id="no-uvs"),
    pytest.param({"error": "the brush for part `louvre` is unknown", "code": None}, ("textured", "mat"), id="no-textures"),
    pytest.param(None, ("no_model", "shape"), id="no-model"),
])
def test_partcheck_reports_what_earlier_steps_could_not_do(harness, tmp_path, textured, found):
    state = part_state(tmp_path, **({"shape": good_shape(tmp_path), "textured": textured} if textured else {}))
    with harness.node("partcheck"):
        checks = surface.partcheck(state)["checks"]
    assert not checks["ok"] and found in [(f["id"], f["fix"]) for f in checks["faults"]]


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


@pytest.mark.parametrize("backend, faults, goto, wiped", [
    pytest.param("blender", [("names", "shape"), ("uv", "mat")], "shape",
                 {"shape": {}, "unwrapped": {}, "textured": {}, "materials": None}, id="shape"),
    pytest.param("tripo", [("scale", "shape")], "ready",
                 {"shape": {}, "unwrapped": {}, "textured": {}, "materials": None}, id="shape-from-a-provider"),
    pytest.param("blender", [("uv", "mat")], "mat", {"textured": {}, "materials": None}, id="surface-keeps-the-geometry"),
])
def test_a_fault_goes_back_to_its_step_and_wipes_everything_after_it(harness, tmp_path, backend, faults, goto, wiped):
    state = failing(tmp_path, *(fault(*f) for f in faults), unwrapped={"glbPath": "x"}, textured={"glbPath": "y"}, materials=ICE)
    state["backend"] = backend
    decision, update, route, _ = decide(harness, state)
    assert decision["action"] == "revise" and route == goto and update["attempt"] == 2
    # Only what that step can repair is said to it.
    assert [f"{name} is wrong" in update["feedback"] for name, _ in faults] == [n == 0 for n in range(len(faults))]
    assert {k: update[k] for k in ("shape", "unwrapped", "textured", "materials") if k in update} == wiped
    assert update["best"]["glbPath"] == state["shape"]["glbPath"]


@pytest.mark.parametrize("node", ["partcheck", "partreview"])
def test_words_on_a_picture_of_a_part_reach_its_rework_and_a_mark_alone_leaves_the_faults(harness, tmp_path, node):
    state = failing(tmp_path, fault("uv", "mat"))
    if node == "partreview":
        state = {**state, "best": surface.candidate_part(state), "review": {
            "accept": False, "score": 4, "corrections": [{"what": "uv is wrong", "from": "mat"}]}}
    told = []
    for note in ("darker", ""):
        with harness.node(node):
            said = {"action": "revise", "itemDecisions": {"side": {"accept": False, "note": note}}, "formValues": {"goto": "mat"}, "sourceChannel": "in_app"}
            told.append(getattr(surface, f"apply_{node}")(state, said)["feedback"])
    assert "side: darker" in told[0] and "uv is wrong" in told[1]


def test_warnings_alone_never_cause_a_rework(harness, tmp_path):
    state = failing(tmp_path, fault("aspect", "shape", "warning"))
    decision, update, route, ctx = decide(harness, state)
    assert decision == {"action": "approve"} and route is None and update["best"]["attempts"] == 1
    assert harness.records.doubts(ctx.root_run_id) == []


REJECTED = {"accept": False, "score": 3.0, "next": None, "issues": [],
            "checklist": [{"id": "d1", "text": "a hatch", "kind": "shape", "present": "no", "note": ""}]}


@pytest.mark.parametrize("node, attempt, limit, action", [
    ("partcheck", 2, 2, "revise"),
    ("partcheck", 3, 2, "approve"),
    ("partcheck", 1, 0, "approve"),
    # The check and the review share one budget.
    ("partreview", 3, 2, "approve"),
])
def test_rework_stops_at_the_limit_of_the_policy_and_keeps_the_part_with_a_doubt(harness, tmp_path, node, attempt, limit, action):
    if node == "partcheck":
        state, wrong = failing(tmp_path, fault("names", "shape"), attempt=attempt), "names is wrong"
    else:
        state, wrong = reviewable(tmp_path, attempt=attempt, review=REJECTED), "a hatch"
    decision, update, route, ctx = decide(harness, state, node, max_rework=limit)
    assert decision["action"] == action
    doubts = harness.records.doubts(ctx.root_run_id)
    if action == "revise":
        assert route == "shape" and not doubts
        return
    assert route is None and update["best"]["glbPath"] == (state.get("best") or state["shape"])["glbPath"]
    (doubt,) = doubts
    assert doubt["componentId"] == "tower" and "炮塔" in doubt["what"] and wrong in doubt["what"]


@pytest.mark.parametrize("choice, action", [
    pytest.param({"by": "agent", "available": ["blender", "tripo"]}, "fallback", id="chosen-by-the-agent"),
    pytest.param({"by": "user", "available": ["blender", "tripo"]}, "revise", id="chosen-by-the-user"),
    pytest.param({"by": "agent", "available": ["blender"]}, "revise", id="nothing-else-available"),
])
def test_after_two_failures_only_a_backend_the_agent_chose_is_switched(harness, tmp_path, choice, action):
    state = failing(tmp_path, fault("names", "shape"), attempt=2, tried=["blender", "blender"])
    state["component"]["backendChoice"] = choice
    decision, update, route, _ = decide(harness, state)
    assert decision["action"] == action and update["attempt"] == 3
    assert route == ("choose" if action == "fallback" else "shape")
    if action == "fallback":
        assert update["component"]["backendChoice"]["switch"] is True


def test_the_best_scoring_version_is_kept_not_the_last(harness, tmp_path):
    best, kept = None, []
    for attempt, score in ((1, 8.0), (2, 3.0), (3, 9.5)):
        state = failing(tmp_path, fault("names", "shape"), score=score, attempt=attempt, best=best)
        best = decide(harness, state)[1]["best"]
        kept.append([best["attempts"], *(other["attempts"] for other in best["others"])])
    assert kept == [[1], [1, 2], [3, 1, 2]]


def version(attempt: int, score: float, accept: bool | None = None, review: float = 0, **checks) -> dict:
    return {"attempts": attempt, "checks": {"score": score, **checks},
            **({} if accept is None else {"review": {"accept": accept, "score": review}})}


@pytest.mark.parametrize("best, candidate, reviewed, kept", [
    pytest.param(version(1, 9, False, 4), version(2, 7), False, 2, id="a-rejected-one-gives-way-to-an-unreviewed-one"),
    pytest.param(version(1, 9, True, 9), version(2, 7, True, 7), False, 1, id="the-better-of-two-accepted"),
    pytest.param(version(1, 9, False, 8, ok=True), version(2, 1, ok=False), False, 1,
                 id="a-broken-one-is-not-better-for-being-unreviewed"),
    pytest.param(version(1, 8, ok=False), version(2, 8, False, 7, ok=False), True, 2,
                 id="after-a-review-a-draft-cannot-displace-the-reviewed-one"),
    pytest.param({**version(2, 8, False, 7, ok=False), "others": [version(1, 8, ok=False)]}, version(3, 7, False, 5, ok=False), True, 2,
                 id="the-better-of-two-rejected"),
    pytest.param(version(2, 8, False, 7, ok=False), version(3, 6, False, 5, ok=True), True, 3, id="one-that-passes-the-checks-wins"),
])
def test_which_of_two_versions_is_kept(best, candidate, reviewed, kept):
    assert surface.promote(best, candidate, reviewed=reviewed)["attempts"] == kept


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


def test_a_material_only_rejection_keeps_the_shape_and_uv_of_the_reviewed_build(harness, agent, tmp_path):
    state = unwrapped_state(tmp_path, start="shape", materials=ICE, checks={"ok": True, "score": 9},
                            textured=good_shape(tmp_path, "painted.glb"))
    state["best"] = surface.candidate_part(state)
    before = {key: file_digest(Path(state[key]["glbPath"])) for key in ("shape", "unwrapped")}
    answer = review_answer(m="no", score=4, issues=[{"from": "mat", "what": "change the finish"}])
    state["review"] = surface._check_review(answer, ITEMS)
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision["action"] == "revise" and route == "mat"
    revised = {**state, **update}
    assert revised["materials"] is None and not revised["textured"]
    assert "change the finish" in revised["feedback"]
    agent.when("Author the PBR material recipe", ICE)
    with harness.node("mat"):
        surface.mat(revised)
    assert len(agent.calls) == 1 and "change the finish" in agent.calls[0]["instruction"]
    for key, digest in before.items():
        assert revised[key]["glbPath"] == state[key]["glbPath"]
        assert file_digest(Path(revised[key]["glbPath"])) == digest


@pytest.mark.parametrize("legacy", [False, True])
def test_a_material_revision_binds_the_reviewed_uv_and_palette_across_ranking_changes(harness, agent, tmp_path, legacy):
    old = unwrapped_state(tmp_path, start="shape", materials=ICE, checks={"ok": True, "score": 9})
    script = tmp_path / "source.py"
    script.write_bytes(b"import bpy\n")
    old["shape"].update(scriptPath=str(script), scriptSha256=file_digest(script))
    painted = box_glb(tmp_path / "painted.glb", material=ice_material())
    reviewed = surface.candidate_part({**old, "textured": {"glbPath": str(painted)}})
    if legacy:
        del reviewed["finishInput"]
    # A newer attempt has a different UV domain. The ranking changes again when the review arrives.
    latest = good_shape(tmp_path, "later.glb")
    other = {**reviewed, "attempts": 2, "materials": STEEL, "review": {"accept": True, "score": 10}}
    state = {**old, "attempt": 2, "shape": latest, "unwrapped": latest, "materials": STEEL,
             "best": {**reviewed, "others": [other]},
             "review": surface._check_review(review_answer(m="no", score=3), ITEMS)}
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision["action"] == "revise" and route == "mat" and update["best"]["attempts"] == 2
    revised = {**state, **update}
    source = painted if legacy else Path(old["unwrapped"]["glbPath"])
    assert revised["unwrapped"] == {"glbPath": str(source), "sha256": file_digest(source)}
    assert revised["shape"]["scriptSha256"] == file_digest(script)
    agent.when("Author the PBR material recipe", ICE)
    with harness.node("mat"):
        revised.update(surface.mat(revised))
    assert len(agent.calls) == 1
    palette = json.loads((agent.calls[0]["dir"] / "palette.json").read_text(encoding="utf-8"))
    assert palette["groups"][0]["layers"] == ICE["tower_body"]["layers"]
    source.write_bytes(b"changed after inspection")
    for node in ("mat", "maps"):
        with harness.node(node), pytest.raises(Problem) as stopped:
            getattr(surface, node)(revised)
        assert stopped.value.code == "WORKFLOW_MODEL_CHANGED"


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


def blender_that(monkeypatch, *ends) -> None:
    """Each start of Blender ends as the next of `ends` says: an error, or None when it leaves its files."""
    ends = list(ends)

    def run(script, args, *, writes=(), **kwargs):
        if error := ends.pop(0):
            raise error
        for path in map(Path, writes):
            path.write_text("{}") if path.suffix == ".json" else box_glb(path)

    monkeypatch.setattr(blender, "run", run)


@pytest.mark.parametrize("step", [surface.uv, surface.maps])
def test_a_blender_that_crashed_is_not_a_fault_of_the_part(harness, tmp_path, monkeypatch, step):
    state = part_state(tmp_path, shape=good_shape(tmp_path), unwrapped=good_shape(tmp_path), materials=ICE, checks={"next": "uv"})
    said = blender.BlenderError("this mesh has no faces", code="UV_INVALID")
    blender_that(monkeypatch, blender.Crashed("Blender ended unexpectedly"), said, None)
    with harness.node(step.__name__):
        with pytest.raises(blender.Crashed):
            step(state)
        assert list(step(state).values()) == [{"error": "this mesh has no faces", "code": "UV_INVALID"}]
        assert Path(next(iter(step(state).values()))["glbPath"]).is_file()


@pytest.mark.parametrize("step", [surface.uv, surface.maps])
def test_a_part_too_heavy_for_the_time_limit_goes_back_to_be_made_simpler(harness, tmp_path, monkeypatch, step):
    state = part_state(tmp_path, shape=good_shape(tmp_path), unwrapped=good_shape(tmp_path), materials=ICE, checks={"next": "uv"})
    blender_that(monkeypatch, blender.TimedOut("too slow, make it simpler"))
    with harness.node(step.__name__):
        (left,) = step(state).values()
    assert left["error"] == "too slow, make it simpler"


@pytest.mark.parametrize("recipe", [ICE, {"tower_body:frame": ICE["tower_body"]}], ids=["one-material", "a-material-of-one-surface"])
def test_a_concept_check_that_failed_to_run_is_made_again_and_not_skipped(harness, tmp_path, monkeypatch, recipe):
    crop = tmp_path / "crop.png"
    Image.new("RGB", (32, 32)).save(crop)
    state = part_state(tmp_path, unwrapped=good_shape(tmp_path), materials=recipe)
    state["component"]["cropPath"] = str(crop)
    blender_that(monkeypatch, None, blender.Crashed("Blender ended unexpectedly"), None)
    with harness.node("maps"):
        with pytest.raises(blender.Crashed):
            surface.maps(state)
        measured = {"parts": {"tower_body": {}}, "passed": True}
        monkeypatch.setattr(material_process, "render_lights", lambda glb, out, *a, **kw: (
            (out / "light_check.json").write_text(json.dumps({"domains": list(recipe)})), np.savez(out / "domains.npz", ids=np.zeros(1))))
        monkeypatch.setattr(material_process, "evaluate_authoring_check_gate", lambda *a, **kw: dict(measured))
        monkeypatch.setattr(surface, "_domain_metrics", lambda *a: dict(measured))
        concept = surface.maps(state)["textured"]["concept"]
    assert concept["parts"] == measured["parts"] and "skipped" not in concept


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


# ------------------------------------------------------------------ what the person gave


def test_a_whole_concept_cannot_replace_the_required_component_sheet(harness, agent, tmp_path):
    concept = tmp_path / "whole.png"
    Image.new("RGB", (90, 60), (0, 0, 220)).save(concept)
    agent.when("Author the PBR material recipe", ICE)
    agent.when("Review the 3D part", answers())
    agent.when("Build the 3D part", builder)
    for step, state in (("shape", part_state(tmp_path)), ("mat", unwrapped_state(tmp_path)), ("partreview", reviewable(tmp_path))):
        with_crop = {**state, "conceptPath": str(concept)}
        state = {**with_crop, "sheet": {"direct": True}, "component": {**state["component"], "cropPath": None}}
        count = len(agent.calls)
        with harness.node(step), pytest.raises(Problem) as err:
            getattr(build, step)(state)
        assert err.value.code == "WORKFLOW_SHEET_CHANGED" and len(agent.calls) == count
        with harness.node(step):
            getattr(build, step)(with_crop)
        assert "concept.png" not in agent.calls[-1]["files"] and "sheet.png" in agent.calls[-1]["files"]


def test_every_question_about_a_part_shows_what_the_person_gave_besides(harness, agent, monkeypatch, tmp_path):
    given = given_pictures(tmp_path)
    harness.online()
    agent.when("Decide how the 3D part", choose_reply("tripo"))
    agent.when("Build the 3D part", builder)
    agent.when("Author the PBR material recipe", ICE)
    agent.when("Review the 3D part", answers())
    for step, state in (("choose", part_state(tmp_path)), ("shape", part_state(tmp_path)),
                        ("shape", part_state(tmp_path, attempt=2, feedback="- the hatch is missing")),
                        ("mat", unwrapped_state(tmp_path)), ("partreview", reviewable(tmp_path))):
        with harness.node(step):
            getattr(build, step)({**state, "pictures": given})
        assert_shown(agent.calls[-1], given)
    assert len(agent.calls) == 5
    painter, before = Painter(monkeypatch, png((10, 20, 30))), tmp_path / "before.png"
    before.write_bytes(png((1, 2, 3)))
    state = {**site_state(tmp_path), "singlePath": None, "previous": {"glbPath": "x", "singlePath": str(before)},
             "request": "a longer barrel", "pictures": given}
    with harness.node("picture"):
        build.picture(state)
    (refs,), (prompt,) = painter.refs, painter.prompts
    assert refs[-3:] == [Path(row["path"]).read_bytes() for row in given]
    assert f"Reference {refs.index(before.read_bytes()) + 1} is the picture of this part so far" in prompt
    assert f"Reference {len(refs)} is the moment at 1.5 s of a video the person gave." in prompt


# ------------------------------------------------------------------ partreview


def reviewable(tmp: Path, **over) -> dict:
    crop, render = tmp / "crop.png", tmp / "iso_color.png"
    Image.new("RGB", (32, 32), (180, 180, 190)).save(crop)
    Image.new("RGB", (32, 32), (90, 90, 100)).save(render)
    glb = box_glb(tmp / "best.glb", material=ice_material())
    best = {
        "glbPath": str(glb),
        "sha256": file_digest(glb),
        "attempts": 1,
        "checks": {"score": 9.0, "ok": True},
        "renders": {"iso_color": str(render)},
        "backend": "blender",
    }
    state = part_state(tmp, backend="blender", best=best, **over)
    state["sheet"]["sha256"] = file_digest(Path(state["sheet"]["path"]))
    state["component"]["cropPath"] = str(crop)
    return state


def answers(detail1="yes", detail2="yes", surface_="yes", score=8.0) -> dict:
    return {"visualPass": "no" not in (detail1, detail2, surface_), "score": score, "issues": [], "checklist": [
        {"id": key, "present": present, "note": ""} for key, present in (("d1", detail1), ("d2", detail2), ("m1", surface_))]}


@pytest.fixture
def ask_spy(monkeypatch):
    seen = []
    real = ai.ask

    def spy(ctx, instruction, check, **kw):
        seen.append(kw)
        return real(ctx, instruction, check, **kw)

    monkeypatch.setattr(ai, "ask", spy)
    return seen


def test_supplemental_cameras_registered_even_for_existing_checks(harness, agent, tmp_path, monkeypatch):
    agent.when("Review the 3D part", answers())
    state = reviewable(tmp_path, request="Use the revised geometry")
    source = measured_drawings(tmp_path, state["component"]["id"], Path(state["best"]["glbPath"]),
                               extra=("left", "bottom", "back", "reverse"))
    state["sheet"].update(source, baseline="original")
    with harness.node("partcheck"):
        result = surface.partcheck({**state, "textured": {"glbPath": state["best"]["glbPath"]}})
    assert all(f"{key}_clay" in result["renders"] for key in state["sheet"]["extraViews"])
    # An older checkpoint holds six views, including oblique reverse, but no axial back, bottom or left.
    renders = {k: path for k, path in result["renders"].items() if k.split("_")[0] in surface._VIEW_ORDER}
    state["best"]["renders"] = renders
    with harness.node("partreview"):
        checked = surface.partreview(state)
    shown = agent.calls[0]
    for key in state["sheet"]["extraViews"]:
        for filename in (f"projection_{key}.png", f"{key}_color.png", f"{key}_clay.png"):
            assert filename in shown["files"] and filename in shown["instruction"]
        for mode in ("clay", "color"):
            image = f"{key}_{mode}"
            assert file_digest(Path(checked["best"]["renders"][image])) == file_digest(Path(result["renders"][image]))
    assert "camera -Z, screen right -X" in shown["instruction"]
    assert all(pair in shown["instruction"] for pair in ("front/back", "right/left", "top/bottom"))
    assert "azimuth -134°" in shown["instruction"]
    assert "Use the revised geometry" in shown["instruction"] and "original before editing" in shown["instruction"]
    assert "concept.png" not in shown["instruction"]
    assert checked["best"]["renders"]["reverse_color"] == renders["reverse_color"]
    assert "back_color" not in renders
    monkeypatch.setattr(surface, "_missing_views", lambda *a: pytest.fail("already measured"))
    with harness.node("partreview") as ctx:
        surface._review_pictures(ctx, state, checked["best"], tmp_path)


@pytest.mark.parametrize("target", ["sheet", "mesh", "render"])
def test_review_binds_the_sheet_mesh_and_render_files(harness, agent, tmp_path, target):
    state = reviewable(tmp_path)
    if target == "render":
        state["best"]["renders"]["lit"] = str(tmp_path / "missing.png")
    else:
        path = state["sheet"]["path"] if target == "sheet" else state["best"]["glbPath"]
        Path(path).write_bytes(b"changed")
    with harness.node("partreview"), pytest.raises(Problem):
        surface.partreview(state)
    assert agent.calls == []


def test_partreview_goes_through_a_checklist_with_a_fresh_reviewer(harness, agent, ask_spy, tmp_path):
    agent.when("Review the 3D part", answers())
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        update = surface.partreview(state)
    assert ask_spy[0]["review"] is True
    call = agent.calls[0]
    listing = json.loads((call["dir"] / "checklist.json").read_text(encoding="utf-8"))["items"]
    assert [i["text"] for i in listing] == [
        "a round hatch on top",
        "two barrels",
        "surface looks like: weathered steel",
    ]
    assert "iso_color.png" in call["files"] and "concept_crop.png" in call["files"]
    assert "components that are built separately; they are not part of it" in call["instruction"]
    review = update["review"]
    assert (
        review["accept"] is True
        and review["score"] == 8.0
        and [r["present"] for r in review["checklist"]] == ["yes"] * 3
    )


@pytest.mark.parametrize("answer, goto, missing", [(answers(detail2="no", score=7.0), "shape", "two barrels"),
                                                   (answers(surface_="no", score=7.0), "mat", "weathered steel")], ids=["shape", "mat"])
def test_a_rejected_part_goes_back_to_the_node_named_by_the_missing_item(harness, agent, tmp_path, answer, goto, missing):
    agent.when("Review the 3D part", answer)
    state = reviewable(tmp_path)
    with harness.node("partreview"):
        state["review"] = surface.partreview(state)["review"]
    decision, update, route, _ = decide(harness, state, "partreview")
    assert decision["formValues"]["goto"] == goto and route == goto and update["attempt"] == 2
    assert missing in update["feedback"] and update["best"]["review"]["accept"] is False and update["materials"] is None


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


def test_a_person_can_accept_a_rejected_part_or_send_it_back(harness, tmp_path):
    state = reviewable(tmp_path, review=REJECTED)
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


def test_a_person_at_the_partcheck_gate_decides(harness, define, tmp_path):
    define("partcheck", "partreview", stand_ins=["shape", "ready", "uv", "mat", "choose"], entry="partcheck", digest=lambda state: {
        "assetId": None, "passed": True,
        "summary": json.dumps([state["attempt"], state["checks"]["next"], state["best"]["attempts"]])})
    glb = box_glb(tmp_path / "t.glb")  # opaque, but the recipe says ice
    policy = {"mode": "custom", "stops": {"partcheck": True}, "maxRework": 2, "spendCap": {}}
    run_id = harness.runtime.start("model_3d.standard", checked_state(tmp_path, glb, sheet={}), policy=policy)["run_id"]
    wait_for(lambda: harness.records.run(run_id)["status"] == "waiting_human", timeout=60)
    (pending,) = harness.runtime.detail(run_id)["interrupts"]
    assert pending["nodeId"] == "partcheck" and pending["kind"] == "gallery_review"
    assert pending["data"]["faults"][0]["id"] == "translucency"
    harness.runtime.resume(run_id, {"interruptId": pending["interruptId"], "action": "revise"}, "in_app")
    wait_for(lambda: harness.records.run(run_id)["status"] == "completed", timeout=60)
    assert digest_of(harness, run_id) == [2, "mat", 1]


# ------------------------------------------------------------------ real Blender


needs_blender = pytest.mark.skipif(not has_blender(), reason="Blender executable not available")


def two_node_glb(path: Path) -> Path:
    """A rotated child below a moved parent: the unwrap must give both UVs and change neither the names nor the tree."""
    return write_glb_parts(path, [
        box_part("tower_body", (1.0, 2.0, 0.1), translation=[1, 1, 0], children=[1]),
        box_part("tower_arm", (0.5, 2.0, 0.05), translation=[0, 1.5, 0], rotation=[0, 0.3826834, 0, 0.9238795])])


def tree(glb: Path) -> dict:
    gltf = surface._load_glb(glb).gltf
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
    source = two_node_glb(tmp_path / "grey.glb")  # the UVs of its two boxes lie on each other
    recipe = {name: STEEL["tower_body"] for name in ("tower_body", "tower_arm")}
    state = part_state(tmp_path, backend="blender", unwrapped={"glbPath": str(source)}, materials=recipe)
    with harness.node("maps"):
        state.update(surface.maps(state))
    assert state["textured"]["code"] == "UV_INVALID" and "UV" in state["textured"]["error"]
    assert surface._earlier_faults(state)[0]["fix"] == "uv"


@pytest.mark.blender
@needs_blender
def test_the_whole_part_graph_with_blender_and_an_edit_that_starts_at_mat(harness, agent, define, tmp_path):
    from core_daemon.workflow.model3d import master_features

    define(enter=build.enter, enters=("uv", "mat", "maps"), output=surface.part_output)

    def made(recipe: dict, **over) -> dict:
        agent.rules.clear()
        agent.when("Build the 3D part", builder)
        agent.when("Author the PBR material recipe", recipe)
        review = answers()
        # There is no concept crop in this isolated child. A finish must still receive a viewer check.
        review["checklist"].append({"id": "surface_1", "present": "yes", "note": "visible in the colour pass"})
        agent.when("Review the 3D part", review)
        state = part_state(tmp_path, **over)
        state["component"].update(backend="blender", backendChoice={"by": "user"})
        state["contract"]["budget"]["textureBudgetPx"] = 256
        policy = {"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
        run_id = harness.runtime.start("model_3d.standard", state, policy=policy)["run_id"]
        wait_for(lambda: harness.records.run(run_id)["status"] in ("completed", "failed"), timeout=400)
        run = harness.records.run(run_id)
        assert run["status"] == "completed", run["error"]
        assert harness.records.doubts(run_id) == []
        result = run["output"]["output"]
        assert "surface_1" in {i["id"] for i in master_features.required(state["component"], result)}
        return result

    def look(part: dict) -> tuple[list[str], bool]:
        gltf = surface._load_glb(Path(part["glbPath"])).gltf
        return [n["name"] for n in gltf["nodes"]], "KHR_materials_transmission" in (gltf.get("extensionsUsed") or [])

    part = made(ICE)
    assert part["assetId"] and part["backend"] == "blender" and part["attempts"] == 1
    assert part["checks"]["ok"] and part["review"]["accept"] and "others" not in part
    assert part["review"]["checklist"][-1]["surface"] == "tower_body"
    assert "projectedPixels" not in part["review"]["checklist"][-1]
    assert any(layer["type"] == "transmission" for layer in part["materials"]["tower_body"]["layers"])
    assert look(part) == (["tower_body"], True)  # the ice is still see-through in the GLB
    assert len(agent.asked("Build the 3D part")) == 1

    edited = made(STEEL, start="mat", previous=part)
    assert len(agent.asked("Build the 3D part")) == 1  # no shape step, the geometry is not touched
    assert edited["sha256"] != part["sha256"]
    assert look(edited) == (["tower_body"], False)
