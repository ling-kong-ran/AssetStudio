"""What resuming, rolling back, deleting and deriving a run must keep true. No provider, CLI or Blender is called."""

from __future__ import annotations

import base64
import threading
import types

import pytest

import workflow_fixture as fx
from scene_fixtures import actor, scene, shown
from other_programs import installed
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from _workflow_model3d_helpers import answered, apertured_mesh, run_context
from core_daemon import scene_director
from core_daemon.ai import api, channels
from core_daemon.ai.flow import config
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow import applied_edits
from core_daemon.workflow.model3d import part_views, plan
from core_daemon.workflow.motion_steps import steps as motion_steps
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import RunCtx
from core_daemon.workflow.scene_steps import steps as scene_steps


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def ctx(store):
    """A run context whose once-records are the real ones."""
    with run_context(store) as ctx:
        ctx.records = Records(store)
        ctx.once, ctx.kept = (types.MethodType(method, ctx) for method in (RunCtx.once, RunCtx.kept))
        yield ctx


def drawn(folder, *frames):
    """The pictures a scene run has of these frames."""
    rows = []
    for row in shown(*frames):
        path = folder / f"{row['frame']}.png"
        path.write_bytes(base64.b64decode(row["image"].split(",")[1]))
        rows.append({"frame": row["frame"], "imagePath": str(path)})
    return rows


# ------------------------------------------------------------- results that are kept

@pytest.mark.parametrize("ending", [Problem(504, "gateway"), TimeoutError("slow"), KeyboardInterrupt()], ids=repr)
def test_a_try_without_a_result_runs_again_and_a_result_is_kept(ctx, ending):
    endings = [ending, ending]

    def action():
        if endings:
            raise endings.pop()
        return {"made": True}

    for _ in range(2):
        with pytest.raises(type(ending)):
            ctx.kept("k", action)
    assert ctx.kept("k", action) == {"made": True}
    assert ctx.kept("k", lambda: pytest.fail("it is there already")) == {"made": True}


def test_what_an_earlier_version_began_and_never_finished_runs_again(ctx):
    ctx.records.once_begin(ctx.run_id, "k")
    assert ctx.kept("k", lambda: "made") == "made"


# ------------------------------------------------------------- rollback

def test_another_frame_instruction_after_a_rollback_is_another_edit(ctx, monkeypatch, tmp_path):
    asked = []

    def edit(store, payload, **_):
        asked.append(payload["instruction"])
        if payload["instruction"] == "broken":
            raise Problem(500, "x")
        raise Problem(422, payload["instruction"])

    monkeypatch.setattr(scene_steps.scene_director, "ai_edit_scene_frame", edit)

    sampled = drawn(tmp_path, 30)

    def review(text):
        return scene_steps.edit_frames({"scene": scene(frames=60), "reworkCount": 1, "frames": sampled,
                                        "pendingEdits": [{"frame": 30, "instruction": text}]})

    for text in ("red", "blue", "red"):
        try:
            review(text)
        except Problem:
            pass
    assert asked == ["red", "blue"], "the same request is answered from the record"
    for _ in range(2):
        with pytest.raises(Problem):
            review("broken")
    assert asked[2:] == ["broken", "broken"]


def test_the_answer_about_a_scene_edit_outlives_a_failure_after_it(ctx, monkeypatch, tmp_path):
    """A request without an answer is simply sent again; an answer is asked for once, however often what follows it is tried."""
    asked, saved = [], []

    def plan_edit(store, instruction, *_, **__):
        asked.append(instruction)
        if len(asked) == 1:
            raise Problem(504, "no answer")
        return [{"targetId": "hero", "field": "speed", "op": "set", "value": 2}]

    def save(*_, **__):
        saved.append(1)
        if len(saved) == 1:
            raise OSError("the disk is full")

    monkeypatch.setattr(scene_director, "plan_scene_edit", plan_edit)
    monkeypatch.setattr(scene_steps.scenes, "save_scene", save)
    state = {"scene": scene([actor("hero", "m")], frames=60), "frames": drawn(tmp_path, 30), "pendingEdits": [{"frame": 30, "instruction": "faster"}]}
    with pytest.raises(Problem, match="no answer"):
        scene_steps.edit_frames(state)
    with pytest.raises(OSError):
        scene_steps.edit_frames(state)
    for _ in range(2):
        assert scene_steps.edit_frames(state)["scene"]["actors"][0]["speed"] == 2
    assert asked == ["faster"] * 2


def test_motion_step_keys_follow_their_inputs():
    key = motion_steps._inputs
    assert key("m1", {"a": 1, "b": 2}) == key("m1", {"b": 2, "a": 1})
    assert len({key("m1", {"a": 1}), key("m2", {"a": 1}), key("m1", {"a": 2})}) == 3


def test_the_end_of_a_rerun_is_announced_again(rt, counter):  # noqa: F811
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    assert rt.records.add_dispatch(run_id, "in_app", "done")
    assert rt.records.add_dispatch(run_id, "in_app", "done") is None
    assert rt.records.add_dispatch(run_id, "in_app", "request")
    rt.rollback(run_id, node_id="deliver")
    finish(rt, run_id)
    assert rt.records.add_dispatch(run_id, "in_app", "done")
    assert rt.records.add_dispatch(run_id, "in_app", "request") is None, "only the outcome is news again"


def test_a_stopped_run_is_deleted_only_after_its_step_returned(rt):  # noqa: F811
    entered, release = threading.Event(), threading.Event()
    fx.hooks["collect"] = lambda r: (entered.set(), release.wait(20))
    run_id = rt.start("demo.standard", {})["run_id"]
    assert entered.wait(20)
    rt.cancel(run_id)
    with pytest.raises(Problem) as busy:
        rt.delete(run_id)
    assert busy.value.code == "WORKFLOW_RUN_BUSY" and rt.records.run(run_id)
    release.set()
    wait_for(lambda: run_id not in rt._active)
    rt.delete(run_id)
    assert rt.records.run(run_id) is None


# ------------------------------------------------------------- settings

def test_a_lost_image_channel_does_not_hide_the_agent(store, monkeypatch):
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="gone").model_dump())
    installed(monkeypatch, "claude")
    caps = api.capabilities(store)
    assert caps["available"] is True and caps["componentImageAvailable"] is False
    assert caps["componentImageError"]
    with pytest.raises(Problem):
        channels.get_active_image_config(store)


def test_deleting_a_channel_resets_only_a_selection_of_that_channel(store):
    records = Records(store)
    for chosen, deleted, left in (("x", "x", config.Preferences().imageSource), ("x", "y", "x")):
        records.put_setting(config.KEY, config.Preferences(imageSource=chosen).model_dump())
        config.forget_image_source(store, deleted)
        assert config.preferences(store).imageSource == left


# ------------------------------------------------------------- touch-up records

MOVE = {"id": "m", "tool": "part", "target": {"part": "a"}, "params": {"translate": [1, 0, 0]}, "strokes": [],
        "layerPath": None, "enabled": True, "label": "move", "status": "ok"}
HINGE = {"id": "j", "tool": "joint", "target": {"part": "a"}, "params": {"range": [0, 90]}, "strokes": [],
         "layerPath": None, "enabled": True, "label": "open", "status": "ok"}


def assembly(tmp_path, parts, joints):
    base = tmp_path / "base.glb"
    base.write_bytes(b"x")
    made = {"appliedEdits": applied_edits.write(tmp_path, "applied_edits", parts, base=base if parts else None)}
    if joints:
        made["appliedJoints"] = applied_edits.write(tmp_path, "applied_joints", joints)
    return made


def test_the_rerun_starts_where_the_model_differs_from_the_records(tmp_path, subtests):
    for parts, joints, now, target in [
        ([MOVE], [], [], "join"),
        ([MOVE], [], [MOVE], None),
        ([MOVE], [], [{**MOVE, "label": "renamed", "status": "reconfirm"}], None),
        ([MOVE], [], [{**MOVE, "params": {"translate": [2, 0, 0]}}], "join"),
        ([MOVE], [], [MOVE, HINGE], "iface"),
        ([MOVE], [HINGE], [HINGE], "join"),
        ([], [HINGE], [], "iface"),
        ([], [], [], None),
    ]:
        with subtests.test(target=target, now=now):
            made = assembly(tmp_path, parts, joints)
            assert applied_edits.rerun_from(made, now, pytest.fail) == target
            assert bool(applied_edits.base_model(made)) == bool(parts)
            # A model from before the records were kept follows the old rule.
            assert applied_edits.rerun_from({}, now, lambda ops: "old rule") == "old rule"


@pytest.mark.parametrize("kept", [True, False])
def test_a_derived_run_starts_with_the_touch_up_of_its_source(ctx, tmp_path, monkeypatch, kept):
    """Parts come back as they were built, so the applied records come along; disabled and unapplied ones do not."""
    glb = apertured_mesh(tmp_path)
    records = ctx.records
    off = {**MOVE, "id": "off", "enabled": False}
    later = {**MOVE, "id": "later"}
    records.put_edits("r1", [MOVE, off, later] if kept else [MOVE, off])
    component = {"id": "gate", "label": "Gate", "placements": [{"id": "a", "sizeYUp": [1., .8, .12]}]}
    saved = {"components": {"gate": component}, "order": ["gate"],
             "built": {"gate": {"glbPath": str(glb)}},
             "assembly": assembly(tmp_path, [MOVE], []) if kept else {}}
    monkeypatch.setattr(records, "runs", lambda **k: [{"run_id": "r1", "final_asset_id": "a1"}])
    monkeypatch.setattr(plan.checkpointer, "open_saver", lambda store: types.SimpleNamespace(
        get_tuple=lambda config: types.SimpleNamespace(checkpoint={"channel_values": saved})))
    monkeypatch.setattr(ctx.store, "asset", lambda ident: {"id": ident})
    def choose(_ctx, question, check, *, files, **kwargs):
        assert "buildFrom=mat" in question and files["gate_before.png"].is_file()
        return answered(check({"buildFrom": "mat", "category": "large_prop", "includeColliders": True, "targets": [
            {"id": "gate", "draw": False, "description": "Keep the outline and adjust the finish."}]}))

    monkeypatch.setattr(plan.ai, "ask", choose)
    asked = {"sourceAssetId": "a1", "parts": ["gate"], "prompt": "touch up gate", "buildFrom": "mat"}
    loaded = plan.load_source(ctx, asked, tmp_path)
    assert "touchUps" not in loaded
    sheet = part_views.checked_sheet({**loaded, "inputKind": "edit"}, "gate")
    assert sheet["baseline"] == file_digest(glb)
    assert [op["id"] for op in records.edits(ctx.root_run_id)] == ["m"]
    # What the person does with them afterwards is kept when the step runs again.
    records.put_edits(ctx.root_run_id, [])
    resumed = plan.load_source(ctx, asked, tmp_path)
    assert resumed["sheets"]["gate"]["sha256"] == sheet["sha256"]
    assert records.edits(ctx.root_run_id) == []
