"""What resuming, rolling back, deleting and deriving a run must keep true. No provider, CLI or Blender is called."""

from __future__ import annotations

import threading
import types
import urllib.error

import pytest

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from _workflow_model3d_helpers import run_context
from core_daemon import agent_model_jobs, ai_keys, blender, media, sfx_layering
from core_daemon.flow_media import config
from core_daemon.store import Problem, Store
from core_daemon.workflow import applied_edits, gates
from core_daemon.workflow.model3d import plan
from core_daemon.workflow.motion_steps import steps as motion_steps
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import RunCtx
from core_daemon.workflow.scene_steps import steps as scene_steps
from core_daemon.workflow.sfx_steps import steps as sfx_steps


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def ctx(store):
    """A run context whose once-records are the real ones."""
    with run_context(store) as ctx:
        ctx.records = Records(store)
        ctx.once = types.MethodType(RunCtx.once, ctx)
        yield ctx


# ------------------------------------------------------------- paid requests

REFUSED = [Problem(401, "key"), Problem(429, "limit"), ConnectionRefusedError("off"),
           urllib.error.URLError(ConnectionRefusedError("off"))]
UNKNOWN = [Problem(504, "gateway"), Problem(408, "timeout"), TimeoutError("slow"),
           urllib.error.URLError(TimeoutError("slow"))]


@pytest.fixture
def channel(monkeypatch):
    cfg = {"id": "one", "name": "one", "protocol": "openai", "baseUrl": "local", "apiKey": "x", "model": "m"}
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: cfg)
    answers = []

    def draw(**kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"imageBase64": "data:image/png;base64,QUJD", "model": "m"}

    monkeypatch.setattr(ai_keys, "generate_image_direct", draw)
    return answers


def ask(ctx):
    return media.once(ctx, "k", lambda: media.configured_image(ctx.store, "p")["model"])


@pytest.mark.parametrize("failure", REFUSED, ids=repr)
def test_a_refused_picture_request_can_be_sent_again(ctx, channel, failure):
    channel += [failure, "ok"]
    with pytest.raises(type(failure)):
        ask(ctx)
    assert ask(ctx) == "m" and not channel


@pytest.mark.parametrize("failure", UNKNOWN, ids=repr)
def test_a_picture_request_with_an_unknown_end_is_never_paid_twice(ctx, channel, failure):
    channel += [failure, "ok"]
    with pytest.raises(type(failure)):
        ask(ctx)
    with pytest.raises(gates.Unsure):
        ask(ctx)
    assert channel == ["ok"]


def test_a_failure_after_the_picture_arrived_stays_unresolved(ctx, channel):
    channel += ["ok", "ok"]

    def action():
        media.configured_image(ctx.store, "p")
        raise Problem(422, "the picture cannot be used")

    with pytest.raises(Problem):
        media.once(ctx, "k", action)
    with pytest.raises(gates.Unsure):
        media.once(ctx, "k", action)
    assert channel == ["ok"]


# ------------------------------------------------------------- rollback

def test_another_frame_instruction_after_a_rollback_is_another_edit(ctx, monkeypatch):
    asked = []

    def edit(store, payload, **_):
        asked.append(payload["instruction"])
        if payload["instruction"] == "broken":
            raise Problem(500, "x")
        raise Problem(422, payload["instruction"])

    monkeypatch.setattr(scene_steps.scene_director, "ai_edit_scene_frame", edit)

    def review(text):
        return scene_steps.edit_frames({"scene": {"durationFrames": 60}, "reworkCount": 1,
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


def test_the_answer_about_a_scene_edit_outlives_a_failure_of_its_sound(ctx, monkeypatch):
    """The model is paid once, however often what follows it has to be tried."""
    from core_daemon import planner, sfx_engine

    asked, made = [], []
    monkeypatch.delenv("ASSET_STUDIO_SFX_JUDGE", raising=False)

    def plan(instruction, *a, **k):
        asked.append(instruction)
        if len(asked) == 1:
            raise planner.PlannerTimeoutError("no answer")
        return [{"targetId": "hero", "field": "speed", "op": "set", "value": 2},
                {"addSound": {"soundClass": "swing", "material": "blade", "weight": "light", "name": "Whoosh", "frame": 30}}]

    def synthesize(store, **spec):
        made.append(spec["name"])
        if len(made) == 1:
            raise Problem(503, "the judge gave no answer", code="SFX_JUDGE_FAILED")
        return {"audio": {"id": "tone", "name": "Whoosh", "url": "/audio/tone/file", "durationSec": 1, "category": "sfx", "gate": {"pass": True}}}

    monkeypatch.setattr(planner, "plan_scene_edit", plan)
    monkeypatch.setattr(sfx_engine, "synthesize", synthesize)
    state = {"scene": {"durationFrames": 60, "actors": [{"id": "hero", "assetId": "m", "role": "prop"}]}, "pendingEdits": [{"frame": 30, "instruction": "faster"}]}
    monkeypatch.setattr(scene_steps.scenes, "save_scene", lambda *a, **k: None)
    with pytest.raises(planner.PlannerTimeoutError):
        scene_steps.edit_frames(state)
    with pytest.raises(Problem, match="no answer"):
        scene_steps.edit_frames(state)
    for _ in range(2):  # and a restart after the edit makes nothing twice
        done = scene_steps.edit_frames(state)["scene"]
        assert done["actors"][0]["speed"] == 2 and [clip["audioId"] for clip in done["audioClips"]] == ["tone"]
    assert asked == ["faster"] * 2 and made == ["Whoosh"] * 2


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
    monkeypatch.setattr(agent_model_jobs.agent_cli, "list_cli_capabilities", lambda *a, **k: {"available": True})
    caps = agent_model_jobs.capabilities(store)
    assert caps["available"] is True and caps["componentImageAvailable"] is False
    assert caps["imageGeneration"]["reason"]
    with pytest.raises(Problem):
        ai_keys.get_active_image_config(store)


def test_deleting_a_channel_resets_only_a_selection_of_that_channel(store):
    records = Records(store)
    for chosen, deleted, left in (("x", "x", config.Preferences().imageSource), ("x", "y", "x")):
        records.put_setting(config.KEY, config.Preferences(imageSource=chosen).model_dump())
        config.forget_image_source(store, deleted)
        assert config.preferences(store).imageSource == left


def test_sound_fields_state_the_range_that_is_applied():
    request = sfx_steps.review_design({"params": {"brightness": -20}, "soundClass": "impact", "variations": 2})
    fields = {f["id"]: f for f in request["data"]["fields"]}
    for knob in ("brightness", "tightness", "distance"):
        assert (fields[knob]["min"], fields[knob]["max"]) == sfx_layering.PARAM_LIMITS[knob]
    assert fields["brightness"]["value"] == -20
    assert (fields["variations"]["min"], fields["variations"]["max"]) == (1, 4)


def test_a_locked_temporary_file_does_not_hide_the_blender_result(monkeypatch, tmp_path):
    seen = {}
    real = blender.tempfile.TemporaryDirectory

    def folder(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(blender.tempfile, "TemporaryDirectory", folder)
    monkeypatch.setattr(blender.planner, "run_subprocess_bounded", lambda *a, **k: (0, b"", b"", True))
    monkeypatch.setattr(blender, "executable", lambda _store: "blender")
    with pytest.raises(blender.TimedOut):
        blender.run(__file__, [], cwd=tmp_path, what="x", timeout=1)
    assert seen["ignore_cleanup_errors"] is True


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


@pytest.mark.parametrize("parts,joints,now,target", [
    ([MOVE], [], [], "join"),
    ([MOVE], [], [MOVE], None),
    ([MOVE], [], [{**MOVE, "label": "renamed", "status": "reconfirm"}], None),
    ([MOVE], [], [{**MOVE, "params": {"translate": [2, 0, 0]}}], "join"),
    ([MOVE], [], [MOVE, HINGE], "iface"),
    ([MOVE], [HINGE], [HINGE], "join"),
    ([], [HINGE], [], "iface"),
    ([], [], [], None),
])
def test_the_rerun_starts_where_the_model_differs_from_the_records(tmp_path, parts, joints, now, target):
    made = assembly(tmp_path, parts, joints)
    assert applied_edits.rerun_from(made, now, pytest.fail) == target
    assert bool(applied_edits.base_model(made)) == bool(parts)


def test_a_model_from_before_the_records_were_kept_uses_the_old_rule():
    assert applied_edits.rerun_from({}, [MOVE], lambda ops: "join") == "join"


@pytest.mark.parametrize("kept", [True, False])
def test_a_derived_run_starts_with_the_touch_up_of_its_source(ctx, tmp_path, monkeypatch, kept):
    """Parts come back as they were built, so the applied records come along; disabled and unapplied ones do not."""
    glb = tmp_path / "part.glb"
    glb.write_bytes(b"x")
    records = ctx.records
    off = {**MOVE, "id": "off", "enabled": False}
    later = {**MOVE, "id": "later"}
    records.put_edits("r1", [MOVE, off, later] if kept else [MOVE, off])
    saved = {"components": {"gate": {"id": "gate", "label": "Gate"}}, "order": ["gate"],
             "built": {"gate": {"glbPath": str(glb)}},
             "assembly": assembly(tmp_path, [MOVE], []) if kept else {}}
    monkeypatch.setattr(records, "runs", lambda **k: [{"run_id": "r1", "final_asset_id": "a1"}])
    monkeypatch.setattr(plan.checkpointer, "open_saver", lambda store: types.SimpleNamespace(
        get_tuple=lambda config: types.SimpleNamespace(checkpoint={"channel_values": saved})))
    monkeypatch.setattr(ctx.store, "asset", lambda ident: {"id": ident})
    loaded = plan.load_source(
        ctx, {"sourceAssetId": "a1", "parts": ["gate"], "prompt": "touch up gate", "buildFrom": "mat"}, tmp_path
    )
    assert "touchUps" not in loaded
    assert [op["id"] for op in records.edits(ctx.root_run_id)] == ["m"]
    # What the person does with them afterwards is kept when the step runs again.
    records.put_edits(ctx.root_run_id, [])
    plan.load_source(
        ctx, {"sourceAssetId": "a1", "parts": ["gate"], "prompt": "touch up gate", "buildFrom": "mat"}, tmp_path
    )
    assert records.edits(ctx.root_run_id) == []
