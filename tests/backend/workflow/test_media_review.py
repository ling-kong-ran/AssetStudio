"""End-to-end payloads made by the four workshops. Only the reviewer and the graphics card are stand-ins."""

from __future__ import annotations

import hashlib
import io
import wave
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
from PIL import Image

from _workflow_model3d_helpers import run_context
from core_daemon import ai
from core_daemon.const import const
from core_daemon.motion_design import limit
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, media_review as media
from core_daemon.workflow.model3d import assemble
from core_daemon.workflow.motion_steps import design_steps as motions
from core_daemon.workflow.sfx_steps import steps as sounds
from core_daemon.workflow.vfx_steps import steps as effects
from limits_fixture import changed as changed_limits
from motion_designs import from_clip, plain_pictures
from sound_designs import PLATE, changed
from test_vfx_review import scene  # noqa: F401
from test_workflow_assemble import WALL, state_of
from test_workflow_motion_design import BENT, leaning, recording
from test_workflow_vfx_graph import fixture

ACCEPT = {"decision": "accept", "observation": "gradual end", "start": 0, "end": 0.1, "correction": ""}
REVISE = {**ACCEPT, "decision": "revise", "observation": "abrupt change", "correction": "smooth it"}
UNAVAILABLE = {**ACCEPT, "decision": "unavailable", "observation": "no stream", "start": None, "end": None}


@pytest.fixture
def reviewer(monkeypatch):
    channel = SimpleNamespace(key="one", requests=[], response=ACCEPT)

    def types(ctx, review, program_only):
        assert review is program_only
        return {media.AUDIO, media.VIDEO, "image/png"}

    def identity(ctx, review, program_only):
        assert review is program_only
        return channel.key

    monkeypatch.setattr(ai, "media_types", types)
    monkeypatch.setattr(ai, "media_identity", identity)

    def ask(ctx, instruction, check, **options):
        channel.requests.append((instruction, options))
        if options.get("media"):
            assert options["identity"] == channel.key and options["program_only"] is options["review"]
            data = ACCEPT if "anonymous recording" in instruction and channel.response == REVISE else channel.response
            if '"changes"' in instruction:  # of a work made of parts
                data = {**data, "changes": []}
        else:
            assert options["agent"] and options["review"]
            data = {"parts": {"wall": {"seen": 1}}, "visualPass": False, "score": 6, "missing": [],
                    "issues": [{"componentId": "wall", "what": "joint", "from": "shape"}]}
        return SimpleNamespace(value=check(data), by=ai.Helper("channel", "id", "label", "model"))

    monkeypatch.setattr(ai, "ask", ask)
    return channel


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "task_id", lambda: "review")
    with run_context(Store(tmp_path / "studio")) as context:
        yield context


def sound(**extra):
    return {"plan": {"planner": "model"}, "design": PLATE, "seed": 4, "takes": 3, "prompt": "percussion",
            "looked": True, "sound": {"name": "one"}, **extra}


def test_all_variations_are_heard_recovery_respects_the_input_and_the_channel(ctx, reviewer):
    state = sound()
    takes = sounds.render(state)["preview"]
    assert len(takes) == 3 and len(reviewer.requests) == 6
    for row, (blind, first), (goal, sent) in zip(takes, reviewer.requests[::2], reviewer.requests[1::2], strict=True):
        assert state["prompt"] not in blind and state["prompt"] in goal and "gradual end" in goal
        assert first["files"] == sent["files"]
        data = sent["files"]["preview.wav"]
        assert data == (ctx.run_dir / row["audioPath"]).read_bytes()
        assert row["mediaReview"]["sha256"] == hashlib.sha256(data).hexdigest()
        with wave.open(io.BytesIO(data)) as file:
            assert (row["mediaReview"]["count"], row["mediaReview"]["rate"]) == (file.getnframes(), file.getframerate())
    sounds.render(state)
    assert len(reviewer.requests) == 6
    sounds.render(sound(design=changed(PLATE, "loudness", -25)))
    assert len(reviewer.requests) == 12
    reviewer.key = "two"
    sounds.render(state)
    assert len(reviewer.requests) == 18


def test_no_failed_take_can_be_accepted_by_autopilot(ctx, reviewer):
    reviewer.response = REVISE
    state = sound()
    state.update(sounds.render(state))
    assert sounds.judge_confirm(state)["action"] == "review"
    state["rounds"] = ctx.policy()["maxRework"]
    assert sounds.review_confirm(state)["personOnly"]
    with pytest.raises(Problem, match="听审"):
        sounds.judge_confirm(state)
    one = state["preview"][1]
    assert not sounds._failing(one)  # listening failure is not a technical defect
    one["mediaReview"]["decision"] = "accept"
    one["issues"] = [{"fails": True, "what": "technical failure"}]
    assert not sounds._eligible(state["preview"])  # failing measurements are still binding
    one["issues"] = []
    assert sounds.judge_confirm(state)["itemDecisions"] == {
        "1": {"accept": False}, "2": {"accept": True}, "3": {"accept": False}}


@pytest.mark.parametrize("name", ["listen twice at 1 and 2", "do not listen", "renamed"])
def test_a_picture_only_transport_cannot_claim_listening(ctx, reviewer, monkeypatch, name):
    monkeypatch.setattr(ai, "media_types", lambda ctx, review, program_only: {"image/png"})
    row, = sounds.render(sound(takes=1, prompt=name))["preview"]
    assert not reviewer.requests and media.decision(row) == "skipped" and "未做声音听审" in media.summary("", row)


def test_transport_refusal_is_visible_but_a_service_error_propagates(ctx, reviewer, monkeypatch):
    def reject(*args, **kwargs):
        raise Problem(422, "no media", code="MEDIA_UNSUPPORTED")

    def broken(*args, **kwargs):
        raise Problem(502, "connection lost", code="MEDIA_REVIEW_FAILED")

    monkeypatch.setattr(ai, "ask", reject)
    item, = sounds.render(sound(takes=1))["preview"]
    assert media.decision(item) == "unavailable" and "no media" in media.notes(item)[0]
    monkeypatch.setattr(ai, "ask", broken)
    with pytest.raises(Problem, match="connection lost"):
        sounds.render(sound(takes=1))


def check_movie(result, sent):
    data = sent["files"]["preview.mp4"]
    assert hashlib.sha256(data).hexdigest() == result["sha256"]
    assert Path(result["videoPath"]).read_bytes() == data
    video = cv2.VideoCapture(result["videoPath"])
    try:
        assert video.get(cv2.CAP_PROP_FPS) * result["slower"] == result["rate"] and result["slower"] == const("told.review_moments")
        assert sum(1 for _ in iter(video.grab, False)) == result["count"]
    finally:
        video.release()


def test_motion_solver_sends_every_frame_and_an_unseen_movie_needs_a_person(ctx, reviewer):
    reviewer.response = UNAVAILABLE
    state = {"prompt": "lean left", "design": leaning(), "plan": {"planner": "model"}, "motion": {}, "looked": True}
    state.update(motions.preview(state))
    result = state["preview"]["mediaReview"]
    assert result["count"] == 25 and result["decision"] == "unavailable"
    check_movie(result, reviewer.requests[0][1])
    assert motions.review_confirm(state)["personOnly"]


def test_effect_feedback_returns_without_a_reference_video_and_stops_at_the_budget(ctx, reviewer, scene):
    reviewer.response = REVISE
    state = {"prompt": "bright", "graph": fixture(), "effect": {"color": "#aaaaaa"},
             "plan": {"planner": "model", "beats": [], "view": None, "closer": []}}
    state.update(effects.preview(state))
    row = state["preview"]
    result = row["mediaReview"]
    check_movie(result, reviewer.requests[0][1])
    assert result["count"] == row["totalFrames"] and set(range(row["totalFrames"])) <= set(scene.calls)
    decision = effects.judge_confirm(state)
    assert decision["action"] == "review"
    effects.validate_confirm(decision, state)
    update = effects.apply_confirm(state, decision)
    assert update["goto"] == "design" and "smooth it" in update["change"]
    state["rounds"] = {"confirm": ctx.policy()["maxRework"]}
    assert effects.judge_confirm(state)["action"] == "retain"


@pytest.mark.parametrize("workshop", ["effect", "motion", "sound", "model"])
def test_the_reviewer_sees_what_the_person_gave(ctx, tmp_path, reviewer, scene, monkeypatch, workshop):
    """Without words the goal is only in the pictures: a reviewer who does not get them passes anything."""
    given = tmp_path / "given.png"
    Image.new("RGB", (40, 30), "#c05020").save(given)
    more = {"prompt": "", "pictures": [{"path": str(given), "seconds": None}]}
    if workshop == "effect":
        effects.preview({"graph": fixture(), "effect": {"color": "#aaaaaa"},
                         "plan": {"planner": "model", "beats": [], "view": None, "closer": []}, **more})
    elif workshop == "motion":
        plain_pictures(monkeypatch)
        motions.preview({"design": leaning(), "plan": {"planner": "model"}, "motion": {}, "looked": True, **more})
    elif workshop == "sound":
        sounds.render(sound(takes=1, **more))
    else:
        state = {**state_of(tmp_path, {"wall": WALL}), **more}
        state.update(assemble.join(state))
        state.update(assemble.render(state))
        assemble._turntable(ctx, state, {})
    if workshop == "sound":
        (anonymous, blind), (instruction, sent) = reviewer.requests
        assert "anonymous recording" in anonymous and list(blind["files"]) == ["preview.wav"]
        assert blind["files"]["preview.wav"] == sent["files"]["preview.wav"]
    else:
        (instruction, sent), = reviewer.requests
    assert sent["files"]["reference_1.png"] == given.read_bytes()
    assert "reference_1.png is a picture the person gave" in instruction and "There is no goal in words." in instruction
    assert "zh-CN" in instruction, "nothing says in which language to answer but the language of the app"
    assert "may change" not in instruction, "nothing is marked"


@pytest.mark.parametrize("workshop", ["motion", "sound"])
def test_the_reviewer_of_a_marked_part_knows_what_alone_may_change(ctx, reviewer, monkeypatch, workshop):
    """Otherwise it sends a version back for what the change leaves as it was."""
    if workshop == "sound":
        sounds.render(sound(takes=1, own=["plate"]))
    else:
        plain_pictures(monkeypatch)
        before = recording(ctx.store)
        whole = limit.marked(ctx.store, before, ["head"], None)
        motions.preview({"prompt": "look aside", "assetId": before, "mark": whole, "looked": True, "motion": {},
                         "design": from_clip("casual_idle_breath", whole["seconds"], **BENT), "plan": {"planner": "model"}})
    only = 'Only the layers ["plate"] may change' if workshop == "sound" else "Only the joints neck, head may change"
    assert only in reviewer.requests[-1][0]


def test_model_review_includes_the_orbit_and_static_views_and_passes_feedback(ctx, tmp_path, reviewer, monkeypatch):
    monkeypatch.setattr(assemble.gates, "task_id", lambda: "highpoly-task")
    reviewer.response = REVISE
    state = state_of(tmp_path, {"wall": WALL}, prompt="a vertical slab")
    state.update(assemble.join(state))
    state.update(assemble.render(state))
    assemble.highpoly(state)  # Re-enter the same task after receiving the two answers.
    state.update(assemble.highpoly(state))
    assert len(reviewer.requests) == 2
    (scope, movie), = (request for request in reviewer.requests if request[1].get("media"))
    (instruction, stills), = (request for request in reviewer.requests if not request[1].get("media"))
    assert "model viewer's materials and studio lighting" in scope and "six fixed diffuse views" in scope
    assert movie["review"] and movie["program_only"]
    assert set(movie["files"]) == {"preview.mp4", *(f"{name}.png" for name in assemble.ANGLES)}
    check_movie(state["verdict"]["mediaReview"], movie)
    # Neither independent reviewer is primed with the other's findings. The
    # movie feedback must reach the actual approval gate and block approval.
    assert "smooth it" not in instruction and "preview.mp4" not in stills["files"]
    assert not state["verdict"]["accept"]
    assert "smooth it" in str(assemble.review_highpoly(state)["data"]["notes"])
    assert assemble.judge_highpoly(state)["selectedParts"] == ["wall"]


@pytest.mark.parametrize("moments", [1, 7, 8])
def test_a_film_plays_slower_and_the_answer_is_in_seconds_of_the_work(ctx, tmp_path, reviewer, moments):
    """A model that watches a film sees one frame of each second it plays."""
    with changed_limits(ctx.store.root, told__review_moments=moments):
        review = media.prepare(ctx, media.VIDEO)
        screen = tmp_path / "work.webm"
        path = review.movie(tmp_path / "work.mp4", (Image.new("RGB", (32, 32), (4 * n, 0, 0)) for n in range(45)), 45, 30, screen=screen)
        reviewer.response = {**ACCEPT, "end": 1.5}
        result = review.assess(path, count=45, rate=30, goal="g", scope="", references=None)
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS) == pytest.approx(1.5 * moments, rel=1e-3)
    video.release()
    player = cv2.VideoCapture(str(screen))
    assert player.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
    assert sum(player.grab() for _ in range(46)) == 45
    player.release()
    (instruction, _), = reviewer.requests
    assert (result["rate"], result["count"], result["slower"], result["end"]) == (30, 45, moments, 1.5)
    assert ("times slower" in instruction) == (moments > 1)
    assert moments == 1 or f"divided by {moments}" in instruction and f"{1.5 * moments:g} seconds for the 1.5 seconds" in instruction
    with pytest.raises(ValueError, match="1.5"):
        media._checked({**ACCEPT, "end": 1.5 * moments + .1}, 1.5)


@pytest.mark.parametrize("moments, seconds", [(8, [0, .13, .27, .37, .5, .63, .73, .87, 1, 1.13, 1.27, 1.37, 1.47]), (2, [0, .5, 1, 1.47]), (60, [n / 30 for n in range(45)])])
def test_who_takes_no_film_sees_the_same_moments_as_pictures(ctx, tmp_path, reviewer, monkeypatch, moments, seconds):
    monkeypatch.setattr(ai, "media_types", lambda ctx, review, program_only: {"image/png"})
    sheets = []
    monkeypatch.setattr(media.designing, "shown", lambda pictures, real=media.designing.shown: sheets.append(pictures) or real(pictures))
    with changed_limits(ctx.store.root, told__review_moments=moments):
        review = media.prepare(ctx, media.VIDEO)
        path = review.movie(tmp_path / "work.mp4", [Image.new("RGB", (32, 32), (5 * n, 5 * n, 5 * n)) for n in range(45)], 45, 30)
        reviewer.response = {**REVISE, "end": 1.5}
        result = review.assess(path, count=45, rate=30, goal="g", scope="", references=None)
    (instruction, sent), = reviewer.requests
    assert not review.skipped and result["decision"] == "revise" and "smooth it" in result["note"] and result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(sent["files"]) == {f"moments-{i}.png" for i in range(1, -(-len(seconds) // media.designing.ON_SHEET) + 1)} and all(name in instruction for name in sent["files"])
    assert "times slower" not in instruction and "preview.mp4" not in instruction
    assert [picture.label for picture in sheets[-1]] == [f"{second:.2f} s" for second in seconds]
    shades = [Image.open(io.BytesIO(picture.png)).convert("L").getpixel((16, 16)) for picture in sheets[-1]]
    assert shades == pytest.approx([5 * 30 * second for second in seconds], abs=6)


def test_incomplete_media_and_invalid_reviews_are_refused(ctx, tmp_path):
    with pytest.raises(Problem, match="帧"):
        media.Review(ctx, media.VIDEO, False, "", "", False).movie(tmp_path / "short.mp4", [Image.new("RGB", (32, 32))], 2, 30)
    for wrong in [dict(ACCEPT, end=2), dict(ACCEPT, start=False), dict(UNAVAILABLE, end=0), dict(REVISE, correction=""),
                  dict(ACCEPT, decision="guess"), dict(ACCEPT, observation=" "), {"decision": "accept"}]:
        with pytest.raises(ValueError):
            media._checked(wrong, 1)


def test_sound_review_refuses_stale_annotations_and_truncated_pcm(ctx, reviewer):
    state = sound(takes=1)
    state.update(sounds.render(state))
    row, = state["preview"]
    note = {"sha256": row["sha256"], "start": 0, "end": .01, "note": "x", "reject": True}
    for wrong in [dict(note, sha256="other"), dict(note, end=10**6), dict(note, start=True), dict(note, start=.01)]:
        with pytest.raises(Problem):
            sounds.validate_confirm({"action": "revise", "formValues": {"listening": {"1": wrong}}}, state)
    path = ctx.run_dir / row["audioPath"]
    path.write_bytes(path.read_bytes()[:-12])
    with pytest.raises(Problem, match="试听版本"):
        sounds.validate_confirm({"action": "approve"}, state)
