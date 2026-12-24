import io

import pytest
from PIL import Image
from test_engine_lods import _box

from core_daemon import agent_cli, model_critic, vfx_model
from core_daemon.store import Problem


@pytest.fixture
def model(tmp_path, monkeypatch):
    glb, concept = tmp_path / "box.glb", tmp_path / "concept.png"
    _box(glb, 4)
    Image.new("RGB", (96, 64), "#4f80a3").save(concept)
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(model_critic.secrets, "randbelow", lambda n: 4321)
    monkeypatch.setattr(vfx_model, "active", lambda store: {"model": "vision-x", "protocol": "openai"})
    return glb, concept


def _reply(monkeypatch, answer):
    seen = {}

    def request(config, instruction, *, timeout, study_png=None, store=None):
        seen.update(instruction=instruction, timeout=timeout, png=study_png)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(vfx_model, "request", request)
    return seen


def test_a_passing_review(model, monkeypatch):
    seen = _reply(monkeypatch, {"proof": "004321", "defects": [" handle is a flat slab, should be a round tube "],
                                "shape": 7, "surface": 6, "clean": 8})
    got = model_critic.review(None, *model)
    assert got["available"] and got["pass"] and got["bar"] == model_critic.PASS
    assert {k: got[k] for k in ("shape", "surface", "clean", "model")} == {
        "shape": 7, "surface": 6, "clean": 8, "model": "vision-x"}
    assert got["defects"] == ["handle is a flat slab, should be a round tube"]
    # The fixed sheet goes to the model with the validated prompt and a timeout that keeps a preview responsive.
    assert seen["timeout"] == model_critic.TIMEOUT and seen["instruction"] == model_critic.PROMPT
    with Image.open(io.BytesIO(seen["png"])) as sheet:
        assert sheet.format == "PNG" and sheet.size == (1600, 584)


def test_a_low_shape_score_fails(model, monkeypatch):
    _reply(monkeypatch, {"proof": "004321", "defects": [], "shape": 5, "surface": 9, "clean": 9})
    got = model_critic.review(None, *model)
    assert got["available"] and not got["pass"] and got["defects"] == []


@pytest.mark.parametrize("answer", [
    {"proof": "123456", "defects": [], "shape": 9, "surface": 9, "clean": 9},
    {},
    {"proof": "004321", "defects": [], "shape": 11, "surface": 9, "clean": 9},
    {"proof": "004321", "defects": [], "shape": True, "surface": 9, "clean": 9},
    {"proof": "004321", "defects": "lumpy", "shape": 7, "surface": 9, "clean": 9},
    ["not", "an", "object"],
])
def test_a_reply_that_fails_validation_is_not_used(model, monkeypatch, answer):
    _reply(monkeypatch, answer)
    got = model_critic.review(None, *model)
    assert got == {"available": False, "reason": got["reason"], "seconds": got["seconds"]}
    assert "校验码" in got["reason"]


@pytest.mark.parametrize("error", [Problem(503, "down"), TimeoutError(), KeyError("choices")])
def test_a_failed_call_is_unavailable(model, monkeypatch, error):
    _reply(monkeypatch, error)
    assert model_critic.review(None, *model)["available"] is False


def test_unavailable_without_a_model_offline_or_a_render(model, monkeypatch, tmp_path):
    seen = _reply(monkeypatch, {})
    monkeypatch.setattr(vfx_model, "active", lambda store: None)
    # No agent command line either, whatever the developer has installed.
    monkeypatch.setattr(agent_cli, "_which_cli", lambda name: None)
    missing = model_critic.review(None, *model)["reason"]
    assert "没有可用的评审模型" in missing and "「AI 渠道」" in missing and model_critic.localize_reason(missing) == missing
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    assert "离线" in model_critic.review(None, *model)["reason"]
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE")
    monkeypatch.setattr(vfx_model, "active", lambda store: {"model": "vision-x"})
    broken = tmp_path / "broken.glb"
    broken.write_bytes(b"not a model")
    assert "渲染" in model_critic.review(None, broken, model[1])["reason"]
    assert not seen


def test_the_not_yet_reviewed_reason_is_known_and_distinct_from_no_model():
    from core_daemon import single_asset

    waiting = single_asset.not_reviewed_reason({"turnaround": {"ready": False}, "blockers": []})
    assert "轮廓还没有对上图纸" in waiting and model_critic.localize_reason(waiting) == waiting
    assert "网格检查没有通过" in single_asset.not_reviewed_reason({"turnaround": {"ready": True}, "blockers": ["Open edges"]})
    # Anything else that left a revision without a review keeps the general text.
    assert single_asset.not_reviewed_reason({"turnaround": {"ready": True}, "blockers": []}) == "这一版没有做模型评审"
    assert "没有可用的评审模型" not in waiting


def test_the_job_decides_whether_a_revision_is_worth_asking_about(model, monkeypatch):
    # review() itself always asks; it is single_asset that decides whether a revision is worth the call.
    from core_daemon import single_asset

    seen = _reply(monkeypatch, {"proof": "004321", "defects": [], "shape": 7, "surface": 7, "clean": 7})
    assert not single_asset._worth_reviewing({"blockers": [], "turnaround": {"ready": False}})
    assert not seen
    assert single_asset._worth_reviewing({"blockers": [], "turnaround": {"ready": True}})
    assert model_critic.review(None, *model)["available"] and seen
