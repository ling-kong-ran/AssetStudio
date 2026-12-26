import io

import pytest
from PIL import Image
from test_engine_lods import _box

from core_daemon import const, model_critic
from core_daemon.store import Problem
from dialogue_channel import answers
from other_programs import installed


@pytest.fixture
def model(tmp_path, monkeypatch):
    glb, concept = tmp_path / "box.glb", tmp_path / "concept.png"
    _box(glb, 4)
    Image.new("RGB", (96, 64), "#4f80a3").save(concept)
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(model_critic.secrets, "randbelow", lambda n: 4321)
    return glb, concept


def test_a_passing_review(model, monkeypatch):
    asked = answers(monkeypatch, {"proof": "004321", "defects": [" handle is a flat slab, should be a round tube "],
                                  "shape": 7, "surface": 6, "clean": 8})
    got = model_critic.review(None, *model)
    assert got["available"] and got["pass"] and got["bar"] == model_critic.PASS
    assert {k: got[k] for k in ("shape", "surface", "clean", "model")} == {
        "shape": 7, "surface": 6, "clean": 8, "model": "vision-x"}
    assert got["defects"] == ["handle is a flat slab, should be a round tube"]
    # The fixed sheet goes to the model with the validated prompt and a timeout that keeps a preview responsive.
    (seen,) = asked
    assert seen.seconds == const.const("wait.answer") and seen.text.endswith(model_critic.PROMPT)
    with Image.open(io.BytesIO(seen.files["sheet.png"])) as sheet:
        assert sheet.format == "PNG" and sheet.size == (1600, 584)
    # A low shape score fails whatever the other scores are.
    answers(monkeypatch, {"proof": "004321", "defects": [], "shape": 5, "surface": 9, "clean": 9})
    got = model_critic.review(None, *model)
    assert got["available"] and not got["pass"] and got["defects"] == []


GOOD = {"proof": "004321", "defects": [], "shape": 9, "surface": 9, "clean": 9}


@pytest.mark.parametrize("answer, reason, times", [
    pytest.param({**GOOD, "proof": "123456"}, "校验码", 3, id="wrong proof"),
    pytest.param({}, "校验码", 3, id="empty"),
    pytest.param({**GOOD, "shape": 11}, "1 到 10", 3, id="score above 10"),
    pytest.param({**GOOD, "shape": True}, "1 到 10", 3, id="score not a number"),
    pytest.param({**GOOD, "defects": "lumpy"}, "defects", 3, id="defects not a list"),
    pytest.param("I cannot see pictures.", "I cannot see pictures.", 3, id="not an object"),
    pytest.param(Problem(503, "down"), "down", 1, id="model unavailable"),
    pytest.param(KeyError("choices"), "choices", 1, id="malformed response"),
])
def test_a_reply_that_cannot_be_used_is_no_review(model, monkeypatch, answer, reason, times):
    asked = answers(monkeypatch, answer)
    got = model_critic.review(None, *model)
    assert got == {"available": False, "reason": got["reason"], "seconds": got["seconds"]}
    assert "没有给出评审" in got["reason"] and reason in got["reason"] and len(asked) == times
    assert not any("004321" in question.text.partition("Previous answer")[0] for question in asked), "nobody is told the code"


def test_a_reply_put_right_after_the_reason_counts(model, monkeypatch):
    asked = answers(monkeypatch, {**GOOD, "shape": "high"}, GOOD)
    got = model_critic.review(None, *model)
    assert got["available"] and got["shape"] == 9 and len(asked) == 2 and "1 到 10" in asked[1].text


def test_unavailable_without_a_model_offline_or_a_render(model, monkeypatch, tmp_path):
    # No agent command line either, whatever the developer has installed.
    installed(monkeypatch)
    missing = model_critic.review(None, *model)["reason"]
    assert "没有可用的评审模型" in missing and "「AI 渠道」" in missing and model_critic.localize_reason(missing) == missing
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    assert "离线" in model_critic.review(None, *model)["reason"]
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE")
    asked = answers(monkeypatch, {})
    broken = tmp_path / "broken.glb"
    broken.write_bytes(b"not a model")
    assert "渲染" in model_critic.review(None, broken, model[1])["reason"]
    assert not asked


def test_the_not_yet_reviewed_reason_is_known_and_distinct_from_no_model():
    from core_daemon import single_asset

    waiting = single_asset.not_reviewed_reason({"turnaround": {"ready": False}, "blockers": []})
    assert "轮廓还没有对上图纸" in waiting and model_critic.localize_reason(waiting) == waiting
    assert "网格检查没有通过" in single_asset.not_reviewed_reason({"turnaround": {"ready": True}, "blockers": ["Open edges"]})
    # Anything else that left a revision without a review keeps the general text.
    assert single_asset.not_reviewed_reason({"turnaround": {"ready": True}, "blockers": []}) == "这一版没有做模型评审"
    assert "没有可用的评审模型" not in waiting
