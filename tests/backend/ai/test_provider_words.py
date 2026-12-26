"""A question to a dialogue model behind an API key: the words of the provider and of the model reach the person."""
import asyncio
import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_model_critic import model as critic_model  # noqa: F401  (fixture)

from ai_stand_ins import in_place_of_the_network
from core_daemon import ai, concept_guide, input_checks, model_critic, scene_director
from core_daemon.ai import agent, channels, net
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from dialogue_channel import answers
from other_programs import installed
from scene_fixtures import shown

KEY = "sk-secret-0123456789"
REFUSED = json.dumps({"error": {"message": f"this model does not support image input (key {KEY})"}})
DONE = {
    "openai": {"choices": [{"finish_reason": "stop", "message": {"content": '{"a": 1}'}}]},
    "anthropic": {"content": [{"type": "text", "text": '{"a": 1}'}], "stop_reason": "end_turn"},
    "gemini": {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"a": 1}'}]}}]},
}
# A 200 without an answer, each as its provider words it.
EMPTY = {
    "openai": {"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "not something I can help with"}}]},
    "anthropic": {"content": [], "stop_reason": "refusal"},
    "gemini": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
}


@pytest.fixture
def provider(monkeypatch):
    answer = {}

    def handle(request):
        if isinstance(answer["body"], Exception):
            raise answer["body"]
        return httpx.Response(answer["status"], text=answer["body"] if isinstance(answer["body"], str) else json.dumps(answer["body"]))

    in_place_of_the_network(monkeypatch, handle)
    monkeypatch.setattr(net, "SHORT_PAUSES", (0.0, 0.0))
    return lambda status, body: answer.update(status=status, body=body)


def set_up(store, protocol="openai"):
    channels.configure_ai_provider(store, "own", capability="dialogue", protocol=protocol, base_url="https://llm.example.invalid", model="talker", api_key=KEY,
                                   enabled=True, set_active=True)
    return store


@pytest.mark.parametrize("protocol", DONE)
def test_the_words_of_the_provider_are_passed_on_without_the_key(provider, protocol, tmp_path):
    store = set_up(Store(tmp_path / "library"), protocol)

    def ask():
        return ai.ask(ai.Outside(store), "x", dict, seconds=5).value

    provider(200, DONE[protocol])
    assert ask() == {"a": 1}
    provider(400, REFUSED)
    with pytest.raises(Problem) as refused:
        ask()
    assert "400" in str(refused.value) and "does not support image input" in str(refused.value)
    assert refused.value.status == 503 and KEY not in str(refused.value)
    provider(200, EMPTY[protocol])
    with pytest.raises(Problem, match="not something I can help with|refusal|PROHIBITED_CONTENT"):
        ask()
    provider(0, httpx.ConnectError("Name or service not known"))
    with pytest.raises(Problem, match="Name or service not known"):
        ask()


def test_a_review_that_the_provider_refuses_says_why(provider, critic_model, tmp_path):  # noqa: F811
    store = set_up(Store(tmp_path / "library"))
    provider(400, REFUSED)
    review = model_critic.review(store, *critic_model)
    assert review["available"] is False and "does not support image input" in review["reason"]
    found, vision = concept_guide._vision_check(store, Image.new("RGB", (64, 64), "white"))
    assert found == [] and vision["reason"] == "request_failed" and "does not support image input" in vision["error"]


def test_a_concept_is_looked_at_by_a_channel_and_never_by_a_program(provider, monkeypatch, tmp_path):
    """A program would take a session of its own for every picture; without a channel the check says that nobody has looked."""
    store = Store(tmp_path / "library")
    installed(monkeypatch, "claude")
    monkeypatch.setattr(agent, "run_session", lambda *_, **__: pytest.fail("a program was started"))
    assert ai.who(ai.Outside(store)).reviews.kind == "program"
    assert concept_guide._vision_check(store, Image.new("RGB", (64, 64), "white")) == ([], {"used": False, "model": None, "reason": "no_vision_model"})
    provider(400, REFUSED)
    assert concept_guide._vision_check(set_up(store), Image.new("RGB", (64, 64), "white"))[1]["model"] == "talker"


def test_an_edit_of_a_scene_nobody_can_read_is_an_error_of_the_edit(provider, tmp_path):
    """The model has had its corrections. The window gets 422 and an agent SCENE_EDIT_PLAN, with what the model said."""
    store = set_up(Store(tmp_path / "library"))
    provider(200, {"choices": [{"finish_reason": "stop", "message": {"content": "I would rather not."}}]})
    with pytest.raises(input_checks.InputError, match="I would rather not."):
        scene_director.plan_scene_edit(store, "softer", {"actors": []}, 0, {}, issues=[], sounds=[], pictures=[])
    given = {"frames": 30, "fps": 30, "at": 0, "instruction": "softer", "actors": [], "items": [], "audioClips": []}
    web = TestClient(create_app(store, "token"), headers={"Authorization": "Bearer token"})
    refused = web.post("/production/scene/ai-frame-edit", json={**given, "pictures": shown(0)})
    assert refused.status_code == 422 and "I would rather not." in refused.text
    (tmp_path / "view.png").write_bytes(base64.b64decode(shown(0)[0]["image"].split(",")[1]))
    told = asyncio.run(create_compact_mcp(store).call_tool("scene", {"action": "ai_frame_edit", "params": {
        **given, "pictures": [{"frame": 0, "image_path": str(tmp_path / "view.png")}]}}))
    assert "SCENE_EDIT_PLAN" in str(told) and "I would rather not." in str(told)


def test_an_edit_without_a_usable_change_goes_back_with_the_reason(monkeypatch, tmp_path):
    louder = {"targetId": "steps", "field": "volume", "op": "scale", "value": 2}
    asked = answers(monkeypatch, {"patches": []}, {"patches": ["louder"]}, {"patches": [louder]})

    def plan():
        return scene_director.plan_scene_edit(Store(tmp_path / "library"), "louder steps", {"audioClips": [{"id": "steps"}]}, None, {}, issues=[], sounds=[], pictures=[])

    assert plan() == [louder]
    assert len(asked) == 3 and all("louder steps" in question.text for question in asked)
    assert "patches" in asked[1].text.removeprefix(asked[0].text) and asked[1].text != asked[0].text
    asked = answers(monkeypatch, {"patches": []})
    with pytest.raises(input_checks.InputError, match="patches"):
        plan()
    assert len(asked) == 3
