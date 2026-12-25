"""One question to a dialogue model behind an API key: what the provider answers to a refusal reaches the person."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_model_critic import model as critic_model  # noqa: F401  (fixture)

from ai_stand_ins import in_place_of_the_network
from core_daemon import ai, concept_guide, model_critic, planner, scene_director
from core_daemon.ai import channels, net
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store

KEY = "sk-secret-0123456789"
CHANNEL = {"id": "own", "name": "Own", "baseUrl": "https://llm.example.invalid", "model": "talker", "apiKey": KEY}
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
    channels.configure_ai_provider(store, "own", capability="dialogue", protocol=protocol, base_url=CHANNEL["baseUrl"], model="talker", api_key=KEY,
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


def test_a_review_that_the_provider_refuses_says_why(provider, critic_model, monkeypatch, tmp_path):  # noqa: F811
    store = set_up(Store(tmp_path / "library"))
    provider(400, REFUSED)
    review = model_critic.review(store, *critic_model)
    assert review["available"] is False and "does not support image input" in review["reason"]
    found, vision = concept_guide._vision_check(store, Image.new("RGB", (64, 64), "white"))
    assert found == [] and vision["reason"] == "request_failed" and "does not support image input" in vision["error"]


def test_an_edit_of_a_scene_nobody_can_read_is_an_error_of_the_edit(provider, tmp_path):
    """The model has had its corrections. The window gets 422 and an agent SCENE_EDIT_PLAN, with what the model said."""
    store = set_up(Store(tmp_path / "library"))
    provider(200, {"choices": [{"finish_reason": "stop", "message": {"content": "I would rather not."}}]})
    with pytest.raises(planner.PlannerValidationError, match="I would rather not."):
        scene_director.plan_scene_edit(store, "softer", {"actors": []}, 0, {}, issues=[], sounds=[])
    given = {"frames": 30, "fps": 30, "at": 0, "instruction": "softer", "actors": [], "items": [], "audioClips": []}
    web = TestClient(create_app(store, "token"), headers={"Authorization": "Bearer token"})
    refused = web.post("/production/scene/ai-frame-edit", json=given)
    assert refused.status_code == 422 and "I would rather not." in refused.text
    told = asyncio.run(create_compact_mcp(store).call_tool("scene", {"action": "ai_frame_edit", "params": given}))
    assert "SCENE_EDIT_PLAN" in str(told) and "I would rather not." in str(told)
