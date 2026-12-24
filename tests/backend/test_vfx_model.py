"""One question to a dialogue model behind an API key: what the provider answers to a refusal reaches the person."""
import json

import httpx
import pytest
from PIL import Image
from test_model_critic import model as critic_model  # noqa: F401  (fixture)

from ai_stand_ins import in_place_of_the_network
from core_daemon import concept_guide, model_critic, vfx_model
from core_daemon.ai import net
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


def ask(protocol):
    return vfx_model.request({**CHANNEL, "protocol": protocol}, "x", timeout=5)


@pytest.mark.parametrize("protocol", DONE)
def test_the_words_of_the_provider_are_passed_on_without_the_key(provider, protocol):
    provider(200, DONE[protocol])
    assert ask(protocol) == {"a": 1}
    provider(400, REFUSED)
    with pytest.raises(Problem) as refused:
        ask(protocol)
    assert "400" in str(refused.value) and "does not support image input" in str(refused.value)
    assert refused.value.status == 503 and KEY not in str(refused.value)
    provider(200, EMPTY[protocol])
    with pytest.raises(Problem, match="not something I can help with|refusal|PROHIBITED_CONTENT"):
        ask(protocol)
    provider(0, httpx.ConnectError("Name or service not known"))
    with pytest.raises(Problem, match="Name or service not known"):
        ask(protocol)


def test_a_review_that_the_provider_refuses_says_why(provider, critic_model, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(vfx_model, "active", lambda store: {**CHANNEL, "protocol": "openai"})
    provider(400, REFUSED)
    review = model_critic.review(None, *critic_model)
    assert review["available"] is False and "does not support image input" in review["reason"]
    found, vision = concept_guide._vision_check(Store(tmp_path / "library"), Image.new("RGB", (64, 64), "white"))
    assert found == [] and vision["reason"] == "request_failed" and "does not support image input" in vision["error"]
