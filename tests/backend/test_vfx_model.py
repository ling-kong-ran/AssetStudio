"""One question to a dialogue model behind an API key: what the provider answers to a refusal reaches the person."""
import json

import httpx
import pytest
from PIL import Image
from test_model_critic import model as critic_model  # noqa: F401  (fixture)

from core_daemon import ai_keys, concept_guide, model_critic, planner, vfx_model

KEY = "sk-secret-0123456789"
REFUSED = json.dumps({"error": {"message": f"this model does not support image input (key {KEY})"}})
DONE = {
    "openai": {"choices": [{"message": {"content": '{"a": 1}'}}]},
    "anthropic": {"content": [{"type": "text", "text": '{"a": 1}'}]},
    "gemini": {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]},
}
# A 200 without an answer, each as its provider words it.
EMPTY = {
    "openai": {"choices": [{"message": {"content": None, "refusal": "not something I can help with"}}]},
    "anthropic": {"content": [], "stop_reason": "refusal"},
    "gemini": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
}


@pytest.fixture
def provider(monkeypatch):
    def says(status, body):
        def post(url, sent, headers, timeout=0):
            if isinstance(body, Exception):
                raise body
            text = body if isinstance(body, str) else json.dumps(body)
            return status, json.loads(text), text[:500]
        monkeypatch.setattr(ai_keys, "_http_post_json", post)
    return says


def ask(protocol):
    return vfx_model.request({"protocol": protocol, "baseUrl": "https://llm.example.invalid", "model": "talker", "apiKey": KEY}, "x", timeout=5)


@pytest.mark.parametrize("protocol", DONE)
def test_the_words_of_the_provider_are_passed_on_without_the_key(provider, protocol):
    provider(200, DONE[protocol])
    assert ask(protocol) == {"a": 1}
    provider(400, REFUSED)
    with pytest.raises(planner.PlannerUnavailableError) as refused:
        ask(protocol)
    assert "400" in refused.value.user_message and "does not support image input" in refused.value.user_message
    assert KEY not in refused.value.user_message and KEY not in str(refused.value)
    provider(200, EMPTY[protocol])
    with pytest.raises(planner.PlannerUnavailableError, match="not something I can help with|refusal|PROHIBITED_CONTENT"):
        ask(protocol)
    provider(0, httpx.ConnectError("Name or service not known"))
    with pytest.raises(planner.PlannerUnavailableError, match="Name or service not known"):
        ask(protocol)


def test_a_review_that_the_provider_refuses_says_why(provider, critic_model, monkeypatch):  # noqa: F811
    config = {"protocol": "openai", "baseUrl": "https://llm.example.invalid", "model": "talker", "apiKey": KEY}
    monkeypatch.setattr(vfx_model, "active", lambda store: config)
    provider(400, REFUSED)
    review = model_critic.review(None, *critic_model)
    assert review["available"] is False and "does not support image input" in review["reason"]
    found, vision = concept_guide._vision_check(object(), Image.new("RGB", (64, 64), "white"))
    assert found == [] and vision["reason"] == "request_failed" and "does not support image input" in vision["error"]
