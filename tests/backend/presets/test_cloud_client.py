"""One request to our cloud: which of its failures a step may wait for."""
from __future__ import annotations

import httpx
import pytest

from core_daemon import cloud_client
from core_daemon.store import Passing, Problem, Store


@pytest.fixture
def answers(monkeypatch, tmp_path):
    """The cloud: `answers(status, body)` is what it says to `ask()`, an exception what the line does."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", "https://cloud.example.test")
    store = Store(tmp_path)

    def ask(answer, body=None):
        def handle(_transport, _request):
            if isinstance(answer, Exception):
                raise answer
            return httpx.Response(answer, **({"json": body} if body is not None else {"text": "<html>"}))

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
        return cloud_client.call(store, "GET", "/cloud/x", auth=False)

    return ask


def test_a_line_that_is_down_and_a_cloud_that_is_busy_pass(answers, subtests):
    for answer, body, code in [
        (httpx.ConnectError("no route"), None, "CLOUD_UNREACHABLE"), (httpx.ReadTimeout("slow"), None, "CLOUD_UNREACHABLE"),
        (502, None, None), (504, None, None), (409, {"detail": "at work", "code": "RUN_BUSY", "temporary": True, "retryAfter": 3}, "RUN_BUSY"),
    ]:
        with subtests.test(answer=answer):
            with pytest.raises(Passing) as told:
                answers(answer, body)
            assert told.value.code == code and told.value.extra.get("retryAfter") == (body or {}).get("retryAfter")


@pytest.mark.parametrize("status, code", [(401, "AUTH_REQUIRED"), (402, "NOT_ENTITLED"), (404, "NOT_FOUND"), (500, "BROKEN")])
def test_what_the_cloud_refuses_stays_refused(answers, status, code):
    with pytest.raises(Problem, match="its own words") as told:
        answers(status, {"detail": "its own words", "code": code})
    assert (told.value.status, told.value.code) == (status, code) and not isinstance(told.value, Passing)


def test_no_address_is_not_a_line_that_is_down(answers, monkeypatch):
    monkeypatch.setattr(cloud_client, "cloud_url", lambda: "")
    with pytest.raises(Problem) as told:
        answers(200, {})
    assert told.value.code == "CLOUD_NOT_CONFIGURED" and not isinstance(told.value, Passing)
