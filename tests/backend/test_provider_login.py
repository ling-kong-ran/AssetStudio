"""Which model websites the user can use: learned from the desktop's look at the page and from past generations."""

from __future__ import annotations

import threading
import time

import pytest

from core_daemon import provider_login
from core_daemon import store as store_module
from core_daemon.store import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(provider_login, "POLL_S", 0.01)
    monkeypatch.setattr(provider_login, "CLAIM_WAIT_S", 0.2)
    return Store(tmp_path / "data")


def finish(store: Store, result: dict, provider: str = "tripo", kind: str = "provider.automate") -> None:
    ident = f"job{time.time_ns()}"
    store.submit(ident, {"type": kind, "provider": provider, "n": ident})
    claim = store.claim("desktop", consumer="provider")
    assert claim["id"] == ident
    store.ack(ident, "desktop", claim["lease"], result)


class Desktop:
    """The desktop worker: answers every sign-in check with `answers[provider]`."""

    def __init__(self, store: Store, **answers):
        self.store, self.answers, self.asked = store, answers, []
        self.stop = threading.Event()
        store.claim("desktop", consumer="provider")
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self):
        while not self.stop.wait(0.01):
            claim = self.store.claim("desktop", consumer="provider")
            if claim:
                assert claim["command"]["type"] == "provider.login"
                provider = claim["command"]["provider"]
                self.asked.append(provider)
                self.store.ack(claim["id"], "desktop", claim["lease"], {"ok": True, "loggedIn": self.answers[provider]})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(5)


def test_each_website_is_judged_by_its_own_sign_in(store):
    with Desktop(store, tripo=True, meshy=False) as desktop:
        assert provider_login.check(store, "tripo") is True
        assert provider_login.check(store, "meshy") is False
        assert provider_login.check(store, "tripo") is True
    assert desktop.asked == ["tripo", "meshy"]  # the second question about Tripo used the first answer
    assert [(s["id"], s["loggedIn"]) for s in provider_login.overview(store)] == [("tripo", True), ("meshy", False)]


def test_signing_in_is_noticed_when_the_person_says_so(store):
    with Desktop(store, tripo=False) as desktop:
        assert provider_login.check(store, "tripo") is False
        desktop.answers["tripo"] = True
        assert provider_login.check(store, "tripo") is False
        assert provider_login.check(store, "tripo", fresh=True) is True


def test_steps_that_ask_together_share_one_look(store):
    with Desktop(store, tripo=True) as desktop:
        out: list = []
        threads = [threading.Thread(target=lambda: out.append(provider_login.check(store, "tripo"))) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
    assert out == [True] * 5 and desktop.asked == ["tripo"]


def test_nobody_to_ask_leaves_the_answer_open_and_no_command_behind(store):
    assert provider_login.check(store, "tripo") is None  # offline: not even queued
    store.claim("desktop", consumer="provider")
    assert provider_login.check(store, "tripo") is None  # online but not taken: withdrawn
    assert store.claim("desktop", consumer="provider") is None


def test_a_page_in_use_by_a_generation_is_not_asked(store):
    finish(store, {"ok": True, "loggedIn": False}, kind="provider.login")
    store.submit("running", {"type": "provider.automate", "provider": "tripo"})
    assert store.claim("desktop", consumer="provider")["id"] == "running"
    started = time.monotonic()
    assert provider_login.check(store, "tripo", fresh=True) is False
    assert time.monotonic() - started < 0.15


def test_generations_tell_about_the_sign_in_too(store):
    finish(store, {"ok": False, "code": "LOGIN_REQUIRED"})
    assert provider_login.known(store, "tripo")[0] is False
    finish(store, {"ok": False, "code": "WITHDRAWN"})
    finish(store, {"ok": False, "code": "TIMEOUT", "submitted": False})
    assert provider_login.known(store, "tripo")[0] is False  # neither says anything new
    finish(store, {"ok": True, "asset": {"id": "x"}})
    assert provider_login.known(store, "tripo")[0] is True
    assert provider_login.known(store, "meshy")[0] is None


def test_a_website_that_keeps_failing_rests_until_it_works_again(store, monkeypatch):
    finish(store, {"ok": False, "code": "GENERATION_FAILED", "submitted": True})
    finish(store, {"ok": False, "code": "LOGIN_REQUIRED"})
    assert not provider_login.resting(store, "tripo")
    finish(store, {"ok": False, "code": "TIMEOUT", "submitted": True})
    assert provider_login.resting(store, "tripo") and not provider_login.resting(store, "meshy")
    monkeypatch.setattr(provider_login, "REST_S", 0.0)
    assert not provider_login.resting(store, "tripo")  # it is tried again after a while
    monkeypatch.undo()
    finish(store, {"ok": True})
    assert not provider_login.resting(store, "tripo")


def test_the_editor_tab_never_gets_a_sign_in_check(store):
    store.submit("look", {"type": "provider.login", "provider": "tripo"})
    assert store.claim("tab", consumer="workspace") is None
    assert store.claim("desktop", consumer="provider")["id"] == "look"
    assert store_module.PROVIDER_COMMANDS == ("provider.automate", "provider.browser", "provider.login")
