"""Which model websites the user can use: learned from the sessions of agents, or asked once when nothing is known."""

from __future__ import annotations

import json
import threading
import time

import pytest

from core_daemon import provider_login, website_task
from core_daemon import store as store_module
from core_daemon.ai import agent, commands as program_commands
from core_daemon.ai.work import Helper
from core_daemon.store import Problem, Store
from other_programs import installed
from website_desktop import Desktop, Page, commands


class Judge:
    """The agent program that is shown a page and says whether somebody is signed in."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def __call__(self, _ctx, prompt, _folder, *, scope, question, schema, **_options):
        self.prompts.append(prompt)
        assert scope is None and question and program_commands.codex_strict_schema(schema)
        if isinstance(self.answer, Exception):
            raise self.answer
        answer = self.answer if isinstance(self.answer, dict) else {"signedIn": self.answer}
        return agent.Said(json.dumps(answer), Helper("program", "claude", "Claude Code"))


@pytest.fixture
def judge(monkeypatch) -> Judge:
    judge = Judge(True)
    installed(monkeypatch, "claude")
    monkeypatch.setattr(agent, "run_session", judge)
    return judge


@pytest.fixture
def store(tmp_path, monkeypatch) -> Store:
    monkeypatch.setattr(website_task, "POLL_S", 0.005)
    monkeypatch.setattr(website_task, "REPLY_S", 10.0)
    return Store(tmp_path / "data")


def test_a_site_without_cookies_needs_no_model_to_judge(store, judge):
    page = Page()
    page.has_cookies = False
    with Desktop(store, page) as desktop:
        assert provider_login.check(store, "tripo") is False
        assert provider_login.check(store, "tripo") is False  # not asked again at once
    assert desktop.commands == [{"type": "provider.browser", "provider": "tripo", "action": "session"}] and judge.prompts == []
    assert [(s["id"], s["loggedIn"]) for s in provider_login.overview(store)] == [("tripo", False), ("meshy", None)]


def test_the_agent_program_judges_what_the_page_shows(store, judge):
    with Desktop(store, Page(("Bild", "Beschreibung", "Mein Konto"))) as desktop:
        assert provider_login.check(store, "meshy") is True
        assert provider_login.check(store, "meshy") is True
    assert desktop.actions() == ["session", "look"] and not any("task" in c for c in desktop.commands)
    (prompt,) = judge.prompts
    assert program_commands.UNTRUSTED_CONTENT_NOTICE in prompt and "Mein Konto" in prompt and "jpeg" not in prompt
    assert commands(store) == []


@pytest.mark.parametrize("answer", [False, None])
def test_an_answer_that_is_not_yes_is_asked_again_after_a_while(store, judge, monkeypatch, answer):
    judge.answer = answer
    with Desktop(store):
        assert provider_login.check(store, "tripo") is answer
        judge.answer = True
        assert provider_login.check(store, "tripo") is answer and len(judge.prompts) == 1
        assert provider_login.check(store, "tripo", fresh=True) is True  # the person says that they signed in
        monkeypatch.setattr(provider_login, "ASK_AGAIN_S", 0.0)
        assert provider_login.check(store, "tripo") is True and len(judge.prompts) == 2  # "yes" holds until a session finds otherwise


def test_steps_that_ask_together_share_one_answer(store, judge):
    out: list = []
    page, asking = Page(), threading.Semaphore(0)

    def session(_command):
        for _ in range(5):  # who asks only after the answer is there gets one of their own
            asking.acquire(timeout=5)
        time.sleep(0.05)
        return {"ok": True, "hasCookies": True}

    def ask():
        asking.release()
        out.append(provider_login.check(store, "tripo", fresh=True))

    page.answers["session"] = session
    with Desktop(store, page) as desktop:
        threads = [threading.Thread(target=ask) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
    assert out == [True] * 5 and desktop.actions() == ["session", "look"] and len(judge.prompts) == 1


@pytest.mark.parametrize("failure", [Problem(504, "too slow"), Problem(502, "no JSON", code="ANSWER_REFUSED"), {"signedIn": "yes"}, {"signedIn": 1}, {"answer": True}, {}])
def test_a_question_that_was_not_answered_says_nothing(store, judge, failure):
    provider_login.session_ended(store, "tripo", "model")
    judge.answer = failure
    before = provider_login.known(store, "tripo")
    with Desktop(store):
        assert provider_login.check(store, "tripo", fresh=True) is True
        assert provider_login.check(store, "meshy") is None
    assert provider_login.known(store, "tripo") == before and provider_login.known(store, "meshy") == (None, 0.0)


def test_nobody_to_ask_leaves_the_answer_open_and_no_command_behind(store, judge, monkeypatch):
    monkeypatch.setattr(website_task, "REPLY_S", 0.5)
    assert provider_login.check(store, "tripo") is None  # offline: not even queued
    store.claim("desktop", consumer="provider")
    assert provider_login.check(store, "tripo") is None  # online but not taken: withdrawn
    assert store.claim("desktop", consumer="provider") is None and commands(store) == [] and judge.prompts == []


def test_a_page_in_use_by_a_task_is_not_disturbed(store, judge):
    page = Page()
    page.answers["look"] = lambda command: page.refusal(command, "BUSY")
    provider_login.session_ended(store, "tripo", "needs_person", "sign_in", "signed out")
    with Desktop(store, page):
        assert provider_login.check(store, "tripo", fresh=True) is False
    assert judge.prompts == []


def test_cancelled_before_the_model_is_asked(store, judge):
    cancel, page = threading.Event(), Page()

    def look(command):
        cancel.set()
        time.sleep(0.05)
        return {"ok": True, **page.view()}

    page.answers["look"] = look
    with Desktop(store, page):
        assert provider_login.check(store, "tripo", cancel=cancel) is None
    assert judge.prompts == []


def test_sessions_tell_about_the_sign_in_too(store):
    ended = provider_login.session_ended
    ended(store, "tripo", "needs_person", "sign_in", "The page asks for an account.")
    assert provider_login.known(store, "tripo")[0] is False
    for kind, what in (("broke_off", None), ("failed", None), ("needs_person", "other"), ("needs_person", "payment")):
        ended(store, "tripo", kind, what)
        assert provider_login.known(store, "tripo")[0] is False  # none of them says anything new
    ended(store, "tripo", "model")
    assert provider_login.known(store, "tripo")[0] is True and provider_login.known(store, "meshy")[0] is None


def test_signing_in_takes_the_wall_away_and_nothing_else(store, judge):
    with Desktop(store):
        provider_login.session_ended(store, "tripo", "needs_person", "sign_in", "signed out")
        judge.answer = False
        assert provider_login.check(store, "tripo", fresh=True) is False and website_task.wall(store, "tripo").what == "sign_in"
        judge.answer = True
        assert provider_login.check(store, "tripo", fresh=True) is True and website_task.wall(store, "tripo") is None
        provider_login.session_ended(store, "tripo", "needs_person", "human_check", "a puzzle")
        assert provider_login.check(store, "tripo", fresh=True) is True and website_task.wall(store, "tripo").what == "human_check"
    website_task.clear_wall(store, "tripo")
    assert provider_login.known(store, "tripo")[0] is True
    provider_login.session_ended(store, "tripo", "needs_person", "sign_in", "signed out")
    website_task.clear_wall(store, "tripo")
    assert provider_login.known(store, "tripo") == (None, 0.0)  # the person says so, but nobody has looked


def test_a_website_that_keeps_failing_rests_until_it_works_again(store, monkeypatch):
    ended = provider_login.session_ended
    ended(store, "tripo", "failed")
    ended(store, "tripo", "needs_person", "sign_in")
    ended(store, "tripo", "broke_off")
    assert not provider_login.resting(store, "tripo")
    ended(store, "tripo", "needs_person", "payment")
    assert provider_login.resting(store, "tripo") and not provider_login.resting(store, "meshy")
    monkeypatch.setattr(provider_login, "REST_S", 0.0)
    assert not provider_login.resting(store, "tripo")  # it is tried again after a while,
    ended(store, "tripo", "failed")
    monkeypatch.undo()
    assert not provider_login.resting(store, "tripo")  # and what failed long ago does not count any more
    ended(store, "tripo", "failed")
    assert provider_login.resting(store, "tripo")
    ended(store, "tripo", "model")
    assert not provider_login.resting(store, "tripo")


def test_the_editor_tab_never_gets_a_command_for_a_website(store):
    store.submit("look", {"type": "provider.browser", "provider": "tripo", "action": "look"}, provider=True)
    assert store.claim("tab", consumer="workspace") is None
    assert store.claim("desktop", consumer="provider")["id"] == "look"
    assert store_module.PROVIDER_COMMANDS == ("provider.browser",)
