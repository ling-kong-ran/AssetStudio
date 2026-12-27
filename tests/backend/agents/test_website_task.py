"""An agent's sessions on a model website, with a stand-in for the desktop app: nothing here contacts a website."""

from __future__ import annotations

import asyncio
import io
import re
import threading
import time
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import provider_login, store as store_module, turn_work, website_task
from core_daemon.api import create_app
from core_daemon.i18n import use_locale
from core_daemon.store import Problem, Store
from core_daemon.website_task import Outcome, Task

from places import ROOT
from test_website_contract import check_command, fits
from website_desktop import Desktop, Page, commands, model, until


@pytest.fixture
def store(tmp_path, monkeypatch) -> Iterator[Store]:
    monkeypatch.setattr(website_task, "POLL_S", 0.005)
    monkeypatch.setattr(website_task, "REPLY_S", 5.0)
    yield Store(tmp_path / "library")
    # The tests after this one run in the same process, and some wait until no session is open any more.
    assert not website_task._opened and not any(website_task._queues.values()), "the test left a session behind"


def task(ident: str = "run1_bell_1_1", site: str = "meshy", **changes) -> Task:
    return Task(**{"id": ident, "site": site, "picture": None, "description": "a bronze bell", "good": "", "label": "Bell", **changes})


class Agent:
    """One start of the agent program: its session, what it was answered and what the run logged."""

    def __init__(self, store: Store, task: Task, name: str | None = None):
        self.store, self.task = store, task
        self.work_dir = Path(store.root) / "workflow_runs" / (name or f"{task.id}_{time.time_ns()}")
        self.cancel, self.log = threading.Event(), []
        self.session = None

    def begin(self) -> "Agent":
        self.session = website_task.begin(self.store, self.task, self.work_dir, self.cancel, self.log.append)
        return self

    def __enter__(self) -> "Agent":
        assert self.begin().session is not None
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> Outcome:
        return website_task.close(self.session)

    def act(self, action: str, **fields):
        return asyncio.run(website_task.act(self.store, self.work_dir, action, **fields))[0]

    def refused(self, action: str, **fields) -> str:
        with pytest.raises(Problem) as refused:
            self.act(action, **fields)
        return refused.value.code


class Later(threading.Thread):
    """A call that runs while the test goes on."""

    def __init__(self, call, *args, **fields):
        super().__init__(daemon=True)
        self.call, self.answer, self.failure = lambda: call(*args, **fields), None, None
        self.start()

    def run(self):
        try:
            self.answer = self.call()
        except BaseException as exc:
            self.failure = exc

    def result(self, seconds: float = 10.0):
        self.join(seconds)
        assert not self.is_alive(), "it still waits"
        if self.failure is not None:
            raise self.failure
        return self.answer


def dies() -> None:
    """The daemon stops without closing anything."""
    website_task._opened.clear()
    website_task._queues.clear()


def restart(store: Store) -> Store:
    dies()
    again = Store(store.root)
    website_task.withdraw_leftovers(again)
    return again


def download(store: Store, task_id: str, number: int = 0, name: str = "bell.glb") -> str:
    """The desktop app files a model it caught on the page."""
    with TestClient(create_app(store, "tok")) as client:
        saved = client.post("/assets", params={"source": "meshy", "name": name, "task": task_id}, content=model(number),
                            headers={"Authorization": "Bearer tok", "content-type": "model/gltf-binary"})
    assert saved.status_code == 200, saved.text
    return saved.json()["id"]


# ---------------------------------------------------------------- a click never outlives its session


def test_a_click_nobody_took_is_gone_when_its_session_ends(store, monkeypatch):
    agent = Agent(store, task()).begin()
    store.claim("desktop", consumer="provider")  # connected, but busy with something else from here on
    click = Later(agent.act, "click", view="v1", element=3)
    until(lambda: commands(store))
    close = Later(agent.close)
    answer = click.result(2)
    assert (answer["ok"], answer["code"], answer["sent"]) == (False, "NO_ANSWER", False)
    monkeypatch.setattr(website_task, "REPLY_S", 0.1)  # nobody frees the page either
    assert close.result() == Outcome("broke_off")
    assert store.claim("desktop", consumer="provider") is None and commands(store) == []


def test_a_click_nobody_took_is_gone_after_a_restart(store):
    agent = Agent(store, task()).begin()
    store.claim("desktop", consumer="provider")
    Later(agent.act, "click", view="v1", element=3)
    until(lambda: commands(store))
    store.submit("scene", {"type": "scene.new"})  # what the app window has to do is none of this
    dies()
    again = Store(store.root)
    with TestClient(create_app(again, "tok")):
        assert again.claim("desktop", consumer="provider") is None
        assert commands(again) == []
        assert again.claim("tab", consumer="workspace")["id"] == "scene"


def test_the_start_of_the_daemon_counts_what_was_still_waiting(store):
    for n in range(3):
        store.submit(f"c{n}", {"type": "provider.browser", "provider": "meshy", "task": "t", "action": "look", "n": n}, provider=True)
    done, running = (store.claim("desktop", consumer="provider") for _ in range(2))
    store.ack(done["id"], "desktop", done["lease"], {"ok": True})
    assert website_task.withdraw_leftovers(store) == 1
    assert commands(store) == [] and website_task.withdraw_leftovers(store) == 0
    with pytest.raises(Problem) as gone:  # the desktop app takes a 404 for "nobody waits any more"
        store.ack(running["id"], "desktop", running["lease"], {"ok": True})
    assert gone.value.status == 404


def test_nothing_reaches_the_page_after_the_session(store):
    with Desktop(store) as desktop:
        with Agent(store, task()) as agent:
            agent.act("look")
        assert agent.refused("click", view="v1", element=3) == "NO_WEBSITE_TASK"
    assert desktop.actions() == ["look", "release"]


# ---------------------------------------------------------------- no answer


def test_a_click_without_an_answer_may_have_arrived(store, monkeypatch):
    monkeypatch.setattr(website_task, "REPLY_S", 0.3)
    with Desktop(store, Page(click=None)) as desktop, Agent(store, task()) as agent:
        view = agent.act("look")
        answer = agent.act("click", view=view["view"], element=3)
        assert (answer["ok"], answer["code"]) == (False, "NO_ANSWER") and "sent" not in answer
        # The app still works on it, so its row stays. The session goes on.
        assert [status for _, status in commands(store)] == ["dispatched"]
        assert agent.act("look")["ok"] is True
    assert desktop.actions() == ["look", "click", "look", "release"]


def test_a_click_that_waits_for_an_app_that_is_gone_was_not_sent(store, monkeypatch):
    monkeypatch.setattr(website_task, "GONE_S", 0.1)
    with Agent(store, task()) as agent:
        started = time.monotonic()
        answer = agent.act("click", view="v1", element=3)
        assert (answer["code"], answer["sent"]) == ("NO_ANSWER", False)
        assert agent.act("look")["code"] == "NO_ANSWER"
        assert time.monotonic() - started < 3
    assert commands(store) == []


def test_an_app_that_lost_its_command_is_not_waited_for(store, monkeypatch):
    monkeypatch.setattr("core_daemon.store.LEASE_SECONDS", 0.05)
    with Desktop(store, Page(click=None)), Agent(store, task()) as agent:
        started = time.monotonic()
        assert "sent" not in agent.act("click", view="v1", element=3)
        assert time.monotonic() - started < 3


def test_an_unforeseen_fault_of_the_app_reaches_the_agent_as_it_is(store):
    fault = {"ok": False, "code": "AUTOMATION_FAILED", "error": "Cannot read properties of undefined"}
    with Desktop(store, Page(click=fault)), Agent(store, task()) as agent:
        assert agent.act("click", view="v1", element=3) == fault


def test_no_row_is_left_of_a_command_that_was_answered(store):
    with Desktop(store), Agent(store, task()) as agent:
        for _ in range(3):
            agent.act("look")
    assert commands(store) == []


# ---------------------------------------------------------------- cancel


def test_cancelled_before_and_while_it_waits_for_the_page(store):
    early = Agent(store, task("early"))
    early.cancel.set()
    assert early.begin().session is None
    with Agent(store, task("first")):
        waiting, behind = Agent(store, task("second")), Agent(store, task("third"))
        second = Later(waiting.begin)
        until(lambda: waiting.log)
        third = Later(behind.begin)
        until(lambda: behind.log)
        waiting.cancel.set()
        assert second.result().session is None
    # The one behind it gets the page, and nothing was written down for those that never had it.
    assert third.result().session is not None
    assert behind.act("task")["earlier"] == []
    behind.close()
    with Agent(store, task("second")) as again:
        assert again.act("task")["earlier"] == []


def test_cancelled_while_a_click_waits_in_the_queue(store):
    agent = Agent(store, task()).begin()
    store.claim("desktop", consumer="provider")
    click = Later(agent.act, "click", view="v1", element=3)
    until(lambda: commands(store))
    agent.cancel.set()
    assert click.result()["sent"] is False
    assert store.claim("desktop", consumer="provider") is None
    assert agent.refused("click", view="v1", element=3) == "SESSION_OVER"
    assert agent.refused("finish", outcome="failed", reason="stopped") == "SESSION_OVER"
    with Desktop(store):
        assert agent.close().kind == "broke_off"


def test_cancelled_while_the_page_is_being_clicked(store):
    """The click cannot be taken back. The page is only free for the next task once it is over."""
    finish, order = threading.Event(), []

    def slow(command):
        order.append("click begins")
        finish.wait(5)
        order.append("click ends")
        return page.refusal(command, "NO_PAGE", sent=True)

    page = Page(click=slow)
    with Desktop(store, page) as desktop:
        agent = Agent(store, task()).begin()
        click = Later(agent.act, "click", view="v1", element=3)
        until(lambda: order)
        agent.cancel.set()
        assert "sent" not in click.result()
        close = Later(agent.close)
        after = Agent(store, task("next"))
        turn = Later(after.begin)
        time.sleep(0.05)
        assert close.is_alive() and turn.is_alive()
        finish.set()
        close.result()
        turn.result()
        order.append("next task")
        after.close()
    assert order == ["click begins", "click ends", "next task"]
    assert desktop.actions() == ["click", "release", "release"]


def test_cancelled_while_it_waits_for_the_page_to_change(store):
    with Desktop(store) as desktop, Agent(store, task()) as agent:
        agent.act("look")
        wait = Later(agent.refused, "wait", seconds=60)
        until(lambda: desktop.actions().count("state") > 2)
        agent.cancel.set()
        assert wait.result(3) == "SESSION_OVER"


# ---------------------------------------------------------------- sessions that end early


def test_the_next_session_is_told_how_the_earlier_ones_ended(store):
    with Desktop(store):
        with Agent(store, task()) as first:
            assert first.act("task")["earlier"] == []
        store = restart(store) if Agent(store, task()).begin().session else store
        for outcome in ({"outcome": "needs_person", "what": "payment", "reason": "The page asks for a plan."},
                        {"outcome": "failed", "reason": "The page says that the service is down."}):
            with Agent(store, task()) as agent:
                assert agent.act("finish", **outcome)["ok"] is True
        with Agent(store, task()) as last:
            brief = last.act("task")
        with Agent(store, task("run1_bell_1_2")) as other:
            assert other.act("task")["earlier"] == []
    assert fits(brief, website_task.Brief)
    assert [(e["kind"], e["what"], e["reason"], e["ended"] is None) for e in brief["earlier"]] == [
        ("broke_off", None, "", False),
        ("broke_off", None, "", True),  # the daemon stopped in the middle of it
        ("needs_person", "payment", "The page asks for a plan.", False),
        ("failed", None, "The page says that the service is down.", False),
    ]
    assert brief["began"] == brief["earlier"][0]["began"] < brief["now"]


def test_closing_twice_changes_nothing(store):
    with Desktop(store):
        agent = Agent(store, task()).begin()
        agent.act("finish", outcome="failed", reason="no such model")
        assert agent.close() == agent.close() == Outcome("failed", reason="no such model")
        with Agent(store, task("next")):
            agent.close()  # not the page of the next one
            third = Agent(store, task("third"))
            turn = Later(third.begin)
            until(lambda: third.log)  # it says that it waits
            third.cancel.set()
            assert turn.result().session is None


# ---------------------------------------------------------------- one page per site


def test_two_tasks_that_want_the_same_page_take_turns(store):
    order = []
    with Desktop(store) as desktop:
        first = Agent(store, task("t1")).begin()
        others = []
        for name in ("t2", "t3"):
            agent = Agent(store, task(name))
            others.append((agent, Later(agent.begin)))
            until(lambda: agent.log)
        with Agent(store, task("t9", site="tripo")) as elsewhere:  # the other site has its own page
            assert elsewhere.act("look")["ok"] and elsewhere.log == ["查看网页"]
        assert all(turn.is_alive() for _, turn in others)
        first.act("look")
        first.close()
        for agent, turn in others:
            turn.result()
            order.append(agent.task.id)
            agent.act("look")
            agent.close()
    assert order == ["t2", "t3"]
    assert [c["task"] for c in desktop.commands if c["provider"] == "meshy"] == ["t1", "t1", "t2", "t2", "t3", "t3"]


def test_the_page_is_free_again_when_a_session_cannot_begin(store, tmp_path):
    with pytest.raises(OSError):
        Agent(store, task(picture=tmp_path / "gone.png")).begin()
    with Agent(store, task("next")):
        pass


def test_a_page_the_app_keeps_for_a_session_that_is_gone_is_let_go_first(store, monkeypatch):
    page = Page()
    with Desktop(store, page) as desktop:
        Agent(store, task("t1")).begin().act("look")
        store = restart(store)  # nobody told the app that this session is over
        with Agent(store, task("t1", description="the same one again")) as agent:
            assert agent.act("look")["ok"] and desktop.actions() == ["look", "look"], "its own page needs no release"
            store = restart(store)
        with Agent(store, task("t2")) as agent:
            assert agent.act("look")["ok"]
    assert [(c["task"], c["action"]) for c in desktop.commands][2:] == [("t1", "release"), ("t2", "look"), ("t2", "release")]
    # The app was closed to the daemon when a session ended, and is there again for the next one.
    page.holder["meshy"] = "t2"
    monkeypatch.setitem(store_module._PROVIDER_SEEN, str(store.root), 0.0)
    with Agent(store, task("t2")):
        pass
    with Desktop(store, page) as desktop, Agent(store, task("t3")) as agent:
        assert agent.act("look")["ok"] and desktop.actions() == ["release", "look"]


def test_one_folder_belongs_to_one_session(store):
    with Agent(store, task("t1"), "same"), pytest.raises(ValueError):
        Agent(store, task("t2", site="tripo"), "same").begin()


# ---------------------------------------------------------------- what the agent is told and sends


def test_the_brief_and_the_picture(store, tmp_path):
    drawing = tmp_path / "reference.png"
    Image.new("RGBA", (3000, 1500), (255, 0, 0, 0)).save(drawing)
    with Agent(store, task(picture=drawing, good="Only the shape counts.")) as agent:
        brief, jpeg = asyncio.run(website_task.act(store, agent.work_dir, "task"))
    assert fits(brief, website_task.Brief)
    assert brief["address"] == provider_login.SITES["meshy"]["url"] and brief["file"] == "run1_bell_1_1.png"
    assert (brief["description"], brief["good"], brief["models"]) == ("a bronze bell", "Only the shape counts.", [])
    shown = Image.open(io.BytesIO(jpeg))
    assert (shown.format, shown.size) == ("JPEG", (1280, 640)) and min(shown.getpixel((5, 5))) > 250
    with Agent(store, task("words_only")) as agent:
        brief, jpeg = asyncio.run(website_task.act(store, agent.work_dir, "task"))
    assert brief["file"] is None and jpeg is None


def test_every_action_becomes_a_command_of_the_contract(store, tmp_path):
    drawing = tmp_path / "reference.jpg"
    Image.new("RGB", (20, 20), "red").save(drawing)
    wanted = [
        ("look", {}), ("click", {"element": 3}), ("click", {"x": 5, "y": 7}), ("hover", {"x": 0, "y": 0}), ("hover", {"element": 1}),
        ("press", {"key": "Escape"}), ("type", {"element": 2, "text": "a bronze bell"}), ("scroll", {"direction": "down"}),
        ("scroll", {"direction": "up", "element": 2}), ("scroll", {"direction": "up", "x": 9, "y": 7}),
        ("type", {"x": 30, "y": 20, "text": "a gong"}), ("upload", {"x": 5, "y": 5}),
        ("go", {"url": "https://example.test/list"}), ("upload", {"element": 1}),
    ]
    with Desktop(store) as desktop, Agent(store, task(picture=drawing)) as agent:
        for action, fields in wanted:
            if {"element", "x", "key"} & set(fields):
                fields["view"] = f"v{desktop.page.count}"
            answer, jpeg = asyncio.run(website_task.act(store, agent.work_dir, action, **fields))
            assert answer["ok"] and jpeg.startswith(b"\xff\xd8") and "screenshot" not in answer
            assert answer["picture"] == {"width": 64, "height": 40}
    sent = desktop.commands[:-1]
    for command, (action, fields) in zip(sent, wanted, strict=True):
        check_command(command)
        assert command == {"type": "provider.browser", "provider": "meshy", "task": agent.task.id, "action": action, **fields,
                           **({"file": command["file"]} if action == "upload" else {})}
    upload = Path(sent[-1]["file"])
    assert upload == agent.work_dir / "run1_bell_1_1.jpg" and upload.read_bytes() == drawing.read_bytes()
    assert desktop.commands[-1]["action"] == "release"


def test_a_page_that_gives_no_picture(store):
    page = Page()
    page.answers["look"] = lambda _: {"ok": True, **page.view(screenshot=None)}
    with Desktop(store, page), Agent(store, task()) as agent:
        answer, jpeg = asyncio.run(website_task.act(store, agent.work_dir, "look"))
    assert answer["picture"] is None and jpeg is None


WRONG_CALLS = [
    ("click", {}), ("click", {"view": "v1"}), ("click", {"view": "v1", "x": 3}), ("click", {"element": 1}),
    ("click", {"view": "v1", "element": 1, "x": 3, "y": 4}), ("hover", {"view": "v1", "y": 4}),
    ("press", {"view": "v1", "key": "Tab"}), ("press", {"view": "v1"}), ("type", {"view": "v1", "element": 2}),
    ("scroll", {"direction": "left"}), ("scroll", {"direction": "up", "element": 1}), ("scroll", {"direction": "up", "x": 1, "y": 1}),
    ("scroll", {"direction": "up", "view": "v1", "x": 1}), ("type", {"view": "v1", "text": "a"}),
    ("type", {"view": "v1", "text": "a", "element": 2, "x": 1, "y": 1}), ("upload", {"view": "v1"}), ("upload", {"view": "v1", "y": 1}),
    ("go", {}), ("look", {"url": "https://example.test"}),
    ("upload", {"view": "v1", "element": 1, "file": "/etc/passwd"}), ("upload", {"view": "v1", "element": 1}),  # this task has no picture
    ("wait", {}), ("wait", {"seconds": 5}), ("wait", {"seconds": 0}), ("wait", {"seconds": 500}),
    ("state", {"view": "v1", "seconds": 5}), ("session", {}), ("release", {}), ("open", {}),
    ("finish", {}), ("finish", {"outcome": "failed"}), ("finish", {"outcome": "failed", "reason": " "}),
    ("finish", {"outcome": "done", "reason": "x"}), ("finish", {"outcome": "model", "reason": "x"}),
    ("finish", {"outcome": "needs_person", "reason": "x"}), ("finish", {"outcome": "needs_person", "reason": "x", "what": "help"}),
    ("finish", {"outcome": "failed", "reason": "x", "what": "other"}), ("finish", {"outcome": "failed", "reason": "x", "asset_id": "glb-1"}),
]


def test_a_wrong_call_never_reaches_the_page(store, subtests):
    with Agent(store, task()) as agent:
        for action, fields in WRONG_CALLS:
            with subtests.test(action=action, fields=fields):
                assert agent.refused(action, **fields) == "BAD_COMMAND"
        assert commands(store) == []


def test_waiting_asks_the_page_and_not_the_agent(store):
    page, changed = Page(), threading.Event()
    page.answers["state"] = lambda _: {"ok": True, "changed": changed.is_set(), **page.page()}
    with Desktop(store, page) as desktop, Agent(store, task()) as agent, Agent(store, task("other", site="tripo")) as other:
        view = agent.act("look")
        wait = Later(agent.act, "wait", seconds=60, element=3)
        until(lambda: desktop.actions().count("state") > 2)
        assert other.act("look")["ok"]  # the other site is served in between
        changed.set()
        answer = wait.result(3)
    asked = [c for c in desktop.commands if c["action"] == "state"]
    assert {(c["view"], c["element"]) for c in asked} == {(view["view"], 3)} and all(c["seconds"] <= website_task.STATE_S for c in asked)
    assert answer["ok"] and answer["view"] != view["view"]
    assert desktop.actions("run1_bell_1_1")[-2:] == ["look", "release"]


def test_waiting_ends_in_time_and_when_the_page_moved_on(store):
    page = Page()
    with Desktop(store, page) as desktop, Agent(store, task()) as agent:
        agent.act("look")
        started = time.monotonic()
        assert agent.act("wait", seconds=1)["ok"] and 0.9 < time.monotonic() - started < 20  # a busy computer takes seconds more
        page.answers["state"] = lambda command: page.refusal(command, "STALE_VIEW")
        started = time.monotonic()
        assert agent.act("wait", seconds=60)["ok"] and time.monotonic() - started < 30
        assert desktop.actions()[-2:] == ["state", "look"]


# ---------------------------------------------------------------- the model


def test_a_session_ends_with_a_model_that_was_downloaded_for_it(store):
    with Desktop(store):
        with Agent(store, task()) as agent:
            stray = store.import_bytes(model(4), "someone_else.glb")["id"]
            first, second = download(store, agent.task.id, 1), download(store, agent.task.id, 2, "bell_2.glb")
            assert [(m["assetId"], m["name"]) for m in agent.act("task")["models"]] == [(first, "bell.glb"), (second, "bell_2.glb")]
            for asset in (stray, "glb-0", ""):
                assert agent.refused("finish", outcome="model", asset_id=asset, reason="the bell") in ("MODEL_NOT_FILED", "BAD_COMMAND")
            assert agent.session.outcome is None and website_task.delivered(store, agent.task) is None
            assert agent.act("finish", outcome="model", asset_id=first, reason="Shape only, 20 credits") == {"ok": True}
            for action, fields in (("look", {}), ("finish", {"outcome": "failed", "reason": "changed my mind"})):
                assert agent.refused(action, **fields) == "SESSION_OVER"
        done = Outcome("model", first, None, "Shape only, 20 credits")
        assert agent.session.outcome == done
        store = restart(store)
        assert website_task.delivered(store, agent.task) == done
        store.delete_asset(first)
        assert website_task.delivered(store, agent.task) is None


def test_the_same_file_downloaded_for_a_second_task(store):
    """For an agent one model is the result of one task, also when the site hands out the same file again. The person may use it twice."""
    one, two = task("t1"), task("t2")
    asset = download(store, "t1")
    website_task.deliver(store, one, asset, "the first")
    assert download(store, "t2") == asset
    with pytest.raises(Problem) as taken:
        website_task.deliver(store, two, asset)
    assert taken.value.code == "MODEL_NOT_FILED" and website_task.delivered(store, two) is None
    website_task.deliver(store, one, asset, "again")  # a step that is run again after a restart
    assert website_task.delivered(store, one) == Outcome("model", asset, None, "again")
    assert download(store, website_task.by_hand(two.site)) == asset
    website_task.choose(store, two, asset, "mine")
    assert website_task.delivered(store, two) == Outcome("model", asset, None, "mine")
    assert website_task.delivered(store, one) == Outcome("model", asset, None, "again")


def test_what_the_person_downloads_belongs_to_no_task_until_they_say_so(store):
    since, hand = time.time(), website_task.by_hand("meshy")
    first, second = download(store, hand, 1), download(store, hand, 2, "bell_2.glb")
    assert [(m["assetId"], m["name"]) for m in website_task.fetched(store, "meshy", since)] == [(second, "bell_2.glb"), (first, "bell.glb")]
    assert website_task.fetched(store, "tripo", since) == [] == website_task.fetched(store, "meshy", time.time())
    with Desktop(store), Agent(store, task()) as agent:
        assert agent.act("task")["models"] == []
        assert agent.refused("finish", outcome="model", asset_id=first, reason="the bell") == "MODEL_NOT_FILED"
    website_task.choose(store, task(), first, "mine")
    assert website_task.delivered(store, task()) == Outcome("model", first, None, "mine")
    assert [m["assetId"] for m in website_task.fetched(store, "meshy", since)] == [second], "it is taken only once"
    store.delete_asset(second)
    assert website_task.fetched(store, "meshy", since) == []


def test_a_file_that_was_in_the_library_before_counts_as_downloaded(store):
    asset = store.import_bytes(model(), "bell.glb")["id"]
    assert download(store, "t1") == asset
    website_task.deliver(store, task("t1"), asset)


def test_models_are_filed_under_the_turn_that_made_them(store):
    asset = store.import_bytes(model(), "bell.glb")["id"]
    with turn_work.use("turn_a"):
        store.import_bytes(model(), "bell.glb")
    assert turn_work.of(store, "turn_a", "asset") == [asset] and turn_work.of(store, "turn_b", "asset") == []


# ---------------------------------------------------------------- the state of a site


def test_what_only_the_person_can_do_is_kept_for_the_next_task(store):
    with Desktop(store):
        with Agent(store, task("t1")) as agent:
            waiting = Agent(store, task("t2"))
            turn = Later(waiting.begin)
            until(lambda: waiting.log)
            agent.act("finish", outcome="needs_person", what="human_check", reason="The page wants to see a person.")
        turn.result()
        found = website_task.wall(store, "meshy")
        assert (found.what, found.reason) == ("human_check", "The page wants to see a person.") and found.at > 0
        assert website_task.wall(store, "tripo") is None
        waiting.close()
        assert website_task.wall(store, "meshy") == found  # a session that never got to the page says nothing about it
        website_task.clear_wall(store, "meshy")
        assert website_task.wall(store, "meshy") is None
        with Agent(store, task("t3")) as agent:
            agent.act("finish", outcome="needs_person", what="other", reason="Which of the two bells?")
        assert website_task.wall(store, "meshy") is None  # a question about this one task


def test_an_old_wall_does_not_ask_the_person(store, monkeypatch):
    with Desktop(store), Agent(store, task()) as agent:
        agent.act("finish", outcome="needs_person", what="payment", reason="No credits left.")
    assert website_task.wall(store, "meshy") is not None
    monkeypatch.setattr(provider_login, "REST_S", 0.0)
    assert website_task.wall(store, "meshy") is None


def test_a_model_proves_that_nothing_is_in_the_way(store):
    with Desktop(store):
        with Agent(store, task("t1")) as agent:
            agent.act("finish", outcome="needs_person", what="sign_in", reason="Signed out.")
        assert provider_login.known(store, "meshy")[0] is False
        website_task.deliver(store, task("t1"), download(store, "t1"))
    assert provider_login.known(store, "meshy")[0] is True and website_task.wall(store, "meshy") is None


# ---------------------------------------------------------------- what the person reads


def test_the_log_is_in_the_language_of_the_run_and_names_what_was_used(store):
    lines = {}
    for locale in ("zh-CN", "en"):
        page = Page()
        page.answers["type"] = lambda command, page=page: page.refusal(command, "COVERED")
        with Desktop(store, page), use_locale(locale):
            agent = Agent(store, task(f"t_{locale}")).begin()
            view = agent.act("look")["view"]
            with use_locale("de"):  # the call of the agent carries no language of the person
                view = agent.act("click", view=view, element=3)["view"]
                agent.act("click", view=view, x=4, y=4)
                agent.act("type", view=view, element=2, text="a bronze bell")
            agent.close()
        lines[locale] = agent.log
    assert lines["zh-CN"][1] == "点击“Make it”" and "Make it" in lines["en"][1]
    assert not re.search("[一-鿿]", "".join(lines["en"])), "translated"
    for log in lines.values():
        assert len(log) == 4 and "What to make" in log[3] and "words of the app" not in "".join(log)


def test_the_log_does_not_name_a_thing_without_a_name_by_its_number(store):
    with Desktop(store, Page(names=("", "", ""))), Agent(store, task()) as agent:
        view = agent.act("look")["view"]
        for action, more in (("click", {"element": 3}), ("hover", {"element": 3}), ("type", {"element": 2, "text": "x"})):
            view = agent.act(action, view=view, **more)["view"]
    assert agent.log[1:] == ["点击画面上的一处", "把鼠标移到画面上的一处", "填写一个输入框"]


def test_other_words_on_the_page_change_nothing(store):
    """The daemon carries out what the agent says. What a page calls things only shows up in the log."""
    records = []
    for number, names in enumerate((("Picture", "What to make", "Make it"), ("Bild", "Beschreibung", "Los"), ("图片", "想做什么", "Cancel"))):
        with Desktop(store, Page(names)) as desktop:
            with Agent(store, task(f"t{number}")) as agent:
                view = agent.act("look")["view"]
                view = agent.act("type", view=view, element=2, text="a bronze bell")["view"]
                agent.act("click", view=view, element=3)
                agent.act("finish", outcome="failed", reason="The page says no.")
            after = Agent(store, agent.task).begin()
            earlier = [{**entry, "began": 0, "ended": 0} for entry in after.act("task")["earlier"]]
            after.close()
        records.append(([{**c, "task": ""} for c in desktop.commands], earlier, provider_login.resting(store, "meshy")))
    assert records[0][:2] == records[1][:2] == records[2][:2]
    assert [r[2] for r in records] == [False, True, True]


def test_the_code_and_the_skill_know_no_website():
    """What a page looks like is judged by the agent. A name of a site or of one of its buttons here would be a rule for one page."""
    skill = ROOT / "core_daemon/presets/bundled/skill/provider-browser-3d/SKILL.md"
    names = [word for ident, site in provider_login.SITES.items() for word in (ident, site["label"], site["domain"])]
    words = ["Generate", "Export", "Confirm", "Download", "Sign in", "Log in", "Upgrade", "Subscribe", "生成模型", "导出", "确认", "立即", "登录"]
    for path in (skill, ROOT / "core_daemon/website_task.py", ROOT / "core_daemon/provider_login.py"):
        text = path.read_text(encoding="utf-8")
        assert [n for n in names if re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE)] == [], path.name
        assert [w for w in words if re.search(rf"\b{w}\b", text)] == [], path.name
