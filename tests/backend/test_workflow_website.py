"""A model from a website: the sessions of the agent, what the person is asked, and what survives a restart.

The desktop app and the agent program are stood in for (scripted_websites.py); sessions, runtime, records and library are real.
"""

from __future__ import annotations

import base64
import io
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from core_daemon import agent_cli, agent_skills, const, i18n, provider_login, website_task
from core_daemon.ai.work import Outside
from core_daemon.store import Problem
from core_daemon.website_task import Outcome
from core_daemon.workflow import gates, registry, website_steps
from core_daemon.workflow.graphs import website
from core_daemon.workflow.model3d import agent_step
from core_daemon.workflow.runtime import WorkflowRuntime

from joint_fixtures import box, chest, write_glb
from other_programs import installed, started_instead
from scripted_websites import Websites, fetch, websites  # noqa: F401  (fixture)
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)

WORKFLOW = "model_3d.website"


@pytest.fixture
def sites(rt, websites) -> Websites:  # noqa: F811
    registry.load_builtin()
    websites.online(rt.store)
    return websites


@pytest.fixture
def glb(tmp_path) -> Path:
    return chest(tmp_path / "chest.glb")


@pytest.fixture
def other(tmp_path) -> Path:
    """Another model: one file is the result of one task only."""
    return write_glb(tmp_path / "other.glb", {"Block": (box((0, 0, 0), (1, 1, 1)), (0, 0, 0))})


def picture() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (256, 192), (200, 30, 30)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def start(runtime, title: str = "铜铃", **over) -> str:
    return runtime.start(WORKFLOW, {"site": "tripo", "prompt": "a bronze bell", **over}, title=title, policy={"mode": "auto"})["run_id"]


def question(runtime, run_id: str) -> dict:
    finish(runtime, run_id, "waiting_human")
    (asked,) = runtime.detail(run_id)["interrupts"]
    return asked


def answer(runtime, run_id: str, action: str, **more) -> None:
    runtime.resume(run_id, {"interruptId": question(runtime, run_id)["interruptId"], "action": action, **more}, "in_app")


def next_question(runtime, run_id: str, last: dict) -> dict:
    return wait_for(lambda: next((asked for asked in runtime.detail(run_id)["interrupts"] if asked["interruptId"] != last["interruptId"]), None))


def logs(runtime, run_id: str) -> str:
    return "\n".join(str(e["payload"].get("text") or "") for e in runtime.records.events(run_id) if e["kind"] == "log")


def needs(what: str, reason: str):
    return lambda visit: visit.finish(Outcome("needs_person", what=what, reason=reason))


def nothing(_visit) -> None:
    """The program ends without having said how it went."""


# ------------------------------------------------------------------ the model


def test_the_form_gets_a_model_and_what_the_agent_chose(rt, sites, glb) -> None:
    sites.script = [lambda visit: visit.make(glb, "低面模型，不带贴图，页面标价 20 积分")]
    run_id = start(rt, imageBase64=picture())
    digest = finish(rt, run_id)["output"]["digest"]
    (visit,), (told,) = sites.visits, sites.told
    assert digest["assetId"] == website_task.delivered(rt.store, visit.task).asset_id and digest["passed"] is True
    assert digest["summary"] == digest["reply"] == digest["notices"][0] == "低面模型，不带贴图，页面标价 20 积分"
    task = visit.task
    assert (task.site, task.description, task.good, task.label) == ("tripo", "a bronze bell", "", "铜铃")
    assert Image.open(task.picture).size == (256, 192) and rt.detail(run_id)["inputPicture"]
    assert told["timeout"] == const.const("wait.website")
    # The rules of the workflow first, then how the tool works, as the skill in effect on this computer says it.
    skill = agent_skills.parse_frontmatter(agent_skills.files_in_effect(rt.store, website_steps.SKILL)["SKILL.md"].decode())[1]
    assert visit.instruction == website_steps.INSTRUCTION.format(language="zh-CN") + "\n\n" + skill
    # website_task writes the lines about what the agent does on the page; its own words come from the program.
    said = logs(rt, run_id)
    assert "The page is open." in said and not any(e["kind"] == "tool" for e in rt.records.events(run_id))


def test_the_agent_writes_to_the_person_in_the_language_of_the_run(rt, sites, glb) -> None:
    sites.script = [lambda visit: visit.make(glb)]
    with i18n.use_locale("ja"):
        run_id = start(rt)
    finish(rt, run_id)
    assert "in the language ja" in sites.told[0]["instruction"]


@pytest.mark.parametrize("sent, text", [
    ({"site": None}, "tripo, meshy"), ({"site": "unknown"}, "tripo, meshy"), ({"site": "Tripo"}, "tripo, meshy"),
    ({"prompt": " "}, "参考图"), ({"picture": "x.png"}, "picture"), ({"attachments": [{"path": "a.png"}]}, "图片栏"),
    ({"imageBase64": "data:image/png;base64,!!!"}, "参考图"), ({"referencePath": __file__}, "参考图"),
])
def test_what_the_form_cannot_have_is_refused_before_anything_starts(rt, sites, sent, text) -> None:
    with pytest.raises(Problem, match=text) as refused:
        start(rt, **sent)
    assert refused.value.status == 422 and not sites.told and rt.records.runs(limit=5) == []


def test_without_the_desktop_app_or_a_program_that_can_do_it_nothing_starts(rt, sites, monkeypatch) -> None:
    def unfit(store, cli):
        raise Problem(422, "Cursor 不能操作建模网站", code="AGENT_CLI_NOT_FOR_WEBSITES")

    with monkeypatch.context() as patch:
        patch.setattr(agent_cli, "website_cli", unfit)
        with pytest.raises(Problem, match="Cursor 不能操作建模网站"):
            start(rt)
        # A run that is set to that program does not change with the settings, so it says that too.
        assert "重新开始一次" in website_steps.hindrance(rt.store, "cursor")
        assert "重新开始一次" not in website_steps.hindrance(rt.store)
    sites.offline()
    with pytest.raises(Problem, match="桌面版没有在线"):
        start(rt)


def test_its_own_stored_input_starts_it_again(rt, sites, glb, other) -> None:
    sites.script = [lambda visit: visit.make(glb), lambda visit: visit.make(other)]
    first = finish(rt, start(rt, imageBase64=picture(), attachments=[]))
    again = finish(rt, rt.start(WORKFLOW, first["input"])["run_id"])
    assert first["input"] == again["input"] and set(first["input"]) == {"site", "prompt", "referencePath"}
    assert sites.visits[0].task.id != sites.visits[1].task.id, "another run wants another model"


def test_doing_the_step_again_makes_another_model(rt, sites, glb, other) -> None:
    sites.script = [lambda visit: visit.make(glb, "one"), lambda visit: visit.make(other, "two")]
    run_id = start(rt)
    first = finish(rt, run_id)["output"]["digest"]["assetId"]
    rt.rollback(run_id, node_id="generate")
    wait_for(lambda: len(sites.ended) == 2)
    assert wait_for(lambda: finish(rt, run_id)["output"]["digest"]["assetId"] != first)


# ------------------------------------------------------------------ questions


@pytest.mark.parametrize("what, title, button", [
    ("sign_in", "需要登录 Tripo", "已处理，继续"), ("human_check", "真人", "已处理，继续"),
    ("payment", "拿不到模型", "已处理，继续"), ("other", "需要你来做", "已处理，继续"), (None, "没有做出模型", "再试一次"),
])
def test_the_person_is_asked_with_the_agents_reason_and_the_answer_starts_a_session(rt, sites, glb, what, title, button) -> None:
    stuck = needs(what, "页面上写着这样") if what else lambda visit: visit.finish(Outcome("failed", reason="页面上写着这样"))
    sites.script = [stuck, lambda visit: visit.make(glb)]
    run_id = start(rt)  # nobody watches this run: it still cannot go on without the person
    asked = question(rt, run_id)
    assert (asked["kind"], asked["personOnly"], asked["data"]["provider"]) == ("manual_action", True, "tripo")
    assert title in asked["title"] and "铜铃：页面上写着这样" in asked["summary"] and "Tripo" in asked["summary"]
    mine = [] if what in ("sign_in", "human_check") else [("retain", MINE)]  # with those the agent can go on afterwards
    assert [(o["action"], o["label"]) for o in asked["options"]] == [("approve", button), *mine, ("abort", "停止")]
    assert (MINE in asked["summary"]) == bool(mine)
    assert (f"「{button}」" in asked["summary"]) == (what is not None) and len(sites.visits) == 1
    answer(rt, run_id, "approve")
    finish(rt, run_id)
    assert len(sites.visits) == 2 and len({visit.task.id for visit in sites.visits}) == 1 and website_task.wall(rt.store, "tripo") is None


def test_a_session_that_breaks_off_is_followed_by_two_more_before_the_person_is_asked(rt, sites, glb) -> None:
    def dies(_visit):
        raise Problem(504, "本地 claude 命令行执行超过 1800 秒仍未完成", code="AGENT_TIMEOUT")

    sites.script = [nothing, nothing, dies, nothing, lambda visit: visit.make(glb)]
    run_id = start(rt)
    asked = question(rt, run_id)
    assert len(sites.visits) == 3 and "没有做完" in asked["title"] and "超过 1800 秒" in asked["summary"]
    answer(rt, run_id, "approve")
    assert finish(rt, run_id)["output"]["digest"]["assetId"] and len(sites.visits) == 5


def test_a_program_that_never_got_to_work_is_not_started_again_before_the_person_was_asked(rt, sites, glb) -> None:
    def refuses(_visit):
        raise Problem(502, "this account may not do that", code="AGENT_FAILED")

    sites.script = [refuses, lambda visit: visit.make(glb)]
    run_id = start(rt)
    asked = question(rt, run_id)
    assert len(sites.visits) == 1 and "this account may not do that" in asked["summary"]
    answer(rt, run_id, "approve")
    assert finish(rt, run_id)["output"]["digest"]["assetId"] and len(sites.visits) == 2


def test_the_last_words_of_an_agent_that_did_not_finish_reach_the_person_and_the_next_session(rt, sites, glb) -> None:
    earlier = []

    def dies(visit):
        earlier.append(visit.act("task")["earlier"])
        raise Problem(502, "the program crashed")

    def silent(visit):
        earlier.append(visit.act("task")["earlier"])
        visit.says = ""

    sites.script = [lambda _visit: "I looked around.\n\nThe list is empty.", dies, silent, lambda _visit: "x" * 1000]
    run_id = start(rt)
    asked = question(rt, run_id)
    assert [[(row["kind"], row["reason"]) for row in rows] for rows in earlier] == [
        [("broke_off", "Agent 停了下来，最后说：I looked around. The list is empty.")],
        [("broke_off", "Agent 停了下来，最后说：I looked around. The list is empty."), ("broke_off", "the program crashed")]]
    assert "没有说明原因" in asked["summary"], "only when it really said nothing"
    sites.script *= 3
    answer(rt, run_id, "approve")
    assert "最后说：" + "x" * 1000 in next_question(rt, run_id, asked)["summary"]


def test_a_program_that_fails_after_its_model_was_accepted_has_still_made_it(rt, sites, glb) -> None:
    def late(visit):
        visit.make(glb)
        raise Problem(502, "the program crashed")

    sites.script = [late]
    assert finish(rt, start(rt))["output"]["digest"]["assetId"] and len(sites.visits) == 1


MINE = "用我下载的模型"


def test_the_person_can_say_that_the_model_they_downloaded_is_the_one(rt, sites, glb, other) -> None:
    sites.script = [needs("payment", "没有积分了")]
    run_id = start(rt)
    asked = question(rt, run_id)
    assert f"「{MINE}」" in asked["summary"]
    answer(rt, run_id, "retain")  # too early: it says so and stays there
    asked = next_question(rt, run_id, asked)
    assert "还没有收到你从 Tripo 下载的 GLB 模型" in asked["summary"] and MINE in [o["label"] for o in asked["options"]]
    fetch(rt.store, "meshy", other)  # from the other site
    mine = fetch(rt.store, "tripo", glb)
    answer(rt, run_id, "retain")
    digest = finish(rt, run_id)["output"]["digest"]
    assert digest["assetId"] == mine and "你自己" in digest["summary"] and len(sites.visits) == 1


def test_the_person_picks_when_they_downloaded_several(rt, sites, glb, other) -> None:
    sites.script = [needs("other", "不知道选哪个")]
    run_id = start(rt)
    first = question(rt, run_id)
    mine = [fetch(rt.store, "tripo", glb), fetch(rt.store, "tripo", other)]
    answer(rt, run_id, "retain")
    which = next_question(rt, run_id, first)
    (field,) = which["data"]["fields"]
    assert which["kind"] == "form_confirm" and [o["id"] for o in field["options"]] == mine[::-1]
    assert "chest.glb" in field["options"][1]["label"] and "铜铃" in which["summary"]
    answer(rt, run_id, "retain")  # none of them: back to what was asked before
    back = next_question(rt, run_id, which)
    assert (back["kind"], back["title"], back["summary"]) == (first["kind"], first["title"], first["summary"])
    answer(rt, run_id, "retain")
    next_question(rt, run_id, back)
    answer(rt, run_id, "approve", formValues={"model": mine[0]})
    assert finish(rt, run_id)["output"]["digest"]["assetId"] == mine[0] and len(sites.visits) == 1


def test_two_open_questions_get_the_models_the_person_names_for_them(rt, sites, glb, other) -> None:
    sites.script = [needs("payment", "没有积分了"), lambda visit: visit.finish(Outcome("failed", reason="网站没做出来"))]
    bell = start(rt)
    question(rt, bell)
    website_task.clear_wall(rt.store, "tripo")
    gong = start(rt, title="铜锣")
    asked = question(rt, gong)
    for_bell, for_gong = fetch(rt.store, "tripo", glb), fetch(rt.store, "tripo", other)
    answer(rt, gong, "retain")
    next_question(rt, gong, asked)
    answer(rt, gong, "approve", formValues={"model": for_gong})
    assert finish(rt, gong)["output"]["digest"]["assetId"] == for_gong
    answer(rt, bell, "retain")  # what is left is the other one
    assert finish(rt, bell)["output"]["digest"]["assetId"] == for_bell and len(sites.visits) == 2


def test_the_person_may_use_a_model_that_is_already_the_result_of_another_task(rt, sites, glb) -> None:
    sites.script = [lambda visit: visit.make(glb), needs("payment", "没有积分了")]
    made = finish(rt, start(rt))["output"]["digest"]["assetId"]
    second = start(rt)
    question(rt, second)
    assert fetch(rt.store, "tripo", glb) == made
    answer(rt, second, "retain")
    assert finish(rt, second)["output"]["digest"]["assetId"] == made


def test_what_the_person_downloads_does_not_decide_for_them(rt, sites, glb, other) -> None:
    sites.script = [needs("payment", "没有积分了"), lambda visit: visit.make(glb)]
    run_id = start(rt)
    question(rt, run_id)
    fetch(rt.store, "tripo", other)
    answer(rt, run_id, "approve")
    assert finish(rt, run_id)["output"]["digest"]["assetId"] != rt.store.list_assets(query="other")[0]["id"] and len(sites.visits) == 2


def test_what_was_downloaded_before_the_question_is_left_to_the_agent(rt, sites, glb) -> None:
    def leaves_one(visit):
        visit.download(glb)
        visit.finish(Outcome("needs_person", what="other", reason="不知道哪个对"))

    sites.script = [leaves_one, lambda visit: visit.finish(Outcome("failed", reason="x"))]
    run_id = start(rt)
    question(rt, run_id)
    answer(rt, run_id, "approve")
    wait_for(lambda: len(sites.visits) == 2)
    assert "没有做出模型" in wait_for(lambda: question(rt, run_id))["title"]


def test_a_signed_out_site_is_asked_about_without_starting_an_agent(rt, sites, glb, other) -> None:
    sites.signed["tripo"] = False
    sites.script = [lambda visit: visit.make(glb), lambda visit: visit.make(other)]
    run_id = start(rt)
    assert "没有登录 Tripo" in question(rt, run_id)["summary"] and not sites.visits
    assert provider_login.known(rt.store, "tripo")[0] is False
    # What is remembered is looked at again first: the person may have signed in since.
    sites.signed["tripo"] = True
    finish(rt, start(rt))
    assert len(sites.checked) == 2 and len(sites.visits) == 1
    answer(rt, run_id, "approve")
    finish(rt, run_id)
    assert len(sites.checked) == 2 and len(sites.visits) == 2, "a model came out there, so nobody has to look"


def test_a_desktop_app_that_goes_away_is_asked_about_and_then_goes_on(rt, sites, glb) -> None:
    sites.script = [lambda _visit: sites.offline(), lambda visit: visit.make(glb)]
    run_id = start(rt)
    asked = question(rt, run_id)
    assert "桌面版没有在线" in asked["summary"] and len(sites.visits) == 1
    sites.online(rt.store)
    answer(rt, run_id, "approve")
    finish(rt, run_id)


# ------------------------------------------------------------------ several at once


def test_the_ones_that_waited_for_the_page_ask_too_instead_of_running_into_the_same_wall(rt, sites, glb, other) -> None:
    here, go = threading.Event(), threading.Event()

    def meets_it(visit):
        here.set()
        assert go.wait(20)
        visit.finish(Outcome("needs_person", what="human_check", reason="点出所有的桥"))

    sites.script = [meets_it, *[lambda visit: visit.make(glb)] * 2]
    first = start(rt)
    assert here.wait(20)
    second = start(rt, title="长剑")
    other_site = start(rt, title="盾牌", site="meshy")
    finish(rt, other_site)  # its page is another one
    go.set()
    assert "点出所有的桥" in question(rt, first)["summary"] and "长剑：点出所有的桥" in question(rt, second)["summary"]
    assert [visit.task.label for visit in sites.visits] == ["铜铃", "盾牌"], "no program was started for the one that waited"
    waited = next(outcome for task, outcome in sites.ended if task not in {visit.task.id for visit in sites.visits})
    assert (waited.kind, waited.what) == ("needs_person", "human_check"), "it did not break off"
    go.clear()
    sites.script = [lambda visit: visit.make(other)]
    answer(rt, second, "approve")
    finish(rt, second)
    assert rt.records.run(first)["status"] == "waiting_human", "every question has its own answer"


def test_what_an_earlier_run_met_is_tried_again_by_a_new_one(rt, sites, glb) -> None:
    sites.script = [needs("sign_in", "请登录"), lambda visit: visit.make(glb)]
    old = start(rt)
    question(rt, old)
    rt.cancel(old)
    assert website_task.wall(rt.store, "tripo").what == "sign_in"
    finish(rt, start(rt))  # the person signed in meanwhile and starts it anew


# ------------------------------------------------------------------ stopping and restarting


def test_stopping_ends_the_program_and_says_that_the_site_goes_on(rt, sites) -> None:
    working = threading.Event()

    def long(visit):
        working.set()
        assert visit.session.cancel.wait(20)
        gates.context().check_cancelled()

    sites.script = [long]
    first = start(rt)
    assert working.wait(20)
    second = start(rt)
    wait_for(lambda: rt.records.run(second)["status"] == "running")
    rt.cancel(second)  # it waits for the page and never gets it
    finish(rt, second, "cancelled")
    rt.cancel(first)
    finish(rt, first, "cancelled")
    wait_for(lambda: not website_task._opened)
    # The run was stopped before its step noticed, so nobody reads its log any more: the bar of the stopped run says it.
    assert "已经开始的生成会接着做完" in wait_for(lambda: rt.detail(first)["error"]) and rt.detail(second)["error"] is None
    assert len(sites.visits) == 1 and not any(website_task._queues.values()), "the page is free"


def again(old: WorkflowRuntime) -> WorkflowRuntime:
    old.close()
    fresh = WorkflowRuntime(old.store)
    fresh.startup()
    return fresh


def test_a_restart_in_the_middle_of_a_session_goes_on_with_the_same_task(rt, sites, glb) -> None:
    working = threading.Event()

    def interrupted(visit):
        working.set()
        assert visit.session.cancel.wait(20)
        gates.context().check_cancelled()

    sites.script = [interrupted, lambda visit: visit.make(glb)]
    run_id = start(rt)
    assert working.wait(20)
    fresh = again(rt)
    try:
        finish(fresh, run_id)
        assert len({visit.task.id for visit in sites.visits}) == 1 and len(sites.visits) == 2
    finally:
        fresh.close()


def test_a_desktop_app_that_comes_a_little_later_than_the_daemon_is_waited_for(rt, websites, glb, monkeypatch) -> None:
    """After a restart the runs go on at once, and the app has not asked for work yet."""
    registry.load_builtin()
    monkeypatch.setattr(website_steps, "PROVIDER_SEEN_WINDOW_S", 1.5)
    ctx = type("Ctx", (), {"cancel": threading.Event()})
    assert "桌面版没有在线" in website_steps.hindrance(rt.store), "whoever only asks how things are does not wait"
    later = threading.Timer(0.4, lambda: websites.online(rt.store))
    later.start()
    assert website_steps.hindrance(rt.store, cancel=ctx.cancel) is None
    later.join()


def test_a_desktop_app_that_never_comes_is_waited_for_only_once(rt, websites, monkeypatch) -> None:
    monkeypatch.setattr(website_steps, "PROVIDER_SEEN_WINDOW_S", 0.5)
    began = time.monotonic()
    assert "桌面版没有在线" in website_steps.hindrance(rt.store, cancel=threading.Event())
    assert 0.4 < time.monotonic() - began
    began = time.monotonic()
    assert "桌面版没有在线" in website_steps.hindrance(rt.store, cancel=threading.Event()) and time.monotonic() - began < 0.4


def test_a_crash_after_the_model_was_accepted_costs_no_second_session(rt, sites, glb, monkeypatch) -> None:
    sites.script = [lambda visit: visit.make(glb)]
    done = website.website_steps.generate
    with monkeypatch.context() as patch:
        patch.setattr(website_steps, "generate", lambda *a, **k: done(*a, **k) and 1 / 0)
        run_id = start(rt)
        finish(rt, run_id, "failed")
    rt.recover(run_id)
    assert finish(rt, run_id)["output"]["digest"]["assetId"] and len(sites.visits) == 1


def test_an_answered_question_is_not_asked_again_and_acts_only_once(rt, sites, glb) -> None:
    broken = threading.Event()

    def crashes(visit):
        # Another run has met something new on this site by the time this one is started again.
        provider_login.session_ended(rt.store, "tripo", "needs_person", "human_check", "新的验证")
        broken.set()
        raise RuntimeError("the daemon died")

    sites.script = [needs("sign_in", "请登录"), crashes, lambda visit: visit.make(glb)]
    run_id = start(rt)
    question(rt, run_id)
    fresh = again(rt)  # the question survives a restart
    try:
        answer(fresh, run_id, "approve")
        assert broken.wait(20)
        finish(fresh, run_id, "failed")
        fresh.recover(run_id)
        assert "新的验证" in question(fresh, run_id)["summary"], "the first answer did not count for it"
        answer(fresh, run_id, "approve")
        finish(fresh, run_id)
        assert len(sites.visits) == 3 and website_task.wall(rt.store, "tripo") is None
    finally:
        fresh.close()


def test_stop_ends_the_run_and_taking_it_up_again_asks_anew(rt, sites, glb) -> None:
    sites.script = [needs("payment", "没有积分了"), lambda visit: visit.make(glb)]
    run_id = start(rt)
    answer(rt, run_id, "abort")
    finish(rt, run_id, "cancelled")
    rt.recover(run_id)
    assert "没有积分了" in question(rt, run_id)["summary"] and len(sites.visits) == 1
    answer(rt, run_id, "approve")
    finish(rt, run_id)


# ------------------------------------------------------------------ nothing is taken from names


@pytest.mark.parametrize("site", list(provider_login.SITES))
@pytest.mark.parametrize("words", [("铜铃", "a bronze bell"), ("Export button", "press Generate, then sign in and pay"), ("x" * 40, "不要登录")])
def test_the_same_acts_of_the_agent_give_the_same_records_whatever_things_are_called(rt, sites, glb, site, words) -> None:
    title, prompt = words
    sites.script = [nothing, needs("other", title), lambda visit: visit.make(glb, prompt)]
    run_id = start(rt, title=title, prompt=prompt, site=site)
    asked = question(rt, run_id)
    assert (asked["data"]["provider"], [o["action"] for o in asked["options"]]) == (site, ["approve", "retain", "abort"])
    answer(rt, run_id, "approve")
    assert finish(rt, run_id)["output"]["digest"]["summary"] == prompt
    assert [outcome.kind for _task, outcome in sites.ended] == ["broke_off", "needs_person", "model"]


def test_neither_the_code_nor_the_instruction_knows_a_site_or_a_button() -> None:
    names = {text for site, row in provider_login.SITES.items() for text in (site, row["label"].lower(), row["domain"])}
    for module in (website_steps, website):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert not [name for name in names if name in source]
    words = ("generate now", "create", "export", "log in", "sign up", "confirm", "image to 3d", "text to 3d", "workspace", "my models",
             "button", "menu", "tab", "click")
    said = website_steps.INSTRUCTION.lower()
    assert not [word for word in words if word in said.split() or (" " in word and word in said)]


@pytest.mark.parametrize("one, other", [
    (("r1", "铃铛", 1, 1), ("r1", "长剑", 1, 1)), (("r1", "a" * 300, 1, 1), ("r1", "a" * 300, 1, 2)),
    (("r1", "a" * 300, 1, 1), ("r1", "a" * 300, 2, 1)), (("r1", "bell", 1, 1), ("r2", "bell", 1, 1)),
    (("r1", "bell_1", 1, 1), ("r1", "bell", "1_1", 1)),
])
def test_every_task_has_a_short_id_of_its_own(one, other) -> None:
    ids = {website_steps.task_id(*args) for args in (one, other)}
    assert len(ids) == 2 and website_steps.task_id(*one) in ids
    assert all(len(ident) <= 120 and ident.isascii() and set(ident) <= set("abcdefghijklmnopqrstuvwxyz0123456789_") for ident in ids)


# ------------------------------------------------------------------ the agent program


def test_the_program_gets_the_page_and_nothing_else(rt, monkeypatch, tmp_path) -> None:
    starts = started_instead(monkeypatch, "claude", lambda *_: [
        sys.executable, "-c", """print('{"type":"result","is_error":false,"result":"done"}')"""])
    token = gates.set_context(Outside(rt.store))
    try:
        assert agent_step.run_cli("go", tmp_path, cli=None, scope="website", timeout=60) == "done"
        installed(monkeypatch, "gemini")
        with pytest.raises(Problem) as unfit:
            agent_step.run_cli("go", tmp_path, cli=None, scope="website", timeout=60)
    finally:
        gates.reset_context(token)
    # With this scope `commands.build` gives it the page and nothing else.
    start, = starts
    assert (start["cli"], start["text"], start["scope"], start["native_skills"]) == ("claude", "go", "website", False)
    assert unfit.value.code == "AGENT_CLI_NOT_FOR_WEBSITES", "not every program can work on a website"
