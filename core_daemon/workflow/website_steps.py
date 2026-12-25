"""A 3D model from a website (provider_login.SITES), for any step that needs one.

An agent program works on the page like a person would (website_task.py). `generate` starts its sessions until there is a model, and
asks the person when the agent cannot go on. What the sessions did, what they ended with and which model belongs to which
task is recorded by website_task alone; a step only remembers the questions it has asked.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import threading
import time
from typing import Any, Callable, TypeVar

from .. import agent_cli, agent_skills, provider_login, website_task
from ..const import const
from ..i18n import current_locale, tr
from ..store import PROVIDER_SEEN_WINDOW_S, Problem
from ..website_task import Filed, Outcome, Task
from . import gates
from .model3d import agent_step
from .types import Cancelled, InterruptOption, ResumeDecision

SKILL = "provider-browser-3d"
# So many sessions run one after the other without a result before the person is asked. One that never got to work is not repeated.
SESSIONS = 3

INSTRUCTION = """\
Get one 3D model from a website, as a GLB file. Work on the page of the site with the tool provider_browser, as a person would
with what they see there. Nobody watches and nobody answers you: the person who wants the model has asked for it, and the account on
the site is theirs.

Call provider_browser with action="task" first. It tells what is wanted, what a good result is, and how earlier sessions for the
same model ended. You are done when a model was downloaded for this task and finish has accepted it.

- What to use on the page is your decision: the kind of generation, its settings, whether a result is good enough, whether to make another.
- If an earlier session ended early, look in the site's own list first: the model may have been made already.
- Use what the page says about price, balance and downloads. If this account cannot pay for the result, or cannot download it as
  GLB, finish with outcome="needs_person" and what="payment" instead of making something nobody can get.
- Finish with outcome="needs_person" when only the person can go on: a sign-in, a human check, or something you could not get past
  after trying. Finish with outcome="failed" when the site does not give the model.
- The person reads `reason`. Write it in the language {language}, in one or two plain sentences: with a model, what you chose on the page
  (the kind of model, with or without texture, the price it showed); otherwise what is in the way and what they can do about it."""

T = TypeVar("T")


class GivenUp(Exception):
    """The person chose the other way instead of the website."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


@dataclasses.dataclass(frozen=True)
class _Question:
    """Why the person is asked. `about` is a `website_task.What`, or "not_ready", "failed", "broke_off" or "unusable"."""

    about: str
    why: str
    at: float = dataclasses.field(default_factory=time.time)
    models: list[Filed] = dataclasses.field(default_factory=list)  # the person downloaded several since `at`: which one is it


def task_id(run_id: str, part: str, attempt: int | str, tries: int) -> str:
    """The id of a task: the same for the same run, part, attempt and try, and another one otherwise. It names the uploaded
    picture on the site too, so it is short and holds only letters, digits, "_" and "-", whatever the part is called."""
    whose = hashlib.sha256(f"{run_id}\n{part}\n{attempt}".encode()).hexdigest()[:20]
    return f"model_{whose}_{tries}"


def _name(site: str) -> str:
    return provider_login.SITES[site]["label"]


_first_asked: dict[str, float] = {}  # library -> when a step asked for the desktop app for the first time


def _app_online(store: Any, cancel: threading.Event | None) -> bool:
    """Runs go on as soon as the daemon is there, and the desktop app asks it for work a little later. With `cancel` an app that
    was never there gets that time once."""
    app = store.provider_worker()
    if cancel is not None and app["lastSeenS"] is None:
        until = _first_asked.setdefault(str(store.root), time.monotonic()) + PROVIDER_SEEN_WINDOW_S
        while app["lastSeenS"] is None and time.monotonic() < until and not cancel.wait(0.1):
            app = store.provider_worker()
    return app["online"]


def hindrance(store: Any, cli: str | None = None, *, cancel: threading.Event | None = None) -> str | None:
    """What keeps an agent from working on any of the websites now; None when nothing does. `cli`: the program the run is set to.
    `cancel`: of the run that asks, which can wait a moment."""
    if not _app_online(store, cancel):
        return tr("桌面版没有在线")
    try:
        agent_cli.website_cli(store, cli)
    except Problem as exc:
        if exc.code == "AGENT_CLI_NOT_FOR_WEBSITES" and cli and cli != "auto":
            return tr("{why}。已经开始的运行不会换，改好后要重新开始一次", why=str(exc))
        return str(exc)
    return None


def _wall(ctx: Any, site: str) -> website_task.Wall | None:
    """What is in the way on the site. What an earlier run met does not count: it was started again since, so it is tried again."""
    wall = website_task.wall(ctx.store, site)
    return wall if wall and wall.at >= float(ctx.records.run(ctx.root_run_id)["created_at"]) else None


def _not_ready(ctx: Any, site: str) -> _Question | None:
    """Why no session can start now. None when one can, or when only trying will tell."""
    if why := hindrance(ctx.store, agent_step.run_input(ctx).get("cli"), cancel=ctx.cancel):
        ctx.check_cancelled()
        return _Question("not_ready", why)
    if wall := _wall(ctx, site):
        return _Question(wall.what, wall.reason)
    # A remembered "not signed in" is looked at again: the person may have signed in since.
    out = provider_login.known(ctx.store, site)[0] is False
    if provider_login.check(ctx.store, site, fresh=out, cancel=ctx.cancel) is False:
        return _Question("sign_in", tr("没有登录 {provider}", provider=_name(site)))
    ctx.check_cancelled()
    return None


def _session(ctx: Any, task: Task) -> tuple[Outcome, bool]:
    """One start of the agent program for the task, on the page of the site, and whether the program did not even get to work: it
    refused, or its service was still down after all the pauses of `ai`. Then another start comes to the same."""
    work_dir = ctx.new_dir()
    session = website_task.begin(ctx.store, task, work_dir, ctx.cancel, ctx.log)
    if session is None:
        raise Cancelled()
    ctx.log(tr("Agent 开始在 {site} 上操作", site=_name(task.site)))
    last, refused = "", False
    try:
        # The session that had the page before may have met something while this one waited.
        if wall := _wall(ctx, task.site):
            session.outcome = Outcome("needs_person", what=wall.what, reason=wall.reason)
        else:
            skill = agent_skills.files_in_effect(ctx.store, SKILL)["SKILL.md"].decode("utf-8")
            said = agent_step.run_cli(
                INSTRUCTION.format(language=current_locale()) + "\n\n" + agent_skills.parse_frontmatter(skill)[1],
                work_dir, cli=None, scope="website", timeout=const("wait.website"), done=session.finished)
            if said.strip():
                last = tr("Agent 停了下来，最后说：{said}", said=" ".join(said.split()))
    except Cancelled:
        last = tr("任务被停止了")
        raise Cancelled(tr("{site} 上已经开始的生成会接着做完，可以在网站上找到。", site=_name(task.site))) from None
    except Problem as exc:
        last = str(exc)  # what the session reached before that still counts
        refused = not session.began and exc.code != "AGENT_TIMEOUT"
    finally:
        outcome = website_task.close(session, last)
    return outcome, refused


def _model(ctx: Any, wanted: Task, use: Callable[[str], T]) -> tuple[T, Outcome] | _Question:
    """Sessions until there is a model that `use` accepts, or something the person has to know."""
    site, task = _name(wanted.site), wanted
    # There is one when this step runs again after a crash, and when the person downloaded it.
    outcome, refused = website_task.delivered(ctx.store, task), False
    for started in itertools.count():
        if outcome and outcome.kind == "model":
            try:
                return use(str(outcome.asset_id)), outcome
            except (Problem, ValueError, KeyError) as exc:
                last = _Question("unusable", str(exc))
            ctx.log(tr("从 {site} 下载的模型不能用：{why}", site=site, why=last.why))
            task = dataclasses.replace(
                wanted, good=f"{wanted.good}\nThe model made before could not be used, make another: {last.why}".strip())
        elif outcome and outcome.kind == "broke_off":
            last = _Question("broke_off", outcome.reason or tr("Agent 停了下来，没有说明原因"))
            ctx.log(tr("在 {site} 上的操作没有做完：{why}", site=site, why=last.why))
        elif outcome:
            return _Question(outcome.what if outcome.kind == "needs_person" else "failed", outcome.reason)
        if refused or started == SESSIONS:
            return last
        if stop := _not_ready(ctx, wanted.site):
            return stop
        outcome, refused = _session(ctx, task)
    raise AssertionError("unreachable")


def _which(wanted: Task, part: str, question: _Question) -> ResumeDecision:
    """The person said that they made it themselves, and downloaded more than one."""
    names = [{"id": row["assetId"], "label": tr("{name}（{time} 下载）", name=row["name"], time=time.strftime("%H:%M", time.localtime(row["at"])))}
             for row in question.models]
    return gates.ask_person({
        "kind": "form_confirm", "personOnly": True, "title": tr("用哪一个模型"), "items": [], "assetId": None,
        "summary": tr("{label}：你从 {site} 下载了 {n} 个模型。", label=wanted.label, site=_name(wanted.site), n=len(names)),
        "options": [
            {"action": "approve", "label": tr("用这个"), "style": "primary"},
            {"action": "retain", "label": tr("都不是"), "style": "secondary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"componentId": part,
                 "fields": [{"id": "model", "type": "select", "label": tr("模型"), "value": names[0]["id"], "options": names}]},
    })


def _ask(wanted: Task, part: str, question: _Question, instead: str | None) -> ResumeDecision:
    if question.models:
        return _which(wanted, part, question)
    site, name, about = wanted.site, _name(wanted.site), question.about
    # Whether something can be made at all is asked before there is a task that could take a model.
    takes_theirs = bool(wanted.id) and about in ("payment", "other", "failed", "broke_off", "unusable")
    theirs = tr("用我下载的模型")
    button = tr("再试一次") if about in ("failed", "broke_off", "unusable") else tr("已处理，继续")
    title = {
        "sign_in": tr("需要登录 {site}", site=name),
        "human_check": tr("{site} 要确认操作的是真人", site=name),
        "payment": tr("这个 {site} 账号现在拿不到模型", site=name),
        "other": tr("{site} 上有一步需要你来做", site=name),
        "not_ready": tr("现在不能操作 {site}", site=name),
        "failed": tr("{site} 没有做出模型", site=name),
        "broke_off": tr("在 {site} 上的操作没有做完", site=name),
        "unusable": tr("从 {site} 下载的模型不能用", site=name),
    }[about]
    lines = [tr("{label}：{why}", label=wanted.label, why=question.why)]
    if about in ("sign_in", "human_check", "payment", "other"):
        lines.append(tr("请打开 {site} 的窗口处理，然后点「{button}」。", site=name, button=button))
    if takes_theirs:
        lines.append(tr("也可以自己在 {site} 的窗口里做好并下载一个 GLB，然后点「{button}」。", site=name, button=theirs))
    return gates.ask_person({
        "kind": "manual_action", "personOnly": True, "title": title, "summary": "\n".join(lines), "items": [], "assetId": None,
        "options": [
            {"action": "approve", "label": button, "style": "primary"},
            *([{"action": "retain", "label": theirs, "style": "secondary"}] if takes_theirs else []),
            *([{"action": "fallback", "label": instead, "style": "secondary"}] if instead else []),
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        # The interface offers to open the site, which is no help while the agent cannot work on any.
        "data": {"componentId": part, **({"provider": site} if about != "not_ready" else {})},
    })


def _dealt_with(ctx: Any, wanted: Task, question: _Question, answer: ResumeDecision) -> _Question | None:
    """The person says that they did their part, or that the model they downloaded is the one. What to ask next, if anything."""
    website_task.clear_wall(ctx.store, wanted.site)
    if question.models:
        if answer["action"] == "retain":
            return dataclasses.replace(question, models=[])
        chosen = (answer.get("formValues") or {}).get("model")
        if chosen not in [row["assetId"] for row in question.models]:
            return question
    elif answer["action"] != "retain":
        return None
    else:
        found = website_task.fetched(ctx.store, wanted.site, question.at)
        if not found:
            return dataclasses.replace(question, why=tr("还没有收到你从 {site} 下载的 GLB 模型", site=_name(wanted.site)))
        if len(found) > 1:
            return dataclasses.replace(question, models=found)
        chosen = found[0]["assetId"]
    website_task.choose(ctx.store, wanted, chosen, tr("你自己在网站上做的模型"))
    return None


def _until(work: Callable[[], T | _Question], wanted: Task, part: str, instead: str | None) -> T:
    """The result of `work`. Whenever it has a question instead, the person is asked and `work` runs again."""
    ctx: Any = gates.context()
    for number in itertools.count():
        key, following = (f"website:{gates.task_id()}:{n}" for n in (number, number + 1))
        # A question that was asked before comes first again, so that the recorded answers meet their questions.
        asked = ctx.records.once_get(ctx.run_id, key)
        if asked is None:
            found = work()
            if not isinstance(found, _Question):
                return found
            ctx.records.once_done(ctx.run_id, key, dataclasses.asdict(found))
            question = found
        else:
            question = _Question(**asked["value"])
        answer = _ask(wanted, part, question, instead)
        if answer["action"] == "fallback":
            raise GivenUp(question.why)
        if not ctx.marked(f"{key}:answered"):  # once: the step runs from its start again after every later question
            if more := _dealt_with(ctx, wanted, question, answer):
                ctx.records.once_done(ctx.run_id, following, dataclasses.asdict(more))
            ctx.mark(f"{key}:answered")
    raise AssertionError("unreachable")


def wait_ready(site: str, label: str, *, part: str = "", instead: str | None = None) -> None:
    """Return once an agent can start on the site, before anything else is done for it. `GivenUp` as in `generate`."""
    ctx: Any = gates.context()
    nothing = Task(id="", site=site, picture=None, description="", good="", label=label)
    _until(lambda: _not_ready(ctx, site), nothing, part, instead)


def generate(wanted: Task, use: Callable[[str], T], *, part: str = "", instead: str | None = None) -> tuple[T, Outcome]:
    """A model for `wanted`, and what the agent says about it.

    `use` turns the id of the library's model into what the step needs. When it raises Problem, ValueError or KeyError, the model
    does not count and another one is made. `instead` names the other way the person can choose in a question; then `GivenUp` is raised.
    """
    ctx: Any = gates.context()
    return _until(lambda: _model(ctx, wanted, use), wanted, part, instead)
