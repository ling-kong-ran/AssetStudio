"""A 3D model from a website (provider_login.SITES), for any step that needs one.

An agent program works on the page like a person would (website_task.py). `generate` starts its sessions until there is a model, and
asks the person when the agent cannot go on. What the sessions did, what they ended with and which model belongs to which
task is recorded by website_task alone; a step only remembers the questions it has asked.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import time
from typing import Any, Callable, TypeVar

from .. import agent_cli, agent_skills, provider_login, website_task
from ..i18n import current_locale, tr
from ..store import Problem
from ..website_task import Outcome, Task
from . import gates
from .model3d import agent_step
from .types import Cancelled, InterruptOption, ResumeDecision

SKILL = "provider-browser-3d"
# So many sessions run one after the other without a result before the person is asked.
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


def task_id(run_id: str, part: str, attempt: int | str, tries: int) -> str:
    """The id of a task: the same for the same run, part, attempt and try, and another one otherwise. It names the uploaded
    picture on the site too, so it is short and holds only letters, digits, "_" and "-", whatever the part is called."""
    whose = hashlib.sha256(f"{run_id}\n{part}\n{attempt}".encode()).hexdigest()[:20]
    return f"model_{whose}_{tries}"


def _name(site: str) -> str:
    return provider_login.SITES[site]["label"]


def hindrance(store: Any, cli: str | None = None) -> str | None:
    """What keeps an agent from working on any of the websites now; None when nothing does. `cli`: the program the run is set to."""
    if not store.provider_worker()["online"]:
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
    if why := hindrance(ctx.store, agent_step.run_input(ctx).get("cli")):
        return _Question("not_ready", why)
    if wall := _wall(ctx, site):
        return _Question(wall.what, wall.reason)
    # A remembered "not signed in" is looked at again: the person may have signed in since.
    out = provider_login.known(ctx.store, site)[0] is False
    if provider_login.check(ctx.store, site, fresh=out, cancel=ctx.cancel) is False:
        return _Question("sign_in", tr("没有登录 {provider}", provider=_name(site)))
    ctx.check_cancelled()
    return None


def _session(ctx: Any, task: Task) -> Outcome:
    """One start of the agent program for the task, on the page of the site."""
    work_dir = ctx.new_dir()
    session = website_task.begin(ctx.store, task, work_dir, ctx.cancel, ctx.log)
    if session is None:
        raise Cancelled()
    ctx.log(tr("Agent 开始在 {site} 上操作", site=_name(task.site)))
    why = ""
    events = agent_step._event_sink(ctx)
    try:
        # The session that had the page before may have met something while this one waited.
        if wall := _wall(ctx, task.site):
            session.outcome = Outcome("needs_person", what=wall.what, reason=wall.reason)
        else:
            skill = agent_skills.files_in_effect(ctx.store, SKILL)["SKILL.md"].decode("utf-8")
            agent_step.run_cli(
                INSTRUCTION.format(language=current_locale()) + "\n\n" + agent_skills.parse_frontmatter(skill)[1],
                work_dir, cli=None, scope="website", timeout=website_task.SESSION_S, cancel=ctx.cancel,
                # website_task writes one line for every action already.
                on_event=lambda item: None if item.get("kind") == "tool" else events(item),
            )
    except Cancelled:
        ctx.log(tr("已停止。{site} 上已经开始的生成会接着做完，可以在网站上找到", site=_name(task.site)))
        raise
    except Problem as exc:
        why = str(exc)  # what the session reached before that still counts
    finally:
        outcome = website_task.close(session)
    return dataclasses.replace(outcome, reason=why) if outcome.kind == "broke_off" and why else outcome


def _model(ctx: Any, wanted: Task, use: Callable[[str], T]) -> tuple[T, Outcome] | _Question:
    """Sessions until there is a model that `use` accepts, or something the person has to know."""
    site, task = _name(wanted.site), wanted
    # There is one when this step runs again after a crash, and when the person downloaded it.
    outcome = website_task.delivered(ctx.store, task)
    for started in itertools.count():
        if outcome and outcome.kind == "model":
            try:
                return use(str(outcome.asset_id)), outcome
            except (Problem, ValueError, KeyError) as exc:
                last = _Question("unusable", str(exc)[:300])
            ctx.log(tr("从 {site} 下载的模型不能用：{why}", site=site, why=last.why))
            task = dataclasses.replace(
                wanted, good=f"{wanted.good}\nThe model made before could not be used, make another: {last.why}".strip())
        elif outcome and outcome.kind == "broke_off":
            last = _Question("broke_off", outcome.reason or tr("Agent 停了下来，没有说明原因"))
            ctx.log(tr("在 {site} 上的操作没有做完：{why}", site=site, why=last.why))
        elif outcome:
            return _Question(outcome.what if outcome.kind == "needs_person" else "failed", outcome.reason)
        if started == SESSIONS:
            return last
        if stop := _not_ready(ctx, wanted.site):
            return stop
        outcome = _session(ctx, task)
    raise AssertionError("unreachable")


def _ask(ctx: Any, site: str, label: str, part: str, question: _Question, instead: str | None) -> ResumeDecision:
    name, about = _name(site), question.about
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
    lines = [tr("{label}：{why}", label=label, why=question.why)]
    if about in ("sign_in", "human_check", "payment", "other"):
        lines.append(tr("请打开 {site} 的窗口处理，然后点「{button}」。", site=name, button=button))
    if about in ("payment", "other", "failed", "broke_off", "unusable"):
        lines.append(tr("也可以自己在 {site} 的窗口里做好并下载一个 GLB，再点「{button}」，就用你下载的这个。", site=name, button=button))
    return gates.ask_person({
        "kind": "manual_action", "personOnly": True, "title": title, "summary": "\n".join(lines), "items": [], "assetId": None,
        "options": [
            {"action": "approve", "label": button, "style": "primary"},
            *([{"action": "fallback", "label": instead, "style": "secondary"}] if instead else []),
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        # The interface offers to open the site, which is no help while the agent cannot work on any.
        "data": {"componentId": part, **({"provider": site} if about != "not_ready" else {})},
    })


def _dealt_with(ctx: Any, wanted: Task, question: _Question) -> None:
    """The person says that they did their part. One model that arrived since the question is what they made themselves."""
    website_task.clear_wall(ctx.store, wanted.site)
    made = website_task.filed(ctx.store, wanted, since=question.at) if wanted.id else []
    if len(made) == 1:
        website_task.deliver(ctx.store, wanted, made[0], tr("你自己在网站上做的模型"))


def _until(work: Callable[[], T | _Question], wanted: Task, part: str, instead: str | None) -> T:
    """The result of `work`. Whenever it has a question instead, the person is asked and `work` runs again."""
    ctx: Any = gates.context()
    for number in itertools.count():
        key = f"website:{gates.task_id()}:{number}"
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
        if _ask(ctx, wanted.site, wanted.label, part, question, instead)["action"] == "fallback":
            raise GivenUp(question.why)
        if not ctx.marked(f"{key}:answered"):  # once: the step runs from its start again after every later question
            _dealt_with(ctx, wanted, question)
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
