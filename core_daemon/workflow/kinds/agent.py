"""A session of the agent program with the tools of a workshop. What has to exist at its end is declared.

The session works in a folder that goes with the step. The files it is handed lie there, the skills stand in its instruction. Its last word
is the declared result, in which a file is named by its path or, a model, by its id in the library; one that cannot be used goes back to it
with the reason. When a session breaks off, what it has made so far is kept for the next try.

When the step runs again it is a new session that gets the last result (`Step.last`) as files."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from ... import agent_files, ai, live_turns, turn_work
from ...i18n import tr
from ...mcp_scopes import SCOPES
from ...store import Problem
from .. import gates
from ..files import ENDINGS
from ..package import made, types as t
from ..types import Cancelled
from .base import Declares, Fixed, Packs, Setting, Step, StepKind, Worked, Written

# Neither all tools at once nor the pages of strangers.
WORKSHOPS = tuple(scope for scope in SCOPES if scope not in ("all", "website"))
BEFORE = "previous"  # the last result: this with .json, and a folder with its files


def _rules(written: Written) -> None:
    if not any(one.format and one.format != "color" for one in written.type("makes").inside()):
        written.fault("makes", "names at least one file or asset that has to exist at the end")
    made.no_effect(written, "makes")


def _run(step: Step) -> Any:
    ctx, store = step.ctx, step.ctx.store
    # It belongs to this execution of the step: going on after a stop or a crash goes on with it, and one that finished does not run twice.
    turn = "turn_" + hashlib.sha256(f"{ctx.run_id}:{gates.task_id()}".encode()).hexdigest()[:12]
    known = live_turns.get(turn, store=store)
    if known and known["status"] == "completed":
        return known["result"]["made"]
    if known:
        live_turns.reopen(store, turn, cancel_event=ctx.cancel)
    else:
        by = ai.who(ctx).need("agent")
        live_turns.create(
            tr("工作流步骤：{name}", name=step.id), store=store, scope=step.settings["scope"], cli=by.id, label=by.label, meta={"runId": ctx.root_run_id},
            retry_spec={"kind": "workflow", "runId": ctx.root_run_id, "cli": by.id}, allocate_work_dir=True, turn_id=turn, cancel_event=ctx.cancel)
    try:
        return live_turns.carry_out(turn, ctx.cancel, lambda: {"reply": "", "made": _worked(step, turn)})["made"]
    except Problem as exc:
        if ctx.cancel.is_set() or exc.code == "TURN_CANCELLED":
            raise Cancelled() from exc
        raise


def _worked(step: Step, turn: str) -> Any:
    ctx, store = step.ctx, step.ctx.store
    folder = step.folder / "session" / "work"
    unfinished = agent_files.turn_folder(store, turn) / "work"  # what an earlier try has left
    folder.mkdir(parents=True)
    _move(unfinished, folder)
    handed = _hand_over(step, folder)

    def check(said: Any) -> Any:
        try:
            return made.taken_over(said, step.result, step, folder, elsewhere=lambda raw, form: _made_by_tools(step, folder, raw, form))
        except Problem as exc:
            if exc.code != made.UNLIKE:
                raise
            raise ai.Unusable(exc.extra["reason"], str(exc)) from None

    try:
        # What it says is not stored: it may repeat its instruction, and that is content of the package.
        result = ai.produce(ctx, "\n\n".join(filter(None, (*_skills(step), step.settings["instruction"], _told(handed)))), check,
                            schema=t.schema(made.as_paths(step.result)), scope=step.settings["scope"], folder=folder, turn=turn,
                            minutes=step.settings["minutes"], background=_CONTRACT.format(files=_files_of(step.result)), quiet=True).value
    except BaseException:
        for name in (*handed, BEFORE):  # they are handed over again
            agent_files.remove_work_dir(folder / name) if (folder / name).is_dir() else (folder / name).unlink(missing_ok=True)
        unfinished.mkdir(parents=True, exist_ok=True)
        _move(folder, unfinished)
        raise
    made.came_from(ctx, *turn_work.of(store, turn, "asset"))
    return result


_CONTRACT = """You carry out one step of a workflow with the tools of this workshop. Nobody answers questions. Work in the current folder. At the end you
say what you made, among it:
{files}
Name a file by its path in the current folder, or by the path a tool gave you. A model that a tool put into the library can be named by its asset id instead."""


def _files_of(kind: t.Type, place: str = "") -> str:
    """Every place of the result that holds a file or an asset, and what it has to be."""
    if kind.format in (*t.FILES, *t.ASSETS):
        endings = ENDINGS.get(kind.format, ())
        return f"- {place}: {t.called(kind)}" + (f", a file that ends in {t.listed(endings)}" if endings else ", by its id" if kind.format in t.ASSETS else "")
    inside = [*((f"{place}.{name}".lstrip("."), one) for name, one in kind.properties.items()), *([(f"{place}[]", kind.items)] if kind.items else [])]
    return "\n".join(filter(None, (_files_of(one, where) for where, one in inside)))


# ---------------------------------------------------------------- what it is handed

def _hand_over(step: Step, folder: Path) -> dict[str, str]:
    """The files of the step in the folder of the session: name -> what it is."""
    handed: dict[str, str] = {}
    for name, one in made.numbered(step.settings["files"], step.type("files")).items():
        if one.form in t.ASSETS:
            there = folder / f"{name}.glb"
            there.write_bytes(made.library_file(step.ctx, one.value))
            handed[there.name] = f"{t.called(t.file(one.form))}, its id is {one.value}"
            continue
        path = step.file(one.value)
        there = folder / f"{name}{path.suffix.lower()}"
        shutil.copytree(path, there, dirs_exist_ok=True) if path.is_dir() else shutil.copyfile(path, there)
        handed[there.name] = "a folder" if path.is_dir() else "a file" if one.form == "packed" else t.called(t.file(one.form))
    if step.last is not None:
        _write_last(step.last, folder)
        handed[f"{BEFORE}.json"] = "what this step made the last time, before it was sent back; the files it names lie there, too"
    return handed


def _write_last(last: Any, folder: Path) -> None:
    (folder / BEFORE).mkdir(exist_ok=True)
    number = 0

    def plain(one: Any) -> Any:
        nonlocal number
        if made.is_file(one):
            number += 1
            name = f"{BEFORE}/{number}{Path(one['path']).suffix.lower()}"
            shutil.copyfile(one["path"], folder / name)
            return name
        if isinstance(one, Mapping):
            return {name: plain(inner) for name, inner in one.items()}
        return [plain(inner) for inner in one] if isinstance(one, list) else one

    (folder / f"{BEFORE}.json").write_text(json.dumps(plain(last), ensure_ascii=False, indent=1), encoding="utf-8")


def _told(handed: Mapping[str, str]) -> str:
    return "\n".join(["In the current folder lie:", *(f"- {name}: {what}" for name, what in handed.items())]) if handed else ""


def _skills(step: Step) -> list[str]:
    """Every chapter of the skills this step names. They stand in the instruction: they are for this session alone, and not every program can
    open files."""
    return [path.read_text(encoding="utf-8") for one in step.settings["skills"]
            for path in sorted(step.file(one).rglob("*.md"), key=lambda path: (path.name != "SKILL.md", path))]


# ---------------------------------------------------------------- what it made

def _made_by_tools(step: Step, folder: Path, raw: str, form: str) -> Path | None:
    """A file that lies outside of the folder of the session because one of our tools made it. An agent has no command to copy files."""
    store = step.ctx.store
    if form == "model" and raw.startswith("glb-") and not (folder / raw).exists():
        try:
            data = made.library_file(step.ctx, raw)
        except Problem as exc:
            if exc.status != 404:
                raise
            return None
        there = step.folder / "models" / f"{raw[:20]}.glb"
        there.parent.mkdir(exist_ok=True)
        there.write_bytes(data)
        return there
    path = Path(raw)
    return path if path.is_absolute() and any(path.resolve().is_relative_to(root) for root in agent_files.tool_dirs(store)) else None


def _move(source: Path, target: Path) -> None:
    for path in ai.own_files(source) if source.is_dir() else ():
        shutil.move(path, target / path.name)


AGENT = StepKind(
    name="agent", version=1, by="ai", label=lambda: tr("Agent 制作"), text=lambda: tr("Agent 用应用的工具完成一项工作"),
    settings={
        "instruction": Setting(Worked(t.TEXT, text=True)),
        "scope": Setting(Fixed(t.choice(*WORKSHOPS))),
        "makes": Setting(Declares(files=True)),
        # An asset of the library is handed over as a file, after the check whether this person may use it.
        "files": Setting(Worked(t.named(t.handed(*t.FILES, *made.IN_LIBRARY, "folder", entries=True)), named=True), default={}),
        "skills": Setting(Packs("skills"), default=()),
        # Left out, the limit in the settings of the app counts.
        "minutes": Setting(Fixed(t.Type("number", least=1, most=240)), default=None),
    },
    result=lambda written: written.type("makes"), rules=_rules, run=_run, needs=lambda written: (("agentCli",),),
)
