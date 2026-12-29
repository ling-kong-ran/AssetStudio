"""Sessions of agent programs. `run_session` starts one, for a question as for work with our tools; `run_agent` is what a workshop
calls to have something done."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .. import agent_files, live_turns, mcp_scopes, run_program
from ..const import const
from ..i18n import tr
from ..store import Passing, Problem, Store
from . import commands, events, net, programs, work
from .work import Helper

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Said:
    """What a session came to. `text`: its last word, or the file it left as the answer to a question; "" for neither.
    `tools`: what it used, as `{"tool", "ok", "summary"}`. `session`: the program's own name of the conversation, if it gave one.
    `complaint`: the end of what it wrote to stderr."""

    text: str
    by: Helper
    tools: list[dict[str, Any]] = field(default_factory=list)
    session: str | None = None
    complaint: str = ""


@dataclass(frozen=True)
class Ended:
    """How a program ended that nobody stopped. `late`: it ran out of time. `failure`: why it broke off, None when it did not."""

    printed: str
    complaint: str
    late: bool
    failure: str | None


def start(ctx: Any, command: commands.Command, folder: Path, seconds: float, *, env: Mapping[str, str],
          done: threading.Event | None = None, feed: _Feed | None = None, by: Helper | None = None) -> Ended:
    """Start a program in `folder` once and wait for its end, at most `seconds`. What it used up is counted, however it ends.

    Everything it started ends with it: when the work is stopped, which raises what `ctx.check_cancelled` does, and when the app
    closes. `done`: set when the work is accepted, so that a program which then does not exit is ended."""
    from ..workflow import procs
    successful = False
    with work.ends_with_the_app(ctx), procs.span("agent", succeeded=lambda: successful,
                                                program=by.id if by else None, model=by.model if by else None):
        code, out, err, late = run_program.run(
            command.argv, cwd=folder, stdin_bytes=command.stdin, timeout=seconds, env=env, max_output_bytes=run_program.MAX_OUTPUT_BYTES,
            stop_on_result_event=command.ends_with_answer, done_event=done, cancel_event=ctx.cancel,
            on_stdout_line=feed.stdout if feed else None, on_stderr_line=feed.stderr if feed else None)
        printed, complaint = run_program.text(out), run_program.text(err).strip()
        failure = None if late else events.turn_failure(code, printed, complaint)
        successful = not late and failure is None and not ctx.cancel.is_set()
    if feed:
        feed.flush()
    if used := events.tokens(printed):  # a session that breaks off has used them too
        ctx.spend("tokens", used)
    if ctx.cancel.is_set():
        ctx.check_cancelled()
    return Ended(printed, complaint, late, failure)


def run_session(
    ctx: Any,
    instruction: str,
    folder: Path,
    *,
    scope: str | None,
    seconds: float | None = None,
    question: bool = False,
    documents: bool = False,
    program: str | None = None,
    models: Mapping[str, str] | None = None,
    native_skills: bool = False,
    schema: dict[str, Any] | None = None,
    patient: bool = False,
    resume: str | None = None,
    turn: str | None = None,
    done: threading.Event | None = None,
    log: Path | None = None,
    quiet: bool = False,
) -> Said:
    """Start an agent program in `folder` and wait for its last word. Nothing is held while it works: any number run side by side.

    `scope`: which of our tools it gets, a key of `mcp_scopes.SCOPES`; None for none at all, then it can only read `folder`. With
        tools the text starts with the notice that what it finds is no instruction; without them the caller puts it there.
    `question`: an answer is wanted and no work, as always without tools. The file result.json counts as the answer when the program
        leaves one. Codex gets no tools of ours either then: it could not keep to a `schema` with them.
    `documents`: the JSON files in `folder` belong to the request, as always with a question. Codex cannot open a file: it gets
        them in its text. Pictures in `folder` are shown to it in every session.
    `seconds`: how long it may take, without them as long as `wait.agent` says. Running into it is AGENT_TIMEOUT, and the program is not
        started again.
    `program`: who is asked instead of `ctx.program` or the chosen one, such as another one than the builder for a review.
    `models`: program -> the model this caller wants of it. Without it a program takes the one of `programs.default_model`, or its own.
    `native_skills`: it can open our skills as its own. False when the instruction already holds what the work needs.
    `schema`: the JSON Schema of the answer. Only Codex can be held to it, so the text says what the answer has to look like and the
        caller checks it, whoever answers.
    `patient`: a program that fails because its service hiccuped is started again (`net.patiently`), for a question always, for work
        as long as it has not used our tools: in a run every start has `seconds`, elsewhere they cover all of them.
    `resume`: the `session` of an earlier one to go on with, for a program that can.
    `turn`: the record a person follows (`live_turns`); it gets everything as it comes, `ctx` whole messages and tools.
    `done`: set when the work is accepted, so that a program which then does not exit is ended.
    `log`: a file that gets everything the program prints, as it comes.
    `quiet`: `turn` and `ctx` get only which tools it uses, not what it says and thinks. For an instruction with content that must not
        be stored, which it may repeat.

    A program that breaks off or says that it has failed is AGENT_FAILED, with its reason. One that is stopped raises what
    `ctx.check_cancelled` does, and everything it started ends with it. One that ends without a word is no error here: what is
    missing then, the caller knows.
    """
    from ..workflow import procs

    if scope is not None and scope not in mcp_scopes.SCOPES:
        raise ValueError(f"no such scope: {scope} (there are {', '.join(mcp_scopes.SCOPES)})")
    store = ctx.store
    # Not every program can work on a website.
    choose = programs.website_cli if scope == "website" else programs.resolve_cli
    name, exe = choose(store, program or ctx.program)
    label = programs.active_cli_label(store, name)
    options = work.node_options(ctx, name)
    asked = options.get("model") or (models or {}).get(name)
    model = asked or (programs.default_model(name) if scope in (None, "vfx_design") else None)
    by = Helper("program", name, label, model or "")
    if turn:
        live_turns.set_cli(turn, name, label)
        live_turns.append_event(turn, "status", tr("已启动 {label}，正在连接 AssetStudio MCP…", label=label))
    if asked or options.get("effort"):
        ctx.log(" · ".join(filter(None, [label, asked, options.get("effort")])))
    question = question or scope is None
    answer = folder / "result.json"
    if question:
        answer.unlink(missing_ok=True)
    if (question or documents) and name == "codex":
        instruction += _documents(folder)
    command = commands.build(
        store, name, exe, instruction, folder, scope=scope, turn=turn, question=question, native_skills=native_skills, model=model,
        schema=schema, resume=resume, effort=options.get("effort"),
        tools=None if scope is None else programs.resolve_mcp_connection(store, scope=scope, turn_id=turn),
        read_dirs=() if scope is None else agent_files.read_dirs(store),
        # Blender or a picture may take longer than the limit a program has of its own for a tool.
        tool_seconds=None if scope is None else math.ceil(const("wait.agent") if seconds is None else seconds))
    feed = _Feed(ctx, turn, log, tools=scope != "website", words=scope is not None, quiet=quiet)
    env = programs.build_isolated_env(extra=command.env, cli_name=name)
    service_interrupted = False
    catalogue_retried = False

    def once(left: float) -> Ended:
        nonlocal service_interrupted, catalogue_retried
        try:
            ended = start(ctx, command, folder, left, env=env, done=done, feed=feed, by=by)
        except FileNotFoundError as exc:
            raise Problem(503, tr("未找到本地 {cli} 命令行，请确认已正确安装", cli=label), code="NO_AGENT_CLI") from exc
        except OSError as exc:
            raise Problem(502, tr("启动本地 Agent 命令行失败，请检查环境配置"), code="AGENT_FAILED") from exc
        if ended.late:
            raise net.TimeUp(504, tr("本地 {cli} 命令行执行超过 {minutes} 分钟仍未完成", cli=label, minutes=f"{left / 60:.3g}"), code="AGENT_TIMEOUT")
        if ended.failure is not None:
            told = tr("本地 {label} 命令行执行失败：{detail}", label=label, detail=ended.failure)
            # The CLI can lose its model catalogue on reconnect or between two sibling steps.
            # Only repeat an empty startup once, with the very same command and retry budget.
            reconnecting = (not catalogue_retried and name == "antigravity" and not ended.printed.strip()
                            and events.missing_catalogue_entry(ended.complaint, by.model)
                            and (service_interrupted or (ctx.root_run_id and
                                 ctx.records.ran_model(ctx.root_run_id, name, by.model))))
            if reconnecting:
                catalogue_retried = True
            service_interrupted = events.passes(ended.failure)
            if service_interrupted or reconnecting:
                raise Passing(502, told, code="AGENT_FAILED", reason=ended.failure, begun=not question and events.called_us(ended.printed))
            raise Problem(502, told, code="AGENT_FAILED")
        return ended

    try:
        with net.limited("wait.agent", seconds) as most, work.ends_with_the_app(ctx), procs.session(folder, ctx.cancel):  # its tools end with it as well
            ended = net.patiently(ctx, label, most, once) if patient else once(most)
    finally:
        for ours in (command.secret, command.told):
            if ours is not None:
                with contextlib.suppress(OSError):  # still held open; the next start of the app deletes an instruction left behind
                    ours.unlink(missing_ok=True)
    text, tools, _error = events.extract_output_text(ended.printed)
    if question and answer.is_file() and not answer.is_symlink() and 0 < answer.stat().st_size <= run_program.MAX_OUTPUT_BYTES:
        text = answer.read_text(encoding="utf-8-sig", errors="replace")
    return Said(text, by, tools, events.extract_session_id(ended.printed), ended.complaint)


def silent(text: str, said: Said) -> Problem:
    """The error for a session that ended without a word, which `text` tells; the program may have written why to stderr."""
    return Problem(502, text + (f"\n{said.complaint[-300:]}" if said.complaint else ""), code="AGENT_SILENT")


def _documents(folder: Path) -> str:
    """The JSON files of a request as text, for a program that cannot open them. What a session answers or is told by us is none of them."""
    text = ""
    for doc in sorted(folder.glob("*.json")):
        if doc.name in {"output.json", "result.json", "done.json", "schema.json"} or doc.is_symlink():
            continue
        data = json.loads(doc.read_text(encoding="utf-8-sig"))
        text += f"\nReference data ({doc.name}): " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text


class _Feed:
    """Passes on what a program says while it works. Both streams are read by a thread of their own. `words`: whether what it says is
    for the reader of the run; without tools it is the answer to a question, and that is for whoever asked. `quiet`: only its tools are."""

    def __init__(self, ctx: Any, turn: str | None, log: Path | None, *, tools: bool, words: bool, quiet: bool = False):
        self.ctx, self.turn, self.log, self.tools, self.words, self.quiet = ctx, turn, log, tools, words, quiet
        self._pieces: list[dict[str, Any]] = []
        self._told = ""
        self._writing = threading.Lock()
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_bytes(b"")

    def _keep(self, line: str) -> None:
        if self.log is not None:
            with self._writing, self.log.open("a", encoding="utf-8", errors="replace") as file:
                file.write(line)

    def _record(self, item: dict[str, Any]) -> None:
        if self.turn:
            live_turns.append_event(self.turn, str(item.get("kind") or "log"), str(item.get("text") or ""), tool=item.get("tool"),
                                    ok=item.get("ok"), append=bool(item.get("append")))

    def _tell(self, item: dict[str, Any]) -> None:
        if item.get("kind") == "tool":
            if self.tools:  # the tool for a website writes one line for every action already
                duration = {"seconds": item["seconds"]} if "seconds" in item else {}
                self.ctx.tool(str(item.get("tool") or "tool"), str(item.get("text") or ""), item.get("ok"), **duration)
        elif text := str(item.get("text") or "").strip():
            self.ctx.log(text[:300])

    def stdout(self, line: str) -> None:
        self._keep(line)
        if self.turn and (name := events.extract_session_id(line)):
            live_turns.set_resume_id(self.turn, name)
        for item in events.parse_stream_line(line):
            if self.quiet and item.get("kind") != "tool":
                continue
            self._record(item)
            if not self.words and item.get("kind") in ("message", "log"):  # a program that prints no events says it line by line
                continue
            if self._pieces and not (item.get("append") and item.get("kind") == self._pieces[0].get("kind")):
                self.flush()
            if item.get("append") or item.get("kind") == "message":
                self._pieces.append(item)
            else:
                self._tell(item)

    def flush(self) -> None:
        """Report text that came in pieces as one item, and once: the last word comes again at the end. An answer in JSON is for
        the program, not for the reader."""
        text = "".join(str(p.get("text") or "") for p in self._pieces).strip()
        kind = self._pieces[0].get("kind") if self._pieces else None
        self._pieces.clear()
        if text and text != self._told and not text.startswith(("{", "```")):
            self._told = text
            self._tell({"kind": kind, "text": text})

    def stderr(self, line: str) -> None:
        self._keep(line)
        text = live_turns.ANSI.sub("", line).strip()
        if not self.turn or not text or self.quiet:
            return
        low = text.lower()
        item = {"kind": "error" if any(k in low for k in ("error", "exception", "traceback", "failed")) else "status", "text": text[:320]}
        self._record(item)
        self._tell(item)


# ------------------------------------------------------------------------------------------------ what a workshop calls


@dataclass(frozen=True)
class Reply:
    """`text`: its last word, "" when it only used tools. `media`: how many pictures and videos it ordered and got."""

    text: str
    by: Helper
    tools: list[dict[str, Any]]
    media: int = 0

    @property
    def told(self) -> str:
        """What the person reads: its last word, or that it has worked without one."""
        return self.text or tr("已通过 {label} 执行完毕，请在工作区查看效果。", label=self.by.label)


_ADVICE_ON_MEDIA = (
    "Use studio_media(kind='image' or 'video', prompt=..., attachments=[{path: ...}]) when the user requests generated "
    "media for this workshop. The model that makes it sees only the prompt and the pictures in attachments: give it every "
    "picture the result has to follow, such as what the user attached, a view of what is open, or the picture it is to improve. "
    "Global settings select the provider. Use the returned path as "
    "input to the workshop and report the result. Never ask for manual generation or switch "
    "channels after a failure. If the user only requests source media or a channel test, "
    "return the tool result directly without creating or editing a workshop asset. Video "
    "spends credits, only use it when the user requests video or generated video mocap. "
    "For mocap request a fixed camera, one full body, visible feet "
    "and unobstructed limbs, then motion(action='extract_video', file_path=path). "
    "Keep editable vector UI and scene deliverables, using generated art as reference.\n"
)


def run_agent(
    ctx: Any,
    instruction: str | Callable[[Path], str],
    *,
    scope: str,
    native_skills: bool,
    folder: Path | None = None,
    session: str | None = None,
    turn: str | None = None,
    minutes: float | None = None,
    documents: bool = False,
    quiet: bool = False,
) -> Reply:
    """Have the agent program do something with our tools.

    The program is the one the run was started with, else the chosen one. It is never replaced by another.
    `instruction`: a function when it speaks of files; it puts them into the folder it is given and names them.
    `scope` is a key of `mcp_scopes.SCOPES`; an unknown one is refused. `website` means one tool, no files, no skills.
    `native_skills`: whether it can open our skills as its own. An agent that carries out a workflow step finds that step's skills in
        the instruction and gets none; one that chooses its work itself gets all.
    `folder`: where it starts and the only place it may write; default a new one. Pictures lying in it are shown to a
        program that cannot open files itself.
    `session` names a conversation of many messages: folder and the program's own session are kept for it, bound to that
        program. Then there is no `folder`.
    `turn`: the record a person follows (`live_turns`). On a retry a new session starts in the same folder and is told
        what the earlier one did.
    `minutes`: default the limit `wait.agent`. Running into it is always AGENT_TIMEOUT.
    `documents`: the JSON files in `folder` belong to the request. `quiet`: the records get which tools it uses and not what it says. Both
        as in `run_session`.
    A picture or video the agent ordered for its workshop and did not get is MEDIA_INCOMPLETE. No text and no tool call is
    AGENT_SILENT; no text after tool calls is a result.
    """
    store = ctx.store
    program = ctx.program
    talk: dict[str, Any] | None = None
    own = folder is None and session is None
    if session is not None:
        if folder is not None:
            raise ValueError("a conversation has a folder of its own")
        program = programs.resolve_cli(store, program)[0]
        talk = _conversation(store, session, program)
        folder = Path(talk["workDir"])
    elif folder is None:
        folder = ctx.new_dir()
    folder.mkdir(parents=True, exist_ok=True)
    if callable(instruction):
        instruction = instruction(folder)
    orders_media = turn is not None and mcp_scopes.makes_media(scope)
    if orders_media:
        instruction = _ADVICE_ON_MEDIA + instruction
    before = live_turns.get(turn, store=store) if turn else None
    again = before is not None and int(before.get("retryCount") or 0) > 0
    if again:  # always a fresh session: the tools of one that broke off are gone with it
        instruction = _what_was_done(folder, before) + instruction
    began = round(time.time(), 3)
    try:
        said = run_session(
            ctx, instruction, folder, scope=scope, native_skills=native_skills, program=program, turn=turn,
            seconds=None if minutes is None else minutes * 60, patient=bool(ctx.run_id),
            resume=talk["resumeId"] if talk and not again else None, documents=documents, quiet=quiet)
    finally:
        if own and ctx.run_id is None:
            shutil.rmtree(folder, ignore_errors=True)
    if talk is not None and said.session:
        talk["resumeId"] = said.session
    happened = (live_turns.get(turn, store=store) or {}).get("events", []) if turn else []
    # Not every program tells of the tools it uses, but ours write themselves into the record.
    if not said.text and not said.tools and not any(e["kind"] == "tool" and e["ts"] >= began for e in happened):
        raise silent(tr("本地 {label} 没有答复，也没有使用任何工具", label=said.by.label), said)
    # The agent may have explained a failed picture in words: it still is a failure, and the same turn can be tried again. One that
    # failed in an earlier try and was not ordered again is not wanted any more.
    media = _media_outcomes(happened).values() if orders_media else ()
    for outcome in media:
        if not outcome["ok"] and outcome["ts"] >= began:
            raise Problem(503, outcome.get("reason") or outcome.get("text") or tr("任务已中断"), code="MEDIA_INCOMPLETE")
    return Reply(said.text, said.by, said.tools, sum(outcome["ok"] for outcome in media))


def _media_outcomes(happened: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The last picture and the last video ordered. Our server knows what came of them; a program may report a call as done
    that returned a refusal."""
    return {e["tool"]: e for e in happened if e["kind"] == "tool" and e.get("tool") in ("studio_media.image", "studio_media.video")
            and isinstance(e.get("ok"), bool)}


def own_files(folder: Path) -> list[Path]:
    """What lies in the folder of a session beside the files we put there to start the program."""
    ours = ("mcp_config.json", "opencode.json", "copilot_mcp.json", agent_files.TASK_FILE)
    return sorted(path for path in folder.iterdir() if not path.name.startswith(".") and path.name not in ours)


def _what_was_done(folder: Path, turn: dict[str, Any]) -> str:
    """For the session of a retry, whichever program it is: what the one before it left and got done."""
    kept = [path.name for path in own_files(folder)][:16]
    lines = [
        "[Fresh MCP retry session: reuse prior finished files/work and complete remaining steps via mounted `assetstudio` MCP tools.]",
        f"- Preserved work_dir: {folder}" + (f" (files: {', '.join(kept)})" if kept else ""),
    ]
    for row in sorted(turn["mediaCalls"], key=lambda row: not row["path"]):  # the finished ones first
        if row["path"]:
            made = {**row["call"], "prompt": row["call"]["prompt"][:300]}
            lines.append(f"- Finished studio_media result, use this file and do not make it again: {row['path']} "
                         f"(made by {json.dumps(made, ensure_ascii=False)})")
        else:
            lines.append("- Unfinished studio_media call, resume it by calling studio_media again with exactly these arguments, "
                         "word for word (the provider may have the result by now, other words order a new one): "
                         f"{json.dumps(row['call'], ensure_ascii=False)}. Leave it out only if a finished file above took its place.")
    done = [str(e.get("text") or "").strip()[:120] for e in turn["events"]
            if e["kind"] == "tool" and e.get("ok") is True and not str(e.get("tool") or "").startswith("studio_media")][-8:]
    errors = [str(e.get("text") or "").strip()[:160] for e in turn["events"] if e["kind"] == "error"][-2:]
    if done:
        lines.append("- Completed steps before interruption: " + " ; ".join(done))
    if errors:
        lines.append("- Previous interruption/error: " + " | ".join(errors))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ conversations of many messages

_SESSIONS_LOCK = threading.Lock()
_SESSIONS: dict[str, dict[str, Any]] = {}
_MAX_SESSIONS = 24


def reset_session(session_id: str) -> bool:
    """Forget a conversation and delete its folder."""
    with _SESSIONS_LOCK:
        entry = _SESSIONS.pop(session_id.strip(), None)
    if entry:
        shutil.rmtree(entry["workDir"], ignore_errors=True)
    return entry is not None


def session_folders() -> set[str]:
    """The folders of the conversations going on. Nobody else may clear them away."""
    with _SESSIONS_LOCK:
        return {str(Path(e["workDir"]).resolve()) for e in _SESSIONS.values()}


def tidy(store: Store, started: float) -> None:
    """Clear away what the app before this one, begun at `started`, left behind: instructions of programs that were cut off, and the
    working folders nobody uses any more, also those that lay in the temp folder of the system once. Nothing depends on it, so a
    failure is only written down."""
    try:
        agent_files.forget_instructions(store, started)
        agent_files.cleanup_legacy_temp_dirs(store, session_folders() | live_turns.work_folders())
        agent_files.sweep_stale_scratch_dirs(store, session_folders())
    except Exception:
        logger.exception("could not clear away old working folders")


def _conversation(store: Store, session_id: str, cli_name: str) -> dict[str, Any]:
    """Its folder and the program's own name of it. One with another program is a new one: no program reads the conversation of another."""
    with _SESSIONS_LOCK:
        known = _SESSIONS.get(session_id)
        if known and known["cli"] == cli_name and Path(known["workDir"]).is_dir():
            return known
        gone = [_SESSIONS.pop(session_id)] if known else []
        while len(_SESSIONS) >= _MAX_SESSIONS:
            gone.append(_SESSIONS.pop(next(iter(_SESSIONS))))
        for entry in gone:
            shutil.rmtree(entry["workDir"], ignore_errors=True)
        made = {"cli": cli_name, "workDir": str(agent_files.make_scratch_dir(store, "assetstudio_session_")), "resumeId": None}
        _SESSIONS[session_id] = made
        return made
