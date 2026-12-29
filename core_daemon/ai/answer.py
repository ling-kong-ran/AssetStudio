"""One question whose answer is JSON: put to whoever answers, checked, and sent back with the reason when it cannot be used."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Mapping, Protocol, Sequence, TypeVar

from .. import agent_files
from ..const import const
from ..i18n import tr
from ..store import Problem
from ..workflow import procs
from . import agent as sessions
from . import acp, channels, chat, net, programs, reading, work
from .commands import UNTRUSTED_CONTENT_NOTICE
from .work import Helper
from .selection import channel_for

T = TypeVar("T")


@dataclass(frozen=True)
class Answer(Generic[T]):
    """`value`: what `check` returned. `refused`: how often an answer was sent back before this one."""

    value: T
    by: Helper
    refused: int


class Repair(ValueError):
    """Raised by a `check` when only a part of the answer has to be asked for again: `instruction` asks for it instead, and `check`
    puts it into the rest, which stays here."""

    def __init__(self, reason: str, instruction: str, check: Callable[[Any], Any]):
        super().__init__(reason)
        self.instruction, self.check = instruction, check


class Patch(ValueError):
    """Raised by a `check` when only a few values have to be asked for again: `instruction` asks for them, and `put` returns the whole
    answer with them in it, or raises ValueError. The whole is checked like one the model has written, so when something else is wrong
    with it, it goes back under the first question."""

    def __init__(self, reason: str, instruction: str, put: Callable[[dict[str, Any]], dict[str, Any]]):
        super().__init__(reason)
        self.instruction, self.put = instruction, put


@dataclass(frozen=True)
class _MediaTarget:
    identity: str
    types: frozenset[str]
    by: Helper
    channel: Mapping[str, Any] | None = None
    exe: str = ""


def _target(ctx: Any, review: bool, program_only: bool) -> _MediaTarget:
    work.require_models()
    channel = None if program_only else channel_for(ctx, review)
    if channel:
        by = work.by_channel(channel)
        key = [by.kind, by.id, by.model, channel["protocol"], channel["baseUrl"]]
        return _MediaTarget(hashlib.sha256(json.dumps(key).encode()).hexdigest(), chat.channel_types(channel), by, channel)
    chosen = work.reviewing_program(ctx) if program_only and review else ctx.program
    name, exe = programs.resolve_cli(ctx.store, chosen)
    model = ctx.models.get(name) or programs.default_model(name)
    by = Helper("program", name, programs.active_cli_label(ctx.store, name), model or "")
    args = programs.PROGRAMS[name].acp
    binary = Path(exe)
    version = binary.stat().st_mtime_ns if binary.is_file() else None
    key = [by.kind, by.id, by.model, exe, args, version, work.node_options(ctx, name).get("effort")]
    kinds = chat.IMAGES | {chat.WAV, chat.MP4} if args else chat.IMAGES
    return _MediaTarget(hashlib.sha256(json.dumps(key).encode()).hexdigest(), kinds, by, exe=exe)


def media_identity(ctx: Any, *, review: bool = False, program_only: bool = False) -> str:
    """Bind a media question and its saved answer to the selected endpoint, transport and model, without storing credentials."""
    return _target(ctx, review, program_only).identity


def media_types(ctx: Any, *, review: bool = False, program_only: bool = False) -> frozenset[str]:
    """Media the selected question transport can encode. Not proof of delivery or model support.

    The session checks capabilities again before sending and propagates refusals. Never choose
    another program for media simply because the first one cannot accept it. `program_only` keeps
    an agent's review on its original program even when a dialogue channel is configured.
    """
    return _target(ctx, review, program_only).types


def ask(
    ctx: Any,
    instruction: str,
    check: Callable[[Any], T],
    *,
    files: Mapping[str, Path | bytes] = {},
    schema: dict[str, Any] | None = None,
    review: bool = False,
    media: bool = False,
    identity: str | None = None,
    program_only: bool = False,
    agent: bool = False,
    tool_session: tuple[str, Any] | None = None,
    background: str = "",
    seconds: float | None = None,
) -> Answer[T]:
    """One JSON object as the answer, from whatever the person chose: the dialogue channel, or the agent program without one.

    `check` returns the value to use or raises ValueError(reason). The reason goes back to the model, at most twice; then it is the
    end of ANSWER_REFUSED. `reading.Unusable` has another reason for the person, `Repair` and `Patch` send back only a part of the answer.
    `files` are pictures, recognised by their content and announced by name. `media` also permits WAV and MP4
        through a question transport that accepts them. Pass the previously checked `media_identity` as `identity`
        to reject a changed selection. `program_only` keeps the selection of an agent task without enabling its tools.
    `schema`: the JSON Schema of the answer; it is told to the model, `check` still has to look.
    `review`: judges pictures. Asks the vision channel; a program that reviews in a run is another one than the builder when the
        person named none.
    `agent`: the agent program answers even when a channel is set up, with the tools of the 3D workshop, the model the run was started
        with and, before everything else, the skills the step declares.
    `tool_session`: bind an operation and its owner to this agent's question folder only.
    `background`: what the model has to know. It stands before every question, also before the one of a `Repair` or `Patch`.
    `seconds` per answer, without them those of `wait.answer`. Outside a run they cover the answers sent back too; when they are used up, an answer that was refused is what
        it ends with.
    """
    work.require_models()
    if media and agent:
        raise ValueError("media questions cannot run tools")
    if tool_session is not None and not agent:
        raise ValueError("a tool session requires an agent question")
    if (identity is not None or program_only) and not media:
        raise ValueError("identity and program_only require a media question")
    if media:
        target = _target(ctx, review, program_only)
        if identity is not None and target.identity != identity:
            raise Problem(409, tr("媒体评审通道或模型已更改，请重新确认后再试。"), code="MEDIA_CHANGED")
        supplied = chat.contents(files.items())
        kinds = {chat.media_type(name, data, media=True) for name, data in supplied}
        for kind in sorted(kinds):
            if kind not in target.types:
                raise chat.unsupported(kind)
        if target.channel is not None:
            asked: Asked = Channel(ctx, target.channel, supplied, seconds, media=bool(kinds - chat.IMAGES))
        elif kinds <= chat.IMAGES:
            asked = Program(ctx, dict(supplied), seconds, program=target.by.id, models=ctx.models)
        else:
            asked = MediaQuestion(ctx, target, supplied, seconds)
    elif not agent and (channel := channel_for(ctx, review)):
        asked = Channel(ctx, channel, chat.contents(files.items()), seconds)
    else:
        asked = Program(ctx, files, seconds, program=work.reviewing_program(ctx) if review else None, tools=agent,
                        models=ctx.models if agent else None)
    before = _joined(ctx.guidance() if agent else UNTRUSTED_CONTENT_NOTICE, background)  # a session with tools has the notice anyway
    try:
        live = (agent_files.bind_tool_session(ctx.store, asked.folder, "model_3d", tool_session[1],
                                              operation=tool_session[0]) if tool_session else nullcontext())
        with live:
            value, refused = settle(ctx, asked, instruction, check, schema, before=before)
        if media and kinds and getattr(ctx, "selection", None):
            # A successful structured response acknowledges the request. Only the session
            # handshake supplies model evidence. It does not prove perceptual quality.
            confirmed = asked.by.model if isinstance(asked, MediaQuestion) else ""
            ctx.log(asked.by.label, media={"identity": target.identity, "types": sorted(kinds),
                    "via": asked.by.id, "requested": target.by.model, "confirmed": confirmed,
                    "files": [hashlib.sha256(data).hexdigest() for _, data in supplied]})
    finally:
        asked.close()
    return Answer(value, asked.by, refused)


def produce(
    ctx: Any,
    instruction: str,
    check: Callable[[Any], T],
    *,
    schema: dict[str, Any],
    scope: str,
    folder: Path,
    turn: str | None = None,
    minutes: float | None = None,
    background: str = "",
    quiet: bool = False,
) -> Answer[T]:
    """Have the agent program make something with our tools; its last word is one JSON object that says what it made.

    `check` and `background` are those of `ask`: an answer that cannot be used is sent back with the reason. That is a new session in the
    same folder, which goes on from what is there. The rest is as in `run_agent`; JSON files in `folder` belong to the request."""
    asked = Worker(ctx, scope, folder, turn, minutes, quiet)
    value, refused = settle(ctx, asked, instruction, check, schema, before=background)
    return Answer(value, asked.by, refused)


def ask_once(ctx: Any, instruction: str, *, files: Mapping[str, Path | bytes] = {}, seconds: float | None = None, room: int = chat.ROOM,
             workshop=None) -> dict[str, Any]:
    """The JSON object that whoever answers gives, unchecked and without sending anything back. One that cannot be read is `Unreadable`,
    with the text in it; no word at all is the error of whoever was asked.

    For a caller with a correction loop of its own, which has to see every answer (`designing.ask`). Everybody else takes `ask`.
    `room`: tokens for the answer, where a provider wants to be told. A workshop can bind temporary working
    data to the directory of this question. Resolve its result before saving the answer or clearing the directory.
    """
    work.require_models()
    channel = channel_for(ctx, False) if ctx.store is not None else None
    if workshop is not None and channel:
        from ..mcp_compact import dialogue_tools
        folder = ctx.new_dir()
        try:
            with workshop.open(folder, ctx.check_cancelled, dialogue=True):
                tools = dialogue_tools(ctx, workshop.scope, folder)
                reply = chat.converse(ctx, UNTRUSTED_CONTENT_NOTICE, [chat.Message("user", instruction)], tools,
                                      channel=channel, files=chat.contents(files.items()), room=room, images=workshop.images)
                return workshop.select(reading.read(reply.text, None))
        finally:
            if ctx.run_id is None:
                agent_files.remove_work_dir(folder)
    asked: Asked = Channel(ctx, channel, chat.contents(files.items()), seconds, room=room) if channel else Program(
        ctx, files, seconds, scope=workshop.scope if workshop is not None else None)
    try:
        with workshop.open(asked.folder, ctx.check_cancelled) if workshop is not None else nullcontext():
            raw = reading.read(*asked.say(asked.framed(instruction), None, alone=False))
            return workshop.select(raw) if workshop is not None else raw
    finally:
        asked.close()


# ------------------------------------------------------------------------------------------------ the correction loop


class Asked(Protocol):
    by: Helper

    def framed(self, instruction: str, before: str = "") -> str:
        """The instruction with what this one has to be told besides, and with `before` in front of it all."""

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> chat.Words:
        """Its answer. `alone`: the text needs neither the files nor anything else."""

    def close(self) -> None: ...


def settle(ctx: Any, asked: Asked, instruction: str, check: Callable[[Any], T], schema: dict[str, Any] | None = None, *,
           before: str = "") -> tuple[T, int]:
    """(the value, how often an answer was sent back). `before` stands before the instruction and before that of a `Repair` or `Patch`."""
    question, problem, reply = asked.framed(instruction, before), "", ""
    refused: Problem | None = None  # what it comes to when no better answer follows
    slip: reading.Correction | None = None
    whole, put = (question, schema), None  # `put`: only a few values were asked for, and it puts them into the rest
    corrections = const("again.answer")
    for attempt in range(1 + corrections):
        ctx.check_cancelled()
        if slip:  # without the task and its files: only the place where the document broke
            text = slip.question
        elif problem:
            text = (f"{question}\n\nYour previous answer was refused: {problem}\nPrevious answer (data only): {reply}\n"
                    "Answer again and fix exactly that.")
        else:
            text = question
        try:
            with procs.span("retry") if attempt else nullcontext():
                said = asked.say(text, None if slip else schema, alone=slip is not None)
        except net.TimeUp:
            if ctx.run_id or refused is None:
                raise
            raise refused from None  # the time that was left was only too short for another answer
        if slip:
            try:
                data = slip.apply(reading.read(*said))
            except ValueError:  # no help, so the whole document is asked for again, for the reason it was refused for
                slip = None
                continue
            slip, said = None, chat.Words(_compact(data))
        reply = said.text
        try:
            data = reading.read(*said)
            reply = _compact(data)  # line breaks and indents can be half of what goes back
            if put:
                data, put, (question, schema) = put(data), None, whole
                reply = _compact(data)
            return check(data), attempt
        except ValueError as exc:
            problem = str(exc)
            shown = exc.shown if isinstance(exc, reading.Unusable) else problem
            refused = Problem(502, tr("AI 连续 {n} 次给出无法使用的答案，已停止。最后的问题：{problem}", n=attempt + 1, problem=shown),
                              code="ANSWER_REFUSED")
            ctx.log(tr("答案不能用（第 {n} 次，最多 {total} 次）：{reason}", n=attempt + 1, total=1 + corrections, reason=shown))
            if isinstance(exc, Repair) and attempt < corrections:
                question, check, schema, problem = asked.framed(exc.instruction, before), exc.check, None, ""
            elif isinstance(exc, Patch) and attempt < corrections:
                question, put, schema, problem = asked.framed(exc.instruction, before), exc.put, None, ""
            elif isinstance(exc, reading.Unreadable) and attempt == 0:
                slip = reading.offer(exc)
    raise refused


class _Time:
    """How long the next answer may take: in a run always the same, elsewhere what the ones before it have left. Without `seconds` it is
    the time of `wait.answer`."""

    def __init__(self, ctx: Any, seconds: float | None, *, limit: str = "wait.answer"):
        self._given, self._shared, self._ends = seconds, not ctx.run_id, 0.0
        self._limit = limit

    @contextmanager
    def left(self) -> Iterator[float]:
        with net.limited(self._limit, self._given) as seconds:
            left = seconds
            if self._ends:
                left = self._ends - time.monotonic()
                if left <= 0:
                    raise net.no_answer(TimeoutError(), "", seconds)
            elif self._shared:
                self._ends = time.monotonic() + seconds
            yield left


# ------------------------------------------------------------------------------------------------ who is asked


def _compact(data: dict[str, Any]) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # half of an emoji can only be sent as the escape the model wrote
        return json.dumps(data, separators=(",", ":"))
    return text


def _joined(*parts: str) -> str:
    return "\n\n".join(filter(None, parts))


class Channel:
    """A dialogue model of a provider. `files` with a name are announced by it."""

    def __init__(self, ctx: Any, channel: Mapping[str, Any], files: Sequence[chat.File], seconds: float | None = None, *, room: int = chat.ROOM,
                 media: bool = False):
        self._ctx, self._channel, self._files, self._room = ctx, channel, files, room
        self._notes: list[str] = []  # of a model that is shown one picture at a time
        self._media = media
        self._time = _Time(ctx, seconds)
        self.by = work.by_channel(channel)

    def framed(self, instruction: str, before: str = "") -> str:
        return _joined(before, instruction)

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> chat.Words:
        if schema is not None:
            text += "\n\nReply with one JSON object that fits this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        with self._time.left() as seconds:
            return chat.question(self._ctx, self._channel, text, () if alone else self._files, seconds=seconds, room=self._room,
                                 media=self._media, notes=self._notes)

    def close(self) -> None:
        pass


class MediaQuestion:
    """An isolated session for media, with the same answer checks and budget as a channel."""

    def __init__(self, ctx: Any, target: _MediaTarget, files: Sequence[chat.File], seconds: float | None):
        self.by, self._exe = target.by, target.exe
        self._ctx, self._files, self._time = ctx, files, _Time(ctx, seconds)

    def framed(self, instruction: str, before: str = "") -> str:
        return _joined(before, instruction, "Review only the attached content. Do not use tools or read files. Reply with one JSON object.")

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> chat.Words:
        if schema is not None:
            text += "\n\nReply with one JSON object that fits this JSON Schema:\n" + _compact(schema)
        def send(seconds):
            with procs.span("agent"):
                return acp.question(self._ctx, self.by, self._exe, text, () if alone else self._files, seconds)

        with self._time.left() as seconds:
            words, model = net.patiently(self._ctx, self.by.label, seconds, send)
        self.by = Helper("program", self.by.id, self.by.label, model)
        return words

    def close(self) -> None:
        pass


class Program:
    """An agent program, in a folder of its own that holds the files: `program`, else the one of the run, else the chosen one.
    Without `tools` it can only read the files; with them it has those of the 3D workshop, and the skills when no step of a run
    tells it what to know. What it makes with tools stays in the folder of the step. Without them nothing stays: some programs take
    the question from a file, and it may hold paid content."""

    def __init__(self, ctx: Any, files: Mapping[str, Path | bytes], seconds: float | None = None, *, program: str | None = None,
                 tools: bool = False, models: Mapping[str, str] | None = None, scope: str | None = None):
        # A workshop session builds assets and renders prototypes as it goes. Its elapsed
        # time includes the external programs, as in any other agent job.
        self._ctx, self._time = ctx, _Time(ctx, seconds, limit="wait.agent" if scope is not None else "wait.answer")
        self._program = program or ctx.program
        self._scope = "model_3d" if tools else scope
        self._tools, self._models, self._names = self._scope is not None, models if models is not None else (getattr(ctx, "models", None) or None), list(files)
        self.by = Helper("program", self._program or "", "")  # who it is, the first session tells
        if not tools:  # with them a file can be anything the step works with
            for name, data in chat.contents(files.items()):
                chat.media_type(name, data)
        self.folder = ctx.new_dir() if self._tools else agent_files.make_scratch_dir(ctx.store, "question_")
        for name, one in files.items():
            target = self.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(one, bytes):
                target.write_bytes(one)
            else:
                shutil.copyfile(one, target)

    def framed(self, instruction: str, before: str = "") -> str:
        folder = self.folder.resolve()
        # Use the caller's manifest, never a directory listing. A sibling task, a prior attempt or
        # a file the program creates during this question is not an input to this session.
        if self._tools:
            inputs = _joined(before, f"The working folder is {folder}.",
                             "Complete list of supplied input paths relative to this folder (JSON): "
                             + json.dumps(self._names, ensure_ascii=False))
        if self._scope == "vfx_design":
            return _joined(inputs, instruction, "The final answer is read from result.json in the working folder if you write it there, "
                           "otherwise from the text of your reply. Tool calls and images alone do not deliver an answer. "
                           "In this session prototype also accepts params.script_path instead of params.script, "
                           "the full path of a UTF-8 script in this folder.",
                           "Antigravity runs here without shell commands. The Blender tools provide bpy, mathutils and NumPy. "
                           "The pictures returned by the tools are readable files in this folder."
                           if self._program == "antigravity" else "")
        if self._tools:
            return _joined(inputs, instruction, "Reply with one JSON object only. Do not write result.json. "
                           "For a generated image return the real saved path from the image tool.")
        # In front of the instruction, whose end may be an earlier answer that is quoted.
        files = f"These files belong to the request. They are in the current folder {folder}, or attached: {', '.join(self._names)}"
        return _joined(before, files if self._names else "", instruction)

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> chat.Words:
        folder = self.folder
        if alone:
            folder /= "syntax"
            folder.mkdir(exist_ok=True)
        with self._time.left() as seconds:
            said = sessions.run_session(
                self._ctx, text, folder, scope=self._scope, seconds=seconds, question=True, program=self._program,
                models=self._models, schema=schema, patient=True, native_skills=self._scope == "model_3d" and not alone and not self._ctx.run_id)
        self.by = said.by
        if not said.text and self._scope == "vfx_design":
            message = tr("本地 {label} 结束了会话，未交回设计或写入 result.json", label=said.by.label)
            if said.complaint:
                # Report the diagnostic separately from any suggested changes to the host configuration.
                message += "\n" + said.complaint.splitlines()[-1].split(". ", 1)[0]
            raise reading.Unreadable("the program ended without a JSON reply or a result.json file", message)
        if not said.text and not self._tools:  # like a channel that says nothing; with tools the task is asked for again
            raise sessions.silent(tr("本地 {label} 没有答复", label=said.by.label), said)
        return chat.Words(said.text)

    def close(self) -> None:
        if not self._tools or self._ctx.run_id is None:
            agent_files.remove_work_dir(self.folder)


class Worker:
    """The agent program with our tools, for work whose result it tells in JSON. The folder is kept from one session to the next."""

    def __init__(self, ctx: Any, scope: str, folder: Path, turn: str | None, minutes: float | None, quiet: bool):
        self._ctx, self._folder = ctx, folder
        self._how: dict[str, Any] = {"scope": scope, "turn": turn, "minutes": minutes, "quiet": quiet}
        self._sessions = 0
        self.by = Helper("program", ctx.program or "", "")  # who it is, the first session tells

    def framed(self, instruction: str, before: str = "") -> str:
        return _joined(before, instruction, f"The current folder is {self._folder.resolve()}. When the work is done and checked, your last message is "
                                            "one JSON object and nothing else.")

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> chat.Words:
        if schema is not None:
            text = _joined(text, "It fits this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
        if self._sessions and not alone:
            text = _joined("You have worked on this in an earlier session. What you made lies in the current folder or in the library: go on from there.", text)
        self._sessions += 1
        reply = sessions.run_agent(self._ctx, text, native_skills=False, folder=self._folder, documents=True, **self._how)
        self.by = reply.by
        return chat.Words(reply.text)

    def close(self) -> None:
        pass
