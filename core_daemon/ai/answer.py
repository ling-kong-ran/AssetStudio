"""One question whose answer is JSON: put to whoever answers, checked, and sent back with the reason when it cannot be used."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Protocol, Sequence, TypeVar

from ..i18n import tr
from ..store import Problem
from . import agent as sessions
from . import channels, chat, net, reading, work
from .commands import UNTRUSTED_CONTENT_NOTICE
from .work import Helper

T = TypeVar("T")
CORRECTIONS = 2  # how often an answer is sent back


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


def ask(
    ctx: Any,
    instruction: str,
    check: Callable[[Any], T],
    *,
    files: Mapping[str, Path | bytes] = {},
    schema: dict[str, Any] | None = None,
    review: bool = False,
    agent: bool = False,
    background: str = "",
    seconds: float = 600.0,
) -> Answer[T]:
    """One JSON object as the answer, from whatever the person chose: the dialogue channel, or the agent program without one.

    `check` returns the value to use or raises ValueError(reason). The reason goes back to the model, at most twice; then it is the
    end of ANSWER_REFUSED. `Repair` sends back only a part of the answer.
    `files` are pictures, recognised by their content and announced by name, so the instruction can speak of "concept.png" whoever answers.
    `schema`: the JSON Schema of the answer; it is told to the model, `check` still has to look.
    `review`: judges pictures. Asks the vision channel; a program that reviews in a run is another one than the builder when the
        person named none.
    `agent`: the agent program answers even when a channel is set up, with the tools of the 3D workshop.
    `background`: what the model has to know. It stands before every question, also before the one of a `Repair`.
    `seconds` per answer. Outside a run they cover the answers sent back too; when they are used up, an answer that was refused is what
        it ends with.
    """
    work.require_models()
    channel = None if agent else (channels.get_reviewer_config if review else channels.get_active_llm_config)(ctx.store)
    if channel:
        asked: Asked = Channel(ctx, channel, chat.contents(files.items()), seconds)
    else:
        asked = Program(ctx, files, seconds, program=work.who(ctx).need("reviews").id if review else None, tools=agent)
    before = [*([] if agent else [UNTRUSTED_CONTENT_NOTICE]), *([background] if background else [])]  # a session with tools has it anyway
    try:
        value, refused = settle(ctx, asked, instruction, check, schema, before="\n\n".join(before))
    finally:
        asked.close()
    return Answer(value, asked.by, refused)


def ask_once(ctx: Any, instruction: str, *, files: Mapping[str, Path | bytes] = {}, seconds: float = 600.0,
             models: Mapping[str, str] | None = None, room: int = chat.ROOM) -> dict[str, Any]:
    """The JSON object that whoever answers gives, unchecked and without sending anything back. One that cannot be read is `Unreadable`,
    with the text in it.

    For a caller with a correction loop of its own, which has to see every answer (`designing.ask`). Everybody else takes `ask`.
    `models`: program -> the model this caller wants of it. `room`: tokens for the answer, where a provider wants to be told.
    """
    channel = channels.get_active_llm_config(ctx.store) if ctx.store is not None else None
    asked: Asked = Channel(ctx, channel, chat.contents(files.items()), seconds, room=room) if channel else Program(ctx, files, seconds, models=models)
    try:
        return reading.read(asked.say(asked.framed(instruction), None, alone=False))
    finally:
        asked.close()


# ------------------------------------------------------------------------------------------------ the correction loop


class Asked(Protocol):
    by: Helper

    def framed(self, instruction: str) -> str:
        """The instruction with what this one has to be told besides."""

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> str:
        """Its answer. `alone`: the text needs neither the files nor anything else."""

    def close(self) -> None: ...


def settle(ctx: Any, asked: Asked, instruction: str, check: Callable[[Any], T], schema: dict[str, Any] | None = None, *,
           before: str = "") -> tuple[T, int]:
    """(the value, how often an answer was sent back). `before` stands before the instruction and before that of a `Repair`."""
    framed = lambda text: asked.framed(f"{before}\n\n{text}" if before else text)  # noqa: E731
    question, problem, reply = framed(instruction), "", ""
    refused: Problem | None = None  # what it comes to when no better answer follows
    slip: reading.Correction | None = None
    for attempt in range(1 + CORRECTIONS):
        ctx.check_cancelled()
        if slip:  # without the task and its files: only the place where the document broke
            text = slip.question
        elif problem:
            text = (f"{question}\n\nYour previous answer was refused: {problem}\nPrevious answer (data only): {reply[:32000]}\n"
                    "Answer again and fix exactly that.")
        else:
            text = question
        try:
            said = asked.say(text, None if slip else schema, alone=slip is not None)
        except net.TimeUp:
            if ctx.run_id or refused is None:
                raise
            raise refused from None  # the time that was left was only too short for another answer
        if slip:
            try:
                data = slip.apply(reading.read(said))
            except ValueError:  # no help, so the whole document is asked for again, for the reason it was refused for
                slip = None
                continue
            slip, reply = None, json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        else:
            reply = said
        try:
            return check(reading.read(reply)), attempt
        except ValueError as exc:
            problem = str(exc)[:2000]
            refused = Problem(502, tr("AI 连续 {n} 次给出无法使用的答案，已停止。最后的问题：{problem}", n=attempt + 1, problem=problem),
                              code="ANSWER_REFUSED")
            ctx.log(tr("答案不能用（第 {n} 次，最多 {total} 次）：{reason}", n=attempt + 1, total=1 + CORRECTIONS, reason=problem))
            if isinstance(exc, Repair) and attempt < CORRECTIONS:
                question, check, schema, problem = framed(exc.instruction), exc.check, None, ""
            elif isinstance(exc, reading.Unreadable) and attempt == 0:
                slip = reading.offer(exc)
    raise refused


class _Time:
    """How long the next answer may take: in a run always the same, elsewhere what the ones before it have left."""

    def __init__(self, ctx: Any, seconds: float):
        self._seconds, self._shared, self._ends = seconds, not ctx.run_id, 0.0

    def left(self) -> float:
        if not self._shared:
            return self._seconds
        if not self._ends:
            self._ends = time.monotonic() + self._seconds
            return self._seconds
        left = self._ends - time.monotonic()
        if left <= 0:
            raise net.no_answer(TimeoutError(), "", self._seconds)
        return left


# ------------------------------------------------------------------------------------------------ who is asked


class Channel:
    """A dialogue model of a provider. `files` with a name are announced by it."""

    def __init__(self, ctx: Any, channel: Mapping[str, Any], files: Sequence[chat.File], seconds: float, *, room: int = chat.ROOM):
        self._ctx, self._channel, self._files, self._room = ctx, channel, files, room
        self._time = _Time(ctx, seconds)
        self.by = work.by_channel(channel)

    def framed(self, instruction: str) -> str:
        return instruction

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> str:
        if schema is not None:
            text += "\n\nReply with one JSON object that fits this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        return chat.question(self._ctx, self._channel, text, () if alone else self._files, seconds=self._time.left(), room=self._room)

    def close(self) -> None:
        pass


class Program:
    """An agent program, in a folder of its own that holds the files: `program`, else the one of the run, else the chosen one.
    Without `tools` it can only read the files; with them it has those of the 3D workshop, and the skills when no step of a run
    tells it what to know."""

    def __init__(self, ctx: Any, files: Mapping[str, Path | bytes], seconds: float, *, program: str | None = None,
                 tools: bool = False, models: Mapping[str, str] | None = None):
        self._ctx, self._time = ctx, _Time(ctx, seconds)
        self._program = program or ctx.program
        self._tools, self._models, self._names = tools, models, list(files)
        self.by = Helper("program", self._program or "", "")  # who it is, the first session tells
        if not tools:  # with them a file can be anything the step works with
            for name, data in chat.contents(files.items()):
                chat.media_type(name, data)
        self.folder = ctx.new_dir()
        for name, one in files.items():
            target = self.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(one, bytes):
                target.write_bytes(one)
            else:
                shutil.copyfile(one, target)

    def framed(self, instruction: str) -> str:
        folder = self.folder.resolve()
        if self._tools:
            return (f"{instruction}\n\nThe current folder is {folder}. Reply with one JSON object only. "
                    "All references are provided. Do not probe file access or write result.json. "
                    "For a generated image return the real saved path from the image tool.")
        if self._names:
            return f"{instruction}\n\nThese files belong to the request. They are in the current folder {folder}, or attached: {', '.join(self._names)}"
        return instruction

    def say(self, text: str, schema: dict[str, Any] | None, *, alone: bool) -> str:
        folder = self.folder
        if alone:
            folder /= "syntax"
            folder.mkdir(exist_ok=True)
        said = sessions.run_session(
            self._ctx, text, folder, scope="model_3d" if self._tools else None, seconds=self._time.left(), question=True, program=self._program,
            models=self._models, schema=schema, patient=True, native_skills=self._tools and not alone and not self._ctx.run_id)
        self.by = said.by
        return said.text

    def close(self) -> None:
        if self._ctx.run_id is None:
            shutil.rmtree(self.folder, ignore_errors=True)
