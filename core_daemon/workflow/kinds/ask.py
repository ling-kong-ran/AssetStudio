"""One question to a model without tools. The answer has the form the package declares."""

import json
import tempfile
from pathlib import Path
from typing import Any

from ... import ai
from ...i18n import tr
from ...sound_design import files as sounds, look, measure
from ...store import Problem
from ..files import ENDINGS
from ..package import made, types as t
from .base import Declares, Fixed, Packs, Setting, Step, StepKind, Worked
from .script import carried_out

LONGEST = 60  # minutes


def _run(step: Step) -> dict[str, Any]:
    settings, kind = step.settings, step.result.properties["answer"]
    pictures: dict[str, Path | bytes] = {}
    told = [settings["instruction"]]
    for name, one in made.numbered(settings["files"], step.type("files")).items():
        path = step.file(one.value)
        ending = path.suffix.lower()
        if one.form == "picture" or ending in ENDINGS["picture"]:
            pictures[name + ending] = path
        elif one.form == "sound" or ending in ENDINGS["sound"]:
            pictures[f"{name}.png"], text = _drawn(name, path)
            told.append(text)
        else:
            told.append(f"{name}:\n{_text(path)}")

    def check(said: Any) -> Any:
        if reason := t.mismatch(said, kind):
            raise ai.Unusable(f"the answer has not the form it must have: {reason}",
                              tr("回答不符合规定的格式：{reason}", reason=t.mismatch(said, kind, quote=False)))
        if settings["check"] is not None:
            reason, _ = carried_out(step, settings["check"], said, settings["files"], minutes=settings["minutes"])
            if reason is not None and not isinstance(reason, str):
                raise made.unlike(step.id, "the check of an answer returns a text, the reason why it cannot be used, or None")
            if reason:
                raise ai.Unusable(reason, tr("工作流自带的检查没有接受这个回答"))
        return said

    said = ai.ask(
        step.ctx, "\n\n".join(told), check, files=pictures, schema=t.schema(kind), review=settings["review"], seconds=settings["minutes"] * 60,
        background="\n\n".join(_text(step.file(one)) for one in settings["skills"]))
    return {"answer": said.value, "by": said.by.label}


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise Problem(422, tr("{name} 既不是图片、声音，也不是 UTF-8 文本，不能交给模型", name=path.name), code="WORKFLOW_FILE") from None


def _drawn(name: str, path: Path) -> tuple[bytes, str]:
    """A sound for somebody who cannot hear it: a picture, and what it is in numbers."""
    try:
        with tempfile.TemporaryDirectory(prefix="sound_") as room:
            samples = sounds.Samples(sounds.opened(path, Path(room) / "sound.wav"))[:]
    except (OSError, ValueError) as exc:
        raise Problem(422, tr("读不出「{name}」里的声音：{reason}", name=path.name, reason=str(exc)), code="SOUND_RECORDING") from exc
    return look.picture(samples, onsets=measure.onsets(samples)), (
        f"{name} is a sound. The picture {name}.png draws it: its wave, below it how loud every pitch is over time, and a mark where something "
        f"begins. In numbers: {json.dumps(measure.facts(samples))}")


ASK = StepKind(
    name="ask", version=1, by="ai", early=True, label=lambda: tr("提问"), text=lambda: tr("向模型提一个问题，回答按规定的格式给出"),
    settings={
        "instruction": Setting(Worked(t.TEXT, text=True)),
        "answer": Setting(Declares(files=False)),
        # name -> what is handed over under this name: one file, a list (<name>-1, <name>-2) or entries with ids (<name>-<id>). The model
        # sees pictures, sounds as a drawing with their measures, and reads the text files of the package.
        "files": Setting(Worked(t.named(t.handed("picture", "sound", entries=True)), named=True), default={}),
        "skills": Setting(Packs("chapters"), default=()),
        # Judges what another step made, so it goes to the model that looks at pictures.
        "review": Setting(Fixed(t.BOOLEAN), default=False),
        # A script of the package whose `run(answer, files, out)` returns the reason why the answer cannot be used, or None. The reason goes
        # back to the model.
        "check": Setting(Packs("script"), default=None),
        "minutes": Setting(Fixed(t.Type("number", least=0.1, most=LONGEST)), default=10),
    },
    result=lambda written: t.record(answer=written.type("answer"), by=t.TEXT), run=_run,
    needs=lambda written: (("dialogueModel", "agentCli"),),
)
