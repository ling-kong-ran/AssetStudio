"""A script of the package in a process of its own: `def run(values, files, out)`, which returns the declared result.

`values` are plain, `files` are paths or lists of paths, None for a file that is missing, `out` is a folder. A file in the result is a
path relative to `out`, or one of the files that were given. The lists below catch mistakes, not malice: a script may do what the person
may do.

The step is repeated as a whole. It reads what it was given and writes only into `out`, and only what the result names is kept."""

from __future__ import annotations

from typing import Any

from ... import package_script
from ...i18n import tr
from ..package import made, types as t
from .base import Declares, Fixed, Packs, Setting, Step, StepKind, Worked

LONGEST = 60  # minutes; longer work is cut into the entries of a `run` step


def carried_out(step: Step, script: Any, values: dict[str, Any], files: dict[str, Any], *, inside: str = "python", minutes: float) -> tuple[Any, Any]:
    """What a script of the package returned, and the folder its files lie in."""
    path = step.file(script)
    return package_script.run(path, values, made.by_name(files, lambda one: str(step.file(one))), folder=step.folder, inside=inside,
                              minutes=minutes, what=tr("步骤 {step} 的脚本 {name}", step=step.id, name=path.name), store=step.ctx.store)


def _run(step: Step) -> Any:
    settings = step.settings
    value, out = carried_out(step, settings["script"], settings["values"], settings["files"], inside=settings["in"], minutes=settings["minutes"])
    given = [str(step.file(one)) for one in made.flat(settings["files"])]
    return made.taken_over(value, step.result, step, out, given)


SCRIPT = StepKind(
    name="script", version=1, by="program", early=True, label=lambda: tr("计算"), text=lambda: tr("在单独的进程里运行工作流自带的脚本"),
    settings={
        "script": Setting(Packs("script", runs_in="in")),
        "in": Setting(Fixed(t.choice("python", "blender"))),
        "values": Setting(Worked(t.named(t.DATA.or_null()), named=True), default={}),
        "files": Setting(Worked(t.named(t.handed(*t.FILES, "folder").or_null()), named=True), default={}),
        "result": Setting(Declares(files=True)),
        "minutes": Setting(Fixed(t.Type("number", least=0.1, most=LONGEST)), default=5),
    },
    result=lambda written: written.type("result"), rules=lambda written: made.no_effect(written, "result"), run=_run,
    needs=lambda written: (("blender",),) if written.plain("in") == "blender" else (),
)
