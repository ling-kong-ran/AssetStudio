"""A session of the agent program with the tools of a workshop. What has to exist at its end is declared.

When the step runs again it is a new session that gets the last result (`Step.last`) as a file."""

from ...i18n import tr
from ...mcp_scopes import SCOPES
from ..package import types as t
from .base import Declares, Fixed, Packs, Setting, StepKind, Worked, Written

# Neither all tools at once nor the pages of strangers.
WORKSHOPS = tuple(scope for scope in SCOPES if scope not in ("all", "website"))


def _rules(written: Written) -> None:
    if not any(one.format and one.format != "color" for one in written.type("makes").inside()):
        written.fault("makes", "names at least one file or asset that has to exist at the end")


AGENT = StepKind(
    name="agent", version=1, by="ai", label=lambda: tr("Agent 制作"), text=lambda: tr("Agent 用应用的工具完成一项工作"),
    settings={
        "instruction": Setting(Worked(t.TEXT, text=True)),
        "scope": Setting(Fixed(t.choice(*WORKSHOPS))),
        "makes": Setting(Declares(files=True)),
        # An asset of the library is handed over as a file, after the check whether this person may use it.
        "files": Setting(Worked(t.named(t.handed(*t.FILES, *t.ASSETS, "folder", entries=True)), named=True), default={}),
        "skills": Setting(Packs("skills"), default=()),
        # Left out, the limit in the settings of the app counts.
        "minutes": Setting(Fixed(t.Type("number", least=1, most=240)), default=None),
    },
    result=lambda written: written.type("makes"), rules=_rules, needs=lambda written: (("agentCli",),),
)
