"""One question to a model without tools. The answer has the form the package declares."""

from ...i18n import tr
from ..package import types as t
from .base import Declares, Fixed, Packs, Setting, StepKind, Worked

LONGEST = 60  # minutes


ASK = StepKind(
    name="ask", version=1, by="ai", early=True, label=lambda: tr("提问"), text=lambda: tr("向模型提一个问题，回答按规定的格式给出"),
    settings={
        "instruction": Setting(Worked(t.TEXT, text=True)),
        "answer": Setting(Declares(files=False)),
        # name -> what is handed over under this name: one file, a list (<name>-1, <name>-2) or entries with ids (<name>-<id>).
        "files": Setting(Worked(t.named(t.handed("picture", "sound", entries=True)), named=True), default={}),
        "skills": Setting(Packs("chapters"), default=()),
        # Judges what another step made, so it goes to the model that looks at pictures.
        "review": Setting(Fixed(t.BOOLEAN), default=False),
        # A script of the package whose `run(answer, files, out)` returns the reason why the answer cannot be used, or None.
        "check": Setting(Packs("script"), default=None),
        "minutes": Setting(Fixed(t.Type("number", least=0.1, most=LONGEST)), default=10),
    },
    result=lambda written: t.record(answer=written.type("answer"), by=t.TEXT),
    needs=lambda written: (("dialogueModel", "agentCli"),),
)
