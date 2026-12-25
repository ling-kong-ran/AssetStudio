"""The sample package of the workflow package tests, ways to break it, and kinds with made-up results that walk through it."""

from __future__ import annotations

import dataclasses
import json
import wave
from pathlib import Path
from typing import Any, Callable, TypedDict

from core_daemon.workflow import gates
from core_daemon.workflow.kinds.base import Part, Product, Step
from core_daemon.workflow.package import read as reader, types as t
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

FOLDER = Path(__file__).parent / "data" / "workflow_package"
VOICE = Part(4, t.record(text=t.TEXT, aloud=t.BOOLEAN), t.record(sound=t.file("sound")), (("dialogueModel",),))
# The app with one built-in workflow that can be a part, which it does not have yet.
PRODUCT = dataclasses.replace(reader.APP, parts={"demo.voice": VOICE})
FORM = {"request": "Things in a kitchen", "binding": "folded", "spoken": True}


def sample() -> tuple[dict[str, Any], dict[str, bytes]]:
    """`workflow.json` as an object to change, and the other files."""
    # Whoever compiles all Python files of the repository leaves `__pycache__` here, which the reader would rightly refuse.
    files = {path.relative_to(FOLDER).as_posix(): path.read_bytes() for path in sorted(FOLDER.rglob("*"))
             if path.is_file() and path.parent.name != "__pycache__"}
    return json.loads(files.pop("workflow.json")), files


def packed(doc: Any, files: dict[str, bytes]) -> dict[str, bytes]:
    return {**files, "workflow.json": json.dumps(doc, ensure_ascii=False).encode()}


def read_sample(change: Callable[[dict, dict], Any] = lambda doc, files: None, product: Product = PRODUCT) -> reader.Package:
    doc, files = sample()
    change(doc, files)
    return reader.read(packed(doc, files), product=product)


def faults(change: Callable[[dict, dict], Any]) -> list[t.Fault]:
    """What the reader says of the sample after `change`."""
    try:
        read_sample(change)
    except t.Refused as refused:
        return list(refused.faults)
    return []


def step(doc: dict, name: str) -> dict:
    return next(one for graph in doc["graphs"].values() for one in graph["steps"] if one["id"] == name)


# ---------------------------------------------------------------- kinds that make something up

def made_up(kind: t.Type, name: str = "x") -> Any:
    """A value of this type."""
    if kind.enum is not None:
        return kind.enum[0]
    if kind.kind == "object":
        return {key: made_up(one, f"{name}-{key}") for key, one in kind.properties.items()}
    if kind.kind == "array":
        return [made_up(kind.items, f"{name}{n + 1}") for n in range(int(kind.least or 0))]
    if kind.kind == "boolean":
        return True
    if kind.kind in ("integer", "number"):
        return kind.least if kind.least is not None else 1
    if kind.format in t.FILES:
        return {"type": kind.format, "path": f"/made/{name}"}
    return "#102030" if kind.format == "color" else f"asset-{name}" if kind.format else (name + "-" * int(kind.least or 0))[:int(kind.most or 60)]


ENTRIES = [{"id": one, "name": f"A {one}", "weight": n + 1} for n, one in enumerate(("cup", "pan", "jug"))]
GOOD = {
    "looks": lambda step: {"pictures": [{"id": str(n), "picture": {"type": "picture", "path": f"/made/look{n}"}, "warning": ""} for n in (1, 2, 3)]},
    "plan": lambda step: {"answer": {"title": "In the kitchen", "paper": "#ffeedd", "entries": ENTRIES}, "by": "made up"},
    "order": lambda step: {"entries": step.settings["values"]["entries"], "paper": step.settings["values"]["paper"], "faults": "", "remarks": []},
    "arrange": lambda step: {**made_up(step.result, "arrange"), "pages": [{**one, "picture": picture, "remark": None} for one, picture in zip(
        ({"id": entry["id"], "name": entry["name"]} for entry in ENTRIES), step.settings["files"]["pages"])]},
    "judge": lambda step: {"answer": {"score": 9, "changes": []}, "by": "made up"},
    "look_at": lambda step: {"answer": {"score": 9, "change": ""}, "by": "made up"},
}


class Acting:
    """The real `person` and `run`; every other kind makes its result up. `answers`: step id -> a function of the step, beside those in
    GOOD. `calls`: every step with a made-up result that ran, with its settings."""

    def __init__(self, **answers: Callable[[Step], Any]):
        self.answers = {**GOOD, **answers}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        operations = {name: dataclasses.replace(one, run=self._run) for name, one in PRODUCT.operations.items()}
        kinds = {name: kind if name in ("person", "run") else dataclasses.replace(kind, run=self._run) for name, kind in PRODUCT.kinds.items()}
        self.product = Product(kinds, operations, PRODUCT.parts)

    def ran(self, name: str) -> list[dict[str, Any]]:
        return [settings for one, settings in self.calls if one == name]

    def order(self) -> list[str]:
        return [name for name, _ in self.calls]

    def _run(self, step: Step) -> Any:
        self.calls.append((step.id, dict(step.settings)))
        return self.answers[step.id](step) if step.id in self.answers else made_up(step.result, step.id)


# ---------------------------------------------------------------- the built-in workflow that the sample uses

class Spoken(TypedDict, total=False):
    text: str
    aloud: bool
    sound: dict[str, str]


def _speak(state: Spoken) -> dict[str, Any]:
    """A tone that is as long as the text."""
    path = gates.context().new_dir() / "spoken.wav"
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", ""))
        file.writeframes(b"\x00\x20\x00\xe0" * (400 * max(1, len(state["text"]))))
    return {"sound": {"type": "sound", "path": str(path)}}


def voice() -> WorkflowDefinition:
    graph = GraphSpec("main", Spoken, "speak", (NodeSpec("speak", "Speak", "all", fn=_speak),), output=lambda state: {"sound": state["sound"]})
    return WorkflowDefinition(id="demo.voice", domain="sfx", label="Voice", graphs={"main": graph}, stages=(StageSpec("all", "All"),),
                              version=VOICE.version, digest=lambda state: {"assetId": None, "passed": True, "summary": ""})
