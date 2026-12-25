"""The sample package of the workflow package tests, ways to break it, and kinds with made-up results that walk through it."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from core_daemon.store import Problem
from core_daemon.workflow import gates
from core_daemon.workflow.kinds.base import Part, Product, Question, Step
from core_daemon.workflow.package import read as reader, types as t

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
    """Kinds that carry steps out with made-up results. `answers`: step id -> a function of the step, beside those in GOOD.
    `calls`: every step that ran, with its settings."""

    def __init__(self, **answers: Callable[[Step], Any]):
        self.answers = {**GOOD, **answers}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        operations = {name: dataclasses.replace(one, run=self._run) for name, one in PRODUCT.operations.items()}
        kinds = {name: dataclasses.replace(kind, question=ASKED) if kind.by == "person" else
                 dataclasses.replace(kind, run=self._children if name == "run" else self._run) for name, kind in PRODUCT.kinds.items()}
        self.product = Product(kinds, operations, PRODUCT.parts)

    def ran(self, name: str) -> list[dict[str, Any]]:
        return [settings for one, settings in self.calls if one == name]

    def order(self) -> list[str]:
        return [name for name, _ in self.calls]

    def _run(self, step: Step) -> Any:
        self.calls.append((step.id, dict(step.settings)))
        return self.answers[step.id](step) if step.id in self.answers else made_up(step.result, step.id)

    def _children(self, step: Step) -> Any:
        """What the kind `run` is to do: only entries that are named or changed, only one before `first` is answered."""
        settings = step.settings
        if settings["parts"]:
            made = {name: self._one(step, part, {}) for name, part in settings["parts"].items() if part["workflow"]}
            wanted = {name: part for name, part in settings["parts"].items() if part["graph"]}
            made.update(self._wait(step, [(name, part, {"note": "", "before": None}) for name, part in wanted.items()]))
            return {name: {"output": made[name], "error": None} for name in settings["parts"]}
        if settings["workflow"]:
            return {"output": self._one(step, settings, {}), "error": None}
        if settings["each"] is None:
            return {"output": self._wait(step, [("one", settings, {})])["one"], "error": None}
        named = {one["key"]: one["note"] for one in settings["again"]}
        kept = {one["key"]: one for one in (step.last or {}).get("items", ())}
        open_ = []
        for entry in settings["each"]:
            key = entry[settings["key"]]
            words = {"item": entry, "note": named.get(key, ""), "before": kept.get(key, {}).get("output")}
            digest = hashlib.sha256(json.dumps(settings["input"].value(item=entry, note="", before=None), sort_keys=True).encode()).hexdigest()
            if key in named or key not in kept or step.memory.get(key) != digest:
                open_.append((key, settings, words, digest))
        first = settings["first"]
        now = open_[:1] if first and (first.result or {}).get("action") != "approve" else open_
        kept.update({key: {"key": key, "output": output, "error": None} for key, output in self._wait(step, [one[:3] for one in now]).items()})
        step.memory.update({key: digest for key, _, _, digest in now})
        items = [kept[entry[settings["key"]]] for entry in settings["each"] if entry[settings["key"]] in kept]
        return {"items": items, "failed": [], "left": len(open_) - len(now)}

    def _one(self, step: Step, part: dict[str, Any], words: dict[str, Any]) -> Any:
        self.calls.append((step.id, {"workflow": part["workflow"], "input": part["input"].value(**words)}))
        return made_up(VOICE.result)

    def _wait(self, step: Step, wanted: list[tuple[str, dict, dict]]) -> dict[str, Any]:
        if not wanted:
            return {}
        results = gates.wait_children([{
            "graph": one["graph"], "required": True, "key": f"{step.id}/{key}", "title": one["title"].value(**words), "input": {"input": one["input"].value(**words)}}
            for key, one, words in wanted])
        self.calls.append((step.id, {"made": [key for key, _, _ in wanted]}))
        return {result["key"].partition("/")[2]: result["output"] for result in results}


def _request(step: Step) -> dict[str, Any]:
    show = step.settings["show"] or {"items": []}
    return {"kind": "form_confirm", "title": step.settings["title"], "summary": "", "assetId": None, "items": [{"id": one[show["key"]]} for one in show["items"]],
            "options": [{"action": "approve", "label": "ok"}, {"action": "revise", "label": "again"}]}


def _auto(step: Step) -> dict[str, Any]:
    auto = step.settings["auto"]
    return {"action": "approve" if auto["action"] == "approve" else "revise", "note": auto["note"], "formValues": auto["fields"],
            "selectedParts": [auto["picked"]], "itemDecisions": {one["key"]: {"note": one["note"]} for one in auto["rejected"]}}


def _refuse(step: Step, decision: dict[str, Any]) -> None:
    if decision["action"] == "approve" and step.settings["fields"] and not decision.get("formValues"):
        raise Problem(422, "the fields are empty")


def _answered(step: Step, decision: dict[str, Any]) -> dict[str, Any]:
    settings, approved = step.settings, decision["action"] == "approve"
    result = {"action": "approve" if approved else "again", "note": decision.get("note") or "", "by": "auto" if decision["sourceChannel"] == "autopilot" else "person",
              "rejected": [] if approved else [{"key": key, "note": one["note"]} for key, one in decision.get("itemDecisions", {}).items()]}
    if settings["ask"] == "pick":
        result["picked"] = next(one for one in settings["show"]["items"] if one[settings["show"]["key"]] == decision["selectedParts"][0]) if approved else None
    if settings["fields"]:
        result["fields"] = decision["formValues"] if approved else None
    return result


ASKED = Question(_request, _auto, _refuse, _answered)
