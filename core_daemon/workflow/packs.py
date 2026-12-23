"""Paid workflows: a cloud asset of family `workflow` is one more workflow of a workshop, beside the built-in ones.

It is data, never code: which of the steps this app has it runs, in what order, under which names, what each step's
model is told, where it stops for a person, and the defaults of its input. The steps come from the step set of a
built-in workflow (`steps`), so a new kind of step needs a client release, and that step's code is public. A step keeps
its id wherever it is used: the ids are what the steps' own decisions about where to go next return, and what the app
opens its panels by.

Like every cloud asset it is delivered encrypted, needs the account's entitlement (paid tiers: an active subscription
and a live grant) and is decrypted in memory. The structure of an opened workflow stays in memory while the app runs;
the instructions of its steps are not kept but opened again for each use, so a lapsed subscription stops the next step.
Nothing is written to disk in plain form. The instructions reach the agent command line the user runs, so they are
protected in transit and at rest, not from that agent.

Payload (JSON); every key is required unless it says optional:

    {"format": 2,
     "steps": "model_3d.standard",               # the built-in workflow whose steps it uses
     "stepsVersion": 1,                          # the version of those steps it was made for
     "version": 1,                               # raise it when an unfinished run of the previous one no longer fits
     "stages": [{"id": "...", "label": {...}}],  # label optional for a stage of the step set
     "graphs": {"main": {"entry": "<step>", "nodes": [
         {"id": "<step>", "stage": "<stage>", "next": "<step>" | null,
          "label": {...},                        # optional: another name than the step's own
          "guidance": {"text": "...", "replace": false}}]}},   # optional: added to the step's instructions, or instead
     "keyStops": [...], "everyStops": [...],
     "input": {...}}                             # optional: defaults under the user's own input

A label is a text per interface language; zh-CN and en are required. The name, the description and the price are those
of the catalogue entry. Its `meta` (see `meta_of`) lets the app offer a workflow the account cannot open yet.
`python -m core_daemon.workflow.packs <workflow id>` prints a built-in workflow in this format to start from.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
from typing import Any

from .. import i18n, preset_store
from ..i18n import tr
from ..store import Problem
from . import registry
from .types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

FAMILY = "workflow"
FORMAT = 2
MAX_GUIDANCE = 20_000
END = "__end__"
META = ("domain", "starts", "steps", "stepsVersion", "version")
# Paid workflows are not on sale yet: the app neither lists nor runs them. ASSET_STUDIO_PAID_WORKFLOWS=1 turns them on
# for a trial; set ON_SALE when they are released.
ON_SALE = False

_lock = threading.Lock()
# What was opened: (asset id, version) -> (hash of the payload, structure without instructions), and what was built
# from it for one interface language.
_opened: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
_built: dict[tuple[str, int, str], tuple[str, WorkflowDefinition]] = {}


def enabled() -> bool:
    return ON_SALE or os.environ.get("ASSET_STUDIO_PAID_WORKFLOWS") == "1"


def is_pack(workflow: str) -> bool:
    return workflow.startswith(FAMILY + ".")


def forget() -> None:
    """Drop everything opened so far."""
    with _lock:
        _opened.clear()
        _built.clear()


# ---------------------------------------------------------------- the format


def _bad(message: str) -> Problem:
    return Problem(422, tr("付费工作流的内容无效：{message}", message=message), code="WORKFLOW_PACK_INVALID")


def _object(value: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _bad(f"{where} must be an object")
    unknown, absent = set(value) - {*required, *optional}, set(required) - set(value)
    if unknown:
        raise _bad(f"{where} has unknown keys {sorted(unknown)}; allowed: {sorted((*required, *optional))}")
    if absent:
        raise _bad(f"{where} lacks {sorted(absent)}")
    return value


def _version(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _bad(f"{where} must be a whole number of 1 or more")
    return value


def _label(value: Any, where: str) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) - set(i18n.LOCALES) or not {"zh-CN", "en"} <= set(value) \
            or not all(isinstance(text, str) and text.strip() for text in value.values()):
        raise _bad(f"{where} must hold a text for zh-CN and en, and may for {', '.join(i18n.LOCALES)}")
    return {locale: text.strip() for locale, text in value.items()}


def _stops(value: Any, where: str, nodes: dict[str, NodeSpec]) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _bad(f"{where} must be a list of steps")
    can = {key for key, spec in nodes.items() if spec.review and not spec.hidden}
    wrong = sorted(set(value) - can)
    if wrong:
        raise _bad(f"{where}: nothing to confirm at {wrong}; a stop can be at {sorted(can)}")
    return sorted(set(value))


def _nodes(value: Any, where: str, source: GraphSpec, stages: set[str]) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise _bad(f"{where} must be a list of steps")
    steps = {spec.id: spec for spec in source.nodes}
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        row = _object(item, f"{where}[{index}]", ("id", "stage", "next"), ("label", "guidance"))
        spec = steps.get(row["id"]) if isinstance(row["id"], str) else None
        if spec is None:
            raise _bad(f"{where}[{index}]: no step {row['id']!r} for this graph; it can have {sorted(steps)}")
        at = f"{where}.{spec.id}"
        if any(spec.id == other["id"] for other in rows):
            raise _bad(f"{at} is listed twice")
        if not isinstance(row["stage"], str) or row["stage"] not in stages:
            raise _bad(f"{at}: no stage {row['stage']!r}; the stages are {sorted(stages)}")
        clean = {"id": spec.id, "stage": row["stage"], "next": row["next"]}
        if "label" in row:
            clean["label"] = _label(row["label"], f"{at}.label")
        if "guidance" in row:
            if not spec.guided:
                raise _bad(f"{at} takes no guidance; these steps do: {sorted(k for k, s in steps.items() if s.guided)}")
            given = _object(row["guidance"], f"{at}.guidance", ("text", "replace"))
            text = given["text"].strip() if isinstance(given["text"], str) else ""
            if not text or len(text) > MAX_GUIDANCE or not isinstance(given["replace"], bool):
                raise _bad(f"{at}.guidance needs a text of 1 to {MAX_GUIDANCE} characters and replace true or false")
            clean["guidance"] = {"text": text, "replace": given["replace"]}
        rows.append(clean)
    return rows


def _check_order(where: str, graph: GraphSpec) -> None:
    """Whether the steps can run in this order. A step that decides itself where to go names other steps by id: all of
    them have to be there. What a step reads, a step before it has to write."""
    nodes = {spec.id: spec for spec in graph.nodes}
    leads: dict[str, set[str]] = {}
    for spec in graph.nodes:
        gone = {target for target in (*spec.routes, spec.next) if target and target != END} - set(nodes)
        if gone:
            raise _bad(f"{where}.{spec.id} can go to {sorted(gone)}, which this workflow does not have")
        leads[spec.id] = {target for target in (*spec.routes, spec.next or END) if target}
    starts = {graph.entry, *graph.enters}
    if starts - set(nodes):
        raise _bad(f"{where} can start at {sorted(starts - set(nodes))}, which this workflow does not have")

    def reached(first: set[str], without: str | None = None) -> set[str]:
        found, todo = set(), [key for key in first if key != without]
        while todo:
            key = todo.pop()
            if key not in found:
                found.add(key)
                todo.extend(leads.get(key, set()) - {without})
        return found

    unused = set(nodes) - reached(starts)
    if unused:
        raise _bad(f"{where}: nothing leads to {sorted(unused)}")
    for key, spec in nodes.items():
        if END not in reached({key}):
            raise _bad(f"{where}.{key} never comes to an end")
        before = reached(starts, without=key)
        for name in spec.reads:
            if not any(name in nodes[other].writes for other in before if other != END):
                makers = sorted(other for other, step in nodes.items() if name in step.writes and other != key)
                raise _bad(f"{where}.{key} needs {name!r} from an earlier step"
                           + (f"; {makers} would have to come before it" if makers else "; no step here makes it"))


def _assemble(doc: dict[str, Any], base: WorkflowDefinition, locale: str) -> dict[str, Any]:
    """The parts of the definition that the package decides."""

    def named(label: dict[str, str] | None, own: str) -> str:
        if label is None:
            return own
        return label.get(locale) or label["zh-CN" if locale == "zh-TW" else "en"]

    own_stages = {stage.id: stage.label for stage in base.stages}
    graphs = {}
    for name, graph in doc["graphs"].items():
        steps = {spec.id: spec for spec in base.graphs[name].nodes}
        graphs[name] = dataclasses.replace(base.graphs[name], entry=graph["entry"], nodes=tuple(
            dataclasses.replace(steps[row["id"]], stage=row["stage"], next=row["next"],
                                label=named(row.get("label"), steps[row["id"]].label))
            for row in graph["nodes"]))
    return {
        "graphs": graphs,
        "stages": tuple(StageSpec(s["id"], named(s.get("label"), own_stages.get(s["id"], ""))) for s in doc["stages"]),
        "key_stops": frozenset(doc["keyStops"]), "every_stops": frozenset(doc["everyStops"]),
    }


def steps_fit(steps: str, version: int) -> str:
    """Whether this app has the step set at that version: "ok", "client_outdated" or "pack_outdated"."""
    base = registry.find(steps)
    if base is None or version > base.version:
        return "client_outdated"
    return "ok" if version == base.version else "pack_outdated"


def parse(raw: bytes) -> dict[str, Any]:
    """The checked payload. Raises Problem(422, WORKFLOW_PACK_INVALID) naming what is wrong, or a 409 when the app and
    the package are not of the same version."""
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _bad(f"not JSON ({exc})") from None
    if not isinstance(doc, dict) or isinstance(doc.get("format"), bool) or not isinstance(doc.get("format"), int):
        raise _bad(f"format must be {FORMAT}")
    newer = Problem(409, tr("这个工作流需要新版客户端，请先更新 AssetStudio"), code="WORKFLOW_PACK_NEEDS_UPDATE")
    if doc["format"] > FORMAT:
        raise newer
    if doc["format"] < FORMAT:
        raise _bad(f"format must be {FORMAT}")
    _object(doc, "the package", ("format", "steps", "stepsVersion", "version", "stages", "graphs", "keyStops", "everyStops"),
            ("input",))
    if not isinstance(doc["steps"], str) or is_pack(doc["steps"]):
        raise _bad("steps must name a built-in workflow")
    fits = steps_fit(doc["steps"], _version(doc["stepsVersion"], "stepsVersion"))
    if fits == "client_outdated":
        raise newer
    if fits == "pack_outdated":
        raise Problem(409, tr("这个工作流还没有适配当前版本的客户端，暂时不能用"), code="WORKFLOW_PACK_OUTDATED")
    base = registry.get(doc["steps"])

    if not isinstance(doc["stages"], list) or not doc["stages"]:
        raise _bad("stages must be a list")
    own_stages = {stage.id for stage in base.stages}
    stages: list[dict[str, Any]] = []
    for index, item in enumerate(doc["stages"]):
        stage = _object(item, f"stages[{index}]", ("id",), ("label",))
        if not isinstance(stage["id"], str) or not stage["id"] or any(stage["id"] == s["id"] for s in stages):
            raise _bad(f"stages[{index}].id must be a text no other stage has")
        if "label" not in stage and stage["id"] not in own_stages:
            raise _bad(f"stages[{index}] needs a label; without one it can be {sorted(own_stages)}")
        stages.append({"id": stage["id"], **({"label": _label(stage["label"], f"stages[{index}].label")}
                                           if "label" in stage else {})})

    if not isinstance(doc["graphs"], dict) or set(doc["graphs"]) - set(base.graphs) or base.main not in doc["graphs"]:
        raise _bad(f"graphs must hold {base.main!r} and may hold only {sorted(base.graphs)}")
    graphs: dict[str, dict[str, Any]] = {}
    for name, value in doc["graphs"].items():
        graph = _object(value, f"graphs.{name}", ("entry", "nodes"))
        if not isinstance(graph["entry"], str):
            raise _bad(f"graphs.{name}.entry must be a step")
        graphs[name] = {"entry": graph["entry"], "nodes": _nodes(
            graph["nodes"], f"graphs.{name}", base.graphs[name], {s["id"] for s in stages})}
        steps = {spec.id: spec for spec in base.graphs[name].nodes}
        for row in graphs[name]["nodes"]:
            spec = steps[row["id"]]
            if row["next"] is not None and not isinstance(row["next"], str):
                raise _bad(f"graphs.{name}.{spec.id}.next must be a step or null")
            if spec.next in spec.routes and row["next"] != spec.next:
                raise _bad(f"graphs.{name}.{spec.id} goes to {spec.next!r} by itself; its next cannot be another step")
    for name, graph in base.graphs.items():
        if name == base.main or not graph.parent_node:
            continue
        launched = any(row["id"] == graph.parent_node for row in graphs[base.main]["nodes"])
        if launched != (name in graphs):
            raise _bad(f"graphs.{name} belongs to the step {graph.parent_node!r}: a workflow has both or neither")
    used = {row["stage"] for graph in graphs.values() for row in graph["nodes"]}
    if used != {s["id"] for s in stages}:
        raise _bad(f"no step is in the stages {sorted({s['id'] for s in stages} - used)}")

    picked = {row["id"]: spec for name, graph in graphs.items() for row in graph["nodes"]
              for spec in base.graphs[name].nodes if spec.id == row["id"]}
    given = doc.get("input", {})
    if not isinstance(given, dict):
        raise _bad("input must be an object of input defaults")
    clean = {"format": FORMAT, "steps": base.id, "stepsVersion": base.version, "version": _version(doc["version"], "version"),
             "stages": stages, "graphs": graphs, "keyStops": _stops(doc["keyStops"], "keyStops", picked),
             "everyStops": _stops(doc["everyStops"], "everyStops", picked), "input": given}
    for name, graph in _assemble(clean, base, i18n.SOURCE_LOCALE)["graphs"].items():
        _check_order(f"graphs.{name}", graph)
    return clean


def meta_of(doc: dict[str, Any]) -> dict[str, Any]:
    """What the catalogue entry of a package has to carry in its `meta`: where the app offers it and whether it fits."""
    base = registry.get(doc["steps"])
    return {"domain": base.domain, "starts": base.starts, "steps": doc["steps"], "stepsVersion": doc["stepsVersion"],
            "version": doc["version"]}


def outline(workflow: str) -> dict[str, Any]:
    """A built-in workflow in the package format: the same steps in the same order, with nothing added."""
    base = registry.get(workflow)
    return {
        "format": FORMAT, "steps": base.id, "stepsVersion": base.version, "version": 1,
        "stages": [{"id": stage.id} for stage in base.stages],
        "graphs": {name: {"entry": graph.entry, "nodes": [{"id": spec.id, "stage": spec.stage, "next": spec.next}
                                                        for spec in graph.nodes]} for name, graph in base.graphs.items()},
        "keyStops": sorted(base.key_stops), "everyStops": sorted(base.every_stops), "input": {},
    }


# ---------------------------------------------------------------- the account's workflows


def _entries() -> list[dict[str, Any]]:
    """The last catalogue seen here, without asking the cloud."""
    return preset_store.remembered(FAMILY) if enabled() else []


def _text(entry: dict[str, Any], field: str) -> str:
    texts = entry.get("i18n") or {}
    locale = i18n.current_locale()
    for candidate in (locale, "zh-CN" if locale == "zh-TW" else "en", "zh-CN"):
        found = (texts.get(candidate) or {}).get(field)
        if found:
            return str(found)
    return ""


def name_of(workflow: str) -> str | None:
    """The name of a paid workflow from the last catalogue seen here, or None."""
    return next((_text(e, "name") or None for e in _entries() if e["id"] == workflow), None)


def may_continue(workflow: str, version: int) -> bool:
    """For lists: whether a run of this version could go on, as far as it is known without opening the workflow.
    Going on opens it and says what is in the way."""
    return opened(workflow, version) is not None or any(e["id"] == workflow and (e.get("meta") or {}).get("version") == version for e in _entries())


def offers(*, refresh: bool = False) -> dict[str, Any]:
    """The paid workflows for the workshops' pickers: {"enabled", "workflows", "skipped"}. `fits` is what `steps_fit`
    says; `skipped` counts catalogue entries whose `meta` this app cannot read."""
    if not enabled():
        return {"enabled": False, "workflows": [], "skipped": 0}
    registry.load_builtin()
    entries = preset_store.catalog(FAMILY, refresh=refresh) if preset_store.signed_in() \
        else preset_store.public_catalog(FAMILY, refresh=refresh)
    rows, skipped = [], 0
    for entry in entries:
        meta = entry.get("meta")
        if not isinstance(meta, dict) or not all(isinstance(meta.get(key), str) and meta[key] for key in META[:3]) \
                or not all(type(meta.get(key)) is int for key in META[3:]):
            skipped += 1
            continue
        rows.append({
            "id": entry["id"], "assetId": entry["id"], "domain": meta["domain"], "starts": meta["starts"],
            "version": meta["version"], "name": _text(entry, "name") or entry["id"],
            "description": _text(entry, "description"), "i18n": entry.get("i18n") or {},
            "fits": steps_fit(meta["steps"], meta["stepsVersion"]), "steps": meta["steps"],
            **{key: entry.get(key) for key in ("tier", "price", "yourPrice", "planFree", "access", "state", "unlocked",
                                               "subscriptionRequired", "subscriptionLapsed", "progress")},
        })
    return {"enabled": True, "workflows": rows, "skipped": skipped}


def _open(workflow: str) -> tuple[str, dict[str, Any]]:
    if not enabled():
        raise registry.unknown(workflow)
    raw = preset_store.open(workflow, purpose="internal")
    return hashlib.sha256(raw).hexdigest(), parse(raw)


def _changed() -> Problem:
    return Problem(409, tr("这个运行是用另一个版本的工作流做的，不能接着做；请重新开始一次"), code="WORKFLOW_VERSION_CHANGED")


def _build(workflow: str, version: int) -> WorkflowDefinition:
    locale = i18n.current_locale()
    with _lock:
        digest, doc = _opened[(workflow, version)]
        cached = _built.get((workflow, version, locale))
    if cached and cached[0] == digest:
        return cached[1]
    base = registry.get(doc["steps"])
    entry = next((e for e in _entries() if e["id"] == workflow), {})
    own = base.prepare

    def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
        data = {**doc["input"], **raw}
        return own(store, data) if own else data

    defn = dataclasses.replace(
        base, id=workflow, label=_text(entry, "name") or workflow, summary=_text(entry, "description"),
        version=version, default=False, prepare=prepare, **_assemble(doc, base, locale))
    with _lock:
        _built[(workflow, version, locale)] = (digest, defn)
    return defn


def definition(workflow: str, version: int | None = None, *, live: bool = False) -> WorkflowDefinition:
    """The paid workflow, opened through the preset store: that checks the account's entitlement. `version` asks for the
    one a run was made with; it is taken from memory when it was opened before, unless `live`."""
    registry.load_builtin()
    with _lock:
        known = version is not None and (workflow, version) in _opened
    if live or not known:
        digest, doc = _open(workflow)
        if version is not None and doc["version"] != version:
            raise _changed()
        version = doc["version"]
        for graph in doc["graphs"].values():
            for row in graph["nodes"]:
                row.pop("guidance", None)
        with _lock:
            _opened[(workflow, version)] = (digest, doc)
    return _build(workflow, version)


def opened(workflow: str, version: int) -> WorkflowDefinition | None:
    """That version if this process opened it before, else None. Asks nobody."""
    with _lock:
        found = enabled() and (workflow, version) in _opened
    return _build(workflow, version) if found else None


def for_current_node(base: str) -> str:
    """The instructions of the step executing here: `base`, with what the run's paid workflow adds to it or puts in its
    place. Unchanged outside a run and in a run of a built-in workflow."""
    from . import gates

    try:
        ctx = gates.context()
    except RuntimeError:
        return base
    if not is_pack(ctx.workflow_id):
        return base
    doc = _open(ctx.workflow_id)[1]
    if doc["version"] != (ctx.records.run(ctx.run_id) or {}).get("workflow_version"):
        raise _changed()
    section = next((row["guidance"] for graph in doc["graphs"].values() for row in graph["nodes"]
                    if row["id"] == ctx.node_id and "guidance" in row), None)
    if section is None:
        return base
    if section["replace"] or not base:
        return section["text"]
    return base + "\n\n" + section["text"]


if __name__ == "__main__":
    import sys

    registry.load_builtin()
    if len(sys.argv) != 2:
        sys.exit("usage: python -m core_daemon.workflow.packs <workflow id>, one of " + ", ".join(d.id for d in registry.all()))
    print(json.dumps(outline(sys.argv[1]), ensure_ascii=False, indent=2))
