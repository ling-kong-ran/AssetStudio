"""Of a change to a design, the parts that do not take the effect farther from fixed pictures, within limits that a person or the design has
set for each of them (against.snapshots). Nothing here knows what a part shows or is meant for: a part is what vfx/parts.py takes for one."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..const import const, shown as shown_limit
from ..formats import SpecError
from ..i18n import tr
from . import against, meshes, parts, stage


@dataclass
class Sifted:
    graph: dict[str, Any]
    parts: int  # in the change
    # {"change": a part as parts.FORMAT says it, "farther": by how much more the limits are exceeded with it}
    left: list[dict[str, Any]] = field(default_factory=list)


def singles(change: dict[str, Any]) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """A change as changes of one part each, with the layer when it is one. The order of the parts is not among them."""
    for name in parts.NAMED:
        for one, value in change.get(name, {}).items():
            yield None, {name: {one: value}}
    for one, value in change.get("design", {}).items():
        yield None, {"design": {one: value}}
    for name in parts.LISTS:
        for row in change.get(name, []):
            yield row["id"] if name == "layers" else None, {name: [row]}
    for name, gone in change.get("remove", {}).items():
        for one in gone:
            yield one if name == "layers" else None, {"remove": {name: [one]}}


def _back(part: dict[str, Any], old: dict[str, Any]) -> dict[str, Any] | None:
    """The part as it was in the `old` design. None: a field that it did not have cannot be taken away again."""
    (name, value), = part.items()
    if name == "design":
        return {name: {one: old["design"][one] for one in value}} if all(one in old["design"] for one in value) else None
    name, ids = next(iter(value.items())) if name == "remove" else (name, _called(part))
    held = parts.rows(old, name)
    was = [row for row in held if row["id"] in ids] if name in parts.LISTS else {one: held[one] for one in ids if one in held}
    return {name: was} if was else {"remove": {name: list(ids)}}


def _called(part: dict[str, Any]) -> list[str]:
    """The id or name of what a part puts into the design."""
    return [one["id"] if isinstance(one, dict) else one for name in (*parts.LISTS, *parts.NAMED) for one in part.get(name, [])]


def snapshots(old, new, checks, stills, make, *, check_cancelled, log):
    """Remove harmful edits against the original fixed frames, keeping a real new proposal.
    A fully rejected change remains a measured draft. Only a person may restore an older version."""
    edits = list(singles(parts.between(old, new)))
    if len(edits) < 2:
        return Sifted(new, len(edits))
    current = make(new)
    begun = time.monotonic()
    with stage.stage(effects=[stage.Effect(current.pack())], check_cancelled=check_cancelled) as shot:
        def score():
            rows = against.snapshots(checks, stills, shot)
            failed = sum(r["required"] and r["status"] != "passed" for r in rows)
            distance = sum(max(0, r["measured"].get(k, 1) - limit) for r in rows for k, limit in r["limits"].items())
            return failed, distance

        best, graph, rejected = score(), new, []
        for i, (_, edit) in enumerate(edits):
            check_cancelled()
            if time.monotonic() - begun > const("wait.effect_parts"):
                log(tr("逐项比较的时间不够，有 {count} 处修改没有复查。想复查，可以在「设置 → 运行限制」里把「{limit}」改长",
                       count=str(len(edits) - i), limit=shown_limit("wait.effect_parts")))
                break
            reverse = _back(edit, old)
            if not reverse:
                continue
            candidate, wrong = parts.put(reverse, graph)
            if wrong or not parts.between(old, candidate):
                continue
            # Reversing a layer can bring back a mesh that only the older version contains.
            meshes.include({"meshes": meshes.merged(old.get("meshes", {}), new.get("meshes", {}))}, candidate)
            try:
                compiled = make(candidate)
            except SpecError:
                continue  # This edit cannot be removed on its own.
            shot.change(stage.Effect(compiled.pack()))
            result = score()
            if result < best:
                rejected.append({"change": edit, "farther": best[1] - result[1]})
                best, graph = result, candidate
        return Sifted(graph, len(edits), rejected)
