"""The public part of a package: what the page, an external agent and the runtime need of a workflow that nobody has opened yet.

It holds no text of the package, no setting, no condition and no script. The one exception is `outcome`, which is public so that the
result of a run can be read without the package."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from ..kinds.base import Needs
from . import types as t, values as v
from .flow import Flow, StepSpec, World
from .read import FORMAT, Package, lets_out


def front(package: Package) -> dict[str, Any]:
    """Plain JSON:

    - `format`, `domain`, `promptField`, `kinds`, `operations`, `workflows`, `platforms`, `modules`, `stages`, `outcome` as written
    - `input`: the start form, with the named types put in their places
    - `graphs`: name -> `entry` (the steps it can begin with) and `steps`, each with `id`, `kind`, `stage`, `label`, `leads` (steps, null
      for the end), `stop` ("key", "every", "always", or null when it asks nobody), `reads` ("note", "items": what is said to it on
      the way back), `runs` (the graphs it starts) and `exports` (it, or a run it starts, lets something of the result out)
    - `cloud`: `first` (steps before which nothing of worth is made) and `steps`: id -> `calculation`, `sends`, and in `values`
      for every value that is sent where it comes from ("input.<field>" or the id of a step)
    - `needs`: what has to be set up, for the choices of the form (`needs_for`)
    """
    main = package.flows["main"]
    return {
        "format": FORMAT, "domain": package.domain, "promptField": package.prompt_field, **package.versions,
        "platforms": list(package.platforms), "modules": list(package.modules),
        "input": {name: one.written() for name, one in package.form.items()},
        "stages": [{"id": stage.id, "label": dict(stage.label)} for stage in package.stages],
        "graphs": {name: {"entry": _targets(graph.entry), "steps": [_step(step, package) for step in graph.steps.values()]}
                   for name, graph in package.graphs.items()},
        "cloud": {"first": _first(main), "steps": {
            step.id: _sent(step) for graph in package.graphs.values() for step in graph.steps.values() if step.kind.on_server}},
        "needs": [{"when": _choices(package, world), "needs": [list(group) for group in needs]} for world, needs in _by_choice(package, main)],
        "outcome": package.outcome.raw,
    }


def _targets(ways: Iterable[Any]) -> list[str | None]:
    return list(dict.fromkeys(there for way in ways for there in way.leads()))


def _step(step: StepSpec, package: Package) -> dict[str, Any]:
    said = {path[1] for path in step.read() if path[0] == "back" and len(path) > 1}
    if any(path == ("back",) for path in step.read()):
        said = {"note", "items"}
    return {"id": step.id, "kind": step.kind.name, "stage": step.stage, "label": dict(step.label), "leads": _targets(step.ways),
            "stop": step.kind.stop(step.written), "reads": sorted(said),
            "runs": list(dict.fromkeys(name for name in step.kind.runs(step.written) if name)), "exports": lets_out(step, package.graphs)}


def _first(flow: Flow) -> list[str]:
    clouds = {name for name, step in flow.graph.steps.items() if step.kind.on_server}
    return [name for name in flow.graph.steps if name in clouds
            and any(name in places and not (clouds - {name}) & places[name].sure for places in flow.places)]


def _sent(step: StepSpec) -> dict[str, Any]:
    fields = step.written.nodes["values"].fields
    return {"calculation": step.written.plain("calculation"), "sends": dict(step.written.nodes["sends"].texts),
            "values": {name: sorted({".".join(path[:2]) if path[0] == "input" else path[0] for path in v.paths(v.nodes(node))})
                       for name, node in fields.items()}}


# ---------------------------------------------------------------- what has to be set up

def _needs(package: Package, flow: Flow, places: Iterable[str]) -> Needs:
    """Of the steps that can be reached, with those of the graphs they run."""
    found: dict[tuple[str, ...], None] = {}
    for name in places:
        step = flow.graph.steps[name]
        found.update(dict.fromkeys(step.kind.needs(package.results.written(flow.graph.name, name))))
        for child in {child for child in step.kind.runs(step.written) if child}:
            below = package.flows[child]
            found.update(dict.fromkeys(_needs(package, below, sorted(set().union(*below.places)))))
    return tuple(sorted(found))


def _by_choice(package: Package, flow: Flow) -> list[tuple[World, Needs]]:
    """The needs for every combination of the choices that make a difference for them."""
    rows = [(world, _needs(package, flow, sorted(places))) for world, places in zip(flow.worlds, flow.places)]
    for path in list(rows[0][0]):
        without: dict[tuple[int, ...], tuple[World, set[Needs]]] = {}
        for world, needs in rows:
            rest = {name: cell for name, cell in world.items() if name != path}
            without.setdefault(tuple(map(id, rest.values())), (rest, set()))[1].add(needs)
        if all(len(needs) == 1 for _, needs in without.values()):
            rows = [(world, needs.pop()) for world, needs in without.values()]
    return rows


def _choices(package: Package, world: World) -> dict[str, Any]:
    fields = {path.removeprefix("input."): cell for path, cell in world.items()}
    return {name: _choice(package.form[name].type, cell) for name, cell in fields.items()}


def _choice(kind: t.Type, cell: t.Type) -> dict[str, Any]:
    """In the words of a condition. With `in`, null stands for a field that is left empty."""
    if kind.enum is None and kind.kind != "boolean":
        return {"given": not t.always_empty(cell)}
    return {"in": [*(cell.enum or ()), *([None] if cell.null else [])]}


def needs_for(front: Mapping[str, Any], given: Mapping[str, Any]) -> list[list[str]]:
    """What has to be set up for a run with this form, which has to be complete: groups of which any one will do."""
    def fits(name: str, choice: Mapping[str, Any]) -> bool:
        value = given[name]
        return (not t.empty(value)) == choice["given"] if "given" in choice else any(t.same(value, one) for one in choice["in"])

    return next(one["needs"] for one in front["needs"] if all(fits(name, choice) for name, choice in one["when"].items()))


def always_needed(front: Mapping[str, Any]) -> Needs:
    """What has to be set up whatever is chosen."""
    every = [{tuple(group) for group in one["needs"]} for one in front["needs"]]
    return tuple(sorted(set.intersection(*every)))
