"""Words and pictures to a design. One path for new effects and for changes to existing ones.

The model that designs gets the chapter about the format, the format written out from schema.py, the request, the current design
and pictures: references and, for a change, how the effect looks now. What it returns is checked and
compiled; every problem goes back to it at once. Nothing is guessed or repaired here.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from typing import Any

from .. import designing, input_checks, vfx_textures
from ..i18n import current_locale, tr
from ..store import Problem
from . import against, cutout, gas, measure, native, parts, schema
from .compile import compile_design
from .schema import CATEGORIES, TEXTURE, SpecError, contract, problems

FIELDS = {"title", "category", "beats", "graph"}
VIEW = {"down": (-20, 90), "width": (0.5, 200), "aim": (-5, 50)}  # how a reference video was filmed, next to `part`
PART = 0.1  # smallest side of the part of a picture that counts
BLANK = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAG7buVgAAAABJRU5ErkJggg=="


@dataclass(frozen=True)
class Sheet:
    """A further sheet of pictures beside the first one: the name of its file, what it shows, for the model, and its PNG."""

    name: str
    shows: str
    png: bytes


GUIDE = "assetstudio-vfx/design"  # the skill the design step declares (workflow/graphs/vfx.py)
TOOLS = ("work on effects as they stand in the scene: placing, moving, turning, scaling, timing, showing, copying, unlocking or removing one, "
         "binding it to something, or exporting it")


def without_pictures(graph):
    """A design as text: the bytes of its textures say nothing to a language model."""
    out = copy.deepcopy(graph)
    for entry in (out.get("textures") or {}).values():
        entry.pop("url", None)
    return out


def to_simulate(graph) -> list[str]:
    """The gases of a design whose recording is not on this computer yet. Its textures may still have to be drawn."""
    return gas.missing(compile_design(with_blanks(graph)).header["gases"])


def unsimulated(graph) -> list[str]:
    """What keeps this computer from showing the gases of a design, in words. The design is as good as anywhere."""
    try:
        gas.check(to_simulate(graph), again=True)
    except Problem as exc:
        return [str(exc)]
    return []


def missing_textures(graph) -> dict[str, str]:
    """Textures the design asks for that have not been drawn yet: name to what they show."""
    return {name: entry["prompt"] for name, entry in (graph.get("textures") or {}).items() if "url" not in entry}


def undrawn(graph) -> dict[str, Any]:
    """The entries that have no picture anywhere, neither in the design nor under a `textureId`. It may be any answer."""
    entries = graph.get("textures")
    return {name: entry for name, entry in entries.items() if isinstance(entry, dict) and "url" not in entry and "textureId" not in entry} if isinstance(entries, dict) else {}


def _instruction(guidance, prompt, *, category, color, points, bodies, markers, revision, previous, own, tools, labels, sheets, filmed, film, brief, found, counted, view, shown):
    job = {"request": prompt or None, "category": category, "mainColour": color, "pictures": labels}
    if sheets:
        job["morePictures"] = {one.name: one.shows for one in sheets}
    if points:
        job["requiredPoints"] = list(points)
    if bodies:
        job["requiredBodies"] = list(bodies)
    if markers:
        job["requiredMarkers"] = list(markers)
    if brief:
        job["projectBrief"] = brief
    if previous is not None:
        job.update(change=revision, currentDesign=without_pictures(previous))
        if found:
            job["measuredProblems"] = list(found)
    ask_checks = counted.get("stills") and not counted.get("referenceChecks")
    job.update(counted)
    if view:
        job["view"] = view
    return "\n".join([
        "Design a real-time game effect. Answer with one JSON object and nothing else. Use no tools, files or commands.",
        designing.look([*labels, *(one.name for one in sheets)]),
        guidance,
        "# Format",
        contract(),
        "If componentContract is present, keep its shared design exactly (including phases, seed, markers, points and bodies). "
        "Produce only the assigned layers, in order. Do not reproduce upstream effects. Use their actual dimensions, poses "
        "and timing for synchronization. The complete output is checked again in composition." if counted.get("componentContract") else "",
        "components says which component every layer belongs to, and which components are also delivered by themselves (outputs), each of these "
        "as a design of its own: it has to keep a layer and to work without the others. The answer's components names the component of every new layer." if counted.get("components") else "",
        "referenceChecks is fixed, do not change the target, framing, time, mask or criteria. Each check sheet shows reference, "
        "actual and unaligned difference top to bottom. Correct failed metrics and preserve successful ones." if counted.get("referenceChecks") else "",
        "# Answer",
        '{"title": short name in ' + ("the language of the request, " if prompt else f"{current_locale()}, ") +
        f'"category": {" | ".join(json.dumps(c, ensure_ascii=False) for c in CATEGORIES)}, '
        '"beats": [{"phase": id, "frame": integer inside that phase, "shows": what is seen at that moment and what becomes of it until the next}, '
        'one or more; a picture is taken of each], '
        + ('"view": {"part": [left, top, right, bottom] of the part of the reference video that shows the wanted effect, as shares of its '
           'picture from the top left corner: [0, 0, 1, 1] unless there are borders, captions or other pictures beside it, '
           '"down": degrees the camera looks down there, "width": metres that part covers from left to right at the effect, '
           '"aim": metres above the ground at the centre of that part, "quiet": a second at which the reference video shows the place with nothing '
           'of the effect in it, null when it never does}, measured on people and objects in it, '
           if filmed else "")
        + (f'"closer": [[from, to], ...] the stretches of the reference video, in seconds, that you want to see picture by picture beside your design; '
           f'{against.CLOSE} pictures are shared among them, [] leaves them to the stretches in which most changes, ' if film else "")
        + ('"referenceChecks": ' + schema.words(schema.STILL_CHECKS, 1) + ', ' if ask_checks else "")
        + ('"components": {id of a layer that components.layers does not name: id of a component}, {} without a new layer, ' if counted.get("components") else "")
        + '"graph": ' + ("the design}" if previous is None else f"{parts.FORMAT}}}"),
        "A category or mainColour that is not null is fixed by the user.",
        "" if shown else "There is no reference that a texture can be painted after: leave `reference` out.",
        "requiredPoints, requiredBodies and requiredMarkers are names the game refers to: design.points, design.bodies and design.markers must have them."
        if points or bodies or markers else "",
        "The effect is delivered for the engines in gameEngines. The players there cannot show a layer on a model of `bodies`, nor particles that leave one."
        if counted.get("gameEngines") else "",
        measure.HELP if counted.get("measured") else "",
        *(text for name, text in against.HELP.items() if counted.get(name)),
        designing.only(own) if own is not None else "",
        designing.by_tools(TOOLS) if tools else "",
        "" if prompt else "There is no request in words: design the effect that the pictures marked REFERENCE show.",
        *designing.task(job),
    ])


def _view(view, film):
    if not isinstance(view, dict) or set(view) != {"part", *VIEW, "quiet"}:
        return [SpecError("view", f"需要且只能有 part, {', '.join(VIEW)}, quiet")]
    if view["quiet"] is not None and (type(view["quiet"]) not in (int, float) or not 0 <= view["quiet"] <= film):
        return [SpecError("view.quiet", f"需要 0 到 {film:g} 的秒数，没有这样的时刻时写 null")]
    part = view["part"]
    if (not isinstance(part, list) or len(part) != 4 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in part)
            or min(part[2] - part[0], part[3] - part[1]) < PART):
        return [SpecError("view.part", f"需要 [左, 上, 右, 下]，都在 0 到 1 之间，宽和高至少 {PART}")]
    return [SpecError(f"view.{key}", f"需要 {low} 到 {high} 的数字") for key, (low, high) in VIEW.items()
            if type(view[key]) not in (int, float) or not low <= view[key] <= high]


def _closer(rows, film):
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != 2 or any(type(v) not in (int, float) for v in row)
                                         or not 0 <= row[0] < row[1] or row[0] > film for row in rows):
        return [SpecError("closer", f"需要 [[开始, 结束], ...]，单位秒，开始小于结束，都在 0 到 {film:g} 之间")]
    return []


def _beside(graph, own):
    """A design as text without the textures that only its marked layers use: these belong to the mark."""
    used = {((layer.get("look") or {}).get("mask") or {}).get("texture") for layer in graph["layers"] if layer["id"] not in own}
    return {**without_pictures(graph), "textures": {name: entry for name, entry in (without_pictures(graph).get("textures") or {}).items() if name in used}}


def strayed(before, after, own):
    """What differs between two designs beside the marked layers."""
    wrong, _ = designing.outside({"design": _beside(settled(after), own)}, _beside(settled(before), own), own, "id")
    return [error.path for error in wrong]


def _answer(raw, previous, category, color, points, bodies, markers, filmed, film, own, tools, shown, counted, paid=False):
    """The checked parts of an answer, and what is wrong with it. `paid`: its notes are kept as they are, so they name no layer."""
    if tools and designing.for_tools(raw):
        return {"tools": designing.for_tools(raw)}, []
    fields = FIELDS | ({"view"} if filmed else set()) | ({"closer"} if film else set())
    if counted.get("stills") and not counted.get("referenceChecks"):
        fields.add("referenceChecks")
    if counted.get("components"):
        fields.add("components")
    if not isinstance(raw, dict) or set(raw) - ({"outside"} if own is not None else set()) != fields:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(fields))}")]
    wrong = [*(_view(raw["view"], film) if filmed else []), *(_closer(raw["closer"], film) if film else [])]
    if not isinstance(raw["title"], str) or not raw["title"].strip():
        wrong.append(SpecError("title", "需要名称"))
    if raw["category"] not in CATEGORIES or category not in (None, raw["category"]):
        wrong.append(SpecError("category", f"需要 {category or ' 或 '.join(CATEGORIES)}"))
    if previous is None:
        graph = copy.deepcopy(raw["graph"])
        if not isinstance(graph, dict):
            return None, [*wrong, SpecError("graph", "需要对象")]
    else:
        graph, misplaced = parts.put(raw["graph"], previous)
        wrong += misplaced
        if graph is None:
            return None, wrong
    wrong += _textures(graph, previous)
    if not any(one.path.startswith("view") for one in wrong):  # the places are measured on its part
        wrong += cutout.problems(undrawn(graph), replace(shown, view=raw["view"]) if shown and filmed else shown)
    if previous is not None:
        wrong += _keep_locked(graph, previous)
    if color is not None and isinstance(graph.get("design"), dict) and graph["design"].get("color") != color:
        wrong.append(SpecError("design.color", f"用户指定了主色 {color}"))
    drawn = with_blanks(graph)
    wrong += problems(drawn) if previous is None else [parts.named(one, graph) for one in problems(drawn)]
    notes, beside = [], []
    if not wrong:
        try:
            header = compile_design(nameless(drawn) if paid else drawn).header
            notes = header["notes"]
            if counted.get("stills"):
                schema.still_checks(raw.get("referenceChecks", counted.get("referenceChecks")), counted["stills"], graph, header)
            if contract_ := counted.get("componentContract"):
                if graph["design"] != contract_["design"]:
                    wrong.append(SpecError("design", "需要保持 componentContract.design"))
                if [row["id"] for row in graph["layers"]] != contract_["layers"]:
                    wrong.append(SpecError("layers", "需要保持 componentContract.layers 顺序和标识"))
            if made_of := counted.get("components"):
                wrong += _joined(raw["components"], graph, made_of)
                if not wrong:
                    alone(drawn, {**made_of["layers"], **raw["components"]}, made_of["outputs"])
        except SpecError as exc:
            wrong.append(exc if previous is None else parts.named(exc, graph))
    if not wrong:
        wrong += _beats(raw["beats"], graph["design"]["phases"]) + _to_draw(graph)
        if counted.get("gameEngines"):
            wrong += [SpecError(f"layers.{ident}", "要交付给游戏引擎，引擎里的播放器还不能把图层放在外部模型的表面上，也不能让粒子从它的表面出发") for ident in native.unported(graph)]
        for key, wanted in (("points", points), ("bodies", bodies), ("markers", markers)):
            wrong += [SpecError(f"design.{key}", f"需要名为 {name} 的一项") for name in wanted if name not in graph["design"].get(key, {})]
    if not wrong and own is not None:
        wrong, beside = designing.outside({"design": _beside(graph, own), "outside": raw.get("outside")}, _beside(previous, own), own, "id")
        if beside and paid:  # the reason is free text and may name a layer
            beside = [tr("选中的部分之外还改了 {n} 处。这是付费特效，运行记录里不写改了哪些图层", n=len(strayed(previous, graph, own)))]
    if wrong:
        return None, wrong
    return dict(referenceChecks=raw.get("referenceChecks"), components=raw.get("components"), title=raw["title"].strip(), category=raw["category"], beats=raw["beats"], graph=graph, notes=notes, beside=beside, view=raw.get("view"), closer=raw.get("closer", [])), []


def _joined(named, graph, made_of):
    """Whether every new layer of a design made of components is given to one of them."""
    new = [layer["id"] for layer in graph["layers"] if layer["id"] not in made_of["layers"]]
    known = list(dict.fromkeys(made_of["layers"].values()))
    if not isinstance(named, dict) or set(named) != set(new):
        return [SpecError("components", f"需要且只能有新图层 {', '.join(new) or '（没有新图层，写 {}）'}")]
    return [SpecError(f"components.{ident}", f"需要 {' 或 '.join(known)}") for ident, part in named.items() if part not in known]


def alone(graph, belongs, outputs):
    """The components that are delivered by themselves: output id to its design. `belongs`: layer id to the component it is part of."""
    out = {}
    for output in outputs:
        layers = [layer for layer in graph["layers"] if belongs[layer["id"]] in output["components"]]
        if not layers:
            raise SpecError("layers", f"单独交付的 {output['id']} 至少要有一个图层")
        used = {(layer.get("look") or {}).get("mask", {}).get("texture") for layer in layers}
        textures = {name: row for name, row in (graph.get("textures") or {}).items() if name in used}
        out[output["id"]] = dict(version=graph["version"], design=graph["design"], layers=layers, textures=textures)
        try:
            compile_design(out[output["id"]])
        except SpecError as exc:
            raise SpecError("layers", f"单独交付的 {output['id']} 不能单独成立：{parts.named(exc, out[output['id']])}") from exc
    return out


def _textures(graph, previous):
    """Drawn textures of the current design keep their picture; new ones only have a description so far."""
    entries = graph.get("textures")
    if entries is None:
        return []
    if not isinstance(entries, dict):
        return [SpecError("textures", "需要对象")]
    wrong, known = [], (previous or {}).get("textures") or {}
    for name, entry in entries.items():
        if entry == known.get(name):
            continue  # the answer left it alone, so it is here with its picture
        if not isinstance(entry, dict) or not isinstance(entry.get("prompt"), str) or not entry["prompt"].strip():
            wrong.append(SpecError(f"textures.{name}", "需要 prompt"))
        elif extra := sorted(set(entry) - {*TEXTURE, "textureId"}):
            wrong.append(SpecError(f"textures.{name}", f"不认识的字段 {', '.join(extra)}；可用 {', '.join(TEXTURE)}"))
        elif name in known and all(known[name].get(key) == entry.get(key) for key in TEXTURE):
            entries[name] = copy.deepcopy(known[name])
        else:
            entries[name] = {key: entry[key] for key in TEXTURE if entry.get(key) is not None}
            entries[name]["prompt"] = entry["prompt"].strip()
    return wrong


def _to_draw(graph):
    """A picture can only be ordered for a texture that layers use, all with one layout of frames."""
    wrong = []
    for name in missing_textures(graph):
        if "textureId" in graph["textures"][name]:
            continue  # it has its picture already
        try:
            vfx_textures.asked_of(graph["layers"], name)
        except Problem as exc:
            wrong.append(SpecError(f"textures.{name}", str(exc)))
    return wrong


def settled(graph):
    """A finished design. Where its pictures were painted after means nothing away from the references of the run."""
    out = copy.deepcopy(graph)
    for entry in (out.get("textures") or {}).values():
        entry.pop("reference", None)
    return out


def with_blanks(graph):
    out = dict(graph)
    if isinstance(graph.get("textures"), dict):
        out["textures"] = {name: entry if not isinstance(entry, dict) or "url" in entry else {**entry, "url": BLANK}
                           for name, entry in graph["textures"].items()}
    return out


def nameless(graph):
    """A design whose layers are called by their number: what is said about a paid one is kept in the clear, its layers are not."""
    return {**graph, "layers": [{**layer, "name": f"#{number}"} for number, layer in enumerate(graph["layers"], 1)]}


def _keep_locked(graph, previous):
    """What the user locked comes back exactly as it was."""
    wrong = []
    design = graph.get("design")
    if isinstance(design, dict):
        locks = previous["design"].get("locks") or []
        if locks:
            design["locks"] = list(locks)
        for key in locks:
            if key in previous["design"]:
                design[key] = copy.deepcopy(previous["design"][key])
            else:
                design.pop(key, None)  # locked while there were none, as with outside points
    layers = graph.get("layers")
    if isinstance(layers, list):
        places = {layer.get("id"): i for i, layer in enumerate(layers) if isinstance(layer, dict)}
        for old in previous["layers"]:
            if not old.get("locked"):
                continue
            if old["id"] not in places:
                wrong.append(SpecError(f"layers.{old['id']}", "这个图层已锁定，必须保留"))
            else:
                layers[places[old["id"]]] = copy.deepcopy(old)
    return wrong


def _beats(beats, phases):
    frames = {p["id"]: p["frames"] for p in phases}
    if not isinstance(beats, list) or not beats:
        return [SpecError("beats", "需要至少一个节点")]
    for i, beat in enumerate(beats):
        if (not isinstance(beat, dict) or set(beat) != {"phase", "frame", "shows"} or beat["phase"] not in frames
                or type(beat["frame"]) is not int or not 0 <= beat["frame"] < frames[beat["phase"]]
                or not isinstance(beat["shows"], str) or not beat["shows"].strip()):
            return [SpecError(f"beats[{i}]", "需要阶段内的 phase、frame 和 shows")]
    return []


def plan(store, prompt, *, category=None, color=None, points=(), bodies=(), markers=(), revision="", previous=None, own=None, tools=False, origin=None, pictures=(), found=(), sheets=(),
         counted=None, view=None, filmed=False, film=0.0, shown=None, invoke=None, on_call=None):
    """`own`: ids of the only layers of `previous` that may change, None without such a limit; the result says what it covers
    afterwards, and in `beside` what had to change beside them all the same. `tools`: the model may say that the request is no design work; the result then only has that, as `tools`. `pictures` are references and views of the current state; with a reference the prompt may be empty. `filmed` asks how the reference video among the pictures was filmed. `found` are the problems the checks measured on the current state,
    `sheets` further pictures (Sheet), `counted` what was counted on them: `measured`, rows of `measure.picture` for moments of the reference
    and of the current state, `differences` and `layers` of `against.hold`. `film`: how many seconds the reference video lasts, 0 without one.
    `view` how the reference was filmed once that is known. `shown`: what a texture can be painted after (cutout.References), None where
    nobody paints after a reference. `points`, `bodies` and `markers` are names the design has to have.
    `origin` is the paid preset that `previous` comes from.
    `on_call` hears about every request to the model before it is sent."""
    prompt = input_checks.validate_prompt(prompt) if prompt or not (pictures or sheets) else ""
    if category not in (None, *CATEGORIES):
        raise Problem(422, tr("不支持的特效类别 {value}，可用 {names}", value=category, names="、".join(CATEGORIES)))
    if previous is not None and not revision.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    guidance, trace = designing.chapter(GUIDE, store)
    seen = designing.shown(pictures)
    counted = counted or {}
    text = _instruction(guidance, prompt, category=category, color=color, points=points, bodies=bodies, markers=markers, revision=revision, previous=previous, own=own, tools=tools,
                        labels=seen.labels, sheets=sheets, filmed=filmed, film=film, found=found, counted=counted, view=view, shown=shown, brief=designing.brief(store))
    result, calls = designing.ask(store, text, lambda raw: _answer(raw, previous, category, color, points, bodies, markers, filmed, film, own, tools, shown, counted, origin is not None),
                                  files={**seen.files, **{one.name: one.png for one in sheets}}, origin=origin, invoke=invoke, on_call=on_call)
    told = designing.told(store, trace, calls)
    if "tools" in result:
        return {**told, **result}
    return {
        **told, "referenceChecks": result["referenceChecks"], "components": result["components"],
        "name": input_checks.sanitize_name(result["title"], "VFX"), "category": result["category"],
        "color": result["graph"]["design"]["color"], "graph": result["graph"], "beats": result["beats"], "view": result["view"], "closer": result["closer"],
        "description": prompt, "notices": [*told["notices"], *result["beside"], *result["notes"]], "beside": result["beside"],
        "own": designing.grown(previous, result["graph"], own, "id") if own is not None else None,
    }
