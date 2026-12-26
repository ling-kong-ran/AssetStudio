"""Steps of the VFX workflow: design, draw its textures, look at it, let a person confirm it, deliver it.

Whatever a decision may be refused for is refused in `validate_*`, before it is recorded; `apply_*` only turns it into
state and names the next step, and `route` only reads that name.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any

from PIL import Image

from ... import ai, designing, scenes, vfx_textures
from ...const import const
from ...formats import SpecError
from ...i18n import tr
from ...references import archive_once
from ...store import Problem
from ...vfx import against, api, cutout, design as planning, film, gas, item as effects, measure, parts, review, schema, sift
from ...vfx.compile import compile_design
from .. import gates, inputs, media_review, pictures
from ..types import InterruptRequest, ResumeDecision


COMPARE = ("Bring the current state closer to the reference. Compare every pair of pictures and correct the differences, the largest first: "
           "what is missing, what is too much, where it is, how large, how bright, which colour, and when. The request wins where it differs from the reference.")
ON_SHEET = 16  # pictures of a stretch of the reference on one sheet: more would be too small to see something on them
PATIENCE = 2  # rounds one after another without anything put right, after which there are no more: the first one may have gone too far, the second one knows that
WORTH = 0.03  # of the distance to the reference. Chance alone moves it by less than 1 %, one that is put right and fills much of the picture by 4 % and more, a small one hardly
VERSION = ("effect", "graph", "sealed", "textures", "plan", "preview")  # what one version of a design is in the state


def _side_by_side(tasks) -> list[Any]:
    """Runs the tasks at the same time and returns their results in order. After a failure or a stop no further one begins,
    and the first failure is raised once those under way are finished: what they made is kept for the next try."""
    failed = threading.Event()

    def run(task):
        if failed.is_set():
            return None
        try:
            return task()
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(max(1, len(tasks)), thread_name_prefix="vfx-assets") as pool:
        running = [pool.submit(copy_context().run, run, task) for task in tasks]
    return [future.result() for future in running]


def _stop() -> dict[str, str]:
    return {"action": "abort", "label": tr("放弃"), "style": "danger"}


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def _text(effect: dict[str, Any]) -> str:
    return json.dumps(effects.to_file(effect), ensure_ascii=False, allow_nan=False)


def sealed_input(store, effect: dict[str, Any], graph: dict[str, Any]) -> str:
    """The design of a paid effect as the input of a run names it: a file in the inputs archive, sealed."""
    data = _text({**effect, "graph": graph}).encode("utf-8")
    folder = Path(store.root) / "workflow_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (hashlib.sha256(data).hexdigest() + ".json")
    archive_once(path, data)
    return str(path)


def reopened_input(store, path: Any) -> dict[str, Any]:
    """The design that `sealed_input` wrote for an earlier run and where it came from, as a request gives them. Takes the
    account's leave."""
    item = effects.from_file(json.loads(inputs.kept_file(store, path).read_text(encoding="utf-8")))
    return {"graph": item["graph"], "originPreset": item["originPreset"]}


def _design(state: dict[str, Any]) -> dict[str, Any] | None:
    """The current design, None before the first one. That of a paid effect is opened for this step alone, which takes the
    account's leave: without it the run stops here."""
    if state.get("sealed"):
        return effects.from_file(json.loads(Path(state["sealed"]).read_text(encoding="utf-8")))["graph"]
    return state.get("graph")


def _hold(ctx, effect: dict[str, Any], graph: dict[str, Any], made: dict[str, Any]) -> dict[str, Any]:
    """How the state keeps a design: as it is, or for a paid effect sealed in a file of the run, together with the pictures
    drawn for it (`made`), so that the file can be opened by itself."""
    if effect.get("originPreset") is None:
        return {"graph": graph}
    path = ctx.new_dir() / "design.json"
    path.write_text(_text({**effect, "graph": _with_drawn(graph, made)}), encoding="utf-8")
    return {"sealed": str(path)}


def _shown(state: dict[str, Any]) -> dict[str, Any]:
    """The effect a review asks about: its design, or for a paid one the file in the folder of the run that the stage opens
    (POST /production/vfx/source)."""
    if not state.get("sealed"):
        return {"effect": state["effect"], "graph": state["graph"]}
    path = Path(state["sealed"])  # <run>/<node>/<component>/<n>/design.json
    return {"effect": state["effect"], "file": path.relative_to(path.parents[3]).as_posix()}


def pack(store, graph: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A checked design without the bytes of its textures, and where these lie."""
    graph, textures = copy.deepcopy(graph), {}
    for name, entry in (graph.get("textures") or {}).items():
        if "url" in entry:
            made = vfx_textures.import_vfx_texture(store, image_base64=entry.pop("url"), prompt=entry["prompt"])
            entry["textureId"] = made["textureId"]
            textures[name] = {key: made[key] for key in ("path", "textureId", "source", "prompt")}
    return graph, textures


def _with_drawn(graph: dict[str, Any], made: dict[str, Any]) -> dict[str, Any]:
    graph = copy.deepcopy(graph)
    for name, entry in (graph.get("textures") or {}).items():
        if name in made:
            entry.update(textureId=made[name]["textureId"], url=vfx_textures.data_url(Path(made[name]["path"]).read_bytes()))
    return graph


def _undrawn(graph: dict[str, Any], made: dict[str, Any]) -> list[str]:
    """The textures still to be drawn: neither made here nor in the design already."""
    return [name for name in planning.missing_textures(graph) if name not in made]


def whole(state: dict[str, Any], *, undrawn: bool = False) -> dict[str, Any]:
    """The design with its textures, as it is compiled and delivered. `undrawn`: some may still have to be drawn."""
    graph = _with_drawn(_design(state), state.get("textures") or {})
    if undrawn:
        return api.checked(planning.with_blanks(graph))
    for name in planning.missing_textures(graph):
        raise Problem(422, tr("贴图 {name} 还没有画好，请回到贴图步骤", name=name), code="VFX_TEXTURE")
    return api.checked(graph)


def _as_kept(graph: dict[str, Any], *drawn: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The other way round: a design with its textures as the state keeps it, and those of them that were `drawn` here."""
    graph, made = copy.deepcopy(graph), {}
    for name, entry in (graph.get("textures") or {}).items():
        if found := next((one[name] for one in drawn if name in one and one[name]["textureId"] == entry.get("textureId")), None):
            made[name] = found
            entry.pop("url", None)
    return graph, made


def version(state: dict[str, Any]) -> str:
    return _digest(state["effect"], _design(state), {k: v["textureId"] for k, v in (state.get("textures") or {}).items()})


def _visible(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [layer for layer in graph["layers"] if layer.get("visible", True)]


def _rounds(state: dict[str, Any], node: str) -> dict[str, int]:
    return {**(state.get("rounds") or {}), node: (state.get("rounds") or {}).get(node, 0) + 1}


def _check_rounds(state: dict[str, Any], node: str) -> None:
    limit = int(gates.context().policy()["maxRework"])
    if (state.get("rounds") or {}).get(node, 0) >= limit:
        raise Problem(422, tr("这一步已经返工 {n} 次，达到设置的上限。可以调高返工上限，或使用当前版本", n=limit), code="WORKFLOW_REWORK_LIMIT")


def _note(decision: ResumeDecision) -> str:
    return (decision.get("note") or "").strip()


# ----------------------------------------------------------------------------------------------------------- design
def _films(state: dict[str, Any]) -> list[against.Film]:
    """The reference videos with their telling moments."""
    films: dict[str, against.Film] = {}
    for row in state.get("pictures") or []:
        if row["seconds"] is not None:
            films.setdefault(row["film"], against.Film(row["film"], [])).moments.append((row["seconds"], row["path"]))
    return list(films.values())


def _pictures(state: dict[str, Any]) -> list[designing.Picture]:
    """What the model looks at first: the references and, once there is one, the current state. Next to a reference video that has
    sheets of its own (`_sheets`)."""
    seen = state.get("preview") or {}
    out = [picture for picture in designing.references(state.get("pictures") or []) if not (seen and picture.series)]
    if not seen.get("pairs"):
        out += [designing.Picture(f"CURRENT at {row['seconds']:g} s", Path(row["path"]).read_bytes(), "current") for row in seen.get("moments") or []]
    return out


def _references(state: dict[str, Any]) -> cutout.References | None:
    """What a texture can be painted after, by the names the first sheet gives it."""
    rows = state.get("pictures") or []
    return cutout.References({i: row["path"] for i, row in enumerate(rows, 1) if row["seconds"] is None}, _films(state),
                             (state.get("plan") or {}).get("view")) if rows else None


def places(graph: dict[str, Any], data: dict[str, Any]) -> list[SpecError]:
    """What is wrong with the places of the references that a design somebody hands in names."""
    entries = graph.get("textures")
    return cutout.problems(entries, _references(data)) if isinstance(entries, dict) else []


def _sheets(state: dict[str, Any]) -> list[planning.Sheet]:
    """The further sheets: before the first look at a design what happens in the reference videos, picture by picture where most changes,
    afterwards the two beside each other."""
    seen, films = state.get("preview") or {}, _films(state)
    if seen:
        rows = [(name, seen.get(key)) for name, key in (("compare.png", "comparePath"), ("differences.png", "differencePath"), ("close.png", "closePath"), ("alone.png", "alonePath"))]
        sheets = [planning.Sheet(name, against.SHOWS[name], _kept(state, path)) for name, path in rows if path]
        return [*sheets, *(planning.Sheet(f"check-{i}.png", _check_label(row), _kept(state, row["path"]))
                            for i, row in enumerate(seen.get("checks", [])) if row["type"] == "match")]
    moments = [(seconds, image) for one in films for seconds, image in film.close(one.path, room=film.CLOSE // len(films), rest=film.BETWEEN // len(films))]
    shown = [designing.Picture(f"{seconds:g} s", against.encoded(image)) for seconds, image in moments]
    parts = [shown[at:at + ON_SHEET] for at in range(0, len(shown), ON_SHEET)]
    return [planning.Sheet(f"close-{i}.png", "pictures of the reference video one after another, without a gap where most changes and a few of all that happens between", designing.sheet(part))
            for i, part in enumerate(parts, 1)]


def _seconds(state: dict[str, Any]) -> float:
    """How long the reference video is, 0 without one."""
    return max((row["seconds"] for row in state.get("pictures") or [] if row["seconds"] is not None), default=0.0)


def _private(ctx, state: dict[str, Any], folder: Path, name: str, data: bytes) -> str:
    """Keeps what shows single layers of a design: for a paid one sealed like the design itself."""
    origin, path = state["effect"].get("originPreset"), folder / name
    if origin is not None:
        path = path.with_name(f"{name}.json")
        data = json.dumps(scenes.seal_design({"data": base64.b64encode(data).decode("ascii")}, origin, name)).encode("ascii")
    path.write_bytes(data)
    return str(path)


def _kept(state: dict[str, Any], path: str) -> bytes:
    """What `_private` or the preview has written."""
    data, origin = Path(path).read_bytes(), state["effect"].get("originPreset")
    if origin is None or not path.endswith(".json"):
        return data
    return base64.b64decode(scenes.open_design(json.loads(data), origin, Path(path).stem)["data"])


def _measured(state: dict[str, Any]) -> dict[str, Any]:
    """The moments of a reference video in numbers and, once there is a current state, those of that and what differs."""
    seen = state.get("preview") or {}
    if not seen.get("pairs"):
        return {"measured": [{"seconds": row["seconds"], "reference": measure.picture(Image.open(row["path"]))}
                             for row in state.get("pictures") or [] if row["seconds"] is not None],
                "motion": [against.motion(against.watched(film.frames(one.path))) for one in _films(state)]}
    out = {"measured": seen["pairs"], "distance": seen["distance"], "differences": seen["differences"], "motion": seen["motion"], "layers": json.loads(_kept(state, seen["layersPath"])) if seen["layersPath"] else []}
    if state.get("tried") and not _worse(state):
        out["tried"] = _taken_back(state)
    return out


def _taken_back(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The changes of the nearest version that were tried and are not in it."""
    return json.loads(_kept(state, state["tried"])) if state.get("tried") else []


def _lacking(state: dict[str, Any], graph: dict[str, Any]) -> list[str]:
    """What the next step will stop for as things are now, in words."""
    undrawn = len(_undrawn(graph, state.get("textures") or {}))
    nobody = vfx_textures.nobody_draws(gates.context(), undrawn) if undrawn else None
    return [*([str(nobody)] if nobody else []), *planning.unsimulated(graph)]


def _requirements(state):
    refs = _references(state)
    requirements = {}
    if refs and refs.stills:
        requirements["stills"] = list(refs.stills)
    if state.get("componentContract"):
        requirements["componentContract"] = state["componentContract"]
    if checks := state.get("referenceChecks") or (state.get("plan") or {}).get("referenceChecks"):
        requirements["referenceChecks"] = checks
    if rows := (state.get("preview") or {}).get("checks"):
        requirements["stillResults"] = [{k: v for k, v in row.items() if k != "path"} for row in rows]
    return requirements


def design(state: dict[str, Any]) -> dict[str, Any]:
    ctx = gates.context()
    change = (state.get("change") or "").strip()
    if (change == COMPARE and _worse(state) and not state["preview"].get("checks")
            and gates.context().unattended()):
        # Use the best measurements as a working basis. Do not replace the current
        # checkpoint or approve an earlier draft without a person's decision.
        state = {**state, **state["best"]}
    current = _design(state)
    if current and not change:
        whole(state, undrawn=True)
        if state.get("assembly"):
            return {"goto": ""}
        return {**_hold(ctx, state["effect"], current, state.get("textures") or {}),
                "plan": {"planner": "given", "referenceChecks": state.get("referenceChecks"), "notices": [], "beats": [], "view": None, "closer": []}, "goto": ""}
    references, view = _pictures(state), (state.get("plan") or {}).get("view")
    filmed = view is None and any(row["seconds"] is not None for row in state.get("pictures") or [])

    undrawable = ai.who(ctx).missing.get("draws")

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        if attempt:
            ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt))
        elif current:
            ctx.log(tr("正在对照参考修改方案") if change == COMPARE else tr("正在按意见修改方案"))
        else:
            ctx.log(tr("正在按参考和需求设计方案"))
        # Last, so that they stay in sight while the model works.
        if undrawable:
            ctx.log(tr("现在没有谁能画贴图。方案照常设计，里面有要画的贴图时会停在「准备贴图和气体」这一步：{reason}", reason=str(undrawable)))

    origin = (state.get("effect") or {}).get("originPreset")  # what is made from a paid effect stays one
    result = api.planned(ctx.store, prompt=state["prompt"], category=state.get("category") or (state.get("assembly") or {}).get("category"), color=state.get("color"),
                         revision=change, previous=current, origin=origin, pictures=references,
                         found=[issue["what"] for issue in (state.get("preview") or {}).get("issues") or []] if current else [],
                         sheets=_sheets(state), counted={**_measured(state), **_requirements(state)}, view=view, filmed=filmed, film=_seconds(state), shown=_references(state), on_call=asked)
    graph, drawn = pack(ctx.store, result["graph"]) if origin is None else (result["graph"], {})
    names = graph.get("textures") or {}
    kept = {name: made for name, made in (state.get("textures") or {}).items()
            if name in names and names[name].get("textureId") == made["textureId"]}
    textures = {**kept, **drawn}
    replaced = {name: made["path"] for name, made in (state.get("textures") or {}).items() if name in names and name not in textures}
    for name in planning.undrawn(graph):  # a paid design gives no picture away, not even to whoever paints it anew
        if origin is not None and name not in replaced and "url" in ((current.get("textures") or {}).get(name) or {}):
            ctx.log(tr("贴图 {name} 要重画。它原来的图片属于付费特效，不交给画图的模型看", name=name))
    if planning.to_simulate(graph) and (card := gas.obstacle(again=True)):
        ctx.log(tr("这台电脑现在不能模拟气体。方案照常设计，里面有要模拟的气体时会停在「准备贴图和气体」这一步：{reason}", reason=str(card)))
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    effect = {"name": state.get("name") or result["name"], "category": result["category"], "color": result["color"],
              "description": state["prompt"], **({} if origin is None else {"originPreset": origin})}
    return {
        **_hold(ctx, effect, graph, textures), "textures": textures, "replaced": replaced, "effect": effect,
        # A round that nobody but the reference video asked for is looked through part by part before it counts.
        "before": {key: state[key] for key in ("effect", "graph", "sealed", "textures") if state.get(key) is not None} if change == COMPARE else None,
        "plan": {**{key: result[key] for key in ("planner", "model", "notices", "beats", "skill", "calls", "closer")}, "view": view or result["view"],
                 "referenceChecks": _requirements(state).get("referenceChecks") or result.get("referenceChecks"),
                 "goal": media_review.goal(state, change, bool(state.get("history") and state["history"][-1]["decision"] == "review"))},
        "change": "", "redraw": {}, "goto": "", "passed": False, "approved": "", "delivered": {},
    }


def review_design(state: dict[str, Any]) -> InterruptRequest:
    graph, plan = _design(state), state["plan"]
    phases = graph["design"]["phases"]
    seconds = sum(p["frames"] * p["repeats"] for p in phases) / 30
    return {
        "kind": "form_confirm", "title": tr("特效方案"),
        "summary": " · ".join([tr("{name}：{layers} 层，{phases} 个阶段，{seconds} 秒", name=state["effect"]["name"], layers=len(_visible(graph)),
                                  phases=len(phases), seconds=f"{seconds:.1f}"), *_lacking(state, graph)]),
        # The request is kept as it is written: the layers of a paid effect are in its file.
        "items": [] if state.get("sealed") else
                 [{"id": layer["id"], "label": layer["name"], "status": "pending", "meta": {"tag": layer["kind"]}} for layer in _visible(graph)],
        "assetId": None,
        "options": [{"action": "approve", "label": tr("就这样做"), "style": "primary"},
                    {"action": "revise", "label": tr("按意见重新设计"), "style": "secondary", "requiresNote": True}, _stop()],
        "data": {"notices": plan["notices"], "planner": plan["planner"], "beats": plan["beats"], **_shown(state)},
    }


def validate_design(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") == "revise":
        if not _note(decision):
            raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
        _check_rounds(state, "design")


def judge_design(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_design(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "", "history": [{"node": "design", "decision": "approve"}]}
    return {"change": _note(decision), "goto": "design", "rounds": _rounds(state, "design"),
            "history": [{"node": "design", "decision": "revise"}]}


# --------------------------------------------------------------------------------------------------------- textures
def assets(state: dict[str, Any]) -> dict[str, Any]:
    """Draws the textures and simulates the gas of a design. The two wait for different things, a provider and the graphics
    card of this computer, so they run at the same time."""
    ctx = gates.context()
    graph, made = copy.deepcopy(_design(state)), dict(state.get("textures") or {})
    missing = _undrawn(graph, made)
    entries, redraw, todo = graph.get("textures") or {}, state.get("redraw") or {}, []
    for name, entry in entries.items():
        if name in redraw:
            entry["prompt"] = f"{entry['prompt']} {redraw[name]}"
        elif name not in missing:
            continue
        grid = vfx_textures.grid_of(graph, name)
        todo.append((name, grid, "vfx-texture:" + _digest(name, entry["prompt"], entry.get("reference"), grid, (state.get("rounds") or {}).get("textures", 0))))
    # What stops the step does so before a picture is asked for.
    names = planning.to_simulate(graph)
    gas.check(names, again=True)
    to_draw = sum(ai.drawn(ctx, task) is None for _, _, task in todo)
    if to_draw and (nobody := vfx_textures.nobody_draws(ctx, to_draw)):
        raise nobody
    turns = threading.Semaphore(const("together.pictures"))
    so_far, shown = {**(state.get("replaced") or {}), **{name: one["path"] for name, one in made.items()}}, _references(state)

    def draw(name, grid, task):
        with turns:
            ctx.check_cancelled()
            ctx.log(tr("正在画贴图 {name}", name=name))
            place, where = None, entries[name].get("reference")
            if where is not None:
                place = ctx.new_dir() / f"{name}.png"
                cutout.cut(where, shown).save(place)
            # Of the references the one place that shows the pattern, all of them when the design names none.
            drawn = vfx_textures.draw(ctx, entries[name]["prompt"], grid, task=task, place=place, so_far=so_far.get(name) and Path(so_far[name]),
                                      references=state.get("pictures") or [] if place is None else [])
        pictures.warn(ctx, ai.task_for(ctx, task), drawn.get("warning"), componentId=name)
        return {**drawn, **({} if place is None else {"cutout": str(place)})}

    gas_runs = {}

    def simulate():
        for number, name in enumerate(names, 1):
            ctx.check_cancelled()
            ctx.log(tr("正在模拟气体（第 {number} 种，共 {total} 种）", number=number, total=len(names)))
            begun = time.monotonic()
            gas.png(name)
            gas_runs[name] = round((time.monotonic() - begun) * 1000, 1)

    _, *drawn = _side_by_side([simulate, *(lambda row=row: draw(*row) for row in todo)])
    for (name, _, _), kept in zip(todo, drawn):
        entries[name]["textureId"] = kept["textureId"]
        made[name] = {key: kept[key] for key in ("path", "textureId", "source", "prompt", "cutout") if key in kept}
    made = {name: made[name] for name in entries if name in made}
    return {**_hold(ctx, state["effect"], graph, made), "textures": made, "redraw": {}, "replaced": {}, "gasRuns": gas_runs, "goto": ""}


def review_textures(state: dict[str, Any]) -> InterruptRequest | None:
    made = state.get("textures") or {}
    if not made:
        return None
    return {
        "kind": "gallery_review", "title": tr("特效贴图"), "summary": tr("共 {n} 张贴图，颜色由特效决定，这里只看形状和明暗", n=len(made)),
        "items": [{"id": name, "label": name, "imagePath": info["path"], "status": "pending", "meta": {"description": info["prompt"]},
                   **({"referencePath": info["cutout"]} if "cutout" in info else {})} for name, info in made.items()],
        "assetId": None,
        "options": [{"action": "approve", "label": tr("使用这些贴图"), "style": "primary"},
                    {"action": "revise", "label": tr("重画打回的贴图"), "style": "secondary"}, _stop()],
        "data": {},
    }


def _rejected(decision: ResumeDecision) -> dict[str, str]:
    return {name: (row.get("note") or "").strip() for name, row in (decision.get("itemDecisions") or {}).items() if row.get("accept") is False}


def validate_textures(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") != "revise":
        return
    rejected = _rejected(decision)
    if not rejected or not all(rejected.values()):
        raise Problem(422, tr("请给要重画的贴图写下修改说明"), code="WORKFLOW_NOTE_REQUIRED")
    unknown = sorted(set(rejected) - set(state["textures"]))
    if unknown:
        raise Problem(422, tr("没有名为 {name} 的贴图，可用 {names}", name="、".join(unknown), names="、".join(state["textures"])), code="WORKFLOW_BAD_INPUT")
    graph = _design(state)
    for name in rejected:
        vfx_textures.grid_of(graph, name)  # a picture that no layer uses, or in two ways, cannot be drawn again
    _check_rounds(state, "textures")


def judge_textures(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_textures(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "", "history": [{"node": "textures", "decision": "approve"}]}
    return {"redraw": _rejected(decision), "goto": "textures", "rounds": _rounds(state, "textures"),
            "history": [{"node": "textures", "decision": "revise"}]}


# ---------------------------------------------------------------------------------------------------------- preview
def _sifted(ctx, state: dict[str, Any]) -> dict[str, Any]:
    """Of the last change the parts that bring the effect closer to the reference video, as the state keeps a design. `taken_back` is a file
    with the others."""
    made: dict[str, Any] = {}
    old, new = whole(state["before"]), whole(state)
    checks = [row for row in state["plan"].get("referenceChecks") or [] if row["type"] == "match"]
    stills = _references(state).stills if checks else {}

    def compiled(graph):
        out = compile_design(schema.validate(graph), color=state["effect"]["color"])
        if checks:
            schema.still_checks(state["plan"]["referenceChecks"], stills, graph, out.header)
        if gas.missing(out.header["gases"]):
            raise SpecError("layers", "这样组合要另外模拟气体")
        return out

    if checks:
        found = sift.snapshots(old, new, checks, stills, compiled, check_cancelled=ctx.check_cancelled, log=ctx.log)
    else:
        ctx.log(tr("正在逐项比较这次修改，留下让画面更接近参考视频的"))
        found = sift.sift(old, new, _films(state), state["plan"]["view"], compiled, check_cancelled=ctx.check_cancelled, log=ctx.log)
    if found.left:
        if not checks:
            ctx.log(tr("这次改了 {count} 处，其中 {left} 处让画面离参考视频更远或不能单独成立，没有留下", count=str(found.parts), left=str(len(found.left))))
        left = [{**one, "change": planning.without_pictures(one["change"])} for one in found.left]
        made["taken_back"] = _private(ctx, state, ctx.new_dir(), "left.json", json.dumps(left, ensure_ascii=False).encode("utf-8"))
    graph, textures = _as_kept(found.graph, state.get("textures") or {}, state["before"].get("textures") or {})
    phases = {phase["id"]: phase["frames"] for phase in graph["design"]["phases"]}
    beats = [beat for beat in state["plan"]["beats"] if beat["frame"] < phases.get(beat["phase"], 0)]
    return {**made, "design": {**_hold(ctx, state["effect"], graph, textures), "textures": textures, "plan": {**state["plan"], "beats": beats}}}


def _check_label(row):
    title = f"#{row['picture']} · {row['status']}"
    if row["type"] == "style":
        return title
    target = row["target"].get("id", row["target"]["type"])
    values = " · ".join(f"{k} {row['measured'][k]:.4g} ≤ {limit:g}" if k in row["measured"] and row["measured"][k] <= limit
                        else f"{k} {row['measured'][k]:.4g} > {limit:g}" if k in row["measured"] else f"{k} ?"
                        for k, limit in row["limits"].items())
    return f"{title} · {target} F{row['frame']} · {values} · {row['part']} · Δpx {row['rawOffsetPx']} · {row['alignment']}"


def _reference_evidence(state, evidence, folder):
    checks = state["plan"].get("referenceChecks") or []
    if not checks:
        return
    rows = evidence.setdefault("checks", [])
    stills = _references(state).stills
    for i, check in enumerate(checks):
        if check["type"] == "style":
            path = folder / f"style-{i}.png"
            path.write_bytes(Path(stills[check["picture"]]).read_bytes())
            rows.append({**check, "status": "manual", "path": str(path)})
    remaining = list(checks)
    for row in rows:
        match = next((one for one in remaining if all(row.get(key) == value for key, value in one.items())), None)
        if match is None or not Path(row["path"]).is_file():
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem="referenceChecks"), code="VFX_CHECK")
        remaining.remove(match)
        row["source"] = "user" if state.get("referenceChecks") else "design"
        if row["type"] == "match":
            values = row["measured"]
            missing = set(row["limits"]) - set(values)
            row["status"] = "unverified" if missing else "failed" if any(
                not 0 <= values[key] <= limit for key, limit in row["limits"].items()) else "passed"
        if row["status"] in ("failed", "unverified"):
            evidence["issues"].append({"code": "REFERENCE", "layerId": row["target"].get("id", ""), "what": _check_label(row)})
            if row["required"]:
                evidence["blocked"] = True
        evidence["notes"].append(_check_label(row))
    if remaining:
        raise Problem(422, tr("特效方案不符合格式：{problem}", problem=f"referenceChecks {remaining}"), code="VFX_CHECK")
    evidence["referenceStatus"] = next((status for status in ("unverified", "failed", "manual") if any(r["status"] == status for r in rows)), "passed")


def _still_failed(evidence):
    return any(row["status"] in ("failed", "unverified") and row["required"] for row in evidence.get("checks", []))


def preview(state: dict[str, Any]) -> dict[str, Any]:
    ctx, taken_back, changed = gates.context(), None, {}
    if state.get("before") and (state["plan"]["view"] or any(r["type"] == "match" for r in state["plan"].get("referenceChecks") or [])):
        found = ctx.kept(f"sift:{gates.task_id()}", lambda: _sifted(ctx, state))
        taken_back, changed = found.get("taken_back"), {**found["design"], "before": None}
        state = {**state, **changed}
    graph = planning.nameless(whole(state)) if state.get("sealed") else whole(state)
    folder = ctx.new_dir()
    check = media_review.prepare(ctx, media_review.VIDEO, given=state["plan"]["planner"] == "given")
    path = folder / "sequence.mp4"

    def record(frames, count, fps):
        media_review.movie(ctx, path, frames, count, fps)

    checks = [r for r in state["plan"].get("referenceChecks") or [] if r["type"] == "match"]
    compiled = compile_design(graph, color=state["effect"]["color"])
    evidence = review.capture(compiled, folder, layers=_visible(graph),
                              **({"checks": checks, "stills": _references(state).stills} if checks else {}),
                              beats=state["plan"]["beats"], films=_films(state), view=state["plan"]["view"], closer=state["plan"]["closer"],
                              private=lambda name, data: _private(ctx, state, folder, name, data), check_cancelled=ctx.check_cancelled, log=ctx.log,
                              **({} if check.skipped else {"record": record}))
    _reference_evidence(state, evidence, folder)
    if state.get("profile"):
        evidence["profile"] = review.profile(compiled, evidence["keyFrames"], state["profile"], ctx.check_cancelled)
        for run in evidence["profile"]["runs"]:
            evidence["notes"].append(f"×{run['instances']} · GPU P50/P95 (ms) {run['gpuP50Ms']} / {run['gpuP95Ms']}")
    for row in evidence.get("volumes", []):
        if "cache" in row:
            row["cacheHit"] = row["cache"] not in state.get("gasRuns", {})
            row["bakeMs"] = state.get("gasRuns", {}).get(row["cache"])
        if not state.get("sealed"):
            evidence["notes"].append(json.dumps(row, ensure_ascii=False))
    if not state.get("sealed") and (evidence.get("checks") or evidence.get("contributions") or evidence.get("profile")):
        details = folder / "measurements.json"
        details.write_text(json.dumps({"seed": graph["design"]["seed"], "checks": [
            {k: v for k, v in row.items() if k != "path"} for row in evidence.get("checks", [])],
            "contributions": evidence.get("contributions", []), "volumes": evidence.get("volumes", []),
            "profile": evidence.get("profile"), "contacts": compiled.contacts}, ensure_ascii=False, indent=2), encoding="utf-8")
        evidence["measurements"] = {"type": "file", "path": str(details)}
    result = check.assess(path, count=evidence["totalFrames"], rate=schema.FPS, goal=state["plan"].get("goal", state["prompt"]),
                          references=state.get("pictures"), scope="This is the complete effect in its preview scene. Judge the effect, not the stage or scale figures.")
    evidence["mediaReview"] = result
    evidence["notes"].append(result["note"])
    if result["decision"] == "revise":
        evidence["issues"].append({"code": "MEDIA_REVIEW", "layerId": "", "what": result["note"]})
    ctx.log(tr("预览共 {frames} 帧，同时最多 {calls} 次绘制、{volumes} 团气体。最重的一刻：{spent}", frames=evidence["totalFrames"],
               calls=evidence["cost"]["drawCalls"], volumes=evidence["cost"]["volumes"], spent=review.spending(evidence["cost"]["milliseconds"])))
    # <runs>/<run>/<node>/<component>/<n>: the gallery finds the pictures from the folder of the run.
    evidence["folder"] = folder.relative_to(folder.parents[2]).as_posix()
    return {**changed, "preview": evidence, **_nearest(ctx, state, evidence, taken_back), "passed": False, "approved": "", "delivered": {}, "goto": ""}


def _nearest(ctx, state: dict[str, Any], evidence: dict[str, Any], taken_back: str | None) -> dict[str, Any]:
    """How far every version of the run was from the reference video, the nearest one with all that belongs to it, and what was tried from
    there and taken back."""
    if not evidence["distance"]:
        return {}
    looks, best, now = state.get("looks") or [], state.get("best"), evidence["distance"]["value"]
    evidence["version"] = len(looks) + 1
    if not looks:
        ctx.log(tr("与参考视频的差距是 {now}（0 是一样，100 是完全不同）", now=now))
    elif now < looks[-1]:
        ctx.log(tr("与参考视频的差距从 {before} 降到 {now}", before=looks[-1], now=now))
    else:
        ctx.log(tr("与参考视频的差距从 {before} 变成 {now}，没有更接近", before=looks[-1], now=now))
    if best is None or now < best["preview"]["distance"]["value"]:
        return {"looks": [*looks, now], "best": {**{key: state[key] for key in VERSION if state.get(key) is not None}, "preview": evidence}, "tried": taken_back}
    # What the last round left out of it, what this one did, and that all together did not help either.
    this = {"change": parts.between(planning.without_pictures(_design(best)), planning.without_pictures(_design(state))),
            "farther": round(now - best["preview"]["distance"]["value"], 1)}
    rows = [*_taken_back(state), *_taken_back({**state, "tried": taken_back}), *([this] if this["change"] else [])]
    return {"looks": [*looks, now], "best": best,
            "tried": _private(ctx, state, ctx.new_dir(), "tried.json", json.dumps(rows, ensure_ascii=False).encode("utf-8")) if rows else None}


def _worse(state: dict[str, Any]) -> bool:
    """Whether an earlier version is nearer to the reference video than the one at hand."""
    best = state.get("best")
    current = (state.get("preview") or {}).get("distance")
    return bool(best and current and best["preview"]["distance"]["value"] < current["value"])


def _in_vain(looks: list[float]) -> int:
    """How many of the last versions did not come clearly closer to the reference video than the ones before them."""
    near, vain = looks[0], 0
    for one in looks[1:]:
        near, vain = (one, 0) if one <= (1 - WORTH) * near else (near, vain + 1)
    return vain


def compared(state: dict[str, Any]) -> list[str]:
    """Which version is delivered after several were held against the reference video, and why."""
    looks, kept = state.get("looks") or [], state["preview"].get("version")
    if len(looks) < 2 or not kept:
        return []
    far = "、".join(f"{one:g}" for one in looks)
    return [tr("对照参考视频做了 {count} 版，差距依次是 {all}。留下第 {kept} 版，它最接近", count=str(len(looks)), all=far, kept=str(kept)) if not _worse(state) else
            tr("对照参考视频做了 {count} 版，差距依次是 {all}。确认的是第 {kept} 版", count=str(len(looks)), all=far, kept=str(kept))]


# ---------------------------------------------------------------------------------------------------------- confirm
def confirm(state: dict[str, Any]) -> dict[str, Any]:
    return {}


def review_confirm(state: dict[str, Any]) -> InterruptRequest:
    shown = state["preview"]
    blocked, issues = shown["blocked"], shown["issues"]
    views = (("motion", tr("动态预览"), shown["motionPath"]), ("before", tr("修改前"), state.get("previousMotionPath")),
             ("compare", tr("与参考对照"), shown["comparePath"]), ("differences", tr("差别最大的时刻"), shown["differencePath"]),
             ("alone", tr("单个图层"), None if state.get("sealed") else shown["alonePath"]),
             ("stage", tr("最强的一刻"), shown["heroPath"]), ("moments", tr("关键时刻"), shown["sheetPath"]),
             ("angles", tr("侧面、俯视与亮背景"), shown["anglesPath"]))
    summary = tr("技术检查通过") if not issues else tr("检查发现 {n} 处问题", n=len(issues))
    summary += " · " + review.spending(shown["cost"]["milliseconds"])
    looks, options = state.get("looks") or [], []
    if shown["distance"]:
        others = looks[:shown["version"] - 1]
        summary += " · " + (tr("与参考视频的差距 {now}，上一版 {before}", now=shown["distance"]["value"], before=others[-1]) if others else
                            tr("与参考视频的差距 {now}", now=shown["distance"]["value"]))
    if not blocked:
        options.append({"action": "approve", "label": tr("效果满意，完成"), "style": "primary"})
    if shown["pairs"] or _still_failed(shown):
        options.append({"action": "review", "label": tr("对照参考再改一轮"), "style": "secondary"})
    elif media_review.decision(shown) == "revise":
        options.append({"action": "review", "label": tr("按视频复核意见再改一轮"), "style": "secondary"})
    if _worse(state):
        nearest = state["best"]["preview"]
        options.append({"action": "fallback", "label": tr("回到第 {number} 版（差距 {distance}）", number=str(nearest["version"]), distance=nearest["distance"]["value"]), "style": "secondary"})
    return {
        "kind": "viewport_review", "title": tr("效果确认"), "summary": summary, "assetId": None,
        "items": [*[{"id": key, "label": label, "imagePath": path, "status": "pending"} for key, label, path in views if path],
                  *[{"id": f"check-{i}", "label": _check_label(row), "imagePath": row["path"], "status": "pending"}
                    for i, row in enumerate(shown.get("checks", [])) if not row["path"].endswith(".json")]],
        "options": [*options, {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
                    {"action": "retain", "label": tr("保留草稿，结束本次制作"), "style": "secondary"}, _stop()],
        "data": {"issues": [{**issue, "from": "preview"} for issue in issues], "previewPath": shown["sheetPath"],
                 "referenceStatus": shown.get("referenceStatus", "unverified"),
                 "checks": [{k: v for k, v in row.items() if k != "path"} for row in shown.get("checks", [])],
                 "contributions": shown.get("contributions", []), "volumes": shown.get("volumes", []),
                 "frames": shown["keyFrames"], "profile": shown.get("profile"), "cost": shown["cost"], "notes": shown["notes"], **_shown(state)},
    }


def validate_confirm(decision: ResumeDecision, state: dict[str, Any]) -> None:
    action = decision.get("action")
    if action == "approve" and _still_failed(state["preview"]):
        raise Problem(422, " · ".join(_check_label(row) for row in state["preview"]["checks"] if row["status"] != "passed"), code="VFX_CHECK")
    if action == "approve" and state["preview"]["blocked"]:
        raise Problem(422, tr("预览里什么都看不见，不能作为成品。请写下修改意见，或保留草稿"), code="WORKFLOW_BAD_INPUT")
    if action == "revise":
        if not _note(decision):
            raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
        _check_rounds(state, "confirm")
    if action == "review":
        if not state["preview"]["pairs"] and not _still_failed(state["preview"]) and media_review.decision(state["preview"]) != "revise":
            raise Problem(422, tr("没有参考视频可以对照。请写下修改意见"), code="WORKFLOW_BAD_INPUT")
        _check_rounds(state, "confirm")
    if action == "fallback" and not _worse(state):
        raise Problem(422, tr("现在这一版就是最接近参考视频的"), code="WORKFLOW_BAD_INPUT")


def judge_confirm(state: dict[str, Any]) -> ResumeDecision:
    """Automatic revisions respect both budgets. Only a person can bring an earlier version back."""
    if _still_failed(state["preview"]):
        allowed = min(const("again.effect_look"), int(gates.context().policy()["maxRework"]))
        can_change = state["plan"]["planner"] != "given" and (state.get("rounds") or {}).get("confirm", 0) < allowed
        return {"action": "review" if can_change else "retain"}
    looks, rounds = state.get("looks") or [], (state.get("rounds") or {}).get("confirm", 0)
    limit = min(const("again.effect_look"), int(gates.context().policy()["maxRework"]))
    if state["preview"]["pairs"] and state["plan"]["planner"] != "given" and rounds < limit and (_in_vain(looks) < PATIENCE if looks else not rounds):
        return {"action": "review"}
    decision = media_review.decision(state["preview"])
    if decision == "revise" and not state["preview"]["pairs"] and rounds < int(gates.context().policy()["maxRework"]):
        return {"action": "review"}
    return {"action": "retain" if _worse(state) or state["preview"]["blocked"] or decision in ("revise", "unavailable") else "approve"}


def apply_confirm(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    action = decision.get("action")
    if action in ("revise", "review"):
        change = _note(decision)
        if action == "review":
            change = COMPARE if state["preview"]["pairs"] or _still_failed(state["preview"]) else state["preview"]["mediaReview"]["note"]
        return {"change": change, "goto": "design", "rounds": _rounds(state, "confirm"),
                "previousMotionPath": state["preview"]["motionPath"], "history": [{"node": "confirm", "decision": action}]}
    if action == "fallback":
        best = state["best"]
        gates.context().log(tr("第 {number} 版离参考视频更近（差距 {best}，这一版是 {now}），回到第 {number} 版", number=str(best["preview"]["version"]),
                               best=best["preview"]["distance"]["value"], now=state["preview"]["distance"]["value"]))
        return {**best, "previousMotionPath": state["preview"]["motionPath"], "change": "", "redraw": {}, "goto": "confirm",
                "history": [{"node": "confirm", "decision": action}]}
    if action == "approve":
        for text in compared(state):
            gates.context().log(text)
        for issue in state["preview"]["issues"]:
            gates.context().doubt({"componentId": issue["layerId"], "what": issue["what"], "tried": 0, "nodeId": "confirm"})
        return {"passed": True, "draft": False, "approved": version(state), "goto": "deliver",
                "history": [{"node": "confirm", "decision": "approve"}]}
    return {"passed": False, "draft": True, "goto": "__end__", "history": [{"node": "confirm", "decision": "retain"}]}


# ---------------------------------------------------------------------------------------------------------- deliver
def deliver(state: dict[str, Any]) -> dict[str, Any]:
    """The effect as a file the workshop and the scenes open, and the packages for the engines that were asked for. What
    came from a paid effect lies in the library as one: sealed, and given out only through the export gate."""
    from ...presets import paid_export
    from ...vfx import native

    if state["approved"] != version(state):
        raise Problem(409, tr("确认之后特效又有改动，请重新确认"), code="WORKFLOW_BAD_INPUT")
    ctx, task = gates.context(), gates.task_id()
    folder = Path(ctx.kept(f"deliver:{task}", lambda: str(ctx.new_dir())))  # all of it lies side by side, whichever try made it
    item = effects.source({**state["effect"], "graph": planning.settled(whole(state))})
    path = folder / "effect.json"
    path.write_text(_text(item), encoding="utf-8")
    outputs = []
    if contract := state.get("assembly"):
        for index, output in enumerate(contract["outputs"]):
            ids = {ident for part in contract["components"] if part["id"] in output["components"] for ident in part["layers"]}
            graph = subset(item["graph"], ids)
            compile_design(graph)
            file = folder / f"component-{index}.json"
            file.write_text(_text(effects.source({**state["effect"], "name": output["id"], "graph": graph})), encoding="utf-8")
            outputs.append({"id": output["id"], "type": "file", "path": str(file), "file": file.relative_to(folder.parents[2]).as_posix()})
    stem, packages = re.sub(r"[^\w-]+", "_", item["name"]).strip("_")[:64] or "Effect", []

    def pack(target: str) -> dict[str, str]:
        grant = paid_export.authorize_export(ctx.store, target=f"vfx_{target}", vfx_items=[item])
        content = native.package(item, target, account_code=grant.account_code)
        out = folder / f"{stem}-{target}.zip"
        out.write_bytes(grant.apply_export_bytes(content, family="vfx"))
        return {"target": target, "path": str(out)}

    for target in state.get("engines") or []:
        ctx.check_cancelled()
        packages.append(ctx.kept(f"package:{task}:{target}", lambda target=target: pack(target)))
    return {"delivered": {"outputs": outputs, "path": str(path), "file": path.relative_to(folder.parents[2]).as_posix(), "packages": packages}, "goto": ""}


def route(state: dict[str, Any]) -> str | None:
    return state.get("goto") or None


def assembly_problems(contract, state):
    refs = _references(state)
    try:
        schema.assembly(contract, stills=refs.stills if refs else {}, films=bool(_films(state)),
                        checks=state.get("referenceChecks"), category=state.get("category"), color=state.get("color"))
    except SpecError as exc:
        return [exc]
    if _films(state):
        return [*planning._view(contract["view"], _seconds(state)), *planning._closer(contract["closer"], _seconds(state))]
    return []


def split(state):
    ctx, contract = gates.context(), state["assembly"]
    if contract == "plan":
        seen = designing.shown(_pictures(state))
        guidance, _ = designing.chapter(planning.GUIDE, ctx.store)
        job = {"request": state["prompt"], "pictures": seen.labels, "category": state["category"], "color": state["color"],
               **_requirements(state)}
        text = "\n".join(["Plan independently reusable components. Return a single assembly JSON object. No tools.",
                          designing.look(seen.labels), guidance, schema.contract(), schema.ASSEMBLY,
                          "Keep supplied referenceChecks fixed and omit from response if provided. Otherwise cover all stills: "
                          + schema.words(schema.STILL_CHECKS, 1),
                          "For video supply view {part:[left,top,right,bottom] fractions, down, width, aim, quiet: seconds or null} "
                          "and closer [[start, end] in seconds, ...]. Categories: " + str(schema.CATEGORIES), *designing.task(job)])
        contract, _ = designing.ask(ctx.store, text, lambda raw: (raw, assembly_problems(raw, state)), files=seen.files)
    return {"assembly": contract, "components": {}, "goto": ""}


def wait_components(state):
    contract, done = state["assembly"], dict(state["components"])
    waiting = [part for part in contract["components"] if part["id"] not in done]
    specs = []
    for part in waiting:
        if not set(part["after"]) <= done.keys():
            continue
        upstream = {name: planning.without_pictures(done[name]["graph"]) for name in part["after"]}
        job = {"componentContract": {**part, "design": contract["design"], "upstream": upstream},
               "category": contract["category"], "color": contract["design"]["color"], "name": part["id"],
               "prompt": part["goal"], "pictures": state["pictures"]}
        specs.append({"graph": "component", "key": part["id"], "title": part["id"], "input": job, "required": True})
    for row in gates.wait_children(specs):
        result = row["output"]
        if not result.get("passed"):
            raise Problem(422, tr("必要的任务没有完成（{names}），重试时保留已完成的部分", names=row["key"]), code="VFX_COMPONENT")
        done[row["key"]] = result
    return {"components": done, "goto": "wait_components" if len(done) < len(contract["components"]) else ""}


def subset(graph, ids):
    layers = [layer for layer in graph["layers"] if layer["id"] in ids]
    used = {(layer.get("look") or {}).get("mask", {}).get("texture") for layer in layers}
    textures = {name: row for name, row in (graph.get("textures") or {}).items() if name in used}
    return dict(version=graph["version"], design=graph["design"], layers=layers, textures=textures)


def join(state):
    contract = state["assembly"]
    layers, textures, made, beats, notices = [], {}, {}, [], []
    for part in contract["components"]:
        result = state["components"][part["id"]]
        graph = result["graph"]
        if graph["design"] != contract["design"] or [l["id"] for l in graph["layers"]] != part["layers"]:
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem=part["id"]), code="VFX_COMPONENT")
        if clashes := textures.keys() & (graph.get("textures") or {}).keys():
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem=f"textures {sorted(clashes)}"), code="VFX_COMPONENT")
        layers.extend({**layer, "locked": True} if part["locked"] else layer for layer in graph["layers"])
        textures.update(graph.get("textures") or {})
        made.update(result["textures"])
        beats.extend(result["plan"]["beats"])
        notices.extend(result["plan"]["notices"])
    graph = dict(version=schema.VERSION, design=contract["design"], layers=layers, textures=textures)
    compiled = compile_design(schema.validate(_with_drawn(graph, made)))
    checks = state.get("referenceChecks") or contract.get("referenceChecks")
    if checks:
        schema.still_checks(checks, _references(state).stills, graph, compiled.header)
    return {"effect": dict(name=state.get("name") or contract["title"], description=state["prompt"], color=contract["design"]["color"],
                           category=contract["category"]),
            "graph": graph, "textures": made, "componentContract": {"design": graph["design"], "layers": [l["id"] for l in layers]},
            "plan": dict(planner="assembly", referenceChecks=checks, beats=beats, notices=notices,
                         view=contract.get("view"), closer=contract.get("closer", [])), "goto": ""}


def component_output(state):
    return {**{key: state[key] for key in ("graph", "textures", "effect", "plan", "passed")},
            "previewPath": state["preview"]["heroPath"]}
