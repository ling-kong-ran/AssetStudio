"""Steps of the VFX workflow: open the marked effect, design, draw the textures, look at it, let a person confirm it, deliver it.
What is no design work goes to an agent with the workshop's tools (workshop_steps).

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
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from ... import ai, designing, installed_browser, scenes, shared_files, storage, vfx_textures
from ...const import const
from ...formats import SpecError
from ...i18n import tr
from ...references import archive_once, clean_image
from ...store import Problem, file_digest
from ...vfx import against, api, concept as drafts, cutout, design as planning, film, gas, item as effects, judge, measure, meshes, parts, prototype, review, schema, sift
from ...vfx.compile import compile_design
from .. import dependencies, gates, inputs, media_review, open_work, pictures, workshop_steps
from ..types import InterruptRequest, ResumeDecision


COMPARE = ("Compare CURRENT with the reference at the times shown. Revise the design for the person's request. "
           "The request takes precedence where it differs from the reference. Preserve locked choices.")
LIKE = "Make it look as the pictures marked REFERENCE show."  # the change when somebody only adds pictures or a video to a marked effect
ON_SHEET = 16  # pictures of a stretch of the reference on one sheet: more would be too small to see something on them
PATIENCE = 2  # rounds one after another whose version did not win, after which there are no more: the first one may have gone too far, the second one knows that
VERSION = ("effect", "graph", "meshFiles", "sealed", "textures", "own", "plan", "preview", "members", "components", "localIds")  # what one version of a design is in the state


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
    graph = state.get("graph")
    if files := state.get("meshFiles"):
        return {**graph, "meshes": {key: _read_mesh(key, ref) for key, ref in files.items()}}
    return graph


def _build_owner(state):
    return state["componentContract"]["id"] if state.get("componentContract") else None


def _save_build(ctx, state, selected):
    """The validated choice only. Neither tool history nor a script field in the published design."""
    if selected is None:
        return {}
    raw = json.dumps({"owner": _build_owner(state), **selected}, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    sha = hashlib.sha256(raw).hexdigest()
    folder = ctx.run_dir / "prototypes"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (sha + ".json")
    if not path.exists():
        storage.need_room(folder, len(raw))
        archive_once(path, raw)
    if path.read_bytes() != raw:
        raise _build_error()
    return {"buildId": sha}


def _build_error():
    return Problem(409, tr("选中草稿的制作记录缺失或已改变，请重做生成它的步骤"), code="VFX_BUILD_CHANGED")


def _load_build(ctx, state):
    """A component can reopen only its own explicitly selected version, including after a restart."""
    plan = state.get("plan") or {}
    if "buildId" not in plan:
        return None
    sha = plan["buildId"]
    if not isinstance(sha, str) or re.fullmatch("[0-9a-f]{64}", sha) is None:
        raise _build_error()
    path = ctx.run_dir / "prototypes" / (sha + ".json")
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise _build_error()
        record = json.loads(raw)
        if record["owner"] != _build_owner(state):
            raise _build_error()
        return {"script": record["script"], "input": record["input"]}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise _build_error() from exc


def _mesh_error(key):
    return Problem(409, tr("网格 {id} 的存档缺失或已改变，请重做生成它的步骤", id=key), code="VFX_MESH_CHANGED")


def _read_mesh(key, ref):
    try:
        raw = Path(ref["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise _mesh_error(key)
        return json.loads(raw)
    except (OSError, ValueError) as exc:
        raise _mesh_error(key) from exc


def _with_mesh_files(ctx, graph):
    """Share immutable mesh payloads across the tree. Only the workflow, never a supplied design, can name these files."""
    if not graph.get("meshes"):
        return {"graph": graph, "meshFiles": {}}
    folder = ctx.run_dir / "meshes"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, mesh in graph["meshes"].items():
        raw = json.dumps(mesh, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        checksum = hashlib.sha256(raw).hexdigest()
        path = folder / (checksum + ".json")
        if not path.exists():
            storage.need_room(folder, len(raw))
            archive_once(path, raw)
        try:
            if path.read_bytes() != raw:
                raise _mesh_error(key)
        except OSError as exc:
            raise _mesh_error(key) from exc
        files[key] = {"file": str(path), "sha256": checksum}
    return {"graph": {k: v for k, v in graph.items() if k != "meshes"}, "meshFiles": files}


def _compact_checkpoint(ctx, state):
    """Extract inline meshes from older, unsealed checkpoints as the run advances.
    Only the workflow's version records own mesh payloads. Do not descend into user data.
    """
    def payload(version):
        if version.get("sealed") or (version.get("effect") or {}).get("originPreset") is not None:
            return {}
        graph = version.get("graph")
        return _with_mesh_files(ctx, graph) if graph and graph.get("meshes") else {}

    def update(version):
        if version.get("sealed") or (version.get("effect") or {}).get("originPreset") is not None:
            return {}
        changed = payload(version)
        parts = version.get("components") or {}
        replaced = {k: {**part, **data} for k, part in parts.items() if (data := payload(part))}
        if replaced:
            changed["components"] = {**parts, **replaced}
        return changed

    changes = update(state)
    for key in ("best", "screened", "before"):
        if state.get(key) and (data := update(state[key])):
            changes[key] = {**state[key], **data}
    return changes


def _hold(ctx, effect: dict[str, Any], graph: dict[str, Any], made: dict[str, Any]) -> dict[str, Any]:
    """Keep a paid design together with its pictures in a sealed file. Never unpack paid meshes onto disk."""
    if effect.get("originPreset") is None:
        return _with_mesh_files(ctx, graph)
    path = ctx.new_dir() / "design.json"
    path.write_text(_text({**effect, "graph": _with_drawn(graph, made)}), encoding="utf-8")
    return {"sealed": str(path)}


def _shown(state: dict[str, Any]) -> dict[str, Any]:
    """Pass an immutable source file, not the embedded meshes, with every poll and event."""
    ctx = gates.context()
    if state.get("sealed"):
        file = Path(state["sealed"]).relative_to(ctx.run_dir).as_posix()
    else:
        # Even an unpainted design can be shown at the plan gate. Preserve its texture declarations.
        body = _text({**state["effect"], "graph": _with_drawn(_design(state), state.get("textures") or {})})
        data = body.encode("utf-8")

        def save():
            path = ctx.new_dir() / "design.json"
            storage.need_room(path.parent, len(data))
            shared_files.write_text(path, body)
            return path.relative_to(ctx.run_dir).as_posix()

        checksum = hashlib.sha256(data).hexdigest()
        file = ctx.kept("shown:" + checksum, save)
        return {"effect": state["effect"], "file": file, "fileSha256": checksum}
    return {"effect": state["effect"], "file": file}


def pack(store, graph: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A checked design without the bytes of its textures, and where these lie."""
    graph, textures = copy.deepcopy(graph), {}
    for name, entry in (graph.get("textures") or {}).items():
        if "url" in entry:
            made = vfx_textures.import_vfx_texture(store, image_base64=entry.pop("url"), prompt=entry["prompt"],
                                                   rgba=entry.get("rgba", False))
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


# ------------------------------------------------------------------------------------------------------------- open
def _on_stage(item: dict[str, Any]) -> str:
    """What says whether somebody else has changed a placed effect."""
    return _digest(item.get("vfx"), item.get("color"))


def _closed(item: dict[str, Any]) -> str | None:
    """Why the design of a placed effect cannot be worked on; None when it can."""
    if item.get("previewOnly") or item.get("previewWatermarked"):
        return tr("请先解锁正式特效")
    if not item.get("vfx"):
        return (item.get("unavailable") or {}).get("detail") or tr("场景里还没有它的方案")
    return None


def open_effect(state: dict[str, Any]) -> dict[str, Any]:
    """The marked effect as it stands in the scene: its design is what the change starts from."""
    ctx: Any = gates.context()
    open_work.put_back(ctx, None)
    item, layer = workshop_steps.opened_effect(ctx, state["context"]["itemId"]), state["context"].get("layerId")
    if why := _closed(item):
        said = tr("这个特效的方案不能打开（{why}），交给 Agent 用工坊的工具来做", why=why)
        ctx.log(said)
        return {"goto": "make", "notices": [said]}
    graph, origin = planning.settled(api.checked(vfx_textures.with_pictures(ctx.store, item["vfx"]))), item.get("originPreset")
    layers = [row["id"] for row in graph["layers"]]
    if layer is not None and layer not in layers:
        names = layers if origin is None else [f"#{number}" for number in range(1, len(layers) + 1)]  # what is said about a paid one is kept
        raise Problem(422, tr("选中的特效里没有图层 {name}，它有：{names}", name=str(layer), names="、".join(names)), code="WORKFLOW_BAD_INPUT")
    if any(row["id"] == layer and row.get("locked") for row in graph["layers"]):  # it would come back from every design as it is
        raise Problem(422, tr("请先解锁该图层。"), code="WORKFLOW_BAD_INPUT")
    effect = {"name": item["name"], "category": item.get("category"), "color": item.get("color") or graph["design"]["color"],
              "description": item.get("description") or "", **({} if origin is None else {"originPreset": origin})}
    stood = _stood(ctx, graph)
    graph, textures = pack(ctx.store, graph) if origin is None else (graph, {})
    return {**_hold(ctx, effect, graph, textures), "textures": textures, "own": None if layer is None else [layer], "placed": _on_stage(item), "stood": stood,
            "name": item["name"], "category": item.get("category"), "request": item.get("description") or "", "change": state["prompt"] or LIKE, "goto": "",
            "effect": effect}


def _stood(ctx: Any, graph: dict[str, Any]) -> dict[str, Any]:
    """How the marked effect looks, for the model that is to change it. On a computer without a browser the run goes on and says so: what is
    asked for may be to move the effect or to take it away."""
    try:
        rows, unseen = api.looks_now(graph, [], ctx.check_cancelled)
    except Problem as exc:
        if not isinstance(exc.__cause__, installed_browser.BrowserMissing):
            raise
        rows, unseen = [], [str(exc)]
    for why in unseen:
        ctx.log(why)
    folder, moments = ctx.new_dir(), []
    for i, row in enumerate(rows):
        path = folder / f"stood-{i}.png"
        path.write_bytes(vfx_textures.decode_image_base64(row["image"]))
        moments.append({"seconds": row["seconds"], "path": str(path)})
    return {"moments": moments, "unseen": unseen}


# ----------------------------------------------------------------------------------------------------------- design
def _films(state: dict[str, Any]) -> list[against.Film]:
    """The reference videos with their telling moments."""
    films: dict[str, against.Film] = {}
    for row in state.get("pictures") or []:
        if row["seconds"] is not None:
            films.setdefault(row["film"], against.Film(row["film"], [])).moments.append((row["seconds"], row["path"]))
    return list(films.values())


def _selected_pictures(path, wanted, label, series):
    frames = film.picked(path, wanted)
    if absent := wanted.difference(frames):
        raise Problem(422, tr("无法读取审片所需的视频帧 {frames}", frames=sorted(absent)), code="REVIEW_VIDEO")
    suffix = " (frameNotes)" if series == "annotated" else ""
    return [designing.Picture(f"{label} F{f} at {f / schema.FPS:g} s{suffix}", against.encoded(frames[f]), series)
            for f in sorted(wanted)]


def _review_frames(seen):
    """Show the time around the recorded problem, including adjacent frames at either end.
    One contact sheet is enough for a short interval. For longer ones keep the review's sampling rate.
    """
    import math

    assessment = media_review.assessment(seen)
    if assessment.get("decision") != "revise" or not seen.get("screenPath"):
        return set()
    last = seen["totalFrames"] - 1
    start = max(0, math.floor(assessment["start"] * schema.FPS) - 1)
    end = min(last, math.ceil(assessment["end"] * schema.FPS) + 1)
    count = min(end - start + 1, max(designing.ON_SHEET, math.ceil((end - start) * const("told.review_moments") / schema.FPS)))
    if count <= 1:
        return {start}
    return {start + round((end - start) * i / (count - 1)) for i in range(count)}


def _model_views(state):
    """Give the designer the actual appearance of each assigned mesh, never a library path or another task's record."""
    from ... import quality_render

    for source, model in (state.get("libraryModels") or {}).items():
        ctx = gates.context()
        key, expected = model["assetId"], model["sha256"]

        def inspect():
            ctx.check_cancelled()
            file = ctx.store.asset_path(key)
            if file_digest(file) != expected:
                raise Problem(409, tr("已选模型与原任务的记录不符，请重新选择"), code="VFX_MESH_CHANGED")
            folder = ctx.new_dir()
            views = quality_render.assembly_views(file, folder / "views")
            rows = [designing.Picture(label, (folder / row["color"]).read_bytes()) for label, row in views.items()]
            if not rows:
                raise Problem(422, tr("模型 {name} 无法用于特效：{reason}", name=key, reason=tr("没有可供检查的画面")), code="VFX_COMPONENT")
            content = designing.sheet(rows, columns=len(rows))
            path = folder / "model.png"
            path.write_bytes(content)
            ctx.log(tr("已读取素材库模型 {name} 的实渲视图", name=key), picture=path)
            return {"file": str(path), "sha256": hashlib.sha256(content).hexdigest()}

        ref = ctx.kept(f"vfx-model-views:{expected}", inspect)
        try:
            picture = Path(ref["file"]).read_bytes()
        except OSError as exc:
            raise _mesh_error(key) from exc
        if hashlib.sha256(picture).hexdigest() != ref["sha256"]:
            raise _mesh_error(key)
        yield source, picture


def _pictures(state: dict[str, Any]) -> list[designing.Picture]:
    """What the model looks at first: the references and, once there is one, the current state. Next to a reference video that has
    sheets of its own (`_sheets`)."""
    seen = state.get("preview") or {}
    out = [picture for picture in designing.references(state.get("pictures") or []) if not (seen and picture.series)]
    out.extend(designing.Picture(f"MODEL {source}: selected mesh before placement", png) for source, png in _model_views(state))
    for source, path in (state.get("dependencyViews") or {}).items():
        role = "CURRENT" if source == state["componentContract"]["id"] else "PREREQUISITE"
        out.append(designing.Picture(f"{role} {source}: rendered timeline", Path(path).read_bytes()))
    if view := state.get("assemblyView"):
        out.append(designing.Picture("PREVIOUS ASSEMBLY: rendered timeline before the requested change", Path(view["timeline"]).read_bytes()))
        if wanted := set(view.get("frames", [])):
            out.extend(_selected_pictures(view["screen"], wanted, "PREVIOUS ASSEMBLY", "assembly"))
        for page in review.detail_sheets(view.get("details", [])):
            out.append(designing.Picture("PREVIOUS ASSEMBLY: detail crops from the selected frames (x,y, width x height / frame size)", page))
    own = seen if "totalFrames" in seen else state.get("stood") or seen
    for page in review.detail_sheets(own.get("details", [])):
        out.append(designing.Picture("CURRENT: detail crops (x,y, width x height / frame size), same camera as timeline", page))
    if not seen.get("pairs"):
        rows = own.get("moments") or []
        out += [designing.Picture(f"CURRENT at {row['seconds']:g} s", Path(row["path"]).read_bytes(), "current") for row in rows]
    annotated = {row["frame"] for row in state.get("frameNotes") or []}
    if annotated:
        out.extend(_selected_pictures(seen["screenPath"], annotated, "CURRENT", "annotated"))
    if segment := _review_frames(own) - annotated:
        out.extend(_selected_pictures(own["screenPath"], segment, "REVIEW", "review"))
    return out


def _references(state: dict[str, Any]) -> cutout.References | None:
    """What a texture can be painted after, by the names the first sheet gives it."""
    rows = state.get("pictures") or []
    return cutout.References({i: row["path"] for i, row in enumerate(rows, 1) if row["seconds"] is None}, _films(state),
                             (state.get("plan") or {}).get("view")) if rows else None


def _given(state: dict[str, Any]) -> dict[int, str]:
    """The stills the person gave, which the design is held against. What was drawn here before the design shows how it is meant: whoever sees
    the pictures compares with it, no number does."""
    return {i: row["path"] for i, row in enumerate(state.get("pictures") or [], 1) if row["seconds"] is None and "at" not in row}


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
    """The moments of a reference video in numbers and, once there is a current state, those of that, what differs, and what was tried in vain."""
    seen = state.get("preview") or {}
    if not seen.get("pairs"):
        out = {"measured": [{"seconds": row["seconds"], "reference": measure.picture(Image.open(row["path"]))}
                            for row in state.get("pictures") or [] if row["seconds"] is not None],
               "motion": [against.motion(against.watched(film.frames(one.path))) for one in _films(state)]}
    else:
        out = {"measured": seen["pairs"], "differences": seen["differences"], "motion": seen["motion"],
               "layers": json.loads(_kept(state, seen["layersPath"])) if seen["layersPath"] else []}
    if assessment := media_review.assessment(seen if "mediaReview" in seen else state.get("stood") or {}):
        out["assessment"] = assessment
    if state.get("frameNotes"):
        out["frameNotes"] = state["frameNotes"]
    if seen.get("timeline"):
        out["timeline"] = seen["timeline"]
    if seen.get("contributions"):
        out["contributions"] = seen["contributions"]
    # A version that has more of what the person has asked for than the one it lost against is not to be turned back for that.
    if (lost := _lost(state)) and (not _worse(state) or _too_far(state)):
        out["lost"] = [{**{key: row[key] for key in ("change", "why", "better")}, "stands": row["version"] == seen.get("version")} for row in lost]
    return out


def _lost(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The changes of the best version that lost against it."""
    return json.loads(_kept(state, state["lost"])) if state.get("lost") else []


def _lacking(state: dict[str, Any], graph: dict[str, Any]) -> list[str]:
    """What the next step will stop for as things are now, in words."""
    undrawn = len(_undrawn(graph, state.get("textures") or {}))
    nobody = vfx_textures.nobody_draws(gates.context(), undrawn) if undrawn else None
    return [*([str(nobody)] if nobody else []), *planning.unsimulated(graph)]


def _made_of(state):
    """The components of an effect some of which are delivered by themselves, None for any other one."""
    outputs = state["assembly"]["outputs"] if state.get("members") else []
    return {"layers": state["members"], "outputs": outputs} if outputs else None


def _requirements(state):
    requirements = {}
    if state.get("engines"):
        requirements["gameEngines"] = list(state["engines"])
    if not state.get("componentContract") and (given := _given(state)):
        requirements["stills"] = list(given)
    if state.get("componentContract"):
        requirements["componentContract"] = state["componentContract"]
    elif not state.get("placed") and not state.get("graph") and not state.get("sealed") and not state.get("assembly"):
        requirements["componentSources"] = reference_sources(state)
    if state.get("libraryModels"):
        requirements["libraryModels"] = state["libraryModels"]
    if models := (state.get("plan") or {}).get("commissionedModels"):
        requirements["commissionedModels"] = models
    if made_of := _made_of(state):
        requirements["components"] = made_of
    if checks := state.get("referenceChecks") or (state.get("plan") or {}).get("referenceChecks"):
        requirements["referenceChecks"] = checks
    if rows := (state.get("preview") or {}).get("checks"):
        requirements["stillResults"] = [{k: v for k, v in row.items() if k != "path"} for row in rows]
    return requirements


def _wished(state: dict[str, Any], words: str) -> list[dict[str, Any]]:
    return [*(state.get("wishes") or []), {"words": words, "after": len(state.get("looks") or [])}]


def _held(state: dict[str, Any], change: str, by_itself: bool) -> str:
    """What this round has to change. One that nobody has written a word for (`by_itself`) would turn back what the person has asked for
    since the first design, so it hears of that. The words a change of a marked effect began with hold in the later rounds as well: the
    request beside it only says what the effect was once made from."""
    if by_itself and (since := [one["words"] for one in state.get("wishes") or []]):
        change += f"\nThe person has asked for this since the first design. Keep it as it is now, also where the reference shows something else: {'; '.join(since)}"
    if not state.get("placed") or not state["prompt"] or change == state["prompt"]:
        return change
    return f"{change}\nThe person asked for this change at first. It still holds where the above does not say otherwise: {state['prompt']}"


# --------------------------------------------------------------------------------------------------------- concept
def concept(state: dict[str, Any]) -> dict[str, Any]:
    """The effect as pictures before anything of it is designed, for a request in words alone. What the person has seen and wanted so is what
    the design, its textures and every look at a version go by, as if they had given the pictures themselves."""
    ctx, redraw = gates.context(), state.get("redraw") or {}
    if nobody := ai.who(ctx).missing.get("draws"):
        raise Problem(nobody.status, tr("只有文字时要先画出效果图，现在画不了：{reason} 也可以带上一张参考图重新发送", reason=str(nobody)), code=nobody.code)
    rows = copy.deepcopy(state.get("concept") or [])
    if not rows:
        ctx.log(tr("正在决定画哪几张效果图"))
        asked = drafts.moments(ctx.store, state["prompt"], category=state.get("category"), color=state.get("color"),
                               on_call=lambda attempt: ctx.check_cancelled())
        rows = [{"id": str(i), **one} for i, one in enumerate(asked, 1)]
    turns, first = threading.Semaphore(const("together.pictures")), rows[0]

    def draw(one: dict[str, Any]) -> None:
        with turns:
            ctx.check_cancelled()
            ctx.log(tr("正在画效果图：第 {seconds} 秒", seconds=f"{one['seconds']:g}"))
            # Of this execution: running the step again is how the person gets other pictures.
            task = f"vfx-concept:{gates.task_id()}:{one['id']}"
            made = drafts.draw(ctx, one, task=task, first=None if one is first else first, so_far=one.get("path"), change=redraw.get(one["id"], ""))
        pictures.warn(ctx, ai.task_for(ctx, task), made.warning)
        one["path"] = str(clean_image(ctx.store, made.path))
        ctx.log(tr("效果图 · 第 {seconds} 秒", seconds=f"{one['seconds']:g}"), picture=Path(one["path"]))

    todo = [one for one in rows if "path" not in one or one["id"] in redraw]
    if first in todo:  # the others follow it
        draw(first)
    _side_by_side([lambda one=one: draw(one) for one in todo if one is not first])
    return {"concept": rows, "pictures": [{"path": one["path"], "seconds": None, "at": one["seconds"]} for one in _in_time(rows)], "redraw": {}, "goto": ""}


def _in_time(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pictures as the effect goes. The step keeps them in the order in which they are drawn."""
    return sorted(rows, key=lambda one: one["seconds"])


def review_concept(state: dict[str, Any]) -> InterruptRequest:
    return {
        "kind": "gallery_review", "title": tr("效果图"),
        "summary": tr("共 {n} 张。特效的形状、质感、明暗和颜色都照这些图来做，贴图也可以照着画。哪张不对就打回，写下要改什么", n=len(state["concept"])),
        "items": [{"id": one["id"], "label": tr("第 {seconds} 秒", seconds=f"{one['seconds']:g}"), "imagePath": one["path"], "status": "pending",
                   "meta": {"description": one["prompt"]}} for one in _in_time(state["concept"])],
        "assetId": None,
        "options": [{"action": "approve", "label": tr("照这些图来做"), "style": "primary"},
                    {"action": "revise", "label": tr("重画打回的效果图"), "style": "secondary"}, _stop()],
        "data": {},
    }


def _changes(state: dict[str, Any], decision: ResumeDecision) -> dict[str, str]:
    return gates.wishes(decision, [one["id"] for one in state["concept"]])


def validate_concept(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") == "revise":
        _changes(state, decision)


def judge_concept(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_concept(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "split" if state.get("assembly") else "", "history": [{"node": "concept", "decision": "approve"}]}
    redraw = _changes(state, decision)
    return {"redraw": redraw, "goto": "concept", "rounds": _rounds(state, "concept"),
            "wishes": _wished(state, "; ".join(dict.fromkeys(redraw.values()))), "history": [{"node": "concept", "decision": "revise"}]}


# ---------------------------------------------------------------------------------------------------------- design
def design(state: dict[str, Any]) -> dict[str, Any]:
    ctx = gates.context()
    asked_for = (state.get("change") or "").strip()
    if (asked_for == COMPARE and _worse(state) and not state["preview"].get("checks")
            and gates.context().unattended()):
        # Use the version that won as a working basis. Do not replace the current
        # checkpoint or approve an earlier draft without a person's decision.
        state = {**state, **state["best"], "meshFiles": state["best"].get("meshFiles", {})}
    current = _design(state)
    if current and not asked_for:  # joined from its components: it is looked at here, and changes begin from it
        return {"goto": ""}
    by_itself = bool((state.get("stood") or {}).get("retained")
                     or state.get("history") and state["history"][-1]["decision"] == "review")
    change, request = _held(state, asked_for, by_itself), state.get("request") or state["prompt"]
    references, view = _pictures(state), (state.get("plan") or {}).get("view")
    filmed = view is None and any(row["seconds"] is not None for row in state.get("pictures") or [])

    undrawable = ai.who(ctx).missing.get("draws")

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        if attempt:
            ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt))
        elif current:
            ctx.log(tr("正在对照参考修改方案") if asked_for in (COMPARE, LIKE) else tr("正在按意见修改方案"))
        else:
            ctx.log(tr("正在按参考和需求设计方案"))
        # Last, so that they stay in sight while the model works.
        if undrawable:
            ctx.log(tr("现在没有谁能画贴图。方案照常设计，里面有要画的贴图时会停在「准备贴图和气体」这一步：{reason}", reason=str(undrawable)))

    origin = (state.get("effect") or {}).get("originPreset")  # what is made from a paid effect stays one
    workshop = None if origin is not None else prototype.Workshop(
        ctx.store, current, render_with=_render_with(state), earlier=_load_build(ctx, state) if current else None)
    result = api.planned(ctx.store, prompt=request, category=state.get("category") or (state.get("assembly") or {}).get("category"), color=state.get("color"),
                         revision=change, previous=current, own=state.get("own"), origin=origin, pictures=references,
                         tools=not state.get("preview") and not state.get("componentContract") and not state.get("libraryModels"),
                         workshop=workshop,
                         found=[issue["what"] for issue in (state.get("preview") or state.get("stood") or {}).get("issues") or []] if current else [],
                         sheets=_sheets(state), counted={**_measured(state), **_requirements(state)}, view=view, filmed=filmed, film=_seconds(state), shown=_references(state), on_call=asked)
    if "assembly" in result:
        return {"assembly": result["assembly"], "goto": "split"}
    if "tools" in result:
        # The answer is free text and may name a layer: of a paid effect the person's own words are kept instead.
        said = tr("这件事不是设计特效，交给 Agent 用工坊的工具来做：{why}", why=result["tools"] if origin is None else state["prompt"])
        ctx.log(said)
        return {"goto": "make", "notices": [said]}
    graph, drawn = pack(ctx.store, result["graph"]) if origin is None else (result["graph"], {})
    names = graph.get("textures") or {}
    kept = {name: made for name, made in (state.get("textures") or {}).items()
            if name in names and names[name].get("textureId") == made["textureId"]}
    # A re-read of the same bytes has no knowledge of which tool or cutout made them.
    textures = {**drawn, **kept}
    replaced = {name: made["path"] for name, made in (state.get("textures") or {}).items() if name in names and name not in textures}
    for name in planning.undrawn(graph):  # a paid design gives no picture away, not even to whoever paints it anew
        if origin is not None and name not in replaced and "url" in ((current.get("textures") or {}).get(name) or {}):
            ctx.log(tr("贴图 {name} 要重画。它原来的图片属于付费特效，不交给画图的模型看", name=name))
    if (names := planning.to_simulate(graph)) and (missing := gas.obstacle(names, again=True)):
        ctx.log(tr("这台电脑现在不能模拟方案里的流体。方案照常留着，会停在「准备贴图和气体」这一步：{reason}", reason=str(missing)))
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    # An effect that was given another main colour where it stands keeps that, unless the design got a new one.
    beside = (state.get("plan") or {}).get("beside") or []  # what earlier rounds had to change beside the mark is still in the design
    recoloured = current and result["color"] == current["design"]["color"]
    effect = {"name": state.get("name") or result["name"], "category": result["category"], "color": state["effect"]["color"] if recoloured else result["color"],
              "description": request, **({} if origin is None else {"originPreset": origin})}
    return {
        **_hold(ctx, effect, graph, textures), "textures": textures, "replaced": replaced, "own": result["own"], "effect": effect,
        "members": {**(state.get("members") or {}), **(result["components"] or {})},
        # A direct edit of the composition can change shared data and links. Its old isolated graphs no longer describe it.
        "components": {},
        # A round that nobody but the references asked for is held to the checks part by part before it counts.
        "before": {key: state[key] for key in ("effect", "graph", "meshFiles", "sealed", "textures", "own", "plan") if state.get(key) is not None} if asked_for == COMPARE else None,
        "plan": {**_save_build(ctx, state, workshop.selected if workshop else None),
                 **{key: result[key] for key in ("planner", "model", "beats", "skill", "calls", "closer")}, "view": view or result["view"],
                 "notices": list(dict.fromkeys([*beside, *((state.get("stood") or {}).get("unseen") or []), *result["notices"]])), "beside": list(dict.fromkeys([*beside, *result["beside"]])),
                 "referenceChecks": _requirements(state).get("referenceChecks") or result["referenceChecks"],
                 "commissionedModels": (state.get("plan") or {}).get("commissionedModels", {}),
                 "goal": media_review.goal(state, asked_for, by_itself)},
        "stood": {}, "change": "", "redraw": {}, "goto": "", "passed": False, "approved": "", "delivered": {},
    }


def review_design(state: dict[str, Any]) -> InterruptRequest | None:
    if state.get("goto") in ("make", "split"):
        return None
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
    if decision.get("action") == "revise" and not gates.in_words(decision):
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")


def judge_design(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_design(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"history": [{"node": "design", "decision": "approve"}]}
    return {"change": gates.in_words(decision), "goto": "design", "rounds": _rounds(state, "design"), "wishes": _wished(state, gates.in_words(decision)),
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
        grid, on = vfx_textures.asked_of(graph["layers"], name)
        todo.append((name, grid, on, "vfx-texture:" + _digest(name, entry["prompt"], entry.get("reference"), grid, on, (state.get("rounds") or {}).get("textures", 0))))
    # What stops the step does so before a picture is asked for.
    names = planning.to_simulate(graph)
    gas.check(names, again=True)
    to_draw = sum(ai.drawn(ctx, task) is None for *_, task in todo)
    if to_draw and (nobody := vfx_textures.nobody_draws(ctx, to_draw)):
        raise nobody
    turns = threading.Semaphore(const("together.pictures"))
    so_far, shown = {**(state.get("replaced") or {}), **{name: one["path"] for name, one in made.items()}}, _references(state)

    def draw(name, grid, on, task):
        with turns:
            ctx.check_cancelled()
            ctx.log(tr("正在画贴图 {name}", name=name))
            place, where = None, entries[name].get("reference")
            if where is not None:
                place = ctx.new_dir() / f"{name}.png"
                cutout.cut(where, shown).save(place)
            # Of the references the one place that shows the pattern, all of them when the design names none.
            drawn = vfx_textures.draw(ctx, entries[name]["prompt"], grid, on, task=task, place=place, so_far=so_far.get(name) and Path(so_far[name]),
                                      references=state.get("pictures") or [] if place is None else [], rgba=entries[name].get("rgba", False))
        pictures.warn(ctx, ai.task_for(ctx, task), drawn.get("warning"), componentId=name)
        ctx.log(tr("贴图 · {name}", name=name), picture=Path(drawn["path"]))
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
    for (name, *_), kept in zip(todo, drawn):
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


def validate_textures(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") != "revise":
        return
    graph = _design(state)
    for name in gates.wishes(decision, state["textures"]):
        vfx_textures.asked_of(graph["layers"], name)  # a picture that no layer uses, or in two ways, cannot be drawn again


def judge_textures(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_textures(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "", "history": [{"node": "textures", "decision": "approve"}]}
    rejected = gates.wishes(decision, state["textures"])
    # What the person asks for here stays, whatever the checks say: the round is not looked through any more.
    return {"redraw": rejected, "goto": "textures", "rounds": _rounds(state, "textures"), "before": None,
            "wishes": _wished(state, "; ".join(f"{name}: {note}" for name, note in rejected.items())),
            "history": [{"node": "textures", "decision": "revise"}]}


# ---------------------------------------------------------------------------------------------------------- preview
def _matches(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The checks that hold the effect to a fixed picture by numbers a person or the design has set."""
    return [row for row in state["plan"].get("referenceChecks") or [] if row["type"] == "match"]


def _sifted(ctx, state: dict[str, Any]) -> dict[str, Any]:
    """Of the last change the parts that do not go beyond the limits of the checks, as the state keeps a design. `taken_back` is a file with
    the others."""
    made: dict[str, Any] = {}
    old, new = whole(state["before"]), whole(state)
    checks, stills = _matches(state), _references(state).stills

    def compiled(graph):
        out = compile_design(schema.validate(graph), color=state["effect"]["color"])
        schema.still_checks(state["plan"]["referenceChecks"], stills, graph, out.header)
        if gas.missing(out.header["gases"]):
            raise SpecError("layers", "这样组合要另外模拟气体")
        if made_of := _made_of(state):
            planning.alone(graph, made_of["layers"], made_of["outputs"])
        return out

    found = sift.snapshots(old, new, checks, stills, compiled, check_cancelled=ctx.check_cancelled, log=ctx.log)
    if found.left:
        ctx.log(tr("这次改了 {count} 处，其中 {left} 处让画面更不符合定好的检查，没有留下", count=str(found.parts), left=str(len(found.left))))
        left = [{"change": planning.without_pictures(one["change"]), "why": "it went farther beyond the limits of `referenceChecks`", "better": None, "version": None}
                for one in found.left]
        made["taken_back"] = _private(ctx, state, ctx.new_dir(), "left.json", json.dumps(left, ensure_ascii=False).encode("utf-8"))
    graph, textures = _as_kept(found.graph, state.get("textures") or {}, state["before"].get("textures") or {})
    phases = {phase["id"]: phase["frames"] for phase in graph["design"]["phases"]}
    beats = [beat for beat in state["plan"]["beats"] if beat["frame"] < phases.get(beat["phase"], 0)]
    marked = state["before"].get("own")
    own = None if marked is None else designing.grown(old, graph, marked, "id")  # a new layer may be gone again and one that was removed be back
    plan = {**state["plan"], "beats": beats}
    if found.left:
        # The selected script produced the entire proposal. It no longer represents the
        # accepted mixture of revisions, even when the layer ids happen to be the same.
        plan.pop("buildId", None)
    if marked is not None and not planning.strayed(old, graph, marked):  # nothing is left of what this round changed beside the mark
        earlier = state["before"]["plan"].get("beside") or []
        plan.update(beside=earlier, notices=[one for one in plan["notices"] if one in earlier or one not in plan["beside"]])
    return {**made, "design": {**_hold(ctx, state["effect"], graph, textures), "textures": textures, "own": own, "plan": plan}}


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


def _marked(graph: dict[str, Any], own: list[str] | None) -> str:
    """For whoever watches the whole effect: what alone may change in it. Otherwise a version goes back for what the change leaves as it was."""
    if own is None:
        return ""
    names = [layer["name"] for layer in graph["layers"] if layer["id"] in own]
    return (f" Only the layers {json.dumps(names, ensure_ascii=False) if names else 'that are gone from it by now'} may change; "
            "the others are as they were before the request and stay so.")


def _captured(ctx, check, compiled, capture):
    """Recover the same recording after a review failure. A fresh execution has its own task id."""
    # Task inputs (view, references, timing and scope) are fixed in the checkpoint.
    # Player data can change when resuming with an updated compiler. Hash the blocks in place.
    key = _digest(compiled.header, hashlib.sha256(compiled.data).hexdigest(),
                  {name: hashlib.sha256(image).hexdigest() for name, image in compiled.images.items()},
                  schema.FPS, check.slower, bool(check.skipped), review.detail_size())
    fresh = False

    def film():
        nonlocal fresh
        folder = ctx.new_dir()
        path, screen = folder / "sequence.mp4", folder / "review.webm"

        def record(frames, count, fps):
            check.movie(path, frames, count, fps, screen=screen)

        evidence = capture(folder, record)
        evidence["screenPath"] = str(screen)
        files = {f.name: file_digest(f) for f in folder.iterdir() if f.is_file()}
        fresh = True
        return {"evidence": evidence, "files": files}

    saved = ctx.kept(f"capture:{gates.task_id()}:{key}", film)
    if not fresh:
        folder = Path(saved["evidence"]["screenPath"]).parent
        for name, digest in saved["files"].items():
            ctx.check_cancelled()
            path = folder / name
            if not path.is_file() or file_digest(path) != digest:
                ctx.log(tr("上次渲染的文件缺失或已改变，正在重新渲染"))
                return film()["evidence"]
        ctx.log(tr("已核对上次渲染的文件，继续复核"))
    return saved["evidence"]


def preview(state: dict[str, Any]) -> dict[str, Any]:
    ctx, taken_back, changed = gates.context(), None, {}
    if state.get("before") and _matches(state):
        found = ctx.kept(f"sift:{gates.task_id()}", lambda: _sifted(ctx, state))
        taken_back, changed = found.get("taken_back"), {**found["design"], "before": None}
        state = {**state, **changed}
    if saved := _compact_checkpoint(ctx, state):
        changed.update(saved)
        state = {**state, **saved}
    graph = planning.nameless(whole(state)) if state.get("sealed") else whole(state)
    check = media_review.prepare(ctx, media_review.VIDEO, given=state["plan"]["planner"] == "given")
    checks = _matches(state)
    compiled = compile_design(graph, color=state["effect"]["color"])
    at = {round(row["at"] * schema.FPS) for row in state.get("pictures") or [] if "at" in row}
    at.update(row["frame"] for row in state.get("frameNotes") or [])
    previous = (state.get("preview") or {}).get("mediaReview") or {}
    if previous.get("decision") == "revise":
        at.update(round(previous[key] * schema.FPS) for key in ("start", "end"))
    earlier = _earlier(state)
    matching = [one["preview"]["fitted"] for one in earlier.values() if one["preview"].get("fitted")]
    def capture(folder, record):
        return review.capture(
            compiled, folder, layers=_visible(graph), at=sorted(at),
            **({"matching": matching} if matching else {}),
            **({"checks": checks, "stills": _references(state).stills} if checks else {}),
            beats=state["plan"]["beats"], films=_films(state), view=state["plan"]["view"], closer=state["plan"]["closer"],
            private=lambda name, data: _private(ctx, state, folder, name, data),
            check_cancelled=ctx.check_cancelled, log=ctx.log, record=record,
        )

    evidence = _captured(ctx, check, compiled, capture)
    folder = Path(evidence["screenPath"]).parent
    path = folder / "sequence.mp4"
    evidence["frameNotes"] = state.get("frameNotes") or []
    evidence["concepts"] = []
    current = {round(row["seconds"] * schema.FPS): row["path"] for row in evidence["moments"]}
    # Use the whole uncropped still in the comparison UI. A user can align the pair without changing the film.
    current.update((row["frame"], row["path"]) for row in evidence.get("details", []))
    for row in state.get("pictures") or []:
        if "at" not in row:
            continue
        frame = round(row["at"] * schema.FPS)
        evidence["concepts"].append({"frame": frame, "at": row["at"], "path": current[frame], "reference": row["path"]})
    evidence["timeline"] = [{"frame": f, "seconds": round(f / schema.FPS, 5),
                             "draws": against.there(compiled.header, f, shakes=True) if f < compiled.header["total"] else []}
                            for f in sorted(at.union(evidence["keyFrames"]))]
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
    sheets = [evidence["sheetPath"], *evidence.get("moreSheets", [])]
    component = state.get("componentContract")
    if component:
        scope = ("Only the assigned component is in the film. Review only its visible contribution to the goal. "
                 "The references include the other components. A component decision cannot verify the assembled result. "
                 f"Assigned component: {json.dumps(component['id'])}. ")
    else:
        scope = ("This film shows the complete effect. Judge the combined result against the original request, including "
                 "relationships between visible elements. A change relative to a previous version does not establish a match. ")
    views = {"angles.png": Path(evidence["anglesPath"]), **{f"timeline-{i}.png": Path(p) for i, p in enumerate(sheets, 1)}}
    if state.get("libraryModels"):
        views.update((f"{source}.png", png) for source, png in _model_views(state))
        scope += "The model sheets show supplied meshes in file coordinates before placement in this effect. "
    if evidence.get("details"):
        views.update((f"details-{i}.png", page) for i, page in enumerate(review.detail_sheets(evidence["details"]), 1))
        scope += ("Detail sheets are independent crops from the same camera at the labelled frames. "
                  "Labels give top-left x,y and width x height in pixels, then full frame size. "
                  "The crop scale can change between frames. Reference pictures may have different framing. ")
    if not component and evidence["concepts"]:
        # Reference and render are deliberately separate attachments. Only the full work has this obligation.
        stamps = {}
        for row in evidence["concepts"]:
            frame = row["frame"]
            stamps[frame] = f"render-F{frame}.png"
            views[stamps[frame]] = Path(row["path"])
        scope += ("The render-F images are actual full frames. At each listed reference time report what is visible in "
                  "both images and what is absent or different, distinguishing camera framing from the content. "
                  "Use revise for a visible unmet requirement, unavailable for missing evidence. "
                  f"Time in seconds and corresponding film frame: {[(f / schema.FPS, name) for f, name in stamps.items()]}. ")
    result = check.assess(path, count=evidence["totalFrames"], rate=schema.FPS, goal=state["plan"].get("goal", state["prompt"]),
                          views=views,
                          references=state.get("pictures"), scope=scope + "Judge the effect, not the stage. "
                          "Timeline sheets show times of the work. Angles shows other viewpoints and daylight at the marked frames."
                          + _marked(graph, state.get("own")))
    evidence["mediaReview"] = result
    evidence["notes"].append(result["note"])
    if result["decision"] == "revise":
        evidence["issues"].append({"code": "MEDIA_REVIEW", "layerId": "", "what": result["note"]})
    aligned, versions = _paired(ctx, state, earlier, evidence, compiled, check, folder)
    if clip := state.get("previousClip"):
        if clip["version"] in aligned:
            changed["previousClip"] = _clip(aligned[clip["version"]])
        elif clip["version"] not in earlier:
            changed["previousClip"] = None
            evidence["notes"].append(tr("上版没有保存可重拍的设计，无法同机位对照"))
    if aligned:
        evidence["aligned"] = {str(version): seen["screenPath"] for version, seen in aligned.items()}
    ctx.log(tr("预览共 {frames} 帧，同时最多 {calls} 次绘制、{volumes} 团气体。最重的一刻：{spent}", frames=evidence["totalFrames"],
               calls=evidence["cost"]["drawCalls"], volumes=evidence["cost"]["volumes"], spent=review.spending(evidence["cost"]["milliseconds"])))
    # <runs>/<run>/<node>/<component>/<n>: the gallery finds the pictures from the folder of the run.
    evidence["folder"] = folder.relative_to(folder.parents[2]).as_posix()
    return {**changed, "preview": evidence, "frameNotes": [], "screened": None, **_judged(ctx, state, evidence, taken_back, versions),
            "passed": False, "approved": "", "delivered": {}, "goto": ""}


def _goal(state: dict[str, Any]) -> str:
    """What the person has asked for in words so far."""
    return state["plan"].get("goal", state["prompt"])


def _filmed(state: dict[str, Any], seen: dict[str, Any]) -> list[designing.Picture]:
    """A version as the judge sees it: the whole effect at the telling moments of the reference videos, and without one at its own key moments."""
    if not seen["filmed"]:
        return [designing.Picture(f"at {row['seconds']:g} s", Path(row["path"]).read_bytes(), "film") for row in seen["moments"]]
    numbers = list(dict.fromkeys(row["video"] for row in state["pictures"] if row["seconds"] is not None))
    named = lambda row: f"VIDEO {numbers[row['film']]} " if len(numbers) > 1 else ""
    return [designing.Picture(f"{named(row)}at {row['seconds']:g} s", Path(row["path"]).read_bytes(), f"video {row['film']}") for row in seen["filmed"]]


def _aim(state: dict[str, Any]) -> list[designing.Picture]:
    """The references for the judge: of a video the part that shows the effect."""
    view = state["plan"]["view"]
    return [replace(one, png=against.encoded(against.wanted(against.opened(one.png), view))) if one.series and view else one
            for one in designing.references(state.get("pictures") or [])]


def _earlier(state):
    """The last version actually shown and the one the judge retained may differ."""
    return {one["preview"]["version"]: one for one in (state.get("best"), state.get("screened")) if one}


def _paired(ctx, state, earlier, evidence, compiled, check, folder):
    """The same world camera and seconds for both viewers. A shorter clip ends instead of freezing.
    Against measured video, use the original matched shots at the reference times."""
    best = state.get("best")
    if not best:
        return {}, None
    old, camera = best["preview"], evidence["camera"]
    exact = bool(evidence["filmed"] and state["plan"]["view"] and best["plan"]["view"] == state["plan"]["view"])
    def paths(seen):
        return {round(row["seconds"] * schema.FPS): Path(row["path"]) for row in seen["moments"]}

    before, after = paths(old), paths(evidence)
    frames = set() if exact else before.keys() | after.keys()
    aligned, retaken = {}, {}
    for number, one in earlier.items():
        previous = one["preview"]
        same = previous.get("camera") == camera
        need = (frames - before.keys() if same else frames) if number == old["version"] else set()
        if same and not need:
            continue
        archive = folder / f"compare-{number}.webm"

        def record(images, count, fps):
            check.movie(None, images, count, fps, screen=archive)

        design = planning.nameless(whole(one)) if one.get("sealed") else whole(one)
        other = compile_design(design, color=one["effect"]["color"])
        pictures = review.retakes(other, camera, need, ctx.check_cancelled, record=None if same else record)
        if not same:
            aligned[number] = {**previous, "screenPath": str(archive)}
        if number == old["version"]:
            retaken = pictures

    if exact:
        return aligned, [_filmed(state, side) for side in (old, evidence)]
    missing = frames - after.keys()
    extra = review.retakes(compiled, camera, missing, ctx.check_cancelled) if missing else {}

    def shots(files, made):
        return [designing.Picture(f"at {round(f / schema.FPS, 2):g} s", made[f] if f in made else files[f].read_bytes(), "film")
                for f in sorted(frames)]

    return aligned, [shots(before, retaken), shots(after, extra)]


def _judged(ctx, state: dict[str, Any], evidence: dict[str, Any], taken_back: str | None, versions) -> dict[str, Any]:
    """Every version of the run and what came out when it was held against the best one before it, the best one with all that belongs to it,
    and the changes that lost against that. Only whole pictures of the effect are shown to the judge, also of a paid one."""
    looks, best = state.get("looks") or [], state.get("best")
    number = evidence["version"] = len(looks) + 1
    this = {**{key: state[key] for key in VERSION if state.get(key) is not None}, "preview": evidence}
    if best is None:
        return {"looks": [*looks, {"version": number}], "best": this, "lost": taken_back}
    earlier = best["preview"]["version"]
    ctx.log(tr("正在请模型比较第 {number} 版和第 {earlier} 版", number=str(number), earlier=str(earlier)))
    found = gates.kept_charge(ctx, f"judged:{gates.task_id()}", lambda: judge.nearer(
        ctx, versions, reference=_aim(state), request=_goal(state),
        turned=int(_digest(ctx.run_id, number), 16) % 2 == 1))
    won = {None: None, 0: earlier, 1: number}[found["nearer"]]
    row = {"version": number, "against": earlier, "nearer": won, "why": found["why"], "worse": found["worse"]}
    ctx.log(_verdict(state, row))
    if won != earlier:  # the later one is gone on with, also when nobody can say which one is better
        return {"looks": [*looks, row], "best": this, "lost": taken_back}
    # What the last rounds changed, what the checks took out of this one, and what is left of it.
    change = {"change": parts.between(planning.without_pictures(_design(best)), planning.without_pictures(_design(state))),
              "why": found["why"], "better": found["worse"], "version": number}
    rows = [*_lost(state), *_lost({**state, "lost": taken_back}), change]
    return {"looks": [*looks, row], "best": best,
            "lost": _private(ctx, state, ctx.new_dir(), "lost.json", json.dumps(rows, ensure_ascii=False).encode("utf-8"))}


def _verdict(state: dict[str, Any], row: dict[str, Any]) -> str:
    """What came out between two versions, for the person."""
    aimed = bool(state.get("pictures"))
    if row["nearer"] is None:
        names = {"number": str(row["version"]), "other": str(row["against"])}
        return tr("第 {number} 版和第 {other} 版分不出哪一版更像参考", **names) if aimed else tr("第 {number} 版和第 {other} 版分不出哪一版更符合要求", **names)
    names = {"number": str(row["nearer"]), "other": str(row["against"] if row["nearer"] == row["version"] else row["version"]), "why": row["why"]}
    said = tr("第 {number} 版比第 {other} 版更像参考：{why}", **names) if aimed else tr("第 {number} 版比第 {other} 版更符合要求：{why}", **names)
    return said if row["worse"] is None else " ".join([said, tr("第 {other} 版也有更好的地方：{worse}", other=names["other"], worse=row["worse"])])


def _worse(state: dict[str, Any]) -> bool:
    """Whether the version at hand lost against an earlier one."""
    best, current = state.get("best"), state.get("preview")
    return bool(best and current and best["preview"]["version"] != current["version"])


def _too_far(state: dict[str, Any]) -> bool:
    """Whether that earlier version also has all the person has asked for in words, and keeps to the checks if this one does, so that nothing
    speaks for the one at hand."""
    if not _worse(state):
        return False
    earlier = state["best"]["preview"]
    return all(one["after"] < earlier["version"] for one in state.get("wishes") or []) and (_still_failed(state["preview"]) or not _still_failed(earlier))


def _in_vain(looks: list[dict[str, Any]]) -> int:
    """How many of the last versions did not win against the best one before them."""
    vain = 0
    for row in reversed(looks[1:]):
        if row["nearer"] == row["version"]:
            break
        vain += 1
    return vain


def compared(state: dict[str, Any]) -> list[str]:
    """Which version is delivered after several were held against each other, and what came out for it."""
    looks, kept = state.get("looks") or [], state["preview"].get("version")
    if len(looks) < 2 or not kept:
        return []
    said = tr("一共做了 {count} 版，留下第 {kept} 版", count=str(len(looks)), kept=str(kept))
    last = next((row for row in reversed(looks[1:]) if kept in (row["version"], row["against"])), None)
    return [said, *([_verdict(state, last)] if last else [])]


# ---------------------------------------------------------------------------------------------------------- confirm
def confirm(state: dict[str, Any]) -> dict[str, Any]:
    return {}


def _clip(seen: dict[str, Any]) -> dict[str, Any] | None:
    """Only the whole film, relative to the run. Earlier checkpoints have just the animated thumbnail."""
    if not seen.get("screenPath"):
        return None
    path = Path(seen["screenPath"])
    return {"src": path.relative_to(path.parents[3]).as_posix(), "count": seen["totalFrames"], "fps": schema.FPS, "version": seen["version"]}


def _note_layers(state):
    """Expose only the editable layer ids on this particular version. A sealed design keeps its names."""
    return {row["id"]: row["name"] for row in (state.get("graph") or {}).get("layers", []) if not row.get("locked")}


def _concept_items(shown):
    return [{"id": f"concept-{i}", "label": tr("效果图对照 · {n} 秒", n=f"{row['at']:g}"), "imagePath": row["path"],
             **({"referencePath": row["reference"]} if "reference" in row else {}),
             "status": "pending", "meta": {"frame": row["frame"]}} for i, row in enumerate(shown.get("concepts", []))]


def _film_data(state):
    shown = state["preview"]
    return {**({"componentId": state["componentContract"]["id"]} if state.get("componentContract") else {}),
            "clip": _clip(shown), "previousClip": state.get("previousClip"), "frameNotes": shown.get("frameNotes", []),
            "assessment": media_review.assessment(shown),
            "frameTargets": [{"id": key, "label": label} for key, label in _note_layers(state).items()],
            "frameTargetOptional": True, "frames": shown["keyFrames"]}


def screening(state):
    shown = state.get("preview")
    if not shown or not _clip(shown):
        return None
    row = next((item for item in state.get("looks") or [] if item["version"] == shown["version"]), {})
    subject = tr("特效组件") if state.get("componentContract") else tr("完整特效")
    return media_review.screening(shown, _film_data(state), subject, items=_concept_items(shown),
                                  comparison=_verdict(state, row) if "against" in row else "")


def review_confirm(state: dict[str, Any]) -> InterruptRequest:
    shown = state["preview"]
    blocked, issues = shown["blocked"], shown["issues"]
    views = (("motion", tr("动态预览"), shown["motionPath"]), ("before", tr("修改前"), state.get("previousMotionPath")),
             ("compare", tr("与参考对照"), shown["comparePath"]), ("differences", tr("差别最大的时刻"), shown["differencePath"]),
             ("alone", tr("单个图层"), None if state.get("sealed") else shown["alonePath"]),
             ("stage", tr("最强的一刻"), shown["heroPath"]), ("moments", tr("关键时刻"), shown["sheetPath"]),
             *((f"moments-{i}", tr("关键时刻 · {i}", i=i), path) for i, path in enumerate(shown.get("moreSheets", []), 2)),
             ("angles", tr("侧面、俯视与亮背景"), shown["anglesPath"]))
    summary = tr("技术检查通过") if not issues else tr("检查发现 {n} 处问题", n=len(issues))
    summary += " · " + review.spending(shown["cost"]["milliseconds"])
    options, last = [], next((row for row in state.get("looks") or [] if row["version"] == shown["version"]), {})
    if "against" in last:
        summary += " · " + _verdict(state, last)
    component = state.get("componentContract")
    if not blocked and not _still_failed(shown):
        label = tr("确认此组件") if component else tr("效果满意，替换选中的特效") if state.get("placed") else tr("效果满意，完成")
        options.append({"action": "approve", "style": "primary", "label": label})
    if shown["pairs"] or _still_failed(shown):
        options.append({"action": "review", "label": tr("对照参考再改一轮"), "style": "secondary"})
    elif media_review.decision(shown) == "revise":
        options.append({"action": "review", "label": tr("按视频复核意见再改一轮"), "style": "secondary"})
    if _worse(state):
        options.append({"action": "fallback", "label": tr("回到第 {number} 版", number=str(state["best"]["preview"]["version"])), "style": "secondary"})
    return {
        "kind": "viewport_review", "title": tr("特效组件") if component else tr("效果确认"), "summary": summary, "assetId": None,
        "items": [*[{"id": key, "label": label, "imagePath": path, "status": "pending"} for key, label, path in views if path],
                  *_concept_items(shown),
                  *[{"id": f"check-{i}", "label": _check_label(row), "imagePath": row["path"], "status": "pending"}
                    for i, row in enumerate(shown.get("checks", [])) if not row["path"].endswith(".json")]],
        "options": [*options, {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
                    {"action": "retain", "label": tr("保留草稿，结束本次制作"), "style": "secondary"}, _stop()],
        "data": {"issues": [{**issue, "from": "preview"} for issue in issues], "previewPath": shown["sheetPath"],
                 **_film_data(state),
                 "referenceStatus": shown.get("referenceStatus", "unverified"),
                 "checks": [{k: v for k, v in row.items() if k != "path"} for row in shown.get("checks", [])],
                 "contributions": shown.get("contributions", []), "volumes": shown.get("volumes", []),
                 "camera": shown.get("camera"), "profile": shown.get("profile"), "cost": shown["cost"],
                 "notes": [*(state["plan"].get("beside") or []), *shown["notes"]], **_shown(state)},
    }


def _frame_notes(decision: ResumeDecision, state: dict[str, Any]) -> list[dict[str, Any]]:
    seen = state["preview"]
    return media_review.frame_notes(decision, seen["totalFrames"] if seen.get("screenPath") else None,
                                    _note_layers(state), optional_target=True)


def validate_confirm(decision: ResumeDecision, state: dict[str, Any]) -> None:
    action = decision.get("action")
    notes = _frame_notes(decision, state)
    if action == "approve" and _still_failed(state["preview"]):
        raise Problem(422, " · ".join(_check_label(row) for row in state["preview"]["checks"] if row["status"] != "passed"), code="VFX_CHECK")
    if action == "approve" and state["preview"]["blocked"]:
        raise Problem(422, tr("预览里什么都看不见，不能作为成品。请写下修改意见，或保留草稿"), code="WORKFLOW_BAD_INPUT")
    if action == "revise" and not notes and not gates.in_words(decision):
        raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    if (action == "review" and not state["preview"]["pairs"] and not _still_failed(state["preview"])
            and media_review.decision(state["preview"]) != "revise"):
        raise Problem(422, tr("没有参考视频可以对照。请写下修改意见"), code="WORKFLOW_BAD_INPUT")
    if action == "fallback" and not _worse(state):
        raise Problem(422, tr("现在这一版没有输给更早的版本，不用回去"), code="WORKFLOW_BAD_INPUT")


def judge_confirm(state: dict[str, Any]) -> ResumeDecision:
    """Without a person a design made here goes on while its versions win against the ones before them, as often as the run may. A round that
    compares starts from the best version and knows why the last one lost, but only a person brings an earlier version back: when the last
    one lost, the run ends as a draft. A better one without what the person has asked for since does not count. One that was handed over
    stays as it is. What the checks found is left for the person as doubts."""
    looks, rounds, limit = state.get("looks") or [], (state.get("rounds") or {}).get("confirm", 0), gates.context().policy()["maxRework"]
    if _still_failed(state["preview"]):
        return {"action": "review" if state["plan"]["planner"] != "given" and rounds < limit else "retain"}
    if state["preview"]["pairs"] and state["plan"]["planner"] != "given" and rounds < limit and _in_vain(looks) < PATIENCE:
        return {"action": "review"}
    decision = media_review.decision(state["preview"])
    if decision == "revise" and not state["preview"]["pairs"] and rounds < limit:
        return {"action": "review"}
    return {"action": "retain" if _too_far(state) or state["preview"]["blocked"] or decision in ("revise", "unavailable") else "approve"}


def apply_confirm(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    action = decision.get("action")
    if action in ("revise", "review"):
        saved = _compact_checkpoint(gates.context(), state)
        if saved:
            state = {**state, **saved}
        # Going on from here, a better version without the person's last words is none to return to.
        here = {key: state[key] for key in VERSION if state.get(key) is not None} if _worse(state) and not _too_far(state) else None
        change = gates.in_words(decision)
        notes = _frame_notes(decision, state)
        targeted = bool(notes and not change and all("target" in note for note in notes))
        if notes:
            timed = [f"F{row['frame']} ({row['frame'] / schema.FPS:g} s)"
                     + (f" · layerId={row['target']}" if "target" in row else "") + f" · {row['note']}" for row in notes]
            change = "\n".join(filter(None, [change, *timed]))
        said = {"wishes": _wished(state, change)} if action == "revise" else {"best": here, "lost": None} if here else {}
        if action == "review":
            change = COMPARE if state["preview"]["pairs"] or _still_failed(state["preview"]) else state["preview"]["mediaReview"]["note"]
        last = None if state["best"]["preview"]["version"] == state["preview"]["version"] else {
            key: state[key] for key in VERSION if state.get(key) is not None}
        where = "split" if state.get("components") else "design"
        return {**saved, **said, "change": change, "goto": where, "targeted": targeted, "rounds": _rounds(state, "confirm"), "screened": last,
                "previousMotionPath": state["preview"]["motionPath"], "previousClip": _clip(state["preview"]), "frameNotes": notes,
                "history": [{"node": "confirm", "decision": action}]}
    if action == "fallback":
        best = state["best"]
        if aligned := state["preview"].get("aligned", {}).get(str(best["preview"]["version"])):
            best = {**best, "preview": {**best["preview"], "camera": state["preview"]["camera"], "screenPath": aligned}}
        gates.context().log(tr("回到第 {number} 版", number=str(best["preview"]["version"])))
        return {**best, "meshFiles": best.get("meshFiles", {}), "previousMotionPath": state["preview"]["motionPath"], "previousClip": _clip(state["preview"]),
                "change": "", "redraw": {}, "goto": "confirm",
                "wishes": [one for one in state.get("wishes") or [] if one["after"] < best["preview"]["version"]],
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
    """The effect as a file the workshop and the scenes open, the packages for the engines that were asked for, and the design
    of the marked effect in the open scene. What came from a paid effect lies in the library as one: sealed, and given out
    only through the export gate."""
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
    if made_of := _made_of(state):
        for index, (ident, graph) in enumerate(planning.alone(item["graph"], made_of["layers"], made_of["outputs"]).items()):
            file = folder / f"component-{index}.json"
            file.write_text(_text(effects.source({**state["effect"], "name": ident, "graph": graph})), encoding="utf-8")
            outputs.append({"id": ident, "type": "file", "path": str(file), "file": file.relative_to(folder.parents[2]).as_posix()})
    stem, packages = re.sub(r"[^\w-]+", "_", item["name"]).strip("_")[:64] or "Effect", []

    def pack(target: str) -> dict[str, str]:
        native.check_ported(item["graph"])
        grant = paid_export.authorize_export(ctx.store, target=f"vfx_{target}", vfx_items=[item])
        content = native.package(item, target, account_code=grant.account_code)
        out = folder / f"{stem}-{target}.zip"
        out.write_bytes(grant.apply_export_bytes(content, family="vfx"))
        return {"target": target, "path": str(out)}

    for target in state.get("engines") or []:
        ctx.check_cancelled()
        packages.append(ctx.kept(f"package:{task}:{target}", lambda target=target: pack(target)))
    placed = _put_back(ctx, state, item) if state.get("placed") else {}
    # The window places the new effect under this id, so a later request can name it.
    new = {} if state.get("placed") or state["plan"]["planner"] == "given" else {
        "itemId": "fx-" + hashlib.sha256(f"{ctx.run_id}:{task}".encode()).hexdigest()[:16]}
    return {**placed, "delivered": {**new, "outputs": outputs, "path": str(path), "file": path.relative_to(folder.parents[2]).as_posix(), "packages": packages}, "goto": ""}


def _put_back(ctx: Any, state: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """One step in the history of the scene, so that one undo takes it back. The entry of the library stays as it is."""
    open_work.put_back(ctx, None)
    ident, notices = state["context"]["itemId"], []
    placed, new = workshop_steps.opened_effect(ctx, ident), {"vfx": item["graph"], "color": item["color"], "category": item["category"]}
    if why := _closed(placed):
        raise Problem(409, tr("选中的特效现在打不开，没有换成这次的结果：{why}", why=why), code="VFX_CLOSED")
    if _on_stage(placed) != state["placed"]:
        notices.append(tr("制作期间这个特效在场景里又被改过，已换成这次的结果；撤销一步可以回到改过的样子"))
    open_work.change(ctx, {"type": "item.update", "target": "vfx", "id": ident, "patch": new}, origin=item.get("originPreset"))
    return {"notices": notices}


def route(state: dict[str, Any]) -> str | None:
    return state.get("goto") or None


def _source_key(i, row):
    return f"image{i}" if row["seconds"] is None else f"video{row['video']}"


def reference_sources(state):
    """Explicit ids for the files the designer sees. Video moments travel together with their source video."""
    sources = {key: {"model": model["assetId"]} for key, model in (state.get("libraryModels") or {}).items()}
    for i, row in enumerate(state.get("pictures") or [], 1):
        key = _source_key(i, row)
        sources[key] = ({"picture": i, **({"at": row["at"]} if "at" in row else {})}
                        if row["seconds"] is None else {"video": row["video"]})
    return sources


def assembly_problems(contract, state):
    return planning.assembly_problems(contract, stills=_given(state), film=_seconds(state),
                                      checks=state.get("referenceChecks"), category=state.get("category"),
                                      color=state.get("color"), sources=reference_sources(state))


def _needs(contract):
    return {part["id"]: part["after"] for part in contract["components"]}


def _repair_order(state):
    """A layer note has an owner. The model allocates any change whose scope is not explicit."""
    contract = state["assembly"]
    notes = state.get("frameNotes") or []
    if state.get("targeted") and notes:
        changes = {}
        for row in notes:
            owner = state["members"][row["target"]]
            changes.setdefault(owner, []).append(f"F{row['frame']} · {state['localIds'][row['target']]} · {row['note']}")
        return {k: {"change": "\n".join(v)} for k, v in changes.items()}

    preview = state["preview"]
    supplied = _pictures(state)
    supplied.append(designing.Picture("CURRENT ASSEMBLY: rendered timeline", Path(preview["sheetPath"]).read_bytes()))
    seen = designing.shown(supplied)
    count = preview["totalFrames"]
    job = {"request": state["prompt"], "change": state["change"], "pictures": seen.labels,
           "assessment": media_review.assessment(preview), "goal": _goal(state),
           "frameCount": count, "fps": schema.FPS,
           "design": contract["design"], "tasks": contract["components"], "members": state["members"],
           "layers": {row["id"]: row["name"] for row in state["graph"]["layers"]},
           "frameNotes": notes, "checks": _requirements(state).get("stillResults", [])}
    instruction = "\n".join(["Assign this revision. Return only a JSON object. "
                             "For work within the stated component boundaries return {\"changes\": {component id: its own revision request}}. "
                             "Each selected task gets only its own revision, in its own session. Its dependents then receive the changed results. "
                             "The assessment describes the previous assembly. It is not an instruction from the person. "
                             "Optional frames maps selected ids to lists of frame numbers from this assembly to show to those tasks. "
                             "For a change to the common design or cross-component links return {\"whole\":true}. "
                             "Locks apply to both. Refer to local layer ids, given by localIds.",
                             designing.look(seen.labels), *designing.task({**job, "localIds": state["localIds"]})])
    allowed = {p["id"] for p in contract["components"] if not p["locked"]}

    def check(raw):
        if isinstance(raw, dict) and set(raw) == {"whole"} and raw["whole"] is True:
            return None, []
        changes = raw.get("changes") if isinstance(raw, dict) and set(raw) <= {"changes", "frames"} else None
        if (not isinstance(changes, dict) or not changes or not changes.keys() <= allowed
                or not all(isinstance(v, str) and v.strip() for v in changes.values())):
            return None, [SpecError("changes", f"需要用组件编号列出修改要求，可用 {sorted(allowed)}")]
        frames = raw.get("frames", {})
        if not isinstance(frames, dict) or not frames.keys() <= changes.keys():
            return None, [SpecError("frames", "仅可列出 changes 中的任务编号")]
        for key, selected in frames.items():
            if not isinstance(selected, list) or not all(type(f) is int and 0 <= f < count for f in selected):
                return None, [SpecError(f"frames.{key}", f"需要列出合成视频帧号，范围为 0 到 {count - 1}")]
        return {key: {"change": words, "frames": sorted(set(frames.get(key, [])))} for key, words in changes.items()}, []

    return designing.ask(gates.context().store, instruction, check, files=seen.files)[0]


def split(state):
    ctx, contract = gates.context(), state["assembly"]
    done, repairs = {}, {}
    if state.get("components") and state.get("change"):
        changes = _repair_order(state)
        if changes is None:
            ctx.log(tr("修改涉及共用设计，按合成后的方案调整"))
            return {"goto": "design"}
        needs = _needs(contract)
        lost = dependencies.affected(needs, changes)
        done = dict(state["components"])
        for part in contract["components"]:
            key = part["id"]
            if key not in lost:
                continue
            if part["locked"]:
                raise Problem(422, tr("依赖已修改，组件 {name} 已锁定，无法一起更新", name=key), code="VFX_COMPONENT")
            changed = [k for k in needs[key] if k in lost]
            words = [changes[key]["change"]] if key in changes else []
            if changed:
                words.append(f"These prerequisites have changed. Reconcile your part with their supplied results: {changed}")
            repairs[key] = {**changes.get(key, {}), "previous": done.pop(key), "change": "\n".join(words)}
        ctx.log(tr("保留 {kept} 个组件，更新 {changed} 个组件", kept=len(done), changed=len(repairs)))
    else:
        ctx.log(tr("已安排 {count} 个独立任务", count=len(contract["components"])))
    return {"components": done, "repairs": repairs, "goto": ""}


def _render_source(ctx, component):
    """The prerequisite is not editable input. Keep its bytes in the run, outside the design session."""
    graph = _with_drawn(_design(component), component["textures"])
    content = json.dumps(graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = content.encode()
    checksum = hashlib.sha256(data).hexdigest()

    def save():
        path = ctx.new_dir() / "prerequisite.json"
        storage.need_room(path.parent, len(data))
        shared_files.write_text(path, content)
        return str(path)

    return {"file": ctx.kept(f"prerequisite:{checksum}", save), "sha256": checksum}


def _render_with(state):
    if not (render := state.get("renderParts")):
        return None
    own = state["componentContract"]
    sources = render["sources"]

    def combine(graph, selected):
        if not set(selected) <= sources.keys():
            raise SpecError("withComponents", f"只能选择本任务已通过的前置特效组件，可用 {list(sources)}")
        if graph["design"] != own["design"]:
            raise SpecError("design", "组合试渲染需要与 componentContract.design 使用同一设计")
        done = {own["id"]: {"graph": graph, "textures": {}, "passed": True, "plan": {"beats": [], "notices": []}}}
        for key in selected:
            ref = sources[key]
            try:
                raw = Path(ref["file"]).read_bytes()
            except OSError as exc:
                raise SpecError("withComponents", f"读不到前置组件 {key}：{exc}") from exc
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise SpecError("withComponents", f"前置组件 {key} 的文件已改变，请从组件装配步骤重新开始")
            done[key] = {"graph": json.loads(raw), "textures": {}, "passed": True, "plan": {"beats": [], "notices": []}}
        subset = [part for part in render["order"] if part["id"] in done]
        if len(subset) != len(done):
            raise SpecError("withComponents", "缺少前置组件的装配顺序，请从组件装配步骤重新开始")
        assembled, *_ = _assemble({"components": subset, "design": own["design"]}, done)
        return compile_design(assembled, color=own["design"]["color"])

    return combine


def stage_bytes(state, file, together, *, expected=None):
    """One compiled stream for the review stage. The index always names the editable, local layers."""
    try:
        raw = Path(file).read_bytes()
        if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("sha256")
        effect = effects.source(effects.from_file(json.loads(raw)))
    except (OSError, ValueError, RecursionError) as exc:
        raise Problem(422, tr("特效文件已损坏或被改动，无法打开"), code="VFX_FORMAT") from exc
    graph = effect["graph"]
    upstream = list(state["renderParts"]["sources"]) if state.get("renderParts") else []
    fields = ("id", "name", "kind", "phase", "start", "length", "marker", "visible", "locked")
    index = {"name": effect["name"], "upstream": upstream, "together": together,
             "graph": {"design": graph["design"],
                       "layers": [{key: row[key] for key in fields if key in row} for row in graph["layers"]]}}
    try:
        if together:
            if not upstream or effect.get("originPreset") is not None:
                raise Problem(422, tr("当前任务没有可供试渲染的前置特效组件"), code="VFX_COMPONENT")
            compiled = _render_with(state)(graph, upstream)
        else:
            compiled = compile_design(graph, color=effect["color"])
        return replace(compiled, header={**compiled.header, "review": index}).pack()
    except SpecError as exc:
        raise api.refusal(exc) from exc


def _component_job(state, part, done):
    contract = state["assembly"]
    models = {key: done[key]["model"] for key in part["after"] if "model" in done[key]}
    upstream = {key: planning.without_pictures(done[key]["graph"]) for key in part["after"] if key not in models}
    views = {key: done[key]["timeline"] for key in upstream}
    sources = set(part["references"])
    selected = [row for i, row in enumerate(state.get("pictures") or [], 1) if _source_key(i, row) in sources]
    job = {"componentContract": {**part, "request": state["prompt"], "design": contract["design"], "upstream": upstream},
           "category": contract["category"], "color": contract["design"]["color"], "name": part["id"],
           "prompt": part["goal"], "pictures": selected, "dependencyViews": views, "engines": state.get("engines", [])}
    if models:
        job["componentContract"]["models"] = models
    if supplied := {k: v for k, v in (state.get("libraryModels") or {}).items() if k in sources}:
        job["libraryModels"] = supplied
    if repair := (state.get("repairs") or {}).get(part["id"]):
        previous = repair["previous"]
        if seen := state.get("preview"):
            job["assemblyView"] = {"timeline": seen["sheetPath"]}
            selected = set(repair.get("frames", []))
            if selected:
                job["assemblyView"].update(screen=seen["screenPath"], frames=sorted(selected))
                details = [row for row in seen.get("details", []) if row["frame"] in selected]
                if details:
                    job["assemblyView"]["details"] = details
        if "model" in previous:
            job["componentContract"].update(previousModel=previous["model"], change=repair["change"])
            return job
        job.update({key: previous[key] for key in ("effect", "graph", "textures")}, change=repair["change"],
                   meshFiles=previous.get("meshFiles", {}),
                   plan={key: previous["plan"][key] for key in ("view", "goal", "buildId") if key in previous["plan"]})
        job["dependencyViews"] = {**views, part["id"]: previous["timeline"]}
        if repair.get("retained"):
            # This is material for the first revision only. It is neither an approved prerequisite
            # nor a candidate in the new child's comparison history.
            job["stood"] = {**previous.get("retainedView", {}), "retained": True}
        notes = [{**row, "target": state["localIds"][row["target"]]} for row in state.get("frameNotes") or []
                 if state["members"].get(row.get("target")) == part["id"]]
        if notes:
            if not seen or not previous.get("screenPath"):
                raise Problem(422, tr("缺少批注对应的组件实渲视频，请重新渲染"), code="REVIEW_VIDEO")
            job.update(frameNotes=notes, preview={"screenPath": previous["screenPath"]})
            job["assemblyView"].update(screen=seen["screenPath"], frames=sorted(selected | {row["frame"] for row in notes}))
    return job


def _child_spec(state, part, done):
    key = part["id"]
    spec = {"key": key, "title": key, "required": True}
    job = _component_job(state, part, done)
    if "workflow" not in part:
        if upstream := job["componentContract"]["upstream"]:
            ctx = gates.context()
            sources = {k: _render_source(ctx, done[k]) for k in upstream}
            order = [{field: entry[field] for field in ("id", "locked", "layers") if field in entry}
                     for entry in state["assembly"]["components"] if entry["id"] in sources or entry["id"] == key]
            job["renderParts"] = {"order": order, "sources": sources}
        return {**spec, "graph": "component", "input": job}
    ctx = gates.context()
    # A reference to the effect is not itself a concept of a 3D object. Only an explicit choice assigns it that role.
    contract = job["componentContract"]
    selected = [(_source_key(i, p), p) for i, p in enumerate(state.get("pictures") or [], 1)
                if _source_key(i, p) in part["references"]]
    named = [p for ident, p in selected if ident != part.get("concept")]
    extra = []
    for source, path in job["dependencyViews"].items():
        named.append({"path": str(clean_image(ctx.store, Path(path))), "seconds": None})
        extra.append({"picture": len(named), "renderedTimeline": source})
    if view := job.get("assemblyView"):
        named.append({"path": str(clean_image(ctx.store, Path(view["timeline"]))), "seconds": None})
        extra.append({"picture": len(named), "previousAssembly": True})
        if wanted := set(view.get("frames", [])):
            folder = ctx.new_dir()
            pics = _selected_pictures(view["screen"], wanted, "PREVIOUS ASSEMBLY", "assembly")
            for frame, picture in zip(sorted(wanted), pics, strict=True):
                path = folder / f"assembly-{frame}.png"
                path.write_bytes(picture.png)
                named.append({"path": str(clean_image(ctx.store, path)), "seconds": None})
                extra.append({"picture": len(named), "previousAssemblyFrame": frame, "fps": schema.FPS})
            for index, page in enumerate(review.detail_sheets(view.get("details", []))):
                path = folder / f"assembly-details-{index}.png"
                path.write_bytes(page)
                named.append({"path": str(clean_image(ctx.store, path)), "seconds": None})
                extra.append({"picture": len(named), "previousAssemblyCrops": "F = frame, x,y, width x height / frame size",
                              "fps": schema.FPS})
    goal = ("Build only the assigned model for a real-time effect. Its file coordinates are in metres, +Y up, +Z forward. "
            "The request describes the composition. Your work is defined by goal. The effect workflow will animate it.\n" +
            json.dumps({**contract, "additionalReferences": extra}, ensure_ascii=False))
    given = {"prompt": goal, "name": key, "pictures": named, "masterOnly": True, "cli": ctx.program}
    if "concept" in part:
        given["conceptPath"] = next(p["path"] for ident, p in selected if ident == part["concept"])
    return gates.other_workflow(ctx, {**spec, "asks": "never"}, part["workflow"], given)


def _model_result(row):
    ctx = gates.context()
    child = ctx.records.run(row["runId"])
    if not child or child["parent_run_id"] != ctx.run_id or child["workflow_id"] != schema.MODEL_WORKFLOW or child["child_key"] != row["key"]:
        raise Problem(422, tr("模型任务与指定的组件不一致"), code="VFX_COMPONENT")
    digest = (child.get("output") or {}).get("digest") or {}
    checked = digest.get("masterReview") or {}
    if (child["status"] != "completed" or digest.get("passed") is not True or checked.get("passed") is not True
            or not digest.get("assetId") or not checked.get("modelSha256")):
        raise Problem(422, tr("模型组件 {name} 未通过四视图和整机复核，不能用于特效", name=row["key"]), code="VFX_COMPONENT")
    try:
        model = meshes.dimensions(ctx.store, digest["assetId"], checked["modelSha256"])
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise Problem(422, tr("模型 {name} 无法用于特效：{reason}", name=row["key"], reason=str(exc)), code="VFX_COMPONENT") from exc
    ctx.log(tr("已接收复核通过的模型 {name}，共 {n} 个三角面", name=row["key"], n=model["triangles"]))
    return {"passed": True, "model": model, "reviewedSha256": checked["modelSha256"]}


def wait_components(state):
    contract, done = state["assembly"], dict(state["components"])
    parts = {part["id"]: part for part in contract["components"]}
    repairs = dict(state.get("repairs") or {})
    needs = _needs(contract)
    if not dependencies.ready(needs, done):
        raise Problem(422, tr("缺少可执行的组件任务，请检查依赖"), code="VFX_COMPONENT")

    def receive(row):
        try:
            result = _model_result(row) if "workflow" in parts[row["key"]] else row["output"]
            if result.get("passed") is not True:
                raise Problem(422, tr("必要的任务没有完成（{names}），重试时保留已完成的部分", names=row["key"]), code="VFX_COMPONENT")
        except Problem as exc:
            # A retained draft is a completed workflow, but does not supply a usable result.
            # Explicit recovery reruns only these tasks, in a fresh wait, with successful
            # siblings intact. A second refusal will surface again, never loop by itself.
            if not gates.retrying() or exc.code != "VFX_COMPONENT":
                raise
            key = row["key"]
            ctx = gates.context()
            if "workflow" not in parts[key]:
                own = row["output"]
                if own.get("passed") is not False or not all(k in own for k in ("effect", "graph", "plan", "textures", "timeline")):
                    raise
                repairs[key] = {"change": "Revise your unapproved draft against your assigned goal and references.",
                                **repairs.get(key, {}), "previous": own, "retained": True}
                ctx.log(tr("从组件 {name} 的未通过稿继续修改，保留其他已通过的结果", name=key))
            else:
                ctx.log(tr("重新制作未通过复核的组件 {name}，保留其他已通过的结果", name=key))
            return False
        done[row["key"]] = result
        return True

    gates.wait_plan(needs, done, lambda key: _child_spec(state, parts[key], done), receive)
    return {"components": done, "repairs": repairs, "goto": "wait_components" if len(done) < len(parts) else ""}


def _scoped(part, result, reserved):
    """Layer and texture ids in one independently authored document have local scope. Translate only defined edges."""
    graph = planning.settled(_design(result))
    key = part["id"]

    def scoped(local):
        # Include the id length, so underscores in either id cannot make two different pairs equal.
        name = f"c{len(key)}_{key}_{local}"
        while name in reserved:
            name = f"x{name}"
        return name

    layer_ids = {row["id"]: row["id"] if "layers" in part else scoped(row["id"]) for row in graph["layers"]}
    textures = {name: scoped(name) for name in graph.get("textures", {})}
    graph["textures"] = {textures[k]: v for k, v in graph.get("textures", {}).items()}
    for row in graph["layers"]:
        row["id"] = layer_ids[row["id"]]
        for link in ("follow", "carriedBy"):
            if link in row:
                row[link] = layer_ids[row[link]]
        source = row.get("source")
        if source and "layer" in source:
            source["layer"] = layer_ids[source["layer"]]
        mask = (row.get("look") or {}).get("mask")
        for operand in schema.texture_inputs(mask):
            operand["texture"] = textures[operand["texture"]]
        if part["locked"]:
            row["locked"] = True
    return graph, {textures[k]: v for k, v in result["textures"].items()}, layer_ids


def _assemble(contract, components, *, draft_id=None):
    """Identical names, order, transforms and material links for session renders and final assembly."""
    layers, textures, snapshots, made, beats, notices = [], {}, {}, {}, [], []
    members, local = {}, {}
    fixed = {layer for part in contract["components"] for layer in part.get("layers", [])}
    for part in contract["components"]:
        result = components[part["id"]]
        if "workflow" in part:
            if not result.get("passed") or not result.get("model") or not result.get("reviewedSha256"):
                raise Problem(422, tr("模型组件 {name} 未通过四视图和整机复核，不能用于特效", name=part["id"]), code="VFX_COMPONENT")
            continue
        graph = result["graph"]
        if ((part["id"] != draft_id and not result.get("passed")) or graph["design"] != contract["design"]
                or "layers" in part and [row["id"] for row in graph["layers"]] != part["layers"]):
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem=part["id"]), code="VFX_COMPONENT")
        graph, images, names = _scoped(part, result, fixed)
        if members.keys() & names.values() or textures.keys() & graph["textures"].keys():
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem=part["id"]), code="VFX_COMPONENT")
        layers.extend(graph["layers"])
        members.update({final: part["id"] for final in names.values()})
        local.update({final: original for original, final in names.items()})
        textures.update(graph["textures"])
        try:
            snapshots = meshes.merged(snapshots, graph.get("meshes", {}))
        except schema.SpecError as exc:
            raise Problem(422, tr("特效方案不符合格式：{problem}", problem=str(exc)), code="VFX_COMPONENT") from exc
        made.update(images)
        beats.extend(result["plan"]["beats"])
        notices.extend(result["plan"]["notices"])
    graph = dict(version=schema.VERSION, design=contract["design"], layers=layers, textures=textures)
    if snapshots:
        graph["meshes"] = snapshots
    return graph, made, members, local, beats, notices


def trial(parent, child, component_id, version, clip):
    """A read-only composite of this exact local revision with the siblings retained by its parent.
    An earlier approved sibling in the repair plan is explicitly identified in the preview.
    No draft is added to the parent's accepted results or passed into a design session.
    """
    contract = parent.get("assembly")
    own = child.get("componentContract") or {}
    shown = child.get("preview") or {}
    movie = _clip(shown)
    if (not contract or not component_id or own.get("id") != component_id or child.get("sealed")
            or not movie or movie["version"] != version or movie["src"] != clip
            or component_id not in {item["id"] for item in contract["components"] if "workflow" not in item}):
        raise Problem(409, tr("当前组件版本已改变，无法试合成"), code="VFX_COMPONENT")
    done = dict(parent.get("components") or {})
    done[component_id] = child
    earlier, missing = [], []
    for part in contract["components"]:
        key = part["id"]
        if key in done:
            continue
        previous = (parent.get("repairs") or {}).get(key, {}).get("previous")
        if previous and previous.get("passed") is True:
            earlier.append(key)
            done[key] = previous
        else:
            missing.append(key)
    if missing:
        raise Problem(409, tr("还不能试合成，缺少组件：{names}", names="、".join(missing)), code="VFX_COMPONENT")
    try:
        graph, made, *_ = _assemble(contract, done, draft_id=component_id)
        compiled = compile_design(schema.validate(_with_drawn(graph, made)), color=contract["design"]["color"])
    except SpecError as exc:
        raise api.refusal(exc) from exc
    last = parent.get("preview") or {}
    index = {"name": contract["title"], "upstream": [], "together": False,
             "graph": {"design": graph["design"], "layers": []},
             "trial": {"componentId": component_id, "version": version, "clip": clip,
                       "components": [p["id"] for p in contract["components"]], "previous": earlier,
                       "camera": last.get("camera"), "lastDecision": media_review.decision(last)}}
    return replace(compiled, header={**compiled.header, "review": index}).pack()


def join(state):
    contract = state["assembly"]
    graph, made, members, local, beats, notices = _assemble(contract, state["components"])
    compiled = compile_design(schema.validate(_with_drawn(graph, made)))
    checks = state.get("referenceChecks") or contract.get("referenceChecks")
    if checks:
        schema.still_checks(checks, _given(state), graph, compiled.header)
    change = state.get("change") or ""
    automatic = bool(state.get("history") and state["history"][-1]["decision"] == "review")
    return {"effect": dict(name=state.get("name") or contract["title"], description=state["prompt"], color=contract["design"]["color"],
                           category=contract["category"]),
            **_with_mesh_files(gates.context(), graph), "textures": made, "members": members, "localIds": local, "repairs": {}, "change": "",
            "plan": dict(planner="assembly", referenceChecks=checks, beats=beats, notices=notices,
                         commissionedModels={key: c["model"] for key, c in state["components"].items() if "model" in c},
                         goal=media_review.goal(state, change, automatic),
                         view=contract.get("view"), closer=contract.get("closer", [])), "goto": ""}


def component_output(state):
    seen = state["preview"]
    out = {**{key: state[key] for key in ("graph", "textures", "effect", "plan", "passed")}, "meshFiles": state.get("meshFiles", {}),
           "previewPath": seen["heroPath"], "timeline": seen["sheetPath"], "screenPath": seen["screenPath"]}
    if not state["passed"]:
        out["retainedView"] = {key: seen[key] for key in ("totalFrames", "screenPath", "moments", "details") if key in seen}
        out["retainedView"]["mediaReview"] = media_review.assessment(seen)
        out["retainedView"]["issues"] = [{"what": issue["what"]} for issue in seen.get("issues") or []]
    return out
