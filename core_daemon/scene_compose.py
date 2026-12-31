"""Build a new editable scene from local library IDs without a running UI."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import ai, designing, input_checks, motion_doc, references, scenes, vfx_textures
from .formats import HEX
from .i18n import tr
from .presets import library
from .scene_design import bounds, engines, schema
from .scene_design.engines import manifest
from .sound_design import deal, library as sound_library
from .store import Problem, Store, inspect_glb_document
from .workflow import procs


# What a compose request adds to the scene fields (scenes.SCENE_FIELDS).
COMPOSE_FIELDS = frozenset({"assetIds", "vfxIds", "audioIds", "description", "target", "leaveOut"})
# What a request may leave to the scene it starts from (scene_design/blank.json).
GIVEN = ("fps", "frames", "frame", "ui", "shots", "set", "audioCues", "controls")
# Of a row: for the request alone, or written with the design by whoever opens or stores it.
_NOT_SENT = frozenset({"prompt", "pictures", "originPreset", "unavailable", "vfxProtected", scenes.WITHHELD})
_PREVIEW = ("previewOnly", "previewWatermarked")


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Problem(422, tr("{field} 必须是非空字符串。", field=field))
    return value.strip()


def _number(value, field: str, low, high, *, integer=False):
    if type(value) not in (float, int) or not low <= value <= high or (integer and int(value) != value):
        raise Problem(422, tr("{field} 需要在 {low} 到 {high} 之间的整数。", field=field, low=low, high=high) if integer
                      else tr("{field} 需要在 {low} 到 {high} 之间的数值。", field=field, low=low, high=high))
    return int(value) if integer else value


def _rows(params, key, ids, ref, prefix, length, single=None):
    raw = params.get(key, [])
    simple = params.get(ids, [])
    if not isinstance(raw, list) or not isinstance(simple, list):
        raise Problem(422, tr("{key} 和 {ids} 必须是数组。", key=key, ids=ids))
    rows = list(raw)
    rows.extend({ref: _text(ident, ids)} for ident in simple)
    if single is not None:
        rows.append({ref: _text(single, ref)})
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise Problem(422, tr("{key} 第 {index} 项必须是对象。", key=key, index=index))
        ident = _text(row.get("id", f"{prefix}-{index}"), "id")
        if len(ident) > 80 or ident in seen:
            raise Problem(422, tr("{key} 的 ID 重复或超过 80 字符。", key=key))
        for flag in ("visible", "loop", "muted", "previewOnly"):
            if flag in row and type(row[flag]) is not bool:
                raise Problem(422, tr("{key} 的 {flag} 应为布尔值。", key=key, flag=flag))
        seen.add(ident)
        frame = _number(row.get("startFrame", 0), "startFrame", 0, length - 1, integer=True)
        yield {**row, "id": ident, "startFrame": frame}


def _base(row, default_name):
    # The fields of the format that nothing is worked out for go in as they are.
    return {**{key: value for key, value in row.items() if value is not None and key not in _NOT_SENT},
            "id": row["id"], "name": _text(row.get("name") or default_name, "name"),
            "startFrame": row["startFrame"]}


def _spatial(row, name):
    return {
        **_base(row, name),
        **{axis: _number(row.get(axis, 0), axis, -1000, 1000) for axis in ("x", "y", "z")},
        "rotation": _number(row.get("rotation", 0), "rotation", -3600, 3600),
        "scale": _number(row.get("scale", 1), "scale", schema.ROW["scale"]["min"], schema.ROW["scale"]["max"]),
        "visible": row.get("visible", True),
    }


def _room(store, actor) -> float:
    """Metres around the place of an actor that its model takes up."""
    low, high = bounds.model(store, actor["assetId"]).box()
    return math.hypot(*(max(abs(low[i] - actor["pivot"][i]), abs(high[i] - actor["pivot"][i])) for i in (0, 2))) * actor["scale"] + .15


def _actor_motion(store: Store, aid: str) -> tuple[bool, list[bool | None]]:
    """Read the GLB header and explicit marks without loading meshes or sampling tracks."""
    with store.open_asset_path(aid) as source:
        doc = inspect_glb_document(source)
    clips = doc.get("animations", [])
    if not isinstance(clips, list) or not all(isinstance(clip, dict) for clip in clips):
        raise Problem(422, tr("GLB 素材描述无效"))
    operation = store.operation(aid) if clips else None
    return bool(doc.get("meshes")), [motion_doc.clip_loop(clip, operation) for clip in clips]


def _initial_loop(loops: list[bool | None], clip: int) -> bool:
    # The existing scene protocol repeats unmarked clips. A static model uses slot 0.
    return not loops or loops[clip] is not False


def initial_playback(store: Store, aid: str, clip: int) -> dict[str, bool]:
    """The selected clip's playback mark and whether it can be shown without binding a character first."""
    mesh, loops = _actor_motion(store, aid)
    index = _number(clip, "clipIndex", 0, max(0, len(loops) - 1), integer=True)
    return {"loop": _initial_loop(loops, index), "hasMesh": mesh}


def require_actor_mesh(aid: str, name: str, has_mesh: bool) -> None:
    """Direct insertion has no target body. A bare clip still works in the motion workshop."""
    if not has_mesh:
        raise Problem(422, tr("「{id}」缺少可见网格，请先将动作绑定到具体角色模型后再组装场景。", id=name),
                      code="CHARACTER_BINDING_REQUIRED", extra={"assetId": aid})


def _actors(store, rows):
    actors = []
    radii = {}
    cache = {}
    for row in rows:
        aid = _text(row.get("assetId"), "assetId")
        if aid not in cache:
            asset = store.asset(aid)
            mesh, loops = _actor_motion(store, aid)
            require_actor_mesh(aid, asset["name"], mesh)
            cache[aid] = asset, loops
        asset, loops = cache[aid]
        clip = _number(row.get("clipIndex", 0), "clipIndex", 0, max(0, len(loops) - 1), integer=True)
        actors.append({
            **_spatial(row, asset["name"]), "assetId": aid,
            "pivot": row.get("pivot", [0, 0, 0]),
            "clipIndex": clip,
            "speed": row.get("speed", 1),
            "loop": row["loop"] if "loop" in row else _initial_loop(loops, clip),
        })
        radii[row["id"]] = _room(store, actors[-1])

    # Reserve explicit positions before spacing the rest, even if they came first in the request.
    fixed = sorted((a for a, row in zip(actors, rows) if "x" in row), key=lambda a: a["x"])
    free = [a for a, row in zip(actors, rows) if "x" not in row]
    x = -sum(radii[a["id"]] for a in free)
    for actor in free:
        radius = radii[actor["id"]]
        x += radius
        for other in fixed:
            gap = radius + radii[other["id"]]
            if abs(other["z"] - actor["z"]) < gap and abs(other["x"] - x) < gap:
                x = other["x"] + gap
        actor["x"] = round(_number(x, tr("自动站位 x"), -1000, 1000), 5)
        x += radius
    return actors


@contextmanager
def _handing_back(rows, kept):
    """An error says what there is by now: the effects as far as they were made, as `items` (sent again, the next
    try goes on from there), and what was put into `kept`."""
    given = [dict(row) for row in rows]
    try:
        yield
    except Exception as exc:
        made = {**kept, **({"items": rows} if rows != given else {})}
        if not made:
            raise
        problem = exc if isinstance(exc, Problem) else Problem(500, f"{type(exc).__name__}: {exc}")
        problem.extra = {**problem.extra, **made}
        raise problem from exc.__cause__ if problem is exc else exc


def _in_words(row) -> bool:
    return row.get("vfx") is None and row.get("assetId") is None


def _behind_preview(row):
    """The account may open by now what was placed as a preview: such a row names the preset it came from, like any other
    row that names one. Its own design is that of the preview."""
    if not row.get("originPreset") or not any(row.get(key) for key in _PREVIEW):
        return row
    return {**{key: value for key, value in row.items() if key not in (*_PREVIEW, "vfx", scenes.WITHHELD)}, "assetId": row["originPreset"]}


def _shown(store, row) -> list[dict[str, Any]]:
    """What the pictures and videos of a row show (references.workshop_pictures): how its effect is to look."""
    files = row.get("pictures")
    if files is None:
        return []
    if not isinstance(files, list) or not all(isinstance(file, str) and file.strip() for file in files):
        raise Problem(422, tr("特效的 {field} 应为图片或视频文件的路径列表", field="pictures"), code="VFX_INPUT")
    if not (_in_words(row) or _undrawn(row)):
        raise Problem(422, tr("{field} 用来设计一个新特效或画它的贴图，这个特效已经做好了", field="pictures"), code="VFX_INPUT")
    return references.pictures_of(store, [store.resolve(file).expanduser() for file in files])


def _made(row) -> None:
    """A row with nothing left to make has no use for its pictures any more."""
    if not _undrawn(row):
        row.pop("pictures", None)


def _undrawn(row) -> dict[str, str]:
    """The textures of the design in a row that are described and have no picture yet."""
    textures = (row.get("vfx") or {}).get("textures") or {}
    return {name: entry["prompt"] for name, entry in textures.items() if "url" not in entry and "textureId" not in entry}


def _nothing_missing(store, rows, opened, target):
    """Stops the request while nobody draws its pictures, or while this computer cannot simulate a gas that a picture is
    drawn beside or that goes into the bundle. Nothing takes the place of either."""
    from .vfx import design, gas, native

    count = sum(len(_undrawn(row)) for row in rows)
    if count and (nobody := vfx_textures.nobody_draws(ai.here(store), count)):
        raise nobody
    gas.check([name for row, found in zip(rows, opened) if found["graph"] is not None and (target in native.TARGETS or _undrawn(row))
               for name in design.to_simulate(found["graph"])], again=True)


def _picture_task(row, name: str, prompt: str, grid: list[int], on: list[str], shown: list[dict[str, Any]]) -> str:
    """What a picture is asked for under: in a run the same while its step goes on, and another one when the step is run again."""
    from .workflow import gates

    asked = [gates.task_id() if gates.current() else "", row["id"], name, prompt, grid, on, [Path(one["path"]).name for one in shown]]
    return "scene-texture:" + hashlib.sha256(json.dumps(asked, ensure_ascii=False).encode()).hexdigest()


def _make(store, rows, opened, target, keep, seen):
    """Has the effects described in words designed, and the textures drawn that are only described, both in the rows
    themselves and after what the pictures of a row show (`seen`, by its id). Neither a matching title nor an available
    preset authorizes substituting a design. `keep` is called after every part that was made. Returns the notes about
    pictures that came out smaller than they should be."""
    from .vfx import api as vfx_api, design

    _nothing_missing(store, rows, opened, target)
    for row, found in zip(rows, opened):
        if _in_words(row):
            procs.check_stop()
            plan = vfx_api.planned(store, prompt=row["prompt"], category=row.get("category"), color=row.get("color"),
                                   **_names(row), pictures=designing.references(seen[row["id"]]))
            del row["prompt"]
            row.update(assetId=found["assetId"], vfx=design.without_pictures(plan["graph"], keep_meshes=True),
                       **{key: plan[key] for key in ("name", "category", "color") if not row.get(key)})
            _made(row)
            keep()
            found["graph"] = design.with_blanks(plan["graph"])
    # Again, now that every design is known.
    _nothing_missing(store, rows, opened, target)
    notes, todo = [], [(row, name, prompt, *vfx_textures.asked_of(row["vfx"]["layers"], name)) for row in rows for name, prompt in _undrawn(row).items()]
    for row, name, prompt, grid, on in todo:
        procs.check_stop()
        try:
            made = vfx_textures.draw(ai.here(store), prompt, grid, on, task=_picture_task(row, name, prompt, grid, on, seen[row["id"]]), references=seen[row["id"]])
        except Problem as exc:
            raise Problem(exc.status, tr("贴图 {name} 没有画成：{reason}", name=name, reason=str(exc)), code=exc.code, extra={**exc.extra, "texture": name}) from exc
        if made.get("warning"):
            notes.append({"assetId": row["assetId"], "status": "smaller", "code": "VFX_TEXTURE", "texture": name, "message": made["warning"]})
        row["vfx"] = {**row["vfx"], "textures": {**row["vfx"]["textures"], name: {"textureId": made["textureId"], "prompt": prompt}}}
        _made(row)
        keep()
    return notes


def _open(store, row) -> dict[str, Any]:
    """What a row places, of two kinds:

    - a design in the row (`vfx`): used as it is, with the pictures its textures name by `textureId`;
    - a preset named by its id (`assetId`, `vfxIds`): an explicit reference. Its design comes from the cloud through the
      preset store. When the account cannot open it now (signed out, offline, no commercial licence, subscription
      lapsed, ...) nothing else is put in its place: the item keeps the reference (`originPreset`) with no design and
      an `unavailable` record {code, detail, assetId, ...} like a placed actor whose protected design cannot be
      unlocked on load (scenes.py), and a note says why. `closed` is the error, for what cannot go on without the
      design. An id the signed-in catalogue lacks is a wrong reference.
    """
    from . import vfx_library

    if row.get("vfx") is not None:
        aid = _text(row.get("assetId"), tr("特效 assetId"))
        return {"assetId": aid, "graph": vfx_textures.with_pictures(store, row["vfx"]), "origin": row.get("originPreset"),
                "preset": {"name": _text(row.get("name", aid), "name"), "color": _text(row.get("color"), "color"),
                           "category": _text(row.get("category"), "category")}}
    aid = _text(row.get("assetId"), tr("特效 assetId"))
    try:
        found = vfx_library.design(aid.removeprefix(vfx_library.FAMILY + "."))
    except Problem as exc:
        if exc.code == "PRESET_NOT_FOUND":
            raise
        unavailable = vfx_library.unavailable(aid, exc)
        hint = library.find(unavailable["assetId"]) or {}
        return {"assetId": aid, "graph": None, "origin": unavailable["assetId"], "unavailable": unavailable, "closed": exc,
                "preset": {"name": hint.get("name") or aid, "color": hint.get("color"),
                           "category": hint.get("category") or row.get("category")}}
    from .presets import store as preset_store

    preset = found["preset"]
    # A paid preset's origin travels with the item (the scene store seals such designs).
    return {"assetId": aid, "graph": found["graph"], "preset": preset,
            "origin": preset["assetId"] if preset_store.is_paid_tier(preset.get("tier")) else None}


def _placed(row, opened, actors, fps):
    """(item, notes): one effect in the scene, or what is wrong with its row."""
    from . import vfx_library
    from .vfx import api as vfx_api, item as vfx_item

    aid, preset, graph, unavailable, notes = opened["assetId"], opened["preset"], opened["graph"], opened.get("unavailable"), []
    if unavailable:
        notes.append({"assetId": aid, "status": "unavailable", "code": unavailable["code"],
                      "reason": unavailable["detail"],
                      "message": tr("「{id}」现在打不开（{reason}），场景里保留了这个特效的引用并标出原因，没有用别的特效代替。",
                                    id=aid, reason=unavailable["detail"])})
    item = {
        **_spatial(row, preset["name"]), "assetId": aid,
        **({"color": preset["color"]} if "color" not in row and preset["color"] else {}),
        **({"category": preset["category"]} if preset.get("category") else {}),
        "intensity": _number(row.get("intensity", 1), "intensity", 0, 2),
    }
    if opened["origin"]:
        item["originPreset"] = opened["origin"]
    binding = row.get("socketBinding")
    if binding is not None:
        if not isinstance(binding, dict) or not any(a["id"] == binding.get("actorId") for a in actors):
            raise Problem(422, tr("「{name}」绑定的角色不存在。", name=item["name"]))
    trigger = row.get("triggerEvent")
    if trigger is not None:
        if not isinstance(trigger, dict):
            raise Problem(422, tr("特效触发事件配置必须是对象。"))
        target_actor = next((a for a in actors if a["id"] == trigger.get("actorId")), None)
        if target_actor is None:
            raise Problem(422, tr("「{name}」触发事件绑定的角色不存在。", name=item["name"]))
        ev_name = _text(trigger.get("eventName"), "triggerEvent.eventName")
        actor_ev = next((e for e in (target_actor.get("events") or []) if e["name"] == ev_name), None)
        if actor_ev is None:
            raise Problem(422, tr("角色「{actor}」不存在显式事件「{event}」。", actor=target_actor["id"], event=ev_name))
        scenes.check_fields(trigger, frozenset(schema.ITEMS["fields"]["triggerEvent"]["fields"]), "triggerEvent")
        offset = _number(trigger.get("frameOffset", 0), "triggerEvent.frameOffset", -600, 600, integer=True)
        marker = trigger.get("marker")
        before = 0
        if marker is not None and graph is not None:
            # Designs run at 30 frames a second, the scene at its own rate.
            before = round(vfx_item.marker_frame(vfx_api.checked(graph)["design"], _text(marker, "triggerEvent.marker")) * fps / 30)
        elif marker is not None and unavailable:
            # When that moment comes is known to the design alone.
            raise vfx_library.closed([(item["name"], opened["closed"])])
        item["startFrame"] = max(0, int(target_actor["startFrame"]) + int(actor_ev["frame"]) + offset - before)
        item["triggerEvent"] = {"actorId": target_actor["id"], "eventName": ev_name, "frameOffset": offset,
                                **({"marker": marker} if marker is not None else {})}
    item["vfx"] = graph
    if unavailable:
        item["unavailable"] = unavailable
    return item, notes


def _names(row) -> dict[str, list[str]]:
    """The points, the models and the moments that a row expects of its design by name."""
    marker = (row.get("triggerEvent") or {}).get("marker")
    return {"points": [bound["point"] for bound in row.get("pointBindings") or ()], "bodies": [bound["body"] for bound in row.get("bodyBindings") or ()],
            "markers": [marker] if marker is not None else []}


def _check_words(row) -> None:
    """What can be said about an effect before it is designed."""
    from .vfx import schema as vfx_schema

    try:
        input_checks.validate_prompt(row["prompt"])
    except input_checks.InputError as exc:
        raise Problem(422, exc.user_message, code="VFX_INPUT") from exc
    if (color := row.get("color")) is not None and not (isinstance(color, str) and HEX.fullmatch(color)):
        raise Problem(422, tr("颜色格式无效，请使用 #RRGGBB"), code="VFX_INPUT")
    if row.get("category") not in (None, *vfx_schema.CATEGORIES):
        raise Problem(422, tr("不支持的特效类别 {value}，可用 {names}", value=row["category"], names="、".join(vfx_schema.CATEGORIES)), code="VFX_INPUT")
    if wrong := [name for names in _names(row).values() for name in names if not isinstance(name, str) or not vfx_schema.ID.fullmatch(name)]:
        raise Problem(422, tr("外部点、外部模型和触发点的名称以小写字母开头，只用小写字母、数字和下划线，最多 24 个字符：{names}", names=", ".join(map(str, wrong))), code="VFX_INPUT")


def _effects(store, rows, shown, scene, target, leave_out, keep):
    """(items, notes) for effects given as a design, named by the id of a preset, or described in words (`prompt`).
    `shown`: the designs of what was placed as a preview, by the id of the row; None for one an agent was not shown.
    `scene`: everything else of the scene they go into."""
    from . import vfx_library
    from .vfx import api as vfx_api, design, gas, item as vfx_item, schema as vfx_schema

    actors, fps = scene["actors"], scene["fps"]
    known = {actor["id"] for actor in actors}

    def loose(item) -> list[tuple[str, str]]:
        """Checks an item as far as its design is known. Returns what of it nothing in the scene moves or gives."""
        graph = None if item["vfx"] is None else vfx_item.source(scenes.bake_item(item), item["id"])["graph"]
        points, bodies = manifest.check_point_bindings(item, graph, known), manifest.check_body_bindings(item, graph, known)
        return [*([("VFX_POINTS", manifest.loose_points(item["name"], points))] if points else []),
                *([("VFX_BODIES", manifest.loose_bodies(item["name"], bodies))] if bodies else [])]

    # Whatever is wrong with a row stops the request before anything is made.
    opened, placed, closed, seen = [], [], [], {}
    for row in rows:
        seen[row["id"]] = _shown(store, row)
        if _in_words(row):
            if not row.get("prompt"):
                raise Problem(422, tr("请写一句话描述要做的特效"), code="VFX_INPUT")
            found = {"assetId": "designed." + uuid.uuid4().hex, "graph": None, "origin": None, "preset": {"name": _text(row["prompt"], "prompt")[:40], "color": None}}
        else:
            found = _open(store, row)
            if row.get("vfx") is not None:
                found["graph"], wrong = vfx_api.described(found["graph"])
                if wrong:
                    raise vfx_api.refusal(wrong[0])
                try:
                    design.to_simulate(found["graph"])  # compiles it, which finds what the format alone does not show
                except vfx_schema.SpecError as exc:
                    raise vfx_api.refusal(exc) from exc
                for name in _undrawn(row):
                    vfx_textures.asked_of(found["graph"]["layers"], name)
        opened.append(found)
        placed.append(_placed(row, found, actors, fps)[0])
        loose(placed[-1])
        if _in_words(row):
            _check_words(row)
        if found.get("closed"):
            closed.append((placed[-1]["name"], found["closed"]))
    whole = {**scene, "items": placed}
    scenes.check_scene(whole)
    for ident in dict.fromkeys(ident for row in (*scene["actors"], *placed) for rule in row.get("sounds") or () for ident in rule["audioIds"]):
        sound_library.path(store, ident)
    if target:
        engines.check_complete(store, whole, target, leave_out)
    if closed and any(_in_words(row) or _undrawn(row) for row in rows):
        raise vfx_library.closed(closed)
    items, notes = [], _make(store, rows, opened, target, keep, seen)
    for row, found in zip(rows, opened):
        item, said = _placed(row, _open(store, row) if row.get("vfx") is not None else found, actors, fps)
        items.append(item)
        notes.extend(said)
        if item.get("unavailable"):
            continue
        if item["id"] in shown and shown[item["id"]] != item["vfx"]:
            notes.append({"assetId": item["assetId"], "status": "replaced", "code": "VFX_PREVIEW", "message": scenes.replaced_previews([item["name"]])})
        notes += [{"assetId": item["assetId"], "status": "unbound", "code": code, "message": said} for code, said in loose(item)]
    # A gas that this computer cannot show does not make the design worse: it is placed, and said.
    for item in items:
        names = design.to_simulate(item["vfx"]) if item["vfx"] is not None else []
        if names and (problem := gas.obstacle(names, again=True)):
            notes.append({"assetId": item["assetId"], "status": "unsimulated", "code": problem.code,
                          "message": tr("特效「{name}」里模拟的流体在这台电脑上还不能播放。{reason}", name=item["name"], reason=str(problem))})
    return items, notes


def _audio(store, row):
    aid = _text(row.get("audioId"), "audioId")
    clip = sound_library.get(store, aid)
    sound_library.path(store, aid)
    category = row.get("category", clip["category"])
    if category not in sound_library.CATEGORIES:
        raise Problem(
            422,
            tr("无效的音频分类：{category}（可选：{allowed}）。", category=str(category), allowed=", ".join(sound_library.CATEGORIES)),
            code="SCENE_INVALID_AUDIO_CATEGORY",
        )
    return {
        **_base(row, clip["name"]), "audioId": aid, "url": clip["url"], "durationSec": clip["durationSec"],
        "category": category,
        "volume": _number(row.get("volume", 1), "volume", 0, 1.5), "muted": row.get("muted", False),
        "waveform": clip.get("waveform", [])[:96], "prompt": clip.get("prompt", ""),
    }


def compose_scene(store: Store, params: dict, *, name: str | None = None,
                  asset_id: str | None = None, audio_id: str | None = None, keep=None) -> dict:
    """Resolve references, save under a fresh ID, then optionally export. Never load a UI draft. `keep` gets the `items` as
    far as they are, after every design and picture that was made. When the export fails the scene stays, and the error
    names it in `sceneId`."""
    if not isinstance(params, dict):
        raise Problem(422, tr("场景参数必须是对象。"))
    scenes.check_scene_fields(params, extra=COMPOSE_FIELDS, row_extra={"prompt", "pictures"})
    title = _text(name or params.get("name") or tr("新建场景"), "name")
    scene = schema.blank(name=title, **{key: params[key] for key in (*GIVEN, "customAssets") if params.get(key) is not None})
    for key in ("fps", "frames"):
        _number(scene[key], key, schema.FORMAT[key]["min"], schema.FORMAT[key]["max"], integer=True)
    length = scene["frames"]
    target = params.get("target")
    if target is not None:
        engines.engine(target)
    leave_out = engines.leave_out(params.get("leaveOut"))
    scene["actors"] = _actors(store, list(_rows(params, "actors", "assetIds", "assetId", "actor", length, asset_id)))
    scene["audioClips"] = [_audio(store, row) for row in _rows(params, "audioClips", "audioIds", "audioId", "audio", length, audio_id)]
    sent = list(_rows(params, "items", "vfxIds", "assetId", "vfx", length))
    if schema.bare({**scene, "items": sent}):
        raise Problem(422, tr("场景里什么都没有，请至少给出一个模型、特效、音频、界面或布景。"))
    for row in sent:
        if row.get("vfx") is None and not row.get("originPreset"):
            for key in _PREVIEW:  # says something about a design that is not in the row
                row.pop(key, None)
    own = sent[:len(params.get("items", []))]  # without those `vfxIds` names
    rows = [_behind_preview(row) for row in sent]
    shown = {row["id"]: row.get("vfx") for row, named in zip(sent, rows) if named is not row}
    scenes.refuse_withheld(rows)
    kept: dict[str, Any] = {}
    with _handing_back(own, kept):
        scene["items"], notes = _effects(store, rows, shown, scene, target, leave_out, lambda: keep(own) if keep else None)
        return _saved(store, params, scene, notes, target, leave_out, kept)


def _saved(store, params, scene, effect_notes, target, leave_out, kept) -> dict:
    sounds = deal.dealt(store, scene)
    scene["audioClips"] = sounds["audioClips"]
    actors, items, audio = scene["actors"], scene["items"], scene["audioClips"]
    ident = "scene-" + uuid.uuid4().hex
    path = store.root / "exports" / "scenes" / (ident + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The file on disk is the stored form (paid preset designs sealed), never the working copy.
    with path.open("xb") as file:
        file.write(scenes.stored_scene_json(scene).encode())
    try:
        scenes.save_scene(store, scene_id=ident, name=scene["name"], scene=scene, description=str(params.get("description", "")))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    kept["sceneId"] = ident
    if target:
        result = engines.export(store, scene, target, "project", title=scene["name"], ident=ident, allowed=leave_out)
        result["warnings"] = result.pop("notes")
    else:  # an export says itself which sounds are missing
        result = {"counts": {"models": len(actors), "vfx": len(items), "audio": len(audio)}, "warnings": deal.missing_text(deal.missing(scene))}
    result["warnings"] += [n["text"] for n in sounds["notes"]]
    # Report unavailable explicit references without substituting an unrelated design.
    result["effects"] = effect_notes
    # The export says some of it already.
    result["warnings"].extend(n["message"] for n in effect_notes if n["message"] not in result["warnings"])
    if schema.bare({**scene, "audioClips": []}):
        result["warnings"].append(tr("仅含声音，场景没有可见模型或特效。"))
    if params.get("shots") is None:
        result["warnings"].append(tr("没有给出镜头，场景先用一个对着全部内容的镜头。"))
    return {**result, "sceneId": ident, "sceneName": scene["name"], "scenePath": str(path.resolve())}
