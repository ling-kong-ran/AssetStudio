"""Build a new editable scene from local library IDs without a running UI."""

from __future__ import annotations

import json
import math
import struct
import uuid
from contextlib import contextmanager
from typing import Any

from . import ai_keys, planner, scene_director, scenes, sfx_engine, vfx_textures
from .i18n import tr
from .presets import library
from .store import Problem, Store, inspect_glb_meta


# What a compose request adds to the scene fields (scenes.SCENE_FIELDS).
COMPOSE_FIELDS = frozenset({"assetIds", "vfxIds", "audioIds", "description", "target", "leaveOut"})
# Nothing here works on these. They go into the scene as they were sent, as when it is saved.
_AS_SENT = ("defaultName", "audioCues", "customAssets", "selectedId", "bindingModes", "audioLinks")
# Of a row: for the request alone, or written with the design by whoever opens or stores it.
_NOT_SENT = frozenset({"prompt", "originPreset", "unavailable", "vfxProtected", scenes.WITHHELD})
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
        frame = _number(row.get("startFrame", 0), "startFrame", 0, min(length - 1, 179), integer=True)
        yield {**row, "id": ident, "startFrame": frame}


def _base(row, default_name):
    return {**{key: value for key, value in row.items() if value is not None and key not in _NOT_SENT},
            "id": row["id"], "name": _text(row.get("name") or default_name, "name")[:80],
            "startFrame": row["startFrame"]}


def _spatial(row, name, max_scale):
    return {
        **_base(row, name),
        **{axis: _number(row.get(axis, 0), axis, -1000, 1000) for axis in ("x", "y", "z")},
        "rotation": _number(row.get("rotation", 0), "rotation", -3600, 3600),
        "scale": _number(row.get("scale", 1), "scale", .05, max_scale),
        "visible": row.get("visible", True),
    }


def _footprint(source) -> float:
    """Estimate static local XZ bounds from POSITION only, excluding normals and tangents."""
    # inspect_glb_meta already checked the GLB header, chunk size and embedded buffers.
    with source.open("rb") as stream:
        stream.seek(12)
        length, _ = struct.unpack("<I4s", stream.read(8))
        doc = json.loads(stream.read(length))
    radius = 0.0
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            accessor = doc["accessors"][part["attributes"]["POSITION"]]
            if "min" not in accessor or "max" not in accessor:
                return 1.0
            x, z = (max(abs(accessor["min"][i]), abs(accessor["max"][i])) for i in (0, 2))
            radius = max(radius, math.hypot(x, z))
    return max(.35, radius)


def _actors(store, rows):
    actors = []
    radii = {}
    cache = {}
    for row in rows:
        aid = _text(row.get("assetId"), "assetId")
        if aid not in cache:
            asset = store.asset(aid)
            with store.open_asset_path(aid) as source:
                meta = inspect_glb_meta(source)
                if not meta["mesh_count"] and meta["animation_count"] != 1:
                    raise Problem(422, tr("「{name}」无可见模型。纯动作素材需包含单个片段。", name=asset["name"]))
                # Static mesh bounds are useful for wide props. Animation accessors are in joint space.
                radius = 1.0
                if meta["mesh_count"] and not meta["animation_count"] and not meta["joint_count"]:
                    try:
                        radius = _footprint(source)
                    except (IndexError, TypeError, ValueError, KeyError, OverflowError) as exc:
                        raise Problem(422, tr("无法读取「{name}」的网格尺寸。", name=asset["name"])) from exc
            cache[aid] = asset, meta, radius
        asset, meta, radius = cache[aid]
        category = asset["category"]
        role = "prop"
        if (not meta["mesh_count"] or meta["joint_count"] >= 5
                or category in ("character_anim", "motion_clip", "rigged_char", "character")):
            role = "character"
        elif category in ("environment", "scene_environment"):
            role = "environment"
        role = row.get("role", role)
        if role not in ("character", "prop", "environment"):
            raise Problem(422, tr("role 需要 character、prop 或 environment。"))
        events: list[dict[str, Any]] = []
        raw_events = row.get("events")
        if raw_events is not None:
            if not isinstance(raw_events, list):
                raise Problem(422, tr("角色事件列表必须是数组。"))
            seen_events: set[str] = set()
            for ev_i, ev in enumerate(raw_events, 1):
                if not isinstance(ev, dict):
                    raise Problem(422, tr("角色第 {index} 个事件必须是对象。", index=ev_i))
                ev_name = _text(ev.get("name"), "events[].name")[:64]
                ev_frame = _number(ev.get("frame", 0), "events[].frame", 0, 1000000, integer=True)
                if ev_name in seen_events:
                    raise Problem(422, tr("角色事件名称「{name}」重复。", name=ev_name))
                seen_events.add(ev_name)
                ev_entry: dict[str, Any] = {"name": ev_name, "frame": ev_frame}
                if ev.get("socket") is not None:
                    ev_entry["socket"] = _text(ev.get("socket"), "events[].socket")[:80]
                events.append(ev_entry)
        actor_entry = {
            **_spatial(row, asset["name"], 25), "assetId": aid, "role": role,
            "clipIndex": _number(row.get("clipIndex", 0), "clipIndex", 0,
                                 min(64, max(0, meta["animation_count"] - 1)), integer=True),
            "speed": _number(row.get("speed", 1), "speed", .1, 4),
            "loop": row.get("loop", True),
        }
        if events:
            actor_entry["events"] = events
        actors.append(actor_entry)
        radii[row["id"]] = radius * actors[-1]["scale"] + .15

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
    return actors, radii


@contextmanager
def _handing_back(rows, kept):
    """An error says what there is by now: the effects as far as they were made, as `items` (sent again, nothing of it is
    paid for twice), and what was put into `kept`."""
    given = [dict(row) for row in rows]
    try:
        yield
    except Exception as exc:
        made = {**kept, **({"items": rows} if rows != given else {})}
        if not made:
            raise
        problem = exc if isinstance(exc, Problem) else Problem(500, f"{type(exc).__name__}: {exc}"[:400])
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


def _undrawn(row) -> dict[str, str]:
    """The textures of the design in a row that are described and have no picture yet."""
    textures = (row.get("vfx") or {}).get("textures") or {}
    return {name: entry["prompt"] for name, entry in textures.items() if "url" not in entry and "textureId" not in entry}


def _nothing_missing(store, rows, opened, target):
    """Stops the request while nobody draws its pictures, or while this computer cannot simulate a gas that a picture is
    paid beside or that goes into the bundle. Nothing takes the place of either."""
    from .vfx import design, gas, native

    count = sum(len(_undrawn(row)) for row in rows)
    if count and not ai_keys.get_active_image_config(store):
        raise vfx_textures.nobody_draws(count)
    gas.check([name for row, found in zip(rows, opened) if found["graph"] is not None and (target in native.TARGETS or _undrawn(row))
               for name in design.to_simulate(found["graph"])], again=True)


def _make(store, rows, opened, target, keep):
    """Has the effects described in words designed, and the textures drawn that are only described, both in the rows
    themselves. Neither a matching title nor an available preset authorizes substituting a design. `keep` is called after
    every part that was paid for. Returns the notes about pictures that came out smaller than they should be."""
    from .vfx import api as vfx_api, design

    _nothing_missing(store, rows, opened, target)
    for row, found in zip(rows, opened):
        if _in_words(row):
            points, markers = _names(row)
            plan = vfx_api.planned(store, prompt=row["prompt"], category=row.get("category"), color=row.get("color"),
                                   points=points, markers=markers)
            del row["prompt"]
            row.update(assetId="designed." + uuid.uuid4().hex, vfx=design.without_pictures(plan["graph"]),
                       **{key: plan[key] for key in ("name", "category", "color") if not row.get(key)})
            keep()
            found["graph"] = design.with_blanks(plan["graph"])
    # Again, now that every design is known.
    _nothing_missing(store, rows, opened, target)
    notes, todo = [], [(row, name, prompt, vfx_textures.grid_of(row["vfx"], name)) for row in rows for name, prompt in _undrawn(row).items()]
    for row, name, prompt, grid in todo:
        try:
            made = vfx_textures.generate_vfx_texture(store, prompt=prompt, grid=grid)
        except Problem as exc:
            exc.extra = {**exc.extra, "texture": name}
            raise
        except Exception as exc:  # the connection to the provider was cut off, for one
            raise Problem(502, tr("贴图 {name} 没有画成：{reason}", name=name, reason=str(exc)[:200]), code="VFX_TEXTURE",
                          extra={"texture": name}) from exc
        if made.get("warning"):
            notes.append({"assetId": row["assetId"], "status": "smaller", "code": "VFX_TEXTURE", "texture": name, "message": made["warning"]})
        row["vfx"] = {**row["vfx"], "textures": {**row["vfx"]["textures"], name: {"textureId": made["textureId"], "prompt": prompt}}}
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
        **_spatial(row, preset["name"], 20), "assetId": aid,
        "color": row.get("color", preset["color"]),
        **({"category": preset["category"]} if preset.get("category") else {}),
        "intensity": _number(row.get("intensity", 1), "intensity", 0, 2),
    }
    if opened["origin"]:
        item["originPreset"] = opened["origin"]
    binding = row.get("socketBinding")
    if binding is not None:
        if not isinstance(binding, dict) or not any(a["id"] == binding.get("actorId") for a in actors):
            raise Problem(422, tr("「{name}」绑定的角色不存在。", name=item["name"]))
        mode = binding.get("mode", "follow")
        if mode not in ("follow", "detach_at_start"):
            raise Problem(422, tr("特效绑定模式无效。"))
        item["socketBinding"] = {"actorId": binding["actorId"], "mode": mode,
                                 "boneName": _text(binding.get("boneName", "Root"), "boneName")}
    if row.get("pointBindings") is not None:
        item["pointBindings"] = row["pointBindings"]
    if row.get("quality") is not None:
        if row["quality"] not in ("low", "medium", "high"):
            raise Problem(422, tr("特效品质档位仅支持 low、medium 或 high。"))
        item["quality"] = row["quality"]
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
        scenes.check_fields(trigger, scenes.TRIGGER_FIELDS, "triggerEvent")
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


def _names(row) -> tuple[list[str], list[str]]:
    """The points and the moments that a row expects of its design by name."""
    marker = (row.get("triggerEvent") or {}).get("marker")
    return [bound["point"] for bound in row.get("pointBindings") or ()], [marker] if marker is not None else []


def _check_words(row) -> None:
    """What can be said about an effect before it is designed."""
    from .vfx import schema

    try:
        planner.validate_prompt(row["prompt"])
    except planner.PlannerValidationError as exc:
        raise Problem(422, exc.user_message, code="VFX_INPUT") from exc
    if (color := row.get("color")) is not None and not (isinstance(color, str) and schema.HEX.fullmatch(color)):
        raise Problem(422, tr("颜色格式无效，请使用 #RRGGBB"), code="VFX_INPUT")
    if row.get("category") not in (None, *planner.VFX_PRIMARY_CATEGORIES):
        raise Problem(422, tr("不支持的特效类别 {value}，可用 {names}", value=row["category"], names="、".join(planner.VFX_PRIMARY_CATEGORIES)), code="VFX_INPUT")
    points, markers = _names(row)
    if wrong := [name for name in (*points, *markers) if not isinstance(name, str) or not schema.ID.fullmatch(name)]:
        raise Problem(422, tr("外部点和触发点的名称以小写字母开头，只用小写字母、数字和下划线，最多 24 个字符：{names}", names=", ".join(map(str, wrong))), code="VFX_INPUT")
    if len(points) > schema.MAX_POINTS:
        raise Problem(422, tr("一个特效最多 {limit} 个外部点，这里绑定了 {count} 个", limit=schema.MAX_POINTS, count=len(points)), code="VFX_INPUT")


def _effects(store, rows, shown, actors, fps, target, keep):
    """(items, notes) for effects given as a design, named by the id of a preset, or described in words (`prompt`).
    `shown`: the designs of what was placed as a preview, by the id of the row; None for one an agent was not shown."""
    from . import vfx_library
    from .vfx import api as vfx_api, design, gas, item as vfx_item, schema

    known = {actor["id"] for actor in actors}

    def loose_points(item) -> list[str]:
        """Checks an item as far as its design is known. Returns the points that nothing in the scene moves."""
        graph = None if item["vfx"] is None else vfx_item.source(scenes.bake_item(item), item["id"])["graph"]
        return scene_director.check_point_bindings(item, graph, known)

    # Whatever is wrong with a row stops the request before anything is paid for.
    opened, closed = [], []
    for row in rows:
        if _in_words(row):
            if not row.get("prompt"):
                raise Problem(422, tr("请写一句话描述要做的特效"), code="VFX_INPUT")
            found = {"assetId": "", "graph": None, "origin": None, "preset": {"name": _text(row["prompt"], "prompt")[:40], "color": None}}
        else:
            found = _open(store, row)
            if row.get("vfx") is not None:
                graph = found["graph"]
                found["graph"] = vfx_api.checked(design.with_blanks(graph) if isinstance(graph, dict) else graph)
                try:
                    design.to_simulate(found["graph"])  # compiles it, which finds what the format alone does not show
                except schema.SpecError as exc:
                    raise vfx_api.refusal(exc) from exc
                for name in _undrawn(row):
                    vfx_textures.grid_of(found["graph"], name)
        opened.append(found)
        item = _placed(row, found, actors, fps)[0]
        loose_points(item)
        if _in_words(row):
            _check_words(row)
        if found.get("closed"):
            closed.append((item["name"], found["closed"]))
    if closed and any(_in_words(row) or _undrawn(row) for row in rows):
        raise vfx_library.closed(closed)
    items, notes = [], _make(store, rows, opened, target, keep)
    for row, found in zip(rows, opened):
        item, said = _placed(row, _open(store, row) if row.get("vfx") is not None else found, actors, fps)
        items.append(item)
        notes.extend(said)
        if item.get("unavailable"):
            continue
        if item["id"] in shown and shown[item["id"]] != item["vfx"]:
            notes.append({"assetId": item["assetId"], "status": "replaced", "code": "VFX_PREVIEW", "message": scenes.replaced_previews([item["name"]])})
        if loose := loose_points(item):
            notes.append({"assetId": item["assetId"], "status": "unbound", "code": "VFX_POINTS",
                          "message": scene_director.loose_points(item["name"], loose)})
    # A gas that this computer cannot show does not make the design worse: it is placed, and said.
    waiting = [item for item in items if item["vfx"] is not None and design.to_simulate(item["vfx"])]
    if waiting and (problem := gas.obstacle(again=True)):
        notes += [{"assetId": item["assetId"], "status": "unsimulated", "code": problem.code,
                   "message": tr("特效「{name}」的气体在这台电脑上还不能播放。{reason}", name=item["name"], reason=str(problem))} for item in waiting]
    return items, notes


def _audio(store, row):
    aid = _text(row.get("audioId"), "audioId")
    clip = sfx_engine.get_audio(store, aid)
    sfx_engine.get_audio_file(store, aid)
    category = row.get("category", clip["category"])
    if category not in sfx_engine.CATEGORIES:
        raise Problem(
            422,
            tr("无效的音频分类：{category}（可选：{allowed}）。", category=str(category), allowed=", ".join(sfx_engine.CATEGORIES)),
            code="SCENE_INVALID_AUDIO_CATEGORY",
        )
    return {
        **_base(row, clip["name"]), "audioId": aid, "url": clip["url"], "durationSec": clip["durationSec"],
        "category": category,
        "volume": _number(row.get("volume", .85), "volume", 0, 1.5), "muted": row.get("muted", False),
        "waveform": clip.get("waveform", [])[:96], "prompt": clip.get("prompt", "")[:240],
    }


def compose_scene(store: Store, params: dict, *, name: str | None = None,
                  asset_id: str | None = None, audio_id: str | None = None, keep=None) -> dict:
    """Resolve references, save under a fresh ID, then optionally export. Never load a UI draft. `keep` gets the `items` as
    far as they are, after every design and picture that was paid for. When the export fails the scene stays, and the error
    names it in `sceneId`."""
    if not isinstance(params, dict):
        raise Problem(422, tr("场景参数必须是对象。"))
    scenes.check_scene_fields(params, extra=COMPOSE_FIELDS, row_extra={"prompt"})
    title = _text(name or params.get("name") or tr("新建场景"), "name")[:80]
    length = _number(params.get("durationFrames", 180), "durationFrames", 1, 1000000, integer=True)
    fps = _number(params.get("fps", 30), "fps", 1, 240, integer=True)
    target = scene_director.export_target(params) if params.get("target") else None
    actors, radii = _actors(store, list(_rows(params, "actors", "assetIds", "assetId", "actor", length, asset_id)))
    audio = [_audio(store, row) for row in _rows(params, "audioClips", "audioIds", "audioId", "audio", length, audio_id)]
    try:
        camera = scene_director._camera(params)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Problem(422, tr("相机参数无效。")) from exc
    look = {"fps": fps, "durationFrames": length, "camera": camera, "environment": scene_director._environment(params)}
    sent = list(_rows(params, "items", "vfxIds", "assetId", "vfx", length))
    for row in sent:
        if row.get("vfx") is None and not row.get("originPreset"):
            for key in _PREVIEW:  # says something about a design that is not in the row
                row.pop(key, None)
    own = sent[:len(params.get("items", []))]  # without those `vfxIds` names
    rows = [_behind_preview(row) for row in sent]
    shown = {row["id"]: row.get("vfx") for row, named in zip(sent, rows) if named is not row}
    scenes.refuse_withheld(rows)
    if target:
        scene_director.check_complete({"items": rows, "audioClips": audio, "audioCues": params.get("audioCues")}, target, params.get("leaveOut"))
    kept: dict[str, Any] = {}
    with _handing_back(own, kept):
        items, notes = _effects(store, rows, shown, actors, fps, target, lambda: keep(own) if keep else None)
        return _saved(store, params, title, actors, radii, items, notes, audio, look, kept)


def _saved(store, params, title, actors, radii, items, effect_notes, audio, look, kept) -> dict:
    camera, length, fps = look["camera"], look["durationFrames"], look["fps"]
    if not actors and not items and not audio:
        raise Problem(422, tr("请提供至少一个模型、特效或音频 ID。") +
                      "".join(" " + n["message"] for n in effect_notes), extra={"effects": effect_notes})
    if actors and not params.get("camera"):
        anchors = actors + [item for item in items if not item.get("socketBinding")]
        center, extent = [], []
        for axis in ("x", "y", "z"):
            low = min(a[axis] - radii.get(a["id"], 2) for a in anchors)
            high = max(a[axis] + radii.get(a["id"], 2) for a in anchors)
            center.append((low + high) / 2)
            extent.append((high - low) / 2)
        x, y, z = (round(v, 5) for v in center)
        y += .8 if items or any(a["role"] == "character" for a in actors) else .5
        distance = max(2.8, extent[0] * 1.9, extent[1] * 3.1) + extent[2]
        camera.update(position=[x, y + distance * .25, z + distance], target=[x, y, z])
    scene = {
        "selectedId": items[0]["id"] if items else None, "customAssets": [], **{key: params[key] for key in _AS_SENT if key in params},
        "name": title, "actors": actors, "items": items, "audioClips": audio, **look,
    }
    try:
        encoded = json.dumps(scene, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (ValueError, TypeError) as exc:
        raise Problem(422, tr("场景包含非 JSON 数据。")) from exc
    if len(encoded) > scenes.MAX_SCENE_JSON_BYTES:
        raise Problem(413, tr("场景数据超过 16 MiB 上限。"))
    ident = "scene-" + uuid.uuid4().hex
    path = store.root / "exports" / "scenes" / (ident + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The file on disk is the stored form (paid preset designs sealed), never the working copy.
    with path.open("xb") as file:
        file.write(scenes.stored_scene_json(scene).encode())
    try:
        scenes.save_scene(store, scene_id=ident, name=title, scene=scene, description=str(params.get("description", "")))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    kept["sceneId"] = ident
    result = {"counts": {"models": len(actors), "vfx": len(items), "audio": len(audio)}, "warnings": []}
    if params.get("target"):
        result = scene_director.export_scene_bundle(store, {**scene, **{key: params[key] for key in ("target", "leaveOut") if key in params}})
    # Report unavailable explicit references without substituting an unrelated design.
    result["effects"] = effect_notes
    # The export says some of it already.
    result["warnings"].extend(n["message"] for n in effect_notes if n["message"] not in result["warnings"])
    if not items and not actors:
        result["warnings"].append(tr("仅含声音，场景没有可见模型或特效。"))
    if fps != 30 or length != 180:
        result["warnings"].append(tr("导出沿用指定时长和帧率，编辑器时间线固定为 180 帧、30 fps。"))
    return {**result, "sceneId": ident, "sceneName": title, "scenePath": str(path.resolve())}
