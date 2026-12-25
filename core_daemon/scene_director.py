"""Scene Director AI frame-editing and complete Scene Assembly Bundle exporter for AssetStudio."""
from __future__ import annotations

import copy
import io
import json
import math
import re
import shutil
import struct
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from . import ai, input_checks, scenes, scene_runtime
from .engine_place import write_file
from .formats import group
from .i18n import tr
from .presets import licence_mark
from .scene_design import camera, schema
from .sound_design import deal, engines, library
from .sound_design.cues import Moment, cues
from .store import Problem, Store, inspect_glb_bytes_meta
from .workflow import procs


_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_PATCH_OPS = ("set", "scale", "shift")

# (kind, field) -> (type_tag, allowed_ops, range_bounds_or_None, label_fn). A `sound` is one of the `sounds` of a row.
_PATCH_FIELD_SPECS: dict[tuple[str, str], tuple[str, tuple[str, ...], tuple[float, float] | None, Any]] = {
    ("vfx", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("vfx", "scale"): ("float", ("set", "scale", "shift"), schema.limits("items", "scale"), lambda: tr("缩放")),
    ("vfx", "intensity"): ("float", ("set", "scale", "shift"), schema.limits("items", "intensity"), lambda: tr("亮度")),
    ("vfx", "color"): ("hex", ("set",), None, lambda: tr("颜色")),
    ("actor", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("actor", "speed"): ("float", ("set", "scale", "shift"), schema.limits("actors", "speed"), lambda: tr("播放速度")),
    ("audio", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("audio", "volume"): ("float", ("set", "scale", "shift"), schema.limits("audioClips", "volume"), lambda: tr("音量")),
    ("audio", "muted"): ("bool", ("set",), None, lambda: tr("静音")),
    ("sound", "volume"): ("float", ("set", "scale", "shift"), schema.limits("actors", "sounds", "volume"), lambda: tr("音量")),
    ("sound", "spread"): ("float", ("set", "scale", "shift"), schema.limits("actors", "sounds", "spread"), lambda: tr("强弱差别")),
    ("sound", "delay"): ("int", ("set", "shift"), schema.limits("actors", "sounds", "delay"), lambda: tr("延后")),
}
_SOUND_STANDARDS = schema.standards(schema.ACTORS["fields"]["sounds"]["fields"])

# A sound that a frame edit adds: one that the library has, or in words one that is still missing.
NEW_SOUND = group(dict(name=schema.ROW["name"], frame=schema.ROW["startFrame"], audioIds=dict(schema.SOUND_IDS, optional=True),
                       request=dict(schema.CUES["fields"]["request"], optional=True)), "")
# What a frame edit adds to the scene it carries (scenes.SCENE_FIELDS).
EDIT_FIELDS = frozenset({"instruction", "issues", "patches", "at", "selectedItemId", "selectedActorId", "selectedAudioId"})
EXPORT_FIELDS = frozenset({"scene", "sceneId", "name", "target", "leaveOut"})
# What a person may agree to go without: `effects` where the engine has no player for them, `sounds` that are still missing,
# and `interfaces`, which no engine gets with a scene yet.
LEAVE_OUT = ("effects", "sounds", "interfaces")
TARGETS = ("godot", "unity", "unreal", "blender")


def _check_range(value: float, lower: float, upper: float, label: str) -> float:
    if not lower <= value <= upper:
        raise Problem(422, tr("{label}超出范围，应为 {lower} 至 {upper}。请调整指令。", label=label, lower=lower, upper=upper))
    return value


def _length(scene: dict[str, Any]) -> int:
    raw = scene.get("frames")
    if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= schema.LONGEST:
        raise Problem(422, tr("缺少有效的场景总帧数（frames，需为 1 至 {most} 的整数）。", most=schema.LONGEST), code="SCENE_BAD_DURATION")
    return raw


def _check_edit(scene: dict[str, Any]) -> None:
    """An edit carries a part of a scene. Sounds of rows, and clips among which some are dealt, are read as a whole and have to
    be in the format; the fields of other rows are only read when they are changed."""
    scenes.check_scene_fields(scene, extra=EDIT_FIELDS)
    rows = {key: [row for row in scene.get(key) or () if isinstance(row, dict)] for key in ("actors", "items")}
    ids = [[row.get("id") for row in rows[key]] for key in rows]
    schema.refuse([
        *(wrong for key in rows for row in rows[key] if row.get("sounds") is not None
          for wrong in schema.row_problems(row["sounds"], {**schema.ACTORS["fields"]["sounds"], "optional": False}, f"{key}.{row.get('id')}.sounds", *ids)),
        *(schema.row_problems(scene["audioClips"], schema.FORMAT["audioClips"], "audioClips", *ids)
          if any(isinstance(clip, dict) and clip.get("by") for clip in scene.get("audioClips") or ()) else ()),
    ])


# What the model that plans an edit is told of the rows of a scene. Not every one has every field.
_TOLD = {
    "items": ("id", "name", "category", "startFrame", "scale", "intensity", "color", "visible"),
    "actors": ("id", "name", "role", "startFrame", "speed", "visible"),
    "audioClips": ("id", "name", "category", "startFrame", "durationSec", "volume", "muted", "by"),
}
_TOLD_SOUND = ("id", "name", "when", "delay", "volume", "spread", "request")


def _told(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: row[key] for key in keys if row.get(key) is not None}


def summarize_scene_for_edit(scene: dict[str, Any], frame: int | None = None, named: tuple[str, ...] = ()) -> dict[str, Any]:
    """The rows of a scene for `plan_scene_edit`, which names them by id. Sounds that were dealt from a sound of a row
    stand there once, as that sound with how often it plays; single ones only when they are heard at `frame` or `named` by the
    request."""
    length, fps = _length(scene), scene.get("fps")
    rows = {key: [row for row in scene.get(key) or [] if isinstance(row, dict) and row.get("id")] for key in _TOLD}
    dealt = [clip["by"] for clip in rows["audioClips"] if clip.get("by")]

    def meant(clip: dict[str, Any]) -> bool:
        if not clip.get("by") or clip["id"] in named:
            return True
        return frame is not None and bool(fps) and clip["startFrame"] <= frame < clip["startFrame"] + clip["durationSec"] * fps

    out: dict[str, Any] = {"frames": length, "fps": fps, "audioClips": [_told(clip, _TOLD["audioClips"]) for clip in rows["audioClips"] if meant(clip)]}
    for key in ("items", "actors"):
        out[key] = [{**_told(row, _TOLD[key]), **({"sounds": [
            {**_told(sound, _TOLD_SOUND), "plays": dealt.count({"row": row["id"], "sound": sound["id"]})} for sound in row["sounds"]]} if row.get("sounds") else {})}
            for row in rows[key]]
    return out


def apply_scene_frame_patches(
    scene: dict[str, Any],
    frame: int | None,
    patches: list[dict[str, Any]],
    *,
    store: Store | None = None,
) -> dict[str, Any]:
    """Validate and apply explicit structured patches against scene rows. No text guessing or fallbacks."""
    _check_edit(scene)
    duration = _length(scene)
    end = duration - 1
    if frame is not None:
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise Problem(422, tr("帧号必须为整数。"), code="SCENE_BAD_FRAME")
        frame = int(_check_range(frame, 0, end, tr("帧号")))
    if not isinstance(patches, list) or not patches:
        raise Problem(422, tr("patches 必须是非空数组。"), code="SCENE_BAD_PATCH")

    vfx_rows = scene.get("items") or []
    actor_rows = scene.get("actors") or []
    audio_rows = scene.get("audioClips") or []

    indexed: dict[str, tuple[str, dict[str, Any]]] = {}
    for kind, rows in (("vfx", vfx_rows), ("actor", actor_rows), ("audio", audio_rows)):
        if not isinstance(rows, list):
            raise Problem(422, tr("{kind} 数据格式无效。", kind=kind), code="SCENE_BAD_PATCH")
        for row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                raise Problem(422, tr("场景行缺少有效的 id。"), code="SCENE_BAD_PATCH")
            rid = str(row["id"])
            if rid in indexed:
                raise Problem(422, tr("场景对象 ID 重复：{id}", id=rid), code="SCENE_DUPLICATE_ID")
            indexed[rid] = (kind, row)

    # What the rows become, so that several patches of one row go on from one another.
    drafts: dict[str, dict[str, Any]] = {}
    planned_updates: dict[str, dict[str, Any]] = {}
    planned_sounds: list[dict[str, Any]] = []
    normalized_patches: list[dict[str, Any]] = []
    log: list[str] = []

    for patch in patches:
        if not isinstance(patch, dict):
            raise Problem(422, tr("每个 patch 必须是对象。"), code="SCENE_BAD_PATCH")

        if "addSound" in patch:
            if set(patch.keys()) != {"addSound"}:
                raise Problem(422, tr("addSound 补丁格式无效。"), code="SCENE_BAD_PATCH")
            for wrong in schema.row_problems(patch["addSound"], NEW_SOUND, "addSound"):
                raise Problem(422, str(wrong), code="SCENE_BAD_PATCH")
            snd = patch["addSound"]
            if bool(snd.get("audioIds")) == bool(snd.get("request")):
                raise Problem(422, tr("addSound 写 audioIds（音效库里的声音）或 request（缺的是什么声音），二选一。"), code="SCENE_BAD_PATCH")
            _check_range(snd["frame"], 0, end, tr("起始帧"))
            planned_sounds.append(snd)
            normalized_patches.append({"addSound": snd})
            continue

        allowed_keys = {"targetId", "field", "op", "value"}
        if patch.keys() - {"sound"} != allowed_keys:
            raise Problem(
                422,
                tr("补丁必须包含 targetId、field、op、value 字段。"),
                code="SCENE_BAD_PATCH",
            )
        target_id = str(patch.get("targetId") or "").strip()
        if not target_id or target_id not in indexed:
            raise Problem(422, tr("找不到目标对象：{id}", id=target_id or "<empty>"), code="SCENE_UNKNOWN_TARGET")
        field = str(patch.get("field") or "").strip()
        op = str(patch.get("op") or "").strip()
        value = patch.get("value")
        kind, row = indexed[target_id]
        draft = drafts.setdefault(target_id, {**row, "sounds": copy.deepcopy(row.get("sounds"))})
        changed, where = draft, row.get("name") or target_id
        if "sound" in patch:
            changed = next((one for one in draft.get("sounds") or () if one["id"] == patch["sound"]), None)
            if changed is None:
                raise Problem(422, tr("「{name}」没有声音 {id}。", name=where, id=patch["sound"]), code="SCENE_UNKNOWN_TARGET")
            kind, where = "sound", f"{where} · {changed.get('name') or changed['id']}"

        spec = _PATCH_FIELD_SPECS.get((kind, field))
        if spec is None:
            valid_fields = sorted(f for (k, f) in _PATCH_FIELD_SPECS if k == kind)
            raise Problem(
                422,
                tr("对象「{id}」（{kind}）不支持字段「{field}」（可选：{allowed}）。", id=target_id, kind=kind, field=field, allowed=", ".join(valid_fields)),
                code="SCENE_BAD_PATCH_FIELD",
            )
        type_tag, allowed_ops, bounds, label_fn = spec
        if op not in _PATCH_OPS or op not in allowed_ops:
            raise Problem(
                422,
                tr("字段「{field}」不支持操作「{op}」（可选：{allowed}）。", field=field, op=op, allowed=", ".join(allowed_ops)),
                code="SCENE_BAD_PATCH_OP",
            )

        cur = changed.get(field, _SOUND_STANDARDS.get(field) if kind == "sound" else None)
        if op != "set" and cur is None:
            raise Problem(422, tr("「{name}」没有写 {field}，不能在它上面增减，请直接给出数值。", name=where, field=field), code="SCENE_BAD_PATCH_VALUE")
        if type_tag == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise Problem(422, tr("字段「{field}」的数值必须为整数。", field=field), code="SCENE_BAD_PATCH_VALUE")
            new_val: Any = value if op == "set" else int(cur) + value
            new_val = int(_check_range(new_val, *(bounds or (0, end)), label_fn()))
        elif type_tag == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise Problem(422, tr("字段「{field}」的数值无效。", field=field), code="SCENE_BAD_PATCH_VALUE")
            fval = float(value)
            if op == "set":
                new_val = round(fval, 4)
            elif op == "scale":
                new_val = round(float(cur) * fval, 4)
            else:
                new_val = round(float(cur) + fval, 4)
            assert bounds is not None
            new_val = _check_range(new_val, bounds[0], bounds[1], label_fn())
        elif type_tag == "hex":
            if not isinstance(value, str) or not _HEX_COLOR_RE.match(value.strip()):
                raise Problem(422, tr("颜色必须为 #RRGGBB 十六进制格式。"), code="SCENE_BAD_PATCH_VALUE")
            new_val = value.strip().lower()
        elif type_tag == "bool":
            if type(value) is not bool:
                raise Problem(422, tr("字段「{field}」必须为布尔值。", field=field), code="SCENE_BAD_PATCH_VALUE")
            new_val = value
        else:
            raise Problem(422, tr("不支持的字段类型：{field}", field=field), code="SCENE_BAD_PATCH_FIELD")

        changed[field] = new_val
        # The sounds of a row are one field of it, and go back whole.
        planned_updates.setdefault(target_id, {}).update({"sounds": draft["sounds"]} if kind == "sound" else {field: new_val})
        normalized_patches.append(dict(patch))
        log.append(tr("「{name}」{changes}", name=where, changes=f"{label_fn()} {new_val}"))

    result: dict[str, Any] = {
        "ok": True,
        "frame": frame,
        "patches": normalized_patches,
        "vfxPatches": [],
        "audioPatches": [],
        "actorPatches": [],
        "audioToAdd": [],
        "audioCues": [],
    }
    bucket_map = {"vfx": "vfxPatches", "actor": "actorPatches", "audio": "audioPatches"}
    for target_id, patch_map in planned_updates.items():
        result[bucket_map[indexed[target_id][0]]].append({"id": target_id, **patch_map})

    for snd in planned_sounds:
        if not snd.get("audioIds"):
            result["audioCues"].append({"id": f"cue-{uuid.uuid4().hex[:8]}", "startFrame": snd["frame"], "name": snd["name"], "request": snd["request"]})
            log.append(tr("在 F{startFrame} 标出「{name}」音效空位", startFrame=f"{snd['frame']:03d}", name=snd["name"]))
            continue
        if store is None:
            raise Problem(500, tr("添加音效需要可用的存储上下文。"), code="SCENE_STORE_REQUIRED")
        cue, = cues([Moment(snd["frame"])], snd["audioIds"], volume=1.0, spread=0, seed=f"{snd['name']} {snd['frame']}")
        clip = deal.clip(library.get(store, cue.audio), f"aud-{uuid.uuid4().hex[:8]}", cue.frame, cue.volume)
        result["audioToAdd"].append({**clip, "name": snd["name"]})
        log.append(tr("在 F{startFrame} 添加音效「{name}」", startFrame=f"{cue.frame:03d}", name=snd["name"]))

    return {**result, "summary": tr("；", _="list separator").join(log)}


def _planned_patches(raw: dict[str, Any]) -> list[dict[str, Any]]:
    patches = raw.get("patches")
    if not isinstance(patches, list) or not patches or any(not isinstance(p, dict) for p in patches):
        raise ValueError(tr("场景修改规划结果缺少有效的 patches 列表"))
    return patches


def plan_scene_edit(store: Store, instruction: str, scene_summary: dict[str, Any], frame: int | None, selection_ids: dict[str, str],
                    *, issues: list[dict[str, Any]], sounds: list[dict[str, Any]], sounds_not_listed: int = 0) -> list[dict[str, Any]]:
    """The patches a model gives for a request in words or for `issues` of the checks. `sounds`: what the library has, without the
    `sounds_not_listed` older ones."""
    if instruction:
        instruction = input_checks.validate_prompt(instruction)

    def between(*names: str) -> str:
        return "{:g}..{:g}".format(*schema.limits(*names))

    prompt_text = (
        "You are a 3D scene director planner converting an edit request into structured scene patches.\n"
        "Do not use tools, files, or external resources. Return strict JSON only with no markdown or extra text.\n"
        "Output schema:\n"
        "{\"patches\": [\n"
        "  {\"targetId\": \"<row id from scene_summary>\", \"field\": \"startFrame|scale|intensity|color|speed|volume|muted\", "
        "\"op\": \"set|scale|shift\", \"value\": <number|string|boolean>},\n"
        "  {\"targetId\": \"<actor or VFX row id>\", \"sound\": \"<id in the sounds of that row>\", \"field\": \"volume|spread|delay\", "
        "\"op\": \"set|scale|shift\", \"value\": <number>},\n"
        "  {\"addSound\": {\"name\": \"<short name>\", \"frame\": <integer frame>, \"audioIds\": [\"<id from sound_library>\"]}},\n"
        "  {\"addSound\": {\"name\": \"<short name>\", \"frame\": <integer frame>, \"request\": \"<the missing sound in words>\"}}\n"
        "]}\n"
        "Field rules:\n"
        "- VFX rows support: startFrame (int, set/shift), "
        f"scale ({between('items', 'scale')}, set/scale/shift), intensity ({between('items', 'intensity')}, set/scale/shift), "
        "color (#rrggbb, set).\n"
        f"- Actor rows support: startFrame (int, set/shift), speed ({between('actors', 'speed')}, set/scale/shift).\n"
        f"- Audio rows support: startFrame (int, set/shift), volume ({between('audioClips', 'volume')}, set/scale/shift), muted (bool, set).\n"
        "- The sounds of an actor or VFX row play again at every one of their moments (`when`), `plays` times now, and follow the row: "
        f"volume ({between('actors', 'sounds', 'volume')}, set/scale/shift), spread ({between('actors', 'sounds', 'spread')} dB, how much quieter weak moments and chance make it, set/scale/shift), "
        f"delay ({between('actors', 'sounds', 'delay')} frames after the moment, int, set/shift). Change them here when all of them are meant. An audio row with `by` is a single one "
        "of them: changed by itself, it no longer follows.\n"
        "- Only target IDs that exist in scene_summary.\n"
        "- addSound: give audioIds when sound_library has a sound that is what the request describes; of several one is played. "
        "Otherwise give request: what is heard, in the words of the instruction, so that the sound can be made later. Never both.\n"
        + (f"Sound library, without {sounds_not_listed} older ones you cannot see:\n" if sounds_not_listed else "Sound library:\n")
        + f"{json.dumps(sounds, ensure_ascii=False)}\n"
        + f"Scene summary:\n{json.dumps(scene_summary, ensure_ascii=False)}\n"
        + f"Target frame (null means whole scene): {json.dumps(frame)}\n"
        + f"Explicit selection IDs: {json.dumps(selection_ids, ensure_ascii=False)}\n"
        + (f"Structured review issues:\n{json.dumps(issues, ensure_ascii=False)}\n" if issues else "")
        + (f"User instruction: {instruction}\n" if instruction else "")
        + "Return strict JSON only."
    )
    try:
        return ai.ask(ai.here(store), prompt_text, _planned_patches).value
    except Problem as exc:
        if exc.code != "ANSWER_REFUSED":
            raise
        raise input_checks.InputError(str(exc)) from exc  # the person puts the request in other words


def ai_edit_scene_frame(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """The explicit patches of `payload`, or those that a model plans for its words, applied to the scene it carries."""
    _check_edit(payload)
    duration = _length(payload)
    end = duration - 1
    raw_frame = payload.get("at")
    if raw_frame is None:
        frame: int | None = None
    else:
        if isinstance(raw_frame, bool) or not isinstance(raw_frame, int):
            raise Problem(422, tr("帧号必须为整数。"), code="SCENE_BAD_FRAME")
        frame = int(_check_range(raw_frame, 0, end, tr("帧号")))

    if payload.get("patches") is not None:
        return apply_scene_frame_patches(payload, frame, payload["patches"], store=store)

    instruction = str(payload.get("instruction") or "").strip()
    issues = payload.get("issues")
    issue_list = [i for i in issues if isinstance(i, dict)] if isinstance(issues, list) else []
    if not instruction and not issue_list:
        raise Problem(422, tr("请输入该帧的修改指令。"), code="SCENE_EDIT_INPUT")

    scene_summary = summarize_scene_for_edit(payload, frame, (payload.get("selectedAudioId"), *(issue.get("targetId") for issue in issue_list)))
    selection_ids = {
        k: str(payload[k])
        for k in ("selectedItemId", "selectedActorId", "selectedAudioId")
        if payload.get(k)
    }
    sounds, older = library.described(store)
    patches = plan_scene_edit(store, instruction, scene_summary, frame, selection_ids, issues=issue_list, sounds=sounds, sounds_not_listed=older)
    return apply_scene_frame_patches(payload, frame, patches, store=store)


def apply_edit(store: Store, scene: dict[str, Any], edit: dict[str, Any]) -> list[str]:
    """Puts the answer of a frame edit into the scene it was asked for. A dealt sound that was changed by itself, more than
    muted, is no longer dealt; the sounds of actors and effects that start or run differently, or sound differently, are dealt
    again. Returns what could not be dealt."""
    changed = {patch["id"]: patch for key in ("vfxPatches", "actorPatches", "audioPatches") for patch in edit.get(key) or ()}
    for row in (*scene["items"], *scene["actors"], *scene["audioClips"]):
        row.update(changed.get(row["id"], {}))
    for clip in scene["audioClips"]:
        if changed.get(clip["id"], {}).keys() - {"id", "muted"}:
            clip.pop("by", None)
    scene["audioClips"] += edit.get("audioToAdd") or []
    if edit.get("audioCues"):
        scene["audioCues"] = [*(scene.get("audioCues") or ()), *edit["audioCues"]]
    moved = [row["id"] for row in (*scene["actors"], *scene["items"]) if row.get("sounds") and {"startFrame", "speed", "sounds"} & changed.get(row["id"], {}).keys()]
    if not moved:
        return []
    sounds = deal.dealt(store, scene, moved)
    scene["audioClips"] = sounds["audioClips"]
    return [note["text"] for note in sounds["notes"]]


def _animation_name(glb: bytes, index: int) -> str:
    # Imported assets are validated by Store. Read just the GLB JSON chunk, not the mesh data.
    length, _ = struct.unpack_from("<I4s", glb, 12)
    animations = json.loads(glb[20:20 + length]).get("animations", [])
    if not animations and index == 0:
        return ""
    if not 0 <= index < len(animations):
        raise Problem(422, tr("所选动作序号 {index} 不存在。", index=index))
    return str(animations[index].get("name") or f"Animation_{index}")


def _only_clip(path: Path, index: int) -> None:
    """Leaves the clip that the scene plays. Unreal gives its assets names of its own, so a file with several would not tell
    which of them is which."""
    from .workflow.edits import read_glb, write_glb_bytes

    document = read_glb(path)
    document.gltf["animations"] = [document.gltf["animations"][index]]
    path.write_bytes(write_glb_bytes(document))


def check_point_bindings(item: dict[str, Any], graph: dict[str, Any] | None, actor_ids) -> list[str]:
    """Bindings name a point of the design and an actor of the scene. Returns the points that nothing in the scene moves:
    they move as the design's preview says. Without a `graph` the design is not known yet, and only the rest is checked."""
    from .vfx import item as vfx_item

    rows = item.get("pointBindings") or []
    scenes.check_bindings(rows, f"{item['id']}.pointBindings", actor_ids)
    if graph is None:
        return []
    known = graph["design"].get("points", {})
    for row in rows:
        if row["point"] not in known:
            raise Problem(422, tr("特效「{id}」没有外部点 {point}，可用：{names}。", id=item["id"], point=row["point"], names=", ".join(known) or "-"))
    bound = {row["point"] for row in rows}
    return [name for name in vfx_item.points(graph) if name not in bound]


def loose_points(name: str, points: list[str]) -> str:
    return tr("特效「{name}」的外部点 {points} 没有绑定到角色，按设计里的预览运动。", name=name, points=", ".join(points))


def leave_out(raw: Any) -> list[str]:
    """The checked `leaveOut` of a request."""
    if raw is None:
        return []
    if not isinstance(raw, list) or any(kind not in LEAVE_OUT for kind in raw):
        raise Problem(422, tr("{field} 需要是列表，可用 {names}", field="leaveOut", names="、".join(LEAVE_OUT)), code="SCENE_LEAVE_OUT")
    return raw


def without(scene: dict[str, Any], target: str) -> dict[str, list[dict[str, Any]]]:
    """What a package of this scene has to go without, by the kinds of `LEAVE_OUT`."""
    from .vfx import native

    found = {
        "effects": [] if target in native.TARGETS else [{"id": row["id"], "name": row["name"]} for row in scene["items"]],
        "sounds": deal.missing(scene),
        "interfaces": [{"id": row["id"], "name": row["artboardId"]} for row in scene["ui"]],
    }
    return {kind: rows for kind, rows in found.items() if rows}


def without_text(found: dict[str, list[dict[str, Any]]], target: str) -> list[str]:
    from .vfx import native

    said = {
        "effects": lambda rows: [tr("{engine} 没有特效播放器，包里放不下这些特效：{names}。特效可以导出到 {targets}。", engine=target,
                                    names="、".join(row["name"] for row in rows), targets="、".join(native.TARGETS))],
        "sounds": deal.missing_text,
        "interfaces": lambda rows: [tr("场景里的 {n} 个界面还不会打进引擎包。", n=len(rows))],
    }
    return [line for kind, rows in found.items() for line in said[kind](rows)]


def check_complete(scene: dict[str, Any], target: str, allowed: Any) -> dict[str, list[dict[str, Any]]]:
    """What the package goes without, or an error that lists it while `allowed` (`leaveOut`) does not name it."""
    agreed, found = leave_out(allowed), without(scene, target)
    asked = {kind: rows for kind, rows in found.items() if kind not in agreed}
    if asked:
        raise Problem(422, " ".join(without_text(asked, target)), code="SCENE_INCOMPLETE", extra={"leaveOut": list(found), **asked})
    return found


def _check_actor(store: Store, actor: dict[str, Any]) -> None:
    """Fills in the name of the motion that an actor plays."""
    glb = store.read_asset_bytes(actor["assetId"], purpose="internal")
    if not inspect_glb_bytes_meta(glb)["mesh_count"]:
        raise Problem(
            422,
            tr("「{id}」缺少可见网格，请先将动作绑定到具体角色模型后再组装场景。", id=actor["id"]),
            code="CHARACTER_BINDING_REQUIRED",
            extra={"actorId": actor["id"], "assetId": actor["assetId"]},
        )
    actor["clipName"] = _animation_name(glb, actor["clipIndex"])


def _check_sound(store: Store, clip: dict[str, Any]) -> None:
    try:
        wav = library.path(store, clip["audioId"])
    except Problem as exc:
        raise Problem(exc.status, tr("场景用到的声音「{name}」已经不在音效库里。换一个声音，或把它从时间轴上删掉。", name=clip["name"]), code="SCENE_SOUND_GONE") from exc
    with wav.open("rb") as f:
        header = f.read(12)
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or wav.stat().st_size <= 44:
        raise Problem(422, tr("音频「{id}」不是可用的 WAV 文件。", id=clip["id"]))


def _combat_sync(models: list[dict[str, Any]], items: list[dict[str, Any]], fps: int) -> dict[str, Any]:
    """Structured combat hit-frame sync manifest (zero heuristic inference; explicit events only)."""
    from .vfx import item as vfx_item

    actor_events: list[dict[str, Any]] = []
    for actor in models:
        for ev in actor.get("events") or []:
            actor_events.append({
                "actorId": actor["id"],
                "eventName": ev["name"],
                "localFrame": ev["frame"],
                "sceneFrame": actor["startFrame"] + ev["frame"],
                **({"socket": ev["socket"]} if ev.get("socket") else {}),
            })
    vfx_triggers: list[dict[str, Any]] = []
    max_sync_err = 0
    for item in items:
        trigger = item.get("triggerEvent")
        if not trigger:
            continue
        # Judged by what is exported: the actor's event and the design's marker, not by what was worked out earlier.
        event = next(e for e in actor_events if e["actorId"] == trigger["actorId"] and e["eventName"] == trigger["eventName"])
        marker = trigger.get("marker")
        lead = round(vfx_item.marker_frame(item["vfx"]["design"], marker) * fps / 30) if marker is not None else 0
        wanted, actual = event["sceneFrame"] + (trigger.get("frameOffset") or 0), item["startFrame"] + lead
        max_sync_err = max(max_sync_err, abs(actual - wanted))
        vfx_triggers.append({"vfxId": item["id"], "actorId": event["actorId"], "eventName": event["eventName"], "marker": marker,
                             "eventFrame": wanted, "effectFrame": actual, "frameDelta": actual - wanted})
    return {
        "actorEvents": actor_events,
        "vfxTriggers": vfx_triggers,
        "maxSyncErrorFrames": max_sync_err,
        "alignedWithinOneFrame": max_sync_err <= 1,
    }


def _assemble(store: Store, scene: dict, root: Path, target: str, name: str, allowed: Any) -> tuple[dict, str]:
    from .presets import paid_export
    from .publish import bridge_scripts
    from .vfx import design, gas, item as vfx_item, native

    # An authorized export of paid content stays on record, so whatever can be wrong is found before it.
    left_out = check_complete(scene, target, allowed)
    fps, models = scene["fps"], [dict(row) for row in scene["actors"]]
    items = [] if "effects" in left_out else [dict(row) for row in scene["items"]]
    audio = [{key: value for key, value in row.items() if key not in ("url", "waveform")} for row in scene["audioClips"]]
    if not models and not items and not audio:
        raise Problem(422, tr("场景没有可导出的模型、特效或音频。请先添加素材。"))
    warnings = without_text(left_out, target)
    for actor in models:
        _check_actor(store, actor)
    for clip in {clip["audioId"]: clip for clip in audio}.values():
        _check_sound(store, clip)
    heard = list(dict.fromkeys(clip["audioId"] for clip in audio))  # every sound once, however often it plays
    # Whole sounds, for the rest of the game to play. They lie where the archive of a sound puts them, which must not lose a take by this.
    unfolds = target in engines.ENGINES and not engines.ENGINES[target].import_with
    whole = engines.gathered(store, [take["id"] for ident in heard for take in library.takes(store, ident)], target) if unfolds else []
    warnings += scenes.open_effects(items)
    bake_items = [scenes.bake_item(item) for item in items]
    placed, effects = {a["id"] for a in models}, []
    for item, portable in zip(items, bake_items, strict=True):
        effect = vfx_item.source(portable, item["id"])
        if loose := check_point_bindings(item, effect["graph"], placed):
            warnings.append(loose_points(effect["name"], loose))
        item["quality"] = item.get("quality") or "high"
        effects.append(effect)
    combat_sync = _combat_sync(models, items, fps)
    # An effect that stays out may still be what a shot looks at, so the camera is that of the whole scene.
    track = camera.bake(store, {**scene, "items": items or scene["items"]})
    findings = track.pop("findings")
    for gas_name in dict.fromkeys(gas_name for effect in effects for gas_name in design.to_simulate(effect["graph"])):
        gas.png(gas_name)  # simulated now, so that a computer that cannot do it says so in time

    procs.check_stop()  # the last moment before the export counts
    export_auth = paid_export.authorize_export(
        store,
        target=f"scene_{target}",
        asset_ids=[row["assetId"] for row in models],
        vfx_items=bake_items,
    )
    licence_fields = export_auth.manifest_fields()
    licence_line = export_auth.report_line()
    # Unity only imports what lies in Assets, and one project may hold several scenes.
    files_at = f"Assets/AssetStudioScenes/{name}/" if target == "unity" else ""
    if target == "unity" and (loud := list(dict.fromkeys(cue["name"] for cue in audio if cue["volume"] > 1 and not cue["muted"]))):
        warnings.append(tr("Unity 里声音的音量最大是 100%，这些调得更高的声音会比这里轻：{names}。", names="、".join(loud)))
    (root / files_at / "models").mkdir(parents=True)
    for index, actor in enumerate(models, 1):
        actor["bundlePath"] = f"{files_at}models/actor_{index}.glb"
        output = root / actor["bundlePath"]
        output.write_bytes(export_auth.stamp_glb_bytes(store.read_asset_bytes(actor["assetId"], purpose="internal"), asset_id=actor["assetId"]))
        if target == "unreal" and actor["clipName"]:
            _only_clip(output, actor["clipIndex"])
            actor["clipIndex"] = 0
        if target == "godot":
            output.with_name(f"{output.name}.import").write_text(scene_runtime.GODOT_MODEL_IMPORT, encoding="utf-8")

    waves = {ident: f"{files_at}audio/sound_{index}.wav" for index, ident in enumerate(heard, 1)}
    if unfolds:
        for path, content, ident in engines.unfolded(whole, target, export_auth):
            write_file(content, root / path)
            if ident in waves:
                waves[ident] = path
    else:
        for ident, path in waves.items():
            write_file(library.path(store, ident), root / path)
    for clip in audio:
        clip["bundlePath"] = waves[clip["audioId"]]

    for item, effect in zip(items, effects, strict=True):
        procs.check_stop()
        packed = export_auth.apply_export_bytes(native.package(effect, target, account_code=export_auth.account_code), family="vfx")
        with zipfile.ZipFile(io.BytesIO(packed)) as files:
            files.extractall(root)
            item["scene"] = next(n for n in files.namelist() if n.endswith(native.ENTRY[target]))
        item.pop("vfx")  # the effect's own folder holds its design

    manifest = {
        "schema": "assetstudio.scene_bundle.v2", "sceneName": name, "targetEngine": target,
        **licence_fields, "licenceNotice": licence_line,
        "fps": fps, "frames": scene["frames"], "camera": track, "shotFindings": findings, "actors": models, "vfxItems": items, "leftOut": left_out, "audioClips": audio,
        "combatSync": combat_sync,
        "exportedAt": int(time.time()), "warnings": warnings,
    }
    if target == "godot":
        script = "timeline.gd"
        shown = min(1.0, 1280 / track["width"], 720 / track["height"])
        (root / "project.godot").write_text(scene_runtime.GODOT_PROJECT.format(
            width=track["width"], height=track["height"],
            window_width=round(track["width"] * shown), window_height=round(track["height"] * shown)), encoding="utf-8")
        (root / "main.tscn").write_text(scene_runtime.GODOT_MAIN, encoding="utf-8")
        (root / script).write_text(scene_runtime.GODOT_SCRIPT, encoding="utf-8")
        manifest["delivery"] = "godot_project"
        warnings.append(tr("Godot 使用基础灯光。请在编辑器中首次导入 project.godot 后按 F5 播放。"))
    elif target == "unity":
        script = "Assets/Editor/AssembleAssetStudioScene.cs"
        source = bridge_scripts() / "scene" / "unity"
        # The timeline plays effects by name, so the player comes along even when the scene has none.
        for path, file in [(script, source / "Editor/AssembleAssetStudioScene.cs"),
                           ("Assets/AssetStudio/StudioSceneTimeline.cs", source / "StudioSceneTimeline.cs"), *native.player("unity")]:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, root / path)
        (root / "check_bundle.py").write_text(scene_runtime.CHECK_BUNDLE, encoding="utf-8")
        warnings.append(tr("Unity 2022.3 以上：先安装 com.unity.cloud.gltfast，把场景包里的文件放进工程根目录，再点菜单 Tools ▸ AssetStudio ▸ Assemble Scene Bundle。"))
        manifest["delivery"] = "unity_scene_package"
    elif target == "unreal":
        script = "assemble_in_unreal.py"
        # The plugin holds the clock of the scene, so it comes along even when the scene has no effects.
        for path, file in [(script, bridge_scripts() / "scene/unreal/assemble_in_unreal.py"), *native.player("unreal")]:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, root / path)
        warnings.append(tr("Unreal：关闭编辑器，把 Plugins/AssetStudioVfx 放进工程，重新打开后运行 {script}，再按 Play 播放。灯光只有一套基础配置。", script=script))
        warnings += native.compile_notes()
        if items and (track["cuts"] or any(shot.get("move") or (shot.get("frame") or {}).get("follow") == "always" for shot in scene["shots"])):
            warnings.append(tr("Unreal：镜头会切换或移动，由 Level Sequence 播放；特效带来的相机震动在这种镜头里不起作用。"))
        (root / "check_bundle.py").write_text(scene_runtime.CHECK_BUNDLE, encoding="utf-8")
        manifest["delivery"] = "unreal_scene_package"
    else:
        script = "assemble_in_blender.py"
        (root / script).write_text(scene_runtime.BLENDER_SCRIPT, encoding="utf-8")
        manifest["delivery"] = "blender_script"
        warnings.append(tr("在 Blender 的空场景中运行装配脚本。舞台灯光和环境需自行设置。"))
    (root / "scene_timeline.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    return manifest, script


def _publish_bundle(stage: Path, destination: Path) -> None:
    """Retry only the final rename when Windows briefly locks a staged file."""
    backoff = (0.05, 0.1, 0.2, 0.4, 0.8)
    for attempt in range(len(backoff) + 1):
        try:
            # A concurrent export could claim the destination during a retry.
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            stage.rename(destination)
            return
        except FileExistsError as exc:
            raise Problem(409, tr("导出目标已存在，未覆盖 {destination}", destination=destination)) from exc
        except OSError as exc:
            code = getattr(exc, "winerror", None)
            if code not in (5, 32, 33):
                raise
            if attempt == len(backoff):
                raise Problem(
                    423,
                    tr("尝试 {n} 次仍无法导出到 {destination}（WinError {code}）。请检查目录写入权限或关闭占用文件的程序后重试。", n=attempt + 1, destination=destination, code=code),
                    code="SCENE_BUNDLE_LOCKED",
                ) from exc
            time.sleep(backoff[attempt])


def export_target(target: Any) -> str:
    if target not in TARGETS:
        raise Problem(400, tr("不支持的导出引擎：{target}。可选：{allowed}。", target=target, allowed=", ".join(TARGETS)))
    return target


def export_scene_bundle(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """Build and validate in staging so a failed export cannot leave a misleading package."""
    scenes.check_fields(payload, EXPORT_FIELDS, "export")
    target = export_target(payload.get("target"))
    if (payload.get("scene") is None) == (payload.get("sceneId") is None):
        raise Problem(422, tr("请给出要导出的场景：scene（场景内容）或 sceneId（已保存场景的 ID），二选一。"), code="SCENE_NOT_GIVEN")
    # The bundle goes to disk, never back to the caller: the designs are unsealed for it (paid ones are gated by
    # paid_export.authorize_export in the export routes).
    scene = payload["scene"] if payload.get("sceneId") is None else scenes.get_scene(store, str(payload["sceneId"]), reveal=True)["scene"]
    scenes.check_scene(scene)
    title = str(payload.get("name") or scene["name"]).strip()
    # A folder name: a title made of symbols only leaves nothing usable, so the folder gets a neutral one.
    name = re.sub(r"[^\w-]+", "_", title).strip("_")[:64] or "Scene"
    parent = store.root / "exports" / "scenes"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"{name}_{target}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory(prefix="scene_", dir=store.stage) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        try:
            manifest, script = _assemble(store, scene, stage, target, name, payload.get("leaveOut"))
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            raise Problem(422, tr("场景数据无效，无法导出：{exc}", exc=exc)) from exc
        _publish_bundle(stage, destination)
    return {
        "ok": True, "target": target, "sceneName": name, **licence_mark.marked(manifest),
        "licenceNotice": manifest["licenceNotice"], "bundleDir": str(destination),
        "bundlePath": str(destination), "manifestPath": str(destination / "scene_timeline.json"),
        "scriptPath": str(destination / script), "delivery": manifest["delivery"],
        "projectPath": str(destination / "project.godot") if target == "godot" else None,
        "warnings": manifest["warnings"], "shotFindings": manifest["shotFindings"],
        "counts": {"models": len(manifest["actors"]), "vfx": len(manifest["vfxItems"]), "audio": len(manifest["audioClips"])},
    }
