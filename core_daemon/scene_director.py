"""Changes to a scene that a person asks for in words."""
from __future__ import annotations

import copy
import json
import math
import re
import uuid
from typing import Any, Sequence

from . import ai, designing, input_checks, scenes, vfx_textures
from .formats import group
from .i18n import tr
from .scene_design import schema
from .sound_design import deal, library
from .sound_design.cues import Moment, cues
from .store import Problem, Store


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
EDIT_FIELDS = frozenset({"instruction", "issues", "pictures", "patches", "at", "selectedItemId", "selectedActorId", "selectedAudioId"})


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


def _pictures(rows: Any) -> list[designing.Picture]:
    """The frames a request is about, as the person sees them. A model that only reads the rows does not know what is wrong with a picture."""
    if not (isinstance(rows, list) and rows and all(
            isinstance(row, dict) and set(row) == {"frame", "image"} and type(row["frame"]) is int and isinstance(row["image"], str) for row in rows)):
        raise Problem(422, tr("修改指令需要附上场景的画面：pictures 是一个列表，每项有 frame（帧号）和 image（图片的 data URL）。"), code="SCENE_EDIT_PICTURES")
    pictures = []
    for row in rows:
        raw = vfx_textures.decode_image_base64(row["image"])
        vfx_textures.read_texture_image(raw)
        pictures.append(designing.Picture(f"FRAME {row['frame']}", raw, "frames"))
    return pictures


def plan_scene_edit(store: Store, instruction: str, scene_summary: dict[str, Any], frame: int | None, selection_ids: dict[str, str],
                    *, issues: list[dict[str, Any]], sounds: list[dict[str, Any]], sounds_not_listed: int = 0,
                    pictures: Sequence[designing.Picture]) -> list[dict[str, Any]]:
    """The patches a model gives for a request in words or for `issues` of the checks. `pictures`: how the scene looks before. `sounds`: what the library has, without the
    `sounds_not_listed` older ones."""
    if instruction:
        instruction = input_checks.validate_prompt(instruction)

    def between(*names: str) -> str:
        return "{:g}..{:g}".format(*schema.limits(*names))

    seen = designing.shown(pictures)
    prompt_text = (
        "You are a 3D scene director planner converting an edit request into structured scene patches.\n"
        + designing.look(seen.files) + "\n"
        + f"What they show, the scene before the change: {json.dumps(seen.labels, ensure_ascii=False)}\n"
        "Use no tools, no other files and no external resources. Return strict JSON only with no markdown or extra text.\n"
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
        return ai.ask(ai.here(store), prompt_text, _planned_patches, files=seen.files).value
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

    pictures = _pictures(payload.get("pictures"))
    scene_summary = summarize_scene_for_edit(payload, frame, (payload.get("selectedAudioId"), *(issue.get("targetId") for issue in issue_list)))
    selection_ids = {
        k: str(payload[k])
        for k in ("selectedItemId", "selectedActorId", "selectedAudioId")
        if payload.get(k)
    }
    sounds, older = library.described(store)
    patches = plan_scene_edit(store, instruction, scene_summary, frame, selection_ids, issues=issue_list, sounds=sounds, sounds_not_listed=older, pictures=pictures)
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
