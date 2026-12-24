"""Scene Director AI frame-editing and complete Scene Assembly Bundle exporter for AssetStudio."""
from __future__ import annotations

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
from typing import Any, Callable

from . import planner, scenes, scene_runtime, sfx_classes, sfx_engine, sfx_judge
from .i18n import tr
from .store import Problem, Store, inspect_glb_bytes_meta


_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_PATCH_OPS = ("set", "scale", "shift")

# (kind, field) -> (type_tag, allowed_ops, range_bounds_or_None, label_fn)
_PATCH_FIELD_SPECS: dict[tuple[str, str], tuple[str, tuple[str, ...], tuple[float, float] | None, Any]] = {
    ("vfx", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("vfx", "scale"): ("float", ("set", "scale", "shift"), (0.05, 10.0), lambda: tr("缩放")),
    ("vfx", "intensity"): ("float", ("set", "scale", "shift"), (0.0, 2.0), lambda: tr("亮度")),
    ("vfx", "color"): ("hex", ("set",), None, lambda: tr("颜色")),
    ("actor", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("actor", "speed"): ("float", ("set", "scale", "shift"), (0.1, 4.0), lambda: tr("播放速度")),
    ("audio", "startFrame"): ("int", ("set", "shift"), None, lambda: tr("起始帧")),
    ("audio", "volume"): ("float", ("set", "scale", "shift"), (0.0, 1.5), lambda: tr("音量")),
    ("audio", "muted"): ("bool", ("set",), None, lambda: tr("静音")),
}


# What a request adds to the scene it carries (scenes.SCENE_FIELDS).
EDIT_FIELDS = frozenset({"frame", "instruction", "issues", "patches", "selectedItemId", "selectedActorId", "selectedAudioId"})
EXPORT_FIELDS = frozenset({"sceneId", "target", "expectedCredits", "leaveOut"})
# What a person may agree to go without: `effects` where the engine has no player for them, `sounds` that are still empty
# markers.
LEAVE_OUT = ("effects", "sounds")
CAMERA_FIELDS = frozenset({"preset", "fov", "position", "target"})


def _check_range(value: float, lower: float, upper: float, label: str) -> float:
    if not lower <= value <= upper:
        raise Problem(422, tr("{label}超出范围，应为 {lower} 至 {upper}。请调整指令。", label=label, lower=lower, upper=upper))
    return value


def _require_duration_frames(scene: dict[str, Any]) -> int:
    raw = scene.get("durationFrames")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > 1_000_000:
        raise Problem(422, tr("缺少有效的场景总帧数（durationFrames，需为 1 至 1000000 的整数）。"), code="SCENE_BAD_DURATION")
    return raw


def summarize_scene_for_edit(scene: dict[str, Any]) -> dict[str, Any]:
    """Structured summary of scene rows passed to planner.plan_scene_edit so the model targets by ID."""
    duration = _require_duration_frames(scene)
    vfx_rows = []
    for row in scene.get("items") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        start = int(row.get("startFrame") or 0)
        row_dur = row.get("durationFrames")
        end_frame = start + int(row_dur) - 1 if isinstance(row_dur, int) and not isinstance(row_dur, bool) and row_dur > 0 else None
        vfx_rows.append({
            "id": str(row["id"]),
            "name": str(row.get("name") or ""),
            "category": str(row.get("category") or ""),
            "startFrame": start,
            "endFrame": end_frame,
            "scale": float(row.get("scale", 1.0)),
            "intensity": float(row.get("intensity", 1.0)),
            "color": str(row.get("color") or ""),
            "visible": bool(row.get("visible", True)),
        })
    actor_rows = []
    for row in scene.get("actors") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        start = int(row.get("startFrame") or 0)
        row_dur = row.get("durationFrames")
        end_frame = start + int(row_dur) - 1 if isinstance(row_dur, int) and not isinstance(row_dur, bool) and row_dur > 0 else None
        actor_rows.append({
            "id": str(row["id"]),
            "name": str(row.get("name") or ""),
            "role": str(row.get("role") or ""),
            "startFrame": start,
            "endFrame": end_frame,
            "speed": float(row.get("speed", 1.0)),
            "visible": bool(row.get("visible", True)),
        })
    audio_rows = []
    for row in scene.get("audioClips") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        start = int(row.get("startFrame") or 0)
        audio_rows.append({
            "id": str(row["id"]),
            "name": str(row.get("name") or ""),
            "category": str(row.get("category") or ""),
            "startFrame": start,
            "durationSec": row.get("durationSec"),
            "volume": float(row.get("volume", 0.85)),
            "muted": bool(row.get("muted", False)),
        })
    return {
        "durationFrames": duration,
        "fps": scene.get("fps"),
        "items": vfx_rows,
        "actors": actor_rows,
        "audioClips": audio_rows,
    }


def apply_scene_frame_patches(
    scene: dict[str, Any],
    frame: int | None,
    patches: list[dict[str, Any]],
    *,
    store: Store | None = None,
) -> dict[str, Any]:
    """Validate and apply explicit structured patches against scene rows. No text guessing or fallbacks."""
    scenes.check_scene_fields(scene, extra=EDIT_FIELDS)
    duration = _require_duration_frames(scene)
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

    # Track mutated values so sequential patches on the same target compose deterministically.
    current_values: dict[tuple[str, str], Any] = {}
    planned_updates: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}
    planned_sounds: list[dict[str, Any]] = []
    normalized_patches: list[dict[str, Any]] = []

    def _current_val(kind: str, row: dict[str, Any], field: str) -> Any:
        key = (str(row["id"]), field)
        if key in current_values:
            return current_values[key]
        if field == "startFrame":
            return int(row.get("startFrame", 0))
        if field == "scale":
            return float(row.get("scale", 1.0))
        if field == "intensity":
            return float(row.get("intensity", 1.0))
        if field == "color":
            return str(row.get("color", ""))
        if field == "speed":
            return float(row.get("speed", 1.0))
        if field == "volume":
            return float(row.get("volume", 0.85))
        if field == "muted":
            return bool(row.get("muted", False))
        raise Problem(422, tr("不支持的字段：{field}", field=field), code="SCENE_BAD_PATCH_FIELD")

    for patch in patches:
        if not isinstance(patch, dict):
            raise Problem(422, tr("每个 patch 必须是对象。"), code="SCENE_BAD_PATCH")

        if "addSound" in patch:
            if set(patch.keys()) != {"addSound"} or not isinstance(patch["addSound"], dict):
                raise Problem(422, tr("addSound 补丁格式无效。"), code="SCENE_BAD_PATCH")
            snd = patch["addSound"]
            try:
                cid, mat, wt = sfx_classes.normalize(snd.get("soundClass"), snd.get("material"), snd.get("weight"))
            except sfx_classes.InvalidSoundSpecError as exc:
                raise Problem(422, str(exc), code=exc.code) from exc
            snd_name = str(snd.get("name") or "").strip()[:64]
            if not snd_name:
                raise Problem(422, tr("addSound 缺少有效的 name 字段。"), code="SCENE_BAD_PATCH")
            raw_sf = snd.get("frame", frame)
            if isinstance(raw_sf, bool) or not isinstance(raw_sf, int):
                raise Problem(422, tr("addSound.frame 必须为整数帧号。"), code="SCENE_BAD_PATCH")
            sf = int(_check_range(raw_sf, 0, end, tr("起始帧")))
            desc = str(snd.get("description") or "").strip()[:300]
            clean_snd = {"soundClass": cid, "material": mat, "weight": wt, "name": snd_name, "frame": sf, "description": desc}
            planned_sounds.append(clean_snd)
            normalized_patches.append({"addSound": {k: v for k, v in clean_snd.items() if k != "description" or v}})
            continue

        allowed_keys = {"targetId", "field", "op", "value"}
        if set(patch.keys()) != allowed_keys:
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

        cur = _current_val(kind, row, field)
        if type_tag == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise Problem(422, tr("字段「{field}」的数值必须为整数。", field=field), code="SCENE_BAD_PATCH_VALUE")
            new_val: Any = value if op == "set" else int(cur) + value
            new_val = int(_check_range(new_val, 0, end, label_fn()))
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

        current_values[(target_id, field)] = new_val
        if target_id not in planned_updates:
            planned_updates[target_id] = (kind, row, {})
        planned_updates[target_id][2][field] = new_val
        normalized_patches.append({"targetId": target_id, "field": field, "op": op, "value": value})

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
    log: list[str] = []
    field_labels = {
        "startFrame": tr("起始帧"),
        "scale": tr("缩放"),
        "intensity": tr("亮度"),
        "volume": tr("音量"),
        "speed": tr("播放速度"),
        "color": tr("颜色"),
        "muted": tr("静音"),
    }
    bucket_map = {"vfx": "vfxPatches", "actor": "actorPatches", "audio": "audioPatches"}
    for target_id, (kind, row, patch_map) in planned_updates.items():
        result[bucket_map[kind]].append({"id": target_id, **patch_map})
        changes = tr("，", _="list separator").join(f"{field_labels[k]} {v}" for k, v in patch_map.items())
        log.append(tr("「{name}」{changes}", name=row.get("name") or target_id, changes=changes))

    # Synthesize sounds only after every patch in the batch has passed validation.
    for snd in planned_sounds:
        if store is None:
            raise Problem(500, tr("添加音效需要可用的存储上下文。"), code="SCENE_STORE_REQUIRED")
        sf = snd["frame"]
        cue = {
            "startFrame": sf,
            "id": f"cue-{uuid.uuid4().hex[:8]}",
            "soundClass": snd["soundClass"],
            "material": snd["material"],
            "weight": snd["weight"],
            "name": snd["name"],
            "reason": tr("在 F{frame} 添加音效「{name}」", frame=f"{sf:03d}", name=snd["name"]),
        }
        try:
            created = sfx_engine.synthesize(
                store,
                sound_class=snd["soundClass"],
                material=snd["material"],
                weight=snd["weight"],
                description=snd["description"],
                name=snd["name"],
            )["audio"]
        except Exception as exc:
            if not isinstance(exc, Problem) or exc.code != "SFX_NO_SOURCE":
                # A model may have been paid to plan these: sent again as `patches`, nothing is planned once more.
                problem = exc if isinstance(exc, Problem) else Problem(500, f"{type(exc).__name__}: {exc}"[:400])
                problem.extra = {**problem.extra, "patches": normalized_patches}
                raise problem from exc.__cause__ if problem is exc else exc
            created = None
        if created is not None and (created.get("gate") or {}).get("pass"):
            result["audioToAdd"].append({
                "startFrame": sf,
                "id": f"aud-{uuid.uuid4().hex[:8]}",
                "audioId": created["id"],
                "name": created["name"],
                "url": created["url"],
                "durationSec": created["durationSec"],
                "category": created["category"],
                "volume": 0.92,
                "muted": False,
                "waveform": created.get("waveform") or [],
            })
            log.append(tr("在 F{startFrame} 添加音效「{name}」", startFrame=f"{sf:03d}", name=created["name"]))
        else:
            result["audioCues"].append({**cue, "filled": False, "unfilledReason": "gate_failed" if created else "no_source"})
            log.append(tr("在 F{startFrame} 标出「{name}」音效空位，还没有合格的声音", startFrame=f"{sf:03d}", name=cue["name"]))

    return {**result, "summary": tr("；", _="list separator").join(log)}


def ai_edit_scene_frame(store: Store, payload: dict[str, Any], *, once: Callable[[Callable[[], Any]], Any] = lambda ask: ask()) -> dict[str, Any]:
    """Plan structured scene patches via planner.plan_scene_edit (or apply explicit patches) and return results. `once`
    runs the call of the model: a workflow keeps the answer, so that what fails after it is not paid for again."""
    scenes.check_scene_fields(payload, extra=EDIT_FIELDS)
    duration = _require_duration_frames(payload)
    end = duration - 1
    raw_frame = payload.get("frame")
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

    scene_summary = summarize_scene_for_edit(payload)
    selection_ids = {
        k: str(payload[k])
        for k in ("selectedItemId", "selectedActorId", "selectedAudioId")
        if payload.get(k)
    }
    # The answer may add a sound. Without a source it stays an empty marker; a wrong list of sources or a judge that cannot
    # listen would lose the whole edit, so that is found before the model is paid.
    sfx_engine.enabled_sources()
    sfx_judge.available(store)
    patches = once(lambda: planner.plan_scene_edit(
        instruction,
        scene_summary,
        frame,
        selection_ids,
        issues=issue_list or None,
        store=store,
    ))
    return apply_scene_frame_patches(payload, frame, patches, store=store)


_CAMERAS = {
    "director": ([6.4, 3.6, 7.6], [0, 0.9, 0]),
    "top": ([0, 11.5, 0.001], [0, 0, 0]),
    "closeup": ([2.6, 1.45, 3.4], [0, 1.05, 0]),
    "orbit": ([5.2, 2.8, 6.2], [0, 0.9, 0]),
}

ENVIRONMENTS = (
    "studio",
    "saltlake",
    "aurora",
    "desert",
    "lava",
    "rainstreet",
    "starport",
    "sanctum",
)

VFX_QUALITIES = ("low", "medium", "high")


def _environment(payload: dict[str, Any]) -> str:
    raw = payload.get("environment")
    if raw is None or str(raw).strip() == "":
        return "studio"
    env = str(raw).strip().lower()
    if env not in ENVIRONMENTS:
        raise Problem(
            422,
            tr("未知的场景环境：{env}（可选：{allowed}）。", env=env, allowed=", ".join(ENVIRONMENTS)),
            code="SCENE_UNKNOWN_ENVIRONMENT",
        )
    return env


def _camera(payload: dict) -> dict:
    value = payload.get("camera")
    if value is not None and not isinstance(value, dict):
        raise Problem(422, tr("相机参数无效。") + ' camera: {"preset": "director"}', code="SCENE_BAD_CAMERA")
    camera = dict(value or {})
    scenes.check_fields(camera, CAMERA_FIELDS, "camera")
    raw_preset = camera.get("preset")
    preset = "director" if raw_preset is None or str(raw_preset).strip() == "" else str(raw_preset).strip()
    if preset not in _CAMERAS:
        raise Problem(
            422,
            tr("未知的相机预设：{preset}（可选：{allowed}）。", preset=preset, allowed=", ".join(_CAMERAS)),
            code="SCENE_UNKNOWN_CAMERA",
        )
    position, target = _CAMERAS[preset]
    camera["preset"] = preset
    camera["fov"] = _check_range(float(camera.get("fov", 38)), 1, 179, tr("相机视野"))
    for key, default in [("position", position), ("target", target)]:
        xyz = camera.get(key, default)
        if not isinstance(xyz, list) or len(xyz) != 3 or not all(math.isfinite(float(x)) for x in xyz):
            raise Problem(422, tr("相机位置和目标必须是三维坐标。"))
        camera[key] = [float(x) for x in xyz]
    if camera["position"] == camera["target"]:
        raise Problem(422, tr("相机位置不能与目标重合。"))
    return camera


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


def _rows(raw: Any, kind: str, length: int) -> list[dict]:
    if not isinstance(raw, list) or any(not isinstance(row, dict) for row in raw):
        raise Problem(422, tr("{kind} 数据格式无效。", kind=kind))
    result = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        ident = str(row.get("id") or f"{kind}_{i + 1}")
        if ident in seen:
            raise Problem(422, tr("{kind} ID 重复，无法确定关联。", kind=kind))
        seen.add(ident)
        start = int(_check_range(int(row.get("startFrame", 0)), 0, length - 1, tr("起始帧")))
        result.append({**row, "id": ident, "startFrame": start})
    return result


def check_binding(item: dict[str, Any], actor_ids) -> None:
    """An effect held by an actor names the actor, the bone (`Root` for the actor itself) and the mode."""
    binding = item.get("socketBinding")
    if not binding:
        return
    if binding.get("actorId") not in actor_ids:
        raise Problem(422, tr("特效「{id}」关联的角色不存在。", id=item["id"]))
    if not isinstance(binding.get("boneName"), str) or not binding["boneName"]:
        raise Problem(422, tr("特效「{id}」的 socketBinding 缺少 {field}。", id=item["id"], field="boneName"))
    if binding.get("mode") not in ("follow", "detach_at_start"):
        raise Problem(422, tr("特效绑定模式无效。"))


def check_point_bindings(item: dict[str, Any], graph: dict[str, Any], actor_ids) -> list[str]:
    """Bindings name a point of the design and an actor of the scene. Returns the points that nothing in the scene moves:
    they move as the design's preview says. Without a `graph` the design is not known yet, and only the rest is checked."""
    from .vfx import item as vfx_item

    rows = item.get("pointBindings")
    rows = [] if rows is None else rows
    scenes.check_point_rows(rows, f"{item['id']}.pointBindings")
    known = graph["design"].get("points", {}) if graph is not None else None
    for row in rows:
        if known is not None and row["point"] not in known:
            raise Problem(422, tr("特效「{id}」没有外部点 {point}，可用：{names}。", id=item["id"], point=row["point"], names=", ".join(known) or "-"))
        if row["actorId"] not in actor_ids:
            raise Problem(422, tr("特效「{id}」的外部点 {point} 关联的角色不存在。", id=item["id"], point=row["point"]))
    if graph is None:
        return []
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

    def listed(key: str) -> list[dict[str, Any]]:
        rows = scene.get(key) or []
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise Problem(422, tr("{kind} 数据格式无效。", kind=key))
        return rows

    empty = [row for row in listed("audioCues") if row.get("filled") is not True]
    empty += [row for row in listed("audioClips") if row.get("filled") is False]
    effects = [] if target in native.TARGETS else [
        {"id": row.get("id"), "name": str(row.get("name") or row.get("prompt") or row.get("assetId"))} for row in listed("items")]
    sounds = [{"id": row.get("id"), "name": str(row.get("name") or row.get("soundClass")), "startFrame": int(row.get("startFrame") or 0)}
              for row in empty]
    found = {"effects": effects, "sounds": sorted(sounds, key=lambda row: row["startFrame"])}
    return {kind: rows for kind, rows in found.items() if rows}


def without_text(found: dict[str, list[dict[str, Any]]], target: str) -> list[str]:
    from .vfx import native

    names = {
        "effects": lambda rows: tr("{engine} 没有特效播放器，包里放不下这些特效：{names}。特效可以导出到 {targets}。", engine=target,
                                   names="、".join(row["name"] for row in rows), targets="、".join(native.TARGETS)),
        "sounds": lambda rows: tr("这些音效标记还没有声音，包里也不会有：{names}。", names="、".join(f"F{row['startFrame']:03d} {row['name']}" for row in rows)),
    }
    return [names[kind](rows) for kind, rows in found.items()]


def check_complete(scene: dict[str, Any], target: str, allowed: Any) -> dict[str, list[dict[str, Any]]]:
    """What the package goes without, or an error that lists it while `allowed` (`leaveOut`) does not name it."""
    agreed, found = leave_out(allowed), without(scene, target)
    asked = {kind: rows for kind, rows in found.items() if kind not in agreed}
    if asked:
        raise Problem(422, " ".join(without_text(asked, target)), code="SCENE_INCOMPLETE", extra={"leaveOut": list(found), **asked})
    return found


def _check_actor(store: Store, actor: dict[str, Any]) -> None:
    """Fills in what the timeline needs to know about an actor's model."""
    glb = store.read_asset_bytes(actor["assetId"], purpose="internal")
    actor["clipIndex"] = int(actor.get("clipIndex", 0))
    actor["speed"] = _check_range(float(actor.get("speed", 1)), 0.01, 100, tr("播放速度"))
    for key in ("x", "y", "z", "rotation", "scale"):
        actor[key] = _check_range(float(actor.get(key, 1 if key == "scale" else 0)), -1e6, 1e6, key)
    if not inspect_glb_bytes_meta(glb)["mesh_count"]:
        raise Problem(
            422,
            tr("「{id}」缺少可见网格，请先将动作绑定到具体角色模型后再组装场景。", id=actor["id"]),
            code="CHARACTER_BINDING_REQUIRED",
            extra={"actorId": actor["id"], "assetId": actor["assetId"]},
        )
    actor["clipName"] = _animation_name(glb, actor["clipIndex"])


def _check_audio(store: Store, cue: dict[str, Any]) -> Path:
    cue["audioId"] = str(cue.get("audioId") or "")
    if not cue["audioId"]:
        raise Problem(422, tr("{field} 必须是非空字符串。", field=f"audioClips[{cue['id']}].audioId"))
    wav = sfx_engine.get_audio_file(store, cue["audioId"])
    with wav.open("rb") as f:
        header = f.read(12)
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or wav.stat().st_size <= 44:
        raise Problem(422, tr("音频「{id}」不是可用的 WAV 文件。", id=cue['id']))
    return wav


def _combat_sync(models: list[dict[str, Any]], items: list[dict[str, Any]], fps: int) -> dict[str, Any]:
    """Structured combat hit-frame sync manifest (zero heuristic inference; explicit events only)."""
    from .vfx import item as vfx_item

    actor_events: list[dict[str, Any]] = []
    for actor in models:
        for ev in actor.get("events") or []:
            actor_events.append({
                "actorId": actor["id"],
                "eventName": ev["name"],
                "localFrame": int(ev["frame"]),
                "sceneFrame": int(actor.get("startFrame", 0)) + int(ev["frame"]),
                **({"socket": ev["socket"]} if ev.get("socket") else {}),
            })
    vfx_triggers: list[dict[str, Any]] = []
    max_sync_err = 0
    for item in items:
        quality = item.get("quality")
        if quality is None:
            item["quality"] = "high"
        elif quality not in VFX_QUALITIES:
            raise Problem(422, tr("特效品质档位仅支持 low、medium 或 high。"))
        trigger = item.get("triggerEvent")
        if not trigger:
            continue
        # Judged by what is exported: the actor's event and the design's marker, not by what was worked out earlier.
        event = next((e for e in actor_events if e["actorId"] == trigger.get("actorId") and e["eventName"] == trigger.get("eventName")), None)
        if event is None:
            raise Problem(422, tr("角色「{actor}」不存在显式事件「{event}」。", actor=trigger.get("actorId"), event=trigger.get("eventName")))
        marker = trigger.get("marker")
        lead = round(vfx_item.marker_frame(item["vfx"]["design"], marker) * fps / 30) if marker is not None else 0
        wanted, actual = event["sceneFrame"] + int(trigger.get("frameOffset", 0)), int(item["startFrame"]) + lead
        max_sync_err = max(max_sync_err, abs(actual - wanted))
        vfx_triggers.append({"vfxId": item["id"], "actorId": event["actorId"], "eventName": event["eventName"], "marker": marker,
                             "eventFrame": wanted, "effectFrame": actual, "frameDelta": actual - wanted})
    return {
        "actorEvents": actor_events,
        "vfxTriggers": vfx_triggers,
        "maxSyncErrorFrames": max_sync_err,
        "alignedWithinOneFrame": max_sync_err <= 1,
    }


def _assemble(store: Store, payload: dict, root: Path, target: str, name: str) -> tuple[dict, str]:
    from .presets import paid_export
    from .publish import bridge_scripts
    from .vfx import design, gas, item as vfx_item, native

    # An authorized export counts for the month and may cost credits, so whatever can be wrong is found before it.
    fps = int(_check_range(int(payload.get("fps", 30)), 1, 240, tr("帧率")))
    length = int(_check_range(int(payload.get("durationFrames", 180)), 1, 1000000, tr("场景帧数")))
    actors = _rows(payload.get("actors", []), "actor", length)
    items = _rows(payload.get("items", []), "vfx", length)
    audio = _rows(payload.get("audioClips", []), "audio", length)
    omitted = check_complete({"items": items, "audioClips": audio, "audioCues": payload.get("audioCues")}, target, payload.get("leaveOut"))
    items = [] if "effects" in omitted else items
    audio = [row for row in audio if row.get("filled") is not False]
    raw_expected = payload.get("expectedCredits")
    expected_credits = int(raw_expected) if raw_expected is not None else None
    camera = _camera(payload)
    environment = _environment(payload)
    warnings = without_text(omitted, target)
    models = []
    for actor in actors:
        actor["assetId"] = str(actor.get("assetId") or "").strip()
        if not actor["assetId"]:
            warnings.append(tr("已略过未指定模型的占位角色「{id}」。", id=actor['id']))
            continue
        _check_actor(store, actor)
        models.append(actor)
    waves = [_check_audio(store, cue) for cue in audio]
    if not models and not items and not audio:
        raise Problem(422, tr("场景没有可导出的模型、特效或音频。请先添加素材。"))
    warnings += scenes.open_effects(items)
    bake_items = [scenes.bake_item(item) for item in items]
    placed, effects = {a["id"] for a in models}, []
    for item, portable in zip(items, bake_items, strict=True):
        effect = vfx_item.source(portable, item["id"])
        check_binding(item, placed)
        loose = check_point_bindings(item, effect["graph"], placed)
        if loose:
            warnings.append(loose_points(effect["name"], loose))
        effects.append(effect)
    combat_sync = _combat_sync(models, items, fps)
    for gas_name in dict.fromkeys(gas_name for effect in effects for gas_name in design.to_simulate(effect["graph"])):
        gas.png(gas_name)  # simulated now, so that a computer that cannot do it says so in time

    export_auth = paid_export.authorize_export(
        store,
        target=f"scene_{target}",
        asset_ids=[a["assetId"] for a in models],
        vfx_items=bake_items,
        expected_credits=expected_credits,
    )
    licence = export_auth.licence
    licence_until = export_auth.licence_until
    account_code = export_auth.account_code
    licence_fields = export_auth.manifest_fields()
    licence_line = export_auth.report_line()
    # Unity only imports what lies in Assets, and one project may hold several scenes.
    files_at = f"Assets/AssetStudioScenes/{name}/" if target == "unity" else ""
    for folder in ("models", "audio"):
        (root / files_at / folder).mkdir(parents=True)
    for index, actor in enumerate(actors, 1):
        if not actor["assetId"]:
            continue
        actor["bundlePath"] = f"{files_at}models/actor_{index}.glb"
        output = root / actor["bundlePath"]
        output.write_bytes(export_auth.stamp_glb_bytes(store.read_asset_bytes(actor["assetId"], purpose="internal"), asset_id=actor["assetId"]))
        if target == "unreal" and actor["clipName"]:
            _only_clip(output, actor["clipIndex"])
            actor["clipIndex"] = 0
    for index, (cue, wav) in enumerate(zip(audio, waves, strict=True), 1):
        cue["bundlePath"] = f"{files_at}audio/cue_{index}.wav"
        shutil.copyfile(wav, root / cue["bundlePath"])
    for item, effect in zip(items, effects, strict=True):
        packed = export_auth.apply_export_bytes(native.package(
            effect, target, licence=licence, licence_until=licence_until, account_code=account_code), family="vfx")
        with zipfile.ZipFile(io.BytesIO(packed)) as files:
            files.extractall(root)
            item["scene"] = next(n for n in files.namelist() if n.endswith(native.ENTRY[target]))
        item.pop("vfx")  # the effect's own folder holds its design

    if camera["preset"] == "orbit":
        warnings.append(tr("已保存环绕机位的初始视角，未导出自动环绕轨迹。"))
    manifest = {
        "schema": "assetstudio.scene_bundle.v1", "sceneName": name, "targetEngine": target,
        **licence_fields, "licenceNotice": licence_line,
        "fps": fps, "durationFrames": length, "environment": environment,
        "camera": camera, "actors": models, "vfxItems": items, "leftOut": omitted, "audioClips": audio,
        "combatSync": combat_sync,
        "audioLinks": payload.get("audioLinks", {}), "bindingModes": payload.get("bindingModes", {}),
        "exportedAt": int(time.time()), "warnings": warnings,
    }
    if target == "godot":
        script = "timeline.gd"
        (root / "project.godot").write_text(scene_runtime.GODOT_PROJECT, encoding="utf-8")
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
        (root / "check_bundle.py").write_text(scene_runtime.CHECK_BUNDLE, encoding="utf-8")
        manifest["delivery"] = "unreal_scene_package"
    elif target == "blender":
        script = "assemble_in_blender.py"
        (root / script).write_text(scene_runtime.BLENDER_SCRIPT, encoding="utf-8")
        manifest["delivery"] = "blender_script"
        warnings.append(tr("在 Blender 的空场景中运行装配脚本。舞台灯光和环境需自行设置。"))
    else:
        script = "check_bundle.py"
        (root / script).write_text(scene_runtime.CHECK_BUNDLE, encoding="utf-8")
        manifest["delivery"] = "manual_exchange"
        warnings.append(tr("仅含 GLB、WAV 和 JSON 时间线。请手动导入和编排，未生成引擎原生场景。"))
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


def export_target(payload: dict[str, Any]) -> str:
    target = str(payload.get("target") or "unity").strip().lower()
    if target not in ("blender", "unity", "unreal", "godot"):
        raise Problem(400, tr("不支持的导出引擎：{target}", target=target))
    return target


def export_scene_bundle(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """Build and validate in staging so a failed export cannot leave a misleading package."""
    scenes.check_scene_fields(payload, extra=EXPORT_FIELDS)
    scene_id = payload.get("sceneId")
    if scene_id:
        # The bundle goes to disk, never back to the caller: the designs are unsealed for it (paid ones are gated by
        # paid_export.authorize_export in the export routes).
        saved = scenes.get_scene(store, str(scene_id), reveal=True)
        payload = scenes.put_back_withheld({**saved["scene"], "name": saved["name"], **payload}, saved["scene"])
    target = export_target(payload)
    title = str(payload.get("name") or "").strip()
    if not title:
        raise Problem(422, tr("请填写场景名称"), code="SCENE_NAME_REQUIRED")
    # A folder name: a title made of symbols only leaves nothing usable, so the folder gets a neutral one.
    name = re.sub(r"[^\w-]+", "_", title).strip("_")[:64] or "Scene"
    parent = store.root / "exports" / "scenes"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"{name}_{target}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory(prefix="scene_", dir=store.stage) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        try:
            manifest, script = _assemble(store, payload, stage, target, name)
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            raise Problem(422, tr("场景数据无效，无法导出：{exc}", exc=exc)) from exc
        _publish_bundle(stage, destination)
    return {
        "ok": True, "target": target, "sceneName": name, "licence": manifest["licence"],
        **({"licenceUntil": manifest["licenceUntil"]} if manifest.get("licenceUntil") else {}),
        **({"accountCode": manifest["accountCode"]} if manifest.get("accountCode") else {}),
        "licenceNotice": manifest["licenceNotice"], "bundleDir": str(destination),
        "bundlePath": str(destination), "manifestPath": str(destination / "scene_timeline.json"),
        "scriptPath": str(destination / script), "delivery": manifest["delivery"],
        "projectPath": str(destination / "project.godot") if target == "godot" else None,
        "warnings": manifest["warnings"],
        "counts": {"models": len(manifest["actors"]), "vfx": len(manifest["vfxItems"]), "audio": len(manifest["audioClips"])},
    }
