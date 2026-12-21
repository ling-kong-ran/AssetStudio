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
from typing import Any

from . import scenes, scene_runtime, sfx_classes, sfx_engine, vfx_export, vfx_native
from .i18n import tr
from .store import Problem, Store, inspect_glb, inspect_glb_bytes_meta, inspect_glb_meta


_NUM = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十])"
_COLORS = {
    "红": "#ff3940", "金橙": "#ffab31", "橙": "#ff761f", "金": "#ffd24b", "黄": "#ffdf37",
    "绿": "#37dc86", "青": "#43e4da", "蓝": "#4292ff", "紫": "#9659ff",
}


def _number(value: str) -> float:
    if value == "两":
        return 2.0
    if value in "一二三四五六七八九十":
        return float("一二三四五六七八九十".index(value) + 1)
    return float(value)


def _check_range(value: float, lower: float, upper: float, label: str) -> float:
    if not lower <= value <= upper:
        raise Problem(422, tr("{label}超出范围，应为 {lower} 至 {upper}。请调整指令。", label=label, lower=lower, upper=upper))
    return value


def _amount(text: str, old: float, default_factor: float) -> float:
    """Absolute '到 1.4 倍', proportional '增加 20%', incremental '调亮一倍'."""
    match = re.search(rf"(到|至|为|设成|to\s+)?\s*({_NUM})\s*(倍|[%％]|x|×)", text, re.I)
    if not match:
        match = re.search(rf"(到|至|为|设成|to\s+)\s*({_NUM})()", text, re.I)
    if not match:
        return round(old * default_factor, 4)
    amount = _number(match[2]) / (100 if match[3] in ("%", "％") else 1)
    if match[1]:
        return amount
    if match[3] in ("%", "％") or re.search(r"(?:调亮|增强|增加|提高|加快|放大|降低|减少|缩小|变暗|调暗)\s*一倍", text):
        return round(old * (1 + (-amount if default_factor < 1 else amount)), 4)
    return round(old * amount, 4)


def _targets(rows: list, selected: str | None, text: str, label: str, frame: int) -> list[dict]:
    """Resolve an explicit reference, selection or unambiguous active item, in that order."""
    if not rows or any(not isinstance(r, dict) or not r.get("id") for r in rows):
        raise Problem(422, tr("没有有效的{label}可供编辑。", label=label))
    if len({r["id"] for r in rows}) != len(rows):
        raise Problem(422, tr("{label} ID 重复，请先修复场景。", label=label))
    if re.search(r"所有|全部|每个|\ball\b", text, re.I):
        return rows
    named = [r for r in rows if (r.get("name") and str(r["name"]).lower() in text)
             or re.search(rf"(?<![\w-]){re.escape(str(r['id']))}(?![\w-])", text, re.I)]
    if len(named) == 1:
        return named
    if len(named) > 1:
        raise Problem(422, tr("匹配到多个{label}，请只指定一个对象，或明确要求修改全部。", label=label))
    requested = re.search(r"(?:把|将|让)([^，。、]{1,30}?)的(?:角色|动作|特效|音量|音效)", text)
    if requested and not re.search("选中|当前|此处|这个|该帧", requested[1]):
        raise Problem(422, tr("没有找到「{requested}」，未修改{label}。", requested=requested[1], label=label))
    if selected:
        match = [r for r in rows if r["id"] == selected]
        if match:
            return match
        raise Problem(422, tr("选中的{label}已不存在，请重新选择。", label=label))
    active = [r for r in rows if int(r.get("startFrame", 0)) <= frame
              < int(r.get("startFrame", 0)) + int(r.get("durationFrames") or r.get("duration") or 180)]
    if len(active) == 1 and not re.search("选中|selected", text, re.I):
        return active
    raise Problem(422, tr("请先选中要修改的{label}，或在指令中写出名称。", label=label))


def ai_edit_scene_frame(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve an instruction to targeted patches. No implicit changes on a miss."""
    end = int(payload.get("durationFrames") or 180) - 1
    frame = int(_check_range(int(payload.get("frame") or 0), 0, end, tr("帧号")))
    text = str(payload.get("instruction") or "").strip().lower()
    if not text:
        raise Problem(422, tr("请输入该帧的修改指令。"))
    if re.search(r"镜头|摄像机|相机|\bcamera\b", text):
        raise Problem(422, tr("改帧暂不支持相机指令，请使用舞台上方的机位控制。"))
    result = {"ok": True, "frame": frame, "vfxPatches": [], "audioPatches": [], "actorPatches": [], "audioToAdd": [],
              "audioCues": []}
    log: list[str] = []
    shift = re.search(rf"(提前|前移|延后|推迟|后移|earlier by|delay by)\s*({_NUM})\s*(?:帧|frames?)?", text)
    absolute = re.search(rf"(?:移到|移至|起始帧设为|开始于|定位到)\s*[f第]?\s*({_NUM})\s*帧?", text)
    if (shift and not _number(shift[2]).is_integer()) or (absolute and not _number(absolute[1]).is_integer()):
        raise Problem(422, tr("帧号必须为整数。"))

    def timing(row: dict, patch: dict) -> None:
        if absolute:
            start = int(_number(absolute[1]))
        elif shift:
            sign = -1 if shift[1] in ("提前", "前移", "earlier by") else 1
            start = int(row.get("startFrame", 0)) + sign * int(_number(shift[2]))
        else:
            return
        patch["startFrame"] = int(_check_range(start, 0, end, tr("起始帧")))

    def add(kind: str, row: dict, patch: dict) -> None:
        if not patch:
            raise Problem(422, tr("无法识别修改内容，未更改场景。"))
        result[kind].append({"id": row["id"], **patch})
        fields = {"startFrame": tr("起始帧"), "scale": tr("缩放"), "intensity": tr("亮度"), "volume": tr("音量"),
                  "playbackSpeed": tr("播放速度"), "color": tr("颜色"), "muted": tr("静音")}
        changes = tr("，", _="list separator").join(f"{fields[k]} {v}" for k, v in patch.items())
        log.append(tr("「{name}」{changes}", name=row.get("name") or row["id"], changes=changes))

    new_sound = bool(re.search(r"(?:添加|加一|加个|加上|生成|来一|配一|补齐|补上|绑定|add\b|generate\b)", text)
                     and re.search(r"音效|声音|声|拟音|\bsfx\b|\bsound\b", text))
    audio = bool(re.search("声音|音效|音量|大声|小声|静音|volume|louder|quieter|mute|audio|sfx", text)) and not new_sound
    actor = bool(re.search("动作|角色|加速|慢放|减速|倍速|播放速度|speed|faster|slower", text))
    scale = re.search("放大|缩小|缩放|更宽|收窄|bigger|smaller|scale", text)
    light = re.search("调亮|变亮|更亮|增强|亮度|调暗|变暗|减弱|bright|dim", text)
    color = re.search(r"(?:改成|调成|变成|改为|调整为|调至|变为|换成|改到|颜色设为|色调为)\s*(#[a-f\d]{6}|金橙|[红橙金黄绿青蓝紫])", text)
    vfx = bool(scale or light or color or re.search("特效|粒子|vfx", text))
    if (shift or absolute) and not (vfx or audio or actor or new_sound):
        selection = [key for key in ("selectedItemId", "selectedActorId", "selectedAudioId") if payload.get(key)]
        if len(selection) != 1:
            raise Problem(422, tr("请指定要移动的特效、角色或音频。"))
        vfx, actor, audio = (key == selection[0] for key in ("selectedItemId", "selectedActorId", "selectedAudioId"))

    if vfx:
        rows = payload.get("vfxItems") or payload.get("items") or []
        for row in _targets(rows, payload.get("selectedItemId"), text, tr("特效"), frame):
            patch: dict = {}
            if scale:
                factor = 0.78 if scale[0] in ("缩小", "收窄", "smaller") else 1.28
                value = _amount(text[scale.start():].split("并")[0], float(row.get("scale", 1)), factor)
                patch["scale"] = _check_range(value, 0.05, 10, tr("缩放"))
            if light:
                factor = 0.75 if light[0] in ("变暗", "调暗", "减弱", "dim") else 1.35
                value = _amount(text[light.start():].split("并")[0], float(row.get("intensity", 1)), factor)
                patch["intensity"] = _check_range(value, 0, 2, tr("亮度"))
            if color:
                patch["color"] = _COLORS.get(color[1], color[1])
            timing(row, patch)
            add("vfxPatches", row, patch)

    if actor:
        for row in _targets(payload.get("actors") or [], payload.get("selectedActorId"), text, tr("角色"), frame):
            patch = {}
            if re.search("加速|快一点|慢放|减速|慢一点|倍速|播放速度|speed|faster|slower", text):
                factor = 0.75 if re.search("慢|减速|slower", text) else 1.25
                speed = float(row.get("speed", row.get("playbackSpeed", 1)))
                patch["playbackSpeed"] = _check_range(_amount(text, speed, factor), 0.1, 4, tr("播放速度"))
            timing(row, patch)
            add("actorPatches", row, patch)

    if audio:
        for row in _targets(payload.get("audioClips") or [], payload.get("selectedAudioId"), text, tr("音频"), frame):
            patch = {}
            if re.search("静音|mute", text):
                patch["muted"] = not bool(re.search("取消静音|解除静音|unmute", text))
            elif re.search("音量|大声|更响|小声|调高|降低|volume|louder|quieter", text):
                factor = 0.75 if re.search("小声|降低|调低|quieter", text) else 1.25
                volume = _amount(text, float(row.get("volume", 0.85)), factor)
                patch["volume"] = _check_range(volume, 0, 1.5, tr("音量"))
            timing(row, patch)
            add("audioPatches", row, patch)

    # Render only after all requested edits pass validation. Without a sound that passes the gate the cue
    # still comes back (class, frame, reason) so the director can mark the spot.
    if new_sound:
        clip = {"startFrame": frame}
        if not vfx and not actor:
            timing(clip, clip)
        want = sfx_classes.classify(text)
        if want is None:
            raise Problem(422, tr("没有从指令里认出要加什么声音，请写明声音（如脚步、挥砍、爆炸、点击）。"), code="SFX_UNKNOWN_TEXT")
        cue = {**clip, "id": f"cue-{uuid.uuid4().hex[:8]}", **want, "name": sfx_classes.label(want["soundClass"]),
               "reason": tr("F{frame} 的指令「{text}」", frame=f"{clip['startFrame']:03d}", text=text[:40])}
        try:
            created = sfx_engine.synthesize(store, sound_class=want["soundClass"], material=want["material"],
                                            weight=want["weight"], description=text, name=f"F{frame:03d} · {text[:16]}")["audio"]
        except Problem as exc:
            if exc.code != "SFX_NO_SOURCE":
                raise
            created = None
        if created is not None and (created.get("gate") or {}).get("pass"):
            result["audioToAdd"].append({
                **clip, "id": f"aud-{uuid.uuid4().hex[:8]}", "assetId": created["id"], "audioId": created["id"],
                "name": created["name"], "url": created["url"], "durationSec": created["durationSec"],
                "volume": 0.92, "muted": False, "waveform": created.get("waveform") or [],
            })
            log.append(tr("在 F{startFrame} 添加音效「{name}」", startFrame=f"{clip['startFrame']:03d}", name=created['name']))
        else:
            result["audioCues"].append({**cue, "filled": False, "unfilledReason": "gate_failed" if created else "no_source"})
            log.append(tr("在 F{startFrame} 标出「{name}」音效空位，还没有合格的声音", startFrame=f"{clip['startFrame']:03d}", name=cue["name"]))
    if not log:
        raise Problem(422, tr("未识别修改指令。可指定特效亮度、缩放、角色速度或音量。"))
    return {**result, "summary": tr("；", _="list separator").join(log)}


_CAMERAS = {
    "director": ([6.4, 3.6, 7.6], [0, 0.9, 0]),
    "top": ([0, 11.5, 0.001], [0, 0, 0]),
    "closeup": ([2.6, 1.45, 3.4], [0, 1.05, 0]),
    "orbit": ([5.2, 2.8, 6.2], [0, 0.9, 0]),
}


def _camera(payload: dict) -> dict:
    value = payload.get("camera")
    camera = dict(value) if isinstance(value, dict) else {}
    preset = str(camera.get("preset") or payload.get("cameraPreset") or (value if isinstance(value, str) else "director"))
    position, target = _CAMERAS.get(preset, _CAMERAS["director"])
    camera["preset"] = preset if preset in _CAMERAS else "director"
    camera["fov"] = _check_range(float(camera.get("fov", 38)), 1, 179, tr("相机视野"))
    for key, default in [("position", position), ("target", target)]:
        xyz = camera.get(key, default)
        if not isinstance(xyz, list) or len(xyz) != 3 or not all(math.isfinite(float(x)) for x in xyz):
            raise Problem(422, tr("相机位置和目标必须是三维坐标。"))
        camera[key] = [float(x) for x in xyz]
    if camera["position"] == camera["target"]:
        raise Problem(422, tr("相机位置不能与目标重合。"))
    return camera


def _animation_name(path: Path, index: int) -> str:
    # Imported assets are validated by Store. Read just the GLB JSON chunk, not the mesh data.
    with path.open("rb") as source:
        source.seek(12)
        length, _ = struct.unpack("<I4s", source.read(8))
        animations = json.loads(source.read(length)).get("animations", [])
    if not animations and index == 0:
        return ""
    if not 0 <= index < len(animations):
        raise Problem(422, tr("所选动作序号 {index} 不存在。", index=index))
    return str(animations[index].get("name") or f"Animation_{index}")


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


def _assemble(store: Store, payload: dict, root: Path, target: str, name: str) -> tuple[dict, str]:
    from fastapi import HTTPException
    from . import paid_export
    from .production import _validate_vfx_bake_items

    fps = int(_check_range(int(payload.get("fps", 30)), 1, 240, tr("帧率")))
    length = int(_check_range(int(payload.get("durationFrames", 180)), 1, 1000000, tr("场景帧数")))
    actors = _rows(payload.get("actors", []), "actor", length)
    items = _rows(payload.get("items") or payload.get("vfxItems", []), "vfx", length)
    # Unfilled cues (audioCues, or audioClips rows marked filled=False) stay out of engine exports.
    audio = [row for row in _rows(payload.get("audioClips", []), "audio", length) if row.get("filled") is not False]

    actor_asset_ids = [str(a.get("assetId") or "").strip() for a in actors if str(a.get("assetId") or "").strip()]
    raw_expected = payload.get("expectedCredits")
    expected_credits = int(raw_expected) if raw_expected is not None else None
    export_auth = paid_export.authorize_export(
        store,
        target=f"scene_{target}",
        asset_ids=actor_asset_ids,
        vfx_items=items,
        expected_credits=expected_credits,
    )
    licence = export_auth.licence
    licence_until = export_auth.licence_until
    account_code = export_auth.account_code
    licence_fields = export_auth.manifest_fields()
    licence_line = export_auth.report_line()
    warnings: list[str] = []
    for folder in ("models", "audio", "effects"):
        (root / folder).mkdir()
    models = []
    for index, actor in enumerate(actors, 1):
        asset_id = str(actor.get("assetId") or "")
        if not asset_id:
            warnings.append(tr("已略过未指定模型的占位角色「{id}」。", id=actor['id']))
            continue
        raw_bytes = store.read_asset_bytes(asset_id, purpose="internal")
        actor["bundlePath"] = f"models/actor_{index}.glb"
        actor["clipIndex"] = int(actor.get("clipIndex", 0))
        actor["speed"] = _check_range(float(actor.get("speed", actor.get("playbackSpeed", 1))), 0.01, 100, tr("播放速度"))
        for key in ("x", "y", "z", "rotation", "scale"):
            actor[key] = _check_range(float(actor.get(key, 1 if key == "scale" else 0)), -1e6, 1e6, key)
        output = root / actor["bundlePath"]
        meta = inspect_glb_bytes_meta(raw_bytes)
        if meta["mesh_count"]:
            output.write_bytes(export_auth.stamp_glb_bytes(raw_bytes, asset_id=asset_id))
        elif meta["animation_count"] == 1:
            from . import motion_edit
            from .production import find_mannequin_glb
            record = store.asset(asset_id)
            left, right = motion_edit.infer_default_hand_poses(record["name"], record.get("tags") or [])
            output.write_bytes(export_auth.stamp_glb_bytes(motion_edit.retarget_motion(
                motion_edit.GlbBytes(raw_bytes, asset_id), find_mannequin_glb("female"), left_hand_pose=left, right_hand_pose=right,
            ), asset_id=asset_id))
            actor["demoMannequin"] = True
            warnings.append(tr("「{id}」只有动作，已用演示人偶装配，原动作未修改。", id=actor['id']))
        else:
            raise Problem(422, tr("「{id}」缺少可见网格，请先绑定角色并选择一个动作。", id=actor['id']))
        actor["clipName"] = _animation_name(output, actor["clipIndex"])
        models.append(actor)

    for index, cue in enumerate(audio, 1):
        cid = str(cue.get("audioId") or cue.get("assetId") or "")
        if not cid:
            match = re.search(r"/(?:sfx/file|audio)/([0-9a-f]+)(?:/|$)", str(cue.get("url", "")))
            cid = match[1] if match else ""
        wav = sfx_engine.get_audio_file(store, cid)
        with wav.open("rb") as f:
            header = f.read(12)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or wav.stat().st_size <= 44:
            raise Problem(422, tr("音频「{id}」不是可用的 WAV 文件。", id=cue['id']))
        cue["audioId"] = cid
        cue["bundlePath"] = f"audio/cue_{index}.wav"
        shutil.copyfile(wav, root / cue["bundlePath"])

    if items:
        try:
            clean = _validate_vfx_bake_items(items)
        except HTTPException as exc:
            raise Problem(exc.status_code, str(exc.detail)) from exc
        warnings.append(tr("特效已烘焙成 GLB 网格动画，材质和粒子表现与实时预览可能有差异。"))
        if length > vfx_export.FRAMES:
            warnings.append(tr("特效动画只覆盖前 180 帧。"))
        for index, (item, validated) in enumerate(zip(items, clean, strict=True), 1):
            item["bundlePath"] = f"effects/effect_{index}.glb"
            out = vfx_export.compile_vfx(
                [validated],
                root / item["bundlePath"],
                licence=licence,
                licence_until=licence_until,
                account_code=account_code,
            )
            if export_auth.contains_paid:
                export_auth.stamp_glb_file(out, family="vfx")
            inspect_glb(out)
            item["clipName"] = _animation_name(out, 0)
            if target in ("godot", "unity", "unreal") and isinstance(validated.get("graph"), dict):
                native_dir_rel = f"effects/fx_{index}"
                native_dir = root / native_dir_rel
                native_dir.mkdir(parents=True, exist_ok=True)
                pkg_item = {
                    "id": str(item["id"]),
                    "name": str(item.get("name") or item["id"]),
                    "color": str(item.get("color") or "#ffffff"),
                    "graph": validated["graph"],
                }
                try:
                    raw_zip = vfx_native.package(
                        pkg_item,
                        target,
                        licence=licence,
                        licence_until=licence_until,
                        account_code=account_code,
                    )
                    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                        names = [m.filename for m in zf.infolist() if not m.is_dir()]
                        tops = {n.split("/", 1)[0] for n in names if "/" in n}
                        strip_prefix = f"{next(iter(tops))}/" if len(tops) == 1 else ""
                        for info in zf.infolist():
                            if info.is_dir():
                                continue
                            rel_name = info.filename[len(strip_prefix):] if strip_prefix and info.filename.startswith(strip_prefix) else info.filename
                            dest = (native_dir / rel_name).resolve()
                            if not str(dest).startswith(str(native_dir.resolve())):
                                continue
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(zf.read(info))
                    item["nativePackageDir"] = native_dir_rel
                    item["nativeDelivery"] = (
                        "material_atlas" if validated["graph"].get("materialAtlas") else "native_runtime"
                    )
                    design_ev = (validated["graph"].get("design") or {}).get("event")
                    if isinstance(design_ev, (int, float)) and design_ev >= 0:
                        item["eventFrame"] = int(round(design_ev))
                except Exception as exc:
                    warnings.append(
                        tr("特效「{id}」原生引擎包生成跳过，保留 GLB 烘焙版：{reason}", id=item["id"], reason=str(exc))
                    )
            binding = item.get("socketBinding")
            if binding and binding.get("actorId") not in {a["id"] for a in models}:
                raise Problem(422, tr("特效「{id}」关联的角色不存在。", id=item['id']))
            if binding and target == "blender":
                warnings.append(tr("特效「{id}」的骨骼绑定需要在目标软件中设置。", id=item['id']))
    if not models and not items and not audio:
        raise Problem(422, tr("场景没有可导出的模型、特效或音频。请先添加素材。"))

    # Structured combat hit-frame sync manifest (zero heuristic inference; explicit events only)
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
        trig = item.get("triggerEvent")
        vfx_start = int(item.get("startFrame", 0))
        vfx_ev_off = int(item.get("eventFrame", 0)) if isinstance(item.get("eventFrame"), int) else 0
        if isinstance(trig, dict):
            target_hit = int(trig.get("actorHitFrame", vfx_start)) + int(trig.get("frameOffset", 0))
            eff_off = vfx_ev_off if trig.get("align") == "hit" else 0
            actual_hit = vfx_start + eff_off
            delta = actual_hit - target_hit
            max_sync_err = max(max_sync_err, abs(delta))
            vfx_triggers.append({
                "vfxId": item["id"],
                "actorId": trig.get("actorId"),
                "eventName": trig.get("eventName"),
                "align": trig.get("align", "hit"),
                "actorHitFrame": int(trig.get("actorHitFrame", vfx_start)),
                "vfxStartFrame": vfx_start,
                "vfxHitFrame": actual_hit,
                "frameDelta": delta,
                "quality": item.get("quality", "high"),
            })
        elif item.get("hitFrame") is not None:
            vfx_triggers.append({
                "vfxId": item["id"],
                "actorId": (item.get("socketBinding") or {}).get("actorId"),
                "eventName": "hit",
                "align": "hit",
                "actorHitFrame": int(item["hitFrame"]),
                "vfxStartFrame": vfx_start,
                "vfxHitFrame": int(item["hitFrame"]),
                "frameDelta": 0,
                "quality": item.get("quality", "high"),
            })
    combat_sync = {
        "actorEvents": actor_events,
        "vfxTriggers": vfx_triggers,
        "maxSyncErrorFrames": max_sync_err,
        "alignedWithinOneFrame": max_sync_err <= 1,
    }

    camera = _camera(payload)
    if camera["preset"] == "orbit":
        warnings.append(tr("已保存环绕机位的初始视角，未导出自动环绕轨迹。"))
    manifest = {
        "schema": "assetstudio.scene_bundle.v1", "sceneName": name, "targetEngine": target,
        **licence_fields, "licenceNotice": licence_line,
        "fps": fps, "durationFrames": length, "environment": payload.get("environment", "studio"),
        "camera": camera, "actors": models, "vfxItems": items, "audioClips": audio,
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
        (root / "Assets" / "Editor").mkdir(parents=True, exist_ok=True)
        (root / "Assets" / "AssetStudio").mkdir(parents=True, exist_ok=True)
        script = "Assets/Editor/AssembleAssetStudioScene.cs"
        (root / script).write_text(scene_runtime.UNITY_SCENE_EDITOR_SCRIPT, encoding="utf-8")
        (root / "Assets" / "AssetStudio" / "StudioSceneTimeline.cs").write_text(
            scene_runtime.UNITY_SCENE_RUNTIME_SCRIPT, encoding="utf-8"
        )
        (root / "check_bundle.py").write_text(scene_runtime.CHECK_BUNDLE, encoding="utf-8")
        manifest["delivery"] = "unity_scene_package"
    elif target == "unreal":
        script = "assemble_in_unreal.py"
        (root / script).write_text(scene_runtime.UNREAL_SCENE_SCRIPT, encoding="utf-8")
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


def export_scene_bundle(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """Build and validate in staging so a failed export cannot leave a misleading package."""
    scene_id = payload.get("sceneId") or payload.get("scene_id")
    if scene_id:
        # The bundle goes to disk, never back to the caller: the designs are unsealed for it (paid ones are gated by
        # paid_export.authorize_export in the export routes).
        saved = scenes.get_scene(store, str(scene_id), reveal=True)
        payload = {**saved["scene"], "name": saved["name"], **payload}
    if isinstance(payload.get("scene"), dict):
        payload = {**payload["scene"], **payload}
    target = str(payload.get("target") or "unity").strip().lower()
    if target not in ("blender", "unity", "unreal", "godot"):
        raise Problem(400, tr("不支持的导出引擎：{target}", target=target))
    name = re.sub(r"[^\w-]+", "_", str(payload.get("sceneName") or payload.get("name") or "")).strip("_")[:64] or "Scene"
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
