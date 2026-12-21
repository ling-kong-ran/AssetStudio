"""Nodes, reviews, pure judges, apply handlers, and routers for the Scene Director workflow.

Wraps the existing scene pipeline (`scene_compose.compose_scene`, `scenes.save_scene` / `get_scene`,
`scene_director.ai_edit_scene_frame`, `scene_director.export_scene_bundle`) plus headless keyframe
sampling using the repo's existing renderers (`quality_render`, `vfx_raster`) and existing checks.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
import operator
import re
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageChops

from ... import quality_render, scene_compose, scene_director, scenes, sfx_engine, vfx_design, vfx_export, vfx_raster
from ...i18n import tr
from ...store import Problem, inspect_glb_bytes_meta, inspect_glb_meta
from ...vfx_flow import opacity_at
from .. import gates
from ..types import InterruptItem, InterruptRequest, ResumeDecision, State

logger = logging.getLogger(__name__)

VALID_TARGETS: tuple[str, ...] = ("unity", "godot", "unreal", "blender")
DEFAULT_MAX_REWORK = 2
FRAME_SIZE = 320
MAX_AUTO_SAMPLE_FRAMES = 6
_BACKDROP_RGB = (14, 17, 22)
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{6})$")


class SceneState(TypedDict, total=False):
    # Normalized input from `prepare`
    sourceMode: Literal["existing", "raw", "compose"]
    name: str
    sceneName: str
    description: str
    target: str
    sceneId: str | None
    scene: dict[str, Any]
    composeParams: dict[str, Any]
    assetId: str | None
    audioId: str | None
    fps: int
    durationFrames: int
    environment: str
    sampleFrames: list[int]
    expectedCredits: int | None

    # Produced across nodes
    scenePath: str | None
    counts: dict[str, int]
    composeWarnings: list[str]
    effectNotes: list[dict[str, Any]]
    frames: list[dict[str, Any]]
    frameChecks: dict[str, Any]
    reworkCount: int
    pendingEdits: list[dict[str, Any]]
    editResults: list[dict[str, Any]]
    bundle: dict[str, Any]
    passed: bool
    history: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reference_ref(path: str | None) -> str:
    """Path relative to the current run tree folder when inside it; safe when no context is bound."""
    if not path:
        return ""
    try:
        ctx: Any = gates.context()
    except RuntimeError:
        return ""
    safe_root = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", ctx.root_run_id) or "_"
    folder = (Path(ctx.store.root) / "workflow_runs" / safe_root).resolve()
    target = Path(path).resolve()
    try:
        return target.relative_to(folder).as_posix()
    except ValueError:
        return str(target)


def _scene_counts(scene: dict[str, Any]) -> dict[str, int]:
    actors = scene.get("actors") if isinstance(scene.get("actors"), list) else []
    items = scene.get("items") if isinstance(scene.get("items"), list) else []
    audio = scene.get("audioClips") if isinstance(scene.get("audioClips"), list) else []
    valid_audio = [c for c in audio if isinstance(c, dict) and c.get("filled") is not False]
    return {"models": len(actors), "vfx": len(items), "audio": len(valid_audio)}


def _write_scene_snapshot(folder: Path, scene: dict[str, Any]) -> Path:
    target = folder / "scene.json"
    target.write_text(scenes.stored_scene_json(scene), encoding="utf-8")
    return target


def _parse_hex_rgb(value: Any) -> tuple[int, int, int]:
    match = _HEX_RE.match(str(value or "").strip())
    if not match:
        return (255, 255, 255)
    raw = match.group(1)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _rot_y_matrix(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def choose_sample_frames(scene: dict[str, Any], requested: list[int] | None = None) -> list[int]:
    """Select sorted unique timeline frame indices to sample and inspect."""
    duration = max(1, int(scene.get("durationFrames") or 180))
    last = duration - 1
    if requested:
        return sorted({max(0, min(last, int(f))) for f in requested})

    events: set[int] = {0}
    for actor in scene.get("actors") or []:
        if isinstance(actor, dict):
            events.add(max(0, min(last, int(actor.get("startFrame") or 0))))
    for item in scene.get("items") or []:
        if not isinstance(item, dict):
            continue
        start = max(0, min(last, int(item.get("startFrame") or 0)))
        events.add(start)
        graph = item.get("vfx") or item.get("graph")
        if isinstance(graph, dict) and isinstance(graph.get("design"), dict):
            ev = graph["design"].get("event")
            if isinstance(ev, int) and not isinstance(ev, bool):
                events.add(max(0, min(last, start + ev)))
    for clip in scene.get("audioClips") or []:
        if isinstance(clip, dict) and clip.get("filled") is not False:
            events.add(max(0, min(last, int(clip.get("startFrame") or 0))))

    selected = sorted(events)[:MAX_AUTO_SAMPLE_FRAMES]
    checkpoints = [
        round(last * 0.25),
        round(last * 0.50),
        round(last * 0.75),
        last,
    ]
    for candidate in checkpoints:
        if len(selected) >= 4:
            break
        if candidate not in selected:
            selected.append(candidate)
    return sorted(set(selected))


def _camera_angles(scene: dict[str, Any]) -> tuple[float, float]:
    cam = scene.get("camera") if isinstance(scene.get("camera"), dict) else {}
    pos = np.asarray(cam.get("position") or [6.4, 3.6, 7.6], dtype=float)
    tgt = np.asarray(cam.get("target") or [0.0, 0.9, 0.0], dtype=float)
    delta = pos - tgt
    horiz = math.hypot(float(delta[0]), float(delta[2]))
    az = math.degrees(math.atan2(float(delta[0]), float(delta[2]))) if horiz > 1e-6 else 0.0
    el = math.degrees(math.atan2(float(delta[1]), max(horiz, 1e-6)))
    return az, max(-85.0, min(85.0, el))


def _transform_primitives(
    prims: list[tuple[Any, np.ndarray | None]],
    actor: dict[str, Any],
) -> list[tuple[Any, np.ndarray | None]]:
    scale = float(actor.get("scale", 1.0))
    rot = _rot_y_matrix(float(actor.get("rotation", 0.0)))
    offset = np.array(
        [float(actor.get("x", 0.0)), float(actor.get("y", 0.0)), float(actor.get("z", 0.0))],
        dtype=float,
    )
    out: list[tuple[Any, np.ndarray | None]] = []
    for prim, normals in prims:
        points = (prim.points * scale) @ rot.T + offset
        moved_normals = normals @ rot.T if normals is not None else None
        out.append((dataclasses.replace(prim, points=points), moved_normals))
    return out


def _screen_tint(canvas: Image.Image, mask: Image.Image, rgb: tuple[int, int, int]) -> Image.Image:
    alpha = np.asarray(mask, dtype=np.float32) / 255.0
    if not np.any(alpha > 0):
        return canvas
    base = np.asarray(canvas, dtype=np.float32) / 255.0
    tint = alpha[..., None] * (np.asarray(rgb, dtype=np.float32) / 255.0)
    mixed = 1.0 - (1.0 - base) * (1.0 - np.clip(tint, 0.0, 1.0))
    return Image.fromarray(np.rint(np.clip(mixed, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def _extract_audio_id(clip: dict[str, Any]) -> str:
    cid = str(clip.get("audioId") or clip.get("assetId") or "").strip()
    if cid:
        return cid
    match = re.search(r"/(?:sfx/file|audio)/([0-9a-f]+)(?:/|$)", str(clip.get("url") or ""))
    return match.group(1) if match else ""


# ---------------------------------------------------------------------------
# Node 1: compose — arrange/compose and save scene
# ---------------------------------------------------------------------------

def compose(state: State) -> dict[str, Any]:
    """Build or persist the unified scene via `scene_compose.compose_scene` or `scenes.save_scene`."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    out_dir = ctx.new_dir()
    mode = state.get("sourceMode") or "compose"
    name = str(state.get("sceneName") or state.get("name") or tr("新建场景")).strip()[:80] or tr("新建场景")
    description = str(state.get("description") or "")
    compose_warnings: list[str] = []
    effect_notes: list[dict[str, Any]] = []
    scene_path: str | None = None

    if mode == "existing":
        scene_id = str(state.get("sceneId") or "").strip()
        saved = scenes.get_scene(ctx.store, scene_id, reveal=True)
        scene_data = copy.deepcopy(saved["scene"])
        final_name = str(state.get("sceneName") or saved["name"]).strip()[:80] or saved["name"]
        final_desc = description if description else str(saved.get("description") or "")
        scene_data["name"] = final_name
        # Re-save via `/scenes` handler logic to guarantee normalized persistence on the run's project.
        scenes.save_scene(ctx.store, name=final_name, scene=scene_data, scene_id=saved["id"], description=final_desc)
        full = scenes.get_scene(ctx.store, saved["id"], reveal=True)
        scene_data = copy.deepcopy(full["scene"])
        scene_path = str(_write_scene_snapshot(out_dir, scene_data))
        scene_id = full["id"]
        name = full["name"]
        ctx.tool("scenes.save_scene", f"sceneId={scene_id}", ok=True)
    elif mode == "raw":
        raw_scene = copy.deepcopy(state.get("scene") or {})
        if "items" not in raw_scene and isinstance(raw_scene.get("vfxItems"), list):
            raw_scene["items"] = raw_scene.pop("vfxItems")
        raw_scene.setdefault("name", name)
        raw_scene.setdefault("actors", [])
        raw_scene.setdefault("items", [])
        raw_scene.setdefault("audioClips", [])
        raw_scene.setdefault("fps", int(state.get("fps") or 30))
        raw_scene.setdefault("durationFrames", int(state.get("durationFrames") or 180))
        raw_scene.setdefault("environment", state.get("environment") or "studio")
        duration = max(1, int(raw_scene.get("durationFrames") or 180))
        raw_scene["actors"] = scene_director._rows(raw_scene.get("actors") or [], "actor", duration)
        raw_scene["items"] = scene_director._rows(raw_scene.get("items") or [], "vfx", duration)
        raw_scene["audioClips"] = scene_director._rows(raw_scene.get("audioClips") or [], "audio", duration)
        raw_scene["camera"] = scene_director._camera(raw_scene)
        saved = scenes.save_scene(
            ctx.store,
            name=name,
            scene=raw_scene,
            scene_id=state.get("sceneId"),
            description=description,
        )
        full = scenes.get_scene(ctx.store, saved["id"], reveal=True)
        scene_data = copy.deepcopy(full["scene"])
        scene_path = str(_write_scene_snapshot(out_dir, scene_data))
        scene_id = full["id"]
        name = full["name"]
        ctx.tool("scenes.save_scene", f"sceneId={scene_id}", ok=True)
    else:
        params = copy.deepcopy(state.get("composeParams") or {})
        # Export happens in the dedicated `export` node after keyframe review, not during compose.
        params.pop("target", None)
        composed = scene_compose.compose_scene(
            ctx.store,
            params,
            name=name,
            asset_id=state.get("assetId"),
            audio_id=state.get("audioId"),
        )
        scene_id = composed["sceneId"]
        name = composed["sceneName"]
        scene_path = composed.get("scenePath")
        compose_warnings = list(composed.get("warnings") or [])
        effect_notes = list(composed.get("effects") or [])
        full = scenes.get_scene(ctx.store, scene_id, reveal=True)
        scene_data = copy.deepcopy(full["scene"])
        _write_scene_snapshot(out_dir, scene_data)
        ctx.tool("scene_compose.compose_scene", f"sceneId={scene_id}", ok=True)

    counts = _scene_counts(scene_data)
    ctx.log(f"compose: sceneId={scene_id} counts={counts}")
    return {
        "sceneId": scene_id,
        "sceneName": name,
        "name": name,
        "scene": scene_data,
        "scenePath": scene_path,
        "counts": counts,
        "composeWarnings": compose_warnings,
        "effectNotes": effect_notes,
        "reworkCount": int(state.get("reworkCount") or 0),
        "pendingEdits": [],
        "history": [{"node": "compose", "sceneId": scene_id, "counts": counts}],
    }


def review_compose(state: State) -> InterruptRequest:
    counts = state.get("counts") or _scene_counts(state.get("scene") or {})
    warnings = list(state.get("composeWarnings") or [])
    return {
        "kind": "form_confirm",
        "title": tr("确认场景编排"),
        "summary": tr(
            "场景「{name}」已编排：{models} 个模型、{vfx} 个特效、{audio} 条音频。",
            name=state.get("sceneName") or state.get("name") or "",
            models=counts.get("models", 0),
            vfx=counts.get("vfx", 0),
            audio=counts.get("audio", 0),
        ),
        "items": [],
        "assetId": None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("继续抽帧渲染"), "style": "primary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {
            "sceneId": state.get("sceneId"),
            "counts": counts,
            "warnings": warnings,
            "effectNotes": list(state.get("effectNotes") or []),
        },
    }


def judge_compose(state: State) -> ResumeDecision:
    return {"action": "approve"}


# ---------------------------------------------------------------------------
# Node 2: sample — render sampled key frames & run existing scene/VFX checks
# ---------------------------------------------------------------------------

def _run_existing_checks(
    store: Any,
    scene: dict[str, Any],
    sample_frames: list[int],
) -> tuple[
    list[dict[str, Any]],
    list[str],
    dict[str, dict[str, Any]],
    list[tuple[int, list[tuple[Any, np.ndarray | None]]]],
    list[dict[str, Any]],
]:
    """Run only checks that existing scene/VFX/audio modules already perform, and preload render data."""
    from ...production import _validate_vfx_bake_items

    issues: list[dict[str, Any]] = []
    warnings: list[str] = []
    vfx_reviews: dict[str, dict[str, Any]] = {}
    actor_meshes: list[tuple[int, list[tuple[Any, np.ndarray | None]]]] = []
    vfx_renderers: list[dict[str, Any]] = []

    default_frame = sample_frames[0] if sample_frames else 0

    def add_issue(
        code: str,
        what: str,
        *,
        frame: int = default_frame,
        target_id: str = "",
        kind: str = "scene",
    ) -> None:
        closest = min(sample_frames, key=lambda f: abs(f - frame)) if sample_frames else frame
        issues.append({
            "code": code,
            "what": what,
            "frame": closest,
            "frameId": f"frame_{closest:03d}",
            "targetId": target_id,
            "kind": kind,
        })

    duration = max(1, int(scene.get("durationFrames") or 180))
    try:
        scene_director._camera(scene)
    except (Problem, TypeError, ValueError, OverflowError) as exc:
        add_issue("CAMERA_INVALID", str(exc), kind="camera")

    try:
        actors = scene_director._rows(scene.get("actors") or [], "actor", duration)
    except Problem as exc:
        actors = []
        add_issue("ACTORS_INVALID", str(exc), kind="actor")

    try:
        items = scene_director._rows(scene.get("items") or [], "vfx", duration)
    except Problem as exc:
        items = []
        add_issue("VFX_INVALID", str(exc), kind="vfx")

    try:
        raw_audio = scene_director._rows(scene.get("audioClips") or [], "audio", duration)
        audio_clips = [row for row in raw_audio if row.get("filled") is not False]
    except Problem as exc:
        audio_clips = []
        add_issue("AUDIO_INVALID", str(exc), kind="audio")

    # Actor GLB checks (matching `scene_director._assemble`) + static mesh preloading for rendering.
    valid_actor_ids: set[str] = set()
    for actor in actors:
        aid = str(actor.get("assetId") or "").strip()
        start_f = int(actor.get("startFrame") or 0)
        if not aid:
            warnings.append(tr("已略过未指定模型的占位角色「{id}」。", id=actor["id"]))
            continue
        try:
            raw_bytes = store.read_asset_bytes(aid, purpose="internal")
            meta = inspect_glb_bytes_meta(raw_bytes)
        except Problem as exc:
            add_issue("ACTOR_MISSING", str(exc), frame=start_f, target_id=actor["id"], kind="actor")
            continue
        if not meta["mesh_count"] and meta["animation_count"] != 1:
            add_issue(
                "ACTOR_NO_MESH",
                tr("「{id}」缺少可见网格，请先绑定角色并选择一个动作。", id=actor["id"]),
                frame=start_f,
                target_id=actor["id"],
                kind="actor",
            )
            continue
        clip_index = int(actor.get("clipIndex") or 0)
        if meta["animation_count"] > 0 and not (0 <= clip_index < meta["animation_count"]):
            add_issue(
                "ACTOR_BAD_CLIP",
                tr("所选动作序号 {index} 不存在。", index=clip_index),
                frame=start_f,
                target_id=actor["id"],
                kind="actor",
            )
            continue
        valid_actor_ids.add(actor["id"])
        if meta["mesh_count"] > 0 and actor.get("visible", True):
            try:
                with store.open_asset_path(aid) as path:
                    if inspect_glb_meta(path)["mesh_count"] > 0:
                        loaded = quality_render.load_scene(path)[0]
                        actor_meshes.append((start_f, _transform_primitives(loaded, actor)))
            except Exception as exc:
                raise Problem(
                    500,
                    tr("场景抽帧加载角色「{id}」网格失败：{reason}", id=actor["id"], reason=str(exc)),
                    code="SCENE_RENDER_FAILED",
                ) from exc

    # Audio WAV checks (matching `scene_director._assemble`).
    valid_audio_count = 0
    for clip in audio_clips:
        start_f = int(clip.get("startFrame") or 0)
        cid = _extract_audio_id(clip)
        try:
            wav = sfx_engine.get_audio_file(store, cid)
            with wav.open("rb") as handle:
                header = handle.read(12)
            if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or wav.stat().st_size <= 44:
                raise Problem(422, tr("音频「{id}」不是可用的 WAV 文件。", id=clip["id"]))
            valid_audio_count += 1
        except Problem as exc:
            add_issue("AUDIO_INVALID", str(exc), frame=start_f, target_id=clip["id"], kind="audio")

    # VFX validation + existing `vfx_raster.review` check + layer preloading.
    drawable_vfx_count = 0
    for item in items:
        start_f = int(item.get("startFrame") or 0)
        if item.get("unavailable"):
            reason = str((item["unavailable"] or {}).get("detail") or (item["unavailable"] or {}).get("code") or "")
            warnings.append(tr("特效「{id}」当前不可用（{reason}），导出时将跳过。", id=item["id"], reason=reason))
            continue
        if item.get("previewOnly"):
            add_issue(
                "VFX_PREVIEW_ONLY",
                tr("特效「{id}」为仅预览项，无法导出。", id=item["id"]),
                frame=start_f,
                target_id=item["id"],
                kind="vfx",
            )
            continue
        binding = item.get("socketBinding")
        if isinstance(binding, dict) and binding.get("actorId") not in valid_actor_ids:
            add_issue(
                "VFX_BAD_SOCKET",
                tr("特效「{id}」关联的角色不存在。", id=item["id"]),
                frame=start_f,
                target_id=item["id"],
                kind="vfx",
            )
            continue
        try:
            _validate_vfx_bake_items([item])
            graph = vfx_export.design_of(item)
            review_out = vfx_raster.review(graph)
        except (HTTPException, Problem, ValueError) as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            add_issue("VFX_CHECK_FAILED", str(detail), frame=start_f, target_id=item["id"], kind="vfx")
            continue

        drawable_vfx_count += 1
        vfx_reviews[item["id"]] = {
            "visiblePixels": review_out["visiblePixels"],
            "changes": review_out["changes"],
            "layers": review_out["layers"],
            "missing": list(review_out.get("missing") or []),
            "instances": review_out["instances"],
        }
        missing = list(review_out.get("missing") or [])
        if missing:
            add_issue(
                "VFX_MISSING_LAYERS",
                tr("特效「{id}」存在未绘制像素的图层：{layers}", id=item["id"], layers="、".join(missing)),
                frame=start_f,
                target_id=item["id"],
                kind="vfx",
            )
        elif int(review_out.get("visiblePixels") or 0) <= 0:
            add_issue(
                "VFX_INVISIBLE",
                tr("特效「{id}」在抽检帧中没有可见像素。", id=item["id"]),
                frame=start_f,
                target_id=item["id"],
                kind="vfx",
            )

        if item.get("visible", True) and float(item.get("intensity", 1.0)) > 0:
            try:
                layers = list(vfx_design.sample(graph, [1.0, 1.0, 1.0]))
                for layer in layers:
                    layer["count"] = len(layer["frames"][0])
                vfx_renderers.append({
                    "id": item["id"],
                    "startFrame": start_f,
                    "color": _parse_hex_rgb(item.get("color")),
                    "scale": float(item.get("scale", 1.0)),
                    "intensity": float(item.get("intensity", 1.0)),
                    "layers": layers,
                })
            except Exception as exc:
                raise Problem(
                    500,
                    tr("场景抽帧准备特效「{id}」渲染失败：{reason}", id=item["id"], reason=str(exc)),
                    code="SCENE_RENDER_FAILED",
                ) from exc

    if not valid_actor_ids and drawable_vfx_count == 0 and valid_audio_count == 0:
        add_issue("SCENE_EMPTY", tr("场景没有可导出的模型、特效或音频。请先添加素材。"), kind="scene")

    return issues, warnings, vfx_reviews, actor_meshes, vfx_renderers


def _render_keyframe_png(
    out_path: Path,
    frame: int,
    az: float,
    el: float,
    actor_meshes: list[tuple[int, list[tuple[Any, np.ndarray | None]]]],
    vfx_renderers: list[dict[str, Any]],
) -> None:
    canvas = Image.new("RGB", (FRAME_SIZE, FRAME_SIZE), _BACKDROP_RGB)

    active_prims = [prim for start_f, prims in actor_meshes if frame >= start_f for prim in prims]
    if active_prims:
        try:
            rendered = quality_render.orbit_frame(active_prims, az, el, size=FRAME_SIZE)
            fg = Image.fromarray(rendered.rgba, mode="RGBA")
            canvas = Image.alpha_composite(canvas.convert("RGBA"), fg).convert("RGB")
        except Exception as exc:
            raise Problem(
                500,
                tr("场景第 {frame} 帧渲染角色失败：{reason}", frame=frame, reason=str(exc)),
                code="SCENE_RENDER_FAILED",
            ) from exc

    for fx in vfx_renderers:
        if frame < fx["startFrame"]:
            continue
        local_f = frame - fx["startFrame"]
        fx_mask = Image.new("L", (FRAME_SIZE, FRAME_SIZE), 0)
        scale_px = max(16.0, min(180.0, 40.0 * (FRAME_SIZE / 96.0) * max(0.25, min(2.5, fx["scale"]))))
        intensity = min(2.0, max(0.0, fx["intensity"]))
        for layer in fx["layers"]:
            lf = min(len(layer["frames"]) - 1, max(0, local_f))
            op = opacity_at(layer, lf) * intensity
            if op <= 0:
                continue
            layer["samples"] = [v for p in layer["frames"][lf] for v in p]
            stamp = vfx_raster.render(layer, 0, FRAME_SIZE, scale_px, sampled_at=lf).point(
                lambda b, factor=op: min(255, round(factor * b))
            )
            fx_mask = ImageChops.screen(fx_mask, stamp)
        canvas = _screen_tint(canvas, fx_mask, fx["color"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def sample(state: State) -> dict[str, Any]:
    """Sample key frames from the current scene, render PNGs, and collect existing check reports."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    scene = state.get("scene") or {}
    out_dir = ctx.new_dir()
    frame_numbers = choose_sample_frames(scene, state.get("sampleFrames"))
    issues, warnings, vfx_reviews, actor_meshes, vfx_renderers = _run_existing_checks(
        ctx.store, scene, frame_numbers
    )
    az, el = _camera_angles(scene)

    actors = scene.get("actors") if isinstance(scene.get("actors"), list) else []
    items = scene.get("items") if isinstance(scene.get("items"), list) else []
    audio_clips = scene.get("audioClips") if isinstance(scene.get("audioClips"), list) else []

    by_frame_issues: dict[int, list[dict[str, Any]]] = {}
    for issue in issues:
        by_frame_issues.setdefault(int(issue["frame"]), []).append(issue)

    sampled: list[dict[str, Any]] = []
    for frame in frame_numbers:
        ctx.check_cancelled()
        frame_id = f"frame_{frame:03d}"
        png_path = out_dir / f"{frame_id}.png"
        _render_keyframe_png(png_path, frame, az, el, actor_meshes, vfx_renderers)
        active_actors = [
            str(a.get("id") or f"actor_{idx + 1}")
            for idx, a in enumerate(actors)
            if isinstance(a, dict) and a.get("visible", True) and int(a.get("startFrame") or 0) <= frame
        ]
        active_vfx = [
            str(item.get("id") or f"vfx_{idx + 1}")
            for idx, item in enumerate(items)
            if isinstance(item, dict) and item.get("visible", True)
            and not item.get("unavailable") and int(item.get("startFrame") or 0) <= frame
        ]
        active_audio = [
            str(clip.get("id") or f"audio_{idx + 1}")
            for idx, clip in enumerate(audio_clips)
            if isinstance(clip, dict) and clip.get("filled") is not False
            and not clip.get("muted") and int(clip.get("startFrame") or 0) <= frame
        ]
        sampled.append({
            "id": frame_id,
            "frame": frame,
            "label": tr("第 {frame} 帧", frame=frame),
            "imagePath": str(png_path),
            "activeActors": active_actors,
            "activeVfx": active_vfx,
            "activeAudio": active_audio,
            "issues": by_frame_issues.get(frame, []),
        })

    frame_checks = {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "vfxReviews": vfx_reviews,
    }
    ctx.log(f"sample: rendered {len(sampled)} frames, passed={frame_checks['passed']}, issues={len(issues)}")
    return {
        "frames": sampled,
        "frameChecks": frame_checks,
        "history": [{
            "node": "sample",
            "frames": frame_numbers,
            "passed": frame_checks["passed"],
            "issueCount": len(issues),
        }],
    }


def _gallery_items(state: State) -> list[InterruptItem]:
    edit_errors: dict[str, list[str]] = {}
    for row in state.get("editResults") or []:
        if row.get("ok") is False and row.get("error"):
            edit_errors.setdefault(str(row.get("frameId") or ""), []).append(str(row["error"]))

    global_warnings = list((state.get("frameChecks") or {}).get("warnings") or [])
    items: list[InterruptItem] = []
    for row in state.get("frames") or []:
        fid = str(row["id"])
        frame_issues = [str(i.get("what") or "") for i in row.get("issues") or [] if i.get("what")]
        frame_warnings = [*edit_errors.get(fid, []), *global_warnings]
        status: Literal["pending", "warning", "error"] = (
            "error" if frame_issues else ("warning" if frame_warnings else "pending")
        )
        items.append({
            "id": fid,
            "label": str(row.get("label") or tr("第 {frame} 帧", frame=int(row["frame"]))),
            "imagePath": str(row.get("imagePath") or ""),
            "imageUrl": _reference_ref(row.get("imagePath")),
            "status": status,
            "meta": {
                "frame": int(row["frame"]),
                "activeActors": list(row.get("activeActors") or []),
                "activeVfx": list(row.get("activeVfx") or []),
                "activeAudio": list(row.get("activeAudio") or []),
                "issues": frame_issues,
                "warnings": frame_warnings,
            },
        })
    return items


def review_sample(state: State) -> InterruptRequest:
    items = _gallery_items(state)
    checks = state.get("frameChecks") or {}
    return {
        "kind": "gallery_review",
        "title": tr("关键帧抽检结果"),
        "summary": tr(
            "已抽检渲染 {n} 个关键帧，发现 {issues} 处检查问题。",
            n=len(items),
            issues=len(checks.get("issues") or []),
        ),
        "items": items,
        "assetId": None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("进入抽帧审阅"), "style": "primary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {"sceneId": state.get("sceneId"), "frameChecks": checks},
    }


def judge_sample(state: State) -> ResumeDecision:
    return {"action": "approve"}


# ---------------------------------------------------------------------------
# Node 3: review — key stop (gallery_review of sampled frames + rework routing)
# ---------------------------------------------------------------------------

def review(state: State) -> dict[str, Any]:
    """Collate sampled key frames and existing check findings for human or autopilot review."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    checks = state.get("frameChecks") or {}
    return {
        "history": [{
            "node": "review",
            "reworkCount": int(state.get("reworkCount") or 0),
            "passed": bool(checks.get("passed", True)),
            "issueCount": len(checks.get("issues") or []),
        }],
    }


def review_review(state: State) -> InterruptRequest:
    items = _gallery_items(state)
    checks = state.get("frameChecks") or {}
    issue_count = len(checks.get("issues") or [])
    rework_count = int(state.get("reworkCount") or 0)
    if issue_count:
        summary = tr(
            "共抽检 {n} 帧，检测到 {issues} 处问题（第 {round} 轮）。可逐帧填写批注修改，或直接通过。",
            n=len(items),
            issues=issue_count,
            round=rework_count + 1,
        )
    else:
        summary = tr(
            "共抽检 {n} 帧，基础检查已通过（第 {round} 轮）。可逐帧批注修改，或确认导出场景包。",
            n=len(items),
            round=rework_count + 1,
        )
    return {
        "kind": "gallery_review",
        "title": tr("抽帧批注修改"),
        "summary": summary,
        "items": items,
        "assetId": None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("通过并导出"), "style": "primary"},
            {"action": "revise", "label": tr("按批注改帧"), "style": "secondary", "requiresNote": False},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {
            "sceneId": state.get("sceneId"),
            "reworkCount": rework_count,
            "frameChecks": checks,
            "editResults": list(state.get("editResults") or []),
        },
    }


def judge_review(state: State) -> ResumeDecision:
    """Pure unattended judge: approve unless existing frame checks report a problem."""
    checks = state.get("frameChecks") or {}
    issues = list(checks.get("issues") or [])
    if checks.get("passed", True) and not issues:
        return {"action": "approve"}

    structured: list[dict[str, Any]] = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        structured.append({
            "code": str(issue.get("code") or ""),
            "targetId": str(issue.get("targetId") or ""),
            "frame": int(issue.get("frame") or 0),
            "frameId": str(issue.get("frameId") or ""),
            "kind": str(issue.get("kind") or "scene"),
            "message": str(issue.get("what") or issue.get("message") or "").strip(),
        })
    return {
        "action": "revise",
        "issues": structured,  # type: ignore[typeddict-unknown-key]
    }


def _collect_pending_edits(state: State, decision: ResumeDecision) -> list[dict[str, Any]]:
    frames = list(state.get("frames") or [])
    by_id = {str(f["id"]): int(f["frame"]) for f in frames if isinstance(f, dict) and "id" in f and "frame" in f}
    edits: list[dict[str, Any]] = []

    raw_items = decision.get("itemDecisions") or {}
    if isinstance(raw_items, dict):
        for frame_id, item_dec in raw_items.items():
            if not isinstance(item_dec, dict):
                continue
            note = str(item_dec.get("note") or "").strip()
            item_issues = item_dec.get("issues") if isinstance(item_dec.get("issues"), list) else []
            if not note and not item_issues:
                continue
            fid = str(frame_id)
            if fid not in by_id:
                # A note on a frame this review did not show cannot be placed; never move it to another frame.
                raise Problem(422, tr("批注指向了不存在的帧：{frame}", frame=fid), code="WORKFLOW_BAD_SELECTION")
            frame_num = by_id[fid]
            entry: dict[str, Any] = {
                "frameId": fid,
                "frame": frame_num,
                "instruction": note,
            }
            if item_issues:
                entry["issues"] = [dict(i) for i in item_issues if isinstance(i, dict)]
            for key in ("selectedItemId", "selectedActorId", "selectedAudioId"):
                if item_dec.get(key):
                    entry[key] = str(item_dec[key])
            edits.append(entry)

    global_note = str(decision.get("note") or "").strip()
    raw_issues = decision.get("issues")  # type: ignore[typeddict-item]
    structured_issues = [dict(i) for i in raw_issues if isinstance(i, dict)] if isinstance(raw_issues, list) else []
    if structured_issues:
        by_frame: dict[int | None, list[dict[str, Any]]] = {}
        for iss in structured_issues:
            fval = iss.get("frame")
            fkey = int(fval) if isinstance(fval, int) and not isinstance(fval, bool) else None
            by_frame.setdefault(fkey, []).append(iss)
        for fkey, group in by_frame.items():
            fid = str(group[0].get("frameId") or (f"frame_{fkey:03d}" if fkey is not None else ""))
            edits.append({
                "frameId": fid,
                "frame": fkey,
                "instruction": global_note,
                "issues": group,
            })
    elif not edits and global_note:
        # A note without a frame is a whole-scene note: pass frame=None to the planner.
        edits.append({
            "frameId": "",
            "frame": None,
            "instruction": global_note,
        })
    return edits


def apply_review(state: State, decision: ResumeDecision) -> dict[str, Any]:
    """Enforce `maxRework`, stage per-frame edits on revise, or finalize pass/doubt status."""
    ctx: Any = gates.context()
    max_rework = int(ctx.policy().get("maxRework", DEFAULT_MAX_REWORK))
    rework_count = int(state.get("reworkCount") or 0)
    raw_action = decision.get("action")
    action = "approve" if raw_action is None or str(raw_action).strip() == "" else str(raw_action).strip()
    if action not in ("approve", "revise"):
        raise Problem(422, tr("无效的审核操作：{action}", action=action), code="WORKFLOW_BAD_INPUT")
    checks = state.get("frameChecks") or {}

    if action == "revise":
        pending_edits = _collect_pending_edits(state, decision)
        if rework_count >= max_rework:
            reasons = [str(i.get("what") or "") for i in checks.get("issues") or [] if i.get("what")]
            reasons.extend(e["instruction"] for e in pending_edits if e.get("instruction"))
            detail = "；".join(dict.fromkeys(r for r in reasons if r)) or tr("抽帧审阅仍有未解决的修改意见")
            ctx.doubt({
                "componentId": str(state.get("sceneId") or ""),
                "anchor": None,
                "what": tr(
                    "已达到最大返工次数（{max_rework} 次），仍有未解决的帧批注或检查问题：{detail}",
                    max_rework=max_rework,
                    detail=detail[:240],
                ),
                "tried": rework_count,
                "tool": "scene",
                "nodeId": "review",
            })
            return {
                "passed": False,
                "pendingEdits": [],
                "history": [{
                    "node": "review",
                    "decision": "capped",
                    "reworkCount": rework_count,
                    "maxRework": max_rework,
                    "passed": False,
                }],
            }
        return {
            "reworkCount": rework_count + 1,
            "pendingEdits": pending_edits,
            "history": [{
                "node": "review",
                "decision": "revise",
                "reworkCount": rework_count + 1,
                "editCount": len(pending_edits),
            }],
        }

    issues = list(checks.get("issues") or [])
    passed = bool(checks.get("passed", True)) and not issues
    if not passed:
        for issue in issues:
            ctx.doubt({
                "componentId": str(issue.get("targetId") or state.get("sceneId") or ""),
                "anchor": {"frame": int(issue.get("frame") or 0)},
                "what": tr(
                    "第 {frame} 帧检查未通过：{what}",
                    frame=int(issue.get("frame") or 0),
                    what=str(issue.get("what") or ""),
                ),
                "tried": rework_count,
                "tool": "scene",
                "nodeId": "review",
            })
    return {
        "passed": passed,
        "pendingEdits": [],
        "history": [{"node": "review", "decision": "approve", "passed": passed}],
    }


def route_review(state: State) -> str | None:
    """Route back to `edit_frames` after an accepted `revise`, else continue to `export`."""
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "review" and "decision" in entry:
            return "edit_frames" if entry["decision"] == "revise" else None
    return None


# ---------------------------------------------------------------------------
# Hidden rework node: edit_frames — apply per-frame notes via AI frame edit
# ---------------------------------------------------------------------------

def _apply_edit_patches(scene: dict[str, Any], result: dict[str, Any]) -> None:
    items = scene.setdefault("items", [])
    vfx_by_id = {row["id"]: row for row in items if isinstance(row, dict) and row.get("id")}
    for patch in result.get("vfxPatches") or []:
        target = vfx_by_id.get(patch.get("id"))
        if target is None:
            continue
        for key, value in patch.items():
            if key != "id":
                target[key] = value

    actors = scene.setdefault("actors", [])
    actor_by_id = {row["id"]: row for row in actors if isinstance(row, dict) and row.get("id")}
    for patch in result.get("actorPatches") or []:
        target = actor_by_id.get(patch.get("id"))
        if target is None:
            continue
        for key, value in patch.items():
            if key == "id":
                continue
            target[key] = value
            # `scene_director` reads `speed` before `playbackSpeed`, so keep both aligned.
            if key == "playbackSpeed":
                target["speed"] = value

    clips = scene.setdefault("audioClips", [])
    audio_by_id = {row["id"]: row for row in clips if isinstance(row, dict) and row.get("id")}
    for patch in result.get("audioPatches") or []:
        target = audio_by_id.get(patch.get("id"))
        if target is None:
            continue
        for key, value in patch.items():
            if key != "id":
                target[key] = value

    for added in result.get("audioToAdd") or []:
        row = copy.deepcopy(added)
        row.setdefault("category", "sfx")
        clips.append(row)

    cues = result.get("audioCues") or []
    if cues:
        scene.setdefault("audioCues", []).extend(copy.deepcopy(cues))


def edit_frames(state: State) -> dict[str, Any]:
    """Apply pending frame/scene edits via `scene_director.ai_edit_scene_frame` and save the scene."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    pending = list(state.get("pendingEdits") or [])
    scene = copy.deepcopy(state.get("scene") or {})
    duration = max(1, int(scene.get("durationFrames") or 180))

    results: list[dict[str, Any]] = []
    any_changed = False

    for index, edit in enumerate(pending):
        ctx.check_cancelled()
        raw_frame = edit.get("frame")
        frame: int | None = None if raw_frame is None else max(0, min(duration - 1, int(raw_frame)))
        frame_id = str(edit.get("frameId") or (f"frame_{frame:03d}" if frame is not None else "scene"))
        instruction = str(edit.get("instruction") or "").strip()
        edit_issues = [dict(i) for i in (edit.get("issues") or []) if isinstance(i, dict)]
        if not instruction and not edit_issues:
            continue
        payload: dict[str, Any] = {
            "frame": frame,
            "durationFrames": duration,
            "instruction": instruction,
            "actors": copy.deepcopy(scene.get("actors") or []),
            "vfxItems": copy.deepcopy(scene.get("items") or []),
            "audioClips": copy.deepcopy(scene.get("audioClips") or []),
        }
        if edit_issues:
            payload["issues"] = edit_issues
        for key in ("selectedItemId", "selectedActorId", "selectedAudioId"):
            if edit.get(key):
                payload[key] = edit[key]

        def ask(payload: dict[str, Any] = payload) -> dict[str, Any]:
            try:
                return {"edited": scene_director.ai_edit_scene_frame(ctx.store, payload)}
            except Problem as exc:
                if exc.status != 422:
                    raise
                return {"error": str(exc)}

        # Remember the answer so a restart does not ask again. A rollback resets the rework count, so the key also
        # carries the whole request: another instruction or scene is another edit.
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        key = f"scene-edit:{state.get('reworkCount') or 0}:{index}:{frame_id}:{digest}"

        def guarded(ask: Any = ask, key: str = key) -> dict[str, Any]:
            try:
                return ask()
            except Exception:
                # A failed edit changed nothing and may run again.
                ctx.records.once_clear(ctx.run_id, key)
                raise

        answer = ctx.once(key, guarded)
        edited = answer.get("edited")
        if edited is None:
            reason = answer["error"]
            logger.warning("ai_edit_scene_frame rejected frame %s (%s): %s", frame, instruction or edit_issues, reason)
            ctx.tool("ai_edit_scene_frame", reason, ok=False)
            results.append({
                "frameId": frame_id,
                "frame": frame,
                "instruction": instruction,
                "ok": False,
                "error": reason,
            })
            continue

        _apply_edit_patches(scene, edited)
        any_changed = True
        ctx.tool("ai_edit_scene_frame", str(edited.get("summary") or instruction or frame_id), ok=True)
        results.append({
            "frameId": frame_id,
            "frame": frame,
            "instruction": instruction,
            "ok": True,
            "summary": str(edited.get("summary") or ""),
            "vfxPatches": list(edited.get("vfxPatches") or []),
            "actorPatches": list(edited.get("actorPatches") or []),
            "audioPatches": list(edited.get("audioPatches") or []),
            "audioToAdd": list(edited.get("audioToAdd") or []),
            "audioCues": list(edited.get("audioCues") or []),
        })

    scene_path = state.get("scenePath")
    if any_changed:
        scene_name = str(state.get("sceneName") or scene.get("name") or tr("新建场景")).strip()[:80]
        scenes.save_scene(
            ctx.store,
            name=scene_name,
            scene=scene,
            scene_id=state.get("sceneId"),
            description=str(state.get("description") or ""),
        )
        scene_path = str(_write_scene_snapshot(ctx.new_dir(), scene))

    counts = _scene_counts(scene)
    applied = sum(1 for r in results if r.get("ok"))
    failed = sum(1 for r in results if not r.get("ok"))
    ctx.log(f"edit_frames: applied={applied} failed={failed}")
    return {
        "scene": scene,
        "scenePath": scene_path,
        "counts": counts,
        "pendingEdits": [],
        "editResults": results,
        "history": [{"node": "edit_frames", "applied": applied, "failed": failed}],
    }


# ---------------------------------------------------------------------------
# Node 4: export — export engine scene bundle via `scene_director.export_scene_bundle`
# ---------------------------------------------------------------------------

def export(state: State) -> dict[str, Any]:
    """Export the finalized scene into an engine bundle using `scene_director.export_scene_bundle`."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    out_dir = ctx.new_dir()
    target = str(state.get("target") or "unity").strip().lower()
    scene_id = state.get("sceneId")
    scene_name = str(state.get("sceneName") or state.get("name") or "Scene")

    if scene_id:
        saved = scenes.get_scene(ctx.store, str(scene_id), reveal=True)
        scene_data = copy.deepcopy(saved["scene"])
        scene_name = saved["name"]
    else:
        scene_data = copy.deepcopy(state.get("scene") or {})

    items = scene_data.get("items") if isinstance(scene_data.get("items"), list) else []
    payload: dict[str, Any] = {
        **scene_data,
        "sceneName": scene_name,
        "name": scene_name,
        "target": target,
        # Unavailable cloud VFX stay in the saved scene but cannot be baked into the bundle.
        "items": [i for i in items if isinstance(i, dict) and not i.get("unavailable")],
    }
    if state.get("expectedCredits") is not None:
        payload["expectedCredits"] = state["expectedCredits"]

    bundle = scene_director.export_scene_bundle(ctx.store, payload)
    ctx.tool("scene_director.export_scene_bundle", f"target={target} dir={bundle['bundleDir']}", ok=True)

    summary_path = out_dir / "export_summary.json"
    summary_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = False if state.get("passed") is False else True
    ctx.log(f"export: target={target} bundleDir={bundle['bundleDir']} passed={passed}")
    return {
        "bundle": {**bundle, "summaryPath": str(summary_path)},
        "passed": passed,
        "history": [{"node": "export", "target": target, "bundleDir": bundle["bundleDir"], "passed": passed}],
    }


def review_export(state: State) -> InterruptRequest:
    bundle = state.get("bundle") or {}
    counts = bundle.get("counts") or state.get("counts") or {}
    return {
        "kind": "form_confirm",
        "title": tr("确认导出场景包"),
        "summary": tr(
            "已导出 {target} 场景包（{models} 模型 / {vfx} 特效 / {audio} 音频）。",
            target=str(bundle.get("target") or state.get("target") or "unity"),
            models=counts.get("models", 0),
            vfx=counts.get("vfx", 0),
            audio=counts.get("audio", 0),
        ),
        "items": [],
        "assetId": None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("完成"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"sceneId": state.get("sceneId"), "bundle": bundle},
    }


def judge_export(state: State) -> ResumeDecision:
    return {"action": "approve"}
