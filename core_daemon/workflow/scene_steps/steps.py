"""Nodes, reviews, pure judges, apply handlers, and routers for the Scene Director workflow.

Wraps the existing scene pipeline (`scene_compose.compose_scene`, `scenes.save_scene` / `get_scene`,
`scene_director.ai_edit_scene_frame`, `scene_director.export_scene_bundle`) plus existing checks and
keyframes drawn by the workshop's own player (`vfx.stage`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import operator
import re
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from ... import scene_compose, scene_director, scenes, sfx_engine
from ...i18n import tr
from ...store import Problem, inspect_glb_bytes_meta
from ...vfx import api as vfx_api, item as vfx_item, stage
from ...vfx.compile import compile_design
from .. import gates
from ..types import InterruptItem, InterruptRequest, ResumeDecision, State

logger = logging.getLogger(__name__)

VALID_TARGETS: tuple[str, ...] = ("unity", "godot", "unreal", "blender")
DEFAULT_MAX_REWORK = 2
FRAME_SIZE = (640, 360)
MAX_AUTO_SAMPLE_FRAMES = 6


class SceneState(TypedDict, total=False):
    # Normalized input from `prepare`
    sourceMode: Literal["existing", "raw", "compose"]
    name: str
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
    leaveOut: list[str]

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
        graph = item.get("vfx")
        if graph is not None:
            design = vfx_api.checked(graph)["design"]
            for marker in design["markers"]:
                after = round(vfx_item.marker_frame(design, marker) * int(scene.get("fps") or 30) / 30)
                events.add(max(0, min(last, start + after)))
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


# ---------------------------------------------------------------------------
# Node 1: compose — arrange/compose and save scene
# ---------------------------------------------------------------------------

def compose(state: State) -> dict[str, Any]:
    """Build or persist the unified scene via `scene_compose.compose_scene` or `scenes.save_scene`."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    out_dir = ctx.new_dir()
    mode = state.get("sourceMode") or "compose"
    name = str(state.get("name") or tr("新建场景")).strip()[:80] or tr("新建场景")
    description = str(state.get("description") or "")
    compose_warnings: list[str] = []
    effect_notes: list[dict[str, Any]] = []
    scene_path: str | None = None

    if mode == "existing":
        scene_id = str(state.get("sceneId") or "").strip()
        saved = scenes.get_scene(ctx.store, scene_id, reveal=True)
        scene_data = copy.deepcopy(saved["scene"])
        final_name = str(state.get("name") or saved["name"]).strip()[:80] or saved["name"]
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
        # The effects that an earlier try of this very step paid for. After a rollback it is another one: that asks for new effects.
        paid = "compose-items:" + gates.task_id()
        if made := ctx.records.once_get(ctx.run_id, paid):
            params["items"] = made["value"]
        composed = scene_compose.compose_scene(
            ctx.store,
            params,
            name=name,
            asset_id=state.get("assetId"),
            audio_id=state.get("audioId"),
            keep=lambda items: ctx.records.once_done(ctx.run_id, paid, items),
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
            name=state.get("name") or "",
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
    list[tuple[dict[str, Any], bytes]],
    list[tuple[dict[str, Any], bytes]],
]:
    """What would stop the export or is worth knowing, and the actors and effects to draw with their data."""
    issues: list[dict[str, Any]] = []
    warnings: list[str] = []
    drawn_actors: list[tuple[dict[str, Any], bytes]] = []
    drawn_effects: list[tuple[dict[str, Any], bytes]] = []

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
        drawn_actors.append((actor, raw_bytes))

    # Audio WAV checks (matching `scene_director._assemble`).
    valid_audio_count = 0
    for clip in audio_clips:
        start_f = int(clip.get("startFrame") or 0)
        cid = str(clip.get("audioId") or "").strip()
        try:
            wav = sfx_engine.get_audio_file(store, cid)
            with wav.open("rb") as handle:
                header = handle.read(12)
            if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or wav.stat().st_size <= 44:
                raise Problem(422, tr("音频「{id}」不是可用的 WAV 文件。", id=clip["id"]))
            valid_audio_count += 1
        except Problem as exc:
            add_issue("AUDIO_INVALID", str(exc), frame=start_f, target_id=clip["id"], kind="audio")

    drawable_vfx_count = 0
    for item in items:
        start_f = int(item.get("startFrame") or 0)
        try:
            scene_director.check_binding(item, valid_actor_ids)
            effect = vfx_item.source(scenes.bake_item(item), item["id"])
            loose = scene_director.check_point_bindings(item, effect["graph"], valid_actor_ids)
        except Problem as exc:
            add_issue("VFX_CHECK_FAILED", str(exc), frame=start_f, target_id=item["id"], kind="vfx")
            continue
        drawable_vfx_count += 1
        if loose:
            warnings.append(scene_director.loose_points(effect["name"], loose))
        compiled = compile_design(effect["graph"], color=effect["color"])
        warnings.extend(f"{effect['name']}：{note}" for note in compiled.header["notes"])
        if item.get("visible", True) and float(item.get("intensity", 1.0)) > 0:
            drawn_effects.append((item, compiled.pack()))

    if not valid_actor_ids and drawable_vfx_count == 0 and valid_audio_count == 0:
        add_issue("SCENE_EMPTY", tr("场景没有可导出的模型、特效或音频。请先添加素材。"), kind="scene")

    return issues, warnings, drawn_actors, drawn_effects


def _render_keyframes(ctx: Any, scene: dict[str, Any], frames: list[int], actors, effects) -> dict[int, bytes]:
    """The scene through its own camera. Effects and the page count 30 frames a second, the scene its own."""
    clock = 30 / int(scene.get("fps") or 30)
    camera = scene_director._camera(scene)
    order = [actor["id"] for actor, _ in actors]

    def place(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "position": tuple(float(row.get(axis, 0)) for axis in ("x", "y", "z")),
            "rotation": float(row.get("rotation", 0)),
            "scale": float(row.get("scale", 1)),
            "startFrame": row["startFrame"] * clock,
        }

    def hold(row: dict[str, Any]) -> dict[str, Any] | None:
        binding = row.get("socketBinding")
        if not binding:
            return None
        return {"actor": order.index(binding["actorId"]), "bone": "" if binding["boneName"] == "Root" else binding["boneName"],
                "releaseFrame": row["startFrame"] * clock if binding["mode"] == "detach_at_start" else None}

    def outside(row: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"point": b["point"], "actor": order.index(b["actorId"]), "bone": "" if b["boneName"] == "Root" else b["boneName"],
                 "offset": b.get("offset") or [0, 0, 0]} for b in row.get("pointBindings") or []]

    with stage.stage(
        actors=[stage.Actor(data, **place(row), clip=int(row.get("clipIndex") or 0), speed=float(row.get("speed", 1)),
                            loop=bool(row.get("loop", True)),
                            visible=bool(row.get("visible", True))) for row, data in actors],
        effects=[stage.Effect(data, **place(row), intensity=float(row.get("intensity", 1)), hold=hold(row), points=outside(row))
                 for row, data in effects],
        eye=camera["position"], target=camera["target"], fov=camera["fov"], daylight=0.5, check_cancelled=ctx.check_cancelled,
    ) as capture:
        return {frame: capture(frame * clock, *FRAME_SIZE) for frame in frames}


def sample(state: State) -> dict[str, Any]:
    """Sample key frames from the current scene, render PNGs, and collect existing check reports."""
    ctx: Any = gates.context()
    ctx.check_cancelled()
    whole = copy.deepcopy(state.get("scene") or {})
    opened: list[str] = []
    if "effects" in scene_director.without(whole, state["target"]):
        scene = {**whole, "items": []}  # the pictures show what the package will hold
    else:
        # Nobody can put this right by changing the scene, so it is no finding of the check: the step stops, and running
        # it again asks for the effects again.
        opened = scenes.open_effects(whole.get("items") or [])
        scene = whole
    out_dir = ctx.new_dir()
    frame_numbers = choose_sample_frames(scene, state.get("sampleFrames"))
    issues, warnings, drawn_actors, drawn_effects = _run_existing_checks(ctx.store, scene, frame_numbers)
    pictures = _render_keyframes(ctx, scene, frame_numbers, drawn_actors, drawn_effects)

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
        png_path.write_bytes(pictures[frame])
        active_actors = [
            str(a.get("id") or f"actor_{idx + 1}")
            for idx, a in enumerate(actors)
            if isinstance(a, dict) and a.get("visible", True) and int(a.get("startFrame") or 0) <= frame
        ]
        active_vfx = [
            str(item.get("id") or f"vfx_{idx + 1}")
            for idx, item in enumerate(items)
            if isinstance(item, dict) and item.get("visible", True) and int(item.get("startFrame") or 0) <= frame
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
        "warnings": [*opened, *warnings],
    }
    ctx.log(f"sample: rendered {len(sampled)} frames, passed={frame_checks['passed']}, issues={len(issues)}")
    return {
        "scene": whole,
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
            if key != "id":
                target[key] = value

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


def _ask_edit(ctx: Any, request: str, payload: dict[str, Any]) -> dict[str, Any]:
    """The edit that a note asks for, or why it was refused. `request` names it: a rollback resets the rework count, so it
    carries the whole payload too, and another instruction or scene is another edit."""
    done = ctx.records.once_get(ctx.run_id, f"scene-edit:{request}")
    if done:
        return done["value"]

    def plan(ask: Any) -> Any:
        key = f"scene-plan:{request}"

        def guarded() -> Any:
            try:
                return ask()
            except Exception:
                ctx.records.once_clear(ctx.run_id, key)  # there is no answer to keep, so it may be asked for again
                raise

        while True:
            try:
                return ctx.once(key, guarded)
            except gates.Unsure:  # the app ended while the model was planning
                answer = gates.ask_person({
                    "kind": "form_confirm", "title": tr("上次修改场景中断"), "personOnly": True, "items": [], "assetId": None,
                    "summary": tr("请模型规划这处修改的请求上次发出后没有收到结果，可能已经计费。重新规划会再次计费。"),
                    "options": [{"action": "approve", "label": tr("重新规划"), "style": "primary"},
                                {"action": "abort", "label": tr("停止"), "style": "danger"}],
                })
                # LangGraph gives this step its earlier answers again. Each allows one more request.
                used = f"plan-again:{answer['interruptId']}"
                if not ctx.marked(used):
                    ctx.mark(used)
                    ctx.records.once_clear(ctx.run_id, key)

    try:
        answer = {"edited": scene_director.ai_edit_scene_frame(ctx.store, payload, once=plan)}
    except Problem as exc:
        if exc.status != 422:
            raise
        answer = {"error": str(exc)}
    ctx.records.once_done(ctx.run_id, f"scene-edit:{request}", answer)
    return answer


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
            "items": copy.deepcopy(scene.get("items") or []),
            "audioClips": copy.deepcopy(scene.get("audioClips") or []),
        }
        if edit_issues:
            payload["issues"] = edit_issues
        for key in ("selectedItemId", "selectedActorId", "selectedAudioId"):
            if edit.get(key):
                payload[key] = edit[key]

        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        answer = _ask_edit(ctx, f"{state.get('reworkCount') or 0}:{index}:{frame_id}:{digest}", payload)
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
        scene_name = str(state.get("name") or scene.get("name") or tr("新建场景")).strip()[:80]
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
    scene_name = state.get("name")

    if scene_id:
        saved = scenes.get_scene(ctx.store, str(scene_id), reveal=True)
        scene_data = copy.deepcopy(saved["scene"])
        scene_name = saved["name"]
    else:
        scene_data = copy.deepcopy(state.get("scene") or {})

    leave_out = list(state.get("leaveOut") or [])
    missing = scene_director.without(scene_data, target)
    asked = f"export-without:{gates.task_id()}"
    if ctx.marked(asked) or not set(missing) <= set(leave_out):
        # The start asked about the scene as it was. An edit of a frame can have added a sound that nothing here can make.
        ctx.mark(asked)  # its answer is read even when nothing is missing any more by then
        try:
            gates.ask_person({
                "kind": "form_confirm", "title": tr("有些内容放不进场景包"), "personOnly": True, "items": [], "assetId": None,
                "summary": " ".join(scene_director.without_text(missing, target)),
                "options": [{"action": "approve", "label": tr("不带这些，照样导出"), "style": "primary"},
                            {"action": "abort", "label": tr("停止"), "style": "danger"}],
            })
        except gates.Aborted:
            ctx.records.once_clear(ctx.run_id, asked)  # taken up again, the step looks anew at what is missing
            raise
        leave_out = list(missing)
    payload: dict[str, Any] = {**scene_data, "name": scene_name, "target": target, "leaveOut": leave_out}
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
