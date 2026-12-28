"""One verified stream for motion review, frame notes and side by side playback."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from ... import designing
from ...i18n import tr
from ...motion_design import look, make, measure, skin
from ...motion_design.rig import FPS, frame_index
from ...store import Problem, file_digest, inspect_glb_bytes_meta
from .. import media_review, procs


def _verified(path, digest):
    if not path.is_file() or file_digest(path) != digest:
        raise Problem(422, tr("审片文件已变更，请重新渲染"), code="WORKFLOW_RENDER_FAILED")
    return path


def _files(ctx, folder, path, count, shown, version):
    """clip.src is always the original-speed WebM. Only reviewPath may be slowed for an AI reader."""
    screen = folder / "movement.webm"
    files = {path, screen, Path(shown["filmPath"]), Path(shown["sheetPath"]), *(Path(row["path"]) for row in shown["moments"])}
    hashes = {str(p): file_digest(p) for p in files}
    return {**shown, "folder": folder.relative_to(ctx.run_dir).as_posix(), "reviewPath": str(path), "screenSha256": hashes[str(screen)],
            "files": hashes, "clip": {"src": screen.relative_to(ctx.run_dir).as_posix(), "count": count, "fps": FPS, "version": version}}


def _kept(ctx, key, render):
    shown = ctx.kept(key, render)
    for path, digest in shown["files"].items():
        _verified(Path(path), digest)
    return shown


def _measurements(design, solved, jobs, views=None):
    if views is None:
        facts = measure.continuity(design, jobs, solved.times, measure.joint_tracks(solved.motion), shift=solved.shift)
    else:
        facts = views.measurements(design, solved, jobs)
    return [one.out() for one in facts]


def original(ctx, ident, design, solved_or_motion, *, jobs=()):
    """When editing an animated character, version one is its existing surface and animation, including baked keys."""
    data = ctx.store.read_asset_bytes(ident, purpose="internal")
    if not inspect_glb_bytes_meta(data)["mesh_count"]:
        shown = make.pictures(design, solved_or_motion, ctx.new_dir(), "given")
        if design:
            shown.update(surface=False, measurements=_measurements(design, solved_or_motion, jobs))
        return shown

    @procs.span("render")
    def render():
        ctx.log(tr("正在生成修改前角色的对照视频"))
        folder = ctx.new_dir()
        views = skin.Views(data, store=ctx.store, asset_id=ident)
        review = media_review.Review(ctx, media_review.VIDEO, False, "", "", False)
        path, count, shown = skin.gallery(folder, review, views, design, solved_or_motion, original=True)
        if design:
            shown["measurements"] = _measurements(design, solved_or_motion, jobs, views)
        return {**_files(ctx, folder, path, count, shown, 1), "surface": True}

    return _kept(ctx, f"motion:original:{ident}:{FPS}", render)


def record(ctx, state, review, solved, candidate):
    """Retain only rendered files and a digest of the motion, never the unapproved character file."""
    surface = bool(candidate and inspect_glb_bytes_meta(candidate.data)["mesh_count"])
    reviewed = candidate.sha256 if candidate else None
    version = (_clip(state.get("preview")) or _clip(state.get("given")) or {}).get("version", 0) + 1
    jobs = (state.get("sections") or {}).get("jobs", [])

    @procs.span("render")
    def render():
        folder = ctx.new_dir()
        views = None
        if surface:
            ctx.log(tr("正在逐帧检查目标角色变形后的正面和侧面"))
            views = skin.Views(candidate.data, store=ctx.store, asset_id=state["modelId"])
            path, count, shown = skin.gallery(folder, review, views, state["design"], solved)
        else:
            shown = make.pictures(state["design"], solved, folder, "motion")
            count = solved.motion.frames
            sequence = look.sequence(solved.motion, range(count), rods=look.lines(state["design"], solved))
            path = review.movie(folder / "movement.mp4", sequence, count, FPS, screen=folder / "movement.webm")
        return {**_files(ctx, folder, path, count, shown, version), "surface": surface, "crossings": bool(views and views.crossed), "reviewed": reviewed,
                "measurements": _measurements(state["design"], solved, jobs, views)}

    # Include the design itself. Equal bytes can have different beats and contact schedules.
    key = json.dumps([state["design"], jobs, reviewed, version, FPS, review.slower, bool(review.skipped)], sort_keys=True).encode()
    return _kept(ctx, "motion:screen:" + hashlib.sha256(key).hexdigest(), render)


def _clip(shown):
    return (shown or {}).get("clip")


def _targets(state):
    jobs = (state.get("sections") or {}).get("jobs", [])
    return {job["id"]: tr("{from_}–{to} 秒 · {goal}", from_=f"{job['from']:g}", to=f"{job['to']:g}", goal=job["goal"]) for job in jobs}


def question(state):
    shown = state["preview"]
    clip = _clip(shown)
    if not clip:
        return {}
    targets = [{"id": key, "label": label} for key, label in _targets(state).items()]
    return {"clip": clip, "previousClip": state.get("previousClip"), "frameNotes": shown.get("frameNotes", []),
            "assessment": media_review.assessment(shown),
            **({"frameTargets": targets, "frameTargetOptional": True} if targets else {}),
            "frames": sorted({min(clip["count"] - 1, frame_index(row["seconds"])) for row in shown["moments"]})}


def screening(state):
    shown = state.get("preview")
    if not _clip(shown):
        return None
    subject = tr("目标角色") if shown["surface"] else tr("标准骨架")
    return media_review.screening(shown, question(state), subject)


def notes(decision, state):
    clip = _clip(state["preview"])
    return media_review.frame_notes(decision, clip["count"] if clip else None, _targets(state) or None, optional_target=True)


def change(rows, words):
    return "\n".join(filter(None, [words, *(f"Frame {r['frame']} at {r['frame'] / FPS:.3f} s"
                                          + (f" (section {r['target']})" if "target" in r else "") + f": {r['note']}" for r in rows)]))


def verify(ctx, shown):
    if clip := _clip(shown):
        return _verified(ctx.run_dir / clip["src"], shown["screenSha256"])
    return None


def details(ctx, state):
    """Notes and reviewer corrections refer to the exact original-rate pictures of that version."""
    shown = state.get("preview") or {}
    clip = _clip(shown)
    if not clip:
        return []
    wanted = {row["frame"] for row in state.get("frameNotes") or []}
    check = shown["mediaReview"]
    intervals = [(one["from"], one["to"]) for one in shown.get("issues", ())] if shown.get("surface") else []
    if check["decision"] == "revise":
        intervals.append((check["start"], check["end"]))
    for start, end in intervals:
        wanted.update(min(clip["count"] - 1, max(0, frame_index(at))) for at in (start, (start + end) / 2, end))
    return frames(ctx, shown, wanted)


def frames(ctx, shown, wanted):
    if not wanted:
        return []
    from ...vfx import film

    pictures = film.picked(verify(ctx, shown), wanted)
    if set(pictures) != wanted:
        raise Problem(422, tr("无法完整读取批注对应的画面，请重新渲染"), code="WORKFLOW_RENDER_FAILED")
    out = []
    for frame, image in pictures.items():
        file = io.BytesIO()
        image.save(file, "PNG")
        out.append(designing.Picture(f"CURRENT {'TARGET ' if shown['surface'] else ''}video frame {frame} at {frame / FPS:.3f} s",
                                     file.getvalue(), "current"))
    return out
