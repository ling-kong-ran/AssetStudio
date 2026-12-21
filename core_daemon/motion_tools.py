"""Production-grade 3D motion QA tooling backed by headless Blender + OpenCV.

Provides:
  - ``render_motion_audit``: Render VFX-free close-up Front-3/4 & Side-Profile contact sheets
    plus an optional 30 FPS side-by-side MP4 preview video.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from .i18n import tr
from .store import Problem, Store


_BLENDER_AUDIT_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
out_dir = Path(cfg["outDir"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"])

scene.render.engine = "BLENDER_WORKBENCH"
res_w = int(cfg.get("frameWidth", 400))
res_h = int(cfg.get("frameHeight", 400))
scene.render.resolution_x = res_w
scene.render.resolution_y = res_h
scene.render.image_settings.file_format = "PNG"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "TEXTURE"
scene.world = bpy.data.worlds.new("AuditWorld")
scene.world.color = (0.10, 0.11, 0.14)

start_f, end_f = 0, 60
actions = list(bpy.data.actions)
if actions:
    fr = actions[0].frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f + 1, int(round(fr[1])))
scene.frame_set(start_f)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
body_meshes = [o for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)] or meshes
pts = []
deps = bpy.context.evaluated_depsgraph_get()
for obj in body_meshes:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    mw = ev.matrix_world
    for v in me.vertices:
        pts.append(mw @ v.co)
    ev.to_mesh_clear()

if pts:
    min_x = min(p.x for p in pts); max_x = max(p.x for p in pts)
    min_y = min(p.y for p in pts); max_y = max(p.y for p in pts)
    min_z = min(p.z for p in pts); max_z = max(p.z for p in pts)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = min_z + 0.54 * (max_z - min_z)
    h = max(0.2, max_z - min_z)
else:
    cx, cy, cz, min_z, h = 0.0, 0.0, 0.9, 0.0, 1.8

bpy.ops.mesh.primitive_plane_add(size=h * 3.5, location=(cx, cy, min_z - 0.002))
floor = bpy.context.active_object
floor_mat = bpy.data.materials.new("AuditFloor")
floor_mat.diffuse_color = (0.18, 0.21, 0.26, 1.0)
floor.data.materials.append(floor_mat)

cam_data = bpy.data.cameras.new("AuditCam")
cam = bpy.data.objects.new("AuditCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

dist = h * 2.15
target = Vector((cx, cy, cz))

def aim_cam(loc: Vector):
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()

num_sheet = max(4, min(16, int(cfg.get("numFrames", 12))))
sheet_frames = [
    int(round(start_f + (end_f - start_f) * i / max(1, num_sheet - 1)))
    for i in range(num_sheet)
]
for i, f in enumerate(sheet_frames):
    scene.frame_set(f)
    aim_cam(Vector((cx + dist * 0.38, cy - dist * 0.92, min_z + h * 0.68)))
    scene.render.filepath = str(out_dir / f"front_{i:02d}_f{f:03d}.png")
    bpy.ops.render.render(write_still=True)

    aim_cam(Vector((cx + dist * 0.98, cy - dist * 0.14, min_z + h * 0.62)))
    scene.render.filepath = str(out_dir / f"side_{i:02d}_f{f:03d}.png")
    bpy.ops.render.render(write_still=True)

video_frames = []
if cfg.get("makeMp4", True):
    total_span = max(1, end_f - start_f)
    stride = max(1, math.ceil(total_span / 90))
    for f in range(start_f, end_f + 1, stride):
        scene.frame_set(f)
        aim_cam(Vector((cx + dist * 0.36, cy - dist * 0.93, min_z + h * 0.68)))
        pf = out_dir / f"vid_front_{f:04d}.png"
        scene.render.filepath = str(pf)
        bpy.ops.render.render(write_still=True)

        aim_cam(Vector((cx + dist * 0.98, cy - dist * 0.14, min_z + h * 0.62)))
        ps = out_dir / f"vid_side_{f:04d}.png"
        scene.render.filepath = str(ps)
        bpy.ops.render.render(write_still=True)
        video_frames.append([f, str(pf), str(ps)])

# Optional 4-frame evenly spaced hand close-up tiles using the explicit hand bone from rig map
hand_frames = []
hand_bone_name = cfg.get("handBoneName")
if cfg.get("includeHandCloseup", True) and hand_bone_name:
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if arms and hand_bone_name in arms[0].pose.bones:
        arm = arms[0]
        hand_pb = arm.pose.bones[hand_bone_name]
        cam_data.lens = 75
        span = max(1, end_f - start_f)
        fractions = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
        offsets = (
            Vector((-0.28 * h, -0.34 * h, 0.05 * h)),
            Vector((0.24 * h, -0.32 * h, 0.06 * h)),
            Vector((-0.30 * h, -0.32 * h, 0.06 * h)),
            Vector((-0.30 * h, -0.32 * h, 0.05 * h)),
        )
        for h_idx, (frac, hoff) in enumerate(zip(fractions, offsets)):
            hf = start_f + int(round(span * frac))
            hlbl = f"F{hf:03d} ({int(round(frac * 100))}%)"
            scene.frame_set(hf)
            hc = arm.matrix_world @ ((hand_pb.head + hand_pb.tail) * 0.5)
            ht = hc + Vector((0.0, -0.02 * h, -0.02 * h))
            cam.location = ht + hoff
            cam.rotation_euler = (ht - cam.location).to_track_quat("-Z", "Y").to_euler()
            hp = out_dir / f"hand_{h_idx:02d}.png"
            scene.render.filepath = str(hp)
            bpy.ops.render.render(write_still=True)
            hand_frames.append([hlbl, str(hp)])

meta = {
    "ok": True,
    "startFrame": start_f,
    "endFrame": end_f,
    "sheetFrames": sheet_frames,
    "videoFrames": video_frames,
    "handFrames": hand_frames,
    "charHeight": round(h, 3),
}
(out_dir / "audit_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("AUDIT_RENDER_OK", flush=True)
"""


def _find_blender_exe(store: Any = None) -> str:
    from . import production

    try:
        return str(production.find_blender_executable(store))
    except Exception as exc:
        raise RuntimeError(str(exc) or tr("未检测到本地 Blender，请在顶部「运行环境」中下载或定位 blender.exe")) from exc


def _stitch_contact_sheet(frame_paths: Sequence[Path], labels: Sequence[str], out_path: Path, cols: int = 4) -> Path:
    if not frame_paths:
        raise ValueError(tr("没有可拼接的审片帧"))
    sample = Image.open(frame_paths[0]).convert("RGB")
    fw, fh = sample.size
    rows = max(1, (len(frame_paths) + cols - 1) // cols)
    sheet = Image.new("RGB", (fw * cols, fh * rows), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (fp, lbl) in enumerate(zip(frame_paths, labels)):
        im = Image.open(fp).convert("RGB")
        x = (idx % cols) * fw
        y = (idx // cols) * fh
        sheet.paste(im, (x, y))
        draw.rectangle([x + 6, y + 6, x + 132, y + 30], fill=(12, 14, 20))
        draw.text((x + 12, y + 12), lbl, fill=(255, 225, 130))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def resolve_audit_glb_with_rig(
    store: Store,
    asset_id: str,
    tmp_dir: Path,
    *,
    mannequin: str | None = None,
) -> tuple[Path, str | None, str | None]:
    """Return `(glb_path, effective_asset_id, effective_skeleton_standard)` for auditing.

    Pure-skeleton clips require an explicit `mannequin` (`'female'` or `'male'`) and retarget
    without guessing hand poses; any retarget failure propagates as an error.
    """
    from . import motion_edit, production

    if store.is_protected(asset_id):
        glb_path = tmp_dir / f"audit_src_{asset_id[:20]}.glb"
        glb_path.write_bytes(store.read_asset_bytes(asset_id, purpose="internal"))
        if os.name != "nt":
            os.chmod(glb_path, 0o600)
    else:
        glb_path = store.asset_path(asset_id)

    meta = store.asset(asset_id)
    is_motion_clip = str(meta.get("category") or "").lower() == "motion_clip"
    doc = motion_edit._load_glb(glb_path)
    has_meshes = bool(doc.gltf.get("meshes"))
    if is_motion_clip or not has_meshes:
        if not mannequin:
            raise Problem(
                422,
                tr("该资产不含可见网格，审片需要显式指定 mannequin（female 或 male）"),
                code="MANNEQUIN_REQUIRED",
                extra={"assetId": asset_id, "allowed": ["female", "male"]},
            )
        mannequin_path = production.find_mannequin_glb(mannequin)
        retargeted = motion_edit.retarget_motion(
            glb_path,
            mannequin_path,
            align_rest_pose=True,
            ground_feet=True,
            loop_blend_frames=0,
            left_hand_pose=None,
            right_hand_pose=None,
            anti_clip=True,
            store=store,
            source_asset_id=asset_id,
            target_skeleton_standard="assetstudio_mannequin",
        )
        out_path = tmp_dir / "audit_mannequin.glb"
        out_path.write_bytes(retargeted)
        return out_path, None, "assetstudio_mannequin"
    return glb_path, asset_id, meta.get("skeletonStandard")


def resolve_audit_glb(store: Store, asset_id: str, tmp_dir: Path, *, mannequin: str | None = None) -> Path:
    glb_path, _, _ = resolve_audit_glb_with_rig(store, asset_id, tmp_dir, mannequin=mannequin)
    return glb_path


def render_motion_audit(
    store: Store,
    asset_id: str,
    *,
    num_frames: int = 12,
    make_mp4: bool = True,
    include_hand_closeup: bool = True,
    run_linter: bool = False,
    fps: int = 30,
    mannequin: str | None = None,
) -> dict[str, Any]:
    """Render close-up Front-3/4 + Side-Profile + optional hand-closeup sheets, MP4 video, and optional Rig Linter."""
    from . import motion_edit

    blender = _find_blender_exe(store)
    audit_root = store.root / "motion_audits" / f"{asset_id[:16]}-{uuid.uuid4().hex[:6]}"
    audit_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="as_audit_", dir=store.stage) as tmp_str:
        tmp = Path(tmp_str)
        glb_path, eff_asset_id, eff_standard = resolve_audit_glb_with_rig(
            store, asset_id, tmp, mannequin=mannequin
        )
        hand_bone_name: str | None = None
        if include_hand_closeup:
            doc = motion_edit._load_glb(glb_path)
            nodes = doc.gltf.get("nodes", [])
            resolved = motion_edit.resolve_rig_map(
                doc.gltf,
                store=store,
                asset_id=eff_asset_id,
                skeleton_standard=eff_standard,
                allow_empty=True,
            )
            h_idx = resolved.slot_map.get("right_hand")
            if h_idx is None:
                h_idx = resolved.slot_map.get("left_hand")
            if h_idx is not None and 0 <= h_idx < len(nodes):
                nm = nodes[h_idx].get("name")
                hand_bone_name = str(nm) if isinstance(nm, str) and nm else None

        script_path = tmp / "audit.py"
        cfg_path = tmp / "cfg.json"
        frames_dir = tmp / "frames"
        script_path.write_text(_BLENDER_AUDIT_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "glbPath": str(glb_path),
                    "outDir": str(frames_dir),
                    "numFrames": max(4, min(16, int(num_frames))),
                    "makeMp4": bool(make_mp4),
                    "includeHandCloseup": bool(include_hand_closeup),
                    "handBoneName": hand_bone_name,
                    "fps": int(fps),
                    "frameWidth": 400,
                    "frameHeight": 400,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        meta_path = frames_dir / "audit_meta.json"
        if proc.returncode != 0 or not meta_path.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(tr("动作近景审片渲染失败: {tail}", tail=tail))

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sheet_frames: list[int] = meta.get("sheetFrames", [])
        front_files = [frames_dir / f"front_{i:02d}_f{f:03d}.png" for i, f in enumerate(sheet_frames)]
        side_files = [frames_dir / f"side_{i:02d}_f{f:03d}.png" for i, f in enumerate(sheet_frames)]

        front_sheet = _stitch_contact_sheet(
            front_files, [f"FRONT F{f:03d}" for f in sheet_frames], audit_root / "front34_sheet.png"
        )
        side_sheet = _stitch_contact_sheet(
            side_files, [f"SIDE  F{f:03d}" for f in sheet_frames], audit_root / "side_sheet.png"
        )

        hand_sheet: Path | None = None
        hand_entries = meta.get("handFrames") or []
        if hand_entries:
            hand_sheet = _stitch_contact_sheet(
                [Path(p) for _, p in hand_entries],
                [str(lbl) for lbl, _ in hand_entries],
                audit_root / "hand_closeup_sheet.png",
                cols=2,
            )

        mp4_path: Path | None = None
        video_error: str | None = None
        warnings: list[str] = []
        vid_entries = meta.get("videoFrames", [])
        if make_mp4 and vid_entries:
            try:
                import cv2
                import numpy as np

                mp4_out = audit_root / "motion_audit.mp4"
                writer = cv2.VideoWriter(
                    str(mp4_out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(max(10, min(60, fps))),
                    (800, 400),
                )
                try:
                    for fnum, pf, ps in vid_entries:
                        im_f = Image.open(pf).convert("RGB")
                        im_s = Image.open(ps).convert("RGB")
                        combo = Image.new("RGB", (800, 400), (18, 20, 26))
                        combo.paste(im_f, (0, 0))
                        combo.paste(im_s, (400, 0))
                        draw = ImageDraw.Draw(combo)
                        draw.rectangle([8, 8, 170, 32], fill=(10, 12, 18))
                        draw.text((14, 14), f"FRONT 3/4   F{int(fnum):03d}", fill=(255, 225, 130))
                        draw.rectangle([408, 8, 570, 32], fill=(10, 12, 18))
                        draw.text((414, 14), f"SIDE VIEW   F{int(fnum):03d}", fill=(130, 220, 255))
                        bgr = cv2.cvtColor(np.asarray(combo), cv2.COLOR_RGB2BGR)
                        writer.write(bgr)
                finally:
                    writer.release()
                if mp4_out.is_file() and mp4_out.stat().st_size > 1024:
                    mp4_path = mp4_out
                else:
                    video_error = "MP4 encoder produced an empty file"
                    warnings.append(f"Audit MP4 unavailable: {video_error}")
            except Exception as exc:
                # Optional MP4 encoding failure is recorded in the audit result so contact sheets remain usable.
                mp4_path = None
                video_error = f"{type(exc).__name__}: {exc}"
                warnings.append(f"Audit MP4 unavailable: {video_error}")

    linter_report = None
    if run_linter:
        from . import rig_linter
        linter_report = rig_linter.diagnose_asset(store, asset_id, fps=fps, mannequin=mannequin)

    result: dict[str, Any] = {
        "ok": True,
        "assetId": asset_id,
        "startFrame": meta.get("startFrame", 0),
        "endFrame": meta.get("endFrame", 0),
        "charHeight": meta.get("charHeight", 0),
        "frontSheetPath": str(front_sheet),
        "sideSheetPath": str(side_sheet),
        "handSheetPath": str(hand_sheet) if hand_sheet else None,
        "videoPath": str(mp4_path) if mp4_path else None,
        "frontSheetUrl": f"/production/motion/audit-file/{audit_root.name}/front34_sheet.png",
        "sideSheetUrl": f"/production/motion/audit-file/{audit_root.name}/side_sheet.png",
        "handSheetUrl": f"/production/motion/audit-file/{audit_root.name}/hand_closeup_sheet.png" if hand_sheet else None,
        "videoUrl": f"/production/motion/audit-file/{audit_root.name}/motion_audit.mp4" if mp4_path else None,
        "linter": linter_report,
    }
    if video_error:
        result["videoError"] = video_error
    if warnings:
        result["warnings"] = warnings
    return result
