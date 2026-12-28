"""Production-grade 3D motion QA tooling backed by headless Blender + OpenCV.

Provides:
  - ``render_motion_audit``: Render VFX-free close-up Front-3/4 & Side-Profile contact sheets
    plus an optional 30 FPS side-by-side MP4 preview video.
"""
from __future__ import annotations

import functools
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from . import blender, motion_edit
from .i18n import tr
from .store import Problem, Store


def blender_joints(doc, glb_path: Path, folder: Path, slots: dict[str, int]) -> dict:
    """Pass the selected joints through Blender's importer. It can change both bone names and order."""
    if not slots:
        return {"glbPath": str(glb_path)}
    tag = "as_joint_" + uuid.uuid4().hex
    for slot, index in slots.items():
        node = doc.gltf["nodes"][index]
        extras = node.setdefault("extras", {})
        if not isinstance(extras, dict):
            raise Problem(422, tr("节点 {index} 的 extras 不是对象，无法为 Blender 标记骨骼来源", index=index))
        extras[tag] = slot
    path = folder / "joints.glb"
    path.write_bytes(motion_edit._dump_glb(doc))
    return {"glbPath": str(path), "boneTag": tag, "boneSlots": slots}


# Shared by frame rendering, skin diagnostics and skin repair. The source file remains untouched.
BLENDER_RIG = r"""
armatures = [o for o in scene.objects if o.type == "ARMATURE"]
tag = cfg.get("boneTag")
by_slot = {}
owners = set()
if tag:
    for owner in armatures:
        for bone in owner.data.bones:
            slot = bone.get(tag)
            if slot is None:
                continue
            if slot in by_slot:
                raise ValueError(f"Blender imported more than one bone for slot {slot}")
            by_slot[slot] = bone.name
            owners.add(owner)
    missing = set(cfg["boneSlots"]) - by_slot.keys()
    if missing:
        raise ValueError(f"Blender could not identify the mapped joints {sorted(missing)}")
else:
    owners.update(armatures)
if len(owners) > 1:
    raise ValueError("The selected joints span multiple armatures. Choose joints on one character for its audit.")
arm = owners.pop() if owners else None
def on_character(obj):
    return arm is not None and any(m.type == "ARMATURE" and m.object == arm for m in obj.modifiers)
"""


_BLENDER_AUDIT_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
out_dir = Path(cfg["outDir"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(cfg.get("fps", 30))
bpy.ops.import_scene.gltf(filepath=cfg["glbPath"], disable_bone_shape=True)
""" + BLENDER_RIG + r"""

scene.render.engine = cfg["engine"]
scene.render.resolution_x = int(cfg.get("frameWidth", 400))
scene.render.resolution_y = int(cfg.get("frameHeight", 400))
scene.render.image_settings.file_format = "PNG"
scene.world = bpy.data.worlds.new("AuditWorld")
scene.world.color = (0.10, 0.11, 0.14)
if cfg["engine"] == "BLENDER_WORKBENCH":
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
else:
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.render.use_persistent_data = True
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.48, 0.55, 1.0)
    sun = bpy.data.objects.new("AuditSun", bpy.data.lights.new("AuditSun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (0.7, 0.0, 0.6)
    scene.collection.objects.link(sun)

start_f, end_f = 0, 60
action = arm.animation_data.action if arm and arm.animation_data else None
if action:
    fr = action.frame_range
    start_f = int(round(fr[0]))
    end_f = max(start_f + 1, int(round(fr[1])))
elif bpy.data.actions:
    start_f = round(min(a.frame_range[0] for a in bpy.data.actions))
    end_f = round(max(a.frame_range[1] for a in bpy.data.actions))

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
body_meshes = [o for o in meshes if on_character(o)] if arm else meshes
if not body_meshes:
    raise ValueError("The selected armature has no skinned mesh to review")

num_sheet = max(4, min(16, int(cfg.get("numFrames", 12))))
sheet_frames = [
    int(round(start_f + (end_f - start_f) * i / max(1, num_sheet - 1)))
    for i in range(num_sheet)
]
video_range = list(range(start_f, end_f + 1, max(1, math.ceil(max(1, end_f - start_f) / 90)))) if cfg.get("makeMp4", True) else []

def body_box(frame):
    scene.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for obj in body_meshes:
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        at = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", at)
        at = at.reshape(-1, 3) @ np.array(ev.matrix_world.to_3x3()).T + np.array(ev.matrix_world.translation)
        ev.to_mesh_clear()
        if len(at):
            low, high = np.minimum(low, at.min(0)), np.maximum(high, at.max(0))
    return (low, high) if np.isfinite(low).all() else (np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.8]))

# One scale for the whole motion; the camera goes along with the body, and the ground stays where it is.
boxes = {f: body_box(f) for f in sorted({*sheet_frames, *video_range})}
lows, highs = np.array([b[0] for b in boxes.values()]), np.array([b[1] for b in boxes.values()])
min_z, max_z = min(0.0, float(lows[:, 2].min())), float(highs[:, 2].max())
h = max(0.2, max_z - min_z, float((highs - lows)[:, :2].max()))
middle, reach = (lows.min(0) + highs.max(0)) / 2, float((highs.max(0) - lows.min(0))[:2].max())

bpy.ops.mesh.primitive_plane_add(size=reach + h * 3.5, location=(float(middle[0]), float(middle[1]), -0.002))
floor = bpy.context.active_object
floor_mat = bpy.data.materials.new("AuditFloor")
floor_mat.diffuse_color = (0.18, 0.21, 0.26, 1.0)
floor_mat.use_nodes = True
floor_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.18, 0.21, 0.26, 1.0)
floor.data.materials.append(floor_mat)

cam_data = bpy.data.cameras.new("AuditCam")
cam = bpy.data.objects.new("AuditCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

dist = h * 1.8

def shoot(frame, across, back, up, path):
    low, high = boxes[frame]
    target = Vector((float(low[0] + high[0]) / 2, float(low[1] + high[1]) / 2, (min_z + max_z) / 2))
    cam.location = target + Vector((dist * across, dist * back, h * up))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)

for i, f in enumerate(sheet_frames):
    scene.frame_set(f)
    shoot(f, 0.38, -0.92, 0.14, out_dir / f"front_{i:02d}_f{f:03d}.png")
    shoot(f, 0.98, -0.14, 0.08, out_dir / f"side_{i:02d}_f{f:03d}.png")

video_frames = []
for f in video_range:
    scene.frame_set(f)
    pf, ps = out_dir / f"vid_front_{f:04d}.png", out_dir / f"vid_side_{f:04d}.png"
    shoot(f, 0.36, -0.93, 0.14, pf)
    shoot(f, 0.98, -0.14, 0.08, ps)
    video_frames.append([f, str(pf), str(ps)])

# Optional 4-frame evenly spaced hand close-up tiles using the explicit hand bone from rig map
hand_frames = []
if cfg.get("includeHandCloseup", True):
    hand_bone_name = by_slot.get("right_hand") or by_slot.get("left_hand")
    if hand_bone_name:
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
"""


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


def no_mannequin(**about: Any) -> Problem:
    return Problem(422, tr("该资产不含可见网格，审片需要显式指定 mannequin（female 或 male）"), code="MANNEQUIN_REQUIRED",
                   extra={**about, "allowed": ["female", "male"]})


def lacks_body(meta: dict[str, Any], glb: Path | bytes) -> bool:
    """Whether an asset is bones alone, which can only be looked at on a mannequin."""
    return str(meta.get("category") or "").lower() == "motion_clip" or not motion_edit._load_glb(glb).gltf.get("meshes")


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
    from . import production

    if store.is_protected(asset_id):
        glb_path = tmp_dir / f"audit_src_{asset_id[:20]}.glb"
        glb_path.write_bytes(store.read_asset_bytes(asset_id, purpose="internal"))
        if os.name != "nt":
            os.chmod(glb_path, 0o600)
    else:
        glb_path = store.asset_path(asset_id)

    meta = store.asset(asset_id)
    if lacks_body(meta, glb_path):
        if not mannequin:
            raise no_mannequin(assetId=asset_id)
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
    blender.executable(store)  # before the retargeting, which takes long and would be for nothing
    audit_root = store.exports / "motion_audits" / f"{asset_id[:16]}-{uuid.uuid4().hex[:6]}"
    audit_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="as_audit_", dir=store.stage, ignore_cleanup_errors=True) as tmp_str:
        tmp = Path(tmp_str)
        glb_path, eff_asset_id, eff_standard = resolve_audit_glb_with_rig(
            store, asset_id, tmp, mannequin=mannequin
        )
        doc = motion_edit._load_glb(glb_path)
        resolved = motion_edit.resolve_rig_map(doc.gltf, store=store, asset_id=eff_asset_id,
                                                skeleton_standard=eff_standard, allow_empty=True)

        frames_dir = tmp / "frames"
        cfg = {
            **blender_joints(doc, glb_path, tmp, resolved.slot_map),
            "outDir": str(frames_dir),
            "numFrames": max(4, min(16, int(num_frames))),
            "makeMp4": bool(make_mp4),
            "includeHandCloseup": bool(include_hand_closeup),
            "fps": int(fps),
            "frameWidth": 400,
            "frameHeight": 400,
        }
        meta_path = frames_dir / "audit_meta.json"
        draw = functools.partial(blender.run_source, _BLENDER_AUDIT_SCRIPT, cwd=tmp, what=tr("动作审片"), writes=[meta_path], reads=[glb_path],
                                 store=store)
        warnings: list[str] = []
        if include_hand_closeup and not {"left_hand", "right_hand"}.intersection(resolved.slot_map):
            warnings.append(tr("角色没有手部骨骼映射，本次审片不含手部近景"))
        # Workbench needs a working graphics driver, which remote and virtual machines lack; the processor draws the same.
        try:
            draw({**cfg, "engine": "BLENDER_WORKBENCH"})
        except blender.TimedOut:
            raise
        except blender.BlenderError as exc:
            warnings.append(tr("这台电脑的显卡画不了审片图，改用处理器画，会慢一些") + f" ({exc.user_message})")
            draw({**cfg, "engine": "CYCLES"}, limit="wait.blender_bake")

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
        "linter": linter_report,
    }
    if video_error:
        result["videoError"] = video_error
    if warnings:
        result["warnings"] = warnings
    return result
