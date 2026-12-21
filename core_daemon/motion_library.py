"""Motion presets from the cloud catalogue (Quaternius CC0 52-bone clips), mocap importer, layered blending and
multi-clip packer. Presets are decrypted in memory by preset_store and never written to disk as presets."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import motion_edit, motion_tools, preset_store
from .i18n import display_tags, tr
from .store import Problem, Store



# ---------------------------------------------------------------------------
# Minimal Legacy IK Pose Helpers (kept for backward compatibility with
# unmigrated callers such as test_motion_upgrade.py)
# ---------------------------------------------------------------------------
_FY = 0.05
_IDLE_LF = [0.13, _FY, 0.08]
_IDLE_RF = [-0.14, _FY, -0.06]


def _staff_idle_pose(breath: float = 0.0) -> dict[str, Any]:
    """Battle-ready staggered stance holding a vertical staff."""
    return {
        "crouch": 0.025 + 0.012 * breath,
        "hip_shift": [-0.01 * breath, 0.01 + 0.008 * breath],
        "hips_rot": [0, -10 + 2 * breath, 0],
        "spine_rot": [2.0 + 1.5 * breath, -3, 0],
        "chest_rot": [2.0 + 2.0 * breath, -3, 0],
        "neck_rot": [-2.0 - breath, 6, 0],
        "head_rot": [-2.0 - breath, 6, 0],
        "left_foot_pos": _IDLE_LF,
        "right_foot_pos": _IDLE_RF,
        "right_hand": {
            "pos": [-0.25, 1.13 + 0.018 * breath, 0.24],
            "pole": [-0.30, 0.90, -0.32],
            "grip_axis": [0.0, 0.995, 0.08],
            "max_wrist_deg": 20.0,
        },
        "left_hand": {
            "pos": [0.27, 0.95 + 0.015 * breath, 0.14],
            "pole": [0.36, 0.90, -0.32],
            "grip_axis": [0.0, 0.42, 0.91],
            "max_wrist_deg": 16.0,
        },
    }


def _casual_idle_pose(phase: float = 0.0, sway: float = 0.0) -> dict[str, Any]:
    return {
        "crouch": 0.015 + 0.008 * phase,
        "hip_shift": [0.018 * sway, 0.005 * phase],
        "hips_rot": [0.0, -4.0 + 3.0 * sway, -1.8 * sway],
        "spine_rot": [1.0 + 1.2 * phase, 1.5 * sway, 1.0 * sway],
        "chest_rot": [1.2 + 1.6 * phase, 2.0 * sway, 0.8 * sway],
        "neck_rot": [-0.8 * phase, -2.5 * sway, 0.0],
        "head_rot": [-1.0 * phase, -3.5 * sway, 1.2 * sway],
        "left_foot_pos": [0.11, _FY, 0.03],
        "right_foot_pos": [-0.11, _FY, -0.02],
        "left_hand": {"pos": [0.23 + 0.01 * sway, 0.82 + 0.012 * phase, 0.04], "pole": [0.34, 1.00, -0.22]},
        "right_hand": {"pos": [-0.23 + 0.01 * sway, 0.82 + 0.012 * phase, 0.04], "pole": [-0.34, 1.00, -0.22]},
    }


def _wave_pose(swing: float) -> dict[str, Any]:
    return {
        "crouch": 0.015, "hip_shift": [0.02, 0.01], "hips_rot": [0.0, -6.0, -2.0],
        "spine_rot": [0.0, 2.0, 1.5], "chest_rot": [-1.5, 4.0, 2.0],
        "neck_rot": [-1.0, 2.0, -2.0], "head_rot": [-2.0, 4.0, -4.0 + 2.0 * swing],
        "left_foot_pos": [0.12, _FY, 0.04], "right_foot_pos": [-0.11, _FY, -0.02],
        "right_hand": {"pos": [-0.30 - 0.11 * swing, 1.56 + 0.03 * abs(swing), 0.22], "pole": [-0.46, 1.20, -0.06]},
        "left_hand": {"pos": [0.22, 0.84, 0.05], "pole": [0.34, 1.00, -0.20]},
    }


def _make_legacy_plan(name: str, duration: float, *, wave: bool = False) -> Any:
    """Return a clean fallback IK plan builder for unmigrated callers that call `preset['build']()`."""
    dur = max(1.2, float(duration))

    def _builder() -> dict[str, Any]:
        if wave:
            return {
                "name": name,
                "fps": 30,
                "duration": dur,
                "keyframes": [
                    {"time": 0.0, "pose": _casual_idle_pose(0.0, 0.0)},
                    {"time": dur * 0.22, "ease": "smooth", "pose": _wave_pose(-0.8)},
                    {"time": dur * 0.42, "ease": "smooth", "pose": _wave_pose(1.0)},
                    {"time": dur * 0.62, "ease": "smooth", "pose": _wave_pose(-0.9)},
                    {"time": dur * 0.80, "ease": "smooth", "pose": _wave_pose(0.8)},
                    {"time": dur, "ease": "smooth", "pose": _casual_idle_pose(0.0, 0.0)},
                ],
            }
        return {
            "name": name,
            "fps": 30,
            "duration": dur,
            "keyframes": [
                {"time": 0.0, "pose": _casual_idle_pose(0.0, 0.0)},
                {"time": dur * 0.5, "ease": "smooth", "pose": _casual_idle_pose(1.0, 0.6)},
                {"time": dur, "ease": "smooth", "pose": _casual_idle_pose(0.0, 0.0)},
            ],
        }

    return _builder


def legacy_ik_plan(name: str, duration: float, *, wave: bool = False) -> dict[str, Any]:
    """The plain IK keyframe plan older callers compiled with ik_solver (an idle sway, or a wave)."""
    return _make_legacy_plan(name, duration, wave=wave)()


# ---------------------------------------------------------------------------
# 1. Motion presets: the cloud catalogue (Quaternius CC0 52-bone clips, official drops) through preset_store
# ---------------------------------------------------------------------------
def _preset_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """A catalogue entry in the shape callers use. `name` and `tags` are the canonical Chinese values stored on
    imported assets (hand poses are inferred from them); `i18n` carries the per-locale display text."""
    meta = entry.get("meta") or {}
    zh = (entry.get("i18n") or {}).get("zh-CN") or {}
    return {
        "id": entry["slug"],
        "assetId": entry["id"],
        "name": str(zh.get("name") or entry["slug"]),
        "category": meta.get("category") or "motion_clip",
        "tags": list(meta.get("tags") or []),
        "duration": round(float(meta.get("duration") or 0.0), 3),
        "description": str(zh.get("description") or ""),
        "sourcePack": meta.get("sourcePack"),
        "sourceClip": meta.get("sourceClip") or entry["slug"],
        "license": meta.get("license") or "CC0-1.0",
        "defaultHandPoses": tuple(meta.get("defaultHandPoses") or ("relaxed", "relaxed")),
        "loop": bool(meta.get("loop", True)),
        "i18n": entry.get("i18n") or {},
        "tier": entry.get("tier", "free"),
        "price": int(entry.get("price") or 0),
        "yourPrice": int(entry["yourPrice"]) if entry.get("yourPrice") is not None else int(entry.get("price") or 0),
        "access": entry.get("access", "granted"),
        "state": entry.get("state", "ready"),
        "unlocked": bool(entry.get("unlocked")),
        "subscriptionRequired": bool(entry.get("subscriptionRequired")),
        "subscriptionLapsed": bool(entry.get("subscriptionLapsed")),
        "progress": entry.get("progress"),
        "planFree": bool(entry.get("planFree")),
        "drop": meta.get("drop"),
        "thumb": bool(entry.get("thumbUrl")),
    }


def motion_presets() -> dict[str, dict[str, Any]]:
    """Catalogue motions by preset id (empty when logged out)."""
    return {p["id"]: p for p in map(_preset_from_entry, preset_store.catalog("motion"))}


def get_motion_preset(preset_id: str) -> dict[str, Any]:
    """Raises AUTH_REQUIRED / OFFLINE_NOT_CACHED / PRESET_NOT_FOUND the way preset_store does."""
    return _preset_from_entry(preset_store.get(f"motion.{preset_id}"))


def load_preset_glb_bytes(preset_id: str) -> bytes:
    return preset_store.open(f"motion.{preset_id}")


def prepared_clip(preset_id: str) -> motion_edit.GlbBytes:
    """The preset clip in memory. The talking loop of wave_greet gets the missing arm gesture added."""
    data = load_preset_glb_bytes(preset_id)
    if preset_id != "wave_greet":
        return motion_edit.GlbBytes(data, preset_id)
    clip = motion_edit._SampledClip(motion_edit._load_glb(data), 0, motion_edit.DEFAULT_FPS)
    # Move the elbow out of the torso, then direct the forearm above it. Solve in
    # parent space so that the wrist inherits the existing torso and shoulder motion.
    phase = clip.times / clip.duration
    ramp = np.clip(np.minimum(phase, 1.0 - phase) / 0.24, 0, 1)
    envelope = ramp * ramp * (3 - 2 * ramp)
    for joint, child in (("right_upper_arm", "right_lower_arm"), ("right_lower_arm", "right_hand")):
        index = clip.rig[joint]
        world = clip.world()
        parent = world[clip.parents[index]][:, :3, :3]
        direction = world[clip.rig[child]][:, :3, 3] - world[index][:, :3, 3]
        rotations = clip.track(index, "rotation").copy()
        for i, t in enumerate(phase):
            target = (-0.76, -0.16, 0.61) if joint == "right_upper_arm" else (
                0.48 * math.sin(2 * math.pi * (t - 0.24) * 4.5), 1.0, 0.22,
            )
            delta = motion_edit._quat_from_to(parent[i].T @ direction[i], parent[i].T @ target)
            aimed = motion_edit._quat_mul(delta, rotations[i])
            rotations[i] = motion_edit._quat_slerp(rotations[i], aimed, float(envelope[i]))
        clip.set_track(index, "rotation", motion_edit._align_quat_hemisphere(rotations))
    clip.anim["name"] = "Wave_Greet"
    return motion_edit.GlbBytes(clip.bake(), "greeting")


def list_motion_presets() -> list[dict[str, Any]]:
    source = (
        motion_presets().values()
        if preset_store.signed_in()
        else (_preset_from_entry(e) for e in preset_store.public_catalog("motion"))
    )
    return [
        {
            "id": p["id"],
            "name": p["name"],
            "category": p["category"],
            "tags": p["tags"],
            "tagLabels": display_tags(p.get("i18n"), p["tags"]),
            "duration": round(float(p["duration"]), 2),
            "description": p["description"],
            "sourceClip": p["sourceClip"],
            "license": p["license"],
            "defaultHandPoses": list(p["defaultHandPoses"]),
            "loop": bool(p["loop"]),
            **{k: p[k] for k in ("assetId", "i18n", "tier", "price", "yourPrice", "access", "state", "unlocked", "subscriptionRequired", "subscriptionLapsed", "progress", "planFree", "drop", "thumb")},
        }
        for p in source
    ]


def generate_preset_motion(
    store: Store,
    preset_id: str,
    target_model_id: str | None = None,
    *,
    left_hand_pose: str = "auto",
    right_hand_pose: str = "auto",
    anti_clip: bool = True,
) -> dict[str, Any]:
    """Import a catalogue CC0 motion clip (optionally retargeted onto `target_model_id`) as the user's asset."""
    preset = get_motion_preset(preset_id)
    default_l, default_r = preset["defaultHandPoses"]
    eff_l = default_l if left_hand_pose == "auto" else left_hand_pose
    eff_r = default_r if right_hand_pose == "auto" else right_hand_pose
    loop_frames = 6 if preset.get("loop", True) else 0
    is_paid = preset_store.is_paid_tier(preset.get("tier"))
    origins = store.combined_origin_presets(target_model_id, extra=[preset["assetId"]] if is_paid else None)
    source = prepared_clip(preset_id)
    if target_model_id:
        with store.open_asset_path(target_model_id) as target_path:
            retargeted = motion_edit.retarget_motion(
                source,
                target_path,
                align_rest_pose=True,
                ground_feet=True,
                loop_blend_frames=loop_frames,
                left_hand_pose=eff_l,
                right_hand_pose=eff_r,
                anti_clip=anti_clip,
            )
        stem = Path(store.asset(target_model_id)["name"]).stem
        archived = store.import_bytes(
            retargeted,
            f"{stem}_{preset['name']}.glb",
            source="motion",
            parent_id=target_model_id,
            operation={
                "kind": "preset_retarget",
                "presetId": preset_id,
                "sourceClip": preset["sourceClip"],
                "license": preset["license"],
                "alignRestPose": True,
                "groundFeet": True,
                "leftHandPose": eff_l,
                "rightHandPose": eff_r,
                "antiClip": bool(anti_clip),
            },
            category="character_anim",
            tags=list(dict.fromkeys(preset["tags"] + ["已重定向"])),
            origin_presets=origins or None,
        )
        return {"ok": True, "asset": archived, "presetId": preset_id}

    unmodified = eff_l == "source" and eff_r == "source" and preset_id != "wave_greet"
    posed = bytes(source) if unmodified else motion_edit.apply_hand_pose_to_glb(source, eff_l, eff_r)
    op_doc = {
        "kind": "cc0_preset",
        "presetId": preset_id,
        "sourceClip": preset["sourceClip"],
        "license": preset["license"],
        "leftHandPose": eff_l,
        "rightHandPose": eff_r,
    }
    if is_paid and unmodified:
        archived = store.add_protected_preset_ref(
            preset["assetId"],
            posed,
            f"{preset['name']}.glb",
            source="motion",
            operation=op_doc,
            category=preset["category"],
            tags=list(preset["tags"]),
        )
    else:
        archived = store.import_bytes(
            posed,
            f"{preset['name']}.glb",
            source="motion",
            operation=op_doc,
            category=preset["category"],
            tags=list(preset["tags"]),
            origin_presets=origins or None,
        )
    return {"ok": True, "asset": archived, "presetId": preset_id}


# ---------------------------------------------------------------------------
# 2. Mixamo FBX / BVH Mocap Importer (via headless Blender -> GLB)
# ---------------------------------------------------------------------------
_BLENDER_IMPORT_MOCAP_SCRIPT = r"""
import json, sys
from pathlib import Path
import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = int(cfg.get("fps", 30))
src = Path(cfg["srcPath"])
ext = src.suffix.lower()
if ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(src), automatic_bone_orientation=True)
elif ext == ".bvh":
    bpy.ops.import_anim.bvh(filepath=str(src), global_scale=0.01 if cfg.get("cmScale", False) else 1.0)
elif ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(src))
else:
    raise RuntimeError(f"Unsupported mocap format: {ext}")

bpy.ops.export_scene.gltf(
    filepath=cfg["outPath"],
    export_format="GLB",
    export_materials="EXPORT",
    export_skins=True,
    export_animations=True,
    export_force_sampling=True,
)
print("MOCAP_IMPORT_OK", flush=True)
"""


def import_mocap_file(store: Store, src_path: Path, name: str | None = None) -> dict[str, Any]:
    """Import a local Mixamo .fbx, mocap .bvh, or .glb animation file into AssetStudio's library."""
    ext = src_path.suffix.lower()
    if ext not in (".fbx", ".bvh", ".glb", ".gltf"):
        raise Problem(422, tr("仅支持导入 .fbx / .bvh / .glb 动作或绑定文件"))
    if ext == ".glb":
        from . import glb_codec

        raw = src_path.read_bytes()
        info = glb_codec.inspect_glb_compression(raw)
        op: dict[str, Any] = {"kind": "mocap_import", "format": "glb"}
        if info["compressed"]:
            decoded, report = glb_codec.decompress_glb_bytes(raw, store=store)
            op["decompressed"] = True
            op["decoder"] = report.get("decoder")
            op["compressedExtensions"] = info["extensions"]
            archived = store.import_bytes(
                decoded,
                name or src_path.name,
                source="motion",
                operation=op,
                category="motion_clip",
                tags=["外部动捕", "GLB"],
            )
            return {"ok": True, "asset": archived, "decompressed": True, "extensions": info["extensions"]}
        archived = store.import_path(
            src_path,
            source="motion",
            operation=op,
            name=name or src_path.name,
            category="motion_clip",
            tags=["外部动捕", "GLB"],
        )
        return {"ok": True, "asset": archived}

    blender = motion_tools._find_blender_exe()
    with tempfile.TemporaryDirectory(prefix="as_mocap_", dir=store.stage) as tmp_str:
        tmp = Path(tmp_str)
        script_path = tmp / "import_mocap.py"
        cfg_path = tmp / "cfg.json"
        out_glb = tmp / f"{src_path.stem}.glb"
        script_path.write_text(_BLENDER_IMPORT_MOCAP_SCRIPT, encoding="utf-8")
        cfg_path.write_text(json.dumps({
            "srcPath": str(src_path),
            "outPath": str(out_glb),
            "fps": 30,
        }), encoding="utf-8")
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0 or not out_glb.is_file():
            raise RuntimeError(tr("外部动捕导入失败: {tail}", tail=(proc.stderr or proc.stdout)[-600:]))
        out_name = (name or f"{src_path.stem}.glb")
        if not out_name.lower().endswith(".glb"):
            out_name += ".glb"
        archived = store.import_path(
            out_glb,
            source="motion",
            operation={"kind": "mocap_import", "format": ext.lstrip(".")},
            name=out_name,
            category="motion_clip",
            tags=["外部动捕", ext.lstrip(".").upper()],
        )
        return {"ok": True, "asset": archived}


# ---------------------------------------------------------------------------
# 3. Layered Motion Blending (Lower-Body Base + Upper-Body / Arm Action Mask)
# ---------------------------------------------------------------------------
_MASK_TOKENS: dict[str, tuple[str, ...]] = {
    "upper_body": (
        "spine", "chest", "neck", "head",
        "shoulder", "clavicle", "arm", "forearm", "hand",
        "thumb", "index", "middle", "ring", "pinky", "little",
    ),
    "right_arm": (
        "rightshoulder", "rightclavicle", "rightarm", "rightupperarm",
        "rightforearm", "rightlowerarm", "righthand",
    ),
    "left_arm": (
        "leftshoulder", "leftclavicle", "leftarm", "leftupperarm",
        "leftforearm", "leftlowerarm", "lefthand",
    ),
}


def blend_motion_layers(
    store: Store,
    base_asset_id: str,
    overlay_asset_id: str,
    *,
    mask: str = "upper_body",
    weight: float = 1.0,
    clip_index: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    """Blend an overlay clip onto a base clip on masked bones (e.g. walk lower-body + cast upper-body)."""
    weight = float(np.clip(weight, 0.0, 1.0))
    base_doc = motion_edit._load_glb(store.read_asset_bytes(base_asset_id))
    ov_doc = motion_edit._load_glb(store.read_asset_bytes(overlay_asset_id))
    if not base_doc.gltf.get("animations") or not ov_doc.gltf.get("animations"):
        raise Problem(422, tr("参与分层融合的两个资产都必须包含骨骼动画"))

    # clip_index selects the destination. The overlay asset supplies its first clip.
    base_anim = motion_edit._select_animation(base_doc.gltf, clip_index)
    ov_anim = motion_edit._select_animation(ov_doc.gltf, 0)
    base_map = motion_edit._clip_rig_map(base_doc.gltf, base_anim)
    overlay_map = motion_edit._clip_rig_map(ov_doc.gltf, ov_anim)
    _, _, base_rest, base_world, _ = motion_edit._build_hierarchy(base_doc.gltf["nodes"])
    _, _, overlay_rest, overlay_world, _ = motion_edit._build_hierarchy(ov_doc.gltf["nodes"])

    def rotations(anim):
        return {ch["target"]["node"]: ch for ch in anim["channels"] if ch["target"]["path"] == "rotation"}

    base_channels = rotations(base_anim)
    overlay_channels = rotations(ov_anim)
    base_keys = motion_edit._animation_times(base_doc, base_anim)
    overlay_keys = motion_edit._animation_times(ov_doc, ov_anim)
    duration = base_keys[-1]
    times = np.unique(np.concatenate((
        base_keys, overlay_keys[overlay_keys <= duration],
        np.arange(0, duration, 1 / motion_edit.DEFAULT_FPS),
    )).astype(np.float32))
    period = overlay_keys[-1]
    query = times.astype(np.float64)
    if period > 0:
        query = np.where(query <= period, query, np.mod(query, period))
    time_acc = None
    mask_tokens = _MASK_TOKENS.get(mask, ())
    blended_count = 0
    for canonical, node in base_map.items():
        source = overlay_map.get(canonical)
        if source not in overlay_channels:
            continue
        raw_name = str(base_doc.gltf["nodes"][node].get("name", "")).lower().replace(":", "").replace("_", "")
        if mask_tokens and not any(tok in canonical.replace("_", "") or tok in raw_name for tok in mask_tokens):
            continue
        blended_count += 1
        if weight == 0:
            continue
        overlay_sampler = ov_anim["samplers"][overlay_channels[source]["sampler"]]
        overlay_q = motion_edit._sample_channel(ov_doc, overlay_sampler, "rotation", query)
        mul = motion_edit._quat_mul_batch
        inv = motion_edit._quat_conj
        basis = mul(inv(base_world[node]), overlay_world[source])
        delta = mul(inv(overlay_rest[source]), overlay_q)
        aligned = mul(mul(base_rest[node], basis), mul(delta, inv(basis)))

        ch = base_channels.get(node)
        if ch is None:
            ch = {"target": {"node": node, "path": "rotation"}}
            base_anim["channels"].append(ch)
            base_q = np.broadcast_to(base_rest[node], aligned.shape)
        else:
            base_q = motion_edit._sample_channel(base_doc, base_anim["samplers"][ch["sampler"]], "rotation", times)
        result = np.array([motion_edit._quat_slerp(a, b, weight) for a, b in zip(base_q, aligned)])
        motion_edit._ensure_node_trs(base_doc.gltf["nodes"][node])
        ch["sampler"] = len(base_anim["samplers"])
        if time_acc is None:
            time_acc = motion_edit._append_float32_accessor(base_doc, times, "SCALAR")
        base_anim["samplers"].append({
            "input": time_acc,
            "output": motion_edit._append_float32_accessor(base_doc, result, "VEC4"),
            "interpolation": "LINEAR",
        })

    if blended_count == 0:
        raise Problem(422, tr("未找到可融合的匹配骨骼通道，请确认两个动作具有兼容的人形骨架"))

    glb_bytes = motion_edit._dump_glb(base_doc)
    base_meta = store.asset(base_asset_id)
    out_name = name or f"{Path(base_meta['name']).stem}_blend_{mask}.glb"
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"
    origins = store.combined_origin_presets(base_asset_id, overlay_asset_id)
    archived = store.import_bytes(
        glb_bytes,
        out_name,
        source="motion",
        parent_id=base_asset_id,
        operation={"kind": "layer_blend", "clipIndex": clip_index, "baseId": base_asset_id, "overlayId": overlay_asset_id, "mask": mask, "weight": weight},
        category=base_meta.get("category") or "character_anim",
        tags=["分层融合", mask],
        origin_presets=origins or None,
    )
    return {"ok": True, "asset": archived, "blendedBones": blended_count}


# ---------------------------------------------------------------------------
# 4. Multi-Clip GLB Packer (Pack Idle + Skill1 + Skill2 + Skill3 into ONE GLB!)
# ---------------------------------------------------------------------------
def pack_clips_into_glb(
    store: Store,
    rig_asset_id: str,
    clip_specs: list[dict[str, Any]],
    *,
    name: str | None = None,
) -> dict[str, Any]:
    """Retarget and pack multiple named animation clips into a SINGLE multi-clip GLB (`animations[]`)."""
    if not clip_specs:
        raise Problem(422, tr("请至少提供一个要打包的动作片段"))
    rig_bytes = store.read_asset_bytes(rig_asset_id)
    out_doc = motion_edit._load_glb(rig_bytes)
    out_doc.gltf["animations"] = []

    packed_names: list[str] = []
    origins: set[str] = set(store.origin_presets(rig_asset_id))
    with store.open_asset_path(rig_asset_id) as rig_path:
        for idx, spec in enumerate(clip_specs):
            clip_name = str(spec.get("name") or f"Clip_{idx + 1}").strip()[:64]
            left_hp = str(spec.get("leftHandPose") or "auto")
            right_hp = str(spec.get("rightHandPose") or "auto")
            loop_frames = 6
            preset = None
            if spec.get("presetId"):
                try:
                    preset = get_motion_preset(str(spec["presetId"]))
                except Problem as exc:
                    if exc.code != "PRESET_NOT_FOUND":
                        raise
            if preset is not None:
                if preset_store.is_paid_tier(preset.get("tier")):
                    origins.add(preset["assetId"])
                src_p = prepared_clip(preset["id"])
                if left_hp == "auto":
                    left_hp = preset["defaultHandPoses"][0]
                if right_hp == "auto":
                    right_hp = preset["defaultHandPoses"][1]
                loop_frames = 6 if preset.get("loop", True) else 0
            elif spec.get("assetId"):
                origins.update(store.origin_presets(spec["assetId"]))
                src_p = motion_edit.GlbBytes(store.read_asset_bytes(spec["assetId"]), str(spec["assetId"]))
            else:
                continue
            retargeted_bytes = motion_edit.retarget_motion(
                src_p,
                rig_path,
                align_rest_pose=True,
                ground_feet=True,
                loop_blend_frames=loop_frames,
                left_hand_pose=left_hp,
                right_hand_pose=right_hp,
                anti_clip=True,
            )
            r_doc = motion_edit._load_glb(retargeted_bytes)
            if not r_doc.gltf.get("animations"):
                continue
            r_anim = r_doc.gltf["animations"][0]
            new_samplers = []
            new_channels = []
            for ch in r_anim.get("channels", []):
                samp = r_anim["samplers"][ch["sampler"]]
                t_arr = motion_edit._read_accessor(r_doc, samp["input"]).reshape(-1).astype(np.float32)
                raw_out = motion_edit._read_accessor(r_doc, samp["output"])
                out_acc_meta = r_doc.gltf["accessors"][samp["output"]]
                acc_type = out_acc_meta["type"]
                in_acc = motion_edit._append_float32_accessor(out_doc, t_arr, "SCALAR")
                out_acc = motion_edit._append_float32_accessor(out_doc, raw_out.astype(np.float32), acc_type)
                s_idx = len(new_samplers)
                new_samplers.append({"input": in_acc, "output": out_acc, "interpolation": samp.get("interpolation", "LINEAR")})
                new_channels.append({"sampler": s_idx, "target": ch["target"]})
            out_doc.gltf["animations"].append({
                "name": clip_name,
                "samplers": new_samplers,
                "channels": new_channels,
            })
            packed_names.append(clip_name)

    if not packed_names:
        raise Problem(422, tr("没有成功打包任何有效动作片段"))

    rig_meta = store.asset(rig_asset_id)
    out_name = name or f"{Path(rig_meta['name']).stem}_multiclip.glb"
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"
    archived = store.import_bytes(
        motion_edit._dump_glb(out_doc),
        out_name,
        source="motion",
        parent_id=rig_asset_id,
        operation={"kind": "pack_multiclip", "clips": packed_names},
        category="character_anim",
        tags=["多Clip合集", "已重定向"],
        origin_presets=sorted(origins) or None,
    )
    return {"ok": True, "asset": archived, "clips": packed_names}
