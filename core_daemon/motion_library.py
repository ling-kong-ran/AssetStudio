"""Motion presets, bundled and from the cloud catalogue (Quaternius CC0 52-bone clips), mocap importer, layered blending and
multi-clip packer. Presets are decrypted in memory by preset_store and never written to disk as presets."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import motion_doc, motion_edit, motion_tools, preset_store
from .i18n import display_tags, tr
from .store import Problem, Store



# ---------------------------------------------------------------------------
# Minimal Legacy IK Pose Helpers (kept for backward compatibility with
# unmigrated callers such as test_motion_upgrade.py)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 1. Motion presets: the cloud catalogue through preset_store
# ---------------------------------------------------------------------------
def _preset_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """A catalogue entry in the shape callers use."""
    meta = entry.get("meta") or {}
    zh = (entry.get("i18n") or {}).get("zh-CN") or {}
    raw_hp = meta.get("defaultHandPoses")
    default_hand_poses = (
        (str(raw_hp[0]), str(raw_hp[1]))
        if isinstance(raw_hp, (list, tuple)) and len(raw_hp) == 2
        else None
    )
    skel_std = str(meta.get("skeletonStandard") or "").strip() or None
    mot_cat = str(meta.get("motionCategory") or "").strip() or None
    return {
        "id": entry["slug"],
        "assetId": entry["id"],
        "name": str(zh.get("name") or entry["slug"]),
        "category": meta.get("category") or "motion_clip",
        "motionCategory": mot_cat,
        "skeletonStandard": skel_std,
        "tags": list(meta.get("tags") or []),
        "duration": round(float(meta.get("duration") or 0.0), 3),
        "description": str(zh.get("description") or ""),
        "sourcePack": meta.get("sourcePack"),
        "sourceClip": meta.get("sourceClip") or entry["slug"],
        "license": meta.get("license") or "CC0-1.0",
        "defaultHandPoses": default_hand_poses,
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
        "bundled": bool(entry.get("bundled")),
    }


def motion_presets() -> dict[str, dict[str, Any]]:
    """Catalogue motions by preset id (only the bundled ones when logged out)."""
    return {p["id"]: p for p in map(_preset_from_entry, preset_store.catalog("motion"))}


def get_motion_preset(preset_id: str) -> dict[str, Any]:
    """Raises AUTH_REQUIRED / OFFLINE_NOT_CACHED / PRESET_NOT_FOUND the way preset_store does."""
    return _preset_from_entry(preset_store.get(f"motion.{preset_id}"))


def previewed_preset(preset_id: str) -> dict[str, Any]:
    """What the viewport needs to know of a preset, signed in or not. One that ships with the app is read from the
    installation and never asks the cloud. {} when the catalogue does not list it."""
    ours = preset_store.bundled("motion").get(f"motion.{preset_id}")
    if ours is not None:
        return _preset_from_entry(ours)
    return next((p for p in list_motion_presets() if p["id"] == preset_id), {})


def load_preset_glb_bytes(preset_id: str) -> bytes:
    return preset_store.open(f"motion.{preset_id}")


def prepared_clip(preset_id: str) -> motion_edit.GlbBytes:
    """Return the catalogue clip bytes as stored."""
    return motion_edit.GlbBytes(load_preset_glb_bytes(preset_id), preset_id)


def list_motion_presets(*, bundled_only: bool = False) -> list[dict[str, Any]]:
    """`bundled_only`: the ones that ship with the app, read from the installation without asking the cloud."""
    if bundled_only:
        source = map(_preset_from_entry, preset_store.bundled("motion").values())
    elif preset_store.signed_in():
        source = motion_presets().values()
    else:
        source = map(_preset_from_entry, preset_store.public_catalog("motion"))
    return [
        {
            "id": p["id"],
            "name": p["name"],
            "category": p["category"],
            "motionCategory": p.get("motionCategory"),
            "skeletonStandard": p.get("skeletonStandard"),
            "tags": p["tags"],
            "tagLabels": display_tags(p.get("i18n"), p["tags"]),
            "duration": round(float(p["duration"]), 2),
            "description": p["description"],
            "sourceClip": p["sourceClip"],
            "license": p["license"],
            "defaultHandPoses": list(p["defaultHandPoses"]) if p.get("defaultHandPoses") else None,
            "loop": bool(p["loop"]),
            **{k: p[k] for k in ("assetId", "i18n", "tier", "price", "yourPrice", "access", "state", "unlocked", "subscriptionRequired", "subscriptionLapsed", "progress", "planFree", "drop", "thumb", "bundled")},
        }
        for p in source
    ]


def generate_preset_motion(
    store: Store,
    preset_id: str,
    target_model_id: str | None = None,
    *,
    left_hand_pose: str | None = None,
    right_hand_pose: str | None = None,
    anti_clip: bool = True,
) -> dict[str, Any]:
    """Import a catalogue motion clip (optionally retargeted onto `target_model_id`) as the user's asset."""
    preset = get_motion_preset(preset_id)
    cat_hp = preset.get("defaultHandPoses")
    eff_l = (
        motion_edit.validate_hand_pose(left_hand_pose, "left_hand_pose")
        if left_hand_pose is not None
        else (motion_edit.validate_hand_pose(cat_hp[0], "defaultHandPoses[0]") if cat_hp else None)
    )
    eff_r = (
        motion_edit.validate_hand_pose(right_hand_pose, "right_hand_pose")
        if right_hand_pose is not None
        else (motion_edit.validate_hand_pose(cat_hp[1], "defaultHandPoses[1]") if cat_hp else None)
    )
    loop_frames = 6 if preset.get("loop", True) else 0
    is_paid = preset_store.is_paid_tier(preset.get("tier"))
    origins = store.combined_origin_presets(target_model_id, extra=[preset["assetId"]] if is_paid else None)
    source = prepared_clip(preset_id)
    src_std = preset.get("skeletonStandard")
    mot_cat = preset.get("motionCategory")
    if target_model_id:
        target_meta = store.asset(target_model_id)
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
                store=store,
                target_asset_id=target_model_id,
                source_skeleton_standard=src_std,
            )
        stem = Path(target_meta["name"]).stem
        archived = store.import_bytes(
            retargeted,
            f"{stem}_{preset['name']}.glb",
            source="motion",
            parent_id=target_model_id,
            operation={
                "kind": "preset_retarget",
                "loop": bool(preset["loop"]),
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
            skeleton_standard=target_meta.get("skeletonStandard"),
            motion_category=mot_cat,
        )
        motion_doc.copy_rig_profile(store, target_model_id, archived["id"])
        return {"ok": True, "asset": archived, "presetId": preset_id}

    unmodified = not eff_l and not eff_r
    posed = (
        bytes(source)
        if unmodified
        else motion_edit.apply_hand_pose_to_glb(
            source,
            eff_l,
            eff_r,
            skeleton_standard=src_std,
            asset_id=preset["assetId"],
        )
    )
    op_doc = {
        "kind": "cc0_preset",
        "loop": bool(preset["loop"]),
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
            skeleton_standard=src_std,
            motion_category=mot_cat,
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
            skeleton_standard=src_std,
            motion_category=mot_cat,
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
# 3. Layered Motion Blending (Explicit Canonical Slot Masks or Chain Roots)
# ---------------------------------------------------------------------------
_FINGER_SLOTS: dict[str, tuple[str, ...]] = {
    side: tuple(
        f"{side}_{f}_{i}"
        for f in ("thumb", "index", "middle", "ring", "little")
        for i in (1, 2, 3)
    )
    for side in ("left", "right")
}

_BLEND_MASK_SLOTS: dict[str, frozenset[str] | None] = {
    "full": None,  # None means all mapped slots
    "upper_body": frozenset({
        "spine", "chest", "upper_chest", "neck", "head", "jaw",
        "left_shoulder", "left_upper_arm", "left_lower_arm", "left_hand",
        "right_shoulder", "right_upper_arm", "right_lower_arm", "right_hand",
        *_FINGER_SLOTS["left"],
        *_FINGER_SLOTS["right"],
    }),
    "right_arm": frozenset({
        "right_shoulder", "right_upper_arm", "right_lower_arm", "right_hand",
        *_FINGER_SLOTS["right"],
    }),
    "left_arm": frozenset({
        "left_shoulder", "left_upper_arm", "left_lower_arm", "left_hand",
        *_FINGER_SLOTS["left"],
    }),
}


def _resolve_blend_mask_slots(
    mask: str | list[str] | tuple[str, ...],
    base_map: dict[str, int],
    base_parents: dict[int, int],
) -> tuple[frozenset[str] | None, str]:
    """Resolve a blend mask into an explicit canonical slot allow-set (or None for 'full')."""
    if isinstance(mask, (list, tuple)):
        explicit = frozenset(str(s).strip() for s in mask if isinstance(s, str) and str(s).strip())
        if not explicit:
            raise Problem(
                422,
                tr("自定义融合遮罩槽位列表不能为空"),
                code="INVALID_BLEND_MASK",
                extra={"mask": list(mask)},
            )
        unknown = sorted(s for s in explicit if s not in base_map)
        if unknown:
            raise Problem(
                422,
                tr("融合遮罩中包含目标骨架未映射的槽位：{slots}", slots=", ".join(unknown)),
                code="INVALID_BLEND_MASK",
                extra={"unknownSlots": unknown},
            )
        return explicit, "custom"

    mask_key = str(mask or "").strip()
    if mask_key in _BLEND_MASK_SLOTS:
        return _BLEND_MASK_SLOTS[mask_key], mask_key

    # Allow naming an explicit chain root canonical slot from the base rig map.
    if mask_key.startswith("chain:"):
        root_slot = mask_key[len("chain:"):].strip()
        if root_slot not in base_map:
            raise Problem(
                422,
                tr("融合遮罩链根槽位 {slot} 未在基础骨架映射中定义", slot=root_slot),
                code="INVALID_BLEND_MASK",
                extra={"mask": mask_key},
            )
        root_node = base_map[root_slot]
        descendants: set[int] = {root_node}
        changed = True
        while changed:
            changed = False
            for child, parent in base_parents.items():
                if parent in descendants and child not in descendants:
                    descendants.add(child)
                    changed = True
        slots = frozenset(slot for slot, n_idx in base_map.items() if n_idx in descendants)
        return slots, mask_key

    raise Problem(
        422,
        tr(
            "不支持的融合遮罩 {mask}，可选值：{allowed}，或显式槽位列表 / chain:<slot>",
            mask=mask_key,
            allowed=", ".join(sorted(_BLEND_MASK_SLOTS.keys())),
        ),
        code="INVALID_BLEND_MASK",
        extra={"mask": mask_key, "allowed": sorted(_BLEND_MASK_SLOTS.keys())},
    )


def blend_motion_layers(
    store: Store,
    base_asset_id: str,
    overlay_asset_id: str,
    *,
    mask: str | list[str] = "upper_body",
    weight: float = 1.0,
    clip_index: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    """Blend an overlay clip onto a base clip on explicit rig-map slots."""
    weight = float(np.clip(weight, 0.0, 1.0))
    base_doc = motion_edit._load_glb(store.read_asset_bytes(base_asset_id))
    ov_doc = motion_edit._load_glb(store.read_asset_bytes(overlay_asset_id))
    if not base_doc.gltf.get("animations") or not ov_doc.gltf.get("animations"):
        raise Problem(422, tr("参与分层融合的两个资产都必须包含骨骼动画"))

    # clip_index selects the destination. The overlay asset supplies its first clip.
    base_anim = motion_edit._select_animation(base_doc.gltf, clip_index)
    ov_anim = motion_edit._select_animation(ov_doc.gltf, 0)
    base_animated = {
        ch["target"]["node"]
        for ch in base_anim.get("channels", [])
        if isinstance(ch.get("target"), dict) and "node" in ch["target"]
    }
    ov_animated = {
        ch["target"]["node"]
        for ch in ov_anim.get("channels", [])
        if isinstance(ch.get("target"), dict) and "node" in ch["target"]
    }
    base_map = motion_edit.resolve_rig_map(
        base_doc.gltf,
        candidate_nodes=list(range(len(base_doc.gltf.get("nodes", [])))),
        preferred_nodes=base_animated,
        store=store,
        asset_id=base_asset_id,
        allow_empty=False,
    ).slot_map
    overlay_map = motion_edit.resolve_rig_map(
        ov_doc.gltf,
        candidate_nodes=list(range(len(ov_doc.gltf.get("nodes", [])))),
        preferred_nodes=ov_animated,
        store=store,
        asset_id=overlay_asset_id,
        allow_empty=False,
    ).slot_map
    base_parents, _, base_rest, base_world, _ = motion_edit._build_hierarchy(base_doc.gltf["nodes"])
    _, _, overlay_rest, overlay_world, _ = motion_edit._build_hierarchy(ov_doc.gltf["nodes"])

    allowed_slots, mask_label = _resolve_blend_mask_slots(mask, base_map, base_parents)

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
    blended_count = 0
    for canonical, node in base_map.items():
        if allowed_slots is not None and canonical not in allowed_slots:
            continue
        source = overlay_map.get(canonical)
        if source not in overlay_channels:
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
    out_name = name or f"{Path(base_meta['name']).stem}_blend_{mask_label}.glb"
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"
    origins = store.combined_origin_presets(base_asset_id, overlay_asset_id)
    archived = store.import_bytes(
        glb_bytes,
        out_name,
        source="motion",
        parent_id=base_asset_id,
        operation={"kind": "layer_blend", "clipIndex": clip_index, "baseId": base_asset_id, "overlayId": overlay_asset_id, "mask": mask_label, "weight": weight,
                   **motion_doc.inherited_loop(store, base_asset_id)},
        category=base_meta.get("category") or "character_anim",
        tags=["分层融合", mask_label],
        origin_presets=origins or None,
        skeleton_standard=base_meta.get("skeletonStandard"),
        motion_category=base_meta.get("motionCategory"),
    )
    motion_doc.copy_rig_profile(store, base_asset_id, archived["id"])
    return {"ok": True, "asset": archived, "blendedBones": blended_count}


# ---------------------------------------------------------------------------
# 4. Multi-Clip GLB Packer (Pack multiple retargeted clips into ONE GLB)
# ---------------------------------------------------------------------------
def pack_clips_into_glb(
    store: Store,
    rig_asset_id: str,
    clip_specs: list[dict[str, Any]],
    *,
    name: str | None = None,
    parent_id: str | None = None,
) -> dict[str, Any]:
    """Retarget and pack multiple named animation clips into a SINGLE multi-clip GLB (`animations[]`).

    Clips with a `role` are made fit for a character in a game, see character_set.py. `parent_id` is the asset this one is a
    new version of, when that is not the rig."""
    from . import character_set

    if not clip_specs:
        raise Problem(422, tr("请至少提供一个要打包的动作片段"))
    clip_specs = character_set.check_clips(clip_specs)
    rig_meta = store.asset(rig_asset_id)
    rig_bytes = store.read_asset_bytes(rig_asset_id)
    out_doc = motion_edit._load_glb(rig_bytes)
    out_doc.gltf["animations"] = []

    packed_names: list[str] = []
    clip_loops: dict[str, bool] = {}
    states: list[dict[str, Any]] = []
    warnings: list[str] = []
    origins: set[str] = set(store.origin_presets(rig_asset_id))
    with store.open_asset_path(rig_asset_id) as rig_path:
        for idx, spec in enumerate(clip_specs):
            clip_name, role = spec["name"], spec.get("role")
            raw_left = spec.get("leftHandPose")
            raw_right = spec.get("rightHandPose")
            left_hp = motion_edit.validate_hand_pose(raw_left, f"clips[{idx}].leftHandPose") if raw_left is not None else None
            right_hp = motion_edit.validate_hand_pose(raw_right, f"clips[{idx}].rightHandPose") if raw_right is not None else None
            loop_frames = 6
            source_asset_id: str | None = None
            source_skeleton_standard: str | None = None
            if spec.get("presetId"):
                preset = get_motion_preset(str(spec["presetId"]))
                if preset_store.is_paid_tier(preset.get("tier")):
                    origins.add(preset["assetId"])
                src_p = prepared_clip(preset["id"])
                source_skeleton_standard = preset.get("skeletonStandard")
                cat_hp = preset.get("defaultHandPoses")
                if raw_left is None and cat_hp:
                    left_hp = motion_edit.validate_hand_pose(cat_hp[0], f"clips[{idx}].defaultHandPoses[0]")
                if raw_right is None and cat_hp:
                    right_hp = motion_edit.validate_hand_pose(cat_hp[1], f"clips[{idx}].defaultHandPoses[1]")
                loop_frames = 6 if preset.get("loop", True) else 0
                clip_loops[clip_name] = bool(preset["loop"])
            elif spec.get("assetId"):
                source_asset_id = str(spec["assetId"])
                origins.update(store.origin_presets(source_asset_id))
                src_p = motion_edit.GlbBytes(store.read_asset_bytes(source_asset_id), source_asset_id)
                clip_loops.update({clip_name: loop for loop in motion_doc.inherited_loop(store, source_asset_id).values()})
            else:
                raise AssertionError("check_clips asks for one of the two")
            if role:
                clip_loops[clip_name] = role in character_set.LOOPING
                loop_frames = 6 if clip_loops[clip_name] else 0
            retargeted_bytes = motion_edit.retarget_motion(
                src_p,
                rig_path,
                align_rest_pose=True,
                ground_feet=True,
                loop_blend_frames=loop_frames,
                left_hand_pose=left_hp,
                right_hand_pose=right_hp,
                anti_clip=True,
                store=store,
                source_asset_id=source_asset_id,
                source_skeleton_standard=source_skeleton_standard,
                target_asset_id=rig_asset_id,
            )
            state = None
            if role:
                retargeted_bytes, state, notes = character_set.fit_clip(retargeted_bytes, spec, store=store, rig_id=rig_asset_id)
                states.append(state)
                warnings += notes
            r_doc = motion_edit._load_glb(retargeted_bytes)
            if not r_doc.gltf.get("animations"):
                raise Problem(
                    422,
                    tr("动作片段 {clip} 不包含有效动画通道", clip=clip_name),
                    code="EMPTY_MOTION_CLIP",
                    extra={"clipName": clip_name, "index": idx},
                )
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
            if not new_channels:
                raise Problem(
                    422,
                    tr("动作片段 {clip} 不包含有效动画通道", clip=clip_name),
                    code="EMPTY_MOTION_CLIP",
                    extra={"clipName": clip_name, "index": idx},
                )
            out_doc.gltf["animations"].append({
                "name": clip_name,
                "samplers": new_samplers,
                "channels": new_channels,
            })
            if state:
                character_set.mark(out_doc.gltf["animations"][-1], state)
            packed_names.append(clip_name)
    character_set.check_speeds(states)

    out_name = name or f"{Path(rig_meta['name']).stem}_multiclip.glb"
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"
    archived = store.import_bytes(
        motion_edit._dump_glb(out_doc),
        out_name,
        source="motion",
        parent_id=parent_id or rig_asset_id,
        operation={"kind": "pack_multiclip", "clips": packed_names, "clipLoops": clip_loops},
        category="character_anim",
        tags=["多Clip合集", "已重定向"],
        origin_presets=sorted(origins) or None,
        skeleton_standard=rig_meta.get("skeletonStandard"),
    )
    motion_doc.copy_rig_profile(store, rig_asset_id, archived["id"])
    return {"ok": True, "asset": archived, "clips": packed_names, "warnings": warnings}
