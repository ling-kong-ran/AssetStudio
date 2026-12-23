"""Commercial Motion Export Pipeline: pure-Python BVH, multi-clip GLB, and headless Blender FBX."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from typing import Any

import numpy as np

from . import motion_doc, motion_edit
from .i18n import tr
from .store import Problem, Store


ALLOWED_EXPORT_FORMATS = frozenset({"bvh", "glb", "fbx"})
ALLOWED_SKELETON_STANDARDS = frozenset({"source", "ue5", "unity", "mixamo"})
_TOKEN_RE = re.compile(r"^[0-9a-f]{16,40}$")
_EXPORT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.(fbx|glb|bvh)$")


SKELETON_STANDARD_MAPS: dict[str, dict[str, str]] = {
    "ue5": dict(motion_edit.SKELETON_STANDARD_MAPS["ue5"]),
    "unity": dict(motion_edit.SKELETON_STANDARD_MAPS["unity"]),
    "mixamo": dict(motion_edit.SKELETON_STANDARD_MAPS["mixamo"]),
    "source": {},
}


def _quat_to_euler_zxy_deg(q: np.ndarray) -> tuple[float, float, float]:
    """Convert glTF quaternion [x, y, z, w] to intrinsic ZXY Euler angles (rz, rx, ry) in degrees.

    Matches BVH `CHANNELS 3 Zrotation Xrotation Yrotation` where R = Rz(rz) @ Rx(rx) @ Ry(ry).
    """
    r = motion_edit._quat_to_mat3(q)
    sx = max(-1.0, min(1.0, float(r[2, 1])))
    rx = math.asin(sx)
    if abs(sx) < 0.99999:
        rz = math.atan2(-float(r[0, 1]), float(r[1, 1]))
        ry = math.atan2(-float(r[2, 0]), float(r[2, 2]))
    else:
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
        ry = 0.0
    return (math.degrees(rz), math.degrees(rx), math.degrees(ry))


def _sanitize_bvh_bone_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"\s+", "_", (raw or "").strip())
    return cleaned or fallback


def _end_site_offset(canonical_name: str | None) -> tuple[float, float, float]:
    if canonical_name == "head":
        return (0.0, 0.14, 0.0)
    if canonical_name in ("left_foot", "right_foot", "left_toes", "right_toes"):
        return (0.0, 0.0, 0.12)
    if canonical_name == "left_hand":
        return (0.10, 0.0, 0.0)
    if canonical_name == "right_hand":
        return (-0.10, 0.0, 0.0)
    return (0.0, 0.06, 0.0)


def _compute_bone_rename_map(
    doc: motion_edit._GLBDocument,
    skeleton_standard: str,
    clip_index: int = 0,
    *,
    store: Store | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    source_skeleton_standard: str | None = None,
) -> dict[str, str]:
    """Map current GLB node/bone names to the requested target skeleton standard."""
    std = str(skeleton_standard or "source").strip().lower()
    if std == "source":
        return {}
    mapping = SKELETON_STANDARD_MAPS.get(std)
    if not mapping:
        raise ValueError(f"Unsupported skeleton_standard: {skeleton_standard!r}")
    anims = doc.gltf.get("animations") or []
    anim = anims[clip_index] if 0 <= clip_index < len(anims) else {}
    animated = {
        ch["target"]["node"]
        for ch in anim.get("channels", [])
        if isinstance(ch.get("target"), dict) and "node" in ch["target"]
    }
    nodes = doc.gltf.get("nodes", [])
    resolved = motion_edit.resolve_rig_map(
        doc.gltf,
        candidate_nodes=list(range(len(nodes))),
        preferred_nodes=animated,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=source_skeleton_standard,
        allow_empty=False,
    )
    rename_map: dict[str, str] = {}
    for canon, node_idx in resolved.slot_map.items():
        target_name = mapping.get(canon)
        if not target_name or not (0 <= node_idx < len(nodes)):
            continue
        raw_name = str(nodes[node_idx].get("name") or "").strip()
        if raw_name and raw_name != target_name:
            rename_map[raw_name] = target_name
    return rename_map


def export_motion_bvh(
    glb_path: Path,
    *,
    skeleton_standard: str = "source",
    fps: float = 30.0,
    root_motion_mode: str = "in_place",
    clip_index: int = 0,
    store: Store | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    source_skeleton_standard: str | None = None,
) -> bytes:
    """Export a glTF/GLB skeletal animation to a standard UTF-8 BVH file."""
    std = str(skeleton_standard or "source").strip().lower()
    if std not in ALLOWED_SKELETON_STANDARDS:
        raise ValueError(f"Unsupported skeleton_standard: {skeleton_standard!r}")
    fps_val = float(fps)
    if not math.isfinite(fps_val) or fps_val < 1.0 or fps_val > 240.0:
        raise ValueError(f"Invalid fps: {fps!r}")
    if root_motion_mode not in ("in_place", "root_motion"):
        raise ValueError(f"Unsupported root_motion_mode: {root_motion_mode!r}")

    rig_kwargs = {
        "store": store,
        "asset_id": asset_id,
        "rig_profile": rig_profile,
        "bone_map": bone_map,
        "skeleton_standard": source_skeleton_standard,
    }

    # Apply root motion mode first so in_place locks XZ and root_motion integrates real locomotion.
    with tempfile.TemporaryDirectory(prefix="as_bvh_prep_") as tmp_str:
        prep_path = Path(tmp_str) / "prepared.glb"
        prep_bytes = motion_edit.stylize_motion(
            Path(glb_path),
            root_motion_mode=root_motion_mode,
            clip_index=int(clip_index),
            **rig_kwargs,
        )
        prep_path.write_bytes(prep_bytes)
        doc = motion_edit._load_glb(prep_path)

    clip = motion_edit._SampledClip(
        doc,
        int(clip_index),
        fps_val,
        required_slots=("hips",),
        **rig_kwargs,
    )
    nodes = clip.nodes
    parents, local_ts, _, _, _ = motion_edit._build_hierarchy(nodes)
    node_to_canon = {node_idx: canon for canon, node_idx in clip.rig.items()}

    root_idx = clip.rig["hips"]

    # Collect skeleton joints reachable under root_idx
    relevant = set(clip.rig.values()) | set(motion_edit._collect_skin_joints(doc.gltf)) | {
        node for node, path in clip.channels if path in ("rotation", "translation")
    }
    # Ensure ancestors between relevant joints and root_idx are included
    included: set[int] = {root_idx}
    for j in list(relevant):
        cur: int | None = j
        chain: list[int] = []
        while cur is not None:
            chain.append(cur)
            if cur == root_idx:
                included.update(chain)
                break
            cur = parents.get(cur)

    children_map: dict[int, list[int]] = {i: [] for i in included}
    for i in sorted(included):
        if i == root_idx:
            continue
        p = parents.get(i)
        if p in children_map:
            children_map[p].append(i)

    std_map = SKELETON_STANDARD_MAPS[std]
    used_names: set[str] = set()
    bvh_name_of: dict[int, str] = {}
    for idx in sorted(included):
        canon = node_to_canon.get(idx)
        raw = str(nodes[idx].get("name") or f"Joint_{idx}")
        desired = std_map.get(canon, raw) if canon else raw
        base = _sanitize_bvh_bone_name(desired, f"Joint_{idx}")
        cand = base
        suffix = 1
        while cand in used_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_names.add(cand)
        bvh_name_of[idx] = cand

    lines: list[str] = ["HIERARCHY"]
    traversal_order: list[int] = []

    def _emit_joint(idx: int, depth: int) -> None:
        indent = "  " * depth
        is_root = idx == root_idx
        traversal_order.append(idx)
        lines.append(f"{indent}{'ROOT' if is_root else 'JOINT'} {bvh_name_of[idx]}")
        lines.append(f"{indent}{{")
        off = np.zeros(3, dtype=np.float64) if is_root else local_ts[idx]
        lines.append(f"{indent}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if is_root:
            lines.append(f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{indent}  CHANNELS 3 Zrotation Xrotation Yrotation")
        kids = children_map.get(idx, [])
        if kids:
            for k in kids:
                _emit_joint(k, depth + 1)
        else:
            eo = _end_site_offset(node_to_canon.get(idx))
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET {eo[0]:.6f} {eo[1]:.6f} {eo[2]:.6f}")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")

    _emit_joint(root_idx, 0)

    n_frames = len(clip.times)
    frame_time = 1.0 / fps_val
    lines.append("MOTION")
    lines.append(f"Frames: {n_frames}")
    lines.append(f"Frame Time: {frame_time:.6f}")

    # Pre-sample tracks for all joints in traversal order
    root_trans = clip.track(root_idx, "translation")
    rot_tracks = {idx: clip.track(idx, "rotation") for idx in traversal_order}

    for f in range(n_frames):
        vals: list[str] = []
        for idx in traversal_order:
            if idx == root_idx:
                t = root_trans[f]
                vals.extend((f"{float(t[0]):.6f}", f"{float(t[1]):.6f}", f"{float(t[2]):.6f}"))
            rz, rx, ry = _quat_to_euler_zxy_deg(rot_tracks[idx][f])
            vals.extend((f"{rz:.4f}", f"{rx:.4f}", f"{ry:.4f}"))
        lines.append(" ".join(vals))

    return ("\n".join(lines) + "\n").encode("utf-8")


def _rename_glb_nodes(glb_path: Path, rename_map: dict[str, str]) -> bytes:
    doc = motion_edit._load_glb(glb_path)
    if not rename_map:
        return motion_edit._dump_glb(doc)
    for node in doc.gltf.get("nodes", []):
        old = node.get("name")
        if isinstance(old, str) and old in rename_map:
            node["name"] = rename_map[old]
    return motion_edit._dump_glb(doc)


def _merge_glbs_into_multiclip(
    clip_entries: list[tuple[str, Path]],
    base_rig_path: Path,
    *,
    bone_map: dict[str, str] | None = None,
    rig_profile: dict[str, Any] | None = None,
    retarget_all: bool = False,
    store: Store | None = None,
    target_asset_id: str | None = None,
    target_skeleton_standard: str | None = None,
    source_specs: list[dict[str, Any]] | None = None,
) -> bytes:
    """Pack multiple single-clip GLBs into one multi-clip GLB on `base_rig_path`."""
    out_doc = motion_edit._load_glb(base_rig_path)
    out_doc.gltf["animations"] = []
    out_node_count = len(out_doc.gltf.get("nodes", []))

    with tempfile.TemporaryDirectory(prefix="as_exp_pack_") as tmp_str:
        tmp = Path(tmp_str)
        for idx, (clip_name, src_path) in enumerate(clip_entries):
            src_spec = (source_specs[idx] if source_specs and idx < len(source_specs) else {}) or {}
            if retarget_all or idx > 0:
                ret_bytes = motion_edit.retarget_motion(
                    src_path,
                    base_rig_path,
                    align_rest_pose=True,
                    ground_feet=True,
                    loop_blend_frames=0,
                    bone_map=bone_map,
                    rig_profile=rig_profile,
                    store=store,
                    source_asset_id=src_spec.get("asset_id"),
                    source_rig_profile=src_spec.get("rig_profile"),
                    source_skeleton_standard=src_spec.get("skeleton_standard"),
                    target_asset_id=target_asset_id,
                    target_skeleton_standard=target_skeleton_standard,
                )
                ret_path = tmp / f"ret_{idx}.glb"
                ret_path.write_bytes(ret_bytes)
                r_doc = motion_edit._load_glb(ret_path)
            else:
                r_doc = motion_edit._load_glb(src_path)

            anims = r_doc.gltf.get("animations") or []
            if not anims:
                raise ValueError(f"Clip {clip_name!r} contains no animations to pack")
            r_anim = anims[0]
            new_samplers: list[dict[str, Any]] = []
            new_channels: list[dict[str, Any]] = []
            for ch_idx, ch in enumerate(r_anim.get("channels", [])):
                target = ch.get("target")
                if not isinstance(target, dict) or "node" not in target:
                    continue
                target_node = int(target["node"])
                if not (0 <= target_node < out_node_count):
                    raise ValueError(
                        f"Clip {clip_name!r} channel {ch_idx} targets out-of-range node {target_node} "
                        f"(base rig has {out_node_count} nodes)"
                    )
                smp = r_anim["samplers"][int(ch["sampler"])]
                t_arr = motion_edit._read_accessor(r_doc, int(smp["input"])).reshape(-1).astype(np.float32)
                raw_out = motion_edit._read_accessor(r_doc, int(smp["output"]))
                acc_type = r_doc.gltf["accessors"][int(smp["output"])]["type"]
                in_acc = motion_edit._append_float32_accessor(out_doc, t_arr, "SCALAR")
                out_acc = motion_edit._append_float32_accessor(out_doc, raw_out.astype(np.float32), acc_type)
                s_idx = len(new_samplers)
                new_samplers.append({
                    "input": in_acc,
                    "output": out_acc,
                    "interpolation": smp.get("interpolation", "LINEAR"),
                })
                new_channels.append({"sampler": s_idx, "target": dict(target)})

            if not new_channels:
                raise ValueError(f"Clip {clip_name!r} has no valid animation channels to pack")
            out_doc.gltf["animations"].append({
                "name": clip_name,
                "samplers": new_samplers,
                "channels": new_channels,
            })

    if not out_doc.gltf["animations"]:
        raise ValueError("No valid animations available to pack for export")
    return motion_edit._dump_glb(out_doc)


def _ascii_export_slug(raw: str | None, fallback: str = "motion_export") -> str:
    text = (raw or "").strip()
    if text:
        text = Path(text).stem
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    if not slug or not re.match(r"^[A-Za-z0-9]", slug):
        slug = fallback
    return slug[:64]


def _exports_root(store: Store) -> Path:
    root = (Path(store.root).resolve() / "production" / "exports")
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_export_file(store: Store, token: str, filename: str) -> Path:
    """Safely validate and resolve a short-lived exported motion download path."""
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        raise Problem(400, tr("无效的导出凭证"))
    if (
        not isinstance(filename, str)
        or ".." in filename
        or "/" in filename
        or "\\" in filename
        or not _EXPORT_FILENAME_RE.fullmatch(filename)
    ):
        raise Problem(400, tr("无效的导出文件名"))
    root = _exports_root(store).resolve()
    target = (root / token / filename).resolve()
    if root not in target.parents or target.parent.parent != root:
        raise Problem(400, tr("非法的导出文件路径"))
    if not target.is_file():
        raise Problem(404, tr("导出文件不存在或已过期"))
    return target


def export_motion_package(
    store: Store,
    *,
    motion_ids: list[str],
    fmt: str = "fbx",
    skeleton_standard: str = "source",
    fps: int = 30,
    root_motion_mode: str = "in_place",
    only_animation: bool = False,
    model_id: str | None = None,
    name: str | None = None,
    expected_credits: int | None = None,
) -> dict[str, Any]:
    """Export one or more motion clips to commercial BVH, GLB, or FBX (via headless Blender)."""
    from . import production

    clean_fmt = str(fmt or "fbx").strip().lower()
    if clean_fmt not in ALLOWED_EXPORT_FORMATS:
        raise Problem(422, tr("不支持的导出格式：{fmt}（可选：fbx / glb / bvh）", fmt=fmt))
    clean_std = str(skeleton_standard or "source").strip().lower()
    if clean_std not in ALLOWED_SKELETON_STANDARDS:
        raise Problem(422, tr("不支持的骨骼命名标准：{standard}（可选：source / ue5 / unity / mixamo）", standard=skeleton_standard))
    if root_motion_mode not in ("in_place", "root_motion"):
        raise Problem(422, tr("不支持的根运动模式：{mode}", mode=root_motion_mode))
    fps_int = max(15, min(120, int(fps)))
    if not motion_ids:
        raise Problem(422, tr("请至少选择一个动作资产进行导出"))

    from contextlib import ExitStack

    # Validate access (including live cloud grants for protected assets) upfront before creating export directories.
    source_meta: list[tuple[str, str]] = []
    for mid in motion_ids:
        meta = store.check_asset_access(mid)
        clip_label = Path(str(meta.get("name") or mid)).stem[:48]
        source_meta.append((mid, clip_label))

    if model_id:
        store.check_asset_access(model_id)
    from .presets import paid_export

    gate_assets = [mid for mid, _ in source_meta] + ([model_id] if model_id else [])
    export_auth = paid_export.authorize_export(
        store,
        target=f"motion_{clean_fmt}",
        asset_ids=gate_assets,
        expected_credits=expected_credits,
    )
    rig_profile = motion_doc.load_rig_profile(store, model_id) if model_id else None

    token = secrets.token_hex(12)
    base_slug = _ascii_export_slug(name or source_meta[0][1], "motion_export")
    std_suffix = "" if clean_std == "source" else f"_{clean_std}"
    filename = f"{base_slug}{std_suffix}_{fps_int}fps.{clean_fmt}"

    exports_dir = _exports_root(store) / token
    exports_dir.mkdir(parents=True, exist_ok=True)
    final_path = exports_dir / filename

    tmp_dir = Path(tempfile.mkdtemp(prefix="as_export_", dir=str(store.stage)))
    try:
        with ExitStack() as stack:
            sources: list[tuple[str, str, Path]] = [
                (mid, clip_label, stack.enter_context(store.open_asset_path(mid)))
                for mid, clip_label in source_meta
            ]
            model_path = stack.enter_context(store.open_asset_path(model_id)) if model_id else None
            # Step 1: Prepare each clip (root_motion_mode + target FPS)
            prepared_entries: list[tuple[str, Path]] = []
            source_specs: list[dict[str, Any]] = []
            for idx, (mid, clip_label, src_path) in enumerate(sources):
                styled = motion_edit.stylize_motion(
                    src_path,
                    root_motion_mode=root_motion_mode,
                    clip_index=0,
                    store=store,
                    asset_id=mid,
                )
                st_path = tmp_dir / f"styled_{idx}.glb"
                st_path.write_bytes(styled)
                resampled = motion_edit.resample_motion_fps(st_path, target_fps=float(fps_int), clip_index=0)
                rs_path = tmp_dir / f"resampled_{idx}.glb"
                rs_path.write_bytes(resampled)
                prepared_entries.append((clip_label, rs_path))
                source_specs.append({"asset_id": mid})

            # Step 2: Retarget onto optional model_id and/or batch-pack multiple clips
            final_asset_id: str | None = model_id or sources[0][0]
            if model_path is not None:
                packed_bytes = _merge_glbs_into_multiclip(
                    prepared_entries,
                    model_path,
                    rig_profile=rig_profile,
                    retarget_all=True,
                    store=store,
                    target_asset_id=model_id,
                    source_specs=source_specs,
                )
                prepared_glb = tmp_dir / "prepared_final.glb"
                prepared_glb.write_bytes(packed_bytes)
            elif len(prepared_entries) > 1:
                packed_bytes = _merge_glbs_into_multiclip(
                    prepared_entries,
                    prepared_entries[0][1],
                    retarget_all=False,
                    store=store,
                    target_asset_id=sources[0][0],
                    source_specs=source_specs,
                )
                prepared_glb = tmp_dir / "prepared_final.glb"
                prepared_glb.write_bytes(packed_bytes)
            else:
                prepared_glb = prepared_entries[0][1]

        # Step 3: Emit requested format
        licence_fields = export_auth.manifest_fields()
        if clean_fmt == "bvh":
            bvh_bytes = export_motion_bvh(
                prepared_glb,
                skeleton_standard=clean_std,
                fps=float(fps_int),
                root_motion_mode=root_motion_mode,
                clip_index=0,
                store=store,
                asset_id=final_asset_id,
            )
            final_path.write_bytes(export_auth.apply_export_bytes(bvh_bytes, family="motion"))
        elif clean_fmt == "glb":
            if clean_std != "source":
                doc = motion_edit._load_glb(prepared_glb)
                rename_map = _compute_bone_rename_map(doc, clean_std, clip_index=0, store=store, asset_id=final_asset_id)
                final_path.write_bytes(export_auth.stamp_glb_bytes(_rename_glb_nodes(prepared_glb, rename_map), family="motion"))
            else:
                final_path.write_bytes(export_auth.stamp_glb_bytes(prepared_glb.read_bytes(), family="motion"))
        else:
            # FBX via local headless Blender bridge
            doc = motion_edit._load_glb(prepared_glb)
            rename_map = _compute_bone_rename_map(doc, clean_std, clip_index=0, store=store, asset_id=final_asset_id)
            cfg_path = tmp_dir / "fbx_cfg.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "inputGlb": str(prepared_glb),
                        "outputFbx": str(final_path),
                        "skeletonStandard": clean_std,
                        "onlyAnimation": bool(only_animation),
                        "fps": fps_int,
                        "boneRenameMap": rename_map,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            production._run_blender_script(
                "blender_export_fbx.py",
                [str(cfg_path)],
                cwd=tmp_dir,
                error_prefix=tr("Blender FBX 导出"),
                timeout=180.0,
            )
            if not final_path.is_file() or final_path.stat().st_size == 0:
                raise production.ProductionError(tr("FBX 导出未生成有效文件"))

        return {
            "ok": True,
            **licence_fields,
            "format": clean_fmt,
            "skeletonStandard": clean_std,
            "fps": fps_int,
            "rootMotionMode": root_motion_mode,
            "onlyAnimation": bool(only_animation),
            "clipCount": len(prepared_entries),
            "token": token,
            "filename": filename,
            "sizeBytes": final_path.stat().st_size,
            "downloadUrl": f"/production/motion/export-file/{token}/{filename}",
        }
    except Exception:
        shutil.rmtree(exports_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
