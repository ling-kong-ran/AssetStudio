"""Extract 40 curated single-clip CC0 1.0 humanoid animations from Quaternius UAL1 & UAL2.

Source packs (100% CC0 1.0 Public Domain):
  - .cache/cc0_motions/UAL1_Standard.glb (43 clips, 65 UE5 joints incl. 30 fingers)
  - .cache/cc0_motions/UAL2_Standard.glb (43 clips, 65 UE5 joints incl. 30 fingers)

Outputs:
  - bridges/cc0_motions/<preset_id>.glb (40 lightweight single-clip 30 FPS GLBs,
    clean Y-up Hips root, all 52 canonical humanoid + finger bones preserved!)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core_daemon import motion_edit as me

DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "cc0_motions"
DEFAULT_OUT_DIR = REPO_ROOT / "bridges" / "cc0_motions"

# Map UE5 body bone names -> standard glTF/Mixamo-friendly Humanoid names while
# preserving all 30 finger bones (`index_01_l`..`thumb_03_r`) and leaf tips.
_UE5_TO_HUMANOID_NAMES: dict[str, str] = {
    "pelvis": "Hips",
    "spine_01": "Spine",
    "spine_02": "Spine1",
    "spine_03": "Spine2",
    "neck_01": "Neck",
    "Head": "Head",
    "clavicle_l": "LeftShoulder",
    "upperarm_l": "LeftUpperArm",
    "lowerarm_l": "LeftLowerArm",
    "hand_l": "LeftHand",
    "clavicle_r": "RightShoulder",
    "upperarm_r": "RightUpperArm",
    "lowerarm_r": "RightLowerArm",
    "hand_r": "RightHand",
    "thigh_l": "LeftUpperLeg",
    "calf_l": "LeftLowerLeg",
    "foot_l": "LeftFoot",
    "ball_l": "LeftToeBase",
    "thigh_r": "RightUpperLeg",
    "calf_r": "RightLowerLeg",
    "foot_r": "RightFoot",
    "ball_r": "RightToeBase",
}

# Grounded continuous walk cycles that benefit from subtle (< 6mm) floor-sole clamping
# so stance contact stays completely flat without ankle/toe drift.
_GROUNDED_GAIT_PRESETS: set[str] = {
    "walk_cycle",
    "walk_formal",
    "crouch_sneak_walk",
}

# 40 curated, distinct, non-duplicate CC0 clips: (preset_id, source_pack, source_clip_name)
CC0_CLIP_MANIFEST: tuple[tuple[str, str, str], ...] = (
    # --- 基础移动 (13) ---
    ("casual_idle_breath", "UAL1_Standard.glb", "Idle_Loop"),
    ("walk_cycle", "UAL1_Standard.glb", "Walk_Loop"),
    ("walk_formal", "UAL1_Standard.glb", "Walk_Formal_Loop"),
    ("run_cycle", "UAL1_Standard.glb", "Jog_Fwd_Loop"),
    ("sprint_dash_loop", "UAL1_Standard.glb", "Sprint_Loop"),
    ("crouch_idle", "UAL1_Standard.glb", "Crouch_Idle_Loop"),
    ("crouch_sneak_walk", "UAL1_Standard.glb", "Crouch_Fwd_Loop"),
    ("jump_start", "UAL1_Standard.glb", "Jump_Start"),
    ("jump_land", "UAL1_Standard.glb", "Jump_Land"),
    ("ninja_jump", "UAL2_Standard.glb", "NinjaJump_Start"),
    ("slide_loop", "UAL2_Standard.glb", "Slide_Loop"),
    ("swim_fwd", "UAL1_Standard.glb", "Swim_Fwd_Loop"),
    ("climb_up", "UAL2_Standard.glb", "ClimbUp_1m"),
    # --- 近战格斗 (9) ---
    ("unarmed_punch_combo", "UAL1_Standard.glb", "Punch_Cross"),
    ("punch_jab", "UAL1_Standard.glb", "Punch_Jab"),
    ("melee_hook", "UAL2_Standard.glb", "Melee_Hook"),
    ("sword_idle", "UAL1_Standard.glb", "Sword_Idle"),
    ("sword_slash", "UAL1_Standard.glb", "Sword_Attack"),
    ("sword_3hit_combo", "UAL2_Standard.glb", "Sword_Regular_Combo"),
    ("heavy_greatsword_slam", "UAL2_Standard.glb", "Sword_Heavy_Combo"),
    ("sword_dash", "UAL2_Standard.glb", "Sword_Dash"),
    ("sword_regular_a", "UAL2_Standard.glb", "Sword_Regular_A"),
    # --- 施法远程 (7) ---
    ("staff_idle_breath", "UAL1_Standard.glb", "Spell_Simple_Idle_Loop"),
    ("staff_summon_cast", "UAL1_Standard.glb", "Spell_Simple_Enter"),
    ("fireball_twohand_cast", "UAL1_Standard.glb", "Spell_Simple_Shoot"),
    ("staff_ground_slam", "UAL2_Standard.glb", "OverhandThrow"),
    ("pistol_idle", "UAL1_Standard.glb", "Pistol_Idle_Loop"),
    ("pistol_aim_fire", "UAL1_Standard.glb", "Pistol_Shoot"),
    ("pistol_reload", "UAL1_Standard.glb", "Pistol_Reload"),
    # --- 闪避受击 (7) ---
    ("dodge_roll_forward", "UAL1_Standard.glb", "Roll"),
    ("shield_block_hold", "UAL2_Standard.glb", "Shield_OneShot"),
    ("shield_idle", "UAL2_Standard.glb", "Idle_Shield_Loop"),
    ("shield_dash", "UAL2_Standard.glb", "Shield_Dash"),
    ("hit_stagger_back", "UAL1_Standard.glb", "Hit_Chest"),
    ("hit_knockback", "UAL2_Standard.glb", "Hit_Knockback"),
    ("death_collapse", "UAL1_Standard.glb", "Death01"),
    # --- 互动演绎 (4) ---
    ("lay_to_idle", "UAL2_Standard.glb", "LayToIdle"),
    ("wave_greet", "UAL1_Standard.glb", "Idle_Talking_Loop"),
    ("beach_catwalk_idle", "UAL2_Standard.glb", "Idle_FoldArms_Loop"),
    ("sit_idle_talk", "UAL1_Standard.glb", "Sitting_Talking_Loop"),
)


def _collect_subtree(nodes: list[dict[str, Any]], root_idx: int) -> list[int]:
    order: list[int] = []
    seen: set[int] = set()

    def _dfs(idx: int) -> None:
        if idx in seen or not (0 <= idx < len(nodes)):
            return
        seen.add(idx)
        order.append(idx)
        for ch in nodes[idx].get("children", []):
            _dfs(int(ch))

    _dfs(root_idx)
    return order


def _bake_single_clip_glb(
    src_doc: me._GLBDocument,
    clip_name: str,
    preset_id: str,
    source_pack: str,
    *,
    fps: float = 30.0,
) -> tuple[bytes, dict[str, Any]]:
    src_nodes = src_doc.gltf.get("nodes", [])
    animations = src_doc.gltf.get("animations", [])
    anim_idx = next(
        (i for i, a in enumerate(animations) if a.get("name") == clip_name),
        None,
    )
    if anim_idx is None:
        raise KeyError(f"Animation {clip_name!r} not found in {source_pack}")
    src_anim = animations[anim_idx]

    # Locate the skeleton root (`root` node or skin root)
    root_old_idx = next(
        (i for i, n in enumerate(src_nodes) if n.get("name") == "root"),
        None,
    )
    pelvis_old_idx = next(
        (i for i, n in enumerate(src_nodes) if n.get("name") == "pelvis"),
        None,
    )
    if root_old_idx is None or pelvis_old_idx is None:
        raise ValueError(f"Expected 'root' and 'pelvis' nodes in {source_pack}")

    kept_old_indices = _collect_subtree(src_nodes, root_old_idx)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old_indices)}

    # Bake `root`'s Z-up -> Y-up (-90 deg X) rotation directly into `Hips` (`pelvis`)
    # so Hips translation & rotation live in clean glTF Y-up space!
    root_t, root_q, _root_s = me._node_local_trs(src_nodes[root_old_idx])
    root_rot_mat = me._quat_to_mat3(root_q)

    new_nodes: list[dict[str, Any]] = []
    for old_i in kept_old_indices:
        src_n = src_nodes[old_i]
        raw_name = str(src_n.get("name") or f"Joint_{old_i}")
        new_name = _UE5_TO_HUMANOID_NAMES.get(raw_name, raw_name)
        t, q, s = me._node_local_trs(src_n)
        if old_i == root_old_idx:
            t = np.zeros(3, dtype=np.float64)
            q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            s = np.ones(3, dtype=np.float64)
        elif old_i == pelvis_old_idx:
            t = root_t + root_rot_mat @ t
            q = me._quat_normalize(me._quat_mul(root_q, q))
        node_dict: dict[str, Any] = {
            "name": new_name,
            "translation": [float(v) for v in t],
            "rotation": [float(v) for v in q],
            "scale": [float(v) for v in s],
        }
        new_children = [old_to_new[int(c)] for c in src_n.get("children", []) if int(c) in old_to_new]
        if new_children:
            node_dict["children"] = new_children
        new_nodes.append(node_dict)

    # Compute uniform 30 FPS sample grid
    src_keys = me._animation_times(src_doc, src_anim)
    duration = float(src_keys[-1])
    n_frames = max(2, int(round(duration * fps)) + 1)
    query_times = np.linspace(0.0, duration, n_frames, dtype=np.float64)

    # Index source animation channels
    src_ch_map: dict[tuple[int, str], dict[str, Any]] = {}
    for ch in src_anim.get("channels", []):
        tgt = ch.get("target")
        if isinstance(tgt, dict) and "node" in tgt and tgt.get("path") in ("rotation", "translation"):
            src_ch_map[(int(tgt["node"]), str(tgt["path"]))] = ch

    # Sample `Hips` translation & rotation + all child bone rotations (skip constant root/leaf scale bloat)
    sampled_rots: dict[int, np.ndarray] = {}
    hips_new_idx = old_to_new[pelvis_old_idx]
    hips_trans: np.ndarray | None = None

    for old_i in kept_old_indices:
        if old_i == root_old_idx:
            continue
        new_i = old_to_new[old_i]
        ch_r = src_ch_map.get((old_i, "rotation"))
        if ch_r is not None:
            smp = src_anim["samplers"][int(ch_r["sampler"])]
            qs = me._sample_channel(src_doc, smp, "rotation", query_times)
            if old_i == pelvis_old_idx:
                q_root_batch = np.broadcast_to(root_q, qs.shape)
                qs = me._quat_normalize_batch(me._quat_mul_batch(q_root_batch, qs))
            qs = me._align_quat_hemisphere(qs)
            sampled_rots[new_i] = qs

        if old_i == pelvis_old_idx:
            ch_t = src_ch_map.get((old_i, "translation"))
            if ch_t is not None:
                smp_t = src_anim["samplers"][int(ch_t["sampler"])]
                raw_t = me._sample_channel(src_doc, smp_t, "translation", query_times)
                hips_trans = root_t + (root_rot_mat @ raw_t.T).T
            else:
                hips_trans = np.tile(np.asarray(new_nodes[hips_new_idx]["translation"], dtype=np.float64), (n_frames, 1))

    assert hips_trans is not None

    # Build temporary hierarchy for optional gentle sole-grounding on continuous walk loops
    if preset_id in _GROUNDED_GAIT_PRESETS:
        parents, lts, lqs, _, _ = me._build_hierarchy(new_nodes)
        local_scales = [np.asarray(n["scale"], dtype=np.float64) for n in new_nodes]
        name_to_idx = {n["name"]: i for i, n in enumerate(new_nodes)}
        foot_chain_nodes = [
            name_to_idx[nm]
            for nm in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
            if nm in name_to_idx
        ]
        if foot_chain_nodes:
            # Compute per-frame minimum sole Y
            min_sole = np.full(n_frames, np.inf, dtype=np.float64)
            for fn in foot_chain_nodes:
                chain: list[int] = []
                cur: int | None = fn
                while cur is not None:
                    chain.append(cur)
                    cur = parents.get(cur)
                chain.reverse()
                for fi in range(n_frames):
                    m = np.eye(4, dtype=np.float64)
                    for idx in chain:
                        tv = hips_trans[fi] if idx == hips_new_idx else lts[idx]
                        qv = sampled_rots[idx][fi] if idx in sampled_rots else lqs[idx]
                        m = m @ me._trs_to_mat4(tv, qv, local_scales[idx])
                    if float(m[1, 3]) < min_sole[fi]:
                        min_sole[fi] = float(m[1, 3])
            delta = min_sole - float(min_sole.min())
            if float(delta.max()) > 1e-4 and float(delta.max()) < 0.025:
                # Smooth 3-tap cyclic blend of the sub-centimeter sole floor correction
                sm = delta.copy()
                for _ in range(2):
                    prev_d = np.roll(sm, 1)
                    next_d = np.roll(sm, -1)
                    sm = 0.25 * prev_d + 0.5 * sm + 0.25 * next_d
                # Ensure endpoints match cleanly for seamless loop
                sm[0] = sm[-1] = 0.5 * (sm[0] + sm[-1])
                # Blend 70% smoothed + 30% exact so residual ptp < 3mm while hip velocity stays velvety smooth
                corr = 0.7 * sm + 0.3 * delta
                hips_trans = hips_trans.copy()
                hips_trans[:, 1] -= corr

    # Compute clean inverseBindMatrices from rest-pose world transforms
    _, _, _, _, rest_world_mats = me._build_hierarchy(new_nodes)
    ibm_list = [np.linalg.inv(m).astype(np.float32).reshape((16,), order="F") for m in rest_world_mats]
    ibm_arr = np.stack(ibm_list, axis=0)

    out_gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "AssetStudio CC0 Motion Extractor (Quaternius UAL1/UAL2)",
            "copyright": "CC0 1.0 Public Domain (Quaternius Universal Animation Library)",
            "extras": {
                "presetId": preset_id,
                "sourcePack": source_pack,
                "sourceClip": clip_name,
                "license": "CC0-1.0",
            },
        },
        "scene": 0,
        "scenes": [{"name": preset_id, "nodes": [0]}],
        "nodes": new_nodes,
        "skins": [
            {
                "name": "CC0_Humanoid_52Bone",
                "skeleton": 0,
                "joints": list(range(len(new_nodes))),
            }
        ],
        "buffers": [{"byteLength": 0}],
        "bufferViews": [],
        "accessors": [],
        "animations": [],
    }
    out_doc = me._GLBDocument(gltf=out_gltf, bin_data=bytearray(), has_bin_chunk=True, extra_chunks=[])

    ibm_acc = me._append_float32_accessor(out_doc, ibm_arr, "MAT4")
    out_gltf["skins"][0]["inverseBindMatrices"] = ibm_acc

    time_acc = me._append_float32_accessor(out_doc, query_times, "SCALAR")
    new_samplers: list[dict[str, Any]] = []
    new_channels: list[dict[str, Any]] = []

    # Hips translation track
    t_out_acc = me._append_float32_accessor(out_doc, hips_trans, "VEC3")
    new_samplers.append({"input": time_acc, "output": t_out_acc, "interpolation": "LINEAR"})
    new_channels.append({"sampler": len(new_samplers) - 1, "target": {"node": hips_new_idx, "path": "translation"}})

    # All bone rotation tracks
    for node_i in sorted(sampled_rots.keys()):
        r_out_acc = me._append_float32_accessor(out_doc, sampled_rots[node_i], "VEC4")
        new_samplers.append({"input": time_acc, "output": r_out_acc, "interpolation": "LINEAR"})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": {"node": node_i, "path": "rotation"}})

    out_gltf["animations"].append(
        {
            "name": clip_name,
            "samplers": new_samplers,
            "channels": new_channels,
        }
    )

    glb_bytes = me._dump_glb(out_doc)
    meta = {
        "preset_id": preset_id,
        "source_pack": source_pack,
        "source_clip": clip_name,
        "duration": round(duration, 4),
        "frames": n_frames,
        "joints": len(new_nodes),
        "channels": len(new_channels),
        "bytes": len(glb_bytes),
    }
    return glb_bytes, meta


def extract_all_cc0_motions(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(CC0_CLIP_MANIFEST) == 40, f"Expected 40 curated clips, got {len(CC0_CLIP_MANIFEST)}"
    seen_ids = set()
    seen_sources = set()
    for pid, pack, clip in CC0_CLIP_MANIFEST:
        assert pid not in seen_ids, f"Duplicate preset_id: {pid}"
        assert (pack, clip) not in seen_sources, f"Duplicate source clip: {(pack, clip)}"
        seen_ids.add(pid)
        seen_sources.add((pack, clip))

    loaded_packs: dict[str, me._GLBDocument] = {}
    results: list[dict[str, Any]] = []
    for preset_id, pack_name, clip_name in CC0_CLIP_MANIFEST:
        if pack_name not in loaded_packs:
            pack_path = cache_dir / pack_name
            if not pack_path.is_file():
                raise FileNotFoundError(f"Missing CC0 source pack: {pack_path}")
            loaded_packs[pack_name] = me._load_glb(pack_path)
        glb_bytes, meta = _bake_single_clip_glb(
            loaded_packs[pack_name], clip_name, preset_id, pack_name
        )
        out_path = out_dir / f"{preset_id}.glb"
        out_path.write_bytes(glb_bytes)
        results.append(meta)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 40 curated CC0 single-clip motion GLBs.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    results = extract_all_cc0_motions(args.cache_dir, args.out_dir)
    total_kb = sum(r["bytes"] for r in results) / 1024.0
    min_kb = min(r["bytes"] for r in results) / 1024.0
    max_kb = max(r["bytes"] for r in results) / 1024.0
    print(f"Extracted {len(results)} CC0 single-clip GLBs to {args.out_dir}")
    print(f"Sizes: min={min_kb:.1f} KB, max={max_kb:.1f} KB, total={total_kb:.1f} KB")
    for r in results:
        print(f"  {r['preset_id']:24s} <- {r['source_pack'][:4]}/{r['source_clip']:24s} "
              f"dur={r['duration']:5.2f}s fr={r['frames']:3d} ch={r['channels']:2d} {r['bytes']/1024:5.1f} KB")


if __name__ == "__main__":
    main()
