"""Comprehensive tests for 52-bone retargeting, rest-pose-aware hand poses, and torso anti-clipping."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_daemon import motion_edit as me, motion_library, production
from core_daemon.store import Store, inspect_glb

# Catalogue clips from the in-process cloud, written by _cc0_clips as plain copies for the file-based helpers.
CC0_PUNCH_PATH = CC0_WALK_PATH = CC0_IDLE_PATH = Path()


@pytest.fixture(autouse=True)
def _cc0_clips(preset_login, tmp_path):
    global CC0_PUNCH_PATH, CC0_WALK_PATH, CC0_IDLE_PATH
    folder = tmp_path / "cc0"
    folder.mkdir()
    paths = []
    for pid in ("unarmed_punch_combo", "walk_cycle", "casual_idle_breath"):
        path = folder / f"{pid}.glb"
        path.write_bytes(motion_library.load_preset_glb_bytes(pid))
        paths.append(path)
    CC0_PUNCH_PATH, CC0_WALK_PATH, CC0_IDLE_PATH = paths


def _make_apose_52bone_rig(out_path: Path) -> Path:
    """Create a clean, deterministic 52-bone A-pose target rig derived from the CC0 skeleton
    (with arms lowered 40 deg into A-pose and palms rotated 35 deg inward — testing rest-pose alignment!)."""
    doc = me._load_glb(CC0_IDLE_PATH)
    del doc.gltf["animations"]
    nodes = doc.gltf["nodes"]
    p_of, _, lqs, wqs, _ = me._build_hierarchy(nodes)
    name_to_idx = {n.get("name"): i for i, n in enumerate(nodes)}

    # Rotate arms into A-pose + roll forearms inward so rest pose differs strongly from T-pose source
    for name, euler in (
        ("LeftUpperArm", (0.0, 0.0, -42.0)),
        ("RightUpperArm", (0.0, 0.0, 42.0)),
        ("LeftLowerArm", (25.0, 0.0, -10.0)),
        ("RightLowerArm", (25.0, 0.0, 10.0)),
    ):
        idx = name_to_idx[name]
        q_w = me._euler_xyz_deg_to_quat(*euler)
        pq = wqs[p_of[idx]]
        q_loc = me._quat_normalize(me._quat_mul(me._quat_mul(me._quat_conj(pq), q_w), pq))
        nodes[idx]["rotation"] = [float(v) for v in me._quat_normalize(me._quat_mul(q_loc, lqs[idx]))]

    out_path.write_bytes(me._dump_glb(doc))
    inspect_glb(out_path)
    return out_path


def _measure_hand_fk(glb_path: Path, frame_idx: int = 10) -> dict[str, dict[str, dict[str, float]]]:
    """Run full FK on a 52-bone GLB and return fingertip/DIP distances to palm center & palm_in projections."""
    doc = me._load_glb(glb_path)
    clip = me._SampledClip(doc, 0, 30.0, skeleton_standard="quaternius_ual")
    world: dict[int, np.ndarray] = {}

    def visit(n: int) -> np.ndarray:
        if n not in world:
            tracks = [clip.track(n, path) for path in ("translation", "rotation", "scale")]
            local = np.stack([me._trs_to_mat4(*trs) for trs in zip(*tracks)])
            pa = clip.parents.get(n)
            world[n] = local if pa is None else visit(pa) @ local
        return world[n]

    for n in range(len(clip.nodes)):
        visit(n)

    children_of: dict[int, list[int]] = {}
    for ch, pa in clip.parents.items():
        children_of.setdefault(pa, []).append(ch)

    fi = min(frame_idx, len(clip.times) - 1)
    result: dict[str, dict[str, dict[str, float]]] = {}
    for side in ("left", "right"):
        h = world[clip.rig[f"{side}_hand"]][fi, :3, 3]
        m1 = world[clip.rig[f"{side}_middle_1"]][fi, :3, 3]
        i1 = world[clip.rig[f"{side}_index_1"]][fi, :3, 3]
        p1 = world[clip.rig[f"{side}_little_1"]][fi, :3, 3]
        palm_center = 0.5 * (h + m1)
        fwd = m1 - h
        fwd = fwd / float(np.linalg.norm(fwd))
        across = p1 - i1
        across = across / float(np.linalg.norm(across))
        palm_in = np.cross(across, fwd) if side == "left" else np.cross(fwd, across)
        palm_in = palm_in / float(np.linalg.norm(palm_in))

        side_out: dict[str, dict[str, float]] = {}
        for finger in ("thumb", "index", "middle", "ring", "little"):
            n3 = clip.rig[f"{side}_{finger}_3"]
            p3 = world[n3][fi, :3, 3]
            leaves = children_of.get(n3, [])
            if leaves:
                tip = world[leaves[0]][fi, :3, 3]
            else:
                r3 = world[n3][fi, :3, :3]
                bone_y = r3[:, 1] / max(1e-6, float(np.linalg.norm(r3[:, 1])))
                tip = p3 + 0.020 * bone_y
            # Local metacarpal palm reference for pinky/index fair distance as well as central palm_center
            n1 = clip.rig[f"{side}_{finger}_1"]
            f_palm = 0.5 * (h + world[n1][fi, :3, 3])
            side_out[finger] = {
                "dist_p3_palm": float(np.linalg.norm(p3 - palm_center)),
                "dist_tip_palm": float(np.linalg.norm(tip - palm_center)),
                "dist_tip_local_palm": float(np.linalg.norm(tip - f_palm)),
                "p3_palm_in_proj": float(np.dot(p3 - m1, palm_in)),
                "palm_in_proj": float(np.dot(tip - m1, palm_in)),
            }
        result[side] = side_out
    return result


def test_hand_pose_presets_and_no_name_inference(tmp_path: Path):
    assert me.HAND_POSE_PRESETS == (
        "source",
        "relaxed",
        "fist",
        "weapon_grip",
        "open_wave",
        "cast_claw",
        "point",
        "bow_draw",
        "gun_trigger",
    )
    assert not hasattr(me, "infer_default_hand_poses")
    # Counterexample: retargeting a clip named "unarmed_punch_combo" with no explicit hand pose
    # must leave finger tracks unmodified (never inferred as fist from clip name).
    target_rig = _make_apose_52bone_rig(tmp_path / "apose_no_infer.glb")
    out_none = tmp_path / "punch_no_hand_pose.glb"
    out_none.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    out_source = tmp_path / "punch_explicit_source.glb"
    out_source.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            left_hand_pose="source",
            right_hand_pose="source",
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    out_open = tmp_path / "punch_explicit_open.glb"
    out_open.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            left_hand_pose="open_wave",
            right_hand_pose="open_wave",
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    m_none = _measure_hand_fk(out_none, frame_idx=15)
    m_source = _measure_hand_fk(out_source, frame_idx=15)
    m_open = _measure_hand_fk(out_open, frame_idx=15)
    assert m_none["right"]["middle"]["dist_tip_palm"] == pytest.approx(
        m_source["right"]["middle"]["dist_tip_palm"], abs=1e-5
    )
    assert m_open["right"]["middle"]["dist_tip_palm"] > m_none["right"]["middle"]["dist_tip_palm"] + 0.05


def test_52bone_mapping_and_apose_retarget_hand_poses(tmp_path: Path):
    target_rig = _make_apose_52bone_rig(tmp_path / "apose_52bone.glb")
    src_doc = me._load_glb(CC0_PUNCH_PATH)
    src_map = me.resolve_rig_map(
        src_doc.gltf,
        candidate_nodes=me._collect_skin_joints(src_doc.gltf),
        skeleton_standard="quaternius_ual",
    ).slot_map
    assert len(src_map) == 52, f"Expected all 52 canonical humanoid+finger bones, got {len(src_map)}"

    # Retarget with fist vs open_wave vs point
    fist_p = tmp_path / "fist.glb"
    fist_p.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            left_hand_pose="fist",
            right_hand_pose="fist",
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    inspect_glb(fist_p)

    open_p = tmp_path / "open.glb"
    open_p.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            left_hand_pose="open_wave",
            right_hand_pose="open_wave",
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    inspect_glb(open_p)

    point_p = tmp_path / "point.glb"
    point_p.write_bytes(
        me.retarget_motion(
            CC0_PUNCH_PATH,
            target_rig,
            left_hand_pose="relaxed",
            right_hand_pose="point",
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    inspect_glb(point_p)

    # Verify all 52 canonical bones received rotation channels
    fist_doc = me._load_glb(fist_p)
    anim = fist_doc.gltf["animations"][0]
    rot_nodes = {ch["target"]["node"] for ch in anim["channels"] if ch["target"]["path"] == "rotation"}
    assert len(rot_nodes) >= 52

    m_fist = _measure_hand_fk(fist_p, frame_idx=15)
    m_open = _measure_hand_fk(open_p, frame_idx=15)
    m_point = _measure_hand_fk(point_p, frame_idx=15)

    for side in ("left", "right"):
        for f in ("index", "middle", "ring"):
            # Fist fingertips curl tightly INWARD toward palm center (< 0.06m) and NEVER backward!
            assert m_fist[side][f]["dist_tip_palm"] < 0.06, f"{side} {f} fist too open: {m_fist[side][f]}"
            assert m_fist[side][f]["p3_palm_in_proj"] > 0.015, f"{side} {f} PIP/DIP curled backward: {m_fist[side][f]}"
            # Open wave stays extended far from palm center (> 2x fist distance!)
            assert m_open[side][f]["dist_tip_palm"] > m_fist[side][f]["dist_tip_palm"] + 0.05
        # Pinky local-palm curl check
        assert m_fist[side]["little"]["dist_tip_local_palm"] < 0.06
        assert m_fist[side]["little"]["p3_palm_in_proj"] > 0.015

    # Point pose: right index extended straight while middle/ring curled tight
    assert m_point["right"]["index"]["dist_tip_palm"] > 0.10
    assert m_point["right"]["middle"]["dist_tip_palm"] < 0.06
    assert m_point["right"]["ring"]["dist_tip_palm"] < 0.06


def test_standalone_apply_hand_pose_to_glb_all_presets(tmp_path: Path):
    for preset in ("relaxed", "fist", "weapon_grip", "open_wave", "cast_claw", "point", "bow_draw", "gun_trigger"):
        out_p = tmp_path / f"pose_{preset}.glb"
        out_p.write_bytes(
            me.apply_hand_pose_to_glb(
                CC0_WALK_PATH,
                left_pose=preset,
                right_pose=preset,
                skeleton_standard="quaternius_ual",
            )
        )
        inspect_glb(out_p)
        doc = me._load_glb(out_p)
        for ch in doc.gltf["animations"][0]["channels"]:
            smp = doc.gltf["animations"][0]["samplers"][ch["sampler"]]
            vals = me._read_accessor(doc, smp["output"])
            assert np.all(np.isfinite(vals))
            if ch["target"]["path"] == "rotation":
                np.testing.assert_allclose(np.linalg.norm(vals, axis=1), 1.0, atol=1e-3)


def test_torso_capsule_anti_clipping_deflects_penetrating_arm(tmp_path: Path):
    target_rig = _make_apose_52bone_rig(tmp_path / "target_rig.glb")

    # Build a 15-frame clip where LeftUpperArm drives straight into the chest cavity
    clip_p = tmp_path / "chest_clip.glb"
    clip_p.write_bytes(
        me.trim_and_loop_motion(
            CC0_IDLE_PATH,
            start_frame=0,
            end_frame=14,
            skeleton_standard="quaternius_ual",
        )
    )
    doc = me._load_glb(clip_p)
    nodes = doc.gltf["nodes"]
    anim = doc.gltf["animations"][0]
    p_of, _, lqs, wqs, _ = me._build_hierarchy(nodes)
    lu_idx = next(i for i, n in enumerate(nodes) if n.get("name") == "LeftUpperArm")

    # World-space rotation plunging +X left arm diagonally inward into the chest (-0.5, -0.7, +0.5)
    q_in = me._quat_from_to(np.array([1.0, 0.0, 0.0]), np.array([-0.5, -0.7, 0.5]))
    pq = wqs[p_of[lu_idx]]
    q_loc_pre = me._quat_mul(me._quat_mul(me._quat_conj(pq), q_in), pq)
    q_clip = me._quat_normalize(me._quat_mul(q_loc_pre, lqs[lu_idx]))
    for ch in anim["channels"]:
        if ch["target"]["node"] == lu_idx and ch["target"]["path"] == "rotation":
            smp = anim["samplers"][ch["sampler"]]
            qs = me._read_accessor(doc, smp["output"])
            for k in range(3, 12):
                qs[k] = q_clip
            smp["output"] = me._append_float32_accessor(doc, qs, "VEC4")
    clip_p.write_bytes(me._dump_glb(doc))

    off_p = tmp_path / "off.glb"
    on_p = tmp_path / "on.glb"
    off_p.write_bytes(
        me.retarget_motion(
            clip_p,
            target_rig,
            anti_clip=False,
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    on_p.write_bytes(
        me.retarget_motion(
            clip_p,
            target_rig,
            anti_clip=True,
            source_skeleton_standard="quaternius_ual",
            target_skeleton_standard="quaternius_ual",
        )
    )
    inspect_glb(on_p)

    def _min_torso_ellipsoid(path: Path) -> float:
        c = me._SampledClip(me._load_glb(path), 0, 30.0, skeleton_standard="quaternius_ual")
        pos = me._positions(c, c.world())
        sw = 0.5 * float(np.linalg.norm(
            c.rest_world[c.rig["left_upper_arm"]][:3, 3] - c.rest_world[c.rig["right_upper_arm"]][:3, 3]
        ))
        th = float(np.linalg.norm(
            c.rest_world[c.rig["upper_chest"]][:3, 3] - c.rest_world[c.rig["hips"]][:3, 3]
        ))
        rx, rz, ry = 0.72 * sw, 0.62 * sw, 0.52 * th + 0.04
        vals = []
        for fi in range(len(c.times)):
            up = pos["upper_chest"][fi] - pos["hips"][fi]
            up /= np.linalg.norm(up)
            lv = pos["left_upper_arm"][fi] - pos["right_upper_arm"][fi]
            lv = lv - float(np.dot(lv, up)) * up
            lv /= np.linalg.norm(lv)
            fv = np.cross(lv, up)
            fv /= np.linalg.norm(fv)
            ctr = 0.5 * (pos["hips"][fi] + pos["upper_chest"][fi])
            for a in (0.0, 0.5, 1.0):
                pt = (1.0 - a) * pos["left_lower_arm"][fi] + a * pos["left_hand"][fi]
                dv = pt - ctr
                vals.append(float(np.sqrt(
                    (np.dot(dv, lv) / rx) ** 2 + (np.dot(dv, up) / ry) ** 2 + (np.dot(dv, fv) / rz) ** 2
                )))
        return min(vals)

    e_off = _min_torso_ellipsoid(off_p)
    e_on = _min_torso_ellipsoid(on_p)
    assert e_off < 0.90, f"Synthetic test should clip torso when anti_clip=False, got e={e_off:.3f}"
    assert e_on >= 0.98, f"Expected anti_clip=True to clear torso (e>=0.98), got e={e_on:.3f}"


def test_bundled_mannequin_52bone_fist_and_open_wave_retarget(tmp_path: Path):
    """Run 52-bone fist/open_wave/grounding checks against the repo's bundled female mannequin (no host-only paths)."""
    store = Store(tmp_path / "store")
    man_path = production.find_mannequin_glb("female")
    man_asset = store.import_path(
        man_path,
        source="local",
        name="Demo_Mannequin.glb",
        skeleton_standard="assetstudio_mannequin",
    )
    res = motion_library.generate_preset_motion(
        store,
        "unarmed_punch_combo",
        target_model_id=man_asset["id"],
        left_hand_pose="fist",
        right_hand_pose="fist",
    )
    assert res["ok"] is True
    ret_path = store.asset_path(res["asset"]["id"])
    inspect_glb(ret_path)

    # Confirm all 52 canonical humanoid+finger bones animated on the bundled mannequin
    doc = me._load_glb(ret_path)
    anim = doc.gltf["animations"][0]
    rot_nodes = {ch["target"]["node"] for ch in anim["channels"] if ch["target"]["path"] == "rotation"}
    assert len(rot_nodes) >= 52

    # Compare fist curl against open_wave on the exact same mannequin
    open_p = tmp_path / "mannequin_open.glb"
    open_p.write_bytes(
        me.apply_hand_pose_to_glb(
            ret_path,
            left_pose="open_wave",
            right_pose="open_wave",
            skeleton_standard="assetstudio_mannequin",
        )
    )

    def _measure_mannequin(glb_p: Path, fi: int = 15) -> dict[str, dict[str, dict[str, float]]]:
        d = me._load_glb(glb_p)
        c = me._SampledClip(d, 0, 30.0, skeleton_standard="assetstudio_mannequin")
        w: dict[int, np.ndarray] = {}

        def _v(n: int) -> np.ndarray:
            if n not in w:
                tracks = [c.track(n, path) for path in ("translation", "rotation", "scale")]
                local = np.stack([me._trs_to_mat4(*trs) for trs in zip(*tracks)])
                pa = c.parents.get(n)
                w[n] = local if pa is None else _v(pa) @ local
            return w[n]

        for n in range(len(c.nodes)):
            _v(n)
        idx_f = min(fi, len(c.times) - 1)
        out: dict[str, dict[str, dict[str, float]]] = {}
        for side in ("left", "right"):
            h = w[c.rig[f"{side}_hand"]][idx_f, :3, 3]
            m1 = w[c.rig[f"{side}_middle_1"]][idx_f, :3, 3]
            palm_c = 0.5 * (h + m1)
            side_out: dict[str, dict[str, float]] = {}
            for finger in ("index", "middle", "ring", "little"):
                p3 = w[c.rig[f"{side}_{finger}_3"]][idx_f, :3, 3]
                side_out[finger] = {"dist_p3_palm": float(np.linalg.norm(p3 - palm_c))}
            out[side] = side_out
        return out

    m_fist = _measure_mannequin(ret_path, fi=15)
    m_open = _measure_mannequin(open_p, fi=15)
    for side in ("left", "right"):
        for finger in ("index", "middle", "ring", "little"):
            assert m_fist[side][finger]["dist_p3_palm"] < m_open[side][finger]["dist_p3_palm"] - 0.015, (
                f"{side} {finger} fist should be significantly curled vs open_wave: "
                f"fist={m_fist[side][finger]}, open={m_open[side][finger]}"
            )

    # Verify full-body floor clamp on dodge_roll_forward
    roll_res = motion_library.generate_preset_motion(store, "dodge_roll_forward", target_model_id=man_asset["id"])
    roll_c = me._SampledClip(
        me._load_glb(store.asset_path(roll_res["asset"]["id"])),
        0,
        30.0,
        skeleton_standard="assetstudio_mannequin",
    )
    roll_pos = me._positions(roll_c, roll_c.world())
    rest_fl = min(
        float(roll_c.rest_world[roll_c.rig[k]][1, 3])
        for k in ("left_foot", "right_foot", "left_toes", "right_toes")
        if k in roll_c.rig
    )
    assert float(roll_pos["head"][:, 1].min()) >= rest_fl + 0.080
    assert float(roll_pos["hips"][:, 1].min()) >= rest_fl + 0.070

