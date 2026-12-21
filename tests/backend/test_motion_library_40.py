"""The synthetic pack's 52-bone motion presets as the cloud catalogue delivers them (in-process cloud seeded from
a temporary synthetic pack, tests/backend/cloud_fixture.py), their keywords and the three motion drops."""
from __future__ import annotations

import json
import numpy as np
import pytest

from cloud_fixture import SYNTHETIC_MOTION_DROPS, SYNTHETIC_MOTION_SPECS
from core_daemon import cloud_client, motion_edit, motion_library, preset_store
from core_daemon.store import Problem, Store, inspect_glb

pytestmark = pytest.mark.usefixtures("preset_login")


CATEGORY_TAGS = {"基础移动", "近战格斗", "施法远程", "闪避受击", "互动演绎"}

CONTINUOUS_GROUNDED_GAITS = ("walk_cycle",)

PROMPT_ROUTING_CASES: dict[str, tuple[str, str]] = {
    "casual_idle_breath": ("写实角色休闲待机呼吸", "relaxed casual idle breath"),
    "walk_cycle": ("海滩自然行走循环", "natural walk cycle stroll"),
    "run_cycle": ("敏捷慢跑奔跑循环", "athletic jog run cycle"),
    "sprint_dash_loop": ("极速冲刺疾跑循环", "full sprint dash loop"),
    "jump_start": ("蓄力原地起跳腾空", "jump start takeoff"),
    "jump_land": ("高空落地缓冲动作", "jump land absorb"),
    "unarmed_punch_combo": ("格斗重直拳出拳攻击", "unarmed boxing punch"),
    "sword_slash": ("单手剑斜劈斩击", "diagonal sword slash"),
    "staff_idle_breath": ("持杖施法待机呼吸", "wizard staff idle"),
    "staff_summon_cast": ("举手唤法召唤咏唱", "summon cast spell"),
    "staff_ground_slam": ("高举重掷裂地投击", "heavy ground slam"),
    "dodge_roll_forward": ("前滚翻战术闪避", "tactical forward dodge roll"),
    "death_collapse": ("战败倒地终结无循环", "defeated death collapse"),
    "lay_to_idle": ("躺地起身恢复站立", "lay to idle stand up"),
    "wave_greet": ("亲切招手打招呼问好", "friendly wave greet hello"),
    "beach_catwalk_idle": ("海滩时尚猫步抱臂摆拍", "fashion catwalk showcase"),
}


def _clip(preset_id: str, tmp_path) -> "Path":
    """A plain copy for inspect_glb, which reads files (the test writes it; preset_store never does)."""
    path = tmp_path / f"{preset_id}.glb"
    path.write_bytes(motion_library.load_preset_glb_bytes(preset_id))
    return path


def test_synthetic_motion_presets_metadata_and_uniqueness():
    everything = motion_library.motion_presets()
    presets = {pid: p for pid, p in everything.items() if not p["drop"]}
    listed = [p for p in motion_library.list_motion_presets() if not p["drop"]]

    assert len(presets) == len(SYNTHETIC_MOTION_SPECS)
    assert len(listed) == len(SYNTHETIC_MOTION_SPECS)
    drops = {pid: (p["tier"], p["price"], p["planFree"], p["drop"]["presetSlug"]) for pid, p in everything.items() if p["drop"]}
    assert drops == SYNTHETIC_MOTION_DROPS
    assert set(PROMPT_ROUTING_CASES.keys()) == {pid for pid, p in presets.items() if p["tier"] == "free"}
    assert presets["plan_motion_combo"]["tier"] == "plan" and presets["plan_motion_combo"]["access"] == "plan"

    seen_names: set[str] = set()
    seen_sources: set[tuple[str, str]] = set()
    for pid, preset in presets.items():
        assert preset["id"] == pid
        assert preset["category"] == "motion_clip"
        assert preset["license"] == "CC0-1.0"
        assert isinstance(preset["name"], str) and len(preset["name"].strip()) >= 4
        assert preset["name"] not in seen_names, f"Duplicate preset name: {preset['name']}"
        seen_names.add(preset["name"])
        src_key = (preset["sourcePack"], preset["sourceClip"])
        assert src_key not in seen_sources, f"Duplicate source clip: {src_key}"
        seen_sources.add(src_key)
        assert isinstance(preset["description"], str) and len(preset["description"].strip()) >= 8
        assert float(preset["duration"]) >= 0.3
        tags = set(preset["tags"])
        assert tags & CATEGORY_TAGS, f"Preset {pid} missing category tag from {CATEGORY_TAGS}: {tags}"
        lh, rh = preset["defaultHandPoses"]
        assert lh in motion_edit.HAND_POSE_PRESETS and rh in motion_edit.HAND_POSE_PRESETS
        assert preset["i18n"]["en"]["name"] and preset["i18n"]["de"]["name"]
        if preset["tier"] == "free":
            assert preset["access"] == "granted"
            assert 25_000 <= len(motion_library.load_preset_glb_bytes(pid)) <= 250_000


@pytest.mark.parametrize("preset_id", sorted(PROMPT_ROUTING_CASES))
def test_cc0_preset_glb_is_valid_52bone_30fps_with_real_motion(preset_id, tmp_path):
    glb_path = _clip(preset_id, tmp_path)
    inspect_glb(glb_path)

    doc = motion_edit._load_glb(motion_library.load_preset_glb_bytes(preset_id))
    assert len(doc.gltf.get("animations", [])) == 1
    anim = doc.gltf["animations"][0]
    assert len(anim["channels"]) >= 53  # Hips translation + >= 52 canonical bone rotations

    rig_map = motion_edit.resolve_rig_map(
        doc.gltf,
        candidate_nodes=motion_edit._collect_skin_joints(doc.gltf),
        skeleton_standard="quaternius_ual",
    ).slot_map
    assert len(rig_map) == 52, f"{preset_id} mapped {len(rig_map)} canonical bones, expected 52"

    # Verify zero NaN/Inf across every sampler and unit-norm quaternions on all rotation tracks
    total_rot_motion = 0.0
    for ch in anim["channels"]:
        smp = anim["samplers"][ch["sampler"]]
        t_arr = motion_edit._read_accessor(doc, smp["input"])
        v_arr = motion_edit._read_accessor(doc, smp["output"])
        assert np.all(np.isfinite(t_arr)), f"{preset_id} has non-finite timestamps"
        assert np.all(np.isfinite(v_arr)), f"{preset_id} has non-finite values"
        if ch["target"]["path"] == "rotation":
            norms = np.linalg.norm(v_arr, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-3)
            dots = np.clip(np.abs(v_arr @ v_arr[0]), 0.0, 1.0)
            total_rot_motion += float(np.max(2.0 * np.arccos(dots)))
    assert total_rot_motion > 0.15, f"{preset_id} appears static (total_rot_motion={total_rot_motion:.4f})"

    # Analyze full FK trajectories
    analysis = motion_edit.analyze_motion_clip(glb_path, skeleton_standard="quaternius_ual")
    json.dumps(analysis, allow_nan=False)
    assert analysis["duration"] >= 0.3
    assert analysis["fps"] == pytest.approx(30.0, abs=1.0)
    lf = np.asarray(analysis["trajectories"]["left_foot"], dtype=np.float64)
    rf = np.asarray(analysis["trajectories"]["right_foot"], dtype=np.float64)
    assert np.all(np.isfinite(lf)) and np.all(np.isfinite(rf))


@pytest.mark.parametrize("preset_id", CONTINUOUS_GROUNDED_GAITS)
def test_continuous_grounded_gaits_have_flat_sole_contact(preset_id):
    analysis = motion_edit.analyze_motion_clip(
        motion_library.load_preset_glb_bytes(preset_id),
        skeleton_standard="quaternius_ual",
    )
    lf_y = np.asarray(analysis["trajectories"]["left_foot"], dtype=np.float64)[:, 1]
    rf_y = np.asarray(analysis["trajectories"]["right_foot"], dtype=np.float64)[:, 1]
    support_y = np.minimum(lf_y, rf_y)
    assert float(support_y.max() - support_y.min()) < 0.006, (
        f"{preset_id} support sole bounced: ptp={support_y.max() - support_y.min():.4f}"
    )


def test_special_cc0_choreography_and_generate_preset_motion(tmp_path):
    # 1) death_collapse ends collapsed near ground
    death_a = motion_edit.analyze_motion_clip(
        motion_library.load_preset_glb_bytes("death_collapse"),
        skeleton_standard="quaternius_ual",
    )
    hips_y = np.asarray(death_a["trajectories"]["hips"], dtype=np.float64)[:, 1]
    assert hips_y[0] > 0.70 and hips_y[-1] < 0.30

    # 2) dodge_roll_forward dips low during roll and recovers upright
    roll_a = motion_edit.analyze_motion_clip(
        motion_library.load_preset_glb_bytes("dodge_roll_forward"),
        skeleton_standard="quaternius_ual",
    )
    roll_hips_y = np.asarray(roll_a["trajectories"]["hips"], dtype=np.float64)[:, 1]
    assert roll_hips_y.min() < 0.55 and roll_hips_y[-1] > 0.75

    # 3) lay_to_idle rises from ground up to standing
    lay_a = motion_edit.analyze_motion_clip(
        motion_library.load_preset_glb_bytes("lay_to_idle"),
        skeleton_standard="quaternius_ual",
    )
    lay_hips_y = np.asarray(lay_a["trajectories"]["hips"], dtype=np.float64)[:, 1]
    assert lay_hips_y[0] < 0.30 and lay_hips_y[-1] > 0.75

    # 4) generate_preset_motion loads clip directly and applies default hand poses
    store = Store(tmp_path / "store")
    res = motion_library.generate_preset_motion(store, "unarmed_punch_combo")
    assert res["ok"] is True
    hist = store.history(res["asset"]["id"])
    assert hist and hist[0]["operation"]["kind"] == "cc0_preset"
    assert hist[0]["operation"]["leftHandPose"] == "fist"
    assert hist[0]["operation"]["rightHandPose"] == "fist"
    inspect_glb(store.asset_path(res["asset"]["id"]))


def test_catalogue_requires_login_and_exposes_no_keyword_matcher(preset_login, tmp_path):
    assert not hasattr(motion_library, "match_prompt_to_ik_preset")
    assert not hasattr(motion_library, "match_segment_preset")
    cloud_client.logout(preset_login)
    with pytest.raises(Problem) as err:
        motion_library.generate_preset_motion(Store(tmp_path / "store"), "walk_cycle")
    assert err.value.code == "AUTH_REQUIRED"
