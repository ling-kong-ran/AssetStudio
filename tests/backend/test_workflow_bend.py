"""The bend tool backend: stretch measurement, generated weight fixes and the applied edit, on skinned tubes."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glb_fixture import hard_weights, pack_glb, read_accessor, read_mesh, skinned_tube, unpack_glb
from core_daemon.store import Problem
from core_daemon.workflow import bend, edits

def smooth_weights(y: float) -> list[float]:
    """A smooth ramp over one unit around each of the joints at 1 and 2."""
    def ramp(center: float) -> float:
        t = min(max(y - (center - 0.5), 0.0), 1.0)
        return t * t * (3 - 2 * t)

    up1, up2 = ramp(1.0), ramp(2.0)
    return [1.0 - up1, up1 * (1.0 - up2), up1 * up2]


def six_bones() -> bytes:
    """Six bones 0.6 apart, every one of them with weight: more influences than the four a vertex may keep."""
    heights = tuple(0.6 * b for b in range(6))

    def weights(y: float) -> list[float]:
        raw = [math.exp(-((y - height) ** 2) / (2 * 0.5 ** 2)) for height in heights]
        return [v / sum(raw) for v in raw]

    return skinned_tube(weights, names=tuple("abcdef"), heights=heights)


def write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def raw_skin(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """JOINTS_0 / WEIGHTS_0 of the first primitive read straight from the bytes, without the module under test."""
    gltf, data = unpack_glb(path.read_bytes())
    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    return read_accessor(gltf, data, attrs["JOINTS_0"]), read_accessor(gltf, data, attrs["WEIGHTS_0"]).astype(float), attrs


def per_joint(path: Path) -> np.ndarray:
    """Weight of every vertex on each of the three bones, whatever the order of the influences."""
    joints, weights, _ = raw_skin(path)
    dense = np.zeros((len(joints), 3))
    for column in range(4):
        np.add.at(dense, (np.arange(len(joints)), joints[:, column]), weights[:, column])
    return dense


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joint_row(rows: list[dict], name: str) -> dict:
    return next(row for row in rows if row["joint"] == name)


def op(joint: str, fix: str = "smooth_wide", **params) -> dict:
    return {"id": "bend-1", "tool": "bend", "target": {"joint": joint}, "params": {"fix": fix, **params}}


@pytest.fixture
def hard(tmp_path: Path) -> Path:
    return write(tmp_path, "hard.glb", skinned_tube(hard_weights))


# ---------------------------------------------------------------- finding the stretch


def test_there_is_nothing_to_bend_without_a_skin_or_at_an_unknown_joint(tmp_path, hard):
    plain = write(tmp_path, "plain.glb", skinned_tube(None))
    assert bend.find_stretch(plain) == []
    for model, joint in ((plain, "mid"), (hard, "elbow")):
        with pytest.raises(Problem) as err:
            bend.fixes(model, joint)
        assert err.value.status == 404 and err.value.code == "UNKNOWN_JOINT", joint
        done = bend.apply_bend(model, op(joint), tmp_path / joint)
        assert done["applied"] == [] and done["reconfirm"] == ["bend-1"] and joint in done["notes"][0]
    assert joint_row(bend.find_stretch(tmp_path / "elbow" / "edited.glb"), "mid")["flagged"] is True


def test_a_hard_weight_cut_is_flagged_at_the_bend_angles(hard):
    rows = bend.find_stretch(hard)
    # Joint names come from the skeleton; the root cannot bend anything on its own and is not listed.
    assert [row["joint"] for row in rows] == ["mid", "tip"]
    mid = joint_row(rows, "mid")
    assert mid["flagged"] is True and mid["limit"] == bend.STRETCH_LIMIT == 2.4
    angles = {item["angle"]: item["ratio"] for item in mid["byAngle"]}
    assert set(angles) == {45, 90, 120}
    assert angles[45] < angles[90] < angles[120] and angles[90] > bend.STRETCH_LIMIT
    assert mid["worst"] == angles[120] and mid["worstAngle"] == 120
    # The vertices over the limit are the rings next to the cut at height 1, nowhere else.
    heights = read_mesh(hard.read_bytes(), "tube")["pos"][mid["vertexIds"], 1]
    assert len(heights) and heights.min() >= 0.75 and heights.max() <= 1.25
    assert mid["axis"] == [1.0, 0.0, 0.0] or mid["axis"] == [0.0, 0.0, 1.0]


def test_a_smooth_layout_is_not_flagged_and_stretches_less(tmp_path, hard):
    smooth = write(tmp_path, "smooth.glb", skinned_tube(smooth_weights))
    mid = joint_row(bend.find_stretch(smooth), "mid")
    assert mid["flagged"] is False and mid["vertexIds"] == []
    assert mid["worst"] < bend.STRETCH_LIMIT < joint_row(bend.find_stretch(hard), "mid")["worst"]


def test_joint_names_and_axes_come_from_the_model_not_from_the_code(tmp_path):
    odd = write(tmp_path, "odd.glb", skinned_tube(hard_weights, names=("trunk", "bone_17", "claw"), along="x"))
    rows = bend.find_stretch(odd)
    assert [row["joint"] for row in rows] == ["bone_17", "claw"]
    knee = joint_row(rows, "bone_17")
    assert knee["flagged"] and abs(knee["axis"][0]) < 1e-9  # bent about an axis perpendicular to the x-lying limb


# ---------------------------------------------------------------- fixes


def test_fixes_are_generated_measured_previewed_and_the_smallest_is_recommended(tmp_path, hard):
    before = sha(hard)
    found = bend.fixes(hard, "mid", tmp_path / "previews")
    assert [c["id"] for c in found] == list(bend.FIX_IDS)
    baseline = joint_row(bend.find_stretch(hard), "mid")["worst"]
    recommended = [c for c in found if c["recommended"]]
    assert len(recommended) == 1 and recommended[0]["stretch"] == min(c["stretch"] for c in found)
    assert recommended[0]["id"] == "smooth_wide" and recommended[0]["stretch"] < baseline
    assert recommended[0]["stretch"] < bend.STRETCH_LIMIT
    for cand in found:
        assert cand["before"] == baseline and cand["checks"]["valid"] and cand["checks"]["sumToOne"]
        assert cand["checks"]["maxInfluences"] <= 4
        with Image.open(cand["previewPath"]) as image:
            assert image.format == "PNG" and image.size == (bend.PREVIEW_SIZE, bend.PREVIEW_SIZE)
    # The previews differ from each other, and only candidates that still tear show the red triangles.
    assert len({sha(Path(c["previewPath"])) for c in found}) == len(found)

    def reds(cand: dict) -> int:
        pixels = np.asarray(Image.open(cand["previewPath"]).convert("RGB")).astype(int)
        return int(((pixels[..., 0] > 200) & (pixels[..., 1] < 90) & (pixels[..., 2] < 90)).sum())

    assert reds(recommended[0]) == 0 and all(reds(c) > 0 for c in found if c["stretch"] > bend.STRETCH_LIMIT)
    assert sha(hard) == before


def test_guard_rails_cut_more_than_four_influences_and_keep_the_sum_at_one(tmp_path):
    many = write(tmp_path, "many.glb", six_bones())
    gltf, data = unpack_glb(many.read_bytes())
    attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
    all_six = np.hstack([read_accessor(gltf, data, attributes[name]) for name in ("WEIGHTS_0", "WEIGHTS_1")])
    strongest = np.sort(all_six, axis=1)[:, :-5:-1]
    _, kept, _ = raw_skin(Path(bend.apply_bend(many, op("c", amount=0.0), tmp_path / "kept")["path"]))
    assert np.allclose(np.sort(kept, axis=1)[:, ::-1], strongest / strongest.sum(axis=1, keepdims=True), atol=1e-5)
    for cand in bend.fixes(many, "c", tmp_path / "many"):
        assert cand["checks"]["maxInfluences"] <= 4 and cand["checks"]["sumToOne"]
    done = bend.apply_bend(many, op("c", amount=1.0), tmp_path / "many_out")
    joints_out, weights_out, attrs = raw_skin(Path(done["path"]))
    assert "JOINTS_1" not in attrs and "WEIGHTS_1" not in attrs
    assert np.abs(weights_out.sum(axis=1) - 1.0).max() < 1e-5
    assert ((weights_out > 0).sum(axis=1) <= 4).all() and joints_out.max() < 6


# ---------------------------------------------------------------- applying the operation


def test_applying_the_recommended_fix_lowers_the_measured_stretch_and_leaves_the_source_alone(tmp_path, hard):
    before_sha = sha(hard)
    original = joint_row(bend.find_stretch(hard), "mid")["worst"]
    recommended = next(c for c in bend.fixes(hard, "mid", tmp_path / "p") if c["recommended"])
    done = bend.apply_bend(hard, op("mid", recommended["id"], amount=1.0, mirror=False), tmp_path / "out")
    assert set(done) == {"path", "applied", "reconfirm", "notes"}
    assert done["applied"] == ["bend-1"] and done["reconfirm"] == [] and done["notes"]
    assert Path(done["path"]) == tmp_path / "out" / "edited.glb"
    edited = joint_row(bend.find_stretch(Path(done["path"])), "mid")
    assert edited["worst"] == pytest.approx(recommended["stretch"], abs=1e-3)
    assert edited["worst"] < original and edited["flagged"] is False
    joints_out, weights_out, _ = raw_skin(Path(done["path"]))
    assert np.abs(weights_out.sum(axis=1) - 1.0).max() < 1e-5 and ((weights_out > 0).sum(axis=1) <= 4).all()
    assert sha(hard) == before_sha
    # The mesh itself is untouched: only the skin weights changed.
    assert edits.read_glb(hard).gltf["nodes"] == edits.read_glb(Path(done["path"])).gltf["nodes"]


def test_amount_blends_between_the_original_and_the_fix(tmp_path, hard):
    results = {}
    for amount in (0.0, 0.5, 1.0):
        done = bend.apply_bend(hard, op("mid", amount=amount), tmp_path / f"amount_{amount}")
        results[amount] = joint_row(bend.find_stretch(Path(done["path"])), "mid")["worst"]
    assert results[0.0] == pytest.approx(joint_row(bend.find_stretch(hard), "mid")["worst"], abs=1e-3)
    assert results[1.0] < results[0.5] < results[0.0]
    assert np.allclose(per_joint(tmp_path / "amount_0.0" / "edited.glb"), per_joint(hard), atol=1e-6)


def test_mirror_applies_the_fix_to_the_joint_on_the_other_side_only_when_asked(tmp_path, hard):
    twin = write(tmp_path, "twin.glb", skinned_tube(hard_weights, second_arm=True))
    start = {r["joint"]: r["worst"] for r in bend.find_stretch(twin)}
    assert {"mid", "mid_other"} <= set(start) and start["mid"] == pytest.approx(start["mid_other"], abs=1e-3)
    single = bend.apply_bend(twin, op("mid", mirror=False), tmp_path / "single")
    both = bend.apply_bend(twin, op("mid", mirror=True), tmp_path / "both")
    after_single = {r["joint"]: r["worst"] for r in bend.find_stretch(Path(single["path"]))}
    after_both = {r["joint"]: r["worst"] for r in bend.find_stretch(Path(both["path"]))}
    assert after_single["mid"] < start["mid"] and after_single["mid_other"] == pytest.approx(start["mid_other"], abs=1e-3)
    assert after_both["mid"] < start["mid"] and after_both["mid_other"] < start["mid_other"]
    assert after_both["mid_other"] == pytest.approx(after_both["mid"], abs=1e-3)
    assert len(both["notes"]) > len(single["notes"])
    alone = bend.apply_bend(hard, op("mid", mirror=True), tmp_path / "alone")
    assert alone["applied"] == ["bend-1"] and any("mid" in note for note in alone["notes"])
    assert joint_row(bend.find_stretch(Path(alone["path"])), "mid")["flagged"] is False


@pytest.mark.parametrize("bad", [
    {"tool": "part"}, {"target": {}}, {"params": {"fix": "melt"}}, {"params": {"fix": "smooth_wide", "amount": 1.5}},
    {"params": {"fix": "smooth_wide", "amount": True}}, {"params": {"fix": "smooth_wide", "mirror": "yes"}},
], ids=str)
def test_bad_operations_are_refused_before_anything_is_written(tmp_path, hard, bad):
    with pytest.raises(Problem) as err:
        bend.apply_bend(hard, {**op("mid"), **bad}, tmp_path / "out")
    assert err.value.status == 422
    assert not (tmp_path / "out").exists()


def test_the_output_may_not_overwrite_the_source(tmp_path):
    source = write(tmp_path, "edited.glb", skinned_tube())
    before = sha(source)
    with pytest.raises(Problem) as err:
        bend.apply_bend(source, op("mid"), tmp_path)
    assert err.value.code == "INVALID_OUTPUT" and sha(source) == before


def test_a_bend_record_goes_through_the_shared_touch_up_pipeline(tmp_path, hard):
    ops = [{**op("mid", amount=1.0), "id": "b1"}, {**op("gone"), "id": "b2"}, {**op("tip"), "id": "b3", "enabled": False}]
    before = {row["joint"]: row["worst"] for row in bend.find_stretch(hard)}
    result = edits.apply_to_glb(hard, ops, tmp_path / "out")
    assert result["applied"] == ["b1"] and result["reconfirm"] == ["b2"]
    after = {row["joint"]: row["worst"] for row in bend.find_stretch(result["path"])}
    assert after["mid"] < before["mid"] and after["tip"] == pytest.approx(before["tip"], abs=1e-3)
    assert edits.rerun_from(ops) == "join"
    assert not (tmp_path / "out" / ".geometry").exists()


def test_meshes_with_different_numbers_of_influence_sets_are_checked_together(tmp_path):
    gltf, data = unpack_glb(six_bones())
    prims = gltf["meshes"][0]["primitives"]
    prims.append({**prims[0], "attributes": {k: v for k, v in prims[0]["attributes"].items() if not k.endswith("_1")}})
    rows = bend.find_stretch(write(tmp_path, "mixed.glb", pack_glb(gltf, data)))
    assert rows and {row["joint"] for row in rows} <= set("abcdef")
