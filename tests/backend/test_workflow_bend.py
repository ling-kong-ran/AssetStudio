"""The bend tool backend: stretch measurement, generated weight fixes and the applied EditOp, on skinned cylinders
built here as raw GLB bytes."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from PIL import Image

from core_daemon.store import Problem
from core_daemon.workflow import bend, edits

RADIAL = 8
RING_STEP = 0.125
HEIGHT = 3.0
RADIUS = 0.5
Layout = Callable[[float], list[float]]


def _cylinder(length: float) -> tuple[np.ndarray, np.ndarray]:
    rings = int(round(length / RING_STEP)) + 1
    verts = [[RADIUS * math.cos(2 * math.pi * i / RADIAL), r * RING_STEP, RADIUS * math.sin(2 * math.pi * i / RADIAL)]
             for r in range(rings) for i in range(RADIAL)]
    tris = []
    for r in range(rings - 1):
        for i in range(RADIAL):
            a, b = r * RADIAL + i, r * RADIAL + (i + 1) % RADIAL
            c, d = a + RADIAL, b + RADIAL
            tris += [[a, b, d], [a, d, c]]
    return np.array(verts, dtype="<f4"), np.array(tris, dtype="<u4")


def hard_weights(y: float) -> list[float]:
    """Each segment follows its own bone; the cuts sit exactly at the joint heights 1 and 2."""
    bone = 0 if y < 1.0 - 1e-6 else 1 if y < 2.0 - 1e-6 else 2
    return [1.0 if b == bone else 0.0 for b in range(3)]


def smooth_weights(y: float) -> list[float]:
    """A smooth ramp over one unit around each of the joints at 1 and 2."""
    def ramp(center: float) -> float:
        t = min(max(y - (center - 0.5), 0.0), 1.0)
        return t * t * (3 - 2 * t)

    up1, up2 = ramp(1.0), ramp(2.0)
    return [1.0 - up1, up1 * (1.0 - up2), up1 * up2]


def gaussian_weights(y: float) -> list[float]:
    """Six bones 0.6 apart, every one of them with weight: more influences than the four a vertex may keep."""
    raw = [math.exp(-((y - 0.6 * b) ** 2) / (2 * 0.5 ** 2)) for b in range(6)]
    return [v / sum(raw) for v in raw]


def build_glb(layout: Layout | None = hard_weights, *, names: tuple[str, ...] = ("base", "mid", "tip"),
              heights: tuple[float, ...] = (0.0, 1.0, 2.0), along: str = "y", second_arm: bool = False) -> bytes:
    """A cylinder of 8-sided rings; with a layout it is skinned to a chain of bones at `heights`. `along="x"` lays the
    whole thing down on the x axis; `second_arm` adds a copy at x = -4 with its own bones named `<name>_other`."""
    verts, tris = _cylinder(HEIGHT)
    swap = [1, 0, 2] if along == "x" else [0, 1, 2]
    copies = 2 if second_arm else 1
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add(array: np.ndarray, ctype: int, kind: str, extra: dict | None = None) -> int:
        raw = array.tobytes()
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        blob.extend(raw)
        accessors.append({"bufferView": len(views) - 1, "componentType": ctype, "count": len(array), "type": kind,
                          **(extra or {})})
        return len(accessors) - 1

    pos = np.concatenate([verts + np.array([-4.0 * n, 0, 0], dtype="<f4") for n in range(copies)])[:, swap]
    attrs = {"POSITION": add(pos, 5126, "VEC3", {"min": pos.min(0).tolist(), "max": pos.max(0).tolist()})}
    index = np.concatenate([tris.reshape(-1) + len(verts) * n for n in range(copies)]).astype("<u4")
    indices = add(index, 5125, "SCALAR")
    nodes: list[dict] = []
    gltf: dict = {"asset": {"version": "2.0"}, "scene": 0}
    if layout is not None:
        count = len(heights)
        joint_nodes, ibm = [], []
        for chain in range(copies):
            first = len(nodes)
            origin = np.array([-4.0 * chain, 0, 0])[swap]
            for b, h in enumerate(heights):
                step = h - (heights[b - 1] if b else 0.0)
                local = (origin if b == 0 else np.zeros(3)) + (np.eye(3)[swap][1] * step)
                node = {"name": names[b] + ("_other" if chain else ""), "translation": [float(v) for v in local]}
                if b + 1 < count:
                    node["children"] = [first + b + 1]
                nodes.append(node)
                joint_nodes.append(first + b)
                world = np.eye(4)
                world[:3, 3] = origin + np.eye(3)[swap][1] * h
                ibm.append(np.linalg.inv(world).T.reshape(-1))
        columns = 8 if count > 4 else 4
        joints, weights = [], []
        for chain in range(copies):
            for v in verts:
                w = layout(float(v[1])) + [0.0] * (columns - count)
                joints.append([chain * count + b for b in range(min(count, columns))] + [0] * (columns - count))
                weights.append(w)
        joints, weights = np.array(joints), np.array(weights)
        for n, sl in enumerate(range(0, columns, 4)):
            attrs[f"JOINTS_{n}"] = add(joints[:, sl:sl + 4].astype("<u1"), 5121, "VEC4")
            attrs[f"WEIGHTS_{n}"] = add(weights[:, sl:sl + 4].astype("<f4"), 5126, "VEC4")
        gltf["skins"] = [{"joints": joint_nodes, "inverseBindMatrices": add(np.array(ibm, dtype="<f4"), 5126, "MAT4")}]
    mesh_node = {"name": "tube", "mesh": 0, **({"skin": 0} if layout is not None else {})}
    nodes.append(mesh_node)
    roots = [n for n in range(len(nodes)) if not any(n in (c.get("children") or []) for c in nodes)]
    gltf.update(scenes=[{"nodes": roots}], nodes=nodes, accessors=accessors, bufferViews=views,
                meshes=[{"name": "tube", "primitives": [{"attributes": attrs, "indices": indices}]}])
    blob.extend(b"\0" * (-len(blob) % 4))
    gltf["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return (b"glTF" + struct.pack("<II", 2, total) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob))


def write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def raw_skin(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """JOINTS_0 / WEIGHTS_0 of the first primitive read straight from the bytes, without the module under test."""
    doc = edits.read_glb(path)
    attrs = doc.gltf["meshes"][0]["primitives"][0]["attributes"]

    def read(index: int) -> np.ndarray:
        acc = doc.gltf["accessors"][index]
        view = doc.gltf["bufferViews"][acc["bufferView"]]
        dtype = {5121: "<u1", 5123: "<u2", 5126: "<f4"}[acc["componentType"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(doc.bin_data, dtype=dtype, count=acc["count"] * 4, offset=start).reshape(-1, 4)

    return read(attrs["JOINTS_0"]), read(attrs["WEIGHTS_0"]).astype(np.float64), attrs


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


@pytest.fixture
def hard(tmp_path: Path) -> Path:
    return write(tmp_path, "hard.glb", build_glb(hard_weights))


# ---------------------------------------------------------------- finding the stretch


def test_model_without_a_skin_has_nothing_to_bend(tmp_path):
    plain = write(tmp_path, "plain.glb", build_glb(None))
    assert bend.find_stretch(plain) == []
    with pytest.raises(Problem) as err:
        bend.fixes(plain, "mid")
    assert err.value.code == "UNKNOWN_JOINT"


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
    rest = np.array([[RADIUS * math.cos(2 * math.pi * i / RADIAL), r * RING_STEP, 0] for r in range(25)
                     for i in range(RADIAL)])
    heights = rest[mid["vertexIds"], 1]
    assert len(heights) and heights.min() >= 0.75 and heights.max() <= 1.25
    assert mid["axis"] == [1.0, 0.0, 0.0] or mid["axis"] == [0.0, 0.0, 1.0]


def test_a_smooth_layout_is_not_flagged_and_stretches_less(tmp_path, hard):
    smooth = write(tmp_path, "smooth.glb", build_glb(smooth_weights))
    mid = joint_row(bend.find_stretch(smooth), "mid")
    assert mid["flagged"] is False and mid["vertexIds"] == []
    assert mid["worst"] < bend.STRETCH_LIMIT < joint_row(bend.find_stretch(hard), "mid")["worst"]


def test_joint_names_and_axes_come_from_the_model_not_from_the_code(tmp_path):
    odd = write(tmp_path, "odd.glb", build_glb(
        hard_weights, names=("trunk", "bone_17", "claw"), along="x"))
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


def test_fixes_of_an_unknown_joint_are_refused(hard):
    with pytest.raises(Problem) as err:
        bend.fixes(hard, "elbow")
    assert err.value.status == 404 and err.value.code == "UNKNOWN_JOINT"


def test_guard_rails_cut_more_than_four_influences_and_keep_the_sum_at_one(tmp_path):
    rng = np.random.default_rng(3)
    jids = rng.integers(0, 6, size=(50, 8))
    weights = rng.random((50, 8))
    weights /= weights.sum(axis=1, keepdims=True)
    top_j, top_w = bend._top_influences(jids, weights)
    assert top_w.shape == (50, 4) and np.abs(top_w.sum(axis=1) - 1.0).max() < 1e-12
    assert (top_w[:, :-1] >= top_w[:, 1:] - 1e-12).all()
    strongest = np.sort(weights, axis=1)[:, ::-1][:, :4]
    assert np.allclose(top_w, strongest / strongest.sum(axis=1, keepdims=True))

    many = write(tmp_path, "many.glb", build_glb(gaussian_weights, names=tuple("abcdef"),
                                                  heights=(0, 0.6, 1.2, 1.8, 2.4, 3.0)))
    _, source_w, _ = raw_skin(many)
    assert (source_w > 0).sum(axis=1).max() == 4  # the file itself holds the first four of six in set 0
    for cand in bend.fixes(many, "c", tmp_path / "many"):
        assert cand["checks"]["maxInfluences"] <= 4 and cand["checks"]["sumToOne"]
    done = bend.apply_bend(many, {"id": "w", "tool": "bend", "target": {"joint": "c"},
                                  "params": {"fix": "smooth_wide", "amount": 1.0}}, tmp_path / "many_out")
    joints_out, weights_out, attrs = raw_skin(Path(done["path"]))
    assert "JOINTS_1" not in attrs and "WEIGHTS_1" not in attrs
    assert np.abs(weights_out.sum(axis=1) - 1.0).max() < 1e-5
    assert ((weights_out > 0).sum(axis=1) <= 4).all() and joints_out.max() < 6


# ---------------------------------------------------------------- applying the operation


def op(joint: str, fix: str = "smooth_wide", **params) -> dict:
    return {"id": "bend-1", "tool": "bend", "target": {"joint": joint}, "params": {"fix": fix, **params}}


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


def test_mirror_applies_the_fix_to_the_joint_on_the_other_side_only_when_asked(tmp_path):
    twin = write(tmp_path, "twin.glb", build_glb(hard_weights, second_arm=True))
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


def test_mirror_without_a_partner_says_so_instead_of_failing(tmp_path, hard):
    done = bend.apply_bend(hard, op("mid", mirror=True), tmp_path / "out")
    assert done["applied"] == ["bend-1"] and any("mid" in note for note in done["notes"])
    assert joint_row(bend.find_stretch(Path(done["path"])), "mid")["flagged"] is False


def test_a_joint_the_model_does_not_have_is_kept_for_reconfirmation(tmp_path, hard):
    done = bend.apply_bend(hard, op("elbow"), tmp_path / "out")
    assert done["applied"] == [] and done["reconfirm"] == ["bend-1"] and "elbow" in done["notes"][0]
    assert joint_row(bend.find_stretch(Path(done["path"])), "mid")["flagged"] is True
    plain = write(tmp_path, "plain.glb", build_glb(None))
    assert bend.apply_bend(plain, op("mid"), tmp_path / "plain_out")["reconfirm"] == ["bend-1"]


def test_a_disabled_operation_changes_nothing(tmp_path, hard):
    done = bend.apply_bend(hard, {**op("mid"), "enabled": False}, tmp_path / "out")
    assert done["applied"] == [] and done["reconfirm"] == []
    assert joint_row(bend.find_stretch(Path(done["path"])), "mid")["flagged"] is True


@pytest.mark.parametrize("bad", [
    {"tool": "part", "target": {"joint": "mid"}, "params": {"fix": "smooth_wide"}},
    {"tool": "bend", "target": {}, "params": {"fix": "smooth_wide"}},
    {"tool": "bend", "target": {"joint": "mid"}, "params": {"fix": "melt"}},
    {"tool": "bend", "target": {"joint": "mid"}, "params": {"fix": "smooth_wide", "amount": 1.5}},
    {"tool": "bend", "target": {"joint": "mid"}, "params": {"fix": "smooth_wide", "amount": True}},
    {"tool": "bend", "target": {"joint": "mid"}, "params": {"fix": "smooth_wide", "mirror": "yes"}},
])
def test_bad_operations_are_refused_before_anything_is_written(tmp_path, hard, bad):
    with pytest.raises(Problem) as err:
        bend.apply_bend(hard, bad, tmp_path / "out")
    assert err.value.status == 422
    assert not (tmp_path / "out").exists()


def test_the_output_may_not_overwrite_the_source(tmp_path):
    source = write(tmp_path, "edited.glb", build_glb(hard_weights))
    with pytest.raises(Problem) as err:
        bend.apply_bend(source, op("mid"), tmp_path)
    assert err.value.code == "INVALID_OUTPUT"


def test_a_bend_record_goes_through_the_shared_touch_up_pipeline(tmp_path, hard):
    from core_daemon.workflow import edits

    ops = [
        {"id": "b1", "tool": "bend", "target": {"joint": "mid"}, "params": {"fix": "smooth_wide", "amount": 1.0}},
        {"id": "b2", "tool": "bend", "target": {"joint": "gone"}, "params": {"fix": "smooth_wide"}},
    ]
    before = joint_row(bend.find_stretch(hard), "mid")["worst"]
    result = edits.apply_to_glb(hard, ops, tmp_path / "out")
    assert result["applied"] == ["b1"] and result["reconfirm"] == ["b2"]
    assert joint_row(bend.find_stretch(result["path"]), "mid")["worst"] < before
    assert edits.rerun_from(ops) == "join"
    assert not (tmp_path / "out" / ".geometry").exists()


def test_meshes_with_different_numbers_of_influence_sets_are_checked_together(tmp_path):
    names = tuple("abcdef")
    data = build_glb(gaussian_weights, names=names, heights=tuple(0.6 * b for b in range(6)))
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + size])
    prims = gltf["meshes"][0]["primitives"]
    narrow = {k: v for k, v in prims[0]["attributes"].items() if not k.endswith("_1")}
    prims.append({**prims[0], "attributes": narrow})
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + size:]
    mixed = write(tmp_path, "mixed.glb", b"glTF" + struct.pack("<II", 2, 20 + len(text) + len(rest))
                  + struct.pack("<I4s", len(text), b"JSON") + text + rest)
    rows = bend.find_stretch(mixed)
    assert rows and {row["joint"] for row in rows} <= set(names)
