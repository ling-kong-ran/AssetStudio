"""Automatic rigging: joints read from the shape, a skeleton built only where the caller confirmed it."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_daemon import auto_rig, motion_edit
from core_daemon.api import create_app
from core_daemon.motion_edit import _GLBDocument, _append_float32_accessor, _build_hierarchy, _dump_glb, _load_glb, _read_accessor
from core_daemon.store import Problem, Store

WALK = Path(__file__).resolve().parents[2] / "bridges" / "mannequins" / "demo_walk_cycle.glb"
TURN = {"+Z": 0, "+X": 90, "-Z": 180, "-X": -90}

# A figure of boxes in a T pose, facing +Z: centre and size of each part, metres.
FIGURE = {
    "torso": ((0, 1.15, 0), (0.42, 0.5, 0.26)), "pelvis": ((0, 0.83, 0), (0.36, 0.14, 0.24)),
    "head": ((0, 1.6, 0), (0.24, 0.26, 0.26)), "neck": ((0, 1.435, 0), (0.1, 0.09, 0.1)),
}
for _side, _q in (("l", 1), ("r", -1)):
    FIGURE |= {
        f"upper_arm_{_side}": ((_q * 0.375, 1.33, 0), (0.35, 0.1, 0.1)), f"lower_arm_{_side}": ((_q * 0.68, 1.33, 0), (0.26, 0.09, 0.09)),
        f"hand_{_side}": ((_q * 0.86, 1.33, 0), (0.12, 0.08, 0.11)), f"thigh_{_side}": ((_q * 0.11, 0.6, 0), (0.15, 0.34, 0.16)),
        f"shin_{_side}": ((_q * 0.11, 0.25, 0), (0.13, 0.36, 0.14)), f"boot_{_side}": ((_q * 0.11, 0.04, 0.05), (0.14, 0.08, 0.3)),
    }
QUADRUPED = {"body": ((0, 0.7, 0), (0.35, 0.35, 1.0)), "head": ((0, 0.95, 0.6), (0.22, 0.25, 0.3)),
             **{f"leg{i}": ((x, 0.27, z), (0.1, 0.54, 0.1)) for i, (x, z) in enumerate([(0.12, 0.42), (-0.12, 0.42), (0.12, -0.42), (-0.12, -0.42)])}}


def _box(size, cells=4):
    """A box with a grid on every side, so that its surface can bend."""
    ticks = np.linspace(-0.5, 0.5, cells + 1)
    vertices, normals, faces = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            u, v = np.meshgrid(ticks, ticks, indexing="ij")
            points = np.zeros((u.size, 3))
            points[:, axis], points[:, (axis + 1) % 3], points[:, (axis + 2) % 3] = 0.5 * sign, u.ravel(), v.ravel()
            start = sum(map(len, vertices))
            for i in range(cells):
                for j in range(cells):
                    a, b, c, d = (start + (i + di) * (cells + 1) + j + dj for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)))
                    faces += [(a, b, c), (a, c, d)] if sign > 0 else [(a, c, b), (a, d, c)]
            vertices.append(points * size)
            normals.append(np.eye(3)[[axis] * u.size] * sign)
    return np.concatenate(vertices).astype(np.float32), np.concatenate(normals).astype(np.float32), np.array(faces)


def _glb(parts, *, front="+Z", prefix="", mirrored=(), change=None) -> bytes:
    """Each part is a node with its own mesh; a mirrored part is a node with a negative scale."""
    doc = _GLBDocument({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [], "meshes": [],
                        "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}, bytearray(), True, [])
    angle = np.radians(TURN[front])
    doc.gltf["nodes"].append({"name": prefix + "root", "rotation": [0, float(np.sin(angle / 2)), 0, float(np.cos(angle / 2))], "children": []})
    for name, (centre, size) in parts.items():
        vertices, normals, faces = _box(np.array(size))
        attributes = {"POSITION": _append_float32_accessor(doc, vertices, "VEC3"),
                      "NORMAL": _append_float32_accessor(doc, normals, "VEC3")}
        doc.gltf["meshes"].append({"primitives": [{"attributes": attributes, "indices": auto_rig._append_indices(doc, faces)}]})
        node = {"name": prefix + name, "mesh": len(doc.gltf["meshes"]) - 1, "translation": [float(v) for v in centre]}
        if name in mirrored:
            node["scale"] = [-1, 1, 1]
        doc.gltf["nodes"][0]["children"].append(len(doc.gltf["nodes"]))
        doc.gltf["nodes"].append(node)
    if change:
        change(doc)
    return _dump_glb(doc)


@pytest.fixture(scope="module")
def figure() -> bytes:
    return _glb(FIGURE)


@pytest.fixture(scope="module")
def proposed(figure) -> dict:
    return auto_rig.propose(figure, front="+Z")


@pytest.fixture(scope="module")
def rigged(figure, proposed) -> bytes:
    return auto_rig.bind(figure, joints=proposed["joints"], skeleton_standard="unity", front="+Z")[0]


def _skinned(data: bytes, turns=None) -> dict[str, dict[str, np.ndarray]]:
    """Every mesh node with its vertices, posed by turning bones (standard name -> 3x3) about their own joint."""
    doc = _load_glb(data)
    nodes = doc.gltf["nodes"]
    parents = {c: i for i, n in enumerate(nodes) for c in n.get("children") or []}
    worlds: dict[int, np.ndarray] = {}

    def world(i):
        if i not in worlds:
            local = np.eye(4)
            local[:3, 3] = nodes[i].get("translation", [0, 0, 0])
            local[:3, :3] = (turns or {}).get(nodes[i].get("name"), np.eye(3))
            worlds[i] = world(parents[i]) @ local if i in parents else local
        return worlds[i]

    out = {}
    for node in nodes:
        if "skin" not in node:
            continue
        skin = doc.gltf["skins"][node["skin"]]
        inverse = _read_accessor(doc, skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).transpose(0, 2, 1)
        matrices = np.stack([world(j) @ inverse[k] for k, j in enumerate(skin["joints"])])
        for prim in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            at = prim["attributes"]
            position, normal = _read_accessor(doc, at["POSITION"], "VEC3"), _read_accessor(doc, at["NORMAL"], "VEC3")
            joints, weights = _read_accessor(doc, at["JOINTS_0"], "VEC4").astype(int), _read_accessor(doc, at["WEIGHTS_0"], "VEC4")
            moved = np.einsum("nk,nkij,nj->ni", weights, matrices[joints], np.c_[position, np.ones(len(position))])[:, :3]
            out[node["name"]] = {"points": moved, "normals": normal, "weights": weights, "joints": joints,
                                 "faces": _read_accessor(doc, prim["indices"], "SCALAR").astype(int).reshape(-1, 3)}
    return out


def _placed(name, front="+Z") -> np.ndarray:
    centre, size = FIGURE[name]
    return _box(np.array(size))[0] + centre


def test_the_joints_are_read_from_the_shape(proposed):
    joints = {k: np.array(v) for k, v in proposed["joints"].items()}
    assert set(joints) == set(auto_rig.PARENTS)
    assert set(proposed["sources"].values()) == {"measured"} and proposed["warnings"] == []
    for side, q in (("left", 1), ("right", -1)):
        assert np.allclose(joints[f"{side}_lower_arm"], [q * 0.55, 1.33, 0], atol=0.08)
        assert np.allclose(joints[f"{side}_hand"], [q * 0.8, 1.33, 0], atol=0.08)
        assert np.allclose(joints[f"{side}_lower_leg"], [q * 0.11, 0.43, 0], atol=0.08)
        assert np.allclose(joints[f"{side}_foot"], [q * 0.11, 0.08, 0], atol=0.06)
        assert joints[f"{side}_toes"][2] > joints[f"{side}_foot"][2] + 0.03
    assert 1.36 < joints["neck"][1] < joints["head"][1] < 1.55
    assert 0.76 < joints["hips"][1] < 0.98


@pytest.mark.parametrize("front", ["+X", "-Z", "-X"])
def test_a_model_facing_another_way_gives_the_same_body(front, proposed):
    found = auto_rig.propose(_glb(FIGURE, front=front), front=front)
    c, s = np.cos(np.radians(TURN[front])), np.sin(np.radians(TURN[front]))
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    for slot, point in proposed["joints"].items():
        assert np.allclose(found["joints"][slot], turn @ point, atol=0.03), slot
    data, _ = auto_rig.bind(_glb(FIGURE, front=front), joints=found["joints"], skeleton_standard="unity", front=front)
    # Whatever way it came in, the rigged character faces +Z, where retargeting and the engines expect it.
    for name, part in _skinned(data).items():
        assert np.allclose(part["points"], _placed(name), atol=1e-4), name


def test_names_do_not_matter(figure, proposed):
    assert auto_rig.propose(_glb(FIGURE, prefix="左手_tail_"), front="+Z") == proposed


def test_binding_keeps_the_rest_pose_and_the_weights_are_valid(rigged):
    parts = _skinned(rigged)
    assert set(parts) == set(FIGURE)
    for name, part in parts.items():
        assert np.allclose(part["points"], _placed(name), atol=1e-4)
        assert np.allclose(part["weights"].sum(axis=1), 1, atol=1e-5) and (part["weights"] >= 0).all()


def test_a_bend_moves_only_what_hangs_from_the_joint(rigged):
    c, s = np.cos(np.radians(80)), np.sin(np.radians(80))
    rest, bent = _skinned(rigged), _skinned(rigged, {"LeftLowerArm": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])})
    moved = {name: np.linalg.norm(bent[name]["points"] - rest[name]["points"], axis=1) for name in rest}
    assert moved["hand_l"].min() > 0.2
    for name in ("hand_r", "head", "pelvis", "thigh_l", "boot_l"):
        assert moved[name].max() < 0.01, name


def test_a_mirrored_node_keeps_its_place_and_its_outside(figure, proposed):
    source = _glb(FIGURE, mirrored=("hand_l", "torso"))
    part = _skinned(auto_rig.bind(source, joints=proposed["joints"], skeleton_standard="unity", front="+Z")[0])["torso"]
    a, b, c = (part["points"][part["faces"][:, k]] for k in range(3))
    outward = np.cross(b - a, c - a)
    middle = part["points"].mean(axis=0)
    assert (np.einsum("ij,ij->i", outward, a - middle) > 0).all()
    assert (np.einsum("ij,ij->i", outward, part["normals"][part["faces"][:, 0]]) > 0).all()


def test_the_file_keeps_no_copy_of_what_was_replaced(figure, rigged, proposed):
    def share(doc):  # both hands use one mesh, and a picture sits between the geometry
        nodes = {n["name"]: n for n in doc.gltf["nodes"]}
        nodes["hand_r"]["mesh"] = nodes["hand_l"]["mesh"]
        view = doc.gltf["accessors"][auto_rig._append(doc, np.arange(8, dtype=np.uint8).reshape(-1, 4), "VEC4")]["bufferView"]
        doc.gltf["images"] = [{"bufferView": view, "mimeType": "image/png"}]

    doc = _load_glb(rigged)
    vertices = sum(len(part["points"]) for part in _skinned(rigged).values())
    triangles = sum(len(part["faces"]) for part in _skinned(rigged).values())
    # Position, normal, four bones and four weights per vertex, three indices per triangle, the bind poses.
    assert len(doc.bin_data) < vertices * (12 + 12 + 4 + 16) + triangles * 12 + 22 * 64 + 1024
    shared = auto_rig.bind(_glb(FIGURE, change=share), joints=proposed["joints"], skeleton_standard="unity", front="+Z")[0]
    for name, part in _skinned(shared).items():
        assert np.allclose(part["points"], _placed(name), atol=1e-4), name
    doc = _load_glb(shared)
    view = doc.gltf["bufferViews"][doc.gltf["images"][0]["bufferView"]]
    assert bytes(doc.bin_data[view["byteOffset"]:][:view["byteLength"]]) == bytes(range(8))


def test_a_sparse_morph_target_turns_with_its_node(proposed):
    """Exporters store only the vertices an expression moves."""
    def smile(doc):
        spots = doc.gltf["accessors"][auto_rig._append(doc, np.array([[3, 5, 9, 0]], np.uint8), "VEC4")]["bufferView"]
        moves = doc.gltf["accessors"][_append_float32_accessor(doc, np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]) * 0.01, "VEC3")]["bufferView"]
        mesh = doc.gltf["meshes"][next(n["mesh"] for n in doc.gltf["nodes"] if n["name"] == "head")]
        doc.gltf["accessors"].append({"componentType": 5126, "type": "VEC3", "count": 150, "sparse": {
            "count": 3, "indices": {"bufferView": spots, "componentType": 5121}, "values": {"bufferView": moves}}})
        mesh["primitives"][0]["targets"] = [{"POSITION": len(doc.gltf["accessors"]) - 1}]

    turned = auto_rig.propose(_glb(FIGURE, front="-Z"), front="-Z")["joints"]
    doc = _load_glb(auto_rig.bind(_glb(FIGURE, front="-Z", change=smile), joints=turned, skeleton_standard="unity", front="-Z")[0])
    target = next(m["primitives"][0]["targets"][0]["POSITION"] for m in doc.gltf["meshes"] if "targets" in m["primitives"][0])
    moved = _read_accessor(doc, target, "VEC3")
    assert np.allclose(moved[[3, 5, 9]], np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]) * 0.01, atol=1e-6)
    assert np.count_nonzero(np.abs(moved).sum(axis=1) > 1e-6) == 3


def test_geometry_that_cannot_be_read_says_why():
    def pack(doc):
        doc.gltf["bufferViews"][0]["extensions"] = {"EXT_meshopt_compression": {}}

    _refused("RIG_MODEL_UNREADABLE", lambda: auto_rig.propose(_glb(FIGURE, change=pack), front="+Z"))


def test_weights_left_over_from_an_export_do_not_join_the_new_ones(proposed):
    def leave(doc):
        for mesh in doc.gltf["meshes"]:
            count = doc.gltf["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]]["count"]
            mesh["primitives"][0]["attributes"] |= {
                "JOINTS_1": auto_rig._append(doc, np.full((count, 4), 40, np.uint8), "VEC4"),
                "WEIGHTS_1": auto_rig._append(doc, np.full((count, 4), 0.25, np.float32), "VEC4")}

    data, _ = auto_rig.bind(_glb(FIGURE, change=leave), joints=proposed["joints"], skeleton_standard="unity", front="+Z")
    for mesh in _load_glb(data).gltf["meshes"]:
        assert set(mesh["primitives"][0]["attributes"]) == {"POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"}


def test_the_bones_carry_the_names_of_the_chosen_standard(figure, proposed):
    for standard, names in motion_edit.SKELETON_STANDARD_MAPS.items():
        skeleton = auto_rig.bones(standard)
        assert [slot for slot, _ in skeleton] == [slot for slot in auto_rig.PARENTS if slot in names]
        assert all(parent in names for _, parent in skeleton[1:])
    # This one has no collar bones, upper chest or toes, so the arms hang from the chest.
    names = motion_edit.SKELETON_STANDARD_MAPS["assetstudio_engine"]
    data, report = auto_rig.bind(figure, joints=proposed["joints"], skeleton_standard="assetstudio_engine", front="+Z")
    doc = _load_glb(data)
    built = [doc.gltf["nodes"][j]["name"] for j in doc.gltf["skins"][0]["joints"]]
    assert built == list(report["boneMap"].values()) == [names[slot] for slot in auto_rig.PARENTS if slot in names]
    assert dict(auto_rig.bones("assetstudio_engine"))["left_upper_arm"] == "chest"


def test_a_moved_joint_is_used_as_given(figure, proposed):
    joints = {**proposed["joints"], "left_lower_arm": [0.62, 1.33, 0.0]}
    doc = _load_glb(auto_rig.bind(figure, joints=joints, skeleton_standard="unity", front="+Z")[0])
    worlds = _build_hierarchy(doc.gltf["nodes"])[4]
    index = next(i for i, n in enumerate(doc.gltf["nodes"]) if n.get("name") == "LeftLowerArm")
    assert np.allclose(worlds[index][:3, 3], [0.62, 1.33, 0.0], atol=1e-5)


def _refused(code, call, **found):
    with pytest.raises(Problem) as info:
        call()
    assert info.value.code == code
    for key, value in found.items():
        assert info.value.extra[key] == value


def test_shapes_that_are_not_a_standing_person_are_refused():
    _refused("RIG_NOT_HUMANOID", lambda: auto_rig.propose(_glb(QUADRUPED), front="+Z"))
    _refused("RIG_NOT_HUMANOID", lambda: auto_rig.propose(_glb({"crate": ((0, 0.5, 0), (1, 1, 1))}), front="+Z"))


@pytest.mark.parametrize("parts", [
    {"pole": ((0, 1, 0), (0.03, 2, 0.03))},
    {"left": ((0.5, 0.5, 0), (0.2, 1, 0.2)), "right": ((-0.5, 0.5, 0), (0.2, 1, 0.2))},
    {"slab": ((0, 0.005, 0), (2, 0.01, 2))},
], ids=["thinner than a voxel", "nothing in the middle", "flat"])
def test_a_shape_without_a_trunk_is_refused_and_does_not_crash(parts):
    _refused("RIG_NOT_HUMANOID", lambda: auto_rig.propose(_glb(parts), front="+Z"))


def test_a_skirt_hides_the_legs_and_that_is_said():
    parts = {k: v for k, v in FIGURE.items() if not k.startswith(("thigh", "shin", "boot"))}
    found = auto_rig.propose(_glb({**parts, "skirt": ((0, 0.4, 0), (0.5, 0.8, 0.5))}), front="+Z")
    assert found["sources"]["left_lower_leg"] == found["sources"]["hips"] == "estimated"
    assert found["sources"]["left_lower_arm"] == "measured"
    assert len(found["warnings"]) == 1


def test_what_moves_already_is_refused(rigged, proposed):
    _refused("RIG_EXISTS", lambda: auto_rig.propose(rigged, front="+Z"))
    animated = _glb(FIGURE, change=lambda doc: doc.gltf.update(animations=[{"channels": [], "samplers": []}]))
    _refused("RIG_ANIMATED", lambda: auto_rig.bind(animated, joints=proposed["joints"], skeleton_standard="unity", front="+Z"))


def test_nothing_is_filled_in_for_the_caller(figure, proposed):
    joints = proposed["joints"]

    def bind(**change):
        return lambda: auto_rig.bind(figure, **{"joints": joints, "skeleton_standard": "unity", "front": "+Z", **change})

    _refused("RIG_JOINTS_MISSING", bind(joints={k: v for k, v in joints.items() if k != "left_hand"}), missing=["left_hand"])
    _refused("RIG_JOINTS_INVALID", bind(joints={**joints, "tail": [0, 1, 0]}), unknown=["tail"])
    _refused("RIG_JOINTS_INVALID", bind(joints={**joints, "head": [0, 1]}), joint="head")
    _refused("RIG_JOINTS_INVALID", bind(joints={**joints, "head": [0, 9, 0]}), joint="head")
    _refused("RIG_JOINTS_INVALID", bind(joints={**joints, "head": joints["neck"]}), joint="head")
    _refused("RIG_JOINTS_INVALID", bind(joints=None))
    swapped = {k.replace("left", "#").replace("right", "left").replace("#", "right"): v for k, v in joints.items()}
    _refused("RIG_SIDES_SWAPPED", bind(joints=swapped))
    _refused("INVALID_SKELETON_STANDARD", bind(skeleton_standard="humanoid"))
    _refused("RIG_FRONT_INVALID", bind(front="front"))


def test_colliders_stay_out_of_the_skin_and_are_reported(proposed):
    def mark(doc):
        doc.gltf["nodes"].append({"name": "hull", "mesh": 0, "translation": [0, 1.15, 0], "extras": {"assetstudio_collider": True}})
        doc.gltf["scenes"][0]["nodes"].append(len(doc.gltf["nodes"]) - 1)

    data, report = auto_rig.bind(_glb(FIGURE, change=mark), joints=proposed["joints"], skeleton_standard="unity", front="+Z")
    assert "hull" not in _skinned(data) and any(n.get("name") == "hull" for n in _load_glb(data).gltf["nodes"])
    assert len(report["warnings"]) == 1


def test_the_rigged_version_takes_a_walk(tmp_path, figure, proposed):
    store = Store(tmp_path)
    model = store.import_bytes(figure, "figure.glb", category="scene_prop")
    walk = store.import_path(WALK, skeleton_standard="quaternius_ual", category="motion_clip")
    done = auto_rig.rig_asset(store, model["id"], joints=proposed["joints"], skeleton_standard="mixamo", front="+Z")
    asset = store.asset(done["asset"]["id"])
    assert (asset["category"], asset["skeletonStandard"]) == ("rigged_char", "mixamo")
    assert {row["asset"] for row in store.history(asset["id"])} == {asset["id"], model["id"]}
    assert done["bones"] == 22 and store.asset(model["id"])["category"] == "scene_prop"
    path = store.asset_path(asset["id"])
    info = motion_edit.inspect_target_rig(path, store=store, asset_id=asset["id"])
    assert info["coverage"]["matched"] == info["coverage"]["total"]
    clip = motion_edit.retarget_motion(store.asset_path(walk["id"]), path, store=store, source_asset_id=walk["id"], target_asset_id=asset["id"])
    assert len(_load_glb(clip).gltf["animations"]) == 1


def test_over_http_and_mcp(tmp_path, figure):
    from core_daemon.mcp_compact import create_compact_mcp

    store = Store(tmp_path)
    model = store.import_bytes(figure, "figure.glb")["id"]
    client = TestClient(create_app(store, "test-token"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer test-token"})
    found = client.post(f"/production/rig/propose/{model}", json={"front": "+Z"}).json()
    assert found["parents"]["left_hand"] == "left_lower_arm" and "unity" in found["availableStandards"]
    assert client.post(f"/production/rig/propose/{model}", json={}).status_code == 422
    assert client.post(f"/production/rig/propose/{model}", json={"front": "forward"}).json()["code"] == "RIG_FRONT_INVALID"
    body = {"joints": found["joints"], "skeletonStandard": "unity", "front": "+Z"}
    assert client.post(f"/production/rig/bind/{model}", json={**body, "standard": "ue5"}).status_code == 422
    job = {"status": "queued", **client.post(f"/production/rig/bind/{model}", json=body).json()}
    deadline = time.monotonic() + 60
    while job["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        job = client.get(f"/production/jobs/{job['jobId']}").json()
    assert job["status"] == "succeeded", job
    assert job["asset"]["warnings"] == [] and store.asset(job["asset"]["id"])["skeletonStandard"] == "unity"

    server = create_compact_mcp(store)

    def call(action, params):
        result = asyncio.run(server.call_tool("motion", {"action": action, "asset_id": model, "params": params}))
        return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)

    assert call("propose_rig", {"front": "+Z"})["data"]["joints"] == found["joints"]
    assert call("propose_rig", {})["ok"] is False
    assert call("bind_rig", {"front": "+Z", "joints": found["joints"]})["ok"] is False
    assert call("bind_rig", body)["data"]["bones"] == 22
