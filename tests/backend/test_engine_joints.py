"""Jointed delivery packages, checked against the joints.json pose formula computed here in numpy.

Godot runs headless when an editor is discoverable. The Unity joint maths runs under dotnet with
minimal UnityEngine stubs, so it checks the conversion, not the Unity editor.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial import cKDTree

from core_daemon import editors
from core_daemon.delivery_audit import _geometry
from core_daemon.engine_lods import build_engine_lods
from core_daemon.game_bundle import _FILES, _ENGINE_GUIDE, bundle_engines, bundle_project
from core_daemon.motion_edit import _dump_glb, _load_glb
from core_daemon.multiview_glb import _GLB
from core_daemon.publish import bridge_scripts
from core_daemon.store import Problem

PROBES = Path(__file__).resolve().parents[1] / "engine_joints"

# name: centre, half size, pivot. glTF world, metres. A chest with a hinged lid, a latch fixed
# to it, a cambered wheel, a drawer and a turret that spins on the lid with a hinged barrel.
PARTS = {
    "Body": ((0, .2, 0), (.4, .2, .25), (0, .2, 0)),
    "Lid": ((0, .43, 0), (.4, .03, .25), (0, .43, 0)),
    "Latch": ((0, .41, .27), (.04, .03, .02), (0, .41, .27)),
    "Wheel": ((.45, .1, .15), (.03, .1, .1), (.45, .1, .15)),
    "Drawer": ((0, .12, .1), (.3, .06, .15), (0, .12, .1)),
    "Turret": ((.15, .5, 0), (.07, .04, .07), (.15, .46, 0)),
    "Barrel": ((.15, .5, .14), (.015, .015, .08), (.15, .5, .06)),
}
JOINTS = [
    {"name": "Lid", "type": "hinge", "axis": [-1, 0, 0], "origin": [0, .4, -.25], "range": [0, 100],
     "parent": "Body", "verified": True},
    {"name": "Latch", "type": "fixed", "parent": "Lid"},
    {"name": "Wheel", "type": "spin", "axis": [.8, .6, 0], "origin": [.45, .1, .15], "parent": None,
     "verified": True},
    {"name": "Drawer", "type": "slide", "axis": [0, 0, 1], "range": [0, .2], "parent": "Body", "verified": True},
    {"name": "Turret", "type": "spin", "axis": [0, 1, 0], "origin": [.15, .46, 0], "parent": "Lid",
     "verified": True},
    {"name": "Barrel", "type": "hinge", "axis": [-1, 0, 0], "origin": [.15, .5, .06], "range": [-10, 45],
     "declaredRange": [-10, 60], "parent": "Turret", "verified": False},
]
POSES = [
    {"name": "rest", "values": {}, "lod": 0},
    {"name": "open", "values": {"Lid": 60, "Wheel": 450, "Drawer": .12, "Turret": -35, "Barrel": 20}, "lod": 0},
    {"name": "open far", "values": {"Lid": 60, "Wheel": 450, "Drawer": .12, "Turret": -35, "Barrel": 20}, "lod": 2},
    {"name": "clamped", "values": {"Lid": 150, "Drawer": -.3, "Turret": 725, "Barrel": -40, "Latch": 30}, "lod": 1},
    {"name": "chain", "values": {"Lid": 95, "Turret": 90, "Barrel": 45}, "lod": 0},
]
# The nested variant puts every part under a rotated, moved root and turns the barrel at rest.
ROOT = {"translation": [.3, -.1, .2], "rotation": [0, np.sin(np.pi / 12), 0, np.cos(np.pi / 12)]}


def _box(writer, centre, half, steps=3):
    axis = np.linspace(-1, 1, steps + 1)
    u, v = (g.ravel() for g in np.meshgrid(axis, axis))
    a = np.arange(u.size).reshape(steps + 1, steps + 1)[:-1, :-1].ravel()
    grid = np.r_[np.column_stack((a, a + 1, a + steps + 2)), np.column_stack((a, a + steps + 2, a + steps + 1))]
    points, normals, faces = [], [], []
    for i in range(3):
        for side in (-1, 1):
            p = np.roll(np.column_stack((u, side * v, np.full(u.size, side))), i, axis=1)
            faces.append(grid + sum(len(x) for x in points))
            points.append(p * half + centre)
            normals.append(np.tile(np.roll([0, 0, side], i), (len(p), 1)))
    attrs = {"POSITION": writer.array(np.vstack(points), "VEC3", True), "NORMAL": writer.array(np.vstack(normals), "VEC3")}
    return {"attributes": attrs, "material": 0, "indices": writer.array(np.vstack(faces).ravel(), "SCALAR")}


def _quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _fixture(path, nested=False):
    writer = _GLB()
    writer.material("Paint", color=[150, 120, 90], metallic=0.0, roughness=.6)
    turn = _quat([0, 0, np.sin(np.pi / 18), np.cos(np.pi / 18)]) if nested else np.eye(3)
    meshes = [{"name": n, "primitives": [_box(writer, (np.subtract(c, p) @ turn) if n == "Barrel" else np.subtract(c, p), h)]}
              for n, (c, h, p) in PARTS.items()]
    path.write_bytes(writer.pack({}))
    doc = _load_glb(path)
    doc.gltf["meshes"] = meshes
    doc.gltf["nodes"] = [{"name": n, "mesh": i, "translation": list(p)} for i, (n, (_, _, p)) in enumerate(PARTS.items())]
    doc.gltf["scenes"] = [{"nodes": list(range(len(PARTS)))}]
    joints = json.loads(json.dumps(JOINTS))
    if nested:
        doc.gltf["nodes"][-1]["rotation"] = [0, 0, np.sin(np.pi / 18), np.cos(np.pi / 18)]
        doc.gltf["nodes"].append({"name": "Root", "children": list(range(len(PARTS))), **ROOT})
        doc.gltf["scenes"] = [{"nodes": [len(PARTS)]}]
        rotation, offset = _quat(ROOT["rotation"]), np.array(ROOT["translation"])
        for joint in joints:
            if "axis" in joint:
                joint["axis"] = (rotation @ joint["axis"]).tolist()
            if "origin" in joint:
                joint["origin"] = (rotation @ joint["origin"] + offset).tolist()
    path.write_bytes(_dump_glb(doc))
    return joints


def _package(tmp_path, name, nested=False, joints=True):
    game = tmp_path / name
    data = _fixture(tmp_path / f"{name}.glb", nested)
    build_engine_lods(tmp_path / f"{name}.glb", game, budget=6 * 18 * len(PARTS))
    if joints:
        document = {"version": 1, "space": "glTF world, +Y up, right-handed, metres. Angles in degrees, "
                    "right-hand rule about axis.", "joints": data}
        (game / "joints.json").write_text(json.dumps(document), encoding="utf-8")
    bundle_project(game, tmp_path / f"{name}.godot.zip")
    return game, data


def _rotation(axis, degrees):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(degrees)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def _applied(joint, value):
    if joint["type"] == "fixed":
        return 0.0
    return value if joint["type"] == "spin" else float(np.clip(value, *joint["range"]))


def _motions(joints, values, pivots):
    """World motion of each part: the joint transforms of its chain, outermost first."""
    by_name = {j["name"]: j for j in joints}

    def chain(name):
        joint = by_name.get(name)
        if joint is None:
            return np.eye(4)
        m = np.eye(4)
        value = _applied(joint, values.get(name, 0))
        if joint["type"] == "slide":
            m[:3, 3] = np.asarray(joint["axis"]) / np.linalg.norm(joint["axis"]) * value
        elif joint["type"] != "fixed":
            origin = np.asarray(joint.get("origin", pivots[name]))
            m[:3, :3] = _rotation(joint["axis"], value)
            m[:3, 3] = origin - m[:3, :3] @ origin
        return (chain(joint["parent"]) if joint.get("parent") else np.eye(4)) @ m

    return {name: chain(name) for name in pivots}


def _apply(m, points):
    return np.asarray(points) @ m[:3, :3].T + m[:3, 3]


def _colliders(game):
    rows = json.loads((game / "colliders.json").read_text("utf-8"))["colliders"]
    return {c["name"]: (np.array(c["matrix"]).reshape(4, 4).T, np.array(c["points"])) for c in rows}


def _lod_faces(game, level):
    doc = _load_glb(game / f"lod{level}.glb")
    out = {}
    for node in doc.gltf["nodes"]:
        if "mesh" in node:
            prim = doc.gltf["meshes"][node["mesh"]]["primitives"][0]
            pos, faces = _geometry(doc, prim, np.eye(4))
            out[node["name"]] = pos[faces].reshape(-1, 3)
    return out


def test_bundles_without_joints_keep_their_files(tmp_path):
    game, _ = _package(tmp_path, "plain", joints=False)
    with ZipFile(tmp_path / "plain.godot.zip") as archive:
        # The licence the package was exported under travels with it: a manifest and one line in the README.
        assert archive.namelist() == [*_FILES, "manifest.json", "lod0.glb", "lod1.glb", "lod2.glb", "colliders.json"]
        assert all(archive.read(name).decode() == text for name, text in _FILES.items() if name != "README.txt")
        assert archive.read("README.txt").decode().startswith(_FILES["README.txt"].rstrip("\n"))
        assert json.loads(archive.read("manifest.json")) | {"licence": "commercial", "licenceUntil": "perpetual"} == json.loads(archive.read("manifest.json"))
    assert bundle_engines(game, tmp_path / "plain.engines.zip")
    with ZipFile(tmp_path / "plain.engines.zip") as archive:
        assert "joints.json" not in str(archive.namelist()) and "AssetStudioJoint" not in str(archive.namelist())
        assert archive.read("README.txt").decode().startswith(_ENGINE_GUIDE.rstrip("\n"))


def test_jointed_bundles_carry_joints_and_runtime(tmp_path):
    game, _ = _package(tmp_path, "chest")
    text = (game / "joints.json").read_bytes()
    with ZipFile(tmp_path / "chest.godot.zip") as archive:
        assert archive.read("joints.json") == text
        assert "func set_joint(" in archive.read("asset.gd").decode()
        assert "_joint_sliders()" in archive.read("main.gd").decode()
        assert "set_joint" in archive.read("README.txt").decode()
    assert bundle_engines(game, tmp_path / "chest.engines.zip")
    with ZipFile(tmp_path / "chest.engines.zip") as archive:
        assert archive.read("Model/joints.json") == text
        assert archive.read("Unity/Assets/AssetStudio/AssetStudioJoint.cs") == (
            bridge_scripts() / "unity/AssetStudioJoint.cs").read_bytes()
        guide = archive.read("README.txt").decode()
        assert "joints.json" in guide and "运动约束" not in guide
        assert "glTFast 6.21.0" in guide and "预制体和关节" in guide
        assert "保留 GLB 层级和局部轴心" in guide and "SourceArt/AssetStudio" in guide
        assert archive.read("Unreal/import_parts.py") == (bridge_scripts() / "unreal/import_parts.py").read_bytes()


def _godot():
    try:
        return editors.resolve_editor_path("godot")
    except Problem:
        return None


def _run(args, cwd=None, timeout=900):
    result = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, check=False)
    text = result.stdout.decode("utf-8", errors="replace")
    assert result.returncode == 0, text[-4000:]
    return text


def _close(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    error = float(np.abs(a - b).max()) if a.size else 0.0
    assert error < tol, error
    return error


@pytest.mark.skipif(_godot() is None, reason="requires Godot 4")
def test_godot_poses_match_the_joint_formula(tmp_path):
    project = tmp_path / "project"
    names, data = {}, {}
    for package, nested in (("flat", False), ("nested", True)):
        game, data[package] = _package(tmp_path, package, nested)
        with ZipFile(tmp_path / f"{package}.godot.zip") as archive:
            archive.extractall(project / package)
        names[package] = [c["name"] for c in json.loads((game / "colliders.json").read_text())["colliders"]]
    shutil.move(project / "flat/project.godot", project / "project.godot")
    request = {"packages": ["flat", "nested"], "names": names, "poses": POSES, "slider": "Lid"}
    (tmp_path / "request.json").write_text(json.dumps(request))
    text = _run([_godot(), "--headless", "--path", project, "--script", PROBES / "joint_probe.gd", "--",
                 tmp_path / "request.json", tmp_path / "result.json"])
    assert "JOINT_PROBE_OK" in text and "SCRIPT ERROR" not in text and "ERROR:" not in text, text[-4000:]
    result = json.loads((tmp_path / "result.json").read_text())
    worst = {"hull": 0.0, "faces": 0.0}
    for package, out in result["packages"].items():
        game = tmp_path / package
        colliders = _colliders(game)
        pivots = {name: matrix[:3, 3] for name, (matrix, _) in colliders.items()}
        assert out["names"] == [j["name"] for j in data[package]]
        barrel = out["joints"]["Barrel"]
        assert barrel["range"] == [-10, 45] and barrel["declaredRange"] == [-10, 60] and barrel["verified"] is False
        assert "range" not in out["joints"]["Wheel"] and out["joints"]["Latch"]["type"] == "fixed"
        _close(out["joints"]["Drawer"]["origin"], pivots["Drawer"], 1e-6)
        spec = {j["name"]: j for j in data[package]}
        for request_pose, pose in zip(POSES, out["poses"]):
            values = request_pose["values"]
            for joint, (returned, stored) in pose["applied"].items():
                assert returned == stored == pytest.approx(_applied(spec[joint], values[joint]), abs=1e-6)
            motions = _motions(data[package], values, pivots)
            lod = _lod_faces(game, request_pose["lod"])
            for name, part in pose["parts"].items():
                matrix, points = colliders[name]
                assert part["lod"]
                assert part["body"] == ("AnimatableBody3D" if name in spec else "StaticBody3D")
                expected_parent = spec[name].get("parent") if name in spec else None
                assert part["parent"] == (expected_parent or ("Root" if package == "nested" else ""))
                worst["hull"] = max(worst["hull"], _close(part["hull"], _apply(motions[name] @ matrix, points), 2e-6))
                faces = np.array(part["faces"])
                reference = _apply(motions[name] @ matrix, lod[name])
                assert len(faces) == len(reference)
                error = max(cKDTree(reference).query(faces)[0].max(), cKDTree(faces).query(reference)[0].max())
                # Godot stores imported vertices as 16-bit values within each mesh's bounds.
                assert error < 5e-5, (package, pose["name"], name, error)
                worst["faces"] = max(worst["faces"], error)
        # Same pose at LOD0 and LOD2: fewer triangles, identical collider placement.
        assert sum(map(len, _lod_faces(game, 2).values())) < sum(map(len, _lod_faces(game, 0).values()))
        assert out["poses"][1]["parts"]["Barrel"]["hull"] == out["poses"][2]["parts"]["Barrel"]["hull"]
    demo = result["demo"]
    assert sorted(demo["sliders"]) == ["Barrel", "Drawer", "Lid", "Turret", "Wheel"]
    assert demo["yawAfterSlider"] == 0 and demo["joint"] > 0 and demo["slider"] == pytest.approx(demo["joint"])
    assert demo["yawAfterOrbit"] == pytest.approx(-40 * 0.008)
    print(result["version"], "worst hull error", worst["hull"], "worst LOD vertex error", worst["faces"])


def _dotnet():
    found = os.environ.get("DOTNET") or shutil.which("dotnet") or str(Path.home() / ".local/bin/dotnet")
    return found if Path(found).is_file() else None


@pytest.mark.skipif(_dotnet() is None, reason="requires the .NET SDK")
def test_unity_joint_maths_mirrors_the_gltf_pose(tmp_path):
    game, joints = _package(tmp_path, "chest")
    colliders = _colliders(game)
    mirror = np.diag([-1.0, 1, 1])
    parts = {}
    for name, (matrix, points) in colliders.items():
        # Delivered Unity packages have translation-only parts. glTFast mirrors X.
        assert np.allclose(matrix[:3, :3], np.eye(3))
        parts[name] = {"position": (mirror @ matrix[:3, 3]).tolist(), "points": (points @ mirror).tolist()}
    build = tmp_path / "unity"
    build.mkdir()
    for file in (bridge_scripts() / "unity/AssetStudioJoint.cs", PROBES / "UnityStubs.cs", PROBES / "JointProbe.cs"):
        shutil.copy(file, build)
    (build / "JointProbe.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        "<TargetFramework>net$(BundledNETCoreAppTargetFrameworkVersion)</TargetFramework>"
        "<Nullable>disable</Nullable><TreatWarningsAsErrors>true</TreatWarningsAsErrors>"
        "<NoWarn>CS0414;CS0649</NoWarn></PropertyGroup></Project>")
    (tmp_path / "request.json").write_text(json.dumps({"parts": parts, "joints": joints, "poses": POSES}))
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", DOTNET_SKIP_FIRST_TIME_EXPERIENCE="1")
    subprocess.run([_dotnet(), "build", "-nologo", "-v:q", "-o", build / "out"], cwd=build, env=env, check=True,
                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    text = _run([_dotnet(), build / "out/JointProbe.dll", tmp_path / "request.json", tmp_path / "result.json"])
    assert "UNITY_JOINT_OK" in text, text
    result = json.loads((tmp_path / "result.json").read_text())
    spec = {j["name"]: j for j in joints}
    worst = 0.0
    for pose, out in zip(POSES, result["poses"]):
        motions = _motions(joints, pose["values"], {n: m[:3, 3] for n, (m, _) in colliders.items()})
        for joint, value in out["values"].items():
            assert value == pytest.approx(_applied(spec[joint], pose["values"].get(joint, 0)), abs=1e-5)
        for name, points in out["points"].items():
            matrix, local = colliders[name]
            expected = _apply(motions[name] @ matrix, local) @ mirror
            worst = max(worst, _close(points, expected, 2e-6))
    assert result["parents"] == {j["name"]: j["parent"] or "" for j in joints}
    print("worst Unity point error", worst)
