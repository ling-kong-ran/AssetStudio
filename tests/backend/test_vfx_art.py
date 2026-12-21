"""core_daemon/vfx_art.py builds the same art geometry and instance transforms as the workshop.

Golden vectors from tests/vfx-art-golden.mjs (src/vfxArt/geometry.ts and artInstance()).
"""

import json
import math
from pathlib import Path

import pytest

from vfx_designs import form
from core_daemon import vfx_art

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "vfx_art_golden.json").read_text("utf8"))


@pytest.mark.parametrize("name", sorted(GOLDEN["geometry"]))
def test_geometry(name):
    surface = vfx_art.GEOMETRY[name]()
    for attr, values in (("position", surface.position), ("uv", surface.uv), ("detail", surface.detail)):
        want = GOLDEN["geometry"][name].get(attr)
        if want is None:
            continue
        flat = [v for row in values for v in row]
        size = len(values[0])
        assert len(values) == want["count"], (name, attr)
        assert abs(sum(flat) - want["sum"]) < 1e-3 * max(1, abs(want["sum"])), (name, attr)
        assert abs(sum(v * v for v in flat) - want["squares"]) < 1e-3 * max(1, want["squares"]), (name, attr)
        every = [v for i, v in enumerate(flat) if (i // size) % 101 == 0]
        assert max(abs(a - b) for a, b in zip(every, want["every101"])) < 2e-5, (name, attr)


def _matrix(position, q, scale):
    x, y, z, w = q
    r = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    # three.js elements are column-major.
    cols = [[r[row][col] * scale[col] for row in range(3)] + [0] for col in range(3)]
    return [v for col in cols for v in col] + [*position, 1]


def test_instance_transforms():
    for case in GOLDEN["transforms"]:
        position, q, scale = vfx_art.instance(
            case["pass"], {"seed": 17}, case["i"], case["pose"], case["vertical"], size=1.3, phase=0.3,
            direction=case.get("direction"),
        )
        got = _matrix(position, q, scale)
        assert max(abs(a - b) for a, b in zip(got, case["matrix"])) < 1e-5, case["pass"]


POSES = [
    [0.3, 0.6, -0.2, 0.4, 0.8, 1.1],
    [-0.1, 0.2, 0.4, -1.3, 0.5, 0.9],
    [0.0, 0.76, 0.0, 0.0, 1.0, 1.0],
    [0.45, 0.01, -0.3, 2.2, 0.56, 1.2],
]


def _pieces(name):
    return [vfx_art.instance(name, {"seed": 17}, i, p, False, size=1, phase=0.3) for i, p in enumerate(POSES)]


def _close(a, b, tol=1e-5):
    return max(abs(x - y) for x, y in zip(a, b)) < tol


def test_particle_passes():
    want = GOLDEN["particles"]
    motes = vfx_art.mote_rows(0.3, _pieces("gate"))[::37]
    assert len(motes) == len(want["motes"])
    for (x, y, z, _, w, h), row in zip(motes, want["motes"]):
        assert _close((x, y, z, w, h), row[:5])
    stars = vfx_art.piece_sprites("star", _pieces("star"), 0.3, 17)
    for got, row in zip(stars, want["stars"]):
        assert _close(got, row)
    for i, (t, row) in enumerate(zip(_pieces("trail"), want["trails"])):
        points, width = vfx_art.debris_trail(t, i, 17, 2.5)
        assert _close([v for p in points[::4] for v in p], [v for p in row["points"] for v in p])
        assert _close(width, row["width"])


def test_geometry_is_welded_without_loss():
    for name in vfx_art.GEOMETRY:
        positions, uvs, details, indices = vfx_art.geometry(name)
        surface = vfx_art.GEOMETRY[name]()
        assert len(indices) == len(surface.position)
        for k in range(0, len(indices), 997):
            i = indices[k]
            assert all(abs(a - b) < 1e-5 for a, b in zip(positions[3 * i:3 * i + 3], surface.position[k]))
        assert math.isfinite(sum(positions))


def test_godot_gets_art_meshes_and_others_keep_quads():
    import base64
    import struct

    from core_daemon import vfx_native

    item = form("portal", "portal")
    data = vfx_native.scene(item, "godot")
    meshed = [l for l in data["layers"] if l.get("mesh")]
    assert {p["name"] for l in meshed for p in l["mesh"]} >= {"throat", "gate", "aura"}
    for layer in meshed:
        assert layer["quads"] is False and len(layer["phase"]) == data["frames"] + 1
        for entry in layer["mesh"]:
            assert len(entry["transforms"]) == (data["frames"] + 1) * entry["pieces"] * 10
            assert entry["material"] in data["materials"]
    for mesh in data["meshes"].values():
        raw = base64.b64decode(mesh["positions"])
        positions = struct.unpack(f"<{len(raw) // 4}f", raw)
        raw = base64.b64decode(mesh["indices"])
        indices = struct.unpack(f"<{len(raw) // 4}i", raw)
        assert max(indices) < len(positions) // 3
    assert any(l["id"].endswith("_mote") for l in data["layers"])
    chunks = -(-data["materialFeatures"] // 4)
    assert len(data["materials"]["gate"]["weights"]) == 4 * (6 * chunks + 2) * 4
    assert not any(l.get("mesh") for l in vfx_native.scene(item, None)["layers"])


def test_unreal_and_glb_get_baked_art_meshes():
    """Unreal's plugin and glTF have no custom shader: per art pass the material baked into
    vertex colour and coverage, on the real geometry, with the per-frame piece transforms."""
    import io
    import zipfile

    from core_daemon import vfx_export, vfx_native

    item = form("portal", "portal")
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "unreal"))) as pack:
        motion = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("/motion.json"))))
    arts = [a for l in motion["layers"] for a in l.get("art", [])]
    assert {a["name"] for a in arts} >= {"throat", "gate", "aura"}
    for art in arts:
        n = len(art["vertices"]) // 3
        assert n % 3 == 0 and len(art["colors"]) == 4 * n
        assert len(art["transforms"]) == (motion["frames"] + 1) * art["pieces"] * 10
    assert "materials" not in motion and "meshes" not in motion
    assert not any(l.get("derive") for l in motion["layers"])

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fx.glb"
        vfx_export.compile_vfx([{**item, "id": "fx"}], path)
        raw = path.read_bytes()
    size = int.from_bytes(raw[12:16], "little")
    doc = json.loads(raw[20:20 + size])
    assert "KHR_materials_unlit" in doc.get("extensionsUsed", [])
    names = {m["name"] for m in doc["meshes"]}
    assert any(n.endswith("_throat") for n in names) and any(n.endswith("_gate") for n in names)
    assert any("COLOR_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])


def test_unity_reads_fixed_records():
    """Unity's JsonUtility needs lists of records with every field: meshes, materials with
    all settings, throat shells as two flat lists; the package carries Effect.shader."""
    import io
    import zipfile

    from core_daemon import vfx_native

    item = form("portal", "portal")
    data = vfx_native.scene(item, "unity")
    assert "materials" not in data and "meshes" not in data
    names = {m["name"] for m in data["effectMeshes"]}
    for material in data["effectMaterials"]:
        assert set(vfx_art.SETTING_DEFAULTS) <= set(material)
    for layer in data["layers"]:
        for entry in layer.get("mesh", []):
            assert entry["geometry"] in names and "shells" not in entry
            assert len(entry["shellSteps"]) == len(entry["shellFades"])
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "unity"))) as pack:
        shader = next(n for n in pack.namelist() if n.endswith("/Effect.shader"))
        text = pack.read(shader).decode()
        assert f"#define FEATURES {data['materialFeatures']}" in text
        assert any(n.endswith("/art_current.png") for n in pack.namelist())


def test_engines_derive_grains_and_trails():
    """Grains around a gate and debris trails are computed in the engines from the art data
    (same formulas as src/vfxArt/particles.ts, pinned above); the package carries no
    per-frame positions for them."""
    from core_daemon import vfx_native

    forms = json.loads((Path(__file__).parents[2] / "tools/vfx_verify/forms.json").read_text("utf8"))
    for name, kinds in (("portal", {"motes"}), ("art_vortex", {"trail"})):
        item = {"id": name, "name": name, "kind": "rune", "color": forms[name]["color"], "graph": forms[name]["graph"]}
        for target in ("godot", "unity"):
            data = vfx_native.scene(item, target)
            derived = [l for l in data["layers"] if l.get("derive")]
            assert {l["derive"] for l in derived} == kinds
            for layer in derived:
                assert layer["samples"] == [] and "lines" not in layer
                if layer["derive"] == "motes":
                    source = next(l for l in data["layers"] if l["id"] == layer["source"])
                    gate = next(p for p in source["mesh"] if p["name"] == "gate")
                    assert layer["count"] == vfx_art.MOTES * gate["pieces"]
                else:
                    assert len(layer["pieces"]) == 4 * layer["count"] * (data["frames"] + 1)
