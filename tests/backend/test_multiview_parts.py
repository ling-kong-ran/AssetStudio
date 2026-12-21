"""Verify node transforms, calibrated shared charts and hidden paint on disk."""

import numpy as np
import pytest

from core_daemon.delivery_audit import _geometry, audit_delivery
from core_daemon.engine_lods import build_engine_lods
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.multiview_glb import build_textured_glb
from core_daemon.voxel_carving import carve_multiview_voxel_mesh


def _scene():
    # Only the first two solids are visible in front. Interleave face order
    # so a writer cannot infer index ranges from triangle order.
    cube = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float
    )
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]])
    offsets = np.array([[0, 0, 0], [2, 0, 0], [0, 1.5, 0]])
    parts = [
        dict(name=f"piece {i}", start=i * 8, stop=i * 8 + 8, pivot=(p + [0.25, 0.5, 0.75]).tolist())
        for i, p in enumerate(offsets)
    ]
    mesh = dict(
        _verts=np.vstack([cube + p for p in offsets]),
        _parts=parts,
        _quads=np.stack([quads + 8 * i for i in range(3)], axis=1).reshape(-1, 4),
        _projection=dict(
            scales={"front": 48},
            bbs={"front": [8, 152, 4, 52]},
            origin=[-1.5, 0, -0.5],
            z_origin=0,
            scale_world=1,
        ),
    )
    mask = np.zeros((64, 160), bool)
    rgb = np.full((*mask.shape, 3), [255, 0, 255], np.uint8)
    for x, color in [(8, (208, 45, 32)), (104, (25, 60, 220))]:
        mask[4:52, x : x + 48] = True
        rgb[4:52, x : x + 48] = color
        # Small marks on the exact triangle centers should stay on the front.
        for k in (16, 32):
            rgb[k + 3 : k + 6, x + k - 1 : x + k + 2] = 255
    return mesh, {"front": (rgb, mask)}


def test_independent_pivots_shared_camera_and_cross_part_occlusion(tmp_path):
    mesh, views = _scene()
    data, stats = build_textured_glb(mesh, views, complete=True, metallic=0.1, roughness=0.65)
    path = tmp_path / "pieces.glb"
    path.write_bytes(data)
    doc = _load_glb(path)
    gltf = doc.gltf
    assert gltf["extras"]["assetStudioMultiview"] == stats
    assert stats["partNames"] == [p["name"] for p in mesh["_parts"]]
    assert stats["meshCount"] == 3 and stats["triangles"] == 36
    assert stats["projectedTriangles"] == 4 and stats["inferredTriangles"] == 0
    assert stats["inferredColorTriangles"] == 20 and stats["noEvidenceTriangles"] == 12
    assert stats["fallbackReasons"]["occluded"] == 2
    assert stats["textureCount"] == 1 and stats["materials"] == 3
    assert gltf["scenes"][0]["nodes"] == [0, 1, 2]
    for i, (node, part) in enumerate(zip(gltf["nodes"], mesh["_parts"])):
        x, y, z = part["pivot"]
        assert node == {"name": part["name"], "mesh": i, "translation": [x, z, -y]}
        prims = gltf["meshes"][i]["primitives"]
        assert len(prims) == (2 if i < 2 else 1)
        points = []
        for prim in prims:
            attr = prim["attributes"]
            pos, tri = _geometry(doc, prim, np.eye(4))
            world = (pos + node["translation"])[:, [0, 2, 1]] * [1, -1, 1]
            points.extend(world[tri.ravel()])
            uv = _read_accessor(doc, attr["TEXCOORD_0"])
            a, b, c = uv[tri].transpose(1, 0, 2)
            assert np.all(np.linalg.det(np.stack([b - a, c - a], axis=1)) != 0)
            mat = gltf["materials"][prim["material"]]
            pbr = mat["pbrMetallicRoughness"]
            if "baseColorTexture" in pbr:
                assert i < 2 and pbr["baseColorTexture"]["index"] == 0
                np.testing.assert_allclose(uv, np.c_[world[:, 0] / 3, 1 - world[:, 2]], atol=1e-6)
            elif i < 2:
                rgb = np.array([(208, 45, 32), (25, 60, 220)][i]) / 255
                color = _read_accessor(doc, attr["COLOR_0"])
                assert mat["extras"]["surfaceSource"] == "inferred"
                assert np.allclose(color, ((rgb + 0.055) / 1.055) ** 2.4)
            else:
                assert "COLOR_0" not in attr and mat["extras"]["surfaceSource"] == "unobserved"
                assert "baseColorFactor" not in pbr
        assert set(map(tuple, points)) == set(map(tuple, mesh["_verts"][i * 8 : i * 8 + 8]))
    audit = audit_delivery(path, expected_parts=stats["partNames"])
    assert audit["structure"]["independentPivotCandidates"]
    assert audit["vertexColorAreaPct"] == stats["inferredColorAreaPct"]
    assert audit["plainAreaPct"] == stats["noEvidenceAreaPct"]
    assert audit["zeroAreaTexturedUVs"] == audit["degenerateTriangles"] == 0


def test_broad_regions_survive_local_completion_and_lods(tmp_path):
    mask = np.ones((64, 64), bool)
    rgb = np.empty((64, 64, 3), np.uint8)
    rgb[:32], rgb[32:] = (20, 192, 65), (200, 40, 42)
    mesh = carve_multiview_voxel_mesh({"front": mask, "right": mask}, resolution=32)
    mesh["_parts"] = [dict(name="block", pivot=[0, 0, 1], start=0, stop=len(mesh["_verts"]))]
    data, stats = build_textured_glb(mesh, {"front": (rgb, mask)}, metallic=0.1, roughness=0.65)
    path = tmp_path / "source.glb"
    path.write_bytes(data)
    assert stats["noEvidenceTriangles"] == 0
    lods = build_engine_lods(path, tmp_path / "engine", budget=1600)
    assert all(lod["withinBudget"] for lod in lods["lods"])
    for path in [path, *(tmp_path / "engine").glob("*.glb")]:
        doc = _load_glb(path)
        assert len(doc.gltf["meshes"][0]["primitives"]) == 2
        prim = doc.gltf["meshes"][0]["primitives"][1]
        pos, _ = _geometry(doc, prim, np.eye(4))
        color = _read_accessor(doc, prim["attributes"]["COLOR_0"])
        for sign, channel in [(1, 1), (-1, 0)]:
            back = (pos[:, 2] < -0.8) & (pos[:, 1] * sign > 0.7)
            assert back.any() and np.all(color[back, channel] > 0.4)
        audit = audit_delivery(path)
        assert audit["degenerateTriangles"] == audit["zeroAreaTexturedUVs"] == 0


def test_synthetic_cameras_do_not_supply_real_paint_evidence():
    mesh, views = _scene()
    _, stats = build_textured_glb(mesh, views, inferred_views=["front"], metallic=0.1, roughness=0.65)
    assert stats["projectedTriangles"] == stats["inferredColorTriangles"] == 0
    assert stats["inferredTriangles"] == 4 and stats["noEvidenceTriangles"] == 32


@pytest.mark.parametrize("mismatch", [None, "kind", "axis", "color", "pattern", "span", "height"])
def test_fully_occluded_peer_requires_two_matching_observed_colors(tmp_path, mismatch):
    mesh, views = _scene()
    for part in mesh["_parts"]:
        part.update(kind="parallel", axis=2)
    rgb = views["front"][0]
    if mismatch != "color":
        rgb[4:52, 104:152] = (196, 50, 38)
    if mismatch in ("axis", "kind"):
        mesh["_parts"][1][mismatch] = 0 if mismatch == "axis" else "other"
    elif mismatch == "span":
        mesh["_verts"][8:16, 1] *= 0.50
    elif mismatch == "height":
        mesh["_verts"][8:16, 2] += 0.20
    elif mismatch == "pattern":
        rgb[4:28, 104:152] = (20, 200, 40)
    data, stats = build_textured_glb(mesh, views, metallic=0.1, roughness=0.65)
    if mismatch:
        assert not stats["peerColorSources"]
        assert stats["peerInferredTriangles"] == 0 and stats["noEvidenceTriangles"] == 12
        return
    assert stats["peerColorSources"] == {"piece 2": ["piece 0", "piece 1"]}
    assert stats["inferredColorTriangles"] == 32 and stats["peerInferredTriangles"] == 12
    assert stats["noEvidenceTriangles"] == 0
    path = tmp_path / "peers.glb"
    path.write_bytes(data)
    doc = _load_glb(path)
    prim = doc.gltf["meshes"][2]["primitives"][0]
    colors = _read_accessor(doc, prim["attributes"]["COLOR_0"])
    assert np.allclose(colors, ((np.array([202, 47.5, 35]) / 255 + 0.055) / 1.055) ** 2.4)


@pytest.mark.parametrize(
    "change",
    [
        {"name": "piece 0"},
        {"pivot": [0, np.nan, 1]},
        {"start": 7},
        {"stop": 15},
    ],
)
def test_reject_invalid_parts(change):
    mesh, views = _scene()
    mesh["_parts"][1].update(change)
    with pytest.raises(ValueError, match="part"):
        build_textured_glb(mesh, views, metallic=0.1, roughness=0.65)


def test_reject_faces_spanning_multiple_parts():
    mesh, views = _scene()
    mesh["_parts"][0]["stop"] = mesh["_parts"][1]["start"] = 7
    with pytest.raises(ValueError, match="part"):
        build_textured_glb(mesh, views, metallic=0.1, roughness=0.65)
