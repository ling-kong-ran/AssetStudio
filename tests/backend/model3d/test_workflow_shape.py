"""Sculpting and edge sharpness of one part (core_daemon/workflow/shape.py)."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull, HalfspaceIntersection

from glb_fixture import GlbBuilder, quaternion, read_mesh, unpack_glb, world_matrix
from stage_quality_helpers import make_box_mesh
from core_daemon import stage_quality
from core_daemon.store import Problem, inspect_glb_bytes_meta
from core_daemon.workflow import edits, shape

# The faces of a unit cube at the origin: outward normal and corners, counter-clockwise.
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
SIDES = {"top": ((0, 1, 0), (3, 7, 6, 2)), "bottom": ((0, -1, 0), (0, 1, 5, 4)), "front": ((0, 0, 1), (4, 5, 6, 7)),
         "back": ((0, 0, -1), (1, 0, 3, 2)), "right": ((1, 0, 0), (5, 1, 2, 6)), "left": ((-1, 0, 0), (0, 4, 7, 3))}


def model(*meshes, nodes=None, **gltf) -> bytes:
    glb = GlbBuilder()
    return glb.pack(nodes or [{"name": "Part", "mesh": 0}], [glb.primitive(mesh) for mesh in meshes], **gltf)


def box(size, subdiv: int, center=(0.0, 0.0, 0.0)) -> dict:
    pos, faces, normals, uvs = make_box_mesh(size, center, subdiv=subdiv)
    return {"pos": pos, "faces": faces.astype(int), "normals": normals, "uvs": uvs}


def panel(cells: int, heights=0.0) -> dict:
    """A 2 x 2 square facing up."""
    line = np.linspace(-1, 1, cells + 1)
    x, z = np.meshgrid(line, line)
    pos = np.column_stack([x.ravel(), np.broadcast_to(heights, x.shape).ravel(), z.ravel()])
    a = (np.arange(cells)[:, None] * (cells + 1) + np.arange(cells)).ravel()
    faces = np.stack([a, a + cells + 1, a + cells + 2, a, a + cells + 2, a + 1], axis=1).reshape(-1, 3)
    return {"pos": pos, "faces": faces, "normals": np.tile([0.0, 1.0, 0.0], (len(pos), 1)), "uvs": pos[:, [0, 2]] / 2 + 0.5}


def soft_box(*soft: str, share: bool = True) -> dict:
    """A cube of 12 triangles with averaged normals across the named edges, such as "top front". The sides of such an
    edge use the same vertices, or copies of them."""
    pairs = [set(names.split()) for names in soft]

    def blended(side: str, corner: int) -> frozenset[str]:
        found = {side}
        for _ in range(2):
            found |= {other for other, (_, quad) in SIDES.items()
                      if corner in quad and any({one, other} in pairs for one in found)}
        return frozenset(found)

    ids, pos, normals, uvs, faces = {}, [], [], [], []
    for side, (_, quad) in SIDES.items():
        for corner, uv in zip(quad, ((0, 0), (1, 0), (1, 1), (0, 1))):
            group = blended(side, corner)
            key = (corner, group if share else side)
            if key not in ids:
                ids[key] = len(pos)
                total = np.sum([SIDES[name][0] for name in group], axis=0, dtype=float)
                pos.append(CORNERS[corner])
                normals.append(total / np.linalg.norm(total))
                uvs.append(uv)
        a, b, c, d = (ids[corner, blended(side, corner) if share else side] for corner in quad)
        faces += [[a, b, c], [a, c, d]]
    return {"pos": pos, "normals": normals, "uvs": np.array(uvs, dtype=float), "faces": faces}


def chamfered_box() -> dict:
    """A cube with 11 of its 12 edges cut at 45 degrees. The edge between +y and +z is square, with averaged normals."""
    square = np.array([0.0, 1.0, 1.0]) / math.sqrt(2)
    planes = [[*np.eye(3)[axis] * sign, -0.5] for axis, sign in product(range(3), (1, -1))]
    for (a, b), one, other in product(((0, 1), (0, 2), (1, 2)), (1, -1), (1, -1)):
        normal = (np.eye(3)[a] * one + np.eye(3)[b] * other) / math.sqrt(2)
        if not np.allclose(normal, square):
            planes.append([*normal, -math.sqrt(2) * 0.46])
    points = np.unique(np.round(HalfspaceIntersection(np.array(planes), np.zeros(3)).intersections, 9), axis=0)
    pos, normals = [], []
    for simplex in ConvexHull(points).simplices:
        tri = points[simplex]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if normal @ tri.mean(axis=0) < 0:
            tri, normal = tri[::-1], -normal
        normal /= np.linalg.norm(normal)
        beside = max(normal[1], normal[2]) > 0.9999
        pos += list(tri)
        normals += [square if beside and np.allclose(point[1:], 0.5) else normal for point in tri]
    return {"pos": pos, "normals": normals, "faces": np.arange(len(pos))}


def sculpt(mode, amount, center=(0.0, 0.0, 0.0), radius=0.5, part="Part", ident="op"):
    return {"id": ident, "tool": "shape", "target": {"part": part, "region": {"center": list(center), "radius": radius}},
            "params": {"mode": mode, "amount": amount}}


def edge_op(edge, style=None, part="Part", ident="op"):
    return {"id": ident, "tool": "shape", "target": {"part": part},
            "params": {"mode": "edge", "edge": edge, **({"style": style} if style else {})}}


def apply(tmp_path, raw: bytes, ops, out: str = "out"):
    source = tmp_path / "source.glb"
    source.write_bytes(raw)
    result = shape.apply_shape(source, ops, tmp_path / out)
    assert source.read_bytes() == raw
    return result, Path(result["path"]).read_bytes()


def soft_edges(tmp_path, raw: bytes, part: str = "Part"):
    file = tmp_path / "edges.glb"
    file.write_bytes(raw)
    return shape.soft_edges(file, part)


def assert_watertight(raw: bytes, part: str = "Part") -> None:
    mesh = read_mesh(raw, part)
    topology = stage_quality._analyze_part_topology(mesh["world"], mesh["faces"], None)
    assert topology["isClosed"] is True
    assert len(topology["boundaryEdges"]) == len(topology["nonManifoldEdges"]) == 0
    assert topology["degenerateMask"].sum() == topology["inwardMask"].sum() == 0


# ---------------------------------------------------------------- sculpting


def test_inflate_moves_one_part_along_its_normals_and_fades_out_at_the_radius(tmp_path):
    raw = model(panel(16), box((1, 1, 1), 2, (3.0, 0.5, 0.0)),
                nodes=[{"name": "Panel", "mesh": 0}, {"name": "Other", "mesh": 1, "translation": [0.5, 0.0, 0.0]}],
                materials=[{"name": "GroundMat", "pbrMetallicRoughness": {"roughnessFactor": 0.5}}])
    radius = 0.625  # a vertex at x = 0.625 lies on the border
    result, after = apply(tmp_path, raw, sculpt("inflate", 0.4, radius=radius, part="Panel"))
    assert result["applied"] == ["op"] and result["reconfirm"] == []
    old, new = unpack_glb(raw)[0], unpack_glb(after)[0]
    assert new["nodes"] == old["nodes"] and new["materials"] == old["materials"]
    assert inspect_glb_bytes_meta(after)["mesh_count"] == 2
    assert np.array_equal(read_mesh(after, "Other")["pos"], read_mesh(raw, "Other")["pos"])

    before = read_mesh(raw, "Panel")["pos"]
    moved = read_mesh(after, "Panel")["pos"] - before
    inside = np.linalg.norm(before, axis=1) < radius - 1e-6
    assert np.allclose(moved[~inside], 0.0, atol=1e-7)
    assert np.allclose(moved[inside][:, [0, 2]], 0.0, atol=1e-6) and np.all(moved[inside, 1] > 0.0)
    ray = (np.abs(before[:, 2]) < 1e-6) & (before[:, 0] >= -1e-6) & inside
    assert ray.sum() >= 4 and np.all(np.diff(moved[ray, 1][np.argsort(before[ray, 0])]) < -1e-5)

    for name, mode, amount, times in (("twice", "inflate", 0.8, 2), ("negative", "inflate", -0.4, -1), ("deflate", "deflate", 0.4, -1)):
        _, other = apply(tmp_path, raw, sculpt(mode, amount, radius=radius, part="Panel"), name)
        assert np.allclose(read_mesh(other, "Panel")["pos"] - before, moved * times, atol=1e-5), name


def test_smooth_reduces_variance_of_noisy_region_only(tmp_path):
    raw = model(panel(14, np.random.default_rng(42).normal(0.0, 0.08, size=(15, 15))))
    before = read_mesh(raw, "Part")["pos"]
    distance = np.linalg.norm(before, axis=1)
    variance = [np.var(before[distance < 0.55, 1])]
    for amount in (0.25, 0.9):
        _, after = apply(tmp_path, raw, sculpt("smooth", amount, radius=0.65), str(amount))
        pos = read_mesh(after, "Part")["pos"]
        assert np.allclose(pos[distance > 0.65], before[distance > 0.65], atol=1e-7)
        variance.append(np.var(pos[distance < 0.55, 1]))
    assert variance[2] < variance[1] < variance[0] and variance[2] < 0.45 * variance[0]


def test_thicken_and_thin_scale_along_normals_proportionally(tmp_path):
    raw = model(box((2.0, 0.4, 0.8), 4))
    before = read_mesh(raw, "Part")["pos"]
    # The radius is so large that the fading plays no part.
    thicker, thinner = (read_mesh(apply(tmp_path, raw, sculpt(mode, 0.5, radius=100), mode)[1], "Part")["pos"] - before
                        for mode in ("thicken", "thin"))
    assert np.allclose(thinner, -thicker, atol=1e-5)
    x, y = (thicker[np.argmin(np.linalg.norm(before - centre, axis=1))] for centre in ([1.0, 0, 0], [0, 0.2, 0]))
    assert x[0] > 0 and np.allclose(x[1:], 0, atol=1e-6) and np.allclose(y[[0, 2]], 0, atol=1e-6)
    assert x[0] == pytest.approx(5 * y[1], rel=1e-3)


def test_model_space_region_with_rotated_scaled_parent(tmp_path):
    raw = model(box((1, 1, 1), 4), box((0.4, 0.4, 0.4), 1), nodes=[
        {"name": "Parent", "children": [1], "translation": [2.0, -0.5, 1.5],
         "rotation": quaternion((0.3, 1.0, -0.2), 53), "scale": [1.8, 0.7, 2.2]},
        {"name": "Child", "mesh": 0, "translation": [0.4, 0.2, -0.3], "rotation": quaternion((1.0, 0.0, 0.5), 29),
         "scale": [1.1, 1.3, 0.85]},
        {"name": "Sibling", "mesh": 1, "translation": [-3.0, 0.0, 0.0]}])
    before = read_mesh(raw, "Child")
    top = np.argmin(np.linalg.norm(before["pos"] - [0.0, 0.5, 0.0], axis=1))
    centre, radius = before["world"][top], 0.75
    distance = np.linalg.norm(before["world"] - centre, axis=1)
    inside = distance < radius
    assert not np.array_equal(np.linalg.norm(before["pos"] - centre, axis=1) < radius, inside)

    result, after = apply(tmp_path, raw, sculpt("inflate", 0.4, centre.tolist(), radius, "Child"))
    assert result["applied"] == ["op"] and unpack_glb(after)[0]["nodes"] == unpack_glb(raw)[0]["nodes"]
    assert np.array_equal(read_mesh(after, "Sibling")["pos"], read_mesh(raw, "Sibling")["pos"])
    moved = read_mesh(after, "Child")["world"] - before["world"]
    length = np.linalg.norm(moved, axis=1)
    assert np.all(length[distance < radius - 1e-6] > 1e-5) and np.allclose(length[distance >= radius + 1e-6], 0.0, atol=1e-5)
    normal = np.linalg.inv(world_matrix(unpack_glb(raw)[0], "Child")[:3, :3])[1]
    assert moved[top] @ normal / length[top] / np.linalg.norm(normal) > 0.999


def test_shared_mesh_edit_only_changes_target_node(tmp_path):
    raw = model(box((1, 1, 1), 3), nodes=[{"name": "Left", "mesh": 0, "translation": [-1.5, 0.0, 0.0]},
                                          {"name": "Right", "mesh": 0, "translation": [1.5, 0.0, 0.0]}])
    result, after = apply(tmp_path, raw, sculpt("inflate", 0.5, (-1.5, 0.5, 0.0), 0.6, "Left"))
    assert result["applied"] == ["op"]
    left, right = (read_mesh(after, name)["world"] - read_mesh(raw, name)["world"] for name in ("Left", "Right"))
    assert not right.any() and np.linalg.norm(left, axis=1).max() > 0.05


# ---------------------------------------------------------------- edges


@pytest.mark.parametrize("share", [True, False], ids=["shared-vertices", "copied-vertices"])
def test_soft_edges_finds_blurred_loop_and_sharp_splits_normals(tmp_path, share):
    raw = model(soft_box("top front", share=share))
    edge, = soft_edges(tmp_path, raw)
    assert edge["edgeCount"] == 1 and edge["closed"] is False
    assert edge["dihedralDeg"] == pytest.approx(90.0, abs=1.0) and edge["normalAngleDeg"] < 2.0
    assert edge["center"] == pytest.approx([0.5, 1.0, 1.0], abs=1e-4)
    assert edge["recommended"] == "sharp" and edge["styleCounts"] == {"sharp": 11, "bevel": 0, "round": 0}

    result, after = apply(tmp_path, raw, edge_op(edge["id"], "sharp"))
    assert result["applied"] == ["op"] and result["reconfirm"] == []
    assert result["checks"]["selfIntersection"]["passed"] is True
    assert result["checks"]["silhouetteChange"]["ratio"] == pytest.approx(0.0, abs=1e-6)
    assert soft_edges(tmp_path, after) == []
    mesh = read_mesh(after, "Part")
    assert len(mesh["faces"]) == 12
    for axis, normal in ((1, [0, 1, 0]), (2, [0, 0, 1])):
        side = [tri for tri in mesh["faces"] if np.allclose(mesh["pos"][tri][:, axis], 1.0)]
        assert len(side) == 2 and np.allclose(mesh["normals"][side], normal, atol=1e-4)

    kept, after = apply(tmp_path, raw, edge_op(edge["id"], "round"), "round")
    assert kept["applied"] == ["op"] and len(soft_edges(tmp_path, after)) == 1


def test_a_bevel_adds_geometry_only_along_its_edge(tmp_path):
    raw = model(soft_box("top front"))
    edge, = soft_edges(tmp_path, raw)
    result, after = apply(tmp_path, raw, edge_op(edge["id"], "bevel"))
    assert result["applied"] == ["op"] and result["checks"]["selfIntersection"]["passed"] is True
    assert soft_edges(tmp_path, after) == []
    assert_watertight(after)
    mesh = read_mesh(after, "Part")
    tris = mesh["pos"][mesh["faces"]]
    assert len(tris) == 12 + 2 + 2  # the strip, and a wedge at each end
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    strip = (normals[:, 1] > 0.5) & (normals[:, 2] > 0.5)
    assert strip.sum() == 2 and np.allclose(normals[strip], [0.0, math.sqrt(0.5), math.sqrt(0.5)], atol=1e-4)
    assert np.all(np.abs(1.0 - tris[strip][:, :, 1:]) <= 0.15)
    for axis in (1, 2):  # the bottom and the back
        assert sum(np.allclose(tri[:, axis], 0.0, atol=1e-6) for tri in tris) == 2


def test_the_rim_of_a_side_is_one_closed_edge_and_stays_watertight_when_bevelled(tmp_path):
    raw = model(soft_box("top front", "top back", "top left", "top right"))
    edge, = soft_edges(tmp_path, raw)
    assert edge["closed"] is True and edge["edgeCount"] == 4 and edge["recommended"] == "sharp"
    result, after = apply(tmp_path, raw, edge_op(edge["id"], "bevel"))
    assert result["applied"] == ["op"] and result["checks"]["selfIntersection"]["passed"] is True
    assert soft_edges(tmp_path, after) == [] and len(read_mesh(after, "Part")["faces"]) == 12 + 4 * 2
    assert_watertight(after)


def test_edges_of_a_part_under_a_rotated_scaled_parent_are_changed_one_after_the_other(tmp_path):
    raw = model(soft_box("top front", "bottom back"), nodes=[
        {"name": "Root", "children": [1], "translation": [1.0, 0.5, -0.5], "rotation": quaternion((0, 1, 0), 35),
         "scale": [1.5, 1.0, 2.0]},
        {"name": "Part", "mesh": 0, "translation": [0.2, 0.0, 0.1]}])
    first, second = soft_edges(tmp_path, raw)
    assert first["recommended"] == second["recommended"] == "sharp"
    # Without a style the recommended one is used.
    result, after = apply(tmp_path, raw, [edge_op(first["id"], ident="default"), edge_op(second["id"], "bevel", ident="bevel")])
    assert result["applied"] == ["default", "bevel"] and result["reconfirm"] == []
    assert result["checks"]["selfIntersection"]["passed"] is True
    assert soft_edges(tmp_path, after) == [] and unpack_glb(after)[0]["nodes"] == unpack_glb(raw)[0]["nodes"]
    assert_watertight(after)


def test_default_recommendation_matches_majority_style_of_other_edges(tmp_path):
    mostly_round = soft_box(*(f"{one} {side}" for one in ("top", "bottom") for side in ("front", "back", "left", "right")),
                            "front left", "front right")
    edges = soft_edges(tmp_path, model(mostly_round))
    assert len(edges) >= 4 and {edge["recommended"] for edge in edges} == {"round"}
    edge, = soft_edges(tmp_path, model(chamfered_box()))
    assert edge["recommended"] == "bevel" and edge["styleCounts"]["bevel"] == 11 and edge["styleCounts"]["sharp"] == 0


# ---------------------------------------------------------------- guard rails and refusals


def test_guard_rails_clean_large_and_self_intersecting_edits(tmp_path):
    cube, slab = model(box((1, 1, 1), 4)), model(box((1.0, 0.16, 1.0), 4))
    small, _ = apply(tmp_path, cube, sculpt("inflate", 0.3, (0.0, 0.5, 0.0), 0.4), "small")
    checks = small["checks"]
    assert all(checks[name]["passed"] for name in ("bumpSize", "selfIntersection", "silhouetteChange")) and checks["passed"]
    assert 0.0 < checks["bumpSize"]["ratio"] <= shape.MAX_BUMP_SIZE_RATIO and checks["silhouetteChange"]["ratio"] > 0.0
    assert checks["selfIntersection"]["selfIntersects"] is False and checks["selfIntersection"]["crossingPairs"] == 0

    # A failed check never stops the edit: the person sees it and decides.
    huge, _ = apply(tmp_path, cube, sculpt("inflate", 1.0, (0.0, 0.5, 0.0), 1.2), "huge")
    checks = huge["checks"]
    assert huge["applied"] == ["op"] and checks["passed"] is False and len(huge["notes"]) >= 2
    assert checks["bumpSize"]["passed"] is False and checks["bumpSize"]["ratio"] > shape.MAX_BUMP_SIZE_RATIO
    assert checks["silhouetteChange"]["passed"] is False
    assert checks["silhouetteChange"]["ratio"] > shape.MAX_SILHOUETTE_CHANGE_RATIO

    through, after = apply(tmp_path, slab, sculpt("deflate", 1.0, (0.0, 0.08, 0.0), 0.45), "through")
    assert through["applied"] == ["op"] and read_mesh(after, "Part")["pos"][:, 1].min() < -0.10
    crossing = through["checks"]["selfIntersection"]
    assert crossing["selfIntersects"] is True and crossing["passed"] is False and crossing["crossingPairs"] > 0
    assert through["checks"]["passed"] is False and any("自相穿插" in note for note in through["notes"])


def test_unknown_part_or_edge_gives_reconfirm_while_other_ops_apply(tmp_path):
    raw = model(soft_box("top front"), panel(8), nodes=[
        {"name": "Crate", "mesh": 0}, {"name": "Panel", "mesh": 1, "translation": [2.0, 0.0, 0.0]}, {"name": "EmptyGroup"}])
    edge, = soft_edges(tmp_path, raw, "Crate")
    result, after = apply(tmp_path, raw, [
        sculpt("inflate", 0.3, part="MissingPart", ident="bad_part"), sculpt("inflate", 0.3, part="EmptyGroup", ident="empty_node"),
        edge_op("edge_00000000", "sharp", "Crate", "bad_edge"),
        {**sculpt("inflate", 0.3, part="MissingPart", ident="disabled"), "enabled": False},
        sculpt("inflate", 0.4, (2.0, 0.0, 0.0), 0.4, "Panel", "good_sculpt"), edge_op(edge["id"], "sharp", "Crate", "good_edge")])
    bad, good = ["bad_part", "empty_node", "bad_edge"], ["good_sculpt", "good_edge"]
    assert result["reconfirm"] == bad and result["applied"] == good and len(result["notes"]) >= 3
    status = {op["id"]: op["status"] for op in result["ops"]}
    assert {status[name] for name in bad} == {"reconfirm"} and {status[name] for name in good} == {"ok"}
    assert soft_edges(tmp_path, after, "Crate") == []
    assert (read_mesh(after, "Panel")["pos"] - read_mesh(raw, "Panel")["pos"])[:, 1].max() > 0.05


def test_validation_and_output_collision_raise_422(tmp_path):
    source = tmp_path / "edited.glb"
    raw = model(box((1, 1, 1), 1))
    source.write_bytes(raw)
    with pytest.raises(Problem) as err:
        shape.apply_shape(source, [], tmp_path)
    assert err.value.status == 422 and err.value.code == "INVALID_OUTPUT" and source.read_bytes() == raw
    for name, op in {
        "another tool": {**sculpt("inflate", 0.2), "tool": "part"}, "negative radius": sculpt("inflate", 0.2, radius=-1.0),
        "amount over 1": sculpt("inflate", 1.5), "unknown mode": sculpt("twist", 0.2), "unknown style": edge_op("e1", "jagged"),
    }.items():
        with pytest.raises(Problem) as err:
            shape.clean_ops([op], node_names={"Part"})
        assert err.value.status == 422, name


def test_interleaved_bufferview_stays_intact_after_sculpt(tmp_path):
    """POSITION, NORMAL and TEXCOORD_0 share one bufferView with a stride of 32 bytes."""
    mesh = panel(8)
    rows = np.hstack([mesh["pos"], mesh["normals"], mesh["uvs"]]).astype("<f4")
    glb = GlbBuilder()
    shared = glb.view(rows.tobytes(), byteStride=32)
    attributes = {name: glb.accessor(mesh[key], shared, byteOffset=offset)
                  for name, key, offset in (("POSITION", "pos", 0), ("NORMAL", "normals", 12), ("TEXCOORD_0", "uvs", 24))}
    raw = glb.pack([{"name": "Part", "mesh": 0}], [{"attributes": attributes, "indices": glb.accessor(mesh["faces"].ravel())}])
    result, after = apply(tmp_path, raw, sculpt("inflate", 0.5, radius=0.6))
    assert result["applied"] == ["op"]
    edited = read_mesh(after, "Part")
    assert np.allclose(edited["uvs"], mesh["uvs"], atol=1e-6)
    assert (edited["pos"] - mesh["pos"])[:, 1].max() > 0.1


def test_a_shape_record_and_a_part_move_go_through_the_shared_touch_up_pipeline(tmp_path):
    source = tmp_path / "panel.glb"
    source.write_bytes(model(panel(8)))
    ops = [{"id": "move", "tool": "part", "target": {"part": "Part"}, "params": {"translate": [0.0, 1.0, 0.0]}},
           sculpt("inflate", 0.4, (0.0, 1.0, 0.0), ident="bump"), sculpt("smooth", 0.5, part="Gone", ident="lost")]
    result = edits.apply_to_glb(source, ops, tmp_path / "out")
    assert result["applied"] == ["move", "bump"] and result["reconfirm"] == ["lost"]
    after = Path(result["path"]).read_bytes()
    assert unpack_glb(after)[0]["nodes"][0]["translation"] == pytest.approx([0.0, 1.0, 0.0])
    assert read_mesh(after, "Part")["pos"][:, 1].max() > 0.05
    assert edits.rerun_from(ops) == "join"
