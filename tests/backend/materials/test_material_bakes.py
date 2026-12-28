"""Geometry bakes: the NumPy helpers, and real Cycles bakes of shapes whose values are known."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core_daemon import blender
from material_fixtures import SCRIPTS_DIR, build_synthetic_bakes
import studio_bakes


def _raster(uv_pixels, ids, edges=None):
    uv_pixels = np.asarray(uv_pixels, dtype=np.float32)
    ids = np.asarray(ids, dtype=np.int32)
    points = np.zeros((*uv_pixels.shape[:2], 3), dtype=np.float32)
    points[:, :, :2] = uv_pixels
    points[:, :, 2] = ids[:, None]
    normals = np.broadcast_to(np.float32([0, 0, 1]), points.shape)
    tangents = np.broadcast_to(np.float32([1, 0, 0]), points.shape)
    bitangents = np.broadcast_to(np.float32([0, -1, 0]), points.shape)
    curvatures = np.full(points.shape[:2], 0.25, dtype=np.float32)
    return studio_bakes.rasterize_geometry(
        uv_pixels / 8, points, normals, tangents, bitangents, curvatures, curvatures, ids, ids + 10, 8,
        all_edge_curv=edges, edge_band_m=1.0,
    )


@pytest.mark.parametrize("block", [3, 256])
def test_raster_padding_cannot_replace_an_interior_surface(monkeypatch, block):
    monkeypatch.setattr(studio_bakes, "_PIXEL_BATCH", block)
    left = [[0, 0], [4.1, 0], [0, 4.1]]
    right = [[0, 4.2], [4.2, 0], [4.2, 4.2]]
    a = _raster([left, right], [1, 2])
    b = _raster([right, left], [2, 1])
    assert a["overlap_count"][1, 2] == 1 and a["part_id"][1, 2] == 1 and a["slot_id"][1, 2] == 11
    assert a["position_ws"][1, 2] == pytest.approx([2.5, 1.5, 1])
    assert a["bitangent_ws"][1, 2] == pytest.approx([0, -1, 0])
    for key in a:
        np.testing.assert_allclose(a[key], b[key])
    # Genuine intersections still contribute to the overlap measurement.
    duplicate = _raster([left, left, right], [1, 3, 2])
    assert duplicate["overlap_count"][1, 2] == 2 and duplicate["part_id"][1, 2] == 3


def test_raster_metric_edge_and_empty_rectangles(monkeypatch):
    monkeypatch.setattr(studio_bakes, "_PIXEL_BATCH", 5)
    tri = [[0, 0], [4, 0], [0, 4]]
    empty = [[-20, -20], [-17, -20], [-20, -17]]
    straight = [[0, 0], [4, 4], [8, 8]]
    result = _raster([empty, tri, straight, empty], [2, 1, 3, 4],
                     np.float32([[0, 1, 0]] * 4))
    assert set(np.unique(result["part_id"])) == {-1, 1}
    for key in ("hard_edge", "curvature"):
        assert result[key][0, 0] == pytest.approx(0.5)
        assert result[key][0, 1] == pytest.approx(0.25)
    assert result["part_id"][7, 7] == -1
    with pytest.raises(ValueError, match="finite"):
        _raster([[[0, 0], [np.nan, 0], [0, 1]]], [1])


def test_uv_channels_share_nearest_texel_without_cross_island_bleeding():
    covered = np.zeros((133, 13), dtype=bool)
    covered[127, 3] = covered[129, 7] = covered[130, 12] = True
    ids = np.zeros_like(covered, dtype=np.int32)
    ids[covered] = [1, 2, 3]
    colours = np.eye(4, dtype=np.float32)[ids]
    pad = studio_bakes.uv_padding(covered, 3)
    result = pad(ids)
    assert np.array_equal(pad(colours), np.eye(4, dtype=np.float32)[result])
    assert np.array_equal(result[covered], ids[covered])
    for y, x in np.ndindex(result.shape):
        candidates = [(int((y-a)**2 + (x-b)**2), a, b) for a, b in zip(*np.nonzero(covered))
                      if max(abs(y-a), abs(x-b)) <= 3]
        assert result[y, x] == (ids[min(candidates)[1:]] if candidates else 0)


def test_dilation_fills_the_margin_and_never_mixes_part_ids():
    covered = np.zeros((32, 32), dtype=bool)
    covered[10:22, 10:22] = True
    grown = studio_bakes.dilate_field(np.where(covered, np.float32(0.75), np.float32(0.0)), covered, rounds=4)
    assert np.allclose(grown[6:26, 6:26], 0.75) and grown[0, 0] == 0.0

    ids = np.full((32, 32), -1, dtype=np.int32)
    ids[10:22, 10:16], ids[10:22, 16:22] = 1, 2
    assert set(np.unique(studio_bakes.dilate_field(ids, covered, rounds=3)[7:25, 7:25])) == {1, 2}


def test_tangent_frames_are_orthonormal_and_keep_mirrored_handedness():
    triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    positions = np.float32([triangle, triangle])
    normals = np.broadcast_to(np.float32([0.0, -1.0, 0.0]), positions.shape)
    uvs = np.float32([[[0, 0], [1, 0], [0, 1]], [[1, 0], [0, 0], [1, 1]]])  # the second one is mirrored in U
    tangents, bitangents = studio_bakes.compute_triangle_tangent_frames(positions, normals, uvs)
    frames = np.stack([tangents, bitangents, normals], axis=-2)
    assert np.allclose(frames @ np.swapaxes(frames, -1, -2), np.eye(3), atol=1e-5)
    assert np.allclose(tangents[:, 0], [[1, 0, 0], [-1, 0, 0]], atol=0.01)
    assert np.allclose(bitangents[:, 0], [0, 0, 1], atol=0.01)


def test_principal_axes_snap_to_the_world_and_sort_by_extent():
    corners = np.float32([[x, y, z] for z in (0.0, 1.0) for x, y in ((0.0, 0.0), (0.2, 0.0), (0.2, 2.0), (0.0, 2.0))])
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
             (2, 6, 7), (2, 7, 3), (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)]
    beam = studio_bakes.compute_part_principal_axes(corners[np.array(faces)], np.zeros(len(faces), np.int32), ["Beam"])[0]
    assert abs(beam["axes"][0][1]) > 0.99
    assert beam["local_span"] == sorted(beam["local_span"], reverse=True)


def test_validate_bakes_catches_bad_values():
    bakes = build_synthetic_bakes(32, "cube")
    assert studio_bakes.validate_bakes(bakes)["passed"] is True
    bakes["ao"][16, 16] = np.nan
    report = studio_bakes.validate_bakes(bakes)
    assert report["passed"] is False
    assert any("Non-finite" in error for error in report["errors"])


BAKE_SCRIPT = """
import json, math, sys
import bmesh, bpy
import numpy as np

sys.path.insert(0, sys.argv[-2])
import studio_bakes

ops = bpy.ops.mesh
metrics = {}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add(name, operator, **options):
    operator(**options)
    bpy.context.active_object.name = name
    return bpy.context.active_object


def bake(objects, ao_samples=4, unwrap=False, **options):
    # Our own unwrap packs a few squares for eight seconds, so only the shapes that are measured for it get it.
    if not unwrap:
        for shape in objects:
            shape.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.mode_set(mode="EDIT")
        ops.select_all(action="SELECT")
        bpy.ops.uv.smart_project(island_margin=0.03)
        bpy.ops.object.mode_set(mode="OBJECT")
    ready = studio_bakes.ready_check(objects, budget={"atlasSize": 192}, auto_unwrap=unwrap, strict=True)
    assert ready["passed"]
    return studio_bakes.bake_geometry_maps(
        objects, size=192, ao_samples=ao_samples, thickness_samples=4, bevel_samples=2, **options)


# A mesh far below the smallest allowed size is refused.
reset()
tiny = add("Tiny", ops.primitive_cube_add, size=0.002)
metrics["tinyPassed"] = studio_bakes.ready_check([tiny], auto_unwrap=True, strict=False)["passed"]

# Bevelled box: edges against the middle of the flat faces.
reset()
box = add("BevelBox", ops.primitive_cube_add, size=1.0)
bevel = box.modifiers.new("Bevel", "BEVEL")
bevel.width, bevel.segments = 0.08, 2
bpy.ops.object.modifier_apply(modifier=bevel.name)
maps = bake([box])
covered = maps["covered"]
offsets = np.sort(np.abs(maps["position_ws"]), axis=-1)
metrics["flatCurvature"] = float(maps["curvature"][covered & (offsets[..., 2] > 0.48) & (offsets[..., 1] < 0.28)].mean())
metrics["edgeCurvature"] = float(maps["curvature"][covered & (offsets[..., 1] > 0.40)].mean())
metrics["boxThickness"] = float(maps["thickness"][covered].mean())

# L-bracket: one extruded outline, so there are no faces inside.
reset()
outline = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.22), (0.22, 0.22), (0.22, 1.0), (0.0, 1.0)]
bm = bmesh.new()
front, back = ([bm.verts.new((x, y, z)) for x, z in outline] for y in (-0.35, 0.35))
bm.faces.new(front)
bm.faces.new(back[::-1])
for i in range(6):
    j = (i + 1) % 6
    bm.faces.new([front[i], front[j], back[j], back[i]])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new("LBracket")
bm.to_mesh(mesh)
bracket = bpy.data.objects.new("LBracket", mesh)
bpy.context.collection.objects.link(bracket)
maps = bake([bracket], ao_samples=6)
x, z = maps["position_ws"][..., 0], maps["position_ws"][..., 2]
inner = maps["covered"] & (np.hypot(x - 0.22, z - 0.22) < 0.08) & (x >= 0.21) & (z >= 0.21)
metrics["innerAO"] = float(maps["ao"][inner].mean())
metrics["outerAO"] = float(maps["ao"][maps["covered"] & ((x > 0.72) | (z > 0.72))].mean())
metrics["innerCurvature"] = float(maps["curvature"][inner].min())

# Thin plate.
reset()
plate = add("ThinPlate", ops.primitive_cube_add, size=1.0)
plate.scale = (1.0, 1.0, 0.03)
bpy.ops.object.transform_apply(scale=True)
maps = bake([plate])
metrics["plateThickness"] = float(maps["thickness"][maps["covered"]].mean())

# Round shapes.
reset()
maps = bake([
    add("Cylinder", ops.primitive_cylinder_add, vertices=32, radius=0.42, depth=1.0, location=(-0.7, 0, 0)),
    add("Sphere", ops.primitive_uv_sphere_add, segments=32, ring_count=16, radius=0.5, location=(0.7, 0, 0)),
])
normals = maps["normal_ws"][maps["covered"]]
metrics["normalLengthError"] = float(np.abs(np.linalg.norm(normals, axis=-1) - 1.0).max())
metrics["normalZ"] = [float(normals[:, 2].min()), float(normals[:, 2].max())]

# Two blocks touching at X=0.
reset()
blocks = [add(name, ops.primitive_cube_add, size=1.0, location=(x, 0.0, 0.5)) for name, x in (("Metal", -0.5), ("Ice", 0.5))]
maps = bake(blocks, unwrap=True, part_material_tags={"Metal": {"metal"}, "Ice": {"ice"}})
x, z = maps["position_ws"][..., 0], maps["position_ws"][..., 2]
top = maps["covered"] & (maps["part_id"] == 0) & (z > 0.95)
metrics["contactProximity"] = float(maps["material_proximity"][("tag", "ice")][top & (x > -0.15)].mean())
metrics["farProximity"] = float(maps["material_proximity"][("tag", "ice")][top & (x < -0.75)].mean())
metrics["blocksValid"] = maps["validation"]["passed"]

# Texel density of every triangle, with the ones facing down and to the front on their own.
density, under, facing = [], [], []
for block in blocks:
    block.data.calc_loop_triangles()
    uvs = block.data.uv_layers.active.data
    for triangle in block.data.loop_triangles:
        a, b, c = (uvs[loop].uv for loop in triangle.loops)
        value = math.sqrt(abs((b - a).cross(c - a)) / 2.0 / triangle.area)
        density.append(value)
        if triangle.normal.z < -0.75:
            under.append(value)
        elif triangle.normal.y < -0.75:
            facing.append(value)
metrics["densitySpread"] = float(np.percentile(density, 90.0) / np.percentile(density, 10.0))
metrics["underToFront"] = float(np.mean(under) / np.mean(facing))

# Baking to one atlas uses a joined copy and leaves the scene as it was, also after a cancelled bake.
class Cancelled(Exception):
    pass


before = set(bpy.data.meshes.keys()), set(bpy.data.objects.keys()), bpy.context.view_layer.objects.active
try:
    with studio_bakes._atlas_bake_target(blocks, enabled=True) as proxy:
        assert len(proxy) == 1 and len(proxy[0].data.polygons) == 12
        assert all(block.hide_render for block in blocks)
        raise Cancelled
except Cancelled:
    pass
assert not any(block.hide_render for block in blocks)
assert before == (set(bpy.data.meshes.keys()), set(bpy.data.objects.keys()), bpy.context.view_layer.objects.active)
with studio_bakes._atlas_bake_target(blocks, enabled=False) as unchanged:
    assert unchanged is blocks

open(sys.argv[-1], "w", encoding="utf-8").write(json.dumps(metrics))
"""


@pytest.mark.blender
def test_cycles_bakes_match_shapes_with_known_values(tmp_path: Path):
    script, output = tmp_path / "bakes.py", tmp_path / "metrics.json"
    script.write_text(BAKE_SCRIPT, encoding="utf-8")
    blender.run(script, [SCRIPTS_DIR, output], cwd=tmp_path, what="bakes", writes=[output], timeout=900)  # 130 s with nothing else running
    m = json.loads(output.read_text(encoding="utf-8"))
    assert m["tinyPassed"] is False
    assert m["edgeCurvature"] > m["flatCurvature"] + 0.15, m
    assert m["innerAO"] < m["outerAO"] - 0.12 and m["innerCurvature"] < -0.20, m
    assert m["plateThickness"] < m["boxThickness"] - 0.25, m
    assert m["normalLengthError"] < 1e-3 and m["normalZ"][0] < -0.9 and m["normalZ"][1] > 0.9, m
    assert m["contactProximity"] > 0.70 and m["farProximity"] < 0.05 and m["blocksValid"] is True, m
    assert m["densitySpread"] <= 2.5 and 0.85 <= m["underToFront"] <= 1.15, m
