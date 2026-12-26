"""Regression checks run inside Blender by test_production_pipeline."""
from pathlib import Path
import sys
from unittest.mock import patch

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from places import ROOT

sys.path.insert(0, str(ROOT / "bridges"))
import blender_refine as bridge


def positions(mesh):
    return np.array([tuple(v.co) for v in mesh.vertices])


def check_smoothing_and_uv():
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    before = positions(obj.data)
    obj.data.normals_split_custom_set([(0, 0, 1)] * len(obj.data.loops))
    bridge._op_smooth({"op": "shade_smooth", "levels": 4, "sharpAngle": 45}, [obj], [])
    assert np.array_equal(before, positions(obj.data))
    assert all(face.use_smooth for face in obj.data.polygons)
    assert all(edge.use_edge_sharp for edge in obj.data.edges)
    assert not obj.data.has_custom_normals
    bridge._op_smooth({"op": "smooth", "levels": 2}, [obj], [])
    assert np.abs(positions(obj.data)).max() < np.abs(before).max()

    # Two coplanar quads would project together without their authored hard edge.
    mesh = bpy.data.meshes.new("Panel")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (3, 0, 0), (0, 1, 0), (1, 1, 0), (3, 1, 0)],
                     [], [(0, 1, 4, 3), (1, 2, 5, 4)])
    panel = bpy.data.objects.new("Panel", mesh)
    bpy.context.collection.objects.link(panel)
    edge = next(e for e in mesh.edges if set(e.vertices) == {1, 4})
    edge.use_edge_sharp = True
    details = bridge._op_smart_uv({}, [panel], [])
    assert details["averageScale"]
    assert next(e for e in mesh.edges if set(e.vertices) == {1, 4}).use_seam
    uv = mesh.uv_layers.active.uv
    islands = [np.array([uv[i].vector[:] for i in p.loop_indices]) for p in mesh.polygons]
    assert not np.allclose(islands[0][1], islands[1][0])
    areas = [abs(np.linalg.det(np.array([p[1] - p[0], p[3] - p[0]]))) for p in islands]
    assert np.isclose(areas[1] / areas[0], 2, rtol=0.01), areas

    high = panel.copy()
    bpy.context.collection.objects.link(high)
    high.location.z = 0.1
    panel.scale.x = high.scale.x = 2
    bpy.context.view_layer.update()
    span = max(panel.dimensions)
    distance = bridge._adaptive_extrusion(panel, high, span)
    assert np.isclose(distance, 0.1 * 1.25 + span * 0.002), distance
    try:
        with bridge._bake_cage(panel, distance, True) as cage:
            name = cage.name
            point = cage.matrix_world @ cage.data.vertices[1].co
            assert np.allclose(point, [2, 0, distance]), point
            raise RuntimeError("interrupted bake")
    except RuntimeError as exc:
        assert str(exc) == "interrupted bake"
    assert name not in bpy.data.objects


def check_baking(output):
    bridge._reset_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, location=(2, 3, 4))
    low = bpy.context.object
    low.scale = (1, 1.5, 2)
    bpy.ops.object.shade_smooth()
    bridge._prepare_materials(low, needs_uv=True)
    settings = bpy.context.scene.cycles.samples
    calls = []
    filter_kwargs = bridge._filter_op_kwargs

    def observe(op, kwargs):
        if "normal_space" in kwargs:
            calls.append((kwargs, bpy.context.scene.cycles.samples))
        return filter_kwargs(op, kwargs)

    assert [bridge._bake_margin(x) for x in (512, 2048, 4096)] == [8, 16, 32]
    with patch.object(bridge, "_filter_op_kwargs", observe):
        bridge._discard_maps(bridge._bake_cycles_map(low, "EMIT", 32))
        details = bridge._op_decimate({"ratio": 0.65, "bakeMaps": True, "bakeResolution": 512,
                                       "useAutoCage": True}, [low], [])
    assert bpy.context.scene.cycles.samples == settings
    assert [(k["type"], samples) for k, samples in calls] == [("EMIT", 1), ("NORMAL", 1), ("AO", 16)], calls
    for kwargs, _ in calls[1:]:
        assert kwargs["margin_type"] == "EXTEND" and kwargs["max_ray_distance"] == 0
        assert kwargs["use_cage"] and kwargs["cage_object"] not in bpy.data.objects
    quality = details["bakeQuality"]
    assert 0 <= quality["errorPixelRatio"] <= quality["lowBlueRatio"] < 0.02, quality
    assert quality["extrusionUsed"] > 0 and quality["usedCage"] and quality["floatBuffer"]
    assert quality["marginPx"] == 8 and not quality["retried"]
    mat = low.material_slots[0].material
    normal = bridge._find_upstream_image_node(bridge._find_principled_bsdf(mat).inputs["Normal"])
    pixels = bridge._img_to_rgba(normal.image)
    assert np.std(pixels[:, :, 0]) > 0.001, "cage bake must contain projected surface detail"
    bridge._export_and_verify_glb(str(output), 1, {mat.name: ("normalTexture", "occlusionTexture")})

    # Score thresholds and winner selection on actual Blender image datablocks.
    with bridge._lod_bake_sources([low]) as sources:
        low.hide_render = False
        for first_errors, second_errors, forced in [(4, 1, None), (4, 7, None), (4, 0, 0.0)]:
            offsets = []
            def synthetic(obj, kind, res, source, *, extrusion, **kwargs):
                assert kwargs["max_ray_distance"] == 0.75
                image = bridge._noncolor_image(kind, 10, 10, float_buffer=kind == "NORMAL")
                data = np.ones((100, 4), dtype=np.float32)
                if kind == "NORMAL":
                    errors = second_errors if offsets else first_errors
                    offsets.append(extrusion)
                    data[:errors, 2] = 0.01
                    data[90:, 2] = 0.4
                image.pixels.foreach_set(data.ravel())
                return {mat: bridge._image_node(mat.node_tree, image)}

            with patch.object(bridge, "_bake_cycles_map", synthetic):
                score = bridge._bake_lod_maps(low, sources[low], 512, extrusion=forced,
                                              max_ray_distance=0.75)
            best = first_errors if forced is not None else min(first_errors, second_errors)
            assert score["errorPixelRatio"] == best / 100
            assert score["lowBlueRatio"] == (best + 10) / 100
            assert score["retried"] == (forced is None)
            assert len(offsets) == (2 if forced is None else 1)
            if len(offsets) == 2:
                assert offsets[1] > offsets[0]
            assert score["extrusionUsed"] == offsets[-1 if best < first_errors else 0]


if __name__ == "__main__":
    check_smoothing_and_uv()
    check_baking(Path(sys.argv[-1]) / "lod.glb")
