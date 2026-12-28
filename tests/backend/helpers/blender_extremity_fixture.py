"""Blender integration fixture with a palm, four narrow fingers and a thumb."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import bmesh
import bpy
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from places import ROOT

sys.path.insert(0, str(ROOT / 'bridges'))
import blender_refine as refine
import blender_extremity_repair as repair


def hand_mesh(clipped):
    # The union of these grid cells is one closed surface, including all webs.
    cells = set()
    def block(xmin, xmax, ymin, ymax, height):
        cells.update((x,y,z) for x in range(xmin,xmax) for y in range(ymin,ymax)
                     for z in range(-height,height))
    block(-55, 0, -5, 5, 3)
    block(0, 8, -3, 3, 2)
    block(8, 16, -8, 8, 2)
    for i, end in enumerate((24, 26, 25, 23)):
        block(16, 17 if clipped else end, -7+4*i, -5+4*i, 1)
    block(10, 13, -9 if clipped else -15, -8, 1)
    indices, faces = {}, []
    for cell in sorted(cells):
        for axis in range(3):
            for sign in (-1,1):
                neighbor = list(cell)
                neighbor[axis] += sign
                if tuple(neighbor) in cells:
                    continue
                poly = []
                for a,b in ((0,0),(1,0),(1,1),(0,1)):
                    co = list(cell)
                    co[axis] += int(sign>0)
                    co[(axis+1)%3] += a
                    co[(axis+2)%3] += b
                    poly.append(indices.setdefault(tuple(co),len(indices)))
                faces.append(poly if sign>0 else poly[::-1])
    mesh = bpy.data.meshes.new('Branch surface')
    mesh.from_pydata([tuple(x*.01 for x in v) for v in indices], [], faces)
    mesh.update()
    return mesh


def run():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    high = hand_mesh(False)
    obj = bpy.data.objects.new('Five branches', high.copy())
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = Matrix.Rotation(.47,4,'Z') @ Matrix.Diagonal((1., .9, .85, 1.))
    mode = sys.argv[-1]
    if mode == 'rollback':
        reference = bpy.data.objects.new('Reference', high)
        bpy.context.collection.objects.link(reference)
        reference.matrix_world = obj.matrix_world
        obj.data = hand_mesh(True)
        def geometry():
            return ([v.co[:] for v in obj.data.vertices], [p.vertices[:] for p in obj.data.polygons])
        original = geometry()
        with patch.object(repair, '_stitch', side_effect=repair.CollarError('forced seam failure')) as stitch:
            details = repair.repair_eroded_extremities(obj, reference, target_budget=2600)
        assert stitch.called and original == geometry()
        print('ASTUDIO_RESULT ' + json.dumps(details))
        return
    def truncated_field(obj, target, symmetry, sharp, voxel, cache=None):
        # Force the solver failure independent of changes to Blender's integer solver.
        stub = hand_mesh(True)
        stub.transform(Matrix.Scale(1000/.81,4))
        obj.data = stub
        return True
    limitations = []
    with patch.object(refine, '_solve_quad_field', truncated_field if mode=='forced' else refine._solve_quad_field):
        # At this budget the native solver loses the two longest branches.
        budget = 900 if mode == 'native' else 2600
        result = refine._op_quad_retopo(dict(targetFaces=budget,bakeMaps=False), [obj], limitations)
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.transform(obj.matrix_world)
    mesh.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(mesh)
    samples = [obj.matrix_world @ v.co for v in high.vertices if v.co.x >= .08]
    branch_samples = [obj.matrix_world @ v.co for v in high.vertices if v.co.x > .165 or v.co.y < -.085]
    pairs = [(a,b) for a,b in tree.overlap(tree)
             if a<b and not set(mesh.faces[a].verts).intersection(mesh.faces[b].verts)]
    print('ASTUDIO_RESULT '+json.dumps(dict(
        details=result, limitations=limitations, miss=max(tree.find_nearest(v)[3] for v in samples),
        branch_miss=max(tree.find_nearest(v)[3] for v in branch_samples),
        boundary=sum(e.is_boundary for e in mesh.edges), nonmanifold=sum(not e.is_manifold for e in mesh.edges),
        intersections=len(pairs))))
    mesh.free()


def local_refit():
    """An intact closed field. Keep every face, UV loop and material assignment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = bpy.data.meshes.new("source")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=1)
    bm.to_mesh(source)
    bm.free()
    high = bpy.data.objects.new("source", source)
    low = bpy.data.objects.new("field", source.copy())
    field = low.data
    for obj in (high, low):
        bpy.context.collection.objects.link(obj)
        obj.matrix_world = (Matrix.Translation((1.8, -.5, .2)) @ Matrix.Rotation(.67, 4, 'Z')
                            @ Matrix.Diagonal((.7, .8, .6, 1)))
    for v in field.vertices:
        v.co *= 1.012
    uv = field.uv_layers.new()
    for i, loop in enumerate(uv.data):
        loop.uv = ((i*3 % 11)/11, (i*5 % 13)/13)
    for name in ("opaque", "coated"):
        field.materials.append(bpy.data.materials.new(name))
    for p in field.polygons:
        p.material_index = p.index % 2
    # Two opposite field corners collapse into the same position, despite all their edges being nonzero.
    corners = next(p.vertices[:] for p in field.polygons if len(p.vertices) == 4)
    a, b = (field.vertices[i] for i in corners[::2])
    a.co = b.co = (a.co + b.co) / 2
    field.update()
    def ids():
        return ([(p.vertices[:], p.material_index) for p in field.polygons],
                [tuple(loop.uv) for loop in field.uv_layers.active.data])
    def local_points():
        return [v.co[:] for v in field.vertices]
    def fail(bm, *args, **kwargs):
        for v in bm.verts:
            v.co = (0., 0., 0.)
    before, coords = ids(), local_points()
    with patch.object(repair, "_fit_samples", fail):
        rejected = repair.repair_eroded_extremities(low, high, target_budget=len(field.polygons))
    assert coords == local_points() and ids() == before
    result = repair.repair_eroded_extremities(low, high, target_budget=len(field.polygons))
    assert ids() == before
    with repair._owned(repair._world_mesh(low)) as final:
        print('ASTUDIO_RESULT ' + json.dumps(dict(
            rejected=rejected, result=result, degenerate=sum(f.calc_area() == 0 for f in final.faces),
            nonmanifold=sum(not e.is_manifold for e in final.edges),
            crossings=len(repair._triangle_crossings(final)))))


if sys.argv[-1] == "local":
    local_refit()
else:
    run()
