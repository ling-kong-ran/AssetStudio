"""Isolated Quadriflow solve. Some dense, high-genus inputs stall the integer solver."""
import sys

import bpy
import numpy as np


def _closed_faces(indices):
    edges = np.stack((indices, np.roll(indices, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(len(counts) and np.all(counts == 2))


def main():
    source, output, count, mirror, sharp = sys.argv[sys.argv.index('--')+1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Field surface")
    with np.load(source, allow_pickle=False) as payload:
        triangles = payload["triangles"]
        require_closed = _closed_faces(triangles)
        mesh.from_pydata(payload["xyz"].tolist(), [], triangles.tolist())
    obj = bpy.data.objects.new("Field surface", mesh)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mesh.use_mirror_x = mirror == '1'
    mesh.use_mirror_y = mesh.use_mirror_z = False
    mesh.attributes.new('_AS_input', 'FLOAT', 'POINT')
    result = bpy.ops.object.quadriflow_remesh(mode='FACES', target_faces=int(count),
        use_mesh_symmetry=mirror=='1', use_preserve_sharp=sharp=='1',
        use_preserve_boundary=True, smooth_normals=True)
    mesh = obj.data
    if 'FINISHED' not in result or mesh.attributes.get('_AS_input') or not mesh.polygons:
        return 2
    xyz = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get('co', xyz)
    if not all(p.loop_total == 4 for p in mesh.polygons):
        return 2
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    quads = indices.reshape(-1,4)
    if require_closed and not _closed_faces(quads):
        return 2
    np.savez(output, xyz=xyz.reshape(-1,3), quads=quads)
    return 0


if __name__ == '__main__':
    sys.exit(main())
