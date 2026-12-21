"""Render calibrated orthographic rest-pose head views for the external detector."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def head_bounds():
    clouds, weighted = [], []
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or not len(obj.data.vertices):
            continue
        points = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", points)
        matrix = np.array(obj.matrix_world)
        points = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        clouds.append(points)
        groups = {g.index: g.name.lower().split(':')[-1] for g in obj.vertex_groups}
        heads = {i for i, name in groups.items() if name in ('head', 'mixamorighead')}
        necks = {i for i, name in groups.items() if name in ('neck', 'mixamorigneck')}
        if heads:
            for indices, is_neck in ((heads, False), (necks, True)):
                sample = points[[v.index for v in obj.data.vertices
                                 if any(g.group in indices and g.weight > .25 for g in v.groups)]]
                if len(sample):
                    weighted.append(sample[sample[:, 2] >= np.median(sample[:, 2])] if is_neck else sample)
    all_points = np.concatenate(clouds)
    if weighted:
        head = np.concatenate(weighted)
    else:
        z = all_points[:, 2]
        head = all_points[z >= z.min() + .76 * np.ptp(z)]
    return head.min(axis=0), head.max(axis=0), float(np.ptp(all_points, axis=0).max())


def main():
    source, folder = sys.argv[sys.argv.index('--') + 1:]
    folder = Path(folder)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=source, disable_bone_shape=True)
    for rig in bpy.data.armatures:
        rig.pose_position = 'REST'
    bpy.context.view_layer.update()
    low, high, span = head_bounds()
    center = Vector((high + low) / 2)
    # The unrigged top slice can include shoulder armour wider than the entire head.
    scale = max(high[2] - low[2], .0001) * 1.22
    scene = bpy.context.scene
    # Texture-color studio renders avoid cast shadows inside hoods.
    scene.render.engine = 'BLENDER_WORKBENCH'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.color_type = 'TEXTURE'
    shading.show_shadows = False
    shading.show_specular_highlight = False
    for mat in bpy.data.materials:
        if mat.node_tree:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf and bsdf.inputs['Base Color'].links:
                tex = bsdf.inputs['Base Color'].links[0].from_node
                if tex.type == 'TEX_IMAGE':
                    mat.node_tree.nodes.active = tex
    scene.view_settings.view_transform = 'Standard'
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = scale
    cam.data.clip_start = max(span * .00001, 1e-6)
    cam.data.clip_end = span * 8
    meta = {}
    for side, sign in [('front_minus_y', -1), ('front_plus_y', 1)]:
        forward = Vector((0, -sign, 0))
        cam.location = center - forward * (2 * span)
        cam.rotation_euler = forward.to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = str(folder / (side + '.png'))
        bpy.ops.render.render(write_still=True)
        meta[side] = dict(ortho_origin=list(cam.location), cam_right=[-sign, 0, 0],
                          cam_up=[0, 0, 1], cam_forward=list(forward), ortho_scale=float(scale),
                          width=512, height=512, head_bounds=[low.tolist(), high.tolist()])
    (folder / 'face_cameras.json').write_text(json.dumps(meta), encoding='utf8')


if __name__ == '__main__':
    main()
