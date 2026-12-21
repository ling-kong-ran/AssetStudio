"""Run inside Blender to export an animated, weighted humanoid for bridge tests."""
import sys

import bpy


bpy.ops.wm.read_factory_settings(use_empty=True)
armature = bpy.data.armatures.new("Humanoid")
rig = bpy.data.objects.new("Performer", armature)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
parent = None
joint_names = ["Hips", "Spine", "Chest", "Head"]
for index, name in enumerate(joint_names):
    joint = armature.edit_bones.new(name)
    joint.head = (0, 0, 0.8 + index * 0.25)
    joint.tail = (0, 0, 1.05 + index * 0.25)
    joint.parent = parent
    parent = joint
bpy.ops.object.mode_set(mode="OBJECT")

# Each ring of the mesh follows a different joint.
vertices = []
faces = []
for ring in range(5):
    for x, y in ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)):
        vertices.append((x, y, 0.8 + ring * 0.25))
    if ring:
        for side in range(4):
            a = (ring - 1) * 4 + side
            b = (ring - 1) * 4 + (side + 1) % 4
            faces.append((a, b, b + 4, a + 4))
mesh = bpy.data.meshes.new("Body")
mesh.from_pydata(vertices, [], faces)
mesh.update()
body = bpy.data.objects.new("Body", mesh)
bpy.context.collection.objects.link(body)
body.parent = rig
modifier = body.modifiers.new("Skin", "ARMATURE")
modifier.object = rig
for index, name in enumerate(joint_names):
    group = body.vertex_groups.new(name=name)
    last = 20 if index == 3 else (index + 1) * 4
    group.add(list(range(index * 4, last)), 1.0, "REPLACE")

head = rig.pose.bones["Head"]
head.rotation_mode = "XYZ"
for frame, angle in ((1, 0), (13, 0.3), (25, 0)):
    head.rotation_euler.x = angle
    head.keyframe_insert(data_path="rotation_euler", frame=frame)
rig.animation_data.action.name = "Nod"
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format="GLB")
