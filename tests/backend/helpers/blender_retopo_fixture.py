"""A generated UV-textured metal with two deform bones and one moving head clip."""
import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24)
obj = bpy.context.object
mat = bpy.data.materials.new("Painted steel")
mat.use_nodes = True
tree = mat.node_tree
shader = tree.nodes.get("Principled BSDF")
shader.inputs['Metallic'].default_value = .85
shader.inputs['Roughness'].default_value = .23
shader.inputs['Emission Color'].default_value = (.02, .04, .01, 1)
shader.inputs['Emission Strength'].default_value = 2
tex = tree.nodes.new('ShaderNodeTexImage')
img = bpy.data.images.new("paint", 16, 16)
img.pixels[:] = [v for y in range(16) for x in range(16) for v in
                 ((.8,.12,.02,1) if (x//4+y//4)%2 else (.05,.32,.72,1))]
img.pack()
tex.image = img
tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
obj.data.materials.append(mat)
bpy.ops.object.armature_add()
rig = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
root = rig.data.edit_bones[0]
root.name = 'Root'
head = rig.data.edit_bones.new('Head')
head.head, head.tail, head.parent = (0,0,.1), (0,0,1), root
bpy.ops.object.mode_set(mode='OBJECT')
obj.parent = rig
mod = obj.modifiers.new('Skin','ARMATURE')
mod.object = rig
a,b = (obj.vertex_groups.new(name=name) for name in ('Root','Head'))
for v in obj.data.vertices:
    weight = (v.co.z+1)/2
    a.add([v.index], 1-weight, 'REPLACE')
    b.add([v.index], weight, 'REPLACE')
pose = rig.pose.bones['Head']
for frame, angle in ((1,0.),(20,.4)):
    pose.rotation_mode = 'XYZ'
    pose.rotation_euler.z = angle
    pose.keyframe_insert('rotation_euler', frame=frame)
rig.animation_data.action.name = 'Head turn'
bpy.context.scene.frame_set(1)
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format='GLB')
