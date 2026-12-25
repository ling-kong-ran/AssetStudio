"""Runs in Blender with an exported scene open: -- <probe.json>, with `frames`, `said` (the file to write), and `pictures` (a folder for one
picture a frame, or null) with their `width` and `samples`. Says where everything is at the frames, in the axes of the scene."""
import json
import math
import sys

import bpy

job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
scene = bpy.context.scene


def place(matrix):
    """The place and the axes of something, y up again."""
    rows = [matrix.translation, *(matrix.to_3x3().col[i] for i in range(3))]
    return [n for x, y, z in rows for n in (x, z, -y)]


def actors():
    return {one.name: next(root for root in one.objects if root.type == "EMPTY" and not root.parent) for one in bpy.data.collections["Cast"].children}


def state():
    seen = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(seen)
    out = {"camera": camera.name, "eye": place(camera.matrix_world), "fov": math.degrees(2 * math.atan(camera.data.sensor_height / 2 / camera.data.lens)),
           "focus": camera.data.dof.focus_distance, "bones": {}, "things": {}, "parts": {}, "effects": {}, "seen": {}, "sounds": [], "shapes": {}}
    for name, root in actors().items():
        out["things"][name] = [place(root.evaluated_get(seen).matrix_world), not root.hide_render]
        for one in bpy.data.collections["Cast"].children[name].objects:
            here = one.evaluated_get(seen)
            if one.type == "ARMATURE":
                out["bones"] |= {f"{name}/{bone.name}": place(here.matrix_world @ bone.matrix) for bone in here.pose.bones}
            if one.type == "MESH":
                box = [(x, z, -y) for x, y, z in (here.matrix_world @ vertex.co for vertex in here.to_mesh().vertices)]
                out["parts"].setdefault(name, []).append([[f(point[i] for point in box) for i in range(3)] for f in (min, max)])
                here.to_mesh_clear()
    strips = scene.sequence_editor.strips
    out["sounds"] = [strip.name for strip in strips if strip.left_handle <= scene.frame_current < strip.right_handle and not strip.mute]
    return out


said = {"objects": {one.name: one.type for one in bpy.data.objects}, "actors": list(actors()), "markers": [[one.frame, one.name, one.camera.name] for one in scene.timeline_markers],
        "frames": [scene.frame_start, scene.frame_end, scene.render.fps], "size": [scene.render.resolution_x, scene.render.resolution_y], "actions": [one.name for one in bpy.data.actions],
        "lamps": {one.name: one.data.type for one in bpy.data.collections["Lamps"].objects}, "states": {},
        "strips": [[one.name, one.channel, one.left_handle, one.right_handle, one.volume, one.mute, one.sound.packed_file is not None] for one in scene.sequence_editor.strips],
        "missing": [one for one in bpy.utils.blend_paths(absolute=False, packed=True) if not one.startswith("//")], "loose": [one.name for one in bpy.data.images if one.source == "FILE" and not one.packed_file]}
for frame in job["frames"]:
    scene.frame_set(frame)
    said["states"][str(frame)] = state()
    if job["pictures"]:
        scene.render.resolution_percentage = round(100 * job["width"] / scene.render.resolution_x)
        scene.cycles.samples, scene.render.image_settings.file_format = job["samples"], "PNG"
        scene.render.filepath = f"{job['pictures']}/{frame}.png"
        bpy.ops.render.render(write_still=True)
with open(job["said"], "w", encoding="utf-8") as file:
    json.dump(said, file, ensure_ascii=False)
