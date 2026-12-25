"""Blender worker, invoked with --background --factory-startup --disable-autoexec: GLB files as FBX files for Unity, and what is in them.

-- <jobs.json> <report.json>    jobs: [{"source": GLB, "output": FBX}]; report: {output: {"models": [...]}}, every model with its id, its
name, the id of its parent or null, its own matrix as rows, and the names of its materials in their order.
"""
import datetime
import hashlib
import json
import sys
import types
from pathlib import Path

import bpy
import io_scene_fbx.export_fbx_bin as writer
from io_scene_fbx import fbx_utils, parse_fbx
from mathutils import Euler, Matrix, Vector


class Then(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2000, 1, 1)


# The same model is the same file, whenever it is written and whatever was written before it.
writer.datetime = types.SimpleNamespace(datetime=Then)
fbx_utils.hash = lambda key: int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:7], "big")

matrix_as_it_is = fbx_utils.ObjectWrapper.fbx_object_matrix


def matrix(self, scene_data, rest=False, local_space=False, global_space=False):
    """With `bake_space_transform` the exporter loses the turn of what lies three deep or more."""
    parent = self.parent
    if local_space or global_space or self.is_bone or not self.has_valid_parent(scene_data.objects) or parent.is_bone or not parent.use_bake_space_transform(scene_data):
        return matrix_as_it_is(self, scene_data, rest, local_space, global_space)
    return matrix_as_it_is(parent, scene_data, rest, False, True).inverted_safe() @ matrix_as_it_is(self, scene_data, rest, False, True)


fbx_utils.ObjectWrapper.fbx_object_matrix = matrix


def within(element, *names):
    for name in names:
        element = next(one for one in element.elems if one.id == name)
    return element


def report(path):
    root, _ = parse_fbx.parse(path)
    models, materials, rows = {}, {}, []
    for one in within(root, b"Objects").elems:
        ident, name = one.props[0], one.props[1].split(b"\x00\x01")[0].decode()
        if one.id == b"Material":
            materials[ident] = name
        elif one.id == b"Model":
            place = {row.props[0]: row.props[4:] for row in within(one, b"Properties70").elems}
            at, turn, size = (place.get(key, default) for key, default in ((b"Lcl Translation", (0, 0, 0)), (b"Lcl Rotation", (0, 0, 0)), (b"Lcl Scaling", (1, 1, 1))))
            own = Matrix.LocRotScale(Vector(at), Euler([value * 0.017453292519943295 for value in turn], "XYZ"), Vector(size))
            models[ident] = {"id": ident, "name": name, "parent": None, "matrix": [list(row) for row in own], "materials": []}
            rows.append(models[ident])
    for one in within(root, b"Connections").elems:
        kind, child, parent = one.props[:3]
        if kind == b"OO" and parent in models:
            if child in models:
                models[child]["parent"] = parent
            elif child in materials:
                models[parent]["materials"].append(materials[child])
    return {"models": rows}


jobs, said = sys.argv[sys.argv.index("--") + 1:]
made = {}
for job in json.loads(Path(jobs).read_text(encoding="utf-8")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    fbx_utils._keys_to_uuids.clear()
    fbx_utils._uuids_to_keys.clear()
    # Bones keep the axes that they have in the GLB, and the pose of its nodes is the one they rest in.
    bpy.ops.import_scene.gltf(filepath=job["source"], bone_heuristic="BLENDER", disable_bone_shape=True, guess_original_bind_pose=False)
    if not bpy.context.scene.objects:
        raise RuntimeError("GLB did not produce scene objects")
    bpy.ops.export_scene.fbx(filepath=job["output"], object_types={"ARMATURE", "EMPTY", "MESH"}, apply_scale_options="FBX_SCALE_ALL", bake_space_transform=True, colors_type="LINEAR",
                             add_leaf_bones=False, bake_anim=False, path_mode="STRIP", embed_textures=False)
    made[job["output"]] = report(job["output"])
Path(said).write_text(json.dumps(made), encoding="utf-8")
