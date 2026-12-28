"""AssetStudio Blender bridge. Input is local JSON plus numeric mesh arrays.

Run only in a factory-startup Blender process with Python auto-execution off.
The resulting project contains no executable scripts, drivers or network URIs.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _xyz(array):
    # glTF (Y up) to Blender (Z up), a positive-determinant basis change.
    pts = np.asarray(array)
    return np.ascontiguousarray(pts[..., [0, 2, 1]] * [1, -1, 1], np.float32)


def _node(tree, kind, x, y, label=""):
    n = tree.nodes.new(kind)
    n.location = (x, y)
    if label:
        n.label = label
    return n


def _controls(layered=False):
    """Real, non-destructive profile, individual solid scaling and translation."""
    tree = bpy.data.node_groups.new("AssetStudio • Solid controls", "GeometryNodeTree")

    def socket(name, t, default=None, lo=0, hi=1):
        p = tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + t)
        if default is not None:
            p.default_value = default
            p.min_value = lo
            p.max_value = hi
        return p

    socket("Geometry", "Geometry")
    socket("Operation (-1 all)", "Int", -1, -1, 100000)
    socket("Profile", "Float", 1.0, 0.5, 1.35)
    socket("Size", "Float", 1.0, 0.2, 5.0)
    socket("Offset", "Vector")
    if layered:
        socket("Contact layer", "String")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    start = _node(tree, "NodeGroupInput", -960, 540)
    end = _node(tree, "NodeGroupOutput", 820, 540)
    setpos = _node(tree, "GeometryNodeSetPosition", 560, 540)
    link = tree.links.new
    link(start.outputs[0], setpos.inputs["Geometry"])
    if layered:
        end.location.x = 1180
        attr = _node(tree, "GeometryNodeInputNamedAttribute", 550, 160)
        attr.data_type = "FLOAT_COLOR"
        link(start.outputs[5], attr.inputs["Name"])
        store = _node(tree, "GeometryNodeStoreNamedAttribute", 870, 540, "Instance contact")
        store.domain = "CORNER"
        store.data_type = "FLOAT_COLOR"
        store.inputs["Name"].default_value = "as_finish"
        link(setpos.outputs[0], store.inputs["Geometry"])
        link(attr.outputs["Attribute"], store.inputs["Value"])
        link(store.outputs["Geometry"], end.inputs[0])
    else:
        link(setpos.outputs[0], end.inputs[0])

    def attribute(name, kind, x, y):
        a = _node(tree, "GeometryNodeInputNamedAttribute", x, y)
        a.data_type = kind
        a.inputs["Name"].default_value = name
        return a.outputs["Attribute"]

    index = attribute("as_operation", "INT", -950, 200)
    equals = _node(tree, "FunctionNodeCompare", -650, 310)
    equals.data_type = "INT"
    equals.operation = "EQUAL"
    a, b = [p for p in equals.inputs if p.enabled and p.type == "INT"]
    link(index, a)
    link(start.outputs[1], b)
    all_ops = _node(tree, "FunctionNodeCompare", -650, 100)
    all_ops.data_type = "INT"
    all_ops.operation = "LESS_THAN"
    a, b = [p for p in all_ops.inputs if p.enabled and p.type == "INT"]
    link(start.outputs[1], a)
    b.default_value = 0
    either = _node(tree, "FunctionNodeBooleanMath", -320, 340)
    either.operation = "OR"
    link(equals.outputs[0], either.inputs[0])
    link(all_ops.outputs[0], either.inputs[1])
    link(either.outputs[0], setpos.inputs["Selection"])
    result = start.outputs[4]
    for i, key in enumerate(("as_profile", "as_resize")):
        y = -200 - 280 * i
        diff = _node(tree, "ShaderNodeMath", -680, y)
        diff.operation = "SUBTRACT"
        link(start.outputs[i + 2], diff.inputs[0])
        diff.inputs[1].default_value = 1
        mul = _node(tree, "ShaderNodeVectorMath", -420, y)
        mul.operation = "SCALE"
        link(attribute(key, "FLOAT_VECTOR", -960, y), mul.inputs[0])
        link(diff.outputs[0], mul.inputs["Scale"])
        add = _node(tree, "ShaderNodeVectorMath", -140 + i * 270, y + 200)
        add.operation = "ADD"
        link(mul.outputs[0], add.inputs[0])
        link(result, add.inputs[1])
        result = add.outputs[0]
    link(result, setpos.inputs["Offset"])
    return tree


def _finish(folder, row, images):
    mat = bpy.data.materials.new(row["name"])
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    link = tree.links.new
    surface = _node(tree, "ShaderNodeBsdfPrincipled", 300, 400)
    dest = _node(tree, "ShaderNodeOutputMaterial", 680, 400)
    link(surface.outputs[0], dest.inputs["Surface"])
    _color, _rough, _metal, program, emission, opacity, variation = row["parameters"][:7]
    flags = row["parameters"][7] if len(row["parameters"]) > 7 else {}
    # ID properties take no mixed-type arrays; the full finish is kept as JSON text.
    mat["assetstudio_profile"] = json.dumps(row["parameters"], ensure_ascii=False, separators=(",", ":"))
    mat.use_backface_culling = not flags.get("doubleSided", False)
    mat["source_resolution"] = row["side"]
    uv = _node(tree, "ShaderNodeTexCoord", -1300, 300)

    def page(slot, y):
        name = row["maps"][slot]
        key = (name, slot == "baseColor")
        if key not in images:
            image = bpy.data.images.load(str(folder / "source" / name), check_existing=False)
            if slot != "baseColor":
                image.colorspace_settings.name = "Non-Color"
            image.name = mat.name + " • " + slot
            image.pack()
            image.filepath = "//textures/" + name
            images[key] = image
        tex = _node(tree, "ShaderNodeTexImage", -1030, y, slot)
        tex.image = images[key]
        link(uv.outputs["UV"], tex.inputs["Vector"])
        return tex.outputs["Color"]

    base = page("baseColor", 640)
    channels = _node(tree, "ShaderNodeSeparateColor", -670, 275)
    link(page("metallicRoughness", 310), channels.inputs[0])
    normal = _node(tree, "ShaderNodeNormalMap", -670, -80)
    link(page("normal", -30), normal.inputs["Color"])
    # The texture source is packed. The finish can also be adjusted in
    # object space on newly modelled areas without re-baking the images.
    fields = sorted({layer[0] for layer in program.get("layers", [])})
    noise = _node(tree, "ShaderNodeTexNoise", -1020, -420, " + ".join(fields) or "Uniform finish")
    link(uv.outputs["Object"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 12
    noise.inputs["Detail"].default_value = 4
    tint = _node(tree, "ShaderNodeMixRGB", -280, 600, "Finish colour")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1
    tint.inputs[2].default_value = (1, 1, 1, 1)
    link(base, tint.inputs[1])
    if row.get("layered"):
        attr = _node(tree, "ShaderNodeAttribute", -690, 850, "Instance contact")
        attr.attribute_name = "as_finish"
        link(attr.outputs["Color"], tint.inputs[2])
        opts = row.get("optics", {})
        # Each extension is optional on its own; absent fields take the glTF defaults.
        if "KHR_materials_clearcoat" in opts:
            coat = opts["KHR_materials_clearcoat"]
            surface.inputs["Coat Weight"].default_value = coat.get("clearcoatFactor", 0.0)
            surface.inputs["Coat Roughness"].default_value = coat.get("clearcoatRoughnessFactor", 0.0)
        if "KHR_materials_transmission" in opts:
            surface.inputs["Transmission Weight"].default_value = opts["KHR_materials_transmission"].get(
                "transmissionFactor", 0.0
            )
        if "KHR_materials_ior" in opts:
            surface.inputs["IOR"].default_value = opts["KHR_materials_ior"].get("ior", 1.5)
        medium = opts.get("KHR_materials_volume", {})
        distance = medium.get("attenuationDistance")
        if distance:
            # Without a finite distance the medium absorbs nothing, so no node is added.
            absorption = _node(tree, "ShaderNodeVolumeAbsorption", 320, -390, "Absorption")
            color = np.clip(np.array(medium.get("attenuationColor", (1, 1, 1)), float), 1.0e-6, 1.0)
            sigma = -np.log(color) / distance
            density = max(float(sigma.max()), 1.0e-9)
            absorption.inputs["Density"].default_value = density
            absorption.inputs["Color"].default_value = (*np.clip(1.0 - sigma / density, 0.0, 1.0), 1)
            link(absorption.outputs["Volume"], dest.inputs["Volume"])
    link(tint.outputs[0], surface.inputs["Base Color"])
    link(channels.outputs[2], surface.inputs["Metallic"])
    spread = _node(tree, "ShaderNodeMath", -300, 240, "Roughness variation")
    spread.operation = "MULTIPLY_ADD"
    spread.inputs[1].default_value = 0.05 * variation
    link(noise.outputs["Fac"], spread.inputs[0])
    link(channels.outputs[1], spread.inputs[2])
    gloss = _node(tree, "ShaderNodeMath", 10, 200, "Surface roughness")
    gloss.operation = "SUBTRACT"
    gloss.use_clamp = True
    gloss.inputs[1].default_value = 0.025 * variation
    link(spread.outputs[0], gloss.inputs[0])
    link(gloss.outputs[0], surface.inputs["Roughness"])
    bump = _node(tree, "ShaderNodeBump", -160, -100, "Micro relief")
    link(normal.outputs[0], bump.inputs["Normal"])
    link(noise.outputs["Fac"], bump.inputs["Height"])
    bump.inputs["Strength"].default_value = 0.18 * variation
    bump.inputs["Distance"].default_value = 0.00012
    link(bump.outputs[0], surface.inputs["Normal"])
    surface.inputs["Alpha"].default_value = row.get("coverage", opacity)
    if emission:
        link(tint.outputs[0], surface.inputs["Emission Color"])
        surface.inputs["Emission Strength"].default_value = emission
    return mat


def _mesh(cid, data, slots, offset):
    mesh = bpy.data.meshes.new(cid)
    mesh.from_pydata(_xyz(data["points"] + offset).tolist(), [], data["faces"].tolist())
    mesh.update()
    for mat in slots:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", data["material"])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", data["uv"].ravel())
    mesh.normals_split_custom_set(_xyz(data["normals"]).tolist())
    for k in ("profile", "resize"):
        attr = mesh.attributes.new("as_" + k, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", _xyz(data[k]).ravel())
    ids = mesh.attributes.new("as_operation", "INT", "POINT")
    ids.data.foreach_set("value", data["operation"])
    # Give the artist the original operation boundaries in Edit Mode.
    mesh["operation_count"] = int(data["operation"].max()) + 1
    return mesh


def _identity(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _previous(scene):
    """Reopen a verified native assembly. Only producer-written IDs establish a correspondence."""
    old, meshes, instances, collections, controls = {}, {}, {}, {}, set()
    if not scene.get("project"):
        return old, meshes, instances, collections, None
    old = json.loads(bpy.data.texts["AssetStudio.json"].as_string())
    if (old["master"] != scene["previousMaster"] or bpy.context.scene.get("assetstudio_master") != old["master"]
            or _identity(old) != scene["previousIdentity"]):
        raise ValueError("The native project does not match the selected source revision")
    bindings = {cid: {p["id"] for p in row["placements"]} for cid, row in old["components"].items()}
    counts = dict.fromkeys(bindings, 0)
    for obj in list(bpy.context.scene.objects):
        cid = obj.get("prototype")
        if obj.type != "MESH" or cid not in bindings or len(obj.users_collection) != 1:
            raise ValueError("Missing native component binding")
        counts[cid] += 1
        module = old["components"][cid].get("assembly") or "Model"
        collection, = obj.users_collection
        if collections.setdefault(module, collection) != collection:
            raise ValueError("Inconsistent native collection binding")
        modifier, = obj.modifiers
        if modifier.type != "NODES" or not modifier.node_group:
            raise ValueError("Missing native operation controls")
        controls.add(modifier.node_group)
        meshes.setdefault(cid, set()).add(obj.data)
        placement = obj.get("assetstudio_instance")
        if placement is None:
            # Earlier archives identify prototypes but not instances. Their meshes remain reusable;
            # recreate instance bindings from the manifest, never object names or collection order.
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        if placement not in bindings[cid] or placement in instances:
            raise ValueError("Inconsistent native instance binding")
        instances[placement] = obj
        obj.parent = None
        if "declared_joint" in obj:
            del obj["declared_joint"]
    if any(counts[cid] != len(ids) for cid, ids in bindings.items()) or len(controls) != 1:
        raise ValueError("Incomplete native assembly")
    group, = controls
    if bool(old.get("surfaceProfile")) != bool(scene["design"].get("surfaceProfile")):
        group = None
    return old, meshes, instances, collections, group


def _source_mesh(meshes, data, offset):
    # Distinct joint pivots of the same prototype can require different local mesh origins.
    expected = _xyz(data["points"] + offset)
    matches = []
    for mesh in meshes:
        if len(mesh.vertices) != len(expected) or len(mesh.polygons) != int(data["face_count"]):
            raise ValueError("Native source topology does not match its recipe")
        vertices = np.empty_like(expected)
        mesh.vertices.foreach_get("co", vertices.ravel())
        if np.array_equal(vertices, expected):
            matches.append(mesh)
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous prototype origin in native project")
    return matches[0]


def _build(folder, scene):
    design = scene["design"]
    old, sources, original, collections, group = _previous(scene)
    record = bpy.data.texts["AssetStudio.json"] if old else bpy.data.texts.new("AssetStudio.json")
    record.clear()
    record.write(json.dumps(design, ensure_ascii=False, indent=2))
    bpy.context.scene["assetstudio_master"] = design["master"]
    images = {}
    available = {material["assetstudio_finish"]: material for material in bpy.data.materials if "assetstudio_finish" in material}
    materials = {}
    for key, finish in scene["materials"].items():
        tag = _identity(finish)
        material = available.get(tag)
        if material is None:
            material = _finish(folder, finish, images)
            material["assetstudio_finish"] = tag
        materials[key] = material
    if not group:
        group = _controls(bool(design.get("surfaceProfile")))
    objects = {}
    reused = []
    for cid, row in scene["components"].items():
        name = row["module"]
        if name not in collections:
            collection = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(collection)
            collections[name] = collection
        instances = {}
        with np.load(folder / row["data"], allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        retain = cid in scene.get("reuse", ())
        slots = [materials[k] for k in row["slots"]]
        for copy_index, copy in enumerate(row["copies"]):
            offset = tuple(round(v, 7) for v in copy["offset"])
            if offset not in instances:
                if not retain:
                    mesh = _mesh(cid, data, slots, offset)
                else:
                    mesh = _source_mesh(sources[cid], data, offset)
                    if len(mesh.materials) != len(slots):
                        raise ValueError("Native material binding does not match the prototype")
                    for index, material in enumerate(slots):
                        mesh.materials[index] = material
                    reused.append({"prototype": cid, "offset": offset})
                instances[offset] = mesh
            obj = original.pop(copy["name"], None)
            if obj is None:
                obj = bpy.data.objects.new(copy["name"], instances[offset])
                collections[name].objects.link(obj)
                mod = obj.modifiers.new("Solid controls", "NODES")
            else:
                if obj["prototype"] != cid:
                    raise ValueError("A native instance changed prototype")
                obj.data = instances[offset]
                collection, = obj.users_collection
                if collection != collections[name]:
                    collection.objects.unlink(obj)
                    collections[name].objects.link(obj)
                mod, = obj.modifiers
            objects[copy["name"]] = obj
            obj["prototype"] = cid
            obj["assetstudio_instance"] = copy["name"]
            sx, sy, sz = copy["scale"]
            obj.matrix_world = (
                Matrix.Translation(Vector(_xyz(copy["pivot"])))
                @ Matrix.Rotation(math.radians(copy["angle"]), 4, "Z")
                @ Matrix.Rotation(math.radians(copy.get("pitch", 0)), 4, "X")
                @ Matrix.Rotation(-math.radians(copy.get("roll", 0)), 4, "Y")
                @ Matrix.Diagonal((sx, sz, sy, 1))
            )
            mod.node_group = group
            if "tint" in data:
                key = "as_tint_" + str(copy_index)
                field = obj.data.attributes.get(key) or obj.data.attributes.new(key, "FLOAT_COLOR", "CORNER")
                color = np.ones((len(field.data), 4), np.float32)
                color[:, :3] = data["tint"][copy_index]
                field.data.foreach_set("color", color.ravel())
                socket = group.interface.items_tree["Contact layer"].identifier
                if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
                    mod.properties.inputs[socket]["value"] = key
                else:
                    mod[socket] = key
    if old:
        for obj in original.values():
            bpy.data.objects.remove(obj, do_unlink=True)
        for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.node_groups):
            for block in list(collection):
                if block.users == 0:
                    collection.remove(block)
        bpy.context.scene["assetstudio_snapshot"] = json.dumps({
            "projectSha256": scene["projectSha256"], "master": old["master"], "retainedMeshes": reused,
        }, ensure_ascii=False)
    bpy.context.view_layer.update()
    for name, spec in design.get("joints", {}).items():
        obj = objects.get(name)
        if obj is None:
            continue
        obj["declared_joint"] = json.dumps(spec, ensure_ascii=False)
        parent = objects.get(spec.get("parent"))
        if parent is not None and obj != parent:
            world = obj.matrix_world.copy()
            obj.parent = parent
            obj.matrix_parent_inverse = parent.matrix_world.inverted()
            obj.matrix_world = world
    bpy.context.view_layer.update()
    assert all(im.packed_file for im in images.values())


def main():
    src, dst = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = json.loads(src.read_bytes())
    if scene.get("project"):
        digest = hashlib.sha256()
        with Path(scene["project"]).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != scene["projectSha256"]:
            raise ValueError("Native source changed before opening")
        if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=scene["project"], load_ui=False, use_scripts=False):
            raise ValueError("cannot open high-poly project")
    if "licence" in scene:
        bpy.context.scene["assetstudio_licence"] = json.dumps(scene["licence"], ensure_ascii=False)
    elif scene.get("import"):
        if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=scene["import"]):
            raise ValueError("master import failed")
        bpy.ops.file.pack_all()
    else:
        _build(src.parent, scene)
    if not any(o.type == "MESH" for o in bpy.context.scene.objects):
        raise ValueError("empty master project")
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=False):
        raise ValueError("saving master project failed")


if __name__ == "__main__":
    main()
