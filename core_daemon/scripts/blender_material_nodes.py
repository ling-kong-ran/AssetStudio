"""Author, incrementally update and bake a procedural material in Blender. Input is data only."""

import json
from pathlib import Path
import sys

import bpy
import numpy as np


def socket(values, token):
    if type(token) is int and 0 <= token < len(values) and values[token].enabled:
        return values[token]
    usable = [s for s in values if s.enabled and s.name == token]
    if len(usable) != 1:
        raise ValueError(f"Socket {token!r} not unique or unavailable. Socket indices: "
                         f"{[(i, s.name) for i, s in enumerate(values) if s.enabled]}")
    return usable[0]


def assign(socket, value):
    if not hasattr(socket, "default_value"):
        raise ValueError(f"{socket.name} has no assignable value")
    socket.default_value = value


def prepare_charts(obj, job):
    """The graph reads the original UV. Cycles writes each channel to its glTF sampling coordinates."""
    if "mesh" not in job:
        return {}
    layers = obj.data.uv_layers
    targets = {}
    with np.load(job["mesh"], allow_pickle=False) as data:
        for slot in job["graph"]["outputs"]:
            if slot not in data:
                continue
            layer = layers.get(slot)
            if layer is None:
                layer = layers.new(name=slot)
            loops = np.ascontiguousarray(data[slot][data["faces"]].reshape(-1), dtype=np.float32)
            layer.data.foreach_set("uv", loops)
            targets[slot] = layer.name
    layers.active = layers["UV"]
    layers["UV"].active_render = True
    return targets


def configure(tree, spec, images, *, sockets_only=False):
    kind = spec["type"]
    cls = getattr(bpy.types, kind, None)
    if not isinstance(cls, type) or not issubclass(cls, bpy.types.ShaderNode) or kind in (
            "ShaderNodeScript", "ShaderNodeTexIES", "ShaderNodeGroup"):
        raise ValueError(f"{kind} is not a self-contained shader node")
    node = tree.nodes.new(kind)
    node["material_center_id"] = spec["id"]
    node.label = spec["id"]
    node.location = spec["location"]
    for key, value in spec.get("settings", {}).items():
        meta = node.bl_rna.properties.get(key)
        if (not meta or meta.is_readonly or meta.type not in {"ENUM", "BOOLEAN", "INT", "FLOAT"}
                or getattr(meta, "is_array", False) or key in {"mute", "select", "hide"}):
            raise ValueError(f"{kind}.{key} is not an editable scalar or enum")
        if ((meta.type == "BOOLEAN" and type(value) is not bool)
                or (meta.type == "INT" and type(value) is not int)
                or (meta.type == "FLOAT" and type(value) not in (int, float))
                or (meta.type == "ENUM" and not isinstance(value, str))):
            raise ValueError(f"{kind}.{key} requires {meta.type}")
        setattr(node, key, value)
    if "image" in spec:
        if kind != "ShaderNodeTexImage":
            raise ValueError("image requires ShaderNodeTexImage")
        node.image = bpy.data.images.load(images[spec["image"]], check_existing=False)
        node.image.colorspace_settings.name = spec["colorSpace"]
        node.image.pack()
    if "ramp" in spec:
        ramp = node.color_ramp
        stops = spec["ramp"]
        while len(ramp.elements) > 1:
            ramp.elements.remove(ramp.elements[-1])
        for i, (position, rgba) in enumerate(stops):
            elem = ramp.elements.new(position) if i else ramp.elements[0]
            elem.position, elem.color = position, rgba
    if sockets_only:
        return node
    for index, value in spec.get("inputs", []):
        assign(socket(node.inputs, index), value)
    for index, value in spec.get("constants", []):
        assign(socket(node.outputs, index), value)
    return node


def inspect_sockets(graph, images):
    """Use this Blender's actual enabled sockets after applying each node's settings."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = bpy.data.materials.new("Probe")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    nodes, issues = {}, []
    for spec in graph["nodes"]:
        nodes[spec["id"]] = configure(tree, spec, images, sockets_only=True)

    def resolve(ref, side, path):
        node = nodes[ref[0]]
        values = getattr(node, side)
        try:
            return socket(values, ref[1])
        except ValueError:
            issues.append({"path": path, "id": ref[0], "type": node.bl_idname, "side": side, "given": ref[1],
                           "allowed": [[i, s.name, s.type] for i, s in enumerate(values) if s.enabled]})
            return None

    for n, spec in enumerate(graph["nodes"]):
        for field, side in (("inputs", "inputs"), ("constants", "outputs")):
            for i, (index, value) in enumerate(spec.get(field, [])):
                target = resolve([spec["id"], index], side, ["nodes", n, field, i, 0])
                if target is not None:
                    assign(target, value)
    for i, (src, dst) in enumerate(graph["links"]):
        resolve(src, "outputs", ["links", i, 0, 1])
        resolve(dst, "inputs", ["links", i, 1, 1])
    for name, ref in graph["outputs"].items():
        resolve(ref, "outputs", ["outputs", name, 1])
    if "alpha" in graph:
        resolve(graph["alpha"], "outputs", ["alpha", 1])
    if not issues:
        # Actual link creation catches collisions between names and indices.
        build(tree, graph, images, graph)
    return {"issues": issues, "blender": bpy.app.version_string}


def build(tree, graph, images, prior):
    old = {spec["id"]: spec for spec in prior.get("nodes", [])}
    requested = {spec["id"]: spec for spec in graph["nodes"]}
    retained = {}
    tree.links.clear()
    for node in list(tree.nodes):
        key = node.get("material_center_id")
        if key in requested and requested[key] == old.get(key):
            retained[key] = node
        else:
            tree.nodes.remove(node)
    nodes = dict(retained)
    for key, spec in requested.items():
        if key not in nodes:
            nodes[key] = configure(tree, spec, images)

    def output(ref):
        return socket(nodes[ref[0]].outputs, ref[1])

    for source, dest in graph["links"]:
        target = socket(nodes[dest[0]].inputs, dest[1])
        if target.is_linked:
            raise ValueError(f"Multiple links to {dest}")
        tree.links.new(output(source), target)
    sockets = {slot: output(ref) for slot, ref in graph["outputs"].items()}
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    shader.location = (max(n.location.x + n.width for n in nodes.values()) + 250, 0)
    out.location = (shader.location.x + 340, 0)
    out.is_active_output = True
    if "alpha" in graph:
        sockets["alpha"] = output(graph["alpha"])
        if sockets["alpha"].type != "VALUE":
            raise ValueError("alpha requires a scalar VALUE output socket")
        tree.links.new(sockets["alpha"], shader.inputs["Alpha"])
    for key, name in (("baseColorTexture", "Base Color"), ("normalTexture", "Normal"),
                      ("emissiveTexture", "Emission Color")):
        if key in sockets:
            tree.links.new(sockets[key], shader.inputs[name])
    if "emissiveTexture" in sockets:
        shader.inputs["Emission Strength"].default_value = 1
    if "metallicRoughnessTexture" in sockets:
        split = tree.nodes.new("ShaderNodeSeparateColor")
        split.location = (shader.location.x - 200, -310)
        tree.links.new(sockets["metallicRoughnessTexture"], split.inputs[0])
        tree.links.new(split.outputs[1], shader.inputs["Roughness"])
        tree.links.new(split.outputs[2], shader.inputs["Metallic"])
    tree.links.new(shader.outputs[0], out.inputs["Surface"])
    return sockets, out, shader, sorted(retained)


def tile_settings(mat, shader, tile):
    """Carry native non-texture values into the packed working file and retain the editable source."""
    mat["material_center_tile"] = json.dumps(tile, ensure_ascii=False, sort_keys=True)
    factors = tile["factors"]
    extensions = factors.get("extensions", {})
    shader.inputs["Alpha"].default_value = tile["opacity"]
    if "emissiveFactor" in factors:
        shader.inputs["Emission Color"].default_value = [*factors["emissiveFactor"], 1]
        strength = extensions.get("KHR_materials_emissive_strength")
        shader.inputs["Emission Strength"].default_value = strength["emissiveStrength"] if strength else 1
    if coat := extensions.get("KHR_materials_clearcoat"):
        shader.inputs["Coat Weight"].default_value = coat["clearcoatFactor"]
        shader.inputs["Coat Roughness"].default_value = coat["clearcoatRoughnessFactor"]
    if transmission := extensions.get("KHR_materials_transmission"):
        shader.inputs["Transmission Weight"].default_value = transmission["transmissionFactor"]
        shader.inputs["IOR"].default_value = extensions["KHR_materials_ior"]["ior"]
    mat.use_backface_culling = not factors.get("doubleSided", False)


def subject(job):
    if "mesh" in job:
        data = np.load(job["mesh"], allow_pickle=False)
        points, faces, uv = data["points"], data["faces"], data["uv"]
        normals = data["normals"]
    else:
        points = np.array([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)])
        faces = np.array([(0, 1, 2), (0, 2, 3)])
        uv = np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
        normals = None
    mesh = bpy.data.meshes.new("Surface")
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    tex = mesh.uv_layers.new(name="UV")
    tex.data.foreach_set("uv", np.ascontiguousarray(uv[faces].reshape(-1), dtype=np.float32))
    if normals is not None:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
        mesh.normals_split_custom_set_from_vertices(normals.tolist())
    mesh.update()
    obj = bpy.data.objects.new("Surface", mesh)
    obj["material_center_target"] = job["geometry"]
    bpy.context.collection.objects.link(obj)
    return obj


def bake(scene, tree, sockets, out, shader, slot, side, path, target):
    """Each bake gets a detached active image; the authored network remains editable."""
    tex = tree.nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.new(slot, width=side, height=side, alpha=False, float_buffer=True)
    emission = tree.nodes.new("ShaderNodeEmission")
    try:
        if slot not in ("baseColorTexture", "emissiveTexture"):
            image.colorspace_settings.name = "Non-Color"
        tex.image = image
        tree.nodes.active = tex
        normal = slot == "normalTexture"
        if not normal:
            tree.links.new(sockets[slot], emission.inputs["Color"])
            tree.links.new(emission.outputs[0], out.inputs["Surface"])
        result = bpy.ops.object.bake(type="NORMAL" if normal else "EMIT", normal_space="TANGENT",
                                     use_clear=True, margin=scene.render.bake.margin, uv_layer=target)
        if "FINISHED" not in result:
            raise RuntimeError(f"Bake failed for {slot}: {result}")
        image.file_format = "PNG"
        image.filepath_raw = str(path)
        image.save()
    finally:
        tree.links.new(shader.outputs[0], out.inputs["Surface"])
        tree.nodes.remove(emission)
        tree.nodes.remove(tex)
        bpy.data.images.remove(image)


def main(job):
    if job.get("inspect"):
        result = inspect_sockets(job["graph"], job["images"])
        Path("sockets.json").write_text(json.dumps(result), encoding="utf-8")
        return
    if "snapshot" in job:
        bpy.ops.wm.open_mainfile(filepath=job["snapshot"], load_ui=False, use_scripts=False)
        selected = [o for o in bpy.context.scene.objects if o.get("material_center_target") == job["geometry"]]
        if len(selected) != 1 or len(selected[0].data.materials) != 1:
            raise ValueError("The linked Blender snapshot has no unique surface binding")
        obj = selected[0]
        mat = obj.data.materials[0]
        prior = json.loads(mat["material_center_source"])
        if prior != job["prior"]:
            raise ValueError("The linked Blender snapshot does not match the source graph")
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        obj = subject(job)
        mat = bpy.data.materials.new("Surface")
        mat.use_nodes = True
        obj.data.materials.append(mat)
        prior = {}
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    targets = prepare_charts(obj, job)
    graph = job["graph"]
    tree = mat.node_tree
    sockets, out, shader, retained = build(tree, graph, job["images"], prior)
    if "tile" in job:
        tile_settings(mat, shader, job["tile"])
    elif "material_center_tile" in mat:
        del mat["material_center_tile"]
    mat["material_center_source"] = json.dumps(graph, ensure_ascii=False, sort_keys=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.render.bake.use_selected_to_active = False
    folder = Path(job["out"])
    for slot in job["bake"]:
        bake(scene, tree, sockets, out, shader, slot, job["side"], folder / (slot + ".png"), targets.get(slot, "UV"))
        if slot == "baseColorTexture" and "alpha" in graph:
            bake(scene, tree, sockets, out, shader, "alpha", job["side"], folder / "alpha.png", targets.get(slot, "UV"))
    for image in list(bpy.data.images):
        if not image.users and image.source == "FILE":
            bpy.data.images.remove(image)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "source.blend"), compress=True)
    return {"retained": retained, "baked": job["bake"]}


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
    if "tiles" in request:
        for tile in request["tiles"]:
            main(tile)
        report = {"tiles": len(request["tiles"])}
    else:
        report = main(request)
    if report is not None:
        print("ASTUDIO_RESULT " + json.dumps(report), flush=True)
