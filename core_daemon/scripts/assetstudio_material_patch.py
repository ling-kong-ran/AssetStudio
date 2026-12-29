"""Patch selected object slots in a verified AssetStudio assembly, then reopen the saved copy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assetstudio_master import _identity, _node
from studio_materials import _ensure_gltf_material_output_group

REVISION = "assetstudio_material_revision"


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _open(path, revision):
    if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False):
        raise ValueError("Cannot open the native project")
    scene = bpy.context.scene
    if (scene.get("assetstudio_master") != revision["master"]
            or _identity(json.loads(bpy.data.texts["AssetStudio.json"].as_string())) != revision["identity"]):
        raise ValueError("The project and the chosen master are different revisions")
    return scene


def _input(socket, kind):
    link, = socket.links
    if link.from_node.bl_idname != kind:
        raise ValueError(f"Expected a {kind} source for {socket.identifier}")
    return link.from_node


def _multiply(tree, socket, value, label, y, *, color=False):
    """Keep the authored signal and multiply its output by the glTF factor."""
    link, = socket.links
    if color:
        op = _node(tree, "ShaderNodeMixRGB", 250, y, label)
        op.blend_type = "MULTIPLY"
        op.inputs[0].default_value = 1.
        op.inputs[2].default_value = (*value, 1.)
        tree.links.new(link.from_socket, op.inputs[1])
    else:
        op = _node(tree, "ShaderNodeMath", 250, y, label)
        op.operation = "MULTIPLY"
        op.inputs[1].default_value = value
        tree.links.new(link.from_socket, op.inputs[0])
    tree.links.new(op.outputs[0], socket)


def _edit(original, config, images, patch):
    """Only this new material's node tree changes. Linked meshes keep their DATA material."""
    revision = config["revision"]
    gltf = config["material"]
    material = original.copy()
    material[REVISION] = _identity(revision)
    material["assetstudio_parent_finish"] = original["assetstudio_finish"]
    del material["assetstudio_finish"]
    del material["assetstudio_profile"]
    tree = material.node_tree
    output, = [node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output]
    shader = _input(output.inputs["Surface"], "ShaderNodeBsdfPrincipled")
    shader.location.x += 700
    output.location.x += 700
    base = _input(shader.inputs["Base Color"], "ShaderNodeMixRGB")
    albedo = _input(base.inputs[1], "ShaderNodeTexImage")
    uv, = albedo.inputs["Vector"].links
    vector = uv.from_socket
    link = tree.links.new

    def picture(key, y):
        node = _node(tree, "ShaderNodeTexImage", -960, y, key)
        node.image = images[key]
        link(vector, node.inputs["Vector"])
        return node

    if "baseColorTexture" in images:
        if len(base.outputs[0].links) > 1:
            # Emission can have its own reference to the original base picture.
            albedo = picture("baseColorTexture", 1320)
            layer = _node(tree, "ShaderNodeMixRGB", -230, 1090, "baseColorTexture")
            layer.blend_type = base.blend_type
            layer.inputs[0].default_value = base.inputs[0].default_value
            link(albedo.outputs["Color"], layer.inputs[1])
            if base.inputs[2].is_linked:
                link(base.inputs[2].links[0].from_socket, layer.inputs[2])
            else:
                layer.inputs[2].default_value = base.inputs[2].default_value
            link(layer.outputs[0], shader.inputs["Base Color"])
        else:
            albedo.image = images["baseColorTexture"]
    if "metallicRoughnessTexture" in images:
        channels = _input(shader.inputs["Metallic"], "ShaderNodeSeparateColor")
        _input(channels.inputs[0], "ShaderNodeTexImage").image = images["metallicRoughnessTexture"]
    if "normalTexture" in images:
        bump = _input(shader.inputs["Normal"], "ShaderNodeBump")
        normal = _input(bump.inputs["Normal"], "ShaderNodeNormalMap")
        _input(normal.inputs["Color"], "ShaderNodeTexImage").image = images["normalTexture"]
    if "occlusionTexture" in images:
        separate = _node(tree, "ShaderNodeSeparateColor", -570, -1000, "occlusionTexture")
        link(picture("occlusionTexture", -1030).outputs["Color"], separate.inputs[0])
        group = _node(tree, "ShaderNodeGroup", -230, -1010)
        group.node_tree = _ensure_gltf_material_output_group()
        link(separate.outputs["Red"], group.inputs["Occlusion"])
    if "emissiveTexture" in images or "emissiveFactor" in patch:
        color = shader.inputs["Emission Color"]
        factor = patch.get("emissiveFactor", gltf.get("emissiveFactor", [0., 0., 0.]))
        if "emissiveTexture" in images:
            link(picture("emissiveTexture", -700).outputs["Color"], color)
            _multiply(tree, color, factor, "emissiveFactor", -500, color=True)
        else:
            if "emissiveTexture" in gltf:
                raise ValueError("No native image binding for the existing emissive texture")
            # The assembly can derive emission from its original tint. A new glTF
            # factor replaces that colour when there is no emission map.
            for incoming in tuple(color.links):
                tree.links.remove(incoming)
            color.default_value = (*factor, 1.)
        strength = gltf.get("extensions", {}).get("KHR_materials_emissive_strength", {})
        shader.inputs["Emission Strength"].default_value = strength.get("emissiveStrength", 1.)
    if "baseColorFactor" in patch:
        _multiply(tree, shader.inputs["Base Color"], patch["baseColorFactor"][:3], "baseColorFactor", 720, color=True)
    for field, socket, y in (("metallicFactor", "Metallic", 410), ("roughnessFactor", "Roughness", 140)):
        if field in patch:
            _multiply(tree, shader.inputs[socket], patch[field], field, y)
    if "doubleSided" in patch:
        material.use_backface_culling = not patch["doubleSided"]
    if {"baseColorFactor", "alphaMode", "alphaCutoff"} & patch.keys() or "baseColorTexture" in images:
        mode = patch.get("alphaMode", gltf.get("alphaMode", "OPAQUE"))
        material.surface_render_method = "BLENDED" if mode == "BLEND" else "DITHERED"
        alpha = shader.inputs["Alpha"]
        if mode == "OPAQUE":
            alpha.default_value = 1.
        else:
            pbr = gltf.get("pbrMetallicRoughness", {})
            link(albedo.outputs["Alpha"], alpha)
            _multiply(tree, alpha, patch.get("baseColorFactor", pbr.get("baseColorFactor", [1.] * 4))[3], "Alpha", 980)
            if mode == "MASK":
                below = _node(tree, "ShaderNodeMath", 490, 1040, "alphaCutoff")
                below.operation = "LESS_THAN"
                below.inputs[1].default_value = patch.get("alphaCutoff", gltf.get("alphaCutoff", .5))
                link(alpha.links[0].from_socket, below.inputs[0])
                keep = _node(tree, "ShaderNodeMath", 720, 1040)
                keep.operation = "SUBTRACT"
                keep.inputs[0].default_value = 1.
                link(below.outputs[0], keep.inputs[1])
                link(keep.outputs[0], alpha)
    return material


def _state(scene):
    """The original bindings on the mesh and the unedited objects must survive the round trip."""
    state = {}
    for obj in scene.objects:
        key = obj.get("assetstudio_instance")
        if obj.type != "MESH" or not key or key in state:
            raise ValueError("Missing or ambiguous native placement ID")
        mesh = obj.data
        state[key] = (obj["prototype"], len(mesh.vertices), len(mesh.polygons), len(mesh.uv_layers),
                      tuple(mod.type for mod in obj.modifiers), tuple(mat["assetstudio_finish"] for mat in mesh.materials),
                      tuple((slot.link, slot.material.get(REVISION)) for slot in obj.material_slots))
    return state


def _verify(scene, history):
    """Recover only the actual packed channels of each explicitly verified object override."""
    seen = {}
    for obj in scene.objects:
        for i, slot in enumerate(obj.material_slots):
            if slot.link == "DATA":
                continue
            original = obj.data.materials[i]
            key = obj["assetstudio_instance"], _identity(json.loads(original["assetstudio_profile"]))
            if key in seen or key not in history or slot.material.get(REVISION) != history[key]["revision"]:
                raise ValueError("Unexpected or missing object material override")
            images = {n.image[REVISION]: n.image for n in slot.material.node_tree.nodes
                      if n.type == "TEX_IMAGE" and n.image and REVISION in n.image}
            stored = {channel: hashlib.sha256(image.packed_file.data).hexdigest() for channel, image in images.items()}
            if stored != history[key]["textures"]:
                raise ValueError("Saved material pictures differ from the selected revision")
            seen[key] = images
    if seen.keys() != history.keys():
        raise ValueError("The native project is missing an earlier object override")
    return seen


def main():
    config_file, src, dst = map(Path, sys.argv[sys.argv.index("--") + 1:])
    config = json.loads(config_file.read_bytes())
    revision = config["revision"]
    digest = _identity(revision)
    if _digest(src) != revision["projectSha256"]:
        raise ValueError("Native source changed before opening")
    scene = _open(src, revision)
    previous = _identity(json.loads(scene[REVISION])) if REVISION in scene else None
    if previous != revision.get("parentRevision"):
        raise ValueError("The project is not the previous material edit")
    history = {(row["placement"], row["profile"]): row for row in config["previous"]}
    retained = _verify(scene, history)
    expected = _state(scene)
    images = {}
    for slot, filename in config["pictures"].items():
        path = src.parent / filename
        if _digest(path) != revision["textures"][slot]:
            raise ValueError("Texture changed before opening")
        image = bpy.data.images.load(str(path), check_existing=False)
        if slot not in ("baseColorTexture", "emissiveTexture"):
            image.colorspace_settings.name = "Non-Color"
        image.pack()
        image.filepath = "//textures/" + revision["textures"][slot] + path.suffix
        image[REVISION] = slot
        images[slot] = image
    instances = {o["assetstudio_instance"]: o for o in scene.objects}
    edited = {}
    for row in revision["targets"]:
        key = row["placement"]
        obj = instances[key]
        if obj["prototype"] != row["prototype"]:
            raise ValueError("Unexpected prototype at this placement")
        i, = [i for i, material in enumerate(obj.data.materials)
              if _identity(json.loads(material["assetstudio_profile"])) == row["profile"]]
        slot = obj.material_slots[i]
        address = key, row["profile"]
        # The mesh retains the untouched original signal. Apply the accumulated properties
        # once, rather than multiplying this round's factor by the previous one.
        old = history.get(address, {"patch": {}, "textures": {}})
        patch = old["patch"] | revision["patch"]
        prior = slot.material
        if prior not in edited:
            edited[prior] = _edit(obj.data.materials[i], config, retained.get(address, {}) | images, patch)
        slot.link = "OBJECT"
        slot.material = edited[prior]
        history[address] = {"patch": patch, "textures": old["textures"] | revision["textures"], "revision": digest}
        controls = list(expected[key][-1])
        controls[i] = ("OBJECT", digest)
        expected[key] = (*expected[key][:-1], tuple(controls))
    scene[REVISION] = json.dumps(revision, ensure_ascii=False, sort_keys=True)
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=False):
        raise ValueError("Cannot save the updated project")
    reopened = _open(dst, revision)
    if _state(reopened) != expected or json.loads(reopened[REVISION]) != revision:
        raise ValueError("Saved bindings differ from the selected objects and materials")
    _verify(reopened, history)
    print("ASTUDIO_RESULT " + json.dumps({"revision": digest, "verified": len(revision["targets"])}))


if __name__ == "__main__":
    main()
