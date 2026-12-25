"""Blender worker, invoked with --background --factory-startup --disable-autoexec: a scene of AssetStudio as a file of Blender 5.

-- <plan.json> <scene.blend>    the plan is written by core_daemon/scene_design/engines/blender.py, its files lie beside it

Everything is packed into the file. ASTUDIO_RESULT says {"objects": how many there are}.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

REST = "rest"  # the first clip of every model: how it stands when nothing moves it
ROUNDS = 1000  # of one strip, at most
TARGETS = ("CYCLES", "EEVEE")

source, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
plan = json.loads(source.read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ------------------------------------------------------------------------------------------------------------- helpers
def collection(name, parent=None):
    made = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(made)
    return made


def put(name, data, into, place, turn=None):
    made = bpy.data.objects.new(name, data)
    into.objects.link(made)
    made.location = place
    if turn:
        made.rotation_mode, made.rotation_quaternion = "QUATERNION", turn
    return made


def imported(file, into):
    """The new objects of a GLB. A lamp in a model is as bright as the app has it: its candela are those of the picture."""
    def find(layer):
        return layer if layer.collection == into else next(filter(None, map(find, layer.children)), None)

    bpy.context.view_layer.active_layer_collection = find(bpy.context.view_layer.layer_collection)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(source.with_name(file)), bone_heuristic="BLENDER", disable_bone_shape=True, guess_original_bind_pose=False,
                              export_import_convert_lighting_mode="COMPAT")
    return [one for one in bpy.data.objects if one not in before]


def loaded(file):
    image = bpy.data.images.load(str(source.with_name(file)))
    image.pack()
    image.name = file
    return image


def moves(block, action, path, frames, rows):
    """A value of `block` that is another one in every frame, or stays."""
    if len(rows) == 1:
        owner, _, last = path.rpartition(".")
        setattr(block.path_resolve(owner) if owner else block, last, rows[0])
        return
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    for i in range(len(rows[0]) if isinstance(rows[0], list) else 1):
        curve = action.fcurve_ensure_for_datablock(block, path, index=i)
        curve.keyframe_points.add(len(rows))
        curve.keyframe_points.foreach_set("co", [n for frame, row in zip(frames, rows) for n in (frame, row[i] if isinstance(row, list) else row)])
        curve.keyframe_points.foreach_set("interpolation", [linear] * len(rows))
        curve.update()


# ---------------------------------------------------------------------------------------------------------------- cast
class Model:
    """A model of the library: its objects, and what each of its clips does with which of them."""

    def __init__(self, row, into):
        self.objects, self.free, self.does = imported(row["file"], into), True, {}
        self.tops = [one for one in self.objects if not one.parent]
        actions = {}
        for one in self.objects:
            for block in animated(one):
                for track in block.animation_data.nla_tracks if block.animation_data else ():
                    strip = track.strips[0]
                    actions[track.name] = strip.action
                    self.does.setdefault((one, block.id_type), {})[track.name] = strip.action_slot
        # The rest is the pose they have now.
        bpy.context.view_layer.update()
        for one in self.objects:
            for block in animated(one):
                block.animation_data_clear()
            if one.type == "ARMATURE":
                one.data.display_type = "STICK"
        if REST in actions:
            bpy.data.actions.remove(actions.pop(REST))
        for i, clip in enumerate(row["clips"]):
            if action := actions.get(str(i)):
                action.name, action.use_fake_user = clip["name"], True
                action.use_frame_range, action.frame_start, action.frame_end = True, 0, max(1, clip["frames"])
        self.actions = actions

    def body(self, into):
        """{object of the model: the one of a new actor}."""
        if self.free:
            self.free = False
            return {one: one for one in self.objects}
        new = {}
        for one in self.objects:
            new[one] = copy = one.copy()
            if one.type == "MESH" and one.data.shape_keys:
                copy.data = one.data.copy()  # its shapes move on their own
            into.objects.link(copy)
        for one, copy in new.items():
            if one not in self.tops:
                copy.parent, copy.matrix_parent_inverse = new[one.parent], one.matrix_parent_inverse
            for modifier in copy.modifiers:
                if modifier.type == "ARMATURE":
                    modifier.object = new[modifier.object]
        return new


def animated(one):
    yield one
    if one.type == "MESH" and one.data.shape_keys:
        yield one.data.shape_keys


def cast():
    top, stand = collection("Cast"), []
    # Before the models, so that these are the objects that keep their names.
    for row in plan["cast"]:
        into = collection(row["name"], top)
        root = put(row["name"], None, into, row["at"])
        root.rotation_euler.z, root.scale, root.empty_display_size = row["turn"], [row["scale"]] * 3, 0.2
        stand.append((row, into, root))
    models = {}
    for row, into, root in stand:
        model = models.get(row["model"]) or models.setdefault(row["model"], Model(plan["models"][row["model"]], into))
        body = model.body(into)
        for one, copy in body.items():
            if one in model.tops:
                copy.parent, copy.matrix_parent_inverse = root, Matrix.Translation([-n for n in row["pivot"]])
            if row["plays"]:
                for block in animated(copy):
                    play(block, model, model.does.get((one, block.id_type), {}).get(str(row["plays"]["clip"])), row["plays"])
        if not row["seen"]:
            for copy in (root, *body.values()):
                copy.hide_render = copy.hide_viewport = True


def play(block, model, slot, plays):
    if not slot:
        return
    action = model.actions[str(plays["clip"])]
    track = block.animation_data_create().nla_tracks.new()
    track.name = action.name
    start, left = plays["from"], plays["rounds"]
    while left > 0:
        strip = track.strips.new(action.name, int(start), action)
        strip.action_slot = slot
        strip.action_frame_start, strip.action_frame_end = 0, plays["length"]
        strip.scale, strip.repeat = 1 / plays["speed"], min(left, ROUNDS)
        strip.extrapolation, strip.blend_type = "HOLD", "REPLACE"
        strip.use_sync_length = False
        start, left = start + plays["length"] / plays["speed"] * strip.repeat, left - ROUNDS


# --------------------------------------------------------------------------------------------------- cameras and lamps
def cameras():
    into = collection("Cameras")
    for shot in plan["shots"]:
        lens = bpy.data.cameras.new(shot["name"])
        lens.sensor_fit, (lens.sensor_width, lens.sensor_height) = "VERTICAL", shot["sensor"]
        lens.clip_start, lens.clip_end = shot["near"], shot["far"]
        lens.dof.use_dof = shot["fStop"] is not None
        if lens.dof.use_dof:
            lens.dof.aperture_fstop = shot["fStop"]
        camera = put(shot["name"], lens, into, (0, 0, 0), (1, 0, 0, 0))
        action = bpy.data.actions.new(shot["name"])
        for block in (camera, lens):
            block.animation_data_create().action = action
        for block, path, rows in ((camera, "location", "place"), (camera, "rotation_quaternion", "turn"), (lens, "lens", "focal"), (lens, "dof.focus_distance", "focus")):
            moves(block, action, path, shot["frames"], shot["moves"][rows])
        if not action.slots:
            for block in (camera, lens):
                block.animation_data_clear()
            bpy.data.actions.remove(action)
        scene.timeline_markers.new(shot["label"], frame=shot["from"]).camera = camera
        scene.camera = scene.camera or camera


def lamps():
    into = collection("Lamps")
    for row in plan["lamps"]:
        lamp = bpy.data.lights.new(row["name"], row["type"].upper())
        lamp.color, lamp.energy, lamp.use_shadow = row["color"], row["power"], row["shadow"]
        if row["type"] == "sun":
            lamp.angle = row["covers"]
        elif row["type"] == "area":
            lamp.shape, lamp.size = "SQUARE", row["size"]
        else:
            lamp.shadow_soft_size = row["size"] / 2
        if row["type"] == "spot":
            lamp.spot_size, lamp.spot_blend = row["angle"], row["blend"]
        if row["range"]:
            within(lamp, row["range"])
        put(row["name"], lamp, into, row["at"], row["turn"])


def within(lamp, most):
    """Nothing of the lamp reaches further than `most` metres: (1 - (distance / most) ^ 4) ^ 2 of its light is left on the way."""
    lamp.use_custom_distance, lamp.cutoff_distance = True, most
    lamp.use_nodes = True
    sums = Sums(lamp.node_tree)
    share = sums("POWER", sums("DIVIDE", sums.node("ShaderNodeLightPath").outputs["Ray Length"], most), 4)
    left = sums("POWER", sums("SUBTRACT", 1, share, clamp=True), 2)
    sums.tree.links.new(left, next(node for node in lamp.node_tree.nodes if node.type == "EMISSION").inputs["Strength"])


# ---------------------------------------------------------------------------------------------------- set and its air
class Sums:
    """Writes sums as nodes."""

    def __init__(self, tree):
        self.tree, self.at = tree, 0

    def node(self, kind, label="", **values):
        node = self.tree.nodes.new(kind)
        node.label, node.location = label, (180 * (self.at % 6), -500 - 220 * (self.at // 6))
        self.at += 1
        for key, value in values.items():
            setattr(node, key, value)
        return node

    def fill(self, node, inputs):
        for socket, value in inputs:
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, node.inputs[socket])
            elif value is not None:
                node.inputs[socket].default_value = value
        return node

    def __call__(self, operation, *values, clamp=False):
        return self.fill(self.node("ShaderNodeMath", operation=operation, use_clamp=clamp), enumerate(values)).outputs[0]

    def vector(self, operation, *values, out="Vector"):
        return self.fill(self.node("ShaderNodeVectorMath", operation=operation), enumerate(values)).outputs[out]

    def mix(self, share, first, second):
        return self.fill(self.node("ShaderNodeMixShader"), enumerate((share, first, second))).outputs[0]


def group(name, kind, inputs, output="NodeSocketShader"):
    tree = bpy.data.node_groups.new(name, kind)
    for title, socket, value in inputs:
        made = tree.interface.new_socket(title, in_out="INPUT", socket_type=socket)
        if value is not None:
            made.default_value = value
    tree.interface.new_socket(output.removeprefix("NodeSocket").replace("Color", "Image"), in_out="OUTPUT", socket_type=output)
    sums = Sums(tree)
    return tree, sums, sums.node("NodeGroupInput").outputs


def haze_group(haze):
    """The app's haze: thinner with every metre of height, in the colour of the sky behind it or in one of its own. Only what the
    camera sees lies in it."""
    tree, sums, given = group("Haze", "ShaderNodeTree", (("Shader", "NodeSocketShader", None), ("Alpha", "NodeSocketFloat", 1.0), ("Density", "NodeSocketFloat", haze["density"]),
                                                          ("Falloff", "NodeSocketFloat", haze["falloff"])))
    seen, far = sums.node("ShaderNodeNewGeometry").outputs, sums.node("ShaderNodeCameraData").outputs["View Distance"]
    way = sums.vector("SCALE", seen["Incoming"], None, None, -1.0)
    up = sums.fill(sums.node("ShaderNodeSeparateXYZ"), ((0, way),)).outputs
    height = sums.fill(sums.node("ShaderNodeSeparateXYZ"), ((0, seen["Position"]),)).outputs["Z"]
    eye = sums("SUBTRACT", height, sums("MULTIPLY", up["Z"], far))
    rise = sums("MULTIPLY", given["Falloff"], sums("MULTIPLY", up["Z"], far))
    bent = sums("DIVIDE", sums("SUBTRACT", 1, sums("EXPONENT", sums("MULTIPLY", rise, -1))), rise)
    flat = sums("SUBTRACT", 1, sums("MULTIPLY", rise, 0.5))
    level = sums("LESS_THAN", sums("ABSOLUTE", rise), 1e-3)
    thinner = sums("ADD", sums("MULTIPLY", level, flat), sums("MULTIPLY", sums("SUBTRACT", 1, level), bent))
    dense = sums("MULTIPLY", given["Density"], sums("EXPONENT", sums("MULTIPLY", sums("MULTIPLY", given["Falloff"], eye), -1)))
    lost = sums("SUBTRACT", 1, sums("EXPONENT", sums("MULTIPLY", sums("MULTIPLY", sums("MULTIPLY", dense, far), thinner), -1)), clamp=True)
    air = sums.node("ShaderNodeEmission", label="Colour of the haze")
    if haze["sky"]:
        look = sums.fill(sums.node("ShaderNodeCombineXYZ"), ((0, up["X"]), (1, up["Y"]), (2, sums("MAXIMUM", up["Z"], 0.01)))).outputs[0]
        sky = sums.node("ShaderNodeTexEnvironment", image=loaded("haze.hdr"))
        sums.fill(sky, ((0, look),))
        sums.fill(air, (("Color", sky.outputs[0]),))
    else:
        sums.fill(air, (("Color", [*haze["color"], 1.0]),))
    between = sums.mix(given["Alpha"], sums.node("ShaderNodeBsdfTransparent").outputs[0], air.outputs[0])
    share = sums("MULTIPLY", lost, sums.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    sums.fill(sums.node("NodeGroupOutput"), ((0, sums.mix(share, given["Shader"], between)),))
    return tree


def one_side_group():
    """Cycles shows both sides of every surface. The camera looks through the back of one that is made with one side only."""
    tree, sums, given = group("One side", "ShaderNodeTree", (("Shader", "NodeSocketShader", None),))
    back = sums("MULTIPLY", sums.node("ShaderNodeNewGeometry").outputs["Backfacing"], sums.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    sums.fill(sums.node("NodeGroupOutput"), ((0, sums.mix(back, given["Shader"], sums.node("ShaderNodeBsdfTransparent").outputs[0])),))
    return tree


def surfaces(haze):
    """Gives every material outputs of its own for the renderers. The one that was there stays as it is: glTF and FBX are written from it."""
    air, side = haze_group(haze) if haze else None, one_side_group()
    for material in [one for one in bpy.data.materials if one.node_tree]:
        tree = material.node_tree
        plain = next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL")
        if not plain.inputs["Surface"].is_linked:
            continue
        surface = plain.inputs["Surface"].links[0].from_socket
        sums = Sums(tree)
        shown = surface
        if air:
            shown = sums.fill(sums.node("ShaderNodeGroup", node_tree=air), (("Shader", surface), ("Alpha", share_of(surface.node)))).outputs[0]
        for target in TARGETS:
            last = shown
            if target == "CYCLES" and material.use_backface_culling:
                last = sums.fill(sums.node("ShaderNodeGroup", node_tree=side), (("Shader", shown),)).outputs[0]
            if last == surface:
                continue
            out = sums.node("ShaderNodeOutputMaterial", label=target.title(), target=target)
            sums.fill(out, ((name, last if name == "Surface" else plain.inputs[name].links[0].from_socket) for name in ("Surface", "Volume", "Displacement") if plain.inputs[name].is_linked))
        plain.is_active_output = True


def share_of(node):
    """How much of a surface is there: the alpha of a lit material, the share of the light in the mix of one without lamps."""
    socket = {"BSDF_PRINCIPLED": "Alpha", "MIX_SHADER": 0}.get(node.type)
    if socket is None:
        return None
    given = node.inputs[socket]
    return given.links[0].from_socket if given.is_linked else given.default_value


def world(sky):
    """Cycles finds by itself how the light of the sky gets everywhere. EEVEE does not, and lights the scene with what the app has found."""
    made = scene.world = bpy.data.worlds.new("Sky")
    tree = made.node_tree
    tree.nodes.clear()
    sums = Sums(tree)

    def shine(file, strength):
        picture = sums.node("ShaderNodeTexEnvironment", image=loaded(file))
        return sums.fill(sums.node("ShaderNodeBackground"), ((0, picture.outputs[0]), (1, strength))).outputs[0]

    seen, light = shine("sky.hdr", sky), shine("around.hdr", 1.0)
    made.sun_threshold = 0  # the sun is a lamp
    for target, surface in (("EEVEE", sums.mix(sums.node("ShaderNodeLightPath").outputs["Is Camera Ray"], light, seen)), ("CYCLES", seen)):
        sums.fill(sums.node("ShaderNodeOutputWorld", label=target.title(), target=target), ((0, surface),))


def set_():
    for one in imported("set.glb", collection("Set")):
        shadow = one.pop("shadow", None)
        if one.type == "MESH" and shadow is not None:
            one.visible_shadow = bool(shadow)


# ------------------------------------------------------------------------------------------------- picture and sounds
def picture(look):
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "GPU", 256, True  # without such a card it takes the processor
    scene.view_settings.view_transform, scene.view_settings.exposure = "ACES 1.3", look["exposure"]
    if not (look["bloom"] or look["vignette"]):
        return
    tree = scene.compositing_node_group = bpy.data.node_groups.new("Picture", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    sums = Sums(tree)
    light = sums.node("CompositorNodeRLayers").outputs["Image"]
    if look["bloom"]:
        glow = sums.node("CompositorNodeGlare", label="Bloom")
        sums.fill(glow, (("Image", light), ("Type", "Bloom"), ("Threshold", 0.0), ("Smoothness", 0.0), ("Strength", 1.0), ("Saturation", 1.0), ("Size", 1.0)))
        light = blend(sums, look["bloom"], light, glow.outputs["Glare"])
    if look["vignette"]:
        place = sums.node("CompositorNodeImageCoordinates")
        sums.fill(place, ((0, light),))
        aside = sums.vector("SUBTRACT", sums.vector("SCALE", place.outputs["Normalized"], None, None, 2.0), [1.0, 1.0, 0.0])
        far = sums("MULTIPLY", sums.vector("DOT_PRODUCT", aside, aside, out="Value"), 0.5, clamp=True)
        dark = sums("ADD", 1, sums("MULTIPLY", far, look["vignette"]))
        light = sums.vector("SCALE", light, None, None, sums("DIVIDE", 1, sums("MULTIPLY", dark, dark)))
    sums.fill(sums.node("NodeGroupOutput"), ((0, light),))


def blend(sums, share, first, second):
    node = sums.node("ShaderNodeMix", data_type="RGBA", blend_type="MIX", clamp_factor=False)
    colors = [socket for socket in node.inputs if socket.type == "RGBA"]
    node.inputs[0].default_value = share
    sums.tree.links.new(first, colors[0])
    sums.tree.links.new(second, colors[1])
    return next(socket for socket in node.outputs if socket.type == "RGBA")


def sounds():
    strips = scene.sequence_editor_create().strips
    for row in plan["sounds"]:
        strip = strips.new_sound(row["name"], str(source.with_name(row["file"])), row["lane"], row["from"])
        strip.right_handle = row["from"] + row["frames"]
        strip.volume, strip.mute = row["volume"], row["muted"]
    for sound in bpy.data.sounds:
        sound.pack()
        sound.name = next(row["take"] for row in plan["sounds"] if Path(sound.filepath).name == row["file"])


def views():
    """The file opens looking through the first camera, with its own lamps and sky."""
    for space in (area.spaces.active for screen in bpy.data.screens for area in screen.areas if area.type == "VIEW_3D"):
        space.shading.type = "MATERIAL"
        space.shading.use_scene_lights = space.shading.use_scene_world = True
        space.shading.use_compositor = "CAMERA"
        space.clip_end = max((shot["far"] for shot in plan["shots"]), default=space.clip_end)
        if scene.camera:
            space.region_3d.view_perspective = "CAMERA"
    for space in bpy.data.workspaces:
        space.sequencer_scene = scene


def no_paths():
    """What is packed does not say where it lay on this computer."""
    for image in bpy.data.images:
        for one in image.packed_files:
            one.filepath = "//" + Path(one.filepath).name
        image.filepath_raw = "//" + Path(image.filepath_raw).name if image.filepath_raw else ""
    for sound in bpy.data.sounds:
        sound.filepath = "//" + Path(sound.filepath).name


def main():
    scene.name = plan["title"]
    scene.render.fps, scene.render.fps_base = plan["fps"], 1
    scene.frame_start, scene.frame_end = 0, plan["frames"] - 1
    scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath = plan["width"], plan["height"], "//" + plan["title"]
    scene.sync_mode = "AUDIO_SYNC"
    scene["licence"] = plan["licence"]
    cameras()
    lamps()
    cast()
    set_()
    surfaces(plan["set"]["haze"])
    world(plan["set"]["sky"])
    picture(plan["picture"])
    sounds()
    views()
    no_paths()
    scene.frame_set(0)
    for one in bpy.context.selected_objects:
        one.select_set(False)
    bpy.context.view_layer.objects.active = None
    bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True, check_existing=False)
    return {"objects": len(bpy.data.objects)}


print("ASTUDIO_RESULT " + json.dumps(main()), flush=True)
