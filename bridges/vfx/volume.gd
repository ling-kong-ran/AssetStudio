extends Node3D
## Ray-marched fire and smoke layers. Follows the parent effect's frame, radius, tint and intensity.

const TRACKS = __VOLUMES__
## Step multiplier. 1 uses the workshop's step count (44 to 108 per box length).
@export_range(0.25, 2.0, 0.05) var quality := 1.0
## Main light. Empty uses the brightest visible DirectionalLight3D in the scene.
@export var key_light: DirectionalLight3D
## Stop the march at opaque geometry, so the gas meets walls and floors softly.
@export var depth_clip := true
@export var gas: Dictionary
@export var shader: Shader

static var _fields := {}
static var _users := {}
static var _noise: ImageTexture3D
var _layers := []
var _light: DirectionalLight3D
var _search := 0.0
var _held: Array[int] = []

func _ready():
    var box := BoxMesh.new()
    for track in TRACKS.layers:
        var frames := _frames(gas[track.gas], track.grid, int(track.gasFrames))
        var nodes := []
        for g in track.groups:
            var group := []
            for b in track.boxes:
                var mat := ShaderMaterial.new()
                mat.shader = shader
                # Slot 2 of its authored order, between the art meshes and the added
                # particles of the other layers (effect.gd sorts those the same way).
                mat.render_priority = clampi(4 * int(track.order) + 2, -128, 127)
                mat.set_shader_parameter("fire", track.fire)
                mat.set_shader_parameter("burst", track.burst)
                mat.set_shader_parameter("fog_bank", track.fogBank)
                mat.set_shader_parameter("band", track.band)
                mat.set_shader_parameter("tint", Vector3(track.tint[0], track.tint[1], track.tint[2]))
                mat.set_shader_parameter("smoke_shade", Vector3(track.smoke[0], track.smoke[1], track.smoke[2]))
                mat.set_shader_parameter("noise_grid", _lattice())
                mat.set_shader_parameter("variation", fposmod(b * 0.618034, 1.0))
                var mesh := MeshInstance3D.new()
                mesh.name = "%s_%d_%d" % [track.id, g, b]
                mesh.mesh = box
                mesh.material_override = mat
                mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
                mesh.visible = false
                add_child(mesh)
                group.append(mesh)
            nodes.append(group)
        # Layer placement (core_daemon/vfx_design.py PLACE) in design radii; the node is scaled.
        var place := Transform3D.IDENTITY
        if track.has("place"):
            var p: Array = track.place
            place = Transform3D(Basis(Quaternion(p[0], p[1], p[2], p[3])), Vector3(0.0, p[4], 0.0))
        _layers.append({"track": track, "frames": frames, "nodes": nodes, "place": place})

func _notification(what):
    if what == NOTIFICATION_PREDELETE:
        for key in _held:
            _users[key] -= 1
            if _users[key] <= 0:
                _users.erase(key)
                _fields.erase(key)

# The PNG row holds X within Z, so each row is one X x Z slice of constant Y.
# Frames stack vertically. Decoded once per image and shared by all instances.
func _frames(image: Image, grid: Array, count: int) -> Array:
    var key := image.get_instance_id()
    if not _fields.has(key):
        var source := image
        if source.get_format() != Image.FORMAT_RGB8:
            source = image.duplicate()
            source.convert(Image.FORMAT_RGB8)
        var width: int = grid[0]
        var height: int = grid[1]
        var depth: int = grid[2]
        if source.get_width() != width * depth or source.get_height() != count * height:
            push_error("Invalid volume grid")
        var data := source.get_data()
        var size := width * depth * 3
        var frames := []
        for f in count:
            var slices: Array[Image] = []
            for y in height:
                var start := (f * height + y) * size
                slices.append(Image.create_from_data(width, depth, false, Image.FORMAT_RGB8, data.slice(start, start + size)))
            var texture := ImageTexture3D.new()
            texture.create(Image.FORMAT_RGB8, width, depth, height, false, slices)
            frames.append(texture)
        _fields[key] = frames
        _users[key] = 0
    _users[key] += 1
    _held.append(key)
    return _fields[key]

# Same tileable lattice and generator as the workshop.
static func _lattice() -> ImageTexture3D:
    if _noise == null:
        var data := PackedByteArray()
        data.resize(32 * 32 * 32 * 4)
        var state := 7197
        for i in data.size():
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            data[i] = state >> 24
        var slices: Array[Image] = []
        for r in 32:
            slices.append(Image.create_from_data(32, 32, false, Image.FORMAT_RGBA8, data.slice(r * 4096, (r + 1) * 4096)))
        _noise = ImageTexture3D.new()
        _noise.create(Image.FORMAT_RGBA8, 32, 32, 32, false, slices)
    return _noise

func _key(delta: float) -> DirectionalLight3D:
    if is_instance_valid(key_light):
        return key_light
    _search -= delta
    if _search <= 0.0 or not is_instance_valid(_light) or not _light.is_visible_in_tree():
        _search = 1.0
        _light = null
        for node in get_tree().root.find_children("*", "DirectionalLight3D", true, false):
            var light := node as DirectionalLight3D
            if light.is_visible_in_tree() and (_light == null or light.light_energy > _light.light_energy):
                _light = light
    return _light

func _process(delta):
    var fx := get_parent()
    if fx == null or not ("frame" in fx):
        return
    var stopped: bool = fx.is_stopped() if fx.has_method("is_stopped") else false
    if stopped:
        for layer in _layers:
            for group in layer.nodes:
                for mesh in group:
                    mesh.visible = false
        return
    var cancel_alpha: float = fx.get_cancel_alpha() if fx.has_method("get_cancel_alpha") else 1.0
    var light := _key(delta)
    var key_world := Vector3(-0.54, 1.0, 0.68)
    var key_color := Vector3.ONE
    if light:
        key_world = light.global_transform.basis.z.normalized()
        var c := light.light_color.srgb_to_linear() * light.light_energy
        key_color = Vector3(c.r, c.g, c.b)
    var tint: Color = fx.tint
    var linear := tint.srgb_to_linear()
    var output := Vector4(linear.r, linear.g, linear.b, tint.a * fx.intensity * cancel_alpha)
    scale = Vector3.ONE * fx.radius
    var last: int = TRACKS.frames
    var t := clampf(fx.frame, 0.0, last)
    var k := mini(int(t), last)
    var next := mini(k + 1, last)
    var a := t - k
    for layer in _layers:
        var track: Dictionary = layer.track
        var s: Array = track.samples
        var span: int = 6 + 7 * track.boxes
        var stride: int = track.groups * span
        var count: int = layer.frames.size()
        for g in track.groups:
            var o0: int = k * stride + g * span
            var o1: int = next * stride + g * span
            var strength := lerpf(s[o0 + 1], s[o1 + 1], a)
            var frame := lerpf(s[o0], s[o1], a)
            if not track.burst:
                frame = fposmod(frame, count)
            var lo := mini(int(frame), count - 1)
            var hi := mini(lo + 1, count - 1) if track.burst else (lo + 1) % count
            var steps: float = s[o0 + 3] if s[o0 + 3] > 0 else s[o1 + 3]
            for b in track.boxes:
                var mesh: MeshInstance3D = layer.nodes[g][b]
                var p0: int = o0 + 6 + 7 * b
                var p1: int = o1 + 6 + 7 * b
                var size := Vector3(lerpf(s[p0 + 4], s[p1 + 4], a), lerpf(s[p0 + 5], s[p1 + 5], a), lerpf(s[p0 + 6], s[p1 + 6], a))
                mesh.visible = strength > 0.0 and output.w > 0.0 and minf(size.x, minf(size.y, size.z)) > 0.00001
                if not mesh.visible:
                    continue
                var position := Vector3(lerpf(s[p0], s[p1], a), lerpf(s[p0 + 1], s[p1 + 1], a), lerpf(s[p0 + 2], s[p1 + 2], a))
                mesh.transform = layer.place * Transform3D(Basis(Vector3.UP, lerpf(s[p0 + 3], s[p1 + 3], a)).scaled_local(size), position)
                var mat: ShaderMaterial = mesh.material_override
                mat.set_shader_parameter("first", layer.frames[lo])
                mat.set_shader_parameter("second", layer.frames[hi])
                mat.set_shader_parameter("fraction", frame - lo)
                mat.set_shader_parameter("time", frame / count)
                mat.set_shader_parameter("strength", strength)
                mat.set_shader_parameter("amount", lerpf(s[o0 + 2], s[o1 + 2], a))
                mat.set_shader_parameter("steps", steps * quality)
                mat.set_shader_parameter("ignition", lerpf(s[o0 + 4], s[o1 + 4], a))
                mat.set_shader_parameter("smoke_cover", lerpf(s[o0 + 5], s[o1 + 5], a))
                mat.set_shader_parameter("key_world", key_world)
                mat.set_shader_parameter("key_color", key_color)
                mat.set_shader_parameter("output_tint", output)
                mat.set_shader_parameter("depth_clip", depth_clip)
