extends Node3D
## Indexed, camera-independent vertex animation sampled at 30 Hz.
## The source graph, atlas and shader travel with the effect.

const QUALITY_LOW := 0
const QUALITY_MEDIUM := 1
const QUALITY_HIGH := 2

@export var auto_play := true:
    set(value):
        auto_play = value
        if autoplay != value:
            autoplay = value
@export var autoplay := true:
    set(value):
        autoplay = value
        if auto_play != value:
            auto_play = value
@export var speed := 1.0
@export var tint := Color.WHITE:
    set(value):
        tint = value
        if not _parts.is_empty() and not _stopped:
            _apply_frame(int(floor(frame)))
@export var intensity := __INTENSITY__:
    set(value):
        intensity = maxf(0.0, value)
        if not _parts.is_empty() and not _stopped:
            _apply_frame(int(floor(frame)))
@export var duration := 0.0
@export var radius := __RADIUS__
@export_range(0.0, 5.0, 0.01) var cancel_fade_duration := 0.15
@export_enum("Low:0", "Medium:1", "High:2") var quality := QUALITY_HIGH

const DATA := __DATA__
const TRACKS := [__TRACKS__]
const SHADERS := [__SHADERS__]
const ATLAS := preload("atlas.png")

var frame := 0.0
var playing := false
var _section: ImageTexture
var _parts: Array[MeshInstance3D] = []
var _clock := 0.0
var _playing := false
var _stopped := false
var _cancelling := false
var _cancel_elapsed := 0.0
var _cancel_alpha := 1.0
var _cancel_cutoff := -1.0
var _manual_hit := false
var _manual_hit_frame := -1.0
var _seed_override := -1
var _default_intensity := float(__INTENSITY__)
var _default_radius := float(__RADIUS__)

func _ready() -> void:
    _default_intensity = intensity
    _default_radius = radius
    if DATA.thickness != "":
        var field := Marshalls.base64_to_raw(DATA.thickness)
        if field.size() != 128*128:
            push_error("Invalid effect thickness field")
            return
        var section_map := Image.create_from_data(128,128,false,Image.FORMAT_R8,field)
        _section = ImageTexture.create_from_image(section_map)
    for i in range(TRACKS.size()):
        var spec: Dictionary = DATA.layers[i]
        var bytes: PackedByteArray = TRACKS[i].get_meta("stream")
        _build_part(spec, bytes, SHADERS[i])
    if auto_play and autoplay:
        trigger()
    else:
        seek_frame(0)

func _texture(layer: Dictionary, buffer: PackedByteArray) -> ImageTexture:
    var image := Image.create_from_data(int(layer.w), int(layer.h), false, Image.FORMAT_RGBAH, buffer)
    return ImageTexture.create_from_image(image)

func _build_part(layer: Dictionary, bytes: PackedByteArray, shader: Shader) -> void:
    var count := int(layer.vertices)
    var uv_end := count * 8
    var idx_end := uv_end + 4*int(layer.indices)
    var tex_end := idx_end + 8*int(layer.w)*int(layer.h)
    var base := PackedVector3Array()
    base.resize(count)
    var coords := PackedVector2Array()
    coords.resize(count)
    for i in range(count):
        coords[i] = Vector2(bytes.decode_float(i*8), bytes.decode_float(i*8+4))
    var indices := bytes.slice(uv_end,idx_end).to_int32_array()
    # The studio uses counterclockwise winding. Godot uses clockwise.
    for j in range(0, indices.size(), 3):
        var temp := indices[j]
        indices[j] = indices[j+2]
        indices[j+2] = temp
    var arrays := []
    arrays.resize(Mesh.ARRAY_MAX)
    arrays[Mesh.ARRAY_VERTEX] = base
    arrays[Mesh.ARRAY_TEX_UV] = coords
    arrays[Mesh.ARRAY_INDEX] = indices
    var surface := ArrayMesh.new()
    surface.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
    var mat := ShaderMaterial.new()
    mat.shader = shader
    mat.render_priority = int(layer.order)
    mat.set_shader_parameter("atlas", ATLAS)
    mat.set_shader_parameter("hasThickness", 1.0 if _section != null else 0.0)
    if _section != null:
        mat.set_shader_parameter("thicknessMap", _section)
    mat.set_shader_parameter("positions", _texture(layer, bytes.slice(idx_end,tex_end)))
    mat.set_shader_parameter("states", _texture(layer, bytes.slice(tex_end)))
    mat.set_shader_parameter("row_count", int(layer.rows))
    mat.set_shader_parameter("mode", int(layer.mode))
    mat.set_shader_parameter("rig", int(layer.rig))
    mat.set_shader_parameter("drawIn", float(layer.drawIn))
    mat.set_shader_parameter("shaped", float(layer.shaped))
    mat.set_shader_parameter("anisotropy", float(DATA.elongation))
    mat.set_shader_parameter("groundAxis", Vector2(cos(DATA.angle),sin(DATA.angle)))
    for field in ["leadAccent","echoAccent","accentColor","gesture","glaze","stageLight","bodyProfile","elasticPose","pulseCurve","pulseTarget","pulseAction","impulseA","impulseB","clockA","clockB"]:
        var cue: Array = layer[field]
        mat.set_shader_parameter(field, Vector4(cue[0], cue[1], cue[2], cue[3]))
    mat.set_shader_parameter("hue", Vector3(layer.hue[0],layer.hue[1],layer.hue[2]))
    mat.set_shader_parameter("luminous", float(layer.luminous))
    mat.set_shader_parameter("ember", Vector3(DATA.ember[0],DATA.ember[1],DATA.ember[2]))
    mat.set_shader_parameter("looped", float(DATA.looped))
    mat.set_shader_parameter("output_tint", Vector4(1.0, 1.0, 1.0, 1.0))
    mat.set_shader_parameter("marchSteps", 40.0)
    var part := MeshInstance3D.new()
    part.mesh = surface
    part.name = String(layer.id)
    part.custom_aabb = AABB(Vector3(-24,-24,-24),Vector3(48,48,48))
    part.material_override = mat
    part.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    add_child(part)
    _parts.append(part)

func _march_steps() -> float:
    if quality <= QUALITY_LOW:
        return 14.0
    if quality == QUALITY_MEDIUM:
        return 24.0
    return 40.0

func _parse_quality(level: Variant) -> int:
    if level is String:
        var s := String(level).strip_edges().to_lower()
        if s == "low":
            return QUALITY_LOW
        if s == "medium":
            return QUALITY_MEDIUM
        if s == "high":
            return QUALITY_HIGH
        push_error("AssetStudio Surface.set_quality: unknown quality tier '%s'; expected 'low', 'medium', or 'high'. Keeping current quality %d." % [level, quality])
        return quality
    return clampi(int(level), QUALITY_LOW, QUALITY_HIGH)

func play(seed_override: int = -1, target: Variant = null, normal: Vector3 = Vector3.UP) -> void:
    _seed_override = seed_override
    if target is Vector3:
        if is_inside_tree():
            global_position = target
        else:
            position = target
        if normal.length_squared() > 0.0001 and not normal.normalized().is_equal_approx(Vector3.UP):
            basis = Basis(Quaternion(Vector3.UP, normal.normalized()))
    trigger()

func trigger() -> void:
    _stopped = false
    _cancelling = false
    _cancel_elapsed = 0.0
    _cancel_alpha = 1.0
    _cancel_cutoff = -1.0
    _manual_hit = false
    _manual_hit_frame = -1.0
    _clock = 0.0
    frame = 0.0
    _playing = true
    playing = true
    seek_frame(0)

func trigger_hit(point: Vector3 = Vector3.ZERO, normal: Vector3 = Vector3.UP, has_point: bool = false) -> void:
    if _cancelling or _stopped:
        return
    if has_point:
        if is_inside_tree():
            global_position = point
        else:
            position = point
        if normal.length_squared() > 0.0001 and not normal.normalized().is_equal_approx(Vector3.UP):
            basis = Basis(Quaternion(Vector3.UP, normal.normalized()))
    if int(DATA.event) >= 0 and frame < float(DATA.event):
        frame = float(DATA.event)
        var fps: float = float(DATA.frames) / duration if duration > 0.0 else 30.0
        _clock = frame / maxf(fps, 0.0001)
    _manual_hit = true
    _manual_hit_frame = frame
    _apply_frame(int(floor(frame)))

func cancel(immediate: bool = false) -> void:
    if immediate or cancel_fade_duration <= 0.0:
        stop()
        return
    if _stopped:
        return
    if not _cancelling:
        _cancelling = true
        _cancel_elapsed = 0.0
        _cancel_alpha = 1.0
        _cancel_cutoff = frame
    _apply_frame(int(floor(frame)))

func stop() -> void:
    _playing = false
    playing = false
    _stopped = true
    _cancelling = false
    _cancel_alpha = 0.0
    for part in _parts:
        part.visible = false

func set_quality(level: Variant) -> void:
    quality = _parse_quality(level)
    if not _stopped and not _parts.is_empty():
        _apply_frame(int(floor(frame)))

func reset_for_pool() -> void:
    stop()
    frame = 0.0
    _clock = 0.0
    _cancel_elapsed = 0.0
    _cancel_alpha = 1.0
    _cancel_cutoff = -1.0
    _manual_hit = false
    _manual_hit_frame = -1.0
    _seed_override = -1
    tint = Color.WHITE
    intensity = _default_intensity
    speed = 1.0
    duration = 0.0
    radius = _default_radius
    quality = QUALITY_HIGH

func _bone_socket(skeleton: Skeleton3D, bone: String) -> BoneAttachment3D:
    for child in skeleton.get_children():
        if child is BoneAttachment3D and child.has_meta("_assetstudio_socket") and child.bone_name == bone:
            return child
    var attachment := BoneAttachment3D.new()
    attachment.set_meta("_assetstudio_socket", true)
    skeleton.add_child(attachment)
    attachment.bone_name = bone
    return attachment

func attach_to(target: Node3D, socket: Variant = "") -> bool:
    if not is_instance_valid(target) or target == self or is_ancestor_of(target):
        return false
    var socket_str := String(socket) if socket is NodePath else str(socket)
    var mount: Node3D = target
    if not socket_str.is_empty():
        if target is Skeleton3D and target.find_bone(socket_str) >= 0:
            mount = _bone_socket(target, socket_str)
        else:
            mount = target.get_node_or_null(NodePath(socket_str)) as Node3D
        if mount == null or mount == self or is_ancestor_of(mount):
            return false
    if get_parent() == null:
        mount.add_child(self)
    elif get_parent() != mount:
        reparent(mount, false)
    transform = Transform3D.IDENTITY
    return true

func seek_frame(sample_frame: float) -> void:
    _stopped = false
    var total := int(DATA.frames)
    frame = maxf(0.0, sample_frame)
    if DATA.looped > 0 and not _cancelling:
        frame = fposmod(frame, float(total))
    elif frame >= float(total):
        frame = float(total)
        _playing = false
        playing = false
    _apply_frame(int(floor(frame)))

func _apply_frame(sample_idx: int) -> void:
    var total: int = int(DATA.frames)
    var f: int = posmod(sample_idx, total) if (DATA.looped > 0 and not _cancelling) else sample_idx
    var burst := 0.0
    if int(DATA.event) >= 0:
        var offset: int = f - int(DATA.event)
        burst = 1.0 if offset in [0, 1] else 0.19 * exp(-absf(float(offset)) * 0.32)
    if _manual_hit:
        var hit_off: float = float(f) - _manual_hit_frame
        var hit_burst: float = 1.0 if (hit_off >= 0.0 and hit_off <= 1.5) else 0.19 * exp(-absf(hit_off) * 0.32)
        burst = maxf(burst, hit_burst)
    var min_tier := 2
    for spec in DATA.layers:
        min_tier = mini(min_tier, int(spec.get("lodTier", 0)))
    var allowed_tier: int = maxi(min_tier, quality)
    var steps: float = _march_steps()
    var lin := tint.srgb_to_linear()
    var tint_vec := Vector4(lin.r, lin.g, lin.b, clampf(tint.a * _cancel_alpha, 0.0, 1.0))
    for i in range(_parts.size()):
        var layer: Dictionary = DATA.layers[i]
        var part := _parts[i]
        var locked_out: bool = _cancelling and float(layer.start) > _cancel_cutoff
        var tier: int = int(layer.get("lodTier", 0))
        part.visible = (not _stopped) and (not locked_out) and tint_vec.w > 0.0 and tier <= allowed_tier and f >= int(layer.start) and f <= int(layer.end)
        if not part.visible:
            continue
        part.scale = Vector3.ONE * maxf(0.01, radius)
        var mat := part.material_override as ShaderMaterial
        mat.set_shader_parameter("sample_id", f - int(layer.start))
        mat.set_shader_parameter("life", maxf(0.0, intensity))
        mat.set_shader_parameter("phase", float(f) / float(total))
        mat.set_shader_parameter("time", float(f) / 30.0)
        mat.set_shader_parameter("burst", burst)
        mat.set_shader_parameter("output_tint", tint_vec)
        mat.set_shader_parameter("marchSteps", steps)

func _process(delta: float) -> void:
    if _cancelling:
        _cancel_elapsed += delta
        _cancel_alpha = clampf(1.0 - _cancel_elapsed / cancel_fade_duration, 0.0, 1.0) if cancel_fade_duration > 0.0 else 0.0
        if _cancel_alpha <= 0.0:
            stop()
            return
    if not _playing:
        if _cancelling:
            _apply_frame(int(floor(frame)))
        return
    var fps: float = float(DATA.frames) / duration if duration > 0.0 else 30.0
    _clock += delta * maxf(0.0, speed)
    var next_f := _clock * fps
    seek_frame(next_f)
    if (DATA.looped == 0 or _cancelling) and int(floor(next_f)) >= int(DATA.frames):
        _playing = false
        playing = false
