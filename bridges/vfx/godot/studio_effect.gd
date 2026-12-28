@tool
class_name StudioEffect
extends Node3D
## Replays an AssetStudio effect. Nothing is simulated here: every frame is read from the compiled tables.
##
## An effect is a row of phases. A phase that plays once goes on by itself; one that loops, such as a flight, waits
## for `advance()` or `trigger_hit()`.

signal phase_started(phase: StringName)
signal marker_reached(marker: StringName)
signal finished

enum Quality { LOW, MEDIUM, HIGH }
const HISTORY := 128
const FIELDS := {"recorded": 0, "ellipsoid": 1, "column": 2, "slab": 3, "torus": 4}
const COLOR_BY := {"life": 0, "value": 1, "along": 2, "across": 3, "grazing": 4}
const TEXELS := {"instances": 3, "strips": 3, "volume": 7, "light": 2, "shake": 2}
const FAR := AABB(Vector3(-4000, -4000, -4000), Vector3(8000, 8000, 8000))

@export var data: StudioEffectData:
	set(value):
		data = value
		if is_inside_tree():
			_build()
@export var auto_play := true
## Gameplay radius in metres. The whole effect scales with it; 0 keeps the authored size.
@export_range(0.0, 500.0, 0.01, "or_greater") var radius := 0.0:
	set(value):
		radius = value
		_scale()
@export_range(0.0, 5.0, 0.01) var speed := 1.0
@export var tint := Color.WHITE
@export_range(0.0, 5.0, 0.01, "or_greater") var intensity := 1.0
@export var quality := Quality.HIGH:
	set(value):
		quality = value
		_apply_quality()
## Direction toward the light that shades smoke, and its strength. Taken from the scene's main light when empty.
@export var key_light: DirectionalLight3D
## Goes where this node goes. Its own turn and size stay.
@export var stays_at: Node3D
## Seconds since the effect began, below 0 nothing is seen. For an AnimationPlayer that plays it in step with other things:
## while a track moves this, `play()` and what goes on from it are not used.
@export var moment := -1.0:
	set(value):
		moment = value
		_led = true

## Why the effect cannot be shown, empty when it can.
var problem := ""
var _header: Dictionary
var _floats: PackedFloat32Array
var _root: Node3D
var _parts: Array[Dictionary] = []
var _history: ImageTexture
var _history_step := 1.0
var _past: Array = []
# What the history texture holds: a row of places with sizes, a row of turns, and a row for each outside place.
var _places: PackedFloat32Array
var _settled := false
var _sought := 0.0
var _flight := {}
# Phases on stage: {index, clock (frames since it began), left (frames since it was left, -1 while running)}
var _stage: Array[Dictionary] = []
var _playing := false
# `moment` says what is seen, and the one that is seen now.
var _led := false
var _led_to := -1.0
var _fading := -1.0
var _fade_from := 0.15
var _clock := 0.0
# Places the game moves. A source is {"node": weak reference, "bone": index or -1} or {"at": Vector3}.
var _hand := {}
var _sources := {}
var _paths := {}
# One entry for each outside place of the header: {past: [[age, place, way come so far]], step}
var _ways: Array[Dictionary] = []


func _ready() -> void:
	_build()
	if auto_play:
		play()


# ------------------------------------------------------------------------------------------------ what a game calls
func play() -> void:
	_led = false
	_stage.clear()
	_past.clear()
	_fading = -1.0
	if _root != null:
		_root.position = Vector3.ZERO
	for way in _ways:
		way.past.clear()
	_playing = not _header.is_empty() and _all_bound()
	if _playing:
		_enter(0)
	else:
		_show() # takes a preview off the stage


## Leaves the running phase and starts the next one. The way a flight becomes an impact.
func advance() -> void:
	if _stage.is_empty() or not _playing:
		return
	var running: Dictionary = _stage[-1]
	if running.left >= 0.0:
		return
	running.left = 0.0
	if running.index + 1 < _header.phases.size():
		_enter(running.index + 1)


## Moves the effect to where something was hit and goes on with the next phase there. +Y turns along the normal.
func trigger_hit(point: Vector3, normal := Vector3.UP) -> void:
	_hand = {}
	_flight = {}
	global_position = point
	var up := normal.normalized()
	if up.is_normalized() and not up.is_equal_approx(Vector3.UP):
		var side := Vector3.RIGHT if absf(up.x) < 0.9 else Vector3.FORWARD
		var z := side.cross(up).normalized()
		global_basis = Basis(up.cross(z), up, z)
	advance()


## Sends the effect to a point during its travelling phase and hits there. It flies at the authored speed unless
## `metres_per_second` says otherwise; a travelling phase that plays once arrives when it ends. To chase something that
## moves, call it again with the new point.
func fly_to(point: Vector3, normal := Vector3.UP, metres_per_second := 0.0) -> bool:
	for phase in _header.get("phases", []):
		if _vector(phase.travel) != Vector3.ZERO:
			_flight = {"point": point, "normal": normal, "speed": metres_per_second}
			return true
	push_error("StudioEffect: this effect has no phase that travels")
	return false


## Follows a node, or a bone of a skeleton, until the effect is moved, stopped or attached elsewhere.
func attach_to(target: Node3D, bone := &"") -> bool:
	if target == null:
		_hand = {}
		return true
	var source := _source(target, bone)
	if source.is_empty():
		return false
	_hand = source
	_follow()
	return true


## The places outside the effect that it needs before it can play, such as the two ends of a line.
func get_points() -> PackedStringArray:
	var names := PackedStringArray()
	if data != null and data.prepare() == "":
		for point in data.header.points:
			names.append(point.name)
	return names


## Lets such a place follow a node, or a bone of a skeleton. The inspector offers the same for nodes.
func bind_point(point: StringName, target: Node3D, bone := &"") -> bool:
	if not _knows(point):
		return false
	if target == null:
		_sources.erase(String(point))
		return true
	var source := _source(target, bone)
	if source.is_empty():
		return false
	_sources[String(point)] = source
	return true


## Puts such a place somewhere. Call it every frame for one that moves.
func set_point(point: StringName, at: Vector3) -> bool:
	if not _knows(point):
		return false
	_sources[String(point)] = {"at": at}
	return true


## Fades out what is on stage.
func cancel(fade_seconds := 0.15) -> void:
	_fade_from = maxf(fade_seconds, 0.001)
	_fading = _fade_from


func stop() -> void:
	_playing = false
	_stage.clear()
	_show()


func is_playing() -> bool:
	return _playing


## Ready to be used again by a pool: nothing on stage, nothing remembered.
func reset_for_pool() -> void:
	stop()
	_past.clear()
	_hand = {}
	_sources = {}
	_flight = {}
	_fading = -1.0
	transform = Transform3D.IDENTITY
	_scale()


## Camera offset in metres (x, y, z) and tilt in degrees (w) for a camera at `eye`. The game decides whether to use it.
func camera_shake(eye: Vector3) -> Vector4:
	var out := Vector4.ZERO
	for state in _stage:
		for draw in _header.phases[state.index].draws:
			if draw.type != "shake":
				continue
			var at := _moment(draw, state)
			if at.is_empty():
				continue
			var v := _row(draw, at, 0)
			var place := _root.global_transform * Vector3(v[4], v[5], v[6])
			var felt := pow(maxf(0.0, 1.0 - place.distance_to(eye) / v[7]), 2.0)
			out += Vector4(v[0], v[1], v[2], v[3]) * felt
	return out * _strength()


## Shows one frame of the preview, where every looping phase runs its number of repeats. For timelines, tools and
## pictures. Called frame after frame it remembers where the effect was, like playing does.
func seek(frame: float) -> void:
	_playing = false
	_stage.clear()
	var start := 0.0
	for i in _header.phases.size():
		var phase: Dictionary = _header.phases[i]
		var lasts: float = phase.frames * phase.repeats
		var at := frame - start
		start += lasts
		if at < 0.0:
			break
		if at < lasts or (i == _header.phases.size() - 1 and phase.loop):
			_stage.append({"index": i, "clock": at, "left": -1.0})
		elif at - lasts <= phase.tail:
			_stage.append({"index": i, "clock": at, "left": at - lasts})
	_root.position = _travelled(frame)
	var passed := (frame - _sought) / float(_header.fps)
	_sought = frame
	if _past.is_empty() or passed < 0.0 or passed > 0.25:
		# A jump: it stood here all the time, apart from what the design travels.
		_past.clear()
		_settled = false
		var basis_now := _root.global_basis
		for i in HISTORY:
			var age := i * _history_step
			_past.append([age, global_transform * _travelled(frame - age * float(_header.fps)),
				basis_now.get_rotation_quaternion(), basis_now.get_scale().x, basis_now])
		for way in _ways:
			way.past.clear()
		passed = 0.0
	_remember(passed, frame)
	_show()


func preview_frames() -> int:
	return int(_header.get("total", 0))


# ------------------------------------------------------------------------------------------------ running
func _enter(index: int) -> void:
	_stage.append({"index": index, "clock": 0.0, "left": -1.0})
	phase_started.emit(StringName(_header.phases[index].id))


# Where the preview is at a frame: phases that travel arrive at the origin when the last phase begins.
func _travelled(frame: float) -> Vector3:
	var out := Vector3.ZERO
	var start := 0.0
	for phase in _header.phases:
		var lasts: float = phase.frames * phase.repeats
		out -= _vector(phase.travel) * clampf(start + lasts - frame, 0.0, lasts) / float(_header.fps)
		start += lasts
	return out * _root.scale.x


func _vector(v: Array) -> Vector3:
	return Vector3(v[0], v[1], v[2])


func _fly(delta: float) -> void:
	if _flight.is_empty() or _stage.is_empty() or _stage[-1].left >= 0.0:
		return
	var phase: Dictionary = _header.phases[_stage[-1].index]
	var travel := _vector(phase.travel)
	if travel == Vector3.ZERO:
		return
	var way: Vector3 = _flight.point - global_position
	var pace: float = _flight.speed if _flight.speed > 0.0 else travel.length() * _root.scale.x
	if not phase.loop:
		pace = way.length() / maxf((phase.frames - _stage[-1].clock) / float(_header.fps), delta)
	if way.length() <= pace * delta * speed:
		trigger_hit(_flight.point, _flight.normal)
		return
	var ahead := way.normalized()
	global_basis = Basis(Quaternion(travel.normalized(), ahead))
	global_position += ahead * pace * delta * speed


func _process(delta: float) -> void:
	if _led:
		_lead()
		return
	if not _playing:
		return
	_follow()
	_fly(delta)
	_remember(delta * speed)
	var step: float = delta * speed * float(_header.fps)
	for state in _stage.duplicate():
		var phase: Dictionary = _header.phases[state.index]
		var before: float = state.clock
		state.clock += step
		if state.left >= 0.0:
			state.left += step
			if state.left > phase.tail:
				_stage.erase(state)
			continue
		for name in _header.markers:
			var marker: Dictionary = _header.markers[name]
			if marker.phase == phase.id and _passed(before, state.clock, marker.frame, phase):
				marker_reached.emit(StringName(name))
		if not phase.loop and state.clock >= phase.frames:
			state.left = state.clock - phase.frames
			if state.index + 1 < _header.phases.size():
				_enter(state.index + 1)
				_stage[-1].clock = state.left
	if _fading >= 0.0:
		_fading -= delta
		if _fading < 0.0:
			_stage.clear()
	if _stage.is_empty():
		_playing = false
		_show()
		finished.emit()
		return
	_show()


func _passed(before: float, now: float, frame: float, phase: Dictionary) -> bool:
	if not phase.loop:
		return before <= frame and now > frame
	var span: float = phase.frames
	return floorf((before - frame) / span) < floorf((now - frame) / span) or (before == 0.0 and frame == 0.0)


# Shows the moment that is asked for, where the effect is now.
func _lead() -> void:
	_follow()
	if _header.is_empty() or (_stage.is_empty() and moment == _led_to):
		return
	_led_to = moment
	if moment < 0.0:
		stop()
	else:
		seek(moment * float(_header.fps))


func _follow() -> void:
	if is_instance_valid(stays_at) and stays_at.is_inside_tree():
		global_position = stays_at.global_position
	if not _hand.is_empty() and _is_there(_hand):
		global_transform = _where(_hand).orthonormalized()


func _knows(point: StringName) -> bool:
	if String(point) in get_points():
		return true
	push_error("StudioEffect: this effect has no place '%s', it has %s" % [point, ", ".join(get_points())])
	return false


func _source(target: Node3D, bone: StringName) -> Dictionary:
	var index := -1
	if bone != &"":
		var skeleton := target as Skeleton3D
		index = skeleton.find_bone(bone) if skeleton != null else -1
		if index < 0:
			push_error("StudioEffect: no bone '%s' in %s" % [bone, target.name])
			return {}
	return {"node": weakref(target), "bone": index}


# False once the node is gone: what followed it stays where it was last.
func _is_there(source: Dictionary) -> bool:
	return source.has("at") or (source.node.get_ref() != null and source.node.get_ref().is_inside_tree())


func _where(source: Dictionary) -> Transform3D:
	if source.has("at"):
		return Transform3D(Basis.IDENTITY, source.at)
	var node: Node3D = source.node.get_ref()
	return node.global_transform if source.bone < 0 else node.global_transform * (node as Skeleton3D).get_bone_global_pose(source.bone)


# What moves an outside place, or nothing. A node chosen in the inspector counts until the game binds another one.
func _bound(point: String) -> Dictionary:
	if not _sources.has(point) and _paths.has(point):
		var node := get_node_or_null(_paths[point]) as Node3D
		if node != null:
			_sources[point] = {"node": weakref(node), "bone": -1}
	return _sources.get(point, {})


func _all_bound() -> bool:
	problem = ""
	for point in get_points():
		if _bound(point).is_empty():
			problem = "nothing is bound to the place '%s'. Choose a node in the inspector, or call bind_point() or set_point() before play()" % point
			push_error("StudioEffect: %s" % problem)
			return false
	return true


func _get_property_list() -> Array[Dictionary]:
	var list: Array[Dictionary] = []
	for point in get_points():
		list.append({"name": "points/" + point, "type": TYPE_NODE_PATH, "hint": PROPERTY_HINT_NODE_PATH_VALID_TYPES, "hint_string": "Node3D"})
	return list


func _get(property: StringName) -> Variant:
	var key := String(property)
	return _paths.get(key.trim_prefix("points/"), NodePath()) if key.begins_with("points/") else null


func _set(property: StringName, value: Variant) -> bool:
	var key := String(property)
	if not key.begins_with("points/"):
		return false
	_paths[key.trim_prefix("points/")] = value
	_sources.erase(key.trim_prefix("points/"))
	return true


# Remembers where the effect and the outside places were, so that what is left behind stays there. `frame` is the frame
# of the preview, or -1 while playing.
func _remember(seconds: float, frame := -1.0) -> void:
	if _root == null:
		return
	var now := _root.global_transform
	for entry in _past:
		entry[0] += seconds
	var span := _history_step * (HISTORY - 1)
	var still: bool = not _past.is_empty() and _past[0][1] == now.origin and _past[0][4] == now.basis
	if still and _past.size() > 1 and _past[1][1] == now.origin and _past[1][4] == now.basis:
		# Standing still needs only the first and the last moment of it.
		_past[0][0] = 0.0
	else:
		_past.push_front([0.0, now.origin, now.basis.get_rotation_quaternion(), now.basis.get_scale().x, now.basis])
	while _past.size() > 2 and _past[-2][0] > span:
		_past.pop_back()
	var settled: bool = still and _ways.is_empty() and (_past.size() == 1 or _past[1][0] >= span)
	if settled and _settled:
		return
	_settled = settled
	_places.resize(HISTORY * (2 + _ways.size()) * 4)
	var k := 0
	for i in HISTORY:
		var age := i * _history_step
		while k + 1 < _past.size() and _past[k + 1][0] < age:
			k += 1
		var a: Array = _past[k]
		var b: Array = _past[mini(k + 1, _past.size() - 1)]
		var f := 0.0 if b[0] <= a[0] else clampf((age - a[0]) / (b[0] - a[0]), 0.0, 1.0)
		var at: Vector3 = a[1].lerp(b[1], f)
		var turn: Quaternion = a[2].slerp(b[2], f)
		_put(i, Vector4(at.x, at.y, at.z, lerpf(a[3], b[3], f)))
		_put(HISTORY + i, Vector4(turn.x, turn.y, turn.z, turn.w))
	for w in _ways.size():
		var source := _bound(_header.points[w].name)
		if frame >= 0.0 and source.is_empty():
			for i in HISTORY:
				_put(HISTORY * (2 + w) + i, _previewed(w, frame - i * _ways[w].step * float(_header.fps)))
		else:
			_track(_ways[w], source, seconds)
			for i in HISTORY:
				_put(HISTORY * (2 + w) + i, _back(_ways[w].past, i * _ways[w].step))
	_history.update(Image.create_from_data(HISTORY, 2 + _ways.size(), false, Image.FORMAT_RGBAF, _places.to_byte_array()))


func _put(i: int, v: Vector4) -> void:
	for k in 4:
		_places[i * 4 + k] = v[k]


# Adds where an outside place is now to the way it has come.
func _track(way: Dictionary, source: Dictionary, seconds: float) -> void:
	var past: Array = way.past
	for entry in past:
		entry[0] += seconds
	var at: Vector3 = _where(source).origin if not source.is_empty() and _is_there(source) else (past[0][1] if not past.is_empty() else global_position)
	if past.size() > 1 and past[0][1] == at and past[1][1] == at:
		past[0][0] = 0.0
	else:
		past.push_front([0.0, at, past[0][2] + past[0][1].distance_to(at) if not past.is_empty() else 0.0])
	while past.size() > 3 and past[-3][0] > way.step * (HISTORY - 1):
		past.pop_back()


# Where an outside place was some seconds ago, and the way it had come by then.
func _back(past: Array, age: float) -> Vector4:
	var k := 0
	while k + 1 < past.size() and past[k + 1][0] < age:
		k += 1
	var b: Array = past[k]
	var c: Array = past[mini(k + 1, past.size() - 1)]
	var a: Array = past[maxi(k - 1, 0)]
	var d: Array = past[mini(k + 2, past.size() - 1)]
	var gap: float = c[0] - b[0]
	var f := clampf((age - b[0]) / gap, 0.0, 1.0) if gap > 0.0 else 0.0
	var at := _smoothly(a[1], b[1], c[1], d[1], b[0] - a[0], gap, d[0] - c[0], f)
	return Vector4(at.x, at.y, at.z, lerpf(b[2], c[2], f))


# Where an outside place is in the preview. See pointAt in src/vfx/effect.ts.
func _previewed(index: int, frame: float) -> Vector4:
	var point: Dictionary = _header.points[index]
	var last_phase: Dictionary = _header.phases[-1]
	var last := int(point.frames) - 1
	var i := int(floorf(frame))
	var rows: Array[Vector4] = []
	for n in range(i - 1, i + 3):
		var turns := ceili(float(n - last) / last_phase.frames) if last_phase.loop and n > last else 0
		var row := _place(point, clampi(n - turns * int(last_phase.frames), 0, last))
		if turns > 0:
			row.w += turns * (_place(point, last).w - _place(point, last - int(last_phase.frames)).w)
		rows.append(row)
	var f := frame - i
	var at := _smoothly(_xyz(rows[0]), _xyz(rows[1]), _xyz(rows[2]), _xyz(rows[3]), 1.0, 1.0, 1.0, f)
	# The way of the preview itself, which moves the layers, does not carry an outside place along.
	var home := Transform3D(_root.global_basis, global_position)
	at = home * at
	return Vector4(at.x, at.y, at.z, lerpf(rows[1].w, rows[2].w, f) * home.basis.x.length())


func _place(point: Dictionary, frame: int) -> Vector4:
	var o := (int(point.rows) + frame) * 4
	return Vector4(_floats[o], _floats[o + 1], _floats[o + 2], _floats[o + 3])


func _xyz(v: Vector4) -> Vector3:
	return Vector3(v.x, v.y, v.z)


# Between b and c on a smooth line through four places, with the seconds from one to the next. See smoothly in
# src/vfx/effect.ts.
func _smoothly(a: Vector3, b: Vector3, c: Vector3, d: Vector3, ab: float, bc: float, cd: float, f: float) -> Vector3:
	var p0 := a.distance_to(b) / ab if ab > 0.0 else 0.0
	var p1 := b.distance_to(c) / bc if bc > 0.0 else 0.0
	var p2 := c.distance_to(d) / cd if cd > 0.0 else 0.0
	var m := _bend(a, c, ab + bc, minf(p0, p1)) * bc
	var n := _bend(b, d, bc + cd, minf(p1, p2)) * bc
	return b.bezier_interpolate(b + m / 3.0, c - n / 3.0, c, f)


# Speed at a place between two others, no faster than three times the slower side.
func _bend(from: Vector3, to: Vector3, seconds: float, slower: float) -> Vector3:
	if seconds <= 0.0 or from == to:
		return Vector3.ZERO
	var way := (to - from) / seconds
	return way.limit_length(3.0 * slower)


func _strength() -> float:
	return intensity * (1.0 if _fading < 0.0 else clampf(_fading / _fade_from, 0.0, 1.0))


# The two rows around a moment of a draw. Empty when it has not begun or is over.
func _moment(draw: Dictionary, state: Dictionary) -> Dictionary:
	var phase: Dictionary = _header.phases[state.index]
	var clock: float = fposmod(state.clock, phase.frames) if phase.loop else state.clock
	var at: float = clock - draw.first
	var rows := int(draw.frames)
	if phase.loop:
		var i := int(at) % rows
		return {"a": i, "b": (i + 1) % rows, "f": at - floorf(at), "seconds": clock / _header.fps}
	if at < 0.0 or at > rows - 1:
		return {}
	var a := int(at)
	return {"a": a, "b": mini(a + 1, rows - 1), "f": at - a, "seconds": clock / _header.fps}


func _row(draw: Dictionary, at: Dictionary, i: int) -> PackedFloat32Array:
	var size: int = TEXELS[draw.type] * 4
	var a: int = (int(draw.rows) + (at.a * int(draw.count) + i) * TEXELS[draw.type]) * 4
	var b: int = (int(draw.rows) + (at.b * int(draw.count) + i) * TEXELS[draw.type]) * 4
	var out := PackedFloat32Array()
	out.resize(size)
	for k in size:
		out[k] = lerpf(_floats[a + k], _floats[b + k], at.f)
	return out


func _show() -> void:
	var power := _strength()
	var key := _key()
	for part in _parts:
		var state := {}
		for s in _stage:
			if s.index == part.phase:
				state = s
		var at := {} if state.is_empty() else _moment(part.draw, state)
		if part.has("lamps"):
			_show_lamps(part, state, at, power)
			continue
		var node: Node3D = part.node
		node.visible = not at.is_empty() and power > 0.0
		if not node.visible:
			continue
		var m: ShaderMaterial = part.material
		for one: ShaderMaterial in [m, part.shadow] if part.has("shadow") else [m]:
			one.set_shader_parameter("frame_a", at.a)
			one.set_shader_parameter("frame_b", at.b)
			one.set_shader_parameter("fraction", at.f)
			one.set_shader_parameter("seconds", at.seconds)
			one.set_shader_parameter("entered", state.clock)
			one.set_shader_parameter("left_since", state.left)
			one.set_shader_parameter("intensity", power)
			one.set_shader_parameter("tint", Vector3(tint.r, tint.g, tint.b))
		if part.draw.type == "volume":
			m.set_shader_parameter("key_direction", key[0])
			m.set_shader_parameter("key_color", key[1])
			m.set_shader_parameter("ambient", key[2])
			if part.has("gas"):
				var row := (int(part.draw.rows) + 3) * 4
				var stride := int(part.draw.count) * TEXELS.volume * 4
				var now := _floats[row + at.a * stride]
				var moment: float = now + maxf(0.0, _floats[row + at.b * stride] - now) * at.f
				var frames: Array = part.gas
				var i := clampi(int(moment), 0, frames.size() - 1)
				m.set_shader_parameter("gas_a", frames[i])
				m.set_shader_parameter("gas_b", frames[mini(i + 1, frames.size() - 1)])
				m.set_shader_parameter("gas_mix", moment - i)


func _show_lamps(part: Dictionary, state: Dictionary, at: Dictionary, power: float) -> void:
	var phase: Dictionary = _header.phases[part.phase]
	if not state.is_empty() and phase.fade > 0:
		power *= clampf(state.clock / phase.fade, 0.0, 1.0)
		if state.left >= 0.0:
			power *= clampf(1.0 - state.left / phase.fade, 0.0, 1.0)
	for i in part.lamps.size():
		var lamp: OmniLight3D = part.lamps[i]
		lamp.visible = false
		if at.is_empty():
			continue
		var v := _row(part.draw, at, i)
		var top := maxf(v[4], maxf(v[5], v[6]))
		if top * power <= 0.0001:
			continue
		lamp.visible = true
		lamp.position = Vector3(v[0], v[1], v[2])
		lamp.omni_range = v[3] * _root.global_basis.get_scale().x
		lamp.light_color = Color(v[4] / top * tint.r, v[5] / top * tint.g, v[6] / top * tint.b).linear_to_srgb()
		# Candela to Godot's unit, where 1 lights a white wall at 1 m to white.
		lamp.light_energy = top * power / PI


# Light that smoke catches from the scene: direction, colour, ambient.
func _key() -> Array:
	var sun := key_light
	if sun == null and is_inside_tree():
		sun = _first_sun(get_tree().root)
	if sun == null or not sun.is_visible_in_tree():
		return [Vector3(-0.5, 1.0, 0.6), Vector3.ZERO, Vector3(0.05, 0.05, 0.06)]
	var c := sun.light_color.srgb_to_linear() * sun.light_energy
	return [sun.global_basis.z, Vector3(c.r, c.g, c.b), Vector3(c.r, c.g, c.b) * 0.15 + Vector3(0.02, 0.02, 0.025)]


var _sun_found: WeakRef
func _first_sun(root: Node) -> DirectionalLight3D:
	if _sun_found != null and _sun_found.get_ref() != null:
		return _sun_found.get_ref()
	for node in root.find_children("*", "DirectionalLight3D", true, false):
		_sun_found = weakref(node)
		return node
	return null


# ------------------------------------------------------------------------------------------------ building
func _scale() -> void:
	if _root != null and not _header.is_empty():
		_root.scale = Vector3.ONE * (radius / float(_header.radius) if radius > 0.0 else 1.0)


func _apply_quality() -> void:
	for part in _parts:
		if part.has("lamps"):
			for lamp in part.lamps:
				lamp.shadow_enabled = part.draw.shadows and quality == Quality.HIGH
			continue
		part.material.set_shader_parameter("step_share", [0.4, 0.7, 1.0][quality])
		# Swarms thin out, single things stay.
		var mesh: MultiMesh = part.node.multimesh
		if not part.draw.body and mesh.instance_count > 16:
			mesh.visible_instance_count = int(mesh.instance_count * [0.4, 0.7, 1.0][quality])


func _build() -> void:
	if _root != null:
		_root.queue_free()
	_root = null
	_parts.clear()
	_stage.clear()
	_header = {}
	problem = "" if data != null else "no effect data"
	if data == null:
		return
	problem = data.prepare()
	if problem != "":
		push_error("StudioEffect: %s" % problem)
		return
	_header = data.header
	_floats = data.floats
	_ways.clear()
	for point in _header.points:
		_ways.append({"past": [], "step": float(point.memory) / (HISTORY - 2)})
	notify_property_list_changed()
	_history = ImageTexture.create_from_image(Image.create_empty(HISTORY, 2 + _ways.size(), false, Image.FORMAT_RGBAF))
	_history_step = float(_header.memory) / (HISTORY - 2)
	_root = Node3D.new()
	_root.name = "Layers"
	add_child(_root, false, Node.INTERNAL_MODE_BACK)
	_scale()
	for p in _header.phases.size():
		for draw in _header.phases[p].draws:
			if draw.type == "light":
				_parts.append(_lamps(draw, p))
			elif draw.type != "shake":
				_parts.append(_part(draw, p))
	_remember(0.0)
	_apply_quality()
	_show()


func _lamps(draw: Dictionary, phase: int) -> Dictionary:
	var lamps: Array[OmniLight3D] = []
	for i in int(draw.count):
		var lamp := OmniLight3D.new()
		lamp.omni_attenuation = 2.0
		lamp.shadow_enabled = draw.shadows
		lamp.visible = false
		_root.add_child(lamp)
		lamps.append(lamp)
	return {"draw": draw, "phase": phase, "lamps": lamps}


func _part(draw: Dictionary, index: int) -> Dictionary:
	var phase: Dictionary = _header.phases[index]
	var material := ShaderMaterial.new()
	var folder: String = get_script().resource_path.get_base_dir()
	var kind := "skin" if draw.type == "volume" and draw.skin > 0.0 else "volume"
	if draw.type != "volume":
		kind = "clear" if draw.look.clear > 0.0 else {"add": "glow", "mix": "glow", "lit": "lit", "refract": "bend"}[draw.look.blend]
	material.shader = load(folder.path_join("effect_%s.gdshader" % kind))
	var set := func(values: Dictionary):
		for name in values:
			material.set_shader_parameter(name, values[name])
	set.call({
		"data": data.table, "history": _history, "history_step": _history_step, "row_base": int(draw.rows), "row_count": int(draw.count),
		"row_texels": TEXELS[draw.type], "fade": float(phase.fade), "body_length": float(draw.length),
		"wraps": draw.body and phase.loop and int(draw.length) == int(phase.frames), "body": draw.body, "attached": draw.attached,
		"left_since": -1.0,
	})
	var part := {"draw": draw, "phase": index, "material": material}
	var mesh: Mesh
	if draw.type == "volume":
		mesh = BoxMesh.new()
		set.call({
			"lattice": data.pictures.lattice, "field": FIELDS[draw.field], "param": draw.param, "skin": draw.skin, "detail": draw.detail,
			"detail_scale": draw.detailScale, "drift": Vector3(draw.drift[0], draw.drift[1], draw.drift[2]),
			"ramp_base": int(draw.ramp), "loop_seconds": phase.frames / float(_header.fps) if phase.loop else 0.0,
		})
		if draw.gas != null:
			part.gas = data.recordings[draw.gas]
	else:
		var look: Dictionary = draw.look
		if look.has("metalRough"):
			var u: Array = look.metalRoughU
			var v: Array = look.metalRoughV
			set.call({
				"metal_rough": data.pictures[look.metalRough],
				"metal_rough_u": Vector4(u[0], u[1], u[2], u[3]),
				"metal_rough_v": Vector4(v[0], v[1], v[2], v[3]),
			})
		if look.has("detailNormal"):
			var u: Array = look.detailNormalU
			var v: Array = look.detailNormalV
			set.call({
				"detail_normal": data.pictures[look.detailNormal],
				"detail_normal_u": Vector4(u[0], u[1], u[2], u[3]),
				"detail_normal_v": Vector4(v[0], v[1], v[2], v[3]),
			})
		if look.has("occlusion"):
			var u: Array = look.occlusionU
			var v: Array = look.occlusionV
			set.call({
				"occlusion": data.pictures[look.occlusion],
				"occlusion_u": Vector4(u[0], u[1], u[2], u[3]),
				"occlusion_v": Vector4(v[0], v[1], v[2], v[3]),
			})
		set.call({
			"mask": data.pictures[look.mask], "noise": data.pictures.get("noise"), "lut_base": int(look.lut),
			"mapping": int(look.get("mapping", 0)),
			"original_color": look.get("rgba", false),
			"color_by": COLOR_BY[look.colorBy], "noise_channel": Vector4(look.noise[0], look.noise[1], look.noise[2], look.noise[3]),
			"noise_scale": Vector2(look.scale[0], look.scale[1]), "noise_flow": Vector2(look.flow[0], look.flow[1]),
			"sheet": Vector3(look.sheet[0], look.sheet[1], look.sheet[2]), "noise_amount": look.amount, "noise_warp": look.warp,
			"edge": look.edge, "rim": look.rim, "roughness": look.roughness, "metallic": look.metallic, "covers": look.blend == "mix",
			"clear": look.clear, "bump": look.bump, "response_channel": int(look.get("response", 0)),
		})
		if draw.type == "strips":
			mesh = _strips(int(draw.strips), int(draw.points))
			set.call({
				"strips": true, "trail": int(draw.rows) < 0, "line_base": int(draw.lines), "line_sets": int(draw.sets),
				"line_strips": int(draw.strips), "line_points": int(draw.points), "line_texels": int(draw.texels), "hold": int(draw.hold),
				"facing": 0 if draw.facing == "flat" else 1, "normal_axis": Vector3(draw.normal[0], draw.normal[1], draw.normal[2]),
				"held": Vector2i(int(draw.held[0]), int(draw.held[1])), "chord": draw.chord, "metres": draw.metres, "tile": draw.tile,
				"held_step": Vector2(_ways[draw.held[0]].step if draw.held[0] >= 0 else 1.0, _ways[draw.held[1]].step if draw.held[1] >= 0 else 1.0),
			})
		else:
			mesh = data.shapes[int(draw.geometry)]
			var shape: Dictionary = _header.geometries[int(draw.geometry)]
			set.call({
				"poses": Vector3i(int(shape.get("poseBase", 0)), int(shape.vertices), int(shape.get("poseCount", 0))),
				"facing": {"none": 0, "camera": 1, "axis": 2}[draw.facing], "relief": draw.get("relief", false) == true,
				"curved": draw.curved,
			})
	# Draw order follows the list of layers; what shows the picture behind it comes first.
	material.render_priority = -128 if kind in ["bend", "clear"] else clampi(int(draw.order), 0, 127)
	var many := MultiMesh.new()
	many.transform_format = MultiMesh.TRANSFORM_3D
	many.use_custom_data = true
	many.mesh = mesh
	many.instance_count = int(draw.count)
	for i in int(draw.count):
		many.set_instance_transform(i, Transform3D.IDENTITY)
		many.set_instance_custom_data(i, Color(i, 0, 0, 0))
	var node := MultiMeshInstance3D.new()
	node.name = String(draw.layer)
	node.multimesh = many
	node.material_override = material
	node.custom_aabb = FAR
	# Godot takes no shadow from a material that reads the picture behind it, and that of a ribbon stands elsewhere: a node of
	# its own throws these.
	var apart: bool = kind == "clear" or (kind == "lit" and draw.type == "strips")
	node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if kind == "lit" and not apart \
		else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	node.visible = false
	_root.add_child(node)
	part.node = node
	if apart:
		part.shadow = material.duplicate()
		part.shadow.shader = load(folder.path_join("effect_shadow.gdshader"))
		var shade := MultiMeshInstance3D.new()
		shade.multimesh = many
		shade.material_override = part.shadow
		shade.custom_aabb = FAR
		shade.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
		node.add_child(shade)
	return part


func _strips(strips: int, points: int) -> ArrayMesh:
	var at := PackedVector3Array()
	var uv := PackedVector2Array()
	var uv2 := PackedVector2Array()
	var indices := PackedInt32Array()
	for s in strips:
		for p in points:
			var k := at.size()
			for side in 2:
				at.append(Vector3.ZERO)
				uv.append(Vector2(side, p))
				uv2.append(Vector2(s, 0))
			if p > 0:
				indices.append_array([k - 2, k, k - 1, k - 1, k, k + 1])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = at
	arrays[Mesh.ARRAY_TEX_UV] = uv
	arrays[Mesh.ARRAY_TEX_UV2] = uv2
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh
