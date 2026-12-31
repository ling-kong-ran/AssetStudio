class_name StudioPlayable
extends Node3D
## The playable entry instances the original director scene. Its Timeline stays available for
## editing. In play mode the active actor, its explicitly bound rows and one follow camera run.

signal player_changed(actor_id: String)
signal action_started(actor_id: String, key: String)
signal action_finished(actor_id: String, key: String)

@onready var stage: Node3D = $Stage
@onready var follow: Camera3D = $Follow
@onready var controls: Dictionary = stage.get_meta("assetstudio_controls")
@onready var bindings: Dictionary = stage.get_meta("assetstudio_bindings")

var actor_id := ""
var action: Dictionary = {}
var action_frame := 0.0
var _player: Dictionary
var _actor: Node3D
var _pressed := {}
var _bases := {}
var _voices := {}
var _loops := {}
var _players := {}


func _ready() -> void:
	# Make the existing StudioScene apply its shake and vignette to the follow camera as well.
	follow.reparent(stage, false)
	follow.owner = stage
	follow.make_current()
	for player: Dictionary in controls.players:
		var id: String = player.actorId
		_players[id] = player
		var link: Dictionary = bindings.actors[id]
		var actor := stage.get_node(link.path) as Node3D
		_bases[id] = actor.transform
		if link.motion != null:
			var animator := stage.get_node(link.player) as AnimationPlayer
			animator.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
			_loops[id] = {"player": animator, "clip": -1, "time": 0.0}
			_locomotion(id, false, 0.0)
	for row: Dictionary in bindings.effects.values():
		var effect := stage.get_node(row.path) as Node3D
		row["base"] = effect.transform
		effect.visible = false
	for id: String in controls.hudIds:
		stage.get_node(bindings.screens[id].path).visible = true
	if not select_player(controls.actorId):
		set_process(false)
		set_process_input(false)


## The id is the scene actor id, independent of Godot's display name or order in the tree.
func select_player(id: String) -> bool:
	if not _players.has(id):
		push_error("Unknown controlled actor %s. Available: %s" % [id, _players.keys()])
		return false
	if id == actor_id:
		return true
	if not action.is_empty():
		_finish()
	_pressed.clear()
	actor_id = id
	_player = _players[id]
	_actor = stage.get_node(bindings.actors[id].path)
	_follow()
	player_changed.emit(id)
	return true


func _notification(what: int) -> void:
	if what == NOTIFICATION_APPLICATION_FOCUS_OUT or what == NOTIFICATION_WM_WINDOW_FOCUS_OUT:
		_pressed.clear()


# KeyboardEvent.code is a physical key. A non-QWERTY layout must still use the chosen position.
func _code(event: InputEvent) -> String:
	if event is InputEventMouseButton:
		match event.button_index:
			MOUSE_BUTTON_LEFT: return "MouseLeft"
			MOUSE_BUTTON_RIGHT: return "MouseRight"
			MOUSE_BUTTON_MIDDLE: return "MouseMiddle"
	if event is InputEventKey:
		var k: int = event.physical_keycode
		if k >= KEY_A and k <= KEY_Z:
			return "Key" + String.chr(k)
		if k >= KEY_0 and k <= KEY_9:
			return "Digit" + String.chr(k)
		match k:
			KEY_SPACE: return "Space"
			KEY_UP: return "ArrowUp"
			KEY_DOWN: return "ArrowDown"
			KEY_LEFT: return "ArrowLeft"
			KEY_RIGHT: return "ArrowRight"
	return ""


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.echo:
		return
	if event is InputEventKey and event.physical_keycode == KEY_TAB and event.pressed and _players.size() > 1:
		var ids := _players.keys()
		select_player(ids[(ids.find(actor_id) + 1) % ids.size()])
		get_viewport().set_input_as_handled()
		return
	var code := _code(event)
	if code.is_empty():
		return
	if not event.is_pressed():
		_pressed.erase(code)
	elif not _pressed.has(code):
		_pressed[code] = true
		for binding: Dictionary in _player.actions:
			if binding.key == code:
				if action.is_empty():
					action = binding
					action_frame = binding.actionFrom
					_perform()
					action_started.emit(actor_id, code)
				break


func _process(delta: float) -> void:
	for id: String in _players:
		if id != actor_id:
			_locomotion(id, false, delta)
	if action.is_empty():
		_move(delta)
	else:
		action_frame += delta * bindings.fps * action.actionSpeed
		if action_frame >= action.actionTo:
			_finish()
		else:
			_perform()
			if not action.has("clipIndex"):
				_locomotion(actor_id, false, delta)
	_follow()


func _vector(xyz: Array) -> Vector3:
	return Vector3(xyz[0], xyz[1], xyz[2])


func _forward() -> Vector3:
	var v := _vector(_player.cameraTarget) - _vector(_player.cameraPosition)
	v.y = 0.0
	# With a vertical view, the top of the picture is the scene's negative Z axis.
	return Vector3.FORWARD if v.is_zero_approx() else v.normalized()


func _follow() -> void:
	follow.position = _actor.position + _vector(_player.cameraPosition)
	var target := _actor.position + _vector(_player.cameraTarget)
	var vertical := (target - follow.position).cross(Vector3.UP).is_zero_approx()
	follow.look_at(stage.to_global(target), stage.global_basis * (Vector3.FORWARD if vertical else Vector3.UP))


func _move(delta: float) -> void:
	var keys: Dictionary = controls.keys
	var forward := _forward()
	var v := forward * (int(_pressed.has(keys.forward)) - int(_pressed.has(keys.backward)))
	v += forward.cross(Vector3.UP) * (int(_pressed.has(keys.right)) - int(_pressed.has(keys.left)))
	var moving := not v.is_zero_approx()
	if moving:
		_actor.position += v.normalized() * _player.metresPerSecond * delta
		_actor.rotation.y = atan2(v.x, v.z) # AssetStudio characters face +Z.
	_locomotion(actor_id, moving, delta)


func _locomotion(id: String, moving: bool, delta: float) -> void:
	if not _loops.has(id):
		return
	var slot: Dictionary = _loops[id]
	var clip: int = _players[id].get("moveClip" if moving else "idleClip", -1)
	if clip != slot.clip:
		slot.time = 0.0
		slot.clip = clip
	if clip < 0:
		# A missing loop asks for a still pose, not another clip chosen by order.
		_pose(id, bindings.actors[id].motion.clip, 0.0, false)
	else:
		slot.time += delta
		_pose(id, clip, slot.time, true)


func _pose(id: String, clip: int, at: float, loop: bool) -> void:
	var player: AnimationPlayer = _loops[id].player
	var title: StringName = bindings.actors[id].clips[clip]
	if not player.has_animation(title):
		push_error("Missing animation %s on actor %s" % [title, id])
		set_process(false)
		return
	var length := player.get_animation(title).length
	if player.assigned_animation != title:
		player.assigned_animation = title
	player.seek(fposmod(at, length) if loop and length > 0.0 else minf(at, length), true)


func _perform() -> void:
	var link: Dictionary = bindings.actors[actor_id]
	if action.has("clipIndex"):
		var seconds: float = maxf(action_frame - link.start, 0.0) / bindings.fps
		_pose(actor_id, action.clipIndex, seconds * link.motion.speed, link.motion.loop)
	var base: Transform3D = _bases[actor_id]
	var change := _actor.transform * base.affine_inverse()
	for id: String in action.itemIds:
		var row: Dictionary = bindings.effects[id]
		var effect := stage.get_node(row.path) as Node3D
		effect.transform = change * row.base
		effect.visible = action_frame >= row.start and (row.end == null or action_frame < row.end)
		effect.set("moment", (action_frame - row.start) / bindings.fps if effect.visible else -1.0)
	for id: String in action.interfaceIds:
		var row: Dictionary = bindings.screens[id]
		stage.get_node(row.path).visible = row.from <= action_frame and action_frame < row.to
	for id: String in action.audioIds:
		var row: Dictionary = bindings.voices[id]
		var cursor: float = (action_frame - row.start) / bindings.fps
		if row.muted or row.volume <= 0 or cursor < 0:
			continue
		if cursor >= row.seconds:
			_silence(id)
		elif not _voices.has(id):
			var voice := AudioStreamPlayer.new()
			voice.stream = row.stream
			voice.volume_db = linear_to_db(row.volume)
			voice.pitch_scale = action.actionSpeed
			add_child(voice)
			voice.play(cursor)
			_voices[id] = voice


func _silence(id: String) -> void:
	if _voices.has(id):
		var voice: AudioStreamPlayer = _voices[id]
		voice.stop()
		voice.queue_free()
		_voices.erase(id)


func _finish() -> void:
	for id: String in action.itemIds:
		var row: Dictionary = bindings.effects[id]
		var effect := stage.get_node(row.path) as Node3D
		effect.set("moment", -1.0)
		effect.visible = false
		effect.transform = row.base
	for id: String in action.interfaceIds:
		stage.get_node(bindings.screens[id].path).visible = false
	for id: String in action.audioIds:
		_silence(id)
	var key: String = action.key
	action = {}
	if _loops.has(actor_id):
		_loops[actor_id].time = 0.0
	_locomotion(actor_id, false, 0.0)
	action_finished.emit(actor_id, key)
