extends CharacterBody3D
## Moves a character and plays its state machine (states.tres). This file is yours: a later delivery leaves it as it is.
##
## With `keyboard` off, your own code sets `move` and calls `act()`.

## WASD or arrows, Shift to run, Space to jump, and the keys shown in play.tscn.
@export var keyboard := true
@export var acceleration := 12.0
@export var turn_speed := 12.0

## Where to go, in metres per second. The blend of idle, walk and run follows the speed.
var move := Vector3.ZERO
## Speeds of the walk and run clips, slowest first.
var speeds: Array[float] = []

const KEYS := {"attack": KEY_J, "hit": KEY_H, "death": KEY_K}
@onready var _tree: AnimationTree = $AnimationTree
@onready var _model: Node3D = $Model
@onready var _machine := _tree.tree_root as AnimationNodeStateMachine
@onready var _playback: AnimationNodeStateMachinePlayback = _tree["parameters/playback"]
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity")
var _takeoff := -1.0
var _pressed := {}


func _ready() -> void:
	# The speeds in the blend are those the clips were made for, so the feet do not slide.
	var blend := _machine.get_node("locomotion") as AnimationNodeBlendSpace1D if _machine.has_node("locomotion") else null
	if blend:
		for i in blend.get_blend_point_count():
			if blend.get_blend_point_position(i) > 0.0:
				speeds.append(blend.get_blend_point_position(i))
		speeds.sort()


## Start a one-off move by the name of its state. Works when a transition leads there from what is playing now.
func act(state: StringName) -> bool:
	var now := _playback.get_current_node()
	if not _machine.has_node(state) or not _machine.has_transition(now, state):
		return false
	_playback.travel(state)
	if state == &"jump" and _machine.get_node(state).has_meta("takeoff"):
		_takeoff = _machine.get_node(state).get_meta("takeoff")
	return true


## Everything `act()` can start, for menus and key hints.
func actions() -> PackedStringArray:
	var found := PackedStringArray()
	for i in _machine.get_transition_count():
		if _machine.get_transition_from(i) == &"locomotion" and not found.has(_machine.get_transition_to(i)):
			found.append(_machine.get_transition_to(i))
	return found


func _physics_process(delta: float) -> void:
	if keyboard:
		_read_keys()
	var now := _playback.get_current_node()
	var goal := move if now == &"locomotion" else Vector3(velocity.x, 0, velocity.z) if now == &"jump" else Vector3.ZERO
	var flat := Vector3(velocity.x, 0, velocity.z).move_toward(goal, acceleration * delta)
	velocity = Vector3(flat.x, velocity.y - _gravity * delta, flat.z)
	if _takeoff >= 0.0:
		_takeoff -= delta
		if _takeoff < 0.0 and is_on_floor():
			# Up and down again in the time the clip spends off the floor.
			velocity.y = _gravity * float(_machine.get_node("jump").get_meta("airtime")) / 2.0
	move_and_slide()
	if flat.length() > 0.05:
		_model.rotation.y = lerp_angle(_model.rotation.y, atan2(flat.x, flat.z), minf(1.0, turn_speed * delta))
	if _machine.has_node("locomotion"):
		_tree["parameters/locomotion/blend_position"] = flat.length()


func _read_keys() -> void:
	var to := Vector2(_held(KEY_D, KEY_RIGHT) - _held(KEY_A, KEY_LEFT), _held(KEY_S, KEY_DOWN) - _held(KEY_W, KEY_UP)).limit_length()
	var camera := get_viewport().get_camera_3d()
	var way := Vector3(to.x, 0, to.y)
	if camera:
		way = way.rotated(Vector3.UP, camera.global_rotation.y)
	move = Vector3.ZERO if speeds.is_empty() else way * speeds[-1 if Input.is_physical_key_pressed(KEY_SHIFT) else 0]
	if _just(KEY_SPACE):
		act(&"jump")
	var number := KEY_1
	for state in actions():
		if state == "jump":
			continue
		var key: Key = KEYS.get(state, number)
		if not KEYS.has(state):
			number = (number + 1) as Key
		if _just(key):
			act(state)


func _held(key: Key, other: Key) -> float:
	return float(Input.is_physical_key_pressed(key) or Input.is_physical_key_pressed(other))


func _just(key: Key) -> bool:
	var down := Input.is_physical_key_pressed(key)
	var fresh: bool = down and not _pressed.get(key, false)
	_pressed[key] = down
	return fresh
