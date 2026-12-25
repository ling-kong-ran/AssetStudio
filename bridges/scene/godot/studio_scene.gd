@tool
class_name StudioScene
extends Node3D
## A scene made in AssetStudio. Everything in it moves on the AnimationPlayer `Timeline`. Here is what a game calls, and what
## no track can do.

## The scene has played to its end. The last picture stays until the scene is freed or `stop()` is called.
signal finished

const ANIMATION := &"scene"

## Plays as soon as the scene is there. A game leaves this off and calls `play()`.
@export var auto_play := false
## Off: the sky, the lights and the ground of the level around it are used instead of those the scene was made with.
@export var with_set := true:
	set(value):
		with_set = value
		if is_node_ready():
			_show_set()
## Effects that shake the ground move the cameras of the scene, too.
@export var camera_shake := true

@onready var timeline: AnimationPlayer = $Timeline
var _shaken := false
var _stood := -1.0  # where the time line stands still, below 0 while it moves
var _before := 0.0  # where it was with the picture before
var _own_environment: Environment


func _ready() -> void:
	_show_set()
	_first_poses()
	if Engine.is_editor_hint():
		return
	timeline.animation_finished.connect(_end)
	RenderingServer.frame_pre_draw.connect(_before_drawing)
	if auto_play:
		play()


## A track of the time line starts a player with the picture after its key, from the beginning, and not at all after a pause or a
## jump. This keeps every motion and effect where the time line is. To move a figure yourself while the scene plays, turn its track off.
func _process(_delta: float) -> void:
	var going := timeline.is_playing()
	if timeline.assigned_animation != ANIMATION or not timeline.is_animation_active():
		_stood = -1.0
		return
	var now := timeline.current_animation_position
	# Dragged back, Godot gives what switches, as cameras and interfaces do, the value of the key after the moment instead of the one
	# before it. Asked for the same moment again, it does not.
	if now < _before:
		timeline.seek(now, true, true)
	_before = now
	if not going and (now == _stood or Engine.is_editor_hint()):
		return
	_stood = -1.0 if going else now
	_follow(now, going)


# Without this, motions that go round would go on after the end.
func _end(played: StringName) -> void:
	if played == ANIMATION:
		_follow(timeline.get_animation(ANIMATION).length, false)
		finished.emit()


func _follow(now: float, going: bool) -> void:
	var animation := timeline.get_animation(ANIMATION)
	for i in animation.get_track_count():
		var player := _player(animation, i)
		var key := -1 if player == null or not animation.track_is_enabled(i) else animation.track_find_key(i, now)
		if key < 0 or not player.has_animation(animation.animation_track_get_key_animation(i, key)):
			continue
		var title := animation.animation_track_get_key_animation(i, key)
		var clip := player.get_animation(title)
		var there := now - animation.track_get_key_time(i, key)
		var over := clip.loop_mode == Animation.LOOP_NONE and there >= clip.length
		there = clip.length if over else fposmod(there, clip.length)
		if player.is_playing() and (over or not going):
			player.pause()
		elif going and not over and player.current_animation != title:
			player.play(title)
		if player.assigned_animation != title:
			player.assigned_animation = title
		if not player.is_animation_active() or absf(there - player.current_animation_position) > 0.001:
			player.seek(there, true)


func _exit_tree() -> void:
	if RenderingServer.frame_pre_draw.is_connected(_before_drawing):
		RenderingServer.frame_pre_draw.disconnect(_before_drawing)


## Plays the scene from a moment on, seen through its own cameras.
func play(from_seconds := 0.0) -> void:
	timeline.play(ANIMATION)
	timeline.seek(from_seconds, true)


## Takes the scene off the stage: no camera, sound, effect or interface of it is left. The figures stay where they are.
func stop() -> void:
	timeline.stop(true)
	for camera: Camera3D in find_children("*", "Camera3D", true, false):
		if camera.owner == self and camera.current:
			camera.clear_current()
	for layer: CanvasLayer in find_children("*", "CanvasLayer", true, false):
		if layer.owner == self:
			layer.visible = false
	for player in _players():
		if _is_effect(player.get_node_or_null(player.root_node)):
			player.stop()
			player.get_node(player.root_node).moment = -1.0


## The camera of the scene that the picture is taken with now, null while the game uses one of its own.
func current_camera() -> Camera3D:
	var camera := get_viewport().get_camera_3d() if is_inside_tree() else null
	return camera if camera != null and camera.owner == self else null


# Not by its class: a scene without effects comes without their player.
func _is_effect(node: Node) -> bool:
	return node != null and node.has_method(&"camera_shake")


func _show_set() -> void:
	var own := get_node_or_null("Set") as Node3D
	if own == null:
		return
	own.visible = with_set
	var world := own.get_node_or_null("Environment") as WorldEnvironment
	if world == null:
		return
	if world.environment != null:
		_own_environment = world.environment
	world.environment = _own_environment if with_set else null


func _players() -> Array[AnimationPlayer]:
	var out: Array[AnimationPlayer] = []
	var animation := timeline.get_animation(ANIMATION)
	for i in animation.get_track_count():
		var player := _player(animation, i)
		if player != null:
			out.append(player)
	return out


## The player that a track of the time line plays, null for tracks of another kind.
func _player(animation: Animation, track: int) -> AnimationPlayer:
	if animation.track_get_type(track) != Animation.TYPE_ANIMATION or animation.track_get_key_count(track) == 0:
		return null
	return timeline.get_node(timeline.root_node).get_node_or_null(animation.track_get_path(track)) as AnimationPlayer


## Figures stand as they do at the beginning, not with their arms spread, before anything has played.
func _first_poses() -> void:
	var animation := timeline.get_animation(ANIMATION)
	for i in animation.get_track_count():
		var player := _player(animation, i)
		if player == null or _is_effect(player.get_node_or_null(player.root_node)):
			continue
		var clip := animation.animation_track_get_key_animation(i, 0)
		if player.has_animation(clip):
			player.assigned_animation = clip
			player.seek(0.0, true)


# After every track, script and node has done its part, and without touching what a track or a person has set.
func _before_drawing() -> void:
	var camera := current_camera()
	var corners := get_node_or_null("Corners") as CanvasLayer
	if corners != null:
		corners.visible = camera != null
	if camera == null:
		return
	var by := Vector4.ZERO
	if camera_shake:
		for effect: Node in find_children("*", "Node3D", true, false):
			if _is_effect(effect) and (effect as Node3D).is_visible_in_tree():
				by += effect.camera_shake(camera.global_position)
	if by == Vector4.ZERO and not _shaken:
		return
	_shaken = by != Vector4.ZERO
	var thrown := Transform3D(Basis(Vector3.BACK, deg_to_rad(by.w)), Vector3(by.x, by.y, 0.0))
	RenderingServer.camera_set_transform(camera.get_camera_rid(), camera.get_camera_transform() * thrown)
