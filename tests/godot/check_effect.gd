extends SceneTree
## Runs the Godot player the way a game does, without a window. Arguments after `--`: the effect resources to load.
## Prints one line per broken expectation and ends with the number of them as the exit code.

var failures := 0
var effect_script: GDScript


func expect(ok: bool, what: String) -> void:
	if not ok:
		failures += 1
		print("FAILED ", what)


func _initialize() -> void:
	effect_script = load("res://addons/assetstudio_vfx/studio_effect.gd")
	_run.call_deferred()


func make(path: String, parent: Node = root) -> Node3D:
	var effect: Node3D = effect_script.new()
	effect.auto_play = false
	effect.data = load(path)
	parent.add_child(effect)
	return effect


func step(effect: Node3D, seconds: float, delta := 1.0 / 60.0) -> void:
	for i in roundi(seconds / delta):
		effect._process(delta)


func shown(effect: Node3D, layer: String) -> bool:
	for part in effect._parts:
		if part.draw.layer == layer and (part.node.visible if part.has("node") else part.lamps[0].visible):
			return true
	return false


func _run() -> void:
	var paths := OS.get_cmdline_user_args()
	_travelling(paths[0])
	_looping(paths[1])
	_held(paths[2])
	_broken()
	print("CHECKED ", failures)
	quit(failures)


func _travelling(path: String) -> void:
	var a := make(path)
	var b := make(path)
	expect(a.problem == "", "loads: %s" % a.problem)
	expect(a._parts[0].material.get_shader_parameter("data") == b._parts[0].material.get_shader_parameter("data"), "two effects share their tables")
	b.free()
	var phases := []
	var ended := [0]
	a.phase_started.connect(func(phase): phases.append(phase))
	a.finished.connect(func(): ended[0] += 1)

	# Left alone, a looping phase waits for the game.
	a.position = Vector3(1, 0, 2)
	a.play()
	step(a, 3.0)
	expect(phases == [&"cast", &"flight"], "waits in the looping phase, got %s" % [phases])
	expect(shown(a, "shell") and not shown(a, "burst"), "shows the layers of the running phase only")
	a.trigger_hit(Vector3(4, 1, 0), Vector3.RIGHT)
	expect(a.global_position.is_equal_approx(Vector3(4, 1, 0)), "moves to the hit")
	expect(a.global_basis.y.is_equal_approx(Vector3.RIGHT), "stands on the hit normal")
	step(a, 0.05)
	expect(phases[-1] == &"impact" and shown(a, "burst"), "a hit starts the next phase")
	step(a, 6.0)
	expect(ended[0] == 1 and not a.is_playing(), "finishes once")
	expect(not shown(a, "dent"), "nothing is left on stage")

	# Flight to a point, straight, at the authored speed of 11 m/s.
	phases.clear()
	a.reset_for_pool()
	expect(a.transform == Transform3D.IDENTITY, "a pooled effect forgets where it was")
	a.fly_to(Vector3(0, 0, -11))
	a.play()
	step(a, 14.0 / 30.0 + 0.5)
	expect(absf(a.global_position.z + 5.5) < 0.4 and absf(a.global_position.x) < 0.01, "is half way after half a second, at %s" % a.global_position)
	expect(a.global_basis.x.is_equal_approx(Vector3.FORWARD), "turns its travel direction to the target")
	step(a, 0.6)
	expect(phases[-1] == &"impact" and a.global_position.is_equal_approx(Vector3(0, 0, -11)), "hits where it was sent")

	# What is left behind stays: the oldest remembered place is where the effect was.
	a.play()
	a.global_position = Vector3.ZERO
	step(a, 1.5)
	a.global_position = Vector3(5, 0, 0)
	step(a, 0.1)
	expect(a._places[0] == 5.0, "the newest place is the present one")
	expect(a._places[127 * 4] == 0.0, "the oldest place is the former one")
	step(a, 3.0)
	expect(a._places[127 * 4] == 5.0, "the former place is forgotten in the end")

	# Radius scales everything, cancel fades, seek is exact.
	a.radius = float(a._header.radius) * 2.0
	expect(is_equal_approx(a._root.scale.x, 2.0), "radius scales the effect")
	a.cancel(0.2)
	step(a, 0.1)
	expect(a.is_playing() and a._strength() < 0.6, "fades while it is cancelled")
	step(a, 0.2)
	expect(not a.is_playing(), "is over after the fade")
	a.radius = 0.0
	a.position = Vector3.ZERO
	a.seek(14 + 20)
	expect(a._root.position.is_equal_approx(Vector3(-11 * 20.0 / 30.0, 0, 0)), "the preview flies in from its travel direction, at %s" % a._root.position)
	a.seek(54 + 2)
	expect(a.camera_shake(Vector3(0, 1, 3)).length() > 0.0001, "shakes a near camera")
	expect(a.camera_shake(Vector3(0, 1, 300)) == Vector4.ZERO, "leaves a far camera alone")
	for quality in [0, 1, 2]:
		a.quality = quality
	expect(a._parts.any(func(p): return p.has("lamps") and p.draw.shadows and p.lamps[0].shadow_enabled), "high quality casts shadows")
	a.free()


func _looping(path: String) -> void:
	var skeleton := Skeleton3D.new()
	skeleton.add_bone("hand")
	skeleton.set_bone_rest(0, Transform3D(Basis.IDENTITY, Vector3(0, 1.5, 0)))
	skeleton.reset_bone_poses()
	skeleton.position = Vector3(3, 0, 0)
	root.add_child(skeleton)
	var effect := make(path)
	expect(not effect.fly_to(Vector3.ONE), "an effect that does not travel refuses to fly")
	expect(not effect.attach_to(skeleton, &"foot"), "an unknown bone is refused")
	expect(effect.attach_to(skeleton, &"hand"), "a bone is accepted")
	effect.play()
	step(effect, 0.5)
	expect(effect.global_position.is_equal_approx(Vector3(3, 1.5, 0)), "follows the bone, at %s" % effect.global_position)
	skeleton.position.x = 5
	step(effect, 20.0, 0.1)
	expect(effect.global_position.x == 5.0 and effect.is_playing(), "keeps following and looping")
	effect.advance()
	step(effect, 5.0)
	expect(not effect.is_playing(), "leaving the last loop ends the effect")
	effect.free()
	skeleton.free()


## `row` 0 is the first outside place of the effect; `i` 0 is now, 127 the longest ago.
func remembered(effect: Node3D, row: int, i: int) -> Vector4:
	var k := (128 * (2 + row) + i) * 4
	return Vector4(effect._places[k], effect._places[k + 1], effect._places[k + 2], effect._places[k + 3])


func near(a: Vector4, b: Vector3) -> bool:
	return Vector3(a.x, a.y, a.z).distance_to(b) < 0.01


func _held(path: String) -> void:
	var effect := make(path)
	var names: PackedStringArray = effect.get_points()
	expect(names.size() == 2, "names its outside places, got %s" % names)

	# The preview needs nothing from the game.
	effect.seek(10)
	expect(effect.problem == "", "the preview plays without the game")
	var first := remembered(effect, 0, 0)
	effect.seek(20)
	expect(first != remembered(effect, 0, 0), "the preview moves the places as designed")

	# Playing does.
	var layer: String = effect._parts[0].draw.layer
	expect(shown(effect, layer), "the preview is on the stage")
	effect.play()
	expect(not shown(effect, layer), "an effect that cannot play leaves the stage")
	expect(not effect.is_playing() and names[0] in effect.problem, "says which place is not bound, got '%s'" % effect.problem)
	expect(not effect.set_point(&"nowhere", Vector3.ZERO), "an unknown place is refused")
	var skeleton := Skeleton3D.new()
	skeleton.add_bone("end")
	skeleton.set_bone_rest(0, Transform3D(Basis.IDENTITY, Vector3(0, 1, 0)))
	skeleton.reset_bone_poses()
	root.add_child(skeleton)
	expect(not effect.bind_point(names[0], skeleton, &"foot"), "an unknown bone is refused for a place")
	expect(effect.bind_point(names[0], skeleton, &"end"), "a bone is accepted for a place")
	effect.play()
	expect(not effect.is_playing() and names[1] in effect.problem, "one place alone is not enough")
	effect.set_point(names[1], Vector3(0, 2, 0))
	effect.play()
	expect(effect.is_playing() and effect.problem == "", "plays once every place is bound")
	step(effect, 0.1)
	expect(near(remembered(effect, 0, 0), Vector3(0, 1, 0)) and near(remembered(effect, 1, 0), Vector3(0, 2, 0)), "the places are where the game put them")

	# A quarter turn in few steps: the way between them is round, not cut off at the corners.
	for i in 7:
		var angle := i * PI / 12.0
		effect.set_point(names[1], Vector3(2 * sin(angle), 2, 2 * cos(angle)))
		skeleton.position.x = i * 0.1
		step(effect, 1.0 / 30.0, 1.0 / 30.0)
	expect(near(remembered(effect, 0, 0), Vector3(0.6, 1, 0)), "a place follows its bone")
	var worst := 0.0
	for i in 128:
		var at := remembered(effect, 1, i)
		if i * effect._ways[1].step < 5.0 / 30.0:
			worst = maxf(worst, absf(Vector2(at.x, at.z).length() - 2.0))
	expect(worst < 0.03, "a fast turn stays round, off by %.3f" % worst)
	expect(remembered(effect, 1, 0).w > remembered(effect, 1, 20).w, "the way come so far grows")

	# What followed something that is gone stays where it was.
	skeleton.free()
	step(effect, 0.1)
	expect(near(remembered(effect, 0, 0), Vector3(0.6, 1, 0)), "stays where its source was last")
	effect.reset_for_pool()
	effect.play()
	expect(not effect.is_playing(), "a pooled effect forgets its places")

	# The same through the inspector.
	var nodes: Array[Node3D] = []
	for i in 2:
		nodes.append(Node3D.new())
		root.add_child(nodes[i])
		nodes[i].position = Vector3(i, 0, 0)
		effect.set("points/" + names[i], effect.get_path_to(nodes[i]))
	effect.play()
	step(effect, 0.05)
	expect(effect.is_playing() and near(remembered(effect, 1, 0), Vector3(1, 0, 0)), "nodes chosen in the inspector count")
	effect.free()
	for node in nodes:
		node.free()


func _broken() -> void:
	var effect: Node3D = effect_script.new()
	var data = load("res://addons/assetstudio_vfx/studio_effect_data.gd").new()
	data.bytes = PackedByteArray([1, 2, 3])
	effect.data = data
	root.add_child(effect)
	expect(effect.problem != "" and not effect.is_playing(), "a broken file is reported")
	effect.free()
