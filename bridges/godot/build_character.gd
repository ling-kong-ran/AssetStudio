extends SceneTree

# Build the state machine, the character and a scene to try it in, next to a delivered model.tscn:
# -- <folder in the project> <states.json> <report.json>
# states.json: {"states": [...], "previous": [...], "scenes": whether to make the scenes that are missing}, entries as in core_daemon/character_set.py read_states.
# What is there already belongs to the project. Only the state machine is touched then: clips the version before did not
# have are added, and a speed or take-off changes when it still is what that version gave it.

const FADE := 0.15
const INTERRUPTS := ["hit", "death"]

func _initialize() -> void:
    call_deferred("build")

func fail(code: int, message: String) -> void:
    push_error(message)
    quit(code)

func build() -> void:
    var args := OS.get_cmdline_user_args()
    var folder := args[0]
    var given: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(args[1]))
    var previous := {}
    for state in given["previous"]:
        previous[state["clip"]] = state
    var unplaced := []
    var machine_path := folder.path_join("states.tres")
    var machine: AnimationNodeStateMachine
    var changed := true
    if FileAccess.file_exists(machine_path):
        machine = ResourceLoader.load(machine_path) as AnimationNodeStateMachine
        if machine == null:
            return fail(10, "Cannot load " + machine_path)
        changed = extend(machine, given["states"], previous, unplaced)
    else:
        machine = AnimationNodeStateMachine.new()
        extend(machine, given["states"], {}, unplaced)
    if changed and ResourceSaver.save(machine, machine_path) != OK:
        return fail(11, "Cannot save " + machine_path)
    machine = ResourceLoader.load(machine_path, "", ResourceLoader.CACHE_MODE_REPLACE)
    if machine == null:
        return fail(12, "Cannot load " + machine_path)
    if given["scenes"]:
        var character_path := folder.path_join("character.tscn")
        if not FileAccess.file_exists(character_path):
            var character := make_character(folder, machine)
            if character == null or not store(character, character_path):
                return fail(13, "Cannot save " + character_path)
        var play_path := folder.path_join("play.tscn")
        if not FileAccess.file_exists(play_path):
            var stage := make_stage(load(character_path))
            if not store(stage, play_path):
                return fail(14, "Cannot save " + play_path)
    var report := FileAccess.open(args[2], FileAccess.WRITE)
    if report == null:
        return fail(6, "Cannot write the report")
    report.store_string(JSON.stringify({"unplacedClips": unplaced}))
    report.close()
    quit(0)

func store(root: Node, path: String) -> bool:
    var packed := PackedScene.new()
    var ok := packed.pack(root) == OK and ResourceSaver.save(packed, path) == OK
    root.free()
    return ok and ResourceLoader.load(path, "PackedScene", ResourceLoader.CACHE_MODE_REPLACE) != null

func clip_node(state: Dictionary) -> AnimationNodeAnimation:
    var node := AnimationNodeAnimation.new()
    node.animation = state["clip"]
    return node

func transition(immediate: bool) -> AnimationNodeStateMachineTransition:
    var made := AnimationNodeStateMachineTransition.new()
    made.xfade_time = FADE
    # A move starts when act() travels to it and returns by itself at its end.
    made.switch_mode = AnimationNodeStateMachineTransition.SWITCH_MODE_IMMEDIATE if immediate else AnimationNodeStateMachineTransition.SWITCH_MODE_AT_END
    made.advance_mode = AnimationNodeStateMachineTransition.ADVANCE_MODE_ENABLED if immediate else AnimationNodeStateMachineTransition.ADVANCE_MODE_AUTO
    return made

func ground_speed(state: Dictionary) -> float:
    return float(state.get("speed", 0.0))

func state_names(machine: AnimationNodeStateMachine) -> Array:
    return Array(machine.get_node_list()).map(func(name): return str(name)).filter(func(name): return name not in ["Start", "End"])

func extend(machine: AnimationNodeStateMachine, states: Array, previous: Dictionary, unplaced: Array) -> bool:
    var changed := false
    var moves := states.filter(func(s): return s["role"] not in ["idle", "walk", "run"])
    for state in states:
        var clip: String = state["clip"]
        var known: bool = previous.has(clip)
        if state["role"] in ["idle", "walk", "run"]:
            if not machine.has_node("locomotion"):
                if not previous.is_empty():
                    if not known:
                        unplaced.append(clip)
                    continue
                var blend := AnimationNodeBlendSpace1D.new()
                blend.min_space = 0.0
                blend.value_label = "m/s"
                blend.sync = true
                machine.add_node("locomotion", blend, Vector2(400, 200))
                var start := transition(true)
                start.advance_mode = AnimationNodeStateMachineTransition.ADVANCE_MODE_AUTO
                start.xfade_time = 0.0
                machine.add_transition("Start", "locomotion", start)
                changed = true
            var space := machine.get_node("locomotion") as AnimationNodeBlendSpace1D
            if space == null:
                if not known:
                    unplaced.append(clip)
                continue
            if not known:
                if space.max_space < ground_speed(state):
                    space.max_space = ground_speed(state)
                space.add_blend_point(clip_node(state), ground_speed(state))
                changed = true
            elif ground_speed(state) != ground_speed(previous[clip]):
                for i in space.get_blend_point_count():
                    var point := space.get_blend_point_node(i) as AnimationNodeAnimation
                    if point and point.animation == clip and is_equal_approx(space.get_blend_point_position(i), ground_speed(previous[clip])):
                        space.max_space = maxf(space.max_space, ground_speed(state))
                        space.set_blend_point_position(i, ground_speed(state))
                        changed = true
            continue
        if not known:
            if machine.has_node(clip):
                unplaced.append(clip)
                continue
            var others := state_names(machine)
            var node := clip_node(state)
            machine.add_node(clip, node, Vector2(760, 40 + 110 * moves.find(state)))
            if machine.has_node("locomotion"):
                machine.add_transition("locomotion", clip, transition(true))
                if state["role"] != "death":
                    machine.add_transition(clip, "locomotion", transition(false))
            for other in others:
                if other == "locomotion" or not machine.get_node(other) is AnimationNodeAnimation:
                    continue
                if state["role"] in INTERRUPTS and other != "death":
                    machine.add_transition(other, clip, transition(true))
                elif state["role"] not in INTERRUPTS:
                    for interrupt in INTERRUPTS:
                        if other == interrupt:
                            machine.add_transition(clip, other, transition(true))
            changed = true
        if state["role"] == "jump" and machine.has_node(clip):
            var jump := machine.get_node(clip)
            for key in ["takeoff", "airtime"]:
                var had = previous[clip].get(key) if known else null
                var now = jump.get_meta(key) if jump.has_meta(key) else null
                if state.get(key) != now and (had == null and now == null or had != null and now != null and is_equal_approx(had, now)):
                    if state.has(key):
                        jump.set_meta(key, float(state[key]))
                    else:
                        jump.remove_meta(key)
                    changed = true
    return changed

func bounds(root: Node3D) -> AABB:
    var box := AABB()
    var found := false
    for node in root.find_children("*", "MeshInstance3D", true, false):
        var mesh := node as MeshInstance3D
        var at := Transform3D.IDENTITY
        var up: Node = mesh
        while up != root and up is Node3D:
            at = (up as Node3D).transform * at
            up = up.get_parent()
        var part := at * mesh.get_aabb()
        box = box.merge(part) if found else part
        found = true
    return box

func make_character(folder: String, machine: AnimationNodeStateMachine) -> Node3D:
    var body := CharacterBody3D.new()
    body.name = "Character"
    var script := load(folder.path_join("character.gd")) as GDScript
    if script == null or not script.can_instantiate():
        body.free()
        return null
    body.set_script(script)
    var model := (load(folder.path_join("model.tscn")) as PackedScene).instantiate(PackedScene.GEN_EDIT_STATE_INSTANCE) as Node3D
    model.name = "Model"
    body.add_child(model)
    model.owner = body
    var players := model.find_children("*", "AnimationPlayer", true, false)
    if players.is_empty():
        body.free()
        return null
    var box := bounds(model)
    var shape := CapsuleShape3D.new()
    shape.height = maxf(box.size.y, 0.1)
    shape.radius = shape.height * 0.17
    var collision := CollisionShape3D.new()
    collision.name = "CollisionShape3D"
    collision.shape = shape
    collision.position.y = box.position.y + shape.height / 2.0
    body.add_child(collision)
    collision.owner = body
    var tree := AnimationTree.new()
    tree.name = "AnimationTree"
    body.add_child(tree)
    tree.owner = body
    tree.tree_root = machine
    tree.anim_player = tree.get_path_to(players[0])
    tree.active = true
    return body

func block(stage: Node3D, name: String, size: Vector3, at: Vector3, colour: Color) -> void:
    var body := StaticBody3D.new()
    body.name = name
    body.position = at
    stage.add_child(body)
    body.owner = stage
    var material := StandardMaterial3D.new()
    material.albedo_color = colour
    var mesh := BoxMesh.new()
    mesh.size = size
    mesh.material = material
    var visual := MeshInstance3D.new()
    visual.name = "Mesh"
    visual.mesh = mesh
    body.add_child(visual)
    visual.owner = stage
    var shape := BoxShape3D.new()
    shape.size = size
    var collision := CollisionShape3D.new()
    collision.name = "Collision"
    collision.shape = shape
    body.add_child(collision)
    collision.owner = stage

func make_stage(scene: PackedScene) -> Node3D:
    var stage := Node3D.new()
    stage.name = "Play"
    var character := scene.instantiate(PackedScene.GEN_EDIT_STATE_INSTANCE) as Node3D
    var shape := (character.get_node("CollisionShape3D") as CollisionShape3D).shape as CapsuleShape3D
    var tall := shape.height
    # Something to walk past and jump on, in the size of the character.
    block(stage, "Floor", Vector3(40, 1, 40) * tall, Vector3(0, -0.5, 0) * tall, Color(0.42, 0.45, 0.5))
    for i in 6:
        var side := -1.0 if i % 2 else 1.0
        block(stage, "Step%d" % (i + 1), Vector3(1, 0.12 * (i / 2 + 1), 1) * tall, Vector3(side * 1.6, 0.06 * (i / 2 + 1), -1.5 * (i / 2 + 1)) * tall, Color(0.75, 0.55, 0.3))
    var sun := DirectionalLight3D.new()
    sun.name = "Sun"
    sun.rotation_degrees = Vector3(-50, 35, 0)
    sun.shadow_enabled = true
    stage.add_child(sun)
    sun.owner = stage
    var sky := Environment.new()
    sky.background_mode = Environment.BG_COLOR
    sky.background_color = Color(0.62, 0.7, 0.8)
    sky.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    sky.ambient_light_color = Color(0.75, 0.8, 0.9)
    sky.ambient_light_energy = 0.6
    var world := WorldEnvironment.new()
    world.name = "Environment"
    world.environment = sky
    stage.add_child(world)
    world.owner = stage
    stage.add_child(character)
    character.owner = stage
    # The body does not turn, only the model does, so a camera below it follows without a script.
    var camera := Camera3D.new()
    camera.name = "Camera"
    character.add_child(camera)
    camera.owner = stage
    camera.position = Vector3(0, 1.5, 2.6) * tall
    camera.rotation_degrees.x = -20
    var layer := CanvasLayer.new()
    layer.name = "Hints"
    stage.add_child(layer)
    layer.owner = stage
    var label := Label.new()
    label.name = "Keys"
    label.position = Vector2(24, 20)
    label.add_theme_color_override("font_outline_color", Color.BLACK)
    label.add_theme_constant_override("outline_size", 6)
    var hint := GDScript.new()
    hint.source_code = HINT
    hint.reload()
    label.set_script(hint)
    layer.add_child(label)
    label.owner = stage
    return stage

const HINT := """extends Label
# Which key starts which clip, read from the state machine.

func _ready() -> void:
	var character = get_node("../../Character")
	var lines := PackedStringArray()
	if character.speeds.size() > 0:
		lines.append("WASD   walk" if character.speeds.size() > 1 else "WASD   move")
	if character.speeds.size() > 1:
		lines.append("Shift   run")
	if "jump" in character.actions():
		lines.append("Space   jump")
	var number := 1
	for state in character.actions():
		if state == "jump":
			continue
		if character.KEYS.has(state):
			lines.append("%s   %s" % [OS.get_keycode_string(character.KEYS[state]), state])
		else:
			lines.append("%d   %s" % [number, state])
			number += 1
	text = "\\n".join(lines)
"""
