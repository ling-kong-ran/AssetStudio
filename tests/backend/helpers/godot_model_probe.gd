extends SceneTree
# Takes a picture of each scene: godot --path <project> --script godot_model_probe.gd -- <folder for the pictures> <scene>...


func _initialize() -> void:
	_look.call_deferred()


func _look() -> void:
	var args := OS.get_cmdline_user_args()
	get_root().size = Vector2i(900, 720)
	var world := WorldEnvironment.new()
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = Color(0.5, 0.5, 0.5)
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color(0.5, 0.5, 0.5)
	world.environment.ambient_light_energy = 0.4
	var sun := DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.light_energy = 0.5
	var eye := Camera3D.new()
	eye.fov = 34
	for one: Node in [world, sun, eye]:
		get_root().add_child(one)
	sun.look_at_from_position(Vector3(-3, 5, 5), Vector3.ZERO)
	eye.look_at_from_position(Vector3(0, 0, 7), Vector3.ZERO)
	for i in range(1, args.size()):
		var scene: Node = (load(args[i]) as PackedScene).instantiate()
		get_root().add_child(scene)
		for frame in 8:
			await process_frame
		await RenderingServer.frame_post_draw
		get_root().get_texture().get_image().save_png("%s/%d.png" % [args[0], i - 1])
		scene.free()
	quit()
