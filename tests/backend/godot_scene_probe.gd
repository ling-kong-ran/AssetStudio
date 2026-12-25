extends SceneTree
# Opens a scene that was sent to this project and says where its things are at each of the frames of `probe.json` (`scene`, `fps`,
# `frames`, and `pictures`: a folder for one picture a frame, or null), once with the time line dragged there, once dragged back and
# once playing, and after what a game does with it: beginning in the middle, a pause, going on, a jump, and the end.


func _initialize() -> void:
	var job: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://probe.json"))
	var scene: Node3D = (load(job.scene) as PackedScene).instantiate()
	root.add_child(scene)
	await process_frame
	var timeline: AnimationPlayer = scene.get_node("Timeline")
	var said := {"nodes": _nodes(scene), "tracks": _tracks(timeline), "dragged": {}, "back": {}, "played": [], "handled": {}}
	timeline.play(&"scene")
	timeline.pause()
	for frame: float in job.frames:
		timeline.seek(frame / job.fps, true)
		await process_frame
		if job.pictures:
			for i in job.settle:  # light that goes around needs some pictures
				await process_frame
			RenderingServer.force_draw()
			root.get_texture().get_image().save_png("%s/%d.png" % [job.pictures, frame])
		said.dragged[str(int(frame))] = _state(scene)
	if not job.pictures:
		job.frames.reverse()
		for frame: float in job.frames:
			timeline.seek(frame / job.fps, true)
			for i in 2:  # the first signal comes before the nodes have had their turn
				await process_frame
			said.back[str(int(frame))] = _state(scene)
		scene.play()
		while timeline.is_playing() and said.played.size() < 2000:
			await process_frame
			if timeline.is_playing():
				said.played.append([timeline.current_animation_position * job.fps, _state(scene)])
		var half := timeline.get_animation(&"scene").length / 2.0
		for step: Array in [["ended", Callable()], ["begun", scene.play.bind(half)], ["paused", timeline.pause], ["gone on", timeline.play], ["jumped", timeline.seek.bind(half / 2.0, true)]]:
			if step[1].is_valid():
				step[1].call()
			for i in 10:
				await process_frame
			said.handled[step[0]] = [timeline.current_animation_position * job.fps if timeline.is_animation_active() else null, _state(scene)]
	FileAccess.open("res://said.json", FileAccess.WRITE).store_string(JSON.stringify(said))
	quit()


func _nodes(scene: Node) -> Dictionary:
	var out := {}
	for node: Node in scene.find_children("*", "", true, false):
		out[str(scene.get_path_to(node))] = node.get_class()
	return out


func _tracks(player: AnimationPlayer) -> Array:
	var clip := player.get_animation(&"scene")
	return range(clip.get_track_count()).map(func(i: int) -> Array: return [str(clip.track_get_path(i)), clip.track_get_type(i), clip.track_get_key_count(i), clip.track_is_enabled(i)])


func _state(scene: Node) -> Dictionary:
	var camera := root.get_camera_3d()
	var out := {"camera": camera.name if camera else "", "eye": _place(camera.global_transform) if camera else [], "fov": _fov(camera), "bones": {}, "things": {}, "seen": {}, "effects": {}, "sounds": []}
	for player: AudioStreamPlayer in scene.find_children("*", "AudioStreamPlayer", true, false):
		if player.playing:
			out.sounds.append(player.name)
	if scene.has_node("Cast"):
		for actor: Node3D in scene.get_node("Cast").get_children():
			out.things[actor.name] = [_place(actor.get_node("Model").global_transform), actor.is_visible_in_tree()]
			for skeleton: Skeleton3D in actor.find_children("*", "Skeleton3D", true, false):
				for i in skeleton.get_bone_count():
					out.bones["%s/%s" % [actor.name, skeleton.get_bone_name(i)]] = _place(skeleton.global_transform * skeleton.get_bone_global_pose(i))
	if scene.has_node("Effects"):
		for effect: Node3D in scene.get_node("Effects").get_children():
			out.effects[effect.name] = [effect.moment, _place(effect.global_transform)]
	if scene.has_node("Interfaces"):
		for layer: CanvasLayer in scene.get_node("Interfaces").get_children():
			out.seen[layer.name] = layer.visible
	return out


func _fov(camera: Camera3D) -> float:
	if camera == null:
		return 0.0
	return camera.fov


func _place(at: Transform3D) -> Array:
	return [at.origin.x, at.origin.y, at.origin.z, at.basis.x.x, at.basis.x.y, at.basis.x.z, at.basis.y.x, at.basis.y.y, at.basis.y.z, at.basis.z.x, at.basis.z.y, at.basis.z.z]
