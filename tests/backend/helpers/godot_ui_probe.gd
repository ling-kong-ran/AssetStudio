extends SceneTree
## Opens the scenes named in jobs.json at the sizes and in the languages asked for, does what a player would, and writes to
## out.json where every node is, what the controls said and how they look then.
## A job: {scene, nodes: {id: path}, size: [w, h], locale, do: [[what, id]]}, `what` being click, hover, focus, type and the letters, or an input action.

const SIGNALS := {"Button": ["pressed", "toggled"], "HSlider": ["value_changed"], "VSlider": ["value_changed"], "LineEdit": ["text_changed"]}


func _initialize() -> void:
	run.call_deferred()


func run() -> void:
	var answers := []
	for job: Dictionary in JSON.parse_string(FileAccess.get_file_as_string("res://jobs.json")):
		TranslationServer.set_locale(job.locale)
		answers.append(await answer(job))
	FileAccess.open("res://out.json", FileAccess.WRITE).store_string(JSON.stringify(answers))
	quit()


func answer(job: Dictionary) -> Dictionary:
	var place := SubViewport.new()
	place.size = Vector2i(job.size[0], job.size[1])
	root.add_child(place)
	var screen: Control = load(job.scene).instantiate()
	place.add_child(screen)
	await frames(6)
	for shown: bool in [false, true]:  # a screen that opens later has the focus just as well
		screen.visible = shown
		await frames(2)
	var first := place.gui_get_focus_owner()
	var nodes := {}
	for id: String in job.nodes:
		nodes[id] = screen.get_node(job.nodes[id])
	var heard := []
	for id: String in nodes:
		for one: String in SIGNALS.get(nodes[id].get_class(), []):
			nodes[id].connect(one, (func(): heard.append([id, one, null])) if one == "pressed" else func(value): heard.append([id, one, value]))
	for step: Array in job.do:
		await act(place, step[0], nodes.get(step[1]))
	if job.do:
		await create_timer(0.5).timeout
	var said := {"nodes": {}, "heard": heard, "first": nodes.find_key(first), "scale": screen.get_child(0).scale.x}
	for id: String in nodes:
		var node: Control = nodes[id]
		said.nodes[id] = {"rect": rect(node, screen), "class": node.get_class(), "focusable": node.focus_mode == Control.FOCUS_ALL, "visible": node.is_visible_in_tree()}
		if node is Button:
			var style := node.get_theme_stylebox("normal")
			said.nodes[id].merge({"on": node.button_pressed, "fill": style.get("bg_color" if style is StyleBoxFlat else "fill")})
			said.nodes[id].fill = said.nodes[id].fill.to_html() if said.nodes[id].fill else ""
		elif node is Range:
			said.nodes[id].value = node.value
	place.queue_free()
	await frames(1)
	return said


## Where the layout put it: what a state moves, turns or scales is no part of that.
func rect(node: Control, screen: Control) -> Array:
	var at := Vector2.ZERO
	var one := node
	while one != screen:
		at += one.position
		one = one.get_parent()
	return [at.x, at.y, node.size.x, node.size.y]


func act(place: SubViewport, what: String, node: Control) -> void:
	if what in ["click", "hover"]:
		var at := node.get_global_transform_with_canvas() * (node.size / 2)
		var move := InputEventMouseMotion.new()
		move.position = at
		move.global_position = at
		place.push_input(move)
		if what == "click":
			for down in [true, false]:
				var press := InputEventMouseButton.new()
				press.button_index = MOUSE_BUTTON_LEFT
				press.position = at
				press.global_position = at
				press.pressed = down
				place.push_input(press)
				await frames(2)
	elif what == "focus":
		node.grab_focus()
	elif what.begins_with("type "):
		for letter in what.trim_prefix("type "):
			var press := InputEventKey.new()
			press.unicode = letter.unicode_at(0)
			press.pressed = true
			place.push_input(press)
	else:
		for down in [true, false]:
			var press := InputEventAction.new()
			press.action = what
			press.pressed = down
			place.push_input(press)
	await frames(2)


func frames(count: int) -> void:
	for i in count:
		await process_frame
