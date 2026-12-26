@tool
extends EditorScenePostImport
## The importer of Godot has one way for all pictures of a material, that of its color. Godot runs this script after it: materials whose
## pictures lie in ways of their own get what surface.gd makes of them.

const Surface := preload("surface.gd")


func _post_import(scene: Node) -> Object:
	var rows := {}
	for row: Dictionary in _materials(get_source_file()):
		if Surface.is_for(row):
			rows[row["name"]] = row
	var parts := scene.find_children("*", "MeshInstance3D", true, false)
	if scene is MeshInstance3D:
		parts.append(scene)
	var made := {}
	for part: MeshInstance3D in parts:
		for i in part.mesh.get_surface_count():
			var was := part.mesh.surface_get_material(i) as BaseMaterial3D
			# One with a file of its own was put there by somebody in the import settings.
			if was == null or not rows.has(was.resource_name) or FileAccess.file_exists(was.resource_path):
				continue
			if not made.has(was):
				made[was] = Surface.made(was, rows[was.resource_name])
			if FileAccess.file_exists(part.mesh.resource_path):  # so has the mesh, and that file is written already
				part.set_surface_override_material(i, made[was])
			else:
				part.mesh.surface_set_material(i, made[was])
	return scene


func _materials(path: String) -> Array:
	var file := FileAccess.open(path, FileAccess.READ)
	file.seek(12)
	var size := file.get_32()
	file.seek(20)
	return JSON.parse_string(file.get_buffer(size).get_string_from_utf8()).get("materials", [])
