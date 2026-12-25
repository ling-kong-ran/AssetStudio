@tool
extends EditorScenePostImport
## Finishes the model of a set: what a glTF file cannot say about its surfaces and its shadows.


func _post_import(scene: Node) -> Object:
	for part: Node in scene.find_children("*", "MeshInstance3D", true, false):
		var mesh := part as MeshInstance3D
		if mesh.get_meta(&"extras", {}).get("shadow", true) == false:
			mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		for i in mesh.mesh.get_surface_count():
			var material := mesh.mesh.surface_get_material(i) as BaseMaterial3D
			if material != null:
				material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC  # the ground is seen at flat angles
	return scene
