extends RefCounted
## The material of a surface whose pictures lie in ways of their own, which Godot's own have no place for: a shader that lays each picture
## where the file says. surfaces.gd uses it when a model is imported, and the game package of a model when it runs.
## AssetStudio has written the ways down in the extras of those materials (core_daemon/godot_materials.py).

const SAID := "assetstudio_places"
const CODE: ShaderInclude = preload("surface.gdshaderinc")
const PICTURES := {"color": &"albedo_texture", "metal": &"metallic_texture", "bumps": &"normal_texture", "shade": &"ao_texture", "shine": &"emission_texture"}
const FILTERS := {
	BaseMaterial3D.TEXTURE_FILTER_NEAREST: "filter_nearest",
	BaseMaterial3D.TEXTURE_FILTER_LINEAR: "filter_linear",
	BaseMaterial3D.TEXTURE_FILTER_NEAREST_WITH_MIPMAPS: "filter_nearest_mipmap",
	BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS: "filter_linear_mipmap",
	BaseMaterial3D.TEXTURE_FILTER_NEAREST_WITH_MIPMAPS_ANISOTROPIC: "filter_nearest_mipmap_anisotropic",
	BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC: "filter_linear_mipmap_anisotropic",
}


static func is_for(row: Dictionary) -> bool:
	var extras: Variant = row.get("extras")
	return extras is Dictionary and extras.has(SAID)


## `was`: what Godot has made of the material. `row`: what the file says of it.
static func made(was: BaseMaterial3D, row: Dictionary) -> ShaderMaterial:
	var modes := PackedStringArray(["diffuse_burley", "specular_schlick_ggx"])
	if was.cull_mode == BaseMaterial3D.CULL_DISABLED:
		modes.append("cull_disabled")
	if was.shading_mode == BaseMaterial3D.SHADING_MODE_UNSHADED:
		modes.append("unshaded")
	if was.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_DEPTH_PRE_PASS:
		modes.append("depth_prepass_alpha")
	var places: Dictionary = row["extras"][SAID]
	var code := "shader_type spatial;\nrender_mode %s;\n" % ", ".join(modes)
	for role: String in PICTURES:
		code += "#define %s_LIES %s, %s\n" % [role.to_upper(), FILTERS[was.texture_filter], "repeat_enable" if places.has(role) and places[role][7] else "repeat_disable"]
	if was.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR:
		code += "#define HOLES\n"
	elif was.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED:
		code += "#define SEEN_THROUGH\n"
	if was.normal_enabled and was.normal_texture:
		code += "#define BUMPS\n"

	var material := ShaderMaterial.new()
	material.resource_name = was.resource_name
	material.shader = Shader.new()
	material.shader.code = code + CODE.code
	for role: String in PICTURES:
		var picture: Texture2D = was.get(PICTURES[role])
		if picture == null:
			continue
		material.set_shader_parameter(role, picture)
		if places.has(role):
			var at: Array = places[role]
			material.set_shader_parameter(role + "_at", Basis(Vector3(at[0], at[3], 0), Vector3(at[1], at[4], 0), Vector3(at[2], at[5], 1)))
			material.set_shader_parameter(role + "_set", int(at[6]))
	var glow: Array = row.get("emissiveFactor", [0, 0, 0])
	material.set_shader_parameter("tint", was.albedo_color)
	material.set_shader_parameter("metallic", was.metallic)
	material.set_shader_parameter("roughness", was.roughness)
	material.set_shader_parameter("specular", was.metallic_specular)
	material.set_shader_parameter("height", was.normal_scale)
	material.set_shader_parameter("depth", row.get("occlusionTexture", {}).get("strength", 1.0))
	material.set_shader_parameter("glow", Vector3(glow[0], glow[1], glow[2]) * was.emission_energy_multiplier)
	material.set_shader_parameter("cutoff", was.alpha_scissor_threshold)
	return material
