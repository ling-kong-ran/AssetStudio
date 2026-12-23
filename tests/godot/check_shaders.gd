extends SceneTree
# Compiles every shader of a folder and prints how many uniforms each one has.
func _init():
	var folder: String = OS.get_cmdline_user_args()[0]
	for file in DirAccess.get_files_at(folder):
		if file.ends_with(".gdshader"):
			var shader: Shader = load(folder + "/" + file)
			print("SHADER ", file, " ", shader.get_shader_uniform_list().size())
	quit()
