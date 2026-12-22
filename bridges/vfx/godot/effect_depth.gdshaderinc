// Distance of the solid scene behind a pixel, as a view space z.
uniform sampler2D scene_depth : hint_depth_texture, filter_nearest, repeat_disable;
float scene_z(vec2 uv, mat4 inverse_projection) {
	float depth = textureLod(scene_depth, uv, 0.0).r;
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
	depth = depth * 2.0 - 1.0;
#endif
	vec4 v = inverse_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return v.z / v.w;
}
