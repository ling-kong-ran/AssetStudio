// The scene behind something clear, from the picture that Godot takes before it draws anything transparent.
uniform sampler2D scene_color : hint_screen_texture, filter_linear, repeat_disable;

// `n` is the normal and `to_eye` the way to the viewer, both in the axes of the camera, `far` the distance from it. `uv` is the place
// on the screen and `pixel` the same in pixels, `size` those of the whole screen.
vec3 behind(vec3 n, vec3 to_eye, float rough, float far, vec2 uv, vec2 pixel, vec2 size, mat4 projection) {
	float facing_us = abs(dot(n, to_eye));
	// Godot's projection has the screen upside down.
	float reach = 0.05 * abs(projection[1][1]) / (projection[3][3] > 0.5 ? 1.0 : max(far, 0.05));
	// Straight through the middle, and the more aside the more the surface turns away: by up to a tenth of a metre.
	vec2 push = clamp(n.xy * (1.0 - facing_us) * 2.0 * reach, vec2(-0.12), vec2(0.12));
	vec2 at = uv - vec2(push.x * size.y / size.x, -push.y);
	vec3 seen = vec3(0.0);
	float wide = rough * rough * reach;
	float turned = TAU * fract(52.9829 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
	for (int i = 0; i < 8; i++) {
		float angle = 2.39996323 * float(i) + turned;
		vec2 aside = wide * sqrt((float(i) + 0.5) / 8.0) * vec2(cos(angle) * size.y / size.x, sin(angle));
		seen += textureLod(scene_color, clamp(at + aside, vec2(0.0), vec2(1.0)), 0.0).rgb;
	}
	return seen / 8.0;
}
