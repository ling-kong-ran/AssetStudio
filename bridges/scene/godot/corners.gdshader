shader_type canvas_item;
render_mode blend_disabled, unshaded;
// Less light towards the corners of the picture. The picture below has gone through the curve of the environment (ACES) already;
// here it is taken back to light and through the curve again, so that what is far too bright stays white.

uniform float strength = 0.0;
uniform sampler2D seen : hint_screen_texture, repeat_disable, filter_nearest;

const mat3 BACK = mat3(vec3(1.60475, -0.10208, -0.00327), vec3(-0.53108, 1.10813, -0.07276), vec3(-0.07367, -0.00605, 1.07602));

void fragment() {
	vec2 aside = UV * 2.0 - 1.0;
	float dark = 1.0 + strength * min(1.0, dot(aside, aside) * 0.5);
	vec3 shown = texture(seen, SCREEN_UV).rgb;
	vec3 linear = mix(pow((shown + 0.055) / 1.055, vec3(2.4)), shown / 12.92, lessThan(shown, vec3(0.04045)));
	vec3 y = clamp(inverse(BACK) * linear, 0.0, 1.0);
	vec3 a = 1.0 - 0.983729 * y, b = 0.0245786 - 0.432951 * y, c = -0.000090537 - 0.238081 * y;
	vec3 light = (sqrt(b * b - 4.0 * a * c) - b) / (2.0 * a) / (dark * dark);
	linear = clamp(BACK * ((light * (light + 0.0245786) - 0.000090537) / (light * (0.983729 * light + 0.432951) + 0.238081)), 0.0, 1.0);
	COLOR = vec4(mix(1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055, linear * 12.92, lessThan(linear, vec3(0.0031308))), 1.0);
}
