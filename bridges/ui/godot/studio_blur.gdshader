shader_type canvas_item;
// What lies behind, blurred; the shape and its opacity come from the style that is drawn with it.

uniform sampler2D behind : hint_screen_texture, repeat_disable, filter_linear_mipmap;
uniform float radius : hint_range(0.0, 200.0) = 8.0; // standard deviation in px of the interface

const int TAPS = 40;

void fragment() {
	// How large a px of the interface is on the screen.
	float grown = 1.0 / max(length(vec2(dFdx(VERTEX.x), dFdx(VERTEX.y))), 0.0001);
	float reach = radius * grown;
	float detail = max(0.0, log2(reach * 2.5 / sqrt(float(TAPS)) + 0.0001));
	vec3 sum = vec3(0.0);
	float all = 0.0;
	for (int i = 0; i < TAPS; i++) {
		float r = 2.5 * sqrt((float(i) + 0.5) / float(TAPS));
		float angle = float(i) * 2.39996323;
		float weight = exp(-0.5 * r * r);
		sum += weight * textureLod(behind, SCREEN_UV + vec2(cos(angle), sin(angle)) * r * reach * SCREEN_PIXEL_SIZE, detail).rgb;
		all += weight;
	}
	COLOR = vec4(sum / all, COLOR.a);
}
