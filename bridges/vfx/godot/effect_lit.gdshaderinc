// Bodies shaded by the lights of the game. CLEAR: the scene behind them comes through. FOR_SHADOW: only what keeps light away.
#include "effect_common.gdshaderinc"
#include "effect_surface.gdshaderinc"
uniform float roughness;
uniform float metallic;
uniform float clear;
#ifdef CLEAR
#include "effect_behind.gdshaderinc"
#endif
void vertex() {
	vec3 point;
	vec3 normal;
	vec4 state;
	float softness = 0.0;
	float pictures;
	bool flat_lens = PROJECTION_MATRIX[3][3] > 0.5;
	int id = int(INSTANCE_CUSTOM.x + 0.5);
	if (strips) {
		read_strip(id, MODEL_MATRIX, INV_VIEW_MATRIX, flat_lens, vec3(UV2.x, UV.y, UV.x), point, normal, state, pictures);
		at_uv = vec2(UV.x, pictures);
	} else {
		read_instance(id, MODEL_MATRIX, VIEW_MATRIX, INV_VIEW_MATRIX, flat_lens, VERTEX, NORMAL, UV, point, normal, state, softness);
		at_uv = UV;
	}
	shown = state;
	soft = softness;
	world_point = point;
	world_normal = normal;
	VERTEX = (VIEW_MATRIX * vec4(point, 1.0)).xyz;
	NORMAL = normalize((VIEW_MATRIX * vec4(normal, 0.0)).xyz);
}
void fragment() {
	vec3 p = pattern(at_uv, shown.x, shown.y, shown.w);
	// Slopes are taken before any pixel is given up.
	NORMAL = bumped(normalize(NORMAL), VERTEX, p.x, at_uv, shown.x, shown.y, shown.w);
	vec4 state = lut(lut_base, 1, shown.x);
	float solid = smoothstep(0.25, 0.5, p.z) * p.y * state.y * shown.z;
	if (solid < 0.004 + 0.992 * fract(52.9829 * fract(dot(FRAGCOORD.xy, vec2(0.06711056, 0.00583715))))) {
		discard;
	}
#ifdef FOR_SHADOW
	// Light comes through a clear body, so only some of its shadow is there.
	ivec2 cell = ivec2(FRAGCOORD.xy) & ivec2(3);
	ivec2 fine = cell & ivec2(1);
	ivec2 wide = cell >> ivec2(1);
	float order = float(4 * ((fine.x ^ fine.y) * 2 + fine.y) + (wide.x ^ wide.y) * 2 + wide.y);
	if ((order + 0.5) / 16.0 < clear * 0.85) {
		discard;
	}
#else
	float facing_us = abs(dot(NORMAL, VIEW));
	float away = 1.0 - facing_us;
	ALBEDO = paint(p.x * p.y, shown.x, shown.y);
	EMISSION = ALBEDO * (state.x + rim * away * away * away) * intensity;
#ifdef CLEAR
	// The way through a body is longest in its middle.
	vec3 left = pow(max(ALBEDO, vec3(0.001)), vec3(curved ? 0.4 + 1.6 * facing_us : 1.0));
	EMISSION += clear * behind(NORMAL, VIEW, roughness, -VERTEX.z, SCREEN_UV, FRAGCOORD.xy, VIEWPORT_SIZE, PROJECTION_MATRIX)
		* left * (1.0 - (0.04 + 0.96 * pow(away, 5.0)) * (1.0 - roughness));
	ALBEDO *= 1.0 - clear;
#endif
	ROUGHNESS = roughness;
	METALLIC = metallic;
#endif
}
