// Solid bodies, shaded by the lights of the game.
shader_type spatial;
render_mode cull_disabled, skip_vertex_transform, specular_schlick_ggx;
#include "effect_common.gdshaderinc"
#include "effect_surface.gdshaderinc"
uniform float roughness;
uniform float metallic;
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
	vec4 state = lut(lut_base, 1, shown.x);
	float solid = smoothstep(0.25, 0.5, p.z) * p.y * state.y * shown.z;
	if (solid < 0.004 + 0.992 * fract(52.9829 * fract(dot(FRAGCOORD.xy, vec2(0.06711056, 0.00583715))))) {
		discard;
	}
	float away = 1.0 - abs(dot(normalize(NORMAL), VIEW));
	ALBEDO = paint(p.x * p.y, shown.x, shown.y);
	EMISSION = ALBEDO * (state.x + rim * away * away * away) * intensity;
	ROUGHNESS = roughness;
	METALLIC = metallic;
}
