// Layers that shine or cover: premultiplied, so that both kinds blend in one state.
shader_type spatial;
render_mode unshaded, blend_premul_alpha, depth_draw_never, cull_disabled, skip_vertex_transform, shadows_disabled, fog_disabled;
#include "effect_common.gdshaderinc"
#include "effect_depth.gdshaderinc"
#include "effect_surface.gdshaderinc"
uniform bool covers;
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
		read_instance(id, VERTEX_ID, MODEL_MATRIX, VIEW_MATRIX, INV_VIEW_MATRIX, flat_lens, VERTEX, NORMAL, UV, point, normal, state, softness);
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
	vec3 pigment;
	vec3 p = sample_surface(at_uv, shown.x, shown.y, shown.w, pigment);
	vec4 state = lut(lut_base, 1, shown.x);
	float alpha = p.x * p.y * state.y * shown.z;
	if (soft > 0.0) {
		alpha *= clamp((VERTEX.z - scene_z(SCREEN_UV, INV_PROJECTION_MATRIX)) / soft, 0.0, 1.0);
	}
	if (alpha <= 0.00002) {
		discard;
	}
	float away = 1.0 - abs(dot(normalize(NORMAL), VIEW));
	float power = (state.x + rim * away * away * away) * intensity;
	ALBEDO = pigment * paint(p.x * p.y, shown.x, shown.y, at_uv.x, away) * power * alpha;
	ALPHA = covers ? alpha : 0.0;
}
