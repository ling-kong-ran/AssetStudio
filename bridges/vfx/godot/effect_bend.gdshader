// Layers that move the picture behind them. Godot takes that picture before it draws anything transparent.
shader_type spatial;
render_mode unshaded, depth_draw_never, cull_disabled, skip_vertex_transform, shadows_disabled, fog_disabled;
#include "effect_common.gdshaderinc"
#include "effect_depth.gdshaderinc"
#include "effect_surface.gdshaderinc"
uniform sampler2D scene_color : hint_screen_texture, filter_linear, repeat_disable;
varying float reach;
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
	reach = 0.05 * PROJECTION_MATRIX[1][1] / (flat_lens ? 1.0 : max(-VERTEX.z, 0.05));
}
void fragment() {
	vec3 p = pattern(at_uv, shown.x, shown.y, shown.w);
	vec4 state = lut(lut_base, 1, shown.x);
	float alpha = p.x * p.y * state.y * shown.z;
	// Screen y grows downward here, so the slope along it is turned round.
	vec2 slope = vec2(dFdx(p.x), -dFdy(p.x));
	float pixel = max(length(dFdx(world_point)), length(dFdy(world_point)));
	if (soft > 0.0) {
		alpha *= clamp((VERTEX.z - scene_z(SCREEN_UV, INV_PROJECTION_MATRIX)) / soft, 0.0, 1.0);
	}
	if (alpha <= 0.00002) {
		discard;
	}
	float away = 1.0 - abs(dot(normalize(NORMAL), VIEW));
	float power = (state.x + rim * away * away * away) * intensity;
	float steep = length(slope);
	vec2 push = steep > 0.000001 ? -slope / steep * min(1.0, 0.5 * steep / max(pixel, 0.000001)) : vec2(0.0);
	if (curved) {
		// The last bit before the outline fades, or the body would show as a cut-out.
		push += normalize(NORMAL).xy * away * (1.0 - smoothstep(0.65, 1.0, away));
	}
	push = clamp(push * alpha * power * reach, vec2(-0.12), vec2(0.12));
	vec2 at = SCREEN_UV - vec2(push.x * VIEWPORT_SIZE.y / VIEWPORT_SIZE.x, -push.y);
	ALBEDO = textureLod(scene_color, clamp(at, vec2(0.0), vec2(1.0)), 0.0).rgb;
	ALPHA = clamp(alpha * 8.0, 0.0, 1.0);
}
