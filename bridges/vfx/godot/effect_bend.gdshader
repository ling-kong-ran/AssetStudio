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
		read_instance(id, VERTEX_ID, MODEL_MATRIX, VIEW_MATRIX, INV_VIEW_MATRIX, flat_lens, VERTEX, NORMAL, UV, point, normal, state, softness);
		at_uv = UV;
	}
	shown = state;
	soft = softness;
	world_point = point;
	world_normal = normal;
	VERTEX = (VIEW_MATRIX * vec4(point, 1.0)).xyz;
	NORMAL = normalize((VIEW_MATRIX * vec4(normal, 0.0)).xyz);
	reach = 0.05 * abs(PROJECTION_MATRIX[1][1]) / (flat_lens ? 1.0 : max(-VERTEX.z, 0.05));
}
void fragment() {
	vec3 p = pattern(at_uv, shown.x, shown.y, shown.w);
	vec4 state = lut(lut_base, 1, shown.x);
	float alpha = p.x * p.y * state.y * shown.z;
	// Screen y grows downward here, so what goes along it is turned round.
	vec2 slope = vec2(dFdx(p.x), -dFdy(p.x));
	vec3 right = dFdx(world_point);
	vec3 up = -dFdy(world_point);
	if (soft > 0.0) {
		alpha *= clamp((VERTEX.z - scene_z(SCREEN_UV, INV_PROJECTION_MATRIX)) / soft, 0.0, 1.0);
	}
	if (alpha <= 0.00002) {
		discard;
	}
	float away = 1.0 - abs(dot(normalize(NORMAL), VIEW));
	float power = (state.x + rim * away * away * away) * intensity;
	float steep = length(slope);
	vec2 way = steep > 0.000001 ? slope / steep : vec2(0.0);
	// Metres of the surface that a pixel takes on the way up the pattern: seen from its side the surface has less room to move things.
	float pixel = max(length(right * way.x + up * way.y), 0.000001);
	// No farther than to the crest of the pattern, or what lies there would show on both sides of it.
	vec2 push = -way / VIEWPORT_SIZE.y * min(0.1 * alpha * power * min(1.0, 0.5 * steep / pixel) / pixel, max(0.0, 1.0 - p.x) / max(steep, 0.000001));
	if (curved) {
		// The last bit before the outline fades, or the body would show as a cut-out.
		push += (VIEW_MATRIX * vec4(normalize(world_normal), 0.0)).xy * away * (1.0 - smoothstep(0.65, 1.0, away)) * alpha * power * reach;
	}
	push = clamp(push, vec2(-0.12), vec2(0.12));
	vec2 at = SCREEN_UV - vec2(push.x * VIEWPORT_SIZE.y / VIEWPORT_SIZE.x, -push.y);
	ALBEDO = textureLod(scene_color, clamp(at, vec2(0.0), vec2(1.0)), 0.0).rgb;
	ALPHA = clamp(alpha * 8.0, 0.0, 1.0);
}
