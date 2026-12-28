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
uniform sampler2D metal_rough : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 metal_rough_u;
uniform vec4 metal_rough_v;
uniform sampler2D detail_normal : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 detail_normal_u;
uniform vec4 detail_normal_v;
uniform sampler2D occlusion : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 occlusion_u;
uniform vec4 occlusion_v;
vec2 material_uv(vec2 warped, float life, vec4 row_u, vec4 row_v) {
	vec3 base = vec3(warped.x, 1.0 - warped.y, 1.0);
	vec2 cell = vec2(dot(base, row_u.xyz), dot(base, row_v.xyz));
	if (mapping > 0) {
		cell.y = 1.0 - cell.y;
		cell = mapped(cell, lut(lut_base, 2, life), lut(lut_base, 3, life).x);
		cell.y = 1.0 - cell.y;
	}
	return cell;
}
vec2 wrapped_cell(vec2 cell, vec4 row_v) {
	return row_v.w > 0.0 ? fract(cell) : clamp(cell, vec2(0.0), vec2(1.0));
}
vec2 material_factors(vec2 warped, float life) {
	if (metal_rough_u.w == 0.0) return vec2(1.0);
	vec2 cell = material_uv(warped, life, metal_rough_u, metal_rough_v);
	return textureGrad(metal_rough, wrapped_cell(cell, metal_rough_v), dFdx(cell), dFdy(cell)).gb;
}
float surface_occlusion(vec2 warped, float life) {
	if (occlusion_u.w == 0.0) return 1.0;
	vec2 cell = material_uv(warped, life, occlusion_u, occlusion_v);
	return mix(1.0, textureGrad(occlusion, wrapped_cell(cell, occlusion_v), dFdx(cell), dFdy(cell)).r, occlusion_u.w);
}
vec3 surface_normal(vec3 n, vec3 at, vec2 warped, float life) {
	float gain = detail_normal_u.w;
	if (gain == 0.0) return n;
	vec2 cell = material_uv(warped, life, detail_normal_u, detail_normal_v);
	vec2 dx = dFdx(cell), dy = dFdy(cell);
	vec3 px = dFdx(at), py = dFdy(at);
	vec3 delta = textureGrad(detail_normal, wrapped_cell(cell, detail_normal_v), dx, dy).rgb * 2.0 - 1.0;
	// Derive the tangent and handedness from the deformed surface, before wrapping at seams.
	// glTF's +Y tangent points towards decreasing V. Project onto the bumped normal plane.
	vec3 t = px * dy.y - py * dx.y, b = px * dy.x - py * dx.x;
	t -= n * dot(n, t);
	vec3 other = cross(n, t);
	float area = sign(dx.x * dy.y - dx.y * dy.x), sense = sign(dot(other, b));
	float sq = dot(t, t);
	if (sq <= 0.0 || area == 0.0 || sense == 0.0) return n;
	vec3 result = n * delta.z + (t * delta.x + other * (sense * delta.y)) * (area * gain * inversesqrt(sq));
	return dot(result, result) > 0.0 ? normalize(result) : n;
}
void fragment() {
	vec3 pigment;
	vec2 warped;
	vec3 p = sample_warped(at_uv, shown.x, shown.y, shown.w, pigment, warped);
	vec4 finish = material_response(p.x, pigment);
	finish.yz *= material_factors(warped, shown.x);
	float local_roughness = roughness * finish.y;
	// Slopes are taken before any pixel is given up.
	NORMAL = bumped(normalize(NORMAL), VERTEX, finish.x, at_uv, shown.x, shown.y, shown.w);
	NORMAL = surface_normal(NORMAL, VERTEX, warped, shown.x);
#ifndef FOR_SHADOW
	AO = surface_occlusion(warped, shown.x);
#endif
	vec4 state = lut(lut_base, 1, shown.x);
	float solid = (original_color ? p.z : smoothstep(0.25, 0.5, p.z)) * p.y * state.y * shown.z;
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
	ALBEDO = pigment * paint(p.x * p.y, shown.x, shown.y, at_uv.x, away);
	EMISSION = ALBEDO * (state.x * finish.w + rim * away * away * away) * intensity;
#ifdef CLEAR
	// The way through a body is longest in its middle.
	vec3 left = pow(max(ALBEDO, vec3(0.001)), vec3(curved ? 0.4 + 1.6 * facing_us : 1.0));
	EMISSION += clear * behind(NORMAL, VIEW, local_roughness, -VERTEX.z, SCREEN_UV, FRAGCOORD.xy, VIEWPORT_SIZE, PROJECTION_MATRIX)
		* left * (1.0 - (0.04 + 0.96 * pow(away, 5.0)) * (1.0 - local_roughness));
	ALBEDO *= 1.0 - clear;
#endif
	ROUGHNESS = local_roughness;
	METALLIC = metallic * finish.z;
#endif
}
