// Port of the workshop ray-marcher in src/vfxVolume.ts. Keep the constants in step.
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_back, shadows_disabled, fog_disabled;

uniform highp sampler3D first : filter_linear, repeat_disable;
uniform highp sampler3D second : filter_linear, repeat_disable;
uniform highp sampler3D noise_grid : filter_linear, repeat_enable;
uniform sampler2D depth_texture : hint_depth_texture, repeat_disable, filter_nearest;
uniform float fraction;
uniform float time;
uniform float ignition;
uniform float smoke_cover;
uniform float variation;
uniform float strength = 1.0;
uniform float steps = 48.0;
uniform float amount = 1.0;
uniform bool fire;
uniform bool burst;
uniform bool fog_bank;
uniform bool band;
uniform bool depth_clip = true;
// Linear colours. key_world points toward the main directional light.
uniform vec3 tint = vec3(1.0);
uniform vec3 key_world = vec3(-0.54, 1.0, 0.68);
uniform vec3 key_color = vec3(1.0);
// Smoke colour multipliers of the volume (manifest `smoke`).
uniform vec3 smoke_shade = vec3(1.0);
uniform vec4 output_tint = vec4(1.0);

varying vec3 entry;
varying vec3 ray;
varying vec3 key;

void vertex() {
	entry = VERTEX + 0.5;
	mat4 view_to_box = inverse(MODELVIEW_MATRIX);
	ray = PROJECTION_MATRIX[3][3] != 0.0 ? -view_to_box[2].xyz : VERTEX - view_to_box[3].xyz;
	key = normalize(mat3(inverse(MODEL_MATRIX)) * key_world);
}

vec3 gas_at(vec3 p) {
	return mix(textureLod(first, p.xzy, 0.0).rgb, textureLod(second, p.xzy, 0.0).rgb, fraction);
}

void fragment() {
	vec3 rd = normalize(ray);
	vec3 distance_to_exit = mix((mix(vec3(0.0), vec3(1.0), step(0.0, rd)) - entry) / rd, vec3(2.0), lessThan(abs(rd), vec3(1e-6)));
	float chord = min(distance_to_exit.x, min(distance_to_exit.y, distance_to_exit.z));
	if (depth_clip) {
		// Stop the march at opaque scene geometry, so the gas meets it softly.
		float depth = texture(depth_texture, SCREEN_UV).r;
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
		vec3 ndc = vec3(SCREEN_UV, depth) * 2.0 - 1.0;
#else
		vec3 ndc = vec3(SCREEN_UV * 2.0 - 1.0, depth);
#endif
		vec4 scene = INV_PROJECTION_MATRIX * vec4(ndc, 1.0);
		float rate = (mat3(VIEW_MATRIX * MODEL_MATRIX) * rd).z;
		if (rate < -1e-6) chord = min(chord, (scene.z / scene.w - VERTEX.z) / rate);
	}
	if (chord < 0.001) discard;
	float jitter = 0.42 + 0.16 * fract(52.982 * fract(dot(FRAGCOORD.xy, vec2(0.06711056, 0.00583715))));
	float ds = chord / ceil(chord * steps);
	float opacity = 0.0;
	vec3 radiance = vec3(0.0);
	vec3 edge = tint * tint;
	vec3 coal = edge * edge;
	vec3 hot = vec3(0.98, 0.81, 0.23) + max(0.0, tint.b - tint.r) * vec3(0.1, 1.2, 0.45);
	vec3 base = mix(vec3(0.23, 0.285, 0.41), tint, 0.54) * smoke_shade;
	float transmission = 1.0;
	float rim = pow(max(0.0, dot(rd, key)), 3.0);
	for (int i = 0; i < 384; i++) {
		if (float(i) * ds >= chord || transmission < 0.006) break;
		vec3 p = entry + rd * ((float(i) + jitter) * ds);
		if (band) p.xz = (p.xz - 0.5) * 0.68 + 0.5;
		vec3 w = p * vec3(0.75, 0.44, 0.75) - vec3(0.0, time, 0.0);
		if (burst) {
			vec3 radial = p - vec3(0.5, 0.18 + 0.33 * time, 0.5);
			w = radial * (0.54 + 0.48 * exp(-5.0 * time));
		}
		w.x += variation;
		if (fog_bank) w = p * vec3(0.22, 0.6, 0.31) - vec3(time, 0.0, 0.0);
		vec4 fine = textureLod(noise_grid, w, 0.0) - 0.5;
		vec4 micro = textureLod(noise_grid, w * 2.0 + 0.058 * fine.xyz, 0.0) - 0.5;
		vec4 grain = textureLod(noise_grid, w * 4.0 + 0.076 * micro.xyz + 0.11 * fine.xyz, 0.0) - 0.5;
		vec3 warp = fine.xyz + 0.51 * micro.xyz + 0.25 * grain.xyz;
		vec3 margin = min(p, 1.0 - p);
		vec3 q = p + warp * (burst ? 0.11 : 0.06) * smoothstep(vec3(0.0), vec3(0.075), margin);
		if (fog_bank) {
			q.y = p.y + 0.084 * sin(16.0 * p.x + 6.283 * time + 2.0 * fine.w);
			q.xz += fine.xy * 0.12;
		} else if (fire && !burst) {
			q.xz = (q.xz - 0.5) * (0.93 + 0.69 * p.y) + 0.5;
		}
		vec3 gas = gas_at(q);
		if (max(gas.r, gas.g) < 0.006) continue;
		float turbulence = fine.w + 0.58 * micro.w + 0.34 * grain.w;
		float heat = gas.r * max(0.0, 1.0 + turbulence * 0.94);
		float soot = gas.g * max(0.0, 1.0 + 0.74 * turbulence);
		vec3 source;
		float density;
		float cover = 0.0;
		if (fire) {
			float h = max(0.0, heat - (burst ? 0.08 : 0.036));
			float front = smoothstep(0.04, 0.17, h) * (1.0 - smoothstep(0.17, 0.32, h));
			density = 11.0 * h + 9.0 * smoothstep(0.08, 0.38, h) + 5.0 * front;
			float core = smoothstep(0.44, 1.0, h);
			source = mix(coal * 0.6, edge * 5.8, smoothstep(0.065, 0.5, h));
			source += core * core * (tint * 5.0 + hot * 2.35) + edge * front * 1.55;
			if (!burst) source *= 0.43 + 0.57 * smoothstep(0.006, 0.085, p.y);
			if (burst) cover = smoke_cover * max(0.0, soot - 1.08 * heat) * 98.0;
		} else {
			density = (fog_bank ? 7.5 : 36.0) * soot;
			vec3 near_light = gas_at(q + key * 0.021);
			float through = near_light.g + gas_at(q + key * 0.081).g;
			float shadow = 0.35 * gas.b + 0.65 * exp(-3.4 * through);
			source = base * (0.014 + key_color * (shadow * shadow * (1.48 + 0.59 * rim)));
			if (fog_bank) source = tint * (0.5 + key_color * (0.48 * shadow));
			vec3 bounce = tint / max(0.01, max(max(tint.r, tint.g), tint.b));
			source += ignition * bounce * bounce * (0.17 * heat * heat + 0.06 * near_light.r + 0.002) * (1.0 - shadow * 0.75);
		}
		float extinction = density * amount + cover;
		float absorption = 1.0 - exp(-extinction * ds);
		float visible = transmission * absorption * density * amount / max(0.0001, extinction);
		transmission *= 1.0 - absorption;
		radiance += visible * source;
		opacity += visible;
	}
	if (opacity < 0.002) discard;
	vec3 output_color = radiance / opacity;
	if (fire) {
		output_color = 1.0 - exp(-output_color * (0.24 + 0.76 * opacity));
		opacity = opacity * inversesqrt(0.022 + 0.978 * opacity);
	}
	output_color *= output_tint.rgb;
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
	// Compatibility shades in sRGB and writes ALBEDO unchanged, like the workshop's output.
	output_color = mix(12.92 * output_color, 1.055 * pow(output_color, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), output_color));
#endif
	ALBEDO = output_color;
	ALPHA = clamp(opacity * strength * output_tint.a, 0.0, 1.0);
}
