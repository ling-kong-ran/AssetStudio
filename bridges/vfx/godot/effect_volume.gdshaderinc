// What gas with a skin (SKIN) and without one have in common.
#include "effect_common.gdshaderinc"
#include "effect_depth.gdshaderinc"
#ifdef SKIN
#include "effect_behind.gdshaderinc"
uniform float skin;
varying flat mat3 box_turn;
#else
const float skin = 0.0;
#endif
uniform sampler3D gas_a : filter_linear, repeat_disable;
uniform sampler3D gas_b : filter_linear, repeat_disable;
uniform sampler3D lattice : filter_linear, repeat_enable;
uniform float gas_mix;
uniform float param;
uniform float detail;
uniform float detail_scale;
uniform float loop_seconds;
uniform float step_share;
uniform int field;
uniform int ramp_base;
uniform vec3 drift;
uniform vec3 key_direction;
uniform vec3 key_color;
uniform vec3 ambient;
varying vec3 eye;
varying vec3 ray;
varying vec3 metres;
varying vec3 key_box;
varying vec3 lamp_box;
varying vec2 depths;
varying flat vec4 dose;
varying flat vec3 smoke_color;
varying flat vec3 glow;
varying flat vec4 lamp;
varying flat vec2 shown;
const float SKIN_FROM = 0.3; // so much of a fluid makes a liquid's skin: thin sheets do not fill their voxels

void vertex() {
	int id = int(INSTANCE_CUSTOM.x + 0.5);
	int a = row_at(frame_a, id);
	int b = row_at(frame_b, id);
	vec4 pa = texel(a);
	vec4 pb = texel(b);
	vec4 sa = texel(a + 2);
	float f = joined(pa.w, pb.w) ? fraction : 0.0;
	vec3 centre = mix(pa.xyz, pb.xyz, f);
	vec3 scale = mix(sa.xyz, texel(b + 2).xyz, f);
	vec4 q = between(texel(a + 1), texel(b + 1), f);
	float life = age_between(pa.w, pb.w);
	shown = vec2(presence(life, sa.w), fract(float(id) * 0.618034));
	dose = mix(texel(a + 3), texel(b + 3), f);
	vec4 smoke = mix(texel(a + 4), texel(b + 4), f);
	vec4 shine = mix(texel(a + 6), texel(b + 6), f);
	smoke_color = smoke.rgb * tint;
	glow = vec3(dose.y, smoke.w, shine.w);
	vec4 at = mix(texel(a + 5), texel(b + 5), f);
	lamp = vec4(shine.rgb * tint, at.w);
	mat3 r = mat3(turn(q, vec3(1.0, 0.0, 0.0)), turn(q, vec3(0.0, 1.0, 0.0)), turn(q, vec3(0.0, 0.0, 1.0)));
	mat4 box = MODEL_MATRIX * mat4(vec4(r[0] * scale.x, 0.0), vec4(r[1] * scale.y, 0.0), vec4(r[2] * scale.z, 0.0), vec4(centre, 1.0));
	metres = vec3(length(box[0].xyz), length(box[1].xyz), length(box[2].xyz));
	mat4 local_view = VIEW_MATRIX * box;
	mat4 view_to_box = inverse(local_view);
	vec3 from = PROJECTION_MATRIX[3][3] > 0.5
		? VERTEX + view_to_box[2].xyz * 4.0 * max(metres.x, max(metres.y, metres.z)) : view_to_box[3].xyz;
	eye = from + 0.5;
	ray = VERTEX - from;
	mat3 axes = mat3(box[0].xyz / metres.x, box[1].xyz / metres.y, box[2].xyz / metres.z);
	key_box = transpose(axes) * normalize(key_direction);
#ifdef SKIN
	box_turn = mat3(VIEW_MATRIX) * axes;
#endif
	lamp_box = transpose(r) * (at.xyz - centre) * length(MODEL_MATRIX[0].xyz);
	depths = vec2((local_view * vec4(from, 1.0)).z, (local_view * vec4(ray, 0.0)).z);
	VERTEX = shown.x > 0.0 && min(metres.x, min(metres.y, metres.z)) > 0.0001
		? (local_view * vec4(VERTEX, 1.0)).xyz : vec3(0.0, 0.0, 1000000.0);
}

vec4 swell(vec3 w) {
	vec4 a = textureLod(lattice, w, 0.0) - 0.5;
	vec4 b = textureLod(lattice, w * 2.03 + 0.05 * a.xyz + 0.31, 0.0) - 0.5;
	vec4 c = textureLod(lattice, w * 4.01 + 0.07 * b.xyz + 0.05 * a.yzx + 0.67, 0.0) - 0.5;
	vec4 d = textureLod(lattice, w * 8.05 + 0.09 * c.xyz + 0.13, 0.0) - 0.5;
	return a + 0.6 * b + 0.36 * c + 0.2 * d;
}
vec4 turbulence(vec3 p, vec3 size, float seed) {
	float speed = length(drift);
	float drawn = 0.3 * speed / (1.0 + 0.3 * speed);
	vec3 way = speed > 0.0 ? drift / speed : vec3(0.0, 1.0, 0.0);
	vec3 m = (p - 0.5) * size;
	m -= way * dot(m, way) * drawn;
	vec3 w = m * detail_scale / 34.0 + seed;
	vec3 move = drift * (1.0 - drawn) * detail_scale / 34.0;
	vec4 n = swell(w - move * seconds);
	if (loop_seconds <= 0.0 || speed == 0.0) {
		return n;
	}
	float k = seconds / loop_seconds;
	return mix(n, swell(w - move * (seconds - loop_seconds)), k) / sqrt(k * k + (1.0 - k) * (1.0 - k));
}
float tongues(vec3 p, vec3 size, float seed) {
	vec3 w = vec3((p.xz - 0.5) * size.xz * detail_scale * 0.55 / 34.0, 0.0) + seed * 1.7;
	float rate = length(drift) * detail_scale * 0.3 / 34.0;
	float a = textureLod(lattice, w + vec3(0.0, 0.0, seconds * rate), 0.0).x - 0.5;
	if (loop_seconds > 0.0) {
		float k = seconds / loop_seconds;
		float b = textureLod(lattice, w + vec3(0.0, 0.0, (seconds - loop_seconds) * rate), 0.0).x - 0.5;
		a = mix(a, b, k) / sqrt(k * k + (1.0 - k) * (1.0 - k));
	}
	vec2 c = (p.xz - 0.5) * 2.0;
	return 1.0 - detail * clamp(0.42 - a * 1.3 + 0.3 * dot(c, c), 0.0, 0.85);
}
float depth_in(vec3 q, float reach) {
	vec3 c = (q - 0.5) * 2.0;
	if (field == 1) {
		float r = length(c);
		return min(1.0 - r, param > 0.0 ? (r - param) / max(0.05, 1.0 - param) * 2.0 + 0.15 : 1.0);
	}
	if (field == 2) {
		float wide = mix(1.0, param, clamp(q.y, 0.0, 1.0)) * 0.8;
		return min(1.0 - length(c.xz) / max(wide, 0.05), min((reach - q.y) * 1.1, q.y * 12.0 + 0.1));
	}
	if (field == 3) {
		return min((1.0 - length(c.xz)) * 2.4, (1.0 - q.y) / param);
	}
	return 1.0 - length(vec2((length(c.xz) - 1.0 + param * 0.5) / (param * 0.5), c.y));
}
vec3 gas_at(vec3 p, vec4 n, float reach) {
	vec3 q = p + n.xyz * detail * 0.15 * smoothstep(vec3(0.0), vec3(0.08), min(p, 1.0 - p));
	if (field == 0) {
		vec3 g = mix(textureLod(gas_a, q.xzy, 0.0).rgb, textureLod(gas_b, q.xzy, 0.0).rgb, gas_mix);
		return vec3(g.rg * max(0.0, 1.0 + n.w * detail * 0.9), g.b);
	}
	float speed = length(drift);
	float down = speed > 0.0 ? clamp(dot((p - 0.5) * 2.0, drift / speed), -1.0, 1.0) * min(1.0, speed * 0.5) : 0.0;
	float d = depth_in(q, reach);
	float torn = detail * (1.0 + 0.6 * down);
	float thick = clamp(d * 1.6 + n.w * torn * 1.7 * (1.2 - d) - torn * 0.22, 0.0, 1.0) * smoothstep(0.0, 0.16, depth_in(p, 1.0));
	return vec3(thick, thick, 1.0);
}

// How far it is at least from a point of the box to the nearest gas, in box lengths. A recording keeps it beside the gas;
// detail displaces what is seen by a little more than its strength at most.
float empty_around(vec3 p) {
	if (field == 0) {
		return min(textureLod(gas_a, p.xzy, 0.0).a, textureLod(gas_b, p.xzy, 0.0).a) - detail * 0.16;
	}
	return depth_in(p, 1.0) > 0.0 ? 0.0 : 0.000001;
}

// What the skin of a fluid mirrors: the key light, the lamp of the layer and what is around. `n` is its normal, `to_eye` the way to
// the viewer, both in metres of the box; `from_key` and `from_lamp` what arrives of the two.
vec3 mirrored(vec3 n, vec3 to_eye, vec3 to_key, vec3 from_key, vec3 to_lamp, vec3 from_lamp, out float share) {
	// At its outline a skin of voxels has no exact slope, so it never mirrors all of what comes.
	float facing_us = clamp(dot(n, to_eye), 0.15, 1.0);
	float a = skin * skin;
	float sharp = max(a * a, 0.0004);
	share = (0.02 + 0.98 * pow(1.0 - facing_us, 5.0)) * (1.0 - 0.7 * skin);
	vec3 sum = ambient * mix(0.6, 1.4, smoothstep(-0.1 - skin, 0.1 + skin, reflect(-to_eye, n).y)) * share;
	for (int i = 0; i < 2; i++) {
		vec3 l = i == 0 ? to_key : to_lamp;
		vec3 h = normalize(l + to_eye);
		float nl = clamp(dot(n, l), 0.0, 1.0);
		float nh = clamp(dot(n, h), 0.0, 1.0);
		float lh = clamp(dot(l, h), 0.0, 1.0);
		float d = nh * nh * (sharp - 1.0) + 1.0;
		sum += (i == 0 ? from_key : from_lamp) * min(sharp / (d * d), 200.0) * 0.25 / max(lh * lh, 0.1) * (0.02 + 0.98 * pow(1.0 - lh, 5.0)) * nl;
	}
	return sum;
}

void fragment() {
	vec3 way = mix(ray, vec3(0.0000001), lessThan(abs(ray), vec3(0.0000001)));
	vec3 t0 = -eye / way;
	vec3 t1 = (1.0 - eye) / way;
	vec3 lo = min(t0, t1);
	vec3 hi = max(t0, t1);
	float start = max(0.0, max(lo.x, max(lo.y, lo.z)));
	float stop = min(hi.x, min(hi.y, hi.z));
	if (depths.y < -0.000001) {
		stop = min(stop, (scene_z(SCREEN_UV, INV_PROJECTION_MATRIX) - depths.x) / depths.y);
	}
	if (stop <= start) {
		discard;
	}
	float along = length(ray * metres) * (stop - start);
	float finest = min(metres.x, min(metres.y, metres.z));
	// The less light gas gives and takes on the way through, the fewer steps show it as well.
	float strength = finest * (dose.z * max(glow.r, max(glow.g, glow.b)) * intensity + 0.2 * dose.w);
	float count = clamp(ceil(along / finest * clamp(24.0 + 24.0 * strength, 24.0, 72.0) * step_share), 8.0, 150.0);
	float dt = (stop - start) / count;
	float thickness = along / (stop - start);
	// Another beginning in every frame: what one leaves of a pattern the next one fills.
	float jitter = fract(52.9829 * fract(dot(FRAGCOORD.xy, vec2(0.06711056, 0.00583715))) + floor(seconds * 30.0 + 0.5) * 0.618034);
	float clear = 1.0;
	float before = 0.0;
	float before_at = start;
	vec3 skin_normal = vec3(0.0); // of the skin that is seen first
	float skin_far = 0.0;
	vec3 light = vec3(0.0);
	vec3 key = key_box / metres;
	float at = start;
	float stride = dt * max(jitter, 0.05);
	float step_length = length(ray) * dt;
	bool within = false;
	for (int i = 0; i < 220; i++) {
		if (at >= stop || clear < 0.008) {
			break;
		}
		stride = min(stride, stop - at);
		float middle = at + stride * 0.5;
		vec3 p = eye + ray * middle;
		float far_off = within ? 0.0 : empty_around(p);
		if (far_off > 0.0) {
			at += stride + floor(far_off / step_length) * dt;
			stride = dt;
			before = 0.0;
			before_at = at;
			continue;
		}
		vec4 n = turbulence(p, metres, shown.y);
		float reach = field == 2 ? tongues(p, metres, shown.y) : 1.0;
		vec3 gas = gas_at(p, n, reach);
		float heat = clamp(gas.r, 0.0, 1.0);
		float fire = dose.z * smoothstep(0.0, 0.8, heat);
		float smoke = skin > 0.0 && gas.g < SKIN_FROM ? 0.0 : dose.w * gas.g;
		float total = fire + smoke;
		within = total >= 0.003;
		float depth = total * stride * thickness;
		if (depth > 0.2 && stride > dt * 0.04) {
			stride *= 0.5;
			continue;
		}
		at += stride;
		stride = i == 0 || depth < 0.01 ? dt : depth < 0.08 ? min(dt, stride * 2.0) : stride;
		if (!within) {
			before = gas.g;
			before_at = middle;
			continue;
		}
		if (skin > 0.0 && before < SKIN_FROM && gas.g >= SKIN_FROM) {
			// Where the ray enters the fluid. The slope is taken over more than a voxel, or its cells would be seen.
			middle = mix(before_at, middle, (SKIN_FROM - before) / (gas.g - before));
			p = eye + ray * middle;
			vec3 e = vec3(0.012 * finest) / metres;
			vec3 rise = vec3(gas_at(p + vec3(e.x, 0.0, 0.0), n, reach).g - gas_at(p - vec3(e.x, 0.0, 0.0), n, reach).g,
				gas_at(p + vec3(0.0, e.y, 0.0), n, reach).g - gas_at(p - vec3(0.0, e.y, 0.0), n, reach).g,
				gas_at(p + vec3(0.0, 0.0, e.z), n, reach).g - gas_at(p - vec3(0.0, 0.0, e.z), n, reach).g);
			vec3 to_eye = -normalize(ray * metres);
			vec3 to_lamp = lamp_box - (p - 0.5) * metres;
			vec3 surface = length(rise) > 0.0001 ? -normalize(rise) : to_eye;
			float d2 = dot(to_lamp, to_lamp);
			float window = clamp(1.0 - d2 * d2 / pow(max(lamp.w, 0.01), 4.0), 0.0, 1.0);
			float share;
			vec3 shine = mirrored(surface, to_eye, normalize(key_box), key_color * gas.b,
				to_lamp / max(sqrt(d2), 0.001), lamp.rgb * intensity / max(d2, 0.09) * window * window * 0.32, share);
			light += clear * shine;
			clear *= 1.0 - share;
			if (skin_far == 0.0) {
				skin_normal = surface;
				skin_far = max(-depths.x - depths.y * middle, 0.05);
			}
		}
		before = gas.g;
		before_at = middle;
		vec3 source = vec3(0.0);
		if (fire > 0.0) {
			source += fire * lut(ramp_base, 0, heat).rgb * tint * glow * intensity * mix(0.05, 1.0, heat * heat);
		}
		if (smoke > 0.0) {
			vec3 arrive = ambient;
			if (any(greaterThan(key_color, vec3(0.0)))) {
				float near = gas_at(p + key * 0.09 * finest, n, reach).g;
				float far = gas_at(p + key * 0.28 * finest, n, reach).g;
				arrive += key_color * exp(-(near + 2.0 * far) * dose.w * 0.1 * finest) * mix(0.35, 1.0, gas.b);
			}
			vec3 to_lamp = lamp_box - (p - 0.5) * metres;
			// What shines is a body, not a point: gas beside it must not burn out in a bright ball.
			float wide = max(0.3, lamp.w * 0.1);
			float d2 = dot(to_lamp, to_lamp) + wide * wide;
			float window = clamp(1.0 - d2 * d2 / pow(max(lamp.w, 0.01), 4.0), 0.0, 1.0);
			if (window > 0.0 && any(greaterThan(lamp.rgb, vec3(0.0)))) {
				vec3 l = to_lamp / sqrt(d2) / metres;
				float through = gas_at(p + l * 0.12 * finest, n, reach).g + gas_at(p + l * 0.3 * finest, n, reach).g;
				arrive += lamp.rgb * intensity / d2 * window * window * 0.32 * mix(0.12, 1.0, exp(-through * dose.w * 0.16 * finest));
			}
			source += smoke * smoke_color * arrive;
		}
		float kept = exp(-depth);
		light += clear * (1.0 - kept) * source / total;
		clear *= kept;
	}
#ifdef SKIN
	if (skin_far > 0.0) {
		light += clear * behind(box_turn * skin_normal, VIEW, skin, skin_far, SCREEN_UV, FRAGCOORD.xy, VIEWPORT_SIZE, PROJECTION_MATRIX);
		clear = 0.0;
	}
#endif
	float cover = (1.0 - clear) * shown.x;
	if (cover < 0.002) {
		discard;
	}
	ALBEDO = light * shown.x;
	ALPHA = cover;
}
