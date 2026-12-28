// Vertices and patterns of everything that is not a volume.
uniform sampler2D mask : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D noise : filter_linear_mipmap, repeat_enable;
uniform int facing;
uniform bool relief;
uniform ivec3 poses;
uniform bool curved;
uniform bool strips;
uniform bool trail;
uniform int line_base;
uniform int line_sets;
uniform int line_strips;
uniform int line_points;
uniform int line_texels;
uniform int hold;
uniform vec3 normal_axis;
uniform ivec2 held = ivec2(-1, -1);
uniform vec2 held_step = vec2(1.0, 1.0);
uniform float chord;
uniform float metres;
uniform float tile;
uniform int lut_base;
uniform int mapping;
uniform bool original_color;
uniform int color_by;
uniform vec4 noise_channel;
uniform vec2 noise_scale;
uniform vec2 noise_flow;
uniform vec3 sheet;
uniform float noise_amount;
uniform float noise_warp;
uniform float edge;
uniform float rim;
uniform float bump;
uniform int response_channel;
varying vec4 shown; // age, place along the shape, presence, seed
varying vec2 at_uv;
varying vec3 world_point;
varying vec3 world_normal;
varying float soft;

vec2 mapped(vec2 uv, vec4 tr, float angle) {
	vec2 d = uv - 0.5;
	float c = cos(angle), s = sin(angle);
	return vec2(c * d.x + s * d.y, c * d.y - s * d.x) * tr.xy + 0.5 - tr.zw;
}
vec2 frame_corner(float i, vec2 grid) {
	return vec2(mod(i, grid.x), mod(floor(i / grid.x), grid.y)) / grid;
}
float height_channel(vec4 pixel) { return original_color ? pixel.a : pixel.b; }
float height_at(vec2 uv, float life) {
	if (mapping > 0) uv = mapped(uv, lut(lut_base, 2, life), lut(lut_base, 3, life).x);
	if (mapping == 2 && any(greaterThan(abs(uv - 0.5), vec2(0.5)))) {
		return 0.0;
	}
	vec2 cell = vec2(uv.x, 1.0 - uv.y), grid = sheet.xy;
	if (mapping == 1) cell = fract(cell);
	if (grid.x * grid.y < 1.5) return height_channel(textureLod(mask, cell, 0.0));
	float at = life * sheet.z * grid.x * grid.y, i = floor(at);
	vec2 inset = 1.0 / vec2(textureSize(mask, 0));
	cell = clamp(cell / grid, inset, max(inset, 1.0 / grid - inset));
	return height_channel(mix(textureLod(mask, frame_corner(i, grid) + cell, 0.0),
		textureLod(mask, frame_corner(i + 1.0, grid) + cell, 0.0), at - i));
}

void read_instance(int id, int vertex_index, mat4 model, mat4 view, mat4 camera, bool flat_lens, vec3 corner, vec3 corner_normal, vec2 uv,
		out vec3 point, out vec3 normal, out vec4 state, out float softness) {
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
	state = vec4(life, uv.y, presence(life, sa.w), fract(float(id) * 0.618034));
	softness = 0.0;
	float size = 1.0;
	if (facing == 0) {
		if (poses.z > 0) {
			float key = clamp(lut(lut_base, 3, life).w, 0.0, float(poses.z));
			int lo = int(key), hi = min(lo + 1, poses.z);
			int i = poses.x + 2 * (max(0, lo - 1) * poses.y + vertex_index);
			int j = poses.x + 2 * ((hi - 1) * poses.y + vertex_index);
			corner = mix(lo == 0 ? corner : texel(i).xyz, texel(j).xyz, fract(key));
			corner_normal = mix(lo == 0 ? corner_normal : texel(i + 1).xyz, texel(j + 1).xyz, fract(key));
		}
		if (relief) {
			corner.y += height_at(uv, life) * lut(lut_base, 0, life).a;
		}
		point = centre + turn(q, corner * scale);
		normal = turn(q, corner_normal / max(scale, vec3(0.00001)));
		place(model, life * sa.w, point, normal, size);
	} else {
		vec3 axis = turn(q, vec3(0.0, 1.0, 0.0));
		place(model, life * sa.w, centre, axis, size);
		vec3 right = camera[0].xyz;
		vec3 up = camera[1].xyz;
		vec3 back = camera[2].xyz;
		vec2 c = corner.xy * scale.xy * size;
		if (facing == 1) {
			float s = 2.0 * q.z * q.w;
			float k = 1.0 - 2.0 * q.z * q.z;
			c = vec2(k * c.x - s * c.y, s * c.x + k * c.y);
			softness = scale.x * size * 0.3;
		} else {
			// Seen from its end a streak is a dot, never less.
			vec3 to_eye = flat_lens ? back : normalize(camera[3].xyz - centre);
			axis = normalize(axis);
			vec3 flat_axis = axis - to_eye * dot(axis, to_eye);
			float seen = length(flat_axis);
			up = seen > 0.001 ? flat_axis / seen : up;
			right = cross(up, to_eye);
			c = corner.xy * vec2(scale.x, max(scale.x, scale.y * seen)) * size;
		}
		point = centre + right * c.x + up * c.y;
		normal = back;
	}
	if (state.z <= 0.0) {
		point = vec3(0.0, -1000000.0, 0.0);
	}
}

// Where an outside place was some seconds ago, and the way it had come by then.
vec4 outside(int row, float step_size, float ago) {
	float f = clamp(ago / step_size, 0.0, 126.0);
	int i = int(f);
	return mix(texelFetch(history, ivec2(i, 2 + row), 0), texelFetch(history, ivec2(i + 1, 2 + row), 0), f - float(i));
}
int line_at(int line_set, int strip, int point) {
	return line_base + ((line_set * line_strips + strip) * line_points + point) * line_texels;
}

// station: strip, point, side
void read_strip(int id, mat4 model, mat4 camera, bool flat_lens, vec3 station,
		out vec3 point, out vec3 normal, out vec4 state, out float pictures) {
	int strip = int(station.x + 0.5);
	int here = int(station.y + 0.5);
	vec3 centre = vec3(0.0);
	vec3 scale = vec3(1.0);
	vec4 q = vec4(0.0, 0.0, 0.0, 1.0);
	float lasts;
	float life;
	float f = 0.0;
	float ago = 0.0;
	float ago0 = 0.0;
	float ago1 = 0.0;
	int set_a;
	int set_b;
	if (trail) {
		set_a = frame_a;
		set_b = frame_b;
		vec4 a = texel(line_at(set_a, strip, here) + 1);
		vec4 b = texel(line_at(set_b, strip, here) + 1);
		f = (a.y >= 0.0 && joined(a.y, b.y)) ? fraction : 0.0;
		life = a.y >= 0.0 ? age_between(a.y, b.y) : -1.0;
		lasts = a.z;
		ago = mix(a.w, b.w, f);
	} else {
		int a = row_at(frame_a, id);
		int b = row_at(frame_b, id);
		vec4 pa = texel(a);
		vec4 pb = texel(b);
		vec4 sa = texel(a + 2);
		float g = joined(pa.w, pb.w) ? fraction : 0.0;
		centre = mix(pa.xyz, pb.xyz, g);
		scale = mix(sa.xyz, texel(b + 2).xyz, g);
		q = between(texel(a + 1), texel(b + 1), g);
		life = age_between(pa.w, pb.w);
		lasts = sa.w;
		set_a = line_sets > 1 ? int(max(life, 0.0) * body_length / float(hold)) % line_sets : 0;
		set_b = set_a;
	}
	vec4 p = mix(texel(line_at(set_a, strip, here)), texel(line_at(set_b, strip, here)), f);
	// A wide ribbon takes its direction from as long a stretch of the line, so that its sides never cross.
	int next = here > 0 ? here - 1 : 1;
	int reach = clamp(int(p.w * 0.5 / max(distance(p.xyz, texel(line_at(set_a, strip, next)).xyz), 0.0001)), 1, line_points / 3);
	int before = max(here - reach, 0);
	int after = min(here + reach, line_points - 1);
	vec3 a0 = mix(texel(line_at(set_a, strip, before)), texel(line_at(set_b, strip, before)), f).xyz;
	vec3 a1 = mix(texel(line_at(set_a, strip, after)), texel(line_at(set_b, strip, after)), f).xyz;
	if (trail) {
		ago0 = mix(texel(line_at(set_a, strip, before) + 1).w, texel(line_at(set_b, strip, before) + 1).w, f);
		ago1 = mix(texel(line_at(set_a, strip, after) + 1).w, texel(line_at(set_b, strip, after) + 1).w, f);
	}
	float share = texel(line_at(set_a, strip, here) + 1).x;
	float size = scale.x;
	float one = 1.0;
	vec3 at = centre + turn(q, p.xyz * scale);
	a0 = centre + turn(q, a0 * scale);
	a1 = centre + turn(q, a1 * scale);
	// Lines with a third texel carry their own width direction in it.
	bool standing = line_texels > 2;
	normal = turn(q, normal_axis);
	float travelled = share * metres * scale.x;
	if (standing) {
		vec4 section = mix(texel(line_at(set_a, strip, here) + 2), texel(line_at(set_b, strip, here) + 2), f);
		normal = section.xyz;
		travelled = section.w;
	}
	vec3 skip = normal;
	vec3 gap = vec3(0.0);
	bool swept = trail && held.y >= 0;
	// How many pictures of the pattern lie before this point.
	pictures = tile > 0.0 ? travelled / tile : share;
	if (held.x < 0) {
		// A point of a trail belongs to the place where the effect was that long ago.
		place(model, ago, at, normal, size);
		place(model, ago0, a0, skip, one);
		place(model, ago1, a1, skip, one);
	} else if (trail) {
		// The way of an outside place, or of the line between two of them. The table only holds an offset from it.
		int other = swept ? held.y : held.x;
		float other_step = swept ? held_step.y : held_step.x;
		vec4 b = outside(held.x, held_step.x, ago);
		vec4 e = outside(other, other_step, ago);
		vec3 origin = vec3(0.0);
		place(model, ago, at, normal, size);
		place(model, ago, origin, skip, one);
		at += mix(b.xyz, e.xyz, swept ? station.z : 0.0) - origin;
		a0 = mix(outside(held.x, held_step.x, ago0).xyz, outside(other, other_step, ago0).xyz, 0.5);
		a1 = mix(outside(held.x, held_step.x, ago1).xyz, outside(other, other_step, ago1).xyz, 0.5);
		gap = e.xyz - b.xyz;
		if (tile > 0.0) {
			pictures = (b.w + e.w) * 0.5 / (tile * size);
		}
	} else {
		// The line between two outside places: as wide as designed and as long as they are apart.
		vec3 from = outside(held.x, held_step.x, 0.0).xyz;
		vec3 way = outside(held.y, held_step.y, 0.0).xyz - from;
		float apart = length(way);
		float whole = length(model[0].xyz);
		float pull = apart / chord;
		vec3 ahead = apart > 0.00001 ? way / apart : normalize(model[2].xyz);
		vec3 across = cross(normalize(model[1].xyz), ahead);
		across = length(across) > 0.001 ? normalize(across) : normalize(model[0].xyz);
		mat3 axes = mat3(across, cross(ahead, across), ahead);
		at = from + axes * (centre * whole + turn(q, p.xyz * scale) * pull);
		a0 = from + axes * (centre * whole + (a0 - centre) * pull);
		a1 = from + axes * (centre * whole + (a1 - centre) * pull);
		normal = axes * normal;
		size *= whole;
		if (tile > 0.0) {
			pictures *= pull / whole;
		}
	}
	vec3 to_eye = flat_lens ? camera[2].xyz : normalize(camera[3].xyz - at);
	vec3 side = swept ? gap : (standing ? normal : cross(a1 - a0, facing == 0 ? normal : to_eye));
	float len = length(side);
	side = len > 0.0000001 ? side / len : camera[0].xyz;
	point = swept ? at : at + side * (station.z - 0.5) * p.w * size;
	if (standing || swept) {
		normal = cross(side, a1 - a0);
	} else if (facing != 0) {
		// What always turns its width to the viewer is round.
		normal = to_eye * 0.3 + side * (station.z * 1.9 - 0.95);
#ifdef FOR_SHADOW
		// It does not shade itself: a lamp finds it half its width further back.
		point -= to_eye * 0.5 * p.w * size;
#endif
	}
	state = vec4(life, share, presence(life, lasts), fract(float(id) * 0.618034 + station.x * 0.3819));
	if (state.z <= 0.0) {
		point = vec3(0.0, -1000000.0, 0.0);
	}
}

vec4 picture(vec2 uv, float life, int mode) {
	// Slopes are taken before the ribbon is cut into pictures, or the step from one to the next would count as one.
	if (mode > 0) {
		uv = mapped(uv, lut(lut_base, 2, life), lut(lut_base, 3, life).x);
	} else {
		uv.x = clamp(uv.x, 0.0, 1.0);
		if (tile <= 0.0) uv.y = clamp(uv.y, 0.0, 1.0);
	}
	float visible_part = mode == 2 && any(greaterThan(abs(uv - 0.5), vec2(0.5))) ? 0.0 : 1.0;
	vec2 cell = vec2(uv.x, 1.0 - uv.y);
	vec2 dx = dFdx(cell);
	vec2 dy = dFdy(cell);
	if (mode == 1) {
		cell = fract(cell);
	} else if (mode == 0 && tile > 0.0) {
		cell.y = fract(cell.y);
	}
	if (sheet.x * sheet.y < 1.5) {
		return visible_part * textureGrad(mask, cell, dx, dy);
	}
	float at = life * sheet.z * sheet.x * sheet.y;
	float i = floor(at);
	cell /= sheet.xy;
	dx /= sheet.xy;
	dy /= sheet.xy;
	// Stay one pixel inside the frame, and never let a step between frames count as a slope.
	vec2 inset = max(max(abs(dx), abs(dy)), 1.0 / vec2(textureSize(mask, 0)));
	cell = clamp(cell, inset, max(inset, 1.0 / sheet.xy - inset));
	vec2 a = frame_corner(i, sheet.xy), b = frame_corner(i + 1.0, sheet.xy);
	return visible_part * mix(textureGrad(mask, a + cell, dx, dy), textureGrad(mask, b + cell, dx, dy), at - i);
}
// The pattern, the coverage after wearing away and uncovering, and the bare outline.
vec3 sample_warped(vec2 uv, float life, float along, float seed, out vec3 pigment, out vec2 warped) {
	float n = 1.0;
	vec2 bend = vec2(0.0);
	if (noise_amount + noise_warp > 0.0) {
		vec2 grain = noise_scale.x == 0.0 ? lut(lut_base, 3, life).yz : noise_scale;
		vec2 at = uv * grain - noise_flow * seconds + seed * vec2(3.7, 5.3);
		n = dot(texture(noise, at), noise_channel);
		bend = (vec2(texture(noise, at * 0.5 + 0.37, 1.5).r, texture(noise, at.yx * 0.5 + 0.71, 1.5).r) - 0.5)
			* noise_warp * min(vec2(1.0), 1.2 / grain);
	}
	warped = uv + bend;
	vec4 m = picture(warped, life, mapping);
	pigment = original_color ? m.rgb / max(m.a, 1e-6) : vec3(1.0);
	if (original_color) {
		m = vec4(m.a, min(1.0, length(clamp(uv + bend, vec2(0.0), vec2(1.0)) * 2.0 - 1.0)), m.a, 0.0);
	} else if (mapping > 0 && tile <= 0.0) m.g = picture(uv + bend, life, 0).g;
	// Alpha holds the faint part sixteen times finer: a strong glow would show the steps of red.
	float drawn = max(m.r, m.a / 16.0);
	vec4 state = lut(lut_base, 1, life);
	float value = drawn * mix(1.0, n, noise_amount);
	float order = mix(m.b, n, noise_amount);
	float worn = state.z * (1.0 + edge);
	float open = state.w * (1.0 + edge);
	float cover = smoothstep(worn - edge, worn, order + 0.0001) * (1.0 - smoothstep(open - edge, open, tile > 0.0 ? along : m.g));
	return vec3(value, cover, drawn);
}
vec3 sample_surface(vec2 uv, float life, float along, float seed, out vec3 pigment) {
	vec2 unused;
	return sample_warped(uv, life, along, seed, pigment, unused);
}
vec3 pattern(vec2 uv, float life, float along, float seed) {
	vec3 unused;
	return sample_surface(uv, life, along, seed, unused);
}
vec4 material_response(float value, vec3 pigment) {
	int channel = response_channel;
	if (channel == 0) return vec4(value, 1.0, 1.0, 1.0);
	float x = channel == 1 ? value : channel == 2 ? dot(pigment, vec3(0.2126, 0.7152, 0.0722))
		: channel == 3 ? pigment.r : channel == 4 ? pigment.g : pigment.b;
	vec4 r = lut(lut_base, 4, x);
	if (r.x < 0.0) r.x = value;
	return r;
}
float sample_height(vec2 uv, float life, float along, float seed) {
	vec3 pigment;
	vec3 p = sample_surface(uv, life, along, seed, pigment);
	return material_response(p.x, pigment).x;
}
vec3 bumped(vec3 n, vec3 at, float value, vec2 uv, float life, float along, float seed) {
	if (bump == 0.0) {
		return n;
	}
	vec2 high = bump * (vec2(sample_height(uv + dFdx(uv), life, along, seed), sample_height(uv + dFdy(uv), life, along, seed)) - value);
	vec3 right = dFdx(at);
	vec3 up = dFdy(at);
	vec3 a = cross(up, n);
	vec3 b = cross(n, right);
	float size = dot(right, a);
	return normalize(abs(size) * n - sign(size) * (high.x * a + high.y * b));
}
vec3 paint(float value, float life, float along, float across, float grazing) {
	return lut(lut_base, 0, color_by == 0 ? life : (color_by == 1 ? value : (color_by == 2 ? along : (color_by == 3 ? across : clamp(grazing, 0.0, 1.0))))).rgb * tint;
}
