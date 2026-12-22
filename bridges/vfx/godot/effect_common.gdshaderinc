// The same steps as src/vfx/shaders.ts, in Godot's shading language. Change them together.
uniform highp sampler2D data : filter_nearest, repeat_disable;
uniform highp sampler2D history : filter_nearest, repeat_disable;
uniform int row_base;
uniform int row_count;
uniform int row_texels;
uniform int frame_a;
uniform int frame_b;
uniform float fraction;
uniform float entered;
uniform float left_since;
uniform float fade;
uniform float body_length;
uniform bool wraps;
uniform bool body;
uniform bool attached;
uniform float history_step;
uniform float seconds;
uniform float intensity;
uniform vec3 tint;

vec4 texel(int i) {
	return texelFetch(data, ivec2(i % 2048, i / 2048), 0);
}
vec4 lut(int base, int row, float x) {
	float f = clamp(x, 0.0, 1.0) * 63.0;
	int i = int(f);
	return mix(texel(base + row * 64 + i), texel(base + row * 64 + min(i + 1, 63)), f - float(i));
}
vec3 turn(vec4 q, vec3 v) {
	return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
vec4 between(vec4 a, vec4 b, float f) {
	return normalize(mix(a, dot(a, b) < 0.0 ? -b : b, f));
}
int row_at(int frame, int i) {
	return row_base + (frame * row_count + i) * row_texels;
}
bool joined(float a, float b) {
	return b >= a || (wraps && b >= 0.0);
}
float age_between(float a, float b) {
	return b >= a ? mix(a, b, fraction) : (wraps && b >= 0.0 ? min(1.0, a + fraction / body_length) : a);
}
// Particles born before a loop was entered or after it was left are not drawn; steady layers fade instead.
float presence(float life, float lasts) {
	if (life < 0.0) {
		return 0.0;
	}
	float age = life * lasts * 30.0;
	if (!body) {
		return (age > entered + 0.5 || (left_since >= 0.0 && age < left_since)) ? 0.0 : 1.0;
	}
	if (fade <= 0.0) {
		return 1.0;
	}
	return clamp(entered / fade, 0.0, 1.0) * (left_since < 0.0 ? 1.0 : clamp(1.0 - left_since / fade, 0.0, 1.0));
}
// Places a point of the effect in the world. What is left behind stays where the effect was at its birth.
void place(mat4 model, float age, inout vec3 p, inout vec3 n, inout float size) {
	if (attached) {
		p = (model * vec4(p, 1.0)).xyz;
		n = mat3(model) * n;
		size *= length(model[0].xyz);
		return;
	}
	float f = clamp(age / history_step, 0.0, 126.0);
	int i = int(f);
	vec4 at = mix(texelFetch(history, ivec2(i, 0), 0), texelFetch(history, ivec2(i + 1, 0), 0), f - float(i));
	vec4 q = between(texelFetch(history, ivec2(i, 1), 0), texelFetch(history, ivec2(i + 1, 1), 0), f - float(i));
	p = at.xyz + turn(q, p * at.w);
	n = turn(q, n);
	size *= at.w;
}
