// A material of glTF whose pictures lie in different ways. surface.gd writes what stands before this: the kind of the shader and
//   COLOR_LIES, METAL_LIES, ...  how each picture is read
//   HOLES                        what is less opaque than `cutoff` is not there
//   SEEN_THROUGH                 light comes through it
//   BUMPS                        it has a picture of them
// For each picture `_at` is the way from the UV set `_set` of the mesh to it.
uniform sampler2D color : source_color, hint_default_white, COLOR_LIES;
uniform sampler2D metal : hint_default_white, METAL_LIES;
uniform sampler2D bumps : hint_normal, BUMPS_LIES;
uniform sampler2D shade : hint_default_white, SHADE_LIES;
uniform sampler2D shine : source_color, hint_default_white, SHINE_LIES;
uniform mat3 color_at = mat3(1.0);
uniform mat3 metal_at = mat3(1.0);
uniform mat3 bumps_at = mat3(1.0);
uniform mat3 shade_at = mat3(1.0);
uniform mat3 shine_at = mat3(1.0);
uniform int color_set = 0;
uniform int metal_set = 0;
uniform int bumps_set = 0;
uniform int shade_set = 0;
uniform int shine_set = 0;
uniform vec4 tint : source_color = vec4(1.0);
uniform float metallic = 1.0;
uniform float roughness = 1.0;
uniform float specular = 0.5;
uniform float height = 1.0;
uniform float depth = 1.0;
uniform vec3 glow = vec3(0.0);
uniform float cutoff = 0.5;
varying vec4 later;  // the UV sets 2 and 3

void vertex() {
	later = CUSTOM0;
}

vec2 placed(mat3 at, int uv_set, vec2 first, vec2 second, vec4 more) {
	vec2 uv = uv_set == 0 ? first : uv_set == 1 ? second : uv_set == 2 ? more.xy : more.zw;
	return (at * vec3(uv, 1.0)).xy;
}

// Turns the normal of a surface by the bumps of a picture, along the sides that glTF gives a picture: they are found from how it lies on the
// screen, because the tangents of a mesh follow one UV set only.
vec3 raised(vec3 bump, vec3 normal, vec3 position, vec2 at) {
	vec3 x = dFdx(position), y = dFdy(position), a = cross(y, normal), b = cross(normal, x);
	vec2 over = dFdx(at), along = dFdy(at);
	// Where the picture grows to the right and up. The way up is that one; the way to the right stands upright on it, on the side of the other.
	vec3 grows = a * over.x + b * along.x, up = -(a * over.y + b * along.y);
	float size = dot(up, up), seen = dot(x, a) < 0.0 ? -1.0 : 1.0;
	up *= size > 0.0 ? inversesqrt(size) * seen : 0.0;
	vec3 right = cross(up, normal);
	right *= dot(right, grows) * seen < 0.0 ? -1.0 : 1.0;
	return normalize(right * bump.x + up * bump.y + normal * bump.z);
}

void fragment() {
	vec4 seen = texture(color, placed(color_at, color_set, UV, UV2, later)) * COLOR * tint;
	vec4 made = texture(metal, placed(metal_at, metal_set, UV, UV2, later));
	ALBEDO = seen.rgb;
	METALLIC = metallic * made.b;
	ROUGHNESS = roughness * made.g;
	SPECULAR = specular;
	AO = mix(1.0, texture(shade, placed(shade_at, shade_set, UV, UV2, later)).r, depth);
	EMISSION = glow * texture(shine, placed(shine_at, shine_set, UV, UV2, later)).rgb;
#ifdef BUMPS
	vec2 at = placed(bumps_at, bumps_set, UV, UV2, later);
	vec2 bump = texture(bumps, at).rg * 2.0 - 1.0;
	float up = sqrt(max(0.0, 1.0 - dot(bump, bump)));
	// The side that is turned away has all of its normals turned around.
	NORMAL = raised(vec3(bump * height * (FRONT_FACING ? 1.0 : -1.0), up), NORMAL, VERTEX, at);
#endif
#ifdef HOLES
	ALPHA = seen.a;
	ALPHA_SCISSOR_THRESHOLD = cutoff;
#endif
#ifdef SEEN_THROUGH
	ALPHA = seen.a;
#endif
}
