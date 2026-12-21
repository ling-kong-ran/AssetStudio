extends Node3D

const QUALITY_LOW := 0
const QUALITY_MEDIUM := 1
const QUALITY_HIGH := 2

@export_range(0.01, 5000.0) var radius := 2.0
@export_range(0.0, 5.0) var speed := 1.0
@export var tint := Color.WHITE:
    set(value):
        tint = value
        _refresh_colors()
@export_range(0.0, 5.0, 0.01, "or_greater") var intensity := 1.0:
    set(value):
        intensity = maxf(0.0, value)
        _refresh_colors()
## Seconds per cycle at speed 1. Zero uses the authored duration.
@export_range(0.0, 60.0, 0.01, "or_greater") var duration := 0.0
@export var auto_play := true
@export_range(0.0, 5.0, 0.01) var cancel_fade_duration := 0.15
@export_enum("Low:0", "Medium:1", "High:2") var quality := QUALITY_HIGH
@export var scene_contacts := true
@export_flags_3d_physics var collision_mask := 0xffffffff
@export var sprites: Dictionary
const CLIP = __SAMPLES__
var frame := 0.0
var playing := false
var _stopped := false
var _cancelling := false
var _cancel_elapsed := 0.0
var _cancel_alpha := 1.0
var _cancel_cutoff := -1.0
var _cancel_active: Array[bool] = []
var _manual_hit := false
var _manual_hit_frame := -1.0
var _manual_hit_point := Vector3.ZERO
var _manual_hit_normal := Vector3.UP
var _manual_hit_has_point := false
var _seed_override := -1
var _default_radius := 2.0
var _default_intensity := 1.0
var batches: Array[MultiMeshInstance3D] = []
# Per layer, null when unused: depth-shell glow (standing surfaces) and ribbon strip.
var glows: Array = []
var ribbons: Array = []
var _colors: Array[Color] = []
var _tints: Array[Color] = []
# Ribbon polylines: first polyline of each frame and first point of each polyline.
var _frame_runs: Array = []
# CLIP.layers, with the grains around a gate and the debris trails filled in (_derived).
var layers: Array = []
var _run_points: Array = []

# Layer forms (core_daemon/vfx_forms.py, the workshop's src/vfxFlow.ts and src/vfxForms.ts).
# facing 0: the quad as posed; 1: along its long axis toward the camera (a two-point
# ribbon), drawn as a round glowing section when seen end-on; 2: a sprite facing the
# camera that keeps its in-plane angle (INSTANCE_CUSTOM.y). INSTANCE_CUSTOM.x fades the
# depth shells. `face` turns the layer about its vertical axis toward the camera.
const FACE_TURN = """
uniform bool face = false;
uniform mat4 layer_world;
mat4 face_turn(vec3 camera) {
    vec3 eye = (inverse(layer_world) * vec4(camera, 1.0)).xyz;
    if (length(eye.xz) < 1e-4) return mat4(1.0);
    vec2 d = normalize(eye.xz);
    return mat4(vec4(d.y, 0.0, -d.x, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(d.x, 0.0, d.y, 0.0), vec4(0.0, 0.0, 0.0, 1.0));
}
"""
const QUAD_SHADER = """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, skip_vertex_transform;
uniform sampler2D tex : source_color, FILTER, repeat_enable;
uniform vec4 color : source_color = vec4(1.0);
uniform vec4 tile = vec4(1.0, 1.0, 0.0, 0.0);
// The layer colour for the end-on disc (flow-atlas layers draw with a white `color`).
uniform vec4 tint : source_color = vec4(1.0);
uniform int facing = 0;
// Ambient particles mix the cool `color` toward `hot_color` by their heat (custom z).
uniform vec4 hot_color : source_color = vec4(1.0);
uniform bool hot_mix = false;
varying float fade;
varying float hot;
varying float end_on;
varying vec2 quad_uv;
""" + FACE_TURN + """
void vertex() {
    fade = INSTANCE_CUSTOM.x;
    hot = INSTANCE_CUSTOM.z;
    end_on = 0.0;
    quad_uv = UV;
    UV = UV * tile.xy + tile.zw;
    vec4 mv = MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
    if (facing > 0) {
        mat4 basis = MODELVIEW_MATRIX;
        if (face) {
            mat4 own = inverse(layer_world) * MODEL_MATRIX;
            basis = VIEW_MATRIX * layer_world * face_turn(INV_VIEW_MATRIX[3].xyz) * own;
        }
        if (facing == 2) {
            float width = length(basis[0].xyz), span = length(basis[2].xyz);
            float yaw = INSTANCE_CUSTOM.y;
            vec2 corner = vec2(VERTEX.x * width, -VERTEX.z * span);
            mv = basis[3];
            mv.xy += vec2(cos(yaw) * corner.x - sin(yaw) * corner.y, sin(yaw) * corner.x + cos(yaw) * corner.y);
        } else {
            vec3 axis = -basis[2].xyz;
            float width = length(basis[0].xyz);
            float shaft = max(length(axis), 1e-7);
            vec2 dir = length(axis.xy) < 1e-7 ? vec2(0.0, 1.0) : normalize(axis.xy);
            float span = mix(width, shaft, length(axis.xy) / shaft);
            float elongated = clamp((shaft / max(width, 1e-7) - 1.5) / 1.5, 0.0, 1.0);
            end_on = elongated * (1.0 - smoothstep(0.15, 0.6, length(axis.xy) / shaft));
            mv = basis[3];
            mv.xy += vec2(dir.y, -dir.x) * VERTEX.x * width - dir * VERTEX.z * span;
        }
    }
    VERTEX = mv.xyz;
}
void fragment() {
    vec4 t = texture(tex, UV);
    vec3 rgb = (hot_mix ? mix(color.rgb, hot_color.rgb, hot) : color.rgb) * t.rgb;
    float a = color.a * t.a;
    if (end_on > 0.001) {
        vec2 q = quad_uv * 2.0 - 1.0;
        float disc = exp(-3.5 * dot(q, q));
        rgb = mix(rgb, mix(tint.rgb, vec3(1.0), 0.55 * disc * disc), end_on);
        a = mix(a, color.a * disc, end_on);
    }
    ALBEDO = rgb;
    ALPHA = a * fade;
}
"""
# Ribbons: two vertices per polyline point plus a cap at each end. NORMAL is the tangent,
# UV.x the side (0 or 1), UV2 = (cap, half width). Widened across the view direction; seen
# end-on the caps grow along the on-screen tangent so the ribbon keeps its width.
const RIBBON_SHADER = """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, skip_vertex_transform;
uniform sampler2D tex : source_color, filter_linear, repeat_disable;
uniform vec4 color : source_color = vec4(1.0);
uniform float white = 0.5;
""" + FACE_TURN + """
void vertex() {
    mat4 turn = face ? face_turn(INV_VIEW_MATRIX[3].xyz) : mat4(1.0);
    vec4 mv = MODELVIEW_MATRIX * turn * vec4(VERTEX, 1.0);
    vec3 dir = (MODELVIEW_MATRIX * turn * vec4(NORMAL, 0.0)).xyz;
    float scale = length(MODELVIEW_MATRIX[0].xyz);
    float dl = length(dir);
    dir = dl > 1e-7 ? dir / dl : vec3(0.0, 1.0, 0.0);
    vec3 to_camera = normalize(-mv.xyz);
    vec3 across = cross(dir, to_camera);
    float al = length(across);
    across = al > 1e-4 ? across / al : vec3(1.0, 0.0, 0.0);
    float half_width = UV2.y * scale;
    vec3 screen_dir = dir - to_camera * dot(dir, to_camera);
    float sl = length(screen_dir);
    screen_dir = sl > 1e-4 ? screen_dir / sl : cross(across, to_camera);
    float end_on = 1.0 - smoothstep(0.15, 0.6, sl);
    mv.xyz += across * (UV.x * 2.0 - 1.0) * half_width + screen_dir * UV2.x * half_width * end_on;
    VERTEX = mv.xyz;
}
void fragment() {
    vec4 t = texture(tex, UV);
    vec3 rgb = color.rgb * t.rgb;
    float a = color.a * t.a;
    ALBEDO = mix(rgb, vec3(1.0), white * smoothstep(0.55, 1.0, a));
    ALPHA = a;
}
"""

# The effect material for art meshes (docs/VFX_EFFECT_MATERIAL.md, src/vfxArt/material.ts):
# generic features (rim, two noise samples with a mapping, bands, edges, highlights,
# rings, height) mixed per region by weights from CLIP.materials. Same lines as the
# workshop's shader; three.js flips textures, so the field is sampled at (u, 1 - v).
const EFFECT_SHADER = """
shader_type spatial;
render_mode unshaded, blend_mix, DEPTH, CULL, skip_vertex_transform;
uniform vec3 paint = vec3(1.0);
uniform sampler2D field : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float phase = 0.0;
uniform float alpha = 1.0;
uniform float aperture = 0.0;
uniform float seed = 0.0;
uniform float pulse = 0.0;
uniform float fade = 0.0;
uniform vec3 smooth_normal = vec3(0.0);
uniform vec3 impact = vec3(0.0);
uniform vec4 wave1 = vec4(0.0);
uniform vec4 wave2 = vec4(0.0);
uniform float xy_scale = 1.0;
uniform vec4 near_cue = vec4(0.0);
uniform vec3 near_scale = vec3(1.0, 0.0, 0.0);
uniform mat3 art_inverse = mat3(1.0);
uniform vec3 art_origin = vec3(0.0);
uniform int hit_space = 0;
uniform vec3 band_dir = vec3(0.0, 1.0, 0.0);
uniform vec3 dissolve_mix = vec3(0.0);
uniform vec2 facing = vec2(0.0);
uniform vec2 hit_wake = vec2(0.09, 4.5);
uniform vec2 offset1 = vec2(0.0);
uniform vec2 offset2 = vec2(0.0);
uniform float rim_power2 = 1.0;
uniform float twist_eps = 0.026;
uniform float ring_warp = 0.0;
uniform vec4 window = vec4(0.0);
uniform vec4 dissolve = vec4(0.0);
uniform int map_mode = 0;
uniform int band_coord = 0;
uniform int edge_mode = 0;
uniform int region_mode = 0;
uniform int ring_space = 0;
uniform vec3 map_u;
uniform vec3 map_v;
uniform vec3 light_dir;
uniform vec2 twist;
uniform vec2 scale1;
uniform vec2 scroll1;
uniform vec2 scale2;
uniform vec2 scroll2;
uniform float radius_scale;
uniform float id_shift;
uniform float parallax1;
uniform float parallax2;
uniform float warp2;
uniform float warp2y;
uniform float band_warp_b;
uniform float band_warp;
uniform float gleam_width;
uniform float rim_power;
uniform vec4 band;
uniform vec4 band2;
uniform vec4 gleam;
uniform vec4 spark;
uniform vec4 rings;
uniform vec4 weights[REGIONS_X_REGION];
varying vec3 v_pos;
varying vec3 v_eye;
varying vec3 v_detail;
varying vec3 v_view;
varying vec2 v_uv;
varying float v_id;
varying float v_fade;
varying float v_near;
varying vec3 v_normal;
float sat(float x) { return clamp(x, 0.0, 1.0); }
float bell(float x) { return exp2(-x * x); }
float noise_id(float x) { return fract(52.982 * fract(0.06711 * x + 0.00584 * seed)); }
vec3 sample_field(vec2 uv) { return texture(field, vec2(uv.x, 1.0 - uv.y)).rgb; }
float wsum(int base, vec4 phi[CHUNKS]) {
    float s = 0.0;
    for (int i = 0; i < CHUNKS; i++) s += dot(weights[base + i], phi[i]);
    return s;
}
void vertex() {
    vec3 camera = (inverse(MODELVIEW_MATRIX) * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 pos = VERTEX;
    vec3 detail = CUSTOM0.rgb;
    // Depth cue: how far the piece's centre lies toward the viewer from a pivot on the
    // effect's axis, in the effect's own space (art_inverse, art_origin: its node).
    v_near = 0.0;
    if (near_cue.w > 0.0) {
        vec3 centre = art_inverse * (MODEL_MATRIX[3].xyz - art_origin);
        vec3 toward_eye = normalize(art_inverse * INV_VIEW_MATRIX[2].xyz);
        v_near = smoothstep(near_cue.x, near_cue.y, dot(centre - vec3(0.0, near_cue.z, 0.0), toward_eye));
        pos.y -= near_scale.z;
        pos *= near_scale.x + near_scale.y * v_near;
        pos.y += near_scale.z;
    }
    // A recessed opening sinks away from the viewer on either side.
    if (aperture > 0.0) pos.z *= sign(camera.z);
    // Polar waves across a disc.
    float r0 = length(pos.xy) * 2.0;
    float a0 = TAU * UV.x;
    pos.z += r0 * (wave1.x * sin(wave1.y * a0 - wave1.z * r0 + TAU * wave1.w * phase)
        + wave2.x * cos(wave2.y * a0 - wave2.z * r0 + TAU * wave2.w * phase));
    pos.xy *= xy_scale;
    // Pieces lifted along their direction (detail) by the hit wave and the closing fade.
    if (impact.x + impact.y > 0.0) {
        vec3 source = normalize(vec3(-0.45 + 0.19 * sin(seed), 0.48, 0.83));
        float d = length(detail - source) - pulse * 2.36;
        float shock = exp2(-49.0 * d * d) * (1.0 - smoothstep(0.84, 1.0, pulse));
        float release = fade * (impact.y + impact.z * fract(dot(detail, vec3(16.0, 17.0, 19.0))));
        pos += detail * (impact.x * shock + release);
    }
    v_pos = pos;
    v_eye = camera - pos;
    v_detail = detail;
    v_uv = UV;
    // INSTANCE_CUSTOM: (shell fade, instance index of the piece).
    v_fade = INSTANCE_CUSTOM.x;
    v_id = noise_id(INSTANCE_CUSTOM.y + 13.81);
    vec4 view = MODELVIEW_MATRIX * vec4(pos, 1.0);
    v_view = view.xyz;
    mat3 axes = mat3(MODELVIEW_MATRIX);
    vec3 squares = vec3(dot(axes[0], axes[0]), dot(axes[1], axes[1]), dot(axes[2], axes[2]));
    v_normal = smooth_normal.x > 0.0 ? normalize(axes * (normalize(pos * smooth_normal) / squares)) : vec3(0.0);
    VERTEX = view.xyz;
}
void fragment() {
    vec3 V = normalize(-v_view);
    vec3 N = dot(v_normal, v_normal) > 0.25 ? normalize(v_normal) : normalize(cross(dFdx(v_view), dFdy(v_view)));
    if (dot(N, V) < 0.0) N = -N;
    vec3 sight = normalize(v_eye);
    if (aperture > 0.0) {
        if (abs(sight.z) < 0.001) discard;
        vec2 opening = v_pos.xy - v_pos.z * sight.xy / sight.z;
        if (length(opening) > aperture) discard;
    }
    float nv = abs(dot(N, V));
    float rim = 1.0 - nv;
    vec3 R = reflect(-V, N);
    vec3 bent = refract(-V, N, 0.763);
    float r = length(v_pos.xy) * radius_scale;
    float ang = atan(v_pos.y, v_pos.x) / TAU;
    vec2 base;
    if (map_mode == 0) base = vec2(dot(v_pos, map_u), dot(v_pos, map_v));
    else if (map_mode == 1) base = vec2(v_uv.x - twist.x * (1.0 - r) + twist.y * log(twist_eps + r), 1.0 - r);
    else if (map_mode == 2) base = v_uv;
    else base = R.xy;
    vec2 id2 = vec2(v_id, 0.7 * v_id) * id_shift;
    vec2 uv1 = base * scale1 + scroll1 * phase + parallax1 * bent.xy + id2 + offset1;
    vec2 uv2 = base * scale2 + scroll2 * phase - parallax2 * R.xy + id2 * scale2.x + offset2;
    vec3 f = sample_field(uv1);
    uv2 += vec2(warp2, warp2y) * (f.b - 0.5);
    vec3 g = sample_field(uv2);
    float height = sat(v_pos.y);
    float coord = band_coord == 0 ? height : band_coord == 1 ? ang : band_coord == 2 ? base.x
        : band_coord == 3 ? dot(v_pos, band_dir) : dot(v_detail, band_dir);
    float band_a = pow(0.5 + 0.5 * cos(TAU * (coord * band.x - band.y * phase + band.w * v_id + band_warp * f.r + band_warp_b * g.b)), band.z);
    float band_b = pow(0.5 + 0.5 * cos(TAU * (coord * band2.x - band2.y * phase + band2.w * v_id + band_warp * g.r)), band2.z);
    float edge = 0.0, bevel = 0.0;
    if (edge_mode == 1) {
        vec3 e = v_detail / max(fwidth(v_detail), vec3(0.0001));
        float nearest = min(e.x, min(e.y, e.z));
        edge = 1.0 - smoothstep(0.04, 0.68, nearest);
        bevel = exp2(-1.42 * nearest);
    } else if (edge_mode == 2) {
        edge = 1.0 - smoothstep(0.03, 0.09, min(v_uv.x, 1.0 - v_uv.x));
        bevel = bell((v_uv.y - 0.5) * 4.0);
    }
    float node = 0.0;
    if (edge_mode == 3) {
        // Fan plates: u runs from the centre (0) to the rim (1), v across (-1..1).
        float pixel = max(0.002, fwidth(v_uv.x));
        float to_edge = 1.0 - v_uv.x;
        edge = 1.0 - smoothstep(0.009, 0.024 + pixel * 0.64, to_edge);
        bevel = bell((to_edge - 0.115) / (0.019 + 0.39 * pixel));
        node = smoothstep(0.77, 0.97, abs(v_uv.y));
    }
    // Hit wave from a fixed point spreading with pulse, on the unit sphere or per piece.
    vec3 hp = hit_space == 0 ? normalize(v_pos) : v_detail;
    vec3 hit_source = normalize(vec3(-0.45 + 0.19 * sin(seed), 0.48, 0.83));
    float dist = length(hp - hit_source) - pulse * 2.36;
    float live = 1.0 - smoothstep(0.82, 1.0, pulse);
    float rand = fract(dot(v_detail, vec3(11.7, 21.33, 43.31)));
    float win = dot(window, window) > 0.0 ? smoothstep(window.x, window.y, r) * (1.0 - smoothstep(window.z, window.w, r)) : 1.0;
    float gl = bell((dot(R, gleam.xyz) - gleam.w) * gleam_width);
    float sp = pow(max(0.0, dot(R, normalize(spark.xyz))), spark.w);
    float ndl = dot(N, normalize(light_dir));
    // Rings on the surface, or on the local z = 0 plane where the view ray crosses it.
    float rr = r;
    if (ring_space == 1) {
        float sz = abs(sight.z) < 0.001 ? 0.001 : sight.z;
        rr = length(v_pos.xy - v_pos.z / sz * sight.xy) * radius_scale;
    }
    rr += ring_warp * f.b;
    float x[CHUNKS_X4];
    x[0] = 1.0; x[1] = rim; x[2] = pow(rim, rim_power); x[3] = f.r; x[4] = f.g; x[5] = f.b;
    x[6] = g.r; x[7] = g.g; x[8] = g.b; x[9] = band_a; x[10] = edge; x[11] = bevel;
    x[12] = gl; x[13] = sp; x[14] = height * height * height; x[15] = pow(1.0 - height, 7.0);
    x[16] = bell((rr - rings.x) * rings.y); x[17] = bell((rr - rings.z) * rings.w); x[18] = ndl; x[19] = nv;
    x[20] = band_a * f.r; x[21] = f.r * g.r; x[22] = band_b;
    // Godot calls front what three.js calls back (hence cull_front for frontOnly).
    x[23] = FRONT_FACING ? 0.0 : 1.0; x[24] = bell(dist * 18.0) * live; x[25] = bell((dist + hit_wake.x) * hit_wake.y) * live;
    x[26] = bell(length(vec2(dist, pulse * 0.87)) * 5.0); x[27] = rand; x[28] = pow(rim, rim_power2);
    x[29] = bell((nv - facing.x) * facing.y); x[30] = win; x[31] = node;
    x[32] = 1.0 - fade; x[33] = v_near;
    for (int i = FEATURES; i < CHUNKS_X4; i++) x[i] = 0.0;
    vec4 phi[CHUNKS];
    for (int i = 0; i < CHUNKS; i++) phi[i] = vec4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    int region = region_mode == 1 ? clamp(int(v_detail.x + 0.5), 0, 3) : 0;
    int at = region * REGION;
    float wd = wsum(at, phi), wp = wsum(at + CHUNKS, phi), wl = wsum(at + 2 * CHUNKS, phi);
    float wa = wsum(at + 3 * CHUNKS, phi);
    float b = wsum(at + 4 * CHUNKS, phi) * wsum(at + 5 * CHUNKS, phi);
    vec4 k0 = weights[at + 6 * CHUNKS], k1 = weights[at + 6 * CHUNKS + 1];
    vec3 light = mix(paint, vec3(1.0), 0.55);
    vec3 deep = paint * mix(vec3(0.59, 0.46, 0.43), vec3(0.23, 0.32, 1.0), sat(paint.b * 2.0));
    vec3 rgb = deep * (wd + k0.w * b) + paint * (wp + k1.x * b + k0.x * b * b)
             + light * (wl + k1.y * b + k0.y * b * b + k0.z * b * b * b);
    float coverage = sat(sat(wa + k1.z * b) * alpha) * v_fade;
    // Optional radial window and dissolve by fade against noise, height and piece.
    if (window.w > 0.0) coverage *= win;
    if (dissolve.x > 0.0) {
        float hy = 0.5 + 0.5 * normalize(v_pos).y;
        coverage *= smoothstep(fade * dissolve.x - dissolve.y, fade * dissolve.x + dissolve.z, dot(dissolve_mix, vec3(f.r, hy, rand)));
    }
    if (coverage < 0.002) discard;
    ALBEDO = max(rgb, vec3(0.0));
    ALPHA = coverage;
}
"""

var _effect_shaders := {}
var arts: Array = []

func _effect_shader(depth: bool, cull: String) -> Shader:
    var key := str(depth) + cull
    if not _effect_shaders.has(key):
        var features: int = CLIP.materialFeatures
        var chunks := (features + 3) / 4
        _effect_shaders[key] = _shader(EFFECT_SHADER
            .replace("DEPTH", "depth_draw_always" if depth else "depth_draw_never")
            .replace("CULL", cull)
            .replace("REGIONS_X_REGION", str(4 * (6 * chunks + 2)))
            .replace("CHUNKS_X4", str(chunks * 4))
            .replace("CHUNKS", str(chunks))
            .replace("FEATURES", str(features))
            .replace("REGION", str(6 * chunks + 2)))
    return _effect_shaders[key]

func _art_mesh(name: String) -> ArrayMesh:
    var data: Dictionary = CLIP.meshes[name]
    var arrays := []
    arrays.resize(Mesh.ARRAY_MAX)
    var positions := Marshalls.base64_to_raw(data.positions).to_float32_array()
    var verts := PackedVector3Array()
    for i in range(0, positions.size(), 3):
        verts.append(Vector3(positions[i], positions[i + 1], positions[i + 2]))
    var uvs_raw := Marshalls.base64_to_raw(data.uvs).to_float32_array()
    var uvs := PackedVector2Array()
    for i in range(0, uvs_raw.size(), 2):
        uvs.append(Vector2(uvs_raw[i], uvs_raw[i + 1]))
    arrays[Mesh.ARRAY_VERTEX] = verts
    arrays[Mesh.ARRAY_TEX_UV] = uvs
    arrays[Mesh.ARRAY_CUSTOM0] = Marshalls.base64_to_raw(data.details).to_float32_array()
    arrays[Mesh.ARRAY_INDEX] = Marshalls.base64_to_raw(data.indices).to_int32_array()
    var mesh := ArrayMesh.new()
    mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {},
        Mesh.ARRAY_CUSTOM_RGB_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT)
    return mesh

# Art meshes of one layer: per pass a MultiMesh of its geometry with the effect material.
func _art_passes(layer: Dictionary, order: int) -> Array:
    var out := []
    for entry in layer.get("mesh", []):
        var settings: Dictionary = CLIP.materials[entry.material]
        var mat := ShaderMaterial.new()
        # Solid pieces write depth and show their front faces (three.js counter-clockwise).
        var solid: bool = settings.get("depth", false)
        mat.shader = _effect_shader(solid, "cull_front" if settings.get("frontOnly", false) else "cull_disabled")
        # Same order as src/vfxArt.ts: an aura draws just before its layer (data: "order").
        mat.render_priority = clampi(4 * order + 1 + int(entry.get("order", 0)), -128, 127)
        mat.set_shader_parameter("field", sprites["art_" + settings.field])
        mat.set_shader_parameter("aperture", float(settings.get("aperture", 0.0)))
        mat.set_shader_parameter("seed", float(CLIP.seed))
        mat.set_shader_parameter("map_mode", int(settings.map))
        mat.set_shader_parameter("band_coord", int(settings.bandCoord))
        mat.set_shader_parameter("edge_mode", int(settings.edge))
        mat.set_shader_parameter("region_mode", 1 if settings.get("regions", false) else 0)
        mat.set_shader_parameter("ring_space", int(settings.get("ringSpace", 0)))
        mat.set_shader_parameter("hit_space", int(settings.get("hitSpace", 0)))
        for key in [["map_u", "mapU", [0, 0, 0]], ["map_v", "mapV", [0, 0, 0]], ["light_dir", "light", [0, 0, 1]],
                ["smooth_normal", "smooth", [0, 0, 0]], ["impact", "impact", [0, 0, 0]], ["band_dir", "bandDir", [0, 1, 0]],
                ["dissolve_mix", "dissolveMix", [0, 0, 0]], ["near_scale", "nearScale", [1, 0, 0]]]:
            var v: Array = settings.get(key[1], key[2])
            mat.set_shader_parameter(key[0], Vector3(v[0], v[1], v[2]))
        for key in [["twist", "twist", [0, 0]], ["scale1", "scale1", [1, 1]], ["scroll1", "scroll1", [0, 0]],
                ["scale2", "scale2", [1, 1]], ["scroll2", "scroll2", [0, 0]], ["facing", "facing", [0, 0]],
                ["hit_wake", "hitWake", [0.09, 4.5]], ["offset1", "offset1", [0, 0]], ["offset2", "offset2", [0, 0]]]:
            var v: Array = settings.get(key[1], key[2])
            mat.set_shader_parameter(key[0], Vector2(v[0], v[1]))
        for key in [["radius_scale", "radius", 2.0], ["id_shift", "idShift", 0.0], ["parallax1", "parallax1", 0.0],
                ["parallax2", "parallax2", 0.0], ["warp2", "warp2", 0.0], ["warp2y", "warp2y", 0.0], ["band_warp", "bandWarp", 0.0], ["band_warp_b", "bandWarpB", 0.0],
                ["gleam_width", "gleamWidth", 0.0], ["rim_power", "rimPower", 2.0], ["rim_power2", "rimPower2", 1.0],
                ["twist_eps", "twistEps", 0.026], ["xy_scale", "xyScale", 1.0], ["ring_warp", "ringWarp", 0.0]]:
            mat.set_shader_parameter(key[0], float(settings.get(key[1], key[2])))
        for key in [["band", "band", [0, 0, 1, 0]], ["band2", "band2", [0, 0, 1, 0]], ["gleam", "gleam", [0, 1, 0, 0]],
                ["spark", "spark", [0, 0, 1, 1]], ["rings", "rings", [0, 0, 0, 0]], ["wave1", "wave1", [0, 0, 0, 0]],
                ["wave2", "wave2", [0, 0, 0, 0]], ["window", "window", [0, 0, 0, 0]], ["dissolve", "dissolve", [0, 0, 0, 0]],
                ["near_cue", "nearCue", [0, 0, 0, 0]]]:
            var v: Array = settings.get(key[1], key[2])
            mat.set_shader_parameter(key[0], Vector4(v[0], v[1], v[2], v[3]))
        var w: Array = settings.weights
        var packed := PackedVector4Array()
        for i in range(0, w.size(), 4):
            packed.append(Vector4(w[i], w[i + 1], w[i + 2], w[i + 3]))
        mat.set_shader_parameter("weights", packed)
        var shells: Array = entry.get("shells", [])
        var multi := MultiMesh.new()
        multi.transform_format = MultiMesh.TRANSFORM_3D
        multi.use_custom_data = true
        multi.mesh = _art_mesh(entry.geometry)
        multi.instance_count = int(entry.get("pieces", layer.count)) * (1 + shells.size())
        var node := MultiMeshInstance3D.new()
        node.name = layer.id + "_" + entry.name
        node.multimesh = multi
        node.material_override = mat
        add_child(node)
        out.append({"node": node, "entry": entry, "shells": shells})
    return out

# Per-frame instance transforms of the art passes (x, y, z, quaternion, scale; design
# radii), plus the depth shells of a throat along its opening's normal (local Z).
func _draw_art(index: int, layer: Dictionary):
    var f := int(frame)
    for art in arts[index]:
        var node: MultiMeshInstance3D = art.node
        var t: Array = art.entry.transforms
        var pieces: int = int(art.entry.get("pieces", layer.count))
        node.visible = true
        node.transform = _placed(layer)
        var mat: ShaderMaterial = node.material_override
        mat.set_shader_parameter("phase", float(layer.phase[f]))
        mat.set_shader_parameter("pulse", float(layer.get("pulse", [0.0])[mini(f, layer.get("pulse", [0.0]).size() - 1)]))
        mat.set_shader_parameter("fade", float(layer.get("fade", [0.0])[mini(f, layer.get("fade", [0.0]).size() - 1)]))
        if art.entry.material == "debris":
            # The depth cue works in the effect's own space.
            var space := node.global_transform
            mat.set_shader_parameter("art_inverse", space.basis.inverse())
            mat.set_shader_parameter("art_origin", space.origin)
        var shells: Array = art.shells
        for i in pieces:
            var k: int = (f * pieces + i) * 10
            var q := Quaternion(t[k + 3], t[k + 4], t[k + 5], t[k + 6])
            var basis := Basis(q).scaled_local(Vector3(maxf(t[k + 7], .00001), maxf(t[k + 8], .00001), maxf(t[k + 9], .00001)))
            var pose := Transform3D(basis, Vector3(t[k], t[k + 1], t[k + 2]))
            node.multimesh.set_instance_transform(i, pose)
            node.multimesh.set_instance_custom_data(i, Color(1.0, float(i), 0.0, 0.0))
            var normal := basis.z.normalized()
            var step := 0.02 * maxf(t[k + 7], t[k + 8])
            for m in shells.size():
                var shell := pose
                shell.origin += normal * step * float(shells[m][0])
                node.multimesh.set_instance_transform(pieces * (m + 1) + i, shell)
                node.multimesh.set_instance_custom_data(pieces * (m + 1) + i, Color(shells[m][1], float(i), 0.0, 0.0))

func _shader(code: String) -> Shader:
    var shader := Shader.new()
    shader.code = code
    return shader
var impact_age := -1.0
var impact_point := Vector3.ZERO
var impact_normal := Vector3.UP
var _impacts: Dictionary = {}
var _space: PhysicsDirectSpaceState3D
var _rain := {}
var _query := PhysicsRayQueryParameters3D.new()
var _pending := false
var _threaded := bool(ProjectSettings.get_setting("physics/3d/run_on_separate_thread", false))

var _quad_shaders: Array[Shader] = []
var _ribbon_shader: Shader

static var _licence_logged := false

func _ready():
    _default_radius = radius
    _default_intensity = intensity
    if not _licence_logged and str(CLIP.get("licence", "")) == "non-commercial":
        _licence_logged = true
        print("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).")
    _quad_shaders = [
        _shader(QUAD_SHADER.replace("FILTER", "filter_linear_mipmap")),
        _shader(QUAD_SHADER.replace("FILTER", "filter_linear")),
        # Embers, sparks and flash add their light (the workshop's additive blending).
        _shader(QUAD_SHADER.replace("FILTER", "filter_linear_mipmap").replace("blend_mix", "blend_add")),
        _shader(QUAD_SHADER.replace("FILTER", "filter_linear").replace("blend_mix", "blend_add")),
    ]
    _ribbon_shader = _shader(RIBBON_SHADER)
    layers.clear()
    for source in CLIP.layers:
        layers.append(_derived(source))
    for layer in layers:
        var plane := PlaneMesh.new()
        plane.size = Vector2.ONE
        var mat := ShaderMaterial.new()
        var cells: bool = layer.has("cells")
        mat.shader = _quad_shaders[int(cells) + 2 * int(layer.get("additive", false))]
        if layer.has("hotColor"):
            mat.set_shader_parameter("hot_mix", true)
        mat.set_shader_parameter("tex", sprites[layer.shape])
        mat.set_shader_parameter("facing", int(layer.get("facing", 0)))
        mat.set_shader_parameter("face", bool(layer.get("face", false)))
        _colors.append(Color(layer.color[0], layer.color[1], layer.color[2]).linear_to_srgb())
        var tint: Array = layer.get("tint", layer.color)
        _tints.append(Color(tint[0], tint[1], tint[2]).linear_to_srgb())
        if cells:
            var side := 1.0 / _columns(layer)
            mat.set_shader_parameter("tile", Vector4(side, side, 0.0, 0.0))
        # Four slots per authored layer: aura, art meshes, quads (with glow and ribbon),
        # then the grains, sparkles and ambient particles it adds. Volumes use slot 2 of
        # their own order (volume.gd).
        var slot := 4 * int(layer.get("order", batches.size())) + (3 if layer.has("artOf") else 2)
        mat.render_priority = clampi(slot, -128, 127)
        plane.material = mat
        var shells: bool = layer.get("shells", false)
        var mesh := MultiMesh.new()
        mesh.transform_format = MultiMesh.TRANSFORM_3D
        mesh.use_custom_data = true
        mesh.mesh = plane
        mesh.instance_count = layer.count * (1 + CLIP.shellOffsets.size() if shells else 1)
        var batch := MultiMeshInstance3D.new()
        batch.name = layer.id + "_" + layer.shape
        batch.multimesh = mesh
        batches.append(batch)
        add_child(batch)
        var glow = null
        if shells:
            var halo := PlaneMesh.new()
            halo.size = Vector2.ONE
            var glow_mat := ShaderMaterial.new()
            glow_mat.shader = _quad_shaders[0]
            glow_mat.set_shader_parameter("tex", sprites["glow"])
            glow_mat.set_shader_parameter("facing", 2)
            glow_mat.render_priority = mat.render_priority
            halo.material = glow_mat
            var glow_mesh := MultiMesh.new()
            glow_mesh.transform_format = MultiMesh.TRANSFORM_3D
            glow_mesh.use_custom_data = true
            glow_mesh.mesh = halo
            glow_mesh.instance_count = layer.count
            glow = MultiMeshInstance3D.new()
            glow.name = layer.id + "_glow"
            glow.multimesh = glow_mesh
            add_child(glow)
        glows.append(glow)
        var ribbon = null
        var starts := PackedInt32Array()
        var points := PackedInt32Array()
        if layer.get("path", "") != "":
            var strip_mat := ShaderMaterial.new()
            strip_mat.shader = _ribbon_shader
            strip_mat.set_shader_parameter("tex", sprites[layer.strip])
            strip_mat.set_shader_parameter("white", 0.8 if layer.path == "bolt" else 0.5)
            strip_mat.set_shader_parameter("face", bool(layer.get("face", false)))
            strip_mat.render_priority = mat.render_priority
            ribbon = MeshInstance3D.new()
            ribbon.name = layer.id + "_ribbon"
            ribbon.mesh = ArrayMesh.new()
            ribbon.material_override = strip_mat
            add_child(ribbon)
            if layer.has("runs"):
                var total := 0
                for n in layer.frameRuns:
                    starts.append(total)
                    total += int(n)
                starts.append(total)
                total = 0
                for n in layer.runs:
                    points.append(total)
                    total += int(n)
                points.append(total)
        ribbons.append(ribbon)
        _frame_runs.append(starts)
        _run_points.append(points)
        arts.append(_art_passes(layer, int(layer.get("order", batches.size() - 1))))
    playing = auto_play or playing
    seek_frame(0)

func _noise_id(i: float) -> float:
    var x := 0.06711 * (i + 13.81) + 0.00584 * float(CLIP.seed)
    var y := 52.982 * (x - floorf(x))
    return y - floorf(y)

# Layers whose samples or polylines the exporter leaves to the engine, computed with the
# workshop's formulas (src/vfxArt/particles.ts, core_daemon/vfx_art.py) from the art data:
# the grains orbiting a gate (from the gate's transforms and clock) and the debris trails
# (from each piece's centre and size).
func _derived(layer: Dictionary) -> Dictionary:
    var kind: String = layer.get("derive", "")
    if kind == "":
        return layer
    var out := layer.duplicate()
    if kind == "motes":
        var t: Array = []
        var phases: Array = []
        var pieces := 0
        for other in CLIP.layers:
            if other.id == layer.source:
                phases = other.phase
                for entry in other.get("mesh", []):
                    if entry.name == "gate":
                        t = entry.transforms
                        pieces = int(entry.pieces)
        var samples := PackedFloat32Array()
        for f in phases.size():
            var phase: float = phases[f]
            for i in pieces:
                var k := (f * pieces + i) * 10
                var q := Quaternion(t[k + 3], t[k + 4], t[k + 5], t[k + 6])
                for m in 128:
                    var dx := m / 128.0
                    var dy := fmod(m * 0.754877666, 1.0)
                    var dz := fmod(m * 0.56984029, 1.0)
                    var life := fposmod(phase + dy, 1.0)
                    var a := TAU * (dx + phase + 0.067 * sin(TAU * (phase + dz)))
                    var r := 0.46 + 0.036 * dz + 0.162 * life * life
                    var p: Vector3 = q * Vector3(r * cos(a) * t[k + 7], r * sin(a) * t[k + 8], 0.094 * sin(dy * 28.0 + TAU * phase) * t[k + 9])
                    var size := maxf(0.0, 2.0 * t[k + 7] * (0.0025 + 0.012 * pow(dy, 4.0)) * sin(PI * life))
                    samples.append_array([t[k] + p.x, t[k + 1] + p.y, t[k + 2] + p.z, 0.0, size, size])
        out.samples = samples
    elif kind == "atmosphere":
        _atmosphere(layer, out)
    elif kind == "trail":
        var pieces: Array = layer.pieces
        var n: int = layer.count
        var lines := PackedFloat32Array()
        var runs := []
        var frame_runs := []
        for f in pieces.size() / (4 * n):
            frame_runs.append(n)
            for i in n:
                var k := (f * n + i) * 4
                var x: float = pieces[k]
                var y: float = pieces[k + 1]
                var z: float = pieces[k + 2]
                var reach: float = (0.49 - 0.17 * _noise_id(i)) * minf(1.0, pieces[k + 3] * layer.designRadius * 9.0)
                runs.append(13)
                for s in 13:
                    var u := s / 12.0
                    var lag := u * reach
                    var c := cos(lag)
                    var sn := sin(lag)
                    var shrink := 1.0 - 0.26 * lag
                    lines.append_array([(c * x - sn * z) * shrink, y - lag * 0.13, (sn * x + c * z) * shrink, pieces[k + 3] * (0.57 - 0.49 * u) / 2.0])
        out.lines = lines
        out.runs = runs
        out.frameRuns = frame_runs
    return out

# The ambient particles of a fire or smoke design (core_daemon/vfx_atmosphere.py, the same
# lines as src/vfxAtmosphereParticles.ts): per frame and slot a standing quad turned so
# its length follows the travel, with opacity and heat.
func _atmo_hash(n: float) -> float:
    var x := sin(fmod(n, 659.0) * 117.31) * 43758.57
    return x - floorf(x)

func _atmo_smooth(a: float, b: float, x: float) -> float:
    var t := clampf((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

func atmosphere_particle(kind: String, i: int, layer_seed: float, clock: float, age: float, size: float) -> Array:
    var ident := float(i) + layer_seed
    var a := _atmo_hash(ident * 13.25 + 3.0)
    var b := _atmo_hash(ident * 7.91)
    var c := _atmo_hash(ident * 5.15)
    var e := _atmo_hash(ident * 2.87 + 1.0)
    var q := TAU * c
    var p := Vector3.ZERO
    var v := Vector3(0.0, 1.0, 0.0)
    var extent := Vector2(0.02, 0.02)
    var fade := 1.0
    var hot := b
    if kind == "embers":
        var s0 := a + clock * (1.0 if b < 0.6 else 2.0)
        var s := s0 - floorf(s0)
        var angle := q + 1.2 * s + sin(9.0 * s + q) * 0.31
        var reach := 0.12 + 0.17 * b + 0.28 * s
        p = Vector3(cos(angle) * reach, 0.08 + s * (0.58 + 0.77 * e), sin(angle) * reach)
        p.x += 0.072 * sin(q + s * 12.0) + 0.13 * s * s
        v = Vector3(0.49 * cos(q + s * 12.0) + 0.24, 1.0, 0.43 * sin(angle))
        fade = _atmo_smooth(0.03, 0.16, s) * (1.0 - _atmo_smooth(0.48, 0.98, s)) * (0.76 + 0.24 * sin(31.0 * s + q))
        hot = 1.0 - s
        extent = Vector2((0.005 + 0.009 * b) * size, (0.011 + 0.042 * e * e) * size)
    elif kind == "sparks":
        var s := maxf(0.0, age - a * 0.077)
        var radius_ := 0.39 + 1.32 * b
        var speed_ := 1.0 - exp(-5.1 * s)
        var elevation := 0.07 + e * 1.48
        var length_ := speed_ * radius_ * cos(elevation)
        p = Vector3(sin(q) * length_, 0.17 + speed_ * radius_ * sin(elevation) - s * s * 2.32, cos(q) * length_)
        var k := radius_ * 5.1 * exp(-5.1 * s)
        v = Vector3(sin(q) * cos(elevation) * k, sin(elevation) * k - 4.64 * s, cos(q) * cos(elevation) * k)
        fade = _atmo_smooth(0.0, 0.015, s) * (1.0 - _atmo_smooth(0.2 + 0.28 * a, 0.59 + 0.33 * a, s)) * _atmo_smooth(0.0, 0.06, p.y)
        hot = 1.0 - s
        extent = Vector2((0.005 + 0.009 * a) * size, (0.017 + 0.16 * b * b) * (0.16 + 0.84 * exp(-s * 6.0)) * size)
    elif kind == "flash":
        p = Vector3(0.0, 0.3, 0.0)
        fade = exp(-maxf(age, 0.0) * 22.0) if age >= 0.0 else 0.0
        extent = Vector2(1.5 * size, size)
        hot = 1.0
    else:
        var s := maxf(0.0, age)
        var radius_ := (1.0 - exp(-s * 6.0)) * (0.86 + 0.34 * b)
        p = Vector3(cos(q) * radius_, 0.045 + 0.1 * e + 0.16 * s, sin(q) * radius_)
        fade = _atmo_smooth(0.0, 0.08, s) * (1.0 - _atmo_smooth(0.21, 0.76, s)) * (0.26 + 0.26 * a)
        var grow := size * sqrt(s + 0.02)
        extent = Vector2((0.31 + 0.41 * b) * grow, (0.19 + 0.22 * e) * grow)
        hot = 1.0 - _atmo_smooth(0.03, 0.37, s)
    return [p.x, p.y, p.z, v.x, v.y, v.z, extent.x, extent.y, fade, hot]

func _atmosphere(layer: Dictionary, out: Dictionary):
    var per := {"embers": 4, "sparks": 5, "flash": 1, "dust": 67}
    var kind: String = layer.role
    var capacity: int = layer.count
    var samples := PackedFloat32Array()
    var azimuth := PackedFloat32Array()
    var fades := PackedFloat32Array()
    var hots := PackedFloat32Array()
    for f in layer.clock.size():
        var live := mini(capacity, int(layer.counts[f]) * int(per[kind]))
        for i in capacity:
            if i >= live:
                samples.append_array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                azimuth.append(0.0)
                fades.append(0.0)
                hots.append(0.0)
                continue
            var r := atmosphere_particle(kind, i, float(layer.seed), layer.clock[f], layer.age[f], layer.size[f])
            var v := Vector3(r[3], r[4], r[5])
            v = v.normalized() if v.length() > 0.0 else Vector3.UP
            # Standing quad whose length runs along (sin a cos az, -cos a, -sin a sin az).
            samples.append_array([r[0], r[1], r[2], atan2(sqrt(v.x * v.x + v.z * v.z), -v.y), r[6], r[7]])
            azimuth.append(atan2(-v.z, v.x))
            fades.append(r[8])
            hots.append(r[9])
    out.samples = samples
    out.azimuth = azimuth
    out.fades = fades
    out.hots = hots

func _parse_quality(level: Variant) -> int:
    if level is String:
        var s := String(level).strip_edges().to_lower()
        if s == "low":
            return QUALITY_LOW
        if s == "medium":
            return QUALITY_MEDIUM
        if s == "high":
            return QUALITY_HIGH
        push_error("AssetStudio Effect.set_quality: unknown quality tier '%s'; expected 'low', 'medium', or 'high'. Keeping current quality %d." % [level, quality])
        return quality
    return clampi(int(level), QUALITY_LOW, QUALITY_HIGH)

func get_cancel_alpha() -> float:
    return _cancel_alpha

func is_stopped() -> bool:
    return _stopped

func get_volume_quality_scale() -> float:
    if quality <= QUALITY_LOW:
        return 0.4
    if quality == QUALITY_MEDIUM:
        return 0.65
    return 1.0

func _sync_volume_quality() -> void:
    var vol := get_node_or_null("Volume")
    if vol != null and "quality" in vol:
        vol.quality = get_volume_quality_scale()

func play(seed_override: int = -1, target: Variant = null, normal: Vector3 = Vector3.UP):
    _seed_override = seed_override
    if target is Vector3:
        if is_inside_tree():
            global_position = target
        else:
            position = target
        if normal.length_squared() > 0.0001 and not normal.normalized().is_equal_approx(Vector3.UP):
            basis = Basis(Quaternion(Vector3.UP, normal.normalized()))
    trigger()

func trigger():
    _stopped = false
    _cancelling = false
    _cancel_elapsed = 0.0
    _cancel_alpha = 1.0
    _cancel_cutoff = -1.0
    _cancel_active.clear()
    _manual_hit = false
    _manual_hit_frame = -1.0
    _manual_hit_has_point = false
    seek_frame(0)
    playing = true

func trigger_hit(point: Vector3 = Vector3.ZERO, normal: Vector3 = Vector3.UP, has_point: bool = false) -> void:
    if _cancelling or _stopped:
        return
    if CLIP.has("event") and int(CLIP.event) >= 0 and frame < float(CLIP.event):
        frame = float(CLIP.event)
    _manual_hit = true
    _manual_hit_frame = frame
    _manual_hit_has_point = has_point
    if has_point:
        _manual_hit_point = to_local(point) if is_inside_tree() else point
        _manual_hit_normal = (global_transform.basis.transposed() * normal).normalized() if (is_inside_tree() and normal.length_squared() > 0.0001) else (normal.normalized() if normal.length_squared() > 0.0001 else Vector3.UP)
    else:
        _manual_hit_point = Vector3.ZERO
        _manual_hit_normal = Vector3.UP
    seek_frame(frame)

func cancel(immediate: bool = false) -> void:
    if immediate or cancel_fade_duration <= 0.0:
        stop()
        return
    if _stopped:
        return
    if not _cancelling:
        _cancelling = true
        _cancel_elapsed = 0.0
        _cancel_alpha = 1.0
        _cancel_cutoff = frame
        _cancel_active.clear()
        var idx := clampi(int(frame), 0, int(CLIP.frames))
        for layer in layers:
            var a: float = layer.alpha[idx] if layer.has("alpha") else float(layer.opacity)
            _cancel_active.append(a > 0.001)
    _refresh_colors()

func stop() -> void:
    playing = false
    _stopped = true
    _cancelling = false
    _cancel_alpha = 0.0
    for index in batches.size():
        batches[index].visible = false
        if glows[index]:
            glows[index].visible = false
        if ribbons[index]:
            ribbons[index].visible = false
        for art in arts[index]:
            art.node.visible = false

func set_quality(level: Variant) -> void:
    quality = _parse_quality(level)
    _sync_volume_quality()
    if not _stopped and not batches.is_empty():
        seek_frame(frame)

func reset_for_pool() -> void:
    stop()
    frame = 0.0
    _cancel_elapsed = 0.0
    _cancel_alpha = 1.0
    _cancel_cutoff = -1.0
    _cancel_active.clear()
    _manual_hit = false
    _manual_hit_frame = -1.0
    _manual_hit_has_point = false
    _manual_hit_point = Vector3.ZERO
    _manual_hit_normal = Vector3.UP
    _seed_override = -1
    _impacts.clear()
    _rain.clear()
    impact_age = -1.0
    impact_point = Vector3.ZERO
    impact_normal = Vector3.UP
    for index in batches.size():
        batches[index].multimesh.visible_instance_count = 0
        if glows[index]:
            glows[index].multimesh.visible_instance_count = 0
        if ribbons[index]:
            (ribbons[index].mesh as ArrayMesh).clear_surfaces()
    tint = Color.WHITE
    intensity = _default_intensity
    speed = 1.0
    duration = 0.0
    radius = _default_radius
    quality = QUALITY_HIGH
    _sync_volume_quality()

# Share one attachment per skeleton bone, even when repeatedly spawning effects.
func _bone_socket(skeleton: Skeleton3D, bone: String) -> BoneAttachment3D:
    for child in skeleton.get_children():
        if child is BoneAttachment3D and child.has_meta("_assetstudio_socket") and child.bone_name == bone:
            return child
    var attachment := BoneAttachment3D.new()
    attachment.set_meta("_assetstudio_socket", true)
    skeleton.add_child(attachment)
    attachment.bone_name = bone
    return attachment

func attach_to(target: Node3D, socket: String = "") -> bool:
    if not is_instance_valid(target) or target == self or is_ancestor_of(target):
        return false
    var mount := target
    if not socket.is_empty():
        if target is Skeleton3D and target.find_bone(socket) >= 0:
            mount = _bone_socket(target, socket)
        else:
            mount = target.get_node_or_null(NodePath(socket)) as Node3D
        if not mount or mount == self or is_ancestor_of(mount):
            return false
    if not get_parent():
        mount.add_child(self)
    elif get_parent() != mount:
        reparent(mount, false)
    position = Vector3.ZERO
    rotation = Vector3.ZERO
    return true

func _refresh_colors():
    for index in batches.size():
        var layer: Dictionary = layers[index]
        var locked_out := _cancelling and index < _cancel_active.size() and not _cancel_active[index]
        var color := _colors[index] * tint
        color.a *= intensity * _cancel_alpha * (0.0 if (_stopped or locked_out) else (layer.alpha[int(frame)] if layer.has("alpha") else layer.opacity))
        if layer.get("impactResponse", "") == "burst" and _impacts.has(layer.id):
            color.a *= pow(maxf(0.0, 1.0-_impacts[layer.id].age/13.0), 1.6)
        color.a = clampf(color.a, 0.0, 1.0)
        var mat: ShaderMaterial = batches[index].multimesh.mesh.material
        mat.set_shader_parameter("color", color)
        var layer_tint := _tints[index] * tint
        layer_tint.a = color.a
        mat.set_shader_parameter("tint", layer_tint)
        if layer.has("hotColor"):
            var heat: Array = layer.hotColor
            var hot_color := Color(heat[0], heat[1], heat[2]).linear_to_srgb() * tint
            hot_color.a = color.a
            mat.set_shader_parameter("hot_color", hot_color)
        if glows[index]:
            var halo := layer_tint
            halo.a *= CLIP.glowOpacity
            glows[index].multimesh.mesh.material.set_shader_parameter("color", halo)
        if ribbons[index]:
            ribbons[index].material_override.set_shader_parameter("color", layer_tint)
        if not arts[index].is_empty():
            var paint: Array = layer.paint
            var hue := Color(paint[0], paint[1], paint[2]) * tint.srgb_to_linear()
            for art in arts[index]:
                var art_mat: ShaderMaterial = art.node.material_override
                art_mat.set_shader_parameter("paint", Vector3(hue.r, hue.g, hue.b))
                art_mat.set_shader_parameter("alpha", color.a)

func _columns(layer: Dictionary) -> int:
    var n := int(layer.get("columns", 0))
    return n if n > 0 else 4

func _contacts() -> bool:
    return scene_contacts and collision_mask != 0 and radius > 0 and CLIP.get("spatial", false) and CLIP.get("surface", "") == "flow"

func _advance(delta: float):
    var fps: float = CLIP.frames / duration if duration > 0.0 else 30.0
    seek_frame(frame + delta * fps * speed)

func _process(delta):
    _place_layers()
    if _cancelling:
        _cancel_elapsed += delta
        _cancel_alpha = clampf(1.0 - _cancel_elapsed / cancel_fade_duration, 0.0, 1.0) if cancel_fade_duration > 0.0 else 0.0
        if _cancel_alpha <= 0.0:
            stop()
            return
        _refresh_colors()
    if playing and not _contacts():
        _advance(delta)

# Face-turning layers need the layer's own world transform (MODEL_MATRIX of a MultiMesh
# instance includes the instance).
# A layer's node transform: the radius scale and its placement (`place`: quaternion x, y,
# z, w and lift in design radii; core_daemon/vfx_design.py PLACE).
func _placed(layer: Dictionary) -> Transform3D:
    var scaled := Transform3D(Basis.from_scale(Vector3.ONE * radius), Vector3.ZERO)
    if not layer.has("place"):
        return scaled
    var p: Array = layer.place
    return scaled * Transform3D(Basis(Quaternion(p[0], p[1], p[2], p[3])), Vector3(0.0, p[4], 0.0))

func _place_layers():
    for index in batches.size():
        if layers[index].get("face", false) and batches[index].is_inside_tree():
            var world: Transform3D = batches[index].global_transform
            batches[index].multimesh.mesh.material.set_shader_parameter("layer_world", world)
            if ribbons[index]:
                ribbons[index].material_override.set_shader_parameter("layer_world", world)

# Ribbon strip of one layer at the current frame: polylines from the package (bolt,
# slash), or for a trail the instance's own sampled path over the previous frames.
func _ribbon_lines(index: int, layer: Dictionary) -> Array:
    var out := []
    var f := int(frame)
    var p: Array = layer.samples
    if layer.has("runs"):
        var starts: PackedInt32Array = _frame_runs[index]
        var points: PackedInt32Array = _run_points[index]
        for r in range(starts[f], starts[f + 1]):
            var line := []
            for q in range(points[r], points[r + 1]):
                line.append(Vector4(layer.lines[4*q], layer.lines[4*q+1], layer.lines[4*q+2], layer.lines[4*q+3]))
            out.append(line)
        return out
    var frames: int = CLIP.frames
    var j := 0 if CLIP.loop and f == frames else f
    for i in layer.count:
        var k: int = (f*layer.count + i)*6
        var w: float = p[k+4]
        var h: float = p[k+5]
        if not (w > 0.00001 and h > 0.00001):
            continue
        var line := [Vector4(p[k], p[k+1], p[k+2], 0.0)]
        var along := [0.0]
        var total := 0.0
        for back in range(1, int(CLIP.trailFrames) + 1):
            if total >= h:
                break
            var b := posmod(j - back, frames) if CLIP.loop else maxi(0, j - back)
            var o: int = (b*layer.count + i)*6
            var a: Vector4 = line[line.size() - 1]
            var next := Vector3(p[o], p[o+1], p[o+2])
            var d := Vector3(a.x, a.y, a.z).distance_to(next)
            if d > CLIP.trailGap:
                break
            if total + d > h:
                next = Vector3(a.x, a.y, a.z).lerp(next, (h - total) / d)
            total += minf(d, h - total)
            line.append(Vector4(next.x, next.y, next.z, 0.0))
            along.append(total)
        for q in line.size():
            var point: Vector4 = line[q]
            point.w = w * (1.0 - 0.8 * (along[q] / total if total > 0 else 0.0)) / 2.0
            line[q] = point
        out.append(line)
    return out

func _build_ribbon(index: int, layer: Dictionary):
    var verts := PackedVector3Array()
    var tangents := PackedVector3Array()
    var uv := PackedVector2Array()
    var uv2 := PackedVector2Array()
    var indices := PackedInt32Array()
    for line in _ribbon_lines(index, layer):
        var n: int = line.size()
        if n < 1:
            continue
        var first := verts.size()
        for k in range(-1, n + 1):
            var j := clampi(k, 0, n - 1)
            var a: Vector4 = line[maxi(0, j - 1)]
            var b: Vector4 = line[mini(n - 1, j + 1)]
            var t := Vector3(a.x - b.x, a.y - b.y, a.z - b.z)
            t = t / t.length() if t.length() > 1e-9 else Vector3.UP
            var cap := 1.0 if k < 0 else (-1.0 if k >= n else 0.0)
            var along := 0.5 if n == 1 or k < 0 or k >= n else 1.0 - float(j) / (n - 1)
            var point: Vector4 = line[j]
            for side in [0.0, 1.0]:
                verts.append(Vector3(point.x, point.y, point.z))
                tangents.append(t)
                # Image rows start at the head (v = 1 in the workshop strip).
                uv.append(Vector2(side, 1.0 - along))
                uv2.append(Vector2(cap, point.w))
        for k in n + 1:
            var a := first + 2*k
            indices.append_array([a, a+1, a+2, a+1, a+3, a+2])
    var mesh: ArrayMesh = ribbons[index].mesh
    mesh.clear_surfaces()
    if indices.is_empty():
        return
    var arrays := []
    arrays.resize(Mesh.ARRAY_MAX)
    arrays[Mesh.ARRAY_VERTEX] = verts
    arrays[Mesh.ARRAY_NORMAL] = tangents
    arrays[Mesh.ARRAY_TEX_UV] = uv
    arrays[Mesh.ARRAY_TEX_UV2] = uv2
    arrays[Mesh.ARRAY_INDEX] = indices
    mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)

func _physics_process(delta):
    if _pending:
        seek_frame(frame)
    elif playing and _contacts():
        _advance(delta)

func _point(values: Array, k: int) -> Vector3:
    return Vector3(values[k], values[k+1], values[k+2])

func _trace(a: Vector3, b: Vector3) -> Dictionary:
    _query.from = to_global(a * radius)
    _query.to = to_global(b * radius)
    var length := _query.from.distance_to(_query.to)
    if length < 0.000001:
        return {}
    var hit := _space.intersect_ray(_query)
    if not hit.is_empty():
        hit.fraction = _query.from.distance_to(hit.position) / length
        hit.position = to_local(hit.position) / radius
        hit.normal = (global_transform.basis.transposed() * Vector3(hit.normal)).normalized()
    return hit

func _sweep(layer: Dictionary):
    var start := _point(layer.samples, 0)
    for i in range(1, int(frame)+1):
        var end := _point(layer.samples, i*layer.count*6)
        var hit := _trace(start, end)
        if not hit.is_empty():
            var age: float = frame - (i-1 + hit.fraction)
            _impacts[layer.id] = {"age":age, "point":hit.position * radius, "normal":hit.normal}
            if impact_age < 0 or age < impact_age:
                impact_age = age
                impact_point = hit.position * radius
                impact_normal = hit.normal
            return
        start = end

func _wind(wet: bool, t: float, phase: float) -> float:
    return 0.17*(1-t) if wet else 0.1*sin(TAU*t+phase)

func _weather(layer: Dictionary, i: int, pose: Transform3D) -> Transform3D:
    var splash: bool = layer.motion == "splash"
    var wet: bool = splash or layer.form == "drop" or layer.form == "wave"
    var offset: int = int(frame)*layer.count if layer.landing.size() > layer.count*3 else 0
    var ground := _point(layer.landing, 3*(offset+i))
    var phase := fposmod((CLIP.seed+31*i)*0.61803398875, 1.0)*5
    var hit: Dictionary = {}
    if wet and _rain.has(ground):
        hit = _rain[ground]
    else:
        var start := Vector3(ground.x+_wind(wet,0,phase), 1.75, ground.z)
        var steps := 1 if wet else 6
        for k in range(1,steps+1):
            var t := float(k)/steps
            var end := Vector3(ground.x+_wind(wet,t,phase), lerpf(1.75,ground.y,t), ground.z)
            hit = _trace(start,end)
            if not hit.is_empty():
                hit.fraction = (k-1+hit.fraction)/steps
                break
            start = end
        if wet:
            _rain[ground] = hit
    if hit.is_empty() or hit.position.y <= ground.y + 0.00001:
        return pose
    if splash:
        pose.origin = hit.position + hit.normal * 0.004
        pose.basis = Basis(Quaternion(Vector3.UP,hit.normal))*pose.basis
    else:
        var t := clampf((1.75 + layer.lift - pose.origin.y)/(1.75-ground.y),0.0,1.0)
        pose.origin.y = lerpf(1.75,hit.position.y,t)+layer.lift
        pose.origin.x = lerpf(ground.x+0.17,hit.position.x,t) if wet else ground.x+_wind(false,t*hit.fraction,phase)
        var limit := 2*maxf(0.00001,(pose.origin-Vector3(hit.position)).dot(hit.normal))
        pose.basis.z = pose.basis.z.limit_length(limit)
        if not wet:
            pose.basis.x = pose.basis.x.limit_length(limit)
    return pose

func _burst(layer: Dictionary, impact: Dictionary, i: int, pose: Transform3D) -> Transform3D:
    var t: float = impact.age/13.0
    var outward := Basis(Quaternion(Vector3.UP,impact.normal))
    if layer.count == 1 or CLIP.get("excludeParticles",false):
        pose.origin = impact.point/radius + impact.normal*0.035
        var size := 0.23+0.79*exp(-5*t)
        pose.basis = pose.basis.orthonormalized()
        pose.basis = pose.basis.scaled_local(Vector3(size,1,size))
    else:
        var angle := 2.399963*i
        var direction := outward*Vector3(cos(angle),0.38+(i%4)*0.23,sin(angle)).normalized()
        var distance := 0.048 + (0.24+(i%5)*0.079)*t*(2-t)
        pose.origin = impact.point/radius + direction*distance - Vector3.UP*(0.14*t*t)
        pose.basis = Basis(Quaternion(Vector3.BACK,direction)).scaled_local(Vector3(0.061,1,0.23-0.15*t))
    return pose

func seek_frame(sample_frame: float):
    _stopped = false
    frame = max(0.0, sample_frame)
    if frame >= CLIP.frames:
        if CLIP.loop and not _cancelling:
            frame = fmod(frame, CLIP.frames)
        else:
            frame = CLIP.frames
            playing = false
    _impacts.clear()
    impact_age = -1.0
    impact_point = Vector3.ZERO
    impact_normal = Vector3.UP
    _space = null
    _rain.clear()
    # Physics may run on another thread. Always finish a manual seek during
    # the next safe query window when called from an idle callback.
    _pending = _contacts() and _threaded and not Engine.is_in_physics_frame()
    if _contacts() and not _pending and is_inside_tree():
        _space = get_world_3d().direct_space_state
        _query.collision_mask = collision_mask
        if _space != null:
            for stream in layers:
                if stream.get("motion", "") == "stream":
                    _sweep(stream)
    if _manual_hit:
        var hit_age := maxf(0.0, frame - _manual_hit_frame)
        impact_age = hit_age
        impact_point = _manual_hit_point
        impact_normal = _manual_hit_normal
        for item in layers:
            if item.get("impactResponse", "") == "burst" or item.get("motion", "") == "stream":
                _impacts[item.id] = {"age": hit_age, "point": _manual_hit_point, "normal": _manual_hit_normal}
    _refresh_colors()
    _place_layers()
    var has_primary := false
    for item in layers:
        if not item.has("artOf"):
            has_primary = true
            break
    for index in batches.size():
        var layer = layers[index]
        var batch = batches[index]
        var glow = glows[index]
        var ribbon = ribbons[index]
        var p = layer.samples
        if glow:
            glow.visible = false
        if ribbon:
            ribbon.visible = false
        for art in arts[index]:
            art.node.visible = false
        var locked_out: bool = _cancelling and index < _cancel_active.size() and not _cancel_active[index]
        var secondary: bool = layer.has("artOf")
        if locked_out or (quality <= QUALITY_LOW and secondary and has_primary):
            batch.visible = false
            continue
        if _impacts.has(layer.get("followStream", "")):
            batch.visible = false
            continue
        var impact: Dictionary = _impacts.get(layer.id, {})
        var burst: bool = not impact.is_empty() and layer.get("impactResponse", "") == "burst"
        var weather: bool = _space != null and layer.has("landing")
        var single := burst and bool(CLIP.get("excludeParticles",false))
        batch.visible = impact.is_empty() or (burst and impact.age < 13 and ((CLIP.loop and not _cancelling) or frame < CLIP.frames))
        if not batch.visible:
            continue
        # A ribbon layer draws its strip; after a scene hit its quads draw the burst.
        var mat: ShaderMaterial = batch.multimesh.mesh.material
        mat.set_shader_parameter("facing", 0 if burst else int(layer.get("facing", 0)))
        # A layer whose particles or meshes the engine draws instead (quads false) has no
        # ribbon either, as in the workshop.
        if ribbon and not burst and layer.get("quads", true):
            batch.visible = false
            ribbon.visible = true
            ribbon.transform = _placed(layer)
            _build_ribbon(index, layer)
            continue
        if p.size() < (int(frame) + 1) * int(layer.count) * 6:
            # No poses for this frame (a layer drawn only by its ribbon or meshes).
            batch.visible = false
            _draw_art(index, layer)
            continue
        var sprite: bool = layer.get("kind", "") == "sprite" and not burst
        var raw_shells: int = CLIP.shellOffsets.size() if glow else 0
        var shells: int = 0 if quality <= QUALITY_LOW else (ceili(raw_shells * 0.5) if quality == QUALITY_MEDIUM else raw_shells)
        var stride: int = 1
        if quality <= QUALITY_LOW and int(layer.count) > 2:
            stride = 3
        elif quality == QUALITY_MEDIUM and (secondary or int(layer.count) > 4):
            stride = 2
        var active_count: int = 1 if single else ((int(layer.count) + stride - 1) / stride)
        batch.multimesh.visible_instance_count = 1 if single else (active_count * (1 + shells))
        batch.transform = _placed(layer)
        if glow:
            glow.visible = true
            glow.transform = batch.transform
            glow.multimesh.visible_instance_count = active_count
        if layer.has("cells"):
            var cell: int = layer.cells[int(frame)]
            var n := _columns(layer)
            mat.set_shader_parameter("tile", Vector4(1.0/n, 1.0/n, float(cell % n)/n, floorf(float(cell)/n)/n))
        var slot_idx := 0
        for i in range(0, int(layer.count), stride):
            if single and slot_idx >= 1:
                break
            var k = (int(frame)*layer.count + i)*6
            var basis := Basis(Vector3.UP, p[k+3]).scaled_local(Vector3(max(.00001,p[k+4]),1,max(.00001,p[k+5])))
            if layer.get("vertical", false) and not sprite:
                basis = Basis(Vector3.RIGHT, PI / 2.0) * basis
            if layer.has("azimuth") and not sprite:
                var heading: int = int(frame)*layer.count+i if layer.azimuth.size() > layer.count else i
                basis = Basis(Vector3.UP, layer.azimuth[heading]) * basis
            var pose := Transform3D(basis, _point(p,k))
            if weather and p[k+4] > 0:
                pose = _weather(layer,i,pose)
            if burst:
                pose = _burst(layer,impact,i,pose)
            batch.multimesh.set_instance_transform(slot_idx,pose)
            # Per particle opacity and heat (ambient particles), else 1 and 0.
            var fade: float = layer.fades[k / 6] if layer.has("fades") else 1.0
            var heat: float = layer.hots[k / 6] if layer.has("hots") else 0.0
            batch.multimesh.set_instance_custom_data(slot_idx, Color(fade, p[k+3], heat, 0.0))
            if glow:
                # Depth shells along the quad's normal, trimmed by quality tier,
                # and a camera-facing glow at the centre.
                var normal := pose.basis.y.normalized()
                var step: float = CLIP.shellStep * maxf(p[k+4], p[k+5])
                for m in shells:
                    var shell := pose
                    shell.origin += normal * step * float(CLIP.shellOffsets[m])
                    batch.multimesh.set_instance_transform(active_count * (m + 1) + slot_idx, shell)
                    batch.multimesh.set_instance_custom_data(active_count * (m + 1) + slot_idx, Color(CLIP.shellFades[m], p[k+3], 0.0, 0.0))
                var size: float = CLIP.glowScale * maxf(p[k+4], p[k+5])
                glow.multimesh.set_instance_transform(slot_idx, Transform3D(Basis.from_scale(Vector3(maxf(size, .00001), 1, maxf(size, .00001))), _point(p,k)))
                glow.multimesh.set_instance_custom_data(slot_idx, Color(1.0, 0.0, 0.0, 0.0))
            slot_idx += 1
        if not layer.get("quads", true):
            batch.visible = false
        _draw_art(index, layer)
