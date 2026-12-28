// Vertices and patterns of everything that is not a volume.
#ifndef ASSETSTUDIO_EFFECT_SURFACE
#define ASSETSTUDIO_EFFECT_SURFACE
#include "EffectCommon.hlsl"

Texture2D av_mask;
SamplerState sampler_av_mask;
Texture2D av_noise;
SamplerState sampler_av_noise;
float av_facing, av_relief, av_curved, av_strips, av_trail, av_line_base, av_line_sets, av_line_strips, av_line_points, av_line_texels;
float4 av_poses;
float av_hold, av_lut_base, av_color_by, av_noise_amount, av_noise_warp, av_edge, av_rim, av_bump, av_response;
float av_chord, av_metres, av_tile, av_mapping, av_rgba;
float4 av_held, av_held_step; // numbers of the outside places that hold a ribbon, -1 for none
float4 av_normal_axis, av_noise_channel, av_noise_scale, av_noise_flow, av_sheet;

struct Corner {
    float3 at : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0; // of a strip: side, point along it
    float2 which : TEXCOORD1; // copy, strip or vertex within the original shape
};
struct Made {
    float3 spot, normal; // in the effect's space
    float4 state; // age, place along the shape, presence, seed
    float2 uv;
    float softness;
};

float2 av_mapped(float2 uv, float4 tr, float angle) {
    float2 d = uv - 0.5;
    float c = cos(angle), s = sin(angle);
    return float2(c * d.x + s * d.y, c * d.y - s * d.x) * tr.xy + 0.5 - tr.zw;
}
float2 av_frame_corner(float i, float2 grid) {
    return float2(fmod(i, grid.x), fmod(floor(i / grid.x), grid.y)) / grid;
}
float av_height_channel(float4 pixel) { return AV_ON(av_rgba) ? pixel.a : pixel.b; }
float av_height_at(float2 uv, float life) {
    int mode = AV_INT(av_mapping);
    if (mode > 0) uv = av_mapped(uv, lut(AV_INT(av_lut_base), 2, life), lut(AV_INT(av_lut_base), 3, life).x);
    if (mode == 2 && any(abs(uv - 0.5) > 0.5)) return 0.0;
    float2 cell = float2(uv.x, 1.0 - uv.y), grid = av_sheet.xy;
    if (mode == 1) cell = frac(cell);
    if (grid.x * grid.y < 1.5) return av_height_channel(av_mask.SampleLevel(sampler_av_mask, cell, 0.0));
    float at = life * av_sheet.z * grid.x * grid.y, i = floor(at);
    float wide, high;
    av_mask.GetDimensions(wide, high);
    float2 inset = 1.0 / float2(wide, high);
    cell = clamp(cell / grid, inset, max(inset, 1.0 / grid - inset));
    return av_height_channel(lerp(av_mask.SampleLevel(sampler_av_mask, av_frame_corner(i, grid) + cell, 0.0),
                av_mask.SampleLevel(sampler_av_mask, av_frame_corner(i + 1.0, grid) + cell, 0.0), at - i));
}

void read_instance(int id, Lens l, Corner v, inout Made o) {
    int a = row_at(av_frame_a, id);
    int b = row_at(av_frame_b, id);
    float4 pa = texel(a);
    float4 pb = texel(b);
    float4 sa = texel(a + 2);
    float f = joined(pa.w, pb.w) ? av_fraction : 0.0;
    float3 centre = lerp(pa.xyz, pb.xyz, f);
    float3 scale = lerp(sa.xyz, texel(b + 2).xyz, f);
    float4 q = between(texel(a + 1), texel(b + 1), f);
    float life = age_between(pa.w, pb.w);
    o.state = float4(life, v.uv.y, presence(life, sa.w), frac((float)id * 0.618034));
    float size = 1.0;
    if (AV_INT(av_facing) == 0) {
        float3 corner = v.at;
        if (av_poses.z > 0.0) {
            float key = clamp(lut(AV_INT(av_lut_base), 3, life).w, 0.0, av_poses.z);
            int lowKey = (int)key, highKey = min(lowKey + 1, (int)av_poses.z);
            int pointIndex = (int)v.which.y;
            int first = (int)av_poses.x + 2 * (max(0, lowKey - 1) * (int)av_poses.y + pointIndex);
            int second = (int)av_poses.x + 2 * ((highKey - 1) * (int)av_poses.y + pointIndex);
            corner = lerp(lowKey == 0 ? corner : texel(first).xyz, texel(second).xyz, frac(key));
            v.normal = lerp(lowKey == 0 ? v.normal : texel(first + 1).xyz, texel(second + 1).xyz, frac(key));
        }
        if (AV_ON(av_relief)) {
            corner.y += av_height_at(v.uv, life) * lut(AV_INT(av_lut_base), 0, life).a;
        }
        o.spot = centre + turn(q, corner * scale);
        o.normal = turn(q, v.normal / max(scale, 0.00001));
        place(life * sa.w, o.spot, o.normal, size);
    } else {
        float3 axis = turn(q, float3(0.0, 1.0, 0.0));
        place(life * sa.w, centre, axis, size);
        float3 right = l.right;
        float3 up = l.up;
        float2 c = v.at.xy * scale.xy * size;
        if (AV_INT(av_facing) == 1) {
            float s = 2.0 * q.z * q.w;
            float k = 1.0 - 2.0 * q.z * q.z;
            c = float2(k * c.x - s * c.y, s * c.x + k * c.y);
            o.softness = scale.x * size * 0.3;
        } else {
            // Seen from its end a streak is a dot, never less.
            float3 to_eye = l.ortho ? l.back : normalize(l.eye - centre);
            axis = normalize(axis);
            float3 flat_axis = axis - to_eye * dot(axis, to_eye);
            float seen = length(flat_axis);
            up = seen > 0.001 ? flat_axis / seen : up;
            right = cross(up, to_eye);
            c = v.at.xy * float2(scale.x, max(scale.x, scale.y * seen)) * size;
        }
        o.spot = centre + right * c.x + up * c.y;
        o.normal = l.back;
    }
}

int line_at(int line_set, int strip, int station) {
    return AV_INT(av_line_base) + ((line_set * AV_INT(av_line_strips) + strip) * AV_INT(av_line_points) + station) * AV_INT(av_line_texels);
}

// Where an outside place was some seconds ago, and the way it had come by then.
float4 outside(float row, float step_size, float ago) {
    float f = clamp(ago / step_size, 0.0, 126.0);
    int i = (int)f;
    return lerp(av_history.Load(int3(i, 2 + AV_INT(row), 0)), av_history.Load(int3(i + 1, 2 + AV_INT(row), 0)), f - (float)i);
}

#ifdef AV_SHADOW
// The built-in pipeline takes the depth of the scene for a camera with the pass for shadows as well.
bool seen_by_lamp(Lens l) {
#ifdef AV_URP
    return true;
#else
    return distance(l.eye, mirrored(_WorldSpaceCameraPos)) > 0.0001 * (1.0 + length(_WorldSpaceCameraPos));
#endif
}
#endif
void read_strip(int id, Lens l, Corner v, inout Made o) {
    int strip = AV_INT(v.which.y);
    int here = AV_INT(v.uv.y);
    int last = AV_INT(av_line_points) - 1;
    float3 centre = 0.0;
    float3 scale = 1.0;
    float4 q = float4(0.0, 0.0, 0.0, 1.0);
    float lasts;
    float life;
    float f = 0.0;
    float ago = 0.0;
    float ago0 = 0.0;
    float ago1 = 0.0;
    int set_a;
    int set_b;
    bool trail = AV_ON(av_trail);
    if (trail) {
        set_a = AV_INT(av_frame_a);
        set_b = AV_INT(av_frame_b);
        float4 a = texel(line_at(set_a, strip, here) + 1);
        float4 b = texel(line_at(set_b, strip, here) + 1);
        f = (a.y >= 0.0 && joined(a.y, b.y)) ? av_fraction : 0.0;
        life = a.y >= 0.0 ? age_between(a.y, b.y) : -1.0;
        lasts = a.z;
        ago = lerp(a.w, b.w, f);
    } else {
        int a = row_at(av_frame_a, id);
        int b = row_at(av_frame_b, id);
        float4 pa = texel(a);
        float4 pb = texel(b);
        float4 sa = texel(a + 2);
        float g = joined(pa.w, pb.w) ? av_fraction : 0.0;
        centre = lerp(pa.xyz, pb.xyz, g);
        scale = lerp(sa.xyz, texel(b + 2).xyz, g);
        q = between(texel(a + 1), texel(b + 1), g);
        life = age_between(pa.w, pb.w);
        lasts = sa.w;
        int sets = AV_INT(av_line_sets);
        set_a = sets > 1 ? (uint)(max(life, 0.0) * av_body_length / av_hold) % (uint)sets : 0;
        set_b = set_a;
    }
    float4 p = lerp(texel(line_at(set_a, strip, here)), texel(line_at(set_b, strip, here)), f);
    // A wide ribbon takes its direction from as long a stretch of the line, so that its sides never cross.
    int next = here > 0 ? here - 1 : 1;
    int reach = clamp((int)(p.w * 0.5 / max(distance(p.xyz, texel(line_at(set_a, strip, next)).xyz), 0.0001)), 1, (uint)(last + 1) / 3u);
    int before = max(here - reach, 0);
    int after = min(here + reach, last);
    float3 a0 = lerp(texel(line_at(set_a, strip, before)), texel(line_at(set_b, strip, before)), f).xyz;
    float3 a1 = lerp(texel(line_at(set_a, strip, after)), texel(line_at(set_b, strip, after)), f).xyz;
    if (trail) {
        ago0 = lerp(texel(line_at(set_a, strip, before) + 1).w, texel(line_at(set_b, strip, before) + 1).w, f);
        ago1 = lerp(texel(line_at(set_a, strip, after) + 1).w, texel(line_at(set_b, strip, after) + 1).w, f);
    }
    float along = texel(line_at(set_a, strip, here) + 1).x;
    float size = scale.x;
    float one = 1.0;
    float3 at = centre + turn(q, p.xyz * scale);
    a0 = centre + turn(q, a0 * scale);
    a1 = centre + turn(q, a1 * scale);
    // Lines with a third texel carry their own width direction in it.
    bool standing = AV_INT(av_line_texels) > 2;
    float travelled = along * av_metres * scale.x;
    float3 normal = turn(q, av_normal_axis.xyz);
    if (standing) {
        float4 section = lerp(texel(line_at(set_a, strip, here) + 2), texel(line_at(set_b, strip, here) + 2), f);
        normal = section.xyz;
        travelled = section.w;
    }
    float3 skip0 = normal;
    float3 skip1 = normal;
    float3 gap = 0.0;
    bool swept = trail && av_held.y > -0.5;
    // How many pictures of the pattern lie before this point.
    float pictures = av_tile > 0.0 ? travelled / av_tile : along;
    if (av_held.x < -0.5) {
        // A point of a trail belongs to the place where the effect was that long ago.
        place(ago, at, normal, size);
        place(ago0, a0, skip0, one);
        place(ago1, a1, skip1, one);
    } else if (trail) {
        // The way of an outside place, or of the line between two of them. The table only holds an offset from it.
        float other = swept ? av_held.y : av_held.x;
        float other_step = swept ? av_held_step.y : av_held_step.x;
        float4 b = outside(av_held.x, av_held_step.x, ago);
        float4 e = outside(other, other_step, ago);
        float3 origin = 0.0;
        place(ago, at, normal, size);
        place(ago, origin, skip0, one);
        at += lerp(b.xyz, e.xyz, swept ? v.uv.x : 0.0) - origin;
        a0 = 0.5 * (outside(av_held.x, av_held_step.x, ago0).xyz + outside(other, other_step, ago0).xyz);
        a1 = 0.5 * (outside(av_held.x, av_held_step.x, ago1).xyz + outside(other, other_step, ago1).xyz);
        gap = e.xyz - b.xyz;
        if (av_tile > 0.0) {
            pictures = (b.w + e.w) * 0.5 / (av_tile * size);
        }
    } else {
        // The line between two outside places: as wide as designed and as long as they are apart.
        float3 from = outside(av_held.x, av_held_step.x, 0.0).xyz;
        float3 way = outside(av_held.y, av_held_step.y, 0.0).xyz - from;
        float3 model_x = mul(av_model, float4(1.0, 0.0, 0.0, 0.0)).xyz;
        float3 model_y = mul(av_model, float4(0.0, 1.0, 0.0, 0.0)).xyz;
        float3 model_z = mul(av_model, float4(0.0, 0.0, 1.0, 0.0)).xyz;
        float apart = length(way);
        float whole = length(model_x);
        float pull = apart / av_chord;
        float3 ahead = apart > 0.00001 ? way / apart : normalize(model_z);
        float3 across = cross(normalize(model_y), ahead);
        across = length(across) > 0.001 ? normalize(across) : normalize(model_x);
        float3 above = cross(ahead, across);
        float3 mid = from + (across * centre.x + above * centre.y + ahead * centre.z) * whole;
        float3 bent = turn(q, p.xyz * scale) * pull;
        a0 = (a0 - centre) * pull;
        a1 = (a1 - centre) * pull;
        at = mid + across * bent.x + above * bent.y + ahead * bent.z;
        a0 = mid + across * a0.x + above * a0.y + ahead * a0.z;
        a1 = mid + across * a1.x + above * a1.y + ahead * a1.z;
        normal = across * normal.x + above * normal.y + ahead * normal.z;
        size *= whole;
        if (av_tile > 0.0) {
            pictures *= pull / whole;
        }
    }
    float3 to_eye = l.ortho ? l.back : normalize(l.eye - at);
    bool lies = AV_INT(av_facing) == 0;
    float3 side = swept ? gap : (standing ? normal : cross(a1 - a0, lies ? normal : to_eye));
    float len = length(side);
    side = len > 0.0000001 ? side / len : l.right;
    o.spot = swept ? at : at + side * (v.uv.x - 0.5) * p.w * size;
    // What always turns its width to the viewer is round.
    o.normal = standing || swept ? cross(side, a1 - a0) : (lies ? normal : to_eye * 0.3 + side * (v.uv.x * 1.9 - 0.95));
#ifdef AV_SHADOW
    // It does not shade itself: a lamp finds it half its width further back.
    if (!standing && !swept && !lies && seen_by_lamp(l)) {
        o.spot -= to_eye * 0.5 * p.w * size;
    }
#endif
    o.state = float4(life, along, presence(life, lasts), frac((float)id * 0.618034 + (float)strip * 0.3819));
    o.uv = float2(v.uv.x, pictures);
}

Made make(Corner v) {
    Made o;
    o.spot = 0.0;
    o.normal = float3(0.0, 1.0, 0.0);
    o.state = 0.0;
    o.uv = v.uv;
    o.softness = 0.0;
    int id = AV_INT(v.which.x);
    Lens l = lens_now();
    if (AV_ON(av_strips)) {
        read_strip(id, l, v, o);
    } else {
        read_instance(id, l, v, o);
    }
    if (o.state.z <= 0.0 || v.which.x > av_shown - 0.5) {
        o.spot = float3(0.0, -1000000.0, 0.0);
    }
    return o;
}

float4 picture(float2 uv, float life, int mode) {
    if (mode > 0) {
        uv = av_mapped(uv, lut(AV_INT(av_lut_base), 2, life), lut(AV_INT(av_lut_base), 3, life).x);
    } else {
        uv.x = saturate(uv.x);
        if (av_tile <= 0.0) uv.y = saturate(uv.y);
    }
    float visible_part = mode == 2 && any(abs(uv - 0.5) > 0.5) ? 0.0 : 1.0;
    // Slopes are taken before the ribbon is cut into pictures, or the step from one to the next would count as one.
    float2 cell = float2(uv.x, 1.0 - uv.y);
    float2 dx = ddx(cell);
    float2 dy = ddy(cell);
    if (mode == 1) {
        cell = frac(cell);
    } else if (mode == 0 && av_tile > 0.0) {
        cell.y = frac(cell.y);
    }
    float2 sheet = av_sheet.xy;
    float4 seen = 0.0;
    if (sheet.x * sheet.y < 1.5) {
        seen = av_mask.SampleGrad(sampler_av_mask, cell, dx, dy);
    } else {
        float at = life * av_sheet.z * sheet.x * sheet.y;
        float i = floor(at);
        cell /= sheet;
        dx /= sheet;
        dy /= sheet;
        float wide, high;
        av_mask.GetDimensions(wide, high);
        // Stay one pixel inside the frame, and never let a step between frames count as a slope.
        float2 inset = max(max(abs(dx), abs(dy)), 1.0 / float2(wide, high));
        cell = clamp(cell, inset, max(inset, 1.0 / sheet - inset));
        float2 a = av_frame_corner(i, sheet), b = av_frame_corner(i + 1.0, sheet);
        seen = lerp(av_mask.SampleGrad(sampler_av_mask, a + cell, dx, dy), av_mask.SampleGrad(sampler_av_mask, b + cell, dx, dy), at - i);
    }
    return visible_part * seen;
}
// The pattern, the coverage after wearing away and uncovering, and the bare outline.
float3 sample_warped(float2 uv, float life, float along, float seed, out float3 pigment, out float2 warped) {
    float n = 1.0;
    float2 bend = 0.0;
    if (av_noise_amount + av_noise_warp > 0.0) {
        float2 grain = av_noise_scale.x == 0.0 ? lut(AV_INT(av_lut_base), 3, life).yz : av_noise_scale.xy;
        float2 at = uv * grain - av_noise_flow.xy * av_seconds + seed * float2(3.7, 5.3);
        n = dot(av_noise.Sample(sampler_av_noise, at), av_noise_channel);
        bend = (float2(av_noise.SampleBias(sampler_av_noise, at * 0.5 + 0.37, 1.5).r, av_noise.SampleBias(sampler_av_noise, at.yx * 0.5 + 0.71, 1.5).r) - 0.5)
            * av_noise_warp * min(1.0, 1.2 / grain);
    }
    warped = uv + bend;
    float4 m = picture(warped, life, AV_INT(av_mapping));
    pigment = AV_ON(av_rgba) ? m.rgb / max(m.a, 1e-6) : 1.0;
    if (AV_ON(av_rgba)) {
        m = float4(m.a, saturate(length(saturate(uv + bend) * 2.0 - 1.0)), m.a, 0.0);
    } else if (av_mapping > 0.0 && av_tile <= 0.0) m.g = picture(uv + bend, life, 0).g;
    // Alpha holds the faint part sixteen times finer: a strong glow would show the steps of red.
    float drawn = max(m.r, m.a / 16.0);
    float4 state = lut(AV_INT(av_lut_base), 1, life);
    float value = drawn * lerp(1.0, n, av_noise_amount);
    float order = lerp(m.b, n, av_noise_amount);
    float worn = state.z * (1.0 + av_edge);
    float open = state.w * (1.0 + av_edge);
    float cover = smoothstep(worn - av_edge, worn, order + 0.0001) * (1.0 - smoothstep(open - av_edge, open, av_tile > 0.0 ? along : m.g));
    return float3(value, cover, drawn);
}
float3 sample_surface(float2 uv, float life, float along, float seed, out float3 pigment) {
    float2 unused;
    return sample_warped(uv, life, along, seed, pigment, unused);
}
float3 pattern(float2 uv, float life, float along, float seed) {
    float3 unused;
    return sample_surface(uv, life, along, seed, unused);
}
float3 paint(float value, float life, float along, float across, float grazing) {
    int by = AV_INT(av_color_by);
    return lut(AV_INT(av_lut_base), 0, by == 0 ? life : (by == 1 ? value : (by == 2 ? along : (by == 3 ? across : saturate(grazing))))).rgb * av_tint.rgb;
}

// What every pixel of these layers gets to know.
struct Carried {
    float4 clip_at : SV_POSITION;
    float4 shown : TEXCOORD0; // age, place along the shape, presence, seed
    float3 uv_soft : TEXCOORD1;
    float3 spot : TEXCOORD2;
    float3 normal : TEXCOORD3;
    float4 screen : TEXCOORD4;
    float2 lifted : TEXCOORD5; // height on the screen, upward
};
Carried carry(Corner v) {
    Made m = make(v);
    Carried o;
    o.clip_at = clip_of(m.spot);
    o.shown = m.state;
    o.uv_soft = float3(m.uv, m.softness);
    o.spot = m.spot;
    o.normal = m.normal;
    o.screen = screen_of(o.clip_at);
    o.lifted = float2(o.clip_at.y * sign(UNITY_MATRIX_P[1][1]), o.clip_at.w);
    return o;
}
float3 to_viewer(Lens l, float3 spot) {
    return l.ortho ? l.back : normalize(l.eye - spot);
}
float4 material_response(float value, float3 pigment) {
    int channel = AV_INT(av_response);
    if (channel == 0) return float4(value, 1.0, 1.0, 1.0);
    float x = channel == 1 ? value : channel == 2 ? dot(pigment, float3(0.2126, 0.7152, 0.0722))
        : channel == 3 ? pigment.r : channel == 4 ? pigment.g : pigment.b;
    float4 r = lut(AV_INT(av_lut_base), 4, x);
    if (r.x < 0.0) r.x = value;
    return r;
}
float sample_height(float2 uv, float life, float along, float seed) {
    float3 pigment;
    float3 p = sample_surface(uv, life, along, seed, pigment);
    return material_response(p.x, pigment).x;
}
float3 bumped(float3 normal, Carried i, float value) {
    float3 bent = normal;
    [branch] if (av_bump != 0.0) {
        float2 uv = i.uv_soft.xy;
        float2 high = av_bump * (float2(sample_height(uv + ddx(uv), i.shown.x, i.shown.y, i.shown.w), sample_height(uv + ddy(uv), i.shown.x, i.shown.y, i.shown.w)) - value);
        float3 right = ddx(i.spot);
        float3 up = ddy(i.spot);
        float3 a = cross(up, normal);
        float3 b = cross(normal, right);
        float size = dot(right, a);
        bent = size == 0.0 ? normal : normalize(abs(size) * normal - sign(size) * (high.x * a + high.y * b));
    }
    return bent;
}
// Fades what faces the camera where it dips into the solid scene.
float soft_edge(Lens l, Carried i) {
    float above = dot(l.back, i.spot - l.eye) - scene_z(i.screen);
    return i.uv_soft.z > 0.0 ? saturate(above / max(i.uv_soft.z, 0.0000001)) : 1.0;
}
#endif
