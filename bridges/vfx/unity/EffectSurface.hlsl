// Vertices and patterns of everything that is not a volume.
#ifndef ASSETSTUDIO_EFFECT_SURFACE
#define ASSETSTUDIO_EFFECT_SURFACE
#include "EffectCommon.hlsl"

Texture2D av_mask;
SamplerState sampler_av_mask;
Texture2D av_noise;
SamplerState sampler_av_noise;
float av_facing, av_relief, av_curved, av_strips, av_trail, av_line_base, av_line_sets, av_line_strips, av_line_points, av_line_texels;
float av_hold, av_lut_base, av_color_by, av_noise_amount, av_noise_warp, av_edge, av_rim;
float4 av_normal_axis, av_noise_channel, av_noise_scale, av_noise_flow, av_sheet;

struct Corner {
    float3 at : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0; // of a strip: side, point along it
    float2 which : TEXCOORD1; // copy, strip
};
struct Made {
    float3 spot, normal; // in the effect's space
    float4 state; // age, place along the shape, presence, seed
    float2 uv;
    float softness;
};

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
        if (AV_ON(av_relief)) {
            corner.y += av_mask.SampleLevel(sampler_av_mask, float2(v.uv.x, 1.0 - v.uv.y), 0.0).b * lut(AV_INT(av_lut_base), 0, life).a;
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
    bool blade = AV_INT(av_line_texels) > 2;
    float3 normal = turn(q, av_normal_axis.xyz);
    if (blade) {
        normal = lerp(texel(line_at(set_a, strip, here) + 2).xyz, texel(line_at(set_b, strip, here) + 2).xyz, f);
    }
    float3 skip0 = normal;
    float3 skip1 = normal;
    // A point of a trail belongs to the place where the effect was that long ago.
    place(ago, at, normal, size);
    place(ago0, a0, skip0, one);
    place(ago1, a1, skip1, one);
    float3 to_eye = l.ortho ? l.back : normalize(l.eye - at);
    bool lies = AV_INT(av_facing) == 0;
    float3 side = blade ? normal : cross(a1 - a0, lies ? normal : to_eye);
    float len = length(side);
    side = len > 0.0000001 ? side / len : l.right;
    o.spot = at + side * (v.uv.x - 0.5) * p.w * size;
    o.normal = blade ? cross(a1 - a0, side) : (lies ? normal : to_eye);
    o.state = float4(life, along, presence(life, lasts), frac((float)id * 0.618034 + (float)strip * 0.3819));
    o.uv = float2(v.uv.x, along);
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

float4 picture(float2 uv, float life) {
    uv = saturate(uv);
    float2 sheet = av_sheet.xy;
    float4 seen = 0.0;
    if (sheet.x * sheet.y < 1.5) {
        seen = av_mask.Sample(sampler_av_mask, float2(uv.x, 1.0 - uv.y));
    } else {
        float at = life * av_sheet.z * sheet.x * sheet.y;
        float i = floor(at);
        float2 cell = float2(uv.x, 1.0 - uv.y) / sheet;
        float2 dx = ddx(cell);
        float2 dy = ddy(cell);
        float wide, high;
        av_mask.GetDimensions(wide, high);
        // Stay one pixel inside the frame, and never let a step between frames count as a slope.
        float2 inset = max(max(abs(dx), abs(dy)), 1.0 / float2(wide, high));
        cell = clamp(cell, inset, max(inset, 1.0 / sheet - inset));
        float2 a = float2(fmod(i, sheet.x), fmod(floor(i / sheet.x), sheet.y)) / sheet;
        float2 b = float2(fmod(i + 1.0, sheet.x), fmod(floor((i + 1.0) / sheet.x), sheet.y)) / sheet;
        seen = lerp(av_mask.SampleGrad(sampler_av_mask, a + cell, dx, dy), av_mask.SampleGrad(sampler_av_mask, b + cell, dx, dy), at - i);
    }
    return seen;
}
// The pattern, the coverage after wearing away and uncovering, and the bare outline.
float3 pattern(float2 uv, float life, float seed) {
    float n = 1.0;
    float2 bend = 0.0;
    if (av_noise_amount + av_noise_warp > 0.0) {
        float2 at = uv * av_noise_scale.xy - av_noise_flow.xy * av_seconds + seed * float2(3.7, 5.3);
        n = dot(av_noise.Sample(sampler_av_noise, at), av_noise_channel);
        bend = (float2(av_noise.SampleBias(sampler_av_noise, at * 0.5 + 0.37, 1.5).r, av_noise.SampleBias(sampler_av_noise, at.yx * 0.5 + 0.71, 1.5).r) - 0.5)
            * av_noise_warp * min(1.0, 1.2 / av_noise_scale.xy);
    }
    float4 m = picture(uv + bend, life);
    // Alpha holds the faint part sixteen times finer: a strong glow would show the steps of red.
    float drawn = max(m.r, m.a / 16.0);
    float4 state = lut(AV_INT(av_lut_base), 1, life);
    float value = drawn * lerp(1.0, n, av_noise_amount);
    float order = lerp(m.b, n, av_noise_amount);
    float worn = state.z * (1.0 + av_edge);
    float open = state.w * (1.0 + av_edge);
    float cover = smoothstep(worn - av_edge, worn, order + 0.0001) * (1.0 - smoothstep(open - av_edge, open, m.g));
    return float3(value, cover, drawn);
}
float3 paint(float value, float life, float along) {
    int by = AV_INT(av_color_by);
    return lut(AV_INT(av_lut_base), 0, by == 0 ? life : (by == 1 ? value : along)).rgb * av_tint.rgb;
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
// Fades what faces the camera where it dips into the solid scene.
float soft_edge(Lens l, Carried i) {
    float above = dot(l.back, i.spot - l.eye) - scene_z(i.screen);
    return i.uv_soft.z > 0.0 ? saturate(above / max(i.uv_soft.z, 0.0000001)) : 1.0;
}
#endif
