// Gas: light given off and taken away along each line of sight.
#include "EffectBehind.hlsl"
Texture3D av_gas_a;
Texture3D av_gas_b;
SamplerState sampler_av_gas_a;
Texture3D av_lattice;
SamplerState sampler_av_lattice;
float av_gas_mix, av_skin, av_param, av_detail, av_detail_scale, av_loop_seconds, av_step_share, av_field, av_ramp_base;
float4 av_drift, av_key_direction, av_key_color, av_ambient;
#define SKIN 0.3 // so much of a fluid makes a liquid's skin: thin sheets do not fill their voxels

struct Box {
    float3 at : POSITION;
    float2 which : TEXCOORD1;
};
struct Seen {
    float4 clip_at : SV_POSITION;
    float3 eye : TEXCOORD0;
    float3 ray : TEXCOORD1;
    float3 metres : TEXCOORD2;
    float3 key_box : TEXCOORD3;
    float3 lamp_box : TEXCOORD4;
    float2 depths : TEXCOORD5;
    float4 at : TEXCOORD6;
    nointerpolation float4 dose : TEXCOORD7;
    nointerpolation float3 smoke_color : TEXCOORD8;
    nointerpolation float4 lamp : TEXCOORD9;
    nointerpolation float2 shown : TEXCOORD10;
    nointerpolation float3 glow : TEXCOORD11;
    nointerpolation float3 right : TEXCOORD12; // of the screen, in metres of the box
    nointerpolation float3 up : TEXCOORD13;
};

Seen vert(Box v) {
    Seen o;
    int id = AV_INT(v.which.x);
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
    o.shown = float2(presence(life, sa.w), frac((float)id * 0.618034));
    o.dose = lerp(texel(a + 3), texel(b + 3), f);
    float4 smoke = lerp(texel(a + 4), texel(b + 4), f);
    float4 shine = lerp(texel(a + 6), texel(b + 6), f);
    o.smoke_color = smoke.rgb * av_tint.rgb;
    o.glow = float3(o.dose.y, smoke.w, shine.w);
    float4 at = lerp(texel(a + 5), texel(b + 5), f);
    o.lamp = float4(shine.rgb * av_tint.rgb, at.w);
    // The edges of the box in the world. They stay at right angles: an effect is only ever scaled as a whole.
    float whole = length(float3(av_model._m00, av_model._m10, av_model._m20));
    float3 x = turn(q, float3(1.0, 0.0, 0.0));
    float3 y = turn(q, float3(0.0, 1.0, 0.0));
    float3 z = turn(q, float3(0.0, 0.0, 1.0));
    float3 ex = mul((float3x3)av_model, x) / whole;
    float3 ey = mul((float3x3)av_model, y) / whole;
    float3 ez = mul((float3x3)av_model, z) / whole;
    float3 middle = mul(av_model, float4(centre, 1.0)).xyz;
    o.metres = scale * whole;
    float3 safe = max(o.metres, 0.0000001);
    Lens l = lens_now();
    float3 from = l.ortho
        ? v.at + float3(dot(l.back, ex), dot(l.back, ey), dot(l.back, ez)) / safe * 4.0 * max(o.metres.x, max(o.metres.y, o.metres.z))
        : float3(dot(l.eye - middle, ex), dot(l.eye - middle, ey), dot(l.eye - middle, ez)) / safe;
    o.eye = from + 0.5;
    o.ray = v.at - from;
    float3 key = normalize(av_key_direction.xyz);
    o.key_box = float3(dot(key, ex), dot(key, ey), dot(key, ez));
    float3 lamp_way = at.xyz - centre;
    o.lamp_box = float3(dot(lamp_way, x), dot(lamp_way, y), dot(lamp_way, z)) * whole;
    float3 start = middle + ex * from.x * o.metres.x + ey * from.y * o.metres.y + ez * from.z * o.metres.z;
    float3 way = ex * o.ray.x * o.metres.x + ey * o.ray.y * o.metres.y + ez * o.ray.z * o.metres.z;
    o.depths = float2(dot(l.back, start - l.eye), dot(l.back, way));
    bool there = o.shown.x > 0.0 && min(o.metres.x, min(o.metres.y, o.metres.z)) > 0.0001 && v.which.x < av_shown - 0.5;
    o.clip_at = clip_of(there ? start + way : float3(0.0, -1000000.0, 0.0));
    o.at = o.clip_at;
    o.right = float3(dot(l.right, ex), dot(l.right, ey), dot(l.right, ez));
    o.up = float3(dot(l.up, ex), dot(l.up, ey), dot(l.up, ez));
    return o;
}

float4 lattice(float3 at) {
    return av_lattice.SampleLevel(sampler_av_lattice, at, 0.0);
}
float4 swell(float3 w) {
    float4 a = lattice(w) - 0.5;
    float4 b = lattice(w * 2.03 + 0.05 * a.xyz + 0.31) - 0.5;
    float4 c = lattice(w * 4.01 + 0.07 * b.xyz + 0.05 * a.yzx + 0.67) - 0.5;
    float4 d = lattice(w * 8.05 + 0.09 * c.xyz + 0.13) - 0.5;
    return a + 0.6 * b + 0.36 * c + 0.2 * d;
}
float4 turbulence(float3 p, float3 size, float seed) {
    float speed = length(av_drift.xyz);
    float drawn = 0.3 * speed / (1.0 + 0.3 * speed);
    float3 way = speed > 0.0 ? av_drift.xyz / max(speed, 0.0000001) : float3(0.0, 1.0, 0.0);
    float3 m = (p - 0.5) * size;
    m -= way * dot(m, way) * drawn;
    float3 w = m * av_detail_scale / 34.0 + seed;
    float3 move = av_drift.xyz * (1.0 - drawn) * av_detail_scale / 34.0;
    float4 n = swell(w - move * av_seconds);
    if (av_loop_seconds <= 0.0 || speed == 0.0) {
        return n;
    }
    float k = av_seconds / av_loop_seconds;
    return lerp(n, swell(w - move * (av_seconds - av_loop_seconds)), k) / sqrt(k * k + (1.0 - k) * (1.0 - k));
}
float tongues(float3 p, float3 size, float seed) {
    float3 w = float3((p.xz - 0.5) * size.xz * av_detail_scale * 0.55 / 34.0, 0.0) + seed * 1.7;
    float rate = length(av_drift.xyz) * av_detail_scale * 0.3 / 34.0;
    float a = lattice(w + float3(0.0, 0.0, av_seconds * rate)).x - 0.5;
    if (av_loop_seconds > 0.0) {
        float k = av_seconds / av_loop_seconds;
        float b = lattice(w + float3(0.0, 0.0, (av_seconds - av_loop_seconds) * rate)).x - 0.5;
        a = lerp(a, b, k) / sqrt(k * k + (1.0 - k) * (1.0 - k));
    }
    float2 c = (p.xz - 0.5) * 2.0;
    return 1.0 - av_detail * clamp(0.42 - a * 1.3 + 0.3 * dot(c, c), 0.0, 0.85);
}
float depth_in(float3 q, float reach) {
    float3 c = (q - 0.5) * 2.0;
    int field = AV_INT(av_field);
    if (field == 1) {
        float r = length(c);
        return min(1.0 - r, av_param > 0.0 ? (r - av_param) / max(0.05, 1.0 - av_param) * 2.0 + 0.15 : 1.0);
    }
    if (field == 2) {
        float wide = lerp(1.0, av_param, saturate(q.y)) * 0.8;
        return min(1.0 - length(c.xz) / max(wide, 0.05), min((reach - q.y) * 1.1, q.y * 12.0 + 0.1));
    }
    if (field == 3) {
        return min((1.0 - length(c.xz)) * 2.4, (1.0 - q.y) / av_param);
    }
    return 1.0 - length(float2((length(c.xz) - 1.0 + av_param * 0.5) / (av_param * 0.5), c.y));
}
float3 gas_at(float3 p, float4 n, float reach) {
    float3 q = p + n.xyz * av_detail * 0.15 * smoothstep(0.0, 0.08, min(p, 1.0 - p));
    float3 made;
    if (AV_INT(av_field) == 0) {
        float3 g = lerp(av_gas_a.SampleLevel(sampler_av_gas_a, q.xzy, 0.0).rgb, av_gas_b.SampleLevel(sampler_av_gas_a, q.xzy, 0.0).rgb, av_gas_mix);
        made = float3(g.rg * max(0.0, 1.0 + n.w * av_detail * 0.9), g.b);
    } else {
        float speed = length(av_drift.xyz);
        float down = speed > 0.0 ? clamp(dot((p - 0.5) * 2.0, av_drift.xyz / max(speed, 0.0000001)), -1.0, 1.0) * min(1.0, speed * 0.5) : 0.0;
        float d = depth_in(q, reach);
        float torn = av_detail * (1.0 + 0.6 * down);
        float thick = saturate(d * 1.6 + n.w * torn * 1.7 * (1.2 - d) - torn * 0.22) * smoothstep(0.0, 0.16, depth_in(p, 1.0));
        made = float3(thick, thick, 1.0);
    }
    return made;
}

// How far it is at least from a point of the box to the nearest gas, in box lengths. A recording keeps it beside the gas;
// detail displaces what is seen by a little more than its strength at most.
float empty_around(float3 p) {
    float room = depth_in(p, 1.0) > 0.0 ? 0.0 : 0.000001;
    if (AV_INT(av_field) == 0) {
        room = min(av_gas_a.SampleLevel(sampler_av_gas_a, p.xzy, 0.0).a, av_gas_b.SampleLevel(sampler_av_gas_a, p.xzy, 0.0).a) - av_detail * 0.16;
    }
    return room;
}

// What the skin of a fluid mirrors: the key light, the lamp of the layer and what is around. `normal` is its normal, `to_eye` the way to
// the viewer, both in metres of the box; `key` and `lamp` what arrives of the two.
float3 shine_of(float3 normal, float3 to_eye, float3 to_key, float3 key, float3 to_lamp, float3 lamp, out float share) {
    // At its outline a skin of voxels has no exact slope, so it never mirrors all of what comes.
    float facing = clamp(dot(normal, to_eye), 0.15, 1.0);
    float a = av_skin * av_skin;
    float sharp = max(a * a, 0.0004);
    share = (0.02 + 0.98 * pow(1.0 - facing, 5.0)) * (1.0 - 0.7 * av_skin);
    float3 back = reflect(-to_eye, normal);
    float3 sum = av_ambient.rgb * lerp(0.6, 1.4, smoothstep(-0.1 - av_skin, 0.1 + av_skin, back.y)) * share;
    [unroll] for (int i = 0; i < 2; i++) {
        float3 way = i == 0 ? to_key : to_lamp;
        float3 middle = normalize(way + to_eye);
        float nl = saturate(dot(normal, way));
        float nh = saturate(dot(normal, middle));
        float lh = saturate(dot(way, middle));
        float d = nh * nh * (sharp - 1.0) + 1.0;
        sum += (i == 0 ? key : lamp) * min(sharp / (d * d), 200.0) * 0.25 / max(lh * lh, 0.1) * (0.02 + 0.98 * pow(saturate(1.0 - lh), 5.0)) * nl;
    }
    return sum;
}

float4 frag(Seen i) : SV_Target {
    // What is behind a skin is drawn into it.
    if (av_skin > 0.0 && !AV_ON(av_has_picture)) {
        discard;
    }
    float3 metres = i.metres;
    float3 way = float3(abs(i.ray.x) < 0.0000001 ? 0.0000001 : i.ray.x, abs(i.ray.y) < 0.0000001 ? 0.0000001 : i.ray.y,
        abs(i.ray.z) < 0.0000001 ? 0.0000001 : i.ray.z);
    float3 t0 = -i.eye / way;
    float3 t1 = (1.0 - i.eye) / way;
    float3 lo = min(t0, t1);
    float3 hi = max(t0, t1);
    float start = max(0.0, max(lo.x, max(lo.y, lo.z)));
    float stop = min(hi.x, min(hi.y, hi.z));
    float solid = scene_z(screen_of(i.at));
    if (i.depths.y < -0.000001) {
        stop = min(stop, (solid - i.depths.x) / i.depths.y);
    }
    if (stop <= start) {
        discard;
    }
    float along = length(i.ray * metres) * (stop - start);
    float finest = min(metres.x, min(metres.y, metres.z));
    // The less light gas gives and takes on the way through, the fewer steps show it as well.
    float strength = finest * (i.dose.z * max(i.glow.r, max(i.glow.g, i.glow.b)) * av_intensity + 0.2 * i.dose.w);
    float count = clamp(ceil(along / finest * clamp(24.0 + 24.0 * strength, 24.0, 72.0) * av_step_share), 8.0, 150.0);
    float dt = (stop - start) / count;
    float thickness = along / (stop - start);
    // Another beginning in every frame: what one leaves of a pattern the next one fills.
    float jitter = frac(52.9829 * frac(dot(i.clip_at.xy, float2(0.06711056, 0.00583715))) + floor(av_seconds * 30.0 + 0.5) * 0.618034);
    float unseen = 1.0;
    float before = 0.0;
    float before_at = start;
    float3 skin_normal = 0.0; // of the skin that is seen first
    float skin_far = 0.0;
    float3 to_eye = -normalize(i.ray * metres);
    float3 light = 0.0;
    float3 key = i.key_box / metres;
    float at = start;
    float stride = dt * max(jitter, 0.05);
    float step_length = length(i.ray) * dt;
    bool within = false;
    [loop] for (int n_step = 0; n_step < 220; n_step++) {
        if (at >= stop || unseen < 0.008) {
            break;
        }
        stride = min(stride, stop - at);
        float middle = at + stride * 0.5;
        float3 p = i.eye + i.ray * middle;
        float far_off = 0.0;
        [branch] if (!within) far_off = empty_around(p);
        if (far_off > 0.0) {
            at += stride + floor(far_off / step_length) * dt;
            stride = dt;
            before = 0.0;
            before_at = at;
            continue;
        }
        float4 n = turbulence(p, metres, i.shown.y);
        float reach = AV_INT(av_field) == 2 ? tongues(p, metres, i.shown.y) : 1.0;
        float3 gas = gas_at(p, n, reach);
        float heat = saturate(gas.r);
        float fire = i.dose.z * smoothstep(0.0, 0.8, heat);
        float smoke = av_skin > 0.0 && gas.g < SKIN ? 0.0 : i.dose.w * gas.g;
        float total = fire + smoke;
        within = total >= 0.003;
        float depth = total * stride * thickness;
        if (depth > 0.2 && stride > dt * 0.04) {
            stride *= 0.5;
            continue;
        }
        at += stride;
        stride = n_step == 0 || depth < 0.01 ? dt : depth < 0.08 ? min(dt, stride * 2.0) : stride;
        if (!within) {
            before = gas.g;
            before_at = middle;
            continue;
        }
        [branch] if (av_skin > 0.0 && before < SKIN && gas.g >= SKIN) {
            // Where the ray enters the fluid. The slope is taken over more than a voxel, or its cells would be seen.
            middle = lerp(before_at, middle, (SKIN - before) / (gas.g - before));
            p = i.eye + i.ray * middle;
            float3 e = 0.012 * finest / metres;
            float3 rise = float3(gas_at(p + float3(e.x, 0.0, 0.0), n, reach).g - gas_at(p - float3(e.x, 0.0, 0.0), n, reach).g,
                gas_at(p + float3(0.0, e.y, 0.0), n, reach).g - gas_at(p - float3(0.0, e.y, 0.0), n, reach).g,
                gas_at(p + float3(0.0, 0.0, e.z), n, reach).g - gas_at(p - float3(0.0, 0.0, e.z), n, reach).g);
            float3 to_shine = i.lamp_box - (p - 0.5) * metres;
            float3 normal = length(rise) > 0.0001 ? -normalize(rise) : to_eye;
            float d2 = dot(to_shine, to_shine);
            float window = saturate(1.0 - d2 * d2 / pow(max(i.lamp.w, 0.01), 4.0));
            float share;
            float3 shine = shine_of(normal, to_eye, normalize(i.key_box), av_key_color.rgb * gas.b, to_shine / max(sqrt(d2), 0.001),
                i.lamp.rgb * av_intensity / max(d2, 0.09) * window * window * 0.32, share);
            light += unseen * shine;
            unseen *= 1.0 - share;
            if (skin_far == 0.0) {
                skin_normal = normal;
                skin_far = max(-i.depths.x - i.depths.y * middle, 0.05);
            }
        }
        before = gas.g;
        before_at = middle;
        float3 source = 0.0;
        if (fire > 0.0) {
            source += fire * lut(AV_INT(av_ramp_base), 0, heat).rgb * av_tint.rgb * i.glow * av_intensity * lerp(0.05, 1.0, heat * heat);
        }
        if (smoke > 0.0) {
            float3 arrive = av_ambient.rgb;
            [branch] if (any(av_key_color.rgb > 0.0)) {
                float near = gas_at(p + key * 0.09 * finest, n, reach).g;
                float far = gas_at(p + key * 0.28 * finest, n, reach).g;
                arrive += av_key_color.rgb * exp(-(near + 2.0 * far) * i.dose.w * 0.1 * finest) * lerp(0.35, 1.0, gas.b);
            }
            float3 to_lamp = i.lamp_box - (p - 0.5) * metres;
            // What shines is a body, not a point: gas beside it must not burn out in a bright ball.
            float body = max(0.3, i.lamp.w * 0.1);
            float d2 = dot(to_lamp, to_lamp) + body * body;
            float window = saturate(1.0 - d2 * d2 / pow(max(i.lamp.w, 0.01), 4.0));
            [branch] if (window > 0.0 && any(i.lamp.rgb > 0.0)) {
                float3 toward = to_lamp / sqrt(d2) / metres;
                float through = gas_at(p + toward * 0.12 * finest, n, reach).g + gas_at(p + toward * 0.3 * finest, n, reach).g;
                arrive += i.lamp.rgb * av_intensity / d2 * window * window * 0.32 * lerp(0.12, 1.0, exp(-through * i.dose.w * 0.16 * finest));
            }
            source += smoke * i.smoke_color * arrive;
        }
        float kept = exp(-depth);
        light += unseen * (1.0 - kept) * source / total;
        unseen *= kept;
    }
    [branch] if (skin_far > 0.0) {
        light += unseen * behind(i.at, i.clip_at.xy, float2(dot(i.right, skin_normal), dot(i.up, skin_normal)), abs(dot(skin_normal, to_eye)), av_skin, skin_far);
        unseen = 0.0;
    }
    float cover = (1.0 - unseen) * i.shown.x;
    if (cover < 0.002) {
        discard;
    }
    return lit_output(light * i.shown.x, cover);
}
