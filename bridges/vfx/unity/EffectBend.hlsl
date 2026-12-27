// Layers that move the picture behind them.
#include "EffectSurface.hlsl"
#include "EffectBehind.hlsl"

struct Bent {
    Carried c;
    float4 at : TEXCOORD6;
    float reach : TEXCOORD7;
};
Bent vert(Corner v) {
    Bent o;
    o.c = carry(v);
    o.at = o.c.clip_at;
    Lens l = lens_now();
    o.reach = 0.05 * abs(UNITY_MATRIX_P[1][1]) / (l.ortho ? 1.0 : max(-dot(l.back, o.c.spot - l.eye), 0.05));
    return o;
}
float4 frag(Bent b) : SV_Target {
    Carried i = b.c;
    Lens l = lens_now();
    float3 p = pattern(i.uv_soft.xy, i.shown.x, i.shown.y, i.shown.w);
    float4 state = lut(AV_INT(av_lut_base), 1, i.shown.x);
    float alpha = p.x * p.y * state.y * i.shown.z * soft_edge(l, i);
    // Rows of pixels run upward or downward depending on the target, so what goes along them is measured against the height.
    // A row takes half of `row` of the height, whatever the size at which the picture is drawn.
    float row = ddy(i.lifted.x / i.lifted.y), upward = row < 0.0 ? -1.0 : 1.0;
    float2 slope = float2(ddx(p.x), ddy(p.x) * upward);
    float3 right = ddx(i.spot), up = ddy(i.spot) * upward;
    if (alpha <= 0.00002 || !AV_ON(av_has_picture)) {
        discard;
    }
    float3 normal = normalize(i.normal);
    float away = 1.0 - abs(dot(normal, to_viewer(l, i.spot)));
    float power = (state.x + av_rim * away * away * away) * av_intensity;
    float steep = length(slope);
    float2 way = steep > 0.000001 ? slope / steep : 0.0;
    // Metres of the surface that a pixel takes on the way up the pattern: seen from its side the surface has less room to move things.
    float pixel = max(length(right * way.x + up * way.y), 0.000001);
    // No farther than to the crest of the pattern, or what lies there would show on both sides of it.
    float2 push = -way * 0.5 * abs(row) * min(0.1 * alpha * power * min(1.0, 0.5 * steep / pixel) / pixel, max(0.0, 1.0 - p.x) / max(steep, 0.000001));
    if (AV_ON(av_curved)) {
        // The last bit before the outline fades, or the body would show as a cut-out.
        push += float2(dot(l.right, normal), dot(l.up, normal)) * away * (1.0 - smoothstep(0.65, 1.0, away)) * alpha * power * b.reach;
    }
    return float4(scene_color(pushed(b.at, clamp(push, -0.12, 0.12))), saturate(alpha * 8.0));
}
