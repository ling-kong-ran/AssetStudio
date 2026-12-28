// Layers that shine or cover: premultiplied, so that both kinds blend in one state.
#include "EffectSurface.hlsl"
float av_covers;

Carried vert(Corner v) {
    return carry(v);
}
float4 frag(Carried i) : SV_Target {
    Lens l = lens_now();
    float3 pigment;
    float3 p = sample_surface(i.uv_soft.xy, i.shown.x, i.shown.y, i.shown.w, pigment);
    float4 state = lut(AV_INT(av_lut_base), 1, i.shown.x);
    float alpha = p.x * p.y * state.y * i.shown.z * soft_edge(l, i);
    if (alpha <= 0.00002) {
        discard;
    }
    float away = 1.0 - abs(dot(normalize(i.normal), to_viewer(l, i.spot)));
    float power = (state.x + av_rim * away * away * away) * av_intensity;
    return lit_output(pigment * paint(p.x * p.y, i.shown.x, i.shown.y, i.uv_soft.x, away) * power * alpha, AV_ON(av_covers) ? alpha : 0.0);
}
