// Layers that move the picture behind them. That picture is taken before anything transparent is drawn.
#include "EffectSurface.hlsl"
#ifdef AV_URP
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareOpaqueTexture.hlsl"
#else
Texture2D av_scene;
SamplerState sampler_av_scene;
#endif
// 0 for a camera that has no picture of the solid scene.
float av_has_picture;

float3 scene_color(float4 clip_at) {
#ifdef AV_URP
    float4 s = screen_of(clip_at);
    return SampleSceneColor(saturate(s.xy / s.w));
#else
    float4 s = ComputeGrabScreenPos(clip_at);
    return av_scene.SampleLevel(sampler_av_scene, saturate(s.xy / s.w), 0.0).rgb;
#endif
}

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
    // Rows of pixels run upward or downward depending on the target, so the slope is measured against the height.
    float upward = ddy(i.lifted.x / i.lifted.y) < 0.0 ? -1.0 : 1.0;
    float2 slope = float2(ddx(p.x), ddy(p.x) * upward);
    float pixel = max(length(ddx(i.spot)), length(ddy(i.spot)));
    if (alpha <= 0.00002 || !AV_ON(av_has_picture)) {
        discard;
    }
    float3 normal = normalize(i.normal);
    float away = 1.0 - abs(dot(normal, to_viewer(l, i.spot)));
    float power = (state.x + av_rim * away * away * away) * av_intensity;
    float steep = length(slope);
    float2 push = steep > 0.000001 ? -slope / steep * min(1.0, 0.5 * steep / max(pixel, 0.000001)) : 0.0;
    if (AV_ON(av_curved)) {
        // The last bit before the outline fades, or the body would show as a cut-out.
        push += float2(dot(l.right, normal), dot(l.up, normal)) * away * (1.0 - smoothstep(0.65, 1.0, away));
    }
    push = clamp(push * alpha * power * b.reach, -0.12, 0.12);
    float4 moved = b.at;
    moved.xy -= 2.0 * moved.w * float2(push.x * _ScreenParams.y / _ScreenParams.x, push.y * sign(UNITY_MATRIX_P[1][1]));
    return float4(scene_color(moved), saturate(alpha * 8.0));
}
