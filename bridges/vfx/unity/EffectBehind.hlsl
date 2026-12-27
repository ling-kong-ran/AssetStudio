// The picture of the solid scene, for layers that bend it or show it through themselves. It is taken before anything transparent is drawn.
#ifndef ASSETSTUDIO_EFFECT_BEHIND
#define ASSETSTUDIO_EFFECT_BEHIND
#include "EffectCommon.hlsl"
#ifdef AV_URP
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareOpaqueTexture.hlsl"
#else
Texture2D av_scene;
#endif
SamplerState av_linear_clamp_sampler;
// 0 for a camera that has no picture of the solid scene.
float av_has_picture;

float3 scene_color(float4 clip_at) {
#ifdef AV_URP
    float4 s = screen_of(clip_at);
    return SAMPLE_TEXTURE2D_X_LOD(_CameraOpaqueTexture, av_linear_clamp_sampler, UnityStereoTransformScreenSpaceTex(saturate(s.xy / s.w)), 0.0).rgb;
#else
    float4 s = ComputeGrabScreenPos(clip_at);
    return av_scene.SampleLevel(av_linear_clamp_sampler, saturate(s.xy / s.w), 0.0).rgb;
#endif
}
// The place that lies so far to the left and below on the screen, in shares of its height.
float4 pushed(float4 clip_at, float2 push) {
    clip_at.xy -= 2.0 * clip_at.w * float2(push.x * _ScreenParams.y / _ScreenParams.x, push.y * sign(UNITY_MATRIX_P[1][1]));
    return clip_at;
}
// The scene behind something clear, as linear light. `aside` is how much of its normal points to the right and up on the screen, `facing`
// how much of it to the viewer, `far_off` the distance from the viewer.
float3 behind(float4 clip_at, float2 pixel, float2 aside, float facing, float rough, float far_off) {
    float reach = 0.05 * abs(UNITY_MATRIX_P[1][1]) / (lens_now().ortho ? 1.0 : max(far_off, 0.05));
    // Straight through the middle, and the more aside the more the surface turns away: by up to a tenth of a metre.
    float2 push = clamp(aside * (1.0 - facing) * 2.0 * reach, -0.12, 0.12);
    float3 seen = 0.0;
    float wide = rough * rough * reach;
    float turned = 6.2831853 * frac(52.9829 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
    [unroll] for (int i = 0; i < 8; i++) {
        float angle = 2.39996323 * (float)i + turned;
        seen += scene_color(pushed(clip_at, push - wide * sqrt(((float)i + 0.5) / 8.0) * float2(cos(angle), sin(angle))));
    }
    seen /= 8.0;
#ifdef UNITY_COLORSPACE_GAMMA
    seen = pow(max(seen, 0.0), 2.2);
#endif
    return seen;
}
#endif
