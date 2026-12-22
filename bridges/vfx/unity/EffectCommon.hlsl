// The same steps as src/vfx/shaders.ts, in HLSL. Change them together.
// Effects are right-handed and Unity is left-handed. Everything here is worked out in the space of the effect, where x
// points the other way; `mirrored` goes from one to the other, in both directions.
#ifndef ASSETSTUDIO_EFFECT_COMMON
#define ASSETSTUDIO_EFFECT_COMMON
#ifdef AV_URP
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"
#else
#include "UnityCG.cginc"
UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
#endif

Texture2D<float4> av_data;
Texture2D<float4> av_history;
float4x4 av_model;
// Whole numbers and switches travel as floats: a property block has no other kind on every Unity version.
float av_row_base, av_row_count, av_row_texels, av_frame_a, av_frame_b, av_fraction;
float av_entered, av_left_since, av_fade, av_body_length, av_wraps, av_body, av_attached;
float av_history_step, av_seconds, av_intensity, av_shown;
float4 av_tint;
#define AV_INT(x) ((int)((x) + 0.5))
#define AV_ON(x) ((x) > 0.5)

float3 mirrored(float3 v) {
    return float3(-v.x, v.y, v.z);
}

struct Lens {
    float3 right, up, back, eye;
    bool ortho;
};
// Taken from the matrices alone, so that it also holds for the view of a lamp that draws shadows.
Lens lens_now() {
    float4x4 v = UNITY_MATRIX_V;
    Lens l;
    l.right = mirrored(v[0].xyz);
    l.up = mirrored(v[1].xyz);
    l.back = mirrored(v[2].xyz);
    l.eye = mirrored(-(v[0].xyz * v[0].w + v[1].xyz * v[1].w + v[2].xyz * v[2].w));
    l.ortho = UNITY_MATRIX_P[3][3] > 0.5;
    return l;
}
float4 clip_of(float3 spot) {
    return mul(UNITY_MATRIX_VP, float4(mirrored(spot), 1.0));
}
// Where a clip position lies in a picture of the screen, before dividing by w.
float4 screen_of(float4 clip_at) {
    float4 o = clip_at * 0.5;
    o.xy = float2(o.x, o.y * _ProjectionParams.x) + o.w;
    o.zw = clip_at.zw;
    return o;
}
// Distance of the solid scene behind a pixel, as a view space z.
float scene_z(float4 screen) {
    float2 uv = screen.xy / screen.w;
#ifdef AV_URP
    float raw = SampleSceneDepth(uv);
    float eye = LinearEyeDepth(raw, _ZBufferParams);
#else
    float raw = SAMPLE_DEPTH_TEXTURE_LOD(_CameraDepthTexture, float4(uv, 0.0, 0.0));
    float eye = LinearEyeDepth(raw);
#endif
    if (unity_OrthoParams.w > 0.5) {
#if UNITY_REVERSED_Z
        raw = 1.0 - raw;
#endif
        eye = lerp(_ProjectionParams.y, _ProjectionParams.z, raw);
    }
    return -eye;
}
float4 lit_output(float3 color, float alpha) {
#ifdef UNITY_COLORSPACE_GAMMA
    // The picture is blended as it is displayed there, so this only comes close.
    color = pow(max(color, 0.0), 1.0 / 2.2);
#endif
    return float4(color, alpha);
}

float4 texel(int i) {
    return av_data.Load(int3(i & 2047, (uint)i >> 11, 0)); // 2048 texels to a row
}
float4 lut(int base, int row, float x) {
    float f = saturate(x) * 63.0;
    int i = (int)f;
    return lerp(texel(base + row * 64 + i), texel(base + row * 64 + min(i + 1, 63)), f - (float)i);
}
float3 turn(float4 q, float3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
float4 between(float4 a, float4 b, float f) {
    return normalize(lerp(a, dot(a, b) < 0.0 ? -b : b, f));
}
int row_at(float frame, int i) {
    return AV_INT(av_row_base) + (AV_INT(frame) * AV_INT(av_row_count) + i) * AV_INT(av_row_texels);
}
bool joined(float a, float b) {
    return b >= a || (AV_ON(av_wraps) && b >= 0.0);
}
float age_between(float a, float b) {
    return b >= a ? lerp(a, b, av_fraction) : (AV_ON(av_wraps) && b >= 0.0 ? min(1.0, a + av_fraction / av_body_length) : a);
}
// Particles born before a loop was entered or after it was left are not drawn; steady layers fade instead.
float presence(float life, float lasts) {
    if (life < 0.0) {
        return 0.0;
    }
    float age = life * lasts * 30.0;
    if (!AV_ON(av_body)) {
        return (age > av_entered + 0.5 || (av_left_since >= 0.0 && age < av_left_since)) ? 0.0 : 1.0;
    }
    if (av_fade <= 0.0) {
        return 1.0;
    }
    return saturate(av_entered / av_fade) * (av_left_since < 0.0 ? 1.0 : saturate(1.0 - av_left_since / av_fade));
}
// Places a point of the effect in the world. What is left behind stays where the effect was at its birth.
void place(float age, inout float3 p, inout float3 n, inout float size) {
    if (AV_ON(av_attached)) {
        p = mul(av_model, float4(p, 1.0)).xyz;
        n = mul((float3x3)av_model, n);
        size *= length(float3(av_model._m00, av_model._m10, av_model._m20));
        return;
    }
    float f = clamp(age / av_history_step, 0.0, 126.0);
    int i = (int)f;
    float4 at = lerp(av_history.Load(int3(i, 0, 0)), av_history.Load(int3(i + 1, 0, 0)), f - (float)i);
    float4 q = between(av_history.Load(int3(i, 1, 0)), av_history.Load(int3(i + 1, 1, 0)), f - (float)i);
    p = at.xyz + turn(q, p * at.w);
    n = turn(q, n);
    size *= at.w;
}
#endif
