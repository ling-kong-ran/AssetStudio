// Solid bodies, shaded by the lights of the game.
#ifdef AV_URP
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
#else
// All of the ambient light per pixel: the bodies turn, and their vertices say nothing about them.
#define UNITY_SAMPLE_FULL_SH_PER_PIXEL 1
#include "UnityCG.cginc"
#include "UnityPBSLighting.cginc"
#include "AutoLight.cginc"
#endif
#include "EffectSurface.hlsl"
#ifdef AV_CLEAR
#include "EffectBehind.hlsl"
#endif
float av_roughness, av_metallic, av_clear;

struct Solid {
    float3 albedo, glow, normal, to_eye, at; // directions and place in Unity's world
};
#ifdef AV_CLEAR
// What comes through a clear body from the scene behind it.
float3 through(Lens l, Carried i, float3 normal, float3 to_eye, float3 stain) {
    float facing = abs(dot(normal, to_eye));
    // The way through a body is longest in its middle.
    float3 kept = pow(max(stain, 0.001), AV_ON(av_curved) ? 0.4 + 1.6 * facing : 1.0);
    float3 seen = behind(clip_of(i.spot), i.clip_at.xy, float2(dot(l.right, normal), dot(l.up, normal)), facing, av_roughness, dot(l.back, l.eye - i.spot));
    return seen * kept * (1.0 - (0.04 + 0.96 * pow(saturate(1.0 - facing), 5.0)) * (1.0 - av_roughness));
}
#endif
// Drops the pixels that are not there and tells how the others look.
Solid solid(Carried i, bool front) {
    Lens l = lens_now();
    float3 p = pattern(i.uv_soft.xy, i.shown.x, i.shown.y, i.shown.w);
    float4 state = lut(AV_INT(av_lut_base), 1, i.shown.x);
    float there = smoothstep(0.25, 0.5, p.z) * p.y * state.y * i.shown.z;
    if (there < 0.004 + 0.992 * frac(52.9829 * frac(dot(i.clip_at.xy, float2(0.06711056, 0.00583715))))) {
        discard;
    }
    float3 to_eye = to_viewer(l, i.spot);
    float3 normal = normalize(i.normal);
    // Bodies know their inside from their outside; what is laid out anew every frame shows the side that is seen.
    bool body = !AV_ON(av_strips) && AV_INT(av_facing) == 0;
    normal *= (body ? front : dot(normal, to_eye) >= 0.0) ? 1.0 : -1.0;
    normal = bumped(normal, i, p.x);
    float away = 1.0 - abs(dot(normal, to_eye));
    Solid o;
    o.albedo = paint(p.x * p.y, i.shown.x, i.shown.y);
    o.glow = o.albedo * (state.x + av_rim * away * away * away) * av_intensity;
#if defined(AV_CLEAR) && defined(AV_SHADOW)
    // Light comes through a clear body, so only some of its shadow is there.
    uint2 fine = (uint2)i.clip_at.xy & 1;
    uint2 wide = ((uint2)i.clip_at.xy >> 1) & 1;
    float order = (float)(4 * ((fine.x ^ fine.y) * 2 + fine.y) + (wide.x ^ wide.y) * 2 + wide.y);
    if ((order + 0.5) / 16.0 < av_clear * 0.85) {
        discard;
    }
#elif defined(AV_CLEAR)
    if (!AV_ON(av_has_picture)) {
        discard;
    }
    o.glow += av_clear * through(l, i, normal, to_eye, o.albedo);
    o.albedo *= 1.0 - av_clear;
#endif
#ifdef UNITY_COLORSPACE_GAMMA
    o.albedo = pow(max(o.albedo, 0.0), 1.0 / 2.2);
    o.glow = pow(max(o.glow, 0.0), 1.0 / 2.2);
#endif
    o.normal = mirrored(normal);
    o.to_eye = mirrored(to_eye);
    o.at = mirrored(i.spot);
    return o;
}

#if defined(AV_URP)

#if defined(AV_SHADOW)
float3 _LightDirection;
float3 _LightPosition;
#endif
Carried vert(Corner v) {
    Carried o = carry(v);
#if defined(AV_SHADOW)
    float3 at = mirrored(o.spot);
#if _CASTING_PUNCTUAL_LIGHT_SHADOW
    float3 to_light = normalize(_LightPosition - at);
#else
    float3 to_light = _LightDirection;
#endif
    o.clip_at = TransformWorldToHClip(ApplyShadowBias(at, normalize(mirrored(o.normal)), to_light));
#if UNITY_REVERSED_Z
    o.clip_at.z = min(o.clip_at.z, UNITY_NEAR_CLIP_VALUE);
#else
    o.clip_at.z = max(o.clip_at.z, UNITY_NEAR_CLIP_VALUE);
#endif
#endif
    return o;
}
float4 frag_dark(Carried i, bool front : SV_IsFrontFace) : SV_Target {
    solid(i, front);
    return 0.0;
}
float4 frag_normal(Carried i, bool front : SV_IsFrontFace) : SV_Target {
    Solid s = solid(i, front);
#if defined(_GBUFFER_NORMALS_OCT)
    float2 oct = PackNormalOctQuadEncode(s.normal);
    return float4(PackFloat2To888(saturate(oct * 0.5 + 0.5)), 0.0);
#else
    return float4(s.normal, 0.0);
#endif
}
float4 frag(Carried i, bool front : SV_IsFrontFace) : SV_Target {
    Solid s = solid(i, front);
    InputData at = (InputData)0;
    at.positionWS = s.at;
    at.normalWS = s.normal;
    at.viewDirectionWS = s.to_eye;
#if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
    at.shadowCoord = i.screen;
#else
    at.shadowCoord = TransformWorldToShadowCoord(s.at);
#endif
    at.bakedGI = SampleSH(s.normal);
    at.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(i.clip_at);
    at.shadowMask = half4(1.0, 1.0, 1.0, 1.0);
    SurfaceData made = (SurfaceData)0;
    made.albedo = s.albedo;
    made.metallic = av_metallic;
    made.smoothness = 1.0 - av_roughness;
    made.normalTS = half3(0.0, 0.0, 1.0);
    made.occlusion = 1.0;
    made.emission = s.glow;
    made.alpha = 1.0;
    return float4(UniversalFragmentPBR(at, made).rgb, 1.0);
}

#elif defined(AV_SHADOW)

struct Dark {
    V2F_SHADOW_CASTER;
    float4 shown : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float3 spot : TEXCOORD3;
    float3 normal : TEXCOORD4;
};
struct Plain {
    float4 vertex;
    float3 normal;
};
Dark vert(Corner corner) {
    Made m = make(corner);
    Plain v;
    v.vertex = mul(unity_WorldToObject, float4(mirrored(m.spot), 1.0));
    v.normal = mul(mirrored(m.normal), (float3x3)unity_ObjectToWorld);
    Dark o;
    TRANSFER_SHADOW_CASTER_NORMALOFFSET(o)
    o.shown = m.state;
    o.uv = m.uv;
    o.spot = m.spot;
    o.normal = m.normal;
    return o;
}
float4 frag(Dark d) : SV_Target {
    Carried i = (Carried)0;
    i.clip_at = d.pos;
    i.shown = d.shown;
    i.uv_soft = float3(d.uv, 0.0);
    i.spot = d.spot;
    i.normal = d.normal;
    solid(i, true);
    SHADOW_CASTER_FRAGMENT(d)
}

#else

struct Shaded {
    float4 pos : SV_POSITION;
    float4 shown : TEXCOORD0;
    float2 uv : TEXCOORD1;
    float3 spot : TEXCOORD2;
    float3 normal : TEXCOORD3;
    UNITY_SHADOW_COORDS(4)
};
struct Plain {
    float4 vertex;
};
Shaded vert(Corner corner) {
    Made m = make(corner);
    Plain v;
    v.vertex = mul(unity_WorldToObject, float4(mirrored(m.spot), 1.0));
    Shaded o;
    UNITY_INITIALIZE_OUTPUT(Shaded, o);
    o.pos = clip_of(m.spot);
    o.shown = m.state;
    o.uv = m.uv;
    o.spot = m.spot;
    o.normal = m.normal;
    UNITY_TRANSFER_SHADOW(o, float2(0.0, 0.0));
    return o;
}
float4 frag(Shaded d, bool front : SV_IsFrontFace) : SV_Target {
    Carried i = (Carried)0;
    i.clip_at = d.pos;
    i.shown = d.shown;
    i.uv_soft = float3(d.uv, 0.0);
    i.spot = d.spot;
    i.normal = d.normal;
    Solid s = solid(i, front);
    SurfaceOutputStandard made = (SurfaceOutputStandard)0;
    made.Albedo = s.albedo;
    made.Normal = s.normal;
    made.Metallic = av_metallic;
    made.Smoothness = 1.0 - av_roughness;
    made.Occlusion = 1.0;
    made.Alpha = 1.0;
    UNITY_LIGHT_ATTENUATION(reaches, d, s.at)
    UnityGI gi;
    UNITY_INITIALIZE_OUTPUT(UnityGI, gi);
    gi.light.color = _LightColor0.rgb;
    gi.light.dir = normalize(UnityWorldSpaceLightDir(s.at));
#ifdef UNITY_PASS_FORWARDADD
    gi.light.color *= reaches;
    return float4(LightingStandard(made, s.to_eye, gi).rgb, 1.0);
#else
    UnityGIInput around;
    UNITY_INITIALIZE_OUTPUT(UnityGIInput, around);
    around.light = gi.light;
    around.worldPos = s.at;
    around.worldViewDir = s.to_eye;
    around.atten = reaches;
    around.probeHDR[0] = unity_SpecCube0_HDR;
    around.probeHDR[1] = unity_SpecCube1_HDR;
#if defined(UNITY_SPECCUBE_BLENDING) || defined(UNITY_SPECCUBE_BOX_PROJECTION)
    around.boxMin[0] = unity_SpecCube0_BoxMin;
#endif
#ifdef UNITY_SPECCUBE_BOX_PROJECTION
    around.boxMax[0] = unity_SpecCube0_BoxMax;
    around.probePosition[0] = unity_SpecCube0_ProbePosition;
    around.boxMax[1] = unity_SpecCube1_BoxMax;
    around.boxMin[1] = unity_SpecCube1_BoxMin;
    around.probePosition[1] = unity_SpecCube1_ProbePosition;
#endif
    LightingStandard_GI(made, around, gi);
    return float4(LightingStandard(made, s.to_eye, gi).rgb + s.glow, 1.0);
#endif
}

#endif
