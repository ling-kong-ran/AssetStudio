Shader "AssetStudio/StudioEffect/Volume" {
    Properties {
        [PerRendererData] First ("Gas frame", 3D) = "black" {}
        [PerRendererData] Second ("Next gas frame", 3D) = "black" {}
        [PerRendererData] Noise ("Detail lattice", 3D) = "gray" {}
    }

    // Ray-marches the box with VolumeMarch.hlsl, the workshop's algorithm. Unity mirrors
    // the design's Z axis at import, so box space flips Z back before marching.
    HLSLINCLUDE
    #include "UnityCG.cginc"
    sampler3D First, Second, Noise;
    UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
    float Fraction, GasTime, Strength, Steps, Ignition, SmokeCover, Amount, Variation;
    float Fire, Burst, FogBank, Band, DepthClip;
    float3 Tint, KeyColor, SmokeShade;
    float4 KeyDirection, OutputTint;

    #define ASV_GAS_A(x) tex3Dlod(First, float4((x), 0)).rgb
    #define ASV_GAS_B(x) tex3Dlod(Second, float4((x), 0)).rgb
    #define ASV_NOISE(x) tex3Dlod(Noise, float4((x), 0))

    float4 March(float3 entry, float3 ray, float3 key, float limit, float2 pixel) {
        #include "VolumeMarch.hlsl"
    }

    struct Frag {
        float4 pos : SV_POSITION;
        float3 entry : TEXCOORD0;
        float3 ray : TEXCOORD1;
        float3 key : TEXCOORD2;
        float4 screen : TEXCOORD3;
        float2 depth : TEXCOORD4; // eye depth of the surface, eye depth per unit of ray
    };

    Frag vert(float4 vertex : POSITION) {
        Frag o;
        o.pos = UnityObjectToClipPos(vertex);
        float3 ray = unity_OrthoParams.w > 0.5
            ? mul((float3x3)unity_WorldToObject, -UNITY_MATRIX_V[2].xyz)
            : vertex.xyz - mul(unity_WorldToObject, float4(_WorldSpaceCameraPos, 1)).xyz;
        float3 key = mul((float3x3)unity_WorldToObject, KeyDirection.xyz);
        o.entry = float3(vertex.x, vertex.y, -vertex.z) + 0.5;
        o.ray = float3(ray.x, ray.y, -ray.z);
        o.key = normalize(float3(key.x, key.y, -key.z));
        o.screen = ComputeScreenPos(o.pos);
        o.depth = float2(-UnityObjectToViewPos(vertex.xyz).z, -mul((float3x3)UNITY_MATRIX_MV, ray).z);
        return o;
    }

    half4 frag(Frag i) : SV_Target {
        float limit = 1e5;
        if (DepthClip > 0.5) {
            // Stop at opaque geometry, so the gas meets floors and walls softly.
            float raw = SAMPLE_DEPTH_TEXTURE_PROJ(_CameraDepthTexture, UNITY_PROJ_COORD(i.screen));
            float scene = LinearEyeDepth(raw);
            if (unity_OrthoParams.w > 0.5) {
                #if UNITY_REVERSED_Z
                raw = 1.0 - raw;
                #endif
                scene = lerp(_ProjectionParams.y, _ProjectionParams.z, raw);
            }
            float rate = i.depth.y / length(i.ray);
            if (rate > 1e-6) limit = (scene - i.depth.x) / rate;
        }
        float4 c = March(i.entry, i.ray, i.key, limit, i.pos.xy);
        clip(c.a - 1e-5);
        float3 color = c.rgb * OutputTint.rgb;
        #ifdef UNITY_COLORSPACE_GAMMA
        color = LinearToGammaSpace(color);
        #endif
        return half4(color, saturate(c.a * OutputTint.a));
    }
    ENDHLSL

    SubShader {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Pass {
            Name "AssetStudioVolumeURP"
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull Back ZWrite Off ZTest LEqual Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Pass {
            Name "AssetStudioVolumeBuiltIn"
            Cull Back ZWrite Off ZTest LEqual Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    FallBack Off
}
