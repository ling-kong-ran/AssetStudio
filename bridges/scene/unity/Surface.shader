// What the Lit shader of URP and the Standard shader leave out: points of a mesh that have colours, surfaces that are seen and
// lit from both sides, and in URP shadows of what can be seen through. Everything else is theirs, by the same names.
Shader "AssetStudio/Surface"
{
    Properties
    {
        [MainTexture] _BaseMap("Base Map (its colours times those of the mesh)", 2D) = "white" {}
        [MainColor] _BaseColor("Base Color", Color) = (1, 1, 1, 1)
        _Cutoff("Alpha Cutoff", Range(0, 1)) = 0.5
        _MetallicGlossMap("Metallic (R), Smoothness (A)", 2D) = "white" {}
        _Metallic("Metallic without a map", Range(0, 1)) = 0
        _Smoothness("Smoothness", Range(0, 1)) = 0.5
        [Normal] _BumpMap("Normal Map", 2D) = "bump" {}
        _BumpScale("Normal Scale", Float) = 1
        _OcclusionMap("Occlusion (G)", 2D) = "white" {}
        _OcclusionStrength("Occlusion Strength", Range(0, 1)) = 1
        [HDR] _EmissionColor("Emission", Color) = (0, 0, 0)
        _EmissionMap("Emission Map", 2D) = "white" {}
        [Enum(UnityEngine.Rendering.CullMode)] _Cull("Hidden Side", Float) = 2
        [HideInInspector] _Surface("", Float) = 0
        [HideInInspector] _SrcBlend("", Float) = 1
        [HideInInspector] _DstBlend("", Float) = 0
        [HideInInspector] _ZWrite("", Float) = 1
    }

    SubShader
    {
        PackageRequirements { "com.unity.render-pipelines.universal": "17.0" }
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "UniversalMaterialType" = "Lit" }

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForwardOnly" }
            Blend [_SrcBlend] [_DstBlend], One [_DstBlend]
            ZWrite [_ZWrite]
            Cull [_Cull]

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Points
            #pragma fragment Shade
            #pragma shader_feature_local _NORMALMAP
            #pragma shader_feature_local_fragment _SURFACE_TYPE_TRANSPARENT
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma shader_feature_local_fragment _EMISSION
            #pragma shader_feature_local_fragment _METALLICSPECGLOSSMAP
            #pragma shader_feature_local_fragment _OCCLUSIONMAP
            #pragma shader_feature_local_fragment _SPECULARHIGHLIGHTS_OFF
            #pragma shader_feature_local_fragment _ENVIRONMENTREFLECTIONS_OFF
            #pragma shader_feature_local_fragment _PAINTED_EMISSION
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile _ EVALUATE_SH_MIXED EVALUATE_SH_VERTEX
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BLENDING
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BOX_PROJECTION
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_ATLAS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile_fragment _ _LIGHT_COOKIES
            #pragma multi_compile _ _LIGHT_LAYERS
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #pragma multi_compile _ LIGHTMAP_SHADOW_MIXING
            #pragma multi_compile _ SHADOWS_SHADOWMASK
            #pragma multi_compile _ DIRLIGHTMAP_COMBINED
            #pragma multi_compile _ LIGHTMAP_ON
            #pragma multi_compile_instancing
            #pragma instancing_options renderinglayer
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Fog.hlsl"
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/ProbeVolumeVariants.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitInput.hlsl"

            static half4 painted;

            void PaintedSurface(float2 uv, out SurfaceData surface)
            {
                InitializeStandardLitSurfaceData(uv, surface);
                surface.albedo *= painted.rgb;
                surface.alpha *= painted.a;
            #ifdef _ALPHATEST_ON
                clip(surface.alpha - _Cutoff);
            #endif
            #ifdef _PAINTED_EMISSION
                surface.emission *= painted.rgb;
            #endif
            }

            #define InitializeStandardLitSurfaceData PaintedSurface
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitForwardPass.hlsl"

            struct Point { Attributes lit; half4 color : COLOR; };
            struct Seen { Varyings lit; half4 color : COLOR; };

            Seen Points(Point input)
            {
                Seen output;
                output.lit = LitPassVertex(input.lit);
                output.color = input.color;
                return output;
            }

            void Shade(Seen input, FRONT_FACE_TYPE front : FRONT_FACE_SEMANTIC, out half4 color : SV_Target0
            #ifdef _WRITE_RENDERING_LAYERS
                , out uint layers : SV_Target1
            #endif
            )
            {
                painted = input.color;
                if (!IS_FRONT_VFACE(front, true, false)) input.lit.normalWS = -input.lit.normalWS;
                LitPassFragment(input.lit, color
                #ifdef _WRITE_RENDERING_LAYERS
                    , layers
                #endif
                );
            }
            ENDHLSL
        }

        UsePass "Universal Render Pipeline/Lit/SHADOWCASTER"
        UsePass "Universal Render Pipeline/Lit/DEPTHONLY"
        UsePass "Universal Render Pipeline/Lit/DEPTHNORMALS"
        UsePass "Universal Render Pipeline/Lit/META"
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Blend [_SrcBlend] [_DstBlend]
        ZWrite [_ZWrite]
        Cull [_Cull]

        CGPROGRAM
        #pragma target 3.0
        #pragma surface Paint Standard fullforwardshadows addshadow keepalpha
        #pragma shader_feature_local _NORMALMAP
        #pragma shader_feature_local_fragment _ALPHATEST_ON
        #pragma shader_feature_local_fragment _EMISSION
        #pragma shader_feature_local_fragment _METALLICSPECGLOSSMAP
        #pragma shader_feature_local_fragment _OCCLUSIONMAP
        #pragma shader_feature_local_fragment _SPECULARHIGHLIGHTS_OFF
        #pragma shader_feature_local_fragment _GLOSSYREFLECTIONS_OFF
        #pragma shader_feature_local_fragment _PAINTED_EMISSION

        sampler2D _BaseMap, _MetallicGlossMap, _BumpMap, _OcclusionMap, _EmissionMap;
        half4 _BaseColor;
        half3 _EmissionColor;
        half _Cutoff, _Metallic, _Smoothness, _BumpScale, _OcclusionStrength;

        struct Input
        {
            float2 uv_BaseMap;
            half4 color : COLOR;
            float facing : VFACE;
        };

        void Paint(Input i, inout SurfaceOutputStandard o)
        {
            half4 base = tex2D(_BaseMap, i.uv_BaseMap) * _BaseColor * i.color;
        #ifdef _ALPHATEST_ON
            clip(base.a - _Cutoff);
        #endif
            o.Albedo = base.rgb;
            o.Alpha = base.a;
            o.Metallic = _Metallic;
            o.Smoothness = _Smoothness;
        #ifdef _METALLICSPECGLOSSMAP
            half4 metal = tex2D(_MetallicGlossMap, i.uv_BaseMap);
            o.Metallic = metal.r;
            o.Smoothness = metal.a * _Smoothness;
        #endif
        #ifdef _OCCLUSIONMAP
            o.Occlusion = lerp(1, tex2D(_OcclusionMap, i.uv_BaseMap).g, _OcclusionStrength);
        #endif
            float3 normal = float3(0, 0, 1);
        #ifdef _NORMALMAP
            normal = UnpackScaleNormal(tex2D(_BumpMap, i.uv_BaseMap), _BumpScale);
        #endif
            normal.z *= i.facing < 0 ? -1 : 1;
            o.Normal = normal;
        #ifdef _EMISSION
            o.Emission = tex2D(_EmissionMap, i.uv_BaseMap).rgb * _EmissionColor;
        #ifdef _PAINTED_EMISSION
            o.Emission *= i.color.rgb;
        #endif
        #endif
        }
        ENDCG
    }
}
