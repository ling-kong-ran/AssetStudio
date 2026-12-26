// What the Lit shader of URP and the Standard shader leave out: points of a mesh that have colours, surfaces that are seen and
// lit from both sides, pictures of one material that lie each in its own way (Surface.hlsl), and in URP shadows of what can be seen
// through. Everything else is theirs, by the same names.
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
        [HideInInspector] _BaseMap_Turn("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _MetallicGlossMap_Turn("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _BumpMap_Turn("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _OcclusionMap_Turn("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _EmissionMap_Turn("", Vector) = (0, 0, 0, 0)
        [HideInInspector] _Surface("", Float) = 0
        [HideInInspector] _SrcBlend("", Float) = 1
        [HideInInspector] _DstBlend("", Float) = 0
        [HideInInspector] _ZWrite("", Float) = 1
    }

    SubShader
    {
        PackageRequirements { "com.unity.render-pipelines.universal": "17.0" }
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "UniversalMaterialType" = "Lit" }

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/SurfaceInput.hlsl"
        #include "Surface.hlsl"

        // URP writes the light layers of a surface as a number since Unity 6000.2, before that as a part of a colour.
        #if UNITY_VERSION >= 60020000
        #define LAYERS uint
        #define MESH_LAYERS EncodeMeshRenderingLayer()
        #else
        #define LAYERS float4
        #define MESH_LAYERS float4(EncodeMeshRenderingLayer(GetMeshRenderingLayer()), 0, 0, 0)
        #endif

        // The same block for every pass, or the SRP batcher leaves this shader out.
        CBUFFER_START(UnityPerMaterial)
        float4 _BaseMap_ST, _MetallicGlossMap_ST, _BumpMap_ST, _OcclusionMap_ST, _EmissionMap_ST;
        float4 _BaseMap_Turn, _MetallicGlossMap_Turn, _BumpMap_Turn, _OcclusionMap_Turn, _EmissionMap_Turn;
        half4 _BaseColor, _EmissionColor;
        half _Cutoff, _Metallic, _Smoothness, _BumpScale, _OcclusionStrength, _Surface;
        CBUFFER_END

        TEXTURE2D(_MetallicGlossMap);
        SAMPLER(sampler_MetallicGlossMap);
        TEXTURE2D(_OcclusionMap);
        SAMPLER(sampler_OcclusionMap);

        half4 Base(float2 at, half4 painted)
        {
            half4 base = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, at) * _BaseColor * painted;
            base.a = AlphaDiscard(base.a, _Cutoff);
            return base;
        }

        // The normal of the side that is seen.
        float3 Bumped(float3 normal, half4 tangent, float3 position, float2 at, bool front)
        {
        #ifdef _NORMALMAP
            half3 bump = SampleNormal(at, TEXTURE2D_ARGS(_BumpMap, sampler_BumpMap), _BumpScale);
            if (AlongTangents(_BumpMap_ST, _BumpMap_Turn))
                normal = TransformTangentToWorld(bump, half3x3(tangent.xyz, tangent.w * cross(normal, tangent.xyz), normal));
            else
                normal = Raised(bump, normalize(normal), position, at);
        #endif
            return front ? normal : -normal;
        }

        // For the passes of URP that take their surface from a function of this name. What it needs beside the place on the base map:
        static half4 painted;
        static float4 metalAndBump, shadeAndGlow;

        void InitializeStandardLitSurfaceData(float2 at, out SurfaceData surface)
        {
            surface = (SurfaceData)0;
            half4 base = Base(at, painted);
            surface.albedo = base.rgb;
            surface.alpha = base.a;
            surface.metallic = _Metallic;
            surface.smoothness = _Smoothness;
        #ifdef _METALLICSPECGLOSSMAP
            half4 metal = SAMPLE_TEXTURE2D(_MetallicGlossMap, sampler_MetallicGlossMap, metalAndBump.xy);
            surface.metallic = metal.r;
            surface.smoothness = metal.a * _Smoothness;
        #endif
            surface.occlusion = 1;
        #ifdef _OCCLUSIONMAP
            surface.occlusion = LerpWhiteTo(SAMPLE_TEXTURE2D(_OcclusionMap, sampler_OcclusionMap, shadeAndGlow.xy).g, _OcclusionStrength);
        #endif
            surface.normalTS = half3(0, 0, 1);  // Bumped has turned the normal of the surface itself
            surface.emission = SampleEmission(shadeAndGlow.zw, _EmissionColor.rgb, TEXTURE2D_ARGS(_EmissionMap, sampler_EmissionMap));
        #ifdef _PAINTED_EMISSION
            surface.emission *= painted.rgb;
        #endif
        }

        // The passes that draw no colour.
        struct PlainPoint
        {
            float4 position : POSITION;
            float3 normal : NORMAL;
            float4 tangent : TANGENT;
            half4 color : COLOR;
            float2 uv0 : TEXCOORD0;
            float2 uv1 : TEXCOORD1;
            float2 uv2 : TEXCOORD2;
            float2 uv3 : TEXCOORD3;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };

        struct PlainSeen
        {
            float4 position : SV_POSITION;
            float4 baseAndBump : TEXCOORD0;
            float3 world : TEXCOORD1;
            float3 normal : TEXCOORD2;
            half4 tangent : TEXCOORD3;
            half4 color : COLOR;
            UNITY_VERTEX_INPUT_INSTANCE_ID
            UNITY_VERTEX_OUTPUT_STEREO
        };

        PlainSeen PlainPoints(PlainPoint input)
        {
            PlainSeen output = (PlainSeen)0;
            UNITY_SETUP_INSTANCE_ID(input);
            UNITY_TRANSFER_INSTANCE_ID(input, output);
            UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
            float4 first = float4(input.uv0, input.uv1), second = float4(input.uv2, input.uv3);
            VertexNormalInputs sides = GetVertexNormalInputs(input.normal, input.tangent);
            output.position = TransformObjectToHClip(input.position.xyz);
            output.baseAndBump = float4(PLACED(_BaseMap), PLACED(_BumpMap));
            output.world = TransformObjectToWorld(input.position.xyz);
            output.normal = sides.normalWS;
            output.tangent = half4(sides.tangentWS, input.tangent.w * GetOddNegativeScale());
            output.color = input.color;
            return output;
        }

        half4 PlainShade(PlainSeen input) : SV_Target
        {
            UNITY_SETUP_INSTANCE_ID(input);
            UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
            Base(input.baseAndBump.xy, input.color);
            return input.position.z;
        }
        ENDHLSL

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
            #if UNITY_VERSION >= 60010000
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #else
            #pragma multi_compile _ _FORWARD_PLUS
            #endif
            #pragma multi_compile _ LIGHTMAP_SHADOW_MIXING
            #pragma multi_compile _ SHADOWS_SHADOWMASK
            #pragma multi_compile _ DIRLIGHTMAP_COMBINED
            #pragma multi_compile _ LIGHTMAP_ON
            #pragma multi_compile_instancing
            #pragma instancing_options renderinglayer
            #pragma multi_compile_fog
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/ProbeVolumeVariants.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitForwardPass.hlsl"

            struct Point { Attributes lit; float2 uv3 : TEXCOORD3; half4 color : COLOR; };
            struct Seen { Varyings lit; float4 metalAndBump : TEXCOORD11; float4 shadeAndGlow : TEXCOORD12; half4 color : COLOR; };

            Seen Points(Point input)
            {
                Seen output;
                float4 first = float4(input.lit.texcoord, input.lit.staticLightmapUV), second = float4(input.lit.dynamicLightmapUV, input.uv3);
                output.lit = LitPassVertex(input.lit);
                output.lit.uv = PLACED(_BaseMap);
                output.metalAndBump = float4(PLACED(_MetallicGlossMap), PLACED(_BumpMap));
                output.shadeAndGlow = float4(PLACED(_OcclusionMap), PLACED(_EmissionMap));
                output.color = input.color;
                return output;
            }

            void Shade(Seen input, FRONT_FACE_TYPE front : FRONT_FACE_SEMANTIC, out half4 color : SV_Target0
            #ifdef _WRITE_RENDERING_LAYERS
                , out LAYERS layers : SV_Target1
            #endif
            )
            {
                painted = input.color;
                metalAndBump = input.metalAndBump;
                shadeAndGlow = input.shadeAndGlow;
                half4 tangent = 0;
            #ifdef _NORMALMAP
                tangent = input.lit.tangentWS;
            #endif
                input.lit.normalWS = Bumped(input.lit.normalWS, tangent, input.lit.positionWS, metalAndBump.zw, IS_FRONT_VFACE(front, true, false));
                LitPassFragment(input.lit, color
                #ifdef _WRITE_RENDERING_LAYERS
                    , layers
                #endif
                );
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ColorMask 0
            Cull [_Cull]

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Points
            #pragma fragment PlainShade
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/Shaders/ShadowCasterPass.hlsl"

            PlainSeen Points(PlainPoint input)
            {
                PlainSeen output = PlainPoints(input);
                UNITY_SETUP_INSTANCE_ID(input);
                Attributes caster = (Attributes)0;
                caster.positionOS = input.position;
                caster.normalOS = input.normal;
                output.position = GetShadowPositionHClip(caster);
                return output;
            }
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ColorMask R
            Cull [_Cull]

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex PlainPoints
            #pragma fragment PlainShade
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma multi_compile_instancing
            ENDHLSL
        }

        Pass
        {
            Name "DepthNormalsOnly"
            Tags { "LightMode" = "DepthNormalsOnly" }
            Cull [_Cull]

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex PlainPoints
            #pragma fragment Normals
            #pragma shader_feature_local _NORMALMAP
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma multi_compile_fragment _ _GBUFFER_NORMALS_OCT
            #pragma multi_compile_instancing
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            void Normals(PlainSeen input, FRONT_FACE_TYPE front : FRONT_FACE_SEMANTIC, out half4 normal : SV_Target0
            #ifdef _WRITE_RENDERING_LAYERS
                , out LAYERS layers : SV_Target1
            #endif
            )
            {
                PlainShade(input);
                float3 world = normalize(Bumped(input.normal, input.tangent, input.world, input.baseAndBump.zw, IS_FRONT_VFACE(front, true, false)));
            #ifdef _GBUFFER_NORMALS_OCT
                normal = half4(PackFloat2To888(saturate(PackNormalOctQuadEncode(world) * 0.5 + 0.5)), 0);
            #else
                normal = half4(world, 0);
            #endif
            #ifdef _WRITE_RENDERING_LAYERS
                layers = MESH_LAYERS;
            #endif
            }
            ENDHLSL
        }

        Pass
        {
            Name "Meta"
            Tags { "LightMode" = "Meta" }
            Cull Off

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Points
            #pragma fragment Shade
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma shader_feature_local_fragment _EMISSION
            #pragma shader_feature_local_fragment _METALLICSPECGLOSSMAP
            #pragma shader_feature_local_fragment _PAINTED_EMISSION
            #pragma shader_feature EDITOR_VISUALIZATION
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitMetaPass.hlsl"

            struct Point { Attributes lit; float2 uv3 : TEXCOORD3; half4 color : COLOR; };
            struct Seen { Varyings lit; float4 metalAndGlow : TEXCOORD3; half4 color : COLOR; };

            Seen Points(Point input)
            {
                Seen output;
                float4 first = float4(input.lit.uv0, input.lit.uv1), second = float4(input.lit.uv2, input.uv3);
                output.lit = UniversalVertexMeta(input.lit);
                output.lit.uv = PLACED(_BaseMap);
                output.metalAndGlow = float4(PLACED(_MetallicGlossMap), PLACED(_EmissionMap));
                output.color = input.color;
                return output;
            }

            half4 Shade(Seen input) : SV_Target
            {
                painted = input.color;
                metalAndBump = input.metalAndGlow;
                shadeAndGlow = input.metalAndGlow;
                return UniversalFragmentMetaLit(input.lit);
            }
            ENDHLSL
        }
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Blend [_SrcBlend] [_DstBlend]
        ZWrite [_ZWrite]
        Cull [_Cull]

        CGPROGRAM
        #pragma target 3.5
        #pragma surface Paint Standard vertex:Points fullforwardshadows addshadow keepalpha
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
        float4 _BaseMap_ST, _MetallicGlossMap_ST, _BumpMap_ST, _OcclusionMap_ST, _EmissionMap_ST;
        float4 _BaseMap_Turn, _MetallicGlossMap_Turn, _BumpMap_Turn, _OcclusionMap_Turn, _EmissionMap_Turn;

        #include "Surface.hlsl"

        struct Input
        {
            float4 baseAndMetal;
            float4 bumpAndShade;
            float2 glow;
            half4 color : COLOR;
            float3 worldPos;
            float3 worldNormal;
            INTERNAL_DATA
            float facing : VFACE;
        };

        void Points(inout appdata_full v, out Input o)
        {
            UNITY_INITIALIZE_OUTPUT(Input, o);
            float4 first = float4(v.texcoord.xy, v.texcoord1.xy), second = float4(v.texcoord2.xy, v.texcoord3.xy);
            o.baseAndMetal = float4(PLACED(_BaseMap), PLACED(_MetallicGlossMap));
            o.bumpAndShade = float4(PLACED(_BumpMap), PLACED(_OcclusionMap));
            o.glow = PLACED(_EmissionMap);
        }

        void Paint(Input i, inout SurfaceOutputStandard o)
        {
            half4 base = tex2D(_BaseMap, i.baseAndMetal.xy) * _BaseColor * i.color;
        #ifdef _ALPHATEST_ON
            clip(base.a - _Cutoff);
        #endif
            o.Albedo = base.rgb;
            o.Alpha = base.a;
            o.Metallic = _Metallic;
            o.Smoothness = _Smoothness;
        #ifdef _METALLICSPECGLOSSMAP
            half4 metal = tex2D(_MetallicGlossMap, i.baseAndMetal.zw);
            o.Metallic = metal.r;
            o.Smoothness = metal.a * _Smoothness;
        #endif
        #ifdef _OCCLUSIONMAP
            o.Occlusion = lerp(1, tex2D(_OcclusionMap, i.bumpAndShade.zw).g, _OcclusionStrength);
        #endif
            float3 normal = float3(0, 0, 1);
        #ifdef _NORMALMAP
            normal = UnpackScaleNormal(tex2D(_BumpMap, i.bumpAndShade.xy), _BumpScale);
            if (!AlongTangents(_BumpMap_ST, _BumpMap_Turn))
            {
                float3 tangent = WorldNormalVector(i, float3(1, 0, 0)), bitangent = WorldNormalVector(i, float3(0, 1, 0)), up = WorldNormalVector(i, float3(0, 0, 1));
                float3 world = Raised(normal, normalize(up), i.worldPos, i.bumpAndShade.xy);
                normal = float3(dot(world, tangent), dot(world, bitangent), dot(world, up));
            }
        #endif
            o.Normal = i.facing < 0 ? -normal : normal;
        #ifdef _EMISSION
            o.Emission = tex2D(_EmissionMap, i.glow).rgb * _EmissionColor;
        #ifdef _PAINTED_EMISSION
            o.Emission *= i.color.rgb;
        #endif
        #endif
        }
        ENDCG
    }
}
