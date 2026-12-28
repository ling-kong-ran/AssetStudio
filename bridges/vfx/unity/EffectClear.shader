Shader "AssetStudio/Effect/Clear" {
    // Everything a material is given has to be declared: Unity drops the rest when a scene is saved or loaded.
    Properties {
        [HideInInspector] av_data ("", 2D) = "black" {}
        [HideInInspector] av_history_step ("", Float) = 0
        [HideInInspector] av_row_base ("", Float) = 0
        [HideInInspector] av_row_count ("", Float) = 0
        [HideInInspector] av_row_texels ("", Float) = 0
        [HideInInspector] av_fade ("", Float) = 0
        [HideInInspector] av_body_length ("", Float) = 0
        [HideInInspector] av_wraps ("", Float) = 0
        [HideInInspector] av_body ("", Float) = 0
        [HideInInspector] av_attached ("", Float) = 0
        [HideInInspector] av_mask ("", 2D) = "black" {}
        [HideInInspector] av_metal_rough ("", 2D) = "white" {}
        [HideInInspector] av_metal_rough_u ("", Vector) = (0,0,0,0)
        [HideInInspector] av_metal_rough_v ("", Vector) = (0,0,0,0)
        [HideInInspector] av_detail_normal ("", 2D) = "white" {}
        [HideInInspector] av_detail_normal_u ("", Vector) = (0,0,0,0)
        [HideInInspector] av_detail_normal_v ("", Vector) = (0,0,0,0)
        [HideInInspector] av_occlusion ("", 2D) = "white" {}
        [HideInInspector] av_occlusion_u ("", Vector) = (0,0,0,0)
        [HideInInspector] av_occlusion_v ("", Vector) = (0,0,0,0)
        [HideInInspector] av_noise ("", 2D) = "black" {}
        [HideInInspector] av_lut_base ("", Float) = 0
        [HideInInspector] av_mapping ("", Float) = 0
        [HideInInspector] av_rgba ("", Float) = 0
        [HideInInspector] av_color_by ("", Float) = 0
        [HideInInspector] av_noise_channel ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_noise_scale ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_noise_flow ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_sheet ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_noise_amount ("", Float) = 0
        [HideInInspector] av_noise_warp ("", Float) = 0
        [HideInInspector] av_edge ("", Float) = 0
        [HideInInspector] av_rim ("", Float) = 0
        [HideInInspector] av_roughness ("", Float) = 0
        [HideInInspector] av_metallic ("", Float) = 0
        [HideInInspector] av_clear ("", Float) = 0
        [HideInInspector] av_bump ("", Float) = 0
        [HideInInspector] av_response ("", Float) = 0
        [HideInInspector] av_covers ("", Float) = 0
        [HideInInspector] av_strips ("", Float) = 0
        [HideInInspector] av_curved ("", Float) = 0
        [HideInInspector] av_relief ("", Float) = 0
        [HideInInspector] av_poses ("", Vector) = (0,0,0,0)
        [HideInInspector] av_facing ("", Float) = 0
        [HideInInspector] av_trail ("", Float) = 0
        [HideInInspector] av_line_base ("", Float) = 0
        [HideInInspector] av_line_sets ("", Float) = 0
        [HideInInspector] av_line_strips ("", Float) = 0
        [HideInInspector] av_line_points ("", Float) = 0
        [HideInInspector] av_line_texels ("", Float) = 0
        [HideInInspector] av_hold ("", Float) = 0
        [HideInInspector] av_normal_axis ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_held ("", Vector) = (-1, -1, 0, 0)
        [HideInInspector] av_held_step ("", Vector) = (1, 1, 0, 0)
        [HideInInspector] av_chord ("", Float) = 0
        [HideInInspector] av_metres ("", Float) = 0
        [HideInInspector] av_tile ("", Float) = 0
    }
    // The scene behind the body is drawn into it, so nothing is blended.
    SubShader {
        PackageRequirements { "com.unity.render-pipelines.universal": "12.0" }
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Cull Off
        Pass {
            Name "Forward"
            Tags { "LightMode"="UniversalForwardOnly" }
            HLSLPROGRAM
            #pragma target 3.5
            #define AV_URP
            #define AV_CLEAR
            #pragma vertex vert
            #pragma fragment frag
            // Shadows and occlusion that are worked out on the screen are those of the solid scene behind it.
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #if UNITY_VERSION >= 60010000
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #else
            #pragma multi_compile _ _FORWARD_PLUS
            #endif
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #include "EffectLit.hlsl"
            ENDHLSL
        }
        Pass {
            Name "ShadowCaster"
            Tags { "LightMode"="ShadowCaster" }
            ColorMask 0
            HLSLPROGRAM
            #pragma target 3.5
            #define AV_URP
            #define AV_CLEAR
            #pragma vertex vert
            #pragma fragment frag_dark
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #define AV_SHADOW
            #include "EffectLit.hlsl"
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Cull Off
        GrabPass { "av_scene" }
        Pass {
            Name "Forward"
            Tags { "LightMode"="ForwardBase" }
            HLSLPROGRAM
            #pragma target 3.5
            #define AV_CLEAR
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase nolightmap nodynlightmap nodirlightmap novertexlight
            #include "EffectLit.hlsl"
            ENDHLSL
        }
        Pass {
            Name "ForwardAdd"
            Tags { "LightMode"="ForwardAdd" }
            Blend One One ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #define AV_CLEAR
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdadd_fullshadows
            #include "EffectLit.hlsl"
            ENDHLSL
        }
        Pass {
            Name "ShadowCaster"
            Tags { "LightMode"="ShadowCaster" }
            HLSLPROGRAM
            #pragma target 3.5
            #define AV_CLEAR
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_shadowcaster
            #define AV_SHADOW
            #include "EffectLit.hlsl"
            ENDHLSL
        }
    }
    Fallback Off
}
