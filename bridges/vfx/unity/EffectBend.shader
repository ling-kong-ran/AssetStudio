Shader "AssetStudio/Effect/Bend" {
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
    SubShader {
        PackageRequirements { "com.unity.render-pipelines.universal": "12.0" }
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Pass {
            Name "Bend"
            Tags { "LightMode"="UniversalForwardOnly" }
            Cull Off ZWrite Off Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #define AV_URP
            #include "EffectBend.hlsl"
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        GrabPass { "av_scene" }
        Pass {
            Name "Bend"
            Cull Off ZWrite Off Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #include "EffectBend.hlsl"
            ENDHLSL
        }
    }
    Fallback Off
}
