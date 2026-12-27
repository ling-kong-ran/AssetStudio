Shader "AssetStudio/Effect/Volume" {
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
        [HideInInspector] av_lattice ("", 3D) = "black" {}
        [HideInInspector] av_field ("", Float) = 0
        [HideInInspector] av_param ("", Float) = 0
        [HideInInspector] av_skin ("", Float) = 0
        [HideInInspector] av_detail ("", Float) = 0
        [HideInInspector] av_detail_scale ("", Float) = 0
        [HideInInspector] av_drift ("", Vector) = (0, 0, 0, 0)
        [HideInInspector] av_ramp_base ("", Float) = 0
        [HideInInspector] av_loop_seconds ("", Float) = 0
    }
    // The far side of the box is drawn, so that the gas stays when the camera is inside it.
    SubShader {
        PackageRequirements { "com.unity.render-pipelines.universal": "12.0" }
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Pass {
            Name "Volume"
            Tags { "LightMode"="UniversalForwardOnly" }
            Cull Front ZWrite Off ZTest Always Blend One OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #define AV_URP
            #include "EffectVolume.hlsl"
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Pass {
            Name "Volume"
            Cull Front ZWrite Off ZTest Always Blend One OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #include "EffectVolume.hlsl"
            ENDHLSL
        }
    }
    Fallback Off
}
