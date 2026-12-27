// Draws nothing. In the built-in pipeline it takes the picture of the scene for layers that come later and are to show the scene alone.
Shader "AssetStudio/Effect/Picture" {
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        GrabPass { "av_scene" }
        Pass {
            Name "Picture"
            Cull Off ZWrite Off ZTest Always ColorMask 0
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            float4 vert() : SV_POSITION {
                return float4(2.0, 2.0, 2.0, 1.0);
            }
            float4 frag() : SV_Target {
                return 0.0;
            }
            ENDHLSL
        }
    }
    Fallback Off
}
