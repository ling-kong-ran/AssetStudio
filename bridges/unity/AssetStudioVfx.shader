Shader "AssetStudio/PortableVFX"
{
    Properties
    {
        _MainTex ("RGBA", 2D) = "white" {}
        _Color ("Tint", Color) = (1,1,1,1)
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 0
        [Toggle] _DepthWrite ("Depth write", Float) = 0
    }

    HLSLINCLUDE
    #include "UnityCG.cginc"
    sampler2D _MainTex;
    CBUFFER_START(UnityPerMaterial)
        half4 _Color;
    CBUFFER_END
    struct Varyings { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
    Varyings vert(appdata_base input)
    {
        Varyings output;
        output.pos = UnityObjectToClipPos(input.vertex);
        output.uv = input.texcoord.xy;
        return output;
    }
    half4 frag(Varyings input) : SV_Target
    {
        return tex2D(_MainTex, input.uv) * _Color;
    }
    ENDHLSL

    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" }
        Cull [_Cull]
        ZWrite [_DepthWrite]
        Blend SrcAlpha OneMinusSrcAlpha
        Pass
        {
            Name "AssetStudioURP"
            Tags { "LightMode"="SRPDefaultUnlit" }
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Cull [_Cull]
        ZWrite [_DepthWrite]
        Blend SrcAlpha OneMinusSrcAlpha
        Pass
        {
            Name "AssetStudioBuiltIn"
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    FallBack Off
}
