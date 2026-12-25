Shader "Hidden/AssetStudio/Picture"
{
    Properties { _MainTex("Light", 2D) = "black" {} }
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            HLSLPROGRAM
            #pragma vertex vert_img
            #pragma fragment Develop
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float _Vignette;

            // The ACES filmic fit by Stephen Hill, with the exposure of the app.
            float3 Curve(float3 light)
            {
                const float3x3 into = { .59719, .35458, .04823, .07600, .90834, .01566, .02840, .13383, .83777 };
                const float3x3 back = { 1.60475, -.53108, -.07367, -.10208, 1.10813, -.00605, -.00327, -.07276, 1.07602 };
                float3 v = mul(into, light / .6);
                return saturate(mul(back, (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .432951) + .238081)));
            }

            float4 Develop(v2f_img i) : SV_Target
            {
                float2 aside = i.uv * 2 - 1;
                float dark = 1 + _Vignette * min(1, dot(aside, aside) * .5);
                float3 light = max(0, tex2D(_MainTex, i.uv).rgb) / (dark * dark);
            #ifdef UNITY_COLORSPACE_GAMMA
                return float4(LinearToGammaSpace(Curve(GammaToLinearSpace(light))), 1);
            #else
                return float4(Curve(light), 1);
            #endif
            }
            ENDHLSL
        }
    }
}
