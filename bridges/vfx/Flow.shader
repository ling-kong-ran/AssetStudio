Shader "AssetStudio/StudioEffect/Flow" {
    Properties {
        _MainTex ("Colour atlas", 2D) = "white" {}
        _Color ("Layer colour", Color) = (1,1,1,1)
        _DiscColor ("Layer colour seen end-on", Color) = (1,1,1,1)
        _Ribbon ("Ribbon strip", Float) = 0
        _White ("Ribbon white core", Float) = 0
        _HotColor ("Hot colour (ambient particles)", Color) = (1,1,1,1)
        _HotMix ("Mix toward the hot colour by heat", Float) = 0
        [Enum(UnityEngine.Rendering.BlendMode)] _DstBlend ("Destination blend", Float) = 10
        [PerRendererData] _Tint ("Instance tint", Color) = (1,1,1,1)
        [PerRendererData] _Intensity ("Instance intensity", Float) = 1
        [PerRendererData] _Tile ("Tile", Vector) = (1,1,0,0)
        [PerRendererData] _FrameAlpha ("Opacity", Float) = 1
        [PerRendererData] _Facing ("Facing, face turn", Vector) = (0,0,0,0)
    }

    // Both passes use the editor's built-in headers, including in projects without the URP package.
    // Layer forms (core_daemon/vfx_forms.py, the workshop's src/vfxFlow.ts and vfxForms.ts):
    // _Facing.x 0 draws the particle quad as posed; 1 along its long axis toward the
    // camera with a round glowing section seen end-on; 2 as a sprite facing the camera
    // with its in-plane angle. _Facing.y turns the layer about its vertical axis toward
    // the camera. Particle streams: Position, UV, Color (alpha: shell fade), Center,
    // Velocity (texture-top axis * h), packed by Unity as COLOR,
    // TEXCOORD0 = uv.xy center.xy, TEXCOORD1 = center.z velocity.xyz. The width axis
    // follows from the posed corner: position - centre = (u - 0.5) X + (v - 0.5) top.
    // Ribbon meshes (_Ribbon = 1): NORMAL is the tangent, TEXCOORD0 = side, along, cap,
    // half width; the strip is widened across the view direction.
    HLSLINCLUDE
    #include "UnityCG.cginc"
    sampler2D _MainTex;
    float4 _MainTex_TexelSize;
    CBUFFER_START(UnityPerMaterial)
        float4 _Tile, _Facing;
        half4 _Color, _Tint, _DiscColor, _HotColor;
        half _FrameAlpha, _Intensity, _Ribbon, _White, _HotMix;
    CBUFFER_END

    struct Vert {
        float4 vertex:POSITION; float3 normal:NORMAL; float4 color:COLOR;
        float4 t0:TEXCOORD0; float4 t1:TEXCOORD1;
    };
    struct Frag { float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float2 quad:TEXCOORD1; float fade:TEXCOORD2; float endOn:TEXCOORD3; float hot:TEXCOORD4; };

    // Rotation about the layer's Y axis taking its front (+Z in the workshop, -Z here:
    // Unity mirrors Z at import) toward the camera.
    float3 Turn(float3 p) {
        float3 eye = mul(unity_WorldToObject, float4(_WorldSpaceCameraPos, 1)).xyz;
        float2 e = float2(eye.x, -eye.z);
        if (length(e) < 1e-4) return p;
        float2 d = normalize(e);
        float x = p.x, z = -p.z;
        return float3(d.y * x + d.x * z, p.y, -(-d.x * x + d.y * z));
    }

    Frag vert(Vert v) {
        Frag o;
        o.uv = v.t0.xy;
        o.quad = v.t0.xy;
        o.fade = 1;
        o.endOn = 0;
        o.hot = 0;
        bool face = _Facing.y > 0.5;
        if (_Ribbon > 0.5) {
            float3 p = face ? Turn(v.vertex.xyz) : v.vertex.xyz;
            float3 t = face ? Turn(v.normal) : v.normal;
            float3 mv = UnityObjectToViewPos(p);
            float3 dir = mul((float3x3)UNITY_MATRIX_MV, t);
            float dl = length(dir);
            dir = dl > 1e-7 ? dir / dl : float3(0, 1, 0);
            float3 toCamera = normalize(-mv);
            float3 across = cross(dir, toCamera);
            float al = length(across);
            across = al > 1e-4 ? across / al : float3(1, 0, 0);
            float halfWidth = v.t0.w * length(mul((float3x3)UNITY_MATRIX_MV, float3(1, 0, 0)));
            // Seen end-on the caps grow along the on-screen tangent to keep the width.
            float3 screenDir = dir - toCamera * dot(dir, toCamera);
            float sl = length(screenDir);
            screenDir = sl > 1e-4 ? screenDir / sl : cross(across, toCamera);
            float endOn = 1 - smoothstep(0.15, 0.6, sl);
            mv += across * (v.t0.x * 2 - 1) * halfWidth + screenDir * v.t0.z * halfWidth * endOn;
            o.pos = mul(UNITY_MATRIX_P, float4(mv, 1));
            return o;
        }
        o.fade = v.color.a;
        o.hot = v.color.r;
        if (_Facing.x < 0.5) {
            o.pos = UnityObjectToClipPos(v.vertex);
            return o;
        }
        float3 center = float3(v.t0.zw, v.t1.x);
        float3 top = v.t1.yzw;
        float2 corner = v.t0.xy - 0.5; // across, toward the texture top
        float3 axisX = (v.vertex.xyz - center - corner.y * top) / corner.x;
        // In-plane angle of a sprite: its quad is only turned about Y (the workshop's
        // yaw, mirrored with Z), so X = w (cos yaw, 0, sin yaw).
        float2 turn = normalize(float2(axisX.x, axisX.z) + float2(1e-12, 0));
        if (face) { center = Turn(center); axisX = Turn(axisX); top = Turn(top); }
        float3 mvc = UnityObjectToViewPos(center);
        float3 bx = mul((float3x3)UNITY_MATRIX_MV, axisX);
        float3 bt = mul((float3x3)UNITY_MATRIX_MV, top);
        if (_Facing.x > 1.5) {
            float width = length(bx), span = length(bt);
            float2 c = float2(corner.x * width, corner.y * span);
            float cy = turn.x, sy = turn.y;
            mvc.xy += float2(cy * c.x - sy * c.y, sy * c.x + cy * c.y);
        } else {
            float width = length(bx);
            float shaft = max(length(bt), 1e-7);
            float2 dir = length(bt.xy) < 1e-7 ? float2(0, 1) : normalize(bt.xy);
            float span = lerp(width, shaft, length(bt.xy) / shaft);
            float elongated = saturate((shaft / max(width, 1e-7) - 1.5) / 1.5);
            o.endOn = elongated * (1 - smoothstep(0.15, 0.6, length(bt.xy) / shaft));
            mvc.xy += float2(dir.y, -dir.x) * corner.x * width + dir * corner.y * span;
        }
        o.pos = mul(UNITY_MATRIX_P, float4(mvc, 1));
        return o;
    }
    half4 frag(Frag i):SV_Target {
        float2 edge = _MainTex_TexelSize.xy * 0.5;
        float2 uv = clamp(i.uv * _Tile.xy, edge, _Tile.xy - edge) + _Tile.zw;
        half4 tex = tex2D(_MainTex,uv);
        half4 color = _Color * _Tint;
        half opacity = saturate(color.a * _FrameAlpha * _Intensity);
        half3 rgb = tex.rgb * (_HotMix > 0.5 ? lerp(_Color.rgb, _HotColor.rgb, i.hot) * _Tint.rgb : color.rgb);
        half a = tex.a * opacity;
        if (i.endOn > 0.001) {
            float2 q = i.quad * 2 - 1;
            half disc = exp(-3.5 * dot(q, q));
            rgb = lerp(rgb, lerp(_DiscColor.rgb * _Tint.rgb, 1, 0.55 * disc * disc), i.endOn);
            a = lerp(a, opacity * disc, i.endOn);
        }
        if (_Ribbon > 0.5) rgb = lerp(rgb, 1, _White * smoothstep(0.55, 1, a));
        return half4(rgb, a * i.fade);
    }
    ENDHLSL

    SubShader {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" }
        Pass {
            Name "AssetStudioURP"
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull Off ZWrite Off Blend SrcAlpha [_DstBlend]
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Pass {
            Name "AssetStudioBuiltIn"
            Cull Off ZWrite Off Blend SrcAlpha [_DstBlend]
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    FallBack Off
}
