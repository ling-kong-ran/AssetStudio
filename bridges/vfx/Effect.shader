Shader "AssetStudio/StudioEffect/Effect" {
    // The effect material (docs/VFX_EFFECT_MATERIAL.md): one surface shader for the art
    // meshes. Same lines as src/vfxArt/material.ts and bridges/vfx/effect.gd; keep them
    // identical. The settings below come from core_daemon/data/vfx_effect_materials.json;
    // StudioEffect writes them into the material when the prefab is built and passes the
    // weights and the per-frame values (clock, hit pulse, fade, piece) per renderer.
    // Meshes and piece transforms are in the workshop's axes: the art root mirrors Z.
    Properties {
        _Field ("Noise field (linear)", 2D) = "black" {}
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 0
        [Enum(Off,0,On,1)] _ZWrite ("Depth write", Float) = 0
        _Aperture ("Aperture", Float) = 0
        _SmoothNormal ("Smooth normal", Vector) = (0,0,0,0)
        _Impact ("Impact", Vector) = (0,0,0,0)
        _Wave1 ("Wave 1", Vector) = (0,0,0,0)
        _Wave2 ("Wave 2", Vector) = (0,0,0,0)
        _XyScale ("XY scale", Float) = 1
        _NearCue ("Near cue", Vector) = (0,0,0,0)
        _NearScale ("Near scale", Vector) = (1,0,0,0)
        _MapMode ("Map mode", Float) = 0
        _BandCoord ("Band coordinate", Float) = 0
        _EdgeMode ("Edge mode", Float) = 0
        _RegionMode ("Region mode", Float) = 0
        _RingSpace ("Ring space", Float) = 0
        _HitSpace ("Hit space", Float) = 0
        _MapU ("Map U", Vector) = (1,0,0,0)
        _MapV ("Map V", Vector) = (0,1,0,0)
        _LightDir ("Light", Vector) = (0,0,1,0)
        _BandDir ("Band direction", Vector) = (0,1,0,0)
        _DissolveMix ("Dissolve mix", Vector) = (0,0,0,0)
        _Twist ("Twist", Vector) = (0,0,0,0)
        _Scale1 ("Scale 1", Vector) = (1,1,0,0)
        _Scroll1 ("Scroll 1", Vector) = (0,0,0,0)
        _Offset1 ("Offset 1", Vector) = (0,0,0,0)
        _Scale2 ("Scale 2", Vector) = (1,1,0,0)
        _Scroll2 ("Scroll 2", Vector) = (0,0,0,0)
        _Offset2 ("Offset 2", Vector) = (0,0,0,0)
        _Facing ("Facing band", Vector) = (0,0,0,0)
        _HitWake ("Hit wake", Vector) = (0.09,4.5,0,0)
        _RadiusScale ("Radius scale", Float) = 2
        _IdShift ("Id shift", Float) = 0
        _Parallax1 ("Parallax 1", Float) = 0
        _Parallax2 ("Parallax 2", Float) = 0
        _Warp2 ("Warp 2", Float) = 0
        _Warp2Y ("Warp 2 along v", Float) = 0
        _BandWarpB ("Band warp by the second sample", Float) = 0
        _BandWarp ("Band warp", Float) = 0
        _GleamWidth ("Gleam width", Float) = 0
        _RimPower ("Rim power", Float) = 2
        _RimPower2 ("Rim power 2", Float) = 1
        _TwistEps ("Twist epsilon", Float) = 0.026
        _RingWarp ("Ring warp", Float) = 0
        _Band ("Band", Vector) = (0,0,1,0)
        _Band2 ("Band 2", Vector) = (0,0,1,0)
        _Gleam ("Gleam", Vector) = (0,1,0,0)
        _Spark ("Spark", Vector) = (0,0,1,1)
        _Rings ("Rings", Vector) = (0,0,0,0)
        _Window ("Window", Vector) = (0,0,0,0)
        _Dissolve ("Dissolve", Vector) = (0,0,0,0)
        [PerRendererData] _Paint ("Paint (linear)", Color) = (1,1,1,1)
        [PerRendererData] _Alpha ("Opacity", Float) = 1
        [PerRendererData] _Phase ("Phase", Float) = 0
        [PerRendererData] _Pulse ("Pulse", Float) = 0
        [PerRendererData] _Fade ("Fade", Float) = 0
        [PerRendererData] _Seed ("Seed", Float) = 0
        [PerRendererData] _Piece ("Piece index, shell fade", Vector) = (0,1,0,0)
        [PerRendererData] _Centre ("Piece centre in the art root", Vector) = (0,0,0,0)
    }

    HLSLINCLUDE
    #include "UnityCG.cginc"
    // FEATURES and CHUNKS are fixed by the exporter (materialFeatures).
    #define FEATURES 34
    #define CHUNKS 9
    #define REGION (6 * CHUNKS + 2)
    #define TAU 6.28318530718
    sampler2D _Field;
    float4 _SmoothNormal, _Impact, _Wave1, _Wave2, _NearCue, _NearScale, _MapU, _MapV, _LightDir, _BandDir,
        _DissolveMix, _Twist, _Scale1, _Scroll1, _Offset1, _Scale2, _Scroll2, _Offset2, _Facing, _HitWake,
        _Band, _Band2, _Gleam, _Spark, _Rings, _Window, _Dissolve, _Paint, _Piece, _Centre;
    float _Aperture, _XyScale, _MapMode, _BandCoord, _EdgeMode, _RegionMode, _RingSpace, _HitSpace,
        _RadiusScale, _IdShift, _Parallax1, _Parallax2, _Warp2, _Warp2Y, _BandWarp, _BandWarpB, _GleamWidth, _RimPower, _RimPower2,
        _TwistEps, _RingWarp, _Alpha, _Phase, _Pulse, _Fade, _Seed;
    float4x4 _WorldToArt;
    float4 _Weights[4 * REGION];

    struct Vert { float4 vertex:POSITION; float2 uv:TEXCOORD0; float3 detail:TEXCOORD1; };
    struct Frag {
        float4 pos:SV_POSITION; float3 p:TEXCOORD0; float3 eye:TEXCOORD1; float3 view:TEXCOORD2;
        float3 detail:TEXCOORD3; float3 normal:TEXCOORD4; float2 uv:TEXCOORD5; float2 idNear:TEXCOORD6;
    };
    float sat(float x) { return saturate(x); }
    float bell(float x) { return exp2(-x * x); }
    float noiseId(float x) { return frac(52.982 * frac(0.06711 * x + 0.00584 * _Seed)); }
    float3 column(float4x4 m, int i) { return float3(m[0][i], m[1][i], m[2][i]); }

    Frag vert(Vert v) {
        Frag o;
        float3 camera = mul(unity_WorldToObject, float4(_WorldSpaceCameraPos, 1)).xyz;
        float3 pos = v.vertex.xyz;
        // Depth cue: how far the piece's centre lies toward the viewer from a pivot on the
        // effect's axis, in the art root's (workshop) axes.
        float nearness = 0;
        if (_NearCue.w > 0) {
            float3 back = mul((float3x3)unity_CameraToWorld, float3(0, 0, -1));
            float3 towardEye = normalize(mul((float3x3)_WorldToArt, back));
            nearness = smoothstep(_NearCue.x, _NearCue.y, dot(_Centre.xyz - float3(0, _NearCue.z, 0), towardEye));
            pos.y -= _NearScale.z;
            pos *= _NearScale.x + _NearScale.y * nearness;
            pos.y += _NearScale.z;
        }
        // A recessed opening sinks away from the viewer on either side.
        if (_Aperture > 0) pos.z *= sign(camera.z);
        // Polar waves across a disc.
        float r0 = length(pos.xy) * 2, a0 = TAU * v.uv.x;
        pos.z += r0 * (_Wave1.x * sin(_Wave1.y * a0 - _Wave1.z * r0 + TAU * _Wave1.w * _Phase)
                     + _Wave2.x * cos(_Wave2.y * a0 - _Wave2.z * r0 + TAU * _Wave2.w * _Phase));
        pos.xy *= _XyScale;
        // Pieces lifted along their direction (detail) by the hit wave and the closing fade.
        if (_Impact.x + _Impact.y > 0) {
            float3 source = normalize(float3(-0.45 + 0.19 * sin(_Seed), 0.48, 0.83));
            float d = length(v.detail - source) - _Pulse * 2.36;
            float shock = exp2(-49 * d * d) * (1 - smoothstep(0.84, 1, _Pulse));
            float release = _Fade * (_Impact.y + _Impact.z * frac(dot(v.detail, float3(16, 17, 19))));
            pos += v.detail * (_Impact.x * shock + release);
        }
        o.p = pos;
        o.eye = camera - pos;
        o.detail = v.detail;
        o.uv = v.uv;
        o.idNear = float2(noiseId(_Piece.x + 13.81), nearness);
        float3 view = UnityObjectToViewPos(pos);
        o.view = view;
        float4x4 mv = UNITY_MATRIX_MV;
        float3 squares = float3(dot(column(mv, 0), column(mv, 0)), dot(column(mv, 1), column(mv, 1)), dot(column(mv, 2), column(mv, 2)));
        o.normal = _SmoothNormal.x > 0 ? normalize(mul((float3x3)mv, normalize(pos * _SmoothNormal.xyz) / squares)) : 0;
        o.pos = mul(UNITY_MATRIX_P, float4(view, 1));
        return o;
    }

    float wsum(int at, float4 phi[CHUNKS]) {
        float s = 0;
        [unroll] for (int i = 0; i < CHUNKS; i++) s += dot(_Weights[at + i], phi[i]);
        return s;
    }

    half4 frag(Frag i, bool frontFace : SV_IsFrontFace) : SV_Target {
        float3 V = normalize(-i.view);
        float3 N = dot(i.normal, i.normal) > 0.25 ? normalize(i.normal) : normalize(cross(ddx(i.view), ddy(i.view)));
        if (dot(N, V) < 0) N = -N;
        float3 sight = normalize(i.eye);
        if (_Aperture > 0) {
            if (abs(sight.z) < 0.001) discard;
            float2 opening = i.p.xy - i.p.z * sight.xy / sight.z;
            if (length(opening) > _Aperture) discard;
        }
        float id = i.idNear.x;
        float nv = abs(dot(N, V));
        float rim = 1 - nv;
        float3 R = reflect(-V, N);
        float3 bent = refract(-V, N, 0.763);
        float r = length(i.p.xy) * _RadiusScale;
        float ang = atan2(i.p.y, i.p.x) / TAU;
        float2 base;
        if (_MapMode < 0.5) base = float2(dot(i.p, _MapU.xyz), dot(i.p, _MapV.xyz));
        else if (_MapMode < 1.5) base = float2(i.uv.x - _Twist.x * (1 - r) + _Twist.y * log(_TwistEps + r), 1 - r);
        else if (_MapMode < 2.5) base = i.uv;
        else base = R.xy;
        float2 id2 = float2(id, 0.7 * id) * _IdShift;
        float2 uv1 = base * _Scale1.xy + _Scroll1.xy * _Phase + _Parallax1 * bent.xy + id2 + _Offset1.xy;
        float2 uv2 = base * _Scale2.xy + _Scroll2.xy * _Phase - _Parallax2 * R.xy + id2 * _Scale2.x + _Offset2.xy;
        // Unity, like three.js, puts v = 0 at the image's bottom row.
        float3 f = tex2D(_Field, uv1).rgb;
        uv2 += float2(_Warp2, _Warp2Y) * (f.b - 0.5);
        float3 g = tex2D(_Field, uv2).rgb;
        float height = sat(i.p.y);
        float coord = _BandCoord < 0.5 ? height : _BandCoord < 1.5 ? ang : _BandCoord < 2.5 ? base.x
                    : _BandCoord < 3.5 ? dot(i.p, _BandDir.xyz) : dot(i.detail, _BandDir.xyz);
        float bandA = pow(0.5 + 0.5 * cos(TAU * (coord * _Band.x - _Band.y * _Phase + _Band.w * id + _BandWarp * f.r + _BandWarpB * g.b)), _Band.z);
        float bandB = pow(0.5 + 0.5 * cos(TAU * (coord * _Band2.x - _Band2.y * _Phase + _Band2.w * id + _BandWarp * g.r)), _Band2.z);
        float edge = 0, bevel = 0, node = 0;
        if (_EdgeMode > 0.5 && _EdgeMode < 1.5) {
            float3 e = i.detail / max(fwidth(i.detail), 0.0001);
            float nearest = min(e.x, min(e.y, e.z));
            edge = 1 - smoothstep(0.04, 0.68, nearest);
            bevel = exp2(-1.42 * nearest);
        } else if (_EdgeMode > 1.5 && _EdgeMode < 2.5) {
            edge = 1 - smoothstep(0.03, 0.09, min(i.uv.x, 1 - i.uv.x));
            bevel = bell((i.uv.y - 0.5) * 4);
        } else if (_EdgeMode > 2.5) {
            // Fan plates: u runs from the centre (0) to the rim (1), v across (-1..1).
            float pixel = max(0.002, fwidth(i.uv.x));
            float toEdge = 1 - i.uv.x;
            edge = 1 - smoothstep(0.009, 0.024 + pixel * 0.64, toEdge);
            bevel = bell((toEdge - 0.115) / (0.019 + 0.39 * pixel));
            node = smoothstep(0.77, 0.97, abs(i.uv.y));
        }
        // Hit wave from a fixed point spreading with the pulse, on the unit sphere or per piece.
        float3 hp = _HitSpace < 0.5 ? normalize(i.p) : i.detail;
        float3 source = normalize(float3(-0.45 + 0.19 * sin(_Seed), 0.48, 0.83));
        float dist = length(hp - source) - _Pulse * 2.36;
        float live = 1 - smoothstep(0.82, 1, _Pulse);
        float rnd = frac(dot(i.detail, float3(11.7, 21.33, 43.31)));
        float win = dot(_Window, _Window) > 0 ? smoothstep(_Window.x, _Window.y, r) * (1 - smoothstep(_Window.z, _Window.w, r)) : 1;
        float gl = bell((dot(R, _Gleam.xyz) - _Gleam.w) * _GleamWidth);
        float sp = pow(max(0, dot(R, normalize(_Spark.xyz))), _Spark.w);
        float ndl = dot(N, normalize(_LightDir.xyz));
        // Rings on the surface, or on the local z = 0 plane where the view ray crosses it.
        float rr = r;
        if (_RingSpace > 0.5) {
            float sz = abs(sight.z) < 0.001 ? 0.001 : sight.z;
            rr = length(i.p.xy - i.p.z / sz * sight.xy) * _RadiusScale;
        }
        rr += _RingWarp * f.b;
        float x[CHUNKS * 4];
        x[0] = 1; x[1] = rim; x[2] = pow(rim, _RimPower); x[3] = f.r; x[4] = f.g; x[5] = f.b;
        x[6] = g.r; x[7] = g.g; x[8] = g.b; x[9] = bandA; x[10] = edge; x[11] = bevel;
        x[12] = gl; x[13] = sp; x[14] = height * height * height; x[15] = pow(1 - height, 7);
        x[16] = bell((rr - _Rings.x) * _Rings.y); x[17] = bell((rr - _Rings.z) * _Rings.w); x[18] = ndl; x[19] = nv;
        x[20] = bandA * f.r; x[21] = f.r * g.r; x[22] = bandB;
        // Unity flips the winding of mirrored renderers (the art root): the rasteriser's
        // front face is the workshop's front face.
        x[23] = frontFace ? 1 : 0; x[24] = bell(dist * 18) * live; x[25] = bell((dist + _HitWake.x) * _HitWake.y) * live;
        x[26] = bell(length(float2(dist, _Pulse * 0.87)) * 5); x[27] = rnd; x[28] = pow(rim, _RimPower2);
        x[29] = bell((nv - _Facing.x) * _Facing.y); x[30] = win; x[31] = node;
        x[32] = 1 - _Fade; x[33] = i.idNear.y;
        [unroll] for (int k = FEATURES; k < CHUNKS * 4; k++) x[k] = 0;
        float4 phi[CHUNKS];
        [unroll] for (int c = 0; c < CHUNKS; c++) phi[c] = float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
        int region = _RegionMode > 0.5 ? clamp((int)(i.detail.x + 0.5), 0, 3) : 0;
        int at = region * REGION;
        float D = wsum(at, phi), P = wsum(at + CHUNKS, phi), L = wsum(at + 2 * CHUNKS, phi);
        float A = wsum(at + 3 * CHUNKS, phi);
        float b = wsum(at + 4 * CHUNKS, phi) * wsum(at + 5 * CHUNKS, phi);
        float4 k0 = _Weights[at + 6 * CHUNKS], k1 = _Weights[at + 6 * CHUNKS + 1];
        // k0 = (p2, l2, l3, d1), k1 = (p1, l1, a1, -)
        float3 paint = _Paint.rgb;
        float3 light = lerp(paint, 1, 0.55);
        float3 deep = paint * lerp(float3(0.59, 0.46, 0.43), float3(0.23, 0.32, 1), sat(paint.b * 2));
        float3 rgb = deep * (D + k0.w * b) + paint * (P + k1.x * b + k0.x * b * b)
                   + light * (L + k1.y * b + k0.y * b * b + k0.z * b * b * b);
        float coverage = sat(sat(A + k1.z * b) * _Alpha) * _Piece.y;
        // Optional radial window and dissolve by fade against noise, height and piece.
        if (_Window.w > 0) coverage *= win;
        if (_Dissolve.x > 0) {
            float hy = 0.5 + 0.5 * normalize(i.p).y;
            coverage *= smoothstep(_Fade * _Dissolve.x - _Dissolve.y, _Fade * _Dissolve.x + _Dissolve.z, dot(_DissolveMix.xyz, float3(f.r, hy, rnd)));
        }
        if (coverage < 0.002) discard;
        return half4(max(rgb, 0), coverage);
    }
    ENDHLSL

    SubShader {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent" "RenderType"="Transparent" }
        Pass {
            Name "AssetStudioEffectURP"
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull [_Cull] ZWrite [_ZWrite] Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Pass {
            Name "AssetStudioEffectBuiltIn"
            Cull [_Cull] ZWrite [_ZWrite] Blend SrcAlpha OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    FallBack Off
}
