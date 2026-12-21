Shader "AssetStudio/__ID__/Surface" {
    Properties {
        _ThicknessMap("Thickness",2D)="black"{}
        hasThickness("Has thickness field",Float)=0
        _Atlas("Source Atlas",2D)="black"{}
        _Positions("Vertex Animation",2D)="black"{}
        _States("Surface Animation",2D)="black"{}
        [Enum(UnityEngine.Rendering.BlendMode)] _DstBlend("Destination",Float)=10
        [Enum(UnityEngine.Rendering.CullMode)] _Cull("Cull",Float)=0
        [Toggle] _Depth("Write Depth",Float)=0
        _Anim("Frame, life, phase, time",Vector)=(0,1,0,0)
        _State("Burst, loop, luminous, rig",Vector)=(0,0,1,0)
        _Field("Angle cos, angle sin, stretch, shaped",Vector)=(1,0,0,0)
        _Config("Rows, width, slot, draw",Vector)=(1,1,0,0)
        _Ember("Ember",Vector)=(1,1,1,0)
        leadAccent("Leading highlight",Vector)=(0.5,0.5,0.1,0.1)
        echoAccent("Trailing highlight",Vector)=(0.5,0.5,0.1,0.1)
        accentColor("Accent radiance",Vector)=(1,1,1,0)
        pulseCurve("Travel start and control",Vector)=(0,0,0,0)
        pulseTarget("End, mirror and relief",Vector)=(0,0,0,0)
        pulseAction("Onset, duration, width and power",Vector)=(0,1,0,0)
        impulseA("Lead motion and light",Vector)=(0,0,0,0)
        impulseB("Echo motion and light",Vector)=(0,0,0,0)
        clockA("Lead time and release",Vector)=(0,0,0,0)
        clockB("Echo time and release",Vector)=(0,0,0,0)
        stageLight("Sustain, rim, impression, swirl",Vector)=(0,0,0,0)
        elasticPose("Travel direction, lag, sweep, roll",Vector)=(0,0,0,0)
        bodyProfile("Lead and secondary relief, rake, updraft",Vector)=(0,0,0,0)
        glaze("Absorption, focus, sweep, hold",Vector)=(0,0,0,0)
        gesture("Opening, exposure, erosion, linger",Vector)=(0.86,1,0.65,0.65)
        _Hue("Material",Vector)=(1,1,1,0)
        _Tint("Tint",Color)=(1,1,1,1)
        marchSteps("March steps",Float)=40
    }
    HLSLINCLUDE
    #include "UnityCG.cginc"
    Texture2D<float4> _Positions, _States;
    Texture2D<float4> _ThicknessMap;
    SamplerState sampler_ThicknessMap;
    float hasThickness;
    float marchSteps;
    Texture2D<float4> _Atlas;
    SamplerState sampler_Atlas;
    float4 leadAccent, echoAccent, accentColor, gesture, glaze, stageLight, bodyProfile, elasticPose, pulseCurve, pulseTarget, pulseAction, impulseA, impulseB, clockA, clockB;
    float4 _Anim,_State,_Field,_Config,_Ember,_Hue,_Tint;
    struct SurfaceVertex {
        float4 clip : SV_POSITION;
        float2 uv : TEXCOORD0;
        float3 coords : TEXCOORD1;
        float4 state : TEXCOORD2;
        float3 surface : TEXCOORD3;
        float3 ray : TEXCOORD4;
    };
    SurfaceVertex vert(float2 uv : TEXCOORD0, uint vertexId : SV_VertexID) {
        SurfaceVertex o;
        uint w = (uint)_Config.y;
        uint row = vertexId/w+(uint)_Anim.x*(uint)_Config.x;
        int3 pos = int3(vertexId%w,row,0);
        float4 pointInStudio = _Positions.Load(pos);
        float3 localPos=pointInStudio.xyz*float3(1,1,-1);
        o.uv=uv;
        o.state=_States.Load(pos);
        o.state.y*=pointInStudio.w;
        float a=uv.x*6.283185;
        float b=(uv.y-.5)*3.141593;
        o.surface=float3(cos(a)*cos(b),sin(b),-sin(a)*cos(b));
        o.coords=mul(unity_ObjectToWorld,float4(localPos,1.)).xyz;
        o.ray=mul(o.coords-_WorldSpaceCameraPos,(float3x3)unity_ObjectToWorld)*float3(1,1,-1);
        o.clip=UnityObjectToClipPos(localPos);
        return o;
    }
    float3 read_at(float2 p,float level) {
        return _Atlas.SampleLevel(sampler_Atlas,p,level).rgb;
    }
    __FUNCTIONS__
    float4 frag(SurfaceVertex input):SV_Target {
        float2 st=input.uv;
        float4 attr=input.state;
        float3 location=input.coords*float3(1.,1.,-1.);
        float3 viewVector=input.ray;
        float3 cameraPosition=_WorldSpaceCameraPos*float3(1.,1.,-1.);
        float3 sphere=input.surface;
        float2 groundAxis=_Field.xy;
        float anisotropy=_Field.z, shaped=_Field.w;
        float phase=_Anim.z, time=_Anim.w, life=_Anim.y;
        float burst=_State.x, looped=_State.y, luminous=_State.z;
        int mode=(int)_Config.z;
        float drawIn=_Config.w;
        float3 hue=_Hue.xyz, ember=_Ember.xyz;
        __BODY__
        return float4(color*_Tint.rgb,a*_Tint.a);
    }
    ENDHLSL
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "RenderPipeline"="UniversalPipeline" "DisableBatching"="True" }
        Pass {
            Name "AssetStudioURP"
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull [_Cull] ZWrite [_Depth] Blend SrcAlpha [_DstBlend]
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "DisableBatching"="True" }
        Pass {
            Name "AssetStudioBuiltIn"
            Cull [_Cull] ZWrite [_Depth] Blend SrcAlpha [_DstBlend]
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
}
