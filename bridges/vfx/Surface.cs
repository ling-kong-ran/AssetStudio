using System;
using UnityEngine;
using UnityEngine.Rendering;
#if UNITY_EDITOR
using UnityEditor;
using System.IO;
#endif

// Source clips stay immutable. Each instance only updates the material property block.
public sealed class StudioEffect : MonoBehaviour {
    public enum QualityTier { Low = 0, Medium = 1, High = 2 }

    [Serializable] public sealed class Layer {
        public string id;
        public int start, end, mode, order, rows, w, h, vertices, indices, rig, lodTier;
        public float luminous, drawIn, shaped;
        public float[] hue, leadAccent, echoAccent, accentColor, gesture, glaze, stageLight, bodyProfile, elasticPose, pulseCurve, pulseTarget, pulseAction, impulseA, impulseB, clockA, clockB;
    }
    [Serializable] public sealed class Clip {
        public int frames, looped;
        public string thickness;
        public int @event = -1;
        public float radius, intensity, angle, elongation;
        public float[] ember;
        public Layer[] layers;
    }
    [SerializeField] Clip clip;
    [SerializeField] MeshRenderer[] parts;
    public bool autoplay = true;
    public float radius = 1, speed = 1, intensity = 1, duration = 0;
    public Color tint = Color.white;
    [Min(0)] public float cancelFadeDuration = 0.15f;
    public QualityTier quality = QualityTier.High;
    public bool playing { get; private set; }
    public float frame { get; private set; }

    float timeInClip;
    bool stopped;
    bool cancelling;
    float cancelElapsed;
    float cancelAlpha = 1f;
    float cancelCutoff = -1f;
    bool manualHit;
    float manualHitFrame = -1f;
    int seedOverride = -1;
    bool defaultsCaptured;
    float defaultRadius = 1f;
    float defaultIntensity = 1f;
    MaterialPropertyBlock props;

    void CaptureDefaults() {
        if (defaultsCaptured) return;
        defaultRadius = radius;
        defaultIntensity = intensity;
        defaultsCaptured = true;
    }

    float MarchStepsForQuality() {
        return quality == QualityTier.Low ? 14f : quality == QualityTier.Medium ? 24f : 40f;
    }

    public void Play() { Trigger(); }
    public void Play(int seed, Vector3? target = null, Vector3? normal = null) {
        seedOverride = seed;
        if (target.HasValue) {
            transform.position = target.Value;
            if (normal.HasValue && normal.Value.sqrMagnitude > 1e-6f)
                transform.rotation = Quaternion.FromToRotation(Vector3.up, normal.Value.normalized);
        }
        Trigger();
    }
    public void Trigger() {
        CaptureDefaults();
        stopped = false;
        cancelling = false;
        cancelElapsed = 0f;
        cancelAlpha = 1f;
        cancelCutoff = -1f;
        manualHit = false;
        manualHitFrame = -1f;
        timeInClip = 0f;
        frame = 0f;
        playing = true;
        Seek(0);
    }
    public void TriggerHit() { TriggerHit(transform.position, Vector3.up, false); }
    public void TriggerHit(Vector3 worldPoint, Vector3 worldNormal) { TriggerHit(worldPoint, worldNormal, true); }
    void TriggerHit(Vector3 worldPoint, Vector3 worldNormal, bool hasPoint) {
        if (cancelling || stopped || clip == null) return;
        if (hasPoint) {
            transform.position = worldPoint;
            if (worldNormal.sqrMagnitude > 1e-6f)
                transform.rotation = Quaternion.FromToRotation(Vector3.up, worldNormal.normalized);
        }
        if (clip.@event >= 0 && frame < clip.@event) {
            frame = clip.@event;
            float fps = duration > 0f ? clip.frames / duration : 30f;
            timeInClip = frame / Mathf.Max(fps, 1e-4f);
        }
        manualHit = true;
        manualHitFrame = frame;
        ApplyFrame(Mathf.FloorToInt(frame));
    }
    public void Cancel(bool immediate = false) {
        if (immediate || cancelFadeDuration <= 0f) {
            Stop();
            return;
        }
        if (stopped) return;
        if (!cancelling) {
            cancelling = true;
            cancelElapsed = 0f;
            cancelAlpha = 1f;
            cancelCutoff = frame;
        }
        ApplyFrame(Mathf.FloorToInt(frame));
    }
    public void Stop() {
        playing = false;
        stopped = true;
        cancelling = false;
        cancelAlpha = 0f;
        if (parts == null) return;
        for (int i = 0; i < parts.Length; i++)
            if (parts[i]) parts[i].enabled = false;
    }
    public void SetQuality(QualityTier tier) {
        quality = (QualityTier)Mathf.Clamp((int)tier, 0, 2);
        if (!stopped && clip != null) ApplyFrame(Mathf.FloorToInt(frame));
    }
    public void SetQuality(int level) { SetQuality((QualityTier)Mathf.Clamp(level, 0, 2)); }
    public void SetQuality(string tier) {
        string s = (tier ?? "").Trim().ToLowerInvariant();
        if (s == "low") { SetQuality(QualityTier.Low); return; }
        if (s == "medium") { SetQuality(QualityTier.Medium); return; }
        if (s == "high") { SetQuality(QualityTier.High); return; }
        Debug.LogError($"Surface.SetQuality: unknown quality tier '{tier}'; expected 'low', 'medium', or 'high'. Keeping current quality '{quality}'.", this);
    }
    public void ResetForPool() {
        CaptureDefaults();
        Stop();
        frame = 0f;
        timeInClip = 0f;
        cancelElapsed = 0f;
        cancelAlpha = 1f;
        cancelCutoff = -1f;
        manualHit = false;
        manualHitFrame = -1f;
        seedOverride = -1;
        tint = Color.white;
        intensity = defaultIntensity;
        speed = 1f;
        duration = 0f;
        radius = defaultRadius;
        quality = QualityTier.High;
    }
    public bool AttachTo(Transform target, string socket = null) {
        if (!target) return false;
        Transform parent = string.IsNullOrEmpty(socket) ? target : target.Find(socket);
        if (!parent || parent.IsChildOf(transform)) return false;
        transform.SetParent(parent, false);
        transform.localPosition = Vector3.zero;
        transform.localRotation = Quaternion.identity;
        return true;
    }
    public void Seek(int f) { Seek((float)f); }
    public void Seek(float sampleFrame) {
        if (clip == null || clip.frames == 0 || parts == null) return;
        stopped = false;
        frame = Mathf.Max(0f, sampleFrame);
        if (clip.looped != 0 && !cancelling) {
            frame = ((frame % clip.frames) + clip.frames) % clip.frames;
        } else if (frame >= clip.frames) {
            frame = clip.frames;
            playing = false;
        }
        ApplyFrame(Mathf.FloorToInt(frame));
    }
    void ApplyFrame(int f) {
        if (clip == null || clip.frames == 0 || parts == null) return;
        if (clip.looped != 0 && !cancelling) f = (f % clip.frames + clip.frames) % clip.frames;
        float flash = 0f;
        if (clip.@event >= 0) {
            int dt = f - clip.@event;
            flash = (dt == 0 || dt == 1) ? 1f : .19f * Mathf.Exp(-Mathf.Abs(dt) * .32f);
        }
        if (manualHit) {
            float hitOff = f - manualHitFrame;
            float manualBurst = (hitOff >= 0f && hitOff <= 1.5f) ? 1f : .19f * Mathf.Exp(-Mathf.Abs(hitOff) * .32f);
            flash = Mathf.Max(flash, manualBurst);
        }
        int minTier = 2;
        for (int i = 0; i < clip.layers.Length; i++)
            if (clip.layers[i].lodTier < minTier) minTier = clip.layers[i].lodTier;
        int allowedTier = Mathf.Max(minTier, (int)quality);
        float steps = MarchStepsForQuality();
        Color effectiveTint = new Color(tint.r, tint.g, tint.b, Mathf.Clamp01(tint.a * cancelAlpha));
        if (props == null) props = new MaterialPropertyBlock();
        for (int i = 0; i < parts.Length; i++) {
            var layer = clip.layers[i];
            var render = parts[i];
            if (!render) continue;
            bool lockedOut = cancelling && layer.start > cancelCutoff;
            render.enabled = !stopped && !lockedOut && effectiveTint.a > 0f && layer.lodTier <= allowedTier && f >= layer.start && f <= layer.end;
            if (!render.enabled) continue;
            render.transform.localScale = Vector3.one * Mathf.Max(.01f, radius);
            props.Clear();
            props.SetVector("_Anim", new Vector4(f - layer.start, Mathf.Max(0, intensity), (float)f / clip.frames, f / 30f));
            props.SetVector("_State", new Vector4(flash, clip.looped, layer.luminous, layer.rig));
            props.SetColor("_Tint", effectiveTint);
            props.SetFloat("marchSteps", steps);
            render.SetPropertyBlock(props);
        }
    }
    void Awake() { CaptureDefaults(); }
    void OnEnable() { CaptureDefaults(); if (autoplay) Trigger(); else Seek(0); }
    void OnDisable() {
        playing = false;
        if (parts != null) for (int i = 0; i < parts.Length; i++) if (parts[i]) parts[i].enabled = false;
    }
    void Update() {
        if (clip == null) return;
        if (cancelling) {
            cancelElapsed += Time.deltaTime;
            cancelAlpha = cancelFadeDuration > 0f ? Mathf.Clamp01(1f - cancelElapsed / cancelFadeDuration) : 0f;
            if (cancelAlpha <= 0f) {
                Stop();
                return;
            }
        }
        if (!playing) {
            if (cancelling) ApplyFrame(Mathf.FloorToInt(frame));
            return;
        }
        float fps = duration > 0f ? clip.frames / duration : 30f;
        timeInClip += Time.deltaTime * Mathf.Max(0, speed);
        Seek(timeInClip * fps);
    }
#if UNITY_EDITOR
    static T Save<T>(T obj, string path) where T:UnityEngine.Object {
        T prior=AssetDatabase.LoadAssetAtPath<T>(path);
        if (!prior) {
            AssetDatabase.CreateAsset(obj,path);
            return obj;
        }
        EditorUtility.CopySerialized(obj,prior);
        EditorUtility.SetDirty(prior);
        DestroyImmediate(obj);
        return prior;
    }
    static Texture2D Texture(BinaryReader buffer,Layer layer,string path) {
        var tex=new Texture2D(layer.w,layer.h,TextureFormat.RGBAHalf,false,true);
        tex.filterMode=FilterMode.Point;
        tex.wrapMode=TextureWrapMode.Clamp;
        tex.LoadRawTextureData(buffer.ReadBytes(layer.w*layer.h*8));
        tex.Apply(false,true);
        return Save(tex,path);
    }
    static Vector4 Cue(float[] v) {return new Vector4(v[0],v[1],v[2],v[3]);}
    static Vector4 Linear(float[] v) {return new Vector4(v[0],v[1],v[2],0);}
    [MenuItem("Tools/AssetStudio/Build StudioEffect")]
    public static void Build() {
        string[] scripts=AssetDatabase.FindAssets("StudioEffect t:MonoScript");
        string dir=null;
        foreach(var guid in scripts) {
            var path=AssetDatabase.GUIDToAssetPath(guid);
            if(path.EndsWith("/StudioEffect.cs",StringComparison.Ordinal))
                dir=path.Substring(0,path.LastIndexOf('/'));
        }
        if(dir==null) throw new InvalidDataException("StudioEffect.cs missing");
        var shader=AssetDatabase.LoadAssetAtPath<Shader>(dir+"/Flow.shader");
        if(!shader || ShaderUtil.ShaderHasError(shader))
            throw new InvalidDataException("AssetStudio shader compile failed.");
        string texPath=dir+"/atlas.png";
        var importer=AssetImporter.GetAtPath(texPath) as TextureImporter;
        if(importer==null) throw new InvalidDataException("Missing atlas.png");
        importer.mipmapEnabled=true;
        importer.sRGBTexture=true;
        importer.wrapMode=TextureWrapMode.Clamp;
        importer.textureCompression=TextureImporterCompression.Uncompressed;
        importer.SaveAndReimport();
        var atlas=AssetDatabase.LoadAssetAtPath<Texture2D>(texPath);
        var data=JsonUtility.FromJson<Clip>(File.ReadAllText(dir+"/motion.json"));
        Texture2D field=null;
        if(!String.IsNullOrEmpty(data.thickness)) {
            var samples=Convert.FromBase64String(data.thickness);
            if(samples.Length!=128*128) throw new InvalidDataException("Bad section map");
            var distance=new Texture2D(128,128,TextureFormat.R8,false,true);
            distance.filterMode=FilterMode.Bilinear;
            distance.wrapMode=TextureWrapMode.Clamp;
            distance.LoadRawTextureData(samples);
            distance.Apply(false,true);
            field=Save(distance,dir+"/thickness.asset");
            data.thickness=null;
        }
        var root=new GameObject("StudioEffect");
        try {
            var effect=root.AddComponent<StudioEffect>();
            effect.clip=data;
            effect.radius=data.radius;
            effect.intensity=data.intensity;
            effect.parts=new MeshRenderer[data.layers.Length];
            for(int i=0;i<data.layers.Length;i++){
                var layer=data.layers[i];
                int mode=layer.mode;
                string prefix=dir+"/"+layer.id;
                var node=new GameObject(layer.id);
                node.transform.SetParent(root.transform,false);
                node.transform.localScale=Vector3.one*data.radius;
                var render=node.AddComponent<MeshRenderer>();
                effect.parts[i]=render;
                render.shadowCastingMode=ShadowCastingMode.Off;
                render.receiveShadows=false;
                render.sortingOrder=layer.order;
                var mat=new Material(shader);
                using(var buffer=new BinaryReader(File.OpenRead(prefix+".bytes"))) {
                    var mesh=new Mesh();
                    if(layer.vertices>65535) mesh.indexFormat=IndexFormat.UInt32;
                    mesh.vertices=new Vector3[layer.vertices];
                    var coords=new Vector2[layer.vertices];
                    for(int j=0;j<coords.Length;j++)
                        coords[j]=new Vector2(buffer.ReadSingle(),buffer.ReadSingle());
                    mesh.uv=coords;
                    int[] indices=new int[layer.indices];
                    for(int j=0;j<indices.Length;j+=3) {
                        indices[j+2]=buffer.ReadInt32();
                        indices[j+1]=buffer.ReadInt32();
                        indices[j]=buffer.ReadInt32();
                    }
                    mesh.triangles=indices;
                    mesh.bounds=new Bounds(Vector3.zero,Vector3.one*48);
                    node.AddComponent<MeshFilter>().sharedMesh=Save(mesh,prefix+"_mesh.asset");
                    mat.SetTexture("_Positions",Texture(buffer,layer,prefix+"_positions.asset"));
                    mat.SetTexture("_States",Texture(buffer,layer,prefix+"_states.asset"));
                }
                mat.SetTexture("_Atlas",atlas);
                if(field!=null) mat.SetTexture("_ThicknessMap",field);
                mat.SetFloat("hasThickness",field!=null?1f:0f);
                mat.SetFloat("marchSteps",40f);
                mat.SetFloat("_Depth",mode==0||mode==5||mode==6||mode==9||mode==11||mode==12||mode==13?1:0);
                mat.SetFloat("_Cull",mode==3||mode==10?2:0);
                mat.SetFloat("_DstBlend",mode==2||mode==4||mode==7||mode==8?1:10);
                mat.SetVector("_Field",new Vector4(Mathf.Cos(data.angle),Mathf.Sin(data.angle),data.elongation,layer.shaped));
                mat.SetVector("_Config",new Vector4(layer.rows,layer.w,mode,layer.drawIn));
                mat.SetVector("leadAccent",Cue(layer.leadAccent));
                mat.SetVector("echoAccent",Cue(layer.echoAccent));
                mat.SetVector("accentColor",Cue(layer.accentColor));
                mat.SetVector("glaze",Cue(layer.glaze));
                mat.SetVector("elasticPose",Cue(layer.elasticPose));
                mat.SetVector("bodyProfile",Cue(layer.bodyProfile));
                mat.SetVector("stageLight",Cue(layer.stageLight));
                mat.SetVector("pulseCurve",Cue(layer.pulseCurve));
                mat.SetVector("pulseTarget",Cue(layer.pulseTarget));
                mat.SetVector("pulseAction",Cue(layer.pulseAction));
                mat.SetVector("impulseA",Cue(layer.impulseA));
                mat.SetVector("impulseB",Cue(layer.impulseB));
                mat.SetVector("clockA",Cue(layer.clockA));
                mat.SetVector("clockB",Cue(layer.clockB));
                mat.SetVector("gesture",Cue(layer.gesture));
                mat.SetVector("_Hue",Linear(layer.hue));
                mat.SetVector("_Ember",Linear(data.ember));
                render.sharedMaterial=Save(mat,prefix+".mat");
            }
            effect.Seek(Mathf.Max(0, data.@event));
            PrefabUtility.SaveAsPrefabAsset(root,dir+"/StudioEffect.prefab");
        } finally {
            DestroyImmediate(root);
        }
        AssetDatabase.SaveAssets();
    }
#endif
}
