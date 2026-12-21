// Copied to Assets/Editor in an empty test project. The Python harness substitutes both effect names.
using System;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using FlowFx = __FLOW__;
using PlainFx = __PLAIN__;
#if PROBE_URP
using UnityEngine.Rendering.Universal;
#endif

[InitializeOnLoad]
public static class RuntimeProbe {
    static FlowFx a, b;
    static PlainFx plain;
    static Camera camera;
    const string Active = "VfxRuntimeProbe";
#if PROBE_URP
    const string Pass = "AssetStudioURP";
#else
    const string Pass = "AssetStudioBuiltIn";
#endif

    static RuntimeProbe() {
        EditorApplication.playModeStateChanged += state => {
            if (state == PlayModeStateChange.EnteredPlayMode && SessionState.GetBool(Active, false))
                EditorApplication.update += Step;
        };
    }

    public static void Run() {
#if PROBE_URP
        var pipeline = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>("Assets/Pipeline.asset");
        if (!pipeline) {
            var renderer = ScriptableObject.CreateInstance<UniversalRendererData>();
            AssetDatabase.CreateAsset(renderer, "Assets/Renderer.asset");
            pipeline = UniversalRenderPipelineAsset.Create(renderer);
            AssetDatabase.CreateAsset(pipeline, "Assets/Pipeline.asset");
        }
        GraphicsSettings.defaultRenderPipeline = pipeline;
        QualitySettings.renderPipeline = pipeline;
        AssetDatabase.SaveAssets();
#endif
        FlowFx.Build();
        PlainFx.Build();
        SessionState.SetBool(Active, true);
        EditorApplication.delayCall += EditorApplication.EnterPlaymode;
    }

    static void Check(bool ok, string detail) {
        if (!ok) throw new InvalidOperationException(detail);
    }

    static T Spawn<T>() where T : MonoBehaviour {
        string id = typeof(T).Name;
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/" + id + "/" + id + ".prefab");
        return UnityEngine.Object.Instantiate(prefab).GetComponent<T>();
    }

    static MaterialPropertyBlock Overrides(ParticleSystem emitter) {
        var block = new MaterialPropertyBlock();
        emitter.GetComponent<ParticleSystemRenderer>().GetPropertyBlock(block);
        return block;
    }

    static void Compile(Material mat) {
        Check(mat.FindPass(Pass) == 0, $"Incorrect pipeline pass: {mat.shader.name} {mat.GetPassName(0)} {GraphicsSettings.currentRenderPipeline}");
        ShaderUtil.CompilePass(mat, 0, true);
        Check(mat.shader.isSupported && !ShaderUtil.ShaderHasError(mat.shader), mat.shader.name);
    }

    // Read back real camera output. A pink error shader or a dropped tint cannot pass this test.
    static int CheckImage(bool visible) {
        camera.Render();
        var previous = RenderTexture.active;
        RenderTexture.active = camera.targetTexture;
        var pixels = new Texture2D(128,128);
        pixels.ReadPixels(new Rect(0,0,128,128), 0, 0);
        RenderTexture.active = previous;
        int green = 0, other = 0, hash = 0;
        foreach (var p in pixels.GetPixels32()) {
            green = Math.Max(green, (int)p.g);
            other = Math.Max(other, Math.Max((int)p.r, (int)p.b));
            hash = unchecked(hash*31 + p.g);
        }
        UnityEngine.Object.Destroy(pixels);
        Check((visible ? green > 12 : green == 0) && other < 3, $"Image: {green}, {other}, expected visible={visible}");
        return hash;
    }

    static void Step() {
        try {
            if (!a) {
                // The first camera render initializes the selected pipeline in batch mode.
                camera = new GameObject("Camera").AddComponent<Camera>();
                camera.enabled = false;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = Color.black;
                camera.transform.position = new Vector3(0,4,-4);
                camera.transform.LookAt(Vector3.zero);
                camera.targetTexture = RenderTexture.GetTemporary(128,128,24);
                camera.Render();
                a = Spawn<FlowFx>();
                b = Spawn<FlowFx>();
                plain = Spawn<PlainFx>();
                a.duration = 4;
                a.Trigger();
                b.Play();
                plain.Trigger();
                return;
            }
            if (a.frame <= 0) return;
            Check(Mathf.Approximately(2*a.frame,b.frame) && b.frame == plain.frame, "Instance duration");
            var rig = new GameObject("Rig").transform;
            var bone = new GameObject("Bone").transform;
            bone.SetParent(rig);
            Check(a.AttachTo(rig, "Bone") && !a.AttachTo(rig, "Missing"), "Socket path");
            Check(b.AttachTo(bone) && !a.AttachTo(a.emitters[0].transform), "Direct mount");
            bone.localPosition = Vector3.right;
            Check(a.transform.position == bone.position && b.transform.position == bone.position, "Follow");
            bone.localPosition = Vector3.zero;
            a.tint = Color.green;
            a.intensity = .5f;
            a.Seek(15);
            b.Seek(15);
            int tiled = -1;
            a.Trigger();
            for (int i=0; i<a.emitters.Length; i++) {
                var material = a.emitters[i].GetComponent<Renderer>().sharedMaterial;
                Compile(material);
                Check(material == b.emitters[i].GetComponent<Renderer>().sharedMaterial, "Material sharing");
                var left = Overrides(a.emitters[i]);
                var right = Overrides(b.emitters[i]);
                Check(left.GetColor("_Tint") == Color.green && right.GetColor("_Tint") == Color.white, "Tint");
                Check(left.GetFloat("_Intensity") == .5f && right.GetFloat("_Intensity") == 1, "Intensity");
                if (left.GetVector("_Tile") != right.GetVector("_Tile")) tiled = i;
            }
            Check(tiled >= 0 && a.frame == 0 && b.frame == 15 && a.impactAge < 0, "Independent reset");
            foreach (var emitter in plain.emitters) Compile(emitter.GetComponent<Renderer>().sharedMaterial);
            Compile(new Material(AssetDatabase.LoadAssetAtPath<Shader>("Assets/AssetStudioVfx.shader")));
            b.gameObject.SetActive(false);
            plain.gameObject.SetActive(false);
            // Hold geometry still, isolate one animated layer and change only the atlas cell.
            var layer = a.emitters[tiled].GetComponent<Renderer>();
            foreach (var emitter in a.emitters) emitter.GetComponent<Renderer>().enabled = emitter == a.emitters[tiled];
            int first = CheckImage(true);
            var block = Overrides(a.emitters[tiled]);
            block.SetVector("_Tile", Overrides(b.emitters[tiled]).GetVector("_Tile"));
            layer.SetPropertyBlock(block);
            Check(CheckImage(true) != first, "Atlas sampling");
            block.SetFloat("_FrameAlpha", 0);
            layer.SetPropertyBlock(block);
            CheckImage(false);
            a.intensity = 0;
            a.Play();
            CheckImage(false);
            a.gameObject.SetActive(false);
            plain.gameObject.SetActive(true);
            plain.tint = Color.green;
            plain.Trigger();
            CheckImage(true);
            // B3 gameplay API checks: LOD trimming, hit hook, soft/hard cancel, zero-churn pool reuse.
            plain.Seek(10);
            plain.SetQuality("high");
            int highCount = 0;
            foreach (var ps in plain.emitters) highCount += ps.particleCount;
            plain.SetQuality("low");
            int lowCount = 0;
            foreach (var ps in plain.emitters) lowCount += ps.particleCount;
            Check(lowCount <= highCount, $"LOD trim: low={lowCount}, high={highCount}");
            plain.SetQuality("high");
            plain.TriggerHit();
            Check(plain.impactAge >= 0, "TriggerHit activates impact");
            plain.Cancel(true);
            Check(!plain.playing && plain.IsStopped, "Hard cancel stops playback");
            plain.ResetForPool();
            Check(!plain.playing && plain.frame == 0 && plain.tint == Color.white && plain.impactAge < 0, "ResetForPool restores defaults");
            plain.gameObject.SetActive(false);
            plain.gameObject.SetActive(true);
            plain.tint = Color.green;
            plain.Play(11);
            CheckImage(true);
            Debug.Log("VFX_RUNTIME_OK " + Application.unityVersion + " " + Pass);
            EditorApplication.Exit(0);
        } catch (Exception error) {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }
}
