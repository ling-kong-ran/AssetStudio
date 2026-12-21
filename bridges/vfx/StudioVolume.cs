using System;
using UnityEngine;
using UnityEngine.Rendering;
#if UNITY_EDITOR
using UnityEditor;
using System.IO;
using UnityEngine.Experimental.Rendering;
#endif

// Ray-marched fire and smoke layers. Follows the StudioEffect on the same object:
// frame, radius, tint and intensity. Lit by the scene's main directional light.
[RequireComponent(typeof(StudioEffect))]
public sealed class StudioVolume : MonoBehaviour {
    [Serializable] public class Track {
        public string id, gas;
        public bool fire, burst, fogBank, band;
        public int order, groups, boxes, gasFrames;
        public int[] grid;
        public float[] tint, samples;
        // Layer placement: quaternion x, y, z, w (design axes) and lift in design radii.
        public float[] place;
        // The volume's smoke colour multipliers (manifest `smoke`).
        public float[] smoke;
    }
    [Serializable] public class Gas {
        public string name;
        public Texture3D[] frames;
    }
    [Serializable] public class Tracks {
        public int frames;
        public bool loop;
        public int[] cards;
        public Track[] layers;
    }
    public TextAsset data;
    public Material material;
    public Gas[] gases = new Gas[0];
    [Range(.25f, 2), Tooltip("Step multiplier. 1 uses the workshop's step count.")]
    public float quality = 1;
    [Tooltip("Main light. Empty uses RenderSettings.sun, then the brightest directional light.")]
    public Light keyLight;
    [Tooltip("Stop the march at opaque geometry. Needs the camera depth texture (URP: Depth Texture on).")]
    public bool depthClip = true;

    StudioEffect fx;
    Tracks tracks;
    Renderer[][] boxes;
    Material[] materials;
    MaterialPropertyBlock props;
    Light found;
    float search;
    static Texture3D noise;
    static readonly int First = Shader.PropertyToID("First"), Second = Shader.PropertyToID("Second"),
        Noise = Shader.PropertyToID("Noise"), Fraction = Shader.PropertyToID("Fraction"),
        GasTime = Shader.PropertyToID("GasTime"), Strength = Shader.PropertyToID("Strength"),
        Steps = Shader.PropertyToID("Steps"), Ignition = Shader.PropertyToID("Ignition"),
        SmokeCover = Shader.PropertyToID("SmokeCover"), Amount = Shader.PropertyToID("Amount"),
        Variation = Shader.PropertyToID("Variation"), Fire = Shader.PropertyToID("Fire"),
        Burst = Shader.PropertyToID("Burst"), FogBank = Shader.PropertyToID("FogBank"),
        Band = Shader.PropertyToID("Band"), Tint = Shader.PropertyToID("Tint"),
        KeyColor = Shader.PropertyToID("KeyColor"), KeyDirection = Shader.PropertyToID("KeyDirection"),
        OutputTint = Shader.PropertyToID("OutputTint"), DepthClip = Shader.PropertyToID("DepthClip"),
        SmokeShade = Shader.PropertyToID("SmokeShade");

    // Same tileable lattice and generator as the workshop (src/vfxVolume.ts).
    static Texture3D Lattice() {
        if (noise) return noise;
        var voxels = new Color32[32 * 32 * 32];
        uint state = 7197;
        byte Next() { state = unchecked(1664525u * state + 1013904223u); return (byte)(state >> 24); }
        for (int i = 0; i < voxels.Length; i++) voxels[i] = new Color32(Next(), Next(), Next(), Next());
        noise = new Texture3D(32, 32, 32, TextureFormat.RGBA32, false) {
            wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Bilinear, hideFlags = HideFlags.DontSave
        };
        noise.SetPixels32(voxels);
        noise.Apply(false, true);
        return noise;
    }

    void EnsureInitialized() {
        if (boxes != null) return;
        fx = GetComponent<StudioEffect>();
        if (!data || !material || !fx) return;
        tracks = JsonUtility.FromJson<Tracks>(data.text);
        props = new MaterialPropertyBlock();
        var cube = Resources.GetBuiltinResource<Mesh>("Cube.fbx");
        boxes = new Renderer[tracks.layers.Length][];
        materials = new Material[tracks.layers.Length];
        for (int l = 0; l < tracks.layers.Length; l++) {
            var track = tracks.layers[l];
            // Interleave with the card layers in authored order, as the workshop does.
            materials[l] = new Material(material) { renderQueue = 3002 + 4 * track.order, hideFlags = HideFlags.DontSave };
            boxes[l] = new Renderer[track.groups * track.boxes];
            for (int k = 0; k < boxes[l].Length; k++) {
                var go = new GameObject(track.id + "_" + k) { hideFlags = HideFlags.DontSave };
                go.transform.SetParent(transform, false);
                go.AddComponent<MeshFilter>().sharedMesh = cube;
                var r = go.AddComponent<MeshRenderer>();
                r.sharedMaterial = materials[l];
                r.shadowCastingMode = ShadowCastingMode.Off;
                r.receiveShadows = false;
                r.lightProbeUsage = LightProbeUsage.Off;
                r.reflectionProbeUsage = ReflectionProbeUsage.Off;
                r.enabled = false;
                boxes[l][k] = r;
            }
        }
    }

    void OnEnable() {
        EnsureInitialized();
        if (GraphicsSettings.currentRenderPipeline == null) Camera.onPreCull += NeedDepth;
    }

    void OnDisable() {
        Camera.onPreCull -= NeedDepth;
        if (boxes != null)
            foreach (var layer in boxes)
                foreach (var r in layer) if (r) r.enabled = false;
    }

    void OnDestroy() {
        Camera.onPreCull -= NeedDepth;
        if (boxes != null)
            foreach (var layer in boxes)
                foreach (var r in layer) if (r) Destroy(r.gameObject);
        if (materials != null)
            foreach (var m in materials) if (m) Destroy(m);
        boxes = null;
        materials = null;
    }

    void NeedDepth(Camera cam) {
        if (depthClip) cam.depthTextureMode |= DepthTextureMode.Depth;
    }

    static bool PipelineDepth() {
        var pipeline = GraphicsSettings.currentRenderPipeline;
        if (pipeline == null) return true;
        var flag = pipeline.GetType().GetProperty("supportsCameraDepthTexture");
        return flag != null && (bool)flag.GetValue(pipeline);
    }

    Light Key() {
        if (keyLight) return keyLight;
        if (RenderSettings.sun && RenderSettings.sun.isActiveAndEnabled) return RenderSettings.sun;
        search -= Time.unscaledDeltaTime;
        if (search <= 0 || !found || !found.isActiveAndEnabled) {
            search = 1;
            found = null;
            foreach (var light in FindObjectsByType<Light>(FindObjectsSortMode.None))
                if (light.type == LightType.Directional && light.isActiveAndEnabled &&
                    (!found || light.intensity > found.intensity)) found = light;
        }
        return found;
    }

    void LateUpdate() {
        if (boxes == null || tracks == null || !fx) return;
        if (fx.IsStopped) {
            foreach (var layer in boxes)
                foreach (var r in layer) if (r) r.enabled = false;
            return;
        }
        var light = Key();
        // Unity mirrors the design's Z, so the workshop key (-.54, 1, .68) becomes (-.54, 1, -.68).
        Vector4 keyDir = light ? (Vector4)(-light.transform.forward) : new Vector4(-.54f, 1, -.68f, 0);
        Color keyColor = light ? light.color.linear * light.intensity : Color.white;
        Color tint = fx.tint.linear;
        var output = new Vector4(tint.r, tint.g, tint.b, fx.tint.a * Mathf.Max(0, fx.intensity) * fx.CancelAlpha);
        float effectiveQuality = Mathf.Clamp(quality * fx.VolumeQualityScale, 0.25f, 2f);
        bool clip = depthClip && PipelineDepth();
        int last = tracks.frames;
        float t = Mathf.Clamp(fx.frame, 0, last);
        int k0 = Mathf.Min((int)t, last), k1 = Mathf.Min(k0 + 1, last);
        float a = t - k0;
        float radius = fx.radius;
        for (int l = 0; l < boxes.Length; l++) {
            var track = tracks.layers[l];
            var s = track.samples;
            int span = 6 + 7 * track.boxes, stride = track.groups * span;
            var frames = Array.Find(gases, x => x.name == track.gas)?.frames;
            int count = track.gasFrames;
            if (frames == null || count < 2 || frames.Length != count) continue;
            for (int g = 0; g < track.groups; g++) {
                int o0 = k0 * stride + g * span, o1 = k1 * stride + g * span;
                float strength = Mathf.Lerp(s[o0 + 1], s[o1 + 1], a);
                float frame = Mathf.Lerp(s[o0], s[o1], a);
                if (!track.burst) frame = Mathf.Repeat(frame, count);
                int lo = Mathf.Min((int)frame, count - 1);
                int hi = track.burst ? Mathf.Min(lo + 1, count - 1) : (lo + 1) % count;
                float steps = s[o0 + 3] > 0 ? s[o0 + 3] : s[o1 + 3];
                for (int b = 0; b < track.boxes; b++) {
                    var r = boxes[l][g * track.boxes + b];
                    int p0 = o0 + 6 + 7 * b, p1 = o1 + 6 + 7 * b;
                    var size = new Vector3(Mathf.Lerp(s[p0 + 4], s[p1 + 4], a), Mathf.Lerp(s[p0 + 5], s[p1 + 5], a),
                        Mathf.Lerp(s[p0 + 6], s[p1 + 6], a));
                    r.enabled = strength > 0 && output.w > 0 && Mathf.Min(size.x, Mathf.Min(size.y, size.z)) > 1e-5f;
                    if (!r.enabled) continue;
                    // Design +Z is Unity -Z. A design yaw turns the other way in Unity.
                    var at = radius * new Vector3(Mathf.Lerp(s[p0], s[p1], a), Mathf.Lerp(s[p0 + 1], s[p1 + 1], a),
                        -Mathf.Lerp(s[p0 + 2], s[p1 + 2], a));
                    var turn = Quaternion.Euler(0, -Mathf.Lerp(s[p0 + 3], s[p1 + 3], a) * Mathf.Rad2Deg, 0);
                    if (track.place != null && track.place.Length >= 5) {
                        var place = new Quaternion(-track.place[0], -track.place[1], track.place[2], track.place[3]);
                        at = place * at + new Vector3(0, track.place[4] * radius, 0);
                        turn = place * turn;
                    }
                    r.transform.SetLocalPositionAndRotation(at, turn);
                    r.transform.localScale = radius * size;
                    props.Clear();
                    props.SetTexture(First, frames[lo]);
                    props.SetTexture(Second, frames[hi]);
                    props.SetTexture(Noise, Lattice());
                    props.SetFloat(Fraction, frame - lo);
                    props.SetFloat(GasTime, frame / count);
                    props.SetFloat(Strength, strength);
                    props.SetFloat(Amount, Mathf.Lerp(s[o0 + 2], s[o1 + 2], a));
                    props.SetFloat(Steps, steps * effectiveQuality);
                    props.SetFloat(Ignition, Mathf.Lerp(s[o0 + 4], s[o1 + 4], a));
                    props.SetFloat(SmokeCover, Mathf.Lerp(s[o0 + 5], s[o1 + 5], a));
                    props.SetFloat(Variation, Mathf.Repeat(b * .618034f, 1));
                    props.SetFloat(Fire, track.fire ? 1 : 0);
                    props.SetFloat(Burst, track.burst ? 1 : 0);
                    props.SetFloat(FogBank, track.fogBank ? 1 : 0);
                    props.SetFloat(Band, track.band ? 1 : 0);
                    props.SetVector(Tint, new Vector4(track.tint[0], track.tint[1], track.tint[2], 0));
                    props.SetVector(SmokeShade, new Vector4(track.smoke[0], track.smoke[1], track.smoke[2], 0));
                    props.SetVector(KeyDirection, keyDir);
                    props.SetVector(KeyColor, new Vector4(keyColor.r, keyColor.g, keyColor.b, 0));
                    props.SetVector(OutputTint, output);
                    props.SetFloat(DepthClip, clip ? 1 : 0);
                    r.SetPropertyBlock(props);
                }
            }
        }
    }
#if UNITY_EDITOR
    // Builds the StudioEffect prefab, then adds the volume layers to it.
    [MenuItem("Tools/AssetStudio/Build StudioEffect with volume")]
    public static void BuildVolume() {
        StudioEffect.Build();
        string[] ids = AssetDatabase.FindAssets("StudioVolume t:MonoScript");
        string dir = Path.GetDirectoryName(AssetDatabase.GUIDToAssetPath(ids[0])).Replace('\\', '/');
        string dest = dir + "/StudioEffect.prefab";
        var shader = AssetDatabase.LoadAssetAtPath<Shader>(dir + "/Volume.shader");
        if (!shader || shader.name != "AssetStudio/StudioEffect/Volume" || !shader.isSupported || ShaderUtil.ShaderHasError(shader))
            throw new InvalidDataException("Missing or unsupported volume shader: " + dir + "/Volume.shader");
        var json = AssetDatabase.LoadAssetAtPath<TextAsset>(dir + "/volume.json");
        var doc = JsonUtility.FromJson<Tracks>(json.text);
        string matPath = dir + "/Volume.mat";
        var mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
        if (!mat) {
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, matPath);
        }
        // A copied-over package can bring Volume.shader back under a new GUID; never keep
        // a material that points at the old one (it renders magenta).
        if (mat.shader != shader) {
            mat.shader = shader;
            EditorUtility.SetDirty(mat);
        }
        var root = PrefabUtility.LoadPrefabContents(dest);
        try {
            // StudioEffect.Build already sorts every layer by its authored order (four
            // queues each); the volumes take the third queue of their own order.
            var volume = root.GetComponent<StudioVolume>();
            if (!volume) volume = root.AddComponent<StudioVolume>();
            volume.data = json;
            volume.material = mat;
            var gases = new System.Collections.Generic.List<Gas>(volume.gases ?? new Gas[0]);
            foreach (var track in doc.layers) {
                var gas = gases.Find(x => x.name == track.gas);
                if (gas == null) gases.Add(gas = new Gas { name = track.gas });
                gas.frames = Frames(dir, track);
            }
            volume.gases = gases.ToArray();
            PrefabUtility.SaveAsPrefabAsset(root, dest);
        } finally {
            PrefabUtility.UnloadPrefabContents(root);
        }
        AssetDatabase.SaveAssets();
        Debug.Log("StudioEffect volume layers added " + dest);
    }

    // volume_<gas>.bytes is the workshop PNG: each row is one Y slice with X inside Z,
    // frames stacked top to bottom. Store one lossless RGBA 3D texture per frame, named
    // after the file's content (<gas>_<hash>_<frame>), so a gas that changed under the same
    // name is rebuilt and the frames of earlier contents are removed.
    static Texture3D[] Frames(string dir, Track track) {
        string gas = track.gas, folder = dir + "/Volume";
        int width = track.grid[0], height = track.grid[1], depth = track.grid[2], count = track.gasFrames;
        if (!AssetDatabase.IsValidFolder(folder)) AssetDatabase.CreateFolder(dir, "Volume");
        var bytes = File.ReadAllBytes(dir + "/volume_" + gas + ".bytes");
        string key;
        using (var md5 = System.Security.Cryptography.MD5.Create())
            key = BitConverter.ToString(md5.ComputeHash(bytes)).Replace("-", "").Substring(0, 8).ToLowerInvariant();
        var stale = new System.Text.RegularExpressions.Regex("^" + System.Text.RegularExpressions.Regex.Escape(gas) + "_(?:[0-9a-f]{8}_)?[0-9]{2}$");
        foreach (var guid in AssetDatabase.FindAssets("t:Texture3D", new[] { folder })) {
            string old = AssetDatabase.GUIDToAssetPath(guid);
            string name = Path.GetFileNameWithoutExtension(old);
            if (stale.IsMatch(name) && !name.StartsWith(gas + "_" + key + "_")) AssetDatabase.DeleteAsset(old);
        }
        var frames = new Texture3D[count];
        var png = new Texture2D(2, 2, TextureFormat.RGB24, false, true);
        if (!png.LoadImage(bytes) || png.width != width * depth || png.height != count * height)
            throw new InvalidDataException("Invalid volume grid " + gas);
        var source = png.GetPixels32();
        UnityEngine.Object.DestroyImmediate(png);
        var voxels = new Color32[width * height * depth];
        for (int f = 0; f < count; f++) {
            string path = folder + "/" + gas + "_" + key + "_" + f.ToString("00") + ".asset";
            frames[f] = AssetDatabase.LoadAssetAtPath<Texture3D>(path);
            if (frames[f]) continue;
            for (int y = 0; y < height; y++) {
                // LoadImage puts the first PNG row at the top, which is the last texture row.
                int row = (count * height - 1 - (f * height + y)) * width * depth;
                for (int z = 0; z < depth; z++)
                    for (int x = 0; x < width; x++)
                        voxels[x + width * (y + height * z)] = source[row + z * width + x];
            }
            var tex = new Texture3D(width, height, depth, GraphicsFormat.R8G8B8A8_UNorm, TextureCreationFlags.None) {
                wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear, anisoLevel = 0
            };
            tex.SetPixels32(voxels);
            tex.Apply(false, false);
            AssetDatabase.CreateAsset(tex, path);
            // Keep the voxels in the asset but not in CPU memory at runtime.
            var so = new SerializedObject(tex);
            var readable = so.FindProperty("m_IsReadable");
            if (readable != null) {
                readable.boolValue = false;
                so.ApplyModifiedPropertiesWithoutUndo();
            }
            frames[f] = tex;
        }
        return frames;
    }
#endif
}
