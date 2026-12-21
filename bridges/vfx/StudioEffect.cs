using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
#if UNITY_EDITOR
using UnityEditor;
using System.IO;
#endif

// File and type receive the immutable design identifier when the pack is built.
public sealed class StudioEffect : MonoBehaviour {
    public enum QualityTier { Low = 0, Medium = 1, High = 2 }
    // Layer forms (core_daemon/vfx_forms.py): `facing` 0 draws the quad as posed, 1 along
    // its long axis toward the camera (round glowing section seen end-on), 2 as a sprite
    // facing the camera with its in-plane angle; `face` turns the layer about its vertical
    // axis toward the camera; `shells` adds depth shells and a centre glow; `path` layers
    // draw a ribbon strip (bolt/slash polylines in `lines`, trails from `samples`).
    // Art layers (docs/VFX_EFFECT_MATERIAL.md) draw real meshes with the effect material
    // instead of their quads (`quads` false; a standing layer keeps its glow): per pass the
    // geometry, the material and per-frame piece transforms (x, y, z, quaternion x, y, z, w,
    // scale x, y, z in design radii, workshop axes), with the clock, hit pulse and fade.
    [Serializable] public class Layer {
        public string id, shape, form, motion, kind, path, strip, derive, source, role, artOf;
        public int count, columns, facing, seed, order = -1;
        public string followStream, impactResponse;
        public bool vertical, face, shells, quads = true, additive;
        public float opacity, lift, designRadius;
        // place: quaternion x, y, z, w (design axes) and lift in design radii (vfx_design.PLACE).
        public float[] place;
        public float[] samples, color, tint, alpha, azimuth, landing, lines, paint, phase, pulse, fade, pieces,
            clock, age, size, fades, hots, hotColor;
        public int[] cells, runs, frameRuns, counts;
        public ArtPass[] mesh;
    }
    [Serializable] public class ArtPass {
        public string name, material, geometry;
        public int pieces, order;
        public float[] transforms, shellSteps, shellFades;
    }
    [Serializable] public class ArtMesh { public string name, positions, uvs, details, indices; }
    [Serializable] public class ArtMaterial {
        public string name, field;
        public float map, bandCoord, edge, ringSpace, hitSpace, radius, idShift, parallax1, parallax2, warp2,
            warp2y, bandWarpB, bandWarp, gleamWidth, rimPower, rimPower2, twistEps, xyScale, aperture, ringWarp;
        public bool regions, depth, frontOnly;
        public float[] mapU, mapV, light, smooth, impact, bandDir, dissolveMix, nearScale, twist, scale1, scroll1,
            offset1, scale2, scroll2, offset2, facing, hitWake, band, band2, gleam, spark, rings, wave1, wave2,
            window, dissolve, nearCue, weights;
    }
    [Serializable] public class Clip {
        public float radius;
        public int frames, seed, trailFrames, materialFeatures;
        public int @event = -1;
        public string surface, licence;
        public bool loop, spatial, excludeParticles;
        public float shellStep, glowScale, glowOpacity, trailGap;
        public float[] shellOffsets, shellFades;
        public Layer[] layers;
        public ArtMesh[] effectMeshes;
        public ArtMaterial[] effectMaterials;
    }
    public TextAsset data;
    public ParticleSystem[] emitters;
    // Per layer, null when unused: the centre glow of standing surfaces and the ribbon strip.
    public ParticleSystem[] glows;
    public MeshFilter[] ribbons;
    // One material per art pass, in layer and pass order (Build writes them).
    public Material[] artMaterials;
    [Min(.01f)] public float radius = 2;
    [Range(0,5)] public float speed = 1;
    public Color tint = Color.white;
    [Min(0)] public float intensity = 1;
    [Min(0), Tooltip("Seconds per cycle at speed 1. Zero uses the authored duration.")]
    public float duration;
    public bool autoPlay = true;
    [Min(0)] public float cancelFadeDuration = 0.15f;
    public QualityTier quality = QualityTier.High;
    public bool sceneContacts = true;
    public LayerMask collisionMask = Physics.DefaultRaycastLayers;
    public float impactAge { get; private set; } = -1;
    public Vector3 impactPoint { get; private set; }
    public Vector3 impactNormal { get; private set; }
    public bool playing {get; private set;}
    public float frame { get; private set; }
    public bool IsStopped => stopped;
    public float CancelAlpha => cancelAlpha;
    public float VolumeQualityScale => quality == QualityTier.Low ? 0.4f : quality == QualityTier.Medium ? 0.65f : 1f;
    Clip clip;
    ParticleSystemRenderer[] displays;
    MaterialPropertyBlock props;
    Color appliedTint;
    float appliedIntensity;
    bool triggerOnEnable;
    bool initialized;
    bool defaultsCaptured;
    float defaultRadius = 2f;
    float defaultIntensity = 1f;
    bool stopped;
    bool cancelling;
    float cancelElapsed;
    float cancelAlpha = 1f;
    bool[] cancelActive;
    bool manualHit;
    float manualHitFrame = -1f;
    Vector3 manualHitPoint;
    Vector3 manualHitNormal = Vector3.up;
    int seedOverride = -1;
    struct Impact {
        public float age;
        public Vector3 point, normal;
    }
    readonly Dictionary<string, Impact> impacts = new Dictionary<string, Impact>();
    PhysicsScene physicsScene;
    struct Contact {
        public Vector3 point, normal;
        public float fraction;
    }
    readonly Dictionary<Vector3,Contact> rain = new Dictionary<Vector3,Contact>(64);
    ParticleSystem.Particle[] buffer = new ParticleSystem.Particle[64 * 5];
    readonly ParticleSystem.Particle[] halo = new ParticleSystem.Particle[64];
    Mesh[] strips;
    int[][] frameStarts, runStarts;
    readonly List<Vector3> stripPoints = new List<Vector3>(), stripTangents = new List<Vector3>();
    readonly List<Vector4> stripUv = new List<Vector4>();
    readonly List<int> stripIndices = new List<int>();
    readonly List<Vector4> line = new List<Vector4>(64);
    readonly List<float> along = new List<float>(64);
    // Art meshes: a root mirroring Z (workshop axes) and one renderer per piece and shell.
    class ArtView { public Layer layer; public ArtPass pass; public Renderer[] pieces; public Vector4[] weights; }
    Transform artRoot;
    readonly List<ArtView> artViews = new List<ArtView>();
    readonly List<Mesh> artMeshes = new List<Mesh>();

    void Awake() {
        EnsureInitialized();
    }

    void EnsureInitialized() {
        if (!defaultsCaptured) {
            defaultRadius = radius;
            defaultIntensity = intensity;
            defaultsCaptured = true;
        }
        if (initialized || !data) return;
        clip = JsonUtility.FromJson<Clip>(data.text);
        foreach (var layer in clip.layers) Derive(layer);
        int most = 64 * 5;
        foreach (var layer in clip.layers) most = Mathf.Max(most, layer.count * (layer.shells ? 5 : 1));
        if (buffer.Length < most) buffer = new ParticleSystem.Particle[most];
        props = new MaterialPropertyBlock();
        displays = new ParticleSystemRenderer[emitters.Length];
        for (int j=0;j<emitters.Length;j++) displays[j]=emitters[j].GetComponent<ParticleSystemRenderer>();
        strips = new Mesh[emitters.Length];
        frameStarts = new int[emitters.Length][];
        runStarts = new int[emitters.Length][];
        for (int j=0; j<emitters.Length; j++) {
            var layer = clip.layers[j];
            if (ribbons == null || j >= ribbons.Length || !ribbons[j]) continue;
            strips[j] = new Mesh { name = layer.id + "_ribbon" };
            strips[j].MarkDynamic();
            ribbons[j].sharedMesh = strips[j];
            if (layer.runs == null || layer.runs.Length == 0) continue;
            frameStarts[j] = Prefix(layer.frameRuns);
            runStarts[j] = Prefix(layer.runs);
        }
        BuildArt();
        initialized = true;
    }

    void OnEnable() {
        EnsureInitialized();
        if (!initialized) return;
        if (glows != null) foreach (var g in glows) if (g) { g.Play(false); g.Pause(false); }
        foreach (var ps in emitters) {
            ps.Play(false);
            ps.Pause(false);
        }
        stopped = false;
        cancelling = false;
        cancelAlpha = 1f;
        playing = autoPlay || triggerOnEnable;
        triggerOnEnable = false;
        Seek(0);
    }
    float NoiseId(float i) {
        float x = 0.06711f * (i + 13.81f) + 0.00584f * clip.seed;
        float y = 52.982f * (x - Mathf.Floor(x));
        return y - Mathf.Floor(y);
    }

    // Layers whose samples or polylines the exporter leaves to the engine, computed with the
    // workshop's formulas (src/vfxArt/particles.ts, core_daemon/vfx_art.py) from the art
    // data: the grains orbiting a gate (from the gate's transforms and clock) and the debris
    // trails (from each piece's centre and size). Design axes, like the other samples.
    void Derive(Layer layer) {
        if (layer.derive == "motes") {
            Layer source = Array.Find(clip.layers, l => l.id == layer.source);
            ArtPass gate = source != null && source.mesh != null ? Array.Find(source.mesh, p => p.name == "gate") : null;
            if (gate == null) { layer.samples = new float[0]; return; }
            float[] t = gate.transforms;
            int pieces = gate.pieces, frames = source.phase.Length;
            var samples = new float[frames * pieces * 128 * 6];
            int o = 0;
            for (int f=0; f<frames; f++) {
                float phase = source.phase[f];
                for (int i=0; i<pieces; i++) {
                    int k = (f * pieces + i) * 10;
                    var q = new Quaternion(t[k+3], t[k+4], t[k+5], t[k+6]);
                    for (int m=0; m<128; m++) {
                        float dx = m / 128f, dy = (m * 0.754877666f) % 1, dz = (m * 0.56984029f) % 1;
                        float life = Mathf.Repeat(phase + dy, 1);
                        float a = 2 * Mathf.PI * (dx + phase + 0.067f * Mathf.Sin(2 * Mathf.PI * (phase + dz)));
                        float r = 0.46f + 0.036f * dz + 0.162f * life * life;
                        var p = q * new Vector3(r * Mathf.Cos(a) * t[k+7], r * Mathf.Sin(a) * t[k+8],
                            0.094f * Mathf.Sin(dy * 28 + 2 * Mathf.PI * phase) * t[k+9]);
                        float size = Mathf.Max(0, 2 * t[k+7] * (0.0025f + 0.012f * Mathf.Pow(dy, 4)) * Mathf.Sin(Mathf.PI * life));
                        samples[o++] = t[k] + p.x; samples[o++] = t[k+1] + p.y; samples[o++] = t[k+2] + p.z;
                        samples[o++] = 0; samples[o++] = size; samples[o++] = size;
                    }
                }
            }
            layer.samples = samples;
        } else if (layer.derive == "atmosphere") {
            // Per frame and slot a standing quad whose length follows the travel.
            int per = layer.role == "embers" ? 4 : layer.role == "sparks" ? 5 : layer.role == "dust" ? 67 : 1;
            int capacity = layer.count, frames = layer.clock.Length;
            layer.samples = new float[frames * capacity * 6];
            layer.azimuth = new float[frames * capacity];
            layer.fades = new float[frames * capacity];
            layer.hots = new float[frames * capacity];
            for (int f=0; f<frames; f++) {
                int live = Mathf.Min(capacity, layer.counts[f] * per);
                for (int i=0; i<live; i++) {
                    var r = AtmosphereParticle(layer.role, i, layer.seed, layer.clock[f], layer.age[f], layer.size[f]);
                    double n = System.Math.Sqrt(r[3] * r[3] + r[4] * r[4] + r[5] * r[5]);
                    double vx = n > 0 ? r[3] / n : 0, vy = n > 0 ? r[4] / n : 1, vz = n > 0 ? r[5] / n : 0;
                    int o = (f * capacity + i) * 6;
                    layer.samples[o] = (float)r[0]; layer.samples[o+1] = (float)r[1]; layer.samples[o+2] = (float)r[2];
                    layer.samples[o+3] = (float)System.Math.Atan2(System.Math.Sqrt(vx * vx + vz * vz), -vy);
                    layer.samples[o+4] = (float)r[6]; layer.samples[o+5] = (float)r[7];
                    layer.azimuth[f * capacity + i] = (float)System.Math.Atan2(-vz, vx);
                    layer.fades[f * capacity + i] = (float)r[8];
                    layer.hots[f * capacity + i] = (float)r[9];
                }
            }
        } else if (layer.derive == "trail") {
            int n = layer.count, frames = layer.pieces.Length / (4 * n);
            var lines = new float[frames * n * 13 * 4];
            layer.runs = new int[frames * n];
            layer.frameRuns = new int[frames];
            int o = 0;
            for (int f=0; f<frames; f++) {
                layer.frameRuns[f] = n;
                for (int i=0; i<n; i++) {
                    int k = (f * n + i) * 4;
                    float x = layer.pieces[k], y = layer.pieces[k+1], z = layer.pieces[k+2], s = layer.pieces[k+3];
                    float reach = (0.49f - 0.17f * NoiseId(i)) * Mathf.Min(1, s * layer.designRadius * 9);
                    layer.runs[f * n + i] = 13;
                    for (int st=0; st<13; st++) {
                        float u = st / 12f, lag = u * reach, c = Mathf.Cos(lag), sn = Mathf.Sin(lag), shrink = 1 - 0.26f * lag;
                        lines[o++] = (c * x - sn * z) * shrink; lines[o++] = y - lag * 0.13f;
                        lines[o++] = (sn * x + c * z) * shrink; lines[o++] = s * (0.57f - 0.49f * u) / 2;
                    }
                }
            }
            layer.lines = lines;
        }
    }

    static double AtmoSmooth(double a, double b, double x) {
        double t = System.Math.Min(1.0, System.Math.Max(0.0, (x - a) / (b - a)));
        return t * t * (3 - 2 * t);
    }

    /// <summary>The ambient particles of a fire or smoke design: the formula of
    /// core_daemon/vfx_atmosphere.py and src/vfxAtmosphereParticles.ts, in doubles. Returns
    /// centre (3), direction of travel (3), half-extents (2), opacity and heat.</summary>
    public static double[] AtmosphereParticle(string kind, int i, double seed, double clock, double age, double size) {
        double id = i + seed;
        double a = Hash(id * 13.25 + 3), b = Hash(id * 7.91), c = Hash(id * 5.15), e = Hash(id * 2.87 + 1);
        double q = 2 * System.Math.PI * c;
        double px = 0, py = 0, pz = 0, vx = 0, vy = 1, vz = 0, w = 0.02, h = 0.02, fade = 1, hot = b;
        if (kind == "embers") {
            double s0 = a + clock * (b < 0.6 ? 1 : 2), s = s0 - System.Math.Floor(s0);
            double angle = q + 1.2 * s + System.Math.Sin(9 * s + q) * 0.31;
            double reach = 0.12 + 0.17 * b + 0.28 * s;
            px = System.Math.Cos(angle) * reach + 0.072 * System.Math.Sin(q + s * 12) + 0.13 * s * s;
            py = 0.08 + s * (0.58 + 0.77 * e);
            pz = System.Math.Sin(angle) * reach;
            vx = 0.49 * System.Math.Cos(q + s * 12) + 0.24; vy = 1; vz = 0.43 * System.Math.Sin(angle);
            fade = AtmoSmooth(0.03, 0.16, s) * (1 - AtmoSmooth(0.48, 0.98, s)) * (0.76 + 0.24 * System.Math.Sin(31 * s + q));
            hot = 1 - s;
            w = (0.005 + 0.009 * b) * size; h = (0.011 + 0.042 * e * e) * size;
        } else if (kind == "sparks") {
            double s = System.Math.Max(0, age - a * 0.077);
            double radius = 0.39 + 1.32 * b, speed = 1 - System.Math.Exp(-5.1 * s), elevation = 0.07 + e * 1.48;
            double len = speed * radius * System.Math.Cos(elevation);
            px = System.Math.Sin(q) * len; py = 0.17 + speed * radius * System.Math.Sin(elevation) - s * s * 2.32; pz = System.Math.Cos(q) * len;
            double k = radius * 5.1 * System.Math.Exp(-5.1 * s);
            vx = System.Math.Sin(q) * System.Math.Cos(elevation) * k; vy = System.Math.Sin(elevation) * k - 4.64 * s;
            vz = System.Math.Cos(q) * System.Math.Cos(elevation) * k;
            fade = AtmoSmooth(0, 0.015, s) * (1 - AtmoSmooth(0.2 + 0.28 * a, 0.59 + 0.33 * a, s)) * AtmoSmooth(0, 0.06, py);
            hot = 1 - s;
            w = (0.005 + 0.009 * a) * size; h = (0.017 + 0.16 * b * b) * (0.16 + 0.84 * System.Math.Exp(-s * 6)) * size;
        } else if (kind == "flash") {
            py = 0.3;
            fade = age >= 0 ? System.Math.Exp(-System.Math.Max(age, 0) * 22) : 0;
            w = 1.5 * size; h = size; hot = 1;
        } else {
            double s = System.Math.Max(0, age);
            double radius = (1 - System.Math.Exp(-s * 6)) * (0.86 + 0.34 * b);
            px = System.Math.Cos(q) * radius; py = 0.045 + 0.1 * e + 0.16 * s; pz = System.Math.Sin(q) * radius;
            fade = AtmoSmooth(0, 0.08, s) * (1 - AtmoSmooth(0.21, 0.76, s)) * (0.26 + 0.26 * a);
            double grow = size * System.Math.Sqrt(s + 0.02);
            w = (0.31 + 0.41 * b) * grow; h = (0.19 + 0.22 * e) * grow;
            hot = 1 - AtmoSmooth(0.03, 0.37, s);
        }
        return new[] { px, py, pz, vx, vy, vz, w, h, fade, hot };
    }
    static double Hash(double n) {
        double x = System.Math.Sin((n % 659.0) * 117.31) * 43758.57;
        return x - System.Math.Floor(x);
    }

    static int[] Prefix(int[] counts) {
        var starts = new int[counts.Length + 1];
        for (int i=0; i<counts.Length; i++) starts[i+1] = starts[i] + counts[i];
        return starts;
    }
    void HideVisuals() {
        if (emitters != null) for (int j = 0; j < emitters.Length; j++) if (emitters[j]) emitters[j].SetParticles(buffer, 0);
        if (glows != null) for (int j = 0; j < glows.Length; j++) if (glows[j]) glows[j].SetParticles(halo, 0);
        if (ribbons != null) for (int j = 0; j < ribbons.Length; j++) if (ribbons[j]) {
            var r = ribbons[j].GetComponent<Renderer>();
            if (r) r.enabled = false;
        }
        foreach (var view in artViews)
            foreach (var piece in view.pieces)
                if (piece) piece.enabled = false;
    }

    void OnDisable() {
        playing = false;
        HideVisuals();
    }

    void OnDestroy() {
        ClearArt();
        if (strips != null) {
            foreach (var mesh in strips) {
                if (!mesh) continue;
                if (Application.isPlaying) Destroy(mesh); else DestroyImmediate(mesh);
            }
            strips = null;
        }
        initialized = false;
    }

    public void Trigger() {
        EnsureInitialized();
        if (!isActiveAndEnabled) { triggerOnEnable = true; return; }
        stopped = false;
        cancelling = false;
        cancelElapsed = 0f;
        cancelAlpha = 1f;
        cancelActive = null;
        manualHit = false;
        manualHitFrame = -1f;
        Seek(0);
        playing = true;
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
    public void TriggerHit() { TriggerHit(transform.position, Vector3.up, false); }
    public void TriggerHit(Vector3 worldPoint, Vector3 worldNormal) { TriggerHit(worldPoint, worldNormal, true); }
    void TriggerHit(Vector3 worldPoint, Vector3 worldNormal, bool hasPoint) {
        if (cancelling || stopped || clip == null) return;
        if (clip.@event >= 0 && frame < clip.@event) frame = clip.@event;
        manualHit = true;
        manualHitFrame = frame;
        if (hasPoint) {
            manualHitPoint = transform.InverseTransformPoint(worldPoint);
            manualHitNormal = transform.localToWorldMatrix.transpose.MultiplyVector(worldNormal).normalized;
            if (manualHitNormal.sqrMagnitude < 1e-6f) manualHitNormal = Vector3.up;
        } else {
            manualHitPoint = Vector3.zero;
            manualHitNormal = Vector3.up;
        }
        Seek(frame);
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
            if (clip != null) {
                cancelActive = new bool[clip.layers.Length];
                int idx = Mathf.Clamp((int)frame, 0, clip.frames);
                for (int j = 0; j < clip.layers.Length; j++) {
                    var layer = clip.layers[j];
                    float a = layer.alpha != null && layer.alpha.Length > idx ? layer.alpha[idx] : layer.opacity;
                    cancelActive[j] = a > 0.001f;
                }
            }
        }
        Seek(frame);
    }
    public void Stop() {
        playing = false;
        stopped = true;
        cancelling = false;
        cancelAlpha = 0f;
        HideVisuals();
    }
    public void SetQuality(QualityTier tier) {
        quality = (QualityTier)Mathf.Clamp((int)tier, 0, 2);
        if (!stopped && clip != null) Seek(frame);
    }
    public void SetQuality(int level) { SetQuality((QualityTier)Mathf.Clamp(level, 0, 2)); }
    public void SetQuality(string tier) {
        string s = (tier ?? "").Trim().ToLowerInvariant();
        if (s == "low") { SetQuality(QualityTier.Low); return; }
        if (s == "medium") { SetQuality(QualityTier.Medium); return; }
        if (s == "high") { SetQuality(QualityTier.High); return; }
        Debug.LogError($"StudioEffect.SetQuality: unknown quality tier '{tier}'; expected 'low', 'medium', or 'high'. Keeping current quality '{quality}'.", this);
    }
    public void ResetForPool() {
        EnsureInitialized();
        Stop();
        frame = 0f;
        cancelElapsed = 0f;
        cancelAlpha = 1f;
        cancelActive = null;
        manualHit = false;
        manualHitFrame = -1f;
        manualHitPoint = Vector3.zero;
        manualHitNormal = Vector3.up;
        seedOverride = -1;
        impacts.Clear();
        rain.Clear();
        impactAge = -1f;
        impactPoint = Vector3.zero;
        impactNormal = Vector3.up;
        if (strips != null) foreach (var m in strips) if (m) m.Clear();
        tint = Color.white;
        intensity = defaultIntensity;
        speed = 1f;
        duration = 0f;
        radius = defaultRadius;
        quality = QualityTier.High;
    }

    // Pass the bone Transform directly, or a socket path relative to the target.
    public bool AttachTo(Transform target, string socket = "") {
        if (!target) return false;
        var mount = string.IsNullOrEmpty(socket) ? target : target.Find(socket);
        if (!mount || mount.IsChildOf(transform)) return false;
        transform.SetParent(mount, false);
        transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
        return true;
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
        if (playing) {
            float fps = duration > 0 ? clip.frames / duration : 30;
            Seek(frame + fps * Time.deltaTime * speed);
        } else if (cancelling || tint != appliedTint || intensity != appliedIntensity) {
            Seek(frame);
        }
    }

    // Sample points are in design radii. Unity's Z is mirrored at import.
    static Vector3 Point(float[] values, int offset) {
        return new Vector3(values[offset],values[offset+1],-values[offset+2]);
    }
    bool Trace(Vector3 a, Vector3 b, out Contact hit) {
        hit = default;
        var start = transform.TransformPoint(radius*a);
        var delta = transform.TransformPoint(radius*b)-start;
        float length = delta.magnitude;
        if (length < .000001f || !physicsScene.Raycast(start,delta/length,out var result,
            length,collisionMask,QueryTriggerInteraction.Ignore)) return false;
        hit.point = transform.InverseTransformPoint(result.point)/radius;
        hit.normal = transform.localToWorldMatrix.transpose.MultiplyVector(result.normal).normalized;
        hit.fraction = result.distance/length;
        return true;
    }
    void Sweep(Layer stream) {
        var p = stream.samples;
        var start = Point(p,0);
        for (int i=1; i<=(int)frame; i++) {
            var end = Point(p,i*stream.count*6);
            if (Trace(start,end,out var hit)) {
                var impact = new Impact {
                    age = frame-(i-1+hit.fraction), point = hit.point*radius, normal = hit.normal
                };
                impacts[stream.id] = impact;
                if (impactAge < 0 || impact.age < impactAge) {
                    impactAge = impact.age;
                    impactPoint = impact.point;
                    impactNormal = impact.normal;
                }
                return;
            }
            start = end;
        }
    }
    static float Wind(bool wet, float t, float phase) {
        return wet ? .17f*(1-t) : .1f*Mathf.Sin(2*Mathf.PI*t+phase);
    }
    void Weather(Layer layer, int i, ref ParticleSystem.Particle particle) {
        bool splash = layer.motion == "splash";
        bool wet = splash || layer.form == "drop" || layer.form == "wave";
        int offset = layer.landing.Length > layer.count*3 ? (int)frame * layer.count : 0;
        var ground = Point(layer.landing,3*(offset+i));
        float phase = (float)(((clip.seed+31*i)*.61803398875%1)*5);
        Contact hit = default;
        if (!wet || !rain.TryGetValue(ground,out hit)) {
            var start = new Vector3(ground.x+Wind(wet,0,phase),1.75f,ground.z);
            int steps = wet ? 1 : 6;
            for (int k=1; k<=steps; k++) {
                float t = (float)k/steps;
                var end = new Vector3(ground.x+Wind(wet,t,phase),Mathf.Lerp(1.75f,ground.y,t),ground.z);
                if (Trace(start,end,out hit)) {
                    hit.fraction = (k-1+hit.fraction)/steps;
                    break;
                }
                start = end;
            }
            if (wet) rain[ground] = hit;
        }
        if (hit.point.y <= ground.y+.00001f) return;
        if (splash) {
            particle.position = (hit.point + .004f*hit.normal)*radius;
            particle.rotation3D = (Quaternion.FromToRotation(Vector3.up,hit.normal)*
                Quaternion.Euler(particle.rotation3D)).eulerAngles;
        } else {
            var p = particle.position/radius;
            float t = Mathf.Clamp01((1.75f+layer.lift-p.y)/(1.75f-ground.y));
            p.y = Mathf.Lerp(1.75f,hit.point.y,t)+layer.lift;
            p.x = wet ? Mathf.Lerp(ground.x+.17f,hit.point.x,t)
                      : ground.x+Wind(false,t*hit.fraction,phase);
            particle.position = p*radius;
            var size = particle.startSize3D;
            float limit = 2*radius*Mathf.Max(0,Vector3.Dot(p-hit.point,hit.normal));
            size.z = Mathf.Min(size.z,limit);
            if (!wet) size.x = Mathf.Min(size.x,limit);
            particle.startSize3D = size;
        }
    }

    // Reuse the authored flare and trail textures. No extra GameObjects or
    // simulation history are needed, even when the game seeks directly to a hit.
    void Burst(Impact impact, Layer layer, int i, ref ParticleSystem.Particle particle) {
        float t = impact.age/13;
        var outward = Quaternion.FromToRotation(Vector3.up,impact.normal);
        if (layer.count == 1 || clip.excludeParticles) {
            particle.position = impact.point + impact.normal*(radius*.035f);
            float size = (.23f+.79f*Mathf.Exp(-5*t))*radius;
            particle.startSize3D = new Vector3(size,1,size);
        } else {
            float a = 2.399963f*i;
            var dir = outward*new Vector3(Mathf.Cos(a),.38f+(i%4)*.23f,Mathf.Sin(a)).normalized;
            float distance = .048f + (.24f+(i%5)*.079f)*t*(2-t);
            particle.position = impact.point + radius*(dir*distance - Vector3.up*(.14f*t*t));
            particle.rotation3D = Quaternion.FromToRotation(Vector3.forward,dir).eulerAngles;
            particle.startSize3D = radius*new Vector3(.061f,1,.23f-.15f*t);
        }
    }
    public void Seek(float at) {
        if (clip == null) return;
        stopped = false;
        frame = Mathf.Max(0,at);
        if (clip.loop && !cancelling) frame %= clip.frames;
        else if (frame >= clip.frames) { frame = clip.frames; playing = false; }
        impacts.Clear();
        impactAge = -1;
        impactPoint = Vector3.zero;
        impactNormal = Vector3.up;
        appliedTint = tint;
        appliedIntensity = intensity;
        rain.Clear();
        bool contacts = clip.spatial && clip.surface == "flow" && sceneContacts && radius > 0 && collisionMask.value != 0;
        if (contacts) {
            physicsScene = gameObject.scene.GetPhysicsScene();
            contacts = physicsScene.IsValid();
            if (contacts) foreach (var stream in clip.layers)
                if (stream.motion == "stream") Sweep(stream);
        }
        if (manualHit) {
            float hitAge = Mathf.Max(0f, frame - manualHitFrame);
            impactAge = hitAge;
            impactPoint = manualHitPoint;
            impactNormal = manualHitNormal;
            foreach (var item in clip.layers) {
                if (item.impactResponse == "burst" || item.motion == "stream")
                    impacts[item.id] = new Impact { age = hitAge, point = manualHitPoint, normal = manualHitNormal };
            }
        }
        bool hasPrimary = false;
        foreach (var item in clip.layers) if (string.IsNullOrEmpty(item.artOf)) { hasPrimary = true; break; }
        for (int j=0; j<emitters.Length; j++) {
            Layer layer = clip.layers[j];
            var glow = glows != null && j < glows.Length ? glows[j] : null;
            var ribbon = ribbons != null && j < ribbons.Length ? ribbons[j] : null;
            Place(emitters[j].transform, layer);
            if (glow) Place(glow.transform, layer);
            if (ribbon) Place(ribbon.transform, layer);
            if (glow) glow.SetParticles(halo,0);
            if (ribbon) ribbon.GetComponent<Renderer>().enabled = false;
            bool lockedOut = cancelling && cancelActive != null && j < cancelActive.Length && !cancelActive[j];
            bool secondary = !string.IsNullOrEmpty(layer.artOf);
            if (lockedOut || (quality == QualityTier.Low && secondary && hasPrimary)) {
                emitters[j].SetParticles(buffer, 0);
                continue;
            }
            bool collided = impacts.TryGetValue(layer.id, out var impact);
            bool burst = collided && layer.impactResponse == "burst";
            bool weather = contacts && layer.landing != null && layer.landing.Length > 0;
            if ((!String.IsNullOrEmpty(layer.followStream) && impacts.ContainsKey(layer.followStream)) ||
                (collided && (!burst || impact.age >= 13 || ((!clip.loop || cancelling) && frame >= clip.frames)))) {
                emitters[j].SetParticles(buffer,0);
                continue;
            }
            // Static and animated layers share materials across instances, never their overrides.
            props.Clear();
            props.SetColor("_Tint", tint);
            props.SetFloat("_Intensity", Mathf.Max(0, intensity) * cancelAlpha);
            float alpha = layer.alpha != null && layer.alpha.Length > 0 ? layer.alpha[(int)frame] : 1;
            if (burst) alpha *= Mathf.Pow(1-impact.age/13,1.6f);
            props.SetFloat("_FrameAlpha", alpha);
            bool tiled = layer.cells != null && layer.cells.Length > 0;
            int cell = tiled ? layer.cells[(int)frame] : 0;
            int n = layer.columns > 0 ? layer.columns : 4;
            float step = 1f/n;
            props.SetVector("_Tile", tiled ? new Vector4(step,step,(cell%n)*step,(n-1-cell/n)*step)
                                            : new Vector4(1,1,0,0));
            // After a scene hit a stream layer's quads draw the burst as posed.
            props.SetVector("_Facing", new Vector4(burst ? 0 : layer.facing, layer.face ? 1 : 0, 0, 0));
            displays[j].SetPropertyBlock(props);
            float[] p = layer.samples;
            // A layer drawn by its art meshes or ambient particles (quads false) has no ribbon either.
            if (ribbon && strips[j] && !burst && layer.quads) {
                emitters[j].SetParticles(buffer,0);
                var view = ribbon.GetComponent<Renderer>();
                props.SetVector("_Tile", new Vector4(1,1,0,0));
                view.SetPropertyBlock(props);
                view.enabled = true;
                BuildRibbon(j, layer);
                continue;
            }
            if (p == null || p.Length < ((int)frame + 1) * layer.count * 6) { emitters[j].SetParticles(buffer, 0); continue; }
            bool sprite = layer.kind == "sprite" && !burst;
            int rawShells = glow && clip.shellOffsets != null ? clip.shellOffsets.Length : 0;
            int shells = quality == QualityTier.Low ? 0 : (quality == QualityTier.Medium ? (rawShells + 1) / 2 : rawShells);
            int stride = quality == QualityTier.Low ? (layer.count > 2 ? 3 : 1)
                : (quality == QualityTier.Medium && (secondary || layer.count > 4) ? 2 : 1);
            int activeCount = 0;
            for (int i=0; i<layer.count; i+=stride) {
                int k = ((int)frame * layer.count + i)*6;
                int heading = layer.azimuth != null && layer.azimuth.Length > layer.count ? k/6 : i;
                buffer[activeCount] = new ParticleSystem.Particle {
                    startLifetime = 2, remainingLifetime = 1,
                    position = radius * Point(p,k),
                    rotation3D = layer.vertical && !sprite
                        ? ((layer.azimuth != null && layer.azimuth.Length > heading
                            ? Quaternion.AngleAxis(-layer.azimuth[heading]*Mathf.Rad2Deg,Vector3.up) : Quaternion.identity)
                            * Quaternion.AngleAxis(-90,Vector3.right) * Quaternion.AngleAxis(-p[k+3]*Mathf.Rad2Deg,Vector3.up)).eulerAngles
                        : new Vector3(0,-p[k+3]*Mathf.Rad2Deg,0),
                    startSize3D = radius * new Vector3(p[k+4],1,p[k+5]),
                    startColor = Color.white, randomSeed = (uint)(i+1)
                };
                if (weather && p[k+4] > 0) Weather(layer,i,ref buffer[activeCount]);
                if (burst) Burst(impact,layer,i,ref buffer[activeCount]);
                int slot = (int)frame * layer.count + i;
                Top(ref buffer[activeCount], layer.fades != null && layer.fades.Length > slot ? layer.fades[slot] : 1,
                    layer.hots != null && layer.hots.Length > slot ? layer.hots[slot] : 1);
                activeCount++;
                if (burst && clip.excludeParticles) break;
            }
            int drawn = activeCount;
            if (glow && activeCount > 0) {
                for (int i=0; i<activeCount; i++) {
                    var q = Quaternion.Euler(buffer[i].rotation3D);
                    var size = buffer[i].startSize3D;
                    float gap = clip.shellStep * Mathf.Max(size.x, size.z);
                    for (int m=0; m<shells; m++) {
                        var shell = buffer[i];
                        shell.position += q * Vector3.up * (gap * clip.shellOffsets[m]);
                        Top(ref shell, clip.shellFades[m]);
                        buffer[activeCount * (m+1) + i] = shell;
                    }
                    float g = Mathf.Max(.00001f, clip.glowScale * Mathf.Max(size.x, size.z));
                    halo[i] = new ParticleSystem.Particle {
                        startLifetime = 2, remainingLifetime = 1, position = buffer[i].position,
                        startSize3D = new Vector3(g,1,g), startColor = Color.white, randomSeed = (uint)(i+1),
                        velocity = new Vector3(0,0,g)
                    };
                }
                drawn = activeCount * (1 + shells);
                var glowView = glow.GetComponent<ParticleSystemRenderer>();
                props.SetVector("_Facing", new Vector4(2,0,0,0));
                props.SetFloat("_FrameAlpha", alpha * clip.glowOpacity);
                glowView.SetPropertyBlock(props);
                glow.SetParticles(halo, activeCount);
            }
            emitters[j].SetParticles(buffer, layer.quads ? drawn : 0);
        }
        DrawArt();
    }

    static Mesh ArtGeometry(ArtMesh data) {
        float[] Floats(string b64) {
            var raw = Convert.FromBase64String(b64);
            var values = new float[raw.Length / 4];
            Buffer.BlockCopy(raw, 0, values, 0, raw.Length);
            return values;
        }
        var p = Floats(data.positions);
        var t = Floats(data.uvs);
        var d = Floats(data.details);
        var raw = Convert.FromBase64String(data.indices);
        var indices = new int[raw.Length / 4];
        Buffer.BlockCopy(raw, 0, indices, 0, raw.Length);
        int n = p.Length / 3;
        var positions = new Vector3[n];
        var uvs = new Vector2[n];
        var details = new List<Vector3>(n);
        for (int i=0; i<n; i++) {
            positions[i] = new Vector3(p[3*i], p[3*i+1], p[3*i+2]);
            uvs[i] = new Vector2(t[2*i], t[2*i+1]);
            details.Add(new Vector3(d[3*i], d[3*i+1], d[3*i+2]));
        }
        var mesh = new Mesh { name = data.name, hideFlags = HideFlags.DontSave };
        if (n > 65535) mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        mesh.vertices = positions;
        mesh.uv = uvs;
        mesh.SetUVs(1, details);
        mesh.SetTriangles(indices, 0);
        mesh.RecalculateBounds();
        var bounds = mesh.bounds;
        bounds.Expand(0.4f); // waves, impacts and the depth cue move vertices in the shader
        mesh.bounds = bounds;
        return mesh;
    }

    // Renderers for the art passes: built at run time from motion.json (the materials are
    // the prefab's assets), never saved.
    void BuildArt() {
        ClearArt();
        if (clip.effectMeshes == null || clip.effectMeshes.Length == 0 || artMaterials == null) return;
        var root = new GameObject("Art") { hideFlags = HideFlags.DontSave };
        artRoot = root.transform;
        artRoot.SetParent(transform, false);
        var geometry = new Dictionary<string, Mesh>();
        foreach (var m in clip.effectMeshes) { geometry[m.name] = ArtGeometry(m); artMeshes.Add(geometry[m.name]); }
        var settings = new Dictionary<string, ArtMaterial>();
        foreach (var m in clip.effectMaterials) settings[m.name] = m;
        int slot = 0;
        foreach (var layer in clip.layers) {
            if (layer.mesh == null) continue;
            foreach (var pass in layer.mesh) {
                var material = slot < artMaterials.Length ? artMaterials[slot] : null;
                slot++;
                if (!material || !geometry.ContainsKey(pass.geometry)) continue;
                int shells = pass.shellSteps != null ? pass.shellSteps.Length : 0;
                int pieces = pass.pieces > 0 ? pass.pieces : layer.count;
                var view = new ArtView { layer = layer, pass = pass, pieces = new Renderer[pieces * (1 + shells)] };
                var w = settings[pass.material].weights;
                view.weights = new Vector4[w.Length / 4];
                for (int i=0; i<view.weights.Length; i++) view.weights[i] = new Vector4(w[4*i], w[4*i+1], w[4*i+2], w[4*i+3]);
                for (int i=0; i<view.pieces.Length; i++) {
                    var piece = new GameObject(layer.id + "_" + pass.name + "_" + i) { hideFlags = HideFlags.DontSave };
                    piece.transform.SetParent(artRoot, false);
                    piece.AddComponent<MeshFilter>().sharedMesh = geometry[pass.geometry];
                    var r = piece.AddComponent<MeshRenderer>();
                    r.sharedMaterial = material;
                    r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                    r.receiveShadows = false;
                    view.pieces[i] = r;
                }
                artViews.Add(view);
            }
        }
    }

    void ClearArt() {
        foreach (var mesh in artMeshes) if (mesh) { if (Application.isPlaying) Destroy(mesh); else DestroyImmediate(mesh); }
        artMeshes.Clear();
        artViews.Clear();
        if (artRoot) { if (Application.isPlaying) Destroy(artRoot.gameObject); else DestroyImmediate(artRoot.gameObject); }
        artRoot = null;
    }

    void DrawArt() {
        if (!artRoot) return;
        // Workshop axes: Unity mirrors Z.
        artRoot.localScale = new Vector3(radius, radius, -radius);
        int f = (int)frame;
        var worldToArt = artRoot.worldToLocalMatrix;
        foreach (var view in artViews) {
            var layer = view.layer;
            var pass = view.pass;
            int pieces = pass.pieces > 0 ? pass.pieces : layer.count;
            int shells = pass.shellSteps != null ? pass.shellSteps.Length : 0;
            float alpha = (layer.alpha != null && layer.alpha.Length > 0 ? layer.alpha[f] : layer.opacity) * Mathf.Max(0, intensity) * cancelAlpha;
            bool hidden = stopped || alpha <= 0f;
            if (hidden) {
                foreach (var piece in view.pieces) if (piece) piece.enabled = false;
                continue;
            }
            var paint = layer.paint != null && layer.paint.Length >= 3 ? new Vector4(layer.paint[0], layer.paint[1], layer.paint[2], 1) : Vector4.one;
            var tintLinear = tint.linear;
            paint = new Vector4(paint.x * tintLinear.r, paint.y * tintLinear.g, paint.z * tintLinear.b, 1);
            props.Clear();
            props.SetVectorArray("_Weights", view.weights);
            props.SetVector("_Paint", paint);
            props.SetFloat("_Alpha", alpha);
            props.SetFloat("_Phase", At(layer.phase, f));
            props.SetFloat("_Pulse", At(layer.pulse, f));
            props.SetFloat("_Fade", At(layer.fade, f));
            props.SetFloat("_Seed", clip.seed);
            props.SetMatrix("_WorldToArt", worldToArt);
            var t = pass.transforms;
            for (int i=0; i<pieces; i++) {
                int k = (f * pieces + i) * 10;
                var position = new Vector3(t[k], t[k+1], t[k+2]);
                var rotation = new Quaternion(t[k+3], t[k+4], t[k+5], t[k+6]);
                if (layer.place != null && layer.place.Length >= 5) {
                    // Placement in design axes; the art root mirrors Z afterwards.
                    var turn = new Quaternion(layer.place[0], layer.place[1], layer.place[2], layer.place[3]);
                    position = turn * position + new Vector3(0, layer.place[4], 0);
                    rotation = turn * rotation;
                }
                var scale = new Vector3(Mathf.Max(t[k+7], 1e-5f), Mathf.Max(t[k+8], 1e-5f), Mathf.Max(t[k+9], 1e-5f));
                props.SetVector("_Centre", position);
                for (int m=0; m<=shells; m++) {
                    var r = view.pieces[pieces * m + i];
                    var at = position;
                    // Depth shells of a standing throat along its opening's normal (local Z).
                    if (m > 0) at += rotation * Vector3.forward * (0.02f * Mathf.Max(scale.x, scale.y) * pass.shellSteps[m-1]);
                    r.transform.SetLocalPositionAndRotation(at, rotation);
                    r.transform.localScale = scale;
                    props.SetVector("_Piece", new Vector4(i, m > 0 ? pass.shellFades[m-1] : 1, 0, 0));
                    r.SetPropertyBlock(props);
                    r.enabled = true;
                }
            }
        }
    }

    // A layer's placement in Unity axes (design +Z is Unity -Z): its emitter, glow and ribbon.
    void Place(Transform t, Layer layer) {
        bool placed = layer.place != null && layer.place.Length >= 5;
        t.localRotation = placed ? new Quaternion(-layer.place[0], -layer.place[1], layer.place[2], layer.place[3]) : Quaternion.identity;
        t.localPosition = placed ? new Vector3(0, layer.place[4] * radius, 0) : Vector3.zero;
    }

    static float At(float[] values, int f) {
        return values != null && values.Length > 0 ? values[Mathf.Min(f, values.Length - 1)] : 0;
    }

    static void Top(ref ParticleSystem.Particle particle, float fade, float heat = 1) {
        particle.velocity = Quaternion.Euler(particle.rotation3D) * Vector3.forward * particle.startSize3D.z;
        particle.startColor = new Color(heat, 1, 1, fade);
    }

    // One polyline per bolt branch, slash or trail: x, y, z and half width per point (design radii).
    void Lines(int j, Layer layer, List<List<Vector4>> output) {
        int f = (int)frame;
        if (frameStarts[j] != null) {
            for (int r = frameStarts[j][f]; r < frameStarts[j][f+1]; r++) {
                var points = new List<Vector4>();
                for (int q = runStarts[j][r]; q < runStarts[j][r+1]; q++)
                    points.Add(new Vector4(layer.lines[4*q], layer.lines[4*q+1], layer.lines[4*q+2], layer.lines[4*q+3]));
                output.Add(points);
            }
            return;
        }
        // A trail is the instance's own sampled path over the previous frames.
        float[] p = layer.samples;
        int jf = clip.loop && f == clip.frames ? 0 : f;
        for (int i=0; i<layer.count; i++) {
            int k = (f*layer.count + i)*6;
            float w = p[k+4], h = p[k+5];
            if (!(w > .00001f && h > .00001f)) continue;
            var points = new List<Vector4> { new Vector4(p[k], p[k+1], p[k+2], 0) };
            along.Clear(); along.Add(0);
            float total = 0;
            for (int back=1; back<=clip.trailFrames && total < h; back++) {
                int b = clip.loop ? ((jf - back) % clip.frames + clip.frames) % clip.frames : Mathf.Max(0, jf - back);
                int o = (b*layer.count + i)*6;
                var a = (Vector3)points[points.Count-1];
                var next = new Vector3(p[o], p[o+1], p[o+2]);
                float d = Vector3.Distance(a, next);
                if (d > clip.trailGap) break;
                if (total + d > h) next = Vector3.Lerp(a, next, (h - total) / d);
                total += Mathf.Min(d, h - total);
                points.Add(new Vector4(next.x, next.y, next.z, 0));
                along.Add(total);
            }
            for (int q=0; q<points.Count; q++) {
                var v = points[q];
                v.w = w * (1 - .8f * (total > 0 ? along[q] / total : 0)) / 2;
                points[q] = v;
            }
            output.Add(points);
        }
    }

    // Two vertices per point plus a cap at each end; the shader widens the strip across
    // the view (normal = tangent, uv = side, along, cap, half width).
    void BuildRibbon(int j, Layer layer) {
        stripPoints.Clear(); stripTangents.Clear(); stripUv.Clear(); stripIndices.Clear();
        var lines = new List<List<Vector4>>();
        Lines(j, layer, lines);
        float widest = 0;
        foreach (var points in lines) {
            int n = points.Count;
            if (n < 1) continue;
            int first = stripPoints.Count;
            for (int k=-1; k<=n; k++) {
                int at = Mathf.Clamp(k, 0, n-1);
                // Unity's Z is mirrored at import.
                var a = Point3(points[Mathf.Max(0, at-1)]);
                var b = Point3(points[Mathf.Min(n-1, at+1)]);
                var t = a - b;
                t = t.magnitude > 1e-9f ? t.normalized : Vector3.up;
                float cap = k < 0 ? 1 : k >= n ? -1 : 0;
                float v = n == 1 || k < 0 || k >= n ? .5f : 1 - (float)at / (n-1);
                float hw = points[at].w * radius;
                widest = Mathf.Max(widest, hw);
                for (int side=0; side<2; side++) {
                    stripPoints.Add(Point3(points[at]) * radius);
                    stripTangents.Add(t);
                    stripUv.Add(new Vector4(side, v, cap, hw));
                }
            }
            for (int k=0; k<n+1; k++) {
                int a = first + 2*k;
                stripIndices.Add(a); stripIndices.Add(a+1); stripIndices.Add(a+2);
                stripIndices.Add(a+1); stripIndices.Add(a+3); stripIndices.Add(a+2);
            }
        }
        var mesh = strips[j];
        mesh.Clear();
        mesh.SetVertices(stripPoints);
        mesh.SetNormals(stripTangents);
        mesh.SetUVs(0, stripUv);
        mesh.SetTriangles(stripIndices, 0);
        mesh.RecalculateBounds();
        var bounds = mesh.bounds;
        bounds.Expand(4 * widest);
        mesh.bounds = bounds;
    }

    static Vector3 Point3(Vector4 v) { return new Vector3(v.x, v.y, -v.z); }
#if UNITY_EDITOR
    // Builds the prefab from the files in this folder. Every run rebuilds the generated
    // assets in place (StudioEffect.prefab, Quad.asset, one <layer>.mat per layer), so an
    // export copied over an older one always gives the new effect, and a material or prefab
    // whose shader, texture or script GUID changed is never kept. The prefab keeps its GUID,
    // so scene instances follow; put customisations in a prefab variant or the instance.
    [MenuItem("Tools/AssetStudio/Build StudioEffect")]
    public static void Build() {
        string[] ids = AssetDatabase.FindAssets("StudioEffect t:MonoScript");
        string dir = Path.GetDirectoryName(AssetDatabase.GUIDToAssetPath(ids[0])).Replace('\\','/');
        string dest = dir + "/StudioEffect.prefab";
        var shader = AssetDatabase.LoadAssetAtPath<Shader>(dir+"/Flow.shader");
        if (!shader || shader.name != "AssetStudio/StudioEffect/Flow" ||
            !shader.isSupported || ShaderUtil.ShaderHasError(shader))
            throw new InvalidDataException("Missing or unsupported VFX shader: " + dir + "/Flow.shader");
        GameObject root = new GameObject("StudioEffect");
        root.SetActive(false);
        try {
            var fx = root.AddComponent<StudioEffect>();
            fx.data = AssetDatabase.LoadAssetAtPath<TextAsset>(dir + "/motion.json");
            var doc = JsonUtility.FromJson<Clip>(fx.data.text);
            if (string.Equals(doc.licence, "non-commercial", StringComparison.OrdinalIgnoreCase))
                Debug.Log("AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use).");
            fx.radius = doc.radius;
            fx.emitters = new ParticleSystem[doc.layers.Length];
            fx.glows = new ParticleSystem[doc.layers.Length];
            fx.ribbons = new MeshFilter[doc.layers.Length];
            var art = new List<Material>();
            Shader effectShader = null;
            if (doc.effectMaterials != null && doc.effectMaterials.Length > 0) {
                effectShader = AssetDatabase.LoadAssetAtPath<Shader>(dir + "/Effect.shader");
                if (!effectShader || effectShader.name != "AssetStudio/StudioEffect/Effect" ||
                    !effectShader.isSupported || ShaderUtil.ShaderHasError(effectShader))
                    throw new InvalidDataException("Missing or unsupported VFX shader: " + dir + "/Effect.shader");
            }
            string quadPath = dir + "/Quad.asset";
            var quad = AssetDatabase.LoadAssetAtPath<Mesh>(quadPath);
            bool newQuad = !quad;
            if (newQuad) quad = new Mesh();
            quad.Clear();
            quad.vertices = new [] { new Vector3(-.5f,0,.5f),new Vector3(.5f,0,.5f),
                new Vector3(.5f,0,-.5f),new Vector3(-.5f,0,-.5f) };
            quad.uv = new [] { Vector2.up,Vector2.one,Vector2.right,Vector2.zero };
            quad.triangles = new [] {0,1,2,0,2,3};
            quad.RecalculateBounds(); quad.RecalculateNormals();
            if (newQuad) AssetDatabase.CreateAsset(quad, quadPath);
            else EditorUtility.SetDirty(quad);
            for (int i=0; i<doc.layers.Length; i++) {
                Layer layer = doc.layers[i];
                var ps = Emitter(layer.id + "_" + layer.shape, root.transform, quad,
                    Mathf.Max(64, layer.count) * (layer.shells ? 5 : 1));
                var render = ps.GetComponent<ParticleSystemRenderer>();
                bool flow = layer.alpha != null && layer.alpha.Length > 0;
                var mat = LayerMaterial(dir + "/" + layer.id + ".mat", shader);
                string path = dir+"/"+layer.shape+".png";
                if (layer.columns > 0 && AssetImporter.GetAtPath(path) is TextureImporter importer) {
                    importer.maxTextureSize = 4096;
                    importer.textureCompression = TextureImporterCompression.Uncompressed;
                    importer.mipmapEnabled = false;
                    importer.npotScale = TextureImporterNPOTScale.None;
                    importer.alphaIsTransparency = false;
                    importer.SaveAndReimport();
                }
                var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
                if (!texture) throw new InvalidDataException(layer.shape);
                var tint = new Color(layer.color[0],layer.color[1],layer.color[2],layer.opacity).gamma;
                mat.mainTexture = texture;
                if (flow) tint.a = 1f; // The authored alpha curve already includes opacity.
                mat.color = tint;
                // Flow-atlas layers draw with white; the glow, the ribbon and the end-on
                // disc keep the layer colour.
                var own = layer.tint != null && layer.tint.Length >= 3 ? layer.tint : layer.color;
                var hue = new Color(own[0], own[1], own[2], tint.a).gamma;
                mat.SetColor("_DiscColor", hue);
                mat.SetFloat("_Ribbon", 0);
                // Embers, sparks and flash add their light; heat mixes toward the hot colour.
                mat.SetFloat("_DstBlend", (float)(layer.additive ? UnityEngine.Rendering.BlendMode.One
                    : UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha));
                bool heated = layer.hotColor != null && layer.hotColor.Length >= 3;
                mat.SetFloat("_HotMix", heated ? 1 : 0);
                if (heated) mat.SetColor("_HotColor", new Color(layer.hotColor[0], layer.hotColor[1], layer.hotColor[2], 1).gamma);
                // Four queues per authored layer: aura, art meshes, quads (with glow and
                // ribbon), then the particles it adds. Volumes take the third of their own.
                int order = layer.order >= 0 ? layer.order : i;
                mat.renderQueue = 3000 + 4 * order + (string.IsNullOrEmpty(layer.artOf) ? 2 : 3);
                EditorUtility.SetDirty(mat);
                render.sharedMaterial=mat; fx.emitters[i]=ps;
                if (layer.shells) {
                    var glow = Emitter(layer.id + "_glow", root.transform, quad, 64);
                    var glowMat = LayerMaterial(dir + "/" + layer.id + "_glow.mat", shader);
                    glowMat.mainTexture = Texture(dir + "/glow.png");
                    glowMat.color = hue;
                    glowMat.SetColor("_DiscColor", hue);
                    glowMat.SetFloat("_Ribbon", 0);
                    glowMat.renderQueue = mat.renderQueue;
                    EditorUtility.SetDirty(glowMat);
                    glow.GetComponent<ParticleSystemRenderer>().sharedMaterial = glowMat;
                    fx.glows[i] = glow;
                }
                if (layer.mesh != null) {
                    foreach (var pass in layer.mesh) {
                        var settings = Array.Find(doc.effectMaterials, m => m.name == pass.material);
                        var artMat = LayerMaterial(dir + "/" + layer.id + "_" + pass.name + ".mat", effectShader);
                        ArtSettings(artMat, settings, FieldTexture(dir + "/art_" + settings.field + ".png"));
                        // Per layer: an aura (order -1), the art pieces, then the layer's
                        // quads, glow and ribbon, as the workshop draws them.
                        artMat.renderQueue = 3000 + 4 * order + 1 + pass.order;
                        EditorUtility.SetDirty(artMat);
                        art.Add(artMat);
                    }
                }
                if (!string.IsNullOrEmpty(layer.path)) {
                    var strip = new GameObject(layer.id + "_ribbon");
                    strip.transform.SetParent(root.transform, false);
                    fx.ribbons[i] = strip.AddComponent<MeshFilter>();
                    var view = strip.AddComponent<MeshRenderer>();
                    view.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                    view.receiveShadows = false;
                    var stripMat = LayerMaterial(dir + "/" + layer.id + "_ribbon.mat", shader);
                    stripMat.mainTexture = StripTexture(dir + "/" + layer.strip + ".png");
                    stripMat.color = hue;
                    stripMat.SetColor("_DiscColor", hue);
                    stripMat.SetFloat("_Ribbon", 1);
                    stripMat.SetFloat("_White", layer.path == "bolt" ? .8f : .5f);
                    stripMat.renderQueue = mat.renderQueue;
                    EditorUtility.SetDirty(stripMat);
                    view.sharedMaterial = stripMat;
                }
            }
            fx.artMaterials = art.ToArray();
            root.SetActive(true);
            if (!PrefabUtility.SaveAsPrefabAsset(root,dest)) throw new InvalidDataException(dest);
            AssetDatabase.SaveAssets();
            Debug.Log("StudioEffect built " + dest);
        } finally { DestroyImmediate(root); }
    }

    // One emitter per layer (and per glow). Velocity carries the texture-top axis for the
    // camera-facing modes; the streams below are read by Flow.shader in this order.
    static ParticleSystem Emitter(string name, Transform parent, Mesh quad, int capacity) {
        var go = new GameObject(name);
        go.transform.SetParent(parent,false);
        var ps = go.AddComponent<ParticleSystem>();
        var main = ps.main; main.playOnAwake=false; main.maxParticles=capacity;
        main.startSize3D=true; main.startRotation3D=true; main.scalingMode=ParticleSystemScalingMode.Hierarchy;
        var emission = ps.emission; emission.enabled=false;
        var render = ps.GetComponent<ParticleSystemRenderer>();
        render.renderMode=ParticleSystemRenderMode.Mesh; render.mesh=quad;
        render.alignment=ParticleSystemRenderSpace.Local;
        render.SetActiveVertexStreams(new List<ParticleSystemVertexStream> {
            ParticleSystemVertexStream.Position, ParticleSystemVertexStream.UV,
            ParticleSystemVertexStream.Color, ParticleSystemVertexStream.Center,
            ParticleSystemVertexStream.Velocity });
        return ps;
    }

    // Fixed material paths, rebuilt in place on every Build (see above).
    static Material LayerMaterial(string path, Shader shader) {
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!mat) {
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, path);
        }
        mat.shader = shader;
        return mat;
    }

    // The effect material's settings (docs/VFX_EFFECT_MATERIAL.md); the weights are
    // passed per renderer at run time (material arrays are not saved with the asset).
    static void ArtSettings(Material m, ArtMaterial s, Texture2D field) {
        Vector4 V(float[] a) => new Vector4(a[0], a.Length > 1 ? a[1] : 0, a.Length > 2 ? a[2] : 0, a.Length > 3 ? a[3] : 0);
        m.SetTexture("_Field", field);
        // three.js FrontSide shows front faces; the art root's mirror keeps them front faces here.
        m.SetFloat("_Cull", s.frontOnly ? (float)UnityEngine.Rendering.CullMode.Back : (float)UnityEngine.Rendering.CullMode.Off);
        m.SetFloat("_ZWrite", s.depth ? 1 : 0);
        m.SetFloat("_Aperture", s.aperture);
        m.SetFloat("_XyScale", s.xyScale);
        m.SetFloat("_MapMode", s.map);
        m.SetFloat("_BandCoord", s.bandCoord);
        m.SetFloat("_EdgeMode", s.edge);
        m.SetFloat("_RegionMode", s.regions ? 1 : 0);
        m.SetFloat("_RingSpace", s.ringSpace);
        m.SetFloat("_HitSpace", s.hitSpace);
        m.SetFloat("_RadiusScale", s.radius);
        m.SetFloat("_IdShift", s.idShift);
        m.SetFloat("_Parallax1", s.parallax1);
        m.SetFloat("_Parallax2", s.parallax2);
        m.SetFloat("_Warp2", s.warp2);
        m.SetFloat("_Warp2Y", s.warp2y);
        m.SetFloat("_BandWarpB", s.bandWarpB);
        m.SetFloat("_BandWarp", s.bandWarp);
        m.SetFloat("_GleamWidth", s.gleamWidth);
        m.SetFloat("_RimPower", s.rimPower);
        m.SetFloat("_RimPower2", s.rimPower2);
        m.SetFloat("_TwistEps", s.twistEps);
        m.SetFloat("_RingWarp", s.ringWarp);
        m.SetVector("_SmoothNormal", V(s.smooth));
        m.SetVector("_Impact", V(s.impact));
        m.SetVector("_Wave1", V(s.wave1));
        m.SetVector("_Wave2", V(s.wave2));
        m.SetVector("_NearCue", V(s.nearCue));
        m.SetVector("_NearScale", V(s.nearScale));
        m.SetVector("_MapU", V(s.mapU));
        m.SetVector("_MapV", V(s.mapV));
        m.SetVector("_LightDir", V(s.light));
        m.SetVector("_BandDir", V(s.bandDir));
        m.SetVector("_DissolveMix", V(s.dissolveMix));
        m.SetVector("_Twist", V(s.twist));
        m.SetVector("_Scale1", V(s.scale1));
        m.SetVector("_Scroll1", V(s.scroll1));
        m.SetVector("_Offset1", V(s.offset1));
        m.SetVector("_Scale2", V(s.scale2));
        m.SetVector("_Scroll2", V(s.scroll2));
        m.SetVector("_Offset2", V(s.offset2));
        m.SetVector("_Facing", V(s.facing));
        m.SetVector("_HitWake", V(s.hitWake));
        m.SetVector("_Band", V(s.band));
        m.SetVector("_Band2", V(s.band2));
        m.SetVector("_Gleam", V(s.gleam));
        m.SetVector("_Spark", V(s.spark));
        m.SetVector("_Rings", V(s.rings));
        m.SetVector("_Window", V(s.window));
        m.SetVector("_Dissolve", V(s.dissolve));
    }

    // The effect material's noise field holds data, not colour: linear, repeating, mipmapped.
    static Texture2D FieldTexture(string path) {
        if (AssetImporter.GetAtPath(path) is TextureImporter importer &&
            (importer.sRGBTexture || importer.wrapMode != TextureWrapMode.Repeat ||
             importer.textureCompression != TextureImporterCompression.Uncompressed)) {
            importer.sRGBTexture = false;
            importer.wrapMode = TextureWrapMode.Repeat;
            importer.mipmapEnabled = true;
            importer.textureCompression = TextureImporterCompression.Uncompressed;
            importer.anisoLevel = 4;
            importer.SaveAndReimport();
        }
        return Texture(path);
    }

    // Ribbon strips are sampled without mipmaps and clamped along the strip, as the workshop
    // (src/vfxForms.ts) and Godot do: with the default mip chain a ribbon thinner than a few
    // pixels read a blurred level and drew wider and dimmer (a lightning leader).
    static Texture2D StripTexture(string path) {
        if (AssetImporter.GetAtPath(path) is TextureImporter importer &&
            (importer.mipmapEnabled || importer.wrapMode != TextureWrapMode.Clamp ||
             importer.textureCompression != TextureImporterCompression.Uncompressed)) {
            importer.mipmapEnabled = false;
            importer.wrapMode = TextureWrapMode.Clamp;
            importer.textureCompression = TextureImporterCompression.Uncompressed;
            importer.SaveAndReimport();
        }
        return Texture(path);
    }

    static Texture2D Texture(string path) {
        var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        if (!texture) throw new InvalidDataException(path);
        return texture;
    }
#endif
}
