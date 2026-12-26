using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using AssetStudio;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.SceneManagement;
using UnityEngine.Timeline;
using UnityEngine.UIElements;

/// <summary>
/// Opens a scene that was sent to this project and says where its things are at each of the frames of probe.json (`scene`, `fps`, `frames`,
/// `width`, `height`, and `pictures`: a folder for one picture a frame, or empty), as godot_scene_probe.gd does: in the editor with the
/// time line dragged there and dragged back, while it plays, after what a game does with it, and as a prefab in a level of a game.
/// Places are those of the app, right-handed.
/// </summary>
public static class SceneProbe
{
    [Serializable] class Job { public string scene, pictures; public float fps; public int[] frames; public int width, height; }

    static Job job;
    static PlayableDirector director;
    static IEnumerator steps;
    static readonly List<string> wrong = new List<string>();
    static readonly List<string> parts = new List<string>();

    public static void Run()
    {
        job = JsonUtility.FromJson<Job>(File.ReadAllText("probe.json"));
        EditorSettings.enterPlayModeOptionsEnabled = true;
        EditorSettings.enterPlayModeOptions = EnterPlayModeOptions.DisableDomainReload;
        Application.logMessageReceived += (text, trace, type) => { if (type != LogType.Log) wrong.Add(type + " " + text); };
        steps = All();
        EditorApplication.update += Step;
    }

    static void Step()
    {
        if (EditorApplication.isCompiling || EditorApplication.isPlayingOrWillChangePlaymode != EditorApplication.isPlaying) return;
        bool more;
        try { more = steps.MoveNext(); }
        catch (Exception e) { wrong.Add(e.ToString()); more = false; }
        if (more) return;
        EditorApplication.update -= Step;
        File.WriteAllText("said.json", $"{{{string.Join(",\n", parts)}, \"wrong\": [{string.Join(", ", wrong.Select(Said))}]}}");
        EditorApplication.Exit(0);
    }

    static IEnumerator All()
    {
        EditorSceneManager.OpenScene(job.scene);
        director = UnityEngine.Object.FindAnyObjectByType<PlayableDirector>();
        parts.Add("\"nodes\": " + Nodes());
        parts.Add("\"tracks\": " + Tracks());
        for (int i = 0; i < 3; i++) yield return null;
        parts.Add("\"opened\": " + State());
        foreach (bool back in new[] { false, true })
        {
            var rows = new List<string>();
            foreach (int frame in back ? job.frames.Reverse() : job.frames)
            {
                director.time = frame / job.fps;
                director.Evaluate();
                for (int i = 0; i < 2; i++)
                {
                    EditorApplication.QueuePlayerLoopUpdate();
                    yield return null;
                }
                if (!back && !string.IsNullOrEmpty(job.pictures)) Picture($"{job.pictures}/{frame}.png");
                rows.Add($"\"{frame}\": {State()}");
            }
            parts.Add($"\"{(back ? "back" : "dragged")}\": {{{string.Join(",\n", rows)}}}");
            if (!string.IsNullOrEmpty(job.pictures)) yield break;
        }
        director.Stop();
        EditorSceneManager.OpenScene(job.scene);
        Time.captureFramerate = 60;
        EditorApplication.EnterPlaymode();
        while (!EditorApplication.isPlaying) yield return null;
        director = UnityEngine.Object.FindAnyObjectByType<PlayableDirector>();
        var watch = new GameObject("watch").AddComponent<Watch>();
        while (!watch.done) yield return null;
        EditorApplication.ExitPlaymode();
        while (EditorApplication.isPlaying) yield return null;
        foreach (var guid in AssetDatabase.FindAssets("t:Material", new[] { "Assets" }))
        {
            var editor = (MaterialEditor)Editor.CreateEditor(AssetDatabase.LoadAssetAtPath<Material>(AssetDatabase.GUIDToAssetPath(guid)));
            editor.customShaderGUI?.ValidateMaterial((Material)editor.target);
            UnityEngine.Object.DestroyImmediate(editor);
        }
        AssetDatabase.SaveAssets();
    }

    /// <summary>Looks at the end of every frame, when everything has moved.</summary>
    [DefaultExecutionOrder(32000)]
    class Watch : MonoBehaviour
    {
        public bool done;

        IEnumerator Start()
        {
            var end = new WaitForEndOfFrame();
            var played = new List<string>();
            while (director.time < director.duration && played.Count < 3000)
            {
                yield return null;
                played.Add($"[{N(director.time * job.fps)}, {State()}]");
            }
            parts.Add($"\"played\": [{string.Join(",\n", played)}]");
            double half = director.duration / 2;
            var handled = new List<string>();
            foreach (var (name, act) in new (string, Action)[] {
                ("ended", () => { }), ("begun", () => { director.time = half; director.Play(); }), ("paused", () => director.Pause()), ("gone on", () => director.Play()), ("jumped", () => director.time = half / 2) })
            {
                act();
                for (int i = 0; i < 10; i++) yield return null;
                handled.Add($"\"{name}\": [{(name == "ended" ? "null" : N(director.time * job.fps))}, {State()}]");
            }
            parts.Add($"\"handled\": {{{string.Join(",\n", handled)}}}");
            yield return InALevel();
            done = true;
        }

        static IEnumerator InALevel()
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Path.ChangeExtension(job.scene, ".prefab"));
            var mine = SceneManager.CreateScene("mine");
            var before = SceneManager.GetSceneAt(0);
            SceneManager.SetActiveScene(mine);
            foreach (var one in before.GetRootGameObjects()) if (one.name != "watch") one.SetActive(false);
            var eye = new GameObject("own eye").AddComponent<Camera>();
            var sky = RenderSettings.skybox = null;
            var made = Instantiate(prefab);
            director = made.GetComponent<PlayableDirector>();
            yield return null;
            string idle = Shown();
            bool given = RenderSettings.skybox;
            bool over = false;
            director.stopped += _ => over = true;
            director.time = director.duration * .8;
            director.Play();
            for (int i = 0; i < 5; i++) yield return null;
            string during = Shown();
            for (float late = Time.realtimeSinceStartup + 60; !over && Time.realtimeSinceStartup < late;) yield return null;
            bool ended = over;  // taking it away below stops it too
            yield return null;
            string after = Shown();
            Destroy(made);
            yield return null;
            yield return null;
            parts.Add($"\"level\": {{\"idle\": {Said(idle)}, \"during\": {Said(during)}, \"after\": {Said(after)}, \"over\": {(ended ? "true" : "false")}, \"sky\": [{(given ? "true" : "false")}, {(RenderSettings.skybox == sky ? "true" : "false")}]}}");
        }

        /// <summary>The camera that is seen, and how many interfaces and effects are.</summary>
        static string Shown()
        {
            var eye = Camera.allCameras.OrderByDescending(one => one.depth).FirstOrDefault();
            return $"{(eye ? eye.name : "")} {director.GetComponentsInChildren<UIDocument>().Length} {director.GetComponentsInChildren<StudioEffect>().Count(one => Moment(one) >= 0)}";
        }
    }

    // ---------------------------------------------------------------------------------------------------- what is there
    static string Nodes()
    {
        var rows = new List<string>();
        foreach (var at in director.GetComponentsInChildren<Transform>(true))
            if (at != director.transform && Depth(at) < 4) rows.Add($"{Said(AnimationUtility.CalculateTransformPath(at, director.transform))}: [{string.Join(", ", at.GetComponents<Component>().Select(one => one ? Said(one.GetType().Name) : "null"))}]");
        return "{" + string.Join(",\n", rows) + "}";
    }

    static int Depth(Transform at) { int n = 0; while (at != director.transform) { at = at.parent; n++; } return n; }

    static string Tracks()
    {
        var rows = new List<string>();
        foreach (var track in ((TimelineAsset)director.playableAsset).GetRootTracks().SelectMany(root => new[] { root }.Concat(root.GetChildTracks())))
        {
            var bound = director.GetGenericBinding(track);
            var on = bound is Component part ? part.gameObject : bound as GameObject;
            rows.Add($"[{Said(track.GetType().Name)}, {Said(track.name)}, {Said(on ? AnimationUtility.CalculateTransformPath(on.transform, director.transform) : "")}, "
                + $"[{string.Join(", ", track.GetClips().Select(clip => $"[{Said(clip.displayName)}, {N(clip.start * job.fps)}, {N(clip.end * job.fps)}, {Said(Shows(clip))}]"))}]]");
        }
        return "[" + string.Join(",\n", rows) + "]";
    }

    static string Shows(TimelineClip clip)
    {
        switch (clip.asset)
        {
            case ControlPlayableAsset control: var found = control.sourceGameObject.Resolve(director); return found ? AnimationUtility.CalculateTransformPath(found.transform, director.transform) : "";
            case AnimationPlayableAsset motion: return motion.clip ? motion.clip.name : "";
            case AudioPlayableAsset sound: return sound.clip ? sound.clip.name : "";
            default: return "";
        }
    }

    static float Moment(StudioEffect effect)
    {
        return (float)typeof(StudioEffect).GetField("led", BindingFlags.Instance | BindingFlags.NonPublic).GetValue(effect);
    }

    static string State()
    {
        var eye = Camera.allCameras.OrderByDescending(one => one.depth).FirstOrDefault();
        var bones = new List<string>();
        var things = new List<string>();
        var cast = director.transform.Find("Cast");
        if (cast) foreach (Transform actor in cast)
        {
            var model = actor.Find("Model");
            things.Add($"{Said(actor.name)}: [{Place(model)}, {(model.GetComponentsInChildren<Renderer>().Any(one => one.enabled) ? "true" : "false")}]");
            foreach (var bone in model.GetComponentsInChildren<SkinnedMeshRenderer>().SelectMany(one => one.bones).Distinct())
                bones.Add($"{Said(actor.name + "/" + bone.name)}: {Place(bone)}");
        }
        var effects = director.transform.Find("Effects") is Transform all ? all.GetComponentsInChildren<StudioEffect>().Select(one => $"{Said(one.name)}: [{N(Moment(one))}, {Place(one.transform)}]") : new string[0];
        var seen = director.transform.Find("Interfaces") is Transform screens ? screens.Cast<Transform>().Select(one => $"{Said(one.name)}: {(one.gameObject.activeInHierarchy ? "true" : "false")}") : new string[0];
        var sounds = director.GetComponentsInChildren<AudioSource>().Where(one => one.isPlaying).Select(one => Said(one.name));
        string looks = eye ? Place(eye.transform, true) : "[]";
        return $"{{\"camera\": {Said(eye ? eye.name : "")}, \"eye\": {looks}, \"fov\": {N(eye ? eye.fieldOfView : 0)}, \"lens\": [{(eye ? $"{N(eye.focusDistance)}, {N(eye.aperture)}, {N(eye.projectionMatrix.m11)}" : "")}], "
            + $"\"bones\": {{{string.Join(", ", bones)}}}, \"things\": {{{string.Join(", ", things)}}}, \"effects\": {{{string.Join(", ", effects)}}}, \"seen\": {{{string.Join(", ", seen)}}}, \"sounds\": [{string.Join(", ", sounds)}]}}";
    }

    /// <summary>Where something is in the scene of the app, and its axes there. `looks`: the axes of what looks along its +z here and along its -z there.</summary>
    static string Place(Transform at, bool looks = false)
    {
        var m = at.localToWorldMatrix;
        Vector4 x = looks ? m.GetColumn(0) : -m.GetColumn(0), y = m.GetColumn(1), z = looks ? -m.GetColumn(2) : m.GetColumn(2), p = m.GetColumn(3);
        return "[" + string.Join(", ", new[] { p, x, y, z }.SelectMany(v => new[] { N(-v.x), N(v.y), N(v.z) })) + "]";
    }

    static void Picture(string file)
    {
        var eye = Camera.allCameras.OrderByDescending(one => one.depth).First();
        // URP draws everything in the format of the texture that a camera is given: in one of 8 bits nothing is brighter than white.
        var light = new RenderTexture(job.width, job.height, 24, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear);
        var shown = new RenderTexture(job.width, job.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        eye.targetTexture = light;
        for (int i = 0; i < 3; i++) eye.Render(); // shaders that are being made
        eye.targetTexture = null;
        Graphics.Blit(light, shown);
        RenderTexture.active = shown;
        var read = new Texture2D(job.width, job.height, TextureFormat.RGB24, false);
        read.ReadPixels(new Rect(0, 0, job.width, job.height), 0, 0);
        read.Apply();
        File.WriteAllBytes(file, read.EncodeToPNG());
        RenderTexture.active = null;
    }

    static string N(double value) { return double.IsNaN(value) || double.IsInfinity(value) ? "null" : value.ToString("G9", CultureInfo.InvariantCulture); }

    static string Said(string text) { return "\"" + text.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "").Replace("\t", " ") + "\""; }
}
