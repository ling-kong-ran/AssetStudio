using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Puts the prefabs of probe.json (`prefabs`) into an empty scene, one after the other, and says what their parts wear as the editor sees
/// it, and which have no tangents, so that bumps are lit wrongly on them (`flat`); `picture`: the folder for a picture of each, or empty. `touch`: looks at every material of the project as its inspector does, and saves.
/// </summary>
public static class ModelProbe
{
    [Serializable] class Job { public string[] prefabs; public string picture; public bool touch; }

    static readonly List<string> wrong = new List<string>(), flat = new List<string>();
    static IEnumerator steps;

    public static void Run()
    {
        Application.logMessageReceived += (text, trace, type) => { if (type != LogType.Log) wrong.Add(type + " " + text); };
        steps = All(JsonUtility.FromJson<Job>(File.ReadAllText("probe.json")));
        EditorApplication.update += Step;
    }

    static void Step()
    {
        if (EditorApplication.isCompiling || EditorApplication.isUpdating) return;
        try { if (steps.MoveNext()) return; }
        catch (Exception e) { wrong.Add(e.ToString()); }
        EditorApplication.update -= Step;
        if (!File.Exists("said.json")) File.WriteAllText("said.json", $"{{\"models\": {{}}, \"wrong\": [{string.Join(", ", wrong.Select(Said))}]}}");
        EditorApplication.Exit(0);
    }

    static IEnumerator All(Job job)
    {
        File.Delete("said.json");
        var models = new List<string>();
        foreach (string path in job.prefabs)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
            var model = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(path));
            for (int i = 0; i < 3; i++) yield return null;
            models.Add($"{Said(path)}: {{{string.Join(",\n", model.GetComponentsInChildren<Renderer>(true).Select(one => $"{Said(one.name)}: [{string.Join(", ", one.sharedMaterials.Select(Worn))}]"))}}}");
            flat.AddRange(model.GetComponentsInChildren<Renderer>(true).Where(one => !(one is SkinnedMeshRenderer bent ? bent.sharedMesh : one.GetComponent<MeshFilter>().sharedMesh).HasVertexAttribute(VertexAttribute.Tangent)).Select(one => one.name));
            if (!string.IsNullOrEmpty(job.picture)) Picture(model, $"{job.picture}/{Path.GetFileName(Path.GetDirectoryName(path))}.png");
        }
        if (job.touch)
        {
            foreach (var guid in AssetDatabase.FindAssets("t:Material", new[] { "Assets" }))
            {
                var editor = (MaterialEditor)Editor.CreateEditor(AssetDatabase.LoadAssetAtPath<Material>(AssetDatabase.GUIDToAssetPath(guid)));
                editor.customShaderGUI?.ValidateMaterial((Material)editor.target);
                UnityEngine.Object.DestroyImmediate(editor);
            }
            AssetDatabase.SaveAssets();
        }
        File.WriteAllText("said.json", $"{{\"space\": {Said(PlayerSettings.colorSpace.ToString())}, \"pipeline\": {Said(GraphicsSettings.currentRenderPipeline ? GraphicsSettings.currentRenderPipeline.GetType().Name : "")}, "
            + $"\"models\": {{{string.Join(",\n", models)}}}, \"flat\": [{string.Join(", ", flat.Select(Said))}], \"wrong\": [{string.Join(", ", wrong.Select(Said))}]}}");
    }

    static string Worn(Material one)
    {
        if (!one) return "null";
        var shader = one.shader;
        var pictures = new List<string>();
        var values = new List<string>();
        for (int i = 0; i < shader.GetPropertyCount(); i++)
        {
            string name = shader.GetPropertyName(i);
            switch (shader.GetPropertyType(i))
            {
                case ShaderPropertyType.Texture: if (one.GetTexture(name)) pictures.Add($"{Said(name)}: {Said(AssetDatabase.GetAssetPath(one.GetTexture(name)))}"); break;
                case ShaderPropertyType.Color: values.Add($"{Said(name)}: [{string.Join(", ", new[] { 0, 1, 2, 3 }.Select(at => N(one.GetColor(name)[at])))}]"); break;
                case ShaderPropertyType.Float: case ShaderPropertyType.Range: values.Add($"{Said(name)}: {N(one.GetFloat(name))}"); break;
            }
        }
        return $"{{\"name\": {Said(one.name)}, \"file\": {Said(AssetDatabase.GetAssetPath(one))}, \"shader\": {Said(shader.name)}, \"queue\": {one.renderQueue}, \"words\": [{string.Join(", ", one.shaderKeywords.Select(Said))}], "
            + $"\"pictures\": {{{string.Join(", ", pictures)}}}, \"values\": {{{string.Join(", ", values)}}}}}";
    }

    static void Picture(GameObject model, string file)
    {
        const int width = 720, height = 720;
        var bounds = model.GetComponentsInChildren<Renderer>().Select(one => one.bounds).Aggregate((a, b) => { a.Encapsulate(b); return a; });
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(.35f, .35f, .35f);
        var sun = new GameObject("sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Hard;
        QualitySettings.shadows = UnityEngine.ShadowQuality.All;
        QualitySettings.shadowDistance = 40;
        sun.transform.rotation = Quaternion.Euler(40, 150, 0);
        // An importer turns a model of glTF so that its front looks along +z.
        var eye = new GameObject("eye").AddComponent<Camera>();
        eye.transform.position = bounds.center + Vector3.forward * bounds.extents.magnitude * 3;
        eye.transform.LookAt(bounds.center);
        eye.fieldOfView = 34;
        eye.clearFlags = CameraClearFlags.SolidColor;
        eye.backgroundColor = new Color(.5f, .5f, .5f);
        var light = new RenderTexture(width, height, 24, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear);
        var shown = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        eye.targetTexture = light;
        ShaderUtil.allowAsyncCompilation = false;
        for (int i = 0; i < 3; i++) eye.Render();
        eye.targetTexture = null;
        Graphics.Blit(light, shown);
        RenderTexture.active = shown;
        var read = new Texture2D(width, height, TextureFormat.RGB24, false);
        read.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        read.Apply();
        File.WriteAllBytes(file, read.EncodeToPNG());
        RenderTexture.active = null;
    }

    static string N(double value) { return double.IsNaN(value) || double.IsInfinity(value) ? "null" : value.ToString("G6", CultureInfo.InvariantCulture); }

    static string Said(string text) { return "\"" + text.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "").Replace("\t", " ") + "\""; }
}
