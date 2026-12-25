using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AssetStudio.Ui;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.UIElements;

/// <summary>
/// Opens the prefabs named in jobs.json at the sizes and in the languages asked for, does what a player would, and writes to
/// out.json where every element is, what the controls said, which had the focus and how they look then. `what` of a step: click,
/// hover, focus, submit, type and the letters, or a direction of a pad. `png`: a picture of it as well. `beside`: another
/// prefab that is open at the same time, below it. `linear`: in a project of that color space.
/// </summary>
public class Probe : MonoBehaviour
{
    [Serializable] class Named { public string id, path; }
    [Serializable] class Step { public string what, on; }
    [Serializable] class Job { public string prefab, beside, locale, png; public int width, height; public bool linear; public Named[] nodes; public Step[] steps; }
    [Serializable] class Jobs { public Job[] jobs; }

    public static void Run()
    {
        EditorSettings.enterPlayModeOptionsEnabled = true;
        EditorSettings.enterPlayModeOptions = EnterPlayModeOptions.DisableDomainReload | EnterPlayModeOptions.DisableSceneReload;
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
        new GameObject("probe").AddComponent<Probe>();
        EditorApplication.EnterPlaymode();
    }

    IEnumerator Start()
    {
        var wrong = new List<string>();
        Application.logMessageReceived += (text, trace, type) => { if (type != LogType.Log) wrong.Add(Said(type + " " + text + (type == LogType.Exception ? "\n" + trace : ""))); };
        var answers = new List<string>();
        foreach (var job in JsonUtility.FromJson<Jobs>(File.ReadAllText("jobs.json")).jobs)
        {
            var answer = Answer(job, answers);
            while (true)
            {
                try { if (!answer.MoveNext()) break; }
                catch (Exception e) { wrong.Add(Said(job.prefab + ": " + e)); answers.Add("null"); break; }
                yield return answer.Current;
            }
        }
        File.WriteAllText("out.json", $"{{\"answers\": [{string.Join(",\n", answers)}], \"wrong\": [{string.Join(",\n", wrong)}]}}");
        EditorApplication.Exit(0);
    }

    static IEnumerator Answer(Job job, List<string> answers)
    {
        PlayerSettings.colorSpace = job.linear ? ColorSpace.Linear : ColorSpace.Gamma;
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(job.prefab);
        var target = new RenderTexture(job.width, job.height, 24, RenderTextureFormat.ARGB32, job.linear ? RenderTextureReadWrite.sRGB : RenderTextureReadWrite.Default);
        var panel = prefab.GetComponent<UIDocument>().panelSettings;
        (panel.targetTexture, panel.clearColor, panel.colorClearValue) = (target, true, new Color32(0x80, 0x88, 0x90, 0xFF));
        var below = string.IsNullOrEmpty(job.beside) ? null : Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(job.beside));
        var made = Instantiate(prefab);
        var screen = made.GetComponent<StudioScreen>();
        if (!string.IsNullOrEmpty(job.locale)) screen.Language = job.locale;
        foreach (var _ in Enumerable.Range(0, 8)) yield return null;
        var nodes = job.nodes.ToDictionary(one => one.id, one => screen.Find<VisualElement>(one.path));
        var on = screen.Root.panel;
        var first = on.focusController.focusedElement;
        var heard = new List<string>();
        foreach (var (id, node) in nodes)
        {
            void Hear(string what, string value) => heard.Add($"[{Said(id)}, {Said(what)}, {value}]");
            if (node is Button button) button.clicked += () => Hear("clicked", "null");
            if (node is Toggle toggle) toggle.RegisterValueChangedCallback(change => Hear("value", Said(change.newValue)));
            if (node is Slider slider) slider.RegisterValueChangedCallback(change => Hear("value", Said(change.newValue)));
            if (node is TextField field) field.RegisterValueChangedCallback(change => Hear("value", Said(change.newValue)));
        }
        var last = first;
        foreach (var step in job.steps ?? Array.Empty<Step>())
        {
            Act(on, step.what, nodes.GetValueOrDefault(step.on ?? ""));
            foreach (var _ in Enumerable.Range(0, 3)) yield return null;
            var now = on.focusController.focusedElement;
            if (now != last) heard.Add($"[{Said(nodes.FirstOrDefault(one => one.Value == now).Key)}, \"focused\", {Said(now is VisualElement { hasFocusPseudoState: true })}]");
            last = now;
        }
        foreach (var _ in Enumerable.Range(0, 3)) yield return new WaitForSeconds(0.15f);  // a slow frame may use up one of them
        if (!string.IsNullOrEmpty(job.png)) Save(target, job.png);
        var looks = nodes.ToDictionary(one => one.Key, one => Look(one.Value));
        // What a state moves is no part of where the layout put it.
        foreach (var toggle in nodes.Values.OfType<Toggle>()) toggle.SetCheckedPseudoState(false);
        foreach (var _ in Enumerable.Range(0, 3)) yield return new WaitForSeconds(0.15f);
        var rows = nodes.Select(one => $"{Said(one.Key)}: {{\"rect\": {Rect(one.Value, screen.Root)}, {looks[one.Key]}}}");
        answers.Add($"{{\"scale\": {Said(on.scaledPixelsPerPoint)}, \"first\": {Said(nodes.FirstOrDefault(one => one.Value == first).Key)}, \"last\": {Said(nodes.FirstOrDefault(one => one.Value == last).Key)}, \"heard\": [{string.Join(", ", heard)}], \"nodes\": {{{string.Join(",\n", rows)}}}}}");
        Destroy(made);
        Destroy(below);
        yield return null;
        target.Release();
    }

    static string Look(VisualElement node)
    {
        var shown = true;
        for (var one = node; one != null; one = one.hierarchy.parent) shown &= one.resolvedStyle.display != DisplayStyle.None;
        var value = node switch { Toggle one => Said(one.value), Slider one => Said(one.value), ProgressBar one => Said(one.value), TextField one => Said(one.value), _ => "null" };
        return $"\"type\": {Said(node.GetType().Name)}, \"focusable\": {Said(node.canGrabFocus || node.focusable && !shown)}, \"visible\": {Said(shown)}, \"value\": {value}, "
            + $"\"size\": {Said(node.resolvedStyle.fontSize)}, \"fill\": {Said("#" + ColorUtility.ToHtmlStringRGBA(node.resolvedStyle.backgroundColor))}";
    }

    static string Rect(VisualElement node, VisualElement root)
    {
        var at = Vector2.zero;
        for (var one = node; one != root; one = one.hierarchy.parent) at += one.layout.position + (Vector2)one.resolvedStyle.translate;
        return $"[{Said(at.x)}, {Said(at.y)}, {Said(node.layout.width)}, {Said(node.layout.height)}]";
    }

    static void Act(IPanel panel, string what, VisualElement node)
    {
        if (what is "click" or "hover")
        {
            Point<PointerMoveEvent>(node, EventType.MouseMove);
            if (what == "hover") return;
            Point<PointerDownEvent>(node, EventType.MouseDown);
            Point<PointerUpEvent>(node, EventType.MouseUp);
        }
        else if (what == "focus") node.Focus();
        else if (what == "submit")
            using (var submit = NavigationSubmitEvent.GetPooled()) panel.visualTree.SendEvent(submit);
        else if (what.StartsWith("type "))
            foreach (var letter in what[5..])
                using (var press = KeyDownEvent.GetPooled(letter, KeyCode.None, EventModifiers.None)) ((VisualElement)panel.focusController.focusedElement).SendEvent(press);
        else
            using (var move = NavigationMoveEvent.GetPooled((NavigationMoveEvent.Direction)Enum.Parse(typeof(NavigationMoveEvent.Direction), what))) panel.visualTree.SendEvent(move);
    }

    static void Point<T>(VisualElement node, EventType type) where T : PointerEventBase<T>, new()
    {
        using var point = PointerEventBase<T>.GetPooled(new Event { type = type, mousePosition = node.worldBound.center, button = 0, clickCount = 1 });
        node.panel.visualTree.SendEvent(point);
    }

    static void Save(RenderTexture target, string path)
    {
        RenderTexture.active = target;
        var picture = new Texture2D(target.width, target.height, TextureFormat.RGB24, false);
        picture.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
        RenderTexture.active = null;
        File.WriteAllBytes(path, picture.EncodeToPNG());
    }

    static string Said(bool value) => value ? "true" : "false";
    static string Said(float value) => float.IsNaN(value) ? "null" : value.ToString("0.###", CultureInfo.InvariantCulture);
    static string Said(string text) => text == null ? "null" : "\"" + string.Concat(text.Select(one => one is '"' or '\\' ? "\\" + one : one < ' ' ? $"\\u{(int)one:x4}" : one.ToString())) + "\"";
}
