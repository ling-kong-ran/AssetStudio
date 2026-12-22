using UnityEditor;
using UnityEngine;

namespace AssetStudio
{
    /// <summary>Lets an effect be seen in the scene without starting the game.</summary>
    [CustomEditor(typeof(StudioEffect))]
    public sealed class StudioEffectEditor : Editor
    {
        float frame;
        bool plays, shows;
        double last;

        StudioEffect Effect { get { return (StudioEffect)target; } }

        void OnEnable() { EditorApplication.update += Step; }

        void OnDisable()
        {
            EditorApplication.update -= Step;
            if (shows && Effect) Effect.Release();
        }

        public override void OnInspectorGUI()
        {
            DrawDefaultInspector();
            var effect = Effect;
            if (effect.Problem != "") EditorGUILayout.HelpBox(effect.Problem, MessageType.Error);
            if (!effect.Data) return;
            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Phases", string.Join("  →  ", System.Array.ConvertAll(effect.Data.header.phases, p => p.loop ? p.id + " (loops)" : p.id)));
            if (Application.isPlaying || EditorUtility.IsPersistent(effect)) return;
            EditorGUILayout.BeginHorizontal();
            bool press = GUILayout.Toggle(plays, "Preview", "Button", GUILayout.Width(80));
            if (press != plays)
            {
                plays = press;
                last = EditorApplication.timeSinceStartup;
                Show();
            }
            EditorGUI.BeginChangeCheck();
            frame = EditorGUILayout.Slider(frame, 0, Mathf.Max(1, effect.PreviewFrames));
            if (EditorGUI.EndChangeCheck())
            {
                plays = false;
                Show();
            }
            EditorGUILayout.EndHorizontal();
        }

        void Step()
        {
            if (!plays || Application.isPlaying || !Effect || !Effect.Data) return;
            double now = EditorApplication.timeSinceStartup;
            frame += (float)(now - last) * Effect.Data.header.fps * Effect.speed;
            last = now;
            if (frame > Effect.PreviewFrames) frame = 0;
            Show();
            Repaint();
        }

        void Show()
        {
            shows = true;
            Effect.Seek(frame);
            SceneView.RepaintAll();
        }
    }
}
